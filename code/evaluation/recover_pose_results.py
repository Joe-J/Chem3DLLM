import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from run_pose_pilot import sha256


def atomic_write(path, payload):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        for attempt in range(6):
            try:
                os.replace(temporary, path)
            except PermissionError:
                if attempt == 5:
                    raise
                print(f"File temporarily unavailable; retrying {path}", file=sys.stderr, flush=True)
                time.sleep(0.2 * 2 ** attempt)
            else:
                break
    finally:
        temporary.unlink(missing_ok=True)


def save(path, data):
    atomic_write(path, (
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8"))


def collect_terminal_rows(root, manifest):
    rows = []
    sources = {}
    for item in manifest["inputs"]:
        directory = (
            root / item["group"] / item["pocket_label"]
            / f"record_{item['record_index']:03d}"
        )
        record = directory / "result.json"
        row = json.loads(record.read_text(encoding="utf-8"))
        for key in (
            "group", "pocket_label", "record_index", "source_sdf",
            "source_sdf_sha256", "receptor", "receptor_sha256",
        ):
            if row[key] != item[key]:
                raise ValueError(f"Candidate identity/hash mismatch: {record}: {key}")
        if row["input_kind"] != manifest["input_kind"]:
            raise ValueError(f"Wrong structure input kind: {record}")
        if row["preparation_status"] == "success":
            ligand = directory / (
                "raw_prepared.pdbqt" if row["input_kind"] == "raw-text"
                else "saved_prepared.pdbqt"
            )
            if sha256(ligand) != row["prepared_ligand_sha256"]:
                raise ValueError(f"Prepared ligand hash mismatch: {ligand}")
            change = row["heavy_coordinate_max_change_angstrom"]
            if not math.isfinite(change) or not 0 <= change <= 0.00051:
                raise ValueError(f"Heavy-atom coordinates changed: {record}")
            for branch in ("direct", "redock"):
                result = row[branch]
                if result["status"] not in (
                    "success", "timeout", "engine_error", "parse_error"
                ):
                    raise ValueError(f"Nonterminal scoring branch: {record}: {branch}")
                if result["status"] == "success":
                    if not math.isfinite(result["score"]):
                        raise ValueError(f"Nonfinite score: {record}: {branch}")
                elif not result["failure_reason"]:
                    raise ValueError(f"Missing engine failure reason: {record}: {branch}")
            if row["direct"]["status"] == row["redock"]["status"] == "success":
                if not math.isclose(
                    row["direct_minus_redock"],
                    row["direct"]["score"] - row["redock"]["score"],
                    abs_tol=1e-12,
                ):
                    raise ValueError(f"Invalid paired difference: {record}")
        elif (
            row["preparation_status"] != "failed"
            or not row["failure_reason"]
            or any(row[branch]["status"] != "not_run" for branch in ("direct", "redock"))
        ):
            raise ValueError(f"Nonterminal preparation: {record}")
        row["record_result_path"] = str(record)
        row["record_result_sha256"] = sha256(record)
        row["direct_artifact_directory"] = str(directory)
        row["redock_artifact_directory"] = str(directory)
        rows.append(row)
        sources[item["source_sdf"]] = item["source_sdf_sha256"]
        sources[item["receptor"]] = item["receptor_sha256"]
    keys = {(r["group"], r["pocket_label"], r["record_index"]) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate selected candidate")
    for name, digest in sources.items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"Source input hash mismatch: {name}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--publish-parent", action="store_true")
    args = parser.parse_args()
    parent = args.run.resolve(strict=True)
    if args.publish_parent and (parent / "completion.json").exists():
        raise FileExistsError("Parent already has a completion marker")
    parent_manifest = json.loads((parent / "manifest.json").read_text(encoding="utf-8"))
    validated = {}
    for kind in parent_manifest["runs"]:
        root = parent / kind.replace("-", "_")
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        validated[kind] = (root, manifest, collect_terminal_rows(root, manifest))
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(parent / "code", output / "code")
    shutil.copyfile(Path(__file__), output / "recover_pose_results.py")
    backups = output / "original_metadata"
    backups.mkdir()
    analyses = {}
    for kind, (old, manifest, rows) in validated.items():
        root = output / kind.replace("-", "_")
        root.mkdir()
        backup = backups / kind.replace("-", "_")
        backup.mkdir()
        for name in (
            "manifest.json", "progress.json", "results.json", "summary.json",
            "completion.json", "results.csv", "analysis.json",
        ):
            if (old / name).exists():
                shutil.copyfile(old / name, backup / name)
        manifest.update({
            "recovered_from": str(old),
            "recovery_method": "Validated all selected per-record terminal results; no score-based selection",
            "recovery_code_sha256": sha256(Path(__file__)),
        })
        save(root / "manifest.json", manifest)
        save(root / "results.json", rows)
        save(root / "completion.json", {
            "status": "completed",
            "selected": len(rows), "recorded": len(rows),
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "results_sha256": sha256(root / "results.json"),
            "source_files_unchanged": True,
            "completion_method": "Recovered from verified terminal per-record results",
        })
        subprocess.run(
            [sys.executable, str(output / "code" / "summarize_pose_results.py"),
             "--run", str(root)], check=True,
        )
        analyses[kind] = sha256(root / "analysis.json")
    recovery = {
        "status": "completed",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "original_run": str(parent),
        "original_runner_status": "failed_during_aggregate_progress_publication",
        "recovery_method": "All candidate outcomes verified; original progress files untouched",
        "runs": analyses,
    }
    save(output / "completion.json", recovery)
    if args.publish_parent:
        for kind in validated:
            root = output / kind.replace("-", "_")
            old = parent / kind.replace("-", "_")
            for name in ("results.json", "results.csv", "analysis.json", "completion.json"):
                atomic_write(old / name, (root / name).read_bytes())
        save(parent / "recovery.json", {
            **recovery, "verified_snapshot": str(output),
            "original_metadata_backup": str(backups),
        })
        save(parent / "completion.json", recovery)
    print(f"Verified recovered results: {output}", flush=True)
    print(f"Parent completion published: {args.publish_parent}", flush=True)


if __name__ == "__main__":
    main()
