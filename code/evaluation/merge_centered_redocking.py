import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

from recover_pose_results import save
from run_pose_pilot import sha256, summarize


def identity(row):
    return row["group"], row["pocket_label"], row["record_index"]


def index_records(rows):
    indexed = {identity(row): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate candidate identity")
    return indexed


def load_completed(root, kind):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    completion = json.loads((root / "completion.json").read_text(encoding="utf-8"))
    analysis = json.loads((root / "analysis.json").read_text(encoding="utf-8"))
    rows = json.loads((root / "results.json").read_text(encoding="utf-8"))
    digest = sha256(root / "results.json")
    if (
        manifest["input_kind"] != kind
        or completion["status"] != "completed"
        or not completion["source_files_unchanged"]
        or digest != completion["results_sha256"]
        or digest != analysis["results_sha256"]
        or completion["selected"] != len(rows)
        or completion["recorded"] != len(rows)
        or index_records(rows).keys() != index_records(manifest["inputs"]).keys()
    ):
        raise ValueError(f"Incomplete or inconsistent source run: {root}")
    return manifest, rows


def merge_records(centered, redocked):
    indexed = index_records(redocked)
    if index_records(centered).keys() != indexed.keys():
        raise ValueError("Source runs selected different candidates")
    rows = []
    for source in centered:
        search = indexed[identity(source)]
        for key in (
            "source_sdf", "source_sdf_sha256", "receptor", "receptor_sha256",
            "original_text_sha256", "preparation_status",
        ):
            if source[key] != search[key]:
                raise ValueError(f"Candidate source mismatch: {identity(source)}: {key}")
        if (
            source["input_kind"] != "saved-sdf-centroid-aligned"
            or search["input_kind"] != "saved-sdf"
        ):
            raise ValueError("Expected centered and saved-SDF source modes")
        if source["preparation_status"] == "success":
            if source["source_prepared_ligand_sha256"] != search["prepared_ligand_sha256"]:
                raise ValueError("Redocking used a different prepared molecule")
            if source["uncentered_direct"] != search["direct"]:
                raise ValueError("Redocking source changed the original direct endpoint")
            if search["redock_retry_status"] == "not_needed":
                if search["redock"] != source["redock"]:
                    raise ValueError("An existing non-timeout endpoint was changed")
            elif (
                source["redock"]["status"] != "timeout"
                or search["redock_before_retry"] != source["redock"]
                or search["redock_timeout_seconds"] != 900
                or search["redock_retry_status"] != search["redock"]["status"]
            ):
                raise ValueError("Retry does not extend the original timeout endpoint")
            for result in (source["direct"], search["redock"]):
                if result["status"] not in (
                    "success", "timeout", "engine_error", "parse_error"
                ):
                    raise ValueError("Nonterminal scoring result")
                if result["status"] == "success":
                    if not math.isfinite(result["score"]):
                        raise ValueError("Nonfinite score")
                elif not result.get("failure_reason"):
                    raise ValueError("Missing scoring failure reason")
        elif (
            source["preparation_status"] != "failed"
            or source["failure_reason"] != search["failure_reason"]
            or source["direct"]["status"] != "not_run"
            or search["redock"]["status"] != "not_run"
        ):
            raise ValueError("Inconsistent preparation failure")
        row = deepcopy(source)
        row["redock_before_long_timeout_merge"] = row["redock"]
        row["redock"] = deepcopy(search["redock"])
        for key in (
            "redock_artifact_directory", "redock_timeout_seconds",
            "redock_retry_status", "redock_before_retry",
        ):
            if key in search:
                row[key] = deepcopy(search[key])
        row["redock_comparator"] = (
            "Existing first-pass successes plus timeout-only 900-second retries; "
            "no new docking from centroid-aligned input"
        )
        row.pop("direct_minus_redock", None)
        if row["direct"]["status"] == row["redock"]["status"] == "success":
            row["direct_minus_redock"] = (
                row["direct"]["score"] - row["redock"]["score"]
            )
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--centered-run", type=Path, required=True)
    parser.add_argument("--redock-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    centered = args.centered_run.resolve(strict=True)
    redocked = args.redock_run.resolve(strict=True)
    manifest, center_rows = load_completed(centered, "saved-sdf-centroid-aligned")
    search_manifest, search_rows = load_completed(redocked, "saved-sdf")
    for key in ("engine_sha256", "parent_results_sha256", "seed"):
        if manifest[key] != search_manifest[key]:
            raise ValueError(f"Source runs differ in engine, ancestor or seed: {key}")
    rows = merge_records(center_rows, search_rows)
    sources = {}
    for row in rows:
        for key in ("source_sdf", "receptor"):
            path, digest = row[key], row[f"{key}_sha256"]
            if path in sources and sources[path] != digest:
                raise ValueError(f"Conflicting source hashes: {path}")
            sources[path] = digest
        if row["preparation_status"] != "success":
            continue
        directory = (
            centered / row["group"] / row["pocket_label"]
            / f"record_{row['record_index']:03d}"
        )
        if sha256(directory / "centered_prepared.pdbqt") != row["prepared_ligand_sha256"]:
            raise ValueError(f"Centered ligand integrity failure: {directory}")
        original = Path(row["parent_record_result_path"]).parent / "saved_prepared.pdbqt"
        if sha256(original) != row["source_prepared_ligand_sha256"]:
            raise ValueError(f"Original prepared ligand changed: {original}")
        row["direct_artifact_directory"] = str(directory)
        row["centered_source_record_result_path"] = str(directory / "result.json")
        row["centered_source_record_result_sha256"] = sha256(directory / "result.json")
        if row["redock"]["status"] == "success":
            pose = Path(row["redock_artifact_directory"]) / "redocked.pdbqt"
            match = re.search(
                r"REMARK VINA RESULT:\s*([-+\d.eE]+)",
                pose.read_text(encoding="ascii"),
            )
            if match is None or float(match.group(1)) != row["redock"]["score"]:
                raise ValueError(f"Rank-1 pose score differs from source result: {pose}")
            row["redocked_pose_sha256"] = sha256(pose)
    for name, digest in sources.items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"Source input changed: {name}")
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    code = output / "code"
    code.mkdir()
    for name in (
        "merge_centered_redocking.py", "recover_pose_results.py",
        "run_pose_pilot.py", "summarize_pose_results.py", "requirements.lock.txt",
    ):
        shutil.copyfile(Path(__file__).parent / name, code / name)
    manifest = deepcopy(manifest)
    manifest.update({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "parent_run": str(centered),
        "parent_results_sha256": sha256(centered / "results.json"),
        "parent_manifest_sha256": sha256(centered / "manifest.json"),
        "redock_source_run": str(redocked),
        "redock_source_results_sha256": sha256(redocked / "results.json"),
        "redock_source_manifest_sha256": sha256(redocked / "manifest.json"),
        "selection": "All original saved-SDF records; no score-based selection",
        "difference_description": "centroid-aligned score-only minus rank-1 redocking after 180-second first pass and timeout-only 900-second retries",
        "redock_comparator_protocol": "Existing saved-SDF search endpoints, not docking newly executed from centroid-aligned inputs",
        "retry_protocol": search_manifest["retry_protocol"],
        "aggregation_only": True,
        "execution_output_root": str(output),
        "published_copy_root": None,
        "code_sha256": {path.name: sha256(path) for path in code.iterdir()},
    })
    save(output / "manifest.json", manifest)
    save(output / "results.json", rows)
    save(output / "summary.json", summarize(rows))
    for row in rows:
        directory = (
            output / row["group"] / row["pocket_label"]
            / f"record_{row['record_index']:03d}"
        )
        directory.mkdir(parents=True)
        save(directory / "result.json", row)
    save(output / "completion.json", {
        "status": "completed", "selected": len(rows), "recorded": len(rows),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "source_files_unchanged": True,
        "results_sha256": sha256(output / "results.json"),
        "aggregation_only": True,
    })
    subprocess.run([
        sys.executable, str(code / "summarize_pose_results.py"),
        "--run", str(output),
    ], check=True)


if __name__ == "__main__":
    main()
