import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import zip_longest
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np
from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem, rdBase

from run_pose_pilot import (
    GROUPS, execute, original_texts, pdbqt_coordinate_change, prepare_ligand,
    receptor_center, save_json, sha256, summarize, vina_commands,
)


def select_all_inputs(source, groups=GROUPS):
    inputs = []
    hashes = {}
    for group in groups:
        files = sorted((source / group).glob("*.sdf"))
        if not files:
            raise ValueError(f"No saved SDF inputs for {group}")
        for sdf in files:
            receptor = source / "test_pdbqt" / (
                sdf.stem.removesuffix("_gen") + ".pdbqt"
            )
            receptor.resolve(strict=True)
            for path in (sdf, receptor):
                if path not in hashes:
                    hashes[path] = sha256(path)
            texts = list(original_texts(sdf))
            supplier = Chem.SDMolSupplier(
                str(sdf), sanitize=False, removeHs=False, strictParsing=True
            )
            if len(supplier) != len(texts):
                raise ValueError(f"SDF/original_text record count mismatch: {sdf}")
            for index, text in enumerate(texts):
                inputs.append({
                    "group": group,
                    "pocket_label": sdf.stem.removesuffix("_gen"),
                    "source_sdf": str(sdf),
                    "source_sdf_sha256": hashes[sdf],
                    "record_index": index,
                    "original_text": text,
                    "original_text_sha256": hashlib.sha256(
                        text.encode()
                    ).hexdigest(),
                    "receptor": str(receptor),
                    "receptor_sha256": hashes[receptor],
                })
    return inputs


def prepare_saved_ligand(item, directory):
    supplier = Chem.SDMolSupplier(
        item["source_sdf"], sanitize=False, removeHs=False, strictParsing=True
    )
    molecule = supplier[item["record_index"]]
    if molecule is None:
        raise ValueError("Saved SDF record cannot be parsed")
    Chem.SanitizeMol(molecule)
    if len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError("Disconnected saved graph; no fragment deletion permitted")
    if molecule.GetNumConformers() != 1:
        raise ValueError("Expected one existing saved conformer; no embedding allowed")
    positions = molecule.GetConformer().GetPositions().copy()
    if not np.isfinite(positions).all():
        raise ValueError("Nonfinite saved coordinates")
    molecule = Chem.AddHs(molecule, addCoords=True)
    if not np.array_equal(
        positions, molecule.GetConformer().GetPositions()[:len(positions)]
    ):
        raise ValueError("Saved coordinates changed during hydrogen addition")
    with Chem.SDWriter(str(directory / "saved_with_h.sdf")) as writer:
        writer.write(molecule)
    setups = MoleculePreparation(charge_model="gasteiger").prepare(molecule)
    if len(setups) != 1:
        raise ValueError(f"Expected one preparation, received {len(setups)}")
    pdbqt, success, error = PDBQTWriterLegacy.write_string(
        setups[0], add_index_map=True
    )
    if not success:
        raise ValueError(f"Meeko preparation failed: {error}")
    maximum = pdbqt_coordinate_change(molecule, pdbqt)
    ligand = directory / "saved_prepared.pdbqt"
    ligand.write_text(pdbqt, encoding="ascii")
    return molecule, ligand, maximum


def score_candidate(row, directory, engine, cpu, timeout):
    ligand = directory / (
        "raw_prepared.pdbqt"
        if row["input_kind"] == "raw-text" else "saved_prepared.pdbqt"
    )
    commands = vina_commands(
        engine, row["receptor"], ligand, directory, row["box_center"], cpu
    )
    save_json(directory / "commands.json", commands)
    for branch, arguments in commands.items():
        result = execute(arguments, directory / f"{branch}.log", timeout)
        if result["status"] == "completed":
            if branch == "direct":
                match = re.search(
                    r"Estimated Free Energy of Binding\s*:\s*([-+\d.eE]+)",
                    result["stdout"],
                )
                if match is None:
                    match = re.search(
                        r"Affinity:\s*([-+\d.eE]+)", result["stdout"]
                    )
            else:
                output = directory / "redocked.pdbqt"
                match = (
                    re.search(
                        r"REMARK VINA RESULT:\s*([-+\d.eE]+)",
                        output.read_text(encoding="ascii"),
                    ) if output.is_file() else None
                )
            if match and math.isfinite(float(match.group(1))):
                result = {"status": "success", "score": float(match.group(1))}
            else:
                result = {
                    "status": "parse_error",
                    "failure_reason": f"No finite score; see {branch}.log",
                }
        row[branch] = result
    if row["direct"]["status"] == row["redock"]["status"] == "success":
        row["direct_minus_redock"] = (
            row["direct"]["score"] - row["redock"]["score"]
        )
    if sha256(ligand) != row["prepared_ligand_sha256"]:
        raise ValueError(f"Prepared ligand changed during scoring: {ligand}")
    save_json(directory / "result.json", row)
    return row


def candidate_directory(root, row):
    return (
        root / row["group"] / row["pocket_label"]
        / f"record_{row['record_index']:03d}"
    )


def write_progress(context, phase):
    rows = context["rows"]
    save_json(context["root"] / "results.json", rows)
    save_json(context["root"] / "summary.json", summarize(rows))
    progress = {
        "phase": phase,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "selected": len(rows),
        "preparation_processed": sum(
            row["preparation_status"] != "pending" for row in rows
        ),
        "prepared": sum(
            row["preparation_status"] == "success" for row in rows
        ),
        "preparation_failed": sum(
            row["preparation_status"] == "failed" for row in rows
        ),
        "scoring_finished": context["finished"],
        "paired_success": sum(
            row["direct"]["status"] == row["redock"]["status"] == "success"
            for row in rows
        ),
    }
    save_json(context["root"] / "progress.json", progress)
    print(f"{context['kind']}: {json.dumps(progress)}", flush=True)


def finish(context, reporter):
    expected = {}
    for row in context["rows"]:
        expected[row["source_sdf"]] = row["source_sdf_sha256"]
        expected[row["receptor"]] = row["receptor_sha256"]
    unchanged = all(sha256(Path(path)) == digest for path, digest in expected.items())
    if not unchanged:
        raise ValueError("Source-file integrity check failed")
    write_progress(context, "completed")
    save_json(context["root"] / "completion.json", {
        "status": "completed",
        "selected": len(context["rows"]),
        "recorded": len(context["rows"]),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "results_sha256": sha256(context["root"] / "results.json"),
        "source_files_unchanged": unchanged,
    })
    subprocess.run(
        [sys.executable, str(reporter), "--run", str(context["root"])],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--vina", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--input-kind", choices=("raw-text", "saved-sdf", "both"), default="both"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if min(args.workers, args.cpu, args.timeout) <= 0:
        parser.error("workers, cpu and timeout must be positive")
    source = args.source_root.resolve(strict=True)
    engine = args.vina.resolve(strict=True)
    engine_version = subprocess.run(
        [str(engine), "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    inputs = select_all_inputs(source)
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    scripts = Path(__file__).parent
    snapshots = output / "code"
    snapshots.mkdir()
    for name in (
        "run_pose_full.py", "run_pose_pilot.py", "summarize_pose_results.py",
        "requirements.lock.txt",
    ):
        shutil.copyfile(scripts / name, snapshots / name)
    reporter = snapshots / "summarize_pose_results.py"
    kinds = (
        ("saved-sdf", "raw-text")
        if args.input_kind == "both" else (args.input_kind,)
    )
    contexts = []
    for kind in kinds:
        root = output / kind.replace("-", "_")
        root.mkdir()
        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "input_kind": kind,
            "original_text_used_for_structure": kind == "raw-text",
            "selection": "All saved SDF files and all records in five groups; no score-based selection",
            "structure_stage": (
                "Strict raw original_text; no repair, relaxation or translation"
                if kind == "raw-text" else
                "Stored pipeline-output SDF; not unprocessed model coordinates; no additional repair, relaxation or translation"
            ),
            "engine": str(engine), "engine_sha256": sha256(engine),
            "engine_version": engine_version,
            "python": sys.version,
            "packages": {
                name: version(name)
                for name in ("rdkit", "meeko", "gemmi", "numpy", "scipy")
            },
            "code_sha256": {
                path.name: sha256(path) for path in snapshots.iterdir()
            },
            "seed": 42, "exhaustiveness": 16, "num_modes": 10,
            "workers": args.workers, "cpu_per_branch": args.cpu,
            "timeout_seconds_per_branch": args.timeout,
            "direct_box": "Vina --score_only --autobox; unchanged ligand coordinates",
            "redock_box": "20 Angstrom cube at arithmetic mean of stored receptor atoms",
            "inputs": inputs,
        }
        save_json(root / "manifest.json", manifest)
        rows = [{
            **{key: value for key, value in item.items() if key != "original_text"},
            "input_kind": kind,
            "preparation_status": "pending",
            "direct": {"status": "not_run"},
            "redock": {"status": "not_run"},
        } for item in inputs]
        context = {"kind": kind, "root": root, "rows": rows, "jobs": [], "finished": 0}
        contexts.append(context)
        write_progress(context, "preparing")
        for index, (item, row) in enumerate(zip(inputs, rows)):
            directory = candidate_directory(root, row)
            directory.mkdir(parents=True)
            (directory / "original_text.txt").write_text(
                item["original_text"] + "\n", encoding="utf-8"
            )
            try:
                with rdBase.BlockLogs():
                    molecule, ligand, maximum = (
                        prepare_ligand(item["original_text"], directory)
                        if kind == "raw-text" else
                        prepare_saved_ligand(item, directory)
                    )
                center = receptor_center(Path(item["receptor"]))
            except (ValueError, RuntimeError) as error:
                row.update({
                    "preparation_status": "failed",
                    "failure_reason": f"{type(error).__name__}: {error}",
                })
                (directory / "preparation_error.txt").write_text(
                    row["failure_reason"], encoding="utf-8"
                )
                save_json(directory / "result.json", row)
            else:
                row.update({
                    "preparation_status": "success",
                    "heavy_coordinate_max_change_angstrom": maximum,
                    "prepared_ligand_sha256": sha256(ligand),
                    "box_center": center.tolist(), "box_size": [20, 20, 20],
                    "heavy_atoms_outside_box": sum(
                        bool(np.any(np.abs(
                            np.array(molecule.GetConformer().GetAtomPosition(atom.GetIdx()))
                            - center
                        ) > 10))
                        for atom in molecule.GetAtoms() if atom.GetAtomicNum() > 1
                    ),
                })
                context["jobs"].append((index, row, directory))
            if (index + 1) % 50 == 0:
                write_progress(context, "preparing")
        write_progress(context, "scoring")
    save_json(output / "manifest.json", {
        "status": "running",
        "runs": {context["kind"]: str(context["root"]) for context in contexts},
        "workers": args.workers, "cpu_per_branch": args.cpu,
        "selection_per_run": len(inputs),
    })
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {}
        for batch in zip_longest(*(context["jobs"] for context in contexts)):
            for context, job in zip(contexts, batch):
                if job is None:
                    continue
                index, row, directory = job
                future = pool.submit(
                    score_candidate, dict(row), directory,
                    engine, args.cpu, args.timeout,
                )
                pending[future] = (context, index)
        for context in contexts:
            if not context["jobs"]:
                finish(context, reporter)
        last_progress = time.monotonic()
        for future in as_completed(pending):
            context, index = pending[future]
            context["rows"][index] = future.result()
            context["finished"] += 1
            if context["finished"] == len(context["jobs"]):
                finish(context, reporter)
            elif time.monotonic() - last_progress >= 10:
                for current in contexts:
                    if current["finished"] < len(current["jobs"]):
                        write_progress(current, "scoring")
                last_progress = time.monotonic()
    save_json(output / "completion.json", {
        "status": "completed",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "runs": {
            context["kind"]: sha256(context["root"] / "analysis.json")
            for context in contexts
        },
    })


if __name__ == "__main__":
    main()
