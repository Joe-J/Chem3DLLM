import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
from rdkit import Chem

from recover_pose_results import save
from run_pose_full import candidate_directory
from run_pose_pilot import execute, receptor_center, sha256, vina_commands


def translate_pdbqt(text, translation):
    translation = np.asarray(translation, dtype=float)
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError("Expected a finite three-component translation")
    lines = []
    errors = []
    for line in text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            coordinates = np.array([
                float(line[start:start + 8]) for start in (30, 38, 46)
            ])
            if not np.isfinite(coordinates).all():
                raise ValueError("Nonfinite ligand PDBQT coordinates")
            expected = coordinates + translation
            fields = [f"{value:8.3f}" for value in expected]
            if any(len(field) != 8 for field in fields):
                raise ValueError("Translated coordinates overflow PDBQT fields")
            rounded = np.array([float(field) for field in fields])
            errors.append(float(np.max(np.abs(rounded - expected))))
            line = line[:30] + "".join(fields) + line[54:]
        lines.append(line)
    if not errors or max(errors) > 0.00051:
        raise ValueError("Missing atoms or excessive translation rounding error")
    return "\n".join(lines) + "\n", max(errors)


def centering_parameters(row):
    # Match the original docking.py supplier, including its hydrogen convention.
    molecule = Chem.SDMolSupplier(
        row["source_sdf"], sanitize=False
    )[row["record_index"]]
    if molecule is None or molecule.GetNumConformers() != 1:
        raise ValueError("Missing saved conformer for legacy centering")
    positions = molecule.GetConformer().GetPositions()
    if not len(positions) or not np.isfinite(positions).all():
        raise ValueError("Missing/nonfinite saved ligand coordinates")
    target = receptor_center(Path(row["receptor"]))
    if not np.allclose(target, row["box_center"], rtol=0, atol=1e-10):
        raise ValueError("Receptor center differs from the parent protocol")
    center = positions.mean(axis=0)
    translation = target - center
    heavy = [
        atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetAtomicNum() > 1
    ]
    outside = int(np.any(
        np.abs(positions[heavy] + translation - target) > 10, axis=1
    ).sum())
    return {
        "atom_count_for_ligand_centroid": molecule.GetNumAtoms(),
        "ligand_centroid_angstrom": center.tolist(),
        "receptor_center_angstrom": target.tolist(),
        "translation_angstrom": translation.tolist(),
    }, outside


def score_centered_candidate(source, directory, engine, cpu, timeout):
    directory.mkdir(parents=True, exist_ok=False)
    row = deepcopy(source)
    for key in ("record_result_path", "record_result_sha256"):
        if key in row:
            row[f"parent_{key}"] = row.pop(key)
    row["input_kind"] = "saved-sdf-centroid-aligned"
    row["uncentered_direct"] = row["direct"]
    if "direct_minus_redock" in row:
        row["uncentered_direct_minus_redock"] = row.pop("direct_minus_redock")
    row["direct"] = {"status": "not_run"}
    row["direct_artifact_directory"] = str(directory)
    row["redock_comparator"] = "Existing parent search; not rerun after centering"
    if row["preparation_status"] == "success":
        original = Path(source["direct_artifact_directory"]) / "saved_prepared.pdbqt"
        if sha256(original) != source["prepared_ligand_sha256"]:
            raise ValueError(f"Parent prepared ligand hash mismatch: {original}")
        parameters, outside = centering_parameters(source)
        text, maximum = translate_pdbqt(
            original.read_text(encoding="ascii"), parameters["translation_angstrom"]
        )
        ligand = directory / "centered_prepared.pdbqt"
        ligand.write_text(text, encoding="ascii")
        row["source_prepared_ligand_sha256"] = row["prepared_ligand_sha256"]
        row["prepared_ligand_sha256"] = sha256(ligand)
        row["source_preparation_heavy_coordinate_max_change_angstrom"] = row.pop(
            "heavy_coordinate_max_change_angstrom"
        )
        row["centering_pdbqt_rounding_max_error_angstrom"] = maximum
        row["centering"] = parameters
        row["uncentered_heavy_atoms_outside_box"] = row["heavy_atoms_outside_box"]
        row["heavy_atoms_outside_box"] = outside
        row["uncentered_direct_score"] = source["direct"].get("score")
        for axis, value in zip("xyz", parameters["translation_angstrom"]):
            row[f"centering_translation_{axis}"] = value
        command = vina_commands(
            engine, row["receptor"], ligand, directory, row["box_center"], cpu
        )["direct"]
        save(directory / "commands.json", {"centered_score_only": command})
        result = execute(command, directory / "centered_score_only.log", timeout)
        if result["status"] == "completed":
            match = re.search(
                r"(?:Estimated Free Energy of Binding\s*|Affinity)\s*:\s*([-+\d.eE]+)",
                result["stdout"],
            )
            if match and math.isfinite(float(match.group(1))):
                result = {"status": "success", "score": float(match.group(1))}
            else:
                result = {
                    "status": "parse_error",
                    "failure_reason": "No finite score; see centered_score_only.log",
                }
        row["direct"] = result
        if result["status"] == row["redock"]["status"] == "success":
            row["direct_minus_redock"] = result["score"] - row["redock"]["score"]
        if sha256(ligand) != row["prepared_ligand_sha256"]:
            raise ValueError(f"Centered input changed during scoring: {ligand}")
    save(directory / "result.json", row)
    return row


def write_progress(root, rows, finished):
    save(root / "results.json", rows)
    progress = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "selected": len(rows),
        "processed_records": finished,
        "prepared": sum(row["preparation_status"] == "success" for row in rows),
        "centered_score_success": sum(
            row["direct"]["status"] == "success" for row in rows
        ),
        "paired_success": sum(
            row["direct"]["status"] == row["redock"]["status"] == "success"
            for row in rows
        ),
    }
    save(root / "progress.json", progress)
    print(json.dumps(progress), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--legacy-docking-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--publish-to", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cpu", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if min(args.workers, args.cpu, args.timeout) <= 0:
        parser.error("workers, cpu and timeout must be positive")
    parent = args.parent.resolve(strict=True)
    manifest = json.loads((parent / "manifest.json").read_text(encoding="utf-8"))
    completion = json.loads((parent / "completion.json").read_text(encoding="utf-8"))
    sources = json.loads((parent / "results.json").read_text(encoding="utf-8"))
    if (
        manifest["input_kind"] != "saved-sdf"
        or completion["status"] != "completed"
        or not completion["source_files_unchanged"]
        or sha256(parent / "results.json") != completion["results_sha256"]
        or len(sources) != len(manifest["inputs"])
    ):
        raise ValueError("Expected a hash-verified, complete saved-SDF parent")
    engine = Path(manifest["engine"]).resolve(strict=True)
    if sha256(engine) != manifest["engine_sha256"]:
        raise ValueError("Engine differs from parent")
    expected = {}
    for row, item in zip(sources, manifest["inputs"]):
        for key in ("group", "pocket_label", "record_index", "source_sdf", "receptor"):
            if row[key] != item[key]:
                raise ValueError(f"Parent candidate identity mismatch: {key}")
        if row["preparation_status"] not in ("success", "failed"):
            raise ValueError("Parent preparation is nonterminal")
        if row["preparation_status"] == "success":
            for branch in ("direct", "redock"):
                result = row[branch]
                if result["status"] not in (
                    "success", "timeout", "engine_error", "parse_error"
                ):
                    raise ValueError(f"Parent {branch} is nonterminal")
                if result["status"] == "success" and not math.isfinite(result["score"]):
                    raise ValueError(f"Parent {branch} has a nonfinite score")
        for field in ("source_sdf", "receptor"):
            expected[row[field]] = row[f"{field}_sha256"]
    for name, digest in expected.items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"Source input hash mismatch: {name}")
    output = args.out.resolve()
    publish = args.publish_to.resolve() if args.publish_to else None
    if publish and publish.exists():
        raise FileExistsError(f"Publish destination already exists: {publish}")
    output.mkdir(parents=True, exist_ok=False)
    code = output / "code"
    code.mkdir()
    scripts = Path(__file__).parent
    for name in (
        "score_centered_poses.py", "recover_pose_results.py", "run_pose_full.py",
        "run_pose_pilot.py", "summarize_pose_results.py", "requirements.lock.txt",
    ):
        shutil.copyfile(scripts / name, code / name)
    shutil.copyfile(args.legacy_docking_source, code / "legacy_docking_reference.py")
    manifest = {
        key: manifest[key] for key in (
            "inputs", "engine", "engine_sha256", "engine_version", "seed"
        )
    }
    manifest.update({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "parent_run": str(parent),
        "parent_manifest_sha256": sha256(parent / "manifest.json"),
        "parent_results_sha256": completion["results_sha256"],
        "input_kind": "saved-sdf-centroid-aligned",
        "original_text_used_for_structure": False,
        "python": sys.version,
        "packages": {
            name: version(name)
            for name in ("rdkit", "meeko", "gemmi", "numpy", "scipy")
        },
        "selection": "All parent saved-SDF records; no score-dependent selection",
        "structure_stage": "Stored pipeline SDF followed by fixed ligand-only centroid alignment; no new relaxation, rotation or search",
        "centering_protocol": {
            "formula": "x_aligned = x - mean(saved_SDF_atoms) + mean(receptor_PDBQT_atoms)",
            "ligand_centroid_atom_set": "Chem.SDMolSupplier(source_sdf, sanitize=False), matching legacy docking.py",
            "operation": "Rigid translation of existing prepared PDBQT; charges, atom types and torsion tree unchanged",
            "interpretation": "Fixed postgeneration placement, not a learned translation or inverse of a recorded training transform",
            "reference_source": str(args.legacy_docking_source.resolve()),
        },
        "direct_protocol": "score_only + autobox; no local optimization; seed 42",
        "difference_description": "centroid-aligned score-only minus existing parent rank-1 redocking score",
        "redock_comparator_protocol": "Copied parent search endpoints with their original artifact directories; no new redocking after centroid alignment",
        "workers": args.workers, "cpu_per_score": args.cpu,
        "score_timeout_seconds": args.timeout,
        "execution_output_root": str(output),
        "published_copy_root": str(publish) if publish else None,
        "code_sha256": {path.name: sha256(path) for path in code.iterdir()},
    })
    save(output / "manifest.json", manifest)
    rows = deepcopy(sources)
    for row in rows:
        row["direct"] = {"status": "pending"}
        row.pop("direct_minus_redock", None)
    write_progress(output, rows, 0)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                score_centered_candidate, row, candidate_directory(output, row),
                engine, args.cpu, args.timeout,
            ): index for index, row in enumerate(sources)
        }
        for finished, future in enumerate(as_completed(futures), 1):
            rows[futures[future]] = future.result()
            if finished % 10 == 0 or finished == len(rows):
                write_progress(output, rows, finished)
    for name, digest in expected.items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"Source changed during scoring: {name}")
    save(output / "completion.json", {
        "status": "completed", "selected": len(rows), "recorded": len(rows),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "results_sha256": sha256(output / "results.json"),
        "source_files_unchanged": True,
    })
    subprocess.run([
        sys.executable, str(code / "summarize_pose_results.py"),
        "--run", str(output),
    ], check=True)
    if publish:
        staging = publish.with_name(publish.name + ".publishing")
        shutil.copytree(output, staging)
        for source in output.rglob("*"):
            if source.is_file() and sha256(staging / source.relative_to(output)) != sha256(source):
                raise ValueError(f"Published artifact hash mismatch: {source}")
        staging.rename(publish)
        publication = {
            "destination": str(publish), "status": "completed",
            "analysis_sha256": sha256(publish / "analysis.json"),
        }
        save(output / "publication.json", publication)
        save(publish / "publication.json", publication)
    print("Centroid-aligned score-only evaluation completed", flush=True)


if __name__ == "__main__":
    main()
