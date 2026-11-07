import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem
from rdkit.ForceField import rdForceField

from recover_pose_results import atomic_write, save
from run_pose_pilot import sha256


PROTOCOL = {
    "input_stage": "Stored, chemically postprocessed SDF; not redocked coordinates",
    "selection": "Every manifest record, without docking-success selection",
    "force_field": "MMFF94",
    "energy_unit": "kcal/mol",
    "coordinate_unit": "angstrom",
    "reference": "Unconstrained local minimization of the same hydrogenated molecule",
    "max_iterations": 2000,
    "force_tolerance": 1e-4,
    "energy_tolerance": 1e-6,
    "nonbonded_threshold": 100.0,
    "ignore_interfragment_interactions": False,
    "hydrogens": "Retain stored atoms/coordinates; append missing H with AddHs(addCoords=True)",
    "strain": "Initial single-point energy minus converged local-reference energy",
    "success": "Minimize returns 0; finite energies; reference energy <= initial + 1e-6; coordinate-derived stereochemical identity unchanged",
    "identity_check": "Normalize RDKit aromaticity on a copy, remove stereo labels, assign stereo from full-precision 3D coordinates, compare canonical isomeric SMILES",
    "coordinate_artifacts": "SDF for graph/display plus full-precision NumPy coordinate arrays",
    "failure_policy": "Retain every record and reason; no numeric sentinel or zero imputation",
    "interpretation": "Local intramolecular relaxation diagnostic, not global-minimum or binding energy",
    "historical_values": "Independent supplement; does not reproduce or replace historical SE 66/207/410",
}


def coordinate_identity(molecule):
    labelled = Chem.Mol(molecule)
    Chem.SanitizeMol(labelled)
    Chem.RemoveStereochemistry(labelled)
    Chem.AssignStereochemistryFrom3D(
        labelled, confId=labelled.GetConformer().GetId(), replaceExistingTags=True
    )
    return Chem.MolToSmiles(Chem.RemoveHs(labelled))


def evaluate_molecule(molecule, max_iterations=2000):
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    row = {"status": "not_evaluated", "stage": "parse"}
    prepared = reference = None
    try:
        if molecule is None:
            row.update(status="unreadable_record", failure_reason="RDKit could not read this record")
            return row, prepared, reference
        prepared = Chem.Mol(molecule)
        row["stored_atom_count"] = prepared.GetNumAtoms()
        if prepared.GetNumConformers() != 1 or not prepared.GetNumAtoms():
            raise ValueError("Expected one nonempty saved conformer")
        original_positions = prepared.GetConformer().GetPositions().copy()
        if not np.isfinite(original_positions).all():
            raise ValueError("Nonfinite saved coordinates")
        row["stage"] = "sanitize"
        Chem.SanitizeMol(prepared)
        row["fragment_count"] = len(Chem.GetMolFrags(prepared))
        row["stage"] = "hydrogens"
        prepared = Chem.AddHs(prepared, addCoords=True)
        positions = prepared.GetConformer().GetPositions()
        if not np.isfinite(positions).all():
            raise ValueError("Nonfinite hydrogenated coordinates")
        change = float(np.max(np.abs(
            positions[:len(original_positions)] - original_positions
        )))
        row["stored_atom_coordinate_max_change_angstrom"] = change
        if change != 0:
            raise ValueError("Hydrogen addition changed stored atom coordinates")
        row["energy_atom_count"] = prepared.GetNumAtoms()
        row["added_hydrogen_count"] = prepared.GetNumAtoms() - len(original_positions)
        row["identity_smiles"] = coordinate_identity(prepared)
        row["stage"] = "parameterize"
        if not AllChem.MMFFHasAllMoleculeParams(prepared):
            row.update(status="unsupported_parameters", failure_reason="Incomplete MMFF94 parameters")
            return row, prepared, reference
        properties = AllChem.MMFFGetMoleculeProperties(prepared, mmffVariant="MMFF94")
        if properties is None:
            raise ValueError("MMFF94 property construction failed")
        reference = Chem.Mol(prepared)
        conf_id = reference.GetConformer().GetId()
        field = AllChem.MMFFGetMoleculeForceField(
            reference, properties, confId=conf_id,
            nonBondedThresh=PROTOCOL["nonbonded_threshold"],
            ignoreInterfragInteractions=PROTOCOL["ignore_interfragment_interactions"],
        )
        if field is None:
            raise ValueError("MMFF94 force-field construction failed")
        row["stage"] = "single_point"
        initial = float(field.CalcEnergy())
        if not math.isfinite(initial):
            raise ValueError("Nonfinite initial energy")
        row["initial_energy_kcal_mol"] = initial
        row["stage"] = "minimize"
        code = int(field.Minimize(
            maxIts=max_iterations,
            forceTol=PROTOCOL["force_tolerance"],
            energyTol=PROTOCOL["energy_tolerance"],
        ))
        row["minimize_return_code"] = code
        endpoint = float(field.CalcEnergy())
        if not math.isfinite(endpoint):
            raise ValueError("Nonfinite minimization endpoint energy")
        row["endpoint_energy_kcal_mol"] = endpoint
        row["endpoint_drop_kcal_mol"] = initial - endpoint
        row["reference_identity_smiles"] = coordinate_identity(reference)
        if not np.array_equal(prepared.GetConformer().GetPositions(), positions):
            raise ValueError("Minimizing the reference modified the energy-input molecule")
        if code != 0:
            row.update(
                status="nonconverged",
                failure_reason=f"Minimize returned {code} at the iteration limit; excluded from strain quantiles",
            )
        elif endpoint > initial + PROTOCOL["energy_tolerance"]:
            row.update(
                status="reference_energy_increase",
                failure_reason="Converged reference energy exceeds initial energy beyond tolerance",
            )
        elif row["reference_identity_smiles"] != row["identity_smiles"]:
            row.update(
                status="reference_identity_changed",
                failure_reason="Local relaxation changed coordinate-derived stereochemical identity; excluded from strain quantiles",
            )
        else:
            row.update(status="success", strain_kcal_mol=initial - endpoint)
    except (ValueError, RuntimeError, OverflowError) as error:
        row.update(status="calculation_error", failure_reason=f"{type(error).__name__}: {error}")
    return row, prepared, reference


def evaluate_candidate(item, output):
    directory = (
        Path(output) / item["group"] / item["pocket_label"]
        / f"record_{item['record_index']:03d}"
    )
    directory.mkdir(parents=True, exist_ok=False)
    supplier = Chem.SDMolSupplier(item["source_sdf"], sanitize=False, removeHs=False)
    molecule = supplier[item["record_index"]]
    metrics, prepared, reference = evaluate_molecule(molecule)
    row = {**item, **metrics}
    for name, structure in (("energy_input.sdf", prepared), ("local_reference.sdf", reference)):
        if (
            "initial_energy_kcal_mol" in metrics
            and structure is not None and structure.GetNumConformers() == 1
            and np.isfinite(structure.GetConformer().GetPositions()).all()
        ):
            target = directory / name
            with Chem.SDWriter(str(target)) as writer:
                writer.write(structure)
            row[name.replace(".sdf", "_sha256")] = sha256(target)
            coordinates = target.with_suffix(".npy")
            np.save(coordinates, structure.GetConformer().GetPositions(), allow_pickle=False)
            row[name.replace(".sdf", "_coordinates_sha256")] = sha256(coordinates)
    save(directory / "result.json", row)
    row["record_result_path"] = str(directory / "result.json")
    row["record_result_sha256"] = sha256(directory / "result.json")
    if row["status"] != "success":
        print(
            f"{item['group']} {item['pocket_label']} record {item['record_index']}: "
            f"{row['status']}: {row['failure_reason']}",
            file=sys.stderr, flush=True,
        )
    return row


def summarize(rows):
    groups = {}
    for group in sorted({row["group"] for row in rows}):
        selected = [row for row in rows if row["group"] == group]
        successes = [row for row in selected if row["status"] == "success"]
        values = np.array([row["strain_kcal_mol"] for row in successes])
        groups[group] = {
            "records": len(selected),
            "source_files": len({row["source_sdf"] for row in selected}),
            "status_counts": dict(sorted(Counter(row["status"] for row in selected).items())),
            "converged_strain_count": len(successes),
            "minimization_converged_count": sum(
                row.get("minimize_return_code") == 0 for row in selected
            ),
            "success_fraction_all_records": len(successes) / len(selected),
            "strain_kcal_mol": {
                "q25": float(np.quantile(values, 0.25)),
                "median": float(np.median(values)),
                "q75": float(np.quantile(values, 0.75)),
                "mean": float(np.mean(values)),
            } if len(values) else None,
        }
    return {
        "records": len(rows),
        "source_files": len({row["source_sdf"] for row in rows}),
        "status_counts": dict(sorted(Counter(row["status"] for row in rows).items())),
        "quantile_method": "numpy linear; pooled per-record, same-identity converged references only, no pocket/file reweighting",
        "groups": groups,
    }


def run(manifest_path, output, workers):
    manifest_path = manifest_path.resolve()
    output = output.resolve()
    if workers < 1:
        raise ValueError("workers must be positive")
    parent = json.loads(manifest_path.read_text(encoding="utf-8"))
    if parent["input_kind"] != "saved-sdf":
        raise ValueError("Expected the frozen saved-sdf manifest")
    keys = ("group", "pocket_label", "source_sdf", "source_sdf_sha256", "record_index")
    inputs = [{key: item[key] for key in keys} for item in parent["inputs"]]
    identities = [(r["group"], r["pocket_label"], r["record_index"]) for r in inputs]
    if not inputs or len(set(identities)) != len(inputs):
        raise ValueError("Empty manifest or duplicate record identities")
    sources = {}
    for item in inputs:
        for component in ("group", "pocket_label"):
            if Path(item[component]).name != item[component] or item[component] in (".", ".."):
                raise ValueError("Unsafe candidate path component")
        path, digest = item["source_sdf"], item["source_sdf_sha256"]
        if path in sources and sources[path] != digest:
            raise ValueError(f"Inconsistent source hash: {path}")
        sources[path] = digest
    for path, digest in sources.items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"Source SDF hash mismatch: {path}")
    output.mkdir(parents=True, exist_ok=False)
    code = output / "code"
    code.mkdir()
    code_hashes = {}
    for name in (
        "evaluate_strain.py", "test_strain_evaluation.py", "recover_pose_results.py",
        "run_pose_pilot.py", "requirements.lock.txt",
    ):
        shutil.copy2(Path(__file__).parent / name, code / name)
        code_hashes[name] = sha256(code / name)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": PROTOCOL,
        "parent_manifest": str(manifest_path),
        "parent_manifest_sha256": sha256(manifest_path),
        "python": sys.version,
        "rdkit_runtime_version": rdBase.rdkitVersion,
        "packages": {name: version(name) for name in ("rdkit", "numpy", "meeko", "gemmi")},
        "code_sha256": code_hashes,
        "workers": workers,
        "inputs": inputs,
    }
    save(output / "manifest.json", manifest)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(evaluate_candidate, item, str(output)) for item in inputs]
        for future in as_completed(futures):
            rows.append(future.result())
            if len(rows) % 25 == 0:
                print(f"Completed {len(rows)}/{len(inputs)} strain records", flush=True)
    rows.sort(key=lambda r: (r["group"], r["pocket_label"], r["record_index"]))
    for path, digest in sources.items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"Source changed during evaluation: {path}")
    if sha256(manifest_path) != manifest["parent_manifest_sha256"]:
        raise ValueError("Parent manifest changed during evaluation")
    for name, digest in code_hashes.items():
        if sha256(Path(__file__).parent / name) != digest:
            raise ValueError(f"Executed code changed during evaluation: {name}")
    summary = summarize(rows)
    save(output / "results.json", rows)
    save(output / "summary.json", summary)
    failures = [r for r in rows if r["status"] != "success"]
    save(output / "failures.json", failures)
    atomic_write(output / "minimize_api.txt", (
        "RDKit ForceField.Minimize:\n"
        + AllChem.MMFFGetMoleculeForceField.__doc__ + "\n"
        + rdForceField.ForceField.Minimize.__doc__
    ).encode("utf-8"))
    completion = {
        "status": "complete",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "records": len(rows),
        "converged_strain_count": summary["status_counts"].get("success", 0),
        "minimization_converged_count": sum(
            row.get("minimize_return_code") == 0 for row in rows
        ),
        "source_hashes_unchanged": True,
        "artifact_sha256": {
            name: sha256(output / name)
            for name in ("manifest.json", "results.json", "summary.json", "failures.json", "minimize_api.txt")
        },
    }
    save(output / "completion.json", completion)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.manifest, args.output, args.workers)
