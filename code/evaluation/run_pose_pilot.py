import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

import numpy as np
from rdkit import Chem
from meeko import MoleculePreparation, PDBQTWriterLegacy


GROUPS = (
    "SBDD_Qwen_7B-200",
    "SBDD_200_QM9_RL-50",
    "SBDD_200_QM9_RL-50_1",
    "SBDD_200_QM9_RL-100",
    "SBDD_200_QM9_RL-150",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def original_texts(path):
    records = re.split(
        r"(?m)^\$\$\$\$[ \t]*\r?$", path.read_text(encoding="utf-8")
    )
    for record in records:
        if not record.strip():
            continue
        match = re.search(
            r"(?m)^>[ \t]*<original_text>[^\n]*\n(.*?)(?:\r?\n\r?\n|$)",
            record, flags=re.S,
        )
        if match is None:
            raise ValueError(f"Missing original_text: {path}")
        yield match.group(1).strip()


def vina_commands(engine, receptor, ligand, directory, center, cpu):
    base = [
        str(engine), "--receptor", str(receptor), "--ligand", str(ligand),
        "--cpu", str(cpu), "--seed", "42",
    ]
    search = []
    for axis, coordinate in zip("xyz", center):
        search.extend([f"--center_{axis}", str(coordinate), f"--size_{axis}", "20"])
    return {
        "direct": base + ["--score_only", "--autobox"],
        "redock": base + search + [
            "--exhaustiveness", "16", "--num_modes", "10",
            "--out", str(directory / "redocked.pdbqt"),
        ],
    }


def decode_raw(text):
    atoms_text, separator, bonds_text = text.partition("#")
    if not separator:
        raise ValueError("Missing atom/bond separator")
    molecule = Chem.RWMol()
    positions = []
    for token in atoms_text.split():
        match = re.fullmatch(r"([A-Z][a-z]?)@([^,]+),([^,]+),([^,]+)", token)
        if match is None:
            raise ValueError(f"Malformed raw atom: {token}")
        coordinates = tuple(float(value) for value in match.groups()[1:])
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError("Nonfinite raw coordinates")
        molecule.AddAtom(Chem.Atom(match.group(1)))
        positions.append(coordinates)
    if not positions:
        raise ValueError("No raw atoms")
    bond_types = {
        "1": Chem.BondType.SINGLE,
        "2": Chem.BondType.DOUBLE,
        "3": Chem.BondType.TRIPLE,
        "4": Chem.BondType.AROMATIC,
    }
    for token in bonds_text.split():
        match = re.fullmatch(r"(\d+)-(\d+):([1-4])", token)
        if match is None:
            raise ValueError(f"Malformed raw bond: {token}")
        first, second = int(match.group(1)), int(match.group(2))
        if first == second or max(first, second) >= len(positions):
            raise ValueError(f"Invalid raw bond indices: {token}")
        molecule.AddBond(first, second, bond_types[match.group(3)])
    molecule = molecule.GetMol()
    conformer = Chem.Conformer(len(positions))
    conformer.Set3D(True)
    for index, coordinates in enumerate(positions):
        conformer.SetAtomPosition(index, coordinates)
    molecule.AddConformer(conformer)
    Chem.SanitizeMol(molecule)
    if len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError("Disconnected raw graph; no fragment deletion permitted")
    Chem.AssignStereochemistryFrom3D(molecule)
    return molecule


def pdbqt_coordinate_change(molecule, pdbqt):
    atom_map = {}
    coordinates = {}
    for line in pdbqt.splitlines():
        if line.startswith("REMARK INDEX MAP "):
            indices = [int(value) for value in line.split()[3:]]
            if len(indices) % 2:
                raise ValueError("Invalid PDBQT index map")
            atom_map.update(zip(indices[::2], indices[1::2]))
        elif line.startswith(("ATOM  ", "HETATM")):
            coordinates[int(line[6:11])] = np.array(
                [float(line[start:start + 8]) for start in (30, 38, 46)]
            )
    changes = []
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        index = atom.GetIdx()
        serial = atom_map.get(index + 1)
        if serial not in coordinates:
            raise ValueError(f"Missing heavy atom in PDBQT index map: {index}")
        expected = np.array(molecule.GetConformer().GetAtomPosition(index))
        changes.append(float(np.max(np.abs(coordinates[serial] - expected))))
    if not changes or not all(math.isfinite(value) for value in changes):
        raise ValueError("Missing or nonfinite heavy-atom coordinate comparison")
    maximum = max(changes)
    if maximum > 0.00051:
        raise ValueError(f"Heavy atoms moved beyond PDBQT rounding: {maximum}")
    return maximum


def prepare_ligand(text, directory):
    molecule = decode_raw(text)
    raw_positions = molecule.GetConformer().GetPositions().copy()
    molecule = Chem.AddHs(molecule, addCoords=True)
    if not np.array_equal(
        raw_positions, molecule.GetConformer().GetPositions()[:len(raw_positions)]
    ):
        raise ValueError("Original coordinates changed during hydrogen addition")
    with Chem.SDWriter(str(directory / "raw_with_h.sdf")) as writer:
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
    ligand = directory / "raw_prepared.pdbqt"
    ligand.write_text(pdbqt, encoding="ascii")
    return molecule, ligand, maximum


def receptor_center(path):
    coordinates = []
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            coordinates.append(
                [float(line[start:start + 8]) for start in (30, 38, 46)]
            )
    if not coordinates or not np.isfinite(coordinates).all():
        raise ValueError("Missing/nonfinite receptor coordinates")
    return np.mean(coordinates, axis=0)


def execute(command, log_path, timeout):
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, errors="replace",
            timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired as error:
        output = error.stdout or b""
        stderr = error.stderr or b""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        log_path.write_text(output + "\nSTDERR:\n" + stderr, encoding="utf-8")
        return {"status": "timeout", "failure_reason": f"Timeout after {timeout}s"}
    log_path.write_text(
        result.stdout + "\nSTDERR:\n" + result.stderr, encoding="utf-8"
    )
    if result.returncode:
        return {
            "status": "engine_error",
            "failure_reason": f"Exit {result.returncode}; see {log_path.name}",
        }
    return {"status": "completed", "stdout": result.stdout}


def summarize(rows):
    groups = {}
    for group in GROUPS:
        subset = [row for row in rows if row["group"] == group]
        paired = [
            row for row in subset
            if row["direct"]["status"] == row["redock"]["status"] == "success"
        ]
        groups[group] = {
            "selected": len(subset),
            "prepared": sum(row["preparation_status"] == "success" for row in subset),
            "direct_success": sum(row["direct"]["status"] == "success" for row in subset),
            "redock_success": sum(row["redock"]["status"] == "success" for row in subset),
            "paired_success": len(paired),
            "paired_mean_direct": statistics.mean(
                row["direct"]["score"] for row in paired
            ) if paired else None,
            "paired_mean_redock": statistics.mean(
                row["redock"]["score"] for row in paired
            ) if paired else None,
            "paired_mean_direct_minus_redock": statistics.mean(
                row["direct_minus_redock"] for row in paired
            ) if paired else None,
            "preparation_failures": dict(Counter(
                row["failure_reason"] for row in subset
                if row["preparation_status"] == "failed"
            )),
        }
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--vina", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pockets", type=int, default=2)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if min(args.pockets, args.cpu, args.timeout) <= 0:
        parser.error("pockets, cpu and timeout must be positive")
    source = args.source_root.resolve(strict=True)
    engine = args.vina.resolve(strict=True)
    engine_version = subprocess.run(
        [str(engine), "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    common = set.intersection(*(
        {path.stem for path in (source / group).glob("*.sdf")} for group in GROUPS
    ))
    selected = sorted(common)[:args.pockets]
    if len(selected) != args.pockets:
        raise ValueError("Insufficient common pocket labels")
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    selection = []
    for group in GROUPS:
        for stem in selected:
            sdf = source / group / (stem + ".sdf")
            text = next(original_texts(sdf))
            receptor = source / "test_pdbqt" / (stem.removesuffix("_gen") + ".pdbqt")
            receptor.resolve(strict=True)
            selection.append({
                "group": group, "pocket_label": stem.removesuffix("_gen"),
                "source_sdf": str(sdf), "source_sdf_sha256": sha256(sdf),
                "record_index": 0, "original_text": text,
                "original_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "receptor": str(receptor), "receptor_sha256": sha256(receptor),
            })
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "engine": str(engine), "engine_sha256": sha256(engine),
        "engine_version": engine_version, "python": sys.version,
        "packages": {name: version(name) for name in ("rdkit", "meeko", "gemmi", "numpy", "scipy")},
        "script_sha256": sha256(Path(__file__)),
        "seed": 42, "exhaustiveness": 16, "num_modes": 10,
        "cpu": args.cpu, "timeout_seconds_per_branch": args.timeout,
        "direct_box": "Vina --autobox; grid support follows input ligand; no coordinate change or optimization",
        "redock_box": "20 Angstrom cube at arithmetic mean of stored receptor atoms",
        "selection": "First N lexically sorted common SDF stems; record index 0",
        "common_pocket_labels": len(common), "selected_per_group": len(selected),
        "ligand_preparation": "Strict raw RCMT graph; RDKit AddHs; Meeko Gasteiger; no repair/relaxation/translation",
        "interpretation": "Protocol pilot on saved selected outputs; not historical QuickVina reproduction or all-attempt generation success",
        "inputs": selection,
    }
    save_json(output / "manifest.json", manifest)
    rows = []
    for item in selection:
        directory = output / item["group"] / item["pocket_label"]
        directory.mkdir(parents=True)
        row = {
            **{key: value for key, value in item.items() if key != "original_text"},
            "preparation_status": "failed",
            "direct": {"status": "not_run"},
            "redock": {"status": "not_run"},
        }
        (directory / "original_text.txt").write_text(item["original_text"] + "\n", encoding="utf-8")
        try:
            molecule, ligand, maximum = prepare_ligand(item["original_text"], directory)
            center = receptor_center(Path(item["receptor"]))
        except (ValueError, RuntimeError) as error:
            row["failure_reason"] = f"{type(error).__name__}: {error}"
            (directory / "preparation_error.txt").write_text(row["failure_reason"], encoding="utf-8")
        else:
            row.update({
                "preparation_status": "success",
                "heavy_coordinate_max_change_angstrom": maximum,
                "prepared_ligand_sha256": sha256(ligand),
                "box_center": center.tolist(), "box_size": [20, 20, 20],
                "heavy_atoms_outside_box": sum(
                    bool(np.any(np.abs(np.array(molecule.GetConformer().GetAtomPosition(atom.GetIdx())) - center) > 10))
                    for atom in molecule.GetAtoms() if atom.GetAtomicNum() > 1
                ),
            })
            commands = vina_commands(
                engine, item["receptor"], ligand, directory, center, args.cpu
            )
            save_json(directory / "commands.json", commands)
            for branch, arguments in commands.items():
                result = execute(arguments, directory / f"{branch}.log", args.timeout)
                if result["status"] == "completed":
                    if branch == "direct":
                        match = re.search(r"Estimated Free Energy of Binding\s*:\s*([-+\d.eE]+)", result["stdout"])
                        if match is None:
                            match = re.search(r"Affinity:\s*([-+\d.eE]+)", result["stdout"])
                    else:
                        docked = directory / "redocked.pdbqt"
                        match = re.search(r"REMARK VINA RESULT:\s*([-+\d.eE]+)", docked.read_text(encoding="ascii")) if docked.is_file() else None
                    if match and math.isfinite(float(match.group(1))):
                        result = {"status": "success", "score": float(match.group(1))}
                    else:
                        result = {"status": "parse_error", "failure_reason": f"No finite score; see {branch}.log"}
                row[branch] = result
            if row["direct"]["status"] == row["redock"]["status"] == "success":
                row["direct_minus_redock"] = row["direct"]["score"] - row["redock"]["score"]
        rows.append(row)
        save_json(directory / "result.json", row)
        save_json(output / "results.json", rows)
        save_json(output / "summary.json", summarize(rows))
        print(f"{item['group']} {item['pocket_label']}: prep={row['preparation_status']} direct={row['direct']['status']} redock={row['redock']['status']}", flush=True)
    save_json(output / "completion.json", {
        "status": "completed", "selected": len(selection), "recorded": len(rows),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "results_sha256": sha256(output / "results.json"),
        "source_files_unchanged": all(
            sha256(Path(item["source_sdf"])) == item["source_sdf_sha256"]
            and sha256(Path(item["receptor"])) == item["receptor_sha256"]
            for item in selection
        ),
    })


if __name__ == "__main__":
    main()
