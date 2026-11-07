"""Supplementary QM9 coordinate stability and valid uniqueness; no GPU.

HCNOF thresholds and exact valences from public EDM qm9/bond_analyze.py:
https://github.com/ehoogeboom/e3_diffusion_for_molecules/blob/main/qm9/bond_analyze.py
This explicit protocol is not claimed to reproduce unspecified legacy ranges.
Coordinates are read independently of generated bonds/sanitization; invalid
graphs are not silently excluded from geometric stability.
"""
import json
import math
import re
from pathlib import Path
from rdkit import RDLogger
from common import sha256
from evaluate_qm9 import decode, identity

SINGLE = {"HH":74,"CH":109,"HN":101,"HO":96,"FH":92,"CC":154,
          "CN":147,"CO":143,"CF":135,"NN":145,"NO":140,"FN":136,
          "OO":148,"FO":142,"FF":142}
DOUBLE = {"CC":134,"CN":129,"CO":120,"NN":125,"NO":121,"OO":121}
TRIPLE = {"CC":120,"CN":116,"CO":113,"NN":110}
VALENCE = {"H":1,"C":4,"N":3,"O":2,"F":1}


def order(a, b, distance):
    pair = "".join(sorted((a, b)))
    d = distance * 100
    if d >= SINGLE[pair] + 10:
        return 0
    if pair in DOUBLE and d < DOUBLE[pair] + 5:
        if pair in TRIPLE and d < TRIPLE[pair] + 3:
            return 3
        return 2
    return 1


def coordinates(text, representation):
    atoms, positions = [], []
    if representation == "rcmt":
        tokens = text.strip().split(" #", 1)[0].split()
        for token in tokens:
            match = re.fullmatch(r"([A-Z][a-z]?)@([-+]?\d+(?:\.\d+)?),([-+]?\d+(?:\.\d+)?),([-+]?\d+(?:\.\d+)?)", token)
            if match is None:
                raise ValueError("Malformed RCMT atom")
            symbol, *xyz = match.groups()
            atoms.append(symbol)
            positions.append(tuple(map(float, xyz)))
    else:
        lines = text.splitlines()
        if len(lines) < 4 or "V2000" not in lines[3]:
            raise ValueError("Missing V2000 counts")
        n = int(lines[3][:3])
        if n <= 0 or len(lines) < 4+n:
            raise ValueError("Incomplete atom block")
        for line in lines[4:4+n]:
            atoms.append(line[31:34].strip())
            positions.append(tuple(float(line[k:k+10]) for k in (0,10,20)))
    if not atoms or any(a not in VALENCE for a in atoms):
        raise ValueError("Empty or unsupported element list")
    if not all(math.isfinite(v) for xyz in positions for v in xyz):
        raise ValueError("Nonfinite coordinate")
    return atoms, positions


def stability(atoms, xyz):
    inferred = [0] * len(atoms)
    for i in range(len(atoms)):
        for j in range(i):
            bond = order(atoms[i], atoms[j], math.dist(xyz[i], xyz[j]))
            inferred[i] += bond
            inferred[j] += bond
    stable = sum(v == VALENCE[a] for a,v in zip(atoms, inferred))
    return stable, len(atoms), stable == len(atoms)


def evaluate(directory, rep):
    original = json.loads((directory / "evaluation.json").read_text())
    expected = {r["id"]:r for r in original["rows"]}
    predictions = {}
    hashes = {}
    for path in sorted(directory.glob("shard-*.jsonl")):
        digest = sha256(path)
        matching = [v for k,v in original["prediction_sha256"].items()
                    if Path(k).name == path.name]
        assert matching == [digest], path
        hashes[path.name] = digest
        for line in path.read_text().splitlines():
            row = json.loads(line)
            assert row["id"] in expected and row["id"] not in predictions
            predictions[row["id"]] = row
    total = original["summary"]["n_expected"]
    assert len(expected) == len(predictions) == total
    rows, smiles = [], []
    for key, prediction in predictions.items():
        text = prediction["text"]
        row = {"id":key,"valid":False,"geometry_readable":False,
               "stable_atoms":0,"evaluated_atoms":0,"molecule_stable":False}
        try:
            mol = decode(text, rep)
            smiles.append(identity(mol))
            row["valid"] = True
        except Exception:
            pass
        assert row["valid"] == expected[key]["valid"]
        try:
            atoms, xyz = coordinates(text, rep)
            stable, n, whole = stability(atoms, xyz)
            row.update(geometry_readable=True,stable_atoms=stable,
                       evaluated_atoms=n,molecule_stable=whole)
        except Exception as exc:
            row["geometry_failure"] = str(exc)
        rows.append(row)
    n_atoms = sum(r["evaluated_atoms"] for r in rows)
    n_stable = sum(r["stable_atoms"] for r in rows)
    n_mols = sum(r["molecule_stable"] for r in rows)
    summary = {"n_expected":total,"n_geometry_readable":sum(r["geometry_readable"] for r in rows),
               "n_atoms":n_atoms,"n_stable_atoms":n_stable,"n_stable_molecules":n_mols,
               "atom_stability_readable": n_stable/n_atoms if n_atoms else None,
               "molecule_stability_all": n_mols/total,"n_valid":len(smiles),
               "validity":len(smiles)/total,"n_unique_valid":len(set(smiles)),
               "uniqueness_among_valid":len(set(smiles))/len(smiles) if smiles else None,
               "valid_unique_fraction_all":len(set(smiles))/total}
    result = {"summary":summary,"rows":rows,"prediction_sha256":hashes,
              "evaluator_sha256":sha256(__file__),
              "protocol":{"elements":"HCNOF, explicit hydrogens, no added H or relaxation",
                          "bond_lengths_pm":{"single":SINGLE,"double":DOUBLE,"triple":TRIPLE},
                          "margins_pm":[10,5,3],"allowed_valence":VALENCE,
                          "geometry":"atom coordinates independent of generated bond table or RDKit sanitization",
                          "denominators":f"Atom rate over readable geometry atoms; report coverage. Unreadable molecules fail all{total} molecular rate.",
                          "uniqueness":"Canonical isomeric heavy-atom SMILES among valid outputs; not conformer diversity"}}
    path = directory / "stability_uniqueness.json"
    with path.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(directory.name, json.dumps(summary))
    return set(expected)


if __name__ == "__main__":
    RDLogger.DisableLog("rdApp.*")
    root = Path("validation_qm9/qwen35_4b")
    assert evaluate(root/"sdf-step500", "sdf") == evaluate(root/"rcmt-step500", "rcmt")
