"""Evaluate one generated conformer per fixed QM9 test molecule.

Rates use the entire expected test set; missing or malformed outputs are failures.
RMSD uses heavy atoms, rigid alignment without reflection, and symmetry matching.
No force-field optimization is applied to reference or generated coordinates.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolAlign

from common import read_json, sha256, write_json
from qm9_serialization import compact_text_to_mol
from evaluation_selection import select_rows


def decode(text, representation):
    if representation == "rcmt":
        mol = compact_text_to_mol(text)
    else:
        blocks = text.split("$$$$")
        if len(blocks) != 2 or blocks[1].strip():
            raise ValueError("Expected one complete SDF with terminator")
        mol = Chem.MolFromMolBlock(blocks[0], removeHs=False, strictParsing=True)
    if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumConformers() != 1:
        raise ValueError("Invalid molecular structure")
    if not np.isfinite(mol.GetConformer().GetPositions()).all():
        raise ValueError("Nonfinite coordinates")
    Chem.SanitizeMol(mol)
    Chem.AssignStereochemistryFrom3D(mol)
    return mol


def identity(mol):
    return Chem.MolToSmiles(Chem.RemoveHs(Chem.Mol(mol)), isomericSmiles=True)


def score(text, representation, reference, max_matches=100000):
    result = {"valid": False, "identity_preserved": False,
              "heavy_atom_aligned_symmetry_rmsd": None}
    try:
        mol = decode(text, representation)
        result["valid"] = True
        result["identity_preserved"] = identity(mol) == identity(reference)
        if not result["identity_preserved"]:
            result["failure"] = "molecular_identity_mismatch"
            return result
        probe, ref = Chem.RemoveHs(mol), Chem.RemoveHs(Chem.Mol(reference))
        # Enumerate chirality-preserving graph isomorphisms. Reject a capped
        # enumeration rather than reporting a potentially nonminimal RMSD.
        matches = probe.GetSubstructMatches(ref, uniquify=False, useChirality=True,
                                            maxMatches=max_matches + 1)
        if len(matches) > max_matches:
            raise ValueError("Symmetry match cap exceeded")
        if not matches:
            raise ValueError("No stereochemistry-preserving atom mapping")
        maps = [[(probe_idx, ref_idx) for ref_idx, probe_idx in enumerate(match)]
                for match in matches]
        rmsd = rdMolAlign.GetBestRMS(probe, ref, map=maps,
                                    symmetrizeConjugatedTerminalGroups=False)
        result["heavy_atom_aligned_symmetry_rmsd"] = float(rmsd)
    except Exception as exc:
        result["failure"] = f"{type(exc).__name__}: {exc}"
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepared", required=True)
    p.add_argument("--predictions", nargs="+", required=True)
    p.add_argument("--representation", choices=["rcmt", "sdf"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--split", choices=["test", "validation"], default="test")
    p.add_argument("--limit", type=int, help="Fixed hash-ranked subset; test supports approved limit1000")
    args = p.parse_args()
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    root = Path(args.prepared)
    manifest = read_json(root / "manifest.json")
    filename = f"{args.split}_{args.representation}.jsonl"
    if sha256(root / filename) != manifest["files"][filename]:
        raise ValueError("Prepared test data changed")
    cfg = manifest["config"]
    if sha256(cfg["sdf_path"]) != manifest["source_sha256"]["sdf"]:
        raise ValueError("Reference SDF changed")
    expected = [json.loads(line) for line in (root / filename).read_text().splitlines()]
    expected = select_rows(expected, args.split, args.limit)
    expected_ids = {row["id"] for row in expected}
    if len(expected_ids) != len(expected):
        raise ValueError("Duplicate expected IDs")
    predictions = {}
    for path in args.predictions:
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            if row["id"] not in expected_ids or row["id"] in predictions:
                raise ValueError(f"Unexpected/duplicate prediction ID: {row['id']}")
            predictions[row["id"]] = row
    supplier = Chem.SDMolSupplier(cfg["sdf_path"], removeHs=False)
    rows = []
    for row in expected:
        ref = supplier[row["sdf_index"]]
        if ref is None:
            raise ValueError(f"Invalid reference: {row['id']}")
        Chem.AssignStereochemistryFrom3D(ref)
        prediction = predictions.get(row["id"])
        if prediction is None:
            scored = {"valid": False, "identity_preserved": False,
                      "heavy_atom_aligned_symmetry_rmsd": None, "failure": "missing_prediction"}
        else:
            scored = score(prediction["text"], args.representation, ref)
        scored.update(id=row["id"], sdf_index=row["sdf_index"],
                      finished_with_eos=bool(prediction and prediction.get("finished_with_eos")))
        rows.append(scored)
    values = [r["heavy_atom_aligned_symmetry_rmsd"] for r in rows
              if r["heavy_atom_aligned_symmetry_rmsd"] is not None]
    n = len(rows)
    summary = {"n_expected": n, "n_received": len(predictions), "n_rmsd": len(values),
               "validity": sum(r["valid"] for r in rows) / n,
               "identity_preservation": sum(r["identity_preserved"] for r in rows) / n,
               "eos_completion": sum(r["finished_with_eos"] for r in rows) / n,
               "rmsd_mean": float(np.mean(values)) if values else None,
               "rmsd_median": float(np.median(values)) if values else None}
    for cutoff in (0.5, 1.0, 2.0):
        summary[f"fraction_all_{args.split}_rmsd_le_{cutoff}A"] = sum(v <= cutoff for v in values) / n
    write_json(out, {"summary": summary, "rows": rows,
                    "split": args.split, "limit": args.limit,
                    "selection": f"qm9-{args.split}-42 SHA256 ID ranking" if args.limit else "full split",
                    "protocol": "one conformer; heavy atoms; chirality-preserving symmetry; rigid alignment; no reflection or relaxation; RMSD conditional on identity match",
                    "manifest_sha256": sha256(root / "manifest.json"),
                    "prediction_sha256": {p: sha256(p) for p in args.predictions},
                    "evaluator_sha256": sha256(__file__)})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
