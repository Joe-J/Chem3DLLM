"""Read-only source comparison and candidate bond reconstruction audit.

Does not modify either source or create a formal training split. Candidate bonds
must recover the source SMILES graph; chirality comes from unchanged coordinates.
"""
import argparse
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDetermineBonds

from common import sha256, write_json
from qm9_serialization import paired_targets


def reconstruct(row):
    mol = Chem.RWMol()
    conf = Chem.Conformer(len(row["atomic_symbols"]))
    for i, (symbol, xyz) in enumerate(zip(row["atomic_symbols"], row["pos"])):
        mol.AddAtom(Chem.Atom(symbol))
        conf.SetAtomPosition(i, xyz)
    mol.AddConformer(conf)
    mol = mol.GetMol()
    rdDetermineBonds.DetermineBonds(mol, charge=0, allowChargedFragments=True)
    reference = Chem.MolFromSmiles(row["smiles"])
    if reference is None:
        raise ValueError("Invalid source SMILES")
    # Original SMILES frequently omit stereochemistry; require exact constitution
    # while deriving stereochemistry from the untouched source 3D coordinates.
    graph = Chem.Mol(mol)
    Chem.RemoveStereochemistry(graph)
    Chem.RemoveStereochemistry(reference)
    actual = Chem.MolToSmiles(Chem.RemoveHs(graph), isomericSmiles=False)
    expected = Chem.MolToSmiles(Chem.RemoveHs(reference), isomericSmiles=False)
    if actual != expected:
        raise ValueError("Reconstructed graph differs from source SMILES")
    paired_targets(mol)
    return mol


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sdf", default="data/qm9/gdb9.sdf")
    p.add_argument("--reference", default="data/qm9_reference/data/train-00000-of-00001-baa918c342229731.parquet")
    p.add_argument("--output", default="data/qm9_reference/reconstruction_audit.json")
    args = p.parse_args()
    RDLogger.DisableLog("rdApp.*")
    rows = pq.read_table(args.reference, columns=["atomic_symbols", "pos", "smiles"]).to_pylist()
    supplier = Chem.SDMolSupplier(args.sdf, removeHs=False, sanitize=False)
    if len(rows) != len(supplier):
        raise ValueError("Source record counts differ")
    categories, eligible, failures = Counter(), [], []
    maximum_delta = 0.0
    for i, (row, original) in enumerate(zip(rows, supplier)):
        if original is None or row["atomic_symbols"] != [a.GetSymbol() for a in original.GetAtoms()]:
            raise ValueError(f"Atom order mismatch at {i}")
        delta = float(np.max(np.abs(np.asarray(row["pos"]) - original.GetConformer().GetPositions())))
        maximum_delta = max(maximum_delta, delta)
        if delta > 0.000051:
            raise ValueError(f"Source coordinate mismatch at {i}: {delta}")
        try:
            reconstruct(row)
            eligible.append(i)
            categories["candidate_pass"] += 1
        except Exception as exc:
            message = str(exc)
            categories[message] += 1
            failures.append({"sdf_index": i, "error": message})
        if (i + 1) % 10000 == 0:
            print(i + 1, "candidate_pass", len(eligible), flush=True)
    write_json(args.output, {
        "total": len(rows), "categories": dict(categories),
        "candidate_indices": eligible, "failures": failures,
        "maximum_coordinate_delta": maximum_delta,
        "sdf_sha256": sha256(args.sdf), "reference_sha256": sha256(args.reference),
        "audit_code_sha256": sha256(__file__),
        "status": "Diagnostic only; no formal split or replacement SDF created."
    })
    print(dict(categories), flush=True)


if __name__ == "__main__":
    main()
