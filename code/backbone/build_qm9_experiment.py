"""Build the approved new QM9 experiment, preserving original SDF indices."""
import argparse
from collections import defaultdict
from pathlib import Path
import random

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

from audit_qm9_reference import reconstruct
from common import read_json, sha256, write_json
from prepare_qm9 import validate_split
from qm9_serialization import paired_targets


def grouped_split(groups, sizes, seed):
    """Deterministic shuffled group-level allocation with exact count checks."""
    rng = random.Random(seed)
    remaining = [groups[key] for key in sorted(groups)]
    rng.shuffle(remaining)
    result = {}
    for name, target in sizes.items():
        selected, deferred = [], []
        for group in remaining:
            if len(selected) + len(group) <= target:
                selected.extend(group)
            else:
                deferred.append(group)
        if len(selected) != target:
            raise ValueError(f"Cannot fill {name} exactly without splitting a graph group")
        rng.shuffle(selected)
        result[name], remaining = selected, deferred
    if remaining:
        raise ValueError("Unassigned groups")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-sdf", default="data/qm9/gdb9.sdf")
    p.add_argument("--reference", default="data/qm9_reference/data/train-00000-of-00001-baa918c342229731.parquet")
    p.add_argument("--audit", default="data/qm9_reference/reconstruction_audit_graph.json")
    p.add_argument("--output", default="data/qm9_experiment")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    RDLogger.DisableLog("rdApp.*")
    audit = read_json(args.audit)
    if sha256(args.source_sdf) != audit["sdf_sha256"] or sha256(args.reference) != audit["reference_sha256"]:
        raise ValueError("Audited sources changed")
    if sha256(Path(__file__).with_name("audit_qm9_reference.py")) != audit["audit_code_sha256"]:
        raise ValueError("Reconstruction implementation differs from audited version")
    eligible = set(audit["candidate_indices"])
    if len(eligible) != 124887:
        raise ValueError("Expected exactly the approved 124887 candidates")
    rows = pq.read_table(args.reference, columns=["atomic_symbols", "pos", "smiles"]).to_pylist()
    groups = defaultdict(list)
    for i in sorted(eligible):
        mol = Chem.MolFromSmiles(rows[i]["smiles"])
        Chem.RemoveStereochemistry(mol)
        key = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=False)
        groups[key].append(i)
    sizes = {"train": 100000, "validation": 11887, "test": 13000}
    split = grouped_split(groups, sizes, args.seed)
    validate_split(split, len(rows))
    memberships = {i: name for name, indices in split.items() for i in indices}
    if set(memberships) != eligible:
        raise ValueError("Split does not cover precisely the approved candidates")
    if any(len({memberships[i] for i in group}) != 1 for group in groups.values()):
        raise ValueError("Graph leakage across splits")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    destination = out / "gdb9_reconstructed.sdf"
    count = 0
    with open(args.source_sdf) as source, destination.open("x") as sink:
        record = []
        for line in source:
            record.append(line)
            if line.strip() != "$$$$":
                continue
            if count in eligible:
                mol = reconstruct(rows[count])
                mol.SetProp("_Name", f"gdb_{count + 1}")
                block = Chem.MolToMolBlock(mol, kekulize=False)
                decoded = Chem.MolFromMolBlock(block, removeHs=False, strictParsing=True)
                if decoded is None:
                    raise ValueError(f"Reconstructed SDF does not parse: {count}")
                paired_targets(decoded)
                delta = float(np.max(np.abs(decoded.GetConformer().GetPositions() - np.asarray(rows[count]["pos"]))))
                if delta > 0.000051:
                    raise ValueError(f"Coordinate rounding mismatch: {count}")
                sink.write(block + "\n$$$$\n")
            else:
                # Preserve record slots so indices remain original QM9 indices.
                # These audited failures are excluded from every split.
                sink.write("".join(record))
            record = []
            count += 1
            if count % 10000 == 0:
                print(f"Built {count}/{len(rows)} original record slots", flush=True)
        if record and "".join(record).strip():
            raise ValueError("Unterminated source SDF record")
    if count != len(rows):
        raise ValueError("SDF/reference count mismatch")
    write_json(out / "split_indices.json", split)
    write_json(out / "manifest.json", {
        "experiment": "NEW grouped-split QM9 backbone/representation comparison; not the original paper split",
        "seed": args.seed, "counts": sizes, "eligible_records": len(eligible),
        "unique_constitutional_graphs": len(groups), "excluded_records": len(rows) - len(eligible),
        "group_overlap_across_splits": 0, "original_sdf_index_preserved": True,
        "source_sdf_sha256": sha256(args.source_sdf), "reference_sha256": sha256(args.reference),
        "audit_sha256": sha256(args.audit), "build_code_sha256": sha256(__file__),
        "reconstructed_sdf_sha256": sha256(destination), "split_sha256": sha256(out / "split_indices.json"),
        "coordinate_policy": "Original XYZ atom order/coordinates; both target serializations round to four decimals",
        "excluded_slot_policy": "8998 excluded source records kept verbatim in SDF for index stability, never used for training/validation/test"
    })
    print(f"Completed new dataset and exact grouped split: {out}", flush=True)


if __name__ == "__main__":
    main()
