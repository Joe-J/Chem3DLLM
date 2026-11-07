import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from rdkit import rdBase

from run_pose_pilot import GROUPS, decode_raw, original_texts, save_json, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.source_root.resolve(strict=True)
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = []
    rows = []
    for group in GROUPS:
        for path in sorted((source / group).glob("*.sdf")):
            sources.append({"path": str(path), "sha256": sha256(path)})
            for index, text in enumerate(original_texts(path)):
                row = {
                    "group": group, "source_sdf": str(path), "record_index": index,
                    "pocket_label": path.stem.removesuffix("_gen"),
                    "status": "failed",
                }
                with rdBase.BlockLogs():
                    try:
                        molecule = decode_raw(text)
                    except (ValueError, RuntimeError) as error:
                        row["failure_reason"] = f"{type(error).__name__}: {error}"
                    else:
                        row["status"] = "raw_graph_decoded"
                        row["atoms"] = molecule.GetNumAtoms()
                        row["heavy_atoms"] = molecule.GetNumHeavyAtoms()
                        positions = molecule.GetConformer().GetPositions()
                        row["coordinate_span_angstrom"] = (
                            positions.max(axis=0) - positions.min(axis=0)
                        ).tolist()
                rows.append(row)
    summary = {}
    for group in GROUPS:
        subset = [row for row in rows if row["group"] == group]
        summary[group] = {
            "saved_records": len(subset),
            "raw_graph_decoded": sum(row["status"] == "raw_graph_decoded" for row in subset),
            "failures": dict(Counter(
                row["failure_reason"] for row in subset if row["status"] == "failed"
            )),
        }
    save_json(output / "records.json", rows)
    save_json(output / "summary.json", summary)
    save_json(output / "manifest.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": sha256(Path(__file__)),
        "decoder_script_sha256": sha256(Path(__file__).with_name("run_pose_pilot.py")),
        "rdkit_version": version("rdkit"),
        "scope": "All original_text records in the five saved-output groups; strict graph decoding only, not Meeko/Vina success or historical all-attempt generation validity",
        "source_files": sources,
    })
    save_json(output / "completion.json", {
        "status": "completed", "saved_records": len(rows),
        "source_files": len(sources),
        "source_files_unchanged": all(
            sha256(Path(item["path"])) == item["sha256"] for item in sources
        ),
    })
    for group, result in summary.items():
        print(f"{group}: {result['raw_graph_decoded']}/{result['saved_records']} strict raw graphs decoded")


if __name__ == "__main__":
    main()
