import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np

from run_pose_pilot import save_json, sha256


def distribution(values):
    if not values:
        return {"n": 0, "mean": None, "median": None, "sd": None,
                "q25": None, "q75": None, "min": None, "max": None}
    return {
        "n": len(values), "mean": statistics.mean(values),
        "median": statistics.median(values),
        "sd": statistics.stdev(values) if len(values) > 1 else None,
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
        "min": min(values), "max": max(values),
    }


def pocket_distributions(rows, allowed=None):
    pockets = sorted({
        row["pocket_label"] for row in rows
        if allowed is None or row["pocket_label"] in allowed
    })
    return {
        name: distribution([
            statistics.mean([
                row[field]["score"] if field in ("direct", "redock") else row[field]
                for row in rows if row["pocket_label"] == pocket
            ])
            for pocket in pockets
        ])
        for name, field in (
            ("direct", "direct"), ("redock", "redock"),
            ("difference", "direct_minus_redock"),
        )
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    root = args.run.resolve(strict=True)
    completion = json.loads((root / "completion.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rows = json.loads((root / "results.json").read_text(encoding="utf-8"))
    if completion["status"] != "completed" or len(rows) != len(manifest["inputs"]):
        raise ValueError("Run is incomplete; no completed-run analysis produced")
    if sha256(root / "results.json") != completion["results_sha256"]:
        raise ValueError("Results do not match completion hash")
    if not completion["source_files_unchanged"]:
        raise ValueError("Source-file integrity check failed")
    if (root / "results.csv").exists() or (root / "analysis.json").exists():
        raise FileExistsError("Analysis artifacts already exist; not overwriting")
    groups = sorted({row["group"] for row in rows})
    paired_sets = [
        {
            row["pocket_label"] for row in rows
            if row["group"] == group
            and row["direct"]["status"] == row["redock"]["status"] == "success"
        }
        for group in groups
    ]
    common = set.intersection(*paired_sets)
    summaries = {}
    for group in groups:
        selected = [row for row in rows if row["group"] == group]
        paired = [
            row for row in selected
            if row["direct"]["status"] == row["redock"]["status"] == "success"
        ]
        shared = [row for row in paired if row["pocket_label"] in common]
        summaries[group] = {
            "selected": len(selected),
            "prepared": sum(row["preparation_status"] == "success" for row in selected),
            "direct_success": sum(row["direct"]["status"] == "success" for row in selected),
            "redock_success": sum(row["redock"]["status"] == "success" for row in selected),
            "paired_success": len(paired),
            "paired_success_fraction_selected": len(paired) / len(selected),
            "paired_direct": distribution([row["direct"]["score"] for row in paired]),
            "paired_redock": distribution([row["redock"]["score"] for row in paired]),
            "paired_difference": distribution([row["direct_minus_redock"] for row in paired]),
            "all_group_common_subset_difference": distribution(
                [row["direct_minus_redock"] for row in shared]
            ),
            "paired_pocket_count": len({row["pocket_label"] for row in paired}),
            "pocket_equal_weight": pocket_distributions(paired),
            "all_group_common_pocket_equal_weight": pocket_distributions(
                paired, common
            ),
        }
    analysis = {
        "results_sha256": sha256(root / "results.json"),
        "units": "kcal/mol",
        "difference": manifest.get(
            "difference_description", "direct score-only minus rank-1 redocking"
        ),
        "scope": manifest.get(
            "selection",
            "Fixed saved first candidates on common pocket labels, not historical all-generation-attempt success",
        ),
        "input_kind": manifest.get("input_kind", "raw-text"),
        "structure_stage": manifest.get("structure_stage", "Strict raw original_text"),
        "retry_protocol": manifest.get("retry_protocol"),
        "centering_protocol": manifest.get("centering_protocol"),
        "redock_comparator_protocol": manifest.get("redock_comparator_protocol"),
        "group_comparison_caution": "Group-conditional means use different successfully prepared subsets; no model ranking or training-seed significance claim",
        "all_group_paired_common_pocket_labels": sorted(common),
        "groups": summaries,
    }
    fields = [
        "group", "pocket_label", "record_index", "source_sdf", "input_kind", "preparation_status",
        "direct_status", "direct_score", "redock_status", "redock_score",
        "direct_minus_redock", "heavy_atoms_outside_box", "failure_reason",
        "redock_timeout_seconds", "redock_retry_status",
        "direct_artifact_directory", "redock_artifact_directory",
        "uncentered_direct_score",
        "centering_translation_x", "centering_translation_y", "centering_translation_z",
    ]
    with (root / "results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            errors = [row["failure_reason"]] if "failure_reason" in row else []
            errors.extend(
                row[branch]["failure_reason"] for branch in ("direct", "redock")
                if "failure_reason" in row[branch]
            )
            writer.writerow({
                **{key: row.get(key) for key in fields
                   if key not in {"direct_status", "direct_score", "redock_status", "redock_score", "failure_reason"}},
                "direct_status": row["direct"]["status"],
                "direct_score": row["direct"].get("score"),
                "redock_status": row["redock"]["status"],
                "redock_score": row["redock"].get("score"),
                "failure_reason": "; ".join(errors),
            })
    save_json(root / "analysis.json", analysis)
    for group, summary in summaries.items():
        print(f"{group}: {summary['paired_success']}/{summary['selected']} pairs; "
              f"direct={summary['paired_direct']['mean']}, "
              f"redock={summary['paired_redock']['mean']}, "
              f"difference={summary['paired_difference']['mean']}")
    print(f"Pocket labels paired in all groups: {len(common)}")


if __name__ == "__main__":
    main()
