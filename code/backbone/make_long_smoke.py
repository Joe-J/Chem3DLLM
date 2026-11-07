"""Select shared real samples including every arm's longest train/val sequences."""
import argparse
import heapq
import json
from pathlib import Path

from common import read_json, sha256, write_json
from run_qm9 import load_qm9_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config_qm9.json")
    p.add_argument("--output", default="smoke/long")
    args = p.parse_args()
    cfg = load_qm9_config(args.config)
    selected, longest = {}, {}
    for split, size in (("train", 32), ("validation", 8), ("test", 8)):
        union, fillers = set(), []
        k = 4 if split == "train" else 2
        for name in cfg["models"]:
            root = Path(cfg["prepared_dir"]) / name
            manifest = read_json(root / "manifest.json")
            for rep in cfg["representations"]:
                filename = f"{split}_{rep}.jsonl"
                path = root / filename
                if sha256(path) != manifest["files"][filename]:
                    raise ValueError(f"Prepared data changed: {path}")
                top = []
                with path.open() as stream:
                    for line in stream:
                        row = json.loads(line)
                        item = (len(row["input_ids"]), row["sdf_index"])
                        heapq.heappush(top, item)
                        if len(top) > k:
                            heapq.heappop(top)
                        if len(fillers) < size:
                            fillers.append(row["sdf_index"])
                union.update(i for _, i in top)
                longest[f"{name}/{rep}/{split}"] = sorted(top, reverse=True)
        for index in fillers:
            if len(union) >= size:
                break
            union.add(index)
        if len(union) != size:
            raise ValueError(f"Expected shared {split} subset size {size}, got {len(union)}")
        selected[split] = sorted(union)
    out = Path(args.output).resolve()
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    write_json(out / "split.json", selected)
    write_json(out / "longest.json", longest)
    cfg.pop("data_manifest", None)  # This diagnostic uses its OWN explicit subset.
    cfg.update(split_path=str(out / "split.json"), prepared_dir=str(out / "prepared"),
               output_dir=str(out / "runs"), max_steps=1, warmup_steps=0,
               save_strategy="no", save_steps=100, eval_steps=1, logging_steps=1,
               resume_from_checkpoint=None)
    write_json(out / "config.json", cfg)
    print(json.dumps(longest, indent=2))


if __name__ == "__main__":
    main()
