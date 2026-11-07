"""Run only after formal training has released GPUs; never launches itself."""
import json
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    base = json.loads((root / "smoke/long/config.json").read_text())
    # Matched samples, update count, seed and global batch: the old one-step
    # check includes cold-start costs and cannot establish a throughput gain.
    for name, batch, accumulation in (("baseline", 1, 4), ("candidate", 2, 2)):
        cfg = dict(base, per_device_train_batch_size=batch,
                   gradient_accumulation_steps=accumulation, max_steps=6, eval_steps=6,
                   output_dir=str(root / f"smoke/batch2/{name}/runs"))
        target = root / f"smoke/batch2/{name}/config.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x") as stream:
            json.dump(cfg, stream, indent=2)
        print(f"Matched throughput check: {name}, microbatch={batch}, accumulation={accumulation}", flush=True)
        subprocess.run([sys.executable, "run_qm9.py", "--config", str(target),
                        "--train-only", "--model", "qwen35_4b"], cwd=root, check=True)


if __name__ == "__main__":
    main()
