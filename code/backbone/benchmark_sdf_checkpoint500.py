"""Isolated throughput checks after the formal checkpoint500 handoff.

Uses the same prepared smoke samples and pretrained initialization per case,
not the formal optimizer state. Each case processes 256 sample presentations.
No benchmark weights are used as formal training initialization.
"""
import json
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    checkpoint = root / "runs_qm9_batch4/qwen35_4b/sdf/checkpoint-500"
    assert json.loads((checkpoint / "trainer_state.json").read_text())["global_step"] == 500
    base = json.loads((root / "smoke/long/config.json").read_text())
    # 64 records are needed so accumulation=2 actually spans two microbatches
    # per rank. Repetition is intentional for throughput-only smoke tests.
    suite = root / "smoke/after500_retry1"
    prepared = suite / "prepared/qwen35_4b"
    shutil.copytree(root / "smoke/long/prepared/qwen35_4b", prepared)
    manifest = json.loads((prepared / "manifest.json").read_text())
    for rep in ("sdf", "rcmt"):
        path = prepared / f"train_{rep}.jsonl"
        lines = path.read_text().splitlines()
        assert len(lines) == 32
        path.write_text("\n".join(lines * 2) + "\n")
        manifest["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest["benchmark_note"] = "Throughput only: 32 original smoke training records repeated twice; 64 records, not 64 unique molecules."
    (prepared / "manifest.json").write_text(json.dumps(manifest, indent=2))
    base["prepared_dir"] = str(prepared.parent)
    for name, batch, accumulation, steps in (
        ("bs4_acc1", 4, 1, 8),
        ("bs4_acc2", 4, 2, 4),
        ("bs8_acc1", 8, 1, 4),
    ):
        if shutil.disk_usage(root).free < 200 * 1024**3:
            raise RuntimeError("Less than 200 GiB free; preserving all existing checkpoints and stopping benchmarks")
        target = suite / name
        target.mkdir(parents=True, exist_ok=False)
        cfg = dict(base, representations=["sdf"],
                   per_device_train_batch_size=batch,
                   gradient_accumulation_steps=accumulation,
                   max_steps=steps, eval_steps=steps, save_steps=steps,
                   save_total_limit=None, resume_from_checkpoint=None,
                   output_dir=str(target / "runs"))
        cfg.pop("stop_after_steps", None)
        cfg.pop("stop_loss", None)
        path = target / "config.json"
        path.write_text(json.dumps(cfg, indent=2))
        print(f"Testing {name}: effective batch={batch*8*accumulation}, steps={steps}, total samples=256", flush=True)
        with (target / "train.log").open("x") as log:
            result = subprocess.run([str(root / ".venv/bin/python"), str(root / "run_qm9.py"),
                                     "--config", str(path), "--train-only",
                                     "--model", "qwen35_4b", "--representation", "sdf"],
                                    cwd=root, stdout=log, stderr=subprocess.STDOUT)
        (target / "exit_code.json").write_text(json.dumps({"exit_code": result.returncode}))
        print(f"{name}: exit={result.returncode}; logs and intermediate outputs retained", flush=True)
        if result.returncode:
            raise RuntimeError(f"Benchmark {name} failed; inspect logs before further GPU work")


if __name__ == "__main__":
    main()
