"""Guarded checkpoint handoff to enable the user-requested loss stopping rule."""
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from pause_at_checkpoint import process_identity


def main():
    root = Path(__file__).resolve().parent
    os.chdir(root)
    with open("logs/enable_sdf_loss_stop.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pid = 2149800
        identity = process_identity(pid)
        if identity is None or b"torch.distributed.run" not in identity[1] or b"train_sdf.json" not in identity[1]:
            raise RuntimeError("Original SDF torchrun is not live; refusing handoff")
        checkpoint = root / "runs_qm9_batch4/qwen35_4b/sdf/checkpoint-500"
        print("Registered original process identity; awaiting complete checkpoint 500", flush=True)
        polls = 0
        while True:
            if process_identity(pid) != identity:
                raise RuntimeError("Original process exited/changed before checkpoint; no restart")
            with open("logs/sdf1500_batch4_train.log", "rb") as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 65536))
                steps = re.findall(rb"(\d+)/9375", stream.read())
            if steps and int(steps[-1]) > 500:
                state = json.loads((checkpoint / "trainer_state.json").read_text())
                assert state["global_step"] == 500
                required = [checkpoint / "model.safetensors", checkpoint / "scheduler.pt"]
                for rank in range(8):
                    required.extend([
                        checkpoint / f"rng_state_{rank}.pth",
                        checkpoint / f"global_step500/bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt",
                        checkpoint / f"global_step500/zero_pp_rank_{rank}_mp_rank_00_model_states.pt",
                    ])
                assert all(path.is_file() and path.stat().st_size > 0 for path in required)
                if process_identity(pid) != identity:
                    raise RuntimeError("PID changed before signal")
                os.kill(pid, signal.SIGTERM)
                print("Checkpoint verified; terminated old torchrun to reload loss callback. Any unsaved steps after 500 will be replayed.", flush=True)
                break
            if polls % 3 == 0:
                print(f"Waiting; observed step={int(steps[-1]) if steps else 'unknown'}", flush=True)
            polls += 1
            time.sleep(20)
        # The old supervisor must exit before the replacement acquires its lock.
        with open("logs/sdf1500_workflow.lock", "a") as workflow_lock:
            fcntl.flock(workflow_lock, fcntl.LOCK_EX)
            fcntl.flock(workflow_lock, fcntl.LOCK_UN)
        while subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                      "--format=csv,noheader,nounits"], text=True).strip():
            time.sleep(20)
        print("User revised plan: benchmark batch/accumulation after checkpoint500; do not automatically resume formal training.", flush=True)
        subprocess.run([sys.executable, "benchmark_sdf_checkpoint500.py"], check=True)
        print("Benchmarks finished. Checkpoint500 retained; inspect throughput and memory before selecting matched SDF/RCMT settings.", flush=True)


if __name__ == "__main__":
    main()
