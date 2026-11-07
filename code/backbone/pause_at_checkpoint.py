"""Pause the existing torchrun only after a completed target checkpoint.

The next training progress step proves the previous save callback returned.
Never signals a recycled PID, and never treats an incomplete checkpoint as safe.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import time


def process_identity(pid):
    root = Path(f"/proc/{pid}")
    try:
        stat = (root / "stat").read_text().split(") ", 1)[1].split()
        return stat[19], (root / "cmdline").read_bytes()
    except FileNotFoundError:
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pid", type=int, required=True)
    p.add_argument("--step", type=int, default=1500)
    args = p.parse_args()
    with open("logs/pause_at_checkpoint.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = process_identity(args.pid)
        if identity is None or b"torch.distributed.run" not in identity[1] or b"train_rcmt.json" not in identity[1]:
            raise RuntimeError("Target is not the expected live RCMT torchrun")
        print(f"Watching torchrun PID {args.pid}; pause after checkpoint {args.step}", flush=True)
        checkpoint = Path(f"runs_qm9/qwen35_4b/rcmt/checkpoint-{args.step}")
        while True:
            if process_identity(args.pid) != identity:
                raise RuntimeError("Original training process exited/changed; no signal sent")
            with open("logs/qwen35_formal.log", "rb") as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 65536))
                progress = re.findall(rb"(\d+)/9375", stream.read())
            if progress and int(progress[-1]) > args.step:
                state = json.loads((checkpoint / "trainer_state.json").read_text())
                if state["global_step"] != args.step:
                    raise RuntimeError("Wrong checkpoint step")
                required = [checkpoint / "model.safetensors", checkpoint / "scheduler.pt"]
                for rank in range(8):
                    required.extend([
                        checkpoint / f"rng_state_{rank}.pth",
                        checkpoint / f"global_step{args.step}/bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt",
                        checkpoint / f"global_step{args.step}/zero_pp_rank_{rank}_mp_rank_00_model_states.pt",
                    ])
                if not all(path.is_file() and path.stat().st_size > 0 for path in required):
                    raise RuntimeError("Incomplete checkpoint inventory; no signal sent")
                if process_identity(args.pid) != identity:
                    raise RuntimeError("Target changed; no signal sent")
                os.kill(args.pid, signal.SIGTERM)
                print(f"Sent SIGTERM to torchrun {args.pid} after complete checkpoint {args.step}; any later steps are intentionally discarded", flush=True)
                return
            time.sleep(20)


if __name__ == "__main__":
    main()
