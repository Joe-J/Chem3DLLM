"""Save-point guarded batch-4 test, then resume the approved SDF budget."""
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

ROOT = Path(__file__).resolve().parent


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)


def gpu_idle():
    while subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"
    ], text=True).strip():
        time.sleep(20)


def main():
    os.chdir(ROOT)
    with open("logs/sdf_batch4_transition.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pid = 2120595
        identity = process_identity(pid)
        if identity is None or b"torch.distributed.run" not in identity[1] or b"train_sdf.json" not in identity[1]:
            raise RuntimeError("Expected original SDF training process is absent")
        checkpoint = ROOT / "runs_qm9/qwen35_4b/sdf/checkpoint-500"
        print("Waiting for complete checkpoint-500 and subsequent step; no early termination", flush=True)
        while True:
            if process_identity(pid) != identity:
                raise RuntimeError("Original training exited/changed before handoff; no automatic restart")
            with open("logs/sdf1500_train.log", "rb") as stream:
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
                assert all(p.is_file() and p.stat().st_size for p in required)
                if process_identity(pid) != identity:
                    raise RuntimeError("Process identity changed before signal")
                os.kill(pid, signal.SIGTERM)
                print("Checkpoint 500 verified; stopped old torchrun. Later unsaved work will be replayed.", flush=True)
                break
            time.sleep(20)
        gpu_idle()
        base = json.loads((ROOT / "smoke/long/config.json").read_text())
        base.update(per_device_train_batch_size=4, gradient_accumulation_steps=1,
                    representations=["sdf"], max_steps=6, eval_steps=6,
                    output_dir=str(ROOT / "smoke/batch4/runs"))
        test_config = ROOT / "smoke/batch4/config.json"
        write_new(test_config, base)
        with open("logs/sdf_batch4_test.log", "x") as log:
            result = subprocess.run([sys.executable, "run_qm9.py", "--config", str(test_config),
                                     "--train-only", "--model", "qwen35_4b", "--representation", "sdf"],
                                    stdout=log, stderr=subprocess.STDOUT)
        gpu_idle()
        use_four = False
        if result.returncode == 0:
            metrics = json.loads((ROOT / "smoke/batch4/runs/qwen35_4b/sdf/train_results.json").read_text())
            baseline = json.loads((ROOT / "smoke/batch2/candidate/runs/qwen35_4b/sdf/train_results.json").read_text())
            use_four = metrics["train_runtime"] < baseline["train_runtime"]
        cfg = json.loads((ROOT / "config_sdf1500.json").read_text())
        cfg.update(resume_from_checkpoint=str(checkpoint),
                   per_device_train_batch_size=4 if use_four else 2,
                   gradient_accumulation_steps=1 if use_four else 2)
        resume_config = ROOT / "config_sdf_resume500.json"
        write_new(resume_config, cfg)
        print(f"Benchmark exit={result.returncode}; resume step 500 with microbatch={cfg['per_device_train_batch_size']}, stop=1500; LR horizon unchanged", flush=True)
        env = dict(os.environ, SDF_TRAIN_CONFIG=str(resume_config),
                   SDF_TRAIN_LOG="logs/sdf1500_resumed_train.log")
        # Wait until the old workflow has released its lock, then launch the new one.
        with open("logs/sdf1500_workflow.lock", "a") as old_lock:
            fcntl.flock(old_lock, fcntl.LOCK_EX)
            fcntl.flock(old_lock, fcntl.LOCK_UN)
        with open("logs/sdf1500_resumed_workflow.log", "x") as log:
            subprocess.run(["bash", "run_sdf1500_workflow.sh"], env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
