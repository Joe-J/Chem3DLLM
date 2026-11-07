"""Wait for the approved pause, benchmark batch 2, then evaluate validation.

No training budget or test split is changed by this post-pause workflow.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from pause_at_checkpoint import process_identity


ROOT = Path(__file__).resolve().parent


def wait_for_release():
    identity = process_identity(613727)
    if identity is None or b"train_rcmt.json" not in identity[1]:
        raise RuntimeError("Expected running RCMT process not found at registration")
    print("Registered against current RCMT process; waiting for checkpoint pause", flush=True)
    while process_identity(613727) == identity:
        time.sleep(20)
    checkpoint = ROOT / "runs_qm9/qwen35_4b/rcmt/checkpoint-1500"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    if state["global_step"] != 1500 or not (checkpoint / "model.safetensors").is_file():
        raise RuntimeError("Missing target checkpoint; refusing generation")
    wait_for_gpu_idle()
    return checkpoint


def wait_for_gpu_idle():
    while True:
        result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid",
                                 "--format=csv,noheader,nounits"],
                                check=True, capture_output=True, text=True)
        if not result.stdout.strip():
            return
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--representation", choices=["rcmt", "sdf"], default="rcmt")
    parser.add_argument("--wait-pid", type=int)
    parser.add_argument("--checkpoint", help="Explicit existing RCMT checkpoint for diagnostic evaluation")
    parser.add_argument("--skip-benchmark", action="store_true",
                        help="Evaluate another saved checkpoint without repeating the batch benchmark")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.wait_pid:
        identity = process_identity(args.wait_pid)
        if identity is not None:
            if not any(name in identity[1] for name in (b"benchmark_sdf_checkpoint500.py", b"run_rcmt500_matched.sh")):
                raise RuntimeError("Unexpected benchmark process identity")
            while process_identity(args.wait_pid) == identity:
                time.sleep(20)
    with open("logs/after_checkpoint1500.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.checkpoint:
            checkpoint = Path(args.checkpoint).resolve()
            expected = ROOT / ("runs_qm9/qwen35_4b/rcmt" if args.representation == "rcmt" else "runs_qm9_batch4/qwen35_4b/sdf")
            allowed = {expected}
            if args.representation == "rcmt":
                allowed.add(ROOT / "runs_qm9_rcmt500/qwen35_4b/rcmt")
                if checkpoint == ROOT / "evaluation_checkpoints/rcmt-step200":
                    allowed.add(checkpoint.parent)
            if checkpoint.parent not in allowed:
                raise ValueError("Explicit checkpoint must belong to this RCMT run")
            if not (checkpoint / "model.safetensors").is_file():
                raise ValueError("Missing model weights")
            wait_for_gpu_idle()
        else:
            checkpoint = wait_for_release()
        checkpoint_step = json.loads((checkpoint / "trainer_state.json").read_text())["global_step"]
        print(f"Diagnostic checkpoint step={checkpoint_step}; never relabel as step 1500", flush=True)
        if not args.skip_benchmark:
            print("GPUs released; testing batch 2 / accumulation 2 on both long-sample arms", flush=True)
            with open("logs/batch2_benchmark.log", "x") as log:
                result = subprocess.run([sys.executable, "benchmark_batch2.py"],
                                        stdout=log, stderr=subprocess.STDOUT)
            print(f"Batch benchmark exit={result.returncode}; adoption requires inspecting timings/memory", flush=True)
        wait_for_gpu_idle()
        output = ROOT / f"validation_qm9/qwen35_4b/{args.representation}-step{checkpoint_step}"
        output.mkdir(parents=True, exist_ok=False)
        prepared = ROOT / "prepared_qm9/qwen35_4b"
        processes, logs, predictions = [], [], []
        try:
            for rank in range(8):
                prediction = output / f"shard-{rank}.jsonl"
                predictions.append(str(prediction))
                log = (output / f"shard-{rank}.log").open("x")
                logs.append(log)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank))
                command = [sys.executable, "predict.py", "--checkpoint", str(checkpoint),
                           "--prepared", str(prepared), "--representation", args.representation,
                           "--split", "validation", "--limit", "500", "--output", str(prediction),
                           "--shard-index", str(rank), "--num-shards", "8",
                           "--seed", "42", "--max-new-tokens", "8192"]
                processes.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
            print("Eight generation shards launched on fixed 500-molecule validation subset", flush=True)
            codes = [process.wait() for process in processes]
            if any(codes):
                raise RuntimeError(f"Generation failed: {codes}; partial files retained")
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                process.wait()
            for log in logs:
                log.close()
        subprocess.run([sys.executable, "evaluate_qm9.py", "--prepared", str(prepared),
                        "--representation", args.representation, "--split", "validation", "--limit", "500",
                        "--output", str(output / "evaluation.json"),
                        "--predictions", *predictions], check=True)
        summary = json.loads((output / "evaluation.json").read_text())["summary"]
        if summary["n_expected"] != 500 or summary["n_received"] != 500:
            raise RuntimeError("Incomplete validation coverage")
        print(f"{args.representation} step{checkpoint_step} validation complete; not a final test-set result.", flush=True)


if __name__ == "__main__":
    main()
