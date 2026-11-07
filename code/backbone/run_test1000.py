"""User-approved paired test subset, fixed before generation; no training."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import sha256
from evaluation_selection import select_rows

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "test1000_qm9/qwen35_4b"
CHECKPOINTS = {
    "rcmt": ROOT / "runs_qm9_rcmt500/qwen35_4b/rcmt/checkpoint-500",
    "sdf": ROOT / "runs_qm9_batch4/qwen35_4b/sdf/checkpoint-500",
}


def prepare():
    prepared = ROOT / "prepared_qm9/qwen35_4b"
    manifest = json.loads((prepared / "manifest.json").read_text())
    selected, hashes = {}, {}
    for rep, checkpoint in CHECKPOINTS.items():
        path = prepared / f"test_{rep}.jsonl"
        assert sha256(path) == manifest["files"][path.name]
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == 13000
        selected[rep] = [{"id":r["id"],"sdf_index":r["sdf_index"]}
                         for r in select_rows(rows, "test", 1000)]
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        assert state["global_step"] == 500
        hashes[rep] = sha256(checkpoint / "model.safetensors")
    assert selected["rcmt"] == selected["sdf"]
    OUT.mkdir(parents=True, exist_ok=False)
    selection = {"source_split":"test","source_size":13000,"sample_size":1000,
                 "selection":"qm9-test-42 SHA256 ID ranking, fixed before generation",
                 "prepared_manifest_sha256":sha256(prepared / "manifest.json"),
                 "checkpoint_weight_sha256":hashes,"molecules":selected["rcmt"]}
    (OUT / "selection.json").write_text(json.dumps(selection, indent=2))
    print("Frozen identical 1000 test IDs for both representations", flush=True)
    return prepared, selection


def main():
    os.chdir(ROOT)
    with open("logs/test1000.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if subprocess.check_output(["nvidia-smi","--query-compute-apps=pid",
                                    "--format=csv,noheader"], text=True).strip():
            raise RuntimeError("GPUs occupied; refusing competing generation")
        prepared, selection = prepare()
        for rep, checkpoint in CHECKPOINTS.items():
            output = OUT / f"{rep}-step500"
            output.mkdir()
            started = time.time()
            children, streams, predictions = [], [], []
            try:
                for rank in range(8):
                    prediction = output / f"shard-{rank}.jsonl"
                    predictions.append(prediction)
                    stream = (output / f"shard-{rank}.log").open("x")
                    streams.append(stream)
                    children.append(subprocess.Popen([
                        sys.executable, "predict.py", "--checkpoint",str(checkpoint),
                        "--prepared",str(prepared),"--representation",rep,
                        "--split","test","--limit","1000","--seed","42",
                        "--max-new-tokens","8192","--shard-index",str(rank),
                        "--num-shards","8","--output",str(prediction)],
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank)),
                        stdout=stream,stderr=subprocess.STDOUT))
                print(f"{rep}: launched eight generation shards", flush=True)
                codes = [p.wait() for p in children]
                if any(codes):
                    raise RuntimeError(f"{rep} generation failed: {codes}; partial outputs retained")
            finally:
                for p in children:
                    if p.poll() is None:
                        p.terminate()
                for p in children:
                    p.wait()
                for stream in streams:
                    stream.close()
            generation_seconds = time.time() - started
            for rank, path in enumerate(predictions):
                meta = json.loads(Path(str(path)+".meta.json").read_text())
                assert meta["prediction_sha256"] == sha256(path)
                assert meta["split"] == "test" and meta["limit"] == 1000
                assert meta["shard_index"] == rank and meta["num_shards"] == 8
                assert meta["checkpoint"] == str(checkpoint)
                assert meta["seed"] == 42 and meta["max_new_tokens"] == 8192 and not meta["do_sample"]
            subprocess.run([sys.executable,"evaluate_qm9.py","--prepared",str(prepared),
                            "--representation",rep,"--split","test","--limit","1000",
                            "--predictions",*map(str,predictions),"--output",str(output/"evaluation.json")],check=True)
            result = json.loads((output/"evaluation.json").read_text())
            assert result["summary"]["n_received"] == result["summary"]["n_expected"] == 1000
            assert {r["id"] for r in result["rows"]} == {r["id"] for r in selection["molecules"]}
            from rdkit import RDLogger
            from evaluate_local_stability import evaluate
            RDLogger.DisableLog("rdApp.*")
            evaluate(output, rep)
            (output/"timing.json").write_text(json.dumps({"generation_wall_seconds":generation_seconds,
                                                        "generation_and_evaluation_wall_seconds":time.time()-started},indent=2))
            print(f"{rep}: test1000 evaluation complete",flush=True)


if __name__ == "__main__":
    main()
