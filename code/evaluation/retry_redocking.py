import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import ctypes
from datetime import datetime, timezone
from itertools import zip_longest
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from run_pose_pilot import execute, save_json, sha256, vina_commands


def awake_time():
    if sys.platform == "win32":
        ticks = ctypes.c_ulonglong()
        if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks)):
            raise ctypes.WinError()
        return ticks.value / 10_000_000
    return time.monotonic()


def wait_for_parent(parent, wait_hours):
    deadline = awake_time() + wait_hours * 3600
    heartbeat = awake_time()
    while True:
        if (parent / "completion.json").is_file():
            try:
                return json.loads(
                    (parent / "completion.json").read_text(encoding="utf-8")
                )
            except json.JSONDecodeError as error:
                print(f"Parent completion is not fully readable yet: {error}", flush=True)
        now = awake_time()
        if now >= deadline:
            raise TimeoutError("Parent run did not complete within wait-hours of awake time")
        if now - heartbeat >= 900:
            print("Parent is not complete; waiting without interrupting it", flush=True)
            heartbeat = now
        time.sleep(30)


def candidate_directory(root, row):
    return (
        root / row["group"] / row["pocket_label"]
        / f"record_{row['record_index']:03d}"
    )


def timeout_indices(rows):
    return [
        index for index, row in enumerate(rows)
        if row["preparation_status"] == "success"
        and row["redock"]["status"] == "timeout"
    ]


def retry_redock(row, old_directory, directory, engine, cpu, timeout):
    row = deepcopy(row)
    ligand = old_directory / (
        "raw_prepared.pdbqt"
        if row["input_kind"] == "raw-text" else "saved_prepared.pdbqt"
    )
    if sha256(ligand) != row["prepared_ligand_sha256"]:
        raise ValueError(f"Prepared ligand integrity check failed: {ligand}")
    if sha256(Path(row["receptor"])) != row["receptor_sha256"]:
        raise ValueError(f"Receptor integrity check failed: {row['receptor']}")
    directory.mkdir(parents=True, exist_ok=False)
    command = vina_commands(
        engine, row["receptor"], ligand, directory, row["box_center"], cpu
    )["redock"]
    save_json(directory / "commands.json", {"redock": command})
    result = execute(command, directory / "redock.log", timeout)
    if result["status"] == "completed":
        pose = directory / "redocked.pdbqt"
        match = (
            re.search(
                r"REMARK VINA RESULT:\s*([-+\d.eE]+)",
                pose.read_text(encoding="ascii"),
            ) if pose.is_file() else None
        )
        if match and math.isfinite(float(match.group(1))):
            result = {"status": "success", "score": float(match.group(1))}
        else:
            result = {
                "status": "parse_error",
                "failure_reason": "No finite rank-1 score; see redock.log",
            }
    row["redock_before_retry"] = row["redock"]
    row["redock"] = result
    row["redock_timeout_seconds"] = timeout
    row["redock_retry_status"] = result["status"]
    row["redock_artifact_directory"] = str(directory)
    if row["direct"]["status"] == row["redock"]["status"] == "success":
        row["direct_minus_redock"] = row["direct"]["score"] - result["score"]
    if sha256(ligand) != row["prepared_ligand_sha256"]:
        raise ValueError(f"Prepared ligand changed during retry: {ligand}")
    save_json(directory / "result.json", row)
    return row


def progress(context, phase):
    rows = context["rows"]
    save_json(context["root"] / "results.json", rows)
    status = {
        "phase": phase,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "selected": len(rows),
        "retry_selected": len(context["indices"]),
        "retry_finished": context["finished"],
        "paired_success": sum(
            row["direct"]["status"] == row["redock"]["status"] == "success"
            for row in rows
        ),
        "remaining_redock_timeouts": sum(
            row["redock"]["status"] == "timeout" for row in rows
        ),
    }
    save_json(context["root"] / "progress.json", status)
    print(f"{context['kind']}: {json.dumps(status)}", flush=True)


def finish(context, reporter):
    sources = {}
    for row in context["rows"]:
        sources[row["source_sdf"]] = row["source_sdf_sha256"]
        sources[row["receptor"]] = row["receptor_sha256"]
    if not all(sha256(Path(path)) == digest for path, digest in sources.items()):
        raise ValueError("Source-file integrity check failed after retries")
    progress(context, "completed")
    save_json(context["root"] / "completion.json", {
        "status": "completed",
        "selected": len(context["rows"]),
        "recorded": len(context["rows"]),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "results_sha256": sha256(context["root"] / "results.json"),
        "source_files_unchanged": True,
    })
    subprocess.run(
        [sys.executable, str(reporter), "--run", str(context["root"])],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--redock-timeout", type=int, default=900)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--wait-hours", type=float, default=24)
    args = parser.parse_args()
    if min(args.redock_timeout, args.workers, args.cpu, args.wait_hours) <= 0:
        parser.error("Timeout, workers, CPU and wait-hours must be positive")
    parent = args.parent_run.resolve(strict=True)
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    code = output / "code"
    code.mkdir()
    for name in (
        "retry_redocking.py", "run_pose_pilot.py", "summarize_pose_results.py",
        "requirements.lock.txt",
    ):
        shutil.copyfile(Path(__file__).parent / name, code / name)
    queue = {
        "status": "waiting_for_parent",
        "parent_run": str(parent),
        "queued_utc": datetime.now(timezone.utc).isoformat(),
        "redock_timeout_seconds": args.redock_timeout,
        "workers": args.workers,
        "cpu_per_branch": args.cpu,
        "wait_clock": (
            "Windows awake time; excludes sleep and hibernation"
            if sys.platform == "win32" else "time.monotonic"
        ),
        "policy": "Do not stop parent; retry only redocking timeouts after parent completion",
    }
    save_json(output / "queue.json", queue)
    print(json.dumps(queue), flush=True)
    try:
        parent_completion = wait_for_parent(parent, args.wait_hours)
    except TimeoutError as error:
        queue["status"] = "parent_wait_timeout"
        queue["failure_reason"] = str(error)
        save_json(output / "queue.json", queue)
        raise
    if parent_completion["status"] != "completed":
        raise ValueError("Parent completion status is not completed")
    contexts = []
    engine = None
    for kind, analysis_hash in parent_completion["runs"].items():
        old_root = parent / kind.replace("-", "_")
        if sha256(old_root / "analysis.json") != analysis_hash:
            raise ValueError(f"Parent analysis integrity check failed: {kind}")
        old_manifest = json.loads(
            (old_root / "manifest.json").read_text(encoding="utf-8")
        )
        old_completion = json.loads(
            (old_root / "completion.json").read_text(encoding="utf-8")
        )
        if (
            old_completion["status"] != "completed"
            or not old_completion["source_files_unchanged"]
            or sha256(old_root / "results.json") != old_completion["results_sha256"]
        ):
            raise ValueError(f"Parent result integrity check failed: {kind}")
        if args.cpu != old_manifest["cpu_per_branch"]:
            raise ValueError("Retry CPU differs from parent protocol")
        if args.redock_timeout <= old_manifest["timeout_seconds_per_branch"]:
            raise ValueError("Retry timeout must exceed the parent timeout")
        candidate_engine = Path(old_manifest["engine"]).resolve(strict=True)
        if sha256(candidate_engine) != old_manifest["engine_sha256"]:
            raise ValueError("Parent Vina engine integrity check failed")
        if engine is not None and candidate_engine != engine:
            raise ValueError("Parent input modes used different engines")
        engine = candidate_engine
        rows = json.loads((old_root / "results.json").read_text(encoding="utf-8"))
        if len(rows) != len(old_manifest["inputs"]):
            raise ValueError("Parent result count differs from selected inputs")
        for row in rows:
            old_directory = candidate_directory(old_root, row)
            row.update({
                "redock_timeout_seconds": old_manifest["timeout_seconds_per_branch"],
                "redock_retry_status": "not_needed",
                "direct_artifact_directory": str(old_directory),
                "redock_artifact_directory": str(old_directory),
            })
        root = output / kind.replace("-", "_")
        root.mkdir()
        manifest = deepcopy(old_manifest)
        manifest.update({
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "parent_run": str(old_root),
            "parent_results_sha256": old_completion["results_sha256"],
            "parent_manifest_sha256": sha256(old_root / "manifest.json"),
            "parent_code_sha256": old_manifest["code_sha256"],
            "code_sha256": {path.name: sha256(path) for path in code.iterdir()},
            "workers": args.workers,
            "retry_protocol": {
                "original_timeout_seconds": old_manifest["timeout_seconds_per_branch"],
                "redock_retry_timeout_seconds": args.redock_timeout,
                "selection": "Only parent redocking timeouts; no score-based selection",
                "direct_scores": "Retained unchanged from parent",
                "successful_pairs": "Retained unchanged from parent",
            },
        })
        save_json(root / "manifest.json", manifest)
        context = {
            "kind": kind, "root": root, "old_root": old_root,
            "rows": rows, "indices": timeout_indices(rows), "finished": 0,
        }
        contexts.append(context)
        progress(context, "retrying_redocking")
    queue["status"] = "retrying_redocking"
    queue["parent_completion_sha256"] = sha256(parent / "completion.json")
    save_json(output / "queue.json", queue)
    reporter = code / "summarize_pose_results.py"
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {}
        for batch in zip_longest(*(context["indices"] for context in contexts)):
            for context, index in zip(contexts, batch):
                if index is None:
                    continue
                row = context["rows"][index]
                future = pool.submit(
                    retry_redock, row,
                    candidate_directory(context["old_root"], row),
                    candidate_directory(context["root"], row),
                    engine, args.cpu, args.redock_timeout,
                )
                pending[future] = (context, index)
        for context in contexts:
            if not context["indices"]:
                finish(context, reporter)
        for future in as_completed(pending):
            context, index = pending[future]
            context["rows"][index] = future.result()
            context["finished"] += 1
            if context["finished"] == len(context["indices"]):
                finish(context, reporter)
            else:
                progress(context, "retrying_redocking")
    save_json(output / "completion.json", {
        "status": "completed",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "runs": {
            context["kind"]: sha256(context["root"] / "analysis.json")
            for context in contexts
        },
    })
    queue["status"] = "completed"
    save_json(output / "queue.json", queue)


if __name__ == "__main__":
    main()
