"""Prepare a fixed QM9 split, then run the 2 backbones x 2 serializations."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from common import read_json, write_json


def load_qm9_config(path):
    path = Path(path).resolve()
    cfg = read_json(path)
    if cfg.get("task") != "qm9":
        raise ValueError("Expected task=qm9")
    for key in ("sdf_path", "split_path", "prepared_dir", "output_dir", "deepspeed"):
        value = Path(cfg[key]).expanduser()
        cfg[key] = str(value.resolve() if value.is_absolute() else (path.parent / value).resolve())
    if cfg.get("data_manifest"):
        value = Path(cfg["data_manifest"]).expanduser()
        cfg["data_manifest"] = str(value.resolve() if value.is_absolute() else (path.parent / value).resolve())
    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("config_qm9.json")))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--model", choices=["all", "qwen2_7b", "qwen35_4b"], default="all")
    parser.add_argument("--representation", choices=["both", "rcmt", "sdf"], default="both")
    args = parser.parse_args()
    if args.prepare_only and args.train_only:
        parser.error("Choose only one stage flag")
    cfg = load_qm9_config(args.config)
    root = Path(__file__).resolve().parent
    if not args.train_only:
        subprocess.run([sys.executable, str(root / "prepare_qm9.py"), "--config",
                        str(Path(args.config).resolve())], check=True)
    if args.prepare_only:
        return
    models = list(cfg["models"]) if args.model == "all" else [args.model]
    reps = cfg["representations"] if args.representation == "both" else [args.representation]
    if not set(reps) <= set(cfg["representations"]):
        parser.error("Representation is not in the preparation configuration")
    if cfg.get("resume_from_checkpoint") and len(models) * len(reps) != 1:
        parser.error("Resume requires exactly one --model and --representation")
    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    # All preparations must have completed before training any arm.
    for name in models:
        if not (Path(cfg["prepared_dir"]) / name / "manifest.json").is_file():
            raise ValueError(f"Incomplete preparation for {name}")
    for name in models:
        for rep in reps:
            run_cfg = dict(cfg, **cfg["models"][name], representation=rep)
            run_cfg["prepared_dir"] = str(Path(cfg["prepared_dir"]) / name)
            run_cfg["output_dir"] = str(Path(cfg["output_dir"]) / name / rep)
            config_path = Path(run_cfg["prepared_dir"]) / f"train_{rep}.json"
            write_json(config_path, run_cfg)
            command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                       f"--nproc_per_node={cfg['nproc_per_node']}", str(root / "train.py"),
                       "--config", str(config_path)]
            print(f"QM9 full SFT: {name}/{rep}", flush=True)
            subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    main()
