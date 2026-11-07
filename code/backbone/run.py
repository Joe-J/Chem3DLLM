"""One command: prepare both representations, then launch full SFT sequentially."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from common import load_config, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--representation", choices=["rcmt", "sdf", "both"], default="both")
    args = parser.parse_args()
    if args.prepare_only and args.train_only:
        parser.error("Choose only one of --prepare-only / --train-only")
    cfg = load_config(args.config)
    root = Path(__file__).resolve().parent
    reps = cfg["representations"] if args.representation == "both" else [args.representation]
    if not set(reps) <= set(cfg["representations"]):
        parser.error("Requested representation is not in config.representations")
    if not args.train_only:
        subprocess.run([sys.executable, str(root / "prepare.py"), "--config", str(Path(args.config).resolve())], check=True)
    if args.prepare_only:
        return
    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    for rep in reps:
        run_cfg = dict(cfg, representation=rep)
        run_cfg["output_dir"] = str(Path(cfg["output_dir"]) / rep)
        config_path = Path(cfg["prepared_dir"]) / f"train_{rep}.json"
        write_json(config_path, run_cfg)
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   f"--nproc_per_node={cfg['nproc_per_node']}", str(root / "train.py"),
                   "--config", str(config_path)]
        print("Launching:", " ".join(command), flush=True)
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
