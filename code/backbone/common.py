"""Small, dependency-free helpers shared by the launcher and data preparation."""
import hashlib
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path):
    path = Path(path).resolve()
    cfg = read_json(path)
    for key in ("train_json", "validation_json", "test_json", "data_root",
                "embedding_lmdb", "prepared_dir", "output_dir", "deepspeed"):
        if cfg.get(key):
            p = Path(cfg[key]).expanduser()
            cfg[key] = str(p.resolve() if p.is_absolute() else (path.parent / p).resolve())
    return cfg


def records(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        result = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    else:
        result = read_json(path)
    if not isinstance(result, list) or not result:
        raise ValueError(f"Expected a nonempty list of records: {path}")
    return result


def record_id(row):
    # Require a stable identity across exported train/validation/test files.
    value = row.get("id") or row.get("ligand_sdf")
    if value is None:
        raise ValueError("Each record needs an id or ligand_sdf; array positions are not split IDs.")
    return str(value)
