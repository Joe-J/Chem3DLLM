"""Import existing Chem3DLLM records; pair RCMT/SDF and cache real ESM features.

Never invent RCMT, silently truncate molecules, or substitute random features.
LMDB inputs must be trusted local experiment artifacts (gzip/pickle format).
"""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import pickle

import numpy as np
from transformers import AutoTokenizer

from common import load_config, record_id, records, sha256, write_json


class CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            import torch
            return lambda value: torch.load(io.BytesIO(value), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


def array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


class FeatureReader:
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = Path(cfg["data_root"])
        self.envs = {}
        self.encoder = None

    def path(self, value):
        p = Path(value)
        return p if p.is_absolute() else self.root / p

    def get(self, row):
        if row.get("protein_embedding_file"):
            emb = np.load(self.path(row["protein_embedding_file"]), allow_pickle=False)
            if not row.get("protein_mask_file"):
                raise ValueError("NPY features require protein_mask_file with an explicit mask convention")
            mask = np.load(self.path(row["protein_mask_file"]), allow_pickle=False)
            source = {"type": "npy", "path": str(self.path(row["protein_embedding_file"])),
                      "sha256": sha256(self.path(row["protein_embedding_file"]))}
        elif row.get("embedding_lmdb") or self.cfg.get("embedding_lmdb"):
            import lmdb
            path = str(self.path(row.get("embedding_lmdb") or self.cfg["embedding_lmdb"]))
            if "embedding_index" not in row:
                raise ValueError("LMDB needs the ORIGINAL embedding_index, not the shuffled row index.")
            if path not in self.envs:
                self.envs[path] = lmdb.open(path, subdir=Path(path).is_dir(), readonly=True,
                                           lock=False, readahead=False)
            with self.envs[path].begin() as txn:
                value = txn.get(int(row["embedding_index"]).to_bytes(4, "big"))
            if value is None:
                raise ValueError(f"Missing LMDB key: {row['embedding_index']}")
            item = CPUUnpickler(io.BytesIO(gzip.decompress(value))).load()
            emb, mask = array(item["padded_embedding"]), array(item["mask"])
            source = {"type": "lmdb", "path": path, "index": row["embedding_index"],
                      "record_sha256": hashlib.sha256(value).hexdigest()}
        elif row.get("pocket_pdb") and row.get("ligand_sdf"):
            from protein_encoder import ESMEncoder
            if self.encoder is None:
                self.encoder = ESMEncoder(**self.cfg["encoder"])
            emb = self.encoder.encode(self.path(row["pocket_pdb"]), self.path(row["ligand_sdf"]))
            mask = np.ones(len(emb), dtype=bool)
            source = {"type": "esm_if1", "settings": self.cfg["encoder"],
                      "pdb_sha256": sha256(self.path(row["pocket_pdb"])),
                      "sdf_sha256": sha256(self.path(row["ligand_sdf"]))}
        else:
            raise ValueError("Missing real protein features or pocket_pdb + ligand_sdf.")
        emb, mask = array(emb), array(mask).astype(bool).reshape(-1)
        if emb.ndim != 2 or emb.shape != (len(mask), self.cfg["protein_dim"]):
            raise ValueError(f"Expected [residues,{self.cfg['protein_dim']}] and matching mask, got {emb.shape}")
        # Existing caches may use either valid-mask or padding-mask conventions.
        if source["type"] != "esm_if1" and self.cfg["mask_true_means"] == "padding":
            mask = ~mask
        elif self.cfg["mask_true_means"] not in ("valid", "padding"):
            raise ValueError("mask_true_means must be valid or padding")
        emb = emb[mask]
        if not len(emb) or not np.isfinite(emb).all():
            raise ValueError("Empty/nonfinite protein features after masking")
        return emb.astype(np.float32), source


def target(row, rep, cfg):
    if rep == "rcmt":
        result = row.get("rcmt")
        if result is None and cfg.get("existing_output_format") == "rcmt":
            result = row.get("output")
        if not isinstance(result, str) or not result.strip():
            raise ValueError("Supply the original RCMT in rcmt/output; no replacement serialization is invented.")
        return result
    if isinstance(row.get("raw_sdf"), str) and row["raw_sdf"].strip():
        result = row["raw_sdf"]
    elif row.get("ligand_sdf"):
        p = Path(row["ligand_sdf"])
        if not p.is_absolute():
            p = Path(cfg["data_root"]) / p
        result = p.read_text(encoding="utf-8")
    elif cfg.get("existing_output_format") == "sdf":
        result = row.get("output", "")
    else:
        raise ValueError("raw SDF arm requires raw_sdf or the matching ligand_sdf file")
    if "M  END" not in result or result.count("$$$$") > 1:
        raise ValueError("Expected exactly one complete molecular SDF record")
    return result if "$$$$" in result else result.rstrip("\n") + "\n$$$$\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    cfg = load_config(parser.parse_args().config)
    out = Path(cfg["prepared_dir"])
    out.mkdir(parents=True, exist_ok=True)
    # A completion marker is written only after BOTH arms pass every check.
    marker = out / "manifest.json"
    marker.unlink(missing_ok=True)
    splits = {"train": records(cfg["train_json"]), "validation": records(cfg["validation_json"])}
    if cfg.get("test_json"):
        splits["test"] = records(cfg["test_json"])
    seen = set()
    for split, rows in splits.items():
        ids = [record_id(row) for row in rows]
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError(f"Duplicate IDs within/across splits: {split}")
        seen.update(ids)
    tok = AutoTokenizer.from_pretrained(cfg["model_name_or_path"], revision=cfg["revision"])
    if tok.eos_token_id is None:
        raise ValueError("Tokenizer has no EOS token")
    tok.save_pretrained(out / "tokenizer")
    features = FeatureReader(cfg)
    summary = {"config": cfg, "files": {}, "counts": {}, "lengths": {}, "source_sha256": {}}
    feature_dir = out / "features"
    feature_dir.mkdir(exist_ok=True)
    for split, rows in splits.items():
        summary["source_sha256"][split] = sha256(cfg[f"{split}_json"])
        lengths = {rep: [] for rep in cfg["representations"]}
        destinations = {rep: out / f"{split}_{rep}.jsonl" for rep in cfg["representations"]}
        streams = {rep: path.open("w", encoding="utf-8") for rep, path in destinations.items()}
        try:
            for index, row in enumerate(rows):
                identity = record_id(row)
                emb, provenance = features.get(row)
                feature_name = hashlib.sha256(identity.encode()).hexdigest() + ".npy"
                np.save(feature_dir / feature_name, emb, allow_pickle=False)
                instruction = row.get("instruction", "Generate molecular representation based on the protein structure.")
                content = (instruction + "\n" + row.get("input", "")).replace("<|protein|>", "").strip()
                prompt = tok.apply_chat_template([{"role": "user", "content": content}],
                    tokenize=True, add_generation_prompt=True, enable_thinking=False)
                if hasattr(prompt, "tolist"):
                    prompt = prompt.tolist()
                for rep, stream in streams.items():
                    answer = tok.encode(target(row, rep, cfg), add_special_tokens=False) + [tok.eos_token_id]
                    length = len(emb) + len(prompt) + len(answer)
                    if length > cfg["max_length"]:
                        raise ValueError(f"{split}/{identity}/{rep}: {length} > max_length={cfg['max_length']}. "
                                         "Increase the SHARED limit; no silent truncation/filtering.")
                    item = {"id": identity, "input_ids": prompt + answer,
                            "labels": [-100] * len(prompt) + answer,
                            "feature": "features/" + feature_name,
                            "feature_sha256": sha256(feature_dir / feature_name),
                            "protein_length": len(emb), "feature_source": provenance}
                    stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                    lengths[rep].append(length)
                if index % 1000 == 0:
                    print(f"{split}: {index + 1}/{len(rows)}", flush=True)
        finally:
            for stream in streams.values():
                stream.close()
        summary["counts"][split] = len(rows)
        for rep, path in destinations.items():
            summary["files"][path.name] = sha256(path)
            summary["lengths"][f"{split}_{rep}"] = {
                "mean": float(np.mean(lengths[rep])), "p95": float(np.percentile(lengths[rep], 95)),
                "max": max(lengths[rep]), "truncated": 0}
    write_json(marker, summary)
    print(f"Prepared paired data: {marker}")


if __name__ == "__main__":
    main()
