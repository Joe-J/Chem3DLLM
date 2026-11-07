"""Fixed-index QM9 split -> paired text-only data for both backbones."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from common import read_json, sha256, write_json
from run_qm9 import load_qm9_config


def validate_split(split, dataset_size):
    expected = {"train", "validation", "test"}
    if set(split) != expected:
        raise ValueError("Split must contain train, validation, test arrays of zero-based SDF indices")
    seen = set()
    for name, indices in split.items():
        if not isinstance(indices, list) or not indices:
            raise ValueError(f"Empty/invalid split: {name}")
        for i in indices:
            if type(i) is not int or i < 0 or i >= dataset_size or i in seen:
                raise ValueError(f"Invalid/duplicate/overlapping SDF index in {name}: {i}")
            seen.add(i)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    cfg = load_qm9_config(parser.parse_args().config)
    from rdkit import Chem
    from transformers import AutoTokenizer
    from qm9_serialization import paired_targets

    supplier = Chem.SDMolSupplier(cfg["sdf_path"], removeHs=False)
    split = read_json(cfg["split_path"])
    validate_split(split, len(supplier))
    root = Path(cfg["prepared_dir"])
    root.mkdir(parents=True, exist_ok=True)
    tokenizers, summaries, dirs = {}, {}, {}
    source_hashes = {"sdf": sha256(cfg["sdf_path"]), "split": sha256(cfg["split_path"]),
                     "serialization_code": sha256(Path(__file__).with_name("qm9_serialization.py"))}
    if cfg.get("data_manifest"):
        provenance = read_json(cfg["data_manifest"])
        if (provenance["reconstructed_sdf_sha256"] != source_hashes["sdf"] or
                provenance["split_sha256"] != source_hashes["split"]):
            raise ValueError("Reconstructed dataset/split differs from data manifest")
        source_hashes["data_manifest"] = sha256(cfg["data_manifest"])
    # Invalidate previous completion markers before starting any conversion.
    for name in cfg["models"]:
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").unlink(missing_ok=True)
        dirs[name] = d
    for name, model_cfg in cfg["models"].items():
        tokenizer = AutoTokenizer.from_pretrained(model_cfg["model_name_or_path"], revision=model_cfg["revision"])
        if tokenizer.eos_token_id is None:
            raise ValueError(f"No EOS token: {name}")
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.save_pretrained(dirs[name] / "tokenizer")
        tokenizers[name] = tokenizer
        summaries[name] = {"config": dict(cfg, **model_cfg), "files": {}, "counts": {},
                           "lengths": {}, "source_sha256": source_hashes,
                           "sdf_policy": "standard MolBlock + terminator, no QM9 property tags",
                           "filtered_records": 0, "truncated_records": 0}
    for part, indices in split.items():
        lengths = {(name, rep): [] for name in tokenizers for rep in cfg["representations"]}
        with ExitStack() as stack:
            streams = {(name, rep): stack.enter_context((dirs[name] / f"{part}_{rep}.jsonl").open("w", encoding="utf-8"))
                       for name, rep in lengths}
            for count, index in enumerate(indices):
                try:
                    mol = supplier[index]
                    if mol is None:
                        raise ValueError("RDKit could not parse this SDF record")
                    smiles, targets = paired_targets(mol)
                    # Identical plain instruction across backbones; no reliance
                    # on a chat template being present in base Qwen2-7B.
                    prompt = f"Generate a 3D conformation for the following molecule.\nSMILES: {smiles}\nStructure:\n"
                    for name, tok in tokenizers.items():
                        prompt_ids = tok.encode(prompt, add_special_tokens=False)
                        for rep in cfg["representations"]:
                            answer = tok.encode(targets[rep], add_special_tokens=False) + [tok.eos_token_id]
                            length = len(prompt_ids) + len(answer)
                            if length > cfg["max_length"]:
                                raise ValueError(f"{name}/{rep} has {length} tokens > max_length={cfg['max_length']}")
                            row = {"id": f"qm9_sdf_index_{index}", "sdf_index": index, "smiles": smiles,
                                   "input_ids": prompt_ids + answer, "labels": [-100] * len(prompt_ids) + answer}
                            streams[name, rep].write(json.dumps(row, ensure_ascii=False) + "\n")
                            lengths[name, rep].append(length)
                except Exception as exc:
                    raise ValueError(f"QM9 {part}, original SDF index {index}: {exc}") from exc
                if count % 1000 == 0:
                    print(f"{part}: {count + 1}/{len(indices)}", flush=True)
        for (name, rep), values in lengths.items():
            filename = f"{part}_{rep}.jsonl"
            summaries[name]["files"][filename] = sha256(dirs[name] / filename)
            summaries[name]["counts"][part] = len(indices)
            summaries[name]["lengths"][f"{part}_{rep}"] = {
                "mean": sum(values) / len(values), "max": max(values), "tokens": sum(values)}
    # Both tokenizers and both representations must succeed before completion.
    for name, summary in summaries.items():
        write_json(dirs[name] / "manifest.json", summary)
    print(f"Paired QM9 preparation complete: {root}")


if __name__ == "__main__":
    main()
