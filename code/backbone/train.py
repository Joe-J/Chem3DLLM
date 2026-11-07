"""Linux/torchrun entry point. No quantization, adapters, or frozen language layers."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoConfig, AutoTokenizer, Trainer, TrainingArguments, set_seed

from common import read_json, sha256, write_json
from model import ProteinQwen35, text_model_class
from training_control import StopAfterSteps


class PreparedDataset(Dataset):
    def __init__(self, path):
        self.path = Path(path)
        # Byte offsets avoid keeping 100K long token sequences in every worker's RAM.
        self.offsets = []
        with self.path.open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                self.offsets.append(offset)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            row = json.loads(stream.readline())
        if "feature" in row:
            feature = self.path.parent / row["feature"]
            if sha256(feature) != row["feature_sha256"]:
                raise ValueError(f"Protein cache changed: {row['id']}")
            row["protein_embedding"] = np.load(feature, allow_pickle=False)
        return row


class TextCollator:
    def __init__(self, pad_token_id):
        self.pad = pad_token_id

    def __call__(self, rows):
        maximum = max(len(row["input_ids"]) for row in rows)
        ids = torch.full((len(rows), maximum), self.pad, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        attention = torch.zeros_like(ids)
        for i, row in enumerate(rows):
            end = len(row["input_ids"])
            ids[i, :end] = torch.tensor(row["input_ids"])
            labels[i, :end] = torch.tensor(row["labels"])
            attention[i, :end] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": attention}


class Collator:
    def __init__(self, pad_token_id):
        self.pad = pad_token_id

    def __call__(self, rows):
        lengths = [len(row["protein_embedding"]) for row in rows]
        maximum = max(length + len(row["input_ids"]) for length, row in zip(lengths, rows))
        batch = len(rows)
        ids = torch.full((batch, maximum), self.pad, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        attention = torch.zeros_like(ids)
        emb = torch.zeros(batch, max(lengths), rows[0]["protein_embedding"].shape[1])
        for i, (row, length) in enumerate(zip(rows, lengths)):
            end = length + len(row["input_ids"])
            ids[i, length:end] = torch.tensor(row["input_ids"])
            labels[i, length:end] = torch.tensor(row["labels"])
            attention[i, :end] = 1
            emb[i, :length] = torch.from_numpy(row["protein_embedding"])
        return {"input_ids": ids, "labels": labels, "attention_mask": attention,
                "protein_embedding": emb, "protein_lengths": torch.tensor(lengths)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    cfg = read_json(parser.parse_args().config)
    qm9 = cfg.get("task") == "qm9"
    if not torch.cuda.is_available():
        raise RuntimeError("This training entry point requires the remote CUDA server")
    if int(os.environ.get("WORLD_SIZE", "1")) != cfg["nproc_per_node"]:
        raise ValueError("WORLD_SIZE differs from configured nproc_per_node")
    prepared = Path(cfg["prepared_dir"])
    manifest = read_json(prepared / "manifest.json")
    keys = ("model_name_or_path", "revision", "max_length") + (() if qm9 else ("protein_dim",))
    if qm9 and manifest["config"].get("task") != "qm9":
        raise ValueError("QM9 training requires QM9-prepared data")
    for key in keys:
        if cfg[key] != manifest["config"][key]:
            raise ValueError(f"Prepared data/config mismatch: {key}")
    rep = cfg["representation"]
    for split in ("train", "validation"):
        name = f"{split}_{rep}.jsonl"
        if sha256(prepared / name) != manifest["files"][name]:
            raise ValueError(f"Prepared file changed: {name}")
    output = Path(cfg["output_dir"])
    if output.exists() and any(output.iterdir()) and not cfg.get("resume_from_checkpoint"):
        raise ValueError(f"Output already exists: {output}. Set a new output_dir or an explicit resume checkpoint.")
    set_seed(cfg["seed"])
    # Construct arguments BEFORE from_pretrained, so ZeRO-3 can partition on load.
    args = TrainingArguments(
        output_dir=str(output), do_train=True, do_eval=True,
        per_device_train_batch_size=cfg["per_device_train_batch_size"], per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"], num_train_epochs=cfg["num_train_epochs"],
        max_steps=cfg["max_steps"], warmup_steps=cfg["warmup_steps"], lr_scheduler_type="cosine",
        weight_decay=0.0, optim="adamw_torch", bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        deepspeed=cfg["deepspeed"], eval_strategy="steps", eval_steps=cfg["eval_steps"],
        save_strategy=cfg.get("save_strategy", "steps"), save_steps=cfg["save_steps"],
        save_total_limit=cfg.get("save_total_limit", 2),
        load_best_model_at_end=cfg.get("load_best_model_at_end", False),
        metric_for_best_model=cfg.get("metric_for_best_model", None),
        greater_is_better=cfg.get("greater_is_better", None),
        logging_steps=cfg["logging_steps"], report_to="none", seed=cfg["seed"], data_seed=cfg["seed"],
        remove_unused_columns=False, prediction_loss_only=True, dataloader_num_workers=0,
        ddp_find_unused_parameters=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(prepared / "tokenizer")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    full_config = AutoConfig.from_pretrained(cfg["model_name_or_path"], revision=cfg["revision"])
    text_config = full_config.get_text_config()
    if not qm9 and text_config.model_type != "qwen3_5_text":
        raise ValueError("This entry point is specifically for dense Qwen3.5 text backbones")
    if not qm9:
        text_config.protein_dim = cfg["protein_dim"]
    text_config.chem3dllm_task = "qm9" if qm9 else "sbdd"
    text_config.loss_chunk_size = cfg["loss_chunk_size"]
    text_config.use_cache = False
    # Transformers' qwen3_5_text conversion removes model.language_model prefix.
    # Vision/MTP weights are intentionally outside this protein+language experiment.
    model_cls = text_model_class(text_config) if qm9 else ProteinQwen35
    model, info = model_cls.from_pretrained(
        cfg["model_name_or_path"], revision=cfg["revision"], config=text_config,
        dtype=torch.bfloat16, attn_implementation="sdpa", output_loading_info=True)
    missing = [key for key in info.get("missing_keys", [])
               if qm9 or not key.startswith("protein_projector.")]
    if missing or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError(f"Backbone weights were not loaded completely: {info}")
    model.requires_grad_(True)
    trainer = Trainer(model=model, args=args, processing_class=tokenizer,
        train_dataset=PreparedDataset(prepared / f"train_{rep}.jsonl"),
        eval_dataset=PreparedDataset(prepared / f"validation_{rep}.jsonl"),
        data_collator=(TextCollator if qm9 else Collator)(tokenizer.pad_token_id),
        callbacks=([StopAfterSteps(cfg["stop_after_steps"], cfg.get("stop_loss"))]
                   if cfg.get("stop_after_steps") is not None else []))
    if trainer.is_world_process_zero():
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "experiment_config.json", cfg)
        write_json(output / "data_manifest.json", manifest)
        write_json(output / "weight_loading.json", {k: str(v) for k, v in info.items()})
        total = sum(getattr(p, "ds_numel", p.numel()) for p in model.parameters())
        write_json(output / "hardware.json", {
            "gpu": torch.cuda.get_device_name(), "world_size": args.world_size,
            "vram_bytes_per_gpu": torch.cuda.get_device_properties(0).total_memory,
            "trainable_parameters": total,
            "effective_batch_size": args.world_size * cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"],
            "torch": torch.__version__, "cuda": torch.version.cuda})
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], check=True, capture_output=True, text=True)
        (output / "pip-freeze.txt").write_text(freeze.stdout, encoding="utf-8")
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train(resume_from_checkpoint=cfg.get("resume_from_checkpoint"))
    trainer.save_model()
    trainer.save_state()
    trainer.save_metrics("train", result.metrics)
    trainer.save_metrics("eval", trainer.evaluate())
    peak = torch.tensor(torch.cuda.max_memory_allocated(), device=args.device)
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(peak, op=torch.distributed.ReduceOp.MAX)
    if trainer.is_world_process_zero():
        write_json(output / "peak_memory.json", {"max_allocated_bytes_across_ranks": int(peak)})


if __name__ == "__main__":
    main()
