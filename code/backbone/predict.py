"""Single-GPU generation from a prepared test manifest and a trained checkpoint."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, set_seed

from common import read_json, sha256, write_json
from model import ProteinQwen35, text_model_class
from train import PreparedDataset
from evaluation_selection import select_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--prepared", required=True)
    p.add_argument("--representation", choices=["rcmt", "sdf"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max-new-tokens", type=int, default=8192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--split", choices=["test", "validation"], default="test")
    p.add_argument("--limit", type=int, help="Fixed hash-ranked subset; test supports approved limit1000")
    args = p.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        p.error("Invalid shard index/count")
    set_seed(args.seed)
    config = AutoConfig.from_pretrained(args.checkpoint)
    config.use_cache = True
    qm9 = getattr(config, "chem3dllm_task", "sbdd") == "qm9"
    model_cls = text_model_class(config) if qm9 else ProteinQwen35
    model = model_cls.from_pretrained(args.checkpoint, config=config,
                                         dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    name = f"{args.split}_{args.representation}.jsonl"
    manifest = read_json(Path(args.prepared) / "manifest.json")
    if name not in manifest["files"] or sha256(Path(args.prepared) / name) != manifest["files"][name]:
        raise ValueError("Missing or changed prepared test split")
    dataset = PreparedDataset(Path(args.prepared) / name)
    data = select_rows([dataset[i] for i in range(len(dataset))], args.split, args.limit)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream, torch.inference_mode():
        for i in range(args.shard_index, len(data), args.num_shards):
            row = data[i]
            prompt_length = next(j for j, label in enumerate(row["labels"]) if label != -100)
            if qm9:
                ids = torch.tensor([row["input_ids"][:prompt_length]], device="cuda")
                model_inputs = {"input_ids": ids}
            else:
                length = len(row["protein_embedding"])
                ids = torch.tensor([[tok.pad_token_id] * length + row["input_ids"][:prompt_length]], device="cuda")
                emb = torch.from_numpy(row["protein_embedding"]).unsqueeze(0).cuda()
                inputs = model.conditioned_embeddings(ids, emb, [length])
                model_inputs = {"inputs_embeds": inputs}
            generated = model.generate(**model_inputs, attention_mask=torch.ones_like(ids),
                max_new_tokens=args.max_new_tokens, do_sample=False,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            values = generated[0, ids.shape[1]:].tolist() if qm9 else generated[0].tolist()
            stream.write(json.dumps({"id": row["id"], "text": tok.decode(values, skip_special_tokens=True),
                "generated_tokens": len(values), "finished_with_eos": bool(values and values[-1] == tok.eos_token_id)},
                ensure_ascii=False) + "\n")
            stream.flush()
    write_json(str(output) + ".meta.json", {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_config_sha256": sha256(Path(args.checkpoint) / "config.json"),
        "prepared_manifest_sha256": sha256(Path(args.prepared) / "manifest.json"),
        "representation": args.representation,
        "split": args.split, "limit": args.limit,
        "selection": f"qm9-{args.split}-42 SHA256 ID ranking" if args.limit else "full split",
        "n_selected": len(data),
        "do_sample": False, "max_new_tokens": args.max_new_tokens, "seed": args.seed,
        "shard_index": args.shard_index, "num_shards": args.num_shards,
        "prediction_sha256": sha256(output), "generator_sha256": sha256(__file__),
    })


if __name__ == "__main__":
    main()
