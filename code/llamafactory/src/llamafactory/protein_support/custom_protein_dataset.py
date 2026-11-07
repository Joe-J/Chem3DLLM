"""
LLaMA Factory自定义数据集类
放在 llamafactory/data/loader.py 或单独的文件中
"""

import json
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Union
import os

class ProteinMoleculeDataset(Dataset):
    """
    适配LLaMA Factory的蛋白质-分子数据集，支持从 LMDB 或 NPY 文件加载嵌入。
    如果未显式传入数据集路径，则默认使用 LMDB 文件。
    """

    def __init__(
        self,
        data_path: Optional[str] = None,
        tokenizer=None,
        max_length: int = 2048,
        template: Optional[str] = None,
        embedding_dir: Optional[str] = None,
        data_args=None,
        training_args=None,
        stage: str = "sft"
    ):
        import lmdb, pickle, gzip
        print("\U0001F3D7️ Initializing ProteinMoleculeDataset...")

        # 默认路径设置
        if data_path is None:
            data_path = "/path/to/protein_embedding"
            print("ℹ️ No data_path provided, using default LMDB directory")

        print(f"\U0001F4C1 Data path: {data_path}")
        print(f"\U0001F527 Max length: {max_length}")
        print(f"\U0001F4C4 Template: {template}")
        print(f"\U0001F3AF Stage: {stage}")

        self.tokenizer = tokenizer
        self.max_length = max_length
        self.template = template
        self.embedding_dir = embedding_dir 
        # self.embedding_dir = "/path/to/two_digit_smiles_reorder_cutoff_15_ligand_only_frag"
        self.data_args = data_args
        self.training_args = training_args
        self.stage = stage
        # self.train = True

        # 判断数据路径是否包含 dataset.json
        if os.path.isdir(data_path):
            print(f"\U0001F4C1 data_path is a directory: {data_path}")
            json_path = os.path.join(data_path, "dataset.json")
            # json_path = os.path.join(data_path, "dataset_with_sdf_text.json")
            if os.path.exists(json_path):
                print(f"\U0001F4D6 Loading data from: {json_path}")
                with open(json_path, 'r', encoding='utf-8') as f:
                    self.data = json.load(f)
                print(f"✅ Successfully loaded {len(self.data)} samples")

                # 验证：输出第一个例子的input和output
                if len(self.data) > 0:
                    first_example = self.data[0]
                    print(f"🔍 First example validation:")
                    print(f"  📝 Input: {first_example.get('input', 'N/A')[:200]}{'...' if len(str(first_example.get('input', ''))) > 200 else ''}")
                    print(f"  📤 Output: {first_example.get('output', 'N/A')[:200]}{'...' if len(str(first_example.get('output', ''))) > 200 else ''}")
                    print(f"  📋 Instruction: {first_example.get('instruction', 'N/A')[:100]}{'...' if len(str(first_example.get('instruction', ''))) > 100 else ''}")
            else:
                print("⚠️ No dataset.json found, falling back to LMDB index-based loading")
                self.data = [{}] * self._count_lmdb_entries(os.path.join(data_path, "protein_embedding_train.lmdb"))
        else:
            with open(data_path, 'r', encoding='utf-8') as f:
                self.data = json.load(f)
            print(f"✅ Successfully loaded {len(self.data)} samples")

        # 自动判断是否使用LMDB
        if embedding_dir is None:
            # lmdb_path = os.path.join(self.embedding_dir, "protein_embedding_train.lmdb")
            lmdb_path = "/path/to/protein_embedding_train.lmdb"
        else:
            lmdb_path = self.embedding_dir
        if os.path.exists(lmdb_path):
            print(f"📂 LMDB detected at {lmdb_path}, using LMDB for embeddings")
            self.lmdb_env = lmdb.open(
                lmdb_path,
                subdir=False,
                readonly=True,
                lock=False,
                readahead=False,
                max_readers=128,
                map_size=1024**4,
            )
        else:
            self.lmdb_env = None
            print("ℹ️ No LMDB found, falling back to npy/json loading")

        self._setup_special_tokens()
        print("✅ ProteinMoleculeDataset initialized successfully!")

    def _count_lmdb_entries(self, lmdb_path: str) -> int:
        import lmdb
        env = lmdb.open(lmdb_path, readonly=True, subdir=False)
        with env.begin() as txn:
            count = sum(1 for _ in txn.cursor())
        return count

    def _setup_special_tokens(self):
        special_tokens = {"additional_special_tokens": ["<|protein|>"]}
        self.tokenizer.add_special_tokens(special_tokens)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx] if self.data[idx] else {}
        instruction = item.get("instruction", "")
        input_text = item.get("input", "")
        output_text = item.get("output", "")

        prompt = (
            "<|im_start|>system\n"
            "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            f"{instruction}\n<|protein|>\n{input_text}".strip() + "\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        full_text = prompt + output_text + "<|im_end|>\n"

        full_ids = self.tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=self.max_length)["input_ids"]
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]

        try:
            protein_token_id = self.tokenizer.convert_tokens_to_ids("<|protein|>")
            insert_idx = full_ids.index(protein_token_id)
        except ValueError:
            insert_idx = len(full_ids) + 1

        input_ids = full_ids
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]

        result = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "protein_insert_index": insert_idx,
            "condition_split_id": item.get("condition_split_id", 0),
        }

        embedding = self._get_protein_embedding(idx, item)
        if embedding is not None:
            result["protein_embedding"] = embedding
            # print("has protein_embedding")

        mask = self._get_protein_mask(idx, item)
        if mask is not None:
            result["protein_mask"] = mask

        assert isinstance(result, dict), f"❌ Dataset returned non-dict type: {type(result)} at idx={idx}"
        

        return result

    def _get_protein_embedding(self, idx: int, item: Dict) -> Optional[torch.Tensor]:
        import pickle, gzip
        if self.lmdb_env:
            with self.lmdb_env.begin() as txn:
                key = int(idx).to_bytes(4, byteorder="big")
                value = txn.get(key)
                if value:
                    try:
                        data = pickle.loads(gzip.decompress(value))
                        emb = data['padded_embedding']
                        return torch.tensor(emb.detach().cpu().numpy() if hasattr(emb, 'detach') else emb, dtype=torch.float32)
                    except Exception as e:
                        print(f"⚠️ LMDB load error at idx {idx}: {e}")
        else:
            fname = item.get("protein_embedding_file")
            if fname:
                path = os.path.join(self.embedding_dir, fname)
                if os.path.exists(path):
                    return torch.tensor(np.load(path), dtype=torch.float32)
        return None

    def _get_protein_mask(self, idx: int, item: Dict) -> Optional[torch.Tensor]:
        import pickle, gzip
        if self.lmdb_env:
            with self.lmdb_env.begin() as txn:
                key = int(idx).to_bytes(4, byteorder="big")
                value = txn.get(key)
                if value:
                    try:
                        data = pickle.loads(gzip.decompress(value))
                        mask = data['mask']
                        return torch.tensor(mask.detach().cpu().numpy() if hasattr(mask, 'detach') else mask, dtype=torch.bool)
                    except Exception as e:
                        print(f"⚠️ LMDB mask load error at idx {idx}: {e}")
        else:
            fname = item.get("protein_mask_file")
            if fname:
                path = os.path.join(self.embedding_dir, fname)
                if os.path.exists(path):
                    return torch.tensor(np.load(path), dtype=torch.bool)
        return None



# 注册数据集到LLaMA Factory
def register_protein_dataset():
    """
    将自定义数据集注册到LLaMA Factory
    """
    from llamafactory.data.loader import DatasetLoader
    
    # 在dataset_list.py中添加数据集信息
    dataset_info = {
        "protein_molecule": {
            "file_name": "dataset.json",
            "columns": {
                "instruction": "instruction",
                "input": "input", 
                "output": "output"
            }
        }
    }
    
    return dataset_info



from torch.utils.data import random_split
def get_dataset(template, model_args, data_args, training_args, stage, tokenizer, processor=None):
    full_dataset = ProteinMoleculeDataset(
        data_path=data_args.dataset_dir,
        tokenizer=tokenizer,
        max_length=getattr(data_args, 'cutoff_len', 512),
        template=template
    )

    train_ratio = getattr(data_args, 'train_ratio', 0.9)  # 默认 90% 训练
    train_size = int(train_ratio * len(full_dataset))
    val_size = len(full_dataset) - train_size

    # train_dataset, eval_dataset = random_split(full_dataset, [train_size, val_size])
    generator = torch.Generator().manual_seed(42)
    train_dataset, eval_dataset = random_split(full_dataset, [train_size, val_size], generator=generator)
    print(f"📊 Train size: {len(train_dataset)}, Eval size: {len(eval_dataset)}")


    return {
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
    }
