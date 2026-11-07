"""
修改LLaMA Factory的数据处理流程以支持蛋白质embedding
将此文件放在 llamafactory/data/ 目录下
"""

import json
import numpy as np
import torch
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
from transformers import PreTrainedTokenizer
from llamafactory.data.template import Template
import sys

@dataclass
class ProteinDataCollatorForSeq2Seq:
    """
    支持蛋白质embedding的数据整理器
    """
    tokenizer: PreTrainedTokenizer
    model: Optional[Any] = None
    padding: Union[bool, str] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    label_pad_token_id: int = -100
    return_tensors: str = "pt"

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # 分离蛋白质数据和文本数据
        protein_embeddings = []
        protein_masks = []
        condition_split_ids = []
        text_features = []
        if "protein_embeddings" in features[0]:
            print("[Collator] Found ")
        else:
            print("[Collator] MISSING protein_embeddings in input features.")
        
        for feature in features:
            # 提取蛋白质相关数据
            if "protein_embedding" in feature:
                protein_embeddings.append(feature.pop("protein_embedding"))
            if "protein_mask" in feature:
                protein_masks.append(feature.pop("protein_mask"))
            if "condition_split_id" in feature:
                condition_split_ids.append(feature.pop("condition_split_id"))
            
            # 保留文本特征
            text_features.append(feature)
        
        # 使用原始整理器处理文本部分
        batch = self._collate_text_features(text_features)
        
        # 添加蛋白质数据到批次
        if protein_embeddings:
            batch["protein_embeddings"] = torch.stack(protein_embeddings)
        
        if protein_masks:
            batch["protein_masks"] = torch.stack(protein_masks)
            
        if condition_split_ids:
            batch["condition_split_ids"] = torch.tensor(condition_split_ids, dtype=torch.long)
        
        return batch
    
    def _collate_text_features(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """处理文本特征的标准流程"""
        
        # 获取最大长度
        if self.max_length is None:
            max_length = max(len(feature["input_ids"]) for feature in features)
        else:
            max_length = self.max_length
        
        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []
        
        for feature in features:
            input_ids = feature["input_ids"]
            labels = feature.get("labels", input_ids.clone())
            
            # 截断或填充
            if len(input_ids) > max_length:
                input_ids = input_ids[:max_length]
                labels = labels[:max_length]
            else:
                pad_length = max_length - len(input_ids)
                input_ids = torch.cat([input_ids, torch.full((pad_length,), self.tokenizer.pad_token_id)])
                labels = torch.cat([labels, torch.full((pad_length,), self.label_pad_token_id)])
            
            # 创建attention mask
            attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
            
            batch_input_ids.append(input_ids)
            batch_attention_mask.append(attention_mask)
            batch_labels.append(labels)
        
        return {
            "input_ids": torch.stack(batch_input_ids),
            "attention_mask": torch.stack(batch_attention_mask),
            "labels": torch.stack(batch_labels)
        }


def create_protein_dataset(
    data_path: str,
    tokenizer: PreTrainedTokenizer,
    data_args: Any,
    training_args: Any,
    stage: str = "sft"
) -> torch.utils.data.Dataset:
    """
    创建支持蛋白质的数据集
    """
    
    # 导入原有的数据集创建函数
    from llamafactory.data.loader import get_dataset
    
    # 加载原始数据集
    dataset = get_dataset(data_args, training_args, stage, **{"tokenizer": tokenizer})
    # dataset = ProteinMoleculeDataset(data_args.dataset_dir, tokenizer)
    
    # 包装数据集以添加蛋白质支持
    return ProteinDatasetWrapper(dataset, data_path)


class ProteinDatasetWrapper(torch.utils.data.Dataset):
    """
    包装原有数据集，添加蛋白质embedding支持
    """
    
    def __init__(self, base_dataset, data_path: str):
        self.base_dataset = base_dataset
        self.data_path = data_path
        
        # 加载蛋白质embedding数据
        self.protein_data = self._load_protein_data()
    
    def _load_protein_data(self) -> Dict:
        """加载蛋白质embedding数据"""
        import os
        
        protein_data = {}
        data_dir = os.path.dirname(self.data_path)
        
        # 尝试加载embedding文件
        embedding_path = os.path.join(data_dir, "protein_embeddings.json")
        if os.path.exists(embedding_path):
            with open(embedding_path, 'r') as f:
                protein_data = json.load(f)
        
        return protein_data
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        # 获取基础数据
        item = self.base_dataset[idx]
        
        # 添加蛋白质数据
        if str(idx) in self.protein_data:
            protein_info = self.protein_data[str(idx)]
            
            if "embedding" in protein_info:
                embedding = np.array(protein_info["embedding"])
                item["protein_embedding"] = torch.tensor(embedding, dtype=torch.float32)
            
            if "mask" in protein_info and protein_info["mask"]:
                mask = np.array(protein_info["mask"])
                item["protein_mask"] = torch.tensor(mask, dtype=torch.bool)
        
        return item


# 修改trainer以支持蛋白质数据
def patch_trainer_for_protein():
    """为trainer添加蛋白质支持"""
    
    from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer
    
    # 保存原始方法
    original_compute_loss = CustomSeq2SeqTrainer.compute_loss
    
    def new_compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """
        支持蛋白质embedding的loss计算（兼容 num_items_in_batch）
        """
        
        # 提取蛋白质相关输入
        # protein_kwargs = {}
        # for key in ["protein_embedding", "protein_mask", "condition_split_id"]:
        #     if key in inputs:
        #         protein_kwargs[key] = inputs.pop(key)
        # print("🔍 compute_loss inputs.keys:", list(inputs.keys()))
        
        # if "labels" in inputs and inputs["labels"] is not None:
        #     # print("protein_mask",inputs["protein_mask"].shape)
        #     # print("original_labels",inputs["original_labels"].shape)
        #     print("input_ids",inputs["input_ids"].shape)
        #     # inputs["labels"] = inputs["protein_mask"].clone().detach().to(torch.long)
        #     print("🔍 compute_loss labels shape:", inputs["labels"].shape)
        # print("labels.requires_grad:", inputs["labels"].requires_grad)
        # print("labels.grad_fn:", inputs["labels"].grad_fn)
        
        # # 如果有蛋白质数据，传递给模型
        # if protein_kwargs:
        #     # print("[Trainer] Injecting protein input:", list(protein_kwargs.keys()))
        #     inputs.update(protein_kwargs)
        # else:
        #     print('EMERGENCE::::NO PROTEIN')
        
        # 调用原始 compute_loss
        return original_compute_loss(self, model, inputs, return_outputs, **kwargs)

    
    # 替换方法
    CustomSeq2SeqTrainer.compute_loss = new_compute_loss

# def patch_trainer_for_protein():
#     """强制接管 CustomSeq2SeqTrainer 的 compute_loss 以支持 protein_embedding"""

#     from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer

#     def new_compute_loss(self, model, inputs, return_outputs=False, **kwargs):
#         # 提取 input 张量
#         input_ids = inputs["input_ids"]
#         labels = inputs.get("labels", None)
#         attention_mask = inputs.get("attention_mask", None)

#         # 蛋白质相关字段
#         protein_embedding = inputs.get("protein_embedding", None)
#         protein_mask = inputs.get("protein_mask", None)
#         condition_split_id = inputs.get("condition_split_id", None)
#         protein_insert_index = inputs.get("protein_insert_index", None)
#         num_items_in_batch = inputs.get("num_items_in_batch", None)

#         # 👇 手动调用 forward，传入所有字段
#         outputs = model(
#             input_ids=input_ids,
#             attention_mask=attention_mask,
#             labels=labels,
#             protein_embedding=protein_embedding,
#             protein_mask=protein_mask,
#             protein_insert_index=protein_insert_index,
#             condition_split_id=condition_split_id,
#             num_items_in_batch=num_items_in_batch,
#         )

#         # loss = outputs["loss"] if isinstance(outputs, dict) else outputs.loss
#         if isinstance(outputs, dict):
#             loss = outputs["loss"]
#         elif hasattr(outputs, "loss"):
#             loss = outputs.loss
#         elif isinstance(outputs, tuple):
#             loss = outputs[0]
#         else:
#             raise TypeError(f"Unsupported model output type: {type(outputs)}")

#         if return_outputs:
#             return loss, outputs
#         return loss

#     # patch 进 CustomSeq2SeqTrainer
#     CustomSeq2SeqTrainer.compute_loss = new_compute_loss
#     print("✅ CustomSeq2SeqTrainer.compute_loss 已替换以支持 protein_embedding")



def protein_collate_fn(batch):
    result = {}
    keys = batch[0].keys()
    for key in keys:
        values = [x[key] for x in batch if key in x and x[key] is not None]

        if not values:
            continue

        if key in ["input_ids", "labels"]:
            pad_value = 0 if key == "input_ids" else -100
            result[key] = pad_sequence(values, batch_first=True, padding_value=pad_value)

        elif key in ["protein_embedding", "protein_mask"]:
            result[key] = pad_sequence(values, batch_first=True, padding_value=0)

        elif key in ["protein_insert_index", "condition_split_id"]:
            result[key] = torch.tensor(values, dtype=torch.long)

        else:
            # catch unexpected keys
            try:
                result[key] = torch.stack(values)
            except:
                result[key] = values

    return result




# 自动应用所有补丁
def apply_protein_patches():
    """应用所有蛋白质相关的补丁"""
    print("⚠️ apply_protein_patches called")
    
    # 导入并应用模型补丁
    try:
        from .patch_model import patch_common_models
        patch_common_models()
    except ImportError:
        print("Model patches not found, please ensure patch_model.py is available")
    
    # 应用trainer补丁
    # patch_trainer_for_protein()

    # # Monkey patch原函数
    # print("🔧 Monkey patching default_collate_fn → protein_collate_fn")
    # default_collate_fn.__code__ = protein_collate_fn.__code__

    print("All protein patches applied successfully!")

# 在模块导入时自动应用补丁
apply_protein_patches()



