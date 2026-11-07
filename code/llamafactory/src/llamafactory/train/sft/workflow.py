# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/examples/pytorch/summarization/run_summarization.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import TYPE_CHECKING, Optional

# from llamafactory.protein_support.custom_protein_dataset import get_dataset
from ...data import SFTDataCollatorWith4DAttentionMask, get_dataset, get_template_and_fix_tokenizer
# from ...data import SFTDataCollatorWith4DAttentionMask, get_template_and_fix_tokenizer
from ...extras.constants import IGNORE_INDEX
from ...extras.logging import get_logger
from ...extras.misc import calculate_tps
from ...extras.ploting import plot_loss
from ...model import load_model, load_tokenizer
from ..trainer_utils import create_modelcard_and_push
from .metric import ComputeAccuracy, ComputeSimilarity, eval_logit_processor
from .trainer import CustomSeq2SeqTrainer

import os
os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"

if TYPE_CHECKING:
    from transformers import Seq2SeqTrainingArguments, TrainerCallback

    from ...hparams import DataArguments, FinetuningArguments, GeneratingArguments, ModelArguments


logger = get_logger(__name__)
import torch
import types


import torch.nn as nn
import inspect

import os
import torch
import torch.nn as nn
from typing import Optional
import torch.distributed as dist

class ProteinModelPatcher:
    _patched_models = {}
    
    @classmethod
    def patch_model_complete(cls, model, protein_dim=512):
        """LLaMA Factory兼容的模型patch - 分布式训练修复版本"""
        
        # 检查是否在分布式环境中
        is_distributed = dist.is_available() and dist.is_initialized()
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        
        if is_distributed:
            print(f"🔍 Distributed training detected - Rank: {dist.get_rank()}, Local Rank: {local_rank}")
        
        try:
            from transformers.trainer_pt_utils import unwrap_model
        except ImportError:
            def unwrap_model(model):
                return model.module if hasattr(model, "module") else model
        
        # 获取核心模型
        core_model = unwrap_model(model)
        while hasattr(core_model, "model"):
            core_model = core_model.model
        
        model_id = id(core_model)
        
        # 检查是否已经patch过
        if model_id in cls._patched_models and cls._patched_models[model_id] == "complete":
            if is_distributed:
                dist.barrier()  # 等待所有进程
            print(f"⚠️ Model {model_id} already patched, skipping...")
            return core_model
        
        # 只在主进程中输出详细信息
        if not is_distributed or dist.get_rank() == 0:
            print("🔧 Starting model patching...")
        
        # Step 1: 在所有进程中同步patch projector
        cls._patch_protein_projector_distributed(core_model, protein_dim, is_distributed)
        
        # Step 2: patch forward函数
        cls._patch_forward_function_distributed(model, core_model, is_distributed)
        
        # 标记为完全patch
        cls._patched_models[model_id] = "complete"
        
        # 同步所有进程
        if is_distributed:
            dist.barrier()
            if dist.get_rank() == 0:
                print(f"✅ Model {model_id} completely patched on all processes")
        else:
            print(f"✅ Model {model_id} completely patched")
        
        return core_model
    
    @classmethod
    def _patch_protein_projector_distributed(cls, model, protein_dim=512, is_distributed=False):
        """分布式环境下的projector patch"""
        
        if not hasattr(model, "protein_projector"):
            # 创建projector
            projector = nn.Sequential(
                nn.Linear(protein_dim, model.config.hidden_size),
                nn.GELU(),
                nn.Linear(model.config.hidden_size, model.config.hidden_size),
                nn.Tanh()
            )
            
            # 注册模块
            model.register_module("protein_projector", projector)
            
            # 移动到正确的设备
            if next(model.parameters(), None) is not None:
                device = next(model.parameters()).device
                dtype = next(model.parameters()).dtype
                model.protein_projector = model.protein_projector.to(device=device, dtype=dtype)
            
            # 分布式环境下的参数同步
            if is_distributed:
                # 确保所有进程的参数初始化一致
                for param in model.protein_projector.parameters():
                    dist.broadcast(param.data, src=0)
                    param.requires_grad = True
                
                if dist.get_rank() == 0:
                    print("✅ Added and synchronized protein_projector across all processes")
            else:
                # 确保参数可训练
                for param in model.protein_projector.parameters():
                    param.requires_grad = True
                print("✅ Added protein_projector")
        else:
            # 确保现有projector参数可训练
            for param in model.protein_projector.parameters():
                param.requires_grad = True
            
            if is_distributed and dist.get_rank() == 0:
                print("🟡 protein_projector already exists")
            elif not is_distributed:
                print("🟡 protein_projector already exists")
    
    @classmethod
    def _patch_forward_function_distributed(cls, ddp_model, core_model, is_distributed=False):
        """分布式环境下的forward函数patch"""
        
        if hasattr(core_model, "_is_forward_patched"):
            return
        
        # 保存原始forward
        original_forward = core_model.forward
        
        def patched_forward(
            input_ids: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[tuple] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            protein_embedding: Optional[torch.FloatTensor] = None,
            protein_mask: Optional[torch.BoolTensor] = None,
            **kwargs
        ):
            # === 处理protein embedding ===
            modified_inputs_embeds = inputs_embeds
            modified_attention_mask = attention_mask
            modified_input_ids = input_ids
            
            if protein_embedding is not None and hasattr(core_model, "protein_projector"):
                # 投影protein embedding
                proj = core_model.protein_projector(protein_embedding)
                B, P = proj.shape[:2]
                
                # 构造inputs_embeds
                if modified_inputs_embeds is None and modified_input_ids is not None:
                    modified_inputs_embeds = core_model.get_input_embeddings()(modified_input_ids)
                
                # 拼接protein和text embeddings
                if modified_inputs_embeds is not None:
                    modified_inputs_embeds = torch.cat([proj, modified_inputs_embeds], dim=1)
                else:
                    modified_inputs_embeds = proj
                
                # 更新attention mask
                if modified_attention_mask is not None:
                    protein_mask_pad = torch.ones(
                        (B, P), 
                        device=modified_attention_mask.device, 
                        dtype=modified_attention_mask.dtype
                    )
                    modified_attention_mask = torch.cat([protein_mask_pad, modified_attention_mask], dim=1)
                
                # 清除input_ids
                modified_input_ids = None
            
            # === 调用原始forward ===
            return original_forward(
                input_ids=modified_input_ids,
                attention_mask=modified_attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=modified_inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                **kwargs
            )
        
        # 替换forward方法
        core_model.forward = patched_forward
        core_model._original_forward = original_forward
        core_model._is_forward_patched = True
        
        if is_distributed and dist.get_rank() == 0:
            print("✅ Patched forward function for distributed training")
        elif not is_distributed:
            print("✅ Patched forward function")


def patch_llamafactory_model_for_protein(trainer, protein_dim=512):
    """
    专为LLaMA Factory设计的模型patch函数
    """
    # 检查分布式环境
    is_distributed = dist.is_available() and dist.is_initialized()
    
    if is_distributed:
        rank = dist.get_rank()
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        world_size = dist.get_world_size()
        
        if rank == 0:
            print(f"🔧 LLaMA Factory distributed training detected:")
            print(f"   - World Size: {world_size}")
            print(f"   - Current Rank: {rank}")
            print(f"   - Local Rank: {local_rank}")
    else:
        print("🔧 LLaMA Factory single GPU training")
    
    # 获取模型
    model = trainer.model
    
    if is_distributed and dist.get_rank() == 0:
        print(f"📋 Model type: {type(model)}")
    elif not is_distributed:
        print(f"📋 Model type: {type(model)}")
    
    try:
        # 应用patch
        core_model = ProteinModelPatcher.patch_model_complete(model, protein_dim)
        
        # 分布式训练的额外设置
        if is_distributed:
            setup_llamafactory_distributed_training(trainer, model)
        
        return core_model
        
    except Exception as e:
        if is_distributed and dist.get_rank() == 0:
            print(f"❌ Failed to patch model: {e}")
        elif not is_distributed:
            print(f"❌ Failed to patch model: {e}")
        raise


def setup_llamafactory_distributed_training(trainer, model):
    """LLaMA Factory分布式训练设置"""
    
    if not (dist.is_available() and dist.is_initialized()):
        return
        
    rank = dist.get_rank()
    
    try:
        # 1. 确保模型在正确的设备上
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        device = torch.device(f'cuda:{local_rank}')
        
        # 2. 如果是DDP模型，进行相应设置
        if hasattr(model, 'module'):
            # 确保protein_projector在正确设备上
            if hasattr(model.module, 'protein_projector'):
                model.module.protein_projector = model.module.protein_projector.to(device)
        
        # 3. 同步所有进程
        dist.barrier()
        
        if rank == 0:
            print("✅ LLaMA Factory distributed training setup completed")
            
    except Exception as e:
        if rank == 0:
            print(f"⚠️ Failed to setup distributed training: {e}")


def fix_llamafactory_distributed_issues(trainer):
    """修复LLaMA Factory分布式训练问题"""
    
    # 1. 禁用可能有问题的特性
    if hasattr(trainer.args, 'gradient_checkpointing'):
        trainer.args.gradient_checkpointing = False
    
    # 2. 设置DDP参数
    if hasattr(trainer.args, 'ddp_find_unused_parameters'):
        trainer.args.ddp_find_unused_parameters = False
    
    if hasattr(trainer.args, 'ddp_broadcast_buffers'):
        trainer.args.ddp_broadcast_buffers = False
    
    # 3. 确保环境变量正确设置
    if 'CUDA_VISIBLE_DEVICES' not in os.environ:
        # 如果没有设置，让PyTorch自动处理
        pass
    
    # 4. 检查分布式环境
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        if rank == 0:
            print("✅ LLaMA Factory distributed issues fixed")
    else:
        print("✅ LLaMA Factory single GPU issues fixed")


# 主要的入口函数
def setup_llamafactory_protein_training(trainer, protein_dim=512):
    """LLaMA Factory蛋白质训练完整设置"""
    
    # 1. 修复分布式问题
    fix_llamafactory_distributed_issues(trainer)
    
    # 2. patch模型
    core_model = patch_llamafactory_model_for_protein(trainer, protein_dim)
    
    # 3. 验证设置
    is_distributed = dist.is_available() and dist.is_initialized()
    if is_distributed:
        rank = dist.get_rank()
        if rank == 0:
            print("✅ LLaMA Factory protein training setup completed")
            print(f"📋 Distributed: {is_distributed}, Rank: {rank}")
    else:
        print("✅ LLaMA Factory protein training setup completed")
        print("📋 Single GPU training")
    
    return core_model


# 调试函数：检查分布式状态
def debug_distributed_state():
    """调试分布式训练状态"""
    print("🔍 Distributed Training Debug Info:")
    print(f"   - CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set')}")
    print(f"   - LOCAL_RANK: {os.environ.get('LOCAL_RANK', 'Not set')}")
    print(f"   - RANK: {os.environ.get('RANK', 'Not set')}")
    print(f"   - WORLD_SIZE: {os.environ.get('WORLD_SIZE', 'Not set')}")
    print(f"   - MASTER_ADDR: {os.environ.get('MASTER_ADDR', 'Not set')}")
    print(f"   - MASTER_PORT: {os.environ.get('MASTER_PORT', 'Not set')}")
    
    if torch.cuda.is_available():
        print(f"   - CUDA Devices Available: {torch.cuda.device_count()}")
        print(f"   - Current CUDA Device: {torch.cuda.current_device()}")
    
    if dist.is_available():
        print(f"   - Distributed Available: True")
        if dist.is_initialized():
            print(f"   - Distributed Initialized: True")
            print(f"   - Current Rank: {dist.get_rank()}")
            print(f"   - World Size: {dist.get_world_size()}")
        else:
            print(f"   - Distributed Initialized: False")
    else:
        print(f"   - Distributed Available: False")

def register_protein_token(tokenizer, model, protein_token: str = "<|protein|>"):
    """注册 `<|protein|>` 为特殊 token，并调整模型嵌入层"""
    if protein_token not in tokenizer.get_vocab():
        tokenizer.add_special_tokens({"additional_special_tokens": [protein_token]})
        model.resize_token_embeddings(len(tokenizer))


def run_sft(
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    generating_args: "GeneratingArguments",
    callbacks: Optional[list["TrainerCallback"]] = None,
):
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    dataset_module = get_dataset(template, model_args, data_args, training_args, stage="sft", **tokenizer_module)
    model = load_model(tokenizer, model_args, finetuning_args, training_args.do_train)
    register_protein_token(tokenizer, model)
    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!Register_protein_token")

    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!RUN SFT")
    
    
    
    # patch_protein_projector(model)
    # patch_model_forward_instance(model)
    print("=== Trainable projector params ===")
    for name, param in model.named_parameters():
        if "protein_projector" in name:
            print(f"{name}: requires_grad = {param.requires_grad}")
    # for name, param in model.named_parameters():
    #     if param.grad is None:
    #         print(f"[Unused] {name}")



    if getattr(model, "is_quantized", False) and not training_args.do_train:
        setattr(model, "_hf_peft_config_loaded", True)  # hack here: make model compatible with prediction

    data_collator = SFTDataCollatorWith4DAttentionMask(
        template=template,
        model=model if not training_args.predict_with_generate else None,
        pad_to_multiple_of=8 if training_args.do_train else None,  # for shift short attention
        label_pad_token_id=IGNORE_INDEX if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id,
        block_diag_attn=model_args.block_diag_attn,
        attn_implementation=getattr(model.config, "_attn_implementation", None),
        compute_dtype=model_args.compute_dtype,
        **tokenizer_module,
    )

    # Metric utils
    metric_module = {}
    if training_args.predict_with_generate:
        metric_module["compute_metrics"] = ComputeSimilarity(tokenizer=tokenizer)
    elif finetuning_args.compute_accuracy:
        metric_module["compute_metrics"] = ComputeAccuracy()
        metric_module["preprocess_logits_for_metrics"] = eval_logit_processor

    # Keyword arguments for `model.generate`
    gen_kwargs = generating_args.to_dict(obey_generation_config=True)
    gen_kwargs["eos_token_id"] = [tokenizer.eos_token_id] + tokenizer.additional_special_tokens_ids
    gen_kwargs["pad_token_id"] = tokenizer.pad_token_id

    

    # Initialize our Trainer
    trainer = CustomSeq2SeqTrainer(
        model=model,
        args=training_args,
        finetuning_args=finetuning_args,
        data_collator=data_collator,
        callbacks=callbacks,
        gen_kwargs=gen_kwargs,
        **dataset_module,
        **tokenizer_module,
        **metric_module,
    )
    # ===============================
    # 🚨 Patch the DDP-wrapped model
    # ===============================

    # 🔑 只调用一次，完成所有patch

    # core_model = ProteinModelPatcher.patch_model_complete(trainer.model, protein_dim=512)
    # 2. 修复DDP问题
    # fix_ddp_issues(trainer)
    core_model = setup_llamafactory_protein_training(trainer, protein_dim=512)
    # print("🎉 Model patching completed successfully!")
    # debug_distributed_state()
    fix_llamafactory_distributed_issues(trainer)

    # Training
    if training_args.do_train:
        train_result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
        trainer.save_model()
        if finetuning_args.include_effective_tokens_per_second:
            train_result.metrics["effective_tokens_per_sec"] = calculate_tps(
                dataset_module["train_dataset"], train_result.metrics, stage="sft"
            )

        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()
        if trainer.is_world_process_zero() and finetuning_args.plot_loss:
            keys = ["loss"]
            if isinstance(dataset_module.get("eval_dataset"), dict):
                keys += sum(
                    [[f"eval_{key}_loss", f"eval_{key}_accuracy"] for key in dataset_module["eval_dataset"].keys()], []
                )
            else:
                keys += ["eval_loss", "eval_accuracy"]

            plot_loss(training_args.output_dir, keys=keys)

    if training_args.predict_with_generate:
        tokenizer.padding_side = "left"  # use left-padding in generation

    # Evaluation
    if training_args.do_eval:
        metrics = trainer.evaluate(metric_key_prefix="eval", **gen_kwargs)
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    # Predict
    if training_args.do_predict:
        logger.warning_rank0_once("Batch generation can be very slow. Consider using `scripts/vllm_infer.py` instead.")
        predict_results = trainer.predict(dataset_module["eval_dataset"], metric_key_prefix="predict", **gen_kwargs)
        trainer.log_metrics("predict", predict_results.metrics)
        trainer.save_metrics("predict", predict_results.metrics)
        trainer.save_predictions(dataset_module["eval_dataset"], predict_results, generating_args.skip_special_tokens)

    # Create model card
    create_modelcard_and_push(trainer, model_args, data_args, training_args, finetuning_args)
