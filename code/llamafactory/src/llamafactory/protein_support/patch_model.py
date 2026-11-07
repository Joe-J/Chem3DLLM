"""
通过Monkey Patch的方式为现有模型添加蛋白质处理能力
将此文件放在 llamafactory/model/ 目录下
"""
import types
import torch
import torch.nn as nn
from typing import Optional, Dict, Any
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

class StableLayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        std = torch.clamp(std, min=self.eps)
        return (x - mean) / std * self.weight + self.bias

def add_protein_support_to_model(model_class):
    """
    为现有模型类添加蛋白质支持的装饰器
    """
    # # 避免重复 patch
    # if getattr(model_class, "_protein_patched", False):
    #     print("⚠️ Already patched. Skipping...")
    #     return model_class

    original_init = model_class.__init__
    # original_forward = model_class.forward

    # # 保存原始的__init__方法
    # original_init = model_class.__init__
    # original_forward = model_class.forward
    

    def new_init(self,config,*args, **kwargs):
        # 调用原始初始化
        original_init(self,config, *args, **kwargs)

        # # # ✅ 如果未绑定，则保存原始 forward（实例级别）
        # # if not hasattr(self, "_original_forward"):
        # #     self._original_forward = original_forward.__get__(self, model_class)
        # # 避免重复绑定 forward
        # if not hasattr(self, "_original_forward"):
        #     self._original_forward = types.MethodType(original_forward, self)

        # # ✅ 替换为新的 forward（支持 protein）
        # # self.forward = new_forward.__get__(self, model_class)
        # self.forward = types.MethodType(new_forward, self)
        
        # 如果尚未添加 protein_projector，则添加
        if not hasattr(self, 'protein_projector'):
            in_dim = 512  # 可按实际 protein embedding 维度设定
            out_dim = config.hidden_size  # 与大模型保持一致
            hidden_dim = max(in_dim, out_dim)

            self.protein_projector = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, out_dim),
                # nn.LayerNorm(out_dim),
                nn.Tanh()
            )

            # 参数初始化
            for module in self.protein_projector.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight, gain=1.0)
                    nn.init.zeros_(module.bias)

            # 注册 projector 到模型
            # self.add_module("protein_projector", self.protein_projector)

    def new_forward(
        self,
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
        
        # kwargs.pop("input_ids", None)
        # kwargs.pop("attention_mask", None)
        # kwargs.pop("labels", None)
        print("🧪 _original_forward is:", self._original_forward.__func__.__name__)

        input_embed_fn = self.get_input_embeddings()

        if inputs_embeds is None:
            inputs_embeds = input_embed_fn(input_ids)

        if protein_embedding is not None and hasattr(self, "protein_projector"):

            projected = self.protein_projector(protein_embedding)  # [B, P, H]
            P = projected.shape[1]
            
            # 拼接 inputs_embeds 和 attention_mask
            inputs_embeds = torch.cat([projected, inputs_embeds], dim=1)  # [B, P+T, H]
            
            if attention_mask is not None:
                mask_proj = torch.ones((attention_mask.shape[0], P), dtype=attention_mask.dtype, device=attention_mask.device)
                attention_mask = torch.cat([mask_proj, attention_mask], dim=1)

            if labels is not None:
                ignore = torch.full((labels.shape[0], P), -100, dtype=labels.dtype, device=labels.device)
                labels = torch.cat([ignore, labels], dim=1)


        if protein_embedding is None:
            print("⚠️ Missing protein_embedding in batch!")
        outputs = self._original_forward(
                                # self,
                                input_ids=None,
                                attention_mask=attention_mask,
                                position_ids=position_ids,
                                past_key_values=past_key_values,
                                inputs_embeds=inputs_embeds,
                                labels=labels,
                                use_cache=use_cache,
                                output_attentions=output_attentions,
                                output_hidden_states=output_hidden_states,
                                return_dict=True,  # ✅ 强制使用 dict 格式，确保有 outputs.loss
                                **kwargs
                            )
        if not return_dict:
            # 转换成 tuple 的方式（适配非标准调用）
            return tuple(v for v in outputs.values() if v is not None)
        
        # if getattr(self, "_original_forward", None) == self.forward:
        #     raise RuntimeError("Recursive forward patch detected!")
        
        # if not hasattr(self, "_original_forward"):
        #     self._original_forward = types.MethodType(original_forward, self)

        if hasattr(self, "_original_forward") and self._original_forward == new_forward:
            raise RuntimeError("⚠️ new_forward was recursively bound to itself!")


        return outputs

    # 替换方法
    # original_init = model_class.__init__
    model_class.__init__ = new_init
    # model_class.forward = new_forward
    model_class._protein_patched = True  # ✅ 打标签防止重复 patch
    print("✅ Patch complete. Forward is now:", model_class.forward.__name__)
    
    return model_class

# 应用补丁到常用模型
def patch_common_models():
    """为常用的模型类应用蛋白质支持补丁"""
    
    try:
        from transformers import (
            # LlamaForCausalLM,
            Qwen2ForCausalLM, 
        )
        
        # 给常用模型打补丁
        # add_protein_support_to_model(LlamaForCausalLM)
        add_protein_support_to_model(Qwen2ForCausalLM)
        
        # print("Successfully patched models with protein support!")
        
    except ImportError as e:
        print(f"Some models not available: {e}")

# 自动应用补丁
patch_common_models()