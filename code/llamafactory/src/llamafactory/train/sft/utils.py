# def patch_model_forward_instance(model):
#     if hasattr(model, "_original_forward"):
#         print("⚠️ Already patched.")
#         return
    
#     # 🧠 保存真正的原始forward方法
#     original_forward = None
#     for cls in inspect.getmro(model.__class__):
#         if 'forward' in cls.__dict__:
#             original_forward = cls.__dict__['forward']
#             break
    
#     if original_forward is None:
#         raise RuntimeError("Cannot locate original forward method.")
    
#     # 🔑 关键：直接保存原始的forward方法引用，而不是绑定后的方法
#     def new_forward(
#         self,
#         input_ids=None,
#         attention_mask=None,
#         position_ids=None,
#         past_key_values=None,
#         inputs_embeds=None,
#         labels=None,
#         use_cache=None,
#         output_attentions=None,
#         output_hidden_states=None,
#         return_dict=None,
#         protein_embedding=None,
#         protein_mask=None,
#         **kwargs
#     ):
#         print("🔁 Using patched forward")
        
#         if inputs_embeds is None and input_ids is not None:
#             inputs_embeds = self.get_input_embeddings()(input_ids)
        
#         if protein_embedding is not None and hasattr(self, "protein_projector"):
#             proj = self.protein_projector(protein_embedding)
#             inputs_embeds = torch.cat([proj, inputs_embeds], dim=1)
#             if attention_mask is not None:
#                 pad = torch.ones((attention_mask.shape[0], proj.shape[1]), 
#                                device=attention_mask.device, dtype=attention_mask.dtype)
#                 attention_mask = torch.cat([pad, attention_mask], dim=1)
#             if labels is not None:
#                 ignore = torch.full((labels.shape[0], proj.shape[1]), -100, 
#                                   device=labels.device, dtype=labels.dtype)
#                 labels = torch.cat([ignore, labels], dim=1)
#         else:
#             print("⚠️ Missing protein embedding")
        
#         # 🚨 直接调用原始的forward方法，避免循环
#         return original_forward(
#             self,
#             input_ids=None,
#             attention_mask=attention_mask,
#             position_ids=position_ids,
#             past_key_values=past_key_values,
#             inputs_embeds=inputs_embeds,
#             labels=labels,
#             use_cache=use_cache,
#             output_attentions=output_attentions,
#             output_hidden_states=output_hidden_states,
#             return_dict=return_dict,
#             **kwargs,
#         )
    
#     # 保存原始方法的引用（用于检查是否已patch）
#     model._original_forward = original_forward
#     model.forward = types.MethodType(new_forward, model)
#     print("✅ Patched instance forward:", type(model), id(model))



# def patch_protein_projector(model):

#     try:
#         from transformers.trainer_pt_utils import unwrap_model
#     except ImportError:
#         def unwrap_model(model):
#             return model.module if hasattr(model, "module") else model

#     import torch.nn as nn
#     core_model = unwrap_model(model)
#     while hasattr(core_model, "model"):
#         core_model = core_model.model
    
#     if not hasattr(core_model, "protein_projector"):
#         projector = nn.Sequential(
#             nn.Linear(512, core_model.config.hidden_size),
#             nn.GELU(),
#             nn.Linear(core_model.config.hidden_size, core_model.config.hidden_size),
#             # nn.LayerNorm(core_model.config.hidden_size)
#             nn.Tanh()
#         )
#         core_model.protein_projector = projector
#         print("✅ Patched protein_projector.")
#     else:
#         print("🟡 projector already exists.")
    
#     for name, param in core_model.named_parameters():
#         if "protein_projector" in name:
#             param.requires_grad = True
#             print(f"✅ Unfroze projector param: {name}")

# class ProteinModelPatcher:
#     _patched_models = {}  # 跟踪已patch的模型和patch类型
    
#     @classmethod
#     def patch_model_complete(cls, model, protein_dim=512):
#         """完整patch模型，包括projector和forward"""
        
#         try:
#             from transformers.trainer_pt_utils import unwrap_model
#         except ImportError:
#             def unwrap_model(model):
#                 return model.module if hasattr(model, "module") else model
        
#         # 获取核心模型
#         core_model = unwrap_model(model)
#         while hasattr(core_model, "model"):
#             core_model = core_model.model
        
#         model_id = id(core_model)
        
#         # 检查是否已经完全patch过
#         if model_id in cls._patched_models and cls._patched_models[model_id] == "complete":
#             print(f"⚠️ Model {model_id} already completely patched, skipping...")
#             return core_model
        
#         # Step 1: Patch protein projector
#         cls._patch_protein_projector(core_model, protein_dim)
        
#         # Step 2: Patch forward function
#         cls._patch_forward_function(core_model)
        
#         # 标记为完全patch
#         cls._patched_models[model_id] = "complete"
#         print(f"✅ Model {model_id} completely patched")
        
#         return core_model
    
#     @classmethod
#     def _patch_protein_projector(cls, model, protein_dim=512):
#         """添加protein projector"""
#         if not hasattr(model, "protein_projector"):
#             import torch.nn as nn
#             projector = nn.Sequential(
#                 nn.Linear(protein_dim, model.config.hidden_size),
#                 nn.GELU(),
#                 nn.Linear(model.config.hidden_size, model.config.hidden_size),
#                 nn.Tanh()
#             )
#             model.protein_projector = projector
            
#             # 确保在正确的设备和数据类型上
#             if hasattr(model, 'dtype'):
#                 projector = projector.to(dtype=model.dtype)
#             if hasattr(model, 'device'):
#                 projector = projector.to(device=model.device)
            
#             print("✅ Added protein_projector")
#         else:
#             print("🟡 protein_projector already exists")
        
#         # 确保projector参数可训练
#         for name, param in model.named_parameters():
#             if "protein_projector" in name:
#                 param.requires_grad = True
#                 print(f"✅ Unfroze projector param: {name}")
    
#     @classmethod
#     def _patch_forward_function(cls, model):
#         """修改forward函数"""
#         if hasattr(model, "_is_forward_patched"):
#             print("⚠️ Forward already patched")
#             return
        
#         # 获取原始forward
#         original_forward = None
#         for cls_type in inspect.getmro(model.__class__):
#             if 'forward' in cls_type.__dict__:
#                 original_forward = cls_type.__dict__['forward']
#                 break
        
#         if original_forward is None:
#             raise RuntimeError("Cannot locate original forward method.")
    
#         def new_forward(
#             self,
#             input_ids: Optional[torch.LongTensor] = None,
#             attention_mask: Optional[torch.Tensor] = None,
#             position_ids: Optional[torch.LongTensor] = None,
#             past_key_values: Optional[tuple] = None,
#             inputs_embeds: Optional[torch.FloatTensor] = None,
#             labels: Optional[torch.LongTensor] = None,
#             # original_labels:Optional[torch.LongTensor] = None,
#             use_cache: Optional[bool] = None,
#             output_attentions: Optional[bool] = None,
#             output_hidden_states: Optional[bool] = None,
#             return_dict: Optional[bool] = None,
#             protein_embedding: Optional[torch.FloatTensor] = None,
#             protein_mask: Optional[torch.BoolTensor] = None,
#             **kwargs
#         ):
#             kwargs1 = locals().copy()
#             kwargs1.pop("self")  # remove self reference
#             print("🔍 Forward received kwargs keys:")
#             for k, v in kwargs1.items():
#                 if isinstance(v, torch.Tensor):
#                     print(f"  - {k}: shape = {v.shape} dtype = {v.dtype}")
#                 else:
#                     print(f"  - {k}: type = {type(v)}")

#             # === 构造 inputs_embeds ===
#             if inputs_embeds is None and input_ids is not None:
#                 inputs_embeds = self.get_input_embeddings()(input_ids)

#             # === 拼接 protein embedding ===
#             if protein_embedding is not None and hasattr(self, "protein_projector"):
#                 proj = self.protein_projector(protein_embedding)
#                 B, P = proj.shape[:2]
#                 inputs_embeds = torch.cat([proj, inputs_embeds], dim=1)

#                 if attention_mask is not None:
#                     pad = torch.ones((B, P), device=attention_mask.device, dtype=attention_mask.dtype)
#                     attention_mask = torch.cat([pad, attention_mask], dim=1)

#             # outputs = self._original_forward(
#             outputs = self.__class__._original_forward(self,
#                                 # self,
#                                 input_ids=None,
#                                 attention_mask=attention_mask,
#                                 position_ids=position_ids,
#                                 past_key_values=past_key_values,
#                                 inputs_embeds=inputs_embeds,
#                                 labels=labels,
#                                 use_cache=use_cache,
#                                 output_attentions=output_attentions,
#                                 output_hidden_states=output_hidden_states,
#                                 return_dict=True,  # ✅ 强制使用 dict 格式，确保有 outputs.loss
#                                 **kwargs)

#             return outputs
        
#         # 应用patch
#         model.__class__._original_forward = original_forward

#         # model._original_forward = original_forward.__get__(model, model.__class__)
#         model._is_forward_patched = True
#         model.forward = types.MethodType(new_forward, model)
#         print("✅ Patched forward function")

from typing import Optional

class ProteinModelPatcher:
    _patched_models = {}
    
    @classmethod
    def patch_model_complete(cls, model, protein_dim=512):
        """完整patch模型，包括projector和forward - DDP兼容版本"""
        
        try:
            from transformers.trainer_pt_utils import unwrap_model
        except ImportError:
            def unwrap_model(model):
                return model.module if hasattr(model, "module") else model
        
        # 检查是否是DDP包装的模型
        is_ddp_wrapped = hasattr(model, 'module')
        ddp_model = model if is_ddp_wrapped else None
        
        # 获取核心模型
        core_model = unwrap_model(model)
        while hasattr(core_model, "model"):
            core_model = core_model.model
        
        model_id = id(core_model)
        
        # 检查是否已经完全patch过
        if model_id in cls._patched_models and cls._patched_models[model_id] == "complete":
            print(f"⚠️ Model {model_id} already completely patched, skipping...")
            return core_model
        
        # 如果是DDP模型，设置静态图 - 修复版本
        if is_ddp_wrapped:
            try:
                if hasattr(ddp_model, '_set_static_graph'):
                    ddp_model._set_static_graph()
                    print("✅ Set static graph for DDP model")
                elif hasattr(ddp_model, 'set_static_graph'):
                    ddp_model.set_static_graph()
                    print("✅ Set static graph for DDP model")
            except Exception as e:
                print(f"⚠️ Failed to set static graph: {e}")
        
        # Step 1: Patch protein projector
        cls._patch_protein_projector(core_model, protein_dim)
        
        # Step 2: Patch forward function (更安全的方式)
        cls._patch_forward_function_safe(core_model)
        
        # 标记为完全patch
        cls._patched_models[model_id] = "complete"
        print(f"✅ Model {model_id} completely patched")
        
        return core_model
    
    @classmethod
    def _patch_protein_projector(cls, model, protein_dim=512):
        """添加protein projector"""
        if not hasattr(model, "protein_projector"):
            projector = nn.Sequential(
                nn.Linear(protein_dim, model.config.hidden_size),
                nn.GELU(),
                nn.Linear(model.config.hidden_size, model.config.hidden_size),
                nn.Tanh()
            )
            
            # 使用register_module确保参数正确注册到模型中
            model.register_module("protein_projector", projector)
            
            # 移动到正确的设备和数据类型
            if next(model.parameters(), None) is not None:
                device = next(model.parameters()).device
                dtype = next(model.parameters()).dtype
                model.protein_projector = model.protein_projector.to(device=device, dtype=dtype)
            
            print("✅ Added protein_projector as registered module")
        else:
            print("🟡 protein_projector already exists")
        
        # 确保projector参数可训练
        if hasattr(model, 'protein_projector'):
            for param in model.protein_projector.parameters():
                param.requires_grad = True
            print("✅ Unfroze projector parameters")
    
    @classmethod
    def _patch_forward_function_safe(cls, model):
        """安全地修改forward函数，避免DDP问题 - 修复版本"""
        if hasattr(model, "_is_forward_patched"):
            print("⚠️ Forward already patched")
            return
        
        # 获取原始的forward方法
        original_forward_method = model.forward
        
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
            
            if protein_embedding is not None and hasattr(model, "protein_projector"):
                # 投影protein embedding - 使用no_grad避免重复计算图
                with torch.enable_grad():  # 确保gradient正常流动
                    proj = model.protein_projector(protein_embedding)
                B, P = proj.shape[:2]
                
                # 构造inputs_embeds
                if modified_inputs_embeds is None and modified_input_ids is not None:
                    modified_inputs_embeds = model.get_input_embeddings()(modified_input_ids)
                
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
                
                # 清除input_ids，使用inputs_embeds
                modified_input_ids = None
            
            else:
                print("NO PROTEIN")
            # === 调用原始forward ===
            # 直接调用原始方法，不通过self
            return original_forward_method(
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
        
        # 直接替换forward方法，不使用MethodType
        model.forward = patched_forward
        model._original_forward_method = original_forward_method
        model._is_forward_patched = True
        
        print("✅ Safely patched forward function")

# 专门的trainer兼容函数 - 修复版本
def patch_trainer_model_for_protein(trainer, protein_dim=512):
    """
    专门为Hugging Face Trainer设计的模型patch函数 - 修复版本
    
    Args:
        trainer: Hugging Face Trainer实例
        protein_dim: 蛋白质embedding维度
    
    Returns:
        patched core model
    """
    print("🔧 Starting trainer model patching...")
    
    # 获取trainer中的模型
    model = trainer.model
    
    # 检查模型类型
    print(f"📋 Model type: {type(model)}")
    
    # 强制检查是否实际是DDP包装（有时候显示不准确）
    is_ddp = hasattr(model, 'module') or 'DistributedDataParallel' in str(type(model))
    if is_ddp:
        print("🔍 Detected DDP wrapped model")
        # 尝试设置静态图
        try:
            if hasattr(model, '_set_static_graph'):
                model._set_static_graph()
                print("✅ Successfully set static graph for DDP")
            elif hasattr(model, 'set_static_graph'):
                model.set_static_graph()
                print("✅ Successfully set static graph for DDP")
        except Exception as e:
            print(f"⚠️ Failed to set static graph: {e}")
    else:
        print("📋 Regular (non-DDP) model detected")
    
    # 禁用gradient checkpointing（如果启用的话）
    if hasattr(trainer.model, 'gradient_checkpointing') and trainer.model.gradient_checkpointing:
        print("⚠️ Disabling gradient checkpointing to avoid DDP conflicts")
        trainer.model.gradient_checkpointing = False
        if hasattr(trainer.args, 'gradient_checkpointing'):
            trainer.args.gradient_checkpointing = False
    
    # 应用patch
    try:
        core_model = ProteinModelPatcher.patch_model_complete(model, protein_dim)
        print("✅ Successfully patched trainer model")
        
        # 额外的DDP兼容性设置
        if is_ddp and hasattr(trainer, 'accelerator'):
            try:
                # 尝试重新包装模型以确保DDP兼容性
                trainer.accelerator.prepare(core_model)
                print("✅ Re-prepared model with accelerator")
            except Exception as e:
                print(f"⚠️ Failed to re-prepare model: {e}")
        
        return core_model
        
    except Exception as e:
        print(f"❌ Failed to patch model: {e}")
        raise

# 额外的兼容性函数
def setup_ddp_compatibility(trainer):
    """设置DDP兼容性"""
    model = trainer.model
    
    # 如果是DDP模型，设置相关参数
    if hasattr(model, 'module') or 'DistributedDataParallel' in str(type(model)):
        try:
            # 设置find_unused_parameters为False
            if hasattr(model, 'find_unused_parameters'):
                model.find_unused_parameters = False
            
            # 设置静态图
            if hasattr(model, '_set_static_graph'):
                model._set_static_graph()
            elif hasattr(model, 'set_static_graph'):
                model.set_static_graph()
                
            print("✅ DDP compatibility settings applied")
            
        except Exception as e:
            print(f"⚠️ Failed to apply DDP settings: {e}")
    
    # 禁用gradient checkpointing
    if hasattr(trainer, 'args') and hasattr(trainer.args, 'gradient_checkpointing'):
        trainer.args.gradient_checkpointing = False
        print("✅ Disabled gradient checkpointing")

# 在patch模型后，训练前添加
def fix_ddp_issues(trainer):
    """修复DDP相关问题"""
    
    # 1. 禁用gradient checkpointing
    if hasattr(trainer.args, 'gradient_checkpointing'):
        trainer.args.gradient_checkpointing = False
        print("✅ Disabled gradient checkpointing")
    
    # 2. 设置DDP参数
    if hasattr(trainer.args, 'ddp_find_unused_parameters'):
        trainer.args.ddp_find_unused_parameters = False
        print("✅ Set ddp_find_unused_parameters to False")
    
    # 3. 如果模型是DDP包装的，设置静态图
    model = trainer.model
    if hasattr(model, 'module') or 'DistributedDataParallel' in str(type(model)):
        try:
            if hasattr(model, '_set_static_graph'):
                model._set_static_graph()
            elif hasattr(model, 'set_static_graph'):
                model.set_static_graph()
            print("✅ Set static graph for DDP")
        except Exception as e:
            print(f"⚠️ Failed to set static graph: {e}")