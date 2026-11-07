import os
import torch
import numpy as np
from transformers import AutoTokenizer
from transformers.models.qwen2 import Qwen2ForCausalLM
from llamafactory.protein_support.custom_protein_dataset import ProteinMoleculeDataset
from llamafactory.protein_support.patch_model import add_protein_support_to_model
from rdkit import Chem
from rdkit.Chem import AllChem
from utils import generate_with_validation, save_text_and_sdf
# 修正ThreadPoolExecutor导入
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# === Config ===
# MODEL_PATH = "/path/to/checkpoint-300"
# MODEL_PATH = "/path/to/checkpoint-500"
# MODEL_PATH = "/path/to/checkpoint-200"
# MODEL_PATH = "/path/to/checkpoint-100"
MODEL_PATH = "/path/to/checkpoint-800"

# 原始投影层权重路径（如果需要从不同checkpoint加载投影层）
# 设置为None则使用MODEL_PATH中的投影层权重
ORIGINAL_PROJECTOR_PATH = "/path/to/checkpoint-200"
# ORIGINAL_PROJECTOR_PATH = None  # 使用当前模型的投影层权重
DATA_PATH = "/path/to/protein_embedding_test"
NPZ_PATH = "/path/to/test.npz"

DEVICE = "cuda:1"
# OUTPUT_DIR = "/path/to/processed_mol_sdf_newtxt_7B_300_bs_batch"
# OUTPUT_DIR ="/path/to/QM9_RL_SBDD_Qwen_7B-500"
# OUTPUT_DIR ="/path/to/SBDD_Qwen_7B-200"
OUTPUT_DIR ="/path/to/SBDD_200_QM9_RL-800"
# OUTPUT_DIR = "/path/to/processed_mol_sdf_newtxt_7B"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 批处理参数
POCKET_BATCH_SIZE = 1  # 同时处理4个口袋
MOLECULE_BATCH_SIZE = 2  # 每个口袋生成10个分子
NUM_SAMPLES = 10
MAX_NEW_TOKENS = 1024
# TOP_P = 0.9
# TEMPERATURE = 0.7
TEMPERATURE = 0.3
TOP_P = 0.8
START_IDX = 0

class BatchProteinProcessor:
    def __init__(self, model_path, data_path, npz_path, device, original_projector_path=None):
        self.device = device
        self.load_model_and_tokenizer(model_path, original_projector_path)
        self.load_dataset(data_path, npz_path)
    
    def load_model_and_tokenizer(self, model_path, original_projector_path=None):
        """加载模型和分词器，支持分别加载投影层权重"""
        print("🔄 Loading model and tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        add_protein_support_to_model(Qwen2ForCausalLM)
        
        # 加载新的模型权重
        self.model = Qwen2ForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map=self.device
        )
        
        # 如果指定了原始投影层路径，则从原始checkpoint加载投影层权重
        if original_projector_path is not None:
            self.load_original_projector_weights(original_projector_path)
        
        # 验证protein_projector权重是否正确加载
        self.verify_projector_weights()
        
        self.model.eval()
    
    def load_original_projector_weights(self, original_projector_path):
        """从原始checkpoint加载投影层权重"""
        print(f"🔄 Loading original projector weights from: {original_projector_path}")
        
        try:
            # 加载原始checkpoint的state_dict
            original_state_dict = torch.load(
                f"{original_projector_path}/pytorch_model.bin", 
                map_location="cpu"
            ) if os.path.exists(f"{original_projector_path}/pytorch_model.bin") else None
            
            if original_state_dict is None:
                # 尝试加载safetensors格式
                from safetensors.torch import load_file
                safetensors_files = [f for f in os.listdir(original_projector_path) if f.endswith('.safetensors')]
                
                if safetensors_files:
                    original_state_dict = {}
                    for file in safetensors_files:
                        file_path = os.path.join(original_projector_path, file)
                        file_state_dict = load_file(file_path)
                        original_state_dict.update(file_state_dict)
                else:
                    raise FileNotFoundError("No pytorch_model.bin or safetensors files found")
            
            # 提取投影层权重
            projector_weights = {}
            for key, value in original_state_dict.items():
                if 'protein_projector' in key:
                    # 移除'model.'前缀（如果存在）
                    clean_key = key.replace('model.', '') if key.startswith('model.') else key
                    projector_weights[clean_key] = value
            
            if projector_weights:
                # 加载投影层权重到当前模型
                missing_keys, unexpected_keys = self.model.protein_projector.load_state_dict(
                    projector_weights, strict=False
                )
                
                if missing_keys:
                    print(f"⚠️ Missing keys in projector: {missing_keys}")
                if unexpected_keys:
                    print(f"⚠️ Unexpected keys in projector: {unexpected_keys}")
                
                print("✅ Successfully loaded original projector weights!")
            else:
                print("⚠️ No protein_projector weights found in original checkpoint")
                
        except Exception as e:
            print(f"❌ Error loading original projector weights: {e}")
            print("⚠️ Using current projector weights instead")
    
    def verify_projector_weights(self):
        """验证protein_projector权重是否正确加载"""
        if hasattr(self.model, 'protein_projector'):
            print("✅ protein_projector found!")
            print(f"   - Input features: {self.model.protein_projector[0].in_features}")
            print(f"   - Output features: {self.model.protein_projector[0].out_features}")
            
            # 检查权重统计信息
            weight = self.model.protein_projector[0].weight
            bias = self.model.protein_projector[0].bias
            
            print(f"   - Weight shape: {weight.shape}")
            print(f"   - Weight mean: {weight.mean().item():.6f}")
            print(f"   - Weight std: {weight.std().item():.6f}")
            print(f"   - Weight min: {weight.min().item():.6f}")
            print(f"   - Weight max: {weight.max().item():.6f}")
            
            print(f"   - Bias shape: {bias.shape}")
            print(f"   - Bias mean: {bias.mean().item():.6f}")
            print(f"   - Bias std: {bias.std().item():.6f}")
            
            # 判断权重状态
            weight_std = weight.std().item()
            if weight_std < 0.01:
                print("⚠️  Warning: Weights appear to be zero-initialized")
            elif weight_std > 1.0:
                print("⚠️  Warning: Weights appear to be randomly initialized")
            else:
                print("✅ Weights appear to be properly trained")
                
            # 检查第二层权重（如果存在）
            if len(self.model.protein_projector) > 2:
                weight2 = self.model.protein_projector[2].weight
                bias2 = self.model.protein_projector[2].bias
                print(f"   - Layer 2 Weight std: {weight2.std().item():.6f}")
                print(f"   - Layer 2 Bias std: {bias2.std().item():.6f}")
                
        else:
            print("❌ protein_projector not found!")
    
    def load_dataset(self, data_path, npz_path):
        """加载数据集"""
        print("📚 Loading dataset...")
        self.dataset = ProteinMoleculeDataset(
            data_path=data_path,
            tokenizer=self.tokenizer,
            max_length=2048,
            template="qwen",
            embedding_dir="/path/to/protein_embedding_test.lmdb"
        )
        
        # 加载PDB名称
        test_data = np.load(npz_path)
        self.test_file_names = test_data['names']
    
    def prepare_batch_inputs(self, samples, pdb_ids, batch_size=None):
        """准备批量输入"""
        batch_inputs_embeds = []
        batch_attention_masks = []
        valid_indices = []
        valid_pdb_ids = []
        
        prompt = "<|im_start|>user\nGenerate molecular representation based on the protein structure.<|protein|>\n<|im_end|>\n<|im_start|>assistant\n"
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        
        # 如果指定了batch_size，限制处理的样本数量
        if batch_size is not None and batch_size > 0:
            samples = samples[:batch_size]
            pdb_ids = pdb_ids[:batch_size]
            
        for i, (sample, pdb_id) in enumerate(zip(samples, pdb_ids)):
            try:
                protein_embeddings = sample["protein_embedding"].to(self.device).to(self.model.dtype)
                
                # 检查维度
                expected_dim = self.model.protein_projector[0].in_features
                actual_dim = protein_embeddings.shape[-1]
                if actual_dim != expected_dim:
                    print(f"⚠️ Skipping sample {i}: embedding dim mismatch (got {actual_dim}, expected {expected_dim})")
                    continue
                
                inputs_embeds, attention_mask = self.prepare_inputs_with_protein(
                    input_ids, protein_embeddings
                )
                
                batch_inputs_embeds.append(inputs_embeds.squeeze(0))  # [T+P, H]
                batch_attention_masks.append(attention_mask.squeeze(0))  # [T+P]
                valid_indices.append(i)
                valid_pdb_ids.append(pdb_id)
                
            except Exception as e:
                print(f"❌ Error preparing sample {i}: {e}")
                continue
        
        if not batch_inputs_embeds:
            return None, None, [], []
        
        # 填充到相同长度
        max_len = max(emb.shape[0] for emb in batch_inputs_embeds)
        
        padded_inputs_embeds = []
        padded_attention_masks = []
        
        for inputs_embeds, attention_mask in zip(batch_inputs_embeds, batch_attention_masks):
            current_len = inputs_embeds.shape[0]
            if current_len < max_len:
                # 填充
                pad_len = max_len - current_len
                pad_embeds = torch.zeros(pad_len, inputs_embeds.shape[1], 
                                       dtype=inputs_embeds.dtype, device=inputs_embeds.device)
                pad_mask = torch.zeros(pad_len, dtype=attention_mask.dtype, device=attention_mask.device)
                
                inputs_embeds = torch.cat([inputs_embeds, pad_embeds], dim=0)
                attention_mask = torch.cat([attention_mask, pad_mask], dim=0)
            
            padded_inputs_embeds.append(inputs_embeds)
            padded_attention_masks.append(attention_mask)
        
        # 堆叠成批次
        batch_inputs_embeds = torch.stack(padded_inputs_embeds)  # [B, T+P, H]
        batch_attention_masks = torch.stack(padded_attention_masks)  # [B, T+P]
        
        return batch_inputs_embeds, batch_attention_masks, valid_indices, valid_pdb_ids
    
    def prepare_inputs_with_protein(self, input_ids, protein_embedding, protein_token="<|protein|>"):
        """为单个样本准备输入"""
        device = input_ids.device
        protein_token_id = self.tokenizer.convert_tokens_to_ids(protein_token)
        protein_token_idx = (input_ids == protein_token_id).nonzero(as_tuple=True)[1].item()
        
        # 获取原始输入嵌入
        inputs_embeds = self.model.get_input_embeddings()(input_ids)  # [1, T, H]
        
        # 投影蛋白质嵌入
        projected_protein = self.model.protein_projector(protein_embedding.to(device))  # [P, H]
        projected_protein = projected_protein.unsqueeze(0)  # [1, P, H]
        
        # 拼接
        combined_embeds = torch.cat([projected_protein, inputs_embeds], dim=1)
        
        # 构建注意力掩码
        text_attention = torch.ones(input_ids.shape[1], device=device)
        protein_attention = torch.ones(protein_embedding.shape[0], device=device)
        attention_mask = torch.cat([protein_attention, text_attention])
        
        return combined_embeds, attention_mask.unsqueeze(0)
    
    def process_batch(self, batch_samples, batch_pdb_ids, batch_indices):
        # 准备批次输入
        batch_inputs_embeds, batch_attention_masks, valid_indices, valid_pdb_ids = self.prepare_batch_inputs(
            batch_samples, batch_pdb_ids, batch_size=POCKET_BATCH_SIZE
        )
        
        if batch_inputs_embeds is None:
            print("❌ 批次准备失败，跳过")
            return []
        
        print(f"📝 成功准备 {len(valid_pdb_ids)} 个有效样本: {valid_pdb_ids}")
        
        # 批量生成分子
        start_time = time.time()
        print(f"\n🧬 为 {len(valid_pdb_ids)} 个口袋批量生成分子...")
        
        # 创建真正的批处理输入
        all_results = []
        
        # 将所有样本合并为一个大batch
        print(f"\n🧬 批量处理 {len(valid_pdb_ids)} 个口袋...")
        
        # batch_inputs_embeds和batch_attention_masks已经是堆叠好的张量
        # 形状: [batch_size, seq_len, hidden_size] 和 [batch_size, seq_len]
        combined_inputs_embeds = batch_inputs_embeds
        combined_attention_masks = batch_attention_masks
        
        print(f"📊 批处理输入形状: inputs_embeds={combined_inputs_embeds.shape}, attention_mask={combined_attention_masks.shape}")
        
        # 批量生成分子
        valid_molecules_batch = generate_with_validation(
            self.model, self.tokenizer,
            combined_inputs_embeds, combined_attention_masks,
            NUM_SAMPLES=NUM_SAMPLES,
            batch_size=MOLECULE_BATCH_SIZE,
            MAX_NEW_TOKENS=MAX_NEW_TOKENS,
            TOP_P=TOP_P,
            TEMPERATURE=TEMPERATURE
        )
        
        # 将结果按照pdb_id分组
        # 注意：由于批处理生成，我们需要将结果平均分配给每个口袋
        molecules_per_pocket = len(valid_molecules_batch) // len(valid_pdb_ids)
        
        for i, pdb_id in enumerate(valid_pdb_ids):
            start_idx = i * molecules_per_pocket
            end_idx = start_idx + molecules_per_pocket
            if i == len(valid_pdb_ids) - 1:  # 最后一个口袋获得剩余的所有分子
                pocket_molecules = valid_molecules_batch[start_idx:]
            else:
                pocket_molecules = valid_molecules_batch[start_idx:end_idx]
            
            all_results.append((pdb_id, pocket_molecules))
            print(f"✅ 口袋 {pdb_id}: 生成 {len(pocket_molecules)} 个有效分子")
        
        generation_time = time.time() - start_time
        print(f"⏱️ 批次生成耗时: {generation_time:.2f}秒")
        
        return all_results
    
    def save_batch_results(self, batch_results):
        """保存批次结果"""
        def save_single_result(pdb_id, valid_molecules):
            if valid_molecules:
                try:
                    text_path, sdf_path = save_text_and_sdf(valid_molecules, pdb_id, OUTPUT_DIR)
                    return f"✅ {pdb_id}: 保存 {len(valid_molecules)} 个分子到 {text_path}"
                except Exception as e:
                    return f"❌ {pdb_id}: 保存失败 - {e}"
            else:
                return f"❌ {pdb_id}: 没有生成有效分子"
        
        # 并行保存
        with ThreadPoolExecutor(max_workers=4) as executor:
            save_futures = {
                executor.submit(save_single_result, pdb_id, valid_molecules): pdb_id 
                for pdb_id, valid_molecules in batch_results
            }
            
            for future in as_completed(save_futures):
                result = future.result()
                print(result)
    
    def run_batch_processing(self, start_idx=0, end_idx=None):
        """运行批处理"""
        print(f"🚀 开始批量处理 (口袋批次大小: {POCKET_BATCH_SIZE}, 分子批次大小: {MOLECULE_BATCH_SIZE})")
        
        if end_idx is None:
            end_idx = len(self.dataset)
        
        total_processed = 0
        total_valid_molecules = 0
        
        # 按批次处理
        for batch_start in range(start_idx, end_idx, POCKET_BATCH_SIZE):
            batch_end = min(batch_start + POCKET_BATCH_SIZE, end_idx)
            batch_indices = list(range(batch_start, batch_end))
            
            # 准备批次数据
            batch_samples = []
            batch_pdb_ids = []
            
            # 限制批次大小
            batch_count = 0
            for idx in batch_indices:
                if batch_count >= POCKET_BATCH_SIZE:
                    break
                    
                try:
                    # 获取PDB ID
                    name = self.test_file_names[idx]
                    pdb_id = name.split('/')[-1][:4]
                    
                    # 检查输出是否已存在
                    output_path = os.path.join(OUTPUT_DIR, f"{pdb_id}_pocket_gen.txt")
                    if os.path.exists(output_path):
                        print(f"⏭️ 跳过样本 {idx}: 输出已存在 {output_path}")
                        continue
                    
                    sample = self.dataset[idx]
                    batch_samples.append(sample)
                    batch_pdb_ids.append(pdb_id)
                    batch_count += 1
                    
                except Exception as e:
                    print(f"⚠️ 跳过样本 {idx}: {e}")
                    continue
            
            if not batch_samples:
                print(f"⏭️ 批次 {batch_start}-{batch_end} 没有有效样本，跳过")
                continue
            
            # 处理批次
            batch_results = self.process_batch(batch_samples, batch_pdb_ids, batch_indices)
            
            # 保存结果
            if batch_results:
                self.save_batch_results(batch_results)
                
                # 统计
                batch_valid_molecules = sum(len(molecules) for _, molecules in batch_results if molecules)
                total_valid_molecules += batch_valid_molecules
                total_processed += len(batch_results)
                
                print(f"\n📊 批次统计: 处理 {len(batch_results)} 个口袋, 生成 {batch_valid_molecules} 个有效分子")
                print(f"📊 总体进度: {total_processed} 个口袋, {total_valid_molecules} 个有效分子")
        
        print(f"\n🎉 批量处理完成! 总共处理 {total_processed} 个口袋, 生成 {total_valid_molecules} 个有效分子")

# === 主程序 ===
if __name__ == "__main__":
    print(f"🔧 配置信息:")
    print(f"   - 模型路径: {MODEL_PATH}")
    print(f"   - 原始投影层路径: {ORIGINAL_PROJECTOR_PATH}")
    print(f"   - 数据路径: {DATA_PATH}")
    print(f"   - 设备: {DEVICE}")
    
    processor = BatchProteinProcessor(
        MODEL_PATH, DATA_PATH, NPZ_PATH, DEVICE, 
        original_projector_path=ORIGINAL_PROJECTOR_PATH
    )
    
    # 运行批处理
    processor.run_batch_processing(start_idx=START_IDX)