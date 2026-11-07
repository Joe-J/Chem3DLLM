import os
import torch
import numpy as np
from transformers import AutoTokenizer
from transformers.models.qwen2 import Qwen2ForCausalLM
from llamafactory.protein_support.custom_protein_dataset import ProteinMoleculeDataset
from llamafactory.protein_support.patch_model import add_protein_support_to_model
from rdkit import Chem
from rdkit.Chem import AllChem
from utils import generate_with_validation,is_valid_molecule,compact_text_to_mol,save_text_and_sdf

# === Config ===
# MODEL_PATH = "/path/to/checkpoint-500"
# MODEL_PATH = "/path/to/checkpoint-249"
MODEL_PATH = "/path/to/checkpoint-200"
# MODEL_PATH = "/path/to/checkpoint-500"
DATA_PATH = "/path/to/protein_embedding_test"
NPZ_PATH = "/path/to/test.npz"

DEVICE = "cuda:1"
# OUTPUT_DIR = "./top_p_outputs"
OUTPUT_DIR = "/path/to/processed_mol_sdf_newtxt_7B"
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_SAMPLES = 2
MAX_NEW_TOKENS = 512
TOP_P = 0.9
TEMPERATURE = 0.7
START_IDX = 0

# === Load model and tokenizer ===
print("🔄 Loading model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
add_protein_support_to_model(Qwen2ForCausalLM)

model = Qwen2ForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map=DEVICE
)
model.eval()

# === Load dataset ===
print("📚 Loading dataset...")
dataset = ProteinMoleculeDataset(
    data_path=DATA_PATH,
    tokenizer=tokenizer,
    max_length=2048,
    template="qwen",
    embedding_dir="/path/to/protein_embedding_test.lmdb"
)

# === Load names from npz
print("📁 Loading pdb names...")
test_data = np.load(NPZ_PATH)
test_file_names = test_data['names']  # each is like b"crossdock_pocket/1f2c_xx/..."

# === Prepare input helper
def prepare_inputs_with_protein(model, tokenizer, input_ids, protein_embedding, protein_token="<|protein|>"):
    """
    - input_ids: [1, T]
    - protein_embedding: [P, 512]  # 原始蛋白质向量
    - model.protein_projector: nn.Module 会将其投影为 [P, hidden_size]
    """
    device = input_ids.device
    protein_token_id = tokenizer.convert_tokens_to_ids(protein_token)
    protein_token_idx = (input_ids == protein_token_id).nonzero(as_tuple=True)[1].item()

    # Step 1: Get original input embeddings
    inputs_embeds = model.get_input_embeddings()(input_ids)  # [1, T, H]

    # Step 3: Project protein embedding
    assert hasattr(model, "protein_projector"), "Model must contain `protein_projector`"
    projected_protein = model.protein_projector(protein_embedding.to(device))  # [P, H]
    projected_protein = projected_protein.unsqueeze(0)  # [1, P, H]

    # Step 4: Concatenate
    combined_embeds = torch.cat([projected_protein, inputs_embeds], dim=1) 

    # Step 5: Construct attention mask
    text_attention = torch.ones(input_ids.shape[1], device=device)
    protein_attention = torch.ones(protein_embedding.shape[0], device=device)
    attention_mask= torch.cat([protein_attention,text_attention])

    return combined_embeds, attention_mask.unsqueeze(0)  # [1, T+P-1]

# === Main loop
print("🚀 Starting generation...")
for idx, sample in enumerate(dataset):
    if idx < START_IDX:
        continue

    # === get pdb_id
    try:
        name = test_file_names[idx]
        pdb_id = name.split('/')[-1][:4]
    except Exception as e:
        print(f"⚠️ Failed to parse name for sample {idx}, skipping. Error: {e}")
        continue

    # === target output path
    output_path = os.path.join(OUTPUT_DIR, f"{pdb_id}_pocket_gen.txt")
    if os.path.exists(output_path):
        print(f"⏭️ Skipping sample {idx}: output already exists at {output_path}")
        continue

    try:
        prompt = "<|im_start|>user\nGenerate molecular representation based on the protein structure.<|protein|>\n<|im_end|>\n<|im_start|>assistant\n"
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEVICE)
        protein_embeddings = sample["protein_embedding"].to(DEVICE).to(model.dtype)

        expected_dim = model.protein_projector[0].in_features
        actual_dim = protein_embeddings.shape[-1]
        if actual_dim != expected_dim:
            print(f"⚠️ Skipping sample {idx}: embedding dim mismatch (got {actual_dim}, expected {expected_dim})")
            continue
        inputs_embeds, attention_mask = prepare_inputs_with_protein(model, tokenizer, input_ids, protein_embeddings)
        
        # 使用验证生成
        valid_molecules = generate_with_validation(model, tokenizer, inputs_embeds, attention_mask,NUM_SAMPLES=NUM_SAMPLES, max_attempts=5)
        
        if valid_molecules:
            # 保存text和sdf文件
            text_path, sdf_path = save_text_and_sdf(valid_molecules, pdb_id, OUTPUT_DIR)
            print(f"✅ Saved {len(valid_molecules)} valid molecules to {text_path} and {sdf_path}")
        else:
            print(f"❌ No valid molecules generated for sample {idx}")

    except Exception as e:
        print(f"❌ Error processing sample {idx}: {e}")

print("🎉 All samples processed.")
 


