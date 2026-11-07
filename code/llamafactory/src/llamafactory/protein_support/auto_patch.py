import os
from llamafactory.protein_support import initialize_protein_support

_initialized = False

def auto_patch():
    global _initialized
    if not _initialized:
        print("🧬 Initializing protein patch before training...")
        success = initialize_protein_support()
        if not success:
            raise RuntimeError("Failed to initialize protein support!")
        _initialized = True
        import torch.distributed as dist
        if dist.is_initialized():
            print(f"[Rank {dist.get_rank()}] patching model forward...")
        else:
            print("[Single GPU] patching model forward...")

# Auto run on import
auto_patch()

