"""
LLaMA Factory蛋白质支持初始化脚本
将此文件作为 llamafactory/protein_support/__init__.py
或者添加到现有的 __init__.py 中
"""

import os
import sys
import importlib
from typing import Optional

def initialize_protein_support():
    """
    初始化蛋白质支持功能
    """
    
    print("Initializing protein support for LLaMA Factory...")
    
    try:
        # 1. 应用模型补丁
        from .patch_model import patch_common_models
        patch_common_models()
        
        # 2. 注册自定义数据集
        from .custom_protein_dataset import register_protein_dataset
        # register_protein_dataset()
        
        # 3. 应用数据处理补丁
        from .protein_data_utils import apply_protein_patches
        apply_protein_patches()
        
        print("✓ Protein support initialized successfully!")
        return True
        
    except Exception as e:
        print(f"✗ Failed to initialize protein support: {e}")
        return False

def setup_protein_environment():
    """
    设置蛋白质处理环境
    """
    
    # 设置环境变量
    os.environ["PROTEIN_SUPPORT_ENABLED"] = "1"
    
    # 添加必要的路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)

# 自动初始化
if __name__ == "__main__":
    # setup_protein_environment()
    # initialize_protein_support()
    None
else:
    # 当模块被导入时自动设置
    setup_protein_environment()

# 导出主要功能
__all__ = [
    'initialize_protein_support',
    'setup_protein_environment',
    'ProteinDataCollatorForSeq2Seq',
    'ProteinDatasetWrapper',
]

# 确保在导入时初始化
# _initialized = False
# if not _initialized:
#     success = initialize_protein_support()
#     _initialized = success