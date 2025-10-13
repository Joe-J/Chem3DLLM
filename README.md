# Chem3DLLM: 3D Multimodal Large Language Models for Chemistry

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.7+-green.svg)](https://www.python.org/)

Official implementation of **Chem3DLLM**, a unified protein-conditioned multimodal large language model for structure-based drug design.

## 🎯 Overview

In the real world, a molecule is a 3D geometric structure. Compared to 1D SMILES sequences and 2D molecular graphs, 3D molecules represent the most informative molecular modality. 

**Chem3DLLM** introduces a novel **Reversible Compact Molecular Text (RCMT)** format that enables large language models to generate and understand 3D molecular structures. Our approach achieves:

- **3× size reduction** while preserving complete 3D structural information
- **Lossless reconstruction** with RMSD < 1e-4 Å
- **State-of-the-art performance** on structure-based drug design (Vina score: -7.21)
- **Unified multimodal architecture** integrating proteins, ligands, and text

## 🔬 RCMT Format

RCMT (Reversible Compact Molecular Text) is a text-based representation for 3D molecular structures.

### Format Structure

```
ATOM_SECTION # BOND_SECTION
```

- **Atoms**: `SYMBOL@X,Y,Z` (4 decimal precision)
- **Bonds**: `ATOM1-ATOM2:ORDER` (0=unspecified, 1=single, 2=double, 3=triple, 4=aromatic)

### Example

**Ethanol (CCO)**:
```
C@0.0000,0.0000,0.0000 C@1.5200,0.0000,0.0000 O@2.0340,1.3200,0.0000 H@-0.3633,-0.8858,0.5130 # 0-1:1 0-2:1 1-2:1
```

## 📦 Installation

```bash
# Clone repository
git clone https://github.com/yourusername/Chem3DLLM.git
cd Chem3DLLM

# Install dependencies
pip install -r requirements.txt
```



### Convert SDF to RCMT Format

```python
from sdf2text import sdf_to_compact_text

compact_text = sdf_to_compact_text(mol)
```

### Convert RCMT to Molecule

```python
from sdf2text import compact_text_to_mol

mol = compact_text_to_mol(compact_text)
```

### Prepare Training Data

```python
from sdf2text import convert_qm9_sdf_to_llamafactory_json

convert_qm9_sdf_to_llamafactory_json(
    sdf_path="molecules.sdf",
    output_json_path="training_data.json",
    max_mols=10000
)
```

Output format:
```json
{
  "instruction": "Convert the molecular SMILES to compact 3D representation.",
  "input": "CCO",
  "output": "C@0.0000,0.0000,0.0000 C@1.5200,0.0000,0.0000 # 0-1:1"
}
```

### Test Conversion Quality

```python
from sdf2text import test_compact_roundtrip

test_compact_roundtrip(sdf_path="molecule.sdf", index=0)
```

### Validate Dataset

```python
from sdf2text import validate_sdf_roundtrip_with_proper_indexing

results = validate_sdf_roundtrip_with_proper_indexing(
    original_sdf_path="original.sdf",
    json_path="converted.json",
    restored_sdf_path="restored.sdf"
)
```



## 📝 Citation

```bibtex
@article{jiang2025chem3dllm,
  title={Chem3dllm: 3d multimodal large language models for chemistry},
  author={Jiang, Lei and Sun, Shuzhou and Qi, Biqing and Fu, Yuchen and Xu, Xiaohua and Li, Yuqiang and Zhou, Dongzhan and Fu, Tianfan},
  journal={arXiv preprint arXiv:2508.10696},
  year={2025}
}
```

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

---

**Chem3DLLM**: Bridging 3D Molecular Geometry and Large Language Models
