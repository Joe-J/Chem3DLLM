from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import AllChem, Descriptors, QED
import os
import torch
import numpy as np
from transformers import AutoTokenizer
from transformers.models.qwen2 import Qwen2ForCausalLM
from llamafactory.protein_support.custom_protein_dataset import ProteinMoleculeDataset
from llamafactory.protein_support.patch_model import add_protein_support_to_model

try:
    from openbabel import openbabel as ob
    from openbabel import pybel
    OPENBABEL_AVAILABLE = True
    print("✅ OpenBabel available for molecule repair")
except ImportError:
    OPENBABEL_AVAILABLE = False
    print("⚠️ OpenBabel not available. Install with: conda install -c conda-forge openbabel")

NUM_SAMPLES = 10
MAX_NEW_TOKENS = 1024
TOP_P = 0.7
TEMPERATURE = 0.7
START_IDX = 0
# def compact_text_to_mol(compact_text, sanitize=True):
#     """
#     从紧凑文本重建分子
#     """
#     try:
#         # 分离原子信息和键信息
#         if '#' in compact_text:
#             atoms_part, bonds_part = compact_text.split('#', 1)
#         else:
#             atoms_part = compact_text
#             bonds_part = ""
        
#         # 解析原子信息 (格式: Element@x,y,z)
#         atom_tokens = atoms_part.strip().split()
        
#         mol = Chem.RWMol()
#         atom_positions = []
        
#         # 添加原子
#         for atom_token in atom_tokens:
#             if '@' in atom_token:
#                 element, coords_str = atom_token.split('@')
#                 x, y, z = map(float, coords_str.split(','))
                
#                 atom = Chem.Atom(element)
#                 atom_idx = mol.AddAtom(atom)
#                 atom_positions.append((x, y, z))
        
#         # 解析键信息 (格式: atom1-atom2:bond_type)
#         if bonds_part.strip():
#             bond_tokens = bonds_part.strip().split()
            
#             for bond_token in bond_tokens:
#                 if ':' in bond_token:
#                     atoms_str, bond_type_str = bond_token.split(':')
#                     atom1_idx, atom2_idx = map(int, atoms_str.split('-'))
                    
#                     # 确保原子索引有效
#                     if atom1_idx >= mol.GetNumAtoms() or atom2_idx >= mol.GetNumAtoms():
#                         continue
                    
#                     # 解析键类型
#                     if bond_type_str == '1':
#                         bond_type = Chem.BondType.SINGLE
#                     elif bond_type_str == '2':
#                         bond_type = Chem.BondType.DOUBLE
#                     elif bond_type_str == '3':
#                         bond_type = Chem.BondType.TRIPLE
#                     elif bond_type_str == '4':
#                         bond_type = Chem.BondType.AROMATIC
#                     else:
#                         bond_type = Chem.BondType.SINGLE
                    
#                     mol.AddBond(atom1_idx, atom2_idx, bond_type)
        
#         # 设置3D坐标
#         if atom_positions:
#             conf = Chem.Conformer(mol.GetNumAtoms())
#             for i, (x, y, z) in enumerate(atom_positions):
#                 conf.SetAtomPosition(i, (x, y, z))
#             mol.AddConformer(conf)
        
#         # 转换为只读分子
#         mol = mol.GetMol()
        
#         # 尝试清理分子
#         if sanitize:
#             try:
#                 Chem.SanitizeMol(mol)
#             except:
#                 return None
                
#         return mol
        
#     except Exception as e:
#         return None

def sanitize_molecule_progressive(mol, debug=False):
    """
    渐进式分子清理：从严格到宽松，集成直接OpenBabel修复
    """
    if mol is None:
        return None
    
    # 策略1: 完全清理
    try:
        mol_copy = Chem.Mol(mol)
        Chem.SanitizeMol(mol_copy)
        if debug:
            print("  ✅ Full sanitization successful")
        return mol_copy
    except Exception as e:
        if debug:
            print(f"  ⚠️ Full sanitization failed: {e}")
    
    # 策略2: 跳过价态检查
    try:
        mol_copy = Chem.Mol(mol)
        Chem.SanitizeMol(mol_copy, 
                        sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ 
                        Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        if debug:
            print("  ✅ Sanitization without valence check successful")
        return mol_copy
    except Exception as e:
        if debug:
            print(f"  ⚠️ Sanitization without valence check failed: {e}")
    
    # 策略3: 使用OpenBabel直接修复（新增）
    if OPENBABEL_AVAILABLE:
        repaired_mol = repair_molecule_with_openbabel_direct(mol, debug=debug)
        if repaired_mol != mol:  # 如果有修复
            try:
                Chem.SanitizeMol(repaired_mol)
                if debug:
                    print("  ✅ OpenBabel direct repair + sanitization successful")
                return repaired_mol
            except Exception as e:
                if debug:
                    print(f"  ⚠️ OpenBabel repaired molecule sanitization failed: {e}")
                # 即使清理失败，也返回修复后的分子
                if debug:
                    print("  ✅ Using OpenBabel repaired molecule without full sanitization")
                return repaired_mol
    
    # 策略4: 只进行基本清理
    try:
        mol_copy = Chem.Mol(mol)
        Chem.SanitizeMol(mol_copy, 
                        sanitizeOps=Chem.SanitizeFlags.SANITIZE_FINDRADICALS | 
                        Chem.SanitizeFlags.SANITIZE_SETAROMATICITY)
        if debug:
            print("  ✅ Basic sanitization successful")
        return mol_copy
    except Exception as e:
        if debug:
            print(f"  ⚠️ Basic sanitization failed: {e}")
    
    # 策略5: 返回未清理的分子（最后手段）
    if debug:
        print("  ⚠️ Using unsanitized molecule as last resort")
    return mol

def compact_text_to_mol(compact_text, sanitize=True, debug=False):
    """
    从紧凑文本重建分子
    """
    if debug:
        print(f"  🔍 Input text: '{compact_text[:100]}{'...' if len(compact_text) > 100 else ''}'")
    
    try:
        # 检查输入是否为空
        if not compact_text or not compact_text.strip():
            if debug:
                print("  ❌ Empty or whitespace-only input")
            return None
        
        # 分离原子信息和键信息
        if '#' in compact_text:
            atoms_part, bonds_part = compact_text.split('#', 1)
        else:
            atoms_part = compact_text
            bonds_part = ""
        
        if debug:
            print(f"  📝 Atoms part: '{atoms_part.strip()[:50]}{'...' if len(atoms_part.strip()) > 50 else ''}'")
            print(f"  🔗 Bonds part: '{bonds_part.strip()[:50]}{'...' if len(bonds_part.strip()) > 50 else ''}'")
        
        # 解析原子信息 (格式: Element@x,y,z)
        atom_tokens = atoms_part.strip().split()
        
        if not atom_tokens:
            if debug:
                print("  ❌ No atom tokens found")
            return None
        
        mol = Chem.RWMol()
        atom_positions = []
        
        # 添加原子
        for i, atom_token in enumerate(atom_tokens):
            if '@' in atom_token:
                try:
                    element, coords_str = atom_token.split('@')
                    x, y, z = map(float, coords_str.split(','))
                    
                    atom = Chem.Atom(element)
                    atom_idx = mol.AddAtom(atom)
                    atom_positions.append((x, y, z))
                    
                    if debug and i < 3:  # 只打印前3个原子
                        print(f"    ⚛️  Atom {i}: {element} at ({x:.3f}, {y:.3f}, {z:.3f})")
                except ValueError as e:
                    if debug:
                        print(f"  ❌ Failed to parse atom token '{atom_token}': {e}")
                    return None
                except Exception as e:
                    if debug:
                        print(f"  ❌ Error adding atom '{atom_token}': {e}")
                    return None
            else:
                if debug:
                    print(f"  ⚠️  Invalid atom token format: '{atom_token}'")
        
        if debug:
            print(f"  ✅ Added {mol.GetNumAtoms()} atoms")
        
        # 解析键信息 (格式: atom1-atom2:bond_type)
        bonds_added = 0
        if bonds_part.strip():
            bond_tokens = bonds_part.strip().split()
            
            for bond_token in bond_tokens:
                if ':' in bond_token:
                    try:
                        atoms_str, bond_type_str = bond_token.split(':')
                        atom1_idx, atom2_idx = map(int, atoms_str.split('-'))
                        
                        # 确保原子索引有效
                        if atom1_idx >= mol.GetNumAtoms() or atom2_idx >= mol.GetNumAtoms():
                            if debug:
                                print(f"  ⚠️  Invalid atom indices in bond: {atom1_idx}-{atom2_idx} (max: {mol.GetNumAtoms()-1})")
                            continue
                        
                        # 解析键类型
                        if bond_type_str == '1':
                            bond_type = Chem.BondType.SINGLE
                        elif bond_type_str == '2':
                            bond_type = Chem.BondType.DOUBLE
                        elif bond_type_str == '3':
                            bond_type = Chem.BondType.TRIPLE
                        elif bond_type_str == '4':
                            bond_type = Chem.BondType.AROMATIC
                        else:
                            bond_type = Chem.BondType.SINGLE
                        
                        mol.AddBond(atom1_idx, atom2_idx, bond_type)
                        bonds_added += 1
                        
                    except ValueError as e:
                        if debug:
                            print(f"  ❌ Failed to parse bond token '{bond_token}': {e}")
                        continue
                    except Exception as e:
                        if debug:
                            print(f"  ❌ Error adding bond '{bond_token}': {e}")
                        continue
        
        if debug:
            print(f"  🔗 Added {bonds_added} bonds")
        
        # 设置3D坐标
        if atom_positions:
            conf = Chem.Conformer(mol.GetNumAtoms())
            for i, (x, y, z) in enumerate(atom_positions):
                conf.SetAtomPosition(i, (x, y, z))
            mol.AddConformer(conf)
        
        # 转换为只读分子
        mol = mol.GetMol()
        
        if mol is None:
            if debug:
                print("  ❌ Failed to convert RWMol to Mol")
            return None
        
        # 尝试清理分子
        # if sanitize:
        #     try:
        #         Chem.SanitizeMol(mol)
        #         if debug:
        #             print("  ✅ Molecule sanitization successful")
        #     except Exception as e:
        #         if debug:
        #             print(f"  ❌ Sanitization failed: {e}")
        #         return None
        if sanitize:
            if debug:
                print("  🔧 Starting progressive sanitization...")
            mol = sanitize_molecule_progressive(mol, debug=debug)
            if mol is None:
                if debug:
                    print("  ❌ Progressive sanitization failed")
                return None
                
        return mol
        
    except Exception as e:
        if debug:
            print(f"  ❌ Unexpected error in compact_text_to_mol: {e}")
        return None


# def is_valid_molecule(mol):
#     """
#     检查分子是否有效，包括价态检查和基本结构验证
#     """
#     if mol is None:
#         return False, "Molecule is None"
    
#     try:
#         # 尝试清理分子
#         Chem.SanitizeMol(mol)
        
#         # 检查分子是否有原子
#         if mol.GetNumAtoms() == 0:
#             return False, "No atoms in molecule"
        
#         # 检查价态是否合理
#         for atom in mol.GetAtoms():
#             valence = atom.GetTotalValence()
#             max_valence = Chem.GetPeriodicTable().GetValenceList(atom.GetAtomicNum())[-1]
#             if valence > max_valence:
#                 return False, f"Invalid valence for atom {atom.GetSymbol()}: {valence} > {max_valence}"
        
#         return True, "Valid molecule"
#     except Exception as e:
#         return False, f"Sanitization failed: {str(e)}"

def is_valid_molecule(mol, skip_sanitization=False):
    """
    检查分子是否有效，包括价态检查和基本结构验证
    """
    if mol is None:
        return False, "Molecule is None"
    
    try:
        # 如果分子已经被修复过，跳过重新清理
        if not skip_sanitization:
            # 尝试清理分子
            Chem.SanitizeMol(mol)
        
        # 检查分子是否有原子
        if mol.GetNumAtoms() == 0:
            return False, "No atoms in molecule"
        
        # 检查价态是否合理（更宽松的检查）
        for atom in mol.GetAtoms():
            try:
                valence = atom.GetTotalValence()
                # 获取该元素的所有可能价态
                possible_valences = Chem.GetPeriodicTable().GetValenceList(atom.GetAtomicNum())
                if valence not in possible_valences:
                    # 如果不在标准价态列表中，检查是否超过最大值
                    max_valence = max(possible_valences) if possible_valences else 8
                    if valence > max_valence + 2:  # 允许一定的容错
                        return False, f"Invalid valence for atom {atom.GetSymbol()}: {valence}"
            except:
                # 如果价态检查失败，继续其他检查
                pass
        
        return True, "Valid molecule"
    except Exception as e:
        return False, f"Validation failed: {str(e)}"

def lipinski_filter(mol, verbose=False):
    """
    Lipinski规则过滤：分子量≤500, LogP≤5, 氢键供体≤5, 氢键受体≤10
    """
    if mol is None:
        return False, "Molecule is None"
    
    try:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd = Descriptors.NumHDonors(mol)
        hba = Descriptors.NumHAcceptors(mol)
        
        passed = (mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10)
        
        details = {
            'MW': (mw, mw <= 500),
            'LogP': (logp, logp <= 5),
            'HBD': (hbd, hbd <= 5),
            'HBA': (hba, hba <= 10)
        }
        
        if verbose:
            print(f"    Lipinski: MW={mw:.2f}({'✓' if mw <= 500 else '✗'}), LogP={logp:.2f}({'✓' if logp <= 5 else '✗'}), HBD={hbd}({'✓' if hbd <= 5 else '✗'}), HBA={hba}({'✓' if hba <= 10 else '✗'})")
        
        return passed, details
    except Exception as e:
        if verbose:
            print(f"    Lipinski: Error - {str(e)}")
        return False, str(e)

def qed_filter(mol, threshold=0.5, verbose=False):
    """
    QED (Quantitative Estimate of Drug-likeness) 过滤
    """
    if mol is None:
        return False, "Molecule is None"
    
    try:
        qed_score = QED.qed(mol)
        passed = qed_score >= threshold
        
        if verbose:
            print(f"    QED: score={qed_score:.3f}({'✓' if passed else '✗'}, threshold={threshold})")
        
        return passed, qed_score
    except Exception as e:
        if verbose:
            print(f"    QED: Error - {str(e)}")
        return False, str(e)

def sa_filter(mol, threshold=3.0, verbose=False):
    """
    合成可达性 (Synthetic Accessibility) 过滤
    注意：需要安装 rdkit-pypi 或使用自定义SA计算
    """
    if mol is None:
        return False, "Molecule is None"
    
    try:
        # 这里使用一个简化的SA评估，基于分子复杂度
        # 实际使用中可以替换为更精确的SA计算方法
        num_rings = Descriptors.RingCount(mol)
        num_heteroatoms = Descriptors.NumHeteroatoms(mol)
        num_rotatable_bonds = Descriptors.NumRotatableBonds(mol)
        
        # 简化的SA评分（分数越低越容易合成）
        sa_score = (num_rings * 0.5 + num_heteroatoms * 0.3 + num_rotatable_bonds * 0.1)
        passed = sa_score <= threshold
        
        if verbose:
            print(f"    SA: score={sa_score:.2f}({'✓' if passed else '✗'}, threshold={threshold}) [rings={num_rings}, hetero={num_heteroatoms}, rotatable={num_rotatable_bonds}]")
        
        return passed, sa_score
    except Exception as e:
        if verbose:
            print(f"    SA: Error - {str(e)}")
        return False, str(e)

def drug_like_filter(mol, use_lipinski=True, use_qed=True, use_sa=True, 
                    qed_threshold=0.5, sa_threshold=3.0, verbose=False):
    """
    综合药物化学性质过滤
    """
    if mol is None:
        if verbose:
            print("  Drug-like filter: Molecule is None")
        return False, "Molecule is None"
    
    if verbose:
        smiles = Chem.MolToSmiles(mol) if mol else "N/A"
        print(f"  Drug-like filter for: {smiles[:50]}{'...' if len(smiles) > 50 else ''}")
    
    filters_passed = []
    filters_failed = []
    filter_details = {}
    
    if use_lipinski:
        passed, details = lipinski_filter(mol, verbose=verbose)
        if passed:
            filters_passed.append("Lipinski")
        else:
            filters_failed.append("Lipinski")
        filter_details['Lipinski'] = details
    
    if use_qed:
        passed, details = qed_filter(mol, qed_threshold, verbose=verbose)
        if passed:
            filters_passed.append("QED")
        else:
            filters_failed.append("QED")
        filter_details['QED'] = details
    
    if use_sa:
        passed, details = sa_filter(mol, sa_threshold, verbose=verbose)
        if passed:
            filters_passed.append("SA")
        else:
            filters_failed.append("SA")
        filter_details['SA'] = details
    
    # 如果所有启用的过滤器都通过，则认为分子符合药物化学性质
    all_passed = len(filters_failed) == 0
    
    if verbose:
        if all_passed:
            print(f"  ✅ Overall result: PASSED ({', '.join(filters_passed)})")
        else:
            print(f"  ❌ Overall result: FAILED ({', '.join(filters_failed)})")
        print("  " + "-"*50)
    
    if all_passed:
        return True, f"Passed filters: {', '.join(filters_passed)}"
    else:
        return False, f"Failed filters: {', '.join(filters_failed)}"

import tempfile
from openbabel import openbabel

def write_xyz_file(coords, atom_types, filename):
    """
    写入XYZ文件
    """
    out = f"{len(coords)}\n\n"
    assert len(coords) == len(atom_types)
    for i in range(len(coords)):
        out += f"{atom_types[i]} {coords[i, 0]:.3f} {coords[i, 1]:.3f} {coords[i, 2]:.3f}\n"
    with open(filename, 'w') as f:
        f.write(out)

def repair_molecule_with_openbabel_direct(mol, debug=False):
    """
    使用OpenBabel直接修复分子结构，借鉴molecule_builder.py的process_molecule函数
    添加完整的分子修复、优化和过滤流程
    """
    if not OPENBABEL_AVAILABLE or mol is None:
        return mol
    
    try:
        if debug:
            print("  🔧 Attempting comprehensive molecule repair...")
        
        # Step 1: 基础修复 - 提取原子坐标和类型
        if mol.GetNumConformers() == 0:
            if debug:
                print("    ⚠️ No conformer found, cannot extract coordinates")
            return mol
        
        conf = mol.GetConformer()
        positions = []
        atom_types = []
        
        for atom in mol.GetAtoms():
            pos = conf.GetAtomPosition(atom.GetIdx())
            positions.append([pos.x, pos.y, pos.z])
            atom_types.append(atom.GetSymbol())
        
        positions = np.array(positions)
        
        if debug:
            print(f"    📍 Extracted {len(positions)} atoms: {set(atom_types)}")
        
        # Step 2: OpenBabel修复
        repaired_mol = None
        with tempfile.NamedTemporaryFile(suffix='.xyz', delete=False) as tmp_xyz:
            xyz_file = tmp_xyz.name
        
        with tempfile.NamedTemporaryFile(suffix='.sdf', delete=False) as tmp_sdf:
            sdf_file = tmp_sdf.name
        
        try:
            # 写入XYZ文件
            write_xyz_file(positions, atom_types, xyz_file)
            
            # 使用OpenBabel转换XYZ到SDF（自动添加键）
            obConversion = openbabel.OBConversion()
            obConversion.SetInAndOutFormats("xyz", "sdf")
            ob_mol = openbabel.OBMol()
            
            # 读取XYZ文件
            if not obConversion.ReadFile(ob_mol, xyz_file):
                if debug:
                    print("    ❌ Failed to read XYZ file")
                return mol
            
            # 写入SDF文件（OpenBabel会自动添加键）
            if not obConversion.WriteFile(ob_mol, sdf_file):
                if debug:
                    print("    ❌ Failed to write SDF file")
                return mol
            
            # 使用RDKit读取修复后的SDF文件
            supplier = Chem.SDMolSupplier(sdf_file, sanitize=False)
            if len(supplier) == 0:
                if debug:
                    print("    ❌ No molecules in SDF file")
                return mol
            
            tmp_mol = supplier[0]
            if tmp_mol is None:
                if debug:
                    print("    ❌ Failed to read molecule from SDF")
                return mol
            
            # 重建分子（移除自由基的解决方案）
            repaired_mol = Chem.RWMol()
            
            # 添加原子
            for atom in tmp_mol.GetAtoms():
                repaired_mol.AddAtom(Chem.Atom(atom.GetSymbol()))
            
            # 添加构象
            if tmp_mol.GetNumConformers() > 0:
                repaired_mol.AddConformer(tmp_mol.GetConformer(0))
            
            # 添加键
            for bond in tmp_mol.GetBonds():
                repaired_mol.AddBond(
                    bond.GetBeginAtomIdx(), 
                    bond.GetEndAtomIdx(),
                    bond.GetBondType()
                )
            
            repaired_mol = repaired_mol.GetMol()
            
        finally:
            # 清理临时文件
            try:
                os.unlink(xyz_file)
                os.unlink(sdf_file)
            except:
                pass
        
        if repaired_mol is None:
            if debug:
                print("    ❌ OpenBabel repair failed")
            return mol
        
        # Step 3: 借鉴molecule_builder.py的process_molecule进行后处理
        processed_mol = process_molecule_advanced(
            repaired_mol, 
            add_hydrogens=True,
            sanitize=True, 
            relax_iter=50,  # UFF优化迭代次数
            largest_frag=True,  # 保留最大片段
            debug=debug
        )
        
        if processed_mol is not None:
            if debug:
                print(f"    ✅ Complete repair successful: {processed_mol.GetNumAtoms()} atoms, {processed_mol.GetNumBonds()} bonds")
            return processed_mol
        else:
            if debug:
                print("    ⚠️ Post-processing failed, returning basic repair")
            return repaired_mol
            
    except Exception as e:
        if debug:
            print(f"  ❌ Comprehensive repair error: {e}")
        return mol

def process_molecule_advanced(rdmol, add_hydrogens=False, sanitize=False, relax_iter=0,
                             largest_frag=False, debug=False):
    """
    借鉴molecule_builder.py的process_molecule函数进行高级分子处理
    Apply filters to an RDKit molecule. Makes a copy first.
    """
    if rdmol is None:
        return None
        
    try:
        # Create a copy
        mol = Chem.Mol(rdmol)
        
        if debug:
            print(f"    🔬 Processing molecule: {mol.GetNumAtoms()} atoms, {mol.GetNumBonds()} bonds")
        
        # Step 1: Sanitization
        if sanitize:
            try:
                Chem.SanitizeMol(mol)
                if debug:
                    print("    ✅ Sanitization successful")
            except ValueError as e:
                if debug:
                    print(f"    ⚠️ Sanitization failed: {e}")
                return None
        
        # Step 2: Add hydrogens if requested
        if add_hydrogens:
            try:
                mol = Chem.AddHs(mol, addCoords=(len(mol.GetConformers()) > 0))
                if debug:
                    print(f"    ✅ Added hydrogens: {mol.GetNumAtoms()} atoms")
            except Exception as e:
                if debug:
                    print(f"    ⚠️ Failed to add hydrogens: {e}")
        
        # Step 3: Keep largest fragment if requested
        if largest_frag:
            try:
                mol_frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
                if len(mol_frags) > 1:
                    mol = max(mol_frags, default=mol, key=lambda m: m.GetNumAtoms())
                    if debug:
                        print(f"    ✅ Selected largest fragment: {mol.GetNumAtoms()} atoms")
                    
                    if sanitize:
                        # sanitize the updated molecule
                        try:
                            Chem.SanitizeMol(mol)
                        except ValueError:
                            if debug:
                                print("    ⚠️ Fragment sanitization failed")
                            return None
            except Exception as e:
                if debug:
                    print(f"    ⚠️ Fragment selection failed: {e}")
        
        # Step 4: UFF optimization if requested
        if relax_iter > 0:
            try:
                from rdkit.Chem import AllChem
                from rdkit.Chem.rdForceFieldHelpers import UFFHasAllMoleculeParams, UFFOptimizeMolecule
                
                if not UFFHasAllMoleculeParams(mol):
                    if debug:
                        print("    ⚠️ UFF parameters not available for all atoms")
                    return mol  # 返回未优化的分子而不是None
                
                # 确保有3D坐标
                if mol.GetNumConformers() == 0:
                    AllChem.EmbedMolecule(mol, randomSeed=42)
                
                more_iterations_required = UFFOptimizeMolecule(mol, maxIters=relax_iter)
                if more_iterations_required:
                    if debug:
                        print(f"    ⚠️ UFF optimization: max iterations ({relax_iter}) reached")
                else:
                    if debug:
                        print(f"    ✅ UFF optimization completed")
                
                if sanitize:
                    # sanitize the updated molecule
                    try:
                        Chem.SanitizeMol(mol)
                    except ValueError:
                        if debug:
                            print("    ⚠️ Post-optimization sanitization failed")
                        return None
                        
            except Exception as e:
                if debug:
                    print(f"    ⚠️ UFF optimization failed: {e}")
                return mol  # 返回未优化的分子
        
        # Step 5: 额外的分子质量检查
        if not filter_rd_mol_advanced(mol, debug=debug):
            if debug:
                print("    ❌ Molecule failed quality filters")
            return None
        
        return mol
        
    except Exception as e:
        if debug:
            print(f"    ❌ Process molecule error: {e}")
        return None


def filter_rd_mol_advanced(rdmol, debug=False):
    """
    高级分子质量过滤，借鉴molecule_builder.py的filter_rd_mol函数
    Filter out problematic molecules
    """
    if rdmol is None:
        return False
        
    try:
        # 检查原子数量
        num_atoms = rdmol.GetNumAtoms()
        if num_atoms < 3 or num_atoms > 100:  # 合理的原子数量范围
            if debug:
                print(f"    ❌ Invalid atom count: {num_atoms}")
            return False
        
        # 检查3-3环相交（来自molecule_builder.py）
        ring_info = rdmol.GetRingInfo()
        rings = [set(r) for r in ring_info.AtomRings()]
        
        # 3-3 ring intersection check
        for i, ring_a in enumerate(rings):
            if len(ring_a) != 3:
                continue
            for j, ring_b in enumerate(rings):
                if i <= j:
                    continue
                inter = ring_a.intersection(ring_b)
                if (len(ring_b) == 3) and (len(inter) > 0): 
                    if debug:
                        print("    ❌ Found problematic 3-3 ring intersection")
                    return False
        
        # 检查分子连通性
        mol_frags = Chem.GetMolFrags(rdmol)
        if len(mol_frags) > 3:  # 允许少量片段
            if debug:
                print(f"    ❌ Too many fragments: {len(mol_frags)}")
            return False
        
        # 检查是否有过多的自由基
        num_radicals = sum(1 for atom in rdmol.GetAtoms() if atom.GetNumRadicalElectrons() > 0)
        if num_radicals > 2:
            if debug:
                print(f"    ❌ Too many radicals: {num_radicals}")
            return False
        
        if debug:
            print("    ✅ Molecule passed quality filters")
        return True
        
    except Exception as e:
        if debug:
            print(f"    ❌ Filter error: {e}")
        return False


from accelerate import Accelerator
from concurrent.futures import ThreadPoolExecutor
import torch

def generate_with_validation(model, tokenizer, inputs_embeds, attention_mask,
                              NUM_SAMPLES=10,batch_size=2, max_attempts=1, MAX_NEW_TOKENS=MAX_NEW_TOKENS,
                              TOP_P=TOP_P, TEMPERATURE=TEMPERATURE):
    """
    修复多GPU并行的分子生成函数
    """
    model.eval()
    valid_molecules = []
    attempt = 0
    
    # 获取模型设备
    if hasattr(model, 'device'):
        device = model.device
    elif hasattr(model, 'module'):
        device = next(model.module.parameters()).device
    else:
        device = next(model.parameters()).device
    
    # 确保输入在正确设备上
    inputs_embeds = inputs_embeds.to(device)
    attention_mask = attention_mask.to(device)

    while len(valid_molecules) < NUM_SAMPLES and attempt < max_attempts:
        attempt += 1
        remaining_samples = NUM_SAMPLES - len(valid_molecules)
        # batch_size = min(remaining_samples, 8)  # 控制批次大小

        with torch.no_grad():
            # 检查输入是否已经是批处理格式
            if inputs_embeds.dim() == 3 and inputs_embeds.size(0) > 1:
                # 已经是批处理输入，直接使用
                batch_inputs_embeds = inputs_embeds
                batch_attention_mask = attention_mask
                print(f"🔄 使用批处理输入: batch_size={batch_inputs_embeds.size(0)}")
            else:
                # 单个输入，扩展为批处理
                batch_inputs_embeds = inputs_embeds.repeat(batch_size, 1, 1)
                batch_attention_mask = attention_mask.repeat(batch_size, 1)
                print(f"🔄 扩展单个输入为批处理: batch_size={batch_size}")
            
            # 处理DataParallel包装的模型
            if hasattr(model, 'module'):
                # DataParallel包装的模型
                outputs = model.module.generate(
                    inputs_embeds=batch_inputs_embeds,
                    attention_mask=batch_attention_mask,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=True,
                    top_p=TOP_P,
                    temperature=TEMPERATURE,
                    num_return_sequences=1,
                    eos_token_id=tokenizer.eos_token_id,
                )
            else:
                # 普通模型
                outputs = model.generate(
                    inputs_embeds=batch_inputs_embeds,
                    attention_mask=batch_attention_mask,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=True,
                    top_p=TOP_P,
                    temperature=TEMPERATURE,
                    num_return_sequences=1,
                    eos_token_id=tokenizer.eos_token_id,
                )

        # 批量解码
        decoded_batch = tokenizer.batch_decode(outputs, skip_special_tokens=True)

        # 多线程并行验证分子
        with ThreadPoolExecutor(max_workers=4) as executor:
            validation_results = list(executor.map(
                lambda text: validate_single_molecule(text, attempt),
                decoded_batch
            ))

        # 收集有效分子
        for result in validation_results:
            if result is not None:
                valid_molecules.append(result)
                if len(valid_molecules) >= NUM_SAMPLES:
                    break

    return valid_molecules

def validate_single_molecule(text, attempt_num):
    """
    单个分子验证函数，用于并行处理
    """
    # 提取分子文本部分
    if "<|im_start|>assistant" in text:
        mol_text = text.split("<|im_start|>assistant")[-1].strip()
    else:
        mol_text = text
    
    # 转换为分子对象并验证
    mol = compact_text_to_mol(mol_text, debug=False)
    is_valid, reason = is_valid_molecule(mol, skip_sanitization=True)
    
    if is_valid:
        # 高级分子处理
        processed_mol = process_molecule_advanced(
            mol,
            add_hydrogens=True,      # 添加氢原子
            sanitize=True,           # 净化分子
            relax_iter=200,          # UFF优化200步
            largest_frag=True,       # 保留最大片段
            debug=False               # 启用调试
        )
        
        if processed_mol is None:
            print(f"  ❌ 分子处理失败")
            return None

        # 添加高级过滤检查
        if not filter_rd_mol_advanced(processed_mol, debug=True):
            print(f"  ❌ 分子未通过高级质量检查")
            return None
    
        is_drug_like, drug_reason = drug_like_filter(
            processed_mol, 
            use_lipinski=False, 
            use_qed=True, 
            use_sa=True,
            qed_threshold=0.01,
            sa_threshold=12,
            verbose=False
        )
        
        if is_drug_like:
            print(f"  ✅ 分子通过药物相似性检查 - 原因: {drug_reason}")
            return (mol_text, processed_mol)
        else:
            print(f"  ❌ 分子未通过药物相似性检查 - 原因: {drug_reason}")
    
    return None
 

def save_text_and_sdf(valid_molecules, pdb_id, output_dir):
    """
    保存text文件和对应的sdf文件
    """
    import os
    from rdkit import Chem
    
    # 保存text文件
    text_path = os.path.join(output_dir, f"{pdb_id}_pocket_gen.txt")
    with open(text_path, "w", encoding="utf-8") as f:
        for mol_text, mol in valid_molecules:
            f.write(mol_text + "\n")
    
    # 保存sdf文件
    sdf_path = os.path.join(output_dir, f"{pdb_id}_pocket_gen.sdf")
    writer = Chem.SDWriter(sdf_path)
    for i, (mol_text, mol) in enumerate(valid_molecules):
        if mol is not None:
            mol.SetProp("_Name", f"{pdb_id}_mol_{i}")
            mol.SetProp("original_text", mol_text)
            writer.write(mol)
    writer.close()
    
    return text_path, sdf_path