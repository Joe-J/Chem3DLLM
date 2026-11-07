import os
import re
import tempfile
import numpy as np
import torch
from pathlib import Path
import argparse
import pandas as pd
from rdkit import Chem
from tqdm import tqdm
import json
import logging
import subprocess

# 设置日志 - 改为DEBUG级别
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

try:
    import utils
except ModuleNotFoundError as e:
    logger.warning(f"utils module not found: {e}")


def calculate_smina_score(pdb_file, sdf_file):
    """计算SMINA评分"""
    try:
        out = os.popen(f'smina.static -l {sdf_file} -r {pdb_file} '
                       f'--score_only').read()
        matches = re.findall(
            r"Affinity:[ ]+([+-]?[0-9]*[.]?[0-9]+)[ ]+\(kcal/mol\)", out)
        return [float(x) for x in matches]
    except Exception as e:
        logger.error(f"SMINA评分计算失败: {e}")
        return [np.nan]


def smina_score(rdmols, receptor_file):
    """
    计算SMINA评分
    :param rdmols: RDKit分子对象列表
    :param receptor_file: 受体文件路径或路径列表
    :return: 每个分子的SMINA评分列表
    """
    if isinstance(receptor_file, list):
        scores = []
        for mol, rec_file in zip(rdmols, receptor_file):
            with tempfile.NamedTemporaryFile(suffix='.sdf') as tmp:
                tmp_file = tmp.name
                if 'utils' in globals():
                    utils.write_sdf_file(tmp_file, [mol])
                else:
                    # 备用写入方法
                    writer = Chem.SDWriter(tmp_file)
                    writer.write(mol)
                    writer.close()
                scores.extend(calculate_smina_score(rec_file, tmp_file))
    else:
        with tempfile.NamedTemporaryFile(suffix='.sdf') as tmp:
            tmp_file = tmp.name
            if 'utils' in globals():
                utils.write_sdf_file(tmp_file, rdmols)
            else:
                # 备用写入方法
                writer = Chem.SDWriter(tmp_file)
                for mol in rdmols:
                    writer.write(mol)
                writer.close()
            scores = calculate_smina_score(receptor_file, tmp_file)

    return scores


# def sdf_to_pdbqt(sdf_file, pdbqt_outfile, mol_id):
#     """将SDF文件转换为PDBQT格式"""
#     try:
#         cmd = f'obabel {sdf_file} -O {pdbqt_outfile} -f {mol_id + 1} -l {mol_id + 1}'
#         result = os.popen(cmd).read()
#         if not Path(pdbqt_outfile).exists():
#             raise FileNotFoundError(f"PDBQT文件生成失败: {pdbqt_outfile}")
#         return pdbqt_outfile
#     except Exception as e:
#         logger.error(f"SDF转PDBQT失败: {e}")
#         raise

def sdf_to_pdbqt(sdf_file, pdbqt_outfile, mol_id):
    """将SDF文件转换为PDBQT格式"""
    max_retries = 1
    
    for attempt in range(max_retries):
        try:
            cmd = f'obabel {sdf_file} -O {pdbqt_outfile} -f {mol_id + 1} -l {mol_id + 1} --gen3d'
            logger.debug(f"执行命令 (尝试 {attempt + 1}): {cmd}")
            
            # 使用subprocess获取更详细的错误信息
            import subprocess
            # result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            try:
                # 30 秒超时
                result = subprocess.run(
                    cmd,
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=30
                )
            except subprocess.TimeoutExpired:
                logger.warning("obabel 超时，终止该分子处理")
                raise RuntimeError("obabel 处理超时，跳过该分子")
            
            if result.returncode != 0:
                logger.warning(f"obabel警告/错误: {result.stderr}")
            
            # 检查转换是否成功
            if not Path(pdbqt_outfile).exists():
                logger.error(f"PDBQT文件生成失败: {pdbqt_outfile}")
                logger.error(f"obabel命令: {cmd}")
                logger.error(f"obabel输出: {result.stdout}")
                logger.error(f"obabel错误: {result.stderr}")
                if attempt == max_retries - 1:
                    raise FileNotFoundError(f"PDBQT文件生成失败: {pdbqt_outfile}")
                continue
            
            # 验证PDBQT文件格式
            if not _validate_pdbqt_file(pdbqt_outfile):
                logger.error(f"生成的PDBQT文件格式无效: {pdbqt_outfile}")
                Path(pdbqt_outfile).unlink()  # 删除无效文件
                if attempt == max_retries - 1:
                    raise ValueError(f"PDBQT文件格式无效: {pdbqt_outfile}")
                continue
                
            return pdbqt_outfile
            
        except Exception as e:
            logger.error(f"SDF转PDBQT失败 (尝试 {attempt + 1}): {e}")
            # 清理可能生成的无效文件
            if Path(pdbqt_outfile).exists():
                Path(pdbqt_outfile).unlink()
            
            if attempt == max_retries - 1:
                raise
            
    raise RuntimeError(f"经过 {max_retries} 次尝试后仍无法生成有效的PDBQT文件")
    
def _validate_pdbqt_file(pdbqt_file):
    """验证PDBQT文件格式是否正确"""
    try:
        with open(pdbqt_file, 'r') as f:
            lines = f.readlines()
            
        # 基本格式检查
        if len(lines) < 3:
            logger.warning(f"PDBQT文件行数过少: {len(lines)}")
            return False
            
        # 检查是否包含必要的标签
        has_atom = any(line.startswith('ATOM') or line.startswith('HETATM') for line in lines)
        has_torsdof = any(line.startswith('TORSDOF') for line in lines)
        
        if not has_atom:
            logger.warning("PDBQT文件缺少ATOM/HETATM记录")
            return False
            
        # 检查是否有无效字符或格式错误
        valid_tags = ['REMARK', 'ROOT', 'ENDROOT', 'BRANCH', 'ENDBRANCH', 
                     'ATOM', 'HETATM', 'TORSDOF', 'MODEL', 'ENDMDL']
        
        for i, line in enumerate(lines, 1):
            line = line.strip()
            if not line:  # 跳过空行
                continue
                
            # 检查行是否以有效标签开始
            if not any(line.startswith(tag) for tag in valid_tags):
                logger.error(f"PDBQT文件第{i}行包含无效标签: {line[:20]}...")
                return False
                
            # 检查ATOM/HETATM行的格式
            if line.startswith(('ATOM', 'HETATM')):
                if len(line) < 78:  # PDBQT格式要求最少78个字符
                    logger.error(f"PDBQT文件第{i}行格式不正确（长度不足）: {line}")
                    return False
                    
        return True
        
    except Exception as e:
        logger.error(f"验证PDBQT文件时出错: {e}")
        return False


import numpy as np

def calculate_binding_box(mol, default_size=20.0, buffer=8.0):
    """
    根据配体自动估算对接盒子的位置和尺寸。
    
    Args:
        mol: RDKit Mol 对象，需含 3D 坐标
        default_size: 最小 box 大小
        buffer: 每个方向添加的缓冲距离
    
    Returns:
        (center_x, center_y, center_z, size_x, size_y, size_z)
    """
    try:
 

        if not mol.GetNumConformers():
            raise ValueError("No conformer found in molecule.")
        
        pos = mol.GetConformer().GetPositions()
        center = pos.mean(axis=0)
        ligand_size = pos.ptp(axis=0)  # axis-wise max - min

        box_size = np.maximum(ligand_size + buffer, [default_size] * 3)
        box_size = np.minimum(box_size, [50.0] * 3)  # 不超过40Å

        return center[0], center[1], center[2], box_size[0], box_size[1], box_size[2]
    
    except Exception as e:
        print(f"⚠️ 计算失败，使用默认中心和大小: {e}")
        return 0.0, 0.0, 0.0, default_size, default_size, default_size



def extract_docking_coordinates(sdf_file):
    """
    从对接结果SDF文件中提取坐标信息
    
    Args:
        sdf_file: SDF文件路径
        
    Returns:
        list: 包含坐标信息的字典列表
    """
    try:
        suppl = Chem.SDMolSupplier(str(sdf_file))
        results = []
        
        for i, mol in enumerate(suppl):
            if mol is not None:
                coords = mol.GetConformer().GetPositions()
                atom_symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
                
                result = {
                    'pose_id': i + 1,
                    'coordinates': coords.tolist(),  # 转换为列表便于序列化
                    'atom_symbols': atom_symbols,
                    'num_atoms': mol.GetNumAtoms()
                }
                
                # 提取Vina得分信息
                try:
                    if mol.HasProp('VINA_RESULT'):
                        result['vina_score'] = float(mol.GetProp('VINA_RESULT'))
                except:
                    pass
                    
                results.append(result)
        
        return results
    except Exception as e:
        logger.error(f"提取坐标失败: {e}")
        return []


def translate_ligand_to_box_center(mol, target_center):
    """
    将配体坐标平移到目标对接盒子中心
    
    Args:
        mol: RDKit分子对象
        target_center: 目标中心坐标 (x, y, z)
    
    Returns:
        RDKit分子对象（坐标已平移）
    """
    try:
        # 获取当前分子的几何中心
        conf = mol.GetConformer()
        positions = conf.GetPositions()
        current_center = positions.mean(axis=0)
        
        # 计算平移向量
        translation = np.array(target_center) - current_center
        
        # 应用平移
        new_positions = positions + translation
        
        # 更新坐标
        for i, pos in enumerate(new_positions):
            conf.SetAtomPosition(i, pos)
            
        logger.info(f"配体已从 {current_center} 平移到 {target_center}")
        return mol
        
    except Exception as e:
        logger.error(f"配体坐标平移失败: {e}")
        return mol

def calculate_binding_box_with_receptor(receptor_file, default_center=None, default_size=20, buffer=8.0):
    """
    基于受体文件计算对接盒子参数
    
    Args:
        receptor_file: 受体PDB/PDBQT文件路径
        default_center: 默认对接中心坐标 (x, y, z)
        default_size: 默认盒子大小
        buffer: 缓冲区大小
    
    Returns:
        tuple: (center_x, center_y, center_z, size_x, size_y, size_z)
    """
    try:
        # 如果提供了默认中心，直接使用
        if default_center is not None:
            center = np.array(default_center)
            return center[0], center[1], center[2], default_size, default_size, default_size
            
        # 尝试从受体文件中提取活性位点信息
        # 这里可以根据具体需求实现，比如读取特定残基的坐标
        # 暂时使用默认值
        logger.warning("使用默认对接盒子中心 (0, 0, 0)")
        return 0.0, 0.0, 0.0, default_size, default_size, default_size
        
    except Exception as e:
        logger.error(f"计算受体对接盒子失败: {e}")
        return 0.0, 0.0, 0.0, default_size, default_size, default_size

def calculate_qvina2_score(receptor_file, sdf_file, out_dir, 
                          target_center=None, size=20, exhaustiveness=16,
                          return_rdmol=False, return_coordinates=False,
                          save_pdbqt=True):  # 新增参数
    """
    改进的QuickVina2评分计算函数，支持配体坐标平移
    
    Args:
        receptor_file: 受体文件路径
        sdf_file: 配体SDF文件路径
        out_dir: 输出目录
        size: 对接盒子默认大小
        exhaustiveness: 搜索精度
        return_rdmol: 是否返回RDKit分子对象
        return_coordinates: 是否返回对接坐标
        target_center: 目标对接中心坐标 (x, y, z)，如果提供则平移配体
    
    Returns:
        根据参数返回评分、分子对象和/或坐标
    """
    receptor_file = Path(receptor_file)
    sdf_file = Path(sdf_file)
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    
    # 准备受体文件
    if receptor_file.suffix == '.pdb':
        receptor_pdbqt_file = Path(out_dir, receptor_file.stem + '.pdbqt')
        if not receptor_pdbqt_file.exists():
            cmd = f'prepare_receptor4.py -r {receptor_file} -O {receptor_pdbqt_file}'
            result = os.popen(cmd).read()
            if not receptor_pdbqt_file.exists():
                logger.error(f"受体准备失败: {receptor_file}")
                raise FileNotFoundError(f"无法生成受体PDBQT文件: {receptor_pdbqt_file}")
    else:
        receptor_pdbqt_file = receptor_file

    scores = []
    rdmols = []
    coordinates = []
    
    try:
        suppl = Chem.SDMolSupplier(str(sdf_file), sanitize=False)
        
        for i, mol in enumerate(suppl):
            if mol is None:
                logger.warning(f"无法读取分子 {i} 从文件 {sdf_file}")
                scores.append(np.nan)
                if return_rdmol:
                    rdmols.append(None)
                if return_coordinates:
                    coordinates.append(None)
                continue
            
            ligand_name = f'{sdf_file.stem}_{i}'
            ligand_pdbqt_file = Path(out_dir, ligand_name + '.pdbqt')
            out_pdbqt_file = Path(out_dir, ligand_name + '_out.pdbqt')  # 添加这行
            out_sdf_file = Path(out_dir, ligand_name + '_out.sdf')      # 添加这行
            def get_pocket_center(pdbqt_file):
                coords = []
                with open(pdbqt_file) as f:
                    for line in f:
                        if line.startswith("ATOM") or line.startswith("HETATM"):
                            x = float(line[30:38])
                            y = float(line[38:46])
                            z = float(line[46:54])
                            coords.append([x, y, z])
                coords = np.array(coords)
                center = coords.mean(axis=0)
                return center[0], center[1], center[2]
            cx, cy, cz = get_pocket_center(receptor_pdbqt_file)
            target_center = [cx, cy, cz]
            
            # 检查是否已有结果文件
            if out_sdf_file.exists():
                try:
                    with open(out_sdf_file, 'r') as f:
                        lines = f.readlines()
                        vina_scores = [float(x.split()[2]) for x in lines if x.startswith(' VINA RESULT:')]
                        if vina_scores:
                            scores.append(min(vina_scores))
                            logger.info(f"使用已有结果: {ligand_name} = {min(vina_scores):.3f}")
                            
                            # 如果需要返回分子对象或坐标
                            if return_rdmol or return_coordinates:
                                try:
                                    result_suppl = Chem.SDMolSupplier(str(out_sdf_file))
                                    result_mol = next(iter(result_suppl))
                                    if return_rdmol:
                                        rdmols.append(result_mol)
                                    if return_coordinates:
                                        coords_data = extract_docking_coordinates(out_sdf_file)
                                        coordinates.append(coords_data)
                                except Exception as e:
                                    logger.error(f"提取已有结果失败: {e}")
                                    if return_rdmol:
                                        rdmols.append(None)
                                    if return_coordinates:
                                        coordinates.append(None)
                            continue
                except Exception as e:
                    logger.warning(f"读取已有结果失败: {e}")
            
            try:
                # 如果提供了目标中心，平移配体坐标
                if target_center is not None:
                    mol = translate_ligand_to_box_center(mol, target_center)
                    
                    # 保存平移后的配体到临时SDF文件
                    temp_sdf = Path(out_dir, f'{sdf_file.stem}_{i}_translated.sdf')
                    writer = Chem.SDWriter(str(temp_sdf))
                    writer.write(mol)
                    writer.close()
                    
                    try:
                        sdf_to_pdbqt(temp_sdf, ligand_pdbqt_file, 0)
                    except (FileNotFoundError, ValueError) as e:
                        logger.warning(f"跳过分子 {i}，转换失败: {e}")
                        scores.append(np.nan)
                        if return_rdmol:
                            rdmols.append(None)
                        if return_coordinates:
                            coordinates.append(None)
                        if temp_sdf.exists():
                            temp_sdf.unlink()
                        continue
                    
                    # 清理临时SDF文件
                    if temp_sdf.exists():
                        temp_sdf.unlink()
                        
                    # 使用目标中心计算对接盒子
                    cx, cy, cz = target_center
                    size_x = size_y = size_z = size
                else:
                    # 原有逻辑：基于配体坐标计算对接盒子
                    try:
                        sdf_to_pdbqt(sdf_file, ligand_pdbqt_file, i)
                    except (FileNotFoundError, ValueError) as e:
                        logger.warning(f"跳过分子 {i}，转换失败: {e}")
                        scores.append(np.nan)
                        if return_rdmol:
                            rdmols.append(None)
                        if return_coordinates:
                            coordinates.append(None)
                        continue

                    # 使用calculate_binding_box函数自动计算对接盒子参数
                    
                    cx, cy, cz, size_x, size_y, size_z = calculate_binding_box(mol, size)
                    
                    logger.info(f"配体 {ligand_name} 对接盒子: 中心=({cx:.2f}, {cy:.2f}, {cz:.2f}), 大小=({size_x:.1f}, {size_y:.1f}, {size_z:.1f})")
                    # 计算分子的边界框
                    conf = mol.GetConformer()
                    positions = conf.GetPositions()
                    min_coords = np.min(positions, axis=0)
                    max_coords = np.max(positions, axis=0)
                    mol_size = max_coords - min_coords
                    print(f"分子尺寸: {mol_size}")
                
                # 运行QuickVina 2
                qvina_bin = "/path/to/qvina2.1"
                cmd = (
                    f'{qvina_bin} --receptor {receptor_pdbqt_file} '
                    f'--ligand {ligand_pdbqt_file} '
                    f'--center_x {cx:.4f} --center_y {cy:.4f} --center_z {cz:.4f} '
                    f'--size_x {size_x:.1f} --size_y {size_y:.1f} --size_z {size_z:.1f} '
                    f'--exhaustiveness 16 --num_modes 10 --log log.txt '
                    f'--out {out_pdbqt_file}'
                )
                # f'--exhaustiveness {exhaustiveness} '
                
                logger.debug(f"运行命令: {cmd}")
                # out = os.popen(cmd).read()
                # result = subprocess.run(
                #     cmd,
                #     shell=True,
                #     capture_output=True,
                #     text=True,
                #     timeout=60  # 5分钟超时，你可以根据需要调整
                # )
                try:
                    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
                except subprocess.TimeoutExpired:
                    logger.warning("obabel 卡住，跳过该分子")
                    continue

                if result.returncode != 0:
                    logger.error(f"qvina2.1 运行失败: {result.stderr}")
                    scores.append(np.nan)
                    continue

                out = result.stdout
                
                # 解析结果
                if '-----+------------+----------+----------' in out:
                    out_split = out.splitlines()
                    best_idx = out_split.index('-----+------------+----------+----------') + 1
                    
                    if best_idx < len(out_split):
                        best_line = out_split[best_idx].split()
                        if len(best_line) >= 2 and best_line[0] == '1':
                            score = float(best_line[1])
                            scores.append(score)
                            logger.info(f"配体 {ligand_name} 对接得分: {score:.3f}")
                        else:
                            logger.warning(f"解析对接结果失败: {ligand_name}")
                            scores.append(np.nan)
                    else:
                        scores.append(np.nan)
                        
                    # 转换输出格式并提取坐标
                    if out_pdbqt_file.exists():
                        convert_cmd = f'obabel {out_pdbqt_file} -O {out_sdf_file}'
                        os.popen(convert_cmd).read()
                        
                        # 提取分子对象和坐标
                        if return_rdmol or return_coordinates:
                            try:
                                result_suppl = Chem.SDMolSupplier(str(out_sdf_file))
                                result_mol = next(iter(result_suppl))
                                if return_rdmol:
                                    rdmols.append(result_mol)
                                if return_coordinates:
                                    coords_data = extract_docking_coordinates(out_sdf_file)
                                    coordinates.append(coords_data)
                            except Exception as e:
                                logger.error(f"提取结果失败: {e}")
                                if return_rdmol:
                                    rdmols.append(None)
                                if return_coordinates:
                                    coordinates.append(None)
                    else:
                        logger.warning(f"对接输出文件未生成: {out_pdbqt_file}")
                        if return_rdmol:
                            rdmols.append(None)
                        if return_coordinates:
                            coordinates.append(None)
                else:
                    logger.error(f"对接失败: {ligand_name}")
                    logger.debug(f"对接输出: {out}")
                    scores.append(np.nan)
                    if return_rdmol:
                        rdmols.append(None)
                    if return_coordinates:
                        coordinates.append(None)
                        
            except Exception as e:
                logger.error(f"处理配体 {ligand_name} 时出错: {e}")
                scores.append(np.nan)
                if return_rdmol:
                    rdmols.append(None)
                if return_coordinates:
                    coordinates.append(None)
                    
            finally:
                if not save_pdbqt:  # 只有在不保存时才清理
                    # 清理临时文件
                    for temp_file in [ligand_pdbqt_file, out_pdbqt_file]:
                        try:
                            if temp_file.exists():
                                temp_file.unlink()
                        except Exception as e:
                            logger.warning(f"清理临时文件失败 {temp_file}: {e}")
                        else:
                            # 保存PDBQT文件到输出目录
                            output_dir = Path(out_dir)
                            output_dir.mkdir(exist_ok=True)
                            
                            for temp_file in [ligand_pdbqt_file, out_pdbqt_file]:
                                try:
                                    if temp_file.exists():
                                        # 移动到输出目录而不是删除
                                        target_path = output_dir / temp_file.name
                                        temp_file.rename(target_path)
                                        logger.info(f"PDBQT文件已保存到: {target_path}")
                                except Exception as e:
                                    logger.warning(f"保存PDBQT文件失败 {temp_file}: {e}")
                                    logger.warning(f"对接输出文件未生成: {out_pdbqt_file}")
                                    if return_rdmol:
                                        rdmols.append(None)
                                    if return_coordinates:
                                        coordinates.append(None)
                else:
                    logger.warning(f"对接输出文件未生成: {out_pdbqt_file}")
                    if return_rdmol:
                        rdmols.append(None)
                    if return_coordinates:
                        coordinates.append(None)
            #     else:
            #         logger.error(f"对接失败: {ligand_name}")
            #         logger.debug(f"对接输出: {out}")
            #         scores.append(np.nan)
            #         if return_rdmol:
            #             rdmols.append(None)
            #         if return_coordinates:
            #             coordinates.append(None)
                        
            # except Exception as e:
            #     logger.error(f"处理配体 {ligand_name} 时出错: {e}")
            #     scores.append(np.nan)
            #     if return_rdmol:
            #         rdmols.append(None)
            #     if return_coordinates:
            #         coordinates.append(None)
                    
            # finally:
            #     # 清理临时文件
            #     for temp_file in [ligand_pdbqt_file, out_pdbqt_file]:
            #         try:
            #             if temp_file.exists():
            #                 temp_file.unlink()
            #         except Exception as e:
            #             logger.warning(f"清理临时文件失败 {temp_file}: {e}")
                        
    except Exception as e:
        logger.error(f"处理SDF文件失败 {sdf_file}: {e}")
        raise
    
    # 构建返回结果
    results = [scores]
    if return_rdmol:
        results.append(rdmols)
    if return_coordinates:
        results.append(coordinates)
    
    return results[0] if len(results) == 1 else tuple(results)


def save_docking_results(results_dict, output_dir, save_coordinates=False):
    """
    保存对接结果到文件
    
    Args:
        results_dict: 结果字典
        output_dir: 输出目录
        save_coordinates: 是否保存坐标信息
    """
    output_dir = Path(output_dir)
    
    # 保存基本结果
    torch.save(results_dict, output_dir / 'qvina2_scores.pt')
    
    # 保存为CSV格式
    csv_data = []
    for ligand_name, data in results_dict.items():
        for i, score in enumerate(data['scores']):
            csv_data.append({
                'ligand_name': ligand_name,
                'pose_id': i + 1,
                'receptor': data['receptor'],
                'ligand_file': data['ligand'],
                'vina_score': score
            })
    
    df = pd.DataFrame(csv_data)
    df.to_csv(output_dir / 'qvina2_scores.csv', index=False)
    
    # 如果有坐标信息，单独保存
    if save_coordinates:
        coords_data = {}
        for ligand_name, data in results_dict.items():
            if 'coordinates' in data and data['coordinates']:
                coords_data[ligand_name] = data['coordinates']
        
        if coords_data:
            with open(output_dir / 'docking_coordinates.json', 'w') as f:
                json.dump(coords_data, f, indent=2)
            logger.info(f"坐标信息已保存到: {output_dir / 'docking_coordinates.json'}")


# if __name__ == '__main__':
#     parser = argparse.ArgumentParser('QuickVina evaluation')
#     parser.add_argument('--pdbqt_dir', type=Path,
#                         help='Receptor files in pdbqt format')
#     parser.add_argument('--sdf_dir', type=Path, default=None,
#                         help='Ligand files in sdf format')
#     parser.add_argument('--sdf_files', type=Path, nargs='+', default=None)
#     parser.add_argument('--out_dir', type=Path)
#     parser.add_argument('--write_csv', action='store_true',
#                         help='Write results to CSV')
#     parser.add_argument('--write_dict', action='store_true',
#                         help='Write results to pickle')
#     parser.add_argument('--save_coordinates', action='store_true',
#                         help='Save docking coordinates')
#     parser.add_argument('--dataset', type=str, default='moad',
#                         choices=['moad', 'crossdocked'])
#     parser.add_argument('--size', type=int, default=20,
#                         help='Default docking box size')
#     parser.add_argument('--exhaustiveness', type=int, default=16,
#                         help='Docking exhaustiveness')
#     parser.add_argument('--log_level', type=str, default='INFO',
#                         choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
#     args = parser.parse_args()

#     # 设置日志级别
#     logging.getLogger().setLevel(getattr(logging, args.log_level))

#     assert (args.sdf_dir is not None) ^ (args.sdf_files is not None), \
#         "必须指定sdf_dir或sdf_files中的一个"

#     args.out_dir.mkdir(exist_ok=True)

#     results = {'receptor': [], 'ligand': [], 'scores': []}
#     results_dict = {}
    
#     # 获取待处理文件列表
#     sdf_files = list(args.sdf_dir.glob('[!.]*.sdf')) \
#         if args.sdf_dir is not None else args.sdf_files
    
#     logger.info(f"找到 {len(sdf_files)} 个SDF文件待处理")
    
#     pbar = tqdm(sdf_files, desc="处理对接任务")
#     for sdf_file in pbar:
#         pbar.set_description(f'Processing {sdf_file.name}')
        
#         try:
#             # 根据数据集类型解析文件名
#             if args.dataset == 'moad':
#                 ligand_name = sdf_file.stem
#                 receptor_name, pocket_id, *suffix = ligand_name.split('_')
#                 suffix = '_'.join(suffix)
#                 receptor_file = Path(args.pdbqt_dir, receptor_name + '.pdbqt')
#             elif args.dataset == 'crossdocked':
#                 ligand_name = sdf_file.stem
#                 receptor_name = ligand_name[:-4]
#                 receptor_file = Path(args.pdbqt_dir, receptor_name + '.pdbqt')
#             else:
#                 raise ValueError(f"不支持的数据集类型: {args.dataset}")
            
#             # 检查受体文件是否存在
#             if not receptor_file.exists():
#                 logger.error(f"受体文件不存在: {receptor_file}")
#                 continue
            
#             # 执行对接计算
#             if args.save_coordinates:
#                 scores, rdmols, coordinates = calculate_qvina2_score(
#                     receptor_file, sdf_file, args.out_dir, 
#                     size=args.size, exhaustiveness=args.exhaustiveness,
#                     return_rdmol=True, return_coordinates=True
#                 )
#             else:
#                 scores, rdmols = calculate_qvina2_score(
#                     receptor_file, sdf_file, args.out_dir,
#                     size=args.size, exhaustiveness=args.exhaustiveness,
#                     return_rdmol=True
#                 )
#                 coordinates = None
            
#             # 保存结果
#             results['receptor'].append(str(receptor_file))
#             results['ligand'].append(str(sdf_file))
#             results['scores'].append(scores)

#             if args.write_dict:
#                 result_entry = {
#                     'receptor': str(receptor_file),
#                     'ligand': str(sdf_file),
#                     'scores': scores,
#                     'rdmols': rdmols
#                 }
#                 if coordinates is not None:
#                     result_entry['coordinates'] = coordinates
#                 results_dict[ligand_name] = result_entry
            
#             logger.info(f"完成处理: {ligand_name}, 得分数量: {len([s for s in scores if not np.isnan(s)])}")
            
#         except Exception as e:
#             logger.error(f"处理文件 {sdf_file} 时发生错误: {e}")
#             continue

#     # 保存结果
#     logger.info("保存最终结果...")
    
#     if args.write_csv:
#         df = pd.DataFrame.from_dict(results)
#         csv_path = Path(args.out_dir, 'qvina2_scores.csv')
#         df.to_csv(csv_path, index=False)
#         logger.info(f"CSV结果已保存到: {csv_path}")

#     if args.write_dict:
#         save_docking_results(results_dict, args.out_dir, args.save_coordinates)
#         logger.info(f"详细结果已保存到: {args.out_dir}")
    
#     logger.info("所有任务完成!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser('QuickVina evaluation')
    parser.add_argument('--pdbqt_dir', type=Path,
                        help='Receptor files in pdbqt format')
    parser.add_argument('--sdf_dir', type=Path, default=None,
                        help='Ligand files in sdf format')
    parser.add_argument('--sdf_files', type=Path, nargs='+', default=None)
    parser.add_argument('--out_dir', type=Path)
    parser.add_argument('--write_csv', action='store_true',
                        help='Write results to CSV')
    parser.add_argument('--write_dict', action='store_true',
                        help='Write results to pickle')
    parser.add_argument('--save_coordinates', action='store_true',
                        help='Save docking coordinates')
    parser.add_argument('--dataset', type=str, default='moad',
                        choices=['moad', 'crossdocked'])
    parser.add_argument('--size', type=int, default=20,
                        help='Default docking box size')
    parser.add_argument('--exhaustiveness', type=int, default=16,
                        help='Docking exhaustiveness')
    parser.add_argument('--log_level', type=str, default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    args = parser.parse_args()

    # 设置日志级别
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    assert (args.sdf_dir is not None) ^ (args.sdf_files is not None), \
        "必须指定sdf_dir或sdf_files中的一个"

    args.out_dir.mkdir(exist_ok=True)

    # 修改数据结构：按口袋分组
    pocket_results = {}  # {pocket_name: {'receptor': str, 'ligands': [str], 'all_scores': [scores], 'rdmols': [rdmols]}}
    results_dict = {}
    
    # 获取待处理文件列表
    sdf_files = list(args.sdf_dir.glob('[!.]*.sdf')) \
        if args.sdf_dir is not None else args.sdf_files
    
    logger.info(f"找到 {len(sdf_files)} 个SDF文件待处理")
    
    pbar = tqdm(sdf_files, desc="处理对接任务")
    for sdf_file in pbar:
        pbar.set_description(f'Processing {sdf_file.name}')
        
        try:
            # 根据数据集类型解析文件名
            if args.dataset == 'moad':
                ligand_name = sdf_file.stem
                receptor_name, pocket_id, *suffix = ligand_name.split('_')
                suffix = '_'.join(suffix)
                receptor_file = Path(args.pdbqt_dir, receptor_name + '.pdbqt')
                # 使用受体名作为口袋标识符
                pocket_key = receptor_name
            elif args.dataset == 'crossdocked':
                ligand_name = sdf_file.stem
                receptor_name = ligand_name[:-4]
                receptor_file = Path(args.pdbqt_dir, receptor_name + '.pdbqt')
                # 使用受体名作为口袋标识符
                pocket_key = receptor_name
            else:
                raise ValueError(f"不支持的数据集类型: {args.dataset}")
            
            # 检查受体文件是否存在
            if not receptor_file.exists():
                logger.error(f"受体文件不存在: {receptor_file}")
                continue
            
            # 执行对接计算
            if args.save_coordinates:
                scores, rdmols, coordinates = calculate_qvina2_score(
                    receptor_file, sdf_file, args.out_dir, 
                    size=args.size, exhaustiveness=args.exhaustiveness,
                    return_rdmol=True, return_coordinates=True
                )
            else:
                scores, rdmols = calculate_qvina2_score(
                    receptor_file, sdf_file, args.out_dir,
                    size=args.size, exhaustiveness=args.exhaustiveness,
                    return_rdmol=True
                )
                coordinates = None
            
            # 只保存有效分数的结果（过滤NaN值）
            valid_scores = [s for s in scores if not np.isnan(s)]
            if len(valid_scores) == 0:
                logger.warning(f"文件 {sdf_file} 没有有效分数，跳过")
                continue
            
            # 按口袋分组保存结果
            if pocket_key not in pocket_results:
                pocket_results[pocket_key] = {
                    'receptor': str(receptor_file),
                    'ligands': [],
                    'all_scores': [],
                    'rdmols': []
                }
                if coordinates is not None:
                    pocket_results[pocket_key]['coordinates'] = []
            
            # 添加到对应口袋的结果中
            pocket_results[pocket_key]['ligands'].append(str(sdf_file))
            pocket_results[pocket_key]['all_scores'].append(scores)
            pocket_results[pocket_key]['rdmols'].append(rdmols)
            if coordinates is not None:
                pocket_results[pocket_key]['coordinates'].append(coordinates)

            # 保存详细结果字典（如果需要）
            if args.write_dict:
                result_entry = {
                    'receptor': str(receptor_file),
                    'ligand': str(sdf_file),
                    'scores': scores,
                    'rdmols': rdmols
                }
                if coordinates is not None:
                    result_entry['coordinates'] = coordinates
                results_dict[ligand_name] = result_entry
            
            logger.info(f"完成处理: {ligand_name}, 有效得分数量: {len(valid_scores)}")
            
        except Exception as e:
            logger.error(f"处理文件 {sdf_file} 时发生错误: {e}")
            continue

    # 保存结果
    logger.info("保存最终结果...")
    
    if args.write_csv:
        # 构建按口袋分组的DataFrame
        csv_data = []
        for pocket_key, pocket_data in pocket_results.items():
            # 计算统计信息
            all_valid_scores = []
            for scores in pocket_data['all_scores']:
                all_valid_scores.extend([s for s in scores if not np.isnan(s)])
            
            if len(all_valid_scores) > 0:
                row = {
                    'pocket': pocket_key,
                    'receptor': pocket_data['receptor'],
                    'num_ligands': len(pocket_data['ligands']),
                    'total_valid_scores': len(all_valid_scores),
                    'best_score': min(all_valid_scores),
                    'worst_score': max(all_valid_scores),
                    'mean_score': np.mean(all_valid_scores),
                    'std_score': np.std(all_valid_scores),
                    'ligand_files': ';'.join(pocket_data['ligands']),
                    'all_scores': str(pocket_data['all_scores'])  # 保存原始分数列表
                }
                csv_data.append(row)
        
        df = pd.DataFrame(csv_data)
        csv_path = Path(args.out_dir, 'qvina2_scores_by_pocket.csv')
        df.to_csv(csv_path, index=False)
        logger.info(f"按口袋分组的CSV结果已保存到: {csv_path}")

    if args.write_dict:
        # 保存两种格式：原始的单个小分子结果和按口袋分组的结果
        save_docking_results(results_dict, args.out_dir, args.save_coordinates)
        
        # 保存按口袋分组的结果
        pocket_results_path = Path(args.out_dir, 'qvina2_scores_by_pocket.pt')
        torch.save(pocket_results, pocket_results_path)
        
        logger.info(f"详细结果已保存到: {args.out_dir}")
        logger.info(f"按口袋分组的结果已保存到: {pocket_results_path}")
    
    logger.info("所有任务完成!")
    logger.info(f"总共处理了 {len(pocket_results)} 个口袋")