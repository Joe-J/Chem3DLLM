from flask import Flask, request, jsonify
import re
import traceback
import numpy as np
from rdkit import Chem
from rdkit.Chem import QED, Descriptors
from rdkit import RDLogger

# 禁用RDKit警告
RDLogger.DisableLog('rdApp.*')

app = Flask(__name__)

# 稳定性计算相关配置（从batch_inference.py移植）
qm9_with_h = {
    'name': 'qm9',
    'atom_encoder': {'H': 0, 'C': 1, 'N': 2, 'O': 3, 'F': 4},
    'atom_decoder': ['H', 'C', 'N', 'O', 'F']
}

current_config = qm9_with_h
atom_encoder = current_config['atom_encoder']
atom_decoder = {i: atom for i, atom in enumerate(current_config['atom_decoder'])}

# 键长数据（单位：pm）
bonds1 = {'H': {'H': 74, 'C': 109, 'N': 101, 'O': 96, 'F': 92},
          'C': {'H': 109, 'C': 154, 'N': 147, 'O': 143, 'F': 135},
          'N': {'H': 101, 'C': 147, 'N': 145, 'O': 140, 'F': 136},
          'O': {'H': 96, 'C': 143, 'N': 140, 'O': 148, 'F': 142},
          'F': {'H': 92, 'C': 135, 'N': 136, 'O': 142, 'F': 142}}

bonds2 = {'H': {'H': -1, 'C': -1, 'N': -1, 'O': -1, 'F': -1},
          'C': {'H': -1, 'C': 134, 'N': 129, 'O': 120, 'F': -1},
          'N': {'H': -1, 'C': 129, 'N': 125, 'O': 121, 'F': -1},
          'O': {'H': -1, 'C': 120, 'N': 121, 'O': 121, 'F': -1},
          'F': {'H': -1, 'C': -1, 'N': -1, 'O': -1, 'F': -1}}

bonds3 = {'H': {'H': -1, 'C': -1, 'N': -1, 'O': -1, 'F': -1},
          'C': {'H': -1, 'C': 120, 'N': 116, 'O': 113, 'F': -1},
          'N': {'H': -1, 'C': 116, 'N': 110, 'O': -1, 'F': -1},
          'O': {'H': -1, 'C': 113, 'N': -1, 'O': -1, 'F': -1},
          'F': {'H': -1, 'C': -1, 'N': -1, 'O': -1, 'F': -1}}

margin1, margin2, margin3 = 10, 5, 3

allowed_bonds = {
    "H": 1, "C": 4, "N": 3, "O": 2, "F": 1
}

def get_bond_order(atom1, atom2, distance, check_exists=True):
    """根据原子类型和距离确定键级"""
    distance = 100 * distance  # 转换单位
    
    if check_exists:
        if atom1 not in bonds1:
            return 0
        if atom2 not in bonds1[atom1]:
            return 0
    
    if distance > 500:  # 如果距离超过5埃（500pm），不太可能有键
        return 0
    
    if distance < bonds1[atom1][atom2] + margin1:
        if atom1 in bonds2 and atom2 in bonds2[atom1]:
            thr_bond2 = bonds2[atom1][atom2] + margin2
            if thr_bond2 > 0 and distance < thr_bond2:
                if atom1 in bonds3 and atom2 in bonds3[atom1]:
                    thr_bond3 = bonds3[atom1][atom2] + margin3
                    if thr_bond3 > 0 and distance < thr_bond3:
                        return 3  # Triple
                return 2  # Double
        return 1  # Single
    return 0  # No bond

def mol_to_positions_and_types(mol):
    """从RDKit分子对象提取3D坐标和原子类型"""
    if mol is None:
        return [], []
    
    try:
        conf = mol.GetConformer()
        positions = []
        atom_types = []
        
        for i in range(mol.GetNumAtoms()):
            atom = mol.GetAtomWithIdx(i)
            pos = conf.GetAtomPosition(i)
            positions.append([pos.x, pos.y, pos.z])
            
            symbol = atom.GetSymbol()
            atom_type = atom_encoder.get(symbol, 1)  # 默认为碳(C=1)
            atom_types.append(atom_type)
        
        return positions, atom_types
    except Exception as e:
        print(f"Error extracting positions and types: {e}")
        return [], []

def check_stability_3d(positions, atom_types, debug=False):
    """基于3D坐标检查分子稳定性"""
    if len(positions) == 0:
        return False, 0, 0
    
    try:
        positions = np.array(positions)
        atom_types = np.array(atom_types)
        
        n_atoms = len(positions)
        x, y, z = positions[:, 0], positions[:, 1], positions[:, 2]
        nr_bonds = np.zeros(n_atoms, dtype='int')
        
        # 计算每个原子的键数
        for i in range(n_atoms):
            for j in range(i + 1, n_atoms):
                if i >= n_atoms or j >= n_atoms:
                    continue
                    
                p1 = np.array([x[i], y[i], z[i]])
                p2 = np.array([x[j], y[j], z[j]])
                dist = np.sqrt(np.sum((p1 - p2) ** 2))
                
                if dist > 5.0:  # 如果距离超过5埃，不太可能有键
                    continue
                
                atom1 = atom_decoder.get(atom_types[i], 'C')
                atom2 = atom_decoder.get(atom_types[j], 'C')
                
                order = get_bond_order(atom1, atom2, dist)
                
                if order > 0:
                    nr_bonds[i] += order
                    nr_bonds[j] += order
        
        # 检查每个原子的稳定性
        nr_stable_bonds = 0
        for atom_idx, (atom_type_i, nr_bonds_i) in enumerate(zip(atom_types, nr_bonds)):
            atom_symbol = atom_decoder.get(atom_type_i, 'C')
            if atom_symbol in allowed_bonds:
                # QM9数据集使用更宽松但更准确的稳定性标准
                if atom_symbol == 'H':
                    is_stable = nr_bonds_i <= 1
                elif atom_symbol == 'C':
                    is_stable = 1 <= nr_bonds_i <= 4
                elif atom_symbol == 'N':
                    is_stable = 1 <= nr_bonds_i <= 4
                elif atom_symbol == 'O':
                    is_stable = 1 <= nr_bonds_i <= 3
                elif atom_symbol == 'F':
                    is_stable = nr_bonds_i == 1
                else:
                    is_stable = nr_bonds_i > 0
                
                nr_stable_bonds += int(is_stable)
            else:
                nr_stable_bonds += 1
        
        molecule_stable = nr_stable_bonds == n_atoms
        
        return molecule_stable, nr_stable_bonds, n_atoms
        
    except Exception as e:
        if debug:
            print(f"Error in stability check: {e}")
        return False, 0, len(positions) if len(positions) > 0 else 0

def calculate_stability_metrics(molecules):
    """计算分子稳定性指标"""
    if not molecules:
        return {
            'atom_stability_percent': 0.0,
            'molecule_stability_percent': 0.0,
            'validity_percent': 0.0,
            'valid_unique_percent': 0.0
        }
    
    total_stable_atoms = 0
    total_atoms = 0
    stable_molecules = 0
    valid_molecules = 0
    valid_smiles = set()
    
    for mol in molecules:
        if mol is None:
            continue
            
        # 提取3D坐标和原子类型
        positions, atom_types = mol_to_positions_and_types(mol)
        
        if len(positions) == 0:
            continue
            
        # 使用基于3D坐标的稳定性检查
        molecule_stable, nr_stable_bonds, n_atoms = check_stability_3d(positions, atom_types)
        
        total_stable_atoms += nr_stable_bonds
        total_atoms += n_atoms
        
        # 检查分子稳定性
        if molecule_stable:
            stable_molecules += 1
        
        # 检查有效性（RDKit验证）
        try:
            Chem.SanitizeMol(mol)
            smiles = Chem.MolToSmiles(mol)
            if smiles:
                valid_molecules += 1
                valid_smiles.add(smiles)
        except:
            pass
    
    total_molecules = len([m for m in molecules if m is not None])
    
    return {
        'atom_stability_percent': (total_stable_atoms / total_atoms * 100) if total_atoms > 0 else 0.0,
        'molecule_stability_percent': (stable_molecules / total_molecules * 100) if total_molecules > 0 else 0.0,
        'validity_percent': (valid_molecules / total_molecules * 100) if total_molecules > 0 else 0.0,
        'valid_unique_percent': (len(valid_smiles) / total_molecules * 100) if total_molecules > 0 else 0.0
    }

def compact_text_to_mol(text, sanitize=True):
    """
    从紧凑文本格式重建分子，保持原始结构
    """
    try:
        # 改进分割逻辑，处理空格分隔符
        parts = text.strip().split(" # ")
        if len(parts) != 2:
            raise ValueError("Invalid format: must contain ' # ' separating atoms and bonds")
        atom_lines_text, bond_lines_text = parts
    except ValueError as e:
        raise ValueError(f"Text parsing error: {e}")

    atom_lines = atom_lines_text.strip().split()
    bond_lines = bond_lines_text.strip().split() if bond_lines_text.strip() else []

    # 创建可编辑分子对象
    mol = Chem.RWMol()
    
    # 先添加所有原子，保持顺序
    atom_positions = []
    for idx, atom_text in enumerate(atom_lines):
        # 改进正则表达式，支持负数和更高精度
        match = re.match(r"([A-Z][a-z]?)@([-+]?\d*\.?\d+),([-+]?\d*\.?\d+),([-+]?\d*\.?\d+)", atom_text)
        if not match:
            raise ValueError(f"Invalid atom line: {atom_text}")
        
        symbol, x, y, z = match.groups()
        atom = Chem.Atom(symbol)
        mol_idx = mol.AddAtom(atom)
        atom_positions.append((float(x), float(y), float(z)))
        
        # 确保原子索引连续
        if mol_idx != idx:
            raise ValueError(f"Atom index mismatch: expected {idx}, got {mol_idx}")

    # 创建构象并设置坐标
    conf = Chem.Conformer(len(atom_lines))
    for idx, pos in enumerate(atom_positions):
        conf.SetAtomPosition(idx, pos)
    
    # 添加键
    bond_type_map = {
        0: Chem.BondType.UNSPECIFIED,
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
        5: Chem.BondType.ONEANDAHALF,
        6: Chem.BondType.TWOANDAHALF,
        7: Chem.BondType.THREEANDAHALF
    }
    
    for bond_text in bond_lines:
        match = re.match(r"(\d+)-(\d+):(\d+)", bond_text)
        if not match:
            raise ValueError(f"Invalid bond line: {bond_text}")
        
        i, j, order = map(int, match.groups())
        
        # 验证原子索引有效性
        if i >= len(atom_lines) or j >= len(atom_lines):
            raise ValueError(f"Bond references invalid atom indices: {i}-{j}")
        
        bond_type = bond_type_map.get(order, Chem.BondType.SINGLE)
        mol.AddBond(i, j, bond_type)

    # 添加构象
    mol.AddConformer(conf)
    
    # 转换为不可编辑分子
    mol = mol.GetMol()
    
    # 可选的分子净化，但要小心不破坏结构
    if sanitize:
        try:
            # 使用更温和的净化选项
            Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        except:
            # 如果净化失败，返回未净化的分子
            pass

    return mol

def calculate_qed_reward(text):
    """
    将文本转换为分子并计算QED奖励
    
    Args:
        text: 紧凑文本格式的分子表示
    
    Returns:
        float: QED分数 (0-1之间，越高越好)
    """
    try:
        # print(f"Processing text: {text[:100]}...")  # 添加调试日志
        
        # 将文本转换为分子对象
        mol = compact_text_to_mol(text)
        
        if mol is None:
            print("Failed to create molecule object")
            return 0.0
        
        # 计算QED分数
        qed_score = QED.qed(mol)
        print(f"QED score calculated: {qed_score}")
        
        return float(qed_score)
        
    except Exception as e:
        print(f"Error calculating QED for text: {str(e)}")
        print(f"Text was: {text}")
        return 0.0

def calculate_sa_reward(text):
    """
    计算合成可达性(SA)奖励
    
    Args:
        text: 紧凑文本格式的分子表示
    
    Returns:
        float: SA奖励分数 (0-1之间，越高越好)
    """
    try:
        from rdkit.Contrib.SA_Score import sascorer
        
        mol = compact_text_to_mol(text)
        
        if mol is None:
            return 0.0
        
        # 计算SA分数 (1-10，越低越好，表示越容易合成)
        sa_score = sascorer.calculateScore(mol)
        
        # 正则化到0-1范围 (越高越好)
        # 使用 (10 - sa) / 9 公式，将1-10的范围转换为0-1
        normalized_sa = (10 - sa_score) / 9
        
        # 确保结果在0-1范围内
        normalized_sa = max(0.0, min(1.0, normalized_sa))
        
        return float(normalized_sa)
        
    except Exception as e:
        print(f"Error calculating SA for text: {str(e)}")
        return 0.0

def calculate_combined_reward(text, qed_weight=0.7, sa_weight=0.3):
    """
    计算组合奖励分数
    
    Args:
        text: 紧凑文本格式的分子表示
        qed_weight: QED权重
        sa_weight: SA权重
    
    Returns:
        float: 组合奖励分数
    """
    qed_reward = calculate_qed_reward(text)
    sa_reward = calculate_sa_reward(text)
    
    combined_reward = qed_weight * qed_reward + sa_weight * sa_reward
    
    return float(combined_reward)

def calculate_atom_stability_reward(text):
    """
    计算原子稳定性奖励
    
    Args:
        text: 紧凑文本格式的分子表示
    
    Returns:
        float: 原子稳定性分数 (0-1之间，越高越好)
    """
    try:
        mol = compact_text_to_mol(text)
        
        if mol is None:
            return 0.0
        
        # 计算稳定性指标
        metrics = calculate_stability_metrics([mol])
        
        # 返回原子稳定性百分比，转换为0-1范围
        return metrics['atom_stability_percent'] / 100.0
        
    except Exception as e:
        print(f"Error calculating atom stability for text: {str(e)}")
        return 0.0

def calculate_molecule_stability_reward(text):
    """
    计算分子稳定性奖励
    
    Args:
        text: 紧凑文本格式的分子表示
    
    Returns:
        float: 分子稳定性分数 (0-1之间，越高越好)
    """
    try:
        mol = compact_text_to_mol(text)
        
        if mol is None:
            return 0.0
        
        # 计算稳定性指标
        metrics = calculate_stability_metrics([mol])
        
        # 返回分子稳定性百分比，转换为0-1范围
        return metrics['molecule_stability_percent'] / 100.0
        
    except Exception as e:
        print(f"Error calculating molecule stability for text: {str(e)}")
        return 0.0

def calculate_combined_stability_reward(text, atom_weight=0.5, molecule_weight=0.5):
    """
    计算组合稳定性奖励
    
    Args:
        text: 紧凑文本格式的分子表示
        atom_weight: 原子稳定性权重
        molecule_weight: 分子稳定性权重
    
    Returns:
        float: 组合稳定性分数 (0-1之间，越高越好)
    """
    try:
        mol = compact_text_to_mol(text)
        
        if mol is None:
            return 0.0
        
        # 计算稳定性指标
        metrics = calculate_stability_metrics([mol])
        
        # 计算加权组合分数
        atom_stability = metrics['atom_stability_percent'] / 100.0
        molecule_stability = metrics['molecule_stability_percent'] / 100.0
        # print("atom_stability",atom_stability)
        # print("molecule_stability",molecule_stability)
        
        combined_score = atom_weight * atom_stability + molecule_weight * molecule_stability
        
        return float(combined_score)
        
    except Exception as e:
        print(f"Error calculating combined stability for text: {str(e)}")
        return 0.0

def extract_molecule_text_from_message(message):
    """
    从模型输出消息中提取分子文本表示
    
    Args:
        message: 模型输出的消息
    
    Returns:
        str: 提取的分子文本，如果未找到则返回None
    """
    try:
        # 查找包含分子表示的模式
        # 模式1: 直接的分子文本格式
        pattern1 = r'([A-Z][a-z]?@[-+]?\d*\.?\d+,[-+]?\d*\.?\d+,[-+]?\d*\.?\d+.*?#.*?\d+-\d+:\d+)'
        match1 = re.search(pattern1, message)
        if match1:
            return match1.group(1).strip()
        
        # 模式2: 在代码块中的分子文本
        pattern2 = r'```[^`]*?([A-Z][a-z]?@[-+]?\d*\.?\d+,[-+]?\d*\.?\d+,[-+]?\d*\.?\d+.*?#.*?\d+-\d+:\d+)[^`]*?```'
        match2 = re.search(pattern2, message, re.DOTALL)
        if match2:
            return match2.group(1).strip()
        
        # 模式3: 查找包含"#"分隔符的行
        lines = message.split('\n')
        for line in lines:
            if ' # ' in line and '@' in line:
                # 验证是否为有效的分子文本格式
                if re.search(r'[A-Z][a-z]?@[-+]?\d*\.?\d+,[-+]?\d*\.?\d+,[-+]?\d*\.?\d+', line):
                    return line.strip()
        
        return None
        
    except Exception as e:
        print(f"Error extracting molecule text: {str(e)}")
        return None

@app.route('/health', methods=['GET'])
def health_check():
    """健康检查端点"""
    return jsonify({"status": "healthy", "message": "Reward server is running"})

@app.route('/reward', methods=['POST'])
def calculate_reward():
    """计算单个分子的奖励分数"""
    try:
        data = request.get_json()
        
        if 'text' in data:
            # 直接提供分子文本
            molecule_text = data['text']
        elif 'message' in data:
            # 从消息中提取分子文本
            molecule_text = extract_molecule_text_from_message(data['message'])
            if molecule_text is None:
                return jsonify({
                    "error": "No valid molecule text found in message",
                    "reward": 0.0
                })
        else:
            return jsonify({"error": "Missing 'text' or 'message' field"}), 400
        
        # 选择奖励计算方法
        reward_type = data.get('reward_type', 'combined_stability')  # 默认使用组合稳定性
        
        if reward_type == 'atom_stability':
            reward = calculate_atom_stability_reward(molecule_text)
        elif reward_type == 'molecule_stability':
            reward = calculate_molecule_stability_reward(molecule_text)
        elif reward_type == 'combined_stability':
            atom_weight = data.get('atom_weight', 0.5)
            molecule_weight = data.get('molecule_weight', 0.5)
            reward = calculate_combined_stability_reward(molecule_text, atom_weight, molecule_weight)
        elif reward_type == 'qed':
            # 保留原有的QED计算作为备选
            reward = calculate_qed_reward(molecule_text)
        elif reward_type == 'sa':
            # 保留原有的SA计算作为备选
            reward = calculate_sa_reward(molecule_text)
        elif reward_type == 'combined':
            # 保留原有的QED+SA组合作为备选
            qed_weight = data.get('qed_weight', 0.7)
            sa_weight = data.get('sa_weight', 0.3)
            reward = calculate_combined_reward(molecule_text, qed_weight, sa_weight)
        else:
            return jsonify({"error": f"Unknown reward_type: {reward_type}"}), 400
        
        return jsonify({
            "reward": reward,
            "molecule_text": molecule_text,
            "reward_type": reward_type
        })
        
    except Exception as e:
        return jsonify({
            "error": str(e),
            "traceback": traceback.format_exc(),
            "reward": 0.0
        }), 500

@app.route('/batch_reward', methods=['POST'])
def calculate_batch_rewards():
    """批量计算奖励分数"""
    try:
        data = request.get_json()
        messages = data.get('messages', [])
        reward_type = data.get('reward_type', 'combined_stability')
        
        if not messages:
            return jsonify({"error": "No messages provided"}), 400
        
        rewards = []
        for message in messages:
            try:
                molecule_text = extract_molecule_text_from_message(message)
                if molecule_text is None:
                    rewards.append(0.0)
                    continue
                
                if reward_type == 'atom_stability':
                    reward = calculate_atom_stability_reward(molecule_text)
                elif reward_type == 'molecule_stability':
                    reward = calculate_molecule_stability_reward(molecule_text)
                elif reward_type == 'combined_stability':
                    atom_weight = data.get('atom_weight', 0.5)
                    molecule_weight = data.get('molecule_weight', 0.5)
                    reward = calculate_combined_stability_reward(molecule_text, atom_weight, molecule_weight)
                    print("reward:",reward)
                elif reward_type == 'qed':
                    reward = calculate_qed_reward(molecule_text)
                elif reward_type == 'sa':
                    reward = calculate_sa_reward(molecule_text)
                elif reward_type == 'combined':
                    qed_weight = data.get('qed_weight', 0.7)
                    sa_weight = data.get('sa_weight', 0.3)
                    reward = calculate_combined_reward(molecule_text, qed_weight, sa_weight)
                else:
                    reward = 0.0
                
                rewards.append(reward)
                
            except Exception as e:
                print(f"Error processing message: {str(e)}")
                rewards.append(0.0)
        
        return jsonify({
            "scores": rewards,
            "count": len(rewards),
            "reward_type": reward_type
        })
        
    except Exception as e:
        return jsonify({
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500

if __name__ == '__main__':
    print("🚀 启动分子奖励服务器...")
    print("📊 支持的奖励类型:")
    print("   - atom_stability: 原子稳定性分数 (0-1)")
    print("   - molecule_stability: 分子稳定性分数 (0-1)")
    print("   - combined_stability: 原子和分子稳定性的加权组合")
    print("   - qed: 药物相似性分数 (0-1) [备选]")
    print("   - sa: 合成可达性分数 (0-1) [备选]")
    print("   - combined: QED和SA的加权组合 [备选]")
    print("🔗 API端点:")
    print("   - GET  /health: 健康检查")
    print("   - POST /reward: 单个分子奖励计算")
    print("   - POST /batch_reward: 批量奖励计算")
    
    app.run(host='0.0.0.0', port=5000, debug=True)



