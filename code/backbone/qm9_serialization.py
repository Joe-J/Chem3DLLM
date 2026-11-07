"""QM9 compact format from AI4Bio/sdf_text.ipynb, code cell index 7.

Same atom/bond text grammar and four-decimal coordinates as the old converter.
Validation is stricter: unsupported chemistry and failed sanitization are errors.
"""
import math
import re


def sdf_to_compact_text(mol):
    from rdkit import Chem
    if mol.GetNumConformers() == 0:
        raise ValueError("Molecule has no conformer")
    conf = mol.GetConformer()
    atoms, bonds = [], []
    orders = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3,
              Chem.BondType.AROMATIC: 4, Chem.BondType.UNSPECIFIED: 0,
              Chem.BondType.ONEANDAHALF: 5, Chem.BondType.TWOANDAHALF: 6,
              Chem.BondType.THREEANDAHALF: 7}
    for atom in mol.GetAtoms():
        if atom.GetFormalCharge() or atom.GetIsotope() or atom.GetNumRadicalElectrons():
            raise ValueError("Legacy compact format does not encode charge/isotope/radical metadata")
        pos = conf.GetAtomPosition(atom.GetIdx())
        if not all(math.isfinite(v) for v in (pos.x, pos.y, pos.z)):
            raise ValueError("Nonfinite molecular coordinates")
        atoms.append(f"{atom.GetSymbol()}@{pos.x:.4f},{pos.y:.4f},{pos.z:.4f}")
    for bond in mol.GetBonds():
        if bond.GetBondType() not in orders:
            raise ValueError("Unsupported bond type")
        bonds.append(f"{bond.GetBeginAtomIdx()}-{bond.GetEndAtomIdx()}:{orders[bond.GetBondType()]}")
    return " ".join(atoms) + " # " + " ".join(bonds)


def compact_text_to_mol(text):
    from rdkit import Chem
    atom_text, bond_text = text.strip().split(" #", 1)
    atoms = atom_text.split()
    if not atoms:
        raise ValueError("Empty compact structure")
    mol = Chem.RWMol()
    conf = Chem.Conformer(len(atoms))
    for i, token in enumerate(atoms):
        match = re.fullmatch(r"([A-Z][a-z]?)@([-+]?\d+(?:\.\d+)?),([-+]?\d+(?:\.\d+)?),([-+]?\d+(?:\.\d+)?)", token)
        if match is None:
            raise ValueError(f"Malformed atom: {token}")
        symbol, x, y, z = match.groups()
        mol.AddAtom(Chem.Atom(symbol))
        conf.SetAtomPosition(i, (float(x), float(y), float(z)))
    types = {0: Chem.BondType.UNSPECIFIED, 1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
             3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC, 5: Chem.BondType.ONEANDAHALF,
             6: Chem.BondType.TWOANDAHALF, 7: Chem.BondType.THREEANDAHALF}
    for token in bond_text.split():
        match = re.fullmatch(r"(\d+)-(\d+):(\d+)", token)
        if match is None:
            raise ValueError(f"Malformed bond: {token}")
        i, j, order = map(int, match.groups())
        if order not in types or i >= len(atoms) or j >= len(atoms) or i == j:
            raise ValueError(f"Invalid bond: {token}")
        mol.AddBond(i, j, types[order])
    mol.AddConformer(conf)
    result = mol.GetMol()
    Chem.SanitizeMol(result)
    Chem.AssignStereochemistryFrom3D(result)
    return result


def paired_targets(mol):
    from rdkit import Chem
    compact = sdf_to_compact_text(mol)
    decoded = compact_text_to_mol(compact)
    original = Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(original)
    if Chem.MolToSmiles(decoded) != Chem.MolToSmiles(original):
        raise ValueError("Compact round-trip changed molecular identity")
    for i in range(mol.GetNumAtoms()):
        a, b = mol.GetConformer().GetAtomPosition(i), decoded.GetConformer().GetAtomPosition(i)
        if max(abs(a.x - b.x), abs(a.y - b.y), abs(a.z - b.z)) > 0.000051:
            raise ValueError("Compact coordinate round-trip failed")
    # Standard SDF syntax, same atoms/bonds/coordinates. Remove dataset property
    # tags so the SDF target does not also contain QM9 quantum-property labels.
    original.SetProp("_Name", "QM9")
    sdf = Chem.MolToMolBlock(original, kekulize=False) + "\n$$$$\n"
    smiles = Chem.MolToSmiles(Chem.RemoveHs(original), isomericSmiles=True)
    return smiles, {"rcmt": compact, "sdf": sdf}
