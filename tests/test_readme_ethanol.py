import json
import re
import unittest
from pathlib import Path
import sys

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
sys.path.insert(0, str(ROOT))
from sdf2text import compact_text_to_mol, sdf_to_compact_text


def load_ethanol_example():
    text = README.read_text(encoding="utf-8")
    match = re.search(
        r"```json ethanol-connectivity\s*(\{.*?\})\s*```",
        text,
        flags=re.DOTALL,
    )
    if match is None:
        raise AssertionError("README ethanol-connectivity JSON block was not found")
    return json.loads(match.group(1))


def molecule_from_example(example):
    editable = Chem.RWMol()
    atoms = sorted(example["atoms"], key=lambda atom: atom["index"])
    if [atom["index"] for atom in atoms] != list(range(len(atoms))):
        raise AssertionError("Atom indices must be contiguous and zero-based")

    for atom in atoms:
        editable.AddAtom(Chem.Atom(atom["element"]))

    bond_types = {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
    }
    for bond in example["bonds"]:
        editable.AddBond(
            bond["begin"], bond["end"], bond_types[bond["order"]]
        )

    molecule = editable.GetMol()
    Chem.SanitizeMol(molecule)
    return molecule


class ReadmeEthanolTest(unittest.TestCase):
    def setUp(self):
        self.example = load_ethanol_example()
        self.molecule = molecule_from_example(self.example)

    def test_identity_and_connectivity(self):
        self.assertEqual(self.example["name"], "ethanol")
        self.assertEqual(self.example["smiles"], "CCO")
        self.assertEqual(Chem.MolToSmiles(self.molecule), "CCO")

        bonds = {
            tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
            for bond in self.molecule.GetBonds()
        }
        self.assertEqual(bonds, {(0, 1), (1, 2)})
        self.assertEqual(len(Chem.GetMolFrags(self.molecule)), 1)
        self.assertEqual(self.molecule.GetRingInfo().NumRings(), 0)

    def test_formula_and_valence(self):
        self.assertEqual(rdMolDescriptors.CalcMolFormula(self.molecule), "C2H6O")
        expected_valences = {"C": 4, "O": 2}
        for atom in self.molecule.GetAtoms():
            self.assertEqual(
                atom.GetTotalValence(),
                expected_valences[atom.GetSymbol()],
                msg=f"Unexpected valence at atom {atom.GetIdx()}",
            )

    def test_rcmt_example_and_round_trip(self):
        text = README.read_text(encoding="utf-8")
        match = re.search(r"```text\s*(C@[^\n]+)\s*```", text)
        self.assertIsNotNone(match)
        molecule = compact_text_to_mol(match[1])
        self.assertEqual(Chem.MolToSmiles(molecule), "CCO")
        self.assertEqual(rdMolDescriptors.CalcMolFormula(molecule), "C2H6O")
        self.assertEqual(molecule.GetRingInfo().NumRings(), 0)
        for atom in self.example["atoms"]:
            position = molecule.GetConformer().GetAtomPosition(atom["index"])
            for axis in ("x", "y", "z"):
                self.assertAlmostEqual(getattr(position, axis), atom[axis], places=4)
        self.assertEqual(sdf_to_compact_text(molecule), match[1])


if __name__ == "__main__":
    unittest.main()
