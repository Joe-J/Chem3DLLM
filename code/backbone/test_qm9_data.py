"""CPU data-contract tests; no model download or training."""
import unittest

from rdkit import Chem
from rdkit.Chem import AllChem

from prepare_qm9 import validate_split
from qm9_serialization import compact_text_to_mol, paired_targets


class QM9DataTests(unittest.TestCase):
    def molecule(self, smiles):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        self.assertEqual(AllChem.EmbedMolecule(mol, randomSeed=42), 0)
        return mol

    def test_paired_structure_identity_and_coordinates(self):
        for value in ("CCO", "c1ccccc1", "C[C@H](O)F"):
            with self.subTest(smiles=value):
                mol = self.molecule(value)
                mol.SetProp("quantum_property", "do not train this label")
                _, targets = paired_targets(mol)
                rcmt = compact_text_to_mol(targets["rcmt"])
                sdf = Chem.MolFromMolBlock(targets["sdf"].split("$$$$")[0], removeHs=False)
                self.assertIsNotNone(sdf)
                self.assertEqual(rcmt.GetNumAtoms(), sdf.GetNumAtoms())
                self.assertEqual(Chem.MolToSmiles(rcmt), Chem.MolToSmiles(sdf))
                self.assertNotIn("quantum_property", targets["sdf"])
                for i in range(rcmt.GetNumAtoms()):
                    self.assertLess((rcmt.GetConformer().GetAtomPosition(i) - sdf.GetConformer().GetAtomPosition(i)).Length(), 1e-6)

    def test_unrepresented_metadata_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "charge/isotope/radical"):
            paired_targets(self.molecule("[NH4+]"))

    def test_malformed_bond_is_rejected(self):
        with self.assertRaises(ValueError):
            compact_text_to_mol("C@0.0000,0.0000,0.0000 # 0-9:1")

    def test_fixed_split_preserved(self):
        split = {"train": [4, 0], "validation": [2], "test": [3]}
        validate_split(split, 5)
        self.assertEqual(split["train"], [4, 0])

    def test_overlap_and_bad_indices_rejected(self):
        for indices in ([0], [5], [-1], [True]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                validate_split({"train": [0], "validation": [2], "test": indices}, 5)


if __name__ == "__main__":
    unittest.main()
