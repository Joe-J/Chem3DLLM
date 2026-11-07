import unittest
from unittest.mock import Mock, patch

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from evaluate_strain import coordinate_identity, evaluate_molecule, summarize


def distorted_molecule():
    molecule = Chem.AddHs(Chem.MolFromSmiles("CCCCC"))
    if AllChem.EmbedMolecule(molecule, randomSeed=42) != 0:
        raise RuntimeError("Test conformer embedding failed")
    point = molecule.GetConformer().GetAtomPosition(0)
    point.x += 3
    molecule.GetConformer().SetAtomPosition(0, point)
    return molecule


class StrainEvaluationTests(unittest.TestCase):
    def test_strain_uses_same_molecule_reference_without_changing_input(self):
        molecule = distorted_molecule()
        positions = molecule.GetConformer().GetPositions().copy()
        row, prepared, reference = evaluate_molecule(molecule)
        self.assertEqual(row["status"], "success", row)
        self.assertGreater(row["strain_kcal_mol"], 1)
        self.assertAlmostEqual(
            row["strain_kcal_mol"],
            row["initial_energy_kcal_mol"] - row["endpoint_energy_kcal_mol"],
        )
        np.testing.assert_array_equal(molecule.GetConformer().GetPositions(), positions)
        np.testing.assert_array_equal(prepared.GetConformer().GetPositions(), positions)
        self.assertEqual(Chem.MolToSmiles(prepared), Chem.MolToSmiles(reference))
        self.assertGreater(np.max(np.abs(reference.GetConformer().GetPositions() - positions)), 0.1)

    def test_nonconverged_endpoint_is_not_a_valid_strain(self):
        row, _, _ = evaluate_molecule(distorted_molecule(), max_iterations=1)
        self.assertEqual(row["status"], "nonconverged", row)
        self.assertNotIn("strain_kcal_mol", row)
        self.assertIn("endpoint_energy_kcal_mol", row)
        self.assertTrue(row["failure_reason"])

    def test_missing_and_unsupported_records_have_explicit_failures(self):
        row, _, _ = evaluate_molecule(None)
        self.assertEqual(row["status"], "unreadable_record")
        molecule = Chem.MolFromSmiles("[Xe]")
        molecule.AddConformer(Chem.Conformer(1))
        row, _, _ = evaluate_molecule(molecule)
        self.assertEqual(row["status"], "unsupported_parameters", row)
        self.assertNotIn("strain_kcal_mol", row)
        self.assertTrue(row["failure_reason"])

    def test_missing_hydrogens_preserve_saved_heavy_atoms(self):
        molecule = Chem.RemoveHs(distorted_molecule())
        positions = molecule.GetConformer().GetPositions().copy()
        row, prepared, _ = evaluate_molecule(molecule)
        self.assertEqual(row["status"], "success", row)
        self.assertGreater(row["added_hydrogen_count"], 0)
        np.testing.assert_array_equal(
            prepared.GetConformer().GetPositions()[:molecule.GetNumAtoms()], positions
        )

    def test_lower_energy_reference_with_changed_stereochemistry_is_rejected(self):
        molecule = Chem.AddHs(Chem.MolFromSmiles("C[C@H](O)F"))
        self.assertEqual(AllChem.EmbedMolecule(molecule, randomSeed=42), 0)
        original_identity = coordinate_identity(molecule)

        def inverted_reference(reference, *args, **kwargs):
            def minimize(**options):
                conformer = reference.GetConformer()
                left = conformer.GetAtomPosition(0)
                right = conformer.GetAtomPosition(2)
                conformer.SetAtomPosition(0, right)
                conformer.SetAtomPosition(2, left)
                return 0

            field = Mock()
            field.CalcEnergy.side_effect = [10.0, 5.0]
            field.Minimize.side_effect = minimize
            return field

        with patch("evaluate_strain.AllChem.MMFFGetMoleculeForceField", side_effect=inverted_reference):
            row, _, reference = evaluate_molecule(molecule)
        self.assertNotEqual(coordinate_identity(reference), original_identity)
        self.assertEqual(row["status"], "reference_identity_changed", row)
        self.assertNotIn("strain_kcal_mol", row)
        self.assertEqual(row["endpoint_drop_kcal_mol"], 5.0)

    def test_identity_normalizes_mmff_aromaticity_before_comparing(self):
        molecule = Chem.AddHs(Chem.MolFromSmiles(
            "c1nc2ccc(cc2)c2cc3ccc(cc32)cc2c(cc3ccc32)[nH]1"
        ))
        molecule.AddConformer(Chem.Conformer(molecule.GetNumAtoms()))
        expected = coordinate_identity(molecule)
        properties = AllChem.MMFFGetMoleculeProperties(molecule, mmffVariant="MMFF94")
        self.assertIsNotNone(properties)
        self.assertEqual(coordinate_identity(molecule), expected)

    def test_summary_retains_all_records_and_excludes_failed_energies(self):
        rows = [
            {"group": "SFT", "source_sdf": "multi.sdf", "status": "success", "strain_kcal_mol": 2},
            {"group": "SFT", "source_sdf": "multi.sdf", "status": "success", "strain_kcal_mol": 6},
            {"group": "SFT", "source_sdf": "other.sdf", "status": "nonconverged", "endpoint_drop_kcal_mol": 100},
        ]
        summary = summarize(rows)
        self.assertEqual(summary["records"], 3)
        group = summary["groups"]["SFT"]
        self.assertEqual(group["converged_strain_count"], 2)
        self.assertEqual(group["source_files"], 2)
        self.assertEqual(group["strain_kcal_mol"]["median"], 4)
        self.assertEqual(group["success_fraction_all_records"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
