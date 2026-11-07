import importlib.util
from pathlib import Path
import unittest

from rdkit import Chem
from rdkit.Contrib.SA_Score import sascorer


class SAResourceTest(unittest.TestCase):
    def test_archived_scorer_uses_installed_fragment_resource(self):
        path = (
            Path(__file__).resolve().parents[1] / "code" / "llamafactory"
            / "src" / "llamafactory" / "protein_support" / "analysis"
            / "SA_Score" / "sascorer.py"
        )
        spec = importlib.util.spec_from_file_location("archived_sa", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        molecule = Chem.MolFromSmiles("CCO")
        self.assertAlmostEqual(module.calculateScore(molecule), sascorer.calculateScore(molecule), places=6)


if __name__ == "__main__":
    unittest.main()
