import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


class RewardDefaultsTest(unittest.TestCase):
    def test_equal_defaults_and_explicit_overrides(self):
        root = Path(__file__).resolve().parents[1]
        script = root / "code" / "reward" / "audit_reward_source.py"
        spec = importlib.util.spec_from_file_location("reward_audit", script)
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "replay"
            args = [
                str(script), "--factory-root", str(root / "code" / "llamafactory"),
                "--out", str(output),
            ]
            with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
                audit.main()
            result = json.loads((output / "audit.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(result["default_single_api_replay"]["reward"], 1 / 3)
        self.assertEqual(result["default_batch_api_replay"]["scores"][::2], [1, 0])
        self.assertAlmostEqual(result["default_batch_api_replay"]["scores"][1], 1 / 3)
        self.assertEqual(len(result["explicit_weight_replays"]), 3)


if __name__ == "__main__":
    unittest.main()
