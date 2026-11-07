import unittest
from pathlib import Path
import tempfile
import json
import sys
from unittest.mock import patch

import numpy as np
from rdkit import Chem

from run_pose_pilot import decode_raw, original_texts, pdbqt_coordinate_change, vina_commands
from run_pose_full import prepare_saved_ligand, select_all_inputs
from summarize_pose_results import pocket_distributions
from retry_redocking import retry_redock, timeout_indices
import retry_redocking
import recover_pose_results
from run_pose_pilot import sha256
from score_centered_poses import (
    centering_parameters, score_centered_candidate, translate_pdbqt,
)
from merge_centered_redocking import merge_records


class RawPoseTests(unittest.TestCase):
    def test_merge_adds_only_timeout_search_without_changing_centered_score(self):
        source = {
            "group": "g", "pocket_label": "p", "record_index": 0,
            "source_sdf": "source.sdf", "source_sdf_sha256": "sdf",
            "receptor": "receptor.pdbqt", "receptor_sha256": "receptor",
            "original_text_sha256": "text", "preparation_status": "success",
            "input_kind": "saved-sdf-centroid-aligned",
            "prepared_ligand_sha256": "centered",
            "source_prepared_ligand_sha256": "original",
            "direct": {"status": "success", "score": 20},
            "uncentered_direct": {"status": "success", "score": 0},
            "redock": {"status": "timeout", "failure_reason": "180 seconds"},
        }
        search = {
            **source, "input_kind": "saved-sdf",
            "prepared_ligand_sha256": "original",
            "direct": source["uncentered_direct"],
            "redock_before_retry": source["redock"],
            "redock": {"status": "success", "score": -7},
            "redock_retry_status": "success", "redock_timeout_seconds": 900,
            "redock_artifact_directory": "retry",
        }
        merged = merge_records([source], [search])[0]
        self.assertEqual(merged["direct"], source["direct"])
        self.assertEqual(merged["prepared_ligand_sha256"], "centered")
        self.assertEqual(merged["direct_minus_redock"], 27)
        self.assertEqual(merged["redock_artifact_directory"], "retry")
        self.assertEqual(source["redock"]["status"], "timeout")
        for key, value in (
            ("receptor_sha256", "different"),
            ("prepared_ligand_sha256", "different"),
            ("record_index", 1),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                merge_records([source], [{**search, key: value}])
        failed = {
            **search,
            "redock": {"status": "timeout", "failure_reason": "900 seconds"},
            "redock_retry_status": "timeout",
        }
        unsuccessful = merge_records([source], [failed])[0]
        self.assertEqual(unsuccessful["redock"]["status"], "timeout")
        self.assertNotIn("direct_minus_redock", unsuccessful)
        completed_source = {**source, "redock": {"status": "success", "score": -6}}
        changed_search = {**search, "redock_retry_status": "not_needed"}
        with self.assertRaises(ValueError):
            merge_records([completed_source], [changed_search])

    def test_centering_matches_legacy_saved_atom_mean_not_heavy_atom_mean(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            molecule = Chem.RWMol()
            molecule.AddAtom(Chem.Atom("C"))
            molecule.AddAtom(Chem.Atom("H"))
            molecule.AddBond(0, 1, Chem.BondType.SINGLE)
            conformer = Chem.Conformer(2)
            conformer.SetAtomPosition(0, (0, 0, 0))
            conformer.SetAtomPosition(1, (2, 0, 0))
            molecule.AddConformer(conformer)
            sdf = directory / "ligand.sdf"
            with Chem.SDWriter(str(sdf)) as writer:
                writer.write(molecule)
            receptor = directory / "receptor.pdbqt"
            receptor.write_text(
                f"ATOM  {1:5d}  C   UNL     1    {10:8.3f}{20:8.3f}{30:8.3f}\n",
                encoding="ascii",
            )
            parameters, outside = centering_parameters({
                "source_sdf": str(sdf), "record_index": 0,
                "receptor": str(receptor), "box_center": [10, 20, 30],
            })
            self.assertEqual(parameters["atom_count_for_ligand_centroid"], 2)
            self.assertEqual(parameters["translation_angstrom"], [9, 20, 30])
            self.assertEqual(outside, 0)

    def test_centroid_translation_preserves_chemistry_and_internal_geometry(self):
        lines = [
            "REMARK INDEX MAP 1 1 2 2",
            "ROOT",
            f"ATOM  {1:5d}  C   UNL     1    {1.123:8.3f}{-2:8.3f}{3:8.3f}  1.00  0.00     0.123 C",
            f"ATOM  {2:5d}  O   UNL     1    {2.456:8.3f}{-1:8.3f}{4:8.3f}  1.00  0.00    -0.321 OA",
            "ENDROOT",
            "TORSDOF 0",
        ]
        translation = np.array([17.123456, -22.654321, 5.0001])
        moved, maximum = translate_pdbqt("\n".join(lines), translation)
        self.assertLessEqual(maximum, 0.00051)
        old_coordinates, new_coordinates = [], []
        for old, new in zip(lines, moved.splitlines()):
            if old.startswith("ATOM  "):
                self.assertEqual(old[:30], new[:30])
                self.assertEqual(old[54:], new[54:])
                old_coordinates.append([float(old[i:i + 8]) for i in (30, 38, 46)])
                new_coordinates.append([float(new[i:i + 8]) for i in (30, 38, 46)])
            else:
                self.assertEqual(old, new)
        old_coordinates = np.array(old_coordinates)
        new_coordinates = np.array(new_coordinates)
        np.testing.assert_allclose(
            new_coordinates, old_coordinates + translation, rtol=0, atol=0.00051
        )
        self.assertAlmostEqual(
            np.linalg.norm(new_coordinates[1] - new_coordinates[0]),
            np.linalg.norm(old_coordinates[1] - old_coordinates[0]), places=10,
        )

    def test_centroid_translation_rejects_invalid_or_overflowing_coordinates(self):
        atom = f"ATOM  {1:5d}  C   UNL     1    {1:8.3f}{2:8.3f}{3:8.3f}"
        for text, translation in (
            ("ROOT\nENDROOT", [0, 0, 0]),
            (atom, [float("nan"), 0, 0]),
            (atom, [0, 0]),
            (atom, [1e8, 0, 0]),
            (atom[:30] + f"{float('nan'):8}" + atom[38:], [0, 0, 0]),
        ):
            with self.subTest(text=text, translation=translation):
                with self.assertRaises(ValueError):
                    translate_pdbqt(text, translation)

    def test_centered_scoring_preserves_parent_redocking_without_rerunning_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sdf = root / "ligand.sdf"
            molecule = decode_raw("C@1,2,3 O@2.3,2,3 # 0-1:1")
            with Chem.SDWriter(str(sdf)) as writer:
                writer.write(molecule)
            original = root / "original"
            original.mkdir()
            _, ligand, maximum = prepare_saved_ligand({
                "source_sdf": str(sdf), "record_index": 0,
            }, original)
            receptor = root / "receptor.pdbqt"
            receptor.write_text(
                f"ATOM  {1:5d}  C   UNL     1    {10:8.3f}{20:8.3f}{30:8.3f}\n",
                encoding="ascii",
            )
            source = {
                "source_sdf": str(sdf), "record_index": 0,
                "receptor": str(receptor), "box_center": [10, 20, 30],
                "preparation_status": "success",
                "direct": {"status": "success", "score": 0},
                "redock": {"status": "success", "score": -6.4},
                "direct_minus_redock": 6.4,
                "direct_artifact_directory": str(original),
                "redock_artifact_directory": str(original),
                "prepared_ligand_sha256": sha256(ligand),
                "heavy_coordinate_max_change_angstrom": maximum,
                "heavy_atoms_outside_box": 2,
            }
            for index, stdout in enumerate((
                "Estimated Free Energy of Binding   : -2.4 (kcal/mol)",
                "No affinity reported",
            )):
                with patch("score_centered_poses.execute", return_value={
                    "status": "completed", "stdout": stdout,
                }) as execute_mock:
                    result = score_centered_candidate(
                        source, root / f"centered_{index}", Path("vina.exe"), 1, 180
                    )
                execute_mock.assert_called_once()
                command = execute_mock.call_args.args[0]
                self.assertIn("--score_only", command)
                self.assertIn("--autobox", command)
                self.assertNotIn("--local_only", command)
                self.assertNotIn("--out", command)
                self.assertEqual(result["redock"], source["redock"])
                self.assertEqual(result["redock_artifact_directory"], str(original))
                self.assertEqual(source["direct"]["score"], 0)
                self.assertEqual(sha256(ligand), source["prepared_ligand_sha256"])
                if index == 0:
                    self.assertAlmostEqual(result["direct_minus_redock"], 4)
                else:
                    self.assertEqual(result["direct"]["status"], "parse_error")
                    self.assertIn("failure_reason", result["direct"])
                    self.assertNotIn("direct_minus_redock", result)

    def test_decoding_preserves_coordinates(self):
        molecule = decode_raw("C@1.1234,-2.3456,3.4567 O@2.4000,-2.3456,3.4567 # 0-1:1")
        np.testing.assert_array_equal(
            molecule.GetConformer().GetPositions(),
            [[1.1234, -2.3456, 3.4567], [2.4, -2.3456, 3.4567]],
        )

    def test_invalid_raw_input_is_not_repaired(self):
        for text in (
            "C@nan,0,0 #",
            "C@0,0,0 # 0-9:1",
            "C@0,0,0 # 0-0:1",
            "C@0,0,0 O@2,0,0 #",
            "C@0,0,0 O@2,0,0 # 0-1:8",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                decode_raw(text)

    def test_mapping_handles_pdbqt_reordering_and_rejects_translation(self):
        molecule = decode_raw("C@1.1234,0,0 O@2.4,0,0 # 0-1:1")
        lines = [
            "REMARK INDEX MAP 1 2 2 1",
            f"ATOM  {1:5d}  O   UNL     1    {2.4:8.3f}{0:8.3f}{0:8.3f}",
            f"ATOM  {2:5d}  C   UNL     1    {1.123:8.3f}{0:8.3f}{0:8.3f}",
        ]
        self.assertLess(pdbqt_coordinate_change(molecule, "\n".join(lines)), 0.00051)
        moved = "\n".join(lines).replace("   1.123", "   2.123")
        with self.assertRaises(ValueError):
            pdbqt_coordinate_change(molecule, moved)

    def test_score_only_autobox_does_not_use_docking_search_box(self):
        commands = vina_commands(
            Path("vina.exe"), Path("receptor.pdbqt"), Path("ligand.pdbqt"),
            Path("output"), [10, 20, 30], 2,
        )
        self.assertIn("--autobox", commands["direct"])
        self.assertIn("--score_only", commands["direct"])
        self.assertNotIn("--center_x", commands["direct"])
        self.assertNotIn("--local_only", commands["direct"])
        self.assertNotIn("--autobox", commands["redock"])
        self.assertEqual(
            commands["redock"][commands["redock"].index("--center_x") + 1], "10"
        )

    def test_original_text_extraction_preserves_multiple_records(self):
        first = "C@0,0,0 O@1.4,0,0 # 0-1:1"
        second = "N@0,0,0 #"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.sdf"
            path.write_text(
                f"record\n>  <original_text>  (1)\n{first}\n\n$$$$\n"
                f"record2\n>  <original_text>  (2)\n{second}\n\n$$$$\n",
                encoding="utf-8",
            )
            self.assertEqual(list(original_texts(path)), [first, second])

    def test_full_selection_includes_all_records_and_noncommon_pockets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "test_pdbqt").mkdir()
            for group, label, count in (("group_a", "first", 2), ("group_b", "other", 1)):
                (root / group).mkdir()
                (root / "test_pdbqt" / f"{label}_pocket.pdbqt").write_text("receptor")
                with Chem.SDWriter(str(root / group / f"{label}_pocket_gen.sdf")) as writer:
                    for _ in range(count):
                        molecule = decode_raw("C@0,0,0 O@1.4,0,0 # 0-1:1")
                        molecule.SetProp("original_text", "invalid raw text")
                        writer.write(molecule)
            inputs = select_all_inputs(root, groups=("group_a", "group_b"))
            self.assertEqual(
                [(item["group"], item["record_index"]) for item in inputs],
                [("group_a", 0), ("group_a", 1), ("group_b", 0)],
            )
            (root / "test_pdbqt" / "other_pocket.pdbqt").unlink()
            with self.assertRaises(FileNotFoundError):
                select_all_inputs(root, groups=("group_a", "group_b"))

    def test_saved_preparation_uses_sdf_not_invalid_original_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "input.sdf"
            first = decode_raw("C@1.1234,-2.3456,3.4567 O@2.4,-2.3456,3.4567 # 0-1:1")
            second = decode_raw("C@10.1234,-2.3456,3.4567 N@11.4,-2.3456,3.4567 # 0-1:1")
            with Chem.SDWriter(str(path)) as writer:
                for molecule in (first, second):
                    molecule.SetProp("original_text", "invalid raw text")
                    writer.write(molecule)
            output = root / "prepared"
            output.mkdir()
            molecule, ligand, maximum = prepare_saved_ligand(
                {"source_sdf": str(path), "record_index": 1}, output
            )
            np.testing.assert_array_equal(
                molecule.GetConformer().GetPositions()[:2],
                second.GetConformer().GetPositions(),
            )
            self.assertTrue(ligand.is_file())
            self.assertLessEqual(maximum, 0.00051)

    def test_multiple_candidates_do_not_overweight_a_pocket(self):
        rows = [
            {"pocket_label": "a", "direct": {"score": direct},
             "redock": {"score": redock}, "direct_minus_redock": direct-redock}
            for direct, redock in ((0, -2), (0, -4))
        ]
        rows.append({"pocket_label": "b", "direct": {"score": 0},
                     "redock": {"score": -9}, "direct_minus_redock": 9})
        stats = pocket_distributions(rows)
        self.assertEqual(stats["difference"]["mean"], 6)
        self.assertEqual(stats["difference"]["n"], 2)
        self.assertEqual(
            pocket_distributions(rows, {"a"})["difference"]["mean"], 3
        )
        self.assertIsNone(pocket_distributions(rows, set())["difference"]["mean"])

    def test_retry_selection_excludes_completed_and_non_timeout_errors(self):
        rows = [
            {"preparation_status": prep, "redock": {"status": status}}
            for prep, status in (
                ("success", "success"), ("success", "timeout"),
                ("success", "engine_error"), ("failed", "not_run"),
            )
        ]
        self.assertEqual(timeout_indices(rows), [1])

    def test_wait_survives_wall_time_jump_while_parent_is_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            awake = [0]
            wall = [0]
            sleeps = []
            def resume(seconds):
                sleeps.append(seconds)
                awake[0] += seconds
                wall[0] += 172800 if len(sleeps) == 1 else seconds
                if len(sleeps) == 2:
                    (root / "completion.json").write_text(
                        json.dumps({"status": "completed"}), encoding="utf-8"
                    )
            with patch("retry_redocking.awake_time", side_effect=lambda: awake[0]), \
                 patch("retry_redocking.time.monotonic", side_effect=lambda: wall[0]), \
                 patch("retry_redocking.time.sleep", side_effect=resume):
                result = retry_redocking.wait_for_parent(root, 1)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(len(sleeps), 2)

    def test_wait_still_expires_after_awake_time_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            awake = [0]
            def sleep(seconds):
                awake[0] += seconds
            with patch("retry_redocking.awake_time", side_effect=lambda: awake[0]), \
                 patch("retry_redocking.time.sleep", side_effect=sleep):
                with self.assertRaises(TimeoutError):
                    retry_redocking.wait_for_parent(Path(directory), 0.001)

    def test_recovery_publication_retries_a_transient_sharing_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            path.write_bytes(b'{"old": true}')
            replace = recover_pose_results.os.replace
            calls = []
            def temporarily_locked(source, destination):
                calls.append(destination)
                if len(calls) == 1:
                    self.assertEqual(path.read_bytes(), b'{"old": true}')
                    raise PermissionError("fixture sharing lock")
                replace(source, destination)
            with patch("recover_pose_results.os.replace", side_effect=temporarily_locked), \
                 patch("recover_pose_results.time.sleep"):
                recover_pose_results.atomic_write(path, b'{"new": true}')
            self.assertEqual(path.read_bytes(), b'{"new": true}')
            self.assertEqual(len(calls), 2)
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_failed_recovery_publication_leaves_previous_result_intact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            path.write_bytes(b'{"old": true}')
            with patch("recover_pose_results.os.replace", side_effect=PermissionError("locked")), \
                 patch("recover_pose_results.time.sleep"):
                with self.assertRaises(PermissionError):
                    recover_pose_results.atomic_write(path, b'{"new": true}')
            self.assertEqual(path.read_bytes(), b'{"old": true}')
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_long_retry_preserves_direct_score_and_parent_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = root / "old"
            old.mkdir()
            ligand = old / "saved_prepared.pdbqt"
            ligand.write_text("prepared fixture", encoding="ascii")
            receptor = root / "receptor.pdbqt"
            receptor.write_text("receptor fixture", encoding="ascii")
            row = {
                "input_kind": "saved-sdf",
                "prepared_ligand_sha256": sha256(ligand),
                "receptor": str(receptor),
                "receptor_sha256": sha256(receptor),
                "box_center": [1, 2, 3],
                "direct": {"status": "success", "score": 0.5},
                "redock": {"status": "timeout", "failure_reason": "Timeout after 180s"},
            }
            def successful_redock(command, log, timeout):
                self.assertNotIn("--score_only", command)
                self.assertEqual(timeout, 900)
                Path(command[command.index("--out") + 1]).write_text(
                    "REMARK VINA RESULT: -7.500 0 0\n", encoding="ascii"
                )
                return {"status": "completed", "stdout": ""}
            with patch("retry_redocking.execute", side_effect=successful_redock) as execute:
                result = retry_redock(row, old, root / "new", Path("vina.exe"), 2, 900)
            execute.assert_called_once()
            self.assertEqual(result["direct"], row["direct"])
            self.assertEqual(result["redock"]["score"], -7.5)
            self.assertEqual(result["direct_minus_redock"], 8.0)
            self.assertEqual(result["redock_before_retry"]["status"], "timeout")
            self.assertEqual(row["redock"]["status"], "timeout")
            self.assertEqual(sha256(ligand), row["prepared_ligand_sha256"])
            with patch("retry_redocking.execute") as execute:
                changed = dict(row, prepared_ligand_sha256="incorrect")
                with self.assertRaises(ValueError):
                    retry_redock(changed, old, root / "invalid", Path("vina.exe"), 2, 900)
                execute.assert_not_called()

    def test_retry_timeout_remains_an_explicit_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = root / "old"
            old.mkdir()
            ligand = old / "raw_prepared.pdbqt"
            ligand.write_text("prepared fixture", encoding="ascii")
            receptor = root / "receptor.pdbqt"
            receptor.write_text("receptor fixture", encoding="ascii")
            row = {
                "input_kind": "raw-text",
                "prepared_ligand_sha256": sha256(ligand),
                "receptor": str(receptor), "receptor_sha256": sha256(receptor),
                "box_center": [1, 2, 3],
                "direct": {"status": "success", "score": 0.0},
                "redock": {"status": "timeout", "failure_reason": "Timeout after 180s"},
            }
            with patch("retry_redocking.execute", return_value={
                "status": "timeout", "failure_reason": "Timeout after 900s"
            }):
                result = retry_redock(row, old, root / "new", Path("vina.exe"), 2, 900)
            self.assertEqual(result["redock"]["status"], "timeout")
            self.assertEqual(result["redock"]["failure_reason"], "Timeout after 900s")
            self.assertNotIn("direct_minus_redock", result)

    def test_retry_run_retains_both_modes_and_original_successes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / "parent"
            parent.mkdir()
            source = root / "source.sdf"
            source.write_text("source fixture", encoding="ascii")
            receptor = root / "receptor.pdbqt"
            receptor.write_text("receptor fixture", encoding="ascii")
            engine = root / "engine.exe"
            engine.write_text("mock engine fixture", encoding="ascii")
            analyses = {}
            for kind in ("saved-sdf", "raw-text"):
                old = parent / kind.replace("-", "_")
                old.mkdir()
                rows = []
                for index, status in enumerate(("success", "timeout", "not_run")):
                    candidate = old / "group" / f"p{index}" / "record_000"
                    candidate.mkdir(parents=True)
                    ligand = candidate / (
                        "raw_prepared.pdbqt" if kind == "raw-text"
                        else "saved_prepared.pdbqt"
                    )
                    ligand.write_text("prepared fixture", encoding="ascii")
                    row = {
                        "group": "group", "pocket_label": f"p{index}",
                        "record_index": 0, "input_kind": kind,
                        "source_sdf": str(source), "source_sdf_sha256": sha256(source),
                        "receptor": str(receptor), "receptor_sha256": sha256(receptor),
                        "prepared_ligand_sha256": sha256(ligand),
                        "box_center": [0, 0, 0],
                        "preparation_status": "failed" if index == 2 else "success",
                        "direct": {"status": "not_run"} if index == 2
                        else {"status": "success", "score": 0.0},
                        "redock": {"status": status},
                    }
                    if status == "success":
                        row["redock"]["score"] = -6.0
                        row["direct_minus_redock"] = 6.0
                    elif status == "timeout":
                        row["redock"]["failure_reason"] = "Timeout after 180s"
                    else:
                        row["failure_reason"] = "fixture preparation failure"
                    rows.append(row)
                def save(name, data):
                    (old / name).write_text(json.dumps(data), encoding="utf-8")
                save("results.json", rows)
                save("manifest.json", {
                    "inputs": rows, "input_kind": kind, "cpu_per_branch": 2,
                    "timeout_seconds_per_branch": 180,
                    "engine": str(engine), "engine_sha256": sha256(engine),
                    "code_sha256": {"fixture": "original"},
                    "selection": "All source records",
                })
                save("completion.json", {
                    "status": "completed", "source_files_unchanged": True,
                    "results_sha256": sha256(old / "results.json"),
                })
                save("analysis.json", {"fixture": True})
                analyses[kind] = sha256(old / "analysis.json")
            (parent / "completion.json").write_text(
                json.dumps({"status": "completed", "runs": analyses}), encoding="utf-8"
            )
            output = root / "extended"
            def successful_redock(command, log, timeout):
                self.assertEqual(timeout, 900)
                self.assertNotIn("--score_only", command)
                Path(command[command.index("--out") + 1]).write_text(
                    "REMARK VINA RESULT: -7.500 0 0\n", encoding="ascii"
                )
                return {"status": "completed", "stdout": ""}
            with patch.object(sys, "argv", [
                "retry_redocking.py", "--parent-run", str(parent),
                "--out", str(output), "--redock-timeout", "900",
            ]), patch("retry_redocking.execute", side_effect=successful_redock) as execute:
                retry_redocking.main()
            self.assertEqual(execute.call_count, 2)
            self.assertTrue((output / "completion.json").is_file())
            for kind in ("saved_sdf", "raw_text"):
                old_rows = json.loads((parent / kind / "results.json").read_text())
                rows = json.loads((output / kind / "results.json").read_text())
                self.assertEqual(old_rows[1]["redock"]["status"], "timeout")
                self.assertEqual(rows[0]["redock"]["score"], -6.0)
                self.assertEqual(rows[1]["redock"]["score"], -7.5)
                self.assertEqual(rows[1]["direct"], old_rows[1]["direct"])
                self.assertEqual(rows[2]["failure_reason"], "fixture preparation failure")
                self.assertFalse((output / kind / "group" / "p0").exists())
                analysis = json.loads((output / kind / "analysis.json").read_text())
                self.assertEqual(analysis["groups"]["group"]["paired_success"], 2)
                self.assertEqual(analysis["groups"]["group"]["selected"], 3)
                self.assertEqual(
                    analysis["retry_protocol"]["redock_retry_timeout_seconds"], 900
                )


if __name__ == "__main__":
    unittest.main()
