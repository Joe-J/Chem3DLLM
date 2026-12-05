import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
from rdkit import Chem, rdBase


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RouteRegistry:
    def route(self, *args, **kwargs):
        return lambda function: function


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--factory-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.factory_root.resolve(strict=True)
    server = root / "reward_server.py"
    tree = ast.parse(server.read_text(encoding="utf-8-sig"))
    constants = {
        "qm9_with_h", "current_config", "atom_encoder", "atom_decoder",
        "bonds1", "bonds2", "bonds3", "margin1", "margin2", "margin3",
        "allowed_bonds",
    }
    functions = {
        "get_bond_order", "mol_to_positions_and_types", "check_stability_3d",
        "calculate_stability_metrics", "compact_text_to_mol",
        "calculate_atom_stability_reward", "calculate_molecule_stability_reward",
        "calculate_combined_stability_reward",
        "extract_molecule_text_from_message", "calculate_reward", "calculate_batch_rewards",
    }
    selected = []
    locations = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = {
                name.id for target in node.targets for name in ast.walk(target)
                if isinstance(name, ast.Name)
            }
            if names and names <= constants:
                selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in functions:
            selected.append(node)
            locations[node.name] = {"start": node.lineno, "end": node.end_lineno}
    if set(locations) != functions:
        raise ValueError("Expected reward functions were not found")
    namespace = {
        "np": np, "Chem": Chem, "app": RouteRegistry(),
        "jsonify": lambda payload: payload,
        "re": __import__("re"),
    }
    # Execute the original scoring/handler bodies, without imports or app.run.
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(module, str(server), "exec"), namespace)
    stable = "O@0,0,0 H@0.96,0,0 H@-0.24,0.93,0 # 0-1:1 0-2:1"
    displaced = "O@0,0,0 H@8,0,0 H@0,8,0 # 0-1:1 0-2:1"
    cases = []
    for name, text, atom_score, molecule_score, reward in (
        ("stable_water", stable, 1.0, 1.0, 1.0),
        ("displaced_water", displaced, 2 / 3, 0.0, 1 / 3),
    ):
        actual_atom = namespace["calculate_atom_stability_reward"](text)
        actual_molecule = namespace["calculate_molecule_stability_reward"](text)
        actual_reward = namespace["calculate_combined_stability_reward"](text)
        for actual, expected in (
            (actual_atom, atom_score), (actual_molecule, molecule_score),
            (actual_reward, reward),
        ):
            if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Original reward replay failed: {name}")
        cases.append({
            "case": name, "text": text, "atom_score": actual_atom,
            "molecule_score": actual_molecule, "reward": actual_reward,
        })
    invalid_reward = namespace["calculate_combined_stability_reward"]("invalid")
    if invalid_reward != 0:
        raise ValueError("Unparseable text did not receive zero reward")
    payload = {"model": "model", "messages": [stable, displaced, "invalid"]}
    namespace["request"] = SimpleNamespace(get_json=lambda: payload)
    batch = namespace["calculate_batch_rewards"]()
    if (
        batch["reward_type"] != "combined_stability"
        or batch["count"] != 3
        or not np.allclose(batch["scores"], [1, 1 / 3, 0], rtol=0, atol=1e-12)
    ):
        raise ValueError("Default batch API replay failed")
    function = namespace["calculate_combined_stability_reward"]
    defaults = function.__defaults__
    if defaults != (0.5, 0.5):
        raise ValueError(f"Unexpected server weight defaults: {defaults}")
    single_payload = {"text": displaced}
    namespace["request"] = SimpleNamespace(get_json=lambda: single_payload)
    single = namespace["calculate_reward"]()
    if not math.isclose(single["reward"], 1 / 3, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Default single API replay failed")
    override_cases = []
    for atom_weight, molecule_weight, expected in (
        (1.0, 0.0, 2 / 3), (0.0, 1.0, 0.0), (0.6, 0.4, 0.4),
    ):
        explicit_reward = namespace["calculate_combined_stability_reward"](
            displaced, atom_weight, molecule_weight
        )
        single_payload = {
            "text": displaced,
            "atom_weight": atom_weight, "molecule_weight": molecule_weight,
        }
        single_override = namespace["calculate_reward"]()
        batch_payload = {
            "messages": [displaced],
            "atom_weight": atom_weight, "molecule_weight": molecule_weight,
        }
        namespace["request"] = SimpleNamespace(get_json=lambda: batch_payload)
        batch_override = namespace["calculate_batch_rewards"]()
        for value in (explicit_reward, single_override["reward"], batch_override["scores"][0]):
            if not math.isclose(value, expected, rel_tol=0, abs_tol=1e-12):
                raise ValueError("Explicit weight override replay failed")
        override_cases.append({
            "atom_weight": atom_weight, "molecule_weight": molecule_weight,
            "function_reward": explicit_reward, "single_api": single_override,
            "batch_api": batch_override,
        })
        namespace["request"] = SimpleNamespace(get_json=lambda: single_payload)
    client = root / "src" / "llamafactory" / "train" / "ppo" / "ppo_utils.py"
    client_tree = ast.parse(client.read_text(encoding="utf-8-sig"))
    client_function = next(
        node for node in client_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "get_rewards_from_server"
    )
    client_payload = next(
        node.value for node in ast.walk(client_function)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "payload" for target in node.targets)
    )
    payload_fields = [ast.literal_eval(key) for key in client_payload.keys]
    if set(payload_fields) != {"model", "messages"}:
        raise ValueError("PPO client payload differs from the verified default route")
    files = [
        Path("reward_server.py"), Path("smiles_config_PPO.yaml"),
        Path("test_ppo_simple.yaml"),
        client.relative_to(root),
        Path("src") / "llamafactory" / "train" / "ppo" / "trainer.py",
        Path("src") / "llamafactory" / "hparams" / "finetuning_args.py",
    ]
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = {}
    for relative in files:
        source = root / relative
        destination = output / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        digest = sha256(source)
        if sha256(destination) != digest:
            raise ValueError(f"Source snapshot mismatch: {source}")
        sources[str(relative)] = {"original": str(source), "sha256": digest}
    shutil.copyfile(Path(__file__), output / "audit_reward_source.py")
    launcher = root / "run_qwen7b.sh"
    launch_lines = [
        {"line": index, "command": line.strip()}
        for index, line in enumerate(
            launcher.read_text(encoding="utf-8-sig").splitlines(), 1
        )
        if line.strip().startswith((
            "python reward_server.py", "llamafactory-cli train smiles_config_PPO.yaml"
        ))
    ]
    if len(launch_lines) != 2:
        raise ValueError("Expected reward server and PPO launch commands not found")
    result = {
        "status": "verified",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Current local source and default API route; not an identification of the historical checkpoint's server revision",
        "method": "Original AST function bodies with in-memory request transport; no service, network or model started",
        "python": sys.version, "rdkit": rdBase.rdkitVersion, "numpy": np.__version__,
        "source_files": sources, "server_functions": locations,
        "reward": {
            "atom_term": "fraction of atoms satisfying implemented distance-inferred valence rules",
            "molecule_term": "one if all atoms satisfy those rules, otherwise zero",
            "default_atom_weight": defaults[0], "default_molecule_weight": defaults[1],
            "energy_unit": None, "temperature": None,
            "unparseable_text_reward": invalid_reward,
        },
        "function_replays": cases,
        "default_batch_api_replay": batch,
        "default_single_api_replay": single,
        "explicit_weight_replays": override_cases,
        "ppo_client_payload_fields": payload_fields,
        "launch_evidence": {"original": str(launcher), "selected_commands": launch_lines},
        "audit_code_sha256": sha256(output / "audit_reward_source.py"),
    }
    (output / "audit.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": result["status"], "default_reward": "0.5 * atom + 0.5 * molecule",
        "default_batch_scores": batch["scores"], "output": str(output),
    }), flush=True)


if __name__ == "__main__":
    main()
