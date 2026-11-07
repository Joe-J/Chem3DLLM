# Chem3DLLM: 3D Multimodal Large Language Models for Chemistry

Chem3DLLM combines compact molecular serialization, protein-conditioned autoregressive generation, and coordinate/valence feedback. The revision code release provides the author workspace source for preprocessing, projection-prefix conditioning, supervised training, PPO, and molecular evaluation.

## Code inventory

| Directory | Contents |
|---|---|
| `sdf2text.py` | SDF-to-RCMT conversion and deterministic decoding |
| `code/llamafactory` | Modified LLaMA-Factory source: protein features, projection, SFT, PPO, reward server, and configuration templates |
| `code/backbone` | Independent newer-backbone serialization experiments, matched-budget configuration, input selection, generation, and evaluation |
| `code/evaluation` | Saved-pose preparation, scoring/search comparison, timeout handling, and same-identity MMFF94 strain |
| `code/reward` | Offline replay of the implemented reward and batch API |
| `tests` | Automated validation of the README molecular example |

`CODE_PROVENANCE.json` identifies source groups and file hashes. Private machine paths are replaced with `/path/to` placeholders. Obtain QM9, CrossDocked, pretrained models, protein-feature caches, and executable dependencies from their providers and configure their paths before training. Model weights and raw datasets are not included in this source release.

## RCMT

RCMT stores atom identities and coordinates at four-decimal precision, followed by a zero-based bond list:

```text
ATOM_SECTION # BOND_SECTION
```

Bond codes are 0 (unspecified), 1 (single), 2 (double), 3 (triple), 4 (aromatic), and 5-7 (fractional bond types). An absent bond has no edge-list entry. Conversion preserves the selected structural fields at the retained precision; deterministic reconstruction is a serialization check.

### Ethanol example

This heavy-atom example is a connected, acyclic C-C-O graph with implicit hydrogens:

```text
C@-1.1570,0.1160,0.0000 C@0.0000,-0.8480,0.0000 O@1.2130,-0.1500,0.0000 # 0-1:1 1-2:1
```

```json ethanol-connectivity
{
  "name": "ethanol",
  "smiles": "CCO",
  "atoms": [
    {"index": 0, "element": "C", "x": -1.157, "y": 0.116, "z": 0.000},
    {"index": 1, "element": "C", "x": 0.000, "y": -0.848, "z": 0.000},
    {"index": 2, "element": "O", "x": 1.213, "y": -0.150, "z": 0.000}
  ],
  "bonds": [
    {"begin": 0, "end": 1, "order": 1},
    {"begin": 1, "end": 2, "order": 1}
  ]
}
```

Tests check both README representations, canonical SMILES `CCO`, formula `C2H6O`, connectivity, ring absence, valences, and coordinate-preserving round-trip conversion.

## Local checks

Use Python 3.11 and install the lightweight conversion/test dependencies:

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py" -v
```

Reward replay uses RDKit and NumPy:

```powershell
python code\reward\audit_reward_source.py --factory-root code\llamafactory --out results\reward_replay
```

Run the pose/strain unit tests with the evaluation dependencies:

```powershell
python -m pip install -r code\evaluation\requirements.txt
python -m unittest discover -s code\evaluation -p "test_*.py" -q
```

GitHub Actions runs the README tests on pushes and pull requests.

## Training and evaluation

GPU training uses a separate Linux/CUDA environment; the legacy LLaMA-Factory and newer-backbone environments have different Transformers requirements.

For the legacy route, install a compatible CUDA PyTorch build, the scientific dependencies (RDKit, Open Babel, LMDB, NumPy, and Flask), and `code/llamafactory` as an editable package. The Apache-licensed upstream README and dependency manifest are retained there. Configure the dataset registry, cached features, model paths, and SFT/PPO YAML files. Then run, from `code/llamafactory`:

```text
python -m pip install -e .
llamafactory-cli train train_protein_config.yaml
python reward_server.py
llamafactory-cli train smiles_config_PPO.yaml
```

The reward server and PPO client run in separate terminals. The implemented default reward is `0.6 * atom_stability + 0.4 * molecular_stability`; MMFF94 energy and strain are separate diagnostics. Configuration snapshots document their own defaults and should be set explicitly for the intended run.

For the independent Qwen3.5 serialization control, install `code/backbone/requirements.txt` in a new CUDA environment. Configure the data/model paths and prepare the shared QM9 inputs before training. Use `config_rcmt500_matched.json` for RCMT and `config_sdf500_matched.json` for SDF. The latter sets the supplied SDF batch-four configuration's stop budget to 500, preserving its optimizer and scheduling settings. Evaluate the explicit step-500 weights for both formats using `run_test1000.py` and its fixed input-selection protocol. This runner uses the checkpoint directories listed in its `CHECKPOINTS` mapping and expects a `logs` directory; configure these before launching. Other training/evaluation scripts expose their arguments through `--help`.

The main SBDD comparison uses AutoDock Vina Dock following MolCRAFT's configuration. The saved-pose diagnostic scripts retain their separately documented fixed-box protocol; these endpoints should be labeled separately. Same-identity strain is saved-coordinate MMFF94 energy minus the energy of a converged local relaxed reference with unchanged stereochemical identity.

## Revision results

The 400-round SBDD model has Dock mean/median **-8.22/-8.10 kcal/mol**, normalized SA **0.74**, diversity **0.77**, and QED **0.46**. Its strain median [Q25, Q75] is **21.73 [9.40, 47.96] kcal/mol**.

On 100 paired SBDD records, actual Qwen2 tokenization gives a **58.37%** reduction from SDF to RCMT. At 500 matched Qwen3.5-4B training updates, RCMT improves chemical validity from **35.0% to 67.8%** over the same 1,000 test inputs. These are task-specific results, not an overall performance ranking.

## Licenses

The repository's original author code is covered by the root MIT license. The modified LLaMA-Factory source retains its Apache 2.0 license in `code/llamafactory/LICENSE` and upstream copyright headers. Embedded third-party notices, including the SA scorer's BSD terms, remain in their source files. Open Babel, RDKit, datasets, and pretrained models retain their respective provider licenses.
