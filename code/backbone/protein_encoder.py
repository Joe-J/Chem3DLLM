"""Optional raw-PDB route; prefer cached original features for matched controls.

This explicit preprocessing is a NEW route, not a claim to reproduce the legacy
preprocessor. Existing caches avoid changing the protein input across backbones.
"""
import numpy as np


class ESMEncoder:
    def __init__(self, device="cuda:0", backbone_mode="full", pocket_radius_angstrom=15.0):
        import esm
        if backbone_mode not in ("full", "ca_only"):
            raise ValueError("backbone_mode must be full or ca_only")
        self.model, self.alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
        self.model = self.model.eval().to(device)
        self.model.requires_grad_(False)
        self.device, self.mode, self.radius = device, backbone_mode, pocket_radius_angstrom

    def encode(self, pdb_path, sdf_path):
        import torch
        from Bio.PDB import PDBParser
        from Bio.SeqUtils import seq1
        from Bio.PDB.Polypeptide import is_aa
        from rdkit import Chem
        from esm.inverse_folding.util import CoordBatchConverter

        ligands = list(Chem.SDMolSupplier(str(sdf_path), removeHs=False))
        if len(ligands) != 1 or ligands[0] is None:
            raise ValueError(f"Expected one valid ligand: {sdf_path}")
        ligand = ligands[0].GetConformer().GetPositions()
        structure = PDBParser(QUIET=True).get_structure("pocket", str(pdb_path))
        coords, sequence = [], []
        for residue in next(structure.get_models()).get_residues():
            if not is_aa(residue, standard=True) or "CA" not in residue:
                continue
            atoms = np.array([atom.coord for atom in residue.get_atoms()])
            if np.linalg.norm(atoms[:, None] - ligand[None, :], axis=-1).min() > self.radius:
                continue
            if self.mode == "full" and not all(name in residue for name in ("N", "CA", "C")):
                raise ValueError(f"Incomplete backbone in {pdb_path}: {residue.id}")
            backbone = np.full((3, 3), np.nan, dtype=np.float32)
            for i, name in enumerate(("N", "CA", "C")):
                if name in residue and (self.mode == "full" or name == "CA"):
                    backbone[i] = residue[name].coord
            coords.append(backbone)
            sequence.append(seq1(residue.resname))
        if not coords:
            raise ValueError(f"No pocket residues: {pdb_path}")
        # ESM's converter handles boundary tokens; no coordinate centering/rotation.
        converter = CoordBatchConverter(self.alphabet)
        xyz, confidence, _, _, padding = converter([(np.array(coords), None, "".join(sequence))], device=self.device)
        with torch.no_grad():
            result = self.model.encoder(xyz, padding, confidence, return_all_hiddens=False)
        # [L+2, B, 512] -> [L, 512], removing converter boundary tokens.
        return result["encoder_out"][0][1:-1, 0].float().cpu().numpy()
