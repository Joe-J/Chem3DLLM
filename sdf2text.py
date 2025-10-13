"""
Chem3DLLM: Lossless Molecular 3D Structure Compression
Reversible Compact Molecular Text (RCMT) Format

This module provides lossless conversion between SDF molecular format and compact text representation.
"""

from rdkit import Chem
from rdkit.Chem import rdmolfiles
import re
import json
from tqdm import tqdm


def sdf_to_compact_text(mol: Chem.Mol) -> str:
    """
    Convert a molecule to compact text format while preserving atom order and precision.
    
    Args:
        mol: RDKit molecule object with conformer
        
    Returns:
        Compact text representation of the molecule
        
    Raises:
        ValueError: If molecule has no conformer
    """
    if mol.GetNumConformers() == 0:
        raise ValueError("Molecule has no conformer")
    
    conf = mol.GetConformer()
    atom_lines = []
    bond_lines = []

    # Preserve atom order with 4 decimal precision for coordinates
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        pos = conf.GetAtomPosition(idx)
        # Increased precision to 4 decimal places
        atom_line = f"{atom.GetSymbol()}@{pos.x:.4f},{pos.y:.4f},{pos.z:.4f}"
        atom_lines.append(atom_line)

    # Preserve bond order
    for bond in mol.GetBonds():
        a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        btype = bond.GetBondType()
        
        # Enhanced bond type mapping to handle various bond types
        bond_order_map = {
            Chem.BondType.SINGLE: 1,
            Chem.BondType.DOUBLE: 2,
            Chem.BondType.TRIPLE: 3,
            Chem.BondType.AROMATIC: 4,
            Chem.BondType.UNSPECIFIED: 0,
            Chem.BondType.ONEANDAHALF: 5,
            Chem.BondType.TWOANDAHALF: 6,
            Chem.BondType.THREEANDAHALF: 7
        }
        
        bond_order = bond_order_map.get(btype, 0)
        bond_lines.append(f"{a1}-{a2}:{bond_order}")

    # Use separator to distinguish atoms and bonds
    return " ".join(atom_lines) + " # " + " ".join(bond_lines)


def compact_text_to_mol(text, sanitize=True):
    """
    Reconstruct molecule from compact text format, preserving original structure.
    
    Args:
        text: Compact text representation
        sanitize: Whether to sanitize the molecule (default: True)
        
    Returns:
        RDKit molecule object
        
    Raises:
        ValueError: If text format is invalid
    """
    try:
        # Enhanced split logic to handle space separators
        parts = text.strip().split(" # ")
        if len(parts) != 2:
            raise ValueError("Invalid format: must contain ' # ' separating atoms and bonds")
        atom_lines_text, bond_lines_text = parts
    except ValueError as e:
        raise ValueError(f"Text parsing error: {e}")

    atom_lines = atom_lines_text.strip().split()
    bond_lines = bond_lines_text.strip().split() if bond_lines_text.strip() else []

    # Create editable molecule object
    mol = Chem.RWMol()
    
    # Add all atoms first, preserving order
    atom_positions = []
    for idx, atom_text in enumerate(atom_lines):
        # Enhanced regex to support negative numbers and higher precision
        match = re.match(r"([A-Z][a-z]?)@([-+]?\d*\.?\d+),([-+]?\d*\.?\d+),([-+]?\d*\.?\d+)", atom_text)
        if not match:
            raise ValueError(f"Invalid atom line: {atom_text}")
        
        symbol, x, y, z = match.groups()
        atom = Chem.Atom(symbol)
        mol_idx = mol.AddAtom(atom)
        atom_positions.append((float(x), float(y), float(z)))
        
        # Ensure atom indices are sequential
        if mol_idx != idx:
            raise ValueError(f"Atom index mismatch: expected {idx}, got {mol_idx}")

    # Create conformer and set coordinates
    conf = Chem.Conformer(len(atom_lines))
    for idx, pos in enumerate(atom_positions):
        conf.SetAtomPosition(idx, pos)
    
    # Add bonds
    bond_type_map = {
        0: Chem.BondType.UNSPECIFIED,
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
        5: Chem.BondType.ONEANDAHALF,
        6: Chem.BondType.TWOANDAHALF,
        7: Chem.BondType.THREEANDAHALF
    }
    
    for bond_text in bond_lines:
        match = re.match(r"(\d+)-(\d+):(\d+)", bond_text)
        if not match:
            raise ValueError(f"Invalid bond line: {bond_text}")
        
        i, j, order = map(int, match.groups())
        
        # Validate atom indices
        if i >= len(atom_lines) or j >= len(atom_lines):
            raise ValueError(f"Bond references invalid atom indices: {i}-{j}")
        
        bond_type = bond_type_map.get(order, Chem.BondType.SINGLE)
        mol.AddBond(i, j, bond_type)

    # Add conformer
    mol.AddConformer(conf)
    
    # Convert to non-editable molecule
    mol = mol.GetMol()
    
    # Optional sanitization with gentle options to avoid breaking structure
    if sanitize:
        try:
            # Use gentle sanitization options
            Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        except:
            # Return unsanitized molecule if sanitization fails
            pass

    return mol


def calculate_rmsd(mol1, mol2):
    """
    Calculate RMSD between two molecules.
    
    Args:
        mol1: First RDKit molecule
        mol2: Second RDKit molecule
        
    Returns:
        RMSD value (float), infinity if atom counts don't match
    """
    if mol1.GetNumAtoms() != mol2.GetNumAtoms():
        return float('inf')
    
    conf1 = mol1.GetConformer()
    conf2 = mol2.GetConformer()
    
    rmsd = 0.0
    for i in range(mol1.GetNumAtoms()):
        pos1 = conf1.GetAtomPosition(i)
        pos2 = conf2.GetAtomPosition(i)
        rmsd += (pos1.x - pos2.x)**2 + (pos1.y - pos2.y)**2 + (pos1.z - pos2.z)**2
    
    return (rmsd / mol1.GetNumAtoms())**0.5


def test_compact_roundtrip(sdf_path, index=0, save_path="reconstructed_compact.sdf"):
    """
    Test the lossless nature of roundtrip conversion.
    
    Args:
        sdf_path: Path to input SDF file
        index: Index of molecule to test (default: 0)
        save_path: Path to save reconstructed molecule (default: "reconstructed_compact.sdf")
        
    Returns:
        Boolean indicating if conversion is lossless (RMSD < 1e-4)
        
    Raises:
        ValueError: If molecule cannot be read at specified index
    """
    # Read original molecule
    mols = Chem.SDMolSupplier(sdf_path, removeHs=False)
    mol = mols[index]
    
    if mol is None:
        raise ValueError(f"Cannot read molecule at index {index}")
    
    print("Original Molecule Information:")
    print(f"   Number of atoms: {mol.GetNumAtoms()}")
    print(f"   Number of bonds: {mol.GetNumBonds()}")
    print(f"   SMILES: {Chem.MolToSmiles(mol)}")

    # Compress to text format
    text = sdf_to_compact_text(mol)
    print(f"\nCompact Text Format (length: {len(text)}):")
    print(f"   {text[:100]}..." if len(text) > 100 else f"   {text}")

    # Reconstruct molecule
    mol_restored = compact_text_to_mol(text)
    
    # Validate reconstruction quality
    print(f"\nReconstructed Molecule Validation:")
    print(f"   Atom count match: {mol.GetNumAtoms() == mol_restored.GetNumAtoms()}")
    print(f"   Bond count match: {mol.GetNumBonds() == mol_restored.GetNumBonds()}")
    
    # Calculate RMSD
    rmsd = calculate_rmsd(mol, mol_restored)
    print(f"   RMSD: {rmsd:.6f}")
    
    # Verify atom order
    atoms_match = True
    for i in range(mol.GetNumAtoms()):
        if mol.GetAtomWithIdx(i).GetSymbol() != mol_restored.GetAtomWithIdx(i).GetSymbol():
            atoms_match = False
            break
    print(f"   Atom order match: {atoms_match}")

    # Save reconstructed SDF
    writer = Chem.SDWriter(save_path)
    writer.write(mol_restored)
    writer.close()
    print(f"\nReconstructed SDF saved to: {save_path}")
    
    return rmsd < 1e-4  # Return whether conversion is lossless


def convert_qm9_sdf_to_llamafactory_json(sdf_path, output_json_path, max_mols=1000, 
                                        error_log_path="conversion_errors.txt", 
                                        test_roundtrip=True):
    """
    Convert QM9 SDF to LlamaFactory JSON format with optional roundtrip testing.
    
    Args:
        sdf_path: Path to input SDF file
        output_json_path: Path to output JSON file
        max_mols: Maximum number of molecules to convert (default: 1000)
        error_log_path: Path to error log file (default: "conversion_errors.txt")
        test_roundtrip: Whether to test roundtrip accuracy (default: True)
        
    Returns:
        Summary message string
    """
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")  # Suppress RDKit warnings

    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    output_data = []
    error_log = []
    failed_roundtrips = 0

    for idx, mol in enumerate(tqdm(suppl, desc="Converting molecules")):
        if mol is None:
            error_log.append(f"[{idx}] Invalid molecule (None)")
            continue
            
        try:
            # Basic validation
            if mol.GetNumAtoms() == 0:
                error_log.append(f"[{idx}] Empty molecule")
                continue
                
            # Generate SMILES
            smiles = Chem.MolToSmiles(mol)
            
            # Convert to compact text
            text = sdf_to_compact_text(mol)
            
            # Optional roundtrip test
            if test_roundtrip:
                try:
                    mol_restored = compact_text_to_mol(text)
                    rmsd = calculate_rmsd(mol, mol_restored)
                    
                    if rmsd > 1e-4:  # Log high RMSD but don't exclude
                        failed_roundtrips += 1
                        print(rmsd)
                        
                        error_log.append(f"[{idx}] High RMSD: {rmsd:.6f}")
                except Exception as e:
                    error_log.append(f"[{idx}] Roundtrip failed: {str(e)}")
                    continue
            
            # Create training entry
            entry = {
                "index": idx,
                "instruction": "Convert the molecular SMILES to compact 3D representation.",
                "input": smiles,
                "output": text
            }
            output_data.append(entry)
            
        except Exception as e:
            error_log.append(f"[{idx}] Conversion error: {str(e)}")
            continue

        if len(output_data) >= max_mols:
            break

    # Save results
    with open(output_json_path, "w") as f:
        json.dump(output_data, f, indent=2)

    # Save error log
    if error_log:
        with open(error_log_path, "w") as log:
            log.write("\n".join(error_log))

    print(f"\nConversion Statistics:")
    print(f"   Successfully converted: {len(output_data)}")
    print(f"   Conversion errors: {len(error_log)}")
    if test_roundtrip:
        print(f"   High roundtrip RMSD: {failed_roundtrips}")

    return f"Saved {len(output_data)} molecules to {output_json_path}"


def save_restored_mols_from_json_with_validation(json_path, output_sdf_path, 
                                                 cleaned_json_path=None,
                                                 error_log_path="restoration_errors.txt"):
    """
    Restore molecules from JSON file and save as SDF, recording successful indices and cleaning failed entries.
    Ensures molecules written to SDF correspond exactly with recorded indices.
    
    Args:
        json_path: Path to input JSON file
        output_sdf_path: Path to output SDF file
        cleaned_json_path: Path to save cleaned JSON (optional)
        error_log_path: Path to error log file (default: "restoration_errors.txt")
        
    Returns:
        Tuple of (successful_indices, restored_count, failed_count)
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    error_log = []
    successful_entries = []  # Record successful entries
    successful_indices = []  # Record successful original indices
    successful_mols = []  # Record successful molecule objects
    
    # Step 1: Attempt to convert all molecules, but don't write to SDF immediately
    print("Step 1: Testing molecule conversion...")
    for entry_idx, entry in enumerate(tqdm(data, desc="Testing molecule conversion")):
        original_index = entry.get("index", entry_idx)
        try:
            mol = compact_text_to_mol(entry["output"])
            # Validate molecule
            if mol is None:
                raise ValueError("Molecule is None after conversion")
            if mol.GetNumAtoms() == 0:
                raise ValueError("Molecule has no atoms")
            
            # Only record completely successful conversions
            successful_entries.append(entry)
            successful_indices.append(original_index)
            successful_mols.append(mol)
            
        except Exception as e:
            error_log.append(f"[JSON entry {entry_idx}, original index {original_index}] {str(e)}")
            continue

    # Step 2: Write successfully converted molecules to SDF
    print(f"Step 2: Writing {len(successful_mols)} successfully converted molecules to SDF...")
    writer = Chem.SDWriter(output_sdf_path)
    actually_written = 0
    
    for i, mol in enumerate(tqdm(successful_mols, desc="Writing to SDF")):
        try:
            writer.write(mol)
            actually_written += 1
        except Exception as e:
            # If write fails, remove from success list
            error_log.append(f"[SDF write failed for index {successful_indices[i]}] {str(e)}")
            # Mark this position for removal
            successful_mols[i] = None
    
    writer.close()
    
    # Step 3: Clean up failed write entries
    if actually_written != len(successful_mols):
        print(f"Warning: Detected {len(successful_mols) - actually_written} molecules failed SDF write, cleaning up...")
        cleaned_entries = []
        cleaned_indices = []
        
        for i, mol in enumerate(successful_mols):
            if mol is not None:  # Only keep successfully written ones
                cleaned_entries.append(successful_entries[i])
                cleaned_indices.append(successful_indices[i])
        
        successful_entries = cleaned_entries
        successful_indices = cleaned_indices

    # Save cleaned JSON (only includes successfully converted and written to SDF entries)
    if cleaned_json_path:
        with open(cleaned_json_path, "w") as f:
            json.dump(successful_entries, f, indent=2)
        print(f"Saved cleaned JSON to {cleaned_json_path}")

    # Save error log
    if error_log:
        with open(error_log_path, "w") as log:
            log.write("\n".join(error_log))

    print(f"Restoration Statistics:")
    print(f"   Total JSON entries: {len(data)}")
    print(f"   Conversion successful: {len(successful_mols)} molecules")
    print(f"   SDF write successful: {actually_written} molecules")
    print(f"   Total failed: {len(error_log)} molecules")
    print(f"   Final success rate: {actually_written/len(data)*100:.2f}%")

    return successful_indices, actually_written, len(error_log)


def validate_sdf_roundtrip_with_proper_indexing(original_sdf_path, json_path, restored_sdf_path,
                                                validation_report_path="validation_report.txt",
                                                rmsd_threshold=1e-4):
    """
    Properly validate SDF roundtrip conversion quality, handling index matching issues.
    Special attention to hydrogen atom handling consistency.
    
    Args:
        original_sdf_path: Path to original SDF file
        json_path: Path to JSON file
        restored_sdf_path: Path to save restored SDF file
        validation_report_path: Path to save validation report (default: "validation_report.txt")
        rmsd_threshold: RMSD threshold for perfect match (default: 1e-4)
        
    Returns:
        Dictionary containing validation statistics, or None if critical error
    """
    print("Starting SDF roundtrip conversion quality validation...")
    
    # 1. Read original SDF file (ensure consistent hydrogen handling)
    print("Reading original SDF file...")
    original_suppl = Chem.SDMolSupplier(original_sdf_path, removeHs=False, sanitize=False)
    original_mols = {}  # Use dictionary, key is index
    original_count = 0
    
    for idx, mol in enumerate(original_suppl):
        if mol is not None:
            original_mols[idx] = mol
        original_count += 1
    
    print(f"Original SDF: {original_count} molecules, valid: {len(original_mols)}")
    
    # 2. Get successful indices from JSON and restore molecules to SDF
    print("Restoring molecules from JSON to SDF...")
    successful_indices, restored_count, failed_count = save_restored_mols_from_json_with_validation(
        json_path, 
        restored_sdf_path + "_temp.sdf",  # Temporary file
        json_path.replace(".json", "_cleaned.json")
    )
    
    # 3. Read restored SDF file (ensure consistent hydrogen handling)
    print("Reading restored SDF file...")
    restored_suppl = Chem.SDMolSupplier(restored_sdf_path + "_temp.sdf", removeHs=False, sanitize=False)
    restored_mols = []
    
    for mol in restored_suppl:
        if mol is not None:
            restored_mols.append(mol)
    
    print(f"Restored SDF: {len(restored_mols)} molecules")
    print(f"Successful indices recorded: {len(successful_indices)}")
    
    # 4. Ensure index and molecule counts match exactly
    if len(restored_mols) != len(successful_indices):
        print(f"Critical Error: Restored molecule count ({len(restored_mols)}) doesn't match successful index count ({len(successful_indices)})")
        print("This indicates an issue in the SDF write process, check save_restored_mols_from_json_with_validation function")
        return None
    
    # 5. Validate correspondences
    print("Starting molecule-by-molecule validation...")
    validation_results = []
    high_rmsd_count = 0
    perfect_match_count = 0
    atom_mismatch_count = 0
    bond_mismatch_count = 0
    
    for i in tqdm(range(len(restored_mols)), desc="Validating molecules"):
        original_idx = successful_indices[i]
        
        if original_idx not in original_mols:
            validation_results.append(f"[{i}] Original index {original_idx} not found in original SDF")
            continue
            
        original_mol = original_mols[original_idx]
        restored_mol = restored_mols[i]
        
        # Basic checks
        if original_mol.GetNumAtoms() != restored_mol.GetNumAtoms():
            atom_mismatch_count += 1
            validation_results.append(f"[{i}] Atom count mismatch: {original_mol.GetNumAtoms()} vs {restored_mol.GetNumAtoms()} (original index: {original_idx})")
            continue
            
        if original_mol.GetNumBonds() != restored_mol.GetNumBonds():
            bond_mismatch_count += 1
            validation_results.append(f"[{i}] Bond count mismatch: {original_mol.GetNumBonds()} vs {restored_mol.GetNumBonds()} (original index: {original_idx})")
            continue
        
        # Check atom type sequence
        original_atoms = [atom.GetSymbol() for atom in original_mol.GetAtoms()]
        restored_atoms = [atom.GetSymbol() for atom in restored_mol.GetAtoms()]
        
        if original_atoms != restored_atoms:
            validation_results.append(f"[{i}] Atom sequence mismatch (original index: {original_idx})")
            validation_results.append(f"    Original: {' '.join(original_atoms[:10])}{'...' if len(original_atoms) > 10 else ''}")
            validation_results.append(f"    Restored: {' '.join(restored_atoms[:10])}{'...' if len(restored_atoms) > 10 else ''}")
            continue
        
        # Calculate RMSD
        try:
            rmsd = calculate_rmsd(original_mol, restored_mol)
            
            if rmsd < rmsd_threshold:
                perfect_match_count += 1
            elif rmsd > 0.1:  # Higher RMSD threshold
                high_rmsd_count += 1
                validation_results.append(f"[{i}] High RMSD: {rmsd:.6f} (original index: {original_idx})")
            
        except Exception as e:
            validation_results.append(f"[{i}] RMSD calculation failed: {str(e)} (original index: {original_idx})")
    
    # 6. Generate validation report
    total_validated = len(restored_mols)
    report = [
        "SDF Roundtrip Conversion Validation Report",
        "=" * 50,
        f"Total original molecules: {original_count}",
        f"Valid original molecules: {len(original_mols)}",
        f"JSON conversion attempts: {len(successful_indices)}",
        f"SDF restoration successful: {restored_count}",
        f"SDF restoration failed: {failed_count}",
        f"Validation pairs: {total_validated}",
        f"Perfect matches (RMSD<{rmsd_threshold}): {perfect_match_count}",
        f"Atom count mismatches: {atom_mismatch_count}",
        f"Bond count mismatches: {bond_mismatch_count}",
        f"High RMSD (>0.1): {high_rmsd_count}",
        f"Perfect structure match rate: {perfect_match_count/total_validated*100:.2f}%" if total_validated > 0 else "N/A",
        f"Basic structure match rate: {(perfect_match_count + high_rmsd_count)/total_validated*100:.2f}%" if total_validated > 0 else "N/A",
        "",
        "Detailed Issue List:",
        "-" * 30
    ]
    
    # Display first 50 issues, grouped by type
    atom_issues = [r for r in validation_results if "Atom count mismatch" in r]
    bond_issues = [r for r in validation_results if "Bond count mismatch" in r]
    atom_seq_issues = [r for r in validation_results if "Atom sequence mismatch" in r]
    rmsd_issues = [r for r in validation_results if "High RMSD" in r]
    
    if atom_issues:
        report.append("Atom Count Mismatches (first 10):")
        report.extend(atom_issues[:10])
        report.append("")
    
    if bond_issues:
        report.append("Bond Count Mismatches (first 10):")
        report.extend(bond_issues[:10])
        report.append("")
        
    if atom_seq_issues:
        report.append("Atom Sequence Mismatches (first 5):")
        report.extend(atom_seq_issues[:15])  # Include detailed info, so show fewer
        report.append("")
    
    if rmsd_issues:
        report.append("High RMSD Issues (first 10):")
        report.extend(rmsd_issues[:10])
    
    # Save report
    with open(validation_report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    
    # Rename temporary file to final file
    import os
    os.rename(restored_sdf_path + "_temp.sdf", restored_sdf_path)
    
    print(f"\nValidation complete! Report saved to: {validation_report_path}")
    print(f"Cleaned SDF saved to: {restored_sdf_path}")
    
    return {
        "total_original": len(original_mols),
        "json_attempts": len(successful_indices),
        "sdf_restored": restored_count,
        "sdf_failed": failed_count,
        "validated_pairs": total_validated,
        "perfect_matches": perfect_match_count,
        "atom_mismatches": atom_mismatch_count,
        "bond_mismatches": bond_mismatch_count,
        "high_rmsd": high_rmsd_count,
        "structure_match_rate": perfect_match_count/total_validated if total_validated > 0 else 0,
        "basic_match_rate": (perfect_match_count + high_rmsd_count)/total_validated if total_validated > 0 else 0
    }


if __name__ == "__main__":
    # Example usage
    # Complete validation workflow
    original_sdf = "path/to/gdb9.sdf"
    json_file = "qm9_compact.json"
    restored_sdf = "restored_qm9.sdf"

    # Convert SDF to JSON
    # convert_qm9_sdf_to_llamafactory_json(original_sdf, json_file, max_mols=140000)
    
    # Perform complete validation
    # results = validate_sdf_roundtrip_with_proper_indexing(
    #     original_sdf_path=original_sdf,
    #     json_path=json_file,
    #     restored_sdf_path=restored_sdf,
    #     validation_report_path="detailed_validation_report.txt"
    # )
    
    # print("\nFinal Statistics:")
    # for key, value in results.items():
    #     print(f"   {key}: {value}")
