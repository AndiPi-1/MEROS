"""MEROS — Shared PDB file utilities."""

import numpy as np


def parse_residue_spec(spec):
    """Parse a residue specification string.

    Formats:
        "CHAIN:RESNUM"           → (chain, resnum, None)   — any/first altloc
        "CHAIN:RESNUM:ALTLOC"    → (chain, resnum, altloc) — specific altloc

    Returns:
        Tuple (chain, resnum, altloc_or_None).
    """
    parts = spec.split(":")
    if len(parts) == 2:
        return (parts[0], parts[1], None)
    elif len(parts) == 3:
        return (parts[0], parts[1], parts[2])
    else:
        raise ValueError(f"Invalid residue spec '{spec}'. "
                         f"Expected 'CHAIN:RESNUM' or 'CHAIN:RESNUM:ALTLOC'.")


def parse_group_targets(group_info):
    """Build a target set from a group's residue list.

    Returns:
        set of (chain, resnum, altloc_or_None) tuples.
    """
    return {parse_residue_spec(r) for r in group_info["residues"]}


def parse_pdb_line(line):
    """Parse a PDB ATOM/HETATM line into a dictionary."""
    return {
        "record_type": line[0:6].strip(),
        "atom_name": line[12:16].strip(),
        "alt_loc": line[16].strip(),
        "res_name": line[17:20].strip(),
        "chain": line[21].strip(),
        "res_num": line[22:26].strip(),
        "coords": np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]),
    }


def extract_atom_coords(pdb_path, atom_def, preferred_alt_loc=None):
    """
    Extract coordinates for a specific atom from a PDB file.

    Args:
        pdb_path: Path to PDB file.
        atom_def: Sequence of (record_type, atom_name, res_name, chain, res_num).
        preferred_alt_loc: Preferred alternate location indicator, or None for any.

    Returns:
        numpy array [x, y, z] or None if not found.
    """
    record_type, atom_name, res_name, chain, res_num = atom_def
    res_num = str(res_num)
    coords_with_alt = None
    coords_without_alt = None

    with open(pdb_path) as f:
        for line in f:
            if not line.startswith(record_type):
                continue
            parsed = parse_pdb_line(line)
            if (parsed["atom_name"] == atom_name
                    and parsed["res_name"] == res_name
                    and parsed["chain"] == chain
                    and parsed["res_num"] == res_num):
                if preferred_alt_loc and parsed["alt_loc"] == preferred_alt_loc:
                    return parsed["coords"]
                if parsed["alt_loc"] == "":
                    coords_without_alt = parsed["coords"]
                elif coords_with_alt is None:
                    coords_with_alt = parsed["coords"]

    if coords_without_alt is not None:
        return coords_without_alt
    return coords_with_alt


def extract_r_factors(pdb_path):
    """
    Extract R-work and R-free from a refined PDB REMARK 3 header.

    Returns:
        (r_work, r_free) as floats, or (None, None).
    """
    r_work = r_free = None
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("REMARK   3"):
                continue
            upper = line.upper()
            if "R VALUE" in upper and "(WORKING SET)" in upper:
                try:
                    r_work = float(line.split(":")[-1].strip())
                except ValueError:
                    pass
            elif "FREE R VALUE" in upper and "TEST SET" not in upper and "ERROR" not in upper:
                try:
                    val = line.split(":")[-1].strip()
                    if val and val != "NULL":
                        r_free = float(val)
                except ValueError:
                    pass
            if r_work is not None and r_free is not None:
                break
    return r_work, r_free


def extract_overall_b_factor(pdb_path):
    """
    Extract the overall mean B-factor from REMARK lines.

    Looks for a line containing 'Overall:' followed by min, max, mean values
    (as written by phenix.refine in its B-factor statistics block).

    Returns:
        Mean overall B-factor as float, or None.
    """
    with open(pdb_path) as f:
        for line in f:
            if "Overall:" in line:
                try:
                    idx = line.index("Overall:")
                    parts = line[idx + len("Overall:"):].strip().split()
                    return float(parts[2])   # min, max, mean
                except (IndexError, ValueError):
                    pass
    return None


def extract_group_values(pdb_path, groups):
    """
    Extract mean occupancy and mean B-factor for each residue group.

    Args:
        pdb_path: Path to a refined PDB file.
        groups: dict  group_name -> {"residues": ["CHAIN:RESNUM", ...], ...}

    Returns:
        List of dicts with keys: group_name, occupancy, b_factor.
    """
    results = []
    for group_name, group_info in groups.items():
        targets = parse_group_targets(group_info)
        occs, bfacs = [], []
        # Track which (chain, resnum) have been seen per altloc so that when
        # no altloc is specified we only take the first conformer encountered.
        seen_first = set()
        with open(pdb_path) as f:
            for line in f:
                if not (line.startswith("ATOM") or line.startswith("HETATM")):
                    continue
                chain = line[21].strip()
                res_num = line[22:26].strip()
                alt_loc = line[16].strip()

                for t_chain, t_resnum, t_altloc in targets:
                    if chain != t_chain or res_num != t_resnum:
                        continue
                    if t_altloc is not None:
                        # Specific altloc requested — must match exactly
                        if alt_loc != t_altloc:
                            continue
                    else:
                        # No altloc specified — take blank or first conformer
                        key = (chain, res_num, line[12:16].strip())
                        if alt_loc == "":
                            pass  # always accept blank altloc
                        elif key not in seen_first:
                            seen_first.add(key)
                        else:
                            continue
                    try:
                        occs.append(float(line[54:60]))
                        bfacs.append(float(line[60:66]))
                    except ValueError:
                        pass
                    break  # matched one target, don't double-count

        if occs:
            results.append({
                "group_name": group_name,
                "occupancy": round(np.mean(occs), 4),
                "b_factor": round(np.mean(bfacs), 2),
            })
    return results
