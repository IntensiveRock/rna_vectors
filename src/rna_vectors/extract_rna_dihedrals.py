#!/usr/bin/env python3
"""
extract_rna_dihedrals.py
------------------------
CLI tool using `click` and `mdtraj` to extract RNA backbone and glycosidic dihedrals
(alpha, beta, gamma, delta, epsilon, zeta, chi) from trajectory files.
Automatically filters out solvent water molecules and ions.
"""

import json
from pathlib import Path
import click
import numpy as np


def compute_all_rna_dihedrals(traj):
    """Extracts all 7 RNA dihedrals for all RNA residues in an MDTraj trajectory."""
    import mdtraj as md

    topo = traj.topology
    atom_map = {
        (a.residue.index, a.name.replace("*", "'")): a.index for a in topo.atoms
    }

    angles = {}
    res_map = {}

    backbone_defs = {
        "alpha": [("O3'", -1), ("P", 0), ("O5'", 0), ("C5'", 0)],
        "beta": [("P", 0), ("O5'", 0), ("C5'", 0), ("C4'", 0)],
        "gamma": [("O5'", 0), ("C5'", 0), ("C4'", 0), ("C3'", 0)],
        "delta": [("C5'", 0), ("C4'", 0), ("C3'", 0), ("O3'", 0)],
        "epsilon": [("C4'", 0), ("C3'", 0), ("O3'", 0), ("P", 1)],
        "zeta": [("C3'", 0), ("O3'", 0), ("P", 1), ("O5'", 1)],
    }

    for name, defs in backbone_defs.items():
        indices = []
        res_list = []
        for r in range(topo.n_residues):
            quad = [atom_map.get((r + offset, a_name)) for a_name, offset in defs]
            if all(idx is not None for idx in quad):
                indices.append(quad)
                res_list.append(r)

        if indices:
            angles[name] = md.compute_dihedrals(traj, np.array(indices))
            res_map[name] = res_list

    chi_indices = []
    chi_res_list = []
    for r_idx, res in enumerate(topo.residues):
        r_name = res.name.upper().strip()
        if any(b in r_name for b in ["C", "U", "CYT", "URA", "U5", "U3", "C5", "C3"]):
            quad_names = ["O4'", "C1'", "N1", "C2"]
        else:
            quad_names = ["O4'", "C1'", "N9", "C4"]

        quad = [atom_map.get((r_idx, a_name)) for a_name in quad_names]
        if all(idx is not None for idx in quad):
            chi_indices.append(quad)
            chi_res_list.append(r_idx)

    if chi_indices:
        angles["chi"] = md.compute_dihedrals(traj, np.array(chi_indices))
        res_map["chi"] = chi_res_list

    return angles, res_map


@click.command()
@click.option(
    "-t",
    "--topology",
    required=True,
    type=click.Path(exists=True),
    help="Path to topology file (.pdb, .prmtop, etc.).",
)
@click.option(
    "-i",
    "--trajectory",
    required=True,
    type=click.Path(exists=True),
    help="Path to trajectory file (.dcd, .nc, .xtc, .pdb).",
)
@click.option(
    "-o",
    "--output",
    default="rna_dihedrals.json",
    type=click.Path(),
    help="Output file path.",
)
@click.option(
    "--out-format",
    type=click.Choice(["json", "sexp", "npz"], case_sensitive=False),
    default="json",
    help="Output data format: json, sexp (Common Lisp S-expr), or npz.",
)
def main(topology, trajectory, output, out_format):
    """Extract RNA backbone and glycosidic dihedrals across trajectory frames.
    Filters out water/solvent molecules automatically.
    """
    import mdtraj as md

    click.echo(f"[*] Loading trajectory '{trajectory}' with topology '{topology}'...")
    traj = md.load(trajectory, top=topology)

    click.echo("[*] Computing RNA dihedrals (alpha, beta, gamma, delta, epsilon, zeta, chi)...")
    angles, res_map = compute_all_rna_dihedrals(traj)

    # Identify active RNA residues (excluding water/solvent)
    rna_res_indices = sorted(list(set(r for r_list in res_map.values() for r in r_list)))
    click.echo(f"[+] Identified {len(rna_res_indices)} RNA residues out of {traj.topology.n_residues} total residues.")

    n_frames = traj.n_frames
    dihedral_names = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "chi"]

    structured_data = {
        "n_frames": n_frames,
        "n_residues": len(rna_res_indices),
        "residue_ids": rna_res_indices,
        "residue_names": [traj.topology.residue(r).name for r in rna_res_indices],
        "dihedrals": dihedral_names,
        "frames": [],
    }

    for f_idx in range(n_frames):
        frame_data = {"frame_idx": f_idx, "residues": {}}
        for r_idx in rna_res_indices:
            res_dict = {}
            for name in dihedral_names:
                if name in angles and r_idx in res_map[name]:
                    col_idx = res_map[name].index(r_idx)
                    val = float(angles[name][f_idx, col_idx])
                    res_dict[name] = round(val, 6)
            if res_dict:
                frame_data["residues"][str(r_idx)] = res_dict
        structured_data["frames"].append(frame_data)

    out_p = Path(output)
    if out_format == "json":
        with open(out_p, "w") as f:
            json.dump(structured_data, f, indent=2)
        click.echo(f"[✓] Saved JSON dataset to {out_p}")

    elif out_format == "sexp":
        with open(out_p, "w") as f:
            f.write(";; RNA Dihedral Angles Dataset for Common Lisp\n(\n")
            for f_data in structured_data["frames"]:
                f.write(f"  (:frame {f_data['frame_idx']}\n   :residues (\n")
                for r_id, r_angles in f_data["residues"].items():
                    angle_str = " ".join([f":{k} {v:.6f}" for k, v in r_angles.items()])
                    f.write(f"     (:res-id {r_id} {angle_str})\n")
                f.write("   ))\n")
            f.write(")\n")
        click.echo(f"[✓] Saved Common Lisp S-expression to {out_p}")

    elif out_format == "npz":
        np_dict = {name: arr for name, arr in angles.items()}
        np.savez_compressed(out_p, **np_dict)
        click.echo(f"[✓] Saved NumPy compressed archive to {out_p}")


if __name__ == "__main__":
    main()
