#!/usr/bin/env python3
"""
compute_fourier_vectors.py
--------------------------
Loads RNA dihedral angles from JSON (extracted via extract_rna_dihedrals.py)
and computes damped Fourier feature vectors (up to harmonic mode M=6, sigma=0.2 rad).

Exports a 3D NumPy array of shape (n_frames, n_residues, 91) to an .npz file.
"""

import json
from pathlib import Path
import click
import numpy as np

DIHEDRAL_NAMES = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'chi']


def compute_dihedral_fourier_block(theta, max_mode=6, sigma=0.2):
    """
    Computes a (1 + 2*max_mode) dimensional Fourier vector for a single dihedral angle (radians).
    
    DC component (m=0): 1 / (2*pi)
    m >= 1 components:  sqrt(2) * exp(-0.5 * m^2 * sigma^2) / (2*pi) * [cos(m*theta), sin(m*theta)]
    """
    block_dim = 1 + 2 * max_mode
    block = np.zeros(block_dim, dtype=np.float64)

    if theta is None or np.isnan(theta):
        return block

    block[0] = 1.0 / (2.0 * np.pi)
    for m in range(1, max_mode + 1):
        weight = np.sqrt(2.0) * np.exp(-0.5 * (m**2) * (sigma**2)) / (2.0 * np.pi)
        block[2 * m - 1] = weight * np.cos(m * theta)
        block[2 * m] = weight * np.sin(m * theta)

    return block


def build_residue_fourier_vector(angles_dict, max_mode=6, sigma=0.2):
    """
    Concatenates the 13-element Fourier blocks for all 7 RNA dihedrals of a single residue.
    Returns a 1D NumPy vector of length 7 * (1 + 2*max_mode) = 91 features.
    """
    block_dim = 1 + 2 * max_mode
    vec = np.zeros(len(DIHEDRAL_NAMES) * block_dim, dtype=np.float64)

    for idx, name in enumerate(DIHEDRAL_NAMES):
        if name in angles_dict:
            theta = angles_dict[name]
            block = compute_dihedral_fourier_block(theta, max_mode=max_mode, sigma=sigma)
            start_i = idx * block_dim
            vec[start_i: start_i + block_dim] = block

    return vec


@click.command()
@click.option('-i', '--input', 'input_path', required=True, type=click.Path(exists=True),
              help='Path to input rna_dihedrals.json file.')
@click.option('-o', '--output', 'output_path', default='fourier_vectors.npz', type=click.Path(),
              help='Path for output .npz file containing Fourier vectors.')
@click.option('-m', '--max-mode', default=6, type=int, show_default=True,
              help='Maximum Fourier harmonic mode M.')
@click.option('-s', '--sigma', default=0.2, type=float, show_default=True,
              help='Gaussian damping parameter sigma in radians.')
def main(input_path, output_path, max_mode, sigma):
    """Loads dihedral JSON data, computes damped Fourier vectors, and saves to .npz."""
    click.echo(f"[*] Loading dihedral JSON from '{input_path}'...")
    with open(input_path, 'r') as f:
        data = json.load(f)

    frames_data = data.get('frames', [])
    n_frames = len(frames_data)

    if n_frames == 0:
        click.echo("[!] Error: No frames found in input JSON.", err=True)
        return

    # Collect active residue keys (ignoring empty solvent dicts)
    all_res_keys = set()
    for f in frames_data:
        for r_k, r_v in f.get('residues', {}).items():
            if r_v:  # Only active RNA residues with non-empty dihedral angles
                all_res_keys.add(r_k)

    try:
        sorted_res_keys = sorted(all_res_keys, key=lambda x: int(x))
    except ValueError:
        sorted_res_keys = sorted(all_res_keys)

    n_residues = len(sorted_res_keys)
    block_dim = 1 + 2 * max_mode
    total_features = len(DIHEDRAL_NAMES) * block_dim

    click.echo(f"[*] Processing {n_frames} frames x {n_residues} active RNA residues...")
    click.echo(f"[*] Vector dimensions: {len(DIHEDRAL_NAMES)} dihedrals x {block_dim} modes = {total_features} features per residue")

    fourier_tensor = np.zeros((n_frames, n_residues, total_features), dtype=np.float64)

    for f_idx, f_data in enumerate(frames_data):
        res_dict = f_data.get('residues', {})
        for r_idx, r_key in enumerate(sorted_res_keys):
            if r_key in res_dict and res_dict[r_key]:
                angles_dict = res_dict[r_key]
                vec = build_residue_fourier_vector(angles_dict, max_mode=max_mode, sigma=sigma)
                fourier_tensor[f_idx, r_idx, :] = vec

    out_p = Path(output_path)
    np.savez_compressed(
        out_p,
        fourier_vectors=fourier_tensor,
        residue_ids=np.array(sorted_res_keys),
        dihedral_names=np.array(DIHEDRAL_NAMES),
        n_frames=n_frames,
        n_residues=n_residues,
        max_mode=max_mode,
        sigma=sigma
    )

    click.echo(f"[✓] Successfully saved Fourier vectors tensor shape {fourier_tensor.shape} to '{out_p}'.")


if __name__ == '__main__':
    main()
