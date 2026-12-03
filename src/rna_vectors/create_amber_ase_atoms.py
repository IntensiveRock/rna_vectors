#!/usr/bin/env python3
"""
create_amber_ase_atoms.py
-------------------------
Script to load AMBER topology (.prmtop) and trajectory (.nc) files using MDTraj or ParmEd,
convert them into ASE `Atoms` objects, and attach AMBER residue names, residue IDs,
and atom names using `atoms.set_array()`.

When exported to .pdb or .extxyz, these metadata arrays are preserved for easy
visualization in VMD and PyMOL.
"""

import numpy as np


def load_amber_trajectory_to_ase(prmtop_file: str, nc_file: str = None):
    """
    Loads AMBER topology (.prmtop) and optional trajectory (.nc) using MDTraj,
    returning a list of ASE `Atoms` objects with AMBER residue names, residue IDs,
    and atom names attached via `set_array()`.

    Parameters
    ----------
    prmtop_file : str
        Path to AMBER topology file (.prmtop or .parm7).
    nc_file : str, optional
        Path to AMBER NetCDF trajectory file (.nc or .netcdf or .crd). If None,
        only the topology frame is converted.

    Returns
    -------
    ase_frames : list of ase.Atoms
        List of ASE Atoms objects for each frame, with 'atomtypes', 'residuenames',
        and 'residuenumbers' arrays attached.
    """
    import mdtraj as md
    from ase import Atoms

    print(f"[*] Loading AMBER topology '{prmtop_file}'" + (f" and trajectory '{nc_file}'..." if nc_file else "..."))
    if nc_file:
        traj = md.load(nc_file, top=prmtop_file)
    else:
        traj = md.load(prmtop_file)

    n_frames = traj.n_frames
    n_atoms = traj.n_atoms
    print(f"[+] Loaded {n_frames} frame(s) with {n_atoms} atoms.")

    # 1. Extract AMBER metadata arrays from MDTraj topology
    atom_names = np.array([a.name for a in traj.topology.atoms], dtype="<U8")
    res_names  = np.array([a.residue.name for a in traj.topology.atoms], dtype="<U8")
    res_ids    = np.array([a.residue.resSeq for a in traj.topology.atoms], dtype=int)
    elements   = [a.element.symbol if a.element else "X" for a in traj.topology.atoms]

    ase_frames = []

    # 2. Convert each frame to ASE Atoms (unit conversion: nm -> Ångstroms)
    for frame_idx in range(n_frames):
        positions_angstrom = traj.xyz[frame_idx] * 10.0  # MDTraj uses nm; ASE uses Å
        
        # Periodic unit cell (if present)
        if traj.unitcell_vectors is not None:
            cell_angstrom = traj.unitcell_vectors[frame_idx] * 10.0
            pbc = True
        else:
            cell_angstrom = None
            pbc = False

        # Construct basic ASE Atoms object
        atoms = Atoms(
            symbols=elements,
            positions=positions_angstrom,
            cell=cell_angstrom,
            pbc=pbc
        )

        # 3. Attach AMBER metadata arrays using set_array()
        atoms.set_array("atomtypes", atom_names)       # Atom names (e.g. P, O5', C5', Mg2+)
        atoms.set_array("residuenames", res_names)     # Residue names (e.g. CUG, WAT, MG)
        atoms.set_array("residuenumbers", res_ids)     # Residue sequence numbers (1, 2, 3...)

        ase_frames.append(atoms)

    return ase_frames


def parmed_amber_to_ase(prmtop_file: str, nc_file: str = None):
    """
    Alternative loader using ParmEd instead of MDTraj.
    """
    import parmed as pmd
    from ase import Atoms

    amb = pmd.load_file(prmtop_file, nc_file) if nc_file else pmd.load_file(prmtop_file)
    
    atom_names = np.array([a.name for a in amb.atoms], dtype="<U8")
    res_names  = np.array([a.residue.name for a in amb.atoms], dtype="<U8")
    res_ids    = np.array([a.residue.number for a in amb.atoms], dtype=int)
    elements   = [a.element.name if hasattr(a, 'element') else a.name[0] for a in amb.atoms]

    positions_angstrom = amb.coordinates  # ParmEd uses Ångstroms directly
    cell_angstrom = amb.box[:3] if amb.box is not None else None

    atoms = Atoms(
        symbols=elements,
        positions=positions_angstrom,
        cell=cell_angstrom,
        pbc=True if cell_angstrom is not None else False
    )

    atoms.set_array("atomtypes", atom_names)
    atoms.set_array("residuenames", res_names)
    atoms.set_array("residuenumbers", res_ids)

    return atoms


if __name__ == "__main__":
    print("Helper functions for converting AMBER .prmtop/.nc to ASE Atoms with set_array().")
