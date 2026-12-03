#!/usr/bin/env python3
"""
extract_medoid_frames.py
------------------------
Calculates the medoid (most representative central structure) for each cluster
from a frame similarity matrix and cluster assignment file.

Optionally uses MDTraj to extract and save PDB files for each medoid frame.
"""

import json
from pathlib import Path
import click
import numpy as np


def find_cluster_medoids(similarity_matrix: np.ndarray, clusters_dict: dict):
    """
    Finds the medoid frame index for each cluster.
    
    The medoid is defined as the frame within a cluster that has the highest
    average similarity to all other frames in the same cluster:
    
        i* = argmax_{i in C_k} sum_{j in C_k} S_{i,j}
    """
    medoids = {}
    
    for cluster_name, cluster_info in clusters_dict.items():
        if isinstance(cluster_info, dict):
            frames = cluster_info.get("frame_indices", [])
            c_id = cluster_info.get("cluster_id", cluster_name)
        else:
            frames = cluster_info
            c_id = cluster_name
            
        if not frames:
            continue
            
        frames = np.array(frames, dtype=int)
        
        if len(frames) == 1:
            medoid_idx = int(frames[0])
            avg_sim = 1.0
        else:
            # Submatrix of similarities for frames in this cluster
            sub_mat = similarity_matrix[np.ix_(frames, frames)]
            # Sum of similarities for each candidate frame in the cluster
            sim_sums = np.sum(sub_mat, axis=1)
            best_local_idx = np.argmax(sim_sums)
            medoid_idx = int(frames[best_local_idx])
            avg_sim = float(np.mean(sub_mat[best_local_idx, :]))
            
        medoids[str(c_id)] = {
            "cluster_id": c_id,
            "medoid_frame_index": medoid_idx,
            "cluster_size": len(frames),
            "medoid_mean_similarity": round(avg_sim, 4),
            "all_frame_indices": frames.tolist()
        }
        
    return medoids


@click.command()
@click.option('-s', '--similarity', 'sim_path', default='frame_overlaps.npz', type=click.Path(exists=True),
              help='Path to frame overlaps .npz or .json file.')
@click.option('-c', '--clusters', 'clusters_path', default='cluster_assignments.json', type=click.Path(exists=True),
              help='Path to cluster_assignments.json file.')
@click.option('-t', '--topology', 'top_path', default=None, type=click.Path(exists=True),
              help='Optional topology file (.pdb, .prmtop) for extracting PDB files.')
@click.option('-traj', '--trajectory', 'traj_path', default=None, type=click.Path(exists=True),
              help='Optional trajectory file (.dcd, .nc, .xtc) for extracting PDB files.')
@click.option('-o', '--output', 'out_path', default='medoid_summary.json', type=click.Path(),
              help='Output JSON file path for medoid summary.')
def main(sim_path, clusters_path, top_path, traj_path, out_path):
    """Finds representative medoid structures for each RNA trajectory cluster."""
    # 1. Load similarity matrix
    sim_p = Path(sim_path)
    if sim_p.suffix == '.npz':
        data = np.load(sim_p)
        if 'normalized_similarity' in data:
            mat = data['normalized_similarity']
        elif 'frame_similarity' in data:
            mat = data['frame_similarity'] / np.max(data['frame_similarity'])
        else:
            mat = data[data.files[0]]
    elif sim_p.suffix == '.json':
        with open(sim_p, 'r') as f:
            jdata = json.load(f)
        mat = np.array(jdata['normalized_similarity_matrix'])
    else:
        click.echo("[!] Unsupported similarity matrix format.", err=True)
        return

    # 2. Load cluster assignments
    with open(clusters_path, 'r') as f:
        cdata = json.load(f)
        
    clusters_dict = cdata.get('clusters', cdata)

    # 3. Compute medoids
    click.echo(f"[*] Calculating medoid frames for {len(clusters_dict)} clusters...")
    medoids = find_cluster_medoids(mat, clusters_dict)

    print("\n[✓] Cluster Medoids Found:")
    print("=" * 65)
    for c_key, m_info in medoids.items():
        print(f"  Cluster {m_info['cluster_id']}:")
        print(f"    Medoid Frame Index : Frame {m_info['medoid_frame_index']}")
        print(f"    Cluster Size       : {m_info['cluster_size']} frames")
        print(f"    Medoid Representativeness (Avg Similarity): {m_info['medoid_mean_similarity']:.4f}\n")

    # 4. Save JSON summary
    with open(out_path, 'w') as f:
        json.dump(medoids, f, indent=2)
    click.echo(f"[✓] Saved medoid summary to '{out_path}'")

    # 5. Extract PDB structures if topology and trajectory are provided
    if top_path and traj_path:
        try:
            import mdtraj as md
            click.echo(f"\n[*] Extracting PDB structures from trajectory '{traj_path}'...")
            traj = md.load(traj_path, top=top_path)
            
            for c_key, m_info in medoids.items():
                f_idx = m_info['medoid_frame_index']
                pdb_filename = f"medoid_cluster_{m_info['cluster_id']}_frame_{f_idx}.pdb"
                
                # Extract frame and save PDB
                frame_traj = traj[f_idx]
                frame_traj.save_pdb(pdb_filename)
                click.echo(f"  [+] Saved medoid PDB: {pdb_filename}")
                
        except Exception as e:
            click.echo(f"[!] Warning: Could not extract PDB files via MDTraj: {e}", err=True)


if __name__ == '__main__':
    main()
