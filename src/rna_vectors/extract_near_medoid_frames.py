#!/usr/bin/env python3
"""
extract_near_medoid_frames.py
-----------------------------
Finds the medoid for each trajectory cluster, identifies the top N frames most 
similar (nearest) to that medoid, and saves the summary to JSON.

Optionally uses MDTraj to extract PDB files for each selected structure.
"""

import json
from pathlib import Path
import click
import numpy as np


def find_near_medoid_frames(similarity_matrix: np.ndarray, clusters_dict: dict, n_near: int = 3):
    """
    For each cluster, computes the medoid and returns the top `n_near` frames
    closest (most similar) to the medoid.
    """
    results = {}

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
        n_cluster_frames = len(frames)

        if n_cluster_frames == 1:
            medoid_idx = int(frames[0])
            near_frames = [{
                "rank": 1,
                "frame_index": medoid_idx,
                "similarity_to_medoid": 1.0,
                "is_medoid": True
            }]
        else:
            # Sub-matrix for this cluster
            sub_mat = similarity_matrix[np.ix_(frames, frames)]
            # Sum of similarities for each frame in cluster
            sim_sums = np.sum(sub_mat, axis=1)
            best_local_idx = int(np.argmax(sim_sums))
            medoid_idx = int(frames[best_local_idx])

            # Similarities of all cluster frames to the medoid
            sims_to_medoid = sub_mat[best_local_idx, :]

            # Sort indices in descending order of similarity
            sorted_local_indices = np.argsort(-sims_to_medoid)

            # Take top N (or all if cluster has fewer than N)
            k_select = min(n_near, n_cluster_frames)
            top_local_indices = sorted_local_indices[:k_select]

            near_frames = []
            for rank_idx, loc_idx in enumerate(top_local_indices, start=1):
                f_idx = int(frames[loc_idx])
                sim_val = float(sims_to_medoid[loc_idx])
                near_frames.append({
                    "rank": int(rank_idx),
                    "frame_index": f_idx,
                    "similarity_to_medoid": round(sim_val, 4),
                    "is_medoid": bool(loc_idx == best_local_idx)
                })

        results[str(c_id)] = {
            "cluster_id": c_id,
            "medoid_frame_index": medoid_idx,
            "cluster_size": n_cluster_frames,
            "num_extracted": len(near_frames),
            "near_medoid_frames": near_frames
        }

    return results


@click.command()
@click.option('-s', '--similarity', 'sim_path', default='frame_overlaps.npz',
              type=click.Path(exists=True), help='Path to frame overlaps .npz or .json file.')
@click.option('-c', '--clusters', 'clusters_path', default='cluster_assignments.json',
              type=click.Path(exists=True), help='Path to cluster_assignments.json or clustering_comparison.json file.')
@click.option('-n', '--num-frames', 'n_near', default=3, type=int, show_default=True,
              help='Number of representative frames to extract per cluster (including medoid).')
@click.option('-t', '--topology', 'top_path', default=None,
              type=click.Path(exists=True), help='Optional topology file (.pdb, .prmtop) for extracting PDB files.')
@click.option('-traj', '--trajectory', 'traj_path', default=None,
              type=click.Path(exists=True), help='Optional trajectory file (.dcd, .nc, .xtc) for extracting PDB files.')
@click.option('-o', '--output', 'out_path', default='near_medoid_summary.json',
              type=click.Path(), help='Output JSON file path for summary.')
def main(sim_path, clusters_path, n_near, top_path, traj_path, out_path):
    """
    Extracts N structures near the medoid for each trajectory cluster.
    """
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

    with open(clusters_path, 'r') as f:
        cdata = json.load(f)

    clusters_dict = cdata.get('clusters', cdata)

    click.echo(f"[*] Extracting top {n_near} near-medoid frames for {len(clusters_dict)} clusters...")
    results = find_near_medoid_frames(mat, clusters_dict, n_near=n_near)

    print("\n[✓] Near-Medoid Frames Extracted:")
    print("=" * 70)
    for c_key, c_info in results.items():
        print(f"  Cluster {c_info['cluster_id']} (Total size: {c_info['cluster_size']} frames):")
        print(f"    Medoid Frame Index : Frame {c_info['medoid_frame_index']}")
        print(f"    Top {c_info['num_extracted']} Near-Medoid Structures:")
        for frame_item in c_info['near_medoid_frames']:
            tag = " (MEDOID)" if frame_item['is_medoid'] else ""
            print(f"      Rank {frame_item['rank']}: Frame {frame_item['frame_index']:>5d} | Similarity: {frame_item['similarity_to_medoid']:.4f}{tag}")
        print()

    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    click.echo(f"[✓] Saved near-medoid summary to '{out_path}'")

    if top_path and traj_path:
        try:
            import mdtraj as md
            click.echo(f"\n[*] Extracting PDB structures from trajectory '{traj_path}'...")
            traj = md.load(traj_path, top=top_path)

            for c_key, c_info in results.items():
                c_id = c_info['cluster_id']
                for item in c_info['near_medoid_frames']:
                    rank = item['rank']
                    f_idx = item['frame_index']
                    pdb_filename = f"cluster_{c_id}_rank_{rank}_frame_{f_idx}.pdb"
                    frame_traj = traj[f_idx]
                    frame_traj.save_pdb(pdb_filename)
                    click.echo(f"  [+] Saved: {pdb_filename}")

        except Exception as e:
            click.echo(f"[!] Warning: Could not extract PDB files via MDTraj: {e}", err=True)


if __name__ == '__main__':
    main()
