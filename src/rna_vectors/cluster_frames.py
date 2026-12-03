#!/usr/bin/env python3
"""
cluster_frames.py
-----------------
Uses SciPy's `fcluster` to slice hierarchical clustering trees of trajectory 
similarity matrices and group trajectory frames into distinct conformational clusters.
"""

import json
from pathlib import Path
import click
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


def cluster_trajectory_frames(
    similarity_matrix: np.ndarray,
    num_clusters: int = None,
    distance_cutoff: float = None,
    linkage_method: str = "average"
):
    """
    Slices a similarity matrix hierarchical tree into discrete cluster assignments.

    Returns:
    --------
    cluster_ids : np.ndarray (n_frames,)
        1-indexed array of cluster IDs assigned to each frame.
    clusters_dict : dict
        Mapping of cluster ID -> list of frame indices.
    linkage_matrix : np.ndarray
        SciPy linkage matrix Z.
    """
    n_frames = similarity_matrix.shape[0]
    sim_clean = np.clip(similarity_matrix, 0.0, 1.0)

    # Convert similarity S to distance D = 1 - S
    dist_matrix = 1.0 - sim_clean
    np.fill_diagonal(dist_matrix, 0.0)
    dist_matrix = (dist_matrix + dist_matrix.T) / 2.0

    # Condensed distance & Linkage
    condensed_dist = squareform(dist_matrix, checks=False)
    Z = linkage(condensed_dist, method=linkage_method)

    # Slice tree via fcluster
    if num_clusters is not None:
        cluster_ids = fcluster(Z, t=num_clusters, criterion='maxclust')
    elif distance_cutoff is not None:
        cluster_ids = fcluster(Z, t=distance_cutoff, criterion='distance')
    else:
        # Default: default to 3 clusters or max 0.2 distance cutoff
        cluster_ids = fcluster(Z, t=3, criterion='maxclust')

    # Group frames by cluster ID
    clusters_dict = {}
    for frame_idx, c_id in enumerate(cluster_ids):
        c_id_int = int(c_id)
        if c_id_int not in clusters_dict:
            clusters_dict[c_id_int] = []
        clusters_dict[c_id_int].append(frame_idx)

    return cluster_ids, clusters_dict, Z


@click.command()
@click.option('-i', '--input', 'input_path', default='frame_overlaps.npz', type=click.Path(exists=True),
              help='Path to input .npz or .json frame overlaps file.')
@click.option('-k', '--num-clusters', default=None, type=int,
              help='Target number of clusters (e.g. -k 3).')
@click.option('-d', '--distance-cutoff', default=None, type=float,
              help='Distance cutoff threshold for slicing (e.g. -d 0.15).')
@click.option('-m', '--method', 'linkage_method', default='average', show_default=True,
              type=click.Choice(['average', 'complete', 'single', 'ward']),
              help='Hierarchical clustering linkage method.')
@click.option('-o', '--output', 'output_path', default='cluster_assignments.json', type=click.Path(),
              help='Output JSON file to store cluster membership.')
def main(input_path, num_clusters, distance_cutoff, linkage_method, output_path):
    """Extracts discrete conformational cluster assignments from frame similarity matrices."""
    input_p = Path(input_path)

    if input_p.suffix == '.npz':
        data = np.load(input_p)
        if 'normalized_similarity' in data:
            mat = data['normalized_similarity']
        elif 'mean_residue_overlap' in data:
            mat = data['mean_residue_overlap']
            mat = mat / np.max(mat)
        elif 'frame_similarity' in data:
            mat = data['frame_similarity']
            mat = mat / np.max(mat)
        else:
            mat = data[data.files[0]]
    elif input_p.suffix == '.json':
        with open(input_p, 'r') as f:
            jdata = json.load(f)
        if 'normalized_similarity_matrix' in jdata:
            mat = np.array(jdata['normalized_similarity_matrix'])
        else:
            click.echo("[!] Error: Could not find 'normalized_similarity_matrix' in JSON.", err=True)
            return
    else:
        click.echo("[!] Unsupported file format. Use .npz or .json", err=True)
        return

    click.echo(f"[*] Processing similarity matrix with shape {mat.shape}...")

    cluster_ids, clusters_dict, Z = cluster_trajectory_frames(
        similarity_matrix=mat,
        num_clusters=num_clusters,
        distance_cutoff=distance_cutoff,
        linkage_method=linkage_method
    )

    n_found = len(clusters_dict)
    click.echo(f"\n[✓] Extracted {n_found} distinct structural clusters:")
    click.echo("=" * 60)

    summary_export = {
        "total_frames": mat.shape[0],
        "num_clusters_found": n_found,
        "linkage_method": linkage_method,
        "clusters": {}
    }

    for c_id in sorted(clusters_dict.keys()):
        frames = clusters_dict[c_id]
        pop_pct = (len(frames) / mat.shape[0]) * 100.0
        click.echo(f"  Cluster {c_id}: {len(frames)} frames ({pop_pct:.1f}%)")
        click.echo(f"    Frame indices: {frames[:10]}{'...' if len(frames) > 10 else ''}")

        # Compute intra-cluster mean similarity
        sub_mat = mat[np.ix_(frames, frames)]
        intra_sim = float(np.mean(sub_mat))
        click.echo(f"    Mean Intra-cluster Similarity: {intra_sim:.4f}\n")

        summary_export["clusters"][f"Cluster_{c_id}"] = {
            "cluster_id": c_id,
            "frame_count": len(frames),
            "population_percentage": round(pop_pct, 2),
            "mean_intra_similarity": round(intra_sim, 4),
            "frame_indices": frames
        }

    out_p = Path(output_path)
    with open(out_p, 'w') as f:
        json.dump(summary_export, f, indent=2)

    click.echo(f"[✓] Cluster assignments saved to '{out_p}'")


if __name__ == '__main__':
    main()
