#!/usr/bin/env python3
"""
find_optimal_clusters.py
------------------------
Evaluates cluster quality metrics across a range of k (e.g. k = 2..10)
for trajectory frame similarity/distance matrices to identify the optimal 
number of conformational clusters.

Metrics computed:
1. Silhouette Score (maximize)
2. Calinski-Harabasz Index (maximize)
3. Davies-Bouldin Index (minimize)
4. Dendrogram Merge Distance Jump / Acceleration
"""

import json
from pathlib import Path
import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score


def evaluate_clusters(
    similarity_matrix: np.ndarray,
    max_k: int = 10,
    linkage_method: str = "average"
):
    """
    Evaluates cluster metrics for k = 2 to max_k.
    Returns dictionary of metric arrays.
    """
    n_frames = similarity_matrix.shape[0]
    sim_clean = np.clip(similarity_matrix, 0.0, 1.0)
    
    # Distance matrix D = 1 - S
    dist_matrix = 1.0 - sim_clean
    np.fill_diagonal(dist_matrix, 0.0)
    dist_matrix = (dist_matrix + dist_matrix.T) / 2.0
    
    # SciPy linkage
    condensed_dist = squareform(dist_matrix, checks=False)
    Z = linkage(condensed_dist, method=linkage_method)
    
    k_range = list(range(2, min(max_k + 1, n_frames)))
    
    silhouettes = []
    ch_scores = []
    db_scores = []
    
    # Feature representation for sklearn metrics (using precomputed distance or similarity row vectors)
    # Using distance matrix as precomputed distance metric or vectors
    for k in k_range:
        labels = fcluster(Z, t=k, criterion='maxclust')
        
        # Silhouette Score (precomputed distance)
        sil = silhouette_score(dist_matrix, labels, metric='precomputed')
        silhouettes.append(sil)
        
        # Calinski-Harabasz and Davies-Bouldin (using similarity rows as features)
        ch = calinski_harabasz_score(sim_clean, labels)
        ch_scores.append(ch)
        
        db = davies_bouldin_score(sim_clean, labels)
        db_scores.append(db)
        
    # Dendrogram merge heights (last max_k merges)
    merge_heights = Z[-(max_k):, 2][::-1]
    
    return {
        'k_range': k_range,
        'silhouette': silhouettes,
        'calinski_harabasz': ch_scores,
        'davies_bouldin': db_scores,
        'merge_heights': merge_heights.tolist()
    }


def plot_cluster_metrics(results: dict, output_path: str):
    """Plots a 4-panel diagnostic chart of clustering metrics."""
    k_range = results['k_range']
    sil = results['silhouette']
    ch = results['calinski_harabasz']
    db = results['davies_bouldin']
    
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), dpi=200)
    
    # 1. Silhouette Score
    ax1 = axes[0, 0]
    ax1.plot(k_range, sil, 'o-', color='#0072b2', linewidth=2, markersize=6)
    best_sil_idx = np.argmax(sil)
    best_sil_k = k_range[best_sil_idx]
    ax1.scatter([best_sil_k], [sil[best_sil_idx]], color='#d55e00', s=100, zorder=5, label=f'Best k={best_sil_k}')
    ax1.set_title("1. Silhouette Score (Higher is Better)", fontsize=11, fontweight='bold')
    ax1.set_xlabel("Number of Clusters (k)", fontsize=9)
    ax1.set_ylabel("Mean Silhouette Width", fontsize=9)
    ax1.set_xticks(k_range)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(loc='upper right', fontsize=9)
    
    # 2. Calinski-Harabasz Index
    ax2 = axes[0, 1]
    ax2.plot(k_range, ch, 's-', color='#009e73', linewidth=2, markersize=6)
    best_ch_idx = np.argmax(ch)
    best_ch_k = k_range[best_ch_idx]
    ax2.scatter([best_ch_k], [ch[best_ch_idx]], color='#d55e00', s=100, zorder=5, label=f'Best k={best_ch_k}')
    ax2.set_title("2. Calinski-Harabasz Index (Higher is Better)", fontsize=11, fontweight='bold')
    ax2.set_xlabel("Number of Clusters (k)", fontsize=9)
    ax2.set_ylabel("CH Score (Variance Ratio)", fontsize=9)
    ax2.set_xticks(k_range)
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(loc='upper right', fontsize=9)
    
    # 3. Davies-Bouldin Index
    ax3 = axes[1, 0]
    ax3.plot(k_range, db, '^--', color='#cc79a7', linewidth=2, markersize=6)
    best_db_idx = np.argmin(db)
    best_db_k = k_range[best_db_idx]
    ax3.scatter([best_db_k], [db[best_db_idx]], color='#d55e00', s=100, zorder=5, label=f'Best k={best_db_k}')
    ax3.set_title("3. Davies-Bouldin Index (Lower is Better)", fontsize=11, fontweight='bold')
    ax3.set_xlabel("Number of Clusters (k)", fontsize=9)
    ax3.set_ylabel("DB Index (Separation)", fontsize=9)
    ax3.set_xticks(k_range)
    ax3.grid(True, linestyle='--', alpha=0.5)
    ax3.legend(loc='upper right', fontsize=9)
    
    # 4. Dendrogram Height / Gap (Elbow Method)
    ax4 = axes[1, 1]
    heights = results['merge_heights'][:len(k_range)]
    ax4.plot(k_range, heights, 'd-', color='#e69f00', linewidth=2, markersize=6)
    ax4.set_title("4. Merge Distance (Elbow / Gap in Tree Height)", fontsize=11, fontweight='bold')
    ax4.set_xlabel("Number of Clusters (k)", fontsize=9)
    ax4.set_ylabel("Distance Threshold (1 - Similarity)", fontsize=9)
    ax4.set_xticks(k_range)
    ax4.grid(True, linestyle='--', alpha=0.5)
    
    plt.suptitle("Optimal Cluster Selection Metrics for Trajectory Ensembles", fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"[✓] Evaluation plot saved to '{output_path}'")


@click.command()
@click.option('-i', '--input', 'input_path', default='frame_overlaps.npz', type=click.Path(exists=True),
              help='Path to input .npz or .json frame overlaps file.')
@click.option('-k', '--max-k', default=10, type=int, show_default=True,
              help='Maximum number of clusters to test.')
@click.option('-m', '--method', 'linkage_method', default='average', show_default=True,
              type=click.Choice(['average', 'complete', 'single', 'ward']),
              help='Hierarchical clustering linkage method.')
@click.option('-o', '--output', default='optimal_clusters_evaluation.png', type=click.Path(),
              help='Output evaluation plot file.')
def main(input_path, max_k, linkage_method, output):
    """Evaluates cluster metrics to determine the optimal number of clusters k."""
    input_p = Path(input_path)
    
    if input_p.suffix == '.npz':
        data = np.load(input_p)
        mat = data['normalized_similarity'] if 'normalized_similarity' in data else data[data.files[0]]
    elif input_p.suffix == '.json':
        with open(input_p, 'r') as f:
            jdata = json.load(f)
        mat = np.array(jdata['normalized_similarity_matrix'])
    else:
        click.echo("[!] Unsupported file format. Use .npz or .json", err=True)
        return
        
    results = evaluate_clusters(mat, max_k=max_k, linkage_method=linkage_method)
    plot_cluster_metrics(results, output)
    
    # Save JSON metrics summary
    json_out = Path(output).with_suffix('.json')
    with open(json_out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"[✓] Saved metrics summary to '{json_out}'")


if __name__ == '__main__':
    main()
