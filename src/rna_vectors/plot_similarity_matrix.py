#!/usr/bin/env python3
"""
plot_similarity_matrix_pure.py
------------------------------
Pure Matplotlib & SciPy script (no Seaborn or house dependencies) to plot
trajectory frame-frame similarity matrices with optional hierarchical clustering.
"""

import json
from pathlib import Path
import click
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list
from scipy.spatial.distance import squareform


def plot_clustered_similarity(
    similarity_matrix: np.ndarray,
    output_path: str,
    title: str = "RNA Trajectory Frame Similarity Matrix",
    cmap_name: str = "viridis",
    cluster: bool = True,
    linkage_method: str = "average"
):
    """
    Plots a similarity matrix with optional hierarchical clustering dendrograms
    using pure Matplotlib and SciPy.
    """
    n_frames = similarity_matrix.shape[0]
    
    # Ensure symmetric values and bounded [0, 1] for normalized similarity
    sim_clean = np.clip(similarity_matrix, 0.0, 1.0)
    
    if cluster and n_frames > 1:
        # Distance matrix: D = 1 - Similarity
        dist_matrix = 1.0 - sim_clean
        # Ensure zero diagonal and exact symmetry
        np.fill_diagonal(dist_matrix, 0.0)
        dist_matrix = (dist_matrix + dist_matrix.T) / 2.0
        
        # Condensed distance matrix for scipy linkage
        condensed_dist = squareform(dist_matrix, checks=False)
        Z = linkage(condensed_dist, method=linkage_method)
        
        # Determine leaf order
        reorder_idx = leaves_list(Z)
        matrix_to_plot = sim_clean[np.ix_(reorder_idx, reorder_idx)]
    else:
        Z = None
        reorder_idx = np.arange(n_frames)
        matrix_to_plot = sim_clean

    # Create layout with GridSpec
    fig = plt.figure(figsize=(9.5, 8), dpi=200)
    
    if cluster and Z is not None:
        # Layout: Top dendrogram, Left dendrogram, Main heatmap, Colorbar
        gs = fig.add_gridspec(
            2, 3,
            width_ratios=[0.12, 0.8, 0.04],
            height_ratios=[0.12, 0.8],
            wspace=0.04,
            hspace=0.04
        )
        
        ax_dendro_top = fig.add_subplot(gs[0, 1])
        ax_dendro_left = fig.add_subplot(gs[1, 0])
        ax_heatmap = fig.add_subplot(gs[1, 1])
        ax_cbar = fig.add_subplot(gs[1, 2])
        
        # Plot top dendrogram
        dendrogram(
            Z,
            ax=ax_dendro_top,
            orientation='top',
            color_threshold=0,
            above_threshold_color='#2b5c8f',
            no_labels=True
        )
        ax_dendro_top.axis('off')
        
        # Plot left dendrogram
        dendrogram(
            Z,
            ax=ax_dendro_left,
            orientation='left',
            color_threshold=0,
            above_threshold_color='#2b5c8f',
            no_labels=True
        )
        # Keep left axis visible only for ylabel
        ax_dendro_left.set_xticks([])
        ax_dendro_left.set_yticks([])
        for spine in ax_dendro_left.spines.values():
            spine.set_visible(False)
        ax_dendro_left.set_ylabel("Frame Index (Clustered)", fontsize=10, labelpad=10)
        ax_dendro_left.invert_yaxis()
        
    else:
        gs = fig.add_gridspec(1, 2, width_ratios=[0.9, 0.04], wspace=0.04)
        ax_heatmap = fig.add_subplot(gs[0, 0])
        ax_cbar = fig.add_subplot(gs[0, 1])
        ax_dendro_top = None
        ax_heatmap.set_ylabel("Frame Index", fontsize=10, labelpad=8)

    # Plot Heatmap
    im = ax_heatmap.imshow(
        matrix_to_plot,
        cmap=cmap_name,
        aspect='equal',
        origin='upper',
        vmin=0.0,
        vmax=1.0
    )

    # Configure axes ticks & labels
    if n_frames <= 30:
        ticks = np.arange(n_frames)
        labels = [str(idx) for idx in reorder_idx]
        ax_heatmap.set_xticks(ticks)
        ax_heatmap.set_xticklabels(labels, fontsize=8, rotation=45, ha='right')
        ax_heatmap.set_yticks(ticks)
        ax_heatmap.set_yticklabels(labels, fontsize=8)
    else:
        step = max(1, n_frames // 10)
        ticks = np.arange(0, n_frames, step)
        labels = [str(reorder_idx[i]) for i in ticks]
        ax_heatmap.set_xticks(ticks)
        ax_heatmap.set_xticklabels(labels, fontsize=8, rotation=45, ha='right')
        ax_heatmap.set_yticks(ticks)
        ax_heatmap.set_yticklabels(labels, fontsize=8)

    ax_heatmap.set_xlabel("Frame Index" + (" (Clustered)" if cluster else ""), fontsize=10, labelpad=8)

    # Add colorbar
    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.set_label("Normalized PGO Similarity", fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    # Title
    if ax_dendro_top is not None:
        ax_dendro_top.set_title(title, fontsize=12, fontweight='bold', pad=12)
    else:
        ax_heatmap.set_title(title, fontsize=12, fontweight='bold', pad=12)

    plt.savefig(output_path, bbox_inches='tight', dpi=200)
    plt.close(fig)
    print(f"[✓] Saved similarity plot to '{output_path}'")


@click.command()
@click.option('-i', '--input', 'input_path', required=True, type=click.Path(exists=True),
              help='Path to input .npz or .json frame overlaps file.')
@click.option('-o', '--output', 'output_path', default='similarity_heatmap_clustered.png', type=click.Path(),
              help='Output image path (.png, .pdf).')
@click.option('--cluster/--no-cluster', default=True, show_default=True,
              help='Enable hierarchical clustering dendrograms.')
@click.option('--metric', type=click.Choice(['normalized', 'raw', 'mean']), default='normalized',
              show_default=True, help='Metric to plot from .npz file.')
@click.option('--method', 'linkage_method', default='average', show_default=True,
              type=click.Choice(['average', 'complete', 'single', 'ward']),
              help='Hierarchical clustering linkage method.')
@click.option('--title', default='RNA Trajectory Frame Similarity Matrix',
              help='Title for the plot.')
def main(input_path, output_path, cluster, metric, linkage_method, title):
    """Plots frame similarity matrix with hierarchical clustering using pure Matplotlib & SciPy."""
    input_p = Path(input_path)
    
    if input_p.suffix == '.npz':
        data = np.load(input_p)
        if metric == 'normalized' and 'normalized_similarity' in data:
            mat = data['normalized_similarity']
        elif metric == 'mean' and 'mean_residue_overlap' in data:
            mat = data['mean_residue_overlap']
            mat = mat / np.max(mat)
        elif 'frame_similarity' in data:
            mat = data['frame_similarity']
            mat = mat / np.max(mat)
        else:
            arr_name = data.files[0]
            mat = data[arr_name]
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

    plot_clustered_similarity(
        similarity_matrix=mat,
        output_path=output_path,
        title=title,
        cluster=cluster,
        linkage_method=linkage_method
    )

if __name__ == '__main__':
    main()
