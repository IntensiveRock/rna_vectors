# RNA Fourier Vectors
This package creates a vector representation of RNA molecules residue by residue using their dihedral angles.

# Quick start

This procedure has a few steps:

1. Grab dihedral angles from frames.
2. Build frame-by-frame vectors for each residue in each frame.
3. Compute overlaps between vectors.
4. Build a similarity matrix with or without clustering.

The steps below will walk you through this process.

## 1. Computing the dihedral angles

```bash

uv run compute-dihedrals -t <topology-file> -i <trajectory-file> -o <output-file> --out-format <json|sexp|npz>

uv run compute-dihedrals --help # for help with this command

```

## 2. Build RNA vectors

```bash

uv run rna-vectors -i <dihedral-file> -o <.npz-output-file>

uv run rna-vectors --help # for help with this command

```

## 3. Compute vector overlaps

Build the similarity matrix between frames.

```bash

uv run compute-overlaps -i <rna-vector-file> -o <.npz-output-file>

uv run compute-overlaps --help # for help with this command

```

## 4. Plot the similarity matrix

```bash

uv run plot-similarity -i <overlaps-file> -o <image-file>

uv run plot-similarity --help # for help with this command

```

## 5. Find optimal number of clusters

This script uses 4 metrics to understand how appropriate the chosen number of clusters is. It scans from 2 to k. The results of this calculation is a photo with score for each of the metrics for each k and a .json file with numerical results. Look for Silhouette score and CH index peaks where Davies-Bouldin reaches a minimum.

```bash

uv run find-opt-clusters -i <overlaps-file> -k 10 -o optimal_clusters_evaluation.png

```

## 6. Cluster frames

The .json file you receive from this calculation contains lists of the clusters and their members.

```bash

uv run cluster-frames -i <overlaps-file> -k <optimal-k> -o cluster_assignments.json

```

## 7. Extract frames near the middle of each cluster

```bash

uv run extract-near-medoid -s <overlap-file> -c <cluster-assignment-file> -n <number-from-each-cluster> -t <topolgy-file> -traj <trajectory-file>

```
