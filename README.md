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
