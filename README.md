# `rsc-toolkit`

Tools for scRNA-seq analysis using `rapids-singlecell`. Includes 'recipes' for QC, highly variable gene selection, gene scoring, as well as helper functions for file IO, plotting, etc.

## Installation

The `rsc-toolkit` requires `rapids-singlecell` but does not include it as a dependency. Users should first install it along with the CUDA-X Data Science stack. Other dependencies (like `scanpy`) will be installed at the same time. Refer to [rapids-singlecell documentation](https://rapids-singlecell.scverse.org/en/latest/) for detailed installation instructions.

Example: For the CUDA 13 version, use:
```
[uv] pip install rapids-singlecell-cu13[rapids]
```
Then install `rsc-toolkit`:
```
[uv] pip install "rsc-toolkit @ git+https://github.com/johnmedgar/rsc-toolkit@v0.1.3"
```
(replace `v0.1.3` with the latest version tag)

