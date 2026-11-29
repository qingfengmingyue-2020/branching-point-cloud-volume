# Compatibility changes — LBC

## Source

- `pc-skeletor` commit `bf93f924dd2155b62a8c23506fe3a7b75116fa43`, MIT.
- No source file of `pc_skeletor` was modified.
- Installed editable from the pinned source into task-local `D:\lbc_env\venv`.
- `pc-skeletor` 1.0.1 from setup.py.

## Environment compatibility

- Python 3.10.11 installed task-locally (`D:\lbc_env\python310`); no global PATH change.
- Open3D pinned to 0.16.0 (requirements).
- `robust-laplacian` 0.2.4 initially imported but crashed with NumPy 2.2.6; NumPy was downgraded to 1.23.5 and SciPy to 1.10.1. This is an environment compatibility change, not an algorithm change.
- `networkx` 2.6.3 pinned; `mistree` 2.0.0 installed from PyPI because the repository's requirement points to a Git URL.
- No Linux/WSL/container/VM used.

## Input/output adaptation

- External voxel downsample 0.05 m before LBC; original points retained for labels and volume.
- LBC default contraction parameters and `down_sample=-1`; no statistical tuning against reference volume.
- CurveGraph/topology is from `extract_topology` (Mistree MST + degree-2 graph simplification).
- Downstream branch path and nearest-branch point assignment are ours, not the authors' full segmentation; method name is **LBC-based skeleton-guided segmentation baseline**.
- PLY/PCD outputs written through ASCII temporary paths and copied to Chinese paths; contents unchanged.

## No algorithm substitution

No Laplacian smoothing, PCA centerline, clustering, or MST was substituted for the LBC core. The frozen volume program was not modified.
