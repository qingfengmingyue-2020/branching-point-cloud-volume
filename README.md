# Geometric decomposition for point cloud volume measurement

Code and experimental point clouds associated with **Volume Measurement of Branching Point Clouds with Terminal Openings via Automatic Geometric Decomposition**.

## Contents

- `code/paper_algorithm.py`: preserved algorithm snapshot used for the main experiments.
- `run.py`: portable command-line entry point, with optional decomposition.
- `comparisons/`: comparison methods, original parameter records, C++ sources, and ROSA/LBC/LCCP adapters. See [comparison instructions](comparisons/README.md).
- `configs/`: common parameters. Historical experiment settings are retained in `experiments/`.
- `data/`: synthetic and author-scanned point clouds, reference metadata, and filename mapping.
- `experiments/`: archived experimental scripts. These retain machine-specific paths and are not a portable one-command benchmark.
- `provenance/`: original source paths and SHA-256 checksums.

The beam-column-specific decomposition variant is not included.

## Download

All `.pcd` files are stored using Git LFS. Install Git LFS before cloning, or run `git lfs pull` after cloning. A ZIP downloaded from the website may contain LFS pointers rather than point cloud contents. The dataset has approximately 1.85 GB of uncompressed files.

```bash
git lfs install
git clone https://github.com/qingfengmingyue-2020/branching-point-cloud-volume.git
cd branching-point-cloud-volume
python -m pip install -r requirements.txt
```

## Run an included example

```bash
python run.py --input data/synthetic/nonbranching_closed/Cylinder_closed_voxel_0.009m.pcd --output outputs/cylinder --no-decomposition
```

Omit `--no-decomposition` to enable decomposition. Use `--config path/to/config.json` to select parameters. Coordinates are in meters and volumes are in cubic meters. The output directory must not already exist. Outputs include partition labels, sectional areas, component volumes, diagnostics, and a total volume summary.

Use `run.py` instead of executing the historical `code/paper_algorithm.py` entry point: the latter retains fixed local paths and output-cleanup behavior. The wrapper invokes the original computation functions without invoking that historical entry point.

## Data and reference values

Data filenames use the English model names in the manuscript. `data/data_manifest.csv` records file paths, provenance and checksums; `data/filename_mapping.csv` maps historical names to release filenames. Source metadata retains historical names and paths for traceability.

Synthetic open inputs use the target volumes of the corresponding complete closed objects, as recorded in the original experiments. Column and sculpture comparison volumes were fitted from the same point clouds and are **not independent physical measurements**. AREs relative to those fitted values quantify disagreement with the fitted model and do not independently establish absolute measurement accuracy.

Third-party Stanford and 3DLF-Scan point clouds and meshes are not redistributed. Available source records and preprocessing scripts are retained; their download and licensing instructions still require completion. Synthetic source-model redistribution rights also require confirmation before downstream redistribution.

## Validation and limitations

The files were copied with SHA-256 verification. Python syntax and both runner modes were checked using a temporary synthetic cylinder. The complete historical paper experiments have not been rerun as part of repository preparation. `requirements-local-snapshot.txt` records the preparation environment, not a verified historical environment for every experiment. Historical comparison scripts can require additional PCL, compiler and skeleton-processing dependencies.

Author-owned code is licensed under MIT; author-owned data are licensed under CC BY 4.0. See LICENSE, data/LICENSE and LICENSE_SCOPE.md. Third-party material and dependencies retain their applicable terms.

See [Chinese preparation notes](README.zh-CN.md) and [data notes](data/README.md) for the local organization details.

## Comparison methods

Volume baselines include PCA with 2D convex hulls, voxel filling, Poisson/PCL, and the 3D convex hull. Decomposition comparisons include ROSA-guided, LBC-guided, and LCCP approaches. Third-party implementations must be installed separately under their own licenses. Original experiment snapshots and settings are provided alongside portable adapters.

```bash
python comparisons/run_volume_baselines.py --input data/synthetic/nonbranching_closed/Cylinder_closed_voxel_0.009m.pcd --output outputs/cylinder_baselines --methods pca2d voxel convex3d no_decomposition
```

See `comparisons/verification.json` for the scope of local checks. C++ adapter runs were checked with existing historical executables, and ROSA mapping used an existing skeleton; this does not constitute a clean rebuild or a full rerun of all paper experiments.
