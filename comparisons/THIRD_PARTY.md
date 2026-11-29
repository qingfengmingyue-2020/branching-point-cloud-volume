# Third-party implementations

This directory contains our experiment adapters and snapshots, not complete redistributed upstream packages.

| Baseline | Dependency / source | Historical version |
|---|---|---|
| PCA + 2D convex hull, 3D convex hull | SciPy spatial.ConvexHull (Qhull) | preparation snapshot numpy 2.5.4, scipy 1.18.1; per-run environments remain in original experiments |
| Voxel filling | scipy.ndimage.binary_fill_holes | 0.02 m; filled count minus half the surface count |
| Poisson | PCL + VTK | PCL 1.12.1; radius 0.02 m; eight normal threads; PCL constructor defaults |
| LCCP | PCL | PCL 1.12.1; our C++ driver invokes the upstream LCCP implementation |
| LBC | https://github.com/meyerls/pc-skeletor | bf93f924dd2155b62a8c23506fe3a7b75116fa43; MIT according to retained source manifest |
| ROSA | https://github.com/taiya/rosa | 48d8283c2e217f741eee3b9894e2512d90d4a817 |
| ROSA KDTree | https://github.com/taiya/kdtree | historical run used master; exact commit was not preserved |

Install upstream dependencies separately and retain their licenses. Our MIT license does not relicense any upstream algorithm or dependency. ROSA requires MATLAB and compiled MEX modules. The vector.h compatibility helper is ours; place it under rosa_utils before building. This helper does not change the skeleton algorithm. See configs/original_records for provenance and parameter variants. Cloudtools/L1-medial build attempts are historical diagnostics, not a successfully evaluated baseline, and are not packaged as an additional method.
