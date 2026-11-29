# Compatibility changes

## ROSA

- Added `rosa_utils/vector.h` as a build-compatibility header:
  `template <typename T> using vector = std::vector<T>;`
  The original repository expects this helper but does not ship it in the GitHub ZIP.
- No change to `rosa_main.m`, DROSA/DCROSA, line extraction, recentering, or CurveGraph writing.
- Input adaptation: PCD -> downsampled NOFF with normals; all original points mapped back by nearest skeleton branch.
- Downstream adaptation (ours, not the authors'): CurveGraph branch decomposition and original-point nearest-branch label assignment.
- Method name used: **ROSA-based skeleton-guided segmentation baseline**.

## L1-medial (cloudtools)

- Source kept unchanged.
- Original CMake fails at `find_package(catkin)`; Qt4, ANN, VCGLib headers/libs are absent.
- Old MSVC project was retargeted with `/p:PlatformToolset=v142`; it then failed because QTDIR/moc/uic are absent.
- No algorithm patch was applied; no substitute skeleton was used.
- The build is blocked in this environment, not silently replaced.

## Volume program

- `program_v5_closure.py` unchanged; SHA256 verified.
