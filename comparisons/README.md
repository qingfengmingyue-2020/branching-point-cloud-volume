# Comparison methods / 对比方法

本目录集中整理体积对比与分解策略对比。`frozen/`、C++ 源码及 `configs/original_records/` 是原实验快照；根目录 Python 入口和 CMake 文件为本次整理新增的路径适配。算法核心未重写。未加入梁柱专用分解版本，本目录已纳入独立 GitHub 仓库。

## 1. 体积方法

- PCA + 2D convex hull (`pca2d`)
- Voxel filling (`voxel`)
- 3D convex hull (`convex3d`)
- Poisson/PCL (`poisson`)
- 本文方法不分解对照 (`no_decomposition`)

在项目根目录运行：

```bash
python comparisons/run_volume_baselines.py --input data/synthetic/nonbranching_closed/Cylinder_closed_voxel_0.009m.pcd --output outputs/cylinder_baselines --methods pca2d voxel convex3d no_decomposition
```

`--reference-volume` 可选，提供后输出 ARE；未提供则留空，不能用估计体积冒充参考值。`--closed-bounds paired_bounds.json` 指定 `[[xmin,ymin,zmin],[xmax,ymax,zmax]]`；端部开口与对应闭合体比较时，体素方法必须使用原实验的闭合体包围盒。未指定时使用输入包围盒，run_settings.json 会标明，不能声称自动复现了配对闭合坐标条件。

### 编译 PCL 工具

```bash
cmake -S comparisons/cpp -B comparisons/build -DPCL_DIR="path/to/PCLConfig-directory"
cmake --build comparisons/build --config Release
python comparisons/run_volume_baselines.py --input input.pcd --output outputs/poisson --methods poisson --poisson-exe comparisons/build/Release/poisson_batch.exe --pcl-bin "path/to/PCL/bin" "path/to/VTK/bin"
```

Linux 的可执行文件通常直接在 build 下且没有 .exe。需自己安装 PCL/VTK 和编译器；本次没有安装依赖或重新编译整套 C++。主论文 Poisson 为固定半径法线，若发现无效法线会失败并保留诊断；雕塑实验另有 `poisson_normal_fallback.cpp`，仅对无效法线补用 K=20，不能混称所有实验同一实现。非闭合/非流形网格的体积仍需检查，警告保留。

## 2. 分解策略

所有标签都映射回原始点云，再调用同一个 `paper_algorithm.calculate_part` 计算部件体积。

### LCCP

```bash
python comparisons/run_segmentation_baselines.py --method lccp --input input.pcd --output outputs/lccp --segment-exe comparisons/build/Release/segment_tool.exe --pcl-bin "path/to/PCL/bin" "path/to/VTK/bin"
```

默认体素 0.02 m、种子 0.10 m、最小段大小100、凹性阈值10°、K=1，颜色权重0。normal_radius 参数仅用于 C++ 的 region-growing 分支；LCCP 用超体素内部法线，此处不应误写为独立半径法线估计。

### LBC-guided

建议在 Python 3.10 独立环境安装 `comparisons/requirements-lbc.txt`，再运行：

```bash
python comparisons/run_segmentation_baselines.py --method lbc --input input.pcd --output outputs/lbc
```

使用原实验的0.05 m下采样和固定提交版本的 LBC 默认收缩设置。主库网络拓扑输出后，沿度为2节点的路径分支，在0.01 m采样线上分配原始点，少于6点的分支合并至最近其他分支。版本不匹配可能导致上游依赖问题；本次不改装系统环境。

### ROSA-guided

1. 从 THIRD_PARTY.md 指定提交取得 ROSA 和 KDTree；将本目录 `rosa/vector.h` 放入上游 `rosa_utils`。
2. 在 MATLAB 中加入本目录 `rosa` 路径，然后运行 `build_mex(rosa_dir,kdtree_dir)`；需已配置支持的 MEX 编译器。
3. 准备输入：

```bash
python comparisons/rosa/prepare_input.py --input input.pcd --output outputs/rosa_input --profile shared
```

4. MATLAB：`run_rosa_case(fullfile(output_dir,'case'),rosa_dir,kdtree_dir)`。casefile 为不带扩展名的绝对路径。
5. 映射和计体积：

```bash
python comparisons/run_segmentation_baselines.py --method rosa --input input.pcd --output outputs/rosa_volume --skeleton-cg outputs/rosa_input/case.skeleton.cg
```

shared配置使用0.05 m、最多3500点、法线半径0.10 m；初始动物实验配置为 `animal_initial`（0.06 m、1500点、0.12 m）。不同论文表格对应的配置见 original_records；不可只看目录最新时间选择。ROSA原实验随机初始化未固定种子，因此不保证位级重复。失败会保留错误，不替换为其他骨架。ROSA计时不含MATLAB骨架阶段，不能直接当整流程耗时。

## 输出、验证与许可

输出路径必须不存在，不清空旧结果。frozen文件仅供追溯，含原机器路径，不建议直接运行。两类通用入口输出 summary.json，缺失依赖会明确失败。

文件来源和逐字节 SHA-256 见 source_manifest.csv。graph_mapping.py 和 ROSA prepare_input.py 中的核心函数从旧脚本提取，避免导入旧脚本时创建 D盘目录；路径驱动为新增适配。MATLAB算法阶段沿用原 run_rosa14.m，仅替换函数名和路径参数。

本次已在实际点云上检查四种体积对比入口及不分解对照、LCCP、LBC、ROSA预处理和历史骨架到原始点云的映射。Poisson和LCCP使用本机已有历史可执行文件，LBC使用已有Python 3.10环境；尚未重新编译C++、运行MATLAB骨架或重跑整套论文表格。详细检查记录见 verification.json。依赖来源和版本见 THIRD_PARTY.md。自有适配代码遵循项目 MIT；第三方软件仍遵循原许可。
