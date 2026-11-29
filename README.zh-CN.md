# Branching point cloud volume measurement

本目录为代码开源整理稿。已整理代码、参数及部分论文实验数据，数据范围与参考值说明见 `data/README.md`。已上传 GitHub，独立仓库为 https://github.com/qingfengmingyue-2020/branching-point-cloud-volume。

## 主体代码

- `code/paper_algorithm.py`：主体实验冻结算法，逐字节保留，来源与 SHA-256 见 `provenance/source_manifest.csv`。
- `run.py`：新增通用运行入口。直接调用原算法的读取、分解和部件体积函数，使用用户指定的新输出目录。
- `configs/paper_default.json`：常用米制参数；各实验具体设置仍以实验归档为准。
- 未纳入梁柱案例专用分解版本。

## 安装和运行

```bash
python -m pip install -r requirements.txt
python run.py --input data/example.pcd --output outputs/example --config configs/paper_default.json
python run.py --input data/example.pcd --output outputs/example_without_decomposition --no-decomposition
```

上面的点云路径为占位示例，需替换为实际文件。输入坐标单位为米。输出目录必须尚不存在，程序不会清空旧结果。输出包括总体积、部件体积、逐层截面积、分解标签和诊断信息；此入口不输出全套论文插图。

不要直接运行 `code/paper_algorithm.py` 的历史入口：该入口包含原机器固定路径及清空共享 Volume 输出目录的逻辑。请使用根目录 `run.py`。

`requirements-local-snapshot.txt` 仅记录整理时本机四个核心库的版本，不代表全部历史实验都在该环境运行；完整跨平台环境仍需验证。原始实验对比脚本可能还需要 PCL、编译器、骨架工具等额外依赖。

## 实验归档

`experiments/snapshots/` 保留论文相关实验的原始脚本及已有参数文件，覆盖非分支、规则分支、复杂分支、Stanford、最终 3DLF-Scan、尺度和噪声实验。包含阶段性补测，用于追溯；不能将所有子目录理解为最终论文结果。没有复制论文生成脚本、第三方完整源码、二进制工具或无关实测案例。

`experiments/scanned_original_scripts/` 保留柱子、雕塑的历史计算脚本。`tools/data_preparation/` 保留数据生成和采样脚本。上述历史文件含绝对路径、创建或覆盖输出的操作，尚未改为通用接口，运行前必须核对路径及依赖；不建议直接批量执行。

## 发布前还需完成

1. 根据最终稿逐表核对实验与归档路径，确认全部依赖和复现命令。
2. 整理自采及合成数据；第三方数据提供来源、处理步骤并核对再分发许可。
3. 在干净环境验证代表性输入和论文结果。当前尚未重跑整套论文实验。
4. 已按作者选择加入 MIT 代码许可和 CC BY 4.0 数据许可；第三方材料仍遵循原许可。
5. 使用冻结发布版本对应投稿稿件。

几何拟合比较体积应与独立物理量测参考体积区分。代码公开不改变参考值的性质。

## 对比方法补充

对比代码已集中整理在 `comparisons/`，使用方式见 `comparisons/README.md`。包含体积对比方法及ROSA、LBC、LCCP分解对比的运行适配、原始脚本、配置和第三方来源。代码已纳入独立 GitHub 仓库。
