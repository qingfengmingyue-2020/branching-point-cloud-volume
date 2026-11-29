# 实验数据整理稿

本目录保存代码开源准备阶段复制的数据。原始文件未改动，复制件已逐文件核对 SHA-256。文件、来源与校验值见 `data_manifest.csv`。已上传 GitHub；第三方材料的再分发许可未包含在本次整理中。

## 目录与论文实验

| 目录 | 内容 |
|---|---|
| synthetic/nonbranching_closed | 四种非分支闭合点云，含各采样密度 |
| synthetic/nonbranching_open | 对应端部开口点云，含各采样密度 |
| synthetic/branching_closed、branching_open | Y形、十字、树状、主根型闭合及开口点云 |
| synthetic/complex_closed、complex_open | 六种闭合动物模型及两个复杂开口模型 |
| synthetic/scale_sensitivity、noise_sensitivity | 原实验保存的尺度和噪声输入点云 |
| scanned/building_columns | 两个建筑柱子实际计算输入 |
| scanned/outdoor_sculptures | 五个雕塑实际计算输入 |
| references | 参考体积、实验元数据、几何拟合比较值 |
| third_party | Stanford和最终3DLF-Scan实验的已有来源记录与参数，不含第三方点云或网格 |

输入坐标以米计，体积以立方米计。名义体素宽度不等同于严格点间距；具体采样设置见对应元数据。未重新采样、缩放、去噪或修改本次复制的点云。照片、论文插图、庞大中间结果和试验废弃版本未复制。

## 参考值的性质

- 合成实验参考值沿用原始实验记录。开口模型通常以对应完整闭合实体的体积作为目标，不能用开口壳直接当封闭网格求参考体积。
- `references/building_columns` 的尺寸和体积来自同一点云的长方体拟合，并非独立尺量真值。
- `references/outdoor_sculptures` 为同一点云的分块几何拟合比较值，已考虑交叠，并非独立物理量测真值。
- 相对于几何拟合值计算的 ARE 表示与该比较值的差异，不能单独解释为方法的绝对测量误差。

## 代码对应

主体代码和参数见上一级 `code`、`configs`；历史实验脚本在 `experiments`。历史记录中的绝对路径保留用于追溯，运行时需换成本目录中的实际文件路径。归档元数据并非全都可直接作为根目录 `run.py` 的配置输入。

## 第三方数据和发布范围

Stanford原始入口：https://graphics.stanford.edu/data/3Dscanrep/

3DLF-Scan使用来源见论文引用及 `third_party/3dlf_scan` 的原始记录。正式发布前需核对完整下载链接、许可条款和处理步骤。本次没有再分发这两组第三方点云或网格。

合成模型也应在公开前核对源模型的权属与许可；本地归档不代表已经完成许可审核。梁柱数据暂未纳入本次数据整理。完整论文复现仍需补齐第三方数据获取说明并逐表核对。

## English filenames

数据文件和子目录已统一为英文命名；`filename_mapping.csv` 提供原始名称与发布名称对照，`data_manifest.csv` 已更新为当前路径。点云文件内容与校验值保持不变。

论文模型名称对应：Cylinder、Cone、Curved tube、Truncated hyperboloid、Y-shaped、Cross、Tree、Root、Goose、Rooster、Cow、Elephant、Deer、Octopus、Five-branch、Six-side-branch；实测数据为 Column 1–2、Sculpture 1–5。文件名用下划线分隔单词，`terminal_open` 表示端部开口，`voxel_0.003m` 表示名义体素宽度。

原始实验元数据中的中文模型名和历史绝对路径作为追溯记录保留，不作为发布目录的运行路径；请使用名称对照表查找对应文件。该轮调整仅修改文件及目录名称，没有翻译元数据正文，也没有修改历史实验脚本。
