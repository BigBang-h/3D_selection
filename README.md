# 3D_selection：三维重建实验中的 N/O/C 解耦可行性验证

## 项目总结

本项目先通过真实 RGB-D 数据检查三项采集因素能否在实验中分别控制：

- **N**：一个重建输入中使用的图像／相机视角数量。
- **O（Overlap）**：所选视角两两可见表面的平均 IoU，表示视角间的表面重叠程度。
- **C（Coverage）**：所选视角可见表面的并集，相对于固定参考表面集合的覆盖比例。

项目将数据接入、几何核验和组合搜索作为后续重建实验的前置步骤。当前实现计算视角的几何可见性与 N/O/C 组合，不训练或运行三维重建模型，因此结论只涉及变量组合的可行性，不代表重建质量的因果结论。

实验分为两个阶段：早期使用 TUM RGB-D 的两个经典序列进行 CPU 探索；当前阶段使用 SceneFun3D 的激光扫描与逐帧 RGB-D 数据，形成更明确的固定参考表面口径。两套数据的 O/C 定义和分母不同，数值不可直接横向比较。

项目使用 Python 3.12 和 `.venv`。已有实验完全在 CPU 上完成，无需 GPU、CUDA、Open3D 或模型权重。主要依赖版本见 [requirements-lock.txt](requirements-lock.txt)。GitHub 仓库名可以使用 `3D_selection`；仓库名与本机工作目录名彼此独立，因此本地目录仍可保持为 `E0`。

运行测试和 SceneFun3D 主实验：

```bash
cd 3D_selection
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/run_scenefun_e0.py --config configs/scenefun3d_pilot.yaml
```

SceneFun3D 的原始数据已在本地准备。若需重新获取／补齐数据，可运行：

```bash
.venv/bin/python scripts/download_scenefun3d.py --assets crop_mask hires_poses hires_wide_intrinsics laser_scan_5mm
.venv/bin/python scripts/fetch_scenefun_frames.py --frames-only
```

早期 TUM 实验可按以下命令复现：

```bash
.venv/bin/python scripts/download_tum.py
.venv/bin/python scripts/run_e0.py --config configs/tum_pilot.yaml
.venv/bin/python scripts/run_e0.py --config configs/tum_expanded64.yaml
.venv/bin/python scripts/build_report.py
```

## 文件结构及介绍

```text
E0/
├── configs/                  # TUM 与 SceneFun3D 实验参数
├── data/
│   ├── tum/                   # TUM RGB-D 两个序列
│   ├── scenefun3d/            # 选定的三个 SceneFun3D 场景及原始资产
│   └── scannetpp/             # 早期方案留下的目录；当前实验不依赖它
├── downloads/tum/             # TUM 原始下载包
├── outputs/                   # 运行后生成；已加入 .gitignore，不提交
│   ├── tum_pilot/             # TUM 32 候选池结果
│   ├── tum_expanded64/        # TUM 64 候选池结果
│   ├── scenefun3d_pilot/      # 当前 SceneFun3D 实验数据、统计、图表和报告
│   ├── E0_report.md           # TUM 阶段报告
│   └── scenefun3d_download_status.md # SceneFun3D 下载及验收汇总
├── scripts/                   # 数据下载、实验运行、分析、绘图和报告脚本
├── src/                       # 数据适配、几何计算、组合搜索和绘图实现
├── tests/                     # 几何、搜索、数据读取和分析测试
├── requirements-lock.txt      # 依赖版本锁定
└── README.md
```

主要文件说明：

- `configs/scenefun3d_pilot.yaml`：当前实验使用的场景／视频、参考帧数、候选视角数、体素尺度和匹配容差。
- `configs/tum_pilot.yaml`、`configs/tum_expanded64.yaml`：TUM 阶段的 32／64 候选视角配置。
- `scripts/run_scenefun_e0.py`、`scripts/run_e0.py`：分别运行 SceneFun3D、TUM 的几何分析与组合搜索。
- `scripts/download_scenefun3d.py`、`scripts/download_scenefun3d_raw.py`、`scripts/fetch_scenefun_frames.py`：获取 SceneFun3D 资产、续传原始压缩包和抽取实验帧。
- `scripts/download_tum.py`：下载并校验 TUM 序列。
- `scripts/build_report.py`：汇总 TUM 实验报告；SceneFun3D 报告由其运行脚本生成。
- `src/geometry.py`、`src/search.py`、`src/dataset.py`：通用几何、N/O/C 组合分析和 TUM 数据处理。
- `src/scenefun_dataset.py`、`src/scenefun_analysis.py`、`src/scenefun_plots.py`：SceneFun3D 帧／点云适配、表面可见性分析与图表。
- `outputs/scenefun3d_pilot/E0_SceneFun3D_report.md`：当前阶段的详细方法、结果、图表和限制。
- `outputs/scenefun3d_pilot/run_summary.json` 及各案例的 `summary.json`：机器可读实验结果。
- `data/scenefun3d/<visit>/download_manifest.json`：场景级资产路径、大小、SHA-256 和验收状态。

SceneFun3D 本地选取了三个场景视频：`420673/42445198`、`420683/42445132`、`420693/42445168`。每段视频目录包含完整 RGB、深度、相机内参压缩包、相机位姿轨迹与坐标变换；场景目录包含激光扫描点云、裁剪掩码及标注、描述和动作 JSON。三个视频共有 2870 个时间戳对应的 RGB／深度／内参帧。当前完整 E0 结果使用 `420673/42445198` 的 128 张参考深度帧和最多 64 个候选视角；抽取帧位于该视频目录下的 `selected/`。本地数据约 2.54 GB；下载验收记录和详细实验图表保存在 `outputs/` 下，属于本地产物，不随代码仓库提交。

## 当前结论

当前主要结果来自 SceneFun3D 场景 `420673`、视频 `42445198`，属于单场景的探索性验证。用裁剪后的 Faro 激光扫描点云构造固定参考表面，并根据逐帧深度、内参和相机位姿估计每个视角可见的参考表面元素。主案例使用 2 cm 体素、64 个候选视角和固定参考表面分母；候选池可见并集覆盖该分母的 96.76%。

- **改变 N、近似固定 O 和 C（E1）**：在 N=4、8、16 时找到共同可行区域。目标为 O=0.030、C=0.375，三组示例的实际值分别为 `(0.02976, 0.37518)`、`(0.03014, 0.37488)`、`(0.02949, 0.37535)`。在所设匹配容差下，该区域分别有 1008、9113、924 个候选组合。
- **固定 C、改变 O（E2）**：N=8 时固定 C 约为 0.1409，搜索到低、中、高三个 O 水平，状态为 `three_level_separated`。
- **固定 O、改变 C（E3）**：N=8 时固定 O 约为 0.0603，搜索到三个 C 水平，跨度约 0.2834，状态为 `three_level_separated`。
- **候选池规模会影响结果**：在 32 候选池下，E2 只有 `weak_contrast`；64 候选池下才得到三水平分离。体素尺度与可见性容差的敏感性案例大多保留 E2/E3 分离，但这不能证明指标与参数无关。

因此，当前结果支持继续开展小规模重建试验，并为选取 N/O/C 组合提供依据；它还没有证明严格的单变量控制，也没有证明某种输入条件会提升重建质量。主要限制是：

1. 目前 SceneFun3D 的完整实验只分析一个场景，不能据此推断跨场景泛化。
2. 深度渲染和参考点云都来自 Faro 扫描，几何对齐检查不是独立 GT 精度评估。
3. O/C 匹配后，基线、相对旋转、共视结构和组合间图像重复仍可能不同；匹配是在有限候选池和有限搜索预算内找到的。
4. TUM 阶段的 O/C 使用 RGB-D 观测体素定义，与 SceneFun3D 的固定 Faro 参考表面定义不同，不能比较绝对数值。TUM 的 64 帧、2 cm 案例曾在两个序列找到 N=4/8/16 的共同区域，但 N=2 匹配不足，且 1 cm 敏感性结果显示场景差异。
5. 本项目尚未训练或运行三维重建模型。重建方法、质量指标及相应算力需求需要在后续阶段单独确定。

详细结果与可视化报告保存在本地运行产物 `outputs/scenefun3d_pilot/E0_SceneFun3D_report.md`；早期 TUM 阶段报告为 `outputs/E0_report.md`。`outputs/` 已被 `.gitignore` 排除，GitHub 仓库只包含处理代码、配置、测试、依赖清单和本 README。
