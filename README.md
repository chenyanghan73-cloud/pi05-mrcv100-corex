# PI0.5 on MRC-V100 / CoreX

**PI0.5 VLA 在国产 Iluvatar MRC-V100 / CoreX GPU 上的部署、算子适配与推理性能验证。**

本项目在 MRC-V100 上完成了两条 PI0.5 推理路径的部署与对比：

- **ApxInf / Rust 路径**：为 ApxInf 新增 CoreX 后端（clang++ `-x ivcore` 编译、
  cuBLAS FFI 修正、42 个 excluded-symbol stub），打通 42/42 必需算子，用真实
  checkpoint 完整运行 PI0.5，并通过 PyO3 暴露 Python API；
- **PyTorch / LeRobot 路径**：官方 `PI05Policy` 推理链在 CoreX PyTorch 上的
  公平 2-view 基准（修正了原 3-view 条件不匹配问题）。

## 当前状态

✅ PI0.5 完整模型运行成功
✅ 42/42 required operators
✅ ApxInf/Rust 完整推理链
✅ PyO3 Python API
✅ 无 CPU fallback
✅ 2-view 公平 PyTorch 对照

Official ApxInf/Rust L0:
955.26 ms

PyTorch/LeRobot L0:
1224.52 ms

（CoreX 可行性验证、BF16 推理、CUDA Graph replay、三轮一致性
955.16–955.36 ms 等细节见 `docs/PI05_MRCV100_CoreX_Technical_Report.md`。）

## 核心性能结果

### 1. 正式结果：ApxInf / Rust native / unoptimized（固定参考轮，OFFICIAL）

```text
ApxInf / Rust native/unoptimized

L0_model       955.26 ms
L1_rust        954.24 ms
L2_python_api  954.78 ms
```

**正式原生 PI0.5 推理基线：≈955 ms / action chunk**

- 三轮正式复测一致性：955.26 / 955.36 / 955.16 ms（std ≈ 1 ms，graph replay）
- 三层边界几乎零开销（L0→L2 差 < 2 ms）：模型核心、Rust wrapper、Python API
  延迟相同，说明瓶颈完全在模型核心本身，而非胶水层。

### 2. PyTorch 公平 2-view 对照（OFFICIAL）

```text
Runtime                 L0 p50
ApxInf / Rust           955.26 ms
PyTorch / LeRobot      1224.52 ms

Difference:
269.26 ms

ApxInf latency reduction:
21.99%
```

（runtime-level 延迟对比，非算法优劣比较；PyTorch 各层 std 60–98 ms，
层间差异在噪声范围内，差距集中在模型核心 L0。）

### 3. 测试条件（两条路径统一）

```text
GPU: MRC-V100
CoreX: 4.4.0
Precision: BF16
Batch: 1
Views: 2
Image: 224x224
H: 50
Action dim: 32
Denoise steps: 10
Warmup: 10
Samples: 30
Model load excluded: YES
CPU fallback: NO
```

固定输入 + 固定噪声（seed 42），每次调用前后 `cuda synchronize` 计时。

### 4. 正式 vs 实验结果（必读）

```text
955.26 ms
= OFFICIAL native/unoptimized result

147.12 ms
= Stage 8 experimental tuned result
= NOT OFFICIAL
```

⚠️ **147.12 ms 不是当前正式性能**。它是 Stage 8 夜间实验中对
MQA attention 等热点做激进调优后的 tuned 结果（≈6.49×），属于
实验记录（EXPERIMENT ONLY），未进入正式基准口径，见
`results/stage8_experimental/` 与技术报告 §13/§14。

完整数据见 `results/`，分析见 `docs/PI05_MRCV100_CoreX_Technical_Report.md`。

## 项目结构

```text
pi05_mrcv100_corex/
├── README.md                          本文件
├── LICENSE                            Apache-2.0
├── THIRD_PARTY_NOTICES.md             第三方组件与许可状态
├── docs/
│   ├── PI05_MRCV100_CoreX_Technical_Report.md   主技术报告
│   ├── corex_native_unoptimized_benchmark.md    ApxInf 正式基准详情
│   ├── corex_stage8_overnight_optimization_report.md   Stage 8 实验报告
│   ├── pi05_pytorch_2view_vs_apxinf.md          PyTorch 2-view 对比详情
│   ├── WORKLOG.md                     Stage 1–10 时间线
│   └── REPRODUCIBILITY.md            复现说明
├── scripts/
│   ├── pi05_pytorch_native_bench.py   PyTorch 3-view 原始基准（历史）
│   ├── pi05_pytorch_2view_bench.py    PyTorch 2-view 公平基准
│   ├── pi05_pytorch_l012_bench.py     PyTorch L0/L1/L2 分层基准
│   └── apxinf_corex_bench.py          ApxInf native L0/L1/L2 基准
├── results/
│   ├── README.md                      结果索引（哪个 JSON 对应哪轮实验）
│   ├── native_apxinf/                 ApxInf 正式三轮 + correctness
│   ├── pytorch_2view/                 2-view / L0-L1-L2 / 3-view 对照
│   └── stage8_experimental/           Stage 8 实验记录（非正式）
├── patches/
│   ├── pytorch_3view_to_2view.patch   3-view→2-view 修正 diff
│   └── corex_adaptation_notes.md      ApxInf CoreX 适配改动清单
└── env/
    ├── environment_notes.md           硬件/软件环境记录
    └── build_commands.md              构建与运行命令
```

## Benchmark 配置（两条路径统一）

```text
GPU MRC-V100 (32GB) | CoreX 4.4.0 | BF16 | batch 1 | views 2 | 224x224
H=50 | action_dim 32（物理输出 7）| denoise steps 10
warmup 10 | samples 30 | 固定输入 + 固定噪声（seed 42）
模型加载不计时 | cuda synchronize 计时
```

层边界：L0 = 模型核心（`sample_actions` / `_infer_patches`）；L1 = 各自
runtime 的 wrapper 边界（`predict_action_chunk` / Rust 入口）；L2 = Python API
边界（官方推理服务链 / `infer_rgb`）。详见技术报告 §10/§11。

## 如何复现

0. **自行准备 PI0.5 checkpoint**（本仓库不含任何权重：`*.safetensors` 等均被
   `.gitignore` 排除），并准备本地 Gemma/PaliGemma tokenizer（离线环境）。
1. ApxInf 路径：按 `env/build_commands.md` 应用 `patches/corex_adaptation_notes.md`
   中的适配改动 → `maturin develop --release --features extension-module,cuda,corex`
   → 运行 `scripts/apxinf_corex_bench.py`。
2. PyTorch 路径：在 CoreX PyTorch 容器（torch 2.7.1+corex.4.4.0、lerobot 0.4.4）
   内依次运行 `scripts/pi05_pytorch_2view_bench.py`（2-view 公平基准）与
   `scripts/pi05_pytorch_l012_bench.py`（L0/L1/L2）。
3. 详细环境、命令与计时协议见 `docs/REPRODUCIBILITY.md`。

⚠️ 不同硬件 / 驱动 / CoreX 版本下的结果不可直接视为等价。

## 报告

- 主报告：`docs/PI05_MRCV100_CoreX_Technical_Report.md`
- 时间线：`docs/WORKLOG.md`
- 复现指南：`docs/REPRODUCIBILITY.md`
- 结果索引：`results/README.md`

## 注意

1. **Stage 8 的 147 ms 是 tuned experiment，不是正式 native result**；正式
   native 结果为 ≈955 ms（native/unoptimized，Pre-Stage8 恢复态）。
2. 本仓库的 PyTorch / ApxInf 对比是 **runtime-level latency comparison**，
   不是算法优劣比较。
3. LeRobot full-stack 数值 parity 尚未完成（预处理管线差异已定位，见技术
   报告 §8），不能声称"完全数值一致"。
4. 本仓库不含 ApxInf / LeRobot 源码本体，只含适配说明、脚本与结果；第三方
   组件保留其原始许可证（Apache-2.0），见 `THIRD_PARTY_NOTICES.md`。
