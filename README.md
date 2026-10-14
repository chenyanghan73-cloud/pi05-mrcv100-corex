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
✅ LIBERO-10 实机任务评测（正式 500/500）
✅ LIBERO-10 H2 优化版正式评测（500/500，91.20%）
✅ LIBERO-10 H3-v1 主线版正式评测（500/500，91.40%，2026-10-13 完成）
✅ 四版本 L0/L1/L2 三层性能对照（Stage10-L012，2026-10-12）
✅ 最终归档核验 14/14 PASS（1.05 GiB 完整归档 SHA256 核验 + 恢复抽查，
   2026-10-14，见 `docs/final_archive_verify_20261014.md`）

**最终主线（H3-v1，推理优化，非重训练）：**
L2 Python API P50 = 133.36 ms（Baseline 626.26 ms 的 4.70×）；
LIBERO-10 正式 500 轮 457/500 = 91.40%（vs H2 91.20%，McNemar p=1.0）。
注意：H3-v1 固定输入数值一致性门槛维持 FAIL（max_abs=0.0283>0.01），
详见 `docs/stage10_h3v1_formal500_final.md` §4。

Official ApxInf/Rust L0:
955.26 ms

PyTorch/LeRobot L0:
1224.52 ms

LIBERO-10（正式 500 episodes）:
成功率 90.20%（vs 参考 92.40%，Δ -2.20 pp）

LIBERO-10 H2 优化版（正式 500 episodes）:
成功率 91.20%（vs baseline 90.20%，Δ +1.00 pp；0 infra errors）

（CoreX 可行性验证、BF16 推理、CUDA Graph replay、三轮一致性
955.16–955.36 ms 等细节见 `docs/PI05_MRCV100_CoreX_Technical_Report.md`。）

## 核心性能结果

### 1. 正式结果：ApxInf / Rust native / unoptimized（三轮完整记录，OFFICIAL）

```text
ApxInf / Rust native/unoptimized

L0_model       955.26 ms
L1_rust        954.24 ms
L2_python_api  954.78 ms
```

**正式原生 PI0.5 推理基线：≈955 ms / action chunk**
（官方口径 955.26 / 954.24 / 954.78 = 三轮 p50 均值；graph replay）

Round 1（Stage 7 固定参考轮）完整统计：

```text
PI0.5 in-process latency | BF16 H=50 Dmodel=32 views=2 denoise=10 | cuda:0 (CoreX)
layer             p50      p95     mean      std      min      max
L0_model         955.27   956.10   955.46    0.72   954.78   958.51
L1_rust          954.03   955.77   954.33    0.83   953.69   956.93
L2_python_api    954.30   956.49   954.62    0.79   953.90   956.72

L1-L0 (vision→patches):  -1.24 ms
L2-L1 (Python→PyO3):     +0.26 ms
L2-L0 (full overhead):    -0.98 ms
```

Round 2（`native_benchmark.json`，源码恢复后正式复测）：

```text
pi05 NATIVE/UNOPTIMIZED in-process latency | BF16 H=50 views=2 denoise=10 | cuda:0 (CoreX 4.4.0)
layer                 p50      p95     mean      std      min      max
L0_model           955.36   957.89   955.93     1.03   954.92   958.33
L1_rust            954.37   956.95   954.95     1.19   953.73   958.48
L2_python_api      955.69   956.81   955.58     0.95   954.05   957.36

L1-L0 (vision->patches preprocess): -0.98 ms
L2-L1 (Python->PyO3 marshalling):   +1.32 ms
L2-L0 (full overhead):              +0.33 ms
```

Round 3（`native_benchmark_repeat3.json`）：

```text
layer                 p50      p95     mean      std      min      max
L0_model           955.16   957.36   955.53     0.97   954.54   957.96
L1_rust            954.31   956.28   954.73     0.94   953.72   957.99
L2_python_api      954.36   956.47   954.86     0.91   953.97   956.99
```

三轮 round-to-round（p50, ms）：

```text
L0_model       r1=955.27 r2=955.36 r3=955.16  mean=955.26  spread=0.021%  VERY STABLE
L1_rust        r1=954.03 r2=954.37 r3=954.31  mean=954.24  spread=0.036%  VERY STABLE
L2_python_api  r1=954.30 r2=955.69 r3=954.36  mean=954.78  spread=0.146%  VERY STABLE
```

- 三层边界几乎零开销（|L1−L0|、|L2−L1| 均 ≤ 1.4 ms）：模型核心、Rust wrapper、
  Python API 延迟相同，瓶颈完全在模型核心本身，而非胶水层
- 正确性：各轮与 golden crosscheck 一致（max_abs=0，cosine=1.0000000）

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

（runtime-level 延迟对比，非算法优劣比较。）

PyTorch / LeRobot L0/L1/L2 完整统计（`pytorch_l012_benchmark.json`）：

```text
layer                p50       p95      mean      std       min       max
L0_model         1224.52   1442.34   1284.66    97.71   1155.81   1492.44
L1_policy        1199.26   1348.16   1227.70    60.32   1165.63   1374.44
L2_python_api    1253.34   1373.81   1275.19    60.39   1207.54   1374.92

L1-L0: -25.26 ms   [measurement noise / statistically indistinguishable]
L2-L1: +54.08 ms   [within run-to-run noise band]
L2-L0: +28.82 ms   [within run-to-run noise band]
```

三层合并对照（ApxInf 为记录的三轮参考值，未重跑）：

```text
layer             PyTorch/LeRobot      ApxInf/Rust       difference
L0_model             1224.52 ms         955.26 ms         +269.26 ms
L1 wrapper           1199.26 ms         954.24 ms         +245.02 ms
L2_python_api        1253.34 ms         954.78 ms         +298.56 ms
```

注：PyTorch L1_policy 与 ApxInf L1_rust 是各自 runtime 的 wrapper 边界，内部实现
不同，L1 仅作 wrapper 级参考；**主公平对比为 L0_model**。PyTorch 各层 std 60–98 ms，
层间差异在噪声范围内，差距集中在模型核心 L0。

### 3. LIBERO-10 实机任务评测（正式 500 episodes，OFFICIAL）

```text
Suite: LIBERO-10 | Tasks: 10 × 50 episodes = 500
H: 10 | Replan: 5 | Seed: 7 | Views: 2 | Precision: BF16
Backend: WebSocket | Execution: Graph Replay | CPU fallback: NO
GPU: MRC-V100 | CoreX: 4.4.0

Completed    : 500/500
Success      : 451
Failure      : 49
Success rate : 90.20%  (PI0.5 参考值 92.40%，仅数值对照)
Infrastructure errors: 0
```

每任务成功率：T0 94% · T1 100% · T2 90% · T3 90% · T4 92% · T5 82% · T6 82% · T7 100% · T8 84% · T9 88%

**LIBERO-10 H2 优化版正式评测（2026-09-30 ～ 2026-10-09，OFFICIAL）**：

```text
Build: H2 official wheel（MQA→cuBLAS 分解，329.37 ms p50 @ H10/T10，1.90×，
       correctness PASS，正式最优配置）
Completed : 500/500 | Success: 456 | Success rate: 91.20%
vs Baseline500（90.20%）: +1.00 pp | Infra errors: 0
Serving model p50: 809.51 ms（10-worker 并发；baseline 5-worker 为 1468.24 ms）
```

H2 加速（1.90×）未带来任务级性能损失，分任务差异均在 episode 计数涨落范围内。
完整报告：`docs/pi05_h2_libero10_formal500_evaluation.md`。

推理延迟（三个口径，不可混用）：

```text
Pure model inference (solo audited, H=10):  661.42 ms p50
5-worker serving (rollout journal):       1468.24 ms p50  (n=25690)
WebSocket E2E:                             1591.94 ms p50
```

⚠️ 5-worker serving 延迟高于 solo 纯模型延迟：评测时 5 个 MuJoCo worker（含
osmesa 软渲染）在 8 核 CPU 上与 server 竞争，经独立审计定位为 **CPU 竞争**，
非 GPU / CoreX runtime 退化（GPU SM 1000 MHz 满频，pviol/tviol=0，非功耗受限）。
H=10 部署形状的 solo 纯模型延迟也区别于 H=50 基准协议口径的 955.26 ms。

完整报告（分任务结果 / 失败分类 / 延迟三口径 / 时间线 / 完整性封存）：
`docs/pi05_mrcv100_libero10_evaluation.md`。

### 4. 测试条件（两条路径统一）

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

### 5. 正式 vs 实验结果（必读）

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
│   ├── pi05_mrcv100_libero10_evaluation.md    LIBERO-10 正式评测报告（500 episodes）
│   ├── pi05_h2_libero10_formal500_evaluation.md   LIBERO-10 H2 优化版正式评测（500 episodes，91.20%）
│   ├── pi05_orin_mrcv100_fair_performance_comparison.md   Orin vs MRC-V100 公平对比（H2 正式最优）
│   ├── pi05_stage9_h3v2_optimization.md    Stage9 H3-v2 精度重建终审（INVALID，H2 保持最优）
│   ├── WORKLOG.md                     Stage 1–11 时间线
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
│   ├── stage8_experimental/           Stage 8 实验记录（非正式）
│   └── libero_eval/                    LIBERO-10 正式评测结果（500 episodes）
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
- LIBERO-10 正式评测报告：`docs/pi05_mrcv100_libero10_evaluation.md`
- LIBERO-10 H2 优化版正式评测报告：`docs/pi05_h2_libero10_formal500_evaluation.md`
- 时间线：`docs/WORKLOG.md`
- 复现指南：`docs/REPRODUCIBILITY.md`
- 四版本三层性能对照：`docs/stage10_l012_fourvariant_benchmark.md`
- H3-v1 正式500轮验收：`docs/stage10_h3v1_formal500_final.md`
- H2/H3-v1 逐轮配对统计：`docs/stage10_h2_vs_h3v1_paired.md`
- H3-v1 冻结清单：`docs/stage11a_h3v1_freeze_manifest.md`
- Warm-Start 只读适配审计：`docs/stage11a_warmstart_audit.md`
- 项目最终状态：`docs/PROJECT_FINAL_STATUS.md`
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
5. LIBERO-10 评测的 5-worker serving 延迟与 solo 纯模型延迟是不同测量口径
   （CPU 竞争使前者显著偏高），不可混用，见
   `docs/pi05_mrcv100_libero10_evaluation.md`。
