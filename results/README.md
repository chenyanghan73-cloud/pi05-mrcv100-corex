# Results — 结果索引

## 核心数字速览

```text
Official native ApxInf（未调优，正式）:
  L0 ≈ 955.26 ms（三轮 955.26 / 955.36 / 955.16，std ≈1 ms）

PyTorch/LeRobot fair 2-view（正式）:
  L0 ≈ 1224.52 ms（独立 L0/L1/L2 轮；首轮 2-view 为 1207.60，同 workload
  独立轮次，差异属 run-to-run 噪声）

ApxInf latency reduction（L0 主对照）: 21.99%（1224.52 vs 955.26，+269.26 ms）

Stage8 tuned experiment:
  L0 ≈ 147.12 ms（6.49×）
  ※ EXPERIMENT ONLY — NOT OFFICIAL

H2 正式最优（H10/T10 公平对比）:
  L0 p50 = 329.37 ms（baseline 626.68 → 1.90×，correctness PASS）

LIBERO-10 正式评测（500 episodes）:
  Baseline: 90.20%（451/500） | H2: 91.20%（456/500，+1.0 pp，0 infra errors）
```

## 目录与文件对照

### native_apxinf/ — ApxInf 正式（native/unoptimized）结果

| 文件 | 对应实验 | 内容 |
|---|---|---|
| `native_benchmark.json` | Stage 9 恢复后正式轮（Round 2） | L0 955.36 / L1 954.37 / L2 955.69 ms（p50）+ 完整统计、执行模式（graph replay）、完整性检查（0 stub hits / no CPU fallback） |
| `native_benchmark_repeat3.json` | Stage 9 第三轮复测（Round 3） | L0 955.16 / L1 954.31 / L2 954.36 ms；so sha256 与 Round 2 一致（未重编译） |
| `native_correctness.json` | Stage 9 正确性恢复验证 | 输出 vs Pre-Stage8 golden：bitwise identical（max_abs 0.0、cosine 1.0） |

说明：Round 1 固定参考值（L0 955.26 / L1 954.24 / L2 954.78）作为
PyTorch 对比的固定基线记录在 `pytorch_2view/` 各对比文件与脚本中
（该轮原始 JSON 保留在开发目录，发布件以三轮一致性 ±0.2 ms 呈现）。

### pytorch_2view/ — PyTorch/LeRobot 正式对比结果

| 文件 | 对应实验 | 内容 |
|---|---|---|
| `pytorch_2view_benchmark.json` | Stage 10 首轮 2-view 基准 | L0 1207.60 / full_chunk 1244.46 ms；2-view hook 验证数据；对比 3-view（1368.60） |
| `pytorch_l012_benchmark.json` | Stage 10 L0/L1/L2 独立正式轮 | L0 1224.52 / L1 1199.26 / L2 1253.34 ms + 逐次样本、确定性/有限性检查 |
| `pytorch_vs_apxinf_l012.txt` | Stage 10 | 三层对照表（ApxInf 格式），主对照 +269.26 ms / 21.99% |
| `comparison_2view_vs_apxinf.txt` | Stage 10 | 首轮 2-view vs ApxInf 固定基线的完整条件与延迟记录 |
| `comparison_3view_vs_2view.txt` | Stage 10 | 3-view → 2-view 修正对照（-161.00 ms / -11.76% L0） |
| `original_3view/pytorch_benchmark.json` | Stage 10 前的原始 3-view 轮 | fp32 / bf16 autocast / L0 边界三模式（1368.60 等），记录 dummy-view 条件不匹配问题 |
| `original_3view/comparison_vs_apxinf.txt` | 同上 | 3-view 条件下的旧对比（25.0–30.2%，已被公平 2-view 轮取代） |

### libero_eval/ — LIBERO-10 Baseline 正式评测（500 episodes）

| 文件 | 内容 |
|---|---|
| `rollout_full500.jsonl` | 正式账本（500 episodes，成功率 90.20%） |
| `summary_full500.json` | v2 summary |
| `final500_integrity.txt` | 完整性检查 + sha256 封存 |

### libero_h2_formal500/ — LIBERO-10 H2 优化版正式评测（500 episodes）

| 文件 | 内容 |
|---|---|
| `rollout_h2_formal500.jsonl` | 正式合并账本（500 episodes，成功率 91.20%，2026-09-30 ～ 2026-10-09） |
| `summary_h2_formal500.json` | v2 summary（schema 与 baseline 一致） |
| `official_numbers.json` | 官方数字：456/500 = 91.20%，vs baseline +1.0 pp，infra errors 0 |
| `integrity_audit.json` | 完整性审计（6 项全 PASS） |
| `final500_integrity.txt` | 完整性检查（9 项全 PASS） |

详见 `docs/pi05_h2_libero10_formal500_evaluation.md`。

### stage8_experimental/ — Stage 8 实验记录（非正式）

| 文件 | 对应实验 | 内容 |
|---|---|---|
| `optimization_trials.json` | Stage 8 全部试验 | baseline 复现（955.76）、H2（342.18）、H2+H3（147.42）、H1+H2+H3（145.65，REVERT）、两轮正式复测（146.74 / 147.12）+ keep/revert 决策 |
| `final_benchmark.json` | Stage 8 最终轮 | 两轮延迟、稳定性、before/after、workload 验证、correctness（cosine 0.9999965 / max_abs 0.0039） |
| `profile_breakdown.json` | Stage 8 profile | 优化前后阶段分解（vision/prefix/modulation/denoise）、eager vs graph、kernel 级 A/B |
| `final_correctness.json` | Stage 8 最终正确性 | vs pre-优化 golden 的完整指标 |
| `summary_table.txt` | Stage 8 汇总 | stage7 / base / round1 / round2 / speedup 汇总表 |

## 结果完整性

- 所有延迟 JSON 均含完整统计（p50/p95/mean/std/min/max，n=30）与配置块
  （BF16 / batch / views / H / denoise / warmup / samples / 固定输入与噪声 /
  model load excluded）；
- `.log` 运行日志按 `.gitignore` 约定不纳入仓库（宿主侧留档，md5 已核对
  host==container，见开发记录）；
- `*.npy` 动作输出二进制不纳入仓库。
