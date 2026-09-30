# H2 FINAL — MQA → cuBLAS（H10/T10 正式结果与封存）

> runbook `corex (3).txt` §17–§19。运行时间 2026-09-29 11:0x–11:1x（模型加载 292.1 s 已排除）。

## 1. 正式 Benchmark（BF16 / H10 / T10 / views2 / 224×224 / flow10 / warmup10 / samples30 / solo / Graph Replay）

| layer | p50 | p95 | mean | std | min | max | Hz@p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| L0_model | **329.37** | 331.82 | 329.85 | 1.04 | 328.77 | 331.94 | 3.04 |
| L1_rust | 327.96 | 329.21 | 328.26 | 0.59 | 327.60 | 330.12 | 3.05 |
| L2_python_api | 328.29 | 330.88 | 329.05 | 1.98 | 327.85 | 338.08 | 3.05 |

执行模式证据：run log 0 条 eager/fallback 消息 + 亚毫秒 std → 稳态 **Graph Replay**。
GPU 独占：pre util=0%/68MiB/40°C/22W → post SM 1000MHz/50°C/47W（全程满频，无干扰）。
固定输入：`fixed_inputs_h10_t10.npz`（sha256=84fa1646…，与 baseline 逐字节相同）。

## 2. 结果分析（§18）

```text
H2 speedup            = baseline_p50 / h2_p50 = 626.68 / 329.37 = 1.9027×
latency reduction     = (626.68 - 329.37) / 626.68 × 100% = 47.44 %
```

层间一致性：L1−L0 = −1.41 ms、L2−L1 = +0.33 ms（噪声级）。

Sanity reference（禁止当预测）：旧 Stage8 H50/T200 下 H2 = 342.18 ms（baseline 955.76，−64.2%）。
本轮 H10 为 329.37 ms（baseline 626.68，−47.44%）——量级合理（prefix MQA 开销与 H 弱相关、
denoise MQA 随 H 缩小），不用于相互推导。

## 3. Correctness（§15 gate，PASS）

- shape (10,32) ✓，finite ✓，CPU fallback NO，stub hits 0
- vs baseline golden：**max_abs 0.00390625（≤0.01 ✓）cosine 0.9999974（≥0.9999 ✓）**
- 与历史 H2（H50：max_abs 0.00390625 / cosine 0.9999959）同包络同量级 → 重建与历史实现数值行为一致
- 详见 `correctness/h2_vs_baseline.json`

## 4. 源码与构建（封存清单）

| 项 | 路径 |
|---|---|
| 重建方案（改前写就） | `h2/H2_RECONSTRUCTION.md` |
| pre/post 快照 + patch | `h2/source_diff/{pre_h2,post_h2,h2.patch}`（仅 `kernels/attention.rs`，2 处 +18 行） |
| 构建日志 | `h2/build/build.log`（2m48s，CoreX 6 adapters，无 error） |
| H2 wheel | `h2/build/apxinf_py_h2.cpython-312-aarch64-linux-gnu.so` |
| H2 wheel sha256 | `h2/build/h2_wheel_sha256.txt` = 714c8811ed3f8478…cc34727 |
| benchmark JSON | `results/perf_fair_compare/mrc_v100_h2_h10_t10.json`（schema v2） |
| 输出 npz | `results/perf_fair_compare/h2_output_h10_t10.npz` |
| 运行日志 | `results/perf_fair_compare/logs/h2_h10_t10.log` |
| correctness JSON | `h2/correctness/h2_vs_baseline.json` |

## 5. Restore Points

- **A（baseline）**：`results/corex_stage8_rebuild/backup_baseline/` + `restore_baseline.sh`（已实测 VERIFIED）
- **B（H2 validated）**：本目录（源码 = post_h2 快照；wheel = h2/build/*.so；恢复 = 将 patch 反向应用或复制 post_h2 文件 + 装 H2 wheel）

## 6. 结论

H2 correctness PASS + 正式性能完成 + 封存完成 → **允许进入 PHASE D（H3 重建）**。
