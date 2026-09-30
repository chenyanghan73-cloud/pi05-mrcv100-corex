# PI0.5 Orin vs MRC-V100 公平性能对比（Stage8 重建轮）

> 生成：2026-09-29。协议与证据链：runbook `corex (3).txt`（Stage8 H2/H3 重建执行协议）。
> 正式主结果 = warmup 10 / samples 30 / solo / 稳态 Graph Replay / 固定输入。

## 1. 测试条件（三组完全一致）

```text
GPU              = Iluvatar MRC-V100-0x19 (sm71, 16 SMs)
CoreX            = 4.4.0
Precision        = BF16
Batch            = 1
H                = 10
T / token_count  = 10
Views            = 2
Image            = 224×224
Flow steps       = 10
Warmup           = 10
Samples          = 30
Concurrency      = 1
WebSocket        = OFF
MuJoCo           = OFF
Graph Replay     = YES（0 eager 消息 + 亚毫秒 std 证据）
固定输入          = fixed_inputs_h10_t10.npz（sha256=84fa1646…，三组逐字节相同）
```

## 2. 正式主表

# PI0.5 H10/T10 FAIR PERFORMANCE COMPARISON

| Variant | H | T | Optimization | L0 p50 | Hz | Correctness |
|---|---:|---:|---|---:|---:|---|
| Jetson AGX Orin official | 10 | 10 | Official CUDA path | 165.67 ms | 6.0 | Official |
| MRC-V100 Baseline | 10 | 10 | OFF | 626.68 ms | 1.60 | PASS（golden 基准） |
| MRC-V100 H2 | 10 | 10 | MQA→cuBLAS | **329.37 ms** | 3.04 | **PASS**（0.0039 / cos 0.9999974） |
| MRC-V100 H2+H3 | 10 | 10 | H2 + Vision MHA batched cuBLAS | 135.10 ms* | 7.40* | **FAIL**（0.0283 > 0.01）→ INVALID |

\* H2+H3 性能为实测值，但 correctness gate FAIL（runbook §15/§22），**不允许进入正式结论**；
仅作为调查记录保留（见 §5）。
\*\* Stage9（2026-09-29）对 H3 做了完整的精度重建（H3-v2 / V2-B：消除全部 BF16 中间
往返，kernel 级逐层误差降至 1 输出 ulp、加速 23×），模型级 max_abs 从 0.0283 降到
**0.0186，仍 FAIL**，且已证明为该输入下的本征放大极限（vision 通路对任何非位级
实现的单层瞬时增益 ~200× + ~6e-2 平台）→ H3-v2 同样 INVALID，不进本表；
详见 `docs/pi05_stage9_h3v2_optimization.md`。

各层完整统计（正式组）：

| Variant | layer | p50 | p95 | mean | std | Hz@p50 |
|---|---|---:|---:|---:|---:|---:|
| Baseline | L0_model | 626.68 | 628.84 | 627.31 | 1.78 | 1.60 |
| Baseline | L1_rust | 626.27 | — | — | — | — |
| Baseline | L2_python_api | 626.90 | — | — | — | — |
| H2 | L0_model | 329.37 | 331.82 | 329.85 | 1.04 | 3.04 |
| H2 | L1_rust | 327.96 | 329.21 | 328.26 | 0.59 | 3.05 |
| H2 | L2_python_api | 328.29 | 330.88 | 329.05 | 1.98 | 3.05 |
| H2+H3* | L0_model | 135.10 | 136.32 | 135.08 | 0.94 | 7.40 |
| H2+H3* | L1_rust | 133.44 | 135.18 | 133.79 | 0.84 | 7.49 |
| H2+H3* | L2_python_api | 133.13 | 135.46 | 133.61 | 0.87 | 7.51 |

层命名注意：`L0_model/L1_rust/L2_python_api` 为项目历史计时层；ApxInf 官方 benchmark 层为
L1=bare model / L2=full policy / L3=websocket RT。**两套编号不得混用。**

## 3. 优化贡献表（内部）

| Variant | L0 p50 | Reduction vs Baseline | Speedup vs Baseline |
|---|---:|---:|---:|
| Baseline | 626.68 ms | — | 1.00× |
| H2 | 329.37 ms | **47.44%** | **1.90×** |
| H2+H3（INVALID） | (135.10 ms) | (78.44%) | (4.64×) |

```text
Baseline → H2      : speedup 1.9027×, latency reduction 47.44%
H2 → H2+H3         : 额外 speedup 2.4372×, 额外 reduction 58.98%（但 correctness FAIL → 不可用）
Baseline → H2+H3   : 4.6387×（INVALID）
MRC H2 / Orin      : 329.37 / 165.67 ≈ 1.99× latency ratio（有效最优配置）
MRC Baseline / Orin: 626.68 / 165.67 ≈ 3.78×
```

> 上述比值只能称为：**PI0.5 inference latency ratio under matched documented benchmark
> shape**（同文档化 benchmark 形状下的 PI0.5 推理延迟比），禁止写成“GPU 整体性能倍数”。

## 4. Correctness 汇总

| 组 | shape | finite | CPU fallback | stub | Graph Replay | vs baseline golden |
|---|---|---|---|---|---|---|
| Baseline | (10,32) ✓ | ✓ | NO | 0 | PASS | —（golden 本体） |
| H2 | (10,32) ✓ | ✓ | NO | 0 | PASS | max_abs 0.00390625 ✓ / cosine 0.9999974 ✓ |
| H2+H3 | (10,32) ✓ | ✓ | NO | 0 | PASS | max_abs 0.0283203 **✗** / cosine 0.9999122 ✓ |
| H2+H3-v2（Stage9，未采用） | (10,32) ✓ | ✓ | NO | 0 | PASS | max_abs 0.0185547 **✗** / cosine 0.999958 ✓ |

阈值 = 历史已验证包络（`results/corex_stage8/final/final_correctness.json`）：
cosine ≥ 0.9999 且 max_abs ≤ 0.01 且 finite。**未放宽。**

## 5. H2+H3 FAIL 调查摘要（详见 `results/corex_stage8_rebuild/STAGE8_REBUILD_STOPPED.md`）

1. Kernel 级 A/B（历史同款示例）：重建与历史 Stage8 **数值逐位一致**
   （MQA 1.526e-5 / MHA 3.052e-5，cosine 0.999997/0.999998）。
2. Kill-switch（`APXINF_COREX_STATIC_ATTN=1`）：H2+H3 wheel vs baseline golden
   **bitwise 0.0** —— static 路径未触碰，唯一差异源 = attention 分解。
3. 根因：BF16 logits 往返（历史已文档化）在 **H10/T10 固定输入**上被网络放大到
   0.0283（H50/T200 历史输入上为 0.0039）；扰动平滑（中位 0.0002、4/320 元素 > 0.01）。

## 6. Backup / Reproducibility

| 项 | 路径 / 值 |
|---|---|
| 证据索引 | `results/corex_stage8_rebuild/STAGE8_EVIDENCE_INDEX.md` |
| Backup Gate | `results/corex_stage8_rebuild/BACKUP_GATE.md`（7/7 PASS） |
| Restore Point A（baseline） | `results/corex_stage8_rebuild/backup_baseline/`（源码 18 文件 + wheel .so sha256=356f654b… + pristine tar + manifest + restore_baseline.sh，恢复实测 VERIFIED） |
| Restore Point B（H2） | `results/corex_stage8_rebuild/h2/`（patch + wheel sha256=714c8811… + benchmark/correctness JSON + H2_FINAL.md） |
| H2+H3（INVALID，仍封存） | `results/corex_stage8_rebuild/h2h3/`（h3.patch + wheel sha256=40cec11b… + 全部调查产物） |
| 固定输入 | `results/perf_fair_compare/fixed_input/fixed_inputs_h10_t10.npz`（sha256=84fa1646…） |
| Golden | `results/perf_fair_compare/baseline_output_h10_t10.npz`（sha256=eee4f780…） |
| 正式 JSON | `results/perf_fair_compare/mrc_v100_{baseline,h2,h2h3}_h10_t10.json`（schema v2） |
| 复现命令 | `cd /home/as/AsTestLog/han_afp && LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64 ApxInf-main/ApxInf-main/.venv/bin/python scripts/perf_fair_bench.py --group <baseline|h2|h2h3>` |
| Stage9（H3-v2）证据与产物 | `results/corex_stage9_h3v2/`（失败分析 `01_evidence/H3V2_V2B_FAILURE_ANALYSIS.md`、V2-B wheel sha256=50896309…、h3v2b.patch、判别 build、correctness JSON） |
| Stage9 RP0（H2 恢复点，恢复实测 VERIFIED） | `results/corex_stage9_h3v2/restore_points/rp0_h2/`（13 源文件 + wheel sha256=edca65af… + restore_rp0_h2.sh + 恢复后 H2 sanity） |

## 7. 结论

- **有效最优化配置 = H2**（MQA→cuBLAS）：626.68 → 329.37 ms（1.90×，−47.44%），
  correctness PASS，Graph Replay 保持。
- MRC-V100（H2）vs Orin official：**≈1.99× PI0.5 推理延迟比**（matched shape）。
- H2+H3 虽实测 135.10 ms（4.64×），但未通过历史正确性包络 → INVALID，不进正式结论；
  根因已完全定位（输入相关的 BF16 往返放大），修复路径（FP32 logits）属新优化，需另行授权。
- **Stage9（H3-v2）终审**：上句的"修复路径"已由 Stage9 完整执行（V2-B，消除全部
  BF16 往返，逐层误差 1 ulp）——模型级仍 FAIL（0.0186 > 0.01），且三项排除性检查
  （kill-switch 独立进程 bitwise / eager-vs-replay bitwise / 逐层漂移链）证明这是
  **该输入下 vision 通路对非位级算术的本征放大**（单层 ~200×、平台 ~6e-2），而非
  可修复缺陷。**vision MHA 的 cuBLAS 分解加速在本门下不可达；H2 保持正式最优。**
  生产树已恢复 H2 并通过恢复后 sanity（bitwise vs H2 golden）。
