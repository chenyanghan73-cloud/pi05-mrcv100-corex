# PERFORMANCE SUMMARY — PI0.5 MRC-V100 PERFORMANCE HISTORY

> 生成：2026-09-30（Stage9 归档轮）。所有数值来自实测正式产物，路径见文末。

## 1. 总表

| Variant | H | T | Optimization | L0 p50 | Correctness | Status |
|---|---:|---:|---|---:|---|---|
| Historical Baseline | 50 | 200 | OFF | 955.26 ms | PASS | Historical |
| Baseline | 10 | 10 | OFF | 626.46~626.68 ms | PASS | Formal |
| **H2** | 10 | 10 | MQA→cuBLAS | **329.37 ms** | **PASS（0.0039）** | **Formal Best** |
| H3-v1 | 10 | 10 | Vision MHA cuBLAS | 135.10 ms | FAIL 0.0283 | INVALID |
| H3-v2 | 10 | 10 | FP32 Vision MHA cuBLAS | no formal benchmark | FAIL 0.0186 | INVALID |
| Real Baseline | 10 | 49 | OFF | 661.42 ms | PASS | Formal |
| Real H2 | 10 | 49 | MQA→cuBLAS | 336.82 ms | PASS（0.0078125） | Formal |

## 2. 关键比值

```text
Baseline → H2 (H10/T10)   : speedup ≈1.90×, latency reduction 47.44%
Baseline → H2 (real T49)  : speedup 1.96×,  latency reduction 49.08%
Baseline → H3-v1 (INVALID): 4.64×（correctness FAIL，不进正式结论）
MRC H2 / Orin official    : 329.37 / 165.67 ≈ 1.99× latency ratio
```

**注意：这是 matched PI0.5 benchmark latency ratio（同文档化 benchmark 形状下的
PI0.5 推理延迟比），不是 GPU 整体性能倍数。**

## 3. H3-v1（INVALID，仅调查记录）

```text
H2 + Vision MHA batched cuBLAS 分解
H10/T10 L0 p50 = 135.10 ms（Baseline→ 4.64×）
kernel 级 23× 加速真实存在
BUT 模型级 max_abs = 0.0283203 > 0.01 → correctness FAIL → INVALID
性能数字不得引用为正式优化结果
```

## 4. H3-v2 / V2-B（INVALID，Stage9 精度重建）

```text
实现：FP32 logits + FP32 softmax + FP32 probs + cuBLAS 分解
kernel 级（真实捕获输入，54 层）：
  static  ≈ 7.47 ms/layer
  V2-B    ≈ 0.324 ms/layer   （≈23× kernel speedup，逐层验证）
  worst max_abs ≈ 0.0078125（≈1 输出 ulp）, worst cosine ≈ 0.9999999986
模型级（H10/T10 固定输入）：
  max_abs = 0.0185546875 > 0.01 → FAIL → INVALID
  → 按 runbook 未跑正式 benchmark（性能无正式数字）
```

## 5. Baseline 复现一致性

```text
H50/T200 historical : ≈955.26 ms
H10/T10 official    : 626.68 ms（正式）
H10/T10 recheck     : 626.46 ms
reproduction difference: -0.04%（环境噪声范围内）
```

## 6. 证据路径

| 项 | 路径（工作目录） |
|---|---|
| Baseline/H2/H2+H3 正式 JSON | `results/perf_fair_compare/mrc_v100_{baseline,h2,h2h3}_h10_t10.json` |
| 固定输入 / golden | `results/perf_fair_compare/fixed_input/…`、`baseline_output_h10_t10.npz` |
| H2 真实 T49 | `results/corex_h2_real_validation/real_t49/h2_t49_benchmark.json` |
| T49 static 参照 | `results/corex_h2_real_validation/real_t49/static_reference_t49_benchmark.json` |
| H3-v1（Stage8 INVALID） | `results/corex_stage8_rebuild/h2h3/` |
| H3-v2 kernel A/B | `results/corex_stage9_h3v2/04_build/v2b/kernel_ab_real.json` |
| H3-v2 模型级 FAIL | `results/corex_stage9_h3v2/05_correctness_h10_t10/h3v2_correctness_h10_t10.json` |
| 公平对比文档 | `docs/pi05_orin_mrcv100_fair_performance_comparison.md` |
| Stage9 完整记录 | `docs/pi05_stage9_h3v2_optimization.md` |
