# CORRECTNESS SUMMARY — 截至 Stage9 归档

> 阈值（历史已验证包络，未放宽）：finite 且 cosine ≥ 0.9999 且 max_abs ≤ 0.01。
> 对照 golden = `results/perf_fair_compare/baseline_output_h10_t10.npz`（除非另行注明）。

## 1. 正式结果（H10/T10 固定输入）

| 组 | shape | finite | CPU fallback | stub | Graph Replay | vs baseline golden | 判定 |
|---|---|---|---|---|---|---|---|
| Baseline | (10,32) ✓ | ✓ | NO | 0 | PASS | —（golden 本体） | PASS |
| **H2** | (10,32) ✓ | ✓ | NO | 0 | PASS | max_abs 0.00390625 ✓ / cos 0.9999974 ✓ | **PASS** |
| H3-v1 | (10,32) ✓ | ✓ | NO | 0 | PASS | max_abs 0.0283203 ✗ / cos 0.9999122 ✓ | **FAIL → INVALID** |
| H3-v2 | (10,32) ✓ | ✓ | NO | 0 | PASS | max_abs 0.0185547 ✗ / cos 0.999958 ✓ | **FAIL → INVALID** |

## 2. H2 真实 LIBERO 输入（T49）

```text
固定真实输入: results/corex_h2_real_validation/real_t49/fixed_inputs_real_t49.npz
H2 vs static 参照: max_abs 0.0078125, cosine 0.9999977 → PASS
Graph Replay YES / CPU fallback NO / stub hits 0
JSON: results/corex_h2_real_validation/correctness/h2_vs_baseline_real_t49.json
```

## 3. H3-v1 失败摘要（Stage8，详见 `results/corex_stage8_rebuild/STAGE8_REBUILD_STOPPED.md`）

```text
kernel 级 A/B 与历史数值逐位一致（MQA 1.526e-5 / MHA 3.052e-5）→ 重建无误
kill-switch 下与 baseline golden bitwise 0.0 → static 路径未触碰
根因：BF16 logits/probs 往返（kernel 级 3.05e-5）在 H10/T10 固定输入上
被网络放大到 0.0283（H50/T200 历史输入上仅 0.0039）→ 输入相关放大
```

## 4. H3-v2 失败摘要（Stage9，详见 `results/corex_stage9_h3v2/01_evidence/H3V2_V2B_FAILURE_ANALYSIS.md`）

### 4.1 V2-A（未进入正式 build）

```text
FP32 logits only，probs 仍 BF16
真实数据仿真（真实捕获的 54 层输入）：worst ≈ v1 → 未解决主要误差 → 拒绝
```

### 4.2 V2-B（实现并完整验证）

```text
FP32 logits + FP32 softmax + FP32 probs + cuBLAS 分解
kernel 级（真实捕获输入）: worst 0.0078125 ≈ 1 输出 ulp, cosine 0.9999999986 → 达到理论极限
模型级: 0.0185546875 > 0.01 → FAIL
```

### 4.3 排除性检查（三项全部通过）

```text
1. kill-switch（独立进程，env 先于 import）: 输出 == baseline golden bitwise（0.0）
   → wheel static 路径完好，误差纯粹来自 V2-B 路由
   （进程内 kill-switch 检查无效：图回放缓存 capture 时路由）
2. eager vs graph-replay（v2b_debug dump build）: bitwise 一致（0.0）
   → 无 CUDA Graph 捕获伪影
3. 漂移链（两套 54 调用真实捕获逐层对比）:
   第一层输入 bitwise identical
   第一层输出 ≈1 ULP（rel 8.934e-6）
   下一层输入 ≈1.8e-3 → 瞬时放大 ≈206×
   2 层后 ≈1.6e-2，后续进入 ≈5e-2~7e-2 plateau
   最终 action max_abs = 0.0186
```

### 4.4 根因结论

```text
H3-v2 不是 CUDA Graph 错误
不是 fallback
不是 BF16 logits/probs 未修好（已全部修复，kernel 级 1 ulp）
不是错误 wheel（kill-switch/恢复验证全部通过）

剩余主要差异来自:
cuBLAS GEMM vs static Vision MHA 的
FP32 accumulation/reduction order 不同
→ 最终 BF16 rounding 出现约 1 ULP 差异
→ Vision 通路再将该扰动放大（~206×/层 + 平台）
→ 0.01 门在 cuBLAS 分解路线下物理不可达
```

## 5. 恢复与终态

```text
RP0 H2 restore（13 源文件 + wheel，sha256 全校验）: COMPLETE
恢复后 H2 sanity（fixed H10/T10 vs H2 golden）: bit_exact=True（0.0）
当前生产树 = H2 官方状态（本归档轮重新核验 live_tree.sha256 全通过）
```
