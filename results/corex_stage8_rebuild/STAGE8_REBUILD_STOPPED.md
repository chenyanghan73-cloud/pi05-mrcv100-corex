# STAGE8 REBUILD STOPPED — H2+H3 correctness gate FAIL

```
STAGE8 REBUILD STOPPED
SAFE BASELINE PRESERVED: YES
LAST VALID RESTORE POINT: results/corex_stage8_rebuild/h2 (Restore Point B, H2 validated PASS)
FAILURE REASON: H2+H3 end-to-end max_abs_diff = 0.0283203125 > 0.01
                (historical verified envelope; runbook §15 forbids relaxing).
                cosine = 0.99991215 (passes 0.9999). shape/finite/stub/CPU-fallback
                all clean; Graph Replay intact (0 eager messages).
```

停止时间：2026-09-29 12:0x CST。按 runbook §28 停止，未做任何“试试看”式修改。

## 调查结论（三步证据链，详见 h2h3/correctness/h2h3_vs_baseline.json）

1. **Kernel 级 A/B**（历史同款示例 `pi05_stage8_attn_bench`）：我的重建与历史 Stage8 数值
   **完全一致** —— prefix/denoise MQA max_abs 1.526e-5、vision MHA 3.052e-5、
   cosine 0.999997/0.999998，速度 0.327/0.128/0.254 ms（历史 0.331/0.125/0.254）。
2. **Kill-switch 端到端**：`APXINF_COREX_STATIC_ATTN=1` 下 H2+H3 wheel 与 baseline
   golden **bitwise 0.0** —— static 路径未被触碰，wheel 中唯一数值差异就是 attention 分解。
3. **三方输出对比**：h2h3−h2（max 0.0264）≈ h2h3−baseline（0.0283），h2−baseline 仅
   0.0039 —— 超额误差全部来自 vision-MHA 分解。

**根因**：attention 分解固有的 BF16 logits 往返（历史报告已文档化）。kernel 级误差与历史
逐位相同；历史端到端包络（H50/T200 输入上 max_abs 0.0039）**不能**迁移到 H10/T10 固定
输入 —— 该输入把 vision 路径扰动放大到 0.0283（扰动平滑：中位 0.0002，仅 4/320 元素
> 0.01，最大差异元素 0.1963→0.2246）。

## 当前状态

| 组 | L0 p50 | correctness | 状态 |
|---|---:|---|---|
| Baseline | 626.68 ms | PASS（golden 基准） | Restore Point A |
| H2（MQA→cuBLAS） | 329.37 ms | **PASS**（0.0039 / 0.9999974） | Restore Point B，**当前有效最优点** |
| H2+H3（+Vision MHA batched cuBLAS） | 135.10 ms（实测） | **FAIL**（0.0283 > 0.01） | INVALID —— 不进正式结果表 |

## 后续选项（需用户决策，本轮不做）

- **A. 接受 H2 为本轮最终优化配置**（正式表：Baseline + H2；H2+H3 记录为 investigated-FAIL）。
- **B. 用户批准的容差例外**：明确记录 max_abs 0.0283（cosine 0.99991）为接受标准，H2+H3
  进表但标注例外依据（超出本 runbook 授权，需显式新授权）。
- **C. 新一轮优化**：如 vision MHA 分解改用 FP32 logits 工作区（消除 BF16 往返）—— 属于
  **新优化**而非历史重建，须按新 runbook 走完整备份→重建→验证流程。
