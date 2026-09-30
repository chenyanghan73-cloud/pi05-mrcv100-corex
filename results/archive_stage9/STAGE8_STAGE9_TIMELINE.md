# STAGE8 / STAGE9 TIMELINE — 重建轮与 H3-v2 精度轮

> 时间均为 2026 年，本地时区。产物路径均为工作目录相对路径。

## Stage8（2026-09-28 ~ 09-29）：H2/H3 重建轮

1. **依据历史证据索引重建**（唯一依据 `results/corex_stage8_rebuild/STAGE8_EVIDENCE_INDEX.md`，未凭记忆实现）
   - Restore Point A（baseline 18 文件 + pristine tar）→ BACKUP_GATE 7/7 PASS
   - H2 重建（MQA→cuBLAS，仅 `attention.rs` +18 行）
   - H3 重建（Vision MHA batched cuBLAS 分解，3 文件 198 行 diff）
2. **Kernel 级 A/B**：与历史数值**逐位一致**（MQA 1.526e-5 / MHA 3.052e-5，cos 0.999997/0.999998）→ 重建无误
3. **正式 H10/T10 benchmark**（30 samples，固定输入）：
   - Baseline 626.68 ms / H2 329.37 ms / H2+H3 135.10 ms
4. **Correctness**：H2 PASS（0.0039 / cos 0.9999974）；H2+H3 **FAIL（0.0283 > 0.01）**
5. **FAIL 调查**（留档 `h2h3/correctness/`）：kill-switch bitwise 0.0 → 超额误差全部来自 vision 分解；根因 = BF16 logits 往返在 H10/T10 输入上被放大
6. **决策**：H3 INVALID、停止（§28），正式最优 = H2
7. **真实 LIBERO 验证（H2）**：T49 固定输入 correctness 0.0078125 PASS + 性能 336.82 ms；Smoke10 9/10、Smoke50 49/50 通过 gate
8. **Gitee**：`release/pi05_mrcv100_corex` 提交 `e027861`（libero10 baseline 500 集 90.2% + 完整性封条）

## Stage9（2026-09-29 深夜 ~ 09-30 凌晨）：H3-v2 精度重建轮

1. **PHASE A/B — 审计与捕获**
   - H3-v1 dtype 边界审计：11 处，候选误差源收敛到 2 个（logits BF16 往返、probs BF16 往返）
   - probe wheel（H2 + dump）捕获真实 vision MHA 调用 54 次 × 4 张量；probe wheel 先位级验证（vs H2 golden bit-exact）
2. **PHASE C — 真实数据误差分解（§15 阶梯）**
   - v1 复现 worst 6.25e-2（与 Stage8 一致）
   - **V2-A（FP32 logits only）仿真：≈ v1 → 拒绝，未构建**（推翻"logits 往返是主因"假设）
   - **V2-B（FP32 logits+probs）仿真：7.812e-3 ≈ 1 ulp → 主因 = probs BF16 存储**
   - CoreX GEMM 组合 microprobe：B（BF16×BF16→FP32）零成本支持 → V2-B 设计定案
3. **PHASE D — V2-B 实现与构建**
   - 新适配器（FP32 工作区 + FP32 softmax kernel）+ ffi + 路由（kill-switch / tpb≤1024 / static 回退）
   - h3v2b.patch 326 行；wheel sha 50896309…；真实数据 kernel A/B：**23×，worst 7.812e-3 = 仿真预测值，static 段 bitwise 一致**
4. **PHASE E — 模型级 gate：FAIL**
   - H10/T10：max_abs **0.0185546875 > 0.01**（严格优于 v1 0.0283，未达门）
   - 排除性检查三连：kill-switch 独立进程 bitwise 0.0 / eager-vs-replay bitwise 0.0 / 漂移链
   - **机制定案**：首层 1 ulp → 次层输入 ~206× 瞬时放大 → 5e-2~7e-2 平台 → action 0.0186；v1 与 V2-B 同平台（误差同向 cos 0.97、比值 0.66）
   - 结论：0.01 门要求 vision MHA 位级一致，与 cuBLAS 分解互斥 → **§37 停止**
5. **恢复**：RP0 H2 restore（sha256 全校验）+ 恢复后 H2 sanity **bit_exact**
6. **未执行（gate 前提不满足）**：PHASE F 正式 benchmark、T49、Smoke、RP1、500 episodes
7. **文档**：`docs/pi05_stage9_h3v2_optimization.md`（新增）、`docs/pi05_orin_mrcv100_fair_performance_comparison.md`（更新 H3-v2 终审）

## 本归档轮（2026-09-30）

- 生产态重新核验（H2 ON / H3 OFF，live_tree + wheel sha + 上轮 sanity 引用）
- `results/archive_stage9/` 全套归档文档 + manifest + sha256
- 本地 tar 备份 → secret scan → Gitee 提交（详见 `FINAL_ARCHIVE_REPORT.md`）
