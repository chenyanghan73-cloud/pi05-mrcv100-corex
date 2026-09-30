# PI0.5 Stage9 CoreX 优化记录（H3-v2：Vision MHA 精度重建轮）

> 2026-09-29。执行协议：`/home/as/桌面/corex (3).txt` Stage9 部分（V2-A/V2-B 候选
> 阶梯 + H10/T10 模型级门 + 证据链要求）。历史证据索引：
> `results/corex_stage8_rebuild/STAGE8_EVIDENCE_INDEX.md`（Stage8 H2/H3）。
> 本轮全部证据：`results/corex_stage9_h3v2/01_evidence/H3V2_V2B_FAILURE_ANALYSIS.md`。

## 1. 目标与结论（先说结论）

**目标**：修复 H3-v1（Stage8 H2+H3）在 H10/T10 固定输入上的 correctness FAIL
（0.0283 > 0.01），方法 = 消除 vision MHA cuBLAS 分解中的两次 BF16 中间往返
（V2-A/V2-B 阶梯），使 vision 加速（kernel 级 23×）可用。

**结论：H3-v2 依然 FAIL（0.0186 > 0.01），且已证明为该输入下的本征极限 ——
不采用，Stage9 按 runbook §37 停止，正式最优版本保持 H2（329.37 ms，PASS）。**

关键数字：

| 项 | 数值 |
|---|---:|
| V2-B 模型级 max_abs（H10/T10 vs baseline golden） | **0.0185546875**（阈值 0.01） |
| V2-B vs H2 golden | 0.0166015625 |
| V2-B vs H3-v1 | 0.009765625（严格优于 v1 的 0.0283） |
| V2-B kernel 级逐层（真实捕获输入，54 层） | worst 7.812e-3（≈1 输出 ulp）/ cos 0.9999999986 |
| V2-B kernel 级加速（真实捕获输入） | 7.47 → 0.324 ms/层（23×，合计 202.3 → 8.9 ms） |
| kill-switch（独立进程）输出 vs baseline golden | **bitwise 0.0** |
| eager vs graph-replay V2-B 输出 | **bitwise 0.0** |
| 漂移链：首层输出 1 ulp → 次层输入 rel 漂移 | 1.8e-3（单层瞬时放大 ~206×） |
| 漂移链：平台区（26 层后 tower 输入漂移） | ~6.8e-2 rel → action 0.0186 |

## 2. 执行过程（按 runbook 阶梯，全部留档）

### 2.1 PHASE A–C：定位与仿真（未写生产代码先裁决）

1. **审计**（`01_evidence/H3_V1_ROOT_CAUSE_AUDIT.md`）：H3-v1 分解内的全部
   11 处 dtype 边界；候选误差源只有 2 个 —— logits 的 BF16 存储往返、probs 的
   BF16 存储往返（α=rsqrt 已是 FP32 host 标量、GEMM compute type 已是 FP32）。
2. **真实捕获**：probe wheel（H2 + dump，dump 位级验证通过 `probe_validation.json`）
   捕获 54 次 `mha_bf16` 调用 × 4 张量（Q/K/V/out，后 27 次 = 真实推理）。
3. **误差分解**（真实数据，`02_microprobe/H3_V1_ERROR_DECOMPOSITION.json`）：
   - v1 复现：worst 6.25e-2（cos 0.99993）—— 与 Stage8 一致；
   - **V2-A（仅 FP32 logits，probs 仍 BF16）：worst 6.25e-2 ≈ v1 → 证据推翻
     "logits 往返是主因" 的初始假设 → V2-A 直接拒绝（无需构建）**；
   - **V2-B（FP32 logits + FP32 probs）：worst 7.812e-3 ≈ 1 输出 ulp →
     主因 = probs 的 BF16 存储**。
4. **CoreX microprobe**（`02_microprobe/cublas_fp32_logits_probe.json`）：CoreX
   cuBLAS GEMM 组合支持矩阵 —— B（BF16×BF16→FP32）零成本支持；C（FP32×FP32→FP32）
   支持但 ~50% 慢；D/E（FP32×BF16 混合）不支持（status 15，无静默回退风险）。
   → V2-B 设计定案：GEMM 保持 BF16 输入 × FP32 计算/输出（组合 B），只在
   softmax 前后用 FP32 工作区（logits/probs 全 FP32）。

### 2.2 PHASE D：V2-B 实现 + 构建

- 新适配器 `apxinf_static_cublas_mha_bf16_v2b`（cublas_adapter.cu）：V→FP32
  转换 → scores GEMM 输出 FP32 logits → 自研 `mha_softmax_f32_kernel`
  （__expf/expf 实时开关）→ FP32 probs → AV GEMM（FP32×FP32→FP32）→ out FP32→BF16。
- `ffi/cublas.rs` extern；`attention.rs` `cublas_mha_bf16` helper + `mha_bf16`
  路由（kill-switch `APXINF_COREX_STATIC_ATTN=1`、tpb ≤ 1024、失败 static 回退）。
- Patch 326 行：`03_h3v2_source/v2b/h3v2b.patch`；wheel sha256
  `50896309c415…4fc8b`（`04_build/v2b/binary/` 归档）；构建 §18-clean。
- 真实数据 kernel A/B（`04_build/v2b/kernel_ab_real.json`）：23×，位级复现
  capture 段 bitwise 一致，cross 段 worst 7.812e-3 = 仿真预测值。

### 2.3 PHASE E：模型级 correctness —— FAIL 与机制定案

- H10/T10 固定输入：**max_abs 0.0185546875 > 0.01 → FAIL**（严格优于 v1 的
  0.0283203，但未达门）。
- 三步排除性检查（详见 `01_evidence/H3V2_V2B_FAILURE_ANALYSIS.md` §3）：
  1. **kill-switch 独立进程**：bitwise == baseline golden → wheel static 路径完好，
     误差纯粹来自 V2-B 路由。（进程内 kill-switch 检查无效：图回放缓存 capture
     时路由 —— 需独立进程才能重捕。）
  2. **eager vs graph-replay**（v2b_debug wheel）：bitwise 一致 → 无捕获伪影。
  3. **漂移链**（两套 54 调用捕获逐层对比）：首层输入位级一致、首层输出 1 ulp
     （8.9e-6 rel）→ **次层输入漂移 1.8e-3（单层瞬时放大 ~206×）**→ 平台区
     5-7e-2 → action 0.0186。v1 与 V2-B 误差同元素同方向（cos 0.97）、比值
     0.66 —— 同一响应平台上的量级差。
- **机制定案**：该 H10/T10 输入的 vision→action 通路对 vision attention 的
  任意非位级扰动有 ~200× 瞬时增益 + ~6e-2 平台。要过 0.01 门需要 vision MHA
  与 static 内核**位级一致**，与 cuBLAS 分解加速（FP32 累加顺序不同 → 舍入
  平局翻转 → 逐层 ≥1 ulp，max 度量无法连续降低）**互斥**。BF16 往返修复
  （v1 → V2-B）只能把误差从 0.0283 降到 0.0186，永远到不了 0.01 以下。

## 3. 本轮未执行项（gate 前提不满足）

- **PHASE F benchmark**：未跑。runbook §21/§22：correctness FAIL 的候选
  不得进入正式 benchmark 主表（kernel 级 23× 与模型级 ~193 ms 预测节省仅作
  技术参考，非正式数字）。
- **T49 / Smoke10 / Smoke50 / 500 episodes**：未跑（§28/§31：以 H10/T10 PASS
  为前提）。`08_benchmark_t49/run_t49.py` 等脚本已就绪但封存备用。
- **RP1**：未建立（§27：FAIL 禁止 validated 恢复点）。

## 4. 修改文件总表（本轮实际触碰，已全部恢复）

| 文件 | V2-B 修改 | 恢复状态 |
|---|---|---|
| `crates/apxinf-cuda/adapters/cublas_adapter.cu` | +`apxinf_static_cublas_mha_bf16_v2b`（FP32 工作区版） | ✔ 恢复 = H2 |
| `crates/apxinf-cuda/src/ffi/cublas.rs` | +extern v2b 声明 | ✔ 恢复 = H2 |
| `crates/apxinf-cuda/src/kernels/attention.rs` | +`cublas_mha_bf16` helper + `mha_bf16` 路由 | ✔ 恢复 = H2 |
| `crates/apxinf-model/Cargo.toml` | +example 声明（probe wheel 用） | ✔ 恢复 = H2 |
| `crates/apxinf-model/examples/pi05_stage9_mha_probe.rs` | 新建（probe/分解/K-A/B 驱动） | ✔ 已删除 |
| `attention.rs`（v2b_debug） | +env 门控 dump（判别实验用） | ✔ 恢复 = H2 |

## 5. 恢复方法（已执行 + 验证）

```bash
# RP0（H2 官方状态，自包含 bundle，sha256 全校验）
bash results/corex_stage9_h3v2/restore_points/restore_rp0_h2.sh   # DRY_RUN=1 先核对
# 恢复后 H2 sanity（fixed H10/T10 输入 vs H2 golden，期望 bit-exact）：
LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64 ApxInf-main/ApxInf-main/.venv/bin/python \
  results/corex_stage9_h3v2/restore_points/post_restore_h2_sanity.py
```

V2-B wheel（如需复查）：`results/corex_stage9_h3v2/04_build/v2b/binary/`
（sha256 `50896309c415a3d0c69de0015a7dc1973d9200ec5ab4d191915eeab249b4fc8b`）；
源码 patch：`results/corex_stage9_h3v2/03_h3v2_source/v2b/h3v2b.patch`；判别 build：
`results/corex_stage9_h3v2/03_h3v2_source/v2b_debug/v2b_debug.diff`。

## 6. 正式结论表（更新后）

| 配置 | L0 p50 | vs baseline | correctness | 有效性 |
|---|---:|---:|---|---|
| Baseline | 626.46 ms | 1.00× | golden 基准 | ✔ |
| **H2（正式最优，唯一 KEEP）** | **329.37 ms** | **1.90×（−47.44%）** | PASS（0.0039） | ✔ |
| H2+H3-v1（Stage8） | (135.10 ms) | (4.64×) | FAIL（0.0283） | ✗ INVALID |
| H2+H3-v2（本轮 V2-B） | （未跑正式 bench） | — | **FAIL（0.0186）** | ✗ INVALID |

MRC-V100（H2）vs Orin official：**≈1.99× PI0.5 推理延迟比**（Stage8 结论不变）。

## 7. 对后续工作的建议（信息性，非本轮执行）

1. **不要再用"消除 dtype 边界"的思路做 vision attention 加速**：BF16 往返已
   全部消除仍 FAIL；剩余误差是 FP32 累加顺序级（cuBLAS 调用参数无法消除），
   且该输入的放大平台把任何非位级实现都推到 0.01-0.03。
2. 若未来重开 vision 加速，唯一可行方向是 **位级复刻 static 内核的算术序并
   优化其调度**（非 GEMM 分解），或与需求方协商放宽 H10/T10 门（该门在此输入上
   的物理意义已是"位级一致"而非"数值等价"）。
3. H2 的 MQA cuBLAS 分解不在敏感通路上（LLM 侧扰动 ~3e-6 rel → 0.0039 端到端），
   稳定 PASS，与 Stage8 结论一致。

## 8. 本轮禁止事项遵守情况

未改 H/T/flow_steps/precision/views/batch/输入/noise/样本协议/GPU 功耗；
V2-A 未经构建即由真实数据仿真否决（未做无据构建）；V2-B 在 kernel 级验证通过后
才进入模型级门；FAIL 后未跑正式 benchmark/T49/smoke；未建 RP1；三项排除性检查
（kill-switch 独立进程 / eager-vs-replay / 漂移链）全部完成后才做 §37 停止决策；
停止后立即执行 RP0 恢复并做了恢复后 H2 sanity。
