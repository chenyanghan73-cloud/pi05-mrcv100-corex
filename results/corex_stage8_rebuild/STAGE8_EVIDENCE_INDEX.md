# STAGE8 EVIDENCE INDEX — 历史证据索引（重建唯一依据）

> 生成：2026-09-29（PHASE A，runbook `corex (3).txt` §6）
> 规则：**只能根据下列历史产物重建 H2/H3，不允许凭记忆重新实现。**
> 证据根目录：`/home/as/AsTestLog/han_afp/results/corex_stage8/`

## 1. 权威证据文件清单

| 证据 | 路径 | 作用 |
|---|---|---|
| 阶段日志（最权威） | `results/corex_stage8/00_PLAN.md` | 全部 KEEP/REVERT 决策 + 实现要点 |
| 最终报告 | `results/corex_stage8/final/STAGE8_FINAL_REPORT.md` | §3 优化内容、§7 变更文件清单、§6 构建/回滚命令 |
| 终端总结 | `results/corex_stage8/final/TERMINAL_SUMMARY.txt` | 最终数字汇总 |
| 决策 JSON | `results/corex_stage8/optimization_trials.json` | H2/H2+H3 KEEP、H1 REVERT + 全部数字 |
| A/B kernel 基准（H2） | `results/corex_stage8/profiles/h2_attn_ab.json` + `logs/h2_attn_ab.log` | MQA static vs cublas 计时 + 跨路径正确性 |
| A/B kernel 基准（H3） | `results/corex_stage8/profiles/h2h3_attn_ab.json` + `logs/h2h3_attn_ab.log` | MHA static vs cublas 计时 + 跨路径正确性 |
| H2 trial | `results/corex_stage8/trials/h2_cublas_mqa/h2_cublas_mqa.json` | H2 端到端数字 |
| H2+H3 trial | `results/corex_stage8/trials/h2h3_cublas_attn/h2h3_cublas_attn.json` | H2+H3 端到端数字 |
| 正式两轮 | `results/corex_stage8/trials/final_round1/`, `final_round2/` | H2+H3 正式复测 |
| 最终正确性 | `results/corex_stage8/final/final_correctness.json` | 阈值定义（cosine≥0.9999, max_abs≤0.01） |
| golden（H50 工况） | `results/corex_stage8/baseline/golden_correctness.npz` | sha256[:16]=a7835d873fc65ddd，bitwise 确定性 3 连跑 0.0 |
| **API 证据（关键）** | `ApxInf-main/ApxInf-main/crates/apxinf-model/examples/pi05_stage8_attn_bench.rs` | `mqa_bf16`/`mha_bf16` 精确调用方式 + env 开关 |
| API 证据（次要） | `ApxInf-main/ApxInf-main/crates/apxinf-model/examples/pi05_stage8_profile.rs` | 阶段剖析调用方式 |
| 历史试验脚本 | `results/corex_stage8/scripts/stage8_trial_bench.py` | Python 端 L0/L1/L2 + golden 对比方法 |
| 构建日志 | `results/corex_stage8/logs/build_*.txt` | 每阶段完整编译输出 |
| 优化前源码 tar | `results/corex_stage8/source_backup/pre_optimization_src_20260922_224112.tar.gz` | 全量 pristine 源码恢复点 |

## 2. 历史优化涉及文件（STAGE8_FINAL_REPORT.md §7）

**KEPT（H2+H3 最终保留面，后被还原 → 现需重建）：**

| 文件 | H2 | H3 | 变更内容 | 现状 |
|---|---|---|---|---|
| `crates/apxinf-cuda/adapters/cublas_adapter.cu` | — | ✔ | **新增** `apxinf_static_cublas_mha_bf16`（batched MHA 分解）；MQA 适配器 `apxinf_static_cublas_mqa_bf16` **本来就存在**（L91），只是对 CoreX 关闭 | 已还原至 baseline（无 mha 适配器） |
| `crates/apxinf-cuda/src/kernels/attention.rs` | ✔ | ✔ | `mqa_bf16`/`mha_bf16` 内 CoreX 路由：cublas 优先、keys/tokens ≤ 1024（kSoftmaxMaxCols）、失败自动回退 static、env 开关 `APXINF_COREX_STATIC_ATTN=1` | 已还原（`== .stage8.bak`） |
| `crates/apxinf-cuda/src/ffi/cublas.rs` | — | ✔ | **新增** extern 声明 `apxinf_static_cublas_mha_bf16` | 已还原（无该 extern；mqa extern 在 L124） |
| `crates/apxinf-model/Cargo.toml` | — | — | + 两条 example 条目 | **保留中**（diff 仅 2 条 example，非 wheel 面） |
| `crates/apxinf-model/examples/pi05_stage8_attn_bench.rs` | ✔ | ✔ | 新增 A/B 基准示例（不进 wheel） | **保留中** |
| `crates/apxinf-model/examples/pi05_stage8_profile.rs` | — | — | 新增阶段剖析示例（不进 wheel） | **保留中** |

**REVERTED（H1，永远不需要重建）：** `src/cublas.rs`、`src/kernels/gemm/bf16.rs`、`src/kernels/gemm/providers/mod.rs`、`src/tuning/db.rs` —— 4 文件与 `.stage8.bak` 逐字节一致（2026-09-29 cmp 复核通过）。

**Baseline 状态复核（2026-09-29）：** 8 个 `.stage8.bak` 与当前源码 cmp：7 个 IDENTICAL；仅 `Cargo.toml` DIFFERS（差异 = 上述 2 条 example 条目，属预期保留）。

## 3. 历史修改内容（00_PLAN.md Phase 3 / STAGE8_FINAL_REPORT.md §3）

### H2 — MQA → cuBLAS（语言 prefix + action expert）
- 位置：`kernels/attention.rs::mqa_bf16`（现 L1527）
- 机制：CoreX 路由 → **现有** 适配器 `apxinf_static_cublas_mqa_bf16`（cublas_adapter.cu L91；scores GEMM + softmax + AV GEMM）
- 门限：keys ≤ 1024（`kSoftmaxMaxCols`）；任何失败 → static 回退
- env kill-switch：`APXINF_COREX_STATIC_ATTN=1` 恢复 static 内核
- 未改 static 内核本身；PI0.5 数据流不动
- 数学等价：同一 QK^T·softmax·V，同 BF16 操作数、同 FP32 GEMM compute type，仅换执行库

### H3 — Vision MHA → batched cuBLAS（vision tower）
- 位置：`cublas_adapter.cu` 新增 `apxinf_static_cublas_mha_bf16` + `ffi/cublas.rs` extern + `attention.rs::mha_bf16`（现 L1633）路由
- 机制：per-view、head-batched `cublasGemmStridedBatchedEx`（scores + AV 两个 GEMM）+ 现有 row softmax kernel
- 布局（00_PLAN.md 原文）：view 内 stride 均匀 —— `ld = heads*head_dim`，head stride = `head_dim`
- 门限：tokens ≤ 1024；同 env kill-switch；static 回退
- 视觉形状（attn_bench 证据）：2 views × 256 tokens、16 heads、head_dim 72，Q/K/V `[total=512, heads, hd]`，`tpb=256`

### API 签名（pi05_stage8_attn_bench.rs，逐字证据）
```rust
use apxinf_cuda::{kernels::attention::{mha_bf16, mqa_bf16}, CudaBackend};
// MQA: q=[qt,heads,hd], k=[kt,hd], v=[kt,hd], 返回 out；H50 工况:
//   prefix  (712, 712, 8, 256)   denoise (50, 762, 8, 256)
let out = mqa_bf16(ctx, &q, &k, &v, kt)?;
// MHA: q=k=v=[total,heads,hd], tpb=tokens_per_batch:
//   vision_mha (tpb=256, batches=2, heads=16, hd=72)
let out = mha_bf16(ctx, &q, &k, &v, tpb)?;
// 强制 static: std::env::set_var("APXINF_COREX_STATIC_ATTN", "1");
// 恢复 cublas: std::env::remove_var("APXINF_COREX_STATIC_ATTN");
```

## 4. 历史测试命令（00_PLAN.md §0 / STAGE8_FINAL_REPORT.md §6）

```bash
# wheel 构建（repo root = /home/as/AsTestLog/han_afp/ApxInf-main/ApxInf-main）
cd crates/apxinf-py && \
VIRTUAL_ENV=$PWD/../../.venv PATH=$PWD/../../.venv/bin:$PATH \
RUSTFLAGS='-L /usr/local/corex-4.4.0/lib64' \
LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64 \
maturin develop --release --features extension-module,cuda,corex

# 示例构建（kernel A/B 用）
RUSTFLAGS='-L /usr/local/corex-4.4.0/lib64' cargo build --release \
    --features cuda,corex -p apxinf-model --example pi05_stage8_attn_bench

# 运行
LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64 .venv/bin/python <script>
```

## 5. 历史 H2 数字（H=50/T=200 工况，仅 sanity reference，禁止用于预测 H10）

| 层 | baseline p50 | H2 p50 | delta |
|---|---:|---:|---:|
| L0_model | 955.76 | **342.18** | −64.2% |
| L1_rust | 954.47 | 340.63 | −64.3% |
| L2_python_api | 954.69 | 340.85 | −64.3% |

正确性 vs golden：cosine 0.9999959、max_abs 0.00390625、finite ✓
A/B kernel：prefix MQA static 16.403 → cublas 0.349 ms（46.9×）；denoise MQA 1.986 → 0.143 ms（13.9×）；跨路径 cosine 0.999997 / max_abs 1.5e-5

## 6. 历史 H2+H3 数字（H=50/T=200 工况，sanity reference）

| 层 | baseline p50 | H2+H3 p50 | delta |
|---|---:|---:|---:|
| L0_model | 955.76 | **147.42**（正式轮 146.74/147.12） | −84.6%（6.48×） |
| L1_rust | 954.47 | 145.45 | −84.8% |
| L2_python_api | 954.69 | 147.48 | −84.6% |

A/B kernel：vision MHA static 7.495 → cublas 0.254 ms（29.5×），跨路径 cosine 0.999998 / max_abs 3.05e-5

## 7. 历史 correctness 证据与阈值（禁止放宽）

- 包络（final_correctness.json 原文）：`cosine ≥ 0.9999` 且 `max_abs ≤ 0.01` 且 `finite`
- 历史全部 PASS 值：cosine 0.9999959–0.9999965，max_abs 0.00390625
- 结论：历史证据支持 **tolerance**（非 bitwise exact）——重建 H2/H2+H3 沿用同包络
- 误差来源（报告原文）：attention logits 两次额外 BF16 往返，与工作负载本身同精度级别
- H50 golden：`baseline/golden_correctness.npz`（a7835d873fc65ddd，3 连跑 bitwise 0.0）
- **H10 golden（本轮用）**：`results/perf_fair_compare/baseline_output_h10_t10.npz` + `fixed_input/fixed_inputs_h10_t10.npz`（已冻结，见 manifest）

## 8. 与本轮 H10/T10 的关系

- 旧数字全部来自 H=50/T=200 工况 —— **只能做 sanity reference**
- 本轮（runbook corex (3).txt）协议：BF16/H10/T10/views2/224×224/flow10/warmup10/samples30/solo
- 共同输入：`fixed_inputs_h10_t10.npz`（禁止重新生成）
- 正式脚本：`scripts/perf_fair_bench.py --group h2` → `h2h3`，自动与 baseline golden 比对（max_abs ≤ 0.01 且 cosine ≥ 0.9999，与历史包络一致）
