# PI0.5 Stage8 CoreX 优化记录（H2/H3 重建轮）

> 2026-09-29。执行协议：`/home/as/桌面/corex (3).txt`。历史证据索引：
> `results/corex_stage8_rebuild/STAGE8_EVIDENCE_INDEX.md`（重建唯一依据，未凭记忆实现）。

## 1. H2 做了什么（KEEP，PASS）

**MQA attention → cuBLAS 分解**（语言 prefix + action expert denoise 循环）。

- 现状（baseline）：`mqa_bf16` 在 CoreX 构建下走串行 static 内核
  `apxinf_static_mqa_bf16`（per-(token,head) 串行 key 循环，H50 实测 prefix 16.4 ms/次）；
  既有的 cuBLAS 分解 helper `cublas_mqa_bf16` 被 `#[cfg(apxinf_cutlass_fmha)]` 门控，
  CoreX 下不存在。
- 修改：helper cfg 放宽为 `any(apxinf_cutlass_fmha, feature = "corex")`；`mqa_bf16` 内新增
  CoreX 路由块（cublas 优先，keys ≤ 1024 = kSoftmaxMaxCols，失败回退 static，
  env kill-switch `APXINF_COREX_STATIC_ATTN=1`）。
- 适配器 `apxinf_static_cublas_mqa_bf16`（cublas_adapter.cu，**未改动**，本来就在 CoreX
  构建中编译）：scores GemmEx(α=rsqrt(hd)) → `softmax_scalar_bf16_kernel` → AV GemmEx。
- **文件**：仅 `crates/apxinf-cuda/src/kernels/attention.rs`（2 处，+18 行）。
  Patch：`results/corex_stage8_rebuild/h2/source_diff/h2.patch`。

## 2. H3 做了什么（重建完成，correctness FAIL → 不采用）

**Vision MHA → batched cuBLAS 分解**（vision tower）。

- 新适配器 `apxinf_static_cublas_mha_bf16`（cublas_adapter.cu 新增，~100 行）：
  per-view 循环 × head-batched `cublasGemmStridedBatchedEx`（scores + AV 两个 GEMM，
  batchCount=heads，ld = heads*head_dim，head stride = head_dim）+ 一次共享
  `softmax_scalar_bf16_kernel` launch（rows = batches·heads·tpb）。
- `ffi/cublas.rs` 新增 extern 声明；`attention.rs` 新增 `cublas_mha_bf16` helper +
  `mha_bf16` CoreX 路由（tpb ≤ 1024，同 kill-switch，static 回退）。
- **文件**：`cublas_adapter.cu`、`ffi/cublas.rs`、`kernels/attention.rs`。
  Patch：`results/corex_stage8_rebuild/h2h3/source_diff/h3.patch`（3 文件，198 行 diff）。

## 3. 为什么数学等价

两组优化都不改 attention 数学（QK^T·softmax·V）、不改操作数 dtype（BF16）、不改 GEMM
compute type（FP32，CoreX 变体 `APXINF_CUBLAS_GEMM_COMPUTE_TYPE=CUDA_R_32F`）、不改
softmax kernel（`softmax_scalar_bf16_kernel` 与 static 路径同族）——只是把串行 static
内核换成 vendor 库 GEMM 调用。唯一数值差异 = attention logits 的两次额外 BF16 往返
（历史报告原文已文档化）。

Kernel 级跨路径证据（本轮实测 = 历史值）：

| kernel | static | cublas | speedup | max_abs | cosine |
|---|---:|---:|---:|---:|---:|
| prefix MQA (712×8×256) | 16.390 ms | 0.327 ms | 50.2× | 1.526e-5 | 0.999997 |
| denoise MQA (50×8×256) | 1.947 ms | 0.128 ms | 15.2× | 1.526e-5 | 0.999997 |
| vision MHA (2×256,16,72) | 7.496 ms | 0.254 ms | 29.5× | 3.052e-5 | 0.999998 |

（历史 `h2h3_attn_ab.json`：0.331/0.125/0.254 ms，1.526e-5/3.05e-5 —— 逐位一致。）

## 4. 性能结果（H10/T10 正式协议）

| 配置 | L0 p50 | vs baseline | correctness |
|---|---:|---:|---|
| Baseline | 626.68 ms | 1.00× | golden 基准 |
| **H2（有效最优）** | **329.37 ms** | **1.90×（−47.44%）** | PASS（0.0039 / 0.9999974） |
| H2+H3 | 135.10 ms | 4.64×（−78.44%） | **FAIL**（0.0283 > 0.01）→ 不采用 |

## 5. 正确性结果（H2+H3 FAIL 的完整解释）

- H2 端到端 vs baseline golden：max_abs 0.00390625、cosine 0.9999974 —— 与历史 H2
  （H50 输入）完全相同的包络值，PASS。
- H2+H3 端到端：max_abs 0.0283203（FAIL，阈值 0.01）、cosine 0.9999122（PASS）。
- 调查三步（全部留档 `h2h3/correctness/`）：
  1. kernel 级 A/B 与历史逐位一致 → 重建无误；
  2. kill-switch `APXINF_COREX_STATIC_ATTN=1` 下与 baseline golden **bitwise 0.0**
     → static 路径未触碰，唯一差异源 = attention 分解；
  3. h2h3−h2 ≈ h2h3−baseline（0.0264 ≈ 0.0283）→ 超额误差全部来自 vision 分解。
- 根因：BF16 logits 往返误差（kernel 级 3.05e-5，与历史相同）在 **H10/T10 固定输入**
  的网络轨迹上被放大至 0.0283（历史 H50/T200 输入上仅 0.0039）。历史包络按
  runbook §15 不得放宽 → H2+H3 INVALID。
- 修复方向（属**新优化**，需另行授权）：vision MHA 分解改用 FP32 logits 工作区，
  消除 BF16 往返。

## 6. 修改文件总表

| 文件 | H2 | H3 | 内容 |
|---|---|---|---|
| `crates/apxinf-cuda/src/kernels/attention.rs` | ✔ | ✔ | `cublas_mqa_bf16`/`cublas_mha_bf16` helper cfg 放宽；`mqa_bf16`/`mha_bf16` CoreX 路由（cublas 优先 / ≤1024 / static 回退 / env 开关） |
| `crates/apxinf-cuda/adapters/cublas_adapter.cu` | — | ✔ | 新增 `apxinf_static_cublas_mha_bf16`（batched GEMM 分解 + 共享 softmax）+ MHA 私有 workspace |
| `crates/apxinf-cuda/src/ffi/cublas.rs` | — | ✔ | 新增 extern `apxinf_static_cublas_mha_bf16` |

H1（algo sweep）历史已 REVERT，本轮未触碰（4 文件与 `.stage8.bak` 逐字节一致已复核）。

## 7. 恢复方法

```bash
# 回 baseline（Restore Point A）
results/corex_stage8_rebuild/restore_baseline.sh --dry-run   # 先核对
results/corex_stage8_rebuild/restore_baseline.sh             # 恢复源码 + baseline wheel（sha256 校验）

# 回 H2（Restore Point B）
cp results/corex_stage8_rebuild/h2/source_diff/post_h2/ApxInf-main/ApxInf-main/crates/apxinf-cuda/src/kernels/attention.rs \
   ApxInf-main/ApxInf-main/crates/apxinf-cuda/src/kernels/attention.rs
cp results/corex_stage8_rebuild/h2/build/apxinf_py_h2.cpython-312-aarch64-linux-gnu.so \
   ApxInf-main/ApxInf-main/.venv/lib/python3.12/site-packages/apxinf_py/apxinf_py.cpython-312-aarch64-linux-gnu.so

# 运行时开关（无需重编译）
APXINF_COREX_STATIC_ATTN=1   # 强制 static attention（已验证 bitwise 还原 baseline）
```

构建命令（wheel）：
```bash
cd ApxInf-main/ApxInf-main/crates/apxinf-py && \
VIRTUAL_ENV=$PWD/../../.venv PATH=$PWD/../../.venv/bin:$PATH \
RUSTFLAGS='-L /usr/local/corex-4.4.0/lib64' LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64 \
maturin develop --release --features extension-module,cuda,corex
```

## 8. 本轮禁止事项遵守情况

未改 H/T/flow_steps/precision/views/batch/输入/noise/样本协议/GPU 功耗；未跳过
correctness；H2 未验证前未动 H3；H2+H3 FAIL 后立即停止（§28），未做任何“试试看”。
