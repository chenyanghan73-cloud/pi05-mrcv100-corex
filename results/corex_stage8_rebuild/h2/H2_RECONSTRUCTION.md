# H2 RECONSTRUCTION — MQA → cuBLAS（PHASE B 方案，先于任何源码修改）

> runbook `corex (3).txt` §12。本文件在修改前写就；仅依据 `STAGE8_EVIDENCE_INDEX.md` 所列历史证据。

## 1. 修改文件 / 函数

**唯一文件**：`crates/apxinf-cuda/src/kernels/attention.rs`

| # | 位置 | 修改 |
|---|---|---|
| 1 | `fn cublas_mqa_bf16`（现 L1495–1525） | cfg 从 `#[cfg(apxinf_cutlass_fmha)]` 放宽为 `#[cfg(any(apxinf_cutlass_fmha, feature = "corex"))]` —— 使既有 helper 在 CoreX 构建下编译 |
| 2 | `pub fn mqa_bf16`（现 L1527–1589） | 在 `#[cfg(apxinf_cutlass_fmha)]` 块（L1561–1564）之后、static 回退（L1565–1588）之前插入 `#[cfg(feature = "corex")]` 路由块 |

**不改**：`cublas_adapter.cu`（适配器 `apxinf_static_cublas_mqa_bf16` 已存在于 L91–134 且已随 CoreX 构建编译进当前 wheel —— readelf 已见符号）、`ffi/cublas.rs`（extern 已存在 L124–134）、static 内核、PI0.5 数据流。
依据：STAGE8_FINAL_REPORT.md §7 变更清单 —— H2 列仅 attention.rs；§3 “MQA adapter was already present but gated off for CoreX”。

## 2. 修改前逻辑（现状，2026-09-29 实读）

`mqa_bf16(ctx, q[qt,heads,hd], k[kt,hd], v[kt,hd], key_tokens)`：
1. 形状/dtype 校验（BF16、q 3 维、k ≥2 维、k 末维 == q head_dim、key_tokens ≤ k.numel()/hd）
2. `#[cfg(apxinf_fa2_sm80)]` FA2 路径 —— CoreX 构建未启用
3. `#[cfg(apxinf_cutlass_fmha)]` → `cublas_mqa_bf16`（调 `ffi::apxinf_static_cublas_mqa_bf16`）—— **CoreX 构建未启用（这就是被 gate 掉的 cuBLAS 路径）**
4. `#[cfg(all(not(fa2), not(cutlass)))]` static 内核 `ffi::apxinf_static_mqa_bf16` —— **CoreX 实际走这里**（串行 per-(token,head) key 循环，H50 实测 prefix 16.4 ms）

helper `cublas_mqa_bf16`（L1495）：`output_buffer` 分配输出 → unsafe 调 `ffi::apxinf_static_cublas_mqa_bf16(q,k,v,out, qt,kt,heads,hd, stream)` → `check_cublas` → `make_gpu_tensor`。

## 3. 修改后逻辑（重建）

在步骤 3 与 4 之间插入 CoreX 路由（新增代码块）：

```rust
#[cfg(feature = "corex")]
{
    // Stage8 H2 (reconstructed per results/corex_stage8 evidence):
    // route CoreX MQA attention through the cuBLAS-decomposed adapter
    // (scores GEMM + row softmax + AV GEMM — same attention math via
    // vendor GEMMs). Keys are limited to kSoftmaxMaxCols (1024,
    // kernels/custom/attention.cuh); any failure falls back to the
    // original static kernel below. Env kill-switch
    // APXINF_COREX_STATIC_ATTN=1 restores the static path.
    let force_static =
        std::env::var("APXINF_COREX_STATIC_ATTN").map(|v| v == "1").unwrap_or(false);
    if !force_static && key_tokens <= 1024 {
        if let Ok(output) = cublas_mqa_bf16(ctx, q, k, v, key_tokens) {
            return Ok(output);
        }
    }
}
```

## 4. 为什么数学等价（证据）

- 适配器 `apxinf_static_cublas_mqa_bf16`（cublas_adapter.cu L91–134，未改动）内部就是：
  1. scores = cublasGemmEx(K^T·Q^T) 带 α=rsqrt(head_dim)（与 static 内核同尺度）
  2. `softmax_scalar_bf16_kernel`（每 row softmax，与 static 路径同族 kernel，custom/attention.cuh）
  3. AV = cublasGemmEx(P·V)
- 同 BF16 操作数 dtype、同 FP32 compute（`APXINF_CUBLAS_GEMM_COMPUTE_TYPE`：CoreX 下为 `CUDA_R_32F`，即 cublasGemmEx 末参为 cudaDataType 的 CoreX 变体）
- 历史跨路径 A/B（h2_attn_ab.json）：prefix cosine 0.9999966 / max_abs 1.5e-5；denoise cosine 0.9999966 / max_abs 1.5e-5 —— 与 static 路径同精度级别
- 历史端到端（H50）：cosine 0.9999959 / max_abs 0.00390625，包络 PASS（≤0.01 / ≥0.9999）

## 5. 门限 / 回退 / 开关（全部来自历史证据）

| 机制 | 值 | 证据 |
|---|---|---|
| key 上限 | `key_tokens <= 1024`（kSoftmaxMaxCols） | 00_PLAN Phase 3、attention.cuh:823、适配器自身校验 L97 |
| 失败回退 | helper 返回 Err → 落到下方 static 路径（不向上传播） | “static fallback on any failure”（00_PLAN L160） |
| env kill-switch | `APXINF_COREX_STATIC_ATTN=1` → 直接走 static | 00_PLAN L154-155、attn_bench.rs L59/L77 |
| 门控 | `cfg!(feature = "corex")`（apxinf-cuda Cargo.toml 有 `corex = []` feature；build.rs `CARGO_FEATURE_COREX` 分支） | build.rs L133-136、Cargo.toml features |

## 6. 预期影响面（H10/T10）

- 受影响调用：语言 prefix MQA + denoise 循环 MQA（action expert）
- vision MHA 不受 H2 影响（那是 H3）
- 旧 H50 数字仅 sanity reference（prefix 16.40→0.349 ms；denoise 1.99→0.143 ms；端到端 955.76→342.18 ms）；H10 实际值以本轮 benchmark 为准
