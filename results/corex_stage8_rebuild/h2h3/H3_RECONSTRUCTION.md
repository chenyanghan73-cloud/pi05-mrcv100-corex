# H3 RECONSTRUCTION — Vision MHA → batched cuBLAS（PHASE D 方案，先于任何源码修改）

> runbook `corex (3).txt` §20。建立在**已验证 H2** 之上。仅依据 `STAGE8_EVIDENCE_INDEX.md` 历史证据。

## 1. 修改文件（3 个）

| 文件 | 修改 |
|---|---|
| `crates/apxinf-cuda/adapters/cublas_adapter.cu` | **新增** `extern "C" int apxinf_static_cublas_mha_bf16(...)` + 私有 thread_local workspace（镜像 MQA 适配器结构） |
| `crates/apxinf-cuda/src/ffi/cublas.rs` | **新增** extern 声明（与 mqa_bf16 声明同风格） |
| `crates/apxinf-cuda/src/kernels/attention.rs` | 新增 helper `cublas_mha_bf16`（cfg 同 H2 放宽）+ `mha_bf16` 内 CoreX 路由块（同 H2 模式） |

依据：STAGE8_FINAL_REPORT.md §3/§7 —— "New adapter fn `apxinf_static_cublas_mha_bf16` in `cublas_adapter.cu` (per-view head-batched `cublasGemmStridedBatchedEx` scores/AV GEMMs + shared row softmax; strides uniform within a view: ld = heads*head_dim, head stride = head_dim)" + "`ffi/cublas.rs` declaration; `mha_bf16` corex routing (tokens ≤ 1024, same env kill-switch `APXINF_COREX_STATIC_ATTN`, static fallback)"。

## 2. 布局推导（证据 → 具体实现）

输入 Q/K/V：`[total, heads, head_dim]` 连续 BF16（attn_bench 证据：total=512=2 views×256, heads=16, hd=72；`tpb=256`）。
元素 (t, h, d) 偏移 `t*(heads*head_dim) + h*head_dim + d` → **行跨 ld = heads*head_dim，head 跨 = head_dim**（与证据原文一致）。

对每个 view（batches 次循环，view 内 stride 均匀）：
1. **scores（head-batched）**：`cublasGemmStridedBatchedEx(OP_T, OP_N, m=tpb, n=tpb, k=hd, α=rsqrt(hd))`
   - A=K_view（col-major [hd,tpb]，lda=ld，strideA=head_dim）
   - B=Q_view（col-major [hd,tpb]，ldb=ld，strideB=head_dim）
   - C=logits 块（col-major [tpb,tpb]，ldc=tpb，strideC=tpb*tpb，batchCount=heads）
   - 行主视角 = S[query,key]·scale，块 (v,h) 位于 `(v*heads+h)*tpb*tpb`
2. **shared row softmax**（一次 launch，全部 view/head/token 行）：
   `softmax_scalar_bf16_kernel<<<batches*heads*tpb, 32, 0, stream>>>(logits, batches*heads*tpb, tpb)` —— 复用 MQA 适配器所用的同一 kernel（cublas_adapter.cu L119）
3. **AV（head-batched）**：`cublasGemmStridedBatchedEx(OP_N, OP_N, m=hd, n=tpb, k=tpb, α=1)`
   - A=V_view（col-major [hd,tpb]，lda=ld，strideA=head_dim）
   - B=logits 块（col-major [tpb,tpb]，ldb=tpb，strideB=tpb*tpb）
   - C=output（col-major [hd,tpb]，ldc=ld，strideC=head_dim）→ 行主 [tpb,hd] 落回 `[total,heads,hd]` 原布局

GEMM 映射与既有 MQA 适配器（cublas_adapter.cu L111–133）完全同族：OP_T/OP_N 组合、α=rsqrt(hd) 进 scores、β=0、`APXINF_CUBLAS_GEMM_COMPUTE_TYPE`（CoreX=CUDA_R_32F）、`CUBLAS_GEMM_DEFAULT`。

## 3. 新适配器签名（镜像 static MHA，ffi/custom.rs L804）

```c
extern "C" int apxinf_static_cublas_mha_bf16(
    const void* q, const void* k, const void* v, void* output,
    int tokens_per_batch, int batches, int heads, int head_dim,
    cudaStream_t stream);
```

校验（失败返回 CUBLAS_STATUS_INVALID_VALUE，Rust 侧回退 static）：
空指针 / `tokens_per_batch <= 0` / `tokens_per_batch > kSoftmaxMaxCols(1024)` / `batches <= 0` / `heads <= 0` / `head_dim <= 0`。
workspace：thread_local `g_mha_blas` handle + `g_mha_logits` 缓冲（首次调用分配，之后复用；镜像 `initialize_mqa` 模式；logits 字节 = batches·heads·tpb²·2）。

## 4. Rust 侧

- `ffi/cublas.rs`：extern 块内加声明（返回 cublasStatus_t，参数同上）。
- `attention.rs` helper `cublas_mha_bf16`（`#[cfg(any(apxinf_cutlass_fmha, feature = "corex"))]`）：output_buffer → unsafe ffi 调用（tpb, shape[0]/tpb, shape[1], shape[2], stream）→ check_cublas → make_gpu_tensor。与 `cublas_mqa_bf16` 逐行同构。
- `mha_bf16` 路由（插在 cutlass 块之后、static 回退之前）：
```rust
#[cfg(feature = "corex")]
{
    // Stage8 H3 (reconstructed per results/corex_stage8 evidence): ...
    let force_static = std::env::var("APXINF_COREX_STATIC_ATTN")
        .map(|v| v == "1").unwrap_or(false);
    if !force_static && tokens_per_batch <= 1024 {
        if let Ok(output) = cublas_mha_bf16(ctx, q, k, v, tokens_per_batch) {
            return Ok(output);
        }
    }
}
```

## 5. 为什么数学等价

- 同一 softmax kernel（与 static 路径同族，custom/attention.cuh L869）
- 同 QK^T·softmax·V、同 BF16 操作数、同 FP32 compute（α=rsqrt(hd) 进 GEMM，与 MQA 适配器一致）
- 历史跨路径 A/B（h2h3_attn_ab.json）：vision MHA static 7.495 → cublas 0.254 ms（29.5×），cosine 0.9999983 / max_abs 3.05e-5
- 历史端到端（H50 H2+H3）：cosine 0.9999965 / max_abs 0.00390625（包络 PASS）

## 6. 门限 / 回退 / 开关

同 H2：tokens ≤ 1024（kSoftmaxMaxCols）；helper Err → 落到下方 `apxinf_static_mha_bf16` static 路径；`APXINF_COREX_STATIC_ATTN=1` kill-switch；`cfg!(feature = "corex")` 门控；static 内核与 PI0.5 数据流不动。

## 7. 预期影响面

vision tower MHA（与 H 无关：2×256 tokens/16 heads/72 hd）。旧 H50 数字仅 sanity reference（7.495→0.254 ms kernel 级；端到端 342.18→147.42）。H10 实际值以 `--group h2h3` benchmark 为准。
