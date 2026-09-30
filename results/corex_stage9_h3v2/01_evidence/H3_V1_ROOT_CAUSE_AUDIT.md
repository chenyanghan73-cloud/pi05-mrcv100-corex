# H3-v1 ROOT CAUSE AUDIT — Vision MHA batched cuBLAS 数值精度链审查（runbook §11）

> Stage9 PHASE B。先于任何 H3-v2 源码修改完成。全部结论仅依据封存证据：
> `results/corex_stage8_rebuild/h2h3/source_diff/h3.patch`（198 行 diff，3 文件）、
> `h2h3/correctness/h2h3_vs_baseline.json`、`h2h3/build/attn_bench_run.json`、
> `h2h3/H3_RECONSTRUCTION.md`、`STAGE8_EVIDENCE_INDEX.md`，以及两个内核源文件
> （`adapters/cublas_adapter.cu` baseline = efe23b89…、`kernels/custom/attention.cuh`）。
> 逐字引用 h3.patch 的适配器实现（post_h3 快照），非凭记忆。

## 0. 结论摘要

H3-v1 在 **完全相同的数学**（QK^T·softmax·V、同 BF16 操作数、同 FP32 GEMM compute
type）下，与 static 路径相比多了 **两次 BF16 中间量化**：

```text
static 路径（baseline attention）:
  BF16 Q/K/V 载入 → 全程 FP32（dot / scale / softmax / AV 累加）
  → 仅输出存储时 1 次 BF16 舍入

H3-v1 路径（cublas 分解）:
  BF16 Q/K → cublasGemmStridedBatchedEx（FP32 累加，α=rsqrt(hd)）
  → ① logits 以 BF16 存储（round-trip #1，本次审计定位的主误差边界）
  → softmax_scalar_bf16_kernel（FP32 内部，__expf）
  → ② probabilities 以 BF16 存储（round-trip #2）
  → AV GemmStridedBatchedEx（BF16 P × BF16 V，FP32 累加）
  → ③ 输出 BF16 存储（与 static 相同，非额外）
```

端到端证据链（h2h3_vs_baseline.json 原文）：
- kernel 级（随机数据 A/B）：vision_mha cross-path max_abs **3.052e-5**、cosine 0.999998
- kill-switch 端到端：bitwise **0.0**（static 路径未被触碰——wheel 内唯一数值差异就是 cuBLAS 分解）
- H10/T10 端到端：vs baseline **max_abs 0.0283**、vs H2 **0.0264**（cosine 0.99991）
- H50/T200 历史端到端：max_abs 0.0039（PASS）——**包络不迁移到 H10 输入轨迹**

即：kernel 级 ~3e-5 的小扰动在真实 H10 轨迹下被 vision tower + LLM 放大 ~900×，
超出 0.01 阈值 → INVALID。放大本身是网络性质，不可修改；可修改的是扰动源。

## 1. 十一个 dtype 问题（逐边界，证据 = h3.patch 适配器代码 + attention.cuh 内核）

### Q1. Q/K/V 输入 dtype？
**BF16。** Rust 侧 `mha_bf16` 入口校验 `tensor.dtype() != DType::BF16` 即报错；
适配器 `static_cast<const __nv_bfloat16*>(q/k/v)`。形状 `[total=512, heads=16, hd=72]`
（2 views × 256 tokens）。与 static 路径输入逐位相同（kill-switch 实测 bitwise 0.0）。

### Q2. QK^T GEMM 输入 dtype？
**BF16。** scores GEMM：`A = k_view`（CUDA_R_16BF, lda=ld=heads*head_dim, strideA=head_dim）、
`B = q_view`（CUDA_R_16BF, ldb=ld, strideB=head_dim）、`OP_T, OP_N, m=n=tpb=256, k=hd=72`、
batchCount=heads=16，per-view 循环 batches=2。

### Q3. QK^T accumulation dtype？
**FP32。** compute type = `APXINF_CUBLAS_GEMM_COMPUTE_TYPE`；CoreX 构建下为
`CUDA_R_32F`（cublas_adapter.cu L12-17，CoreX CUDA 10.2 变体：末参为 cudaDataType）。

### Q4. logits 输出 dtype？
**BF16 —— round-trip #1。** `C = logits_view, CUDA_R_16BF, ldc=tpb, strideC=tpb²`。
GEMM 的 FP32 累加结果（含 α 缩放）在存储时被截断为 BF16（8 位尾数，相对 2^-8）。
**这是 static 路径不存在的量化**：static 内核的 logits 全程驻留 shared memory `float* scores`。

### Q5. scale 在哪里执行？
**在 scores GEMM epilogue 内、FP32 域中**：`α = rsqrtf((float)head_dim)`（FP32 指针传入），
乘在 FP32 累加结果上、**先于** BF16 存储。无独立 scale 步骤；因此 scale 后的 logits
直接承受 Q4 的 BF16 量化。static 路径等价：`scores[token] = total * scale`（FP32）。

### Q6. softmax 输入 dtype？
**BF16。** `softmax_scalar_bf16_kernel<<<batches*heads*tpb, 32>>>(logits, rows, tpb)`
读取的是 Q4 存储后的 BF16 logits（一次 launch 覆盖全部 view/head/token 行，warp-per-row）。

### Q7. softmax accumulation dtype？
**FP32。** 内核内部：`__bfloat162float` 载入到 `float values[kSoftmaxIterations]`
寄存器数组 → `warp_max`（FP32）→ `__expf`（FP32 fast-math exp）→ `warp_sum_all`
（FP32）→ `inverse = 1.0f/sum`。注意：static 内核用的是 `expf`（精确版）而非
`__expf`（快速版）——这是一个**次阶差异**（~1e-7 量级），远小于 BF16 量化（4e-3），
单独不构成误差主因，但记录在案。

### Q8. probabilities 输出 dtype？
**BF16 —— round-trip #2。** `source[col] = __float2bfloat16(values[iteration] * inverse)`
（in-place 写回 logits 缓冲）。FP32 概率被截断为 BF16 后才进入 AV GEMM。
static 路径的 probabilities 全程 FP32（shared scores 数组），直接进 AV 累加。

### Q9. AV GEMM 输入 dtype？
**BF16。** `A = v_view`（CUDA_R_16BF, lda=ld, strideA=head_dim）、
`B = logits`（概率，CUDA_R_16BF, ldb=tpb, strideB=tpb²）、`OP_N, OP_N,
m=hd=72, n=tpb=256, k=tpb=256`、α=1.0f、β=0。

### Q10. AV accumulation dtype？
**FP32。** 同 Q3 compute type；C=output（BF16, ldc=ld, strideC=head_dim）。

### Q11. 哪一次 BF16 round-trip 造成主要误差？
**判定：边界 Q4（logits 的 BF16 存储）为首要嫌疑，Q8（概率存储）为次要。**
机理分析（待 §12 用真实数据定量证实）：

| 边界 | 数值范围 | BF16 绝对量化步长 | 对后续的影响 |
|---|---|---|---|
| Q4 logits | 视觉真实 logits 可达 \|x\|≈8~32 | 0.03125~0.125 | softmax 对 logit 差敏感：Δlogit 直接进入指数，Δp/p ≈ Δlogit（大 logit 行可达数 % 概率扰动） |
| Q8 probs | p ∈ [0,1] | ≤0.00195（p<0.25 区） | ≤0.2~0.4% 相对扰动 |
| 输出存储 | 输出幅度 | 1 ulp | static 路径同样存在，非额外 |

即：logits 幅度大 → 同样 8 位尾数下绝对误差大 → exp 放大 → 概率扰动 >> 概率自身
量化。历史随机数据 A/B（3.05e-5）低估了真实数据误差：随机数据 logits 弥散且幅度小，
BF16 量化影响弱；真实视觉数据存在 sharp attention 行。

## 2. static 路径精度链（对照基准，mha_bf16_kernel，attention.cuh L1078）

- QK dot：FP32 寄存器 + `warp_sum`（FP32）→ logits 驻留 `__shared__ float scores[]`
- scale：`scores[token] = total * scale`（FP32）
- softmax：全程 FP32（`expf` 精确版、FP32 max/sum/divide）
- AV：`accumulator += scores[token] * __bfloat162float(value[tid])`（FP32 概率 ×
  去量化的 BF16 V，FP32 累加）
- **唯一 BF16 舍入：输出存储 `__float2bfloat16(accumulator)`**

→ static 是"1 次舍入"流水线；H3-v1 是"3 次舍入"流水线。多出的 2 次即候选修复目标。

## 3. H2（MQA，PASS）对照——为什么同样的分解在 H2 上安全

H2 的 MQA 适配器（cublas_adapter.cu L91-134，未改动）有**完全相同的两次 BF16
round-trip**（logits CUDA_R_16BF + in-place softmax → BF16 probs），但端到端
max_abs 仅 0.0039（=1 BF16 ulp，阈值内）。原因：
1. MQA 在 LLM/PaliGemma 侧（prefix/denoise），层数少、且 H2 kernel 级扰动更小
   （随机数据 A/B：MQA 1.5e-5 vs vision MHA 3.05e-5）；
2. vision tower（SigLIP 26 层全 MHA）逐层复合放大，是 H10 轨迹下的放大器主体
   （h2h3-vs-h2 0.0264 ≈ h2h3-vs-baseline 0.0283，差值全部来自 vision 路径）。

## 4. H3-v1 精度修复的可行边界（为 §13/§14 输入）

在"不降低性能到 static、不改数学"约束下，可消除的边界：
- **Q4**：scores GEMM 以 **FP32 C 输出**（BF16×BF16、FP32 compute → FP32 C），
  消除 round-trip #1 —— 需 CoreX `cublasGemmStridedBatchedEx` 支持该组合（§13 microprobe 验证）
- **Q8**：softmax 内核改为 **FP32 输入**（读 FP32 logits、FP32 内部、BF16 输出）
  —— V2-A；或概率保持 FP32 直达 AV（需 AV 输入边界方案）—— V2-B/C
- 输出存储：与 static 相同，不可也不需消除（BF16 输出 dtype 是模型约定）

## 5. 审计判定

- 根因定位：**Q4（logits BF16 存储）为主、Q8（概率 BF16 存储）为次**（机理 +
  历史证据一致；§12 将用真实捕获数据定量分解证实）。
- 修复优先级：FP32 logits workspace（V2-A）> +FP32 softmax 输入 > 概率/AV 边界（V2-B/C）。
- 不可行方向（明确排除）：改 H/T/flow steps、放宽 0.01 阈值、改 static 内核、改 H2 路由。
