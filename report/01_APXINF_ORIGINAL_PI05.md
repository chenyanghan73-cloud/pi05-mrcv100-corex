# 基线一：原始 π0.5 在 ApxInf 上的支持和加速成果

> **证据等级**: 已实测 / 源码确认  
> **数据来源**: `han_afp/results/perf_fair_compare/mrc_v100_h2h3_h10_t10.json`（2026-10-14），本次会话实测验证

---

## 1.1 执行链

```
Python API (apxinf_corex_bench.py)
  → PyO3 (apxinf_py.cpython-312-aarch64-linux-gnu.so)
    → ApxInf Rust ModelRunner (PI0.5 原生实现)
      → GPU Kernel / CUDAGraph
        → CoreX cuBLAS (libcublas.so.10, CUDA_R_32F)
          → MRC-V100 GPU
```

## 1.2 算子适配状态

ApxInf 已在 CoreX 上完成 **42/42 关键算子覆盖**，无 CPU fallback、无占位实现命中：

| 类别 | 算子 |
|------|------|
| 矩阵乘法 | GEMM, StridedBatchedGEMM（cuBLAS 兼容层） |
| 归一化 | RMSNorm |
| 激活 | SiLU, GELU/GeGLU |
| 位置编码 | RoPE（旋转位置编码） |
| 注意力 | MQA Attention (H2), Vision MHA (H3-v1) |
| Softmax | GPU Softmax（标量化 BF16 kernel） |
| 嵌入 | Embedding |
| 预处理 | 图像预处理、采样 |
| 其他 | BF16 cuBLAS 兼容（CUDA_R_32F 累加） |

## 1.3 H2 优化：MQA Attention

**优化位置**: 语言模型 / 动作专家的 Multi-Query Attention

**技术方案**:
- 将静态 MQA Attention kernel 替换为 `cublasGemmEx` BF16 GEMM
- 使用 `CUDA_R_32F` 计算类型（BF16 输入 + FP32 累加）
- 保留原始静态 kernel 作为兼容性回退（`APXINF_COREX_STATIC_ATTN=1`）

**效果**: L2P50 626.26ms → 328.36ms（1.91×）

**关键代码**: `h2.patch` → `cublas_adapter.cu:apxinf_static_cublas_mqa_bf16()`

## 1.4 H3-v1 优化：Vision MHA 批量矩阵运算

**优化位置**: 视觉编码器 SigLIP Multi-Head Attention

**技术方案**（固定路线，不包含 H3-v2）:
1. 使用 `cublasGemmStridedBatchedEx` 对不同 Attention Head 的 Q×Kᵀ 做批量矩阵计算
2. 对 Attention Probability × V 做同样的批量矩阵计算
3. 复用原有 GPU Softmax（`softmax_scalar_bf16_kernel`）
4. 不适用形状（token > 1024）保留原始 static kernel 回退
5. 整体使用 BF16 推理，FP32 累加

**效果**: L2P50 328.36ms → 133.36ms（额外 2.47×，累计 4.70×）

**关键代码**: `h3.patch` → `cublas_adapter.cu:apxinf_static_cublas_mha_bf16()`

## 1.5 性能结果

### H10/T10 标准基准（双路 224×224，H=10，10 次 Flow）

| 版本 | L0 P50 | L1 P50 | L2 P50 | 加速比 |
|------|--------|--------|--------|--------|
| Baseline | 627.04ms | 626.49ms | 626.26ms | 1.00× |
| H2 | 329.36ms | 328.10ms | 328.36ms | 1.91× |
| H3-v1 | 134.42ms | 133.30ms | 133.36ms | 4.70× |

> **证据**: 工作总结 PDF、`mrc_v100_h2h3_h10_t10.json`

### H10/T49 代表输入

| 版本 | L2 P50 | 加速比 |
|------|--------|--------|
| Baseline | 660.59ms | 1.00× |
| H2 | 335.96ms | 1.97× |
| H3-v1 | 141.43ms | 4.67× |

### 本次会话实测验证（用户模型 Checkpoint + ApxInf）

| 配置 | P50 | 说明 |
|------|-----|------|
| H2 only（单帧） | 333.7ms | 使用用户模型 `/data/zeng_apxvllim/stage2_20261101_200000/` |
| H2+H3-v1（单帧） | 138.0ms | 同上，替换 `.so` 为 H2+H3 构建 |

> **证据**: 本次会话 `_h2h3_test.py` 输出、`apxinf_h2h3_bench.json`

**注**: 上述实测为单帧（K=1）输入。用户模型配置 `mem_vit_enabled: true`，但 ApxInf `infer_rgb` API 仅支持单帧 → 实际执行为退化版（不经过 MEM 时空注意力）。

## 1.6 LIBERO-10 任务验证

> **来源**: 工作总结 PDF（原始 π0.5 项目），不得视为当前 MEM 模型效果

| 版本 | 测试规模 | 成功次数 | 成功率 |
|------|---------|---------|--------|
| Baseline | 10×50 | 451/500 | 90.20% |
| H2 | 10×50 | 456/500 | 91.20% |
| H3-v1 | 10×50 | 457/500 | 91.40% |

**测试条件**: BF16, H=10, Replan=5, seed=7, 最大 520 任务步

## 1.7 ApxInf 已具备的能力总结

- ✅ 原始 π0.5 完整推理（Python→PyO3→Rust→cuBLAS→GPU）
- ✅ BF16 模型权重加载（14.5GB）
- ✅ 42/42 关键算子 CoreX 适配
- ✅ MQA Attention cuBLAS 加速（H2）
- ✅ 单帧 Vision MHA StridedBatched GEMM 加速（H3-v1）
- ✅ GPU Softmax
- ✅ CUDAGraph 捕获与回放
- ✅ CoreX cuBLAS 兼容执行（`CUDA_R_32F` 累加）
- ✅ 静态 kernel 回退机制
- ✅ 零 CPU fallback