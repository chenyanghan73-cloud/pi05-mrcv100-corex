# 向 ApxInf 官方提出的 API 扩展需求

> **目标**: 在已支持原始 π0.5 单帧 Vision MHA 加速（H3-v1）的基础上，扩展到支持 MEM-π0.5 多帧视觉输入和时空联合注意力

---

## 5.1 核心诉求

**不是要求重新开发原始 H3，而是将已证明有效的 H3-v1 技术路线扩展到 MEM 多帧场景。**

ApxInf 已在智铠100上完成：
- ✅ 原始 π0.5 完整推理
- ✅ `cublasGemmStridedBatchedEx` 按头批量 Vision MHA（H3-v1）
- ✅ BF16 推理 + FP32 累加
- ✅ 静态 Kernel 回退机制

以上能力可直接复用于 MEM 多帧场景——MEM 的空间 Attention 在数学上等价于标准单帧 MHA，H3-v1 的批量 GEMM 策略可直接适用。

---

## 5.2 四类需求

### A. 多帧视觉输入 API

**当前状态**: `infer_rgb` 固定期望 `V×H×W×C = 301,056` 字节，不接受多帧。

**建议扩展**:

```python
# 新 API（兼容现有 K=1）
def infer_rgb_multi(
    self,
    rgb_u8: NDArray[uint8],       # [V × K × H × W × C] 或现有 [V × H × W × C]
    layout: str,                    # 'nhwc' 或 'nkhwc'
    num_frames: int = 1,            # K，默认 1 向后兼容
    token_ids: NDArray[uint32],
    noise: NDArray[float32] | None = None,
    image_memory_valid_mask: NDArray[bool] | None = None,  # [V, K]
) -> NDArray[float32]
```

**兼容性**: `num_frames=1` 时行为与现有 `infer_rgb` 完全一致。

### B. MEM 历史帧掩码 API

**建议支持**:

```python
image_memory_valid_mask: NDArray[bool]  # shape: [B, V, K] 或 [V, K]
```

并支持时间因果掩码（`s < t`，当前帧只能看到过去帧）。

### C. MEM 时空联合 Attention API

MEM Attention 不能简单转换为普通 SDPA。需要支持以下完整计算语义：

1. **空间 Attention**：同帧内所有 patch 的注意力（`Q_frame × K_frame^T`）
2. **时间 Attention**：同 patch 跨帧注意力（限制 `s < t` 因果）
3. **空间+时间分数拼接**：`logits = cat([spatial, temporal], dim=-1)`
4. **单次联合 Softmax**：对拼接后的 logits 做 softmax
5. **分别 Value 加权**：`spatial_out = softmax(spatial_logits) × V_frame`；`temporal_out = softmax(temporal_logits) × V_history`
6. **合并输出**：`out = spatial_out + temporal_out`

**参考实现**: `src/lerobot/policies/pi05/modeling_pi05.py:_mem_sparse_attention_forward()`（Python 参考，可提供给官方作为 Rust 算子移植参考）

### D. Rust GPU 算子和 Runtime 支持

| 算子/能力 | 说明 |
|----------|------|
| 多帧 Vision MHA 接口 | 接受 `[K×N, H, Dh]` 的 Q/K/V，按帧 batch 调用 `cublasGemmStridedBatchedEx`（复用 H3-v1 模式） |
| MEM Sparse Attention kernel | 空间 Attention 用 batched GEMM（H3-v1 已有），时间 Attention 需要新增 per-patch 跨帧 batched GEMM |
| 联合 Softmax kernel | 已有 `softmax_scalar_bf16_kernel` 可复用，需接受拼接后的不规则维度 |
| 多帧缓冲区管理 | K 帧的 Q/K/V 中间结果需要 GPU 显存管理 |
| 动态历史帧掩码 | 支持 mask 不完整历史帧（frame_mask） |
| CUDAGraph 兼容 | 确保多帧输入下的 Graph 捕获和重放 |
| BF16/FP32 精度配置 | `APXINF_CUBLAS_GEMM_COMPUTE_TYPE` 控制累加精度 |

---

## 5.3 优先级建议

| 优先级 | 需求 | 理由 |
|--------|------|------|
| **P0** | 多帧视觉输入 API（A 类） | 阻塞 MEM 模型在 ApxInf 上的任何测试 |
| **P0** | 历史帧掩码 API（B 类） | MEM 模型必需输入 |
| **P1** | 时空联合 Attention kernel（C 类 + D 类） | MEM 核心计算，可复用 H3-v1 GEMM 模式 |
| **P2** | Graph 兼容 + 精度配置（D 类其余） | 性能优化 |

---

## 5.4 对官方的具体问题

1. **当前 API 是否计划扩展 K>1 支持？** 如果有路线图，请提供时间节点。

2. **API 扩展方案是否接受用户提供的 Python 参考算子？** MEM Sparse Attention 的完整 Python 实现（含空间/时间联合 Attention + mask）已在 `modeling_pi05.py` 中。

3. **是否可以由用户提供 Python 参考，官方负责 Rust/CoreX Kernel 适配？** 如果可行，可以提供详细的输入/输出合同、边界条件和精度要求。

4. **CoreX `cublasGemmStridedBatchedEx` 是否支持多 batch 维度？** 当前 H3-v1 的 batchCount=heads=16。MEM 场景需要 batchCount=heads×frames，需要确认 CoreX 兼容性。

5. **是否需要在 ApxInf 内部增加多帧视觉特征的 buffer 管理？** 6 帧 × 2 视图 = 12 组 patch 特征，需要额外的显存管理。