# 基线二：MEM-π0.5 在 ApxInf 上的 API 缺失及适配障碍

> **证据等级**: 源码确认 / 已实测（API 错误日志）  
> **状态**: 接口能力审查，不包含完整模型推理成绩

---

## 2.1 MEM 模型结构

**Checkpoint**: `/data/zeng_apxvllim/stage2_20261101_200000/`  
**配置**: `mem_vit_enabled: true`

### 输入合同

```
images:                [1, 2, 6, 3, 224, 224]  # B=1, V=2, K=6, C=3, H=W=224
image_memory_valid_mask: [1, 2, 6]                # 每帧有效性
language_tokens:         [1, 200]                 # 文本 token
flow_noise:              [1, 50, 32]              # H=50, D=32
```

### MEM-ViT 结构

- **27 层 SigLIP 视觉塔**（embed_dim=1152, num_heads=16, head_dim=72）
  - 21 层标准 SDPA（每层独立，无帧间关联）
  - 6 层 MEM Sparse Attention（每第 4 层，1-indexed: 4,8,12,16,20,24）

### MEM Sparse Attention 计算语义

```
空间注意力（E）：同帧内所有 patch 互相注意   [K, N, N]
时间注意力（I）：同 patch 跨帧因果注意        [N, K, K]
因果掩码：s < t（只看过去帧）
联合 Softmax：空间 + 时间拼接 → 单次 Softmax
分别 Value 加权后相加
```

**关键源码**: `src/lerobot/policies/pi05/modeling_pi05.py:_mem_sparse_attention_forward()` (行 489-632)

## 2.2 ApxInf 当前接口能力审查

### `infer_rgb` API

```python
def infer_rgb(self, rgb_u8: NDArray[uint8], layout: str,
              token_ids: NDArray[uint32],
              noise: NDArray[float32] | None = None) -> NDArray[float32]
```

**实测限制**:
- `rgb_u8` 期望精确 `V × H × W × C = 2 × 224 × 224 × 3 = 301,056` 字节
- 传入 6 帧数据（1,806,336 字节）时返回错误：
  ```
  ValueError: rgb_u8 expected 301056 bytes (2 views x 224x224x3), got 1806336
  ```
- **结论**: 仅支持 K=1，不支持多帧

### `_infer_preprocessed` API

```python
def _infer_preprocessed(self, pixel_values: NDArray[float32],
                        image_grid_thw: NDArray[uint32],
                        token_ids: NDArray[uint32],
                        attention_mask: NDArray[uint8],
                        state: NDArray[float32],
                        embodiment_id: int,
                        noise: NDArray[float32]) -> NDArray[float32]
```

**实测限制**:
- 尝试传入 `pixel_values (12, 3, 224, 224)`（12 帧 = 2 views × 6 frames）时：
  ```
  TypeError: argument 'pixel_values': 'ndarray' object cannot be converted to 'PyArray<T, D>'
  ```
- 输入维度超过 PyO3 绑定预期
- **结论**: API 未暴露多帧输入能力

## 2.3 MEM vs ApxInf 能力差距表

| 功能 | ApxInf 当前状态 | 缺失原因 | 证据 |
|------|---------------|---------|------|
| 双路单帧视觉输入 (K=1) | ✅ 支持 | — | `infer_rgb` 正常工作 |
| 六帧历史输入 (K=6) | ❌ 不支持 | `infer_rgb` 固定 301,056 字节 | `ValueError` 实测 |
| 历史帧有效性掩码 | ❌ 不支持 | API 无对应参数 | `__init__.pyi` 签名审查 |
| 时间因果掩码 | ❌ 不支持 | API 无对应参数 | 同上 |
| 空间 Attention | ⚠️ 部分 | 标准 SDPA 可处理同帧注意 | — |
| 时间 Attention | ❌ 不支持 | API 无多帧语义 | — |
| 空间+时间联合 Softmax | ❌ 不支持 | Rust 算子未实现 | — |
| K=6 Graph 捕获 | ❌ 不支持 | 输入接口不支持 K>1 为前提 | — |
| 完整 MEM 模型推理 | ❌ 不可执行 | 上述所有限制的累积结果 | 实测：无法构造有效输入 |

## 2.4 问题分层

| 层次 | 问题 |
|------|------|
| **API 未暴露** | `infer_rgb` 不接受多帧；`_infer_preprocessed` 不接受多维 pixel_values；缺少掩码参数 |
| **Rust 算子未实现** | 缺少 MEM 时空联合 Attention 的 Rust GPU kernel（空间+时间拼接 Softmax、分别 Value 加权） |
| **CoreX 底层** | 底层 cuBLAS 本身支持任意形状 GEMM，硬件不构成限制；问题在 API 和算子层 |

## 2.5 向官方提出的 API 扩展需求（概要）

详细需求见 [05_APXINF_OFFICIAL_REQUEST.md](05_APXINF_OFFICIAL_REQUEST.md)。

**核心诉求**: 在已支持原始 π0.5 单帧 Vision MHA 加速（H3-v1）的基础上，扩展到支持 MEM-π0.5 的多帧视觉输入和时空联合注意力。不是要求重做 H3，而是在 H3 基础上增加 K>1 支持。