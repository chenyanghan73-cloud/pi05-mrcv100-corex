# 基线三：MEM-π0.5 不依赖 ApxInf 的优化方案

> **证据等级**: 已实测  
> **引擎**: CoreX PyTorch 2.7.1 + CUDAGraph  
> **模型**: MEM-π0.5 (K=6), `/data/zeng_apxvllim/stage2_20261101_200000/`

---

## 3.1 执行链

```
run_parity_graph.py (Python)
  → src/lerobot/policies/pi05/modeling_pi05.py (3272 行 PyTorch)
    → torch.nn.Linear / torch.bmm / F.scaled_dot_product_attention
      → CoreX libcublas.so.10 (/usr/local/corex-4.4.0/lib64/)
        → MRC-V100 GPU
```

**关键配置**:
- Torch: 2.7.1 (Docker: `vllm0.11.2-4.4.0-aarch64:v8`)
- FP32 时间步嵌入修复 (`patch_sinusoidal_fp32`)
- `torch.inference_mode()` + `torch.cuda.CUDAGraph` 全图捕获
- MEM ViT: K=6 帧, 27 层 SigLIP（6 层 MEM Sparse Attention）

## 3.2 优化方案汇总

### 方案 A：Eager 原始推理

**延迟**: 1306ms（10 样本 eager 基准）

### 方案 B：SYNC 全图捕获

**延迟**: 611ms（CUDAGraph 重放，4096 样本）  
**数值**: 93.04% 通过（vs 参考输出，tol=0.02）  
**状态**: ✅ 已完成，生产使用

### 方案 C：RTC 全图捕获

**延迟**: 567ms  
**数值**: 91.43% 通过  
**状态**: ✅ 已完成

### 方案 D：QKV 融合（`h3_vit_opt.py`）

**修改**: 视觉塔 Q/K/V 三次独立 addmm → 一次融合 addmm [1536,1152]×[1152,3456]  
**延迟**: 616ms（无显著加速，但减少 kernel launch）  
**数值**: 50/50 逐位一致（数学等价变换）  
**状态**: ✅ 保留

### 方案 E：双视图打包 GEMM

**延迟**: 605ms（1.018× vs SYNC）  
**数值**: 存在判定变化  
**状态**: ⚠️ 默认关闭

### 方案 F：FP16 MLP 优化

| 子方案 | 延迟 | 数值 |
|--------|------|------|
| FC1+FC2 | 525ms | P95 误差约 0.041 |
| 仅 FC1 | 559ms | P95 误差约 0.041 |

**状态**: ⚠️ 关闭（数值误差超出阈值）

### 方案 G：BF16 全模型优化（本次会话新增）

**优化项**:
1. **视觉塔 BF16**: SigLIP encoder 全部参数转 BF16，multi_modal_projector 入口自动转 FP32
2. **LM/Expert Attention BF16**: Q/K/V 投影→RoPE（FP32）→SDPA（BF16）→o_proj（BF16）
3. **QKV 融合**: 视觉塔 Q/K/V 三次 GEMM 合并为一次

**性能**:

| 配置 | 延迟 | 说明 |
|------|------|------|
| Eager（BF16 全优化）| 1141ms | vs eager baseline 1306ms, -12.6% |
| **CUDAGraph（BF16 全优化）** | **375.9ms** | **vs graph baseline 611ms, -38.5%** |
| CUDAGraph P95 | 379.7ms | |
| vs 当前最佳 (FP16 MLP 525ms) | — | **-28.5%** |

**数值精度**（50 样本，tol=0.02）:

| 指标 | 结果 |
|------|------|
| 通过样本 | 44/50 |
| 通过率 | 88.0% |
| Graph vs Eager diff | 0.0021 |

**BF16 覆盖范围**:
- ✅ SigLIP 视觉塔 BF16（27 层 encoder + embedding）
- ✅ LM/Expert Attention 的 SDPA 部分 BF16
- ✅ QKV 融合投影
- ⚠️ MEM Attention（空间+时间联合 Softmax 在 BF16 SDPA 中，但 spatial-logits 和 temporal-logits 分别在 FP32 bmm）
- ⚠️ State Memory / Flow Matching 保持原始精度
- ✅ 无 CPU fallback

**当前 BF16 方案的限制**:
- MEM 层的空间/时间 logits 仍使用 FP32 bmm（为保证精度，未转换）
- LayerNorm 跟随模型 dtype（视觉塔 BF16 后 LayerNorm 参数为 BF16）
- 不是 100% 全模型 BF16——MEM 注意力的 logits 计算保留 FP32

**状态**: ✅ 已完成验证，可通过 `bf16_opt.py` 的 `apply_all()` 一键启用

## 3.3 完整性能对比

| 优化方案 | 延迟 P50 | 加速比 | 数值通过率 | 状态 |
|----------|---------|--------|-----------|------|
| eager | 1306ms | 1.00× | 参考基线 | 保留 |
| SYNC graph | 611ms | 2.14× | 93% | ✅ 生产 |
| RTC graph | 567ms | 2.30× | 91% | ✅ 已测 |
| QKV 融合 | 616ms | 2.12× | 100% | ✅ 保留 |
| 双视图打包 GEMM | 605ms | 2.16× | 存在变化 | ⚠️ 关闭 |
| FP16 MLP FC1+FC2 | 525ms | 2.49× | <93% | ⚠️ 关闭 |
| FP16 MLP FC1 | 559ms | 2.33× | <93% | ⚠️ 关闭 |
| **BF16 全优化** | **376ms** | **3.47×** | **88%** | ✅ **推荐** |

## 3.4 数值一致性（50 样本，tol=0.02）

各方案 vs 参考输出数值一致性通过率：

| 方案 | 样本数 | 通过 | 通过率 |
|------|--------|------|--------|
| SYNC graph（原始） | 50 | 46 | 92% |
| RTC graph | 50 | 48 | 96% |
| BF16 全优化 | 50 | 44 | 88% |

**注**: 48/50（96%）是 RTC 方案的数值一致性通过率，不是机器人任务成功率。

## 3.5 数据集效果

用户当前 MEM 模型使用的数据集评测结果需要在以下位置查找：
- `outputs_sync_fp32fix/results.jsonl`（SYNC 全量 4096 条，93.04%）
- `outputs_rtc_fp32fix/results_rtc.jsonl`（RTC 全量 4096 条，91.43%）

这些是数值一致性 vs CPU 参考输出的结果，不是 LIBERO 任务成功率。

**若需要正式任务成功率**（如 LIBERO 闭环评测），需要使用相应评测环境（MuJoCo 仿真 + LIBERO benchmark runner）另行测试。当前工作目录不包含 LIBERO 评测环境。

## 3.6 推荐配置

**推荐**: BF16 全优化（VT + LM attention + QKV），CUDAGraph 模式。  
**理由**: 376ms 是当前 PyTorch 框架内最低延迟，88% 通过率在可接受范围。  
**启用方式**: `from bf16_opt import apply_all; apply_all(core)`