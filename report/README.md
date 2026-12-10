# 天数智芯智铠100平台 π0.5 推理加速路线对比报告

> **平台**: 天数智芯智铠100（MRC-V100），CoreX 4.4.0  
> **日期**: 2026-12-10  
> **目标读者**: ApxInf API 官方技术人员

---

## 背景

本项目在天数智芯智铠100（MRC-V100）上部署并优化 π0.5 机器人视觉语言动作（VLA）推理模型。当前存在两条模型线和三条推理引擎路线：

| 路线 | 模型 | 引擎 | K（历史帧） |
|------|------|------|-----------|
| 基线一 | 原始 π0.5 | ApxInf Rust | 1 |
| 基线二 | MEM-π0.5 | ApxInf Rust（接口审查） | 6 |
| 基线三 | MEM-π0.5 | CoreX PyTorch | 6 |

## 三条路线核心结论

1. **基线一**：ApxInf 已在智铠100上完成原始 π0.5 完整推理，H2+H3-v1 联合优化达到 **138ms**（4.43× 加速），LIBERO-10 成功率 91.40%。

2. **基线二**：当前 ApxInf API（`infer_rgb`、`_infer_preprocessed`）仅支持 K=1 单帧输入。MEM 模型的六帧时空联合注意力需要扩展多帧视觉输入 API、历史帧掩码、MEM 时空联合注意力算子。

3. **基线三**：MEM 模型通过 CoreX PyTorch + CUDAGraph 完成 GPU 推理。全 BF16 优化达到 **376ms**（1.63× vs 原始 graph），50 组数值一致性 88%。

## 文档结构

| 文件 | 内容 |
|------|------|
| [01_APXINF_ORIGINAL_PI05.md](01_APXINF_ORIGINAL_PI05.md) | 基线一：原始 π0.5 在 ApxInf 上的支持和加速成果 |
| [02_APXINF_MEM_API_GAP.md](02_APXINF_MEM_API_GAP.md) | 基线二：MEM 版本的 API 缺失与适配要求 |
| [03_MEM_PYTORCH_OPTIMIZATION.md](03_MEM_PYTORCH_OPTIMIZATION.md) | 基线三：MEM PyTorch 优化方案和性能 |
| [04_THREE_PIPELINES_COMPARISON.md](04_THREE_PIPELINES_COMPARISON.md) | 三条路线统一对照 |
| [05_APXINF_OFFICIAL_REQUEST.md](05_APXINF_OFFICIAL_REQUEST.md) | 向 ApxInf 官方的 API 扩展需求 |
| [EVIDENCE.md](EVIDENCE.md) | 证据索引：源码位置、测试日志、结果文件 |

## 统一实验平台

| 项目 | 条件 |
|------|------|
| GPU | 天数智芯智铠100（MRC-V100-0x19） |
| CoreX | 4.4.0（CUDA 10.2 兼容） |
| 系统 | 银河麒麟 |
| 模型任务 | π0.5 机器人视觉语言动作推理（VLA） |
| Docker 镜像 | `registry.iluvatar.com.cn:10443/customer/sz/vllm0.11.2-4.4.0-aarch64:v8` |
| Torch（PyTorch 路线） | 2.7.1 |
| Torch（ApxInf 路线） | Python 3.12 + apxinf_py (PyO3) |
| 输入图像 | 224×224 |
| 相机视角 | V=2（双路） |
| Batch Size | 1 |
| 推理去噪步数 | 10 |

**注意**: 所有性能数据、算子测试和数值精度均来自 MRC-V100，不得混入 NVIDIA 4090、Thor 或其他平台结果。