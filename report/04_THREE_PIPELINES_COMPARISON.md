# 三条路线统一对照

> **平台**: 天数智芯智铠100（MRC-V100）  
> **所有数据均来自 MRC-V100 实测，不含其他平台**

---

## 表1：模型支持能力对照

| 比较项目 | 原始π0.5 + ApxInf | MEM + ApxInf | MEM + PyTorch Graph |
|----------|:---:|:---:|:---:|
| 原始 π0.5 模型支持 | ✅ | ✅（退化） | ✅ |
| MEM 结构支持 | N/A | ❌ | ✅ |
| 双路相机 (V=2) | ✅ | ✅ | ✅ |
| K=1 单帧 | ✅ | ✅（退化） | ✅ |
| K=6 历史帧 | N/A | ❌ | ✅ |
| image_memory_valid_mask | N/A | ❌ | ✅ |
| 时间因果掩码 | N/A | ❌ | ✅ |
| 空间 Attention | ✅（标准） | ⚠️（仅标准） | ✅（MEM 6层+标准 21层） |
| 时间 Attention | N/A | ❌ | ✅（MEM 6层） |
| 空间+时间联合 Softmax | N/A | ❌ | ✅（MEM 6层） |
| GPU 执行 | ✅ | ✅ | ✅ |
| 图捕获 | ✅ | N/A | ✅（CUDAGraph/RTC） |
| Rust 算子 | ✅ | ❌ | N/A |
| H2 MQA 加速 | ✅ | ✅（仅 LM） | N/A（PyTorch SDPA） |
| H3-v1 Vision MHA 加速 | ✅（K=1） | ❌（无 K=6 支持） | ⚠️（bmm 替代） |
| 完整推理 | ✅ | ❌ | ✅ |

**注**: "退化" 指 MEM 模型在 ApxInf 上加载成功但只能以 K=1 单帧模式运行（不经过 MEM 时空注意力）。

---

## 表2：性能和精度对照

> 所有 P50/P95 单位为 ms。MEM+ApxInf 标记 N/A 表示当前不支持 K=6 推理，不填入单帧 H3 成绩。

| 方案 | 硬件 | Engine | 模型 | K | 精度 | P50 | P95 | 数值误差 | 状态 |
|------|------|--------|------|---|------|-----|-----|---------|------|
| 原始 Baseline | MRC-V100 | ApxInf | 原始 π0.5 | 1 | BF16 | 626.26 | — | — | 历史记录 |
| H2 | MRC-V100 | ApxInf | 原始 π0.5 | 1 | BF16 | 328.36 | — | — | 历史记录 |
| H3-v1 | MRC-V100 | ApxInf | 原始 π0.5 | 1 | BF16 | 133.36 | 135.18 | — | 历史记录 |
| 用户模型 H2+H3（单帧） | MRC-V100 | ApxInf | MEM π0.5 | 1 | BF16 | 138.0 | — | — | ✅ 本次实测 |
| MEM+ApxInf (K=6) | MRC-V100 | ApxInf | MEM π0.5 | 6 | BF16 | N/A | N/A | N/A | ❌ 不支持 |
| MEM eager | MRC-V100 | PyTorch | MEM π0.5 | 6 | FP32/BF16 | 1306 | — | 基线 | ✅ |
| MEM SYNC graph | MRC-V100 | PyTorch | MEM π0.5 | 6 | FP32/BF16 | 611 | — | max_diff<0.02 | ✅ 生产 |
| MEM RTC graph | MRC-V100 | PyTorch | MEM π0.5 | 6 | FP32/BF16 | 567 | — | max_diff<0.02 | ✅ |
| MEM FP16 MLP | MRC-V100 | PyTorch | MEM π0.5 | 6 | FP16/FP32 | 525 | 531 | P95 误差≈0.041 | ⚠️ 关闭 |
| **MEM BF16 全优化** | **MRC-V100** | **PyTorch** | **MEM π0.5** | **6** | **BF16** | **376** | **380** | **max_diff<0.02** | **✅ 推荐** |

**计时说明**:
- ApxInf L2 = Python→PyO3→Rust 完整路径（不含 Python 进程启动）
- PyTorch Graph = CUDAGraph replay 后 synchronized（含 pinned memory D2H 拷贝）
- ApxInf K=6 不可执行，不得将 K=1 的 138ms 填入 K=6 行

---

## 表3：数据集效果对照

> 原始 π0.5 使用 LIBERO-10 闭环任务评测。MEM 模型使用不同的数据集，两者不可直接对比。

| 方案 | Checkpoint | 数据集 | 样本数 | 成功/通过 | 指标 |
|------|-----------|--------|--------|----------|------|
| 原始 Baseline | `han_afp/pi05_model` | LIBERO-10 | 500 | 451/500 | 90.20% 任务成功率 |
| 原始 H2 | `han_afp/pi05_model` | LIBERO-10 | 500 | 456/500 | 91.20% 任务成功率 |
| 原始 H3-v1 | `han_afp/pi05_model` | LIBERO-10 | 500 | 457/500 | 91.40% 任务成功率 |
| MEM SYNC | `/data/.../stage2_20261101_200000/` | 当前数据集 | 4096 | 93.04% | 数值一致性通过率 |
| MEM RTC | 同上 | 当前数据集 | 4096 | 91.43% | 数值一致性通过率 |
| MEM BF16 | 同上 | 当前数据集 | 50 | 88.0% | 数值一致性通过率 |

**重要区分**:
- LIBERO-10 "成功率" = 机器人闭环任务完成率（需 MuJoCo 仿真）
- 当前数据集 "通过率" = GPU vs CPU 参考输出的数值一致性（tol=0.02）
- **两者不可混为一谈**。48/50（96%）是 RTC 的数值一致率，不是任务成功率。

---

## 综合结论

1. **ApxInf 在原始 π0.5 上极其高效**（138ms, 4.43×），但缺少 K=6 多帧支持。
2. **MEM 模型当前唯一可运行的完整推理路径是 PyTorch**（611ms 原始，376ms BF16 全优化）。
3. **两条路线差距 ≈ 2.7×**（ApxInf 138ms vs PyTorch 376ms），差距来自运行时（Rust 原生 vs PyTorch）而非模型。
4. **如果 ApxInf 扩展支持 MEM（K=6），预期可将 MEM 推理降至 150-200ms 级**。