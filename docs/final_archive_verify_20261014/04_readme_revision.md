# 04 文档修订说明 —— "接口开销实测小于1.5ms" 不严谨表述修正

修订时间：2026-10-14

## 修订对象（两份同内容文件，均已修正）

1. `results/stage_closeout/README_FINAL.md`
2. `results/stage_closeout/PI_DELIVERY/README_FINAL.md`

## 原文（不严谨表述）

> 三层计时口径 L0（Rust 内部 patches 入口）/ L1（Rust rgb 入口）/ L2（Python API）
> 确立并冻结；**接口开销实测 <1.5ms（噪声级）**。

## 修订后

> 三层计时口径 L0 / L1 / L2 确立并冻结。注意：L0/L1/L2 三层的**输入路径不同**
> （L0 为 Rust 内部 patches 入口直接计时，L1 经 Rust rgb 预处理入口，
> L2 经 Python/PyO3 API 边界），并非同一调用链上的嵌套计时，因此
> **L1−L0、L2−L1 不能直接相减得到精确的接口开销**。四变体分层实测中层间差值
> 绝对值均 ≤1.5ms，处于各层测量噪声量级（std≈0.6–3.2ms）之内且符号不稳定；
> 该结果仅表明接口开销不超过噪声量级，不能引用为"接口开销实测小于1.5ms"
> 的精确测定值。

## 修订理由

- L0、L1、L2 三层使用不同输入路径与调用形态（见 `results/stage10_l012_fourvariant/ANALYSIS.md`
  及 `docs/stage10_l012_fourvariant_benchmark.md`），层间差值不是严格的接口耗时分解；
- 原文"实测 <1.5ms"把噪声带内的差值绝对值表述成了精确测量结论，不严谨；
- 修正后与底层 ANALYSIS.md 的严谨表述（"差值处于噪声量级、符号不稳定、
  只能说明开销小于测量噪声"）保持一致。

## 范围说明

- `PI05_ApxInf_CoreX_FINAL_PI_DELIVERY.zip` 内嵌的 README_FINAL.md 为已发布交付
  证据（2026-10-14 10:49 封包），为保持证据原样**未改写**；其内容以下表修订版为准；
- Gitee 仓库（e4a380c）内文档不含"接口开销实测"表述，无需改动，本轮未对仓库
  做任何提交/推送。
