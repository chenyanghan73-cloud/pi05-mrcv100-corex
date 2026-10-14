# PROJECT_FINAL_STATUS — PI0.5 / MRC-V100 / CoreX 项目最终进展（2026-10-14）

## 平台移植结果

PI0.5（lerobot/pi05_libero_base，BF16）已完整移植到 MRC-V100 / CoreX 4.4.0
平台：Python → PyO3 → ApxInf Rust → CoreX cuBLAS 链路全通，CUDA Graph
稳态回放，纯 GPU 推理无 CPU fallback。官方 ApxInf 公开参考（Jetson AGX
Orin BF16 P50=165.67ms）为外部对照点。

## 三个优化版本（均为推理优化，非重新训练）

| 版本 | 内容 | 定位 |
|---|---|---|
| Baseline | ApxInf `ab498b08` 原始实现（static attention） | 封存基准 |
| H2 | MQA→cuBLAS 注意力重构 | 生产回退版本（正式在役） |
| H3-v1 | H2 + Vision MHA cuBLAS 重构（BF16 往返） | **当前主线版本** |
| H3-v2 | H2 + V2-B（FP32 内部） | 停止开发，封存（真实观察上存在 ±2.0 夹爪维极端误差） |

## 主要阶段成果

- Stage1–2：CoreX 移植审计与后端打通
- Stage4–5：PI0.5 集成与数值验证
- Stage7：性能基准体系（L0/L1/L2 三层计时口径确立）
- Stage8：H2 优化（627→329ms）与 Baseline 封存重建
- Stage9：H3-v2 调查（封存）
- Stage10：A/B 官方资料审计；四版本 L0/L1/L2 三层性能对照
  （H3-v1 L2 P50=133.36ms，4.70×）；H3-v1 正式500轮 **457/500=91.40%**
- Stage11A：H3-v1 冻结 + 官方 Warm-Start 只读适配审计
  （确认冻结 wheel 已内建 warm-start 运行时，唯一差距在 websocket 传输层）

## H3-v1 正式500轮验证

LIBERO-10、seed=7、BF16、H=10、replan=5、max_steps=520，两次中断均断点
续跑、无重复无重跑，最终 457/500（91.40%）。与 H2 逐轮配对：
McNemar p=1.0，差值 +0.20pp（95%CI [−3.34, +3.74]pp），未观察到劣化。
数值门槛 FAIL（固定输入 max_abs=0.0283>0.01）按原判保留。

## 工作状态

- **已完成**：移植、H2/H3-v1 推理优化、三版本正式500轮、性能对照、
  H3-v1 冻结与 Warm-Start 适配审计
- **已暂停**：Stage 11B One-Step Warm-Start 实施（方案已就绪，未启动）
- **尚未开展**：双臂、量化、重新训练（均非当前工作）
