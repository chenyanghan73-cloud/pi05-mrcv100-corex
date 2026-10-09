# PI0.5 @ MRC-V100 / CoreX — LIBERO-10 H2 优化版正式评测报告（500 episodes）

- 评测窗口：2026-09-30 11:11 ～ 2026-10-09 12:49（journal 跨度 217.6 h，含每晚
  graceful pause / 次日 resume）· 状态：**COMPLETE 500/500**
- 报告生成：2026-10-09 · 执行：CodeBuddy（AI 编码代理）
- 被测版本：**H2 正式最优**（MQA→cuBLAS 分解，L0 p50 329.37 ms @ H10/T10，
  1.90× vs baseline，correctness PASS 0.0039）
- 被测二进制：H2 official wheel（Restore Point B）
  `apxinf_py.cpython-312-aarch64-linux-gnu.so`
  sha256 = `edca65afbe74…150b3b`（preflight 冻结，见 `00_preflight/binary_sha256.txt`）
- 完整性审计：`results/libero_h2_formal500/04_integrity/`（integrity_audit +
  hash_after + baseline_untouched）
- 对照：Baseline 正式 500（90.20%，`docs/pi05_mrcv100_libero10_evaluation.md`）；
  PI0.5 参考成功率 92.40%（仅数值对照，非同条件复现）

## 1. 评测协议与配置

```text
Model          : lerobot/pi05_libero_base
Suite          : LIBERO-10
Tasks          : 10
Episodes/task  : 50
Total          : 500
H              : 10
Replan         : 5
Seed           : 7
Precision      : BF16
Views          : 2
Backend        : WebSocket (openpi_websocket, port 8001)
GPU            : Iluvatar MRC-V100-0x19 (32 GB)
CoreX          : 4.4.0
CPU fallback   : NO
Execution      : Graph Replay
Max steps      : 520
Build          : H2 official wheel (MQA→cuBLAS), sha256 edca65af…
```

协议与 Baseline 正式 500 完全一致；协议字段由账本逐行实测交叉验证：seed=[7]、
precision=['bf16']、status 全部 completed、attempt 全部 [1]。

部署拓扑差异声明：本轮 **10 个 worker 并发**（每 worker 认领 1 个 task × 50
episodes，同时开跑），Baseline 轮为 5 worker 接力。GPU 天然串行化（单 server
事件循环），成功率口径不受影响；serving 延迟口径受并发度影响，见 §5 的口径声明。

## 2. 总体结果（OFFICIAL）

```text
Completed     : 500/500
Success       : 456
Failure       : 44
Success rate  : 91.20%
Baseline500   : 90.20% (451/500)
Difference    : +1.00 pp
Reference     : 92.40% (PI0.5, numeric comparison only)
Infra errors  : 0
```

## 3. 分任务结果（vs Baseline500）

| Task | 指令 | H2 Succ | H2 Rate | Base Rate | Δ (pp) |
|---|---|---|---|---|---|
| 0 | put both the alphabet soup and the tomato sauce in the basket | 48 | 96.0% | 94.0% | +2.0 |
| 1 | put both the cream cheese box and the butter in the basket | 50 | 100.0% | 100.0% | 0.0 |
| 2 | turn on the stove and put the moka pot on it | 44 | 88.0% | 90.0% | -2.0 |
| 3 | put the black bowl in the bottom drawer of the cabinet and close it | 46 | 92.0% | 90.0% | +2.0 |
| 4 | put the white mug on the left plate and put the yellow and white mug on the right plate | 48 | 96.0% | 92.0% | +4.0 |
| 5 | pick up the book and place it in the back compartment of the caddy | 40 | 80.0% | 82.0% | -2.0 |
| 6 | put the white mug on the plate and put the chocolate pudding to the right of the plate | 43 | 86.0% | 82.0% | +4.0 |
| 7 | put both the alphabet soup and the cream cheese box in the basket | 49 | 98.0% | 100.0% | -2.0 |
| 8 | put both moka pots on the stove | 41 | 82.0% | 84.0% | -2.0 |
| 9 | put the yellow and white mug in the microwave and close it | 47 | 94.0% | 88.0% | +6.0 |

分任务差异均在 ±2–6 pp 的 episode 计数涨落范围内（50 集/任务，1 集 = 2 pp），
无系统性劣化方向（5 升 4 降 1 平）。

## 4. 失败分类

- 失败定义：episode 达到 max_steps=520 仍未完成任务目标（status=completed、
  success=False，任务级失败）。
- 基础设施错误：0 —— 500 行账本全部 status=completed、attempt=1，journal
  28141 次推理调用全部有完整时序字段。
- 失败分布：T0 2、T1 0、T2 6、T3 4、T4 2、T5 10、T6 7、T7 1、T8 9、T9 3。
  与 baseline 失败高发区一致（T5/T8 最多），未出现新的失败模式。

## 5. 推理延迟

> **口径声明**：本轮为 **10-worker serving**（baseline 轮为 5-worker 接力），
> 并发度不同，serving 延迟只作同口径内的参考对照，不得写成 pure model
> latency。H2 的纯模型延迟正式口径 = Stage8 公平对比的 329.37 ms p50
> （solo / warmup 10 / samples 30 / graph replay，见
> `docs/pi05_orin_mrcv100_fair_performance_comparison.md`）。

### 5.1 Serving 口径（rollout 全量 journal，n=28141）

| 边界 (ms) | n | p50 | p95 | mean | min | max |
|---|---|---|---|---|---|---|
| model_inference_ms | 28141 | 809.51 | 881.62 | 744.34 | 327.04 | 1497.71 |
| preprocess_ms | 28141 | 2.59 | 5.35 | 3.03 | 2.40 | 50.72 |
| server_processor_ms | 28141 | 4.65 | 5.58 | 4.89 | 4.30 | 52.38 |
| websocket_transport_ms | 28141 | 2.49 | 892.17 | 190.92 | 2.00 | 2680.81 |
| websocket_e2e_ms | 28141 | 831.07 | 1699.24 | 940.15 | 333.87 | 3505.69 |

- 对照 baseline 5-worker serving：model p50 1468.24 ms / E2E p50 1591.94 ms。
  H2 在**更高并发**（10 vs 5 worker，CPU 竞争更激烈）下 serving model p50 仍
  从 1468.24 → 809.51 ms（-44.9%），与 solo 口径 1.90× 加速方向一致。
- min 327.04 ms ≈ solo H2 p50（329.37 ms）：低竞争窗口下 serving 即纯模型延迟，
  进一步交叉验证 H2 wheel 性能。

### 5.2 Episode 时长与吞吐

```text
elapsed_seconds : mean 457.3 | p50 385.8 | min 197.2 | max 1236.2
replans         : mean 56.2 | max 104
action_steps    : mean 279.0 | max 520 (limit 520)
journal span    : 217.6 h (2026-09-30 11:11 ~ 2026-10-09 12:49，含每晚暂停窗口)
```

对照 baseline：episode mean 539.0 s → 457.3 s（-15.2%），单集墙钟时间显著缩短。

## 6. 运行时间线

| 时间 | 事件 |
|---|---|
| 2026-09-30 10:49 | preflight 冻结：H2 wheel sha256、协议校验 PASS、H10/T10 sanity bit-exact |
| 2026-09-30 11:11 | 正式 500 启动（10 worker 并发，每 worker 1 task × 50） |
| 2026-09-30 晚 起 | 每晚 h2_pause_shutdown 安全暂停（PAUSE_REQUESTED → 优雅退出），次日 h2_morning_resume 断点续跑 |
| 2026-10-09 12:49:36 | 最后一次推理调用；12:50 第 500 集落盘，全部 worker 退出 |
| 2026-10-09 14:03 | merge（500/500）+ integrity audit（全 PASS）+ 官方数字定稿 |

## 7. 完整性与封存

- [PASS] completed 500/500
- [PASS] unique episodes = 500（merged ledger 无重复）
- [PASS] missing = 0
- [PASS] success + failure = 500（456+44=500）
- [PASS] seed locked to 7
- [PASS] precision bf16
- [PASS] infra invalid attempts = 0
- [PASS] **baseline 产物未被触碰**：`rollout_full500.jsonl` /
  `inference_timing.jsonl` / `summary_full500.json` 当前 sha256 与 9/29
  final500_integrity 冻结值逐项一致（`04_integrity/baseline_untouched.json`）

审计明细：`04_integrity/integrity_audit.json`、`04_integrity/hash_after.json`、
`04_integrity/final500_integrity.txt`。

## 8. 结论

1. **H2 优化（MQA→cuBLAS，1.90× 加速）在 LIBERO-10 全量 500 episodes 正式评测
   中成功率 91.20%（456/500）**，较 baseline 的 90.20% 高 1.0 pp ——
   加速没有带来任务级性能损失，差异在 episode 计数涨落范围内。
2. **零基础设施错误**，账本无缺失/无重复/无冲突；每晚 graceful pause + 断点
   续跑机制全程可靠；baseline 封存产物全程未被触碰（sha256 验证）。
3. **Serving 延迟在更高并发下仍下降 44.9%**（model p50 1468.24 → 809.51 ms），
   episode 墙钟时间 -15.2%，与 solo 口径加速结论一致。
4. **H2 正式转正完成**：Stage8 公平对比（329.37 ms，correctness PASS）+
   LIBERO-10 任务级 500 集验证（91.20%）双证据链齐备，H2 为 PI0.5 @ MRC-V100
   的正式最优配置。

## 9. 数据文件索引

| 文件 | 说明 |
|---|---|
| `results/libero_h2_formal500/01_runs/rollout_h2_formal500.jsonl` | 正式合并账本（500 行） |
| `results/libero_h2_formal500/01_runs/summary_h2_formal500.json` | v2 summary（schema 与 baseline 一致） |
| `results/libero_h2_formal500/01_runs/inference_timing.jsonl` | 推理 journal（28141 次调用） |
| `results/libero_h2_formal500/01_runs/rollout_h2_formal500_w*.jsonl` | 10 个 worker 原始账本 |
| `results/libero_h2_formal500/04_integrity/` | 完整性审计 + 哈希封存 + baseline 未触碰证明 |
| `results/libero_h2_formal500/05_analysis/` | 分任务统计 + 延迟统计 |
| `results/libero_h2_formal500/06_final/official_numbers.json` | 官方数字（91.20%） |
| `results/libero_h2_formal500/00_preflight/` | 协议校验 / 二进制哈希 / H2 sanity |

---

*本报告依据 merge 后账本 / inference journal / 审计 JSON 生成，全部数字与账本
逐项对账。*
