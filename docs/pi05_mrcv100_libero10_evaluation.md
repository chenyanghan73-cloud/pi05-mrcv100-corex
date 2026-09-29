# PI0.5 @ MRC-V100 / CoreX — LIBERO-10 正式评测报告（500 episodes）

- 评测窗口：2026-09-24 17:01 ～ 2026-09-29 07:15:54 · 状态：**COMPLETE 500/500**
- 报告生成：2026-09-29 07:17:38 · 执行：Cline（AI 编码代理）
- 完整性封存：`results/libero_eval/final500_integrity.txt`（sha256 清单）
- 参考：PI0.5 LIBERO 参考成功率 92.40%（仅数值对照，非同条件复现）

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
```

协议字段由账本逐行实测交叉验证：seed=[7]、precision=['bf16']、transport=['openpi_websocket']、
status 全部 completed、attempt 全部 [1]、suite=libero_10、max_steps=520。

部署拓扑：WebSocket server（单进程，事件循环内同步推理，GPU 天然串行化）
+ 10 个 worker 槽位（每 worker 认领一个 task × 50 episodes，账本按
(suite, task, trial) 去重、断点可续跑），并发上限 5，worker 接力启动；
已完成 worker 不协助慢任务，总时长由最慢 task 的关键路径决定。

## 2. 总体结果

```text
Completed     : 500/500
Success       : 451
Failure       : 49
Success rate  : 90.20%
Reference     : 92.40% (PI0.5, numeric comparison only)
Difference    : -2.20 pp
Unique        : 500
Missing       : 0
Duplicates    : 0
Infra errors  : 0 (all rows status=completed)
```

## 3. 分任务结果

| Task | 指令 | Success | Failure | Rate | 平均时长(s) | 平均replans |
|---|---|---|---|---|---|---|
| 0 | put both the alphabet soup and the tomato sauce in the basket | 47 | 3 | 94.00% | 549.1 | 58.0 |
| 1 | put both the cream cheese box and the butter in the basket | 50 | 0 | 100.00% | 473.7 | 50.2 |
| 2 | turn on the stove and put the moka pot on it | 45 | 5 | 90.00% | 808.4 | 60.3 |
| 3 | put the black bowl in the bottom drawer of the cabinet and close it | 45 | 5 | 90.00% | 472.7 | 51.3 |
| 4 | put the white mug on the left plate and put the yellow and white mug on the right plate | 46 | 4 | 92.00% | 355.6 | 51.4 |
| 5 | pick up the book and place it in the back compartment of the caddy | 41 | 9 | 82.00% | 378.0 | 47.3 |
| 6 | put the white mug on the plate and put the chocolate pudding to the right of the plate | 41 | 9 | 82.00% | 456.4 | 58.5 |
| 7 | put both the alphabet soup and the cream cheese box in the basket | 50 | 0 | 100.00% | 437.9 | 50.5 |
| 8 | put both moka pots on the stove | 42 | 8 | 84.00% | 995.7 | 82.6 |
| 9 | put the yellow and white mug in the microwave and close it | 44 | 6 | 88.00% | 462.9 | 59.1 |

## 4. 失败分类

- 失败定义：episode 达到 max_steps=520 仍未完成任务目标（status=completed、success=False，任务级失败）。
- 基础设施错误（timeout / crash / websocket / model error）：0 —— 500 行账本全部 status=completed、attempt=1，
  journal 25690 次推理调用全部有完整时序字段。
- 失败分布：task0 3集、task1 0集、task2 5集、task3 5集、task4 4集、task5 9集、task6 9集、task7 0集、task8 8集、task9 6集

## 5. 推理延迟（三个口径，互不混用）

> **口径声明**：5-worker serving 延迟（rollout 期间 server 端实测）与 solo
> 纯模型延迟是不同测量边界，前者受 CPU 竞争影响，**不得写成 pure model
> latency**；H=10 部署形状的 solo 延迟也区别于 H=50 基准协议口径的 955.26 ms。

### 5.1 Pure model inference — solo 审计口径（H=10 部署形状）

```text
strict L0          : p50 661.42 ms | p95 662.36 | mean 661.27 | std 0.73 | n=30
infer_rgb (L2 API) : p50 659.88 ms
config             : H=10 | token_count=49 | warmup=5 | samples=30 | solo single process
source             : results/l0_latency_audit/libero_model_real_prompt_strict_l0.json (2026-09-28 13:08:21)
```

（对照：H=50 基准协议口径的正式 native 结果 955.26 ms p50，三轮一致性
955.16–955.36 ms，见 `results/corex_native_recovery/`；两口径形状不同，不可直接比较。）

### 5.2 Live server infer_rgb — 5-worker serving（rollout 全量 journal）

| 边界 (ms) | n | p50 | p95 | mean | std | min | max |
|---|---|---|---|---|---|---|---|
| model_inference_ms | 25690 | 1468.24 | 1583.25 | 1366.21 | 299.61 | 654.36 | 2294.37 |
| server_processor_ms | 25690 | 4.81 | 8.29 | 5.33 | 2.14 | 4.37 | 60.73 |
| preprocess_ms | 25690 | 2.62 | 3.73 | 2.87 | 1.23 | 2.42 | 45.01 |
| websocket_transport_ms | 25690 | 91.52 | 2247.34 | 584.64 | 786.90 | 2.06 | 4563.17 |
| websocket_e2e_ms | 25690 | 1591.94 | 3690.66 | 1956.18 | 871.55 | 661.01 | 6062.32 |

- journal 覆盖全程 2026-09-24 19:38:53 ～ 2026-09-29 07:15:54（含暂停/空闲窗口），共 25690 次推理调用，
  全程平均 239 次/h（活跃期显著更高，暂停期无调用拉低均值）。
- serving p50（1468.24 ms）显著高于 solo 审计（661.42 ms），已由独立审计定位为 8 核
  CPU 上 5 个 MuJoCo+osmesa worker 与 server 的 **CPU 竞争**，非 GPU/runtime
  退化：GPU 侧 SM 1000 MHz 满频、Mem 1600 MHz、pviol/tviol=0，非功耗/温度
  受限。详见 `docs/pi05_latency_955_vs_libero_audit.md`。

### 5.3 WebSocket E2E

```text
websocket_e2e_ms       : p50 1591.94 ms | p95 3690.66 | mean 1956.18
websocket_transport_ms : p50 91.52 ms
```

## 6. Episode 时长与吞吐

```text
elapsed_seconds : mean 539.0 | p50 453.3 | max 1604.9 | min 240.3
replans         : mean 56.9 | max 104.0
action_steps    : mean 282.8 | max 520.0 (limit 520)
journal span    : 107.6 h (含 09-28 11:54–15:53 审计暂停窗口)
campaign avg   : 239 inference calls/h (span includes pauses/idle)
```

## 7. 运行时间线

| 时间 | 事件 |
|---|---|
| 2026-09-24 17:01 | 正式 full500 启动（OFFICIAL PROTOCOL VALIDATION 通过后） |
| 2026-09-28 11:54 | graceful pause 安全暂停，进入延迟审计 |
| 2026-09-28 午间 | solo L0 延迟审计（955/661 vs serving 1468 → CPU 竞争）+ GPU 功耗/频率审计（非功耗受限） |
| 2026-09-28 15:53 | resume_libero.sh 恢复评测（5 workers 接力） |
| 2026-09-29 07:15:54 | 最后一集完成（500/500） |
| 2026-09-29 07:17:38 | 完整性封存 + 报告生成 + Gitee push |

## 8. 完整性与封存

- [PASS] completed 500/500（unique=500）
- [PASS] unique episodes = 500（merged ledger unique=500）
- [PASS] missing = 0（missing=0）
- [PASS] duplicates = 0（main ledger dup=0）
- [PASS] success + failure = 500（451+49=500）
- [PASS] no cross-ledger conflicts（conflicts=0）
- [PASS] infra errors (status=completed)（noncompleted=0）
- [PASS] summary completed_runs = 500（500）
- [PASS] summary successes matches ledger（451 vs 451）
- [PASS] summary missing = 0（0）
- [PASS] seed locked to 7（[7]）
- [PASS] precision bf16（['bf16']）

全部关键产物（主账本、10 个 worker 账本、summary、inference journal、
server/worker 日志、审计 JSON）的 sha256/大小/行数/mtime 已封存至
`results/libero_eval/final500_integrity.txt`；评测报告与 summary 已推送 Gitee，
本地与远程 HEAD 一致。

## 9. 结论

1. **PI0.5 在 MRC-V100 / CoreX 上完成 LIBERO-10 全量 500 episodes 正式评测，
   成功率 90.20%**（PI0.5 参考 92.40%，Δ -2.20 pp，仅数值对照）——
   ApxInf/CoreX 服务化部署在真实仿真任务上端到端可用。
2. **零基础设施错误**：500/500 全部正常完成，账本无缺失、无重复、无冲突；
   断点续跑机制（账本去重 + graceful pause/resume）经实战验证可靠。
3. **延迟三口径齐备**：solo 纯模型（H=10）661.42 ms p50；5-worker serving 1468.24 ms p50；
   WebSocket E2E 1591.94 ms p50。serving 延迟升高为 CPU 竞争所致（GPU 满频、
   无功耗墙），纯模型推理无 runtime 退化。
4. **数据封存与发布**：sha256 封存链完整，Gitee 远程与本地 HEAD 一致。
5. **后续**：真机部署验证；Stage 8 H2/H3 优化转正流程；GPU 功耗 A/B（待
   厂商确认 MRC-V100 Power Limit 默认值/上限后进行）。

## 10. 数据文件索引

| 文件 | 说明 |
|---|---|
| results/libero_eval/rollout_full500.jsonl | 377 KB，sha256 见 integrity 封存 |
| results/libero_eval/inference_timing.jsonl | 6577 KB，sha256 见 integrity 封存 |
| results/libero_eval/summary_full500.json | 2 KB，sha256 见 integrity 封存 |
| results/libero_eval/server.log | 24 KB，sha256 见 integrity 封存 |
| results/libero_eval/resume_state.json | 0 KB，sha256 见 integrity 封存 |
| results/libero_eval/environment_audit.txt | 13 KB，sha256 见 integrity 封存 |
| results/libero_eval/timing_audit_preliminary.json | 2 KB，sha256 见 integrity 封存 |
| results/libero_eval/README.md | 7 KB，sha256 见 integrity 封存 |
| results/l0_latency_audit/libero_model_real_prompt_strict_l0.json | 5 KB，sha256 见 integrity 封存 |

---

*本报告由 finalize500_daemon.py 依据账本 / inference journal / 审计 JSON 自动
生成，全部数字与账本逐项对账。*

