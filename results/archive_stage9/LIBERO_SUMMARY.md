# LIBERO SUMMARY — 截至 Stage9 归档

## 1. Baseline 正式 LIBERO-10 500 episodes

```text
10 tasks × 50 = 500 episodes
451 / 500 = 90.20% 成功率

协议: H=10, replan=5, seed=7, BF16, views=2, norm_stats used
0 infrastructure error

原始数据（只读核验，未修改）:
  results/libero_eval/rollout_full500.jsonl
  results/libero_eval/summary_full500.json   (overall_success_rate 0.902)
  results/libero_eval/final500_integrity.txt （sha256 integrity seal）
```

该 500 集已由 Gitee 仓库此前提交 `e027861` 收录（
`results/libero_eval/…` 于 release 仓库 tracked）。

## 2. H2 Smoke（gate，小规模）

```text
Smoke10:
  10/10 completed
  9 success（1 policy failure）
  0 infrastructure error
  results/libero_h2_smoke10/summary_h2_smoke10.json

Smoke50:
  50/50 completed
  49 success（1 policy failure）
  0 infrastructure error
  results/libero_h2_smoke50/summary_h2_smoke50.json
```

**注意：98% Smoke50 只属于小规模 observed rate，不能当作正式 LIBERO accuracy。**

## 3. H2 真实 LIBERO 性能（T49 输入）

```text
Baseline H10/T49 = 661.42 ms
H2       H10/T49 = 336.82 ms
speedup  = 1.96×
latency reduction = 49.08%

H2 correctness（真实 T49 固定输入 vs static 参照）:
  max_abs = 0.0078125 → PASS
  Graph Replay YES / CPU fallback NO / stub hits 0
```

## 4. H2 formal 500 episodes

```text
NOT RUN YET（本轮 runbook 明确禁止自动启动）
```
