# LIBERO Smoke50 Gate Report (H2 real-deployment validation, PHASE 7-8)

Date: 2026-09-29
Config: LIBERO-10, 10 tasks x 5 episodes = 50, H=10, replan=5, seed=7, BF16, views=2,
H2=ON (H2 wheel, MQA->cuBLAS), H3=OFF (adapter absent from source),
websocket server 127.0.0.1:8001 (shared with smoke10 run, ApxInf venv = H2 wheel),
norm_stats = pi05_model/norm_stats.json, LP_NUM_THREADS=1, 5 parallel workers.
Output dir (fully independent): results/libero_h2_smoke50/
Baseline-500 artifacts in results/libero_eval/: NOT touched.

## Gate checks

| Check | Result | Detail |
|---|---|---|
| 50/50 episodes completed | PASS | ledger rows 50, statuses all 'completed': True |
| unique (suite,task,trial) = 50, missing = 0, duplicates = 0 | PASS | unique=50 missing=0 dups=0 |
| every task 0..9 executed exactly 5 times | PASS | t0=5 t1=5 t2=5 t3=5 t4=5 t5=5 t6=5 t7=5 t8=5 t9=5 |
| malformed output = 0 | PASS | bad lines 0; rows with action_steps recorded: 50/50 |
| NaN / Inf in actions = 0 | PASS | non-finite checksums: 0 |
| infrastructure errors = 0 (orchestrator) | PASS | orchestrator final: ['[17:46:03] all workers done (fail=0)'] |
| model crash = 0 (server.log panic/ERROR/CUDA/Traceback) | PASS | count=0 |
| CPU fallback = NO (server.log) | PASS | 'fallback' mentions=0 |
| stub hits = 0 (server.log) | PASS | 'stub' mentions=0 |
| eager fallback = 0 (graph replay kept) | PASS | 'eager' mentions=0 |
| worker crash = 0 (worker logs) | PASS | Traceback/Killed count=0 |
| timeout = 0 (worker logs) | PASS | timeout mentions=0 |

## Observed smoke result (NOT a statistical accuracy claim)

- completed: 50/50; successes: 49/50; observed rate: 98.00%
- per-task (success/5, failure/5): t0=5/0 t1=5/0 t2=5/0 t3=5/0 t4=5/0 t5=4/1 t6=5/0 t7=5/0 t8=5/0 t9=5/0
- policy task failure episodes: [(5, 3, None, 104)] (task-level failure, NOT infrastructure)
- 50-episode observed rate must NOT be compared statistically with baseline 500-episode 90.20%.

## Serving latency (5-worker rollout serving, != pure model latency)

- inference calls recorded: 2669
- server model_inference_ms: {'n': 2669, 'p50': 817.71, 'p95': 942.77, 'mean': 757.59, 'std': 197.3, 'min': 327.17, 'max': 1491.0}
- server preprocess_ms: {'n': 2669, 'p50': 2.61, 'p95': 3.8, 'mean': 2.87, 'std': 1.18, 'min': 2.42, 'max': 23.66}
- websocket_e2e_ms (worker-side, incl. transport): {'n': 2669, 'p50': 837.72, 'p95': 1634.58, 'mean': 919.2, 'std': 375.17, 'min': 334.06, 'max': 3140.29}
- websocket_transport_ms: {'n': 2669, 'p50': 2.58, 'p95': 805.93, 'mean': 156.57, 'std': 310.16, 'min': 2.05, 'max': 2006.26}
- These are 5-worker contended serving latencies; the pure-model latency reference is
  the T49 solo benchmark in results/corex_h2_real_validation/real_t49/.

## Runtime notes

- Orchestrator: 10 sequential workers (max 5 parallel), launched 15:53-16:45, all done 17:46, fail=0.
- Server (127.0.0.1:8001) served smoke10 + smoke50 from 15:16 to 17:46 with 0 errors;
  its final log line is the clean close of the last worker connection at 17:46:01.
  The server process was observed stopped after run completion (no error/traceback logged;
  likely a side effect of terminal-session interruption between task resumptions, AFTER all
  50 episodes had completed and all ledgers/summaries were written).

## Files

- results/libero_h2_smoke50/rollout_h2_smoke50_w{1..10}.jsonl (per-worker ledgers, 5 rows each)
- results/libero_h2_smoke50/rollout_h2_smoke50.jsonl (merged, 50 rows)
- results/libero_h2_smoke50/summary_h2_smoke50.json
- results/libero_h2_smoke50/inference_timing.jsonl (server per-call timing)
- results/libero_h2_smoke50/orchestrator.log, logs_h2_smoke50/

## Verdict

SMOKE50 GATE = PASS
