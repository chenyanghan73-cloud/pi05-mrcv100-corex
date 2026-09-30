# LIBERO Smoke10 Gate Report (H2 real-deployment validation, PHASE 5-6)

Date: 2026-09-29
Config: LIBERO-10, 10 tasks x 1 episode, H=10, replan=5, seed=7, BF16, views=2,
H2=ON (wheel edca65af..., MQA->cuBLAS), H3=OFF (adapter absent from source),
websocket server at 127.0.0.1:8001 (independent log, ApxInf venv = H2 wheel),
norm_stats = pi05_model/norm_stats.json, LP_NUM_THREADS=1, 5 parallel workers.
Output dir (fully independent): results/libero_h2_smoke10/
Baseline-500 artifacts in results/libero_eval/: NOT touched.

## Gate checks — ALL PASS

| Check | Result |
|---|---|
| 10/10 episodes completed | PASS (ledger rows 10, statuses all 'completed') |
| unique (suite,task,trial) = 10, missing = 0, duplicates = 0 | PASS |
| every task 0..9 executed at least once | PASS (tasks covered 0-9) |
| infrastructure errors = 0 | PASS (orchestrator nonzero exits 0, fail=0) |
| model crash = 0 | PASS (server.log panic/ERROR/CUDA error = 0) |
| worker crash = 0 | PASS (worker logs Traceback/Killed = 0) |
| timeout = 0 | PASS (worker logs timeout = 0) |
| malformed output = 0 | PASS (all rows parse, action_steps recorded) |
| NaN / Inf in actions = 0 | PASS |
| CPU fallback = NO | PASS (server.log fallback count 0) |
| stub hits = 0 | PASS (server.log stub count 0) |
| eager fallback (graph replay kept) = 0 | PASS (server.log eager count 0) |
| H2 remains enabled | PASS (server served via H2 wheel edca65af...; no APXINF_COREX_STATIC_ATTN set) |
| H3 remains disabled | PASS (source: cublas_adapter.cu / ffi/cublas.rs == pristine baseline) |

## Observed smoke result (NOT a statistical accuracy claim)

- successes: 9/10 (tasks 0-8 success; task 9 policy task failure: 520 steps at
  max_steps, replans=104, completed=1/1 — task-level failure, not infra).
- 10-episode success rate must NOT be compared with the baseline 500-episode 90.20%.

## Runtime notes

- replans per episode: 34-104; inference per episode ran through the websocket
  serving path (5-worker contended), consistent with the historical serving model.
- Known incident during smoke10 (resolved, documented): worker ledger path bug —
  h2_smoke_eval.sh received a relative results dir which resolved under
  ApxInf-main/ApxInf-main/results/ after its internal cd; all artifacts were
  moved intact to results/libero_h2_smoke10/ and verified (10 ledgers, 10 rows);
  script fixed to realpath before smoke50. Also, editing the orchestrator script
  while it was running caused a benign bash parse error AFTER all workers
  finished (fail=0); merge was run manually and is recorded here.

## Files

- results/libero_h2_smoke10/rollout_h2_smoke10_w{1..10}.jsonl (per-worker ledgers)
- results/libero_h2_smoke10/rollout_h2_smoke10.jsonl (merged, 10 rows)
- results/libero_h2_smoke10/summary_h2_smoke10.json (9/10)
- results/libero_h2_smoke10/inference_timing.jsonl (server per-call timing)
- results/libero_h2_smoke10/server.log, orchestrator.log, logs_h2_smoke10/
- results/libero_h2_smoke10/worker_summaries_misplaced/ (per-worker summaries
  from the path-bug run, retained for provenance)

## Verdict

SMOKE10 GATE = PASS -> proceed to Smoke50 (PHASE 7).
