# PI0.5 MRC-V100 H2 REAL DEPLOYMENT VALIDATION — FINAL SUMMARY

Date: 2026-09-29 | Report: docs/pi05_h2_real_deployment_validation.md

## CONFIG
- H2: ON (MQA→cuBLAS, wheel edca65afbe74be9b30276ecec7ff5788b43ccc5b3790a1529a95540f81550b3b)
- H3: OFF (cublas_adapter.cu absent, ffi/cublas.rs == pristine baseline)
- Precision: BF16 | H: 10 | Real token count: 49 | Views: 2 | Flow steps: 10

## OFFICIAL SHAPE H10/T10
- Baseline: 626.68 ms → H2: 329.37 ms → Speedup: 1.90× (−47.44%)
- H2 correctness: PASS (max_abs 0.0039, cosine 0.9999974)

## REAL LIBERO SHAPE H10/T≈49
- Baseline (historical strict L0, H2 OFF): 661.42 ms (n=30, warmup=5, solo)
- Same-wheel static cross-check: 660.58 ms (L0 p50, n=30) — confirms reference
- H2 (real prompt/state/RGB/noise, solo, Graph Replay): L0 p50 = 336.82 ms
  (p95 341.46, mean 338.15, std 3.41, min 336.26, max 354.63, n=30; L1 335.98,
  L2 335.81)
- **Speedup: 1.96× | Latency reduction: 49.08%**
- Correctness (same fixed inputs, same wheel, static-kill-switch reference):
  PASS — L0 zero-patches max_abs 0.00390625 / cosine 0.99999224;
  L2 real-RGB max_abs 0.0078125 / cosine 0.99998714 (threshold 0.01 NOT relaxed)
- CPU fallback: NO | stub hits: 0 | eager fallback: 0 | Graph Replay: YES

## SMOKE10 (10 tasks × 1 episode)
- Completed: 10/10 | Success: 9 | Failure: 1 (task 9 = policy task failure)
- Infrastructure errors: 0 | Result: PASS (gate report: smoke10/GATE_REPORT.md)

## SMOKE50 (10 tasks × 5 episodes)
- Completed: 50/50 (unique 50, missing 0, duplicates 0) | Success: 49 | Failure: 1
  (task 5 trial 3 = policy task failure, 520/520 max_steps, episode ended normally)
- Observed rate: 98.00% (NOT a statistical accuracy claim vs baseline 90.20%)
- Infrastructure errors: 0 | crash 0 | timeout 0 | NaN/Inf 0 | CPU fallback NO |
  stub 0 | Result: PASS (gate report: smoke50/GATE_REPORT.md)
- Serving latency (2669 calls, 5-worker contended, != pure model latency):
  model_inference_ms p50 817.71 / p95 942.77; websocket_e2e_ms p50 837.72;
  transport p50 2.58; preprocess p50 2.61

## SAFETY
- Restore Point B intact: YES (attention.rs 490a765c… unchanged pre/post smoke)
- Source hashes unchanged: YES (patch 3567a020…, wheel edca65af…, fixed input
  23dae6eb…, golden outputs 80c2a45d… / c50d91c7… — no SOURCE DRIFT)
- H3 enabled: NO | H2+H3 INVALID wheel (40cec11b…): NOT INSTALLED
- Baseline 500 modified: NO (rollout_full500.jsonl 03d80f7b…,
  summary_full500.json 5b2c409c…, mtime 09-29 07:16, before this round)

## FINAL
- READY_FOR_H2_FORMAL500: **YES**
- Formal 500 automatically started: **NO** (awaits explicit user approval;
  will be a new independent experiment in a separate output directory)

## Artifacts
- results/corex_h2_real_validation/{00_environment.txt,00_wheel_feature_fix.md,
  real_t49/, correctness/, h10t10_revalidation/, smoke10/GATE_REPORT.md,
  smoke50/GATE_REPORT.md, FINAL_SUMMARY.md}
- results/libero_h2_smoke10/, results/libero_h2_smoke50/ (fully independent dirs)
- Sealed prior artifacts untouched: results/corex_stage8_rebuild/,
  results/perf_fair_compare/, results/l0_latency_audit/, results/libero_eval/
