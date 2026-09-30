# MRC-V100 BASELINE OFFICIAL-SHAPE RECHECK — FINAL SUMMARY

Date: 2026-09-29 | Directory: results/baseline_official_shape_recheck/

## PURPOSE
Independent re-execution of the official-shape baseline benchmark using the
SAME test chain and timing boundaries (L0_model / L1_rust / L2_python_api,
Rust-internal benchmark_rust_layers + Python perf_counter) that produced the
historical 955.26 ms (H=50/T=200, old parameters) and the previous
official-shape 626.68 ms — with workload unified to the current ApxInf
official doc shape: BF16 / batch=1 / H=10 / T=10 / views=2 / 224x224 /
flow_steps=10 / warmup=10 / samples=30 / solo / Graph Replay /
WebSocket OFF / MuJoCo OFF / LIBERO workers OFF / H2 OFF / H3 OFF.

This was NOT a reproduction attempt of 955 ms (that number belongs to the old
H=50/T=200 parameters); it re-validates the H10/T10 baseline reference.

## TRUE BASELINE EXECUTION (no env-var fakery)
- Restore Point B (H2) verified intact BEFORE the run; hashes recorded
  (h2_state_before.txt): attention.rs 490a765c…, h2.patch 3567a020…,
  installed H2 wheel edca65af…, ffi/cublas.rs 13203cfd…, H3 adapter ABSENT.
- The sealed Restore Point A BASELINE wheel (.so sha256
  356f654b702ab8a466ce35b36820844c2cec5bf20b7473ab26dc247e575cbd4f,
  byte-identical to the wheel that produced 626.68 ms) was loaded via
  PYTHONPATH isolation (baseline_pkg/). The venv was NEVER modified.
- In-log binary evidence: loaded .so resolved to baseline_pkg; H2 route
  marker string "APXINF_COREX_STATIC_ATTN" occurs 0 times in the baseline
  binary (H2 wheel contains 1) → the H2 MQA→cuBLAS route DOES NOT EXIST in
  the executed binary; attention path = original static kernel.
- APXINF_COREX_STATIC_ATTN env: None (unset). No fake OFF.

## INPUT / GOLDEN (read-only reuse)
- fixed_inputs_h10_t10.npz sha256 84fa1646… (asserted, unchanged)
- baseline_output_h10_t10.npz sha256 eee4f780… (asserted, unchanged)
- Model-internal shape confirmation: H=10 (action_horizon), T=10
  (token_count), output [10,32], views=2, image 224, max_token_len=200.

## RESULT (L0/L1/L2, ms, n=30, warmup=10, solo, steady-state Graph Replay)
| Layer | p50 | p95 | mean | std | min | max | Hz@p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| L0_model | 626.46 | 628.88 | 626.98 | 1.00 | 625.96 | 629.24 | 1.60 |
| L1_rust | 626.07 | 627.91 | 626.26 | 0.93 | 624.76 | 628.32 | 1.60 |
| L2_python_api | 626.24 | 627.10 | 626.23 | 0.75 | 624.94 | 628.22 | 1.60 |

GPU pre: util 0%, sm 1000MHz, mem 1600MHz, 38C, 22W, 68MiB (exclusive OK).
Load time 300.6 s (excluded from latency). 0 eager/fallback messages.

## REPRODUCTION vs PREVIOUS 626.68
- Current recheck L0 p50 = 626.46 ms
- Difference: -0.22 ms (-0.04 %) → well within 2 % tolerance (12.53 ms)
- **Reproduction: PASS → OFFICIAL-SHAPE BASELINE REPRODUCED = YES**
- Correctness vs reused golden: max_abs_diff 0.0, cosine 1.0 →
  BIT-IDENTICAL EXACT MATCH (same wheel + same inputs, deterministic);
  L0-L1 diff 0.20782471 (identical to the historical value by design);
  L1-L2 diff 0.0; shape [10,32]; finite PASS; CPU fallback NO;
  stub hits 0; Graph Replay YES; eager fallback 0.

## THREE-WAY REFERENCE TABLE
| Run | Shape | L0 p50 |
|---|---|---:|
| Historical large-shape baseline | H=50 / T=200 | 955.26 ms (audit repro 955.58) |
| Previous official-shape baseline | H=10 / T=10 | 626.68 ms |
| Current recheck (true baseline wheel) | H=10 / T=10 | **626.46 ms** |
| Orin official reference | H=10 / T=10 | 165.67 ms |
| Current MRC baseline / Orin | — | 3.78× |

## H2 ENVIRONMENT RESTORED (verified)
- Venv was never touched (PYTHONPATH isolation is per-process); re-verified
  after the run: attention.rs 490a765c…, h2.patch 3567a020…, installed H2
  wheel edca65af…, ffi/cublas.rs 13203cfd…, H3 adapter ABSENT (H2=ON,
  H3=OFF, Restore Point B intact).
- H2 sanity (H10/T10, installed H2 wheel, route ACTIVE, kill-switch unset):
  **L0 p50 = 329.17 ms** vs reference 329.37 ms (-0.06 %) → PASS;
  output [10,32], finite. No smoke10/50 rerun needed.
- Sealed experiment artifacts untouched (hashes re-verified):
  mrc_v100_baseline_h10_t10.json b54c3559…, baseline 500
  rollout_full500.jsonl 03d80f7b…, smoke50 cbfdaff4…, smoke10 5c869311…,
  T49 fixed input 23dae6eb….

## FILES
mrc_v100_baseline_h10_t10_recheck.json (= benchmark.json), benchmark.log,
environment.txt, input_sha256.txt, library_sha256.txt, correctness.json,
baseline_recheck_output_h10_t10.npz, h2_state_before.txt, baseline_pkg/
(isolated baseline wheel), h2_sanity/h2_sanity_h10t10.{json,log}.
Nothing under results/perf_fair_compare/ (or any prior results dir) was
modified — mrc_v100_baseline_h10_t10.json was NOT overwritten.

## STATUS
Baseline recheck complete + H2 environment restored + existing experiment
results unmodified. STOPPED as instructed — H3-v2 and 500-episode runs NOT
started; awaiting user review of this baseline recheck result.
