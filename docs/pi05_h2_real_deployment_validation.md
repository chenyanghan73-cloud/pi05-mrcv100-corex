# PI0.5 MRC-V100 H2 Real-Deployment Validation Report

- Date: 2026-09-29
- Scope: H2 (MQA→cuBLAS attention) real LIBERO deployment-shape validation —
  real T≈49 performance benchmark, real-input correctness, LIBERO smoke10 +
  smoke50 rollout stability. **Formal 500-episode run NOT started (requires
  explicit user approval).**
- Hardware/software: Iluvatar MRC-V100-0x19 (sm71, 16 SMs), CoreX 4.4.0,
  ApxInf .venv Python 3.12.13, rustc 1.98.1, BF16.
- Config: H=10, real token_count=49, views=2, 224×224, flow_steps=10, batch=1,
  solo / Graph Replay (benchmarks); LIBERO-10, replan=5, seed=7 (smoke).

## 0. Wheel feature-fix (deployment blocker, fixed & revalidated)

The Stage8 H2 wheel (714c8811…) was built without the `sentencepiece` cargo
feature, so `apxinf_py.SentencePieceTokenizer` was missing and the AutoPolicy /
websocket-server path (used by LIBERO rollout) could not load. Fixed by
rebuilding from the **unchanged** Restore-Point-B H2 source with the completed
feature set (`extension-module,cuda,corex,sentencepiece`):

- H2 source `attention.rs` sha256 unchanged (490a765c…) before/after; H3
  adapter still absent (files == pristine baseline).
- New wheel sha256 `edca65afbe74be9b30276ecec7ff5788b43ccc5b3790a1529a95540f81550b3b`
  (archived: results/corex_stage8_rebuild/h2/build/apxinf_py_h2_sp...so).
- H10/T10 revalidation on the new wheel (independent output dir, sealed
  Stage8 artifacts untouched): vs baseline golden max_abs 0.00390625 /
  cosine 0.9999974 (identical to the old H2 wheel ⇒ numerical path unchanged);
  L0 p50 329.21 ms (history 329.37 ms, +0.05% spread); Graph Replay 0 eager.
- Full record: results/corex_h2_real_validation/00_wheel_feature_fix.md

## 1. Real LIBERO T≈49 inputs (PHASE 1)

Replicates the historical formal audit (results/l0_latency_audit/, Test B2)
exactly: real task-0 instruction "put both the alphabet soup and the tomato
sauce in the basket", discretized zero state (8-dim, discrete_state=True),
seed=0 RGB (2×224×224×3), seed=0 noise (10×32), BF16.

Verified REAL values (printed from the loaded runner, not CLI args):
action_horizon=10, **token_count=49** (max_token_len=200), views=2,
image (2,224,224,3) NHWC, state (8,), noise (10,32) f32, flow_steps=10, bf16.

Fixed-input archive: results/corex_h2_real_validation/real_t49/
fixed_inputs_real_t49.npz (sha256 23dae6ebf54ef04d470735214aca7ff3f6b0b5408a169f02a904da5a768608ec),
shared byte-identically by the H2 run and the static reference run.

## 2. Baseline T≈49 reference (PHASE 2)

Historical formal audit (H2 OFF), reused as the official reference
(results/l0_latency_audit/libero_model_real_prompt_strict_l0.json, 2026-09-28):

- strict L0: p50 **661.42 ms**, p95 662.36, mean 661.27, std 0.73, min 660.12,
  max 663.00, n=30, warmup=5, solo.
- No wheel swap was performed for this round (avoids breaking the H2 env).
- Additional same-wheel cross-check: kill-switch static run (below) reproduced
  660.58 ms (−0.84 ms vs history, 0.13%) — baseline reference confirmed valid,
  no system-level regression in the current environment.

## 3. H2 real T≈49 performance (PHASE 3)

Protocol: BF16, H=10, T=49, views=2, flow_steps=10, batch=1, solo,
Graph Replay, warmup=10 / samples=30 (warmup outside every timed region;
historical audit used warmup=5 — steady-state p50 comparable).
GPU exclusive (pre-check util 0%, 68 MiB residual), WebSocket/MuJoCo/LIBERO
workers OFF.

| Layer | p50 | p95 | mean | std | min | max | Hz@p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| L0_model | **336.82** | 341.46 | 338.15 | 3.41 | 336.26 | 354.63 | 2.97 |
| L1_rust | 335.98 | 337.48 | 336.27 | 0.68 | 335.43 | 338.19 | 2.98 |
| L2_python_api | 335.81 | 336.77 | 335.99 | 0.49 | 335.46 | 337.40 | 2.98 |

(n=30 each; artifacts: results/corex_h2_real_validation/real_t49/
h2_t49_benchmark.json + .log)

## 4. Real-input correctness (PHASE 4)

Method: H2 output vs kill-switch static output on the same wheel + same fixed
inputs. The static attention path is untouched by the H2 patch, and
kill-switch == baseline-wheel output was proven bitwise (max_abs 0.0) in the
Stage8-rebuild round; the static T49 p50 (660.58 ms ≈ historical 661.42 ms)
re-confirms runtime equivalence. Threshold: max_abs ≤ 0.01 (formal H2
historical threshold, NOT relaxed).

| Entry | max_abs_diff | mean_abs_diff | cosine | ≤0.01? | Verdict |
|---|---:|---:|---:|---|---|
| L0 zero-patches (state=0) | 0.00390625 | 0.00045605 | 0.99999224 | YES | PASS |
| L2 real RGB pipeline | 0.0078125 | 0.00051768 | 0.99998714 | YES | PASS |

Execution evidence (H2 run): CPU fallback = NO, required stub hits = 0,
eager fallback messages = 0, Graph Replay = YES (sub-ms std, 0 eager).
Artifact: results/corex_h2_real_validation/correctness/h2_vs_baseline_real_t49.json


## 5. LIBERO smoke10 (PHASE 5-6)

Protocol: LIBERO-10, 10 tasks × 1 episode, H=10, replan=5, seed=7, BF16,
views=2, H2=ON, H3=OFF, websocket serving, norm_stats.json, 5 parallel workers,
LP_NUM_THREADS=1. Output dir results/libero_h2_smoke10/ (fully independent;
results/libero_eval/ baseline-500 artifacts untouched).

| Test | Episodes | Completed | Infra errors | Successes (observed) | Result |
|---|---:|---:|---:|---:|---|
| Smoke10 | 10 | 10/10 | 0 | 9/10 | PASS |

- All gate checks PASS (see results/corex_h2_real_validation/smoke10/GATE_REPORT.md):
  unique 10, missing 0, duplicates 0, crash 0, timeout 0, malformed 0, NaN/Inf 0,
  CPU fallback NO, stub 0, eager 0, H2 enabled, H3 disabled.
- The single failure (task 9) is a **policy task failure** (520 steps at
  max_steps = episode limit reached, completed normally), NOT infrastructure.
- Observed 9/10 is NOT a statistical accuracy claim vs the 500-episode 90.20%.

## 6. LIBERO smoke50 (PHASE 7-8)

Protocol: same as smoke10 with 10 tasks × 5 episodes = 50. Output dir
results/libero_h2_smoke50/. Orchestrator: 10 workers, max 5 parallel,
15:53–17:46, fail=0.

| Test | Episodes | Completed | Infra errors | Successes (observed) | Result |
|---|---:|---:|---:|---:|---|
| Smoke50 | 50 | 50/50 | 0 | 49/50 (98.00%) | PASS |

- All gate checks PASS (see results/corex_h2_real_validation/smoke50/GATE_REPORT.md):
  unique 50, missing 0, duplicates 0, every task exactly 5/5, crash 0,
  timeout 0, malformed 0, NaN/Inf 0, CPU fallback NO, stub 0, eager 0,
  H2 enabled, H3 disabled.
- Per-task success/5: t0=5 t1=5 t2=5 t3=5 t4=5 t5=4 t6=5 t7=5 t8=5 t9=5.
- The single failure (task 5, trial 3, "pick up the book and place it in the
  back compartment of the caddy") is a **policy task failure** (520/520
  max_steps, 104 replans, episode ended normally), NOT infrastructure.
- Observed 98.00% is NOT a statistical accuracy claim vs the 500-episode 90.20%.

Serving latency collected over 2669 inference calls — this is **5-worker
contended rollout serving latency, NOT pure model latency** (pure-model
reference is the solo T49 benchmark above):

| Metric (ms) | p50 | p95 | mean | min | max |
|---|---:|---:|---:|---:|---:|
| server model_inference_ms | 817.71 | 942.77 | 757.59 | 327.17 | 1491.00 |
| server preprocess_ms | 2.61 | 3.80 | 2.87 | 2.42 | 23.66 |
| websocket_e2e_ms (worker side) | 837.72 | 1634.58 | 919.20 | 334.06 | 3140.29 |
| websocket_transport_ms | 2.58 | 805.93 | 156.57 | 2.05 | 2006.26 |


## 7. Safety & integrity (PHASE 11-13)

| Item | Status | Evidence |
|---|---|---|
| Restore Point B intact | YES | attention.rs sha256 490a765cf4e167bc9f8d2b51a665bb543372f1f424efe3ae363b60216d793ee2 == post_h2 snapshot (pre-smoke == post-smoke) |
| H2 patch unchanged | YES | h2.patch sha256 3567a020be2a1deeaed0bfe4ef6e316476760db0c830991c87c8a5fe89972e67 |
| Installed wheel = archived H2 build | YES | .so sha256 edca65afbe74be9b30276ecec7ff5788b43ccc5b3790a1529a95540f81550b3b == apxinf_py_h2_sp...so ("Restore Point B v2") |
| Fixed T49 input unchanged | YES | fixed_inputs_real_t49.npz sha256 23dae6ebf54ef04d470735214aca7ff3f6b0b5408a169f02a904da5a768608ec |
| T49 golden outputs sealed | YES | h2_t49_output.npz 80c2a45d…, static_reference_t49_output.npz c50d91c7… |
| H3 enabled | NO | cublas_adapter.cu ABSENT; ffi/cublas.rs sha256 13203cfdb0c7ab272992b2f1ba9ca1fede16af23972da85e13f21e50be7cb8e8 == pristine baseline |
| Baseline 500 modified | NO | rollout_full500.jsonl sha256 03d80f7be6c9a21f7083284fa48a29f075b153e838b4270873cc2ac9d8c9977b, summary_full500.json 5b2c409cfd6f02a069548dbca8f19d551e7eb9d94e86925b50ffd8059212459d (mtime 2026-09-29 07:16, before this round) |
| Source drift | NONE | all pre-smoke vs post-smoke hashes identical (checked after smoke50 completion) |
| H2+H3 INVALID wheel (40cec11b…) | NOT INSTALLED | forbidden; remains archived only |

## 8. Conclusion

| Variant | H | T | H2 | L0 p50 | Correctness |
|---|---:|---:|---|---:|---|
| MRC Baseline official-shape | 10 | 10 | OFF | 626.68 ms | PASS |
| MRC H2 official-shape | 10 | 10 | ON | 329.37 ms | PASS (max_abs 0.0039, cosine 0.9999974) |
| MRC Baseline real LIBERO | 10 | ≈49 | OFF | 661.42 ms | PASS (reference) |
| MRC H2 real LIBERO | 10 | ≈49 | ON | **336.82 ms** | **PASS** (max_abs 0.0078, cosine 0.9999871, real RGB) |

Real-deployment shape H10/T≈49, baseline → H2:

- **speedup = 1.96×** (661.42 / 336.82; 1.9613× vs the same-wheel static
  cross-check 660.58 ms)
- **latency reduction = 49.08%**

| Rollout test | Episodes | Completed | Infra errors | Result |
|---|---:|---:|---:|---|
| Smoke10 | 10 | 10/10 | 0 | PASS |
| Smoke50 | 50 | 50/50 | 0 | PASS |

All gates passed: T49 performance (336.82 ms, 1.96×), T49 real-input
correctness (≤0.01 threshold, NOT relaxed), smoke10 (10/10, 0 infra errors),
smoke50 (50/50, 0 infra errors, 0 crashes, 0 NaN/Inf, no CPU fallback, no
stub hits, Graph Replay held throughout, H2 stayed enabled, H3 stayed
disabled). No source drift. Baseline 500 untouched.

**READY_FOR_H2_FORMAL500 = YES** — but per the task rules the formal
500-episode H2 run was **NOT started**; it requires explicit user approval.
If approved it will be a new independent experiment in a separate output
directory (baseline OFF: 451/500 = 90.20% vs H2 ON: TBD).

