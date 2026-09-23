# PI0.5 BF16 Inference — CoreX Stage 8 Overnight Optimization Report

- **Date**: 2026-09-23
- **Device**: MRC-V100 (0x19, compute 7.1, sm_71, 16 SMs)
- **Software**: CoreX 4.4.0 (`/usr/local/corex-4.4.0/lib64`), ApxInf `apxinf` release wheel
- **Model**: real PI0.5 checkpoint (`<PI05_MODEL_DIR>`, load excluded from timing)
- **Result headline**: 955.27 → 147.12 ms (L0 p50, worst-of-two-rounds) = **−84.60 % / 6.49×**, correctness PASS (cosine 0.9999965, max_abs 0.0039)

---

## 1. System / Environment

| Item | Value |
|---|---|
| GPU | MRC-V100-0x19 (compute 7.1, 16 SMs) |
| CoreX | 4.4.0 |
| Build | `apxinf` release wheel (cargo release + maturin, clean rebuild) |
| Precision | BF16 |
| Execution mode | CUDA graph replay (in-process capture; **identical mode before and after**) |
| Batch / Views | 1 / 2 |
| Image | 224×224 (patch 14, prefix tokens 712) |
| Action horizon / dim | 50 / 32 |
| Denoise (flow) steps | 10 |
| Warmup / Samples | 10 / 30 (formal rounds), 5 / 15 (short trials) |
| Kill switch | `APXINF_COREX_STATIC_ATTN=1` restores the pre-Stage-8 static attention kernels |

Benchmark layers:
- **L0_model** — `ModelRunner._infer_patches` full model forward
- **L1_rust** — `infer_rgb` Rust entry point
- **L2_python_api** — `apxinf_py.ModelRunner.infer_rgb` Python API

## 2. Workload Validation (all PASS)

| Check | Status | Evidence |
|---|---|---|
| Real checkpoint | YES | `<PI05_MODEL_DIR>`, load 266–295 s (real weights) |
| Precision BF16 | YES | `model_variant=bf16` on every run |
| batch=1, views=2, 224×224, H=50, dim=32, denoise=10 | YES | recorded in `baseline/baseline.json` + `profiles/final_profile.json` config |
| Vision executed | YES | vision stage eager p50 58.0 ms (post-opt) |
| Language / prefix executed | YES | prefix stage eager p50 84.6 ms (post-opt) |
| Action Expert executed | YES | denoise stage eager p50 227.2 ms, **all 10 steps individually timed** |
| Transformer layers skipped | NO | full depth: language 18, action expert 18, vision 27 layers |
| Denoise steps reduced | NO | 10 measured steps (`denoise_steps_ms`, 10 entries before & after) |
| Cached final actions reused | NO | final output differs from golden by max_abs 0.0039 (fresh compute); golden itself was bitwise-deterministic (max_abs 0.0) pre-optimization |
| Fake output | NO | output distribution real (−0.957…0.996), matches golden to BF16 kernel-swap tolerance |
| CPU fallback | NO | operator matrix 42/42 PASS, 0 required-path stub hits |
| Model load excluded | YES | timing wraps inference calls only |
| Execution mode preserved | YES | graph replay before (955.27 ≈ phase-2 graph 954.1 vs eager 1224.9) and after (146.1 ≈ graph 145.9 vs eager 409.3) |

## 3. Correctness (final wheel, fixed stage-5 inputs, vs pre-optimization golden)

Source: `results/corex_stage8/final/final_correctness.json` (golden SHA-256/16 `a7835d873fc65ddd`).

| Metric | Value | Envelope | Result |
|---|---|---|---|
| Output shape | [50, 32] (= golden) | — | PASS |
| Finite | true | — | PASS |
| Cosine similarity | 0.9999965 | ≥ 0.9999 | PASS |
| Max abs error | 0.00390625 | ≤ 0.01 | PASS |
| Mean abs error | 0.00030715 | — | PASS |
| RMSE | 0.00048942 | — | PASS |

Rounds 1 & 2 independently reproduce cosine 0.9999965 / max_abs 0.00390625 / finite.
The 0.0039 max-abs deviation is exactly one BF16 ulp step at this magnitude — expected
from reordering attention arithmetic (decomposed cuBLAS GEMM + softmax vs fused serial
static kernel). Kernel-level A/B cross-checks: cosine ≥ 0.9999966, max_abs ≤ 3.05e-5.
Eager vs graph-replay outputs are **bitwise identical** (cosine 1.0, max_abs 0.0).

## 4. Final Latency (formal rounds, warmup=10, samples=30, ms)

`final_round2` (latest formal round, full distribution):

| layer | p50 | p95 | mean | std | min | max |
|---|---|---|---|---|---|---|
| L0_model | 147.12 | 148.53 | 147.18 | 0.88 | 145.99 | 148.88 |
| L1_rust | 146.83 | 147.99 | 146.68 | 1.03 | 145.26 | 148.16 |
| L2_python_api | 146.12 | 148.73 | 146.82 | 1.58 | 145.40 | 152.40 |

`final_round1` (p50): L0 146.74 / L1 145.42 / L2 146.87.

Layer deltas (round 2): L1−L0 = **−0.28 ms**, L2−L1 = **−0.71 ms**, L2−L0 = **−0.99 ms** —
all negative and smaller than one std (~1–1.6 ms) ⇒ measurement noise / statistically
indistinguishable. (Baseline also measured L1−L0 = −1.29 ms — the three layers time the
same computation through adjacent entry points.)

## 5. Before vs After (BEFORE = original release baseline; AFTER = worst-of-two-rounds p50, conservative)

| layer | BEFORE (ms) | AFTER (ms) | reduction (ms) | reduction (%) | speedup |
|---|---|---|---|---|---|
| L0_model | 955.27 | 147.12 | 808.15 | 84.60 % | **6.49×** |
| L1_rust | 954.03 | 146.83 | 807.20 | 84.61 % | **6.50×** |
| L2_python_api | 954.30 | 146.87 | 807.43 | 84.61 % | **6.50×** |

- BEFORE source: original release baseline (Stage 7 formal, user-specified). Stage 8
  Phase 1 independently reproduced 955.76 / 954.47 / 954.69 (within 0.08 %) — consistent.
- **Total reduction ≈ 808 ms, ≈ 84.6 %, overall speedup ≈ 6.5×.**

## 6. Stability (round 1 vs round 2, p50)

| layer | round1 | round2 | difference |
|---|---|---|---|
| L0_model | 146.74 | 147.12 | 0.26 % |
| L1_rust | 145.42 | 146.83 | 0.97 % |
| L2_python_api | 146.87 | 146.12 | 0.51 % |

All ≤ 2 % ⇒ **Stable: YES** — no third round required. Correctness identical in both
rounds (cosine 0.9999965, max_abs 0.00390625).

## 7. Optimizations

### Accepted

**H2 — cuBLAS-decomposed MQA attention (prefix + action expert)**
- Hotspot: serial static `mqa_bf16` kernel — per-(token,head) serial loop over keys with
  single-block softmax; prefix MQA 16.391 ms/call (712×712, 8 heads, head_dim 256),
  denoise MQA 1.950 ms/call (50 q × 762 k) × 18 layers × 10 steps.
- Change: decompose MQA into QKᵀ GEMM + row softmax + AV GEMM on cuBLAS (BF16).
- Result: prefix 0.331 ms/call (**49.5×**), denoise 0.125 ms/call (**15.6×**);
  end-to-end L0 955.76 → 342.18 (−64.2 %) in trial `h2_cublas_mqa`.

**H3 — cuBLAS batched MHA attention (vision tower)**
- Hotspot: static `mha_bf16` in the 27-layer vision tower — 7.495 ms/call
  (2 batches × 256 tokens, 16 heads, head_dim 72).
- Change: `cublasGemmStridedBatchedEx` batched QKᵀ/AV + softmax.
- Result: 0.254 ms/call (**29.5×**); combined end-to-end L0 955.76 → 147.42 (−84.6 %)
  in trial `h2h3_cublas_attn` (final configuration).

### Rejected / Reverted

**H1 — cublasGemmEx algo sweep (per-shape tactics)**
- Autotuned 20 shape-keys × ~90 algos into a tactics DB; combined trial
  `h1h2h3_with_tactics` reached L0 145.65 vs 147.42 (≈1.2 %) **only** via an explicit
  `tactics=` path that the Stage 7 benchmark / production path does not use.
- Decision: REVERT. All 4 touched files restored from `.stage8.bak` and diff-verified
  byte-identical: `cublas.rs`, `gemm/bf16.rs`, `providers/mod.rs`, `tuning/db.rs`.
  Tactics DB kept as `trials/h1_algosweep/tactics.json.unused` for future reference.

## 8. Bottleneck Analysis

### Before optimization (phase-2 profile, pre-optimization wheel)

Eager stage decomposition (p50): vision 251.7 / prefix 360.9 / modulation 58.1 /
denoise 547.0 ms (all 10 steps individually measured); GEMMs totalled only ~90 ms.
Kernel A/B isolated the serial static attention kernels:

| kernel | shape | static ms/call | cuBLAS ms/call | speedup |
|---|---|---|---|---|
| prefix MQA | 712q×712k, 8h, d=256 | 16.391 | 0.331 | 49.5× |
| denoise MQA | 50q×762k, 8h, d=256 | 1.950 | 0.125 | 15.6× |
| vision MHA | 2×256 tok, 16h, d=72 | 7.495 | 0.254 | 29.5× |

**Original largest bottleneck: serial static attention kernels (~75–80 % of graph
time)** — per-(token,head) serial key loops with single-block softmax, ~848 ms of the
~1,225 ms eager forward.

### After optimization (final profile, final wheel)

| stage (eager p50) | before | after | Δ |
|---|---|---|---|
| vision | 251.7 | 58.0 | −77.0 % |
| prefix | 360.9 | 84.6 | −76.6 % |
| modulation | 58.1 | 73.7 | unchanged code (distributions overlap 55.8–123.6 vs 58.1–90.0 — noise) |
| denoise (precomputed) | 547.0 | 227.2 | −58.5 % |
| eager full inference | 1224.9 | 409.3 | −66.6 % |
| graph replay | 954.1 | 145.9 | −84.7 % |

Graph-update replay (dynamic prefix) 146.3 ms — same as static graph. Eager and graph
outputs bitwise identical.

**Remaining largest bottleneck: the denoise loop** (10 flow steps, M=50 GEMM
efficiency) — 227.2 ms of the 727.0 ms post-optimization eager stage sum; modulation
precompute 73.7 ms eager (unchanged code, high timing variance). These are future-work
candidates (fusion / precompute-outside-graph / larger-M batching), intentionally out
of scope for Stage 8.

## 9. Deliverables / Files

| File | Content |
|---|---|
| `docs/corex_stage8_overnight_optimization_report.md` | this report |
| `results/corex_stage8/final_benchmark.json` | final latency (both rounds), stability, before/after, workload validation, final correctness |
| `results/corex_stage8/optimization_trials.json` | every trial (baseline repro, H2, H2+H3, H1+H2+H3, rounds 1–2) with keep/revert decisions |
| `results/corex_stage8/profile_breakdown.json` | before/after stage decomposition, eager vs graph, kernel-level A/B |
| `results/corex_stage8/final/STAGE8_FINAL_REPORT.md` | working log with all intermediate numbers |
| `results/corex_stage8/final/TERMINAL_SUMMARY.txt` | terminal summary block |
| `results/corex_stage8/final/final_correctness.json` | full final correctness metrics |
| `results/corex_stage8/baseline/golden_correctness.npz` | fixed inputs + pre-optimization golden output (keys: golden/noise/rgb/tokens) |
| `results/corex_stage8/scripts/` | `stage8_baseline.py`, `stage8_trial_bench.py`, `stage8_autotune.py`, `stage8_analyze_tuning.py` |
| `crates/apxinf-model/examples/pi05_stage8_profile.rs` | observational stage profiler example (not in the wheel) |
| `crates/apxinf-model/examples/pi05_stage8_attn_bench.rs` | kernel A/B bench example (not in the wheel) |
| `docs/pi05_corex_operator_matrix.md` | operator/stub audit (42/42 PASS, 0 hits, no CPU fallback) |

## 10. Reproduction

```bash
cd <APXINF_SOURCE_TREE>
export LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64

# formal final benchmark (loads model, 10 warmup + 30 timed, L0/L1/L2 + correctness)
.venv/bin/python results/corex_stage8/scripts/stage8_trial_bench.py \
    --tag final_round3 --mode formal

# kernel-level A/B (static vs cuBLAS attention; Rust example, not in the wheel)
cargo run --release --features cuda,corex --example pi05_stage8_attn_bench

# stage decomposition + eager vs graph (Rust example, not in the wheel)
cargo run --release --features cuda,corex --example pi05_stage8_profile

# kill switch: restore pre-Stage-8 static attention kernels
APXINF_COREX_STATIC_ATTN=1 .venv/bin/python <bench>
```

---

**FINAL STATUS: VERIFIED** — workload unmodified and fully executed, correctness within
BF16 kernel-swap tolerance, 955.27 → 147.12 ms (−84.60 %, 6.49×), stable across two
formal rounds, all artifacts on disk.


