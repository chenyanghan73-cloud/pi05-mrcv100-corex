# PI0.5 Official Native / Unoptimized Benchmark (MRC-V100, CoreX 4.4.0)

Date: 2026-09-23 | Status: **VERIFIED NATIVE**

## 1. Official Result Definition (owner-confirmed)

```
Pre-Stage8 native/unoptimized ApxInf PI0.5
+
Stage 1-7 compatibility changes required to run on MRC-V100/CoreX
+
ApxInf native ExecutionPolicy::PreferGraph behavior
```

If native `PreferGraph` captures successfully on CoreX (it does), the actual
execution mode is CUDA Graph replay. This is native code behavior, NOT Stage 8
performance tuning. The Stage 8 ~147 ms result is a **tuned experiment** and is
**NOT** the official number.

## 2. Code State (recovery performed this session)

Pre-Stage8 recovery audit had established that the live tree contained Stage 8
tuning (H2 + H3) in three runtime files. This session executed the recovery:

| File | Action | Source | Verification |
|---|---|---|---|
| `crates/apxinf-cuda/src/kernels/attention.rs` | restored (H2 cfg widening + MQA routing, H3 MHA wrapper removed) | `attention.rs.stage8.bak` | byte-identical vs tar **and** vs `.bak` |
| `crates/apxinf-cuda/src/ffi/cublas.rs` | restored (H3 extern `apxinf_static_cublas_mha_bf16` removed) | `cublas.rs.stage8.bak` | byte-identical vs tar **and** vs `.bak` |
| `crates/apxinf-cuda/adapters/cublas_adapter.cu` | restored (H3 `apxinf_static_cublas_mha_bf16` adapter removed) | `cublas_adapter.cu.stage8.bak` | byte-identical vs `.bak` (sole source; tar contains no `adapters/`) |

Marker sweep after restore (0 hits each): `apxinf_static_cublas_mha_bf16`,
`cublas_mha_bf16`, `APXINF_COREX_STATIC_ATTN`, `corex` cfg residue in
attention.rs. Pre-existing upstream symbols (`cublas_mqa_bf16` under its
original `#[cfg(apxinf_cutlass_fmha)]` SM80-only gate,
`apxinf_static_cublas_mqa_bf16`, static MQA/MHA kernels) are pre-Stage8 code
and remain, exactly as in the pristine source.

Full-tree diff vs the pre-optimization tar (all 164 members): the only
difference is `crates/apxinf-model/Cargo.toml` — BENCHMARK_ONLY registration of
two Stage 8 example files, which do not enter the wheel (maturin builds the
cdylib only). All Stage 1-7 CoreX compatibility code (build wiring, ffi/cuda.rs,
graph.rs/backend.rs/workspace.rs, PreferGraph in runner.rs, BF16 GEMM path,
operator adapters, PI0.5 correctness fixes, PyO3 bindings) is untouched and
identical to the tar — i.e. the exact Stage-7-final state.

H1 (GEMM algo sweep) had already been reverted before this session and is
confirmed pristine by the same full-tree diff.

Tuned Stage 8 state preserved as experiment record:
`results/corex_native_recovery/tuned_source_snapshot/` (6 files),
`results/corex_native_recovery/tuned_wheel/apxinf_py_tuned_stage8.so`
(sha256 `413f2d9e…33c60`), `tuned_state_hashes.txt`.

## 3. Build

```bash
cd <APXINF_SOURCE_TREE>
export PATH="$HOME/.cargo/bin:$PWD/.venv/bin:/usr/local/corex/bin:$PATH"
export RUSTFLAGS='-L /usr/local/corex-4.4.0/lib64'
export LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64
.venv/bin/maturin develop --release --features extension-module,cuda,corex \
    -m crates/apxinf-py/Cargo.toml
```

- Build profile: **release** (`Finished release profile [optimized] in 3m 03s`)
- CoreX toolchain confirmed: `ApxInf CoreX mode: compiled 6 adapter(s) with /usr/local/corex/bin/clang++`
- Full log: `results/corex_native_recovery/native_release_build.log`
  (attempt 1 without `-m` failed on the root uv pyproject — kept as
  `native_release_build_attempt1_root_no_m.log`)

## 4. Correctness Recovery (vs Pre-Stage8 golden)

Fixed stage-5 inputs (`results/corex_stage8/baseline/golden_correctness.npz`,
captured from the pre-optimization wheel) re-run on the restored native build:

| Metric | Value |
|---|---|
| Output shape | [50, 32] |
| Finite | YES |
| max_abs_error | **0.0** |
| mean_abs_error | **0.0** |
| RMSE | **0.0** |
| cosine_similarity | **1.0** |
| Bitwise identical | **YES** |

**NATIVE RECOVERY CORRECTNESS: PASS** — the restored runtime reproduces the
Pre-Stage8 golden bit-for-bit (expected: H2/H3 are performance-only changes).
The benchmark run cross-checked the golden again inline (max_abs = 0, cosine = 1).

## 5. Runtime Integrity

| Check | Value |
|---|---|
| Real checkpoint (`<PI05_MODEL_DIR>`) | YES |
| Vision executed (different rgb → different output) | YES |
| Language / Prefix executed | YES |
| Action Expert executed (10 denoise steps) | YES |
| Transformer layers skipped | NO |
| Denoise steps | 10 |
| Cached final actions | NO |
| CPU fallback | NO |
| Required-path stub hits | 0 |
| Actual device | CUDA 0: MRC-V100-0x19 (compute 7.1, sm71, 16 SMs) |

## 6. Execution Policy

- Policy: native `ExecutionPolicy::PreferGraph` — **not** forced to Eager,
  capture logic untouched.
- Actual execution mode (read from runtime, fd-2 capture of Rust eprintln +
  timing signature): **GRAPH REPLAY**. Zero "graph capture unavailable"
  fallback messages across warmup + all 70+ inference calls.
- Note: historical Stage 7 logs printed "Execution: Eager" from a hardcoded
  string; the actual pre-Stage8 and current-restored mode is graph replay
  (this is native ApxInf behavior, not Stage 8 tuning).

## 7. OFFICIAL NATIVE / UNOPTIMIZED LATENCY RESULTS

Config: BF16, batch=1, views=2, 224x224, H=50, action_dim=32, denoise=10,
warmup=10, samples=30, fixed input + fixed noise, model load excluded
(load: 285.4 s). L0/L1 are Rust-internal timings (`benchmark_rust_layers`);
L2 is the Python API boundary (`infer_rgb`).

```
layer                 p50      p95      mean      std      min      max
L0_model           955.36   957.89   955.93     1.03   954.92   958.33
L1_rust            954.37   956.95   954.95     1.19   953.73   958.48
L2_python_api      955.69   956.81   955.58     0.95   954.05   957.36
```

- L1-L0: **-0.98 ms** — measurement noise / statistically indistinguishable
- L2-L1: **+1.32 ms**
- L2-L0: **+0.33 ms**

**OFFICIAL RESULT (p50): L0_model 955.36 ms | L1_rust 954.37 ms | L2_python_api 955.69 ms**

Performance tuning applied: **NO** — CoreX compatibility modifications only.

The result is consistent with the Stage 7 historical graph-replay
measurements (~954-955 ms), now re-measured fresh on the restored native code.

## 8. REFERENCE ONLY — NOT OFFICIAL

| Result | Value | Status |
|---|---|---|
| Stage 8 tuned experiment | ~147 ms | TUNED EXPERIMENT ONLY — NOT OFFICIAL |

The Stage 8 tuned state (H2 cuBLAS-decomposed MQA + H3 batched cuBLAS MHA)
remains fully preserved under `results/corex_native_recovery/tuned_*` and
`docs/corex_stage8_overnight_optimization_report.md`; it is documented as an
experiment record and is excluded from the official result.

## 9. Artifacts

| Artifact | Path |
|---|---|
| Report | `docs/corex_native_unoptimized_benchmark.md` |
| Source recovery check | `results/corex_native_recovery/source_recovery_check.txt` |
| Build log | `results/corex_native_recovery/native_release_build.log` |
| Correctness JSON | `results/corex_native_recovery/native_correctness.json` |
| Benchmark JSON | `results/corex_native_recovery/native_benchmark.json` |
| Benchmark log | `results/corex_native_recovery/native_benchmark.log` |
| Tuned snapshot | `results/corex_native_recovery/tuned_source_snapshot/`, `tuned_wheel/` |

## 10. Conclusion

All verification gates passed: H2/H3 reverted (byte-verified dual-source),
Stage 1-7 compatibility intact, release wheel rebuilt (CoreX toolchain),
correctness restored bit-for-bit vs the Pre-Stage8 golden, real checkpoint
with full vision/language/action execution, denoise=10, no CPU fallback,
0 stub hits, native PreferGraph executing as CUDA graph replay, and the
warmup=10 / samples=30 benchmark completed.

**FINAL STATUS: VERIFIED NATIVE**

