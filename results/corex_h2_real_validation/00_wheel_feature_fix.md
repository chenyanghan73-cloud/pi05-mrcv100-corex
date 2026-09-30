# H2 Wheel Feature-Fix Record (2026-09-29, PHASE 1 blocker)

## Symptom
First T49 real-input run (`scripts/h2_real_t49_bench.py --mode h2`) failed during
`AutoPolicy.from_pretrained`:

```
AttributeError: module 'apxinf_py' has no attribute 'SentencePieceTokenizer'
```

## Root cause
- `crates/apxinf-py/src/lib.rs` gates the tokenizer bindings behind the
  opt-in cargo feature `sentencepiece` (lib.rs lines 47/88/94/1283;
  pyclasses `HfTokenizer` + `SentencePieceTokenizer`).
- The Stage8 H2 wheel (sha256 714c8811ed3f84782304959990f6f66c...) was built
  with `--features extension-module,cuda,corex` — WITHOUT `sentencepiece`.
- Evidence: readelf symbol count for "sentencepiece":
  - baseline wheel (356f654b702ab8a4..., results/corex_stage8_rebuild/backup_baseline/wheel/): 1308 symbols
  - H2 wheel      (714c8811ed3f8478..., results/corex_stage8_rebuild/h2/build/):              0 symbols
- The Stage8 H10/T10 validation used `ModelRunner.load()` (no tokenizer), so
  the gap was invisible; the websocket server / AutoPolicy path (used by the
  500-episode baseline eval and by this round's LIBERO smoke) requires
  `SentencePieceTokenizer`.

## Decision
Rebuild the wheel from the UNCHANGED Restore Point B H2 source with the
feature set completed:

```
maturin develop --release --features extension-module,cuda,corex,sentencepiece
```

This is a BUILD-CONFIG fix, NOT an H2 modification:
- `crates/apxinf-cuda/src/kernels/attention.rs` stays byte-identical to the
  post_h2 snapshot (sha256 490a765cf4e167bc9f8d2b51a665bb543372f1f424efe3ae363b60216d793ee2)
  — verified before AND after the rebuild.
- No other Rust/CUDA source is touched.

## Mandatory re-validation after rebuild (because the wheel binary changes)
1. attention.rs hash unchanged (else STOP).
2. readelf sentencepiece symbol count > 0; `python -c "import apxinf_py; apxinf_py.SentencePieceTokenizer"` works.
3. H10/T10 correctness re-run vs baseline golden (max_abs_diff <= 0.01, cosine >= 0.9999) — MUST PASS.
4. H10/T10 performance re-run (expect ~329 ms L0 p50, within normal spread).
5. Archive new wheel (h2_sp) + hashes; keep the old 714c8811 wheel archived.
Only after all pass: T49 benchmark/correctness + LIBERO smoke proceed on the new wheel.

## Archives
- old H2 wheel (no sentencepiece): results/corex_stage8_rebuild/h2/build/apxinf_py_h2.cpython-312-aarch64-linux-gnu.so (714c8811...) — retained, marked superseded
- new H2+sentencepiece wheel: results/corex_stage8_rebuild/h2/build/apxinf_py_h2_sp.cpython-312-aarch64-linux-gnu.so
  sha256 = edca65afbe74be9b30276ecec7ff5788b43ccc5b3790a1529a95540f81550b3b

## Build outcome (2026-09-29)
- build log: results/corex_stage8_rebuild/h2/build/build_sp.log
- command: `cd crates/apxinf-py && PATH=/usr/local/corex/bin:$PATH LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64 ../../.venv/bin/maturin develop --release --features extension-module,cuda,corex,sentencepiece`
- Finished release in 5m38s; installed into .venv (editable), patchelf rpath warning identical to previous build (harmless).

## Post-build verification — ALL PASS
1. attention.rs sha256 unchanged: 490a765cf4e167bc9f8d2b51a665bb543372f1f424efe3ae363b60216d793ee2 (== post_h2 snapshot) — H2 source untouched.
2. cublas_adapter.cu / ffi/cublas.rs still == pristine baseline (H3 still absent).
3. readelf sentencepiece symbol count: 654 (>0). `import apxinf_py` exposes SentencePieceTokenizer + ModelRunner.
4. H10/T10 correctness re-run (results/corex_h2_real_validation/h10t10_revalidation/, sealed perf_fair_compare untouched):
   - vs baseline golden, same fixed_inputs_h10_t10.npz (sha256 84fa1646...):
     max_abs_diff = 0.00390625 (<= 0.01 PASS; IDENTICAL to the old 714c8811 wheel's 0.0039)
     mean_abs_diff = 0.0002297617
     cosine_similarity = 0.9999973906514394 (>= 0.9999 PASS; identical to old 0.9999974)
     => the sentencepiece feature adds only the tokenizer binding; the H2 MQA->cuBLAS
        numerical path is unchanged (same BF16 1-ULP envelope).
5. H10/T10 performance re-run: L0_model p50 = 329.21 ms (history 329.37 ms, delta +0.05%,
   within spread); L1 328.92 / L2 328.76; 0 eager-fallback messages, sub-ms std
   => steady-state Graph Replay confirmed.

## Status
The installed wheel (edca65af...) is now the ACTIVE H2 build ("Restore Point B v2"):
- H2 = ON (MQA->cuBLAS), H3 = OFF (adapter absent), sentencepiece = ON (deployment parity with the baseline wheel).
- Previous sealed H2 artifacts (714c8811 wheel + mrc_v100_h2_h10_t10.json 329.37 ms) remain archived and unmodified.

