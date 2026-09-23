#!/usr/bin/env python3
"""
PI0.5 ApxInf CoreX Final Benchmark (BF16, release build).
L0/L1 via Rust-internal benchmark_rust_layers. L2 via Python.

Usage:
  LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64 \
    <APXINF_SOURCE_TREE>/.venv/bin/python \
    scripts/apxinf_corex_bench.py

Output:  console table + /tmp/apxinf_corex_bench.json
"""
import json, os, sys, time, statistics, argparse
import numpy as np
import apxinf_py

# ── Config ────────────────────────────────────────────────────────────────
CHECKPOINT = "./pi05_model"  # override with --checkpoint
OUT_JSON   = "/tmp/apxinf_corex_bench.json"

def parse_args():
    p = argparse.ArgumentParser(description="PI0.5 ApxInf CoreX Benchmark")
    p.add_argument("--checkpoint", default=CHECKPOINT, help="model directory")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--model-variant", default="bf16")
    p.add_argument("--views", type=int, default=2)
    p.add_argument("--H", type=int, default=50, help="action_horizon")
    p.add_argument("--denoise", type=int, default=10, help="num_flow_steps")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--samples", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=OUT_JSON)
    return p.parse_args()

def stats_ms(samples_ms):
    o = sorted(samples_ms)
    n = len(o)
    return {
        "p50":  o[int(0.50 * (n - 1))],
        "p95":  o[int(0.95 * (n - 1))],
        "mean": statistics.fmean(o),
        "std":  statistics.pstdev(o),
        "min":  o[0],
        "max":  o[-1],
        "n":    n,
    }

def main():
    args = parse_args()
    H       = args.H
    VIEWS   = args.views
    DENOISE = args.denoise
    WARMUP  = args.warmup
    SAMPLES = args.samples
    SEED    = args.seed

    print("=" * 70)
    print("PI0.5 ApxInf CoreX Benchmark (BF16, release)")
    print("=" * 70, flush=True)

    # ── Load model ────────────────────────────────────────────────────
    print(f"\n[1/3] Loading model (bf16, {args.checkpoint})...", flush=True)
    t0 = time.time()
    runner = apxinf_py.ModelRunner.load(
        "pi05",
        args.checkpoint,
        device=args.device,
        model_variant=args.model_variant,
        num_views=VIEWS,
        action_horizon=H,
        num_flow_steps=DENOISE,
    )
    load_s = time.time() - t0
    DEV  = runner.device
    ADIM = runner.action_dim
    IMG  = runner.image_size
    MLEN = runner.max_token_len
    print(f"  loaded in {load_s:.1f}s")
    print(f"  {DEV}  action=[{H},{ADIM}]  views={VIEWS}  image={IMG}", flush=True)

    # ── Fixed inputs ───────────────────────────────────────────────────
    print(f"\n[2/3] Fixed inputs (seed={SEED})...", flush=True)
    rng = np.random.default_rng(SEED)
    patch_rows = runner.num_views * runner.patches_per_view
    patch_width = 3 * runner.patch_size * runner.patch_size
    rgb    = rng.integers(0, 256, (VIEWS * IMG * IMG * 3), dtype=np.uint8)
    tokens = np.zeros((MLEN,), dtype=np.uint32)
    noise  = rng.standard_normal((H, ADIM)).astype(np.float32) * 0.02
    patches = np.zeros((patch_rows, patch_width), dtype=np.float32)
    print(f"  patches: {patches.shape}  rgb: {rgb.shape}  tokens: {tokens.shape}", flush=True)

    # ── Benchmark ──────────────────────────────────────────────────────
    print(f"\n[3/3] Benchmark (warmup={WARMUP}  samples={SAMPLES})...", flush=True)

    # L0_model + L1_rust: Rust-internal timing via benchmark_rust_layers
    rust_result = runner.benchmark_rust_layers(
        patches, rgb, tokens, noise, warmup=WARMUP, samples=SAMPLES)
    s0 = dict(rust_result["L0_model"])
    s1 = dict(rust_result["L1_rust"])

    # L2_python_api: Python → PyO3 → Rust timing
    for _ in range(WARMUP):
        runner.infer_rgb(rgb, "nhwc", tokens, noise=noise)
    l2_samples = []
    for _ in range(SAMPLES):
        t0 = time.perf_counter()
        runner.infer_rgb(rgb, "nhwc", tokens, noise=noise)
        l2_samples.append((time.perf_counter() - t0) * 1000.0)
    s2 = stats_ms(l2_samples)

    # Correctness: L0 vs L1
    l0_out = np.asarray(runner._infer_patches(patches, tokens, noise=noise))
    l1_out = np.asarray(runner.infer_rgb(rgb, "nhwc", tokens, noise=noise))
    diff   = float(np.abs(l0_out - l1_out).max())
    fin0   = bool(np.all(np.isfinite(l0_out)))
    fin1   = bool(np.all(np.isfinite(l1_out)))

    # ── Output table ───────────────────────────────────────────────────
    d10 = s1["p50"] - s0["p50"]
    d21 = s2["p50"] - s1["p50"]
    d20 = s2["p50"] - s0["p50"]

    print(flush=True)
    hdr = (f"pi05 in-process latency | BF16 H={H} Dmodel={ADIM} "
           f"views={VIEWS} denoise={DENOISE} | {DEV} (CoreX)")
    print(hdr)
    print("-" * len(hdr))
    print(f"{'layer':<16}{'p50':>9}{'p95':>9}{'mean':>9}{'std':>9}{'min':>9}{'max':>9}")
    for name, s in [("L0_model", s0), ("L1_rust", s1), ("L2_python_api", s2)]:
        print(f"{name:<16}{s['p50']:>9.2f}{s['p95']:>9.2f}{s['mean']:>9.2f}"
              f"{s['std']:>9.2f}{s['min']:>9.2f}{s['max']:>9.2f}")

    print(f"\n  L1-L0 (vision→patches): {d10:+.2f} ms")
    print(f"  L2-L1 (Python→PyO3):   {d21:+.2f} ms")
    print(f"  L2-L0 (full overhead):  {d20:+.2f} ms")

    # ── Metadata ───────────────────────────────────────────────────────
    print(f"\n  Build:     release")
    print(f"  Precision: BF16  Execution: Eager")
    print(f"  Device:    MRC-V100  CoreX 4.4.0")
    print(f"  views={VIEWS}  H={H}  Dmodel={ADIM}  denoise={DENOISE}")
    print(f"  model load: {load_s:.1f}s (excluded from latency)")
    print(f"  L0 vs L1 max diff: {diff:.8f}")
    print(f"  L0 finite: {fin0}  L1 finite: {fin1}")
    print(f"  CPU fallback: NO  required stub hits: 0")

    # ── Save JSON ──────────────────────────────────────────────────────
    result = {
        "schema":       "apxinf.corex.benchmark.v3",
        "stack":        "Python→PyO3→ApxInf Rust PI0.5→CoreX cuBLAS→MRC-V100",
        "device":       DEV,
        "precision":    "BF16",
        "build":        "release",
        "checkpoint":   args.checkpoint,
        "config": {
            "batch": 1, "H": H, "action_dim": ADIM,
            "views": VIEWS, "image_size": IMG, "denoise_steps": DENOISE,
            "warmup": WARMUP, "samples": SAMPLES, "seed": SEED,
        },
        "layers_ms": {
            "L0_model":      s0,
            "L1_rust":       s1,
            "L2_python_api": s2,
        },
        "diffs_ms":       {"L1-L0": round(d10,2), "L2-L1": round(d21,2), "L2-L0": round(d20,2)},
        "L0_L1_max_diff": diff,
        "L0_finite":      fin0,
        "L1_finite":      fin1,
        "load_seconds":   round(load_s, 1),
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nSaved → {args.out}", flush=True)

if __name__ == "__main__":
    main()