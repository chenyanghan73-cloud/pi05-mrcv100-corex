#!/usr/bin/env python3
"""
Stage9 PHASE B (runbook §12) — capture the REAL vision-MHA Q/K/V/out tensors.

Uses the PROBE wheel (H2 source + env-gated dump in mha_bf16; build log:
03_h3v2_source/probe_capture/build.log). NOT for formal measurement.

Mechanism:
  - graph capture is lazily attempted on the first infer call; the dump's
    cudaDeviceSynchronize invalidates it -> runner falls back to its designed
    EAGER path (numerically identical to replay by contract) -> dumps fire
    during a real execution with the sealed fixed inputs.
  - the env var is set AFTER model load (via os.environ -> putenv, visible to
    Rust std::env::var) so nothing before the single _infer_patches call dumps.

Extra validation: the probe wheel must reproduce the sealed H2 output
BIT-EXACTLY (H2 source unchanged apart from the env-gated dump).

Usage:
  cd /home/as/AsTestLog/han_afp
  LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64 \
    ApxInf-main/ApxInf-main/.venv/bin/python \
    results/corex_stage9_h3v2/02_microprobe/capture_real_mha.py
"""
import ctypes
import hashlib
import json
import os
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
OUT_DIR = os.path.join(WS, "results", "corex_stage9_h3v2", "02_microprobe",
                       "captured")
FIXED_NPZ = os.path.join(WS, "results", "perf_fair_compare", "fixed_input",
                         "fixed_inputs_h10_t10.npz")
H2_GOLDEN = os.path.join(WS, "results", "perf_fair_compare",
                         "h2_output_h10_t10.npz")
CHECKPOINT = "/home/as/AsTestLog/han_afp/pi05_model"

EXPECT_INPUT_SHA = ("84fa1646eb951de2970a697508e0fe10a7bd5d541572480db1b3a1"
                    "187c287ea0")
H2_SO = "edca65afbe74be9b30276ecec7ff5788b43ccc5b3790a1529a95540f81550b3b"
DUMP_ENV = "APXINF_STAGE9_DUMP_MHA"


def sha256_full(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 70)
    print("STAGE9 PHASE B — real vision MHA tensor capture (probe wheel)")
    print("=" * 70, flush=True)

    if os.environ.get(DUMP_ENV):
        print(f"!! {DUMP_ENV} must NOT be set at process start. ABORT.")
        sys.exit(2)

    import apxinf_py
    pkg_dir = os.path.dirname(os.path.abspath(apxinf_py.__file__))
    so_path = os.path.join(pkg_dir, "apxinf_py.cpython-312-aarch64-linux-gnu.so")
    so_sha = sha256_full(so_path)
    print(f"apxinf_py .so : {so_path}")
    print(f"sha256        : {so_sha}")
    if so_sha == H2_SO:
        print("!! loaded .so is the H2 wheel, NOT the probe wheel. ABORT.")
        sys.exit(2)
    with open(so_path, "rb") as f:
        blob = f.read()
    marker = blob.count(b"APXINF_STAGE9_DUMP_MHA")
    h2_marker = blob.count(b"APXINF_COREX_STATIC_ATTN")
    print(f"probe marker  : {marker} occurrence(s) (probe wheel must have >0)")
    print(f"H2 marker     : {h2_marker} occurrence(s) (H2 route present)")
    if marker == 0:
        print("!! probe wheel marker absent. ABORT.")
        sys.exit(2)
    del blob

    # verify os.environ mutation propagates to C-level getenv (Rust sees it)
    libc = ctypes.CDLL(None)
    libc.getenv.restype = ctypes.c_char_p
    probe_val = os.path.join(OUT_DIR, "_envtest")
    os.environ[DUMP_ENV] = probe_val
    got = libc.getenv(DUMP_ENV.encode())
    if got is None or got.decode() != probe_val:
        print("!! os.environ -> getenv does NOT propagate. ABORT (capture "
              "would be impossible post-load).")
        sys.exit(2)
    del os.environ[DUMP_ENV]
    print("[PASS] os.environ -> C getenv propagation verified (Rust will "
          "see the dump dir once set)", flush=True)

    in_sha = sha256_full(FIXED_NPZ)
    if in_sha != EXPECT_INPUT_SHA:
        print("!! fixed input tampered. ABORT.")
        sys.exit(2)
    z = np.load(FIXED_NPZ)
    rgb, tokens, noise, patches = z["rgb"], z["tokens"], z["noise"], z["patches"]
    print(f"fixed input sha256 OK: {in_sha[:16]}...  "
          f"T={tokens.shape[0]} noise={noise.shape} patches={patches.shape}",
          flush=True)

    print(f"\nLoading model (bf16, {CHECKPOINT}) ...", flush=True)
    t0 = time.time()
    runner = apxinf_py.ModelRunner.load(
        "pi05", CHECKPOINT, device="cuda:0", model_variant="bf16",
        num_views=2, action_horizon=10, num_flow_steps=10)
    print(f"  loaded in {time.time() - t0:.1f}s", flush=True)

    # single real inference with dumping enabled (set AFTER load)
    os.environ[DUMP_ENV] = OUT_DIR
    print(f"\n{DUMP_ENV} = {OUT_DIR}")
    print("running ONE _infer_patches (graph capture will fail by design -> "
          "eager fallback executes with dumps) ...", flush=True)
    t0 = time.time()
    out = np.asarray(runner._infer_patches(patches, tokens, noise=noise))
    print(f"  _infer_patches done in {time.time() - t0:.1f}s  "
          f"shape={out.shape}", flush=True)
    del os.environ[DUMP_ENV]

    # validation 1: probe wheel output == sealed H2 golden, bit-exact
    g = np.load(H2_GOLDEN)
    golden = g["l0_out"] if "l0_out" in g.files else g[g.files[0]]
    bitexact = bool(out.shape == golden.shape and np.array_equal(out, golden))
    max_abs = float(np.abs(out.astype(np.float64)
                           - golden.astype(np.float64)).max()) \
        if out.shape == golden.shape else None
    print(f"probe output vs sealed H2 golden: bit-exact={bitexact} "
          f"max_abs={max_abs}")

    # validation 2: dump inventory
    files = sorted(os.listdir(OUT_DIR))
    bins = [f for f in files if f.endswith(".bin")]
    ins = sorted(f for f in bins if "_in_" in f)
    outs = sorted(f for f in bins if "_out_" in f)
    print(f"dump files: {len(bins)} .bin (in={len(ins)} out={len(outs)})")
    expect_bytes = 512 * 16 * 72 * 2
    sizes_ok = all(os.path.getsize(os.path.join(OUT_DIR, f)) == expect_bytes
                   for f in bins)
    print(f"all sizes == {expect_bytes} bytes ([512,16,72] BF16): {sizes_ok}")

    meta = {
        "purpose": "Stage9 §12 real vision MHA capture (probe wheel)",
        "probe_wheel_sha256": so_sha,
        "probe_marker_occurrences": marker,
        "fixed_input_sha256": in_sha,
        "dump_dir": OUT_DIR,
        "n_in_dumps": len(ins),
        "n_out_dumps": len(outs),
        "expect_bytes_per_tensor": expect_bytes,
        "sizes_ok": sizes_ok,
        "probe_output_vs_h2_golden": {"bit_exact": bitexact,
                                      "max_abs": max_abs},
        "output_shape": list(out.shape),
        "output_finite": bool(np.all(np.isfinite(out))),
        "note": "capture order = vision tower layer order; graph capture "
                "failed by design (cudaDeviceSynchronize in dump) -> eager "
                "execution, numerically identical to replay by contract",
    }
    with open(os.path.join(OUT_DIR, "capture_meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"\nSaved -> {os.path.join(OUT_DIR, 'capture_meta.json')}")
    ok = bitexact and sizes_ok and len(ins) > 0 and len(ins) == len(outs)
    print(f"CAPTURE: {'PASS' if ok else 'FAIL'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
