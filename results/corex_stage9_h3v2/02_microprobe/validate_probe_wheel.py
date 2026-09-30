#!/usr/bin/env python3
"""
Stage9 — probe-wheel numeric validation (post-capture).

The capture itself succeeded (216 dumps), but capture_real_mha.py crashed at
the golden-load step (wrong npz key, fixed afterwards) BEFORE the bit-exact
probe-output-vs-H2-golden comparison. This script re-runs a single
_infer_patches WITHOUT dumping and performs that comparison, proving:
  (a) the probe wheel (H2 + env-gated dump code) is numerically identical
      to the sealed H2 wheel, and
  (b) the eager execution path (forced during capture by the dump's
      cudaDeviceSynchronize) matches the sealed graph-replay golden
      bit-exactly — the captured tensors are from a faithful execution.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(WS, "02_microprobe", "probe_validation.json")
FIXED_NPZ = os.path.join(WS, "..", "..", "results", "perf_fair_compare",
                         "fixed_input", "fixed_inputs_h10_t10.npz")
FIXED_NPZ = os.path.normpath(FIXED_NPZ)
H2_GOLDEN = os.path.normpath(os.path.join(
    WS, "..", "..", "results", "perf_fair_compare", "h2_output_h10_t10.npz"))
CHECKPOINT = "/home/as/AsTestLog/han_afp/pi05_model"
DUMP_ENV = "APXINF_STAGE9_DUMP_MHA"
PROBE_SO = "cafd47eaa6ca99e475cad0f0ca35ba75ca4997c8325f8fb095da4699a609fa9f"


def sha256_full(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    if os.environ.get(DUMP_ENV):
        print("!! dump env must be unset here")
        sys.exit(2)
    import apxinf_py
    so_path = os.path.join(os.path.dirname(os.path.abspath(apxinf_py.__file__)),
                           "apxinf_py.cpython-312-aarch64-linux-gnu.so")
    so_sha = sha256_full(so_path)
    print(f"loaded .so sha256: {so_sha}")
    if so_sha != PROBE_SO:
        print("!! expected the probe wheel (capture build). ABORT.")
        sys.exit(2)

    z = np.load(FIXED_NPZ)
    tokens, noise, patches = z["tokens"], z["noise"], z["patches"]
    print(f"Loading model ...", flush=True)
    t0 = time.time()
    runner = apxinf_py.ModelRunner.load(
        "pi05", CHECKPOINT, device="cuda:0", model_variant="bf16",
        num_views=2, action_horizon=10, num_flow_steps=10)
    print(f"  loaded in {time.time() - t0:.1f}s", flush=True)
    out = np.asarray(runner._infer_patches(patches, tokens, noise=noise))
    g = np.load(H2_GOLDEN)
    golden = g["l0_out"]
    bitexact = bool(out.shape == golden.shape and np.array_equal(out, golden))
    max_abs = float(np.abs(out.astype(np.float64)
                           - golden.astype(np.float64)).max())
    print(f"probe wheel vs sealed H2 golden: bit_exact={bitexact} "
          f"max_abs={max_abs}")
    result = {
        "purpose": "probe wheel numeric validation (eager == replay, "
                   "probe == H2 numerics)",
        "probe_wheel_sha256": so_sha,
        "golden": H2_GOLDEN,
        "bit_exact": bitexact,
        "max_abs": max_abs,
        "shape": list(out.shape),
        "finite": bool(np.all(np.isfinite(out))),
    }
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved -> {OUT}")
    print(f"VALIDATION: {'PASS' if bitexact else 'FAIL'}")
    sys.exit(0 if bitexact else 1)


if __name__ == "__main__":
    main()
