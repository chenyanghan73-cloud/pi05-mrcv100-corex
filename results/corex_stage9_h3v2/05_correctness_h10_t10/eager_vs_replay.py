#!/usr/bin/env python3
"""
Stage9 — eager vs graph-replay V2-B output comparison (v2b_debug wheel).

The clean V2-B wheel measured model max_abs 0.0186 via graph replay.
Per-layer the V2-B adapter is ~1 output-ulp from static (cosine
0.9999999986), so the model-level error implies ~44000x amplification of
sub-ulp arithmetic-order differences. Before accepting the
'intrinsic-sensitivity' conclusion, this test rules out a CUDA-graph
capture artifact: the v2b_debug wheel's env-gated dump contains
cudaDeviceSynchronize, which invalidates graph capture and forces the
runner's designed EAGER fallback. If the EAGER V2-B output equals the
GRAPH-REPLAY V2-B output bit-exactly, the graph path is faithful and the
0.0186 is the true V2-B model error.

Usage:
  cd /home/as/AsTestLog/han_afp
  LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64 \\
    ApxInf-main/ApxInf-main/.venv/bin/python \\
    results/corex_stage9_h3v2/05_correctness_h10_t10/eager_vs_replay.py
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "eager_vs_replay.json")
FIXED_NPZ = os.path.normpath(os.path.join(
    WS, "..", "results", "perf_fair_compare", "fixed_input",
    "fixed_inputs_h10_t10.npz"))
REPLAY_NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "h3v2_output_h10_t10.npz")
DUMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "eager_dumps")
CHECKPOINT = "/home/as/AsTestLog/han_afp/pi05_model"
V2B_SO = ("50896309c415a3d0c69de0015a7dc1973d9200ec5ab4d191915eeab249b"
          "4fc8b")
DUMP_ENV = "APXINF_STAGE9_DUMP_MHA"


def sha256_full(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    if os.environ.get(DUMP_ENV):
        print("!! dump env must be unset at start")
        sys.exit(2)
    import apxinf_py
    so_path = os.path.join(os.path.dirname(os.path.abspath(apxinf_py.__file__)),
                           "apxinf_py.cpython-312-aarch64-linux-gnu.so")
    so_sha = sha256_full(so_path)
    print(f"loaded .so sha256 : {so_sha}")
    if so_sha == V2B_SO:
        print("!! this is the CLEAN V2-B wheel, not the v2b_debug build. "
              "ABORT.")
        sys.exit(2)

    z = np.load(FIXED_NPZ)
    tokens, noise, patches = z["tokens"], z["noise"], z["patches"]
    print("Loading model ...", flush=True)
    t0 = time.time()
    runner = apxinf_py.ModelRunner.load(
        "pi05", CHECKPOINT, device="cuda:0", model_variant="bf16",
        num_views=2, action_horizon=10, num_flow_steps=10)
    print(f"  loaded in {time.time() - t0:.1f}s", flush=True)

    os.environ[DUMP_ENV] = DUMP_DIR
    print(f"{DUMP_ENV} = {DUMP_DIR}")
    print("running ONE _infer_patches (capture will fail by design -> "
          "EAGER V2-B executes with dumps) ...", flush=True)
    t0 = time.time()
    out = np.asarray(runner._infer_patches(patches, tokens, noise=noise))
    print(f"  done in {time.time() - t0:.1f}s shape={out.shape}", flush=True)
    del os.environ[DUMP_ENV]

    replay = np.load(REPLAY_NPZ)["l0_out"]
    bitexact = bool(out.shape == replay.shape and np.array_equal(out, replay))
    max_abs = float(np.abs(out.astype(np.float64)
                           - replay.astype(np.float64)).max())
    base = np.load(os.path.normpath(os.path.join(
        WS, "..", "results", "perf_fair_compare",
        "baseline_output_h10_t10.npz")))["l0_out"]
    eager_vs_base = float(np.abs(out.astype(np.float64)
                                 - base.astype(np.float64)).max())

    print(f"EAGER V2-B vs GRAPH-REPLAY V2-B : bit_exact={bitexact} "
          f"max_abs={max_abs}")
    print(f"EAGER V2-B vs baseline golden   : max_abs={eager_vs_base}")

    result = {
        "purpose": "eager vs graph-replay V2-B output (capture-artifact "
                   "exclusion)",
        "debug_wheel_sha256": so_sha,
        "eager_vs_replay": {"bit_exact": bitexact, "max_abs": max_abs},
        "eager_vs_baseline": {"max_abs": eager_vs_base},
        "replay_vs_baseline": {"max_abs": 0.01855469},
        "conclusion": ("graph path faithful — the 0.0186 model error is the "
                       "true V2-B result (intrinsic network sensitivity to "
                       "sub-ulp arithmetic-order differences)"
                       if bitexact else
                       "CAPTURE ARTIFACT: eager differs from replay — "
                       "investigate before concluding"),
    }
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Saved -> {OUT}")
    print(f"EAGER-VS-REPLAY: {'GRAPH-FAITHFUL' if bitexact else 'ARTIFACT'}")


if __name__ == "__main__":
    main()
