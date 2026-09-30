#!/usr/bin/env python3
"""
Stage9 — fresh-process kill-switch proof for the V2-B wheel.

The in-process kill-switch check inside run_correctness.py is INVALID once
the CUDA graph is captured: the runner caches the prepared plan, so the
second _infer_patches replays the SAME captured graph (V2-B) regardless of
the env var — observed: identical output, max_abs 0.0185546875 both runs.

This script is the Stage8 evidence pattern done correctly: the kill-switch
is set BEFORE apxinf import in a FRESH process, so graph capture itself
bakes the STATIC vision path. Expected: output == baseline golden
BIT-EXACTLY (proves the V2-B wheel's static path and H2 MQA kill-switch
semantics are untouched; the 0.0186 model error is purely the V2-B route).
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

os.environ["APXINF_COREX_STATIC_ATTN"] = "1"   # BEFORE import apxinf

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "killswitch_fresh_process.json")
FIXED_NPZ = os.path.normpath(os.path.join(
    WS, "..", "results", "perf_fair_compare", "fixed_input",
    "fixed_inputs_h10_t10.npz"))
G_BASE = os.path.normpath(os.path.join(
    WS, "..", "results", "perf_fair_compare",
    "baseline_output_h10_t10.npz"))
CHECKPOINT = "/home/as/AsTestLog/han_afp/pi05_model"
V2B_SO = ("50896309c415a3d0c69de0015a7dc1973d9200ec5ab4d191915eeab249b"
          "4fc8b")


def sha256_full(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    print("=" * 70)
    print("STAGE9 — V2-B wheel kill-switch proof (FRESH process, env set")
    print("before import — graph captures the STATIC vision path)")
    print("=" * 70, flush=True)
    print(f"APXINF_COREX_STATIC_ATTN = "
          f"{os.environ.get('APXINF_COREX_STATIC_ATTN')!r}")

    import apxinf_py
    so_path = os.path.join(os.path.dirname(os.path.abspath(apxinf_py.__file__)),
                           "apxinf_py.cpython-312-aarch64-linux-gnu.so")
    so_sha = sha256_full(so_path)
    print(f"apxinf_py .so sha256 : {so_sha}")
    if so_sha != V2B_SO:
        print("!! not the V2-B wheel. ABORT.")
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
    base = np.load(G_BASE)["l0_out"]
    bitexact = bool(out.shape == base.shape and np.array_equal(out, base))
    max_abs = float(np.abs(out.astype(np.float64)
                           - base.astype(np.float64)).max())
    print(f"kill-switch output vs baseline golden: bit_exact={bitexact} "
          f"max_abs={max_abs}")

    result = {
        "purpose": "V2-B wheel kill-switch proof (fresh process, env before "
                   "import — static vision path captured into the graph)",
        "wheel_sha256": so_sha,
        "kill_switch_env": "1 (set before apxinf import)",
        "bit_exact_vs_baseline_golden": bitexact,
        "max_abs": max_abs,
        "note": "replaces the invalid in-process check in "
                "run_correctness.py (graph caching makes the env change "
                "ineffective after the first capture)",
    }
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved -> {OUT}")
    print(f"KILL-SWITCH PROOF: {'PASS' if bitexact else 'FAIL'}")
    sys.exit(0 if bitexact else 1)


if __name__ == "__main__":
    main()
