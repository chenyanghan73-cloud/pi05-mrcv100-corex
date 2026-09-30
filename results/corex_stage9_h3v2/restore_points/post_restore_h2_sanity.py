#!/usr/bin/env python3
"""Stage9 final — post-restore H2 sanity: the restored wheel must reproduce
the H2 golden output BIT-EXACTLY on the fixed H10/T10 input."""
import hashlib
import os
import sys

import numpy as np

WS = "/home/as/AsTestLog/han_afp"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "post_restore_h2_sanity.json")
H2_SO = "edca65afbe74be9b30276ecec7ff5788b43ccc5b3790a1529a95540f81550b3b"

z = np.load(f"{WS}/results/perf_fair_compare/fixed_input/fixed_inputs_h10_t10.npz")
tokens, noise, patches = z["tokens"], z["noise"], z["patches"]

import apxinf_py
so_path = os.path.join(os.path.dirname(os.path.abspath(apxinf_py.__file__)),
                       "apxinf_py.cpython-312-aarch64-linux-gnu.so")
h = hashlib.sha256()
with open(so_path, "rb") as f:
    for blk in iter(lambda: f.read(1 << 20), b""):
        h.update(blk)
so_sha = h.hexdigest()
print(f"installed .so sha256 : {so_sha}")
if so_sha != H2_SO:
    print("!! NOT the H2 wheel"); sys.exit(2)

runner = apxinf_py.ModelRunner.load(
    "pi05", f"{WS}/pi05_model", device="cuda:0", model_variant="bf16",
    num_views=2, action_horizon=10, num_flow_steps=10)
out = np.asarray(runner._infer_patches(patches, tokens, noise=noise))
golden = np.load(f"{WS}/results/perf_fair_compare/h2_output_h10_t10.npz")["l0_out"]
bitexact = bool(out.shape == golden.shape and np.array_equal(out, golden))
max_abs = float(np.abs(out.astype(np.float64) - golden.astype(np.float64)).max())
print(f"restored-wheel output vs H2 golden: bit_exact={bitexact} max_abs={max_abs}")
import json
with open(OUT, "w") as f:
    json.dump({"purpose": "post-RP0-restore H2 sanity",
               "wheel_sha256": so_sha,
               "bit_exact_vs_h2_golden": bitexact, "max_abs": max_abs}, f, indent=2)
print("Saved ->", OUT)
sys.exit(0 if bitexact else 1)
