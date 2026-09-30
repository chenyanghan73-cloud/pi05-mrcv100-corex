#!/usr/bin/env python3
"""§28 diagnostic: H2+H3 wheel with APXINF_COREX_STATIC_ATTN=1 must reproduce
the baseline golden BITWISE (kill-switch restores the untouched static kernels;
proves the only numerical source in the h2h3 wheel is the cuBLAS attention
decomposition). Writes only under results/corex_stage8_rebuild/h2h3/correctness/.
"""
import json
import os
import time

import numpy as np

os.environ["APXINF_COREX_STATIC_ATTN"] = "1"  # BEFORE importing apxinf_py

import apxinf_py  # noqa: E402

CHECKPOINT = "/home/as/AsTestLog/han_afp/pi05_model"
FIXED = ("/home/as/AsTestLog/han_afp/results/perf_fair_compare/fixed_input/"
         "fixed_inputs_h10_t10.npz")
GOLDEN = ("/home/as/AsTestLog/han_afp/results/perf_fair_compare/"
          "baseline_output_h10_t10.npz")
OUT = ("/home/as/AsTestLog/han_afp/results/corex_stage8_rebuild/h2h3/correctness/"
       "killswitch_vs_baseline.json")

z = np.load(FIXED)
rgb, tokens, noise, patches = z["rgb"], z["tokens"], z["noise"], z["patches"]

t0 = time.time()
r = apxinf_py.ModelRunner.load("pi05", CHECKPOINT, device="cuda:0",
                               model_variant="bf16", num_views=2,
                               action_horizon=10, num_flow_steps=10)
load_s = time.time() - t0

# golden l0_out was produced via _infer_patches with the SAME fixed inputs
# (patches = zeros) — must use the identical entry point for a bitwise check.
out = np.asarray(r._infer_patches(patches, tokens, noise=noise), dtype=np.float32)
g = np.load(GOLDEN)["l0_out"]

a = out.astype(np.float64).ravel()
b = g.astype(np.float64).ravel()
diff = np.abs(a - b)
cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
res = {
    "diagnostic": "H2+H3 wheel, APXINF_COREX_STATIC_ATTN=1 (kill-switch) vs baseline golden",
    "load_seconds": round(load_s, 1),
    "shape": list(out.shape),
    "max_abs_diff": float(diff.max()),
    "mean_abs_diff": float(diff.mean()),
    "cosine_similarity": cos,
    "bitwise_identical": bool(diff.max() == 0.0),
    "interpretation": ("bitwise 0.0 => static path untouched; the 0.0283 seen in the "
                       "h2h3 run is entirely attributable to the cuBLAS attention "
                       "decomposition numerics (kernel-level 3.05e-5, identical to "
                       "historical Stage8) amplified by the H10 input trajectory"),
}
with open(OUT, "w") as f:
    json.dump(res, f, indent=2, default=str)
print(json.dumps(res, indent=2, default=str))
