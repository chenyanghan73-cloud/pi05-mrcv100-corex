#!/usr/bin/env python3
"""
Stage9 PHASE F (runbook §22-§25) — H3-v2 V2-B H10/T10 benchmark.

Locked protocol (identical to perf_fair_bench.py, group=h3v2):
  BF16 / batch=1 / H=10 / T=10 / views=2 / 224x224 / flow_steps=10 /
  warmup=10 / samples=30 / solo / steady-state Graph Replay /
  no WebSocket / no MuJoCo / no LIBERO.

References: baseline 626.46-626.68 ms, H2 329.17-329.37 ms,
old H3-v1 135.10 ms (INVALID), Orin official 165.67 ms.
"""
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.dirname(os.path.abspath(__file__))
FIXED_NPZ = os.path.normpath(os.path.join(
    WS, "..", "results", "perf_fair_compare", "fixed_input",
    "fixed_inputs_h10_t10.npz"))
G_BASE = os.path.normpath(os.path.join(
    WS, "..", "results", "perf_fair_compare",
    "baseline_output_h10_t10.npz"))
CHECKPOINT = "/home/as/AsTestLog/han_afp/pi05_model"
V2B_SO = ("50896309c415a3d0c69de0015a7dc1973d9200ec5ab4d191915eeab249b"
          "4fc8b")
EXPECT_INPUT_SHA = ("84fa1646eb951de2970a697508e0fe10a7bd5d541572480db1b3a1"
                    "187c287ea0")
T_TOKENS, VIEWS, DENOISE, WARMUP, SAMPLES = 10, 2, 10, 10, 30
REF = {"baseline_p50": 626.46, "h2_p50": 329.37, "h3v1_p50": 135.10,
       "orin_official_p50": 165.67}


def sha256_full(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def stats_ms(samples_ms):
    o = sorted(samples_ms)
    n = len(o)
    return {"p50": o[int(0.50 * (n - 1))], "p95": o[int(0.95 * (n - 1))],
            "mean": statistics.fmean(o), "std": statistics.pstdev(o),
            "min": o[0], "max": o[-1], "n": n}


def gpu_snapshot():
    snap = {"tool": "ixsmi (CoreX 4.4.0)"}
    try:
        r = subprocess.run(["ixsmi"], capture_output=True, text=True,
                           timeout=20)
        out = r.stdout
        for line in out.splitlines():
            clocks = re.findall(r"(\d+)\s*MHz", line)
            if "MRC-V100" in line and len(clocks) >= 2:
                snap["sm_clock_mhz"] = int(clocks[0])
                snap["mem_clock_mhz"] = int(clocks[1])
            m = re.search(r"(\d+)\s*C\s+P\d+\s+(\d+)\s*W", line)
            if m:
                snap["temp_c"] = int(m.group(1))
                snap["power_w"] = int(m.group(2))
            m = re.search(r"\|\s*(\d+)%\s+\w+\s+\|?\s*$", line)
            if m and "gpu_util_pct" not in snap:
                snap["gpu_util_pct"] = int(m.group(1))
            m = re.search(r"(\d+)\s*MiB\s*/\s*(\d+)\s*MiB", line)
            if m:
                snap["mem_used_mib"] = int(m.group(1))
                snap["mem_total_mib"] = int(m.group(2))
    except Exception as e:
        snap["error"] = repr(e)
    return snap


def main():
    print("=" * 70)
    print("STAGE9 PHASE F — H3-v2 V2-B benchmark H10/T10 (locked protocol)")
    print(f"references: baseline {REF['baseline_p50']} | H2 {REF['h2_p50']} | "
          f"old H3-v1 {REF['h3v1_p50']} (INVALID) | Orin "
          f"{REF['orin_official_p50']} ms")
    print("=" * 70, flush=True)

    kill = os.environ.get("APXINF_COREX_STATIC_ATTN")
    print(f"APXINF_COREX_STATIC_ATTN : {kill!r} (must be None)")
    if kill is not None:
        print("!! kill-switch set. ABORT.")
        sys.exit(2)

    import apxinf_py
    pkg_dir = os.path.dirname(os.path.abspath(apxinf_py.__file__))
    so_path = os.path.join(pkg_dir, "apxinf_py.cpython-312-aarch64-linux-gnu.so")
    so_sha = sha256_full(so_path)
    print(f"apxinf_py .so sha256 : {so_sha}")
    if so_sha != V2B_SO:
        print("!! loaded .so is NOT the V2-B wheel. ABORT.")
        sys.exit(2)

    pre = gpu_snapshot()
    print(f"\n[0] GPU pre-check: util={pre.get('gpu_util_pct')}% "
          f"sm={pre.get('sm_clock_mhz')}MHz temp={pre.get('temp_c')}C "
          f"power={pre.get('power_w')}W mem={pre.get('mem_used_mib')}MiB")
    if pre.get("gpu_util_pct", 0) > 5:
        print("  !! GPU util > 5%. ABORT.")
        sys.exit(2)
    if pre.get("mem_used_mib", 0) > 512:
        print("  !! GPU memory > 512 MiB. ABORT.")
        sys.exit(2)
    print("  GPU exclusive: OK", flush=True)

    in_sha = sha256_full(FIXED_NPZ)
    if in_sha != EXPECT_INPUT_SHA:
        print("!! fixed input tampered. ABORT.")
        sys.exit(2)
    z = np.load(FIXED_NPZ)
    rgb, tokens, noise, patches = z["rgb"], z["tokens"], z["noise"], z["patches"]

    print(f"\n[1] Loading model (bf16, {CHECKPOINT}) ...", flush=True)
    t0 = time.time()
    runner = apxinf_py.ModelRunner.load(
        "pi05", CHECKPOINT, device="cuda:0", model_variant="bf16",
        num_views=VIEWS, action_horizon=10, num_flow_steps=DENOISE)
    print(f"  loaded in {time.time() - t0:.1f}s (excluded from latency)",
          flush=True)

    print(f"\n[2] Benchmark (warmup={WARMUP} samples={SAMPLES}) ...", flush=True)
    rust = runner.benchmark_rust_layers(patches, rgb, tokens, noise,
                                        warmup=WARMUP, samples=SAMPLES)
    s0, s1 = dict(rust["L0_model"]), dict(rust["L1_rust"])
    s0["samples_ms"] = list(rust["L0_model"].get("samples_ms", []))
    s1["samples_ms"] = list(rust["L1_rust"].get("samples_ms", []))

    for _ in range(WARMUP):
        runner.infer_rgb(rgb, "nhwc", tokens, noise=noise)
    l2_samples = []
    for _ in range(SAMPLES):
        t0 = time.perf_counter()
        runner.infer_rgb(rgb, "nhwc", tokens, noise=noise)
        l2_samples.append((time.perf_counter() - t0) * 1000.0)
    s2 = stats_ms(l2_samples)
    s2["samples_ms"] = [round(x, 3) for x in l2_samples]

    l0_out = np.asarray(runner._infer_patches(patches, tokens, noise=noise))
    fin = bool(np.all(np.isfinite(l0_out)))
    base = np.load(G_BASE)["l0_out"]
    a64 = l0_out.astype(np.float64)
    b64 = base.astype(np.float64)
    golden_cmp = {
        "max_abs": float(np.abs(a64 - b64).max()),
        "mean_abs": float(np.abs(a64 - b64).mean()),
        "cosine": float((a64 * b64).sum()
                        / np.sqrt(float((a64 * a64).sum())
                                  * float((b64 * b64).sum()))),
    }

    post = gpu_snapshot()
    p50 = s0["p50"]
    result = {
        "group": "h3v2 (V2-B)",
        "protocol": "BF16/H=10/T=10/views=2/224x224/flow=10/warmup=10/"
                    "samples=30/solo/graph-replay",
        "wheel": {"path": so_path, "sha256": so_sha},
        "fixed_input_sha256": in_sha,
        "L0_model": s0, "L1_rust": s1, "L2_python_api": s2,
        "correctness_vs_baseline_golden": golden_cmp,
        "output_finite": fin,
        "gpu_pre": {k: v for k, v in pre.items() if k != "raw"},
        "gpu_post": {k: v for k, v in post.items() if k != "raw"},
        "references": REF,
        "speedup_vs_baseline": REF["baseline_p50"] / p50,
        "speedup_vs_h2": REF["h2_p50"] / p50,
        "orin_ratio": p50 / REF["orin_official_p50"],
    }
    out_json = os.path.join(OUT, "h3v2_benchmark_h10_t10.json")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)

    print(f"\nL0_model      p50 = {s0['p50']:.2f} ms  (p95 {s0['p95']:.2f} "
          f"mean {s0['mean']:.2f} std {s0['std']:.2f})")
    print(f"L1_rust       p50 = {s1['p50']:.2f} ms")
    print(f"L2_python_api p50 = {s2['p50']:.2f} ms")
    print(f"speedup vs baseline 626.46 : {REF['baseline_p50'] / p50:.2f}x")
    print(f"speedup vs H2 329.37      : {REF['h2_p50'] / p50:.2f}x")
    print(f"vs Orin 165.67            : {p50 / REF['orin_official_p50']:.2f}x")
    print(f"correctness vs baseline golden: {golden_cmp}")
    print(f"GPU post: sm={post.get('sm_clock_mhz')}MHz "
          f"temp={post.get('temp_c')}C power={post.get('power_w')}W")
    print(f"\nSaved -> {out_json}")
    print("STAGE9-PHASE-F-DONE", flush=True)


if __name__ == "__main__":
    main()
