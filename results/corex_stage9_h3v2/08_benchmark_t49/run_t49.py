#!/usr/bin/env python3
"""
Stage9 PHASE H/I (runbook §28-§30) — H3-v2 V2-B REAL LIBERO T49
correctness + benchmark, one run.

Replicates scripts/h2_real_t49_bench.py exactly (same policy load, same
sealed fixed inputs) but:
  - mode = h3v2: H2 + H3-v2 active (kill-switch unset, V2-B wheel)
  - fixed inputs REUSED read-only from the sealed H2 validation dir
    (results/corex_h2_real_validation/real_t49/fixed_inputs_real_t49.npz)
  - outputs -> results/corex_stage9_h3v2/08_benchmark_t49/
    (benchmark JSON + output npz; the correctness comparison vs the sealed
     T49 references runs in 07_correctness_t49/compare_t49.py)

Usage:
  cd /home/as/AsTestLog/han_afp
  LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64 \\
    ApxInf-main/ApxInf-main/.venv/bin/python \\
    results/corex_stage9_h3v2/08_benchmark_t49/run_t49.py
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
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SEALED = os.path.normpath(os.path.join(
    WS, "..", "..", "results", "corex_h2_real_validation", "real_t49"))
FIXED_NPZ = os.path.join(SEALED, "fixed_inputs_real_t49.npz")
EXPECT_FIXED_SHA = ("23dae6ebf54ef04d470735214aca7ff3f6b0b5408a169f02a904da5"
                    "a768608ec")

MODEL_DIR = "/home/as/AsTestLog/han_afp/pi05_model"
NORM_STATS = "/home/as/AsTestLog/han_afp/pi05_model/norm_stats.json"
PROMPT = "put both the alphabet soup and the tomato sauce in the basket"
IMAGE_KEYS = ["observation/image", "observation/wrist_image"]
STATE_KEY = "observation/state"
STATE_DIM = 8
VIEWS = 2
DENOISE = 10
WARMUP = 10
SAMPLES = 30
SEED = 0
HIST_BASELINE_T49_P50 = 661.420199
H2_T49_P50 = 336.82
V2B_SO = ("50896309c415a3d0c69de0015a7dc1973d9200ec5ab4d191915eeab249b"
          "4fc8b")


def sha256_file(path):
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
        for line in r.stdout.splitlines():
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
    kill = os.environ.get("APXINF_COREX_STATIC_ATTN")
    print("=" * 70)
    print("STAGE9 PHASE H/I — H3-v2 V2-B REAL LIBERO T49 (mode=h3v2)")
    print(f"references: baseline {HIST_BASELINE_T49_P50:.2f} | H2 "
          f"{H2_T49_P50} ms")
    print(f"APXINF_COREX_STATIC_ATTN={kill!r} (must be None)")
    print("=" * 70, flush=True)
    if kill is not None:
        print("!! kill-switch set. ABORT.")
        sys.exit(2)

    import apxinf_py
    so_path = os.path.join(os.path.dirname(os.path.abspath(apxinf_py.__file__)),
                           "apxinf_py.cpython-312-aarch64-linux-gnu.so")
    so_sha = sha256_file(so_path)
    print(f"apxinf_py .so sha256 : {so_sha}")
    if so_sha != V2B_SO:
        print("!! loaded .so is NOT the V2-B wheel. ABORT.")
        sys.exit(2)

    pre = gpu_snapshot()
    print(f"\n[0] GPU pre-check: util={pre.get('gpu_util_pct')}% "
          f"sm={pre.get('sm_clock_mhz')}MHz temp={pre.get('temp_c')}C "
          f"power={pre.get('power_w')}W mem={pre.get('mem_used_mib')}MiB")
    if pre.get("gpu_util_pct", 0) > 5 or pre.get("mem_used_mib", 0) > 512:
        print("  !! GPU not exclusive. ABORT.")
        sys.exit(2)
    print("  GPU exclusive: OK", flush=True)

    fixed_sha = sha256_file(FIXED_NPZ)
    if fixed_sha != EXPECT_FIXED_SHA:
        print(f"!! sealed T49 fixed input tampered ({fixed_sha[:16]}...). "
              "ABORT.")
        sys.exit(2)
    z = np.load(FIXED_NPZ)
    rgb, tokens, noise, patches = z["rgb"], z["tokens"], z["noise"], z["patches"]
    print(f"\n[1] Sealed fixed inputs reused read-only: {FIXED_NPZ}")
    print(f"    sha256 {fixed_sha[:16]}...  T={int(tokens.shape[0])} "
          f"prompt={PROMPT!r}", flush=True)

    print("\n[2] Loading policy exactly like the websocket server (H=10)...",
          flush=True)
    from apxinf import AutoPolicy
    from apxinf.processors.transforms import (
        OBSERVATION, PROMPT as PROMPT_INPUT_KEY, RGB, TOKEN_IDS)

    t0 = time.time()
    policy = AutoPolicy.from_pretrained(
        MODEL_DIR, model_variant="bf16", device="cuda:0",
        norm_stats=NORM_STATS, norm_key="actions", action_horizon=10,
        image_keys=IMAGE_KEYS, state_key=STATE_KEY, discrete_state=True,
        seed=SEED)
    load_s = time.time() - t0
    runner = policy.model_runner
    print(f"  loaded in {load_s:.1f}s (excluded from latency)", flush=True)

    print(f"\n[3] Benchmark (warmup={WARMUP} samples={SAMPLES})...", flush=True)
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

    print("\n[4] Capturing outputs (L0 + L2 entries)...", flush=True)
    l0_out = np.asarray(runner._infer_patches(patches, tokens, noise=noise))
    l2_out = np.asarray(runner.infer_rgb(rgb, "nhwc", tokens, noise=noise))
    shape_ok = (l0_out.shape == (runner.action_horizon, runner.action_dim)
                and l2_out.shape == (runner.action_horizon, runner.action_dim))
    fin = bool(np.all(np.isfinite(l0_out)) and np.all(np.isfinite(l2_out)))
    out_npz = os.path.join(OUT_DIR, "h3v2_t49_output.npz")
    np.savez(out_npz, l0_out=l0_out, l2_out=l2_out,
             meta=np.array(json.dumps({"mode": "h3v2", "H": 10,
                                       "T_tokens": int(tokens.shape[0]),
                                       "seed": SEED, "prompt": PROMPT})))
    print(f"  output shape {l0_out.shape} finite={fin} -> {out_npz}",
          flush=True)

    post = gpu_snapshot()
    p50 = s0["p50"]
    result = {
        "schema": "apxinf.corex.stage9_h3v2.real_t49.v1",
        "mode": "h3v2",
        "kill_switch_env": None,
        "protocol": {
            "precision": "BF16", "batch": 1, "H": 10,
            "T_tokens": int(tokens.shape[0]), "views": VIEWS,
            "image_size": int(runner.image_size),
            "action_dim": int(runner.action_dim), "flow_steps": DENOISE,
            "warmup": WARMUP, "samples": SAMPLES, "seed": SEED,
            "run_mode": "solo", "concurrency": 1, "websocket": False,
            "mujoco": False, "libero_worker": False, "gpu_exclusive": True,
            "prompt": PROMPT, "discrete_state": True, "state_dim": STATE_DIM,
        },
        "layers_ms": {"L0_model": s0, "L1_rust": s1, "L2_python_api": s2},
        "references": {"baseline_t49_p50": HIST_BASELINE_T49_P50,
                       "h2_t49_p50": H2_T49_P50},
        "speedup_vs_baseline": HIST_BASELINE_T49_P50 / p50,
        "speedup_vs_h2": H2_T49_P50 / p50,
        "integrity": {"output_shape": list(l0_out.shape),
                      "shape_ok": shape_ok, "finite": fin},
        "fixed_input": {"path": FIXED_NPZ, "sha256": fixed_sha,
                        "reused_read_only": True},
        "output_npz": out_npz,
        "gpu_pre": {k: v for k, v in pre.items() if k != "raw"},
        "gpu_post": {k: v for k, v in post.items() if k != "raw"},
        "wheel": {"apxinf_py_so": so_path, "sha256": so_sha},
        "load_seconds": round(load_s, 1),
    }
    out_json = os.path.join(OUT_DIR, "h3v2_t49_benchmark.json")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)

    print("\n" + "=" * 70)
    print(f"L0_model      p50 = {s0['p50']:.2f} ms  (p95 {s0['p95']:.2f})")
    print(f"L1_rust       p50 = {s1['p50']:.2f} ms")
    print(f"L2_python_api p50 = {s2['p50']:.2f} ms")
    print(f"speedup vs baseline 661.42 : "
          f"{HIST_BASELINE_T49_P50 / p50:.2f}x")
    print(f"speedup vs H2 336.82      : {H2_T49_P50 / p50:.2f}x")
    print(f"\nSaved -> {out_json}")
    policy.close()
    print("STAGE9-T49-H3V2-DONE", flush=True)


if __name__ == "__main__":
    main()
