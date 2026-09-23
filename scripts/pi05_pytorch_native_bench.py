#!/usr/bin/env python3
"""PI0.5 original PyTorch/LeRobot inference benchmark on MRC-V100 (CoreX 4.4.0).

Measures the ORIGINAL PyTorch/LeRobot PI0.5 inference path under conditions
matched to the fixed ApxInf native baseline (L0 p50 = 955.26 ms; BF16, batch=1,
2 real camera views, 224x224 model input, H=50, 10 flow-matching denoise steps,
fixed inputs + fixed noise, warmup=10, samples=30, checkpoint load excluded).

Timed boundary (PYTORCH_MODEL): inputs ready (LeRobot preprocessor output,
already on GPU) -> PI05Policy.predict_action_chunk (image resize/pad + SigLIP
vision tower + language embedding + prefix forward + 10 denoise steps + unpad)
-> full action chunk (1, 50, 7).

Precision modes (standard PyTorch mechanisms only; zero model-code modification):
  1. fp32_full_chunk                 -- checkpoint-shipped dtype (dtype=float32)
  2. bf16_autocast_full_chunk        -- PRIMARY: fp32 weights + torch.autocast bf16
  3. bf16_autocast_l0_sample_actions -- same autocast bf16, images pre-resized
                                        outside the timed region; sample_actions
                                        only (ApxInf-L0-aligned boundary)
  4. native_bf16_probe               -- the model's own
       to_bfloat16_for_selected_params("bfloat16") (identical to loading with
       config dtype="bfloat16"); probed with try/except and documented.

Run inside the pi05-runner container:
    python /tmp/pi05_pytorch_native_bench.py
Saves /tmp/pytorch_pi05_native_bench.json
"""
import json
import os
import statistics
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch

MODEL_DIR = "/model"
TOKENIZER_DIR = "/model/tokenizer"  # local slow Gemma tokenizer (the fast one
                                    # emits all-zero ids for batched padded calls)
OUT = "/tmp/pytorch_pi05_native_bench.json"
TASK = "pick up the red mug and place it on the plate"
SEED = 42
WARMUP = 10
SAMPLES = 30
B = 1
APXINF_L0_P50_MS = 955.26  # fixed ApxInf native baseline (BF16, batch=1, H=50)

print("bench: importing lerobot...", flush=True)
import transformers
import lerobot.policies.pi05.modeling_pi05 as m_pi05
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors
from lerobot.configs.policies import PreTrainedConfig
import importlib.metadata as md

OBS_LANGUAGE_TOKENS = m_pi05.OBS_LANGUAGE_TOKENS
OBS_LANGUAGE_ATTENTION_MASK = m_pi05.OBS_LANGUAGE_ATTENTION_MASK

_orig_atfp = transformers.AutoTokenizer.from_pretrained


def _local_paligemma(name, *args, **kwargs):
    if isinstance(name, str) and "paligemma" in name.lower():
        kwargs["use_fast"] = False
        kwargs["local_files_only"] = True
        return _orig_atfp(TOKENIZER_DIR, *args, **kwargs)
    return _orig_atfp(name, *args, **kwargs)


transformers.AutoTokenizer.from_pretrained = _local_paligemma

assert torch.cuda.is_available(), "CUDA not available"
device = torch.device("cuda")
gpu_name = torch.cuda.get_device_name(0)
gpu_cap = torch.cuda.get_device_capability(0)
VER = {
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "lerobot": md.version("lerobot"),
    "transformers": md.version("transformers"),
    "numpy": np.__version__,
}
print(f"bench: torch {VER['torch']} (cuda {VER['torch_cuda']}) | lerobot {VER['lerobot']} | "
      f"transformers {VER['transformers']} | GPU {gpu_name} cap {gpu_cap}", flush=True)
# ------------------------------------------------------------------ load model
print("bench: loading policy (EXCLUDED from timing)...", flush=True)
t0 = time.perf_counter()
config = PreTrainedConfig.from_pretrained(MODEL_DIR)
config.device = device  # saved config says "mps" (Mac export)
policy = PI05Policy.from_pretrained(MODEL_DIR, config=config).to(device).eval()
torch.cuda.synchronize()
load_s = time.perf_counter() - t0
print(f"bench: policy loaded in {load_s:.1f}s", flush=True)


def dtype_probe():
    m = policy.model.paligemma_with_expert
    vt = m.paligemma.vision_tower.vision_model
    return {
        "vlm_q_proj": str(m.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype),
        "vlm_mlp": str(m.paligemma.language_model.layers[0].mlp.up_proj.weight.dtype),
        "expert_q_proj": str(m.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype),
        "vision_patch_embed": str(vt.embeddings.patch_embedding.weight.dtype),
        "vision_q_proj": str(vt.encoder.layers[0].self_attn.q_proj.weight.dtype),
        "fm_head_action_in_proj": str(policy.model.action_in_proj.weight.dtype),
    }


DT_FP32 = dtype_probe()
print(f"bench: dtypes after load (checkpoint dtype field={config.dtype}): "
      f"{json.dumps(DT_FP32)}", flush=True)

# ------------------------------------------------- preprocessor + fixed inputs
raw = json.load(open(f"{MODEL_DIR}/norm_stats.json"))
ns = raw["norm_stats"] if "norm_stats" in raw else raw
dataset_stats = {
    "observation.state": {k: torch.tensor(v, dtype=torch.float32) for k, v in ns["state"].items()},
    "action": {k: torch.tensor(v, dtype=torch.float32) for k, v in ns["actions"].items()},
}
preprocessor, _post = make_pi05_pre_post_processors(policy.config, dataset_stats)

rng = np.random.default_rng(SEED)


def img():
    a = rng.integers(0, 256, (B, 256, 256, 3), dtype=np.uint8)
    return torch.from_numpy(a).to(torch.float32).div(255.0).permute(0, 3, 1, 2)


batch = {
    "observation.images.image": img(),
    "observation.images.image2": img(),
    "observation.state": torch.tensor(
        [[0.05, -0.02, 0.75, 2.9, -0.1, -0.1, 0.028, -0.028]] * B, dtype=torch.float32
    ),
    "task": [TASK] * B,
}
processed = preprocessor(batch)  # inputs ready; timed region = predict_action_chunk
tokens = processed[OBS_LANGUAGE_TOKENS]
masks = processed[OBS_LANGUAGE_ATTENTION_MASK]

H = int(policy.config.chunk_size)
D = int(policy.config.max_action_dim)
STEPS = int(policy.config.num_inference_steps)
assert int(policy.model.config.chunk_size) == H and int(policy.model.config.max_action_dim) == D

# fixed flow-matching initial noise (pinned for reproducibility; latency-invariant)
fixed_noise = torch.from_numpy(rng.standard_normal((B, H, D)).astype(np.float32)).to(device)

# verify the noise kwarg reaches sample_actions; else pin sample_noise directly
_noise_kw = {"noise": fixed_noise}
NOISE_MODE = "predict_action_chunk(noise=...) kwarg"
try:
    with torch.no_grad():
        policy.predict_action_chunk(processed, **_noise_kw)
        torch.cuda.synchronize()
    print("bench: noise kwarg path OK", flush=True)
except TypeError as e:
    print(f"bench: noise kwarg rejected ({e}); pinning sample_noise", flush=True)
    _noise_kw = {}
    policy.model.sample_noise = lambda shape, dev=None, *a, **kw: fixed_noise
    NOISE_MODE = "sample_noise monkeypatch (pinned tensor)"


def _mask_all(tm):
    return bool(tm.all().item()) if torch.is_tensor(tm) else bool(tm)


# images pre-resized once (outside the timed region) for the L0-aligned mode;
# runtime truth for how many views the original path feeds through SigLIP:
# config empty_cameras=1 adds a padded dummy view that still runs through the
# vision tower (only its attention is masked) -- checkpoint-config behavior.
images_pre, img_masks_pre = policy._preprocess_images(processed)
n_views = len(images_pre)
views_info = [{"shape": list(t.shape), "mask_all": _mask_all(tm)}
              for t, tm in zip(images_pre, img_masks_pre)]
input_devs = {k: str(v.device) for k, v in processed.items() if torch.is_tensor(v)}
print(f"bench: processed keys {sorted(processed.keys())}", flush=True)
print(f"bench: tensor devices {sorted(set(input_devs.values()))} | tokens {tuple(tokens.shape)} "
      f"| image_resolution {tuple(policy.config.image_resolution)}", flush=True)
print(f"bench: views through vision tower: {n_views} {views_info} "
      f"(empty_cameras={policy.config.empty_cameras})", flush=True)
# ------------------------------------------------------------------ mode runner
def full_chunk():
    return policy.predict_action_chunk(processed, **_noise_kw)


def bf16_autocast_full_chunk():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return policy.predict_action_chunk(processed, **_noise_kw)


def bf16_autocast_l0_sample_actions():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return policy.model.sample_actions(
            images_pre, img_masks_pre, tokens, masks, **_noise_kw
        )


def run_mode(name, fn):
    if hasattr(torch.cuda, "reset_peak_memory_stats"):
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for _ in range(WARMUP):
            fn()
        torch.cuda.synchronize()
        times, out = [], None
        for _ in range(SAMPLES):
            t = time.perf_counter()
            out = fn()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t) * 1000.0)
    peak = (round(torch.cuda.max_memory_allocated() / 1e9, 2)
            if hasattr(torch.cuda, "max_memory_allocated") else None)
    s = sorted(times)
    n = len(s)
    stats = {
        "p50_ms": round(s[int(0.50 * (n - 1))], 2),
        "p95_ms": round(s[int(0.95 * (n - 1))], 2),
        "mean_ms": round(statistics.fmean(times), 2),
        "std_ms": round(statistics.pstdev(times), 2),
        "min_ms": round(s[0], 2),
        "max_ms": round(s[-1], 2),
        "n": n,
    }
    of = out.detach().float().cpu()
    checks = {
        "shape": list(of.shape),
        "finite": bool(torch.isfinite(of).all()),
        "min": round(float(of.min()), 5),
        "max": round(float(of.max()), 5),
        "device": str(out.device),
        "dtype": str(out.dtype),
        "first_action": [round(v, 5) for v in of[0, 0].tolist()],
    }
    print(f"bench: {name}: p50 {stats['p50_ms']} ms | mean {stats['mean_ms']} | "
          f"min {stats['min_ms']} | max {stats['max_ms']} | peak {peak} GB | "
          f"out {checks['shape']} finite {checks['finite']}", flush=True)
    return {"stats": stats, "output": checks, "peak_gpu_mem_gb": peak,
            "times_ms": [round(t, 2) for t in times], "_tensor": of}


def det_check(fn):
    with torch.no_grad():
        a = fn()
        torch.cuda.synchronize()
        b = fn()
        torch.cuda.synchronize()
    af, bf = a.detach().float().cpu(), b.detach().float().cpu()
    return {"exact": bool(torch.equal(af, bf)),
            "max_abs_diff": round(float((af - bf).abs().max()), 8)}


modes = {}

# 1) fp32 (checkpoint-shipped dtype) -- reference
modes["fp32_full_chunk"] = run_mode("fp32_full_chunk", full_chunk)
det_fp32 = det_check(full_chunk)
print(f"bench: determinism fp32: {det_fp32}", flush=True)

# 2) BF16 (PRIMARY, matched to ApxInf): fp32 weights + torch.autocast bf16
modes["bf16_autocast_full_chunk"] = run_mode("bf16_autocast_full_chunk", bf16_autocast_full_chunk)
det_bf16 = det_check(bf16_autocast_full_chunk)
print(f"bench: determinism bf16-autocast: {det_bf16}", flush=True)

# 3) BF16 L0-aligned: sample_actions only, images pre-resized outside timing
modes["bf16_autocast_l0_sample_actions"] = run_mode(
    "bf16_autocast_l0_sample_actions", bf16_autocast_l0_sample_actions)

# cross-mode output deltas vs fp32 reference (quality context only)
ref = modes["fp32_full_chunk"]["_tensor"]
for _name in ("bf16_autocast_full_chunk", "bf16_autocast_l0_sample_actions"):
    _t = modes[_name]["_tensor"]
    if _t.shape == ref.shape:
        modes[_name]["max_abs_diff_vs_fp32"] = round(float((_t - ref).abs().max()), 5)
# 4) native-bf16 probe: the model's OWN to_bfloat16_for_selected_params
#    (identical to loading with config dtype="bfloat16")
print("bench: native-bf16 probe: model's own to_bfloat16_for_selected_params('bfloat16')...",
      flush=True)
native_probe = {
    "method": "policy.model.paligemma_with_expert.to_bfloat16_for_selected_params('bfloat16')",
    "equivalent_to": "loading with config dtype='bfloat16' (PI05Pytorch precision=config.dtype)",
    "dtypes_after": None, "works": None, "error": None,
}
try:
    policy.model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    torch.cuda.synchronize()
    native_probe["dtypes_after"] = dtype_probe()
    print(f"bench: native-bf16 dtypes: {json.dumps(native_probe['dtypes_after'])}", flush=True)
    with torch.no_grad():
        out = full_chunk()
        torch.cuda.synchronize()
    of = out.detach().float().cpu()
    native_probe.update({"works": True, "output_shape": list(of.shape),
                         "finite": bool(torch.isfinite(of).all())})
    with torch.no_grad():
        for _ in range(3):
            full_chunk()
        torch.cuda.synchronize()
        ts = []
        for _ in range(10):
            t = time.perf_counter()
            full_chunk()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1000.0)
    native_probe["informal_p50_ms_n10"] = round(sorted(ts)[int(0.5 * (len(ts) - 1))], 2)
except Exception as e:
    native_probe["works"] = False
    native_probe["error"] = f"{type(e).__name__}: {str(e)[:300]}"
print(f"bench: native-bf16 probe works={native_probe['works']} error={native_probe['error']}",
      flush=True)

# ------------------------------------------------------------------ path check
out_dev = modes["bf16_autocast_full_chunk"]["output"]["device"]
all_in_cuda = all(d.startswith("cuda") for d in set(input_devs.values()))
path_check = {
    "framework": f"PyTorch {VER['torch']} (torch.version.cuda={VER['torch_cuda']})",
    "lerobot": f"YES ({VER['lerobot']}, PI05Policy.predict_action_chunk)",
    "actual_gpu": f"{gpu_name} (capability {gpu_cap[0]},{gpu_cap[1]})",
    "param_device": str(next(policy.parameters()).device),
    "input_devices": sorted(set(input_devs.values())),
    "output_device": out_dev,
    "corex_runtime": ("/usr/local/corex-4.4.0 present"
                      if os.path.isdir("/usr/local/corex-4.4.0")
                      else "/usr/local/corex-4.4.0 MISSING"),
    "precision_primary": "BF16 via torch.autocast('cuda', bfloat16) on fp32 weights",
    "precision_reference": "fp32 (checkpoint dtype field)",
    "cpu_fallback": "NO" if all_in_cuda and out_dev.startswith("cuda") else "YES",
    "attention_implementation": "eager (forced by sample_actions)",
    "torch_compile": "NO (config compile_model=false)",
}
print("=" * 78, flush=True)
print("PATH CHECK", flush=True)
for _k, _v in path_check.items():
    print(f"  {_k:26s}: {_v}", flush=True)
print("=" * 78, flush=True)
# ------------------------------------------------------------------ comparison
def cmp(p50):
    diff = p50 - APXINF_L0_P50_MS
    return {
        "pytorch_p50_ms": p50,
        "apxinf_l0_p50_ms": APXINF_L0_P50_MS,
        "diff_ms": round(diff, 2),
        "ratio_pytorch_over_apxinf": round(p50 / APXINF_L0_P50_MS, 3),
        "apxinf_faster_pct": round(diff / p50 * 100.0, 2),
    }


comparison = {
    "formula": "(PyTorch_p50 - 955.26) / PyTorch_p50 * 100",
    "boundary_note": ("ApxInf L0 = precomputed patches -> actions; PyTorch full_chunk = preprocessed "
                      "inputs -> (1,50,7) (adds a ~1-3 ms resize inside the API call); "
                      "l0_sample_actions is the stricter L0-aligned boundary"),
    "bf16_autocast_full_chunk": cmp(modes["bf16_autocast_full_chunk"]["stats"]["p50_ms"]),
    "bf16_autocast_l0_sample_actions": cmp(modes["bf16_autocast_l0_sample_actions"]["stats"]["p50_ms"]),
    "fp32_full_chunk": cmp(modes["fp32_full_chunk"]["stats"]["p50_ms"]),
}
print("=== COMPARISON vs ApxInf native baseline (L0 p50 = 955.26 ms, BF16) ===", flush=True)
for _name in ("bf16_autocast_full_chunk", "bf16_autocast_l0_sample_actions", "fp32_full_chunk"):
    _c = comparison[_name]
    _d = _c["diff_ms"]
    if _d > 0:
        _verdict = (f"ApxInf faster by {_c['apxinf_faster_pct']}% "
                    f"(PyTorch = {_c['ratio_pytorch_over_apxinf']}x the ApxInf latency)")
    elif _d < 0:
        _verdict = f"PyTorch faster by {abs(_c['apxinf_faster_pct'])}%"
    else:
        _verdict = "equal"
    print(f"  {_name}: PyTorch p50 {_c['pytorch_p50_ms']} ms | diff {_d:+.2f} ms | {_verdict}",
          flush=True)

# ------------------------------------------------------------------ save JSON
results = {
    "schema": "pytorch.pi05.native.bench.v1",
    "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "stack": ("Python->PyTorch (LeRobot PI05Policy, eager attention)"
              "->CoreX 4.4.0 (cuda 10.2)->MRC-V100-0x19"),
    "versions": VER,
    "device": {"name": gpu_name, "capability": list(gpu_cap),
               "param_device": str(next(policy.parameters()).device)},
    "benchmark": {
        "boundary": ("inputs ready (preprocessor output on GPU) -> predict_action_chunk "
                     "-> (B,H,action_dim_out)"),
        "batch": B, "H": H,
        "action_dim_internal": D,
        "action_dim_out": int(modes["fp32_full_chunk"]["output"]["shape"][-1]),
        "denoise_steps": STEPS,
        "views_through_vision_tower": n_views,
        "views_info": views_info,
        "empty_cameras_config": int(policy.config.empty_cameras),
        "image_input_hw": [256, 256],
        "image_model_hw": [int(policy.config.image_resolution[0])] * 2,
        "warmup": WARMUP, "samples": SAMPLES, "seed": SEED,
        "task_text": TASK,
        "noise": f"pinned numpy default_rng({SEED}) standard_normal {(B, H, D)} fp32",
        "noise_path": NOISE_MODE,
        "p50_formula": "sorted[int(0.5*(n-1))]",
        "checkpoint_dtype_field": str(config.dtype),
    },
    "path_check": path_check,
    "dtypes_after_load": DT_FP32,
    "modes_ms": {k: {kk: vv for kk, vv in v.items() if kk != "_tensor"}
                 for k, v in modes.items()},
    "native_bf16_probe": native_probe,
    "determinism": {"fp32": det_fp32, "bf16_autocast": det_bf16},
    "load_seconds_excluded": round(load_s, 1),
    "apxinf_baseline": {"name": "ApxInf native (fixed baseline, no re-run)",
                        "l0_p50_ms": APXINF_L0_P50_MS, "precision": "bf16"},
    "comparison": comparison,
}
json.dump(results, open(OUT, "w"), indent=2, ensure_ascii=False)
print(f"bench: results -> {OUT}", flush=True)
print("BENCH_OK", flush=True)




