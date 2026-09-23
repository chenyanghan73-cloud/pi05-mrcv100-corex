#!/usr/bin/env python3
"""PI0.5 PyTorch/LeRobot 2-VIEW fair benchmark on MRC-V100 (CoreX 4.4.0).

Fixes the single condition mismatch found in the previous 3-view PyTorch run:
the checkpoint config ships empty_cameras=1, so LeRobot's PI05Policy added ONE
dummy camera view (a -1-padded image with a zero attention mask, created in
modeling_pi05.py _preprocess_images) that STILL ran through the SigLIP vision
tower. The original PyTorch path therefore embedded 3 views (2 real + 1 dummy)
while the fixed ApxInf native baseline (L0 p50 = 955.26 ms) used views = 2.

The ONLY functional change vs scripts/pi05_pytorch_native_bench_3view_backup.py:
    config.empty_cameras = 0   (set BEFORE PI05Policy.from_pretrained)
With empty_cameras=0, PI05Config.validate_features() adds no
"observation.images.empty_camera_0" feature, _preprocess_images finds no
missing image key, and NO dummy view is created: exactly the 2 real cameras
(observation.images.image, observation.images.image2) enter the SigLIP vision
tower. No model code is modified; no attention/kernel/precision tricks added.

Runtime 2-view proof (measured, not inferred from config variables):
  * policy.config.image_features          -> exactly 2 real camera keys
  * policy._preprocess_images(processed)  -> 2 images, all masks True, 0 dummy
  * forward-pre-hook on the SigLIP vision tower -> exactly 2 tower calls of
    (1, 3, 224, 224) per predict_action_chunk; hard-asserted before timing

Held identical to the previous 3-view run: same checkpoint, task text, fixed
inputs (same rng consumption order: image, image2, noise), fixed noise seed 42,
BF16 via torch.autocast("cuda", bfloat16) on fp32 weights, batch=1, H=50,
denoise steps=10, warmup=10, samples=30, single model load with checkpoint
load excluded from the timed region, cuda:0 everywhere (no CPU fallback).

Boundaries (BF16 only this round; fp32 and native-bf16 intentionally NOT run):
  * PRIMARY    bf16_autocast_l0_sample_actions -- images pre-resized outside
               the timed region; sample_actions only. ApxInf-L0-aligned
               (ApxInf L0 = precomputed patches -> actions).
  * ADDITIONAL bf16_autocast_full_chunk       -- preprocessor output ->
               predict_action_chunk -> (1, 50, 7).

Fixed baselines (NOT re-run in this round):
  * ApxInf native/unoptimized L0_model p50 = 955.26 ms (views=2, BF16)
  * Previous PyTorch 3-view run: BF16 L0 p50 = 1368.60 ms, BF16 full_chunk
    p50 = 1274.32 ms

Run inside the pi05-runner container:
    python /tmp/pi05_pytorch_2view_bench.py
Saves /tmp/pytorch_pi05_2view_bench.json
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
OUT = "/tmp/pytorch_pi05_2view_bench.json"
TASK = "pick up the red mug and place it on the plate"
SEED = 42
WARMUP = 10
SAMPLES = 30
B = 1
APXINF_L0_P50_MS = 955.26  # fixed ApxInf native baseline (BF16, views=2, H=50)
PREV_3VIEW = {  # fixed results of the previous PyTorch 3-view run
    "bf16_l0_p50_ms": 1368.60,
    "bf16_full_chunk_p50_ms": 1274.32,
    "views_through_vision_tower": 3,
    "composition": "2 real + 1 dummy (empty_cameras=1); dummy still ran through SigLIP",
}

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
      f"transformers {VER['transformers']} | numpy {VER['numpy']} | gpu {gpu_name}", flush=True)
COREX_VER = "4.4.0" if os.path.isdir("/usr/local/corex-4.4.0") else "unknown"

# ------------------------------------------------------------------ load model
print("bench: loading policy (EXCLUDED from timing)...", flush=True)
t0 = time.perf_counter()
config = PreTrainedConfig.from_pretrained(MODEL_DIR)
config.device = device  # saved config says "mps" (Mac export)

# ---------------------------------------------------------------------------
# 2-VIEW CORRECTION -- the ONLY functional change vs the 3-view backup script.
# checkpoint config.json ships empty_cameras=1. PI05Policy.__init__ calls
# PI05Config.validate_features(), which appends one
# "observation.images.empty_camera_{i}" visual feature per empty camera.
# PI05Policy._preprocess_images then treats such keys as missing from the
# batch and appends a -1-padded dummy image with a zero mask that STILL runs
# through the SigLIP vision tower (only its attention is masked).
# Setting empty_cameras=0 BEFORE policy construction adds no empty-camera
# feature, so no dummy view is created: only the 2 real cameras enter the
# vision tower. (Change scope: empty_cameras / camera-view construction only;
# no model code touched.)
# ---------------------------------------------------------------------------
_empty_before = int(config.empty_cameras)
config.empty_cameras = 0
_dropped = [k for k in (config.input_features or {})
            if k.startswith("observation.images.empty_camera")]
for _k in _dropped:
    config.input_features.pop(_k)
VIEW_FIX = {
    "change": "config.empty_cameras: 1 -> 0 (before PI05Policy.from_pretrained)",
    "empty_cameras_before": _empty_before,
    "empty_cameras_after": int(config.empty_cameras),
    "dropped_feature_keys": _dropped,
    "note": ("prevents validate_features() from adding an empty-camera feature; "
             "_preprocess_images then creates no dummy view; no model code changed"),
}
policy = PI05Policy.from_pretrained(MODEL_DIR, config=config).to(device).eval()
torch.cuda.synchronize()
load_s = time.perf_counter() - t0
print(f"bench: policy loaded in {load_s:.1f}s", flush=True)
print(f"bench: view fix: {json.dumps(VIEW_FIX)}", flush=True)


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


DT_AFTER_LOAD = dtype_probe()
print(f"bench: dtypes after load (checkpoint dtype field={config.dtype}): "
      f"{json.dumps(DT_AFTER_LOAD)}", flush=True)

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
    "observation.images.image": img(),   # real camera 1 (same rng order as the
    "observation.images.image2": img(),  # 3-view run -> bit-identical pixels)
    "observation.state": torch.tensor(
        [[0.05, -0.02, 0.75, 2.9, -0.1, -0.1, 0.028, -0.028]] * B, dtype=torch.float32
    ),
    "task": [TASK] * B,
}
processed = preprocessor(batch)  # inputs ready; timed region = model execution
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


# images pre-resized once (outside the timed region) for the L0-aligned mode.
# With empty_cameras=0 this list contains ONLY the 2 real camera views; every
# mask is all-True (no dummy view exists to mask out).
images_pre, img_masks_pre = policy._preprocess_images(processed)
n_views = len(images_pre)
n_dummy_views = sum(0 if _mask_all(tm) else 1 for tm in img_masks_pre)
views_info = [{"shape": list(t.shape),
               "mask": [bool(v) for v in (tm.flatten().tolist()
                                          if torch.is_tensor(tm) else [tm])]}
              for t, tm in zip(images_pre, img_masks_pre)]
img_sums = [round(float(t.detach().float().sum()), 2) for t in images_pre]
noise_sum = round(float(fixed_noise.sum()), 2)
input_devs = {k: str(v.device) for k, v in processed.items() if torch.is_tensor(v)}
print(f"bench: processed keys {sorted(processed.keys())}", flush=True)
print(f"bench: tensor devices {sorted(set(input_devs.values()))} | tokens {tuple(tokens.shape)} "
      f"| image_resolution {tuple(policy.config.image_resolution)}", flush=True)
print(f"bench: views through vision tower: {n_views} {views_info} "
      f"(empty_cameras={policy.config.empty_cameras})", flush=True)

# ----------------------------------------------------- 2-VIEW RUNTIME VALIDATION
# Ground truth via a forward-pre-hook on the SigLIP vision tower: counts the
# image tensors that actually ENTER the tower during one full
# predict_action_chunk call (resize + SigLIP + language + prefix + 10 denoise).
tower = policy.model.paligemma_with_expert.paligemma.vision_tower
tower_inputs = []


def _tower_pre_hook(module, args, kwargs):
    pv = kwargs.get("pixel_values") if kwargs else None
    if pv is None:
        pv = next((a for a in args if torch.is_tensor(a) and a.ndim == 4), None)
    tower_inputs.append(tuple(int(x) for x in pv.shape) if pv is not None else None)


_hook = tower.register_forward_pre_hook(_tower_pre_hook, with_kwargs=True)
try:
    with torch.no_grad():
        _val_out = policy.predict_action_chunk(processed, **_noise_kw)
        torch.cuda.synchronize()
finally:
    _hook.remove()

views_in_tower = len(tower_inputs)
_res = tuple(int(x) for x in policy.config.image_resolution)
_all_in_cuda = all(d.startswith("cuda") for d in set(input_devs.values()))
_cpu_fallback = not (_all_in_cuda and str(_val_out.device).startswith("cuda"))
_cfg_img_keys = list(policy.config.image_features.keys())
n_cfg = len(_cfg_img_keys)

validation = {
    "real_camera_views": n_views - n_dummy_views,
    "dummy_views_created": n_dummy_views,
    "views_entering_siglip": views_in_tower,
    "tower_input_shapes": [list(s) if s else None for s in tower_inputs],
    "image_shapes": [list(t.shape) for t in images_pre],
    "vision_masks": [v["mask"] for v in views_info],
    "config_image_features": _cfg_img_keys,
    "empty_cameras": int(policy.config.empty_cameras),
    "gpu": gpu_name,
    "cpu_fallback": "YES" if _cpu_fallback else "NO",
    "val_output_shape": list(_val_out.shape),
}
assert n_views == 2, f"2-VIEW FAIL: _preprocess_images returned {n_views} views"
assert n_dummy_views == 0, f"2-VIEW FAIL: {n_dummy_views} dummy views created"
assert views_in_tower == 2, (f"2-VIEW FAIL: SigLIP vision tower received "
                             f"{views_in_tower} views: {tower_inputs}")
assert all(s == (B, 3) + _res for s in tower_inputs), \
    f"2-VIEW FAIL: unexpected tower input shapes: {tower_inputs}"
assert all(_mask_all(tm) for tm in img_masks_pre), \
    "2-VIEW FAIL: a vision mask is not all-True"
assert n_cfg == 2, f"2-VIEW FAIL: config image_features has {n_cfg} keys: {_cfg_img_keys}"

print("=" * 70, flush=True)
print("=== PYTORCH 2-VIEW VALIDATION ===", flush=True)
print(f"Real camera views:         {n_views - n_dummy_views}", flush=True)
print(f"Dummy views created:       {n_dummy_views}", flush=True)
print(f"Views entering SigLIP:     {views_in_tower} (tower input shapes: "
      f"{[list(s) for s in tower_inputs]})", flush=True)
print(f"Image tensor shape:        {[list(t.shape) for t in images_pre]}", flush=True)
print(f"Vision masks:              {validation['vision_masks']} (all True)", flush=True)
print(f"empty_cameras:             {int(policy.config.empty_cameras)} "
      f"(set to 0 before load; config image_features = {_cfg_img_keys})", flush=True)
print(f"Actual GPU:                {gpu_name}", flush=True)
print(f"CPU fallback:              {'YES' if _cpu_fallback else 'NO'}", flush=True)
print(f"noise seed unchanged:      {SEED} (pinned default_rng; noise sum {noise_sum})", flush=True)
print(f"inputs unchanged:          same rng order (image, image2, noise) as the "
      f"3-view run; img sums {img_sums}", flush=True)
print("2-VIEW VALIDATION: PASS", flush=True)
print("=" * 70, flush=True)

# ------------------------------------------------------------------ mode runner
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
# additional mode first (mirrors the previous 3-view run's execution order so
# the PRIMARY L0 number is measured under the same warm-cache conditions)
modes["bf16_autocast_full_chunk"] = run_mode("bf16_autocast_full_chunk", bf16_autocast_full_chunk)
det_full = det_check(bf16_autocast_full_chunk)
print(f"bench: determinism bf16-autocast full_chunk: {det_full}", flush=True)

# PRIMARY: strict ApxInf-L0-aligned boundary (precomputed image views ->
# sample_actions -> 10 flow-matching denoise steps -> (1, 50, 32))
modes["bf16_autocast_l0_sample_actions"] = run_mode(
    "bf16_autocast_l0_sample_actions", bf16_autocast_l0_sample_actions)
det_l0 = det_check(bf16_autocast_l0_sample_actions)
print(f"bench: determinism bf16-autocast l0_sample_actions: {det_l0}", flush=True)

# internal consistency: predict_action_chunk must equal sample_actions sliced
# to the checkpoint action dim (same computation + unpad)
_l0t = modes["bf16_autocast_l0_sample_actions"]["_tensor"]
_fct = modes["bf16_autocast_full_chunk"]["_tensor"]
consistency = {
    "l0_shape": list(_l0t.shape),
    "full_chunk_shape": list(_fct.shape),
    "equal_after_slice": bool(torch.equal(_l0t[:, :, :_fct.shape[-1]], _fct)),
}
print(f"bench: consistency l0 vs full_chunk (after slice): {consistency}", flush=True)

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
    "corex_runtime": (f"/usr/local/corex-4.4.0 present (CoreX {COREX_VER})"
                      if COREX_VER == "4.4.0" else "/usr/local/corex-4.4.0 MISSING"),
    "precision_primary": "BF16 via torch.autocast('cuda', bfloat16) on fp32 weights",
    "precision_note": ("fp32 / native-bf16 NOT run this round "
                       "(protocol: single fair BF16 result)"),
    "views": (f"2 real + 0 dummy; {views_in_tower} SigLIP tower calls per forward "
              f"(was 3 in the previous run)"),
    "cpu_fallback": "NO" if all_in_cuda and out_dev.startswith("cuda") else "YES",
    "attention_implementation": "eager (forced by sample_actions)",
    "torch_compile": "NO (config compile_model=false)",
}
print("=" * 78, flush=True)
print("PATH CHECK", flush=True)
for _k, _v in path_check.items():
    print(f"  {_k:26s}: {_v}", flush=True)
print("=" * 78, flush=True)

# ------------------------------------------------------------------ comparisons
p50_full = modes["bf16_autocast_full_chunk"]["stats"]["p50_ms"]
p50_l0 = modes["bf16_autocast_l0_sample_actions"]["stats"]["p50_ms"]

red_l0_ms = PREV_3VIEW["bf16_l0_p50_ms"] - p50_l0
red_l0_pct = red_l0_ms / PREV_3VIEW["bf16_l0_p50_ms"] * 100.0
red_full_ms = PREV_3VIEW["bf16_full_chunk_p50_ms"] - p50_full
red_full_pct = red_full_ms / PREV_3VIEW["bf16_full_chunk_p50_ms"] * 100.0
diff_apx = p50_l0 - APXINF_L0_P50_MS
ratio_apx = p50_l0 / APXINF_L0_P50_MS
apx_red_pct = diff_apx / p50_l0 * 100.0

comparison = {
    "formula_3view_to_2view": (f"({PREV_3VIEW['bf16_l0_p50_ms']} - p50_2view) / "
                               f"{PREV_3VIEW['bf16_l0_p50_ms']} * 100"),
    "formula_vs_apxinf": f"(p50_2view - {APXINF_L0_P50_MS}) / p50_2view * 100",
    "pytorch_2view_l0_p50_ms": p50_l0,
    "pytorch_2view_full_chunk_p50_ms": p50_full,
    "prev_pytorch_3view_l0_p50_ms": PREV_3VIEW["bf16_l0_p50_ms"],
    "prev_pytorch_3view_full_chunk_p50_ms": PREV_3VIEW["bf16_full_chunk_p50_ms"],
    "l0_reduction_vs_3view_ms": round(red_l0_ms, 2),
    "l0_reduction_vs_3view_pct": round(red_l0_pct, 2),
    "full_chunk_reduction_vs_3view_ms": round(red_full_ms, 2),
    "full_chunk_reduction_vs_3view_pct": round(red_full_pct, 2),
    "apxinf_l0_p50_ms": APXINF_L0_P50_MS,
    "apxinf_abs_diff_ms": round(diff_apx, 2),
    "pytorch_over_apxinf_ratio": round(ratio_apx, 3),
    "apxinf_reduction_pct": round(apx_red_pct, 2),
}

# ------------------------------------------------------------------ save JSON
results = {
    "schema": "pytorch.pi05.2view.bench.v1",
    "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "stack": (f"Python->PyTorch (LeRobot PI05Policy, eager attention)"
              f"->CoreX {COREX_VER} (cuda {torch.version.cuda})->{gpu_name}"),
    "versions": VER,
    "device": {"name": gpu_name, "capability": list(gpu_cap),
               "param_device": str(next(policy.parameters()).device)},
    "view_fix": VIEW_FIX,
    "two_view_validation": validation,
    "benchmark": {
        "boundary_primary": ("images pre-resized outside the timed region -> "
                             "sample_actions -> (B,H,32)  [ApxInf-L0-aligned]"),
        "boundary_additional": ("preprocessor output -> predict_action_chunk "
                                "-> (B,H,7)"),
        "batch": B, "H": H,
        "action_dim_internal": D,
        "action_dim_out": int(modes["bf16_autocast_full_chunk"]["output"]["shape"][-1]),
        "denoise_steps": STEPS,
        "views_through_vision_tower": views_in_tower,
        "real_views": n_views - n_dummy_views,
        "dummy_views": n_dummy_views,
        "views_info": views_info,
        "empty_cameras_config": int(policy.config.empty_cameras),
        "image_input_hw": [256, 256],
        "image_model_hw": [int(policy.config.image_resolution[0])] * 2,
        "warmup": WARMUP, "samples": SAMPLES, "seed": SEED,
        "task_text": TASK,
        "noise": f"pinned numpy default_rng({SEED}) standard_normal {(B, H, D)} fp32",
        "noise_path": NOISE_MODE,
        "noise_sum": noise_sum,
        "img_sums": img_sums,
        "p50_formula": "sorted[int(0.5*(n-1))]",
        "checkpoint_dtype_field": str(config.dtype),
        "precision": "BF16 via torch.autocast('cuda', bfloat16) on fp32 weights",
    },
    "path_check": path_check,
    "dtypes_after_load": DT_AFTER_LOAD,
    "modes_ms": {k: {kk: vv for kk, vv in v.items() if kk != "_tensor"}
                 for k, v in modes.items()},
    "determinism": {"bf16_autocast_full_chunk": det_full,
                    "bf16_autocast_l0_sample_actions": det_l0},
    "consistency_l0_vs_full_chunk": consistency,
    "load_seconds_excluded": round(load_s, 1),
    "prev_3view_reference": PREV_3VIEW,
    "apxinf_baseline": {"name": "ApxInf native (fixed baseline, no re-run)",
                        "l0_p50_ms": APXINF_L0_P50_MS,
                        "precision": "bf16", "views": 2},
    "comparison": comparison,
}
json.dump(results, open(OUT, "w"), indent=2, ensure_ascii=False)
print(f"bench: results -> {OUT}", flush=True)

# ------------------------------------------------------------ terminal reports
stats_l0 = modes["bf16_autocast_l0_sample_actions"]["stats"]
stats_fc = modes["bf16_autocast_full_chunk"]["stats"]
out_l0 = modes["bf16_autocast_l0_sample_actions"]["output"]
out_fc = modes["bf16_autocast_full_chunk"]["output"]

print("=" * 70, flush=True)
print("          PI0.5 PYTORCH 2-VIEW FAIR BENCHMARK", flush=True)
print("=" * 70, flush=True)
print(f"Framework:                   PyTorch / LeRobot (torch {VER['torch']}, "
      f"lerobot {VER['lerobot']})", flush=True)
print(f"GPU:                         {gpu_name}", flush=True)
print(f"CoreX:                       {COREX_VER}", flush=True)
print("Precision:                   BF16 (torch.autocast on fp32 weights)", flush=True)
print(f"Batch:                       {B}", flush=True)
print(f"Real views:                  {n_views - n_dummy_views}", flush=True)
print(f"Dummy views:                 {n_dummy_views}", flush=True)
print(f"Views entering Vision Tower: {views_in_tower}", flush=True)
print(f"Image:                       {int(policy.config.image_resolution[0])}"
      f"x{int(policy.config.image_resolution[1])}", flush=True)
print(f"H:                           {H}", flush=True)
print(f"Denoise steps:               {STEPS}", flush=True)
print(f"Warmup:                      {WARMUP}", flush=True)
print(f"Samples:                     {SAMPLES}", flush=True)
print("Model load excluded:         YES", flush=True)
print(f"CPU fallback:                {'YES' if _cpu_fallback else 'NO'}", flush=True)
print("-" * 70, flush=True)
print(f"{'layer / boundary':<26s}{'p50':>9s}{'p95':>9s}{'mean':>9s}"
      f"{'std':>8s}{'min':>9s}{'max':>9s}", flush=True)


def _row(name, s):
    return (f"{name:<26s}{s['p50_ms']:>9.2f}{s['p95_ms']:>9.2f}{s['mean_ms']:>9.2f}"
            f"{s['std_ms']:>8.2f}{s['min_ms']:>9.2f}{s['max_ms']:>9.2f}")


print(_row("PyTorch_L0 (PRIMARY)", stats_l0), flush=True)
print(_row("PyTorch_FullChunk (addl)", stats_fc), flush=True)
print(f"Output shape:                L0 {out_l0['shape']} | full_chunk {out_fc['shape']}", flush=True)
print(f"Finite:                      L0 {out_l0['finite']} | full_chunk {out_fc['finite']} "
      f"| L0 min {out_l0['min']} max {out_l0['max']}", flush=True)
print("=" * 70, flush=True)

print("=" * 70, flush=True)
print("              PYTORCH 3-VIEW vs 2-VIEW", flush=True)
print("=" * 70, flush=True)
print(f"{'Metric':<30s}{'3-view':>12s}{'2-view':>12s}{'reduction':>12s}", flush=True)
print(f"{'BF16 L0 p50 (ms)':<30s}{PREV_3VIEW['bf16_l0_p50_ms']:>12.2f}"
      f"{p50_l0:>12.2f}{red_l0_ms:>10.2f} ms", flush=True)
print(f"{'BF16 full_chunk p50 (ms)':<30s}{PREV_3VIEW['bf16_full_chunk_p50_ms']:>12.2f}"
      f"{p50_full:>12.2f}{red_full_ms:>10.2f} ms", flush=True)
print(f"Latency reduction (L0):      {red_l0_pct:.2f} %", flush=True)
print("说明:", flush=True)
print("3-view = 2 real + 1 dummy entering Vision Tower (empty_cameras=1)", flush=True)
print("2-view = only 2 real views entering Vision Tower (empty_cameras=0)", flush=True)
print("=" * 70, flush=True)

print("=" * 70, flush=True)
print("          FINAL FAIR COMPARISON — PYTORCH vs APXINF", flush=True)
print("=" * 70, flush=True)
print("Same conditions:", flush=True)
print(f"  GPU                 {gpu_name}", flush=True)
print(f"  CoreX               {COREX_VER}", flush=True)
print("  Precision           BF16", flush=True)
print("  Batch               1", flush=True)
print("  Views               2", flush=True)
print("  Image               224x224", flush=True)
print(f"  H                   {H}", flush=True)
print(f"  Denoise steps       {STEPS}", flush=True)
print("  Real checkpoint     YES", flush=True)
print("-" * 48, flush=True)
print(f"{'Runtime':<38s}{'L0 p50':>10s}", flush=True)
print("-" * 48, flush=True)
print(f"{'PyTorch / LeRobot 2-view':<38s}{p50_l0:>9.2f} ms", flush=True)
print(f"{'ApxInf / Rust native':<38s}{APXINF_L0_P50_MS:>9.2f} ms", flush=True)
print("-" * 48, flush=True)
print(f"Absolute difference: {diff_apx:.2f} ms", flush=True)
print(f"PyTorch / ApxInf ratio: {ratio_apx:.2f}x", flush=True)
print(f"ApxInf latency reduction vs PyTorch: {apx_red_pct:.2f} %", flush=True)
print("=" * 70, flush=True)

print("=" * 70, flush=True)
print("FINAL RESULT", flush=True)
print("=" * 70, flush=True)
print("PyTorch 3-view L0:", flush=True)
print(f"{PREV_3VIEW['bf16_l0_p50_ms']:.2f} ms", flush=True)
print("PyTorch 2-view L0:", flush=True)
print(f"{p50_l0:.2f} ms", flush=True)
print("ApxInf native 2-view L0:", flush=True)
print(f"{APXINF_L0_P50_MS:.2f} ms", flush=True)
print("3-view → 2-view PyTorch reduction:", flush=True)
print(f"{red_l0_pct:.2f} %", flush=True)
print("ApxInf vs PyTorch 2-view reduction:", flush=True)
print(f"{apx_red_pct:.2f} %", flush=True)
print("PyTorch / ApxInf ratio:", flush=True)
print(f"{ratio_apx:.2f}x", flush=True)
print("2-view validation:", flush=True)
print("PASS", flush=True)
print("FINAL STATUS:", flush=True)
print("FAIR 2-VIEW COMPARISON VERIFIED", flush=True)
print("=" * 70, flush=True)
print("BENCH_OK", flush=True)





