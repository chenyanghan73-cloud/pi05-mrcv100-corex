#!/usr/bin/env python3
"""PI0.5 PyTorch/LeRobot L0/L1/L2 layer benchmark on MRC-V100 (CoreX 4.4.0).

Adds the L0/L1/L2 timing boundaries to the ALREADY-VERIFIED 2-view path
(results/pytorch_pi05_native_2view/, 2-view validation PASS, L0 p50 1207.60 ms).
This round does NOT change the workload; no model code is modified, no perf
optimizations, no ApxInf runs (its three layer values are fixed references).

Layers (all real existing call chains, verified in container sources):
  L0_model      = PI05Pytorch.sample_actions(images, img_masks, tokens, masks,
                 noise=...) -> [1,50,32]  (model core; ApxInf L0_model closest)
  L1_policy     = PI05Policy.predict_action_chunk(processed, noise=...) ->
                 [1,50,7]  (policy wrapper: _preprocess_images resize +
                 sample_actions + unpad to physical action dim)
  L2_python_api = official LeRobot inference chain (same as
                 lerobot/async_inference/policy_server.py _predict_action_chunk):
                 preprocessor(raw observation) -> PI05Policy.predict_action_chunk
                 -> postprocessor per-timestep unnormalize + to CPU -> stacked
                 [1,50,7] final action returned to Python. (PI05Policy.select_action
                 is NOT used: its action-queue cache returns ~0 ms for 29/30
                 calls and would corrupt the per-call statistics.)

All layers share the same workload: same checkpoint, same 2 real views
(empty_cameras=0 fix from the verified 2-view round), same images/state/tokens,
same fixed noise (seed 42, same rng order), H=50, denoise=10, BF16 autocast,
batch=1, warmup=10, samples=30, single model load excluded, cuda synchronize
before/after every timed call.

Run inside the pi05-runner container:
    python /tmp/pi05_pytorch_l012_bench.py
Saves /tmp/pytorch_pi05_l012_bench.json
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
OUT = "/tmp/pytorch_pi05_l012_bench.json"
TASK = "pick up the red mug and place it on the plate"
SEED = 42
WARMUP = 10
SAMPLES = 30
B = 1
# fixed ApxInf three-layer reference values (recorded earlier; NOT re-run)
APXINF_L012 = {
    "L0_model": 955.26,
    "L1_rust": 954.24,
    "L2_python_api": 954.78,
}
# previous verified 2-view run (same workload, same boundaries as L0/L1 here)
PREV_2VIEW = {
    "l0_p50_ms": 1207.60,          # bf16_autocast_l0_sample_actions
    "full_chunk_p50_ms": 1244.46,  # = L1_policy boundary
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
# 2-VIEW condition (unchanged from the verified 2-view round): checkpoint
# config.json ships empty_cameras=1; PI05Config.validate_features() would add an
# empty-camera feature and _preprocess_images would append a dummy view that
# still runs through SigLIP. empty_cameras=0 keeps exactly the 2 real cameras.
# ---------------------------------------------------------------------------
_empty_before = int(config.empty_cameras)
config.empty_cameras = 0
for _k in [k for k in (config.input_features or {})
           if k.startswith("observation.images.empty_camera")]:
    config.input_features.pop(_k)
VIEW_FIX = {
    "change": "config.empty_cameras: 1 -> 0 (before PI05Policy.from_pretrained)",
    "empty_cameras_before": _empty_before,
    "empty_cameras_after": int(config.empty_cameras),
    "note": "same verified fix as the 2-view round; no model code changed",
}
policy = PI05Policy.from_pretrained(MODEL_DIR, config=config).to(device).eval()
torch.cuda.synchronize()
load_s = time.perf_counter() - t0
print(f"bench: policy loaded in {load_s:.1f}s", flush=True)
print(f"bench: view fix: {json.dumps(VIEW_FIX)}", flush=True)

DT_AFTER_LOAD = {
    "weights": str(next(policy.parameters()).dtype),
    "fm_head_action_in_proj": str(policy.model.action_in_proj.weight.dtype),
}
print(f"bench: dtypes after load (checkpoint dtype field={config.dtype}): "
      f"{json.dumps(DT_AFTER_LOAD)}", flush=True)

# ------------------------------------------------- preprocessor + fixed inputs
raw = json.load(open(f"{MODEL_DIR}/norm_stats.json"))
ns = raw["norm_stats"] if "norm_stats" in raw else raw
dataset_stats = {
    "observation.state": {k: torch.tensor(v, dtype=torch.float32) for k, v in ns["state"].items()},
    "action": {k: torch.tensor(v, dtype=torch.float32) for k, v in ns["actions"].items()},
}
preprocessor, postprocessor = make_pi05_pre_post_processors(policy.config, dataset_stats)

rng = np.random.default_rng(SEED)


def img():
    a = rng.integers(0, 256, (B, 256, 256, 3), dtype=np.uint8)
    return torch.from_numpy(a).to(torch.float32).div(255.0).permute(0, 3, 1, 2)


raw_batch = {
    "observation.images.image": img(),   # real camera 1 (same rng order as the
    "observation.images.image2": img(),  # verified 2-view run -> same pixels)
    "observation.state": torch.tensor(
        [[0.05, -0.02, 0.75, 2.9, -0.1, -0.1, 0.028, -0.028]] * B, dtype=torch.float32
    ),
    "task": [TASK] * B,
}
processed = preprocessor(raw_batch)  # LeRobot preprocessing output (L1 input)
tokens = processed[OBS_LANGUAGE_TOKENS]
masks = processed[OBS_LANGUAGE_ATTENTION_MASK]

H = int(policy.config.chunk_size)
D = int(policy.config.max_action_dim)
D_OUT = int(policy.config.output_features["action"].shape[0])
STEPS = int(policy.config.num_inference_steps)

# fixed flow-matching initial noise (pinned; identical tensor passed to ALL
# three layers so the model's actual work is identical at every layer)
fixed_noise = torch.from_numpy(rng.standard_normal((B, H, D)).astype(np.float32)).to(device)

_noise_kw = {"noise": fixed_noise}
NOISE_MODE = "predict_action_chunk/noise kwarg path VERIFIED"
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

# ------------------------------------------------- runtime 2-view validation
# Ground truth via a forward-pre-hook on the SigLIP vision tower: counts the
# image tensors that actually ENTER the tower during one full
# predict_action_chunk call (resize + SigLIP + language + prefix + 10 denoise).
# (Same hook method as the verified 2-view round.)
tower = policy.model.paligemma_with_expert.paligemma.vision_tower
tower_inputs = []


def _tower_hook(module, args, kwargs):
    pv = kwargs.get("pixel_values") if kwargs else None
    if pv is None:
        pv = next((a for a in args if torch.is_tensor(a) and a.ndim == 4), None)
    tower_inputs.append(tuple(int(x) for x in pv.shape) if pv is not None else None)


h = tower.register_forward_pre_hook(_tower_hook, with_kwargs=True)
try:
    with torch.no_grad():
        policy.predict_action_chunk(processed, **_noise_kw)
        torch.cuda.synchronize()
finally:
    h.remove()

assert len(tower_inputs) == 2, f"expected 2 SigLIP calls, got {len(tower_inputs)}"
assert all(s == (1, 3, 224, 224) for s in tower_inputs), f"bad tower shapes: {tower_inputs}"
img_keys = [k for k in policy.config.image_features]
state_key = [k for k in policy.config.input_features if "state" in k]
assert len(img_keys) == 2 and all("empty_camera" not in k for k in img_keys), \
    f"image_features must be 2 real keys, got {img_keys}"
assert any(masks.flatten()), "language attention mask all False"

TWO_VIEW = {
    "status": "PASS",
    "siglip_tower_calls": len(tower_inputs),
    "tower_input_shapes": [list(s) for s in tower_inputs],
    "dummy_views": 0,
    "image_features": img_keys,
    "state_feature": state_key[0] if state_key else None,
    "language_mask_any_true": bool(any(masks.flatten())),
    "validation_method": "forward-pre-hook on paligemma_with_expert.paligemma.vision_tower counted calls during one predict_action_chunk",
}
print("\n=========== 2-VIEW RUNTIME VALIDATION ===========", flush=True)
print(f"SigLIP tower forward calls : {len(tower_inputs)}", flush=True)
for s in tower_inputs:
    print(f"  tower input shape        : {list(s)}", flush=True)
print(f"dummy views                : 0", flush=True)
print(f"image_features             : {img_keys}", flush=True)
print(f"language mask any True     : {TWO_VIEW['language_mask_any_true']}", flush=True)
print("2-VIEW VALIDATION: PASS", flush=True)
print("=================================================\n", flush=True)

# ---------------------------------------------------- L0/L1/L2 layer functions
# L0_model: model core. All input tensors are prepared OUTSIDE the timed region
# (policy._preprocess_images is policy-level work and belongs to L1).
images_pre, img_masks_pre = policy._preprocess_images(processed)


def l0_model():
    """L0_model: PI05Pytorch.sample_actions on fully prepared tensors -> [1,50,32]."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return policy.model.sample_actions(images_pre, img_masks_pre, tokens, masks, **_noise_kw)


def l1_policy():
    """L1_policy: PI05Policy.predict_action_chunk(processed) -> [1,50,7].

    Contains policy wrapper (eval), _preprocess_images resize, sample_actions,
    unpad to physical action dim. No disk I/O, no checkpoint load, no input
    creation (processed/preprocessor output is fixed and shared).
    """
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return policy.predict_action_chunk(processed, **_noise_kw)


def l2_python_api():
    """L2_python_api: official LeRobot inference chain (policy_server.py style).

    raw/fixed observation -> LeRobot preprocessor (normalize, state tokenizer,
    PaliGemma tokenize, device placement) -> PI05Policy.predict_action_chunk ->
    postprocessor per-timestep unnormalize + to CPU -> stacked final action
    returned to Python. (select_action is NOT used: its action-queue cache would
    return ~0 ms for 29/30 calls and corrupt the per-call statistics.)
    """
    with torch.autocast("cuda", dtype=torch.bfloat16):
        proc = preprocessor(raw_batch)
        chunk = policy.predict_action_chunk(proc, **_noise_kw)
        outs = [postprocessor(chunk[:, i, :]) for i in range(chunk.shape[1])]
        return torch.stack(outs, dim=1).detach().cpu()


LAYERS = [
    ("L0_model", l0_model),
    ("L1_policy", l1_policy),
    ("L2_python_api", l2_python_api),
]


def stats_ms(ms):
    xs = sorted(ms)
    n = len(xs)
    return {
        "p50_ms": round(xs[int(0.5 * (n - 1))], 2),
        "p95_ms": round(xs[int(0.95 * (n - 1))], 2),
        "mean_ms": round(statistics.fmean(ms), 2),
        "std_ms": round(statistics.pstdev(ms), 2),
        "min_ms": round(xs[0], 2),
        "max_ms": round(xs[-1], 2),
    }


def run_layer(name, fn):
    """warmup=10 then samples=30 timed calls; synchronize around EVERY timed call."""
    print(f"bench: {name}: warmup {WARMUP}...", flush=True)
    with torch.no_grad():
        for _ in range(WARMUP):
            fn()
        torch.cuda.synchronize()
        times_ms, first, out = [], None, None
        for i in range(SAMPLES):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)
            if first is None:
                first = out.detach().float().cpu().clone()
        max_abs_diff = float((out.detach().float().cpu() - first).abs().max().item())
    st = stats_ms(times_ms)
    shape = list(out.shape)
    finite = bool(torch.isfinite(out.detach().float()).all().item())
    assert finite, f"{name}: non-finite output"
    res = {
        "layer": name,
        "stats": st,
        "times_ms": [round(x, 3) for x in times_ms],
        "output_shape": shape,
        "output_finite": finite,
        "output_device": str(out.device),
        "determinism_max_abs_diff_over_samples": max_abs_diff,
    }
    print(f"bench: {name}: p50={st['p50_ms']:.2f} p95={st['p95_ms']:.2f} mean={st['mean_ms']:.2f} "
          f"std={st['std_ms']:.2f} min={st['min_ms']:.2f} max={st['max_ms']:.2f} | shape={shape} "
          f"finite={finite} det_max_abs_diff={max_abs_diff}", flush=True)
    return res, first


RESULTS, FIRSTS = {}, {}
for name, fn in LAYERS:
    res, first = run_layer(name, fn)
    RESULTS[name] = res
    FIRSTS[name] = first

# cross-layer consistency: identical workload proof (same checkpoint, same 2
# views, same images/state/tokens, same fixed noise, same BF16 autocast)
l0_out, l1_out, l2_out = FIRSTS["L0_model"], FIRSTS["L1_policy"], FIRSTS["L2_python_api"]
XCHECK = {
    "l0_shape": RESULTS["L0_model"]["output_shape"],
    "l1_shape": RESULTS["L1_policy"]["output_shape"],
    "l2_shape": RESULTS["L2_python_api"]["output_shape"],
    "l0_vs_l1_sliced_max_abs_diff": float((l0_out[:, :, :D_OUT] - l1_out).abs().max().item()),
    "l1_vs_l2_relation": "L2 = UnnormalizerProcessorStep(L1) per timestep (linear unnormalize, + to CPU)",
    "l2_abs_min": float(l2_out.abs().min().item()),
    "l2_abs_max": float(l2_out.abs().max().item()),
}
assert XCHECK["l0_vs_l1_sliced_max_abs_diff"] == 0.0, \
    f"L0 sliced vs L1 mismatch: {XCHECK['l0_vs_l1_sliced_max_abs_diff']}"
assert torch.isfinite(l2_out).all(), "L2 output non-finite"
print(f"bench: cross-layer: L0[..., :{D_OUT}] vs L1 max_abs_diff = "
      f"{XCHECK['l0_vs_l1_sliced_max_abs_diff']} (0 => same model work at L0/L1); "
      f"L2 is unnormalized(L1) on CPU", flush=True)

# ---------------------------------------------------------------- layer deltas
def delta(a_name, b_name):
    a, b = RESULTS[a_name]["stats"], RESULTS[b_name]["stats"]
    d = round(b["p50_ms"] - a["p50_ms"], 2)
    band = round(max(a["std_ms"], b["std_ms"]), 2)
    if d < 0 and abs(d) < band:
        note = "measurement noise / statistically indistinguishable"
    elif abs(d) < band:
        note = "within run-to-run noise band (band = max std of the two layers)"
    else:
        note = "beyond noise band"
    return {"p50_delta_ms": d, "noise_band_ms": band, "note": note}


DELTAS = {
    "L1-L0": delta("L0_model", "L1_policy"),
    "L2-L1": delta("L1_policy", "L2_python_api"),
    "L2-L0": delta("L0_model", "L2_python_api"),
}

py_l0 = RESULTS["L0_model"]["stats"]["p50_ms"]
py_l1 = RESULTS["L1_policy"]["stats"]["p50_ms"]
py_l2 = RESULTS["L2_python_api"]["stats"]["p50_ms"]
APX_DELTA = {
    "L0_model": round(py_l0 - APXINF_L012["L0_model"], 2),
    "L1_wrapper": round(py_l1 - APXINF_L012["L1_rust"], 2),
    "L2_python_api": round(py_l2 - APXINF_L012["L2_python_api"], 2),
}
PRIMARY = {
    "pytorch_l0_ms": py_l0,
    "apxinf_l0_ms": APXINF_L012["L0_model"],
    "difference_ms": round(py_l0 - APXINF_L012["L0_model"], 2),
    "apxinf_latency_reduction_pct": round(
        (py_l0 - APXINF_L012["L0_model"]) / py_l0 * 100.0, 2),
    "note": "L0_model is the primary fair comparison (same model-core boundary)",
}

# correctness assertions (section 7)
assert RESULTS["L0_model"]["output_shape"] == [1, H, D], RESULTS["L0_model"]["output_shape"]
assert RESULTS["L1_policy"]["output_shape"] == [1, H, D_OUT], RESULTS["L1_policy"]["output_shape"]
assert RESULTS["L2_python_api"]["output_shape"] == [1, H, D_OUT], RESULTS["L2_python_api"]["output_shape"]
assert all(RESULTS[n]["output_finite"] for n in RESULTS)
FINAL_STATUS = "PYTORCH L0/L1/L2 VERIFIED"

LAYER_DEFS = {
    "L0_model": "PI05Pytorch.sample_actions(images, img_masks, tokens, masks, noise=fixed_noise) -> [1,50,32] internal action representation (padded to max_action_dim=32)",
    "L1_policy": "PI05Policy.predict_action_chunk(processed, noise=fixed_noise) -> [1,50,7]; contains policy.eval(), _preprocess_images resize, sample_actions, unpad to output action_dim=7",
    "L2_python_api": "LeRobot official inference chain (as lerobot.async_inference.policy_server._predict_action_chunk): make_pi05_pre_post_processors preprocessor(raw observation) -> PI05Policy.predict_action_chunk -> postprocessor per-timestep (UnnormalizerProcessorStep + DeviceProcessorStep cpu) -> torch.stack -> [1,50,7] final action on CPU",
    "L2_select_action_exclusion": "PI05Policy.select_action not used: its action-queue cache returns ~0 ms for 29/30 calls, corrupting per-call statistics",
}

PAYLOAD = {
    "benchmark": "pytorch_pi05_l012_2view",
    "model": "PI0.5",
    "framework": "PyTorch / LeRobot",
    "device": gpu_name,
    "cuda_capability": list(gpu_cap),
    "corex": COREX_VER,
    "versions": VER,
    "workload": {
        "precision": "BF16 (torch.autocast around every layer call)",
        "batch": B, "views": 2, "dummy_views": 0, "image": "224x224 (SigLIP input)",
        "chunk_size_H": H, "action_dim_internal": D, "action_dim_output": D_OUT,
        "denoise_steps": STEPS, "seed": SEED, "fixed_input": True, "fixed_noise": True,
        "warmup": WARMUP, "samples": SAMPLES, "model_load_excluded": True,
        "cpu_fallback": False, "noise_mode": NOISE_MODE,
    },
    "layers": RESULTS,
    "layer_definitions": LAYER_DEFS,
    "deltas": DELTAS,
    "cross_layer_consistency": XCHECK,
    "two_view_validation": TWO_VIEW,
    "view_fix": VIEW_FIX,
    "apxinf_reference": {
        "values_ms": APXINF_L012,
        "deltas_ms": APX_DELTA,
        "primary": PRIMARY,
        "L1_comparison_note": "PyTorch L1_policy != ApxInf L1_rust: both are wrapper-level boundaries of their own runtime, but internals differ; L1 is a wrapper-level latency reference only",
        "apxinf_not_rerun": True,
    },
    "previous_2view_run_reference": PREV_2VIEW,
    "model_load_seconds": round(load_s, 1),
    "final_status": FINAL_STATUS,
}
with open(OUT, "w") as f:
    json.dump(PAYLOAD, f, indent=2)
print(f"bench: saved {OUT}", flush=True)

# ------------------------------------------------- terminal report (sections 8+9)


def stat_row(name, s):
    return (f"{name:<15}" + f"{s['p50_ms']:>9.2f}" + f"{s['p95_ms']:>10.2f}"
            + f"{s['mean_ms']:>10.2f}" + f"{s['std_ms']:>9.2f}"
            + f"{s['min_ms']:>10.2f}" + f"{s['max_ms']:>10.2f}")


STAT_HDR = (f"{'layer':<15}" + f"{'p50':>9}" + f"{'p95':>10}" + f"{'mean':>10}"
            + f"{'std':>9}" + f"{'min':>10}" + f"{'max':>10}")
S0 = RESULTS["L0_model"]["stats"]
S1 = RESULTS["L1_policy"]["stats"]
S2 = RESULTS["L2_python_api"]["stats"]


def delta_line(label, key):
    d = DELTAS[key]
    line = f"{label}: {d['p50_delta_ms']:+.2f} ms"
    if "indistinguishable" in d["note"]:
        line += f"   [{d['note']}]"
    elif d["note"].startswith("within"):
        line += f"   [{d['note']}]"
    return line


lines8 = [
    "═══ FINAL BENCHMARK RESULTS ═══",
    "",
    f"PI0.5 in-process latency | PyTorch/LeRobot | BF16 H={H} Dmodel={D} views=2 denoise={STEPS} | cuda:0 (CoreX)",
    "",
    STAT_HDR,
    stat_row("L0_model", S0),
    stat_row("L1_policy", S1),
    stat_row("L2_python_api", S2),
    "",
    delta_line("L1-L0", "L1-L0"),
    delta_line("L2-L1", "L2-L1"),
    delta_line("L2-L0", "L2-L0"),
    "",
    "Build/Runtime: PyTorch / LeRobot",
    f"Warmup: {WARMUP}",
    f"Samples: {SAMPLES}",
    "",
    f"Device: {gpu_name}",
    f"CoreX: {COREX_VER}",
    "",
    "Precision: BF16",
    "Views: 2",
    "Image: 224x224",
    f"H: {H}",
    f"Action dim: {D}",
    f"Denoise steps: {STEPS}",
    "",
    "L0 timing: synchronized Python perf_counter around model.sample_actions",
    "L1 timing: synchronized Python perf_counter around PI05Policy.predict_action_chunk",
    "L2 timing: synchronized Python perf_counter around LeRobot processor pipeline (preprocessor -> predict_action_chunk -> per-timestep postprocessor)",
    "",
    "Model load excluded: YES",
    "CPU fallback: NO",
    "",
    f"L0 output shape: {RESULTS['L0_model']['output_shape']} (internal action representation, padded to dim {D})",
    f"L1 output shape: {RESULTS['L1_policy']['output_shape']} (physical action slice, action_dim {D_OUT})",
    f"L2 output shape: {RESULTS['L2_python_api']['output_shape']} (postprocessed/unnormalized physical action on CPU)",
    "",
    "2-view validation: PASS",
]
print("\n".join(lines8), flush=True)

lines9 = [
    "",
    "================================================================================",
    "                     PYTORCH vs APXINF",
    "================================================================================",
    "",
    f"{'layer':<15}{'PyTorch/LeRobot':>22}{'ApxInf/Rust':>18}{'difference':>15}",
    f"{'L0_model':<15}{py_l0:>15.2f} ms{APXINF_L012['L0_model']:>12.2f} ms{APX_DELTA['L0_model']:>+13.2f} ms",
    f"{'L1 wrapper':<15}{py_l1:>15.2f} ms{APXINF_L012['L1_rust']:>12.2f} ms{APX_DELTA['L1_wrapper']:>+13.2f} ms",
    f"{'L2_python_api':<15}{py_l2:>15.2f} ms{APXINF_L012['L2_python_api']:>12.2f} ms{APX_DELTA['L2_python_api']:>+13.2f} ms",
    "",
    "NOTE: PyTorch L1_policy != ApxInf L1_rust. Both are wrapper-level boundaries",
    "of their own runtime, but the internal implementations differ, so L1 is a",
    "wrapper-level latency reference only. The primary fair comparison is L0_model.",
    "ApxInf values are the recorded three-round reference (not re-run).",
]
print("\n".join(lines9), flush=True)

# ------------------------------------------- final terminal block (section 11)
lines11 = [
    "",
    "======================================================================",
    "PYTORCH / LEROBOT L0-L1-L2 FINAL RESULT",
    "======================================================================",
    "",
    STAT_HDR,
    stat_row("L0_model", S0),
    stat_row("L1_policy", S1),
    stat_row("L2_python_api", S2),
    "",
    delta_line("L1-L0", "L1-L0"),
    delta_line("L2-L1", "L2-L1"),
    delta_line("L2-L0", "L2-L0"),
    "",
    "----------------------------------------------------------------------",
    "ApxInf reference",
    "----------------------------------------------------------------------",
    "",
    f"L0_model:         {APXINF_L012['L0_model']:.2f} ms",
    f"L1_rust:          {APXINF_L012['L1_rust']:.2f} ms",
    f"L2_python_api:    {APXINF_L012['L2_python_api']:.2f} ms",
    "",
    "----------------------------------------------------------------------",
    "PRIMARY FAIR COMPARISON",
    "----------------------------------------------------------------------",
    "",
    "PyTorch L0:",
    f"{py_l0:.2f} ms",
    "",
    "ApxInf L0:",
    f"{APXINF_L012['L0_model']:.2f} ms",
    "",
    "Difference:",
    f"{PRIMARY['difference_ms']:.2f} ms",
    "",
    "ApxInf latency reduction:",
    f"{PRIMARY['apxinf_latency_reduction_pct']:.2f} %",
    "",
    "FINAL STATUS:",
    FINAL_STATUS,
    "======================================================================",
]
print("\n".join(lines11), flush=True)
print("BENCH_OK", flush=True)






