#!/usr/bin/env python3
"""
Stage9 PHASE B (runbook §12) — per-stage error decomposition of the H3-v1
Vision MHA cuBLAS decomposition on the REAL captured tensors.

Inputs : results/corex_stage9_h3v2/02_microprobe/captured/mha_*_{in,out}_*.bin
          (probe-wheel capture, sealed fixed inputs; see capture_real_mha.py)
Outputs: 02_microprobe/H3_V1_ERROR_DECOMPOSITION.json / .md

Emulated pipelines (exact BF16 round-trip placement per the audit
01_evidence/H3_V1_ROOT_CAUSE_AUDIT.md; all intermediates that the GPU keeps
in FP32 are computed in FP64 and treated as exact — cuBLAS/kernel FP32
accumulation order differs at ~1e-6 relative, immaterial vs BF16 2^-8):

  P_v1   : logits->BF16 | softmax FP32 | probs->BF16 | AV FP32acc | out->BF16
           (== old H3-v1 adapter, three round-trips)
  P_v2a  : logits FP32  | softmax FP32 | probs->BF16 | AV FP32acc | out->BF16
           (== V2-A candidate: FP32 logits workspace, removes round-trip #1)
  P_v2b  : logits FP32  | softmax FP32 | probs FP32  | AV FP32acc | out->BF16
           (V2-B upper bound: also removes round-trip #2)
  static : captured real static-kernel output (baseline attention)

Emulation validity is PROVEN by comparing P_v2b (all-FP32 emulation) against
the captured static output: they must agree to ~1 BF16 ulp of the output.
"""
import glob
import json
import os
import re

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAP = os.path.join(WS, "02_microprobe", "captured")
OUT_JSON = os.path.join(WS, "02_microprobe", "H3_V1_ERROR_DECOMPOSITION.json")
OUT_MD = os.path.join(WS, "02_microprobe", "H3_V1_ERROR_DECOMPOSITION.md")

TPB, HEADS, HD, VIEWS = 256, 16, 72, 2
SCALE = 1.0 / np.sqrt(HD)


# ── BF16 (round-to-nearest-even) emulation on numpy ──────────────────────
def f32_to_bf16_bits(x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounding = 0x7FFF + ((u >> 16) & 1)
    return (u + rounding) >> 16


def bf16_bits_to_f32(b):
    return (b.astype(np.uint32) << 16).view(np.float32)


def to_bf16(x):
    return bf16_bits_to_f32(f32_to_bf16_bits(x))


# ── metrics ───────────────────────────────────────────────────────────────
def metrics(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    d = a - b
    dot = float(np.dot(a, b))
    na = float(np.dot(a, a))
    nb = float(np.dot(b, b))
    return {
        "max_abs": float(np.abs(d).max()),
        "mean_abs": float(np.abs(d).mean()),
        "cosine": float(dot / np.sqrt(na * nb)) if na > 0 and nb > 0 else 1.0,
    }


# ── pipeline pieces ───────────────────────────────────────────────────────
def logits_fp64(q, k):
    """scale * Q K^T per (view, head): [V, H, TPB, TPB], FP64 reference."""
    out = np.empty((VIEWS, HEADS, TPB, TPB), dtype=np.float64)
    for v in range(VIEWS):
        qv = q[v * TPB:(v + 1) * TPB]      # [TPB, H, HD]
        kv = k[v * TPB:(v + 1) * TPB]
        for h in range(HEADS):
            out[v, h] = SCALE * (qv[:, h, :].astype(np.float64)
                                 @ kv[:, h, :].astype(np.float64).T)
    return out


def softmax_fp64(x):
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)


def av_fp64(p, v):
    """P @ V per (view, head): back to [total, H, HD] layout."""
    out = np.empty((VIEWS * TPB, HEADS, HD), dtype=np.float64)
    for vw in range(VIEWS):
        pv = p[vw]                          # [H, TPB, TPB]
        vv = v[vw * TPB:(vw + 1) * TPB]     # [TPB, H, HD]
        for h in range(HEADS):
            out[vw * TPB:(vw + 1) * TPB, h, :] = \
                pv[h].astype(np.float64) @ vv[:, h, :].astype(np.float64)
    return out


def load_layer(idx, tag, name):
    path = os.path.join(CAP, f"mha_{idx:03}_{tag}_{name}.bin")
    raw = np.fromfile(path, dtype=np.uint16)
    return bf16_bits_to_f32(raw.reshape(VIEWS * TPB, HEADS, HD))


def main():
    in_files = sorted(glob.glob(os.path.join(CAP, "mha_*_in_q.bin")))
    idxs = sorted(int(re.search(r"mha_(\d+)_in_q", f).group(1)) for f in in_files)
    print(f"captured layer calls: {len(idxs)} (idx {idxs[0]}..{idxs[-1]})")
    # drop possible duplicate pre-runs (tune_sample): keep the LAST full set
    n_layers = 0
    for n in (27, 26, 25, 24):
        if len(idxs) >= n and idxs[-n:] == list(range(idxs[-n], idxs[-n] + n)):
            n_layers = n
            break
    if n_layers == 0:
        n_layers = len(idxs)
    use = idxs[-n_layers:]
    print(f"using last {n_layers} layer calls: {use[0]}..{use[-1]}")

    per_layer = []
    agg = {"v1": [], "v2a": [], "v2b": [],
           "logits_rt": [], "probs_after_bf16_logits": [], "probs_rt": [],
           "logit_stats": []}

    for idx in use:
        q, k, v = load_layer(idx, "in", "q"), load_layer(idx, "in", "k"), \
            load_layer(idx, "in", "v")
        out_static = load_layer(idx, "out", "out")

        # reference chain (FP64)
        logits64 = logits_fp64(q, k)
        probs64 = softmax_fp64(logits64)
        out64 = av_fp64(probs64, v)

        # boundary artifacts
        logits_v1 = to_bf16(logits64)                     # round-trip #1 store
        probs_from_bf16 = softmax_fp64(logits_v1.astype(np.float64))
        probs_v1 = to_bf16(probs_from_bf16)               # round-trip #2 store

        # pipelines
        out_v1 = to_bf16(av_fp64(probs_v1.astype(np.float64), v))
        probs_v2a = to_bf16(probs64)                      # FP32 logits, BF16 probs
        out_v2a = to_bf16(av_fp64(probs_v2a.astype(np.float64), v))
        out_v2b = to_bf16(out64)                          # all-FP32 chain

        m_v1 = metrics(out_v1, out_static)
        m_v2a = metrics(out_v2a, out_static)
        m_v2b = metrics(out_v2b, out_static)

        agg["v1"].append(m_v1); agg["v2a"].append(m_v2a); agg["v2b"].append(m_v2b)
        agg["logits_rt"].append(metrics(logits_v1, logits64))
        agg["probs_after_bf16_logits"].append(metrics(probs_from_bf16, probs64))
        agg["probs_rt"].append(metrics(probs_v1, probs_from_bf16))
        abslog = np.abs(logits64)
        agg["logit_stats"].append({
            "max_abs_logit": float(abslog.max()),
            "p99_abs_logit": float(np.percentile(abslog, 99)),
        })

        per_layer.append({
            "layer_idx": idx,
            "v1_vs_static": m_v1,
            "v2a_vs_static": m_v2a,
            "v2b_vs_static": m_v2b,
            "logit_stats": agg["logit_stats"][-1],
        })
        print(f"layer {idx:03d}: |logit|max={abslog.max():7.2f}  "
              f"v1 max_abs={m_v1['max_abs']:.3e}  "
              f"v2a={m_v2a['max_abs']:.3e}  v2b={m_v2b['max_abs']:.3e}  "
              f"cos(v1)={m_v1['cosine']:.7f}")

    def worst(key, field="max_abs"):
        return max(x[field] for x in agg[key])

    result = {
        "purpose": "Stage9 §12 H3-v1 error decomposition on REAL vision tensors",
        "capture": "02_microprobe/captured (probe wheel, sealed fixed inputs)",
        "layers_analyzed": n_layers,
        "layer_idx_range": [use[0], use[-1]],
        "pipelines": {
            "v1 (old H3, 3 round-trips)": {
                "worst_layer_max_abs": worst("v1"),
                "worst_layer_cosine": min(x["cosine"] for x in agg["v1"]),
            },
            "v2a (FP32 logits, BF16 probs)": {
                "worst_layer_max_abs": worst("v2a"),
                "worst_layer_cosine": min(x["cosine"] for x in agg["v2a"]),
            },
            "v2b (FP32 logits+probs, upper bound)": {
                "worst_layer_max_abs": worst("v2b"),
                "worst_layer_cosine": min(x["cosine"] for x in agg["v2b"]),
            },
        },
        "boundaries": {
            "logits_bf16_roundtrip (vs FP64 logits)": {
                "worst_max_abs": worst("logits_rt")},
            "probs_error_caused_by_bf16_logits (softmax sensitivity)": {
                "worst_max_abs": worst("probs_after_bf16_logits")},
            "probs_bf16_roundtrip (vs FP32-internal probs)": {
                "worst_max_abs": worst("probs_rt")},
        },
        "real_logit_magnitude": {
            "max_abs_logit_over_layers": max(s["max_abs_logit"]
                                             for s in agg["logit_stats"]),
            "p99_abs_logit_worst": max(s["p99_abs_logit"]
                                       for s in agg["logit_stats"]),
        },
        "emulation_validity": {
            "v2b_emul_vs_real_static_worst_max_abs": worst("v2b"),
            "note": "all-FP32 emulation vs the real static kernel output; "
                    "agreement to ~1 BF16 output ulp proves the emulation",
        },
        "per_layer": per_layer,
    }

    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    p = result["pipelines"]
    v1 = p["v1 (old H3, 3 round-trips)"]
    v2a = p["v2a (FP32 logits, BF16 probs)"]
    v2b = p["v2b (FP32 logits+probs, upper bound)"]
    lines = [
        "# H3-v1 误差分解（runbook §12，真实捕获数据）", "",
        f"- 分析层数：{n_layers}（vision tower 全部 MHA 调用，真实 fixed inputs）",
        f"- 真实 logits 幅度：max |logit| = "
        f"{result['real_logit_magnitude']['max_abs_logit_over_layers']:.2f}",
        "", "## 各流水线 vs 真实 static 输出（逐层最差值）", "",
        "| Pipeline | worst max_abs | worst cosine |",
        "|---|---:|---:|",
        f"| v1（旧 H3：logits+probs 均 BF16） | {v1['worst_layer_max_abs']:.3e} | {v1['worst_layer_cosine']:.7f} |",
        f"| v2a（FP32 logits，BF16 probs） | {v2a['worst_layer_max_abs']:.3e} | {v2a['worst_layer_cosine']:.7f} |",
        f"| v2b（FP32 logits+probs 上界） | {v2b['worst_layer_max_abs']:.3e} | {v2b['worst_layer_cosine']:.7f} |",
        "", "## 边界误差", "",
        f"- logits BF16 round-trip 绝对量化（worst max_abs）："
        f"{result['boundaries']['logits_bf16_roundtrip (vs FP64 logits)']['worst_max_abs']:.3e}",
        f"- 由 BF16 logits 引起的 probs 误差："
        f"{result['boundaries']['probs_error_caused_by_bf16_logits (softmax sensitivity)']['worst_max_abs']:.3e}",
        f"- probs 自身 BF16 round-trip："
        f"{result['boundaries']['probs_bf16_roundtrip (vs FP32-internal probs)']['worst_max_abs']:.3e}",
        "", "## 判定", "",
    ]
    with open(OUT_MD, "w") as f:
        f.write("\n".join(lines))
    print(f"\nSaved -> {OUT_JSON}\nSaved -> {OUT_MD}")


if __name__ == "__main__":
    main()
