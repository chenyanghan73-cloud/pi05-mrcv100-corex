# PI0.5 PyTorch/LeRobot 2-View (Dummy View Removed) vs ApxInf Native — MRC-V100 / CoreX 4.4.0

Follow-up to `pi05_pytorch_vs_apxinf_native.md`: the previous PyTorch benchmark
unwittingly embedded **3 views** (2 real cameras + 1 dummy) through the SigLIP vision
tower while the fixed ApxInf native baseline (L0 p50 = 955.26 ms, BF16, views = 2)
used 2. This round removes that condition mismatch and re-runs the BF16 benchmark as
a strict 2-view comparison. The ApxInf baseline was **not** re-run and **not**
modified (fixed recorded value).

## 1. Environment & Path Check

| Item | Value |
|---|---|
| Container | Docker `pi05-runner` |
| Framework | Python -> PyTorch 2.7.1 (torch.version.cuda=10.2), LeRobot 0.4.4, transformers 4.53.3, numpy 1.26.2 |
| Runtime | CoreX 4.4.0 (cuda 10.2) |
| GPU | MRC-V100-0x19 (capability 7.1) |
| Checkpoint | `/model` (real PI0.5 checkpoint, dtype field=float32, weights loaded fp32) |
| Precision | BF16 via `torch.autocast("cuda", bfloat16)` on fp32 weights (fp32 / native-bf16 NOT run this round) |
| Devices | params cuda:0, inputs cuda:0, output cuda:0, CPU fallback: NO |
| Attention | eager (forced by `sample_actions`), torch.compile: NO |
| Model load | single load, 259.3 s, EXCLUDED from all timed regions |

## 2. Methodology

Everything is held identical to the previous 3-view run except the view construction:

- batch 1, horizon H=50, action_dim internal 32 -> out 7, 10 flow-matching denoise steps
- warmup 10, samples 30, `time.perf_counter()` + `torch.cuda.synchronize()` around each call
- seed 42; fixed inputs from a pinned `numpy.default_rng(42)` with the SAME rng
  consumption order as the 3-view run (image, image2, noise) -> the two real camera
  images are bit-identical to the previous run
- fixed flow-matching initial noise `(1,50,32)` fp32 passed through the native
  `predict_action_chunk(noise=...)` kwarg path (verified; no monkeypatch needed)
- identical mode execution order (full_chunk first, then L0)

**The only functional change** (camera/view construction, no model code touched):

```python
config = PreTrainedConfig.from_pretrained("/model")
config.empty_cameras = 0                       # checkpoint ships 1
policy = PI05Policy.from_pretrained("/model", config=config)
```

Root cause chain (verified in container sources earlier): checkpoint
`config.json` ships `empty_cameras=1`; `PI05Config.validate_features()` (called from
`PI05Policy.__init__`) dynamically appends `observation.images.empty_camera_0`;
`PI05Policy._preprocess_images` then finds that key missing in the batch and appends a
-1-padded dummy image with an all-zero mask **that still runs through the SigLIP
vision tower** (only its attention is masked). With `empty_cameras=0` no empty-camera
feature is added, so no dummy view is created.

## 3. Runtime 2-View Validation (measured, not inferred)

Forward-pre-hook on the SigLIP vision tower during a full `predict_action_chunk` call:

| Check | Value |
|---|---|
| Real camera views | 2 |
| Dummy views created | 0 |
| Views entering SigLIP (tower calls) | **2** — shapes `[[1,3,224,224],[1,3,224,224]]` (previous run: 3) |
| Vision masks | all True (no masked-out dummy) |
| `config.image_features` | exactly `observation.images.image`, `observation.images.image2` |
| `empty_cameras` | 0 (set before `from_pretrained`) |
| Output of validation call | `(1, 50, 7)`, finite |

Hard asserts on all of the above run **before** any timing; the script fails fast if
the view count is not exactly 2. `2-VIEW VALIDATION: PASS` printed at runtime.

## 4. Results (n=30, ms)

| Mode | p50 | p95 | mean | std | min | max | peak mem |
|---|---|---|---|---|---|---|---|
| `bf16_autocast_l0_sample_actions` (**PRIMARY**) | **1207.60** | 1391.70 | 1231.07 | 78.54 | 1140.98 | 1459.74 | 20.19 GB |
| `bf16_autocast_full_chunk` (additional) | 1244.46 | 1384.21 | 1270.14 | 77.21 | 1142.62 | 1445.26 | 20.19 GB |

Boundaries: PRIMARY = image views pre-resized/precomputed on GPU outside the timed
region -> `sample_actions` -> `(1,50,32)` (ApxInf-L0-aligned). ADDITIONAL =
preprocessor output -> `predict_action_chunk` -> `(1,50,7)`.

Correctness: both outputs finite (L0 min -1.00757 / max 0.27038); determinism exact
(`torch.equal`, max_abs_diff 0.0, both modes); L0 vs full_chunk identical after
slicing to the checkpoint action dim.

## 5. 3-View -> 2-View Progression (same stack, only the dummy view removed)

| Metric | 3-view (prev) | 2-view (this) | Reduction |
|---|---|---|---|
| BF16 L0 p50 | 1368.60 ms | 1207.60 ms | **-161.00 ms / -11.76 %** |
| BF16 full_chunk p50 | 1274.32 ms | 1244.46 ms | -29.86 ms / -2.34 % |

One extra 224x224 SigLIP forward per chunk cost ~161 ms p50 on this stack. The L0
delta is ~2x the per-mode std (78-84 ms) — beyond noise; the full_chunk delta is
within noise. Note: in this run L0 (1207.60) is faster than full_chunk (1244.46),
matching the expectation that L0 excludes the in-call resize; the 3-view run's
reversed ordering was run variance (identical mode order in both runs).

## 6. Comparison vs ApxInf Native Baseline (L0 p50 = 955.26 ms, BF16, views=2, fixed)

Same conditions: GPU MRC-V100-0x19, CoreX 4.4.0, BF16, batch 1, **views 2**,
image 224x224, H 50, denoise 10, real checkpoint.

| Runtime | L0 p50 |
|---|---|
| PyTorch / LeRobot (2-view) | 1207.60 ms |
| ApxInf / Rust native (2-view) | 955.26 ms |

- Absolute difference: **252.34 ms**
- PyTorch / ApxInf latency ratio: **1.264x**
- ApxInf latency reduction vs PyTorch: **20.90 %** (formula `(1207.60 - 955.26) / 1207.60 * 100`)

Progression of the gap as conditions were aligned: 3-view PyTorch vs ApxInf was
30.20 % (L0) — after removing the dummy view it is **20.90 %**. ApxInf remains
faster under matched view conditions.

## 7. Caveats

1. This is a **runtime latency comparison under matched conditions**; it makes no
   claims about the algorithmic quality of either implementation.
2. The 2-view change is a camera/view-construction fix only (`empty_cameras` 1 -> 0
   before `from_pretrained`). No model code, kernels, attention implementation, or
   precision settings were altered on the PyTorch side; no perf optimizations added.
3. The ApxInf baseline (955.26 ms) is the fixed recorded value from the earlier
   round; no ApxInf code was run or modified in this round.
4. fp32 and native-bf16 modes were intentionally not re-run (protocol: one fair BF16
   comparison per round).
5. Run-to-run noise: std ~78 ms (n=30). The 252.34 ms ApxInf gap is ~3.2x std.
   Do not overstate small differences; nothing sub-1% is claimed here.
6. Pre-existing load warning (`Could not remap state dict keys ... embed_tokens.weight`)
   appears identically in all earlier runs — not introduced by this round.

## 8. Artifacts

- `scripts/pi05_pytorch_2view_bench.py` — 2-view benchmark script (this round)
- `scripts/pi05_pytorch_native_bench_3view_backup.py` — byte-identical backup of the
  previous 3-view script (md5-verified)
- `results/pytorch_pi05_native_2view/pytorch_2view_benchmark.json` — full machine-readable results
- `results/pytorch_pi05_native_2view/pytorch_2view_benchmark.log` — complete run log (BENCH_OK)
- `results/pytorch_pi05_native_2view/comparison_3view_vs_2view.txt` — 3-view vs 2-view table
- `results/pytorch_pi05_native_2view/comparison_2view_vs_apxinf.txt` — fair comparison vs ApxInf
- `results/pytorch_pi05_native_2view/script_diff_3view_to_2view.patch` — full diff
  backup-script -> 2-view-script (documents the exact change scope)
- Previous round: `results/pytorch_pi05_native/`, `docs/pi05_pytorch_vs_apxinf_native.md`

## 9. PyTorch L0/L1/L2 Layer Boundaries (follow-up round, same 2-view workload)

Follow-up round adds the three timing boundaries to the verified 2-view path.
No model code changed, no perf optimizations, no ApxInf runs (its three layer
values stay the fixed recorded reference). Script: `scripts/pi05_pytorch_l012_bench.py`
(md5 `0c8a6b0fc11a12d56d9c85c765851023` host==container; run log
`/tmp/pi05_l012_run_1790161578.log`, BENCH_OK).

### Layer definitions (verified against container sources, not guessed)

- **L0_model** — `PI05Pytorch.sample_actions(images, img_masks, tokens, masks, noise=fixed_noise)`
  on fully prepared tensors -> `[1,50,32]` internal action representation. Same
  boundary as the previous round's `bf16_autocast_l0_sample_actions`.
- **L1_policy** — `PI05Policy.predict_action_chunk(processed, noise=fixed_noise)` ->
  `[1,50,7]`. Contains `policy.eval()`, `_preprocess_images` resize, `sample_actions`,
  unpad to physical action dim 7 (modeling_pi05.py line 1220). Same boundary as the
  previous round's `bf16_autocast_full_chunk`.
- **L2 exact function** — the official LeRobot inference chain, exactly as
  `lerobot.async_inference.policy_server._predict_action_chunk` calls it:
  `make_pi05_pre_post_processors` **preprocessor**(raw observation: normalize,
  state tokenizer, PaliGemma tokenize, device placement) -> `PI05Policy.predict_action_chunk`
  -> **postprocessor** per timestep (`UnnormalizerProcessorStep` + `DeviceProcessorStep` cpu,
  verified: `post(Tensor[1,7]) -> Tensor[1,7]`) -> `torch.stack` -> `[1,50,7]` final
  action on CPU.
- `PI05Policy.select_action` is **not** used as L2: its action-queue cache returns
  ~0 ms for 29/30 calls, which would corrupt per-call statistics (and it performs no
  postprocessing).

All three layers share the identical workload (same checkpoint, same 2 real views
with `empty_cameras=0`, same images/state/tokens, same pinned `fixed_noise` tensor,
H=50, denoise=10, BF16 autocast, batch 1, single model load, warmup 10, samples 30).
Every timed call is wrapped in `torch.cuda.synchronize()` before/after
`time.perf_counter()`.

### Results (n=30, ms)

```text
layer                p50       p95      mean      std       min       max
L0_model         1224.52   1442.34   1284.66    97.71   1155.81   1492.44
L1_policy        1199.26   1348.16   1227.70    60.32   1165.63   1374.44
L2_python_api    1253.34   1373.81   1275.19    60.39   1207.54   1374.92

L1-L0: -25.26 ms   [measurement noise / statistically indistinguishable]
L2-L1: +54.08 ms   [within run-to-run noise band]
L2-L0: +28.82 ms   [within run-to-run noise band]
```

Interpretation: the negative L1-L0 p50 delta is **not** a negative overhead —
|−25.26| < std 97.71, so the policy wrapper cost is indistinguishable from zero at
this noise level (the wrapper adds only image resize + unpad, both sub-ms GPU work).
L2-L1 (+54.08 ms) covers CPU-side PaliGemma tokenization, normalization, device
transfer, 50x unnormalize + CPU transfer; it is positive but still within the noise
band at n=30.

### Correctness

```text
L0 output shape: [1, 50, 32]  internal action representation (padded to max_action_dim)
L1 output shape: [1, 50, 7]   physical action slice (output action_dim)
L2 output shape: [1, 50, 7]   postprocessed/unnormalized physical action on CPU
output finite = YES at every layer
determinism: exact at every layer (max_abs_diff 0.0 across all 30 samples)
cross-layer workload proof: L0[..., :7] vs L1 max_abs_diff = 0.0 (bit-identical
  => the model performs the identical computation at L0 and L1)
L2 = unnormalize(L1) per timestep; |L2| range 0.00017 .. 1.0076 (physical scale)
2-view validation: PASS (2 SigLIP tower calls of [1,3,224,224], 0 dummy views)
```

### PyTorch vs ApxInf (three layers)

```text
layer             PyTorch/LeRobot      ApxInf/Rust       difference
L0_model             1224.52 ms         955.26 ms         +269.26 ms
L1 wrapper           1199.26 ms         954.24 ms         +245.02 ms
L2_python_api        1253.34 ms         954.78 ms         +298.56 ms
```

PyTorch `L1_policy` != ApxInf `L1_rust`: both are wrapper-level boundaries of their
own runtime with different internals, so the L1 row is a wrapper-level reference
only. **The primary fair comparison remains L0_model: 1224.52 vs 955.26 ms,
ApxInf faster by 269.26 ms (21.99 %).** All three ApxInf layers sit within a
0.5 ms band, while the PyTorch wrapper/preprocessing costs are inside the noise
band — i.e. essentially all of the gap is the model-core (L0) itself.

### Relation to the previous 2-view run

Same boundaries, independent runs: previous L0 1207.60 ms vs this round 1224.52 ms
(+16.92, ~0.2x std); previous full_chunk (= L1 boundary) 1244.46 ms vs this round
1199.26 ms (−45.20, ~0.7x std). Both differences are inside the run-to-run noise
band, as expected for the unchanged workload.

### Round artifacts

- `scripts/pi05_pytorch_l012_bench.py` — L0/L1/L2 benchmark script (582 lines)
- `results/pytorch_pi05_native_2view/pytorch_l012_benchmark.json` — machine-readable
  results (18 top-level keys; md5 `a2022acb4fe1450e9535eadc124467c4` host==container)
- `results/pytorch_pi05_native_2view/pytorch_l012_benchmark.log` — complete run log
  (BENCH_OK; md5 `b65aab342cc438429acf0d345167d9dd` host==container)
- `results/pytorch_pi05_native_2view/pytorch_vs_apxinf_l012.txt` — three-layer
  comparison table in the ApxInf benchmark format



