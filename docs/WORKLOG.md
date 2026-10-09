# WORKLOG — 实验时间线（Stage 1–10）

> 简式时间线。每阶段只记 Goal / Result / Key output。
> 详细依据见 `docs/PI05_MRCV100_CoreX_Technical_Report.md` 与 `results/README.md`。

## Stage 0 — LeRobot/PyTorch 基线（前置）

- **Goal**：在 CoreX PyTorch 容器内跑通 LeRobot `PI05Policy` 端到端推理。
- **Result**：PASS（fp32，B=1 稳态 mean 1.189 s；逐层剖析：denoise 占 L0
  63.3%、prefix 35.3%；离线 tokenizer 方案落地——fast tokenizer 在 batch+pad
  场景静默输出全零 ids，必须 `use_fast=False`）。
- **Key output**：`scripts/pi05_infer.py`、`pi05_bench.py`、`pi05_layers.py`
  等历史脚本与 results（保留在开发目录，未纳入本发布仓库）。

## Stage 1 — CoreX feasibility（可行性验证）

- **Goal**：确认 CoreX runtime / GEMM / BF16 / 自定义 kernel / Graph / cuBLAS
  可用性与编译模型。
- **Result**：全部 PASS。编译目标为 `clang++ -x ivcore`（无 `-arch` 标志）；
  nvcc 仅为 stub；`cublasGemmEx` computeType 需 `cudaDataType_t` 取值。
- **Key output**：`corex_smoke/`（宿主开发目录）、审计报告
  `docs/corex_port_audit.md`（开发目录）。

## Stage 2 — ApxInf backend（后端 bring-up）

- **Goal**：ApxInf Rust workspace 在 CoreX 上编译、链接并跑通 GPU 集成测试。
- **Result**：`cargo build --features corex` PASS；6/6 CUDA 适配器（含新增
  `corex_stubs.cu` 42 个安全 stub）；13/13 Rust 集成测试 PASS（含 BF16 GEMM
  max_err 1.4e-1，符合 BF16 容差）。
- **Key output**：`patches/corex_adaptation_notes.md`（本仓库）。

## Stage 3 — PI0.5 operator closure（算子闭环）

- **Goal**：核对 PI0.5 BF16 eager 路径全部必需算子在 CoreX 上的实现。
- **Result**：42/42 PASS（26 编译符号 + 16 cuBLAS），runtime 测试 14/14，
  required-path stub hits = 0，CPU fallback = NO。GELU 经
  `bias_gelu_bf16` 路径 PASS（vision 塔专用）。
- **Key output**：`docs/pi05_corex_operator_matrix.md`（开发目录）。

## Stage 4 — full model（完整模型运行）

- **Goal**：真实 checkpoint 完整 PI0.5 前向。
- **Result**：合成权重 PASS → 真实 checkpoint（14.5 GB）加载 PASS → 全前向
  PASS（[50,32]，finite，vision 27 / language 18 / expert 18 全深度，denoise×10）。
- **Key output**：`results/corex_stage4/`（开发目录）。

## Stage 5 — numerical validation（数值验证）

- **Goal**：LeRobot vs ApxInf/CoreX 数值对齐审计。
- **Result**：定位全部差异来源（图像预处理管线、norm_stats、动作维选择、
  噪声 batch 维）；full-stack parity **NEEDS FURTHER WORK**——ApxInf 完整执行
  已验证，但不能声称完全数值一致。
- **Key output**：`docs/corex_stage5_numerical_validation.md`（开发目录）。

## Stage 6 — PyO3 integration（Python API）

- **Goal**：`apxinf_py.ModelRunner` Python 扩展可用。
- **Result**：`maturin develop --release --features extension-module,cuda,corex`
  构建成功；`infer_rgb` / `_infer_patches` 调用链打通（Python→PyO3→Rust→
  ApxInf→CoreX→MRC-V100）。
- **Key output**：Python 调用与 L2 计时边界。

## Stage 7 — native benchmark（原生正式基准）

- **Goal**：native/unoptimized ApxInf 的正式延迟基准（BF16、2-view、
  warmup 10、samples 30、固定输入/噪声）。
- **Result**：L0 955.00 / L1 954.23 / L2 954.41 ms（graph replay，PreferGraph
  原生行为）；固定参考值轮 L0 955.26 / L1 954.24 / L2 954.78。
- **Key output**：`results/native_apxinf/`（本仓库）。

## Stage 8 — profiling / experimental optimization（实验性优化）

- **Goal**：定位瓶颈并做受控优化实验（keep/revert 留痕）。
- **Result**：瓶颈 = 串行静态 attention（graph 时间 75–80%）。H2（MQA→cuBLAS
  分解）955.26→342.18 ms；H3（vision MHA→batched cuBLAS）→147.42 ms；H1
  （GEMM algo sweep）仅 ≈1.2% → REVERT。最终 tuned 147.12 ms（6.49×），
  正确性 cosine 0.9999965 / max_abs 0.0039（1 BF16 ulp）。**EXPERIMENT ONLY。**
- **Key output**：`results/stage8_experimental/`（本仓库）、
  `docs/corex_stage8_overnight_optimization_report.md`。

## Stage 9 — native recovery（恢复未调优正式态）

- **Goal**：回退全部 Stage 8 运行时调优，恢复 Pre-Stage8 正式代码态并重建。
- **Result**：H2/H3 从 3 个文件字节级回退（与 pre-优化 tar 及 `.stage8.bak`
  双源一致）；H1 此前已回退；release wheel 以 CoreX 工具链重建；输出 vs
  Pre-Stage8 golden **bitwise identical**（max_abs 0.0）。正式复测两轮：
  L0 955.36 / 955.16 ms（与 Stage 7 一致）。
- **Key output**：`results/native_apxinf/native_benchmark*.json`、
  `native_correctness.json`（本仓库）。

## Stage 10 — PyTorch fair comparison（公平对比）

- **Goal**：修正 PyTorch 侧 3-view 条件不匹配，完成严格 2-view 与 L0/L1/L2
  分层对比。
- **Result**：3-view（L0 1368.60）→ 2-view（1207.60，-11.76%）；独立 L0/L1/L2
  正式轮 1224.52 / 1199.26 / 1253.34 ms。主对照 L0：1224.52 vs 955.26 →
  ApxInf 低 21.99%（runtime-level）。
- **Key output**：`results/pytorch_2view/`、`scripts/pi05_pytorch_2view_bench.py`、
  `scripts/pi05_pytorch_l012_bench.py`、
  `patches/pytorch_3view_to_2view.patch`（本仓库）。

## Stage 11 — H2 优化转正（公平对比 + 任务级验证）

- **Goal**：将 Stage 8 的 H2（MQA→cuBLAS 分解）从实验值转为正式最优配置。
- **Result**：
  - Stage8 重建轮（H10/T10 公平对比）：Baseline 626.68 → H2 329.37 ms
    （1.90×，−47.44%），correctness PASS（max_abs 0.0039 / cos 0.9999974）；
    vs Orin official ≈1.99× 推理延迟比（matched shape）。
  - Stage9（H3-v2）试图修复 vision MHA 加速的 correctness FAIL：消除全部
    BF16 往返后模型级仍 0.0186 > 0.01，证明为该输入下 vision 通路对非位级
    算术的本征放大（~200× 单层增益 + ~6e-2 平台）→ H3-v2 INVALID，停止。
  - LIBERO-10 H2 正式 500 episodes（2026-09-30 ～ 2026-10-09）：
    **456/500 = 91.20%**（baseline 90.20%，+1.0 pp），0 基础设施错误，
    完整性审计全 PASS，baseline 封存产物全程未触碰（sha256 验证）。
- **Key output**：`docs/pi05_orin_mrcv100_fair_performance_comparison.md`、
  `docs/pi05_stage9_h3v2_optimization.md`、
  `docs/pi05_h2_libero10_formal500_evaluation.md`（本仓库）。
