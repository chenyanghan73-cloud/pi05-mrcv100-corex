# PI0.5 VLA 在 MRC-V100 / CoreX 上的部署与推理性能验证

- 技术报告版本：1.1（2026-09-29；新增 §16 LIBERO-10 正式评测）
- 硬件：Iluvatar MRC-V100-0x19（32 GB）
- 软件栈：CoreX SDK 4.4.0 / ApxInf(Rust) / PyTorch 2.7.1+corex.4.4.0 / LeRobot 0.4.4
- 模型：PI0.5（pi05_libero_base，flow-matching VLA，约 3.62 B 参数）
- 实机任务评测：LIBERO-10 正式 500 episodes（2026-09-24 ～ 2026-09-29，见 §16）

---

## 1. 项目背景与目标

PI0.5 是基于 PaliGemma 视觉-语言骨干 + 动作专家（Action Expert）的 flow-matching
VLA（Vision-Language-Action）模型：双相机图像 + 8 维状态 + 文本任务描述 →
50 步 × 32 维（物理 7 维）动作块。本项目目标是在国产 Iluvatar MRC-V100 GPU
（CoreX CUDA 兼容运行时）上：

1. 验证 CoreX runtime / cuBLAS / BF16 / 自定义 kernel / CUDA Graph 的可用性；
2. 将 ApxInf（Rust 推理框架）适配到 CoreX，打通 PI0.5 全部 42 个必需算子；
3. 用真实 checkpoint 完整运行 PI0.5 推理并验证正确性；
4. 暴露 PyO3 / Python API，形成 `Python → PyO3 → Rust → ApxInf → CoreX → MRC-V100` 调用链；
5. 在统一条件（BF16、batch=1、2 视图、224×224、H=50、denoise=10、warmup=10、
   samples=30、固定输入与固定噪声）下，对 ApxInf/Rust 与 PyTorch/LeRobot 两条
   runtime 路径做 L0/L1/L2 分层延迟对比。

**对比性质声明**：本报告的全部延迟对比均为 runtime-level latency comparison，
即同一 checkpoint 在两条不同推理实现（ApxInf/Rust 与 PyTorch/LeRobot）下的
端到端延迟对比，不是算法优劣比较。

---

## 2. 硬件与软件环境

### 2.1 主机与 GPU

| 项 | 值 |
|---|---|
| GPU | MRC-V100-0x19（Iluvatar） |
| 显存 | 32 GB（32768 MiB） |
| SM 数 / Warp 大小 | 16 SMs / 64 |
| Compute Capability | 7.1（CUDA API 10.2 兼容性报告值，非 NVIDIA sm_71 架构宣称） |
| CoreX SDK | Iluvatar CoreX 4.4.0（CUDA API 10.2，driver 10.2） |
| GPU 编译器 | `/usr/local/corex/bin/clang++`（clang 18.1.8），`-x ivcore` 目标 |
| 主机架构 | aarch64-unknown-linux-gnu |

CoreX 运行库（`/usr/local/corex-4.4.0/lib64/`）：`libcudart.so.10.2.89`、
`libcuda.so.1`、`libcublas.so.10.2.3.254`、`libcublasLt.so.10.2.3.254`、
`libixthunk.so`、`libixml.so`。CUTLASS 头文件不存在（相关路径全部排除）。

### 2.2 软件栈（两条路径共用同一 GPU 与 CoreX）

| 组件 | ApxInf/Rust 路径 | PyTorch/LeRobot 路径 |
|---|---|---|
| 运行环境 | 宿主机 Rust + CoreX | Docker 容器 `pi05-runner` |
| 语言/框架 | Rust（workspace crate：apxinf-core / apxinf-cuda / apxinf-model / apxinf-py） | Python 3.12.3 |
| 推理引擎 | ApxInf（release 构建，`maturin develop --release`） | PyTorch 2.7.1+corex.4.4.0、LeRobot 0.4.4、transformers 4.53.3、numpy 1.26.2 |
| 精度 | BF16（模型原生 bf16 变体） | BF16（fp32 权重 + `torch.autocast("cuda", bfloat16)`） |
| Python 绑定 | PyO3（`apxinf_py.ModelRunner`，`infer_rgb` / `_infer_patches`） | 原生 Python |

### 2.3 模型

- checkpoint：PI0.5 `pi05_libero_base`，fp32 权重约 14.4 GB（safetensors），
  加载时间 255–295 s（不计入任何计时区域）。
- 结构：SigLIP 视觉塔 27 层 / Gemma2 语言模型 18 层 / Gemma2 动作专家 18 层，
  动作 horizon H=50，内部动作维 32（LIBERO 物理输出 7 维），flow-matching
  去噪 10 步。
- 权重与 tokenizer 由使用者自行准备（本仓库不含任何权重，见 README）。

---

## 3. 初始技术路线

### 3.1 PyTorch / LeRobot

以 LeRobot 0.4.4 的 `PI05Policy` 为 reference 路径：
`PI05Policy.predict_action_chunk`（内部 `PI05Pytorch.sample_actions`）→
CoreX PyTorch → MRC-V100。早期即完成端到端推理验证（B=1 稳态 mean 1.189 s，
fp32）与逐层剖析（denoise 占 L0 约 63.3%，prefix 约 35.3%），作为后续 ApxInf
路径的结构与数值参照。

### 3.2 ApxInf / Rust

以 ApxInf Rust workspace 为目标推理引擎：`apxinf-cuda`（CUDA 算子层）、
`apxinf-model`（模型层，含 PI0.5 实现）、`apxinf-py`（PyO3 绑定）。移植前
该框架只支持 NVIDIA CUDA（`Device::Cpu/Cuda`，build.rs 硬依赖 nvcc，无任何
CoreX 引用），需要新增 CoreX 后端支持。

### 3.3 CoreX / MRC-V100

CoreX 是 Iluvatar 的 CUDA 兼容运行时（CUDA API 10.2）。关键差异：
nvcc 仅为兼容性 stub（不实际编译）；真实编译器为 `clang++ -x ivcore`
（不支持 NVIDIA `-arch=sm_xx`）；`cublasGemmEx` 的 computeType 参数使用
`cudaDataType_t` 取值而非 `cublasComputeType_t`。适配必须绕开 nvcc、以
clang++ 编译全部 `.cu` 源，并修正 FFI 层的枚举差异。

---

## 4. CoreX 可行性验证

以独立冒烟程序（`corex_smoke/*.cu`，clang++ -x ivcore 编译）逐项验证：

| 验证项 | 结果 | 要点 |
|---|---|---|
| CUDA runtime（device query / alloc / H2D-D2H / stream sync） | PASS | 设备识别 MRC-V100-0x19，`Device::Cuda(0)` 全程保持 |
| 自定义 kernel（`__global__` vec_add） | PASS | `<<<blocks,threads>>>` 启动模型可用，产出 ARM aarch64 ELF + `.nv_fatbin` |
| cudaEvent 计时 | PASS | create/record/synchronize/elapsed/destroy 全链路可用 |
| GEMM（cuBLAS `cublasGemmEx`） | PASS | FP32 max_err 7.6e-6；BF16（CUDA_R_16BF 输入、FP32 compute）max_err 1.4e-1，在 BF16 ~7 bit 尾数容差内 |
| cuBLASLt | 头文件与库存在 | PI0.5 BF16 路径不使用（走 Vendor `cublasGemmEx`），相关符号以 stub 排除 |
| CUDA Graph | PASS | capture + replay 可用（ApxInf `PreferGraph` 实际以 graph replay 执行） |
| batched GEMM | 编译验证 | `StridedBatchedEx` FFI 编译通过 |

编译模型结论：CoreX 目标为 `ivcore`（clang++ `-x ivcore`，无 `-arch` 标志）；
`cudaGetDeviceProperties` 报告的 CC 7.1 是 CUDA 10.2 API 兼容性数值，不应将
MRC-V100 称作 "sm_71 NVIDIA GPU"。CUTLASS / FlashAttention-2 源在本机不存在，
全部走自定义 kernel + cuBLAS 路线。


---

## 5. ApxInf 后端适配（build system / CoreX clang++ / CUDA adapters / stub 策略）

在 ApxInf workspace 新增 `corex` feature（workspace 级 + apxinf-cuda +
apxinf-model），`crates/apxinf-cuda/build.rs` 新增 `build_corex()` 构建路径：
绕开 nvcc，直接以 `/usr/local/corex/bin/clang++ -x ivcore --cuda-path=/usr/local/corex`
编译全部 `.cu` 适配器并链接 CoreX 库。

**编译产物（6/6 通过）**：

| 适配器 | 符号数 |
|---|---|
| `core_kernels_adapter.cu` | 188 |
| `static_bf16_adapter.cu` | 37 |
| `custom_kernels.cu` | 35 |
| `sampling_adapter.cu` | 7 |
| `cublas_adapter.cu` | 2 |
| `corex_stubs.cu`（新增） | 42 |

**stub / fallback 策略**：本机不存在的 CUTLASS、FlashAttention-2、cuBLASLt、
FP8、INT8、sm_80+ kernel 源全部排除，42 个对应符号以"错误返回"语义 stub
（`CUBLAS_STATUS_NOT_SUPPORTED` / `cudaErrorNotSupported`），且全部归类为
SAFE_OPTIONAL_STUB——PI0.5 BF16 eager 路径不调用其中任何一个。运行期统计
required-path stub hits = 0、CPU fallback = NO（设备不变量测试确认所有算子
保持 `Device::Cuda(0)`）。

**关键 FFI 修正**：CoreX CUDA 10.2 的 `cublasGemmEx` computeType 参数期望
`cudaDataType_t` 取值（0 = CUDA_R_32F），而非 `cublasComputeType_t`（68 =
CUBLAS_COMPUTE_32F）。通过 `#[cfg(feature = "corex")]` 在 `cublas.rs` 中修正，
并新增 `gemm_compute_type_32f()` 辅助函数。NVIDIA 原路径
（`cargo build --features cuda`）保持不变。

**后端集成测试**：13/13 PASS（device_query / alloc_copy / fp32_gemm /
bf16_gemm / stream_sync / rmsnorm / silu / elementwise / rope / softmax_scale /
embedding / device_invariant；gelu_tanh 为预期不支持项——PI0.5 语言侧使用
GeGLU 而非 plain GELU）。

---

## 6. PI0.5 算子闭环

对 PI0.5 BF16 eager 路径逐算子核对（来源：`bf16.rs` 逐行标注 + Rust 集成测试
+ 链接产物符号核对）：

```
PI0.5 required operators total:       42
PASS:                                 42（26 自定义 kernel 编译验证 + 16 cuBLAS）
FAIL / MISSING:                        0
required-path stub hits:               0
CPU fallback detected:                 NO
Runtime integration tests:            14/14 PASS
```

覆盖范围（全部 YES）：

- **Vision Tower（SigLIP，27 层）**：patch embed GEMM、LayerNorm、QKV GEMM +
  split/bias、MHA attention、输出 GEMM、bias+residual+LN、GELU
  （`bias_gelu_bf16` → `apxinf_static_bias_activation_bf16`，test_N
  max_err 4.97e-3）、fc2 GEMM、bias+residual；
- **Language Model（Gemma2，18 层）**：RMSNorm、QKV/输出/Down GEMM、RoPE、
  MQA attention、GeGLU（gate+up GEMM + `silu_mul`）、token embedding、KV cache
  append；
- **Action Expert（Gemma2，18 层 × 10 去噪步）**：Adaptive RMSNorm、QKV GEMM、
  RoPE+KV 写入、MQA attention、Ada gate/residual、Euler flow 更新等；
- **预处理/采样/其他**：RGB→patches、正态噪声、逐元素 add/mul/bias、concat、
  scale、embedding lookup、softmax。

说明：PI0.5 不使用独立 `gelu_tanh`（该 kernel 为 FP32-only 且 CoreX 不支持），
视觉塔 GELU 走 BF16 fused `bias_gelu_bf16` 路径；语言/专家侧使用 GeGLU。

---

## 7. PI0.5 完整模型运行

| 项 | 结果 |
|---|---|
| 合成权重全模型前向 | PASS（输出 [50,32] BF16，范围 [-0.61, 0.65]，finite） |
| 真实 checkpoint（14.5 GB safetensors）加载 | PASS（无缺失权重、shape 不匹配 0） |
| 真实 checkpoint 全前向 | PASS（输出 [50,32]，范围 [-0.59, 0.94]，finite，cuda:0） |
| Vision Tower 执行 | YES（换图输出改变，已验证） |
| Language / Prefix 执行 | YES |
| Action Expert 执行 | YES（10 去噪步逐步计时验证） |
| Transformer 层跳过 | NO（vision 27 + language 18 + expert 18 全深度） |
| 去噪步数 | 10 |
| 缓存最终动作复用 | NO |
| CPU fallback / stub hits | NO / 0 |

---

## 8. 正确性验证

### 输出与确定性

- 输出 shape：ApxInf [50, 32]（32 维内部动作）；LeRobot [1, 50, 7]
  （取前 7 维物理动作），两侧内部计算维度一致。
- 输出全部 finite；固定输入 + 固定噪声下逐次确定性精确
  （PyTorch 侧 30 样本 max_abs_diff = 0.0；ApxInf 侧 vs Pre-Stage8 golden
  bitwise identical，max_abs = 0.0、cosine = 1.0）。

### golden 对比（ApxInf 内部）

native 恢复构建的输出与 Pre-Stage8 golden（固定输入 + 固定噪声）逐位一致；
Stage 8 实验构建相对 golden 的偏差为 cosine 0.9999965 / max_abs 0.00390625
（恰为该量级 BF16 的 1 ulp，源于 attention 算术重排）。

### LeRobot parity 状态（如实陈述）

ApxInf 路径的**完整执行**已验证（真实 checkpoint、全深度、无 fallback、
bitwise 确定性），但早期尝试的 LeRobot full-stack 数值 parity 曾存在差异，
**不能写成"完全数值一致"**。已定位的差异来源均为预处理/后处理管线不同，
而非模型核心：

1. 图像预处理不同：LeRobot 为 Python 侧 resize_with_pad + 归一化到 [-1,1]；
   ApxInf 为 Rust/CUDA 侧 RGB→patches kernel，两侧视觉输入不同；
2. norm_stats（QUANTILES q01/q99 反归一化）当时未进入 ApxInf 路径；
3. 动作维度处理不同（ApxInf 输出全部 32 维，LeRobot 截取 7 维）；
4. 噪声 batch 维约定不同（[1,50,32] vs [50,32]）。

结论：`NUMERICAL VALIDATION: NEEDS FURTHER WORK (preprocessing alignment)`；
数值 parity 的深入对齐列为后续工作（见 §16）。

---

## 9. PyO3 / Python API

`apxinf-py`（PyO3）将 Rust `ModelRunner` 暴露为 Python 类
`apxinf_py.ModelRunner`，方法 `infer_rgb`（RGB 图像输入）与
`_infer_patches`（预计算 patch 输入，L0 边界）。调用链：

```
Python (apxinf_py.ModelRunner.infer_rgb)
  → PyO3
  → Rust ModelRunner
  → ApxInf (apxinf-model PI0.5)
  → CoreX (libcudart / libcublas)
  → MRC-V100
```


---

## 10. ApxInf 原生正式 benchmark

**正式条件**（全部满足并记录在结果 JSON 中）：

```text
GPU: MRC-V100 | CoreX: 4.4.0 | Precision: BF16 | Batch: 1 | Views: 2
Image: 224x224 | H: 50 | Action dim: 32 | Denoise steps: 10
Execution policy: PreferGraph | Actual mode: Graph Replay
Warmup: 10 | Samples: 30 | CPU fallback: NO | required-path stub hits: 0
固定输入 + 固定噪声（seed 42），模型加载不计时（285.4 s）
```

说明：`PreferGraph` 是 ApxInf 原生执行策略；CoreX 上 graph capture 成功，
实际以 CUDA Graph Replay 执行（这是原生代码行为，不是性能调优）。
代码状态为"Pre-Stage8 恢复 + Stage 1–7 兼容层"（见 §14、`docs/WORKLOG.md`
Stage 9），**不含任何性能优化**。

**三轮 representative 结果（L0/L1/L2，p50，ms）**：

| 轮次 | L0_model | L1_rust | L2_python_api | 说明 |
|---|---|---|---|---|
| Round 1（固定参考值） | 955.26 | 954.24 | 954.78 | 作为后续 PyTorch 对比的固定参考（不重跑） |
| Round 2（native_benchmark.json） | 955.36 | 954.37 | 955.69 | 源码恢复后正式复测 |
| Round 3（native_benchmark_repeat3.json） | 955.16 | 954.31 | 954.36 | 三轮一致性 ±0.2 ms（std ≈ 1 ms） |

**正式结论：ApxInf / Rust native / unoptimized ≈ 955 ms / action chunk（L0 p50）。**

层间差：L1−L0 ≈ −1.0 ms、L2−L0 ≈ +0.3 ms——三层几乎重合（三层带 ~0.5 ms），
即 Rust wrapper 与 PyO3 边界开销可忽略。

---

## 11. PyTorch / LeRobot benchmark

### 11.1 3-view 问题

初始 PyTorch 对比轮发现条件不匹配：checkpoint `config.json` 携带
`empty_cameras=1`，LeRobot `PI05Config.validate_features()` 据此追加
`observation.images.empty_camera_0` 特征，`_preprocess_images` 在 batch 中
缺失该键时构造一张 -1 填充、全零 attention mask 的 dummy 图——但该 dummy 图
**仍然进入 SigLIP Vision Tower 计算**（仅 attention 被掩蔽）。因此原始路径
每步实际为 **2 真实相机 + 1 dummy = 3 视图**，而 ApxInf 基线是 2 视图。

旧 3-view L0 p50：**1368.60 ms**。

### 11.2 修正为真正 2-view

修正方式（只改相机/视图构造，不改任何模型代码）：
`config.empty_cameras = 0`（在 `from_pretrained` 前设置）。运行时以 SigLIP
tower forward-pre-hook 硬断言验证：恰好 2 次 `[1,3,224,224]` tower 调用、
0 个 dummy view、vision mask 全 True。

修正后第一次 2-view L0 p50：**1207.60 ms**（相对 3-view：−161.00 ms / −11.76%，
约 2× std，明确超出噪声；dummy 视图的 SigLIP 前向本机约 161 ms）。

### 11.3 L0/L1/L2 独立正式测试

在已验证的 2-view 路径上，单独一轮 L0/L1/L2 测试（与 11.2 同 workload、
同边界定义，独立运行；1207.60 vs 1224.52 的差异属 run-to-run 波动，二者不可
混为同一轮数据）：

```text
layer             p50       p95       mean       std       min       max
L0_model         1224.52   1442.34   1284.66    97.71   1155.81   1492.44
L1_policy        1199.26   1348.16   1227.70    60.32   1165.63   1374.44
L2_python_api    1253.34   1373.81   1275.19    60.39   1207.54   1374.92
```

层定义（均经容器内源码核实）：

- **L0_model** = `PI05Pytorch.sample_actions`（patches/tokens 预置于 GPU）
  → [1,50,32]（模型核心，与 ApxInf L0 边界对齐）；
- **L1_policy** = `PI05Policy.predict_action_chunk`（eval + resize +
  sample_actions + unpad）→ [1,50,7]；
- **L2_python_api** = 官方 `policy_server.py` 推理链（preprocessor →
  predict_action_chunk → 逐步 postprocessor 反归一化 + CPU）→ [1,50,7]。
  （`select_action` 的动作队列缓存使其 29/30 次调用 ≈0 ms，不适用于逐次统计，
  故不使用。）

层间差：L1−L0 = −25.26 ms（|Δ| < std 97.71，与 0 不可区分）；L2−L1 = +54.08、
L2−L0 = +28.82（n=30 噪声带内）。正确性：各层输出 finite、确定性精确
（max_abs_diff 0.0）、L0[…,:7] 与 L1 逐位一致、L2 = 反归一化(L1)。

---

## 12. PyTorch vs ApxInf（严格主对照）

```text
PyTorch / LeRobot L0 = 1224.52 ms
ApxInf / Rust L0     =  955.26 ms
difference           =  +269.26 ms
ApxInf latency reduction = 21.99%
```

三层对照（ms，p50）：

| 层 | PyTorch/LeRobot | ApxInf/Rust | 差值 |
|---|---|---|---|
| L0_model | 1224.52 | 955.26 | +269.26 |
| L1（各自 wrapper 边界） | 1199.26 | 954.24 | +245.02 |
| L2_python_api | 1253.34 | 954.78 | +298.56 |

必须强调：

1. 这是 **runtime-level latency comparison**，不是算法优劣比较——两边是同一
   checkpoint 的两套完全不同的推理实现（PyTorch eager attention vs ApxInf
   Rust kernel + CUDA Graph replay）；
2. 主对照取 L0（模型核心边界），PyTorch L1 与 ApxInf L1 内部实现不同，仅作
   wrapper 层参考；
3. ApxInf 三层带仅 ~0.5 ms，而 PyTorch 的 wrapper/预处理成本均在噪声带内
   ——因此约 269 ms 的差距几乎全部来自模型核心（L0）本身，而非 wrapper 开销。

---

## 13. Stage 8 性能瓶颈分析（实验记录，非正式结果）

Stage 8 对 ApxInf 路径做了 profile 与实验性优化（keep/revert 决策留痕），
**该 tuned 结果不作为正式 baseline**（正式 native 结果见 §10）。

### 瓶颈定位

优化前 eager 全前向 ~1225 ms 中，**串行静态 attention kernel 约占 graph 时间的
75–80%**（per-(token,head) 串行 key 循环 + 单 block softmax，~848 ms）——
attention 是主要瓶颈。

### 实验

| 假设 | 内容 | 结果（L0 p50） | 决策 |
|---|---|---|---|
| H2 | MQA → cuBLAS 分解（Q·Kᵀ、softmax、·V 分解为 cuBLAS GEMM + softmax） | 955.26 → 342.18 ms（−613.08 ms，≈64.18%） | KEEP |
| H3 | Vision MHA → batched cuBLAS | 342.18 → 147.42 ms（增量 −194.76 ms） | KEEP（最终配置） |
| H1 | GEMM algo sweep（cublasGemmEx tactics） | 端到端仅 ≈1.2% | REVERT（回退） |

最终 tuned（两轮正式复测的较差轮）：**147.12 ms，≈6.49× 加速**（955.27 →
147.12，−84.60%）。正确性：cosine 0.9999965、max_abs 0.00390625（1 BF16 ulp，
kernel 级 A/B cosine ≥ 0.9999966、max_abs ≤ 3.05e-5）；执行模式前后均为
graph replay；workload 未改变（全深度、10 步去噪逐步计时、无缓存复用）。

### 优化后的剩余瓶颈

vision 251.7→58.0 ms、prefix 360.9→84.6 ms、denoise 547.0→227.2 ms
（eager p50）；剩余最大瓶颈为 **denoise 循环**（10 步 × M=50 的 GEMM 效率）
与 modulation 预计算，均为后续工作候选（fusion / 出图预计算 / 大 M 批处理）。

---

## 14. 正式结果与优化实验的区别

| 类别 | 数值 | 状态 |
|---|---|---|
| **Official**（native / unoptimized，Pre-Stage8 恢复态 + Stage 1–7 兼容层） | ≈955 ms（L0 p50 955.26，三轮 955.16–955.36） | **正式结果** |
| **Experimental tuned**（Stage 8：H2 cuBLAS 分解 MQA + H3 batched cuBLAS MHA） | ≈147 ms（L0 p50 147.12，6.49×） | **EXPERIMENT ONLY / NOT OFFICIAL** |

区分依据：

1. 正式结果的代码状态经字节级恢复审计：H2/H3 运行时修改已从三个文件回退
   （`attention.rs`、`ffi/cublas.rs`、`cublas_adapter.cu`，与 pre-优化 tar 及
   `.stage8.bak` 双源逐位一致），H1 此前已回退；全树 diff 确认 Stage 1–7
   兼容层原样保留，即 Stage-7-final 状态。
2. Stage 8 tuned 状态仅作为实验记录保存（源码快照 + tuned wheel + 哈希），
   不进入正式结果。
3. 回退后重建的 release wheel 与 Pre-Stage8 golden 逐位一致
   （max_abs 0.0、cosine 1.0），随后完成正式三轮 benchmark（§10）。

## 15. 当前结论

1. **PI0.5 可在 MRC-V100 / CoreX 上完整运行**：真实 checkpoint、全深度
   （vision 27 / language 18 / expert 18 层）、10 步去噪、无层跳过、无缓存
   复用，输出 finite 且确定。
2. **ApxInf / Rust 路径已完整打通**：CoreX 后端（clang++ -x ivcore）→ 42/42
   算子 → 完整模型 → PyO3 Python API 全链路可用。
3. **原生未调优延迟约 955 ms / action chunk**（L0 p50；三层 955.26 /
   954.24 / 954.78，graph replay，std ≈ 1 ms）。
4. **PyTorch 公平 2-view 约 1225 ms**（L0 p50 1224.52；首轮 2-view 为
   1207.60，同 workload 独立轮次，差异在 run-to-run 噪声内）。
5. **当前 ApxInf 延迟低约 22%**（L0 对照 955.26 vs 1224.52，+269.26 ms，
   21.99%；runtime-level 对比，非算法优劣）。
6. **attention 是主要性能瓶颈**：串行静态 attention kernel 占 graph 时间
   75–80%；实验性 cuBLAS 分解替换后降至 147 ms（6.49×，实验值，非正式）。
7. **LIBERO-10 实机任务级评测通过**：500/500 episodes，成功率 90.20%
   （PI0.5 参考值 92.40%，仅数值对照），0 基础设施错误；PI0.5 在
   MRC-V100 / CoreX 上完成从纯模型基准到真实仿真任务闭环的完整验证（§16）。
8. **H2 优化正式转正（2026-10-09）**：H2（MQA→cuBLAS 分解）经 H10/T10 公平
   对比（626.68 → 329.37 ms，1.90×，correctness PASS）与 LIBERO-10 全量
   500 episodes 任务级验证（**91.20%，vs baseline +1.0 pp**，0 基础设施
   错误）双证据链定稿，成为正式最优配置；vision MHA 的 cuBLAS 分解加速
   （H3/H3-v2）经 Stage9 终审证明在该输入下本征不可达（§16.1）。

## 16. LIBERO-10 实机任务评测（正式 500 episodes）

2026-09-24 ～ 2026-09-29 07:15:54 完成 LIBERO-10 套件正式评测：
10 任务 × 50 episodes，PI0.5 以 H=10 / replan=5 / seed=7 / BF16 / 2 视图 /
WebSocket 服务 / graph replay 的部署形状闭环。完整分任务结果、失败分类、
延迟口径、时间线与 sha256 封存见 `docs/pi05_mrcv100_libero10_evaluation.md`
与 `results/libero_eval/final500_integrity.txt`。

| 项 | 值 |
|---|---|
| 完成 | 500/500（unique 500，missing 0，duplicates 0） |
| 成功率 | **90.20%**（451/500；PI0.5 参考值 92.40%，仅数值对照，Δ -2.20 pp） |
| 基础设施错误 | 0（全部 status=completed，失败均为任务级） |
| 纯模型推理（solo 审计口径，H=10） | 661.42 ms p50（strict L0，warmup 5 / samples 30） |
| 5-worker serving 延迟 | 1468.24 ms p50（n=25690，CPU 竞争所致，非 runtime 退化） |
| WebSocket E2E | 1591.94 ms p50 |

| Task | Success/Total | Rate |
|---|---|---|
| task 0 | 47/50 | 94.00% |
| task 1 | 50/50 | 100.00% |
| task 2 | 45/50 | 90.00% |
| task 3 | 45/50 | 90.00% |
| task 4 | 46/50 | 92.00% |
| task 5 | 41/50 | 82.00% |
| task 6 | 41/50 | 82.00% |
| task 7 | 50/50 | 100.00% |
| task 8 | 42/50 | 84.00% |
| task 9 | 44/50 | 88.00% |

口径声明：LIBERO 部署形状（H=10，token 序列 T≈49）的 solo 纯模型延迟
661.42 ms 区别于 §10 基准协议口径（H=50）的 955.26 ms；solo 纯模型、
5-worker serving 与 WebSocket E2E 为三个不同测量边界，不可混用。serving
延迟升高的根因已由独立审计定位为 8 核 CPU 上 5 个 MuJoCo worker 的 CPU
竞争（GPU 满频、无功耗/温度限制触发），与 GPU 或 CoreX runtime 无关。

### 16.1 H2 优化版正式评测（500 episodes，2026-09-30 ～ 2026-10-09）

同一评测协议（H=10 / replan=5 / seed=7 / BF16 / 2 视图 / WebSocket / graph
replay）下，对正式最优配置 **H2**（MQA→cuBLAS 分解，H10/T10 公平对比
329.37 ms p50、1.90×、correctness PASS 0.0039）做全量任务级验证：

| 项 | H2 | Baseline |
|---|---|---|
| 完成 | 500/500 | 500/500 |
| 成功率 | **91.20%**（456/500） | 90.20%（451/500） |
| 基础设施错误 | 0 | 0 |
| serving model 延迟 p50 | 809.51 ms（10-worker） | 1468.24 ms（5-worker） |
| episode 平均时长 | 457.3 s | 539.0 s |

结论：H2 的 1.90× 加速未带来任务级性能损失（+1.0 pp，分任务差异均在
episode 计数涨落范围内）；完整性审计全 PASS，baseline 封存产物全程未被
触碰（sha256 逐项验证）。完整分任务结果、延迟口径、时间线与封存见
`docs/pi05_h2_libero10_formal500_evaluation.md`。vision MHA 方向的进一步
加速（H3/H3-v2）经 Stage9 终审证明在该输入下为对非位级算术的本征放大，
不可达（`docs/pi05_stage9_h3v2_optimization.md`）。

---

## 17. 后续工作

- **NVIDIA 4090 / A800 reference**：在 NVIDIA GPU 上复现同一 benchmark，
  建立跨硬件参照，区分"CoreX 适配代价"与"硬件本身差距"。
- **数值 parity 深入分析**：统一两侧预处理（patch 管线 / norm_stats /
  动作维选择）后，在 32 维内部潜空间与逐步去噪输出上做 golden 级对比
  （Stage 5 审计已给出对齐清单，尚未完成）。
- **真实机器人输入 / 任务验证**：以真机相机流与真实任务文本替代合成固定
  输入，验证动作可用性。
- **部署稳定性**：长时间运行、显存曲线、多进程并发与容器化交付。

---

## 附录 A：结果文件索引

见 `results/README.md`（各 JSON 与实验轮次的对应关系）。

## 附录 B：复现要点

见 `docs/REPRODUCIBILITY.md`（环境、命令、计时协议、不可直接跨硬件比较的
声明）。

## 附录 C：实验时间线

见 `docs/WORKLOG.md`（Stage 1–10 每阶段目标 / 结果 / 关键产物）。

L2 延迟即在 Python API 边界测量（见 §10），PyO3 边界开销与 L0 差值在
±1.5 ms 内。