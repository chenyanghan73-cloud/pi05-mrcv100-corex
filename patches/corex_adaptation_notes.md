# CoreX Adaptation Notes — ApxInf 适配 CoreX 的改动清单

> 适用对象：ApxInf Rust workspace（上游为 NVIDIA CUDA-only，Apache-2.0）。
> 本文件是**改动说明**，不含 ApxInf 源码本体；配合 `env/build_commands.md`
> 使用。目标：让 `cargo build --features corex` 在 MRC-V100 / CoreX 4.4.0 上
> 编译、链接并通过 GPU 集成测试，且**不改变 NVIDIA 原路径**。

## 1. 构建 / feature 层

| 文件 | 改动 |
|---|---|
| 根 `Cargo.toml` | 新增 workspace 级 `corex` feature |
| `crates/apxinf-cuda/Cargo.toml` | 新增 `corex` feature |
| `crates/apxinf-model/Cargo.toml` | 新增 `corex` feature |
| `crates/apxinf-cuda/build.rs` | 新增 `build_corex()`：绕开 nvcc（CoreX 的 nvcc 是不实际编译的 stub），改用 `/usr/local/corex/bin/clang++ -x ivcore --cuda-path=/usr/local/corex` 编译全部 `.cu` 适配器，链接 CoreX `libcudart/libcuda/libcublas` |

## 2. CUDA 适配器层

| 文件 | 改动 |
|---|---|
| `adapters/cublas_adapter.cu` | `COREX_BUILD` 分支：`cublasGemmEx` compute type 修正 |
| `adapters/corex_stubs.cu`（**新增**） | 42 个 excluded-adapter 符号 stub（`CUBLAS_STATUS_NOT_SUPPORTED` / `cudaErrorNotSupported`），全部为 SAFE_OPTIONAL_STUB——PI0.5 BF16 eager 必需路径不会调用 |

排除（本机不存在源码，不参与编译）：CUTLASS、FlashAttention-2、cuBLASLt、
FP8、INT8、sm_80+ kernel。

## 3. FFI / kernel 层

| 文件 | 改动 |
|---|---|
| `src/cublas.rs` | CoreX `gemm_compute_type_32f()` 辅助：CoreX CUDA 10.2 的 `cublasGemmEx` computeType 期望 `cudaDataType_t` 取值（0=CUDA_R_32F），而非 `cublasComputeType_t`（68=CUBLAS_COMPUTE_32F），用 `#[cfg(feature = "corex")]` 修正 |
| `src/ffi/cublas.rs` | computeType/computetype 参数类型改为 `i32`（两个枚举宽度差异） |
| `src/kernels/gemm/bf16.rs` | cuBLASLt 代码路径在 CoreX 下 gate 掉（BF16 走 Vendor `cublasGemmEx`） |
| `src/kernels/fused.rs` | FP8 函数在 CoreX 下 gate 掉 |

## 4. 关键设计决策

1. **不新增 `Device::CoreX`**：`Device::Cuda(0)` 经 CoreX libcudart 透明映射，
   上层模型代码零改动；
2. **stub 策略**：缺失能力以"错误返回"stub 显式暴露，而不是静默假实现；
   运行期统计 required-path stub hits = 0、CPU fallback = NO；
3. **NVIDIA 路径保留**：`cargo build --features cuda` 行为不变（所有改动都在
   `#[cfg(feature = "corex")]` / `COREX_BUILD` 宏下）。

## 5. 验证结论（适配完成时）

```
cargo build --features corex:   PASS（release 同样通过）
CUDA 适配器编译/链接:            6/6（core_kernels 188 / static_bf16 37 /
                                 custom_kernels 35 / sampling 7 / cublas 2 /
                                 corex_stubs 42 符号）
Rust 集成测试:                  13/13 PASS（含 BF16 GEMM、设备不变量）
gelu_tanh:                      预期不支持（FP32-only kernel；PI0.5 语言侧
                                 用 GeGLU，不受影响）
```

## 6. 运行期注意

- 运行前需 `export LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64`；
- MRC-V100 的 CC 7.1 是 CUDA 10.2 API 兼容性数值，不是 NVIDIA sm_71 架构，
  不要试图传 `-arch=sm_71`；
- CUDA Graph 在 CoreX 上 capture/replay 可用，ApxInf 原生
  `ExecutionPolicy::PreferGraph` 实际以 graph replay 执行。
