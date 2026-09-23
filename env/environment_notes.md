# Environment Notes — 硬件与软件环境记录

## 1. 主机与 GPU（ApxInf / Rust 路径）

| 项 | 值 |
|---|---|
| 主机架构 | aarch64-unknown-linux-gnu |
| GPU | Iluvatar MRC-V100-0x19 |
| 显存 | 32 GB（32768 MiB） |
| SM 数 / Warp size / Max threads per block | 16 / 64 / 4096 |
| Compute Capability（API 报告） | 7.1（CUDA 10.2 兼容性数值，非 NVIDIA sm_71） |
| CoreX SDK | 4.4.0（CUDA API 10.2，driver 10.2） |
| GPU 编译器 | `/usr/local/corex/bin/clang++`，clang 18.1.8，`-x ivcore` |
| nvcc | 仅兼容性 stub，不实际编译 |

CoreX 运行库（`/usr/local/corex-4.4.0/lib64/`）：

| 库 | 版本 |
|---|---|
| `libcudart.so` | → 10.2.89（7.8 MB） |
| `libcuda.so` | → .1（16 MB） |
| `libcublas.so` | → 10.2.3.254（238 MB） |
| `libcublasLt.so` | → 10.2.3.254（179 MB） |
| `libixthunk.so` / `libixml.so` | CoreX 专有库 |

CUTLASS 头文件不存在（相关路径全部排除、stub 化）。

## 2. PyTorch / LeRobot 路径（Docker 容器 `pi05-runner`）

| 项 | 值 |
|---|---|
| Python | 3.12.3 |
| torch | 2.7.1+corex.4.4.0（torch.version.cuda = 10.2） |
| lerobot | 0.4.4 |
| transformers | 4.53.3 |
| numpy | 1.26.2 |
| 网络 | 无法访问 huggingface.co（离线；依赖经内部 PyPI 源安装） |
| 模型挂载 | checkpoint 以只读 bind mount 进入容器（如 `/model`） |
| tokenizer | 本地 Gemma/PaliGemma tokenizer 目录（`/model/tokenizer`）；**必须 `use_fast=False`**（fast tokenizer 在 batch + `padding="max_length"` 场景会静默输出全零 input_ids） |

## 3. ApxInf 构建环境（Rust）

| 项 | 值 |
|---|---|
| 构建工具 | cargo + maturin（Python 扩展） |
| 构建形态 | release（`Finished release profile [optimized]`） |
| CoreX 编译确认 | "ApxInf CoreX mode: compiled 6 adapter(s) with /usr/local/corex/bin/clang++" |
| 特性 | `--features extension-module,cuda,corex` |

## 4. 模型（使用者自备，不入库）

| 项 | 值 |
|---|---|
| checkpoint | PI0.5 `pi05_libero_base`（fp32 safetensors ≈14.4–14.5 GB） |
| 附件 | tokenizer 目录 + `norm_stats.json`（openpi 格式，QUANTILES q01/q99） |
| 加载时间 | 255–295 s（不计时） |
| 规模 | ≈3.62 B 参数 / 812 张量（vision 27 层 / language 18 层 / expert 18 层） |

## 5. 版本敏感声明

以上结果依赖 **MRC-V100 + CoreX 4.4.0 + clang 18.1.8 + torch 2.7.1+corex.4.4.0 +
lerobot 0.4.4 + transformers 4.53.3** 的特定组合；不同硬件 / 驱动 / SDK /
库版本下结果不可直接视为等价。
