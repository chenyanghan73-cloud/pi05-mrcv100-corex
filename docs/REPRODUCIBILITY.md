# REPRODUCIBILITY — 复现实验说明

## 1. 硬件与软件

| 项 | 值 |
|---|---|
| GPU | Iluvatar MRC-V100-0x19，32 GB，16 SMs |
| CoreX | SDK 4.4.0（CUDA API 10.2；`/usr/local/corex-4.4.0/lib64`） |
| 编译器 | `/usr/local/corex/bin/clang++` 18.1.8，`-x ivcore` |
| 宿主机 | aarch64 Linux |
| PyTorch 容器（`pi05-runner`） | Python 3.12.3，torch 2.7.1+corex.4.4.0，lerobot 0.4.4，transformers 4.53.3，numpy 1.26.2 |
| ApxInf 路径 | Rust + CoreX feature，release 构建（`maturin develop --release`） |
| 模型 | PI0.5 `pi05_libero_base`（fp32 safetensors ≈14.4 GB + tokenizer + norm_stats.json），**使用者自备** |

离线环境注意：容器无法访问 huggingface.co；PaliGemma tokenizer 必须本地化
（`/model/tokenizer`，且 Gemma fast tokenizer 在 batch+`padding="max_length"`
场景会静默输出全零 ids，须 `use_fast=False`）。

## 2. Benchmark 统一配置

```text
precision   : BF16（ApxInf 原生 bf16；PyTorch fp32 权重 + autocast bf16）
batch       : 1
views       : 2（真实双相机；PyTorch 侧 empty_cameras=0 修正后经 hook 硬断言）
image       : 224x224（SigLIP 输入）
H           : 50（action horizon）
action_dim  : 内部 32，物理输出 7（LIBERO）
denoise     : 10（flow-matching steps）
warmup      : 10
samples     : 30
seed        : 42（固定输入：图像/状态/文本；固定噪声 (1,50,32) fp32，
              PyTorch 经 predict_action_chunk(noise=...) 原生 kwarg 传入）
```

## 3. 计时协议

- **模型 load 不计时**（加载 255–295 s，发生在计时区域之外；单次加载贯穿全程）；
- 每次被计时调用前后 `torch.cuda.synchronize()` / Rust 侧等价同步，再以
  wall-clock 计时；
- 统计量：p50 / p95 / mean / std / min / max（n=30；p50 = `sorted[int(0.5*(n-1))]`）；
- 固定输入与固定噪声（seed 42，两侧各自 pinned rng）；
- 确定性检查：同输入重复调用 max_abs_diff = 0.0（两侧均验证）；
- ApxInf 执行策略：原生 `ExecutionPolicy::PreferGraph`（实际 graph replay，
  未强制 Eager）。

## 4. 运行命令（要点）

ApxInf native（宿主机，ApxInf 源码树 + `patches/corex_adaptation_notes.md` 的
适配改动已应用）：

```bash
export LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64
<venv-python> scripts/apxinf_corex_bench.py \
    --checkpoint <pi05_model_dir> --model-variant bf16 \
    --views 2 --H 50 --denoise 10 --warmup 10 --samples 30 --seed 42
```

PyTorch / LeRobot（容器内，模型以只读方式挂载为 `/model`）：

```bash
python /path/to/scripts/pi05_pytorch_2view_bench.py   # 2-view 公平基准
python /path/to/scripts/pi05_pytorch_l012_bench.py    # L0/L1/L2 分层基准
```

ApxInf release wheel 构建：

```bash
export PATH="$HOME/.cargo/bin:$PWD/.venv/bin:/usr/local/corex/bin:$PATH"
export RUSTFLAGS='-L /usr/local/corex-4.4.0/lib64'
export LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64
maturin develop --release --features extension-module,cuda,corex \
    -m crates/apxinf-py/Cargo.toml
```

## 5. 等效性声明

- 上述结果均在 MRC-V100 + CoreX 4.4.0 + 指定软件版本组合下测得；
- **不同硬件 / 驱动 / CoreX / PyTorch / LeRobot 版本下的结果不可直接视为等价**；
- 两路径的对比是 runtime-level latency comparison（同一 checkpoint 的两套
  推理实现），不是算法优劣比较；
- PyTorch 侧存在 run-to-run 波动（std 60–98 ms）：2-view 首轮 L0 1207.60 与
  L0/L1/L2 轮 1224.52 为同 workload 的独立轮次，差异在噪声带内，不应混为
  同一轮数据。
