# Build Commands — 构建与运行命令

> 路径占位符：`<APXINF_SOURCE_TREE>` = 应用 CoreX 适配后的 ApxInf 源码树；
> `<PI05_MODEL_DIR>` = 自备的 PI0.5 checkpoint 目录（含 tokenizer +
> norm_stats.json）。适配改动清单见 `patches/corex_adaptation_notes.md`。

## 1. CoreX 独立冒烟（不依赖 ApxInf）

```bash
/usr/local/corex/bin/clang++ -x ivcore --cuda-path=/usr/local/corex \
  -I/usr/local/corex/include -L/usr/local/corex-4.4.0/lib64 \
  -lcudart -lcuda -lcublas <source.cu> -o <output>
```

## 2. ApxInf CoreX 后端（Rust lib + 集成测试）

```bash
cd <APXINF_SOURCE_TREE>
export PATH="$HOME/.cargo/bin:$PATH"
export RUSTFLAGS='-L /usr/local/corex-4.4.0/lib64'
export LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64
cargo build --features corex
cargo test  --features cuda,corex --test corex_backend_tests
```

## 3. Python 扩展（PyO3，release wheel）

```bash
cd <APXINF_SOURCE_TREE>
export PATH="$HOME/.cargo/bin:$PWD/.venv/bin:/usr/local/corex/bin:$PATH"
export RUSTFLAGS='-L /usr/local/corex-4.4.0/lib64'
export LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64
maturin develop --release --features extension-module,cuda,corex \
    -m crates/apxinf-py/Cargo.toml
```

构建确认（应看到）：`ApxInf CoreX mode: compiled 6 adapter(s) with
/usr/local/corex/bin/clang++` 与 `Finished release profile [optimized]`。

## 4. ApxInf native benchmark（L0/L1/L2）

```bash
export LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64
<APXINF_SOURCE_TREE>/.venv/bin/python scripts/apxinf_corex_bench.py \
    --checkpoint <PI05_MODEL_DIR> --model-variant bf16 \
    --views 2 --H 50 --denoise 10 --warmup 10 --samples 30 --seed 42
```

## 5. PyTorch / LeRobot benchmark（容器 `pi05-runner` 内）

```bash
# 模型只读挂载为 /model；先确认 tokenizer 本地化（use_fast=False）
python scripts/pi05_pytorch_2view_bench.py    # 2-view 公平基准（1207.60 轮）
python scripts/pi05_pytorch_l012_bench.py     # L0/L1/L2 分层（1224.52 轮）
python scripts/pi05_pytorch_native_bench.py   # 历史原始 3-view 版（对照用）
```

## 6. Stage 8 实验复测（tuned 状态，仅供参考）

```bash
# Stage 8 试验脚本位于开发目录 results/corex_stage8/scripts/
# （stage8_baseline.py / stage8_trial_bench.py / stage8_autotune.py /
#   stage8_analyze_tuning.py）
# 环境变量 kill switch 可在 tuned 构建上恢复 pre-Stage8 静态 attention：
APXINF_COREX_STATIC_ATTN=1 <bench>
```

## 7. 计时协议（所有正式轮）

固定输入 + 固定噪声（seed 42）→ warmup 10 → samples 30 → 每次调用前后
`cuda.synchronize`；模型加载不计时；统计 p50/p95/mean/std/min/max。
详见 `docs/REPRODUCIBILITY.md`。
