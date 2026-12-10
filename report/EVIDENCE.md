# 证据索引：源码位置、测试日志、结果文件

---

## 6.1 模型 Checkpoint

| 项目 | 路径 |
|------|------|
| 用户 MEM 模型 | `/data/zeng_apxvllim/stage2_20261101_200000/` |
| 用户 MEM 模型 config | `/data/zeng_apxvllim/stage2_20261101_200000/config.json`（`mem_vit_enabled: true`） |
| 模型权重 | `/data/zeng_apxvllim/stage2_20261101_200000/model.safetensors`（14.5GB） |
| han_afp 原始模型 | `/home/as/AsTestLog/han_afp/pi05_model/` |

---

## 6.2 源码位置

### 基线一（ApxInf 原始 π0.5）

| 文件 | 路径 |
|------|------|
| ApxInf 项目主目录 | `/home/as/AsTestLog/han_afp/ApxInf-main/ApxInf-main/` |
| H2 补丁 | `/home/as/AsTestLog/han_afp/results/corex_stage8_rebuild/h2/source_diff/h2.patch` |
| H3-v1 补丁 | `/home/as/AsTestLog/han_afp/results/corex_stage8_rebuild/h2h3/source_diff/h3.patch` |
| cuBLAS adapter（H2 MQA） | `cublas_adapter.cu:apxinf_static_cublas_mqa_bf16()` |
| cuBLAS adapter（H3-v1 MHA） | `cublas_adapter.cu:apxinf_static_cublas_mha_bf16()` |
| H2+H3 `.so` | `/home/as/AsTestLog/han_afp/results/corex_stage8_rebuild/h2h3/build/apxinf_py_h2h3.cpython-312-aarch64-linux-gnu.so` |
| H2 `.so` | `/home/as/AsTestLog/han_afp/results/corex_stage8_rebuild/h2/build/apxinf_py_h2.cpython-312-aarch64-linux-gnu.so` |
| Baseline `.so` | `/home/as/AsTestLog/han_afp/results/corex_stage8_rebuild/backup_baseline/wheel/apxinf_py.cpython-312-aarch64-linux-gnu.so` |
| ApxInf Python API stub | `/home/as/AsTestLog/han_afp/ApxInf-main/ApxInf-main/.venv/lib/python3.12/site-packages/apxinf_py/__init__.pyi` |
| Benchmark 脚本 | `/home/as/AsTestLog/han_afp/scripts/apxinf_corex_bench.py` |
| 工作总结（PDF） | `/home/as/桌面/工作总结.pdf` |

### 基线二（MEM+ApxInf API 审查）

| 文件 | 路径 |
|------|------|
| ApxInf API stub（接口签名） | `__init__.pyi`（同上） |
| `infer_rgb` 签名 | `__init__.pyi:101-109` |
| `_infer_preprocessed` 签名 | `__init__.pyi:65-75` |

### 基线三（MEM PyTorch 优化）

| 文件 | 路径 |
|------|------|
| 项目工作目录 | `/backup/stage2_20261101_200000/cpu_parity_run_20261204/` |
| MEM 模型主代码 | `src/lerobot/policies/pi05/modeling_pi05.py`（3272 行） |
| MEM Sparse Attention | `modeling_pi05.py:_mem_sparse_attention_forward()`（行 489-632） |
| MEM ViT patch | `modeling_pi05.py:_patch_siglip_vision_tower_for_mem_vit()`（行 635-663） |
| embed_image | `modeling_pi05.py:867-914` |
| CUDAGraph 推理 | `run_parity_graph.py` |
| RTC 推理 | `run_rtc_graph.py` |
| Eager 推理 | `run_parity.py` |
| QKV 融合 | `h3_vit_opt.py` |
| BF16 全优化模块 | `bf16_opt.py` |
| H3-v1 注意力优化 | `h3_v1_mha.py` |
| cuBLAS 底层包装 | `h3_v1_cublas.py` |
| 50 组准确率脚本 | `_acc50_bf16.py` |
| 完整 BF16 benchmark | `_bench_full_bf16.py` |

---

## 6.3 测试结果文件

### 基线一（ApxInf 性能）

| 文件 | 内容 |
|------|------|
| `han_afp/results/perf_fair_compare/mrc_v100_h2h3_h10_t10.json` | H2+H3 正式 benchmark（133ms） |
| `/backup/.../apxinf_h2h3_bench.json` | 用户模型 + ApxInf H2+H3（138ms，K=1 退化） |
| 本次会话 `_h2h3_test.py` 输出 | H2+H3 实测验证 |

### 基线三（PyTorch 性能）

| 目录/文件 | 内容 | 样本数 |
|----------|------|--------|
| `outputs_sync_fp32fix/results.jsonl` | SYNC 全量正式 | 4096 |
| `outputs_rtc_fp32fix/results_rtc.jsonl` | RTC 全量正式 | 4096 |
| `outputs_sync_graph4/results.jsonl` | SYNC 图验证 | 50 |
| `outputs_rtc_graph/results_rtc_graph.jsonl` | RTC 图验证 | 50 |
| `outputs_sync_graph_h3/results.jsonl` | QKV 融合 | 50 |
| `outputs_sync_graph_fp16mlp/results.jsonl` | FP16 MLP | 50 |
| `outputs_sync_graph_vpack2/results.jsonl` | 双视图打包 | 50 |
| `outputs_sync_graph_fp16fc1/results.jsonl` | FC1 FP16 | 50 |
| `logs/gpu_sync_fix_run.log` | SYNC 全量日志 | — |
| 本次会话 `_bench_full_bf16.py` 输出 | BF16 全优化 + CUDAGraph | 10+50 |
| `/work/bf16_50sample_report.json` | BF16 50 组报告 | 50 |

---

## 6.4 环境版本

| 组件 | 版本 |
|------|------|
| CoreX SDK | 4.4.0 |
| CoreX cuBLAS | libcublas.so.10（CUDA 10.2 兼容） |
| GPU | MRC-V100-0x19（compute 7.1, sm71, 16 SMs, 32GB） |
| Docker 镜像 | `registry.iluvatar.com.cn:10443/customer/sz/vllm0.11.2-4.4.0-aarch64:v8` |
| Torch（Docker） | 2.7.1, Python 3.12 |
| ApxInf Python | Python 3.12, `apxinf_py` (PyO3) |

---

## 6.5 本次会话实验日志

| 实验 | 后台任务 ID | 结果 |
|------|------------|------|
| ApxInf H2+H3 on 用户模型 | `b0b65k21f` | 138.0ms ✅ |
| `_infer_preprocessed` MEM 测试 | `bm87x4vl4` | TypeError ❌ |
| `infer_rgb` MEM 测试 | `beo8wcvo1` | ValueError (1806336≠301056) ❌ |
| VT BF16 准确率 | `b8liczar2` | max_diff 0.135 (9/10 pass) |
| BF16 三合一 bench | `b9oh85b3x` | 375ms CUDAGraph |
| BF16 50 组准确率 | `b4u4iup97` | 44/50 (88.0%), 375.9ms |

---

## 6.6 证据等级说明

| 等级 | 含义 |
|------|------|
| **已实测** | 本次会话中在 MRC-V100 上实际运行并记录了输出 |
| **源码确认** | 通过阅读源码确认了接口签名、算子逻辑或模型结构 |
| **根据实测数据推导** | 基于实测数据进行的合理推算 |
| **尚待验证** | 未在本机验证，需要进一步测试 |

所有标注为"已实测"的数据均可通过上述日志文件和后台任务输出进行复现验证。