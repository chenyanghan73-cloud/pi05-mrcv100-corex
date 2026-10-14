# Stage11A 任务1 — H3-v1 冻结证据清单（2026-10-13）

## 1. 正式500轮实际使用的 H3-v1 运行栈

| 组件 | 路径 | sha256 |
|---|---|---|
| 推理 wheel（.so） | `results/libero_h2h3v1_exploratory_smoke50/build_ws/venv_eval/lib/python3.12/site-packages/apxinf_py/apxinf_py.cpython-312-aarch64-linux-gnu.so` | `cf5adaa509367317b8a0403b9d301f205bdf58f876910dc3566c00af94d3843a` |
| 构建源码 | `results/libero_h2h3v1_exploratory_smoke50/build_ws/ApxInf`（= post_h3 归档源码逐字节 + 仅补 sentencepiece feature，见该轮 FINAL_SUMMARY.md） | 关键文件 `config.rs` `9c9568e3…`（与生产树逐字节一致） |
| 补丁链 | `results/corex_stage8_rebuild/h2/source_diff/h2.patch` + `.../h2h3/source_diff/h3.patch` | `3567a020…` / `58d75450…` |
| 基线源码 | ApxInf `ab498b08` pristine（`ApxInf-main.zip` 内嵌完整 hash `ab498b08773ac8e886dcf39eb2162616dc64752b`） | — |
| server 脚本 | `results/libero_h2h3v1_exploratory_smoke50/scripts/h2h3v1_run_server.sh` | `498bc290…` |
| server 本体 | `ApxInf-main/ApxInf-main/scripts/pi05_openpi_websocket_server.py` | `88742015…` |
| 评测器 | `ApxInf-main/ApxInf-main/scripts/eval_libero.py` | `739238c3…` |
| 编排器 | `scripts/launch_stage10_h3v1_formal500.sh` / `stage10_formal500_parallel.sh` / `h2_smoke_eval.sh` / `stage10_formal500_merge.py` | `dd2cd109…` / `d4cc371e…` / `bbf26293…` / `d71e6c58…` |
| checkpoint | `pi05_model/`（lerobot/pi05_libero_base），`config.json` | `4d59e79a…` |
| 模型权重 | `pi05_model/model.safetensors`（13.5GB fp32，运行时转 BF16） | `21b8711787c4a75861b02cff6aa81675a3a943d32b435a68262ac4461e476ba4` |
| （另一份根目录权重） | `model.safetensors`（7.3GB，lerobot 栈用） | `f5edb2a0d5650082406d7cf72be9cc74bffd01f6438b847039ae658af79cf1ed` |
| norm_stats | `pi05_model/norm_stats.json`（openpi-assets LIBERO QUANTILES） | `b3a44bb2…` |
| 环境 | MRC-V100-0x19 / CoreX 4.4.0 / IX-ML 4.4.0 / aarch64 / python3.12 venv | — |

## 2. 与最终500轮记录的一致性核验

- 评测期间 server 日志确认从 `venv_eval`（wheel `cf5adaa5`）加载、bf16、H=10、views=2、port 8001、seed=0
- 账本 500 行：seed=7、precision=bf16、max_steps=520、suite=libero_10、warm_start=False、无重复、无非有限计时
- 最终账本 sha256 `ab8b98c7ee9879d65c3e67a82fe8d2c612df291821f1453fa50ab7091afcd308`，summary `2ff3f906…`
- 结果：**457/500 = 91.40%**（对照 H2 456/500 = 91.20%；McNemar p=1.0）

## 3. 已有 Benchmark 汇总（Stage10-L012，全部归档）

| 场景 | Baseline L2 P50 | H2 | H3-v1 | H3-v2 |
|---|---:|---:|---:|---:|
| B H10/T10 | 626.26 | 328.36 | **133.36** | 135.39 |
| A H50/T200 | 954.90 | 340.18 | **146.35** | 147.29 |
| C H10/T49 | 660.59 | 335.96 | **141.43** | 142.68 |

审计包：`Stage10_L012_FourVariant_PI_Audit.zip`、`Stage10_H3_Formal500_PI_Audit.zip`。

## 4. 恢复方式与 H2 回退路径（只读验证）

- 生产环境 = H2 ON / H3 OFF：生产 venv wheel `edca65af…` 全程未被改动
  （10-13 复核一致），H2 Golden sanity 10-13 PASS（329.26ms vs 参考 329.37）
- 回退动作 = 无需任何动作：正式500轮用的是隔离 venv + 独立 server 进程，
  生产 venv 从未切换；H3-v1 server 已停止，GPU 已释放
- 恢复点：`results/corex_stage9_h3v2/restore_points/rp0_h2/live_tree.sha256`
  14 项 10-10 核验全 PASS；H2 备份 wheel `results/corex_stage9_h3v2/00_backup/h2_binary/`（`edca65af`）
- 若需从 H3-v1 评测态回退 H2 生产态：停 H3-v1 server（进程级），
  用 `scripts/libero_run_server.sh`（生产 venv）重启即可——已在 Stage10
  多次执行验证

## 5. 历史证据保护声明

本阶段全程只读：未覆盖/删除任何历史账本、日志、wheel、源码快照；
未重新编译；未启动新评测；生产 wheel 未触碰。
