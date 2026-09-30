# ARCHIVE SUMMARY — Stage9 归档（2026-09-30）

## 本轮目标（runbook corex (2).txt）

把 PI0.5 / ApxInf / MRC-V100 / CoreX 项目截至 Stage9 的全部有效工作：
**归档、备份、核验，并安全提交到现有 Gitee 仓库**。完成后立即停止
（未进入 Stage10，未修改 H2/H3，未运行新的 500 episodes）。

## 当前正式状态（归档时点）

```text
H2 = ON    H3 = OFF
Formal best = H2（H10/T10 329.37 ms，correctness PASS 0.0039）
H3-v1 / H3-v2 = INVALID（0.0283 / 0.0185546875 > 0.01）
生产树核验 = RP0 live_tree.sha256 全通过 + wheel edca65af… + H2 bitwise sanity PASS
```

## 本目录文件

| 文件 | 内容 |
|---|---|
| `PROJECT_STATE.md` | 当前正式生产状态 + 下一步方向 |
| `PERFORMANCE_SUMMARY.md` | 全部变体性能历史总表（§十一） |
| `CORRECTNESS_SUMMARY.md` | 正式 correctness + H3-v1/v2 失败与根因（§七/§八/§九） |
| `LIBERO_SUMMARY.md` | Baseline500 90.20% + H2 Smoke10/50 + T49（§六） |
| `RESTORE_POINTS.md` | 4 个恢复点完整索引（§十三） |
| `STAGE8_STAGE9_TIMELINE.md` | 两阶段工作编年（§五） |
| `GIT_STATE_BEFORE.TXT` | Git 操作前审计（§三） |
| `GIT_STATE_AFTER.TXT` | 提交/推送后审计（§二十三） |
| `FILE_MANIFEST.txt` | 本次提交到 Gitee 的文件清单（§十四） |
| `SHA256SUMS.txt` | 本次提交文件的 sha256（§十四） |
| `SECRET_SCAN_REPORT.txt` | 提交前安全扫描（§十七） |
| `FINAL_ARCHIVE_REPORT.md` | 终态报告（§二十五） |
| `git_state_release_repo.txt` / `git_release_repo_files.txt` / `dir_listing.txt` / `hash_check*.txt` | 审计过程原始输出（辅助） |

## 原始结果位置（未移动、未修改）

```text
results/perf_fair_compare/          # Baseline/H2/H2+H3 正式 H10/T10 benchmark + golden + 固定输入
results/corex_stage8_rebuild/       # Stage8 全部（Restore Point A/B、H3-v1 INVALID、证据索引）
results/corex_stage9_h3v2/          # Stage9 全部（H3-v2 证据、microprobe、build、correctness、RP0）
results/corex_h2_real_validation/   # H2 真实 T49 correctness/性能 + revalidation
results/libero_h2_smoke10/          # H2 Smoke10
results/libero_h2_smoke50/          # H2 Smoke50
results/libero_eval/                # Baseline 正式 500 episodes（rollout + summary + integrity）
docs/                               # 全部技术文档（Stage8 报告、Stage9 记录、公平对比）
```

## Gitee 仓库

```text
release/pi05_mrcv100_corex
origin : git@gitee.com:han-cheengyang/pi05-mrcv100-corex.git
branch : main
归档前 HEAD : e0278614fef3fb09f5168f2d1f5d45d90b42b438（2026-09-29 09:44）
```

本轮提交内容原则（§十九）：Stage8/Stage9 文档、本归档目录、Stage9 关键分析
JSON/patch/脚本/正确性 JSON、H2 正式 summary/T49/Smoke gate summary；
大型二进制（216 个 tensor dump、wheel/.so、14.5GB 模型、venv、缓存）不入库，
仅以 manifest+sha256+本机备份保全。
