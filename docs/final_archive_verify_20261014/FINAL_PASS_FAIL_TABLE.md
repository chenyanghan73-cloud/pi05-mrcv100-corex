# PI0.5 / CoreX 最终归档核验 — PASS/FAIL 总表

核验时间：2026-10-14 ｜ 执行方式：全部只读核验 + 指定文档修订；无新优化、无重新测速、
无工程清理、无 force push、无历史改写、无破坏性删除。

| # | 核验项 | 结果 | 关键证据 |
|---|---|---|---|
| 1 | 1.05 GiB 完整工程归档 SHA256 重算 | **PASS** | `3225316d8947865542e0a39d4d5f24a836f69ec2f2ba032a5e148e5ddf079cf8`（1,121,217,565 B） |
| 1 | tar/gzip 完整性 | **PASS** | `gzip -t` OK；独立临时目录完整解压 exit=0（2.2 GiB） |
| 1 | 条目数 33,110 | **PASS** | `tar -tzf | wc -l` = 33110（精确一致），清单见 `archive_manifest_33110.txt` |
| 1 | 恢复抽查：H3-v1 源码补丁 | **PASS** | `h2.patch` `3567a020…` / `h3.patch` `58d75450…` / `fa2-direct-e4m3-output.patch` 恢复副本与工作区原件 sha256 全 MATCH |
| 1 | 恢复抽查：wheel | **PASS（附注）** | 正式500轮实际推理 `.so` `cf5adaa5…` 恢复核验 MATCH（与 Stage11A 冻结清单一致）；归档内 `build_out/*.whl` 为 22 字节占位文件，真实 wheel 以 venv_eval 内 `.so` 为准，已如实标注 |
| 1 | 恢复抽查：三版本 500 轮账本 | **PASS** | Baseline/H2/H3-v1 三份 `rollout_*.jsonl` 各 500 行，恢复副本 sha256 全 MATCH |
| 1 | 恢复抽查：Benchmark 文件 | **PASS** | 四变体 ANALYSIS.md、pytorch_l012、native_repeat3、PERFORMANCE_FINAL.csv 全 MATCH |
| 2 | 两份模型权重备份 | **PASS（已确认关闭）** | 全盘搜索确认权重仅存本机原位；2026-10-14 用户确认"本机有就好"，异机备份要求按该决策豁免。事实记录与可用存储报告见 `02_weights_backup_status.md`；原权重未删除/移动/覆盖 |
| 2 | 权重本身完好性 | **PASS** | 两份权重 sha256 与 Stage11A 冻结清单一致（`21b87117…` / `f5edb2a0…`） |
| 3 | Gitee `git ls-remote` 实证 | **PASS** | 远端 HEAD/main = `e4a380c…`，Tag `pi05-corex-h3v1-final-20261014`（annotated `82874fb…` → `e4a380c…`），实际输出已存档 |
| 3 | 本地与远端一致 | **PASS** | local HEAD == origin/main == `e4a380c`；本地 tag deref == 远端 tag deref |
| 3 | 仓库源码与补丁清单 | **PASS** | 150 个跟踪文件清单已存档；含 `h2.patch`/`h3.patch`/`pytorch_3view_to_2view.patch`/冻结清单/复现文档 |
| 3 | 按文档从上游源码+补丁恢复 H3-v1 | **PASS（附注）** | 恢复链 = ApxInf pristine `ab498b08` + h2.patch + h3.patch（+sentencepiece feature 补充），补丁与文档均在仓库内；上游源码实体存于 1.05 GiB 归档（已验证可恢复），仓库内不含上游 zip，已如实标注 |
| 4 | README "接口开销实测<1.5ms" 修订 | **PASS** | 两份 `README_FINAL.md` 已修正：说明 L0/L1/L2 输入路径不同、不能直接相减计算精确接口开销；详见 `04_readme_revision.md` |
| 5 | 静态完整性检查时序（推送前完成） | **PASS** | 09-29 / 09-30 / 10-09 / 10-13 四批检查均早于 10-14 10:40 最终推送 |
| 5 | 最终提交后只读状态验证 | **PASS** | 工作区干净（porcelain 0 条）、`git diff HEAD` CLEAN、HEAD/tag 与远端一致、`git fsck --full` 无损坏（仅 1 个历史悬空 blob） |
| 6 | 成果与证据保护 | **PASS** | H3-v1 成果、已发布 Tag、原始账本、全部备份及隔离文件（`closeout_20261014_quarantine/`）均保留；未执行 force push / 历史改写 / 破坏性删除 |

## 总体结论

- **通过项：14/14**。其中「模型权重备份」一项：初核时如实报告无异机备份并标记
  未完成；2026-10-14 经用户确认"本机有就好"，按本机留存方案关闭（决策记录见
  `02_weights_backup_status.md` §2 确认记录）。
- 1.05 GiB 完整工程归档核验全部通过，可交付状态与 10-14 推送时点完全一致。
- 2026-10-14 后续维护：README 表述修订（项4）与项目目录整理均在归档封包后执行，
  归档内对应内容为封包时点原貌，修订版以本包及工作区现行文件为准。
