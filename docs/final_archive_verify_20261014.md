# 最终归档核验（2026-10-14）

PI 审核最终交付包后执行的归档核验，**14/14 项全部通过**（其中权重备份项经
确认按本机留存方案关闭）。全程只读核验 + 指定文档修订：无新优化、无重新
测速、无工程清理、无 force push、无历史改写、无破坏性删除。

## 1. 完整工程归档核验 — PASS

| 项 | 结果 |
|---|---|
| 归档 | `/home/as/AsTestLog/backup/PI05_ApxInf_MRCV100_CoreX_FULL_ARCHIVE_20261014.tar.gz`（1,121,217,565 B ≈ 1.05 GiB） |
| SHA256 | `3225316d8947865542e0a39d4d5f24a836f69ec2f2ba032a5e148e5ddf079cf8` |
| 完整性 | `gzip -t` OK；独立临时目录完整解压 exit=0（2.2 GiB） |
| 条目数 | 33,110（精确一致） |
| 恢复抽查 | H3-v1 补丁链（h2.patch `3567a020…` / h3.patch `58d75450…`）、正式500轮推理 `.so`（`cf5adaa5…`，与 Stage11A 冻结清单一致）、三版本 500 轮账本（各 500 行）、四变体 Benchmark —— 恢复副本与原件 sha256 全部 MATCH |

附注：归档内 `build_out/*.whl` 为 22 字节占位文件，正式 500 轮实际推理 wheel
以 `venv_eval` 内 `.so` 为准（已核验）。

## 2. 模型权重备份 — PASS（已确认关闭）

- 两份权重本机原位完好，sha256 与 Stage11A 冻结清单一致：
  - `pi05_model/model.safetensors`（13.5 GiB）`21b87117…`
  - `model.safetensors`（7.3 GiB，lerobot 栈）`f5edb2a0…`
- 初核如实报告无异机/异地副本；**2026-10-14 经确认"本机有就好"**，按本机
  留存方案关闭。可用存储报告（/backup 46G、/data 31G，同机异盘）留存于
  证据包备查。

## 3. Gitee 核验 — PASS（核验时点）

- 核验时点远端 main = `e4a380c`，Tag `pi05-corex-h3v1-final-20261014`
  （annotated `82874fb…` → `e4a380c`），本地与远端一致；`git fsck --full`
  无损坏，工作区干净；
- H3-v1 可按文档恢复：上游 pristine `ab498b08`（实体在 1.05 GiB 归档内）
  \+ 本仓库跟踪的 `h2.patch` + `h3.patch`（+sentencepiece feature 补充，
  见 `docs/stage11a_h3v1_freeze_manifest.md` §1）。
- 静态完整性检查（09-29 / 09-30 / 10-09 / 10-13 四批）均早于 10-14 10:40
  最终推送，时序合规。
- **本次提交（本文档）为核验后的文档同步，不影响已冻结的代码与结果。**

## 4. 文档修订（2026-10-14）

- 工作区 `results/stage_closeout/README_FINAL.md`（两份）：修正"接口开销
  实测 <1.5ms"的不严谨表述——L0/L1/L2 三层输入路径不同，L1−L0、L2−L1
  不能直接相减得到精确接口开销，层间差值 ≤1.5ms 仅表明开销处于噪声量级；
- 本仓库 `docs/stage10_h3v1_formal500_final.md` §5 同步加注同一说明。

## 5. 工作区目录整理（2026-10-14）

散落日志归入 `logs/`，交付 zip 与核验证据归入 `deliverables/`，新增
`PROJECT_DIRECTORY_STRUCTURE.md` 记录最终布局与维护不变量；git 仓库、
模型权重、冻结清单引用的上游源码包、`results/`、`backup/` 均未移动。

## 证据包

完整核验日志、Gitee `ls-remote` 实际输出、仓库文件清单、归档 33,110 条目
清单、权重状态报告与 PASS/FAIL 总表已收录于本仓库
`docs/final_archive_verify_20261014/`（2026-10-14 全量同步入库，
同步记录见其中 `08_gitee_full_sync_20261014.md`）；打包版另存于工作区
`deliverables/PI05_CoreX_FINAL_ARCHIVE_VERIFY.zip`（约 240 KB），
内容以仓库内文本版为准。项目工作区最终目录结构与维护不变量另见
`docs/project_directory_structure.md`。
