# PI0.5 / CoreX 项目目录结构说明（最终整理版）

整理时间：2026-10-14 ｜ 原则：只移动无引用的散落文件；git 仓库、模型权重、
冻结清单引用的上游源码包、`results/`/`release/` 等已冻结证据目录一律不动。

## 顶层结构

```
han_afp/
├── README.md                     # 项目总入口（交付状态、三层链路、成果汇总）
├── README_pi05_runner.md         # PyTorch 容器路径部署手册（README.md 相对链接引用，保留在根目录）
├── PROJECT_DIRECTORY_STRUCTURE.md# 本文件
│
├── ApxInf-main/                  # ApxInf 完整源码工作树（pristine ab498b08 + 项目适配）
├── ApxInf-main.zip               # 上游 pristine 源码包（Stage11A 冻结清单引用，位置冻结）
├── ApxInf_PI05_Original_Inference_Source.zip  # 原始推理源码包（同上，位置冻结）
│
├── release/pi05_mrcv100_corex/   # Gitee 仓库（main=e4a380c，Tag pi05-corex-h3v1-final-20261014）
│                                 #   含 docs/env/patches/results/scripts，150 个跟踪文件
├── results/                      # 全部实验结果（20,472 文件；三版本500轮账本、Benchmark、隔离stray输入）
├── docs/                         # 工作区技术文档（19 篇）
├── scripts/                      # 评测/看门狗/报告脚本（73 个）
├── corex_smoke/                  # CoreX 冒烟测试（.cu 源码与二进制）
├── backup/                       # stage9 推送前快照 tar（730M，2026-09-30）
│
├── pi05_model/                   # PI0.5 模型目录（config/tokenizer/norm_stats + 13.5G 权重）
├── model.safetensors             # lerobot 栈权重（7.3G；权重文件位置冻结，不做移动）
│
├── logs/                         # 【本次整理新建】根目录散落日志归集
│   ├── finalize500_daemon.log
│   ├── stage10_watch.log
│   └── MUJOCO_LOG.TXT
│
└── deliverables/                 # 【本次整理新建】对外交付物与最终核验证据
    ├── PI05_ApxInf_CoreX_FINAL_PI_DELIVERY.zip        # PI 最终交付包（2026-10-14 10:49）
    ├── PI05_CoreX_H3_WeeklyReport_Closeout_Evidence.zip
    ├── Stage11A_H3V1_Freeze_WarmStart_Audit.zip
    ├── PI05_CoreX_FINAL_ARCHIVE_VERIFY.zip            # 最终归档核验证据包（最新）
    └── FINAL_ARCHIVE_VERIFY_20261014/                 # 核验证据原始文件（PASS/FAIL表等）
```

## 工作区之外的相关资产

| 位置 | 内容 |
|---|---|
| `/home/as/AsTestLog/backup/PI05_ApxInf_MRCV100_CoreX_FULL_ARCHIVE_20261014.tar.gz` | 1.05 GiB 完整工程归档（33,110 条目，已验证） |
| `/home/as/AsTestLog/backup/closeout_20261014_snapshot/` | 关账时点工作区快照 |
| `/home/as/AsTestLog/backup/closeout_20261014_quarantine/` | 隔离区（buildws target 等，约 210M） |
| `/home/as/AsTestLog/pipeline_0120+..._pytorch/` | 原始 PyTorch 训练 checkpoint（6.5G） |

## 本次整理变更记录（2026-10-14）

| 动作 | 说明 |
|---|---|
| `finalize500_daemon.log` `stage10_watch.log` `MUJOCO_LOG.TXT` → `logs/` | 散落日志归集；无活跃脚本读取这些既有日志文件 |
| 4 个交付 zip + `FINAL_ARCHIVE_VERIFY_20261014/` → `deliverables/` | 交付物集中；无文档/脚本按根路径引用这些 zip |
| 其余一律未动 | git 仓库、权重、`ApxInf-main*.zip`（冻结清单引用）、`results/`、`backup/` 均保持原位 |

## 不变量（后续维护须遵守）

- 不移动/重命名/删除：`model.safetensors`、`pi05_model/`、`ApxInf-main.zip`、
  `ApxInf_PI05_Original_Inference_Source.zip`、`release/`、`results/`、`backup/`；
- `release/pi05_mrcv100_corex` 的发布历史不可改写（禁 force push）；
- 1.05 GiB 归档为 2026-10-14 10:46 时点快照，其后的修订（README 表述、本整理）
  以 `deliverables/PI05_CoreX_FINAL_ARCHIVE_VERIFY.zip` 及工作区现行文件为准。
