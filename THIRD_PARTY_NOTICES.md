# Third-Party Notices

本仓库的发布内容以**报告、benchmark 脚本、结果 JSON、patch 说明**为主，
**不包含**任何第三方项目的源码本体、模型权重或二进制产物。

**Third-party components retain their original licenses.**

## 组件清单

| 组件 | 在本项目中的角色 | 来源 / 版本 | 许可证状态 |
|---|---|---|---|
| ApxInf | Rust 推理框架（本项目为其新增 CoreX 后端适配；适配改动说明见 `patches/corex_adaptation_notes.md`，不含其源码本体） | 上游源码包 ApxInf-main（Apache-2.0） | Apache License 2.0 |
| LeRobot | PyTorch reference 路径（`PI05Policy`，仅在容器内作为 benchmark 对照运行，本仓库不含其源码） | lerobot 0.4.4（pip 包，dist-info License: Apache-2.0） | Apache License 2.0 |
| PyTorch（CoreX 构建） | PyTorch 路径运行时 | torch 2.7.1+corex.4.4.0 | 遵循 PyTorch 官方许可（BSD-style，以其随附声明为准） |
| transformers / numpy | PyTorch 路径依赖 | 4.53.3 / 1.26.2 | 遵循各自官方许可（Apache-2.0 / BSD-3-Clause） |
| CoreX SDK 4.4.0 | Iluvatar CUDA 兼容运行时 / 编译器（clang++ -x ivcore） | 随硬件提供 | 厂商 SDK，按其随附条款使用 |
| PI0.5 checkpoint（`pi05_libero_base`） | 被测模型权重（**不在本仓库**，使用者自行准备） | 使用者自备（≈14.4 GB fp32 safetensors + tokenizer + norm_stats） | 使用者需自行遵守 checkpoint 原始发布方的许可与使用条款（含 PaliGemma / Gemma 组件的相关条款） |

## 本仓库原创内容

技术报告、`scripts/` 下的 benchmark 脚本、`patches/` 说明与 diff、`results/`
结果文件、`env/` 环境记录等为本项目产出，与上述 Apache-2.0 上游配套发布
（见 `LICENSE`）。其中 `patches/pytorch_3view_to_2view.patch` 是本项目自有
脚本之间的 diff，不涉及第三方源码。
