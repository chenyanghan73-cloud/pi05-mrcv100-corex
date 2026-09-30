# BACKUP GATE — PHASE A 完成记录（runbook `corex (3).txt` §11）

执行时间：2026-09-29 10:43–10:49

| Gate 项 | 状态 | 凭据 |
|---|---|---|
| Stage8 历史证据已整理 | **PASS** | `STAGE8_EVIDENCE_INDEX.md`（16 类证据 + 文件清单 + API 签名 + 命令 + 数字 + 阈值） |
| 所有潜在修改源码已备份 | **PASS** | `backup_baseline/source/` 18 文件（8 个被跟踪源文件 + 8 个 `.stage8.bak` + 2 个 example），`cp --parents` 保路径 |
| baseline wheel 已备份 | **PASS** | `backup_baseline/wheel/apxinf_py.cpython-312-aarch64-linux-gnu.so`（sha256=356f654b…；磁盘无 .whl，maturin develop 直装 .so；venv == target/release 同一构建）+ dist-info + pip_freeze |
| fixed input 已冻结 | **PASS** | `results/perf_fair_compare/fixed_input/fixed_inputs_h10_t10.npz`（sha256=84fa1646…，size=1509152） |
| baseline golden 已冻结 | **PASS** | `results/perf_fair_compare/baseline_output_h10_t10.npz`（sha256=eee4f780…）+ `mrc_v100_baseline_h10_t10.json`（sha256=b54c3559…） |
| SHA256 已保存 | **PASS** | `hashes/sha256.txt`（全部备份文件）+ `hashes/baseline_run_artifacts.sha256` |
| restore_baseline.sh 已建立 | **PASS** | `restore_baseline.sh`；dry-run 路径核对通过；实跑恢复测试 **ALL VERIFIED**（10 源文件 + wheel .so 逐项 sha256 匹配） |

附加保障：
- pristine 全量源码 tar：`backup_baseline/pre_optimization_src_20260922_224112.tar.gz`（sha256=515f2d6f…）
- 环境冻结：`PHASE_A_environment.txt`（date/uname/rustc 1.98.1/cargo 1.98.1/Python 3.12.13/CoreX 4.4.0/ixsmi）
- 恢复脚本规则合规：不删未知文件、无 `git reset --hard`、无 `rm -rf`，仅逐文件 `cp` + sha256 校验

## 结论

```
[PASS] Stage8历史证据已整理
[PASS] 所有潜在修改源码已备份
[PASS] baseline wheel 已备份
[PASS] fixed input 已冻结
[PASS] baseline golden 已冻结
[PASS] SHA256 已保存
[PASS] restore_baseline.sh 已建立

==> ENTER H2 REBUILD  (Restore Point A = results/corex_stage8_rebuild/backup_baseline)
```
