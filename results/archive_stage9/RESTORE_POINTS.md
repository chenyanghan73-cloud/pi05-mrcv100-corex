# RESTORE POINTS — 截至 Stage9 归档

## 总览

| 恢复点 | 身份 | 路径（工作目录） | 状态 |
|---|---|---|---|
| **Restore Point A** | Baseline（OFF） | `results/corex_stage8_rebuild/backup_baseline/` | 可用，恢复实测 VERIFIED |
| **Restore Point B（Stage8）/ RP0（Stage9）** | **H2 validated 生产态（当前生效）** | `results/corex_stage8_rebuild/h2/`（Stage8）/ `results/corex_stage9_h3v2/restore_points/rp0_h2/`（Stage9 自包含 bundle） | 可用，RP0 恢复实测 VERIFIED |
| H3-v1 | INVALID 实验存档 | `results/corex_stage8_rebuild/h2h3/` | 封存（不得恢复为生产态） |
| H3-v2 V2-B | INVALID 实验存档 | `results/corex_stage9_h3v2/04_build/v2b/` | 封存（不得恢复为生产态） |

## 各恢复点明细

### 1. Restore Point A = Baseline

```text
path            : results/corex_stage8_rebuild/backup_baseline/
source          : 18 个源文件（pristine，含 tar 与 manifest）
wheel/.so hash  : 356f654b702ab8a466ce35b36820844c2cec5bf20b7473ab26dc247e575cbd4f（maturin develop 直装 .so；磁盘无 .whl）
golden          : results/perf_fair_compare/baseline_output_h10_t10.npz
fixed input     : results/perf_fair_compare/fixed_input/fixed_inputs_h10_t10.npz
restore script  : results/corex_stage8_rebuild/restore_baseline.sh（支持 --dry-run）
validation      : 恢复实测 VERIFIED（Stage8 BACKUP_GATE 7/7 PASS）
```

### 2. Restore Point B / RP0 = H2 validated production state（当前生效）

```text
path            : results/corex_stage8_rebuild/h2/            （Stage8 版：patch + wheel，.so sha 714c8811ed3f84782304959990f6f66c204db9d74d37de042908dbf18cc34727）
                  results/corex_stage9_h3v2/restore_points/rp0_h2/（Stage9 版：13 源文件 + wheel，自包含）
source hash     : rp0_h2/live_tree.sha256（attention.rs = 490a765c…）
wheel/.so hash  : edca65afbe74be9b30276ecec7ff5788b43ccc5b3790a1529a95540f81550b3b
patch           : results/corex_stage8_rebuild/h2/source_diff/h2.patch
golden          : results/perf_fair_compare/h2_output_h10_t10.npz（H2 golden）
fixed input     : results/perf_fair_compare/fixed_input/fixed_inputs_h10_t10.npz
restore script  : results/corex_stage9_h3v2/restore_points/restore_rp0_h2.sh（DRY_RUN=1 可预演）
validation      : RP0 RESTORE COMPLETE（sha256 全校验）
                  + 恢复后 H2 sanity bit_exact=True（post_restore_h2_sanity.json）
                  + 本归档轮重新核验 live_tree.sha256 全通过
运行时开关      : APXINF_COREX_STATIC_ATTN=1 → 强制全 static attention（bitwise 还原 baseline）
```

### 3. H3-v1 = invalid experimental archive

```text
path            : results/corex_stage8_rebuild/h2h3/
wheel/.so hash  : 40cec11bb25c3316dd0cf5739dc9e6b9c1276365c41a30b63a542e921108fdc8
patch           : results/corex_stage8_rebuild/h2h3/source_diff/h3.patch（3 文件，198 行）
validation      : correctness FAIL（0.0283 > 0.01）→ INVALID，只作调查记录
```

### 4. H3-v2 V2-B = invalid experimental archive

```text
path            : results/corex_stage9_h3v2/04_build/v2b/
wheel/.so hash  : 50896309c415a3d0c69de0015a7dc1973d9200ec5ab4d191915eeab249b4fc8b
patch           : results/corex_stage9_h3v2/03_h3v2_source/v2b/h3v2b.patch（326 行）
判别 build      : results/corex_stage9_h3v2/03_h3v2_source/v2b_debug/v2b_debug.diff（72 行）
validation      : kernel 级 PASS（1 ulp / 23×）但模型级 FAIL（0.0186 > 0.01）→ INVALID
                  kill-switch 独立进程 bitwise PASS（static 路径完好）
```

## 使用规则

- 生产态恢复一律走 RP0（`restore_rp0_h2.sh`）。
- H3-v1 / H3-v2 存档**仅供复查**（如需复跑其 wheel，先经用户授权，且不得覆盖 RP0）。
- 全部恢复点保持原样，本轮未修改、未覆盖。
