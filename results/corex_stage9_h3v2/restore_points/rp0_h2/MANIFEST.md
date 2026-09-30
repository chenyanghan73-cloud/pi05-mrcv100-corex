# RP0_H2_VALIDATED — Stage9 Restore Point 0 (runbook §8)

Created: 2026-09-29 19:53 CST, after the Stage8-rebuild H2 state was re-verified
(baseline recheck task: baseline 626.46 ms / H2 sanity 329.17 ms PASS, all sealed
artifact hashes intact — see results/baseline_official_shape_recheck/).

## Contents
| Item | Path (relative to restore_points/) |
|---|---|
| H2 source tree (13 files) | `rp0_h2/h2_source/` |
| H2 wheel binary (installed .so) | `rp0_h2/h2_binary/apxinf_py_h2.cpython-312-aarch64-linux-gnu.so` (sha256 edca65af…) |
| Live-tree hash manifest | `rp0_h2/live_tree.sha256` (repo-root relative, `sha256sum --check` ready) |
| Sealed data reference hashes | `rp0_h2/data_refs.sha256` (workspace-root relative) |
| Full backup hash manifest | `rp0_h2/backup_sha256sums.txt` (copy of 00_backup/SHA256SUMS.txt) |
| H2 patch (sealed evidence copy) | `rp0_h2/h2.patch` |
| Environment record | `rp0_h2/environment.txt` |

## What this restore point represents
- H2 = ON (MQA → cuBLAS route in `mqa_bf16`/`mqa_bf16` callers; attention.rs = 490a765c…)
- H3 = OFF (no MHA adapter in cublas_adapter.cu = efe23b89…; no extern in ffi/cublas.rs = 13203cfd…)
- Installed wheel = H2 build edca65af… (Restore Point B v2)
- Verified references: H10/T10 L0 p50 329.17–329.37 ms PASS; H10/T49 336.82 ms PASS;
  Smoke10 PASS; Smoke50 49/50 observed (infra PASS)

## Restore procedure
```bash
DRY_RUN=1 bash results/corex_stage9_h3v2/restore_points/restore_rp0_h2.sh   # dry-run
bash results/corex_stage9_h3v2/restore_points/restore_rp0_h2.sh             # real restore
# post-restore sanity (H10/T10, expect ~329 ms, PASS):
#   LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64 \
#     ApxInf-main/ApxInf-main/.venv/bin/python scripts/h2_sanity_h10t10.py
```
The script restores ONLY the files Stage9 is allowed to touch (no git, no rm -rf;
`rm -f` only for the explicitly listed Stage9-created example file) and verifies
every restored artifact against `live_tree.sha256` / the fixed edca65af… wheel hash.
