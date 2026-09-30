#!/usr/bin/env bash
# Restore Point A — baseline source + baseline wheel
# Runbook: /home/as/桌面/corex (3).txt §10, §27
#
# Usage:
#   ./restore_baseline.sh --dry-run   # print actions only (safe)
#   ./restore_baseline.sh             # actually restore
#
# Rules (runbook §10): restores ONLY the specific backed-up files listed
# below by plain `cp`; never deletes unknown files; no `git reset --hard`;
# no `rm -rf`. Every restore is followed by a sha256 verification.
set -euo pipefail

DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
ROOT=/home/as/AsTestLog/han_afp
REPO=$ROOT/ApxInf-main/ApxInf-main
RB=$ROOT/results/corex_stage8_rebuild
BK=$RB/backup_baseline
VENV_SP="$REPO/.venv/lib/python3.12/site-packages"

run() { if [ "$DRY" -eq 1 ]; then echo "[dry-run] $*"; else "$@"; fi; }

echo "== restore_baseline.sh (Restore Point A) dry_run=$DRY =="

# ── 1) restore baseline source files (verbatim from PHASE A backup) ─
SRC_FILES=(
  crates/apxinf-model/Cargo.toml
  crates/apxinf-cuda/src/cublas.rs
  crates/apxinf-cuda/src/kernels/gemm/bf16.rs
  crates/apxinf-cuda/src/kernels/gemm/providers/mod.rs
  crates/apxinf-cuda/src/kernels/attention.rs
  crates/apxinf-cuda/src/tuning/db.rs
  crates/apxinf-cuda/src/ffi/cublas.rs
  crates/apxinf-cuda/adapters/cublas_adapter.cu
  crates/apxinf-model/examples/pi05_stage8_attn_bench.rs
  crates/apxinf-model/examples/pi05_stage8_profile.rs
)
for f in "${SRC_FILES[@]}"; do
  test -f "$BK/source/$f" || { echo "BACKUP MISSING: $BK/source/$f"; exit 1; }
  run cp "$BK/source/$f" "$REPO/$f"
  echo "  restore $f"
done

# ── 2) restore baseline wheel (installed .so) ──────────────────────
SO=apxinf_py.cpython-312-aarch64-linux-gnu.so
test -f "$BK/wheel/$SO" || { echo "BACKUP MISSING: $BK/wheel/$SO"; exit 1; }
run cp "$BK/wheel/$SO" "$VENV_SP/apxinf_py/$SO"
echo "  restore venv site-packages/apxinf_py/$SO"

# ── 3) verify restored state against recorded hashes ───────────────
if [ "$DRY" -eq 1 ]; then
  echo "[dry-run] verification skipped (nothing restored)"
else
  cd "$REPO"
  fail=0
  for f in "${SRC_FILES[@]}"; do
    want=$(sha256sum "$BK/source/$f" | cut -d' ' -f1)
    got=$(sha256sum "$f" | cut -d' ' -f1)
    if [ "$want" = "$got" ]; then echo "  VERIFIED $f"; else echo "  MISMATCH $f"; fail=1; fi
  done
  want=$(sha256sum "$BK/wheel/$SO" | cut -d' ' -f1)
  got=$(sha256sum "$VENV_SP/apxinf_py/$SO" | cut -d' ' -f1)
  if [ "$want" = "$got" ]; then echo "  VERIFIED wheel .so"; else echo "  MISMATCH wheel .so"; fail=1; fi
  if [ "$fail" -ne 0 ]; then echo "RESTORE VERIFICATION FAILED"; exit 1; fi
  echo "RESTORE POINT A VERIFIED (all sha256 match backup_baseline)"
  echo "NOTE: if a rebuild is desired instead of the saved wheel:"
  echo "  cd $REPO/crates/apxinf-py && VIRTUAL_ENV=$REPO/.venv PATH=\$REPO/.venv/bin:\$PATH \\"
  echo "  RUSTFLAGS='-L /usr/local/corex-4.4.0/lib64' LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64 \\"
  echo "  maturin develop --release --features extension-module,cuda,corex"
fi
