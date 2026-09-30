#!/usr/bin/env bash
# Stage9 RP0 — restore_rp0_h2.sh: restore the validated H2 official state.
# Bundle: results/corex_stage9_h3v2/restore_points/rp0_h2/ (self-contained).
#
# Restores EXACTLY the files Stage9 is allowed to touch (no git, no rm -rf):
#   - 13 H2 source files (original tree structure)
#   - installed wheel .so (H2, sha256 edca65af...)
#   - removes Stage9-created files (explicit list) when present
# All restored artifacts are verified against the recorded SHA256.
#
# Usage:
#   bash restore_rp0_h2.sh            # real restore (with hash verification)
#   DRY_RUN=1 bash restore_rp0_h2.sh  # print planned actions only
set -euo pipefail

RP0="$(cd "$(dirname "$0")" && pwd)/rp0_h2"
WS=/home/as/AsTestLog/han_afp
REPO=$WS/ApxInf-main/ApxInf-main
VENV_SO=$REPO/.venv/lib/python3.12/site-packages/apxinf_py/apxinf_py.cpython-312-aarch64-linux-gnu.so
DRY="${DRY_RUN:-0}"

SRC_FILES=(
  crates/apxinf-cuda/adapters/cublas_adapter.cu
  crates/apxinf-cuda/src/kernels/attention.rs
  crates/apxinf-cuda/src/ffi/cublas.rs
  crates/apxinf-cuda/src/ffi/custom.rs
  crates/apxinf-cuda/src/cublas.rs
  crates/apxinf-cuda/kernels/custom/attention.cuh
  crates/apxinf-cuda/kernels/custom/reduction.cuh
  crates/apxinf-cuda/build.rs
  crates/apxinf-cuda/Cargo.toml
  crates/apxinf-model/Cargo.toml
  crates/apxinf-model/examples/pi05_stage8_attn_bench.rs
  crates/apxinf-model/examples/pi05_stage8_profile.rs
  crates/apxinf-py/Cargo.toml
)

# Files that Stage9 itself may create (removed on restore; explicit, no rm -rf)
STAGE9_CREATED=(
  crates/apxinf-model/examples/pi05_stage9_mha_probe.rs
)

fail() { echo "[RP0-FAIL] $*"; exit 1; }

echo "============================================================"
echo "STAGE9 RP0 RESTORE — validated H2 state  ($(date))"
echo "mode: $([ "$DRY" = 1 ] && echo DRY-RUN || echo REAL)"
echo "============================================================"

if [ "$DRY" = 1 ]; then
  echo "[dry-run] would restore ${#SRC_FILES[@]} source files:"
  for f in "${SRC_FILES[@]}"; do
    test -f "$RP0/h2_source/$f" || fail "bundle missing $f"
    echo "  cp $RP0/h2_source/$f -> $REPO/$f"
  done
  echo "[dry-run] would restore wheel: cp $RP0/h2_binary/apxinf_py_h2.cpython-312-aarch64-linux-gnu.so -> $VENV_SO"
  echo "[dry-run] would remove Stage9-created files if present:"
  for f in "${STAGE9_CREATED[@]}"; do echo "  rm -f $REPO/$f"; done
  echo "[dry-run] would then verify all sha256 against rp0_h2/SHA256SUMS.txt"
  echo "[dry-run] OK — bundle complete, plan printed, nothing modified."
  exit 0
fi

# 1) source files
for f in "${SRC_FILES[@]}"; do
  test -f "$RP0/h2_source/$f" || fail "bundle missing $f"
  cp "$RP0/h2_source/$f" "$REPO/$f"
  echo "[restore] $f"
done

# 2) wheel binary
test -f "$RP0/h2_binary/apxinf_py_h2.cpython-312-aarch64-linux-gnu.so" || fail "bundle missing wheel .so"
cp "$RP0/h2_binary/apxinf_py_h2.cpython-312-aarch64-linux-gnu.so" "$VENV_SO"
echo "[restore] venv apxinf_py .so"

# 3) Stage9-created files (explicit list only)
for f in "${STAGE9_CREATED[@]}"; do
  if [ -f "$REPO/$f" ]; then rm -f "$REPO/$f"; echo "[restore] removed Stage9 file $f"; fi
done

# 4) hash verification (live tree vs bundle manifest)
( cd "$REPO" && sha256sum --check "$RP0/live_tree.sha256" ) || fail "live tree hash verification"
( cd "$WS" && sha256sum --check "$RP0/data_refs.sha256" ) || fail "sealed data reference hash verification"
sha256sum "$VENV_SO" | awk '{print $1}' | grep -q '^edca65afbe74be9b30276ecec7ff5788b43ccc5b3790a1529a95540f81550b3b$' \
  || fail "installed .so is not the H2 wheel"

echo "============================================================"
echo "RP0 RESTORE COMPLETE — live tree == validated H2 state"
echo "============================================================"
