#!/bin/bash
# =============================================================================
# Numerical acceptance preflight (no Ascend cluster required)
# =============================================================================
# Checks the local Python environment needed to run the DeepSeek-V3 x Ascend
# 950PR numerical end-to-end acceptance: python, frontier import, dependencies,
# writable outputs dir.
# =============================================================================

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
failures=0

echo "[preflight] repo root: $REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[FAIL] $PYTHON_BIN not found (set PYTHON_BIN)"
  exit 1
fi

if ! PYTHONPATH="$REPO_ROOT" "$PYTHON_BIN" -c \
  "import numpy, pandas, scipy, sklearn, plotly, fasteners, ddsketch; import frontier; print('deps OK')" \
  >/dev/null 2>&1; then
  echo "[FAIL] frontier/dependencies import failed (numpy/pandas/scipy/sklearn/plotly/fasteners/ddsketch)"
  failures=$((failures + 1))
else
  echo "[OK] frontier + dependencies importable"
fi

if ! PYTHONPATH="$REPO_ROOT" "$PYTHON_BIN" -c \
  "from frontier.config.device_sku_config import BaseDeviceSKUConfig; d=BaseDeviceSKUConfig.create_from_type_string('ascend_950pr'); assert d.fp8_tflops==1000; print('ascend_950pr SKU OK')" \
  >/dev/null 2>&1; then
  echo "[FAIL] ascend_950pr device SKU not registered"
  failures=$((failures + 1))
else
  echo "[OK] ascend_950pr device SKU registered"
fi

mkdir -p "$REPO_ROOT/outputs"
if [ ! -w "$REPO_ROOT/outputs" ]; then
  echo "[FAIL] $REPO_ROOT/outputs is not writable"
  failures=$((failures + 1))
else
  echo "[OK] outputs dir writable"
fi

if [ "$failures" -gt 0 ]; then
  echo "[preflight] FAILED with $failures error(s)"
  exit 1
fi
echo "[preflight] PASSED"
