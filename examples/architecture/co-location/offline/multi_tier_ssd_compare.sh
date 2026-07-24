#!/bin/bash
# =============================================================================
# Co-location (Monolithic) - Phase 4 two-SSD GC tail comparison
# =============================================================================
# Runs the SSD-GDS (mitigated) vs SSD-noGDS (unmitigated) comparison over the
# shared multi-tier workload trace (3 seeds, pooled). Writes a summary CSV/JSON
# to outputs/p4_ssd_compare. CPU-only (dummy predictor). Reproducible (fixed
# seeds, stable fixture). Produces the data the phase-4 dashboard and the
# pytest comparison assertion consume.
#
# The two SSD models being compared (experiment matrix's headline contrast):
#   SSD-GDS   : gc_op_factor=0.5 (rare GC) + gc_lognormal_sigma=0.5 (thin tail)
#               + gds_enabled=true (direct single-seg SSD->GPU load).
#   SSD-noGDS : gc_op_factor=0.05 (frequent GC) + gc_lognormal_sigma=2.0
#               (fat tail) + gds_enabled=false (two-seg gateway load).
#
# Mitigation knobs (P5.3): gc_op_factor = a (GC frequency), gc_lognormal_sigma
# = b (single-stall amplitude). Edit SSD_VARIANTS in p4_ssd_compare.py to
# rerun a different contrast point. The degradation-curve sweep across these
# knobs is in scripts/p4_degradation_sweep.py.
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_DISABLED=true
export VIDUR_DISABLE_WANDB=1
PYTHON_BIN="${PYTHON_BIN:-/e/code/llm_simulator/Frontier/.venv/Scripts/python.exe}"
SEEDS="${SEEDS:-1 2 3}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/outputs/p4_ssd_compare}"

"$PYTHON_BIN" "$REPO_ROOT/scripts/p4_ssd_compare.py" --seeds $SEEDS --out "$OUT_DIR"

echo
echo "=============================================================="
echo "  Phase 4 SSD comparison complete"
echo "  Summary:  $OUT_DIR/ssd_compare_summary.csv"
echo "  Pooled:   $OUT_DIR/ssd_compare_pooled_request_metrics.csv"
echo "  Dashboard: $REPO_ROOT/docs/multi_tier_phase4_comparison.html"
echo "=============================================================="
