#!/usr/bin/env bash
# ============================================================================
# Chongming-1 (CM1-DUV) — Master Reproducibility & Gate Runner (V-0 .. V-5)
# Charter v0.1.0 — Native Apple Silicon (darwin-arm64, zero Docker)
#
# Usage:
#   scripts/run_all_gates.sh --smoke    # Wave 2A EDA infra smoke verification
#   scripts/run_all_gates.sh --verify   # Fast (<60s) pre-freeze smoke + unit + ledger parity
#   scripts/run_all_gates.sh --full     # Full end-to-end V-0..V-5 gates (LVT 650ps)
# ============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMBA_NUM_THREADS=1
export PATH="$REPO_ROOT/.eda_tools/oss-cad-suite/bin:$REPO_ROOT/.eda_tools/bin:$PATH"

PY_EDA="$REPO_ROOT/.eda_tools/mamba_eda/bin/python"
PY_TORCH="/Users/nelsonpence/py/conda/bin/python3"
MODE="${1:---verify}"

echo "========================================================================"
echo " Chongming-1 (CM1-DUV) Gate Runner | mode=$MODE | host=$(uname -m)"
echo "========================================================================"

echo "[Gate V-1a/b] Preparing ASAP7 merged NLDM Liberty & verifying PDK parity..."
"$PY_EDA" eda/scripts/prep_asap7_lib.py

if [[ "$MODE" == "--smoke" ]]; then
    echo "[Wave 2A Smoke] Running full ASAP7 synthesis -> SPEF -> Gate VCD -> OpenSTA -> EQY on smoke_mac16..."
    "$PY_EDA" eda/scripts/run_full_eda.py --smoke --cycles 256
    echo "[Wave 2A Smoke] ALL INFRASTRUCTURE CHECKS PASSED."
    exit 0
fi

if [[ "$MODE" == "--verify" ]]; then
    echo "[Pre-Freeze Verify] Running physics unit tests (0 skips)..."
    "$PY_EDA" -m pytest -q tests/test_physics.py
    echo "[Pre-Freeze Verify] Running PyTorch bit-exact workload tests (0 skips)..."
    "$PY_TORCH" -m pytest -q tests/test_workloads.py
    echo "[Pre-Freeze Verify] Running sealed post-EDA PPA aggregator & system workload co-sim..."
    "$PY_EDA" -m src.physics.ppa_aggregator --mode post_eda_sealed
    "$PY_TORCH" -m src.workloads.system_workload_cosim
    if [[ -f src/viz/gen_chiplet_gds.py ]]; then
        echo "[Pre-Freeze Verify] Regenerating hierarchical GDSII & klayout/gdstk DRC audit..."
        "$PY_EDA" -m src.viz.gen_chiplet_gds
    fi
    if [[ -f src/viz/gen_pub_figures.py ]]; then
        echo "[Pre-Freeze Verify] Regenerating Nature-grade publication figures from sealed ledgers..."
        "$PY_EDA" -m src.viz.gen_pub_figures
    fi
    echo "[Pre-Freeze Verify] ALL VERIFICATION CHECKS PASSED."
    exit 0
fi

if [[ "$MODE" == "--full" ]]; then
    echo "[Gate V-2a] Running Verilator 5.055 + cocotb bit-exact verification (122,400 vectors)..."
    "$PY_EDA" verif/core/run_core_sim.py
    "$PY_EDA" verif/fabric/run_fabric_cocotb.py
    "$PY_EDA" verif/fabric/run_tile_top_cocotb.py

    echo "[Gate V-3] Running SymbiYosys formal proofs (8/8 SBY)..."
    "$PY_EDA" verif/core/formal/run_core_formal.py
    "$PY_EDA" verif/fabric/run_fabric_formal.py

    echo "[Gate V-1c/V-2b/V-4a] Running full 9-module ASAP7 LVT EDA suite + EQY LEC..."
    STIM_ARG=()
    if [[ -f artifacts/workloads/vcd_vectors.npz ]]; then
        STIM_ARG=(--stim-npz artifacts/workloads/vcd_vectors.npz)
    fi
    "$PY_EDA" eda/scripts/run_full_eda.py --suite --skip-eqy --vt LVT --nominal-ps 650 --pareto 500,600,650,750,1000 --jobs 6 "${STIM_ARG[@]}"
    "$PY_EDA" eda/scripts/run_eqy_suite.py --vt LVT --nominal-ps 650 -j 4

    echo "[Gate V-1e/V-4b] Running Layer 1 physics, 3D thermal & workload tests..."
    "$PY_EDA" -m pytest -q tests/test_physics.py
    "$PY_TORCH" -m pytest -q tests/test_workloads.py
    "$PY_EDA" -m src.physics.ppa_aggregator --mode post_eda_sealed
    "$PY_TORCH" -m src.workloads.system_workload_cosim

    echo "[Gate V-5] Running GDSII layout & publication figures..."
    if [[ -f src/viz/gen_chiplet_gds.py ]]; then
        "$PY_EDA" -m src.viz.gen_chiplet_gds
    fi
    if [[ -f src/viz/gen_pub_figures.py ]]; then
        "$PY_EDA" -m src.viz.gen_pub_figures
    fi

    echo "========================================================================"
    echo " Chongming-1 (CM1-DUV) --full GATE SUITE COMPLETE."
    echo "========================================================================"
    exit 0
fi

echo "Unknown mode: $MODE (use --smoke, --verify, or --full)" >&2
exit 2
