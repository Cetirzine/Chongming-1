#!/usr/bin/env bash
# ============================================================================
# Chongming-1 (CM1-DUV) — Master Reproducibility & Gate Runner (V-0 .. V-5)
# Charter v0.1.0 — Native Apple Silicon (darwin-arm64, zero Docker)
#
# Usage:
#   scripts/run_all_gates.sh --smoke    # Wave 2A EDA infra smoke verification
#   scripts/run_all_gates.sh --full     # Full Phase 2B/3 end-to-end V-0..V-5 gates
# ============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PATH="$REPO_ROOT/.eda_tools/oss-cad-suite/bin:$REPO_ROOT/.eda_tools/bin:$PATH"

PY_EDA="$REPO_ROOT/.eda_tools/mamba_eda/bin/python"
MODE="${1:---smoke}"

echo "========================================================================"
echo " Chongming-1 (CM1-DUV) Gate Runner | mode=$MODE | host=$(uname -m)"
echo "========================================================================"

# ----------------------------------------------------------------------------
# Gate V-1a/b: ASAP7 PDK Liberty Merger, Unit Isolation & 1x GDS-vs-LEF Parity
# ----------------------------------------------------------------------------
echo "[Gate V-1a/b] Preparing ASAP7 merged NLDM Liberty & verifying PDK parity..."
"$PY_EDA" eda/scripts/prep_asap7_lib.py

if [[ "$MODE" == "--smoke" ]]; then
    echo "[Wave 2A Smoke] Running full ASAP7 synthesis -> SPEF -> Gate VCD -> OpenSTA -> EQY on smoke_mac16..."
    "$PY_EDA" eda/scripts/run_full_eda.py --smoke --cycles 256
    echo "[Wave 2A Smoke] ALL INFRASTRUCTURE CHECKS PASSED."
    exit 0
fi

if [[ "$MODE" == "--full" ]]; then
    # ------------------------------------------------------------------------
    # Gate V-2a: RTL Bit-Exact Simulation (Verilator 5.055 + cocotb)
    # ------------------------------------------------------------------------
    if [[ -d verif/core ]]; then
        echo "[Gate V-2a] Running core RTL bit-exact verification..."
        "$PY_EDA" -m pytest -q verif/core
    fi
    if [[ -d verif/fabric ]]; then
        echo "[Gate V-2a] Running fabric RTL bit-exact verification..."
        "$PY_EDA" -m pytest -q verif/fabric
    fi

    # ------------------------------------------------------------------------
    # Gate V-3: SymbiYosys Formal Safety & Liveness Proofs (bitwuzla/z3)
    # ------------------------------------------------------------------------
    for sby_file in verif/core/*.sby verif/fabric/*.sby; do
        if [[ -f "$sby_file" ]]; then
            echo "[Gate V-3] Running SBY formal proof: $sby_file"
            sby -f -d "eda/work/sby/$(basename "${sby_file%.sby}")" "$sby_file"
        fi
    done

    # ------------------------------------------------------------------------
    # Gate V-1c/V-2b/V-4a: Full 9-Module ASAP7 Synthesis + SPEF + Gate VCD + EQY
    # ------------------------------------------------------------------------
    STIM_ARG=()
    if [[ -f artifacts/workloads/vcd_vectors.npz ]]; then
        STIM_ARG=(--stim-npz artifacts/workloads/vcd_vectors.npz)
    fi
    echo "[Gate V-1c/V-2b/V-4a] Running full 9-module ASAP7 EDA suite + EQY LEC..."
    "$PY_EDA" eda/scripts/run_full_eda.py --suite --skip-eqy --jobs 4 "${STIM_ARG[@]}"
    "$PY_EDA" eda/scripts/run_eqy_suite.py -j 4

    # ------------------------------------------------------------------------
    # Gate V-1e/V-4b: Layer 1 Physics (Chiplet-Actuary + 3D Thermal + PPA Scaler)
    # ------------------------------------------------------------------------
    if [[ -f src/physics/run_physics_suite.py ]]; then
        echo "[Gate V-1e/V-4b] Running Layer 1 physics & 3D electro-thermal suite..."
        "$PY_EDA" src/physics/run_physics_suite.py
    fi

    # ------------------------------------------------------------------------
    # Gate V-5: Layout GDSII & Visualization Verification
    # ------------------------------------------------------------------------
    if [[ -f src/viz/gen_all_gds_and_figs.py ]]; then
        echo "[Gate V-5] Running GDSII generation, DRC/overlap audit, and figures..."
        "$PY_EDA" src/viz/gen_all_gds_and_figs.py
    fi

    echo "========================================================================"
    echo " Chongming-1 (CM1-DUV) --full GATE SUITE COMPLETE."
    echo "========================================================================"
    exit 0
fi

echo "Unknown mode: $MODE (use --smoke or --full)" >&2
exit 2
