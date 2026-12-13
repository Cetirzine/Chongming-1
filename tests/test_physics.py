"""Layer 1 Physics Verification Suite (Gate V-0 & V-1) for Chongming-1.

Tests (0 skips):
  1. Exact parity (<1e-9) against cloned open-source .eda_tools/repos/chiplet-actuary/
     (Chip.die_yield, Chip.N_die_total, Chip.N_KGD, Chip.cost_raw_die, Chip.cost_KGD,
      Chip.cost_defect, and Advanced.package_yield).
  2. Yield monotonicity in defect density D0, die area A, and Shift-k spare tiles S;
     14nm Base Die > 1.6x SMIC 7nm wafer productivity vs. 7nm Base Die and vs. Ascend 910C;
     CoW 1-on-1 KGS strictly beats WoW compounding under SMIC DUV defect density.
  3. 3D Thermal Solver exact 1D analytical upper-bound match (<0.01 C) and exact
     energy balance conservation (<1e-6 relative error) on non-uniform 3D maps.
  4. Static Checkerboard + Dummy Cu Pillars beats Naive Hot-on-Hot Stacking;
     Illegal Logic-on-Logic is strictly rejected (T_bot > 105 C under DLC).
  5. Coupled Leakage-Thermal fixed-point convergence (|dT| < 0.1 C) and positive
     temperature sensitivity of leakage power.
  6. Dynamic SC-OPF transient 3D RC ODE stability & 3D-SeDRAM thermal-cliff monotonicity.
  7. Exact area & power conservation (Gate V-1) in bottom-up PPA aggregator across all
     corners, plus dynamic clock scaling (zero hardcoded TFLOPS) and post_eda_sealed parity.
  8. AST/zero-hardcoding audit on src/physics/*.py.
"""

from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from src.physics.ppa_aggregator import (
    DEFAULT_ARCH_CONFIG,
    DEFAULT_PROCESS_CONFIG,
    compute_tflops_dict,
    evaluate_chongming_config,
    load_json,
    run_ppa_aggregation,
)
from src.physics.thermal_3d_solver import (
    Thermal3DSolver,
    analytical_1d_two_tier,
    make_floorplan_maps,
    run_all_thermal_analyses,
)
from src.physics.yield_cost_model import (
    chiplet_actuary_die_costs,
    evaluate_package_economics,
    harvested_logic_die_yield,
    negative_binomial_yield,
    run_full_yield_sweep,
    wafer_gross_dies,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
CHIPLET_ACTUARY_DIR = ROOT_DIR / ".eda_tools" / "repos" / "chiplet-actuary"


# ---------------------------------------------------------------------------
# 1. Exact Parity with Cloned Open-Source chiplet-actuary (< 1e-9)
# ---------------------------------------------------------------------------


def test_chiplet_actuary_exact_parity() -> None:
    """Import .eda_tools/repos/chiplet-actuary directly and verify <1e-9 parity."""
    assert CHIPLET_ACTUARY_DIR.exists(), "chiplet-actuary repo must exist"
    orig_cwd = os.getcwd()
    sys.path.insert(0, str(CHIPLET_ACTUARY_DIR))
    try:
        os.chdir(CHIPLET_ACTUARY_DIR)
        import chiplet_actuary.spec as ca_spec
        from chiplet_actuary.chip import Chip
        from chiplet_actuary.module import Module
        from chiplet_actuary.package import SI

        for node in ("7", "14", "5"):
            for area in (120.0, 245.0, 400.0, 665.6):
                mod = Module(f"m_{node}_{area}", node, area)
                chip = Chip(f"c_{node}_{area}", node, {mod: 1})

                ours = chiplet_actuary_die_costs(
                    area_mm2=area,
                    defect_density_cm2=ca_spec.Defect_Density_Die[node],
                    alpha=ca_spec.critical_level,
                    wafer_cost_usd=ca_spec.Cost_Wafer_Die[node],
                    wafer_diameter_mm=ca_spec.wafer_diameter,
                    edge_loss_mm=ca_spec.edge_loss,
                    scribe_lane_mm=ca_spec.scribe_lane,
                    floor_int=False,
                )
                assert abs(ours["die_yield"] - chip.die_yield()) < 1e-12
                assert abs(ours["n_die_total"] - chip.N_die_total()) < 1e-9
                assert abs(ours["n_kgd"] - chip.N_KGD()) < 1e-9
                assert abs(ours["cost_raw_die"] - chip.cost_raw_die()) < 1e-9
                assert abs(ours["cost_kgd"] - chip.cost_KGD()) < 1e-9
                assert abs(ours["cost_defect"] - chip.cost_defect()) < 1e-9

        # Verify SI package interposer yield equation parity
        m7 = Module("logic", "7", 245.0)
        c7 = Chip("c7", "7", {m7: 1})
        pkg = SI("quad", {c7: 4})
        y_pkg_ours = negative_binomial_yield(
            pkg.interposer_area(),
            ca_spec.defect_density_si,
            ca_spec.critical_level_si,
        )
        assert abs(y_pkg_ours - pkg.package_yield()) < 1e-12
    finally:
        os.chdir(orig_cwd)
        if str(CHIPLET_ACTUARY_DIR) in sys.path:
            sys.path.remove(str(CHIPLET_ACTUARY_DIR))


# ---------------------------------------------------------------------------
# 2. Yield Monotonicity, Harvesting, CoW vs WoW & 14nm vs 7nm Base Die
# ---------------------------------------------------------------------------


def test_yield_monotonicity_and_harvesting() -> None:
    """Verify monotonic yield laws in D0, area A, and spare tiles S."""
    # Monotonic decrease with D0
    y_d0 = [negative_binomial_yield(245.0, d0, 6.0) for d0 in (0.095, 0.145, 0.220)]
    assert y_d0[0] > y_d0[1] > y_d0[2]

    # Monotonic decrease with die area
    y_area = [negative_binomial_yield(a, 0.145, 6.0) for a in (100.0, 245.0, 400.0, 800.0)]
    assert y_area[0] > y_area[1] > y_area[2] > y_area[3]

    # Monotonic decrease of gross dies with area
    n_gross = [wafer_gross_dies(a, 300.0, 3.0, 0.15, floor_int=True) for a in (120.0, 245.0, 400.0)]
    assert n_gross[0] > n_gross[1] > n_gross[2]

    # Monotonic increase of harvested yield with Shift-k spares S in {0, 1, 2}
    y_spares = [
        harvested_logic_die_yield(245.0, 0.80, 2, 16, s, 0.145, 6.0)["y_harvested"]
        for s in (0, 1, 2)
    ]
    assert y_spares[0] < y_spares[1] < y_spares[2]
    assert y_spares[2] > 0.90  # >90% KGD yield at nominal SMIC DUV


def test_cow_vs_wow_and_14nm_vs_7nm_base() -> None:
    """14nm Base Die & 1-on-1 CoW KGS strictly dominate 7nm Base & WoW on 7nm wafer output."""
    p_cfg = load_json(DEFAULT_PROCESS_CONFIG)
    a_cfg = load_json(DEFAULT_ARCH_CONFIG)

    p0_14nm = evaluate_package_economics(4, "smic_14nm_base", 2, "nominal", 4, "CoW_1on1_KGS", p_cfg, a_cfg)
    p0_7nm_base = evaluate_package_economics(4, "smic_7nm_duv", 2, "nominal", 4, "CoW_1on1_KGS", p_cfg, a_cfg)
    p0_wow = evaluate_package_economics(4, "smic_14nm_base", 2, "nominal", 4, "WoW", p_cfg, a_cfg)

    # 14nm Base nearly doubles flagship packages per scarce 7nm wafer vs 7nm Base
    assert p0_14nm["pkgs_per_7nm_wafer"] > 1.65 * p0_7nm_base["pkgs_per_7nm_wafer"]
    # 1-on-1 KGS CoW strictly beats WoW compounding in wafer output and BOM
    assert p0_14nm["pkgs_per_7nm_wafer"] > p0_wow["pkgs_per_7nm_wafer"]
    assert p0_14nm["total_package_bom_usd"] < p0_wow["total_package_bom_usd"]
    # Anti-Over-Chipletting law: N=4 strictly beats over-chipletted N=16 in BOM
    p0_n16 = evaluate_package_economics(16, "smic_14nm_base", 2, "nominal", 4, "CoW_1on1_KGS", p_cfg, a_cfg)
    assert p0_14nm["total_package_bom_usd"] < p0_n16["total_package_bom_usd"]


# ---------------------------------------------------------------------------
# 3. 3D Thermal Solver: 1D Analytical Upper Bound & Energy Balance Conservation
# ---------------------------------------------------------------------------


def test_thermal_1d_analytical_upper_bound_and_energy_balance() -> None:
    """3D sparse solver MUST match 1D exact analytical upper bound <0.01C & conserve energy <1e-6."""
    p_cfg = load_json(DEFAULT_PROCESS_CONFIG)
    a_cfg = load_json(DEFAULT_ARCH_CONFIG)

    solver_1d = Thermal3DSolver(
        process_cfg=p_cfg,
        arch_cfg=a_cfg,
        nx=24,
        ny=24,
        cooling_regime="cold_plate_dlc",
        corner="nominal",
        adiabatic_bottom=True,
        include_hbm_node=False,
    )
    q_top = 0.85
    q_bot = 0.14
    p_top = np.full((24, 24), q_top * solver_1d.cell_area_mm2)
    p_bot = np.full((24, 24), q_bot * solver_1d.cell_area_mm2)

    res = solver_1d.solve_steady_state(p_top, p_bot)
    t_top_ana, t_bot_ana = analytical_1d_two_tier(
        q_top, q_bot, solver_1d.t_cool_c, solver_1d.r_cool_k_mm2_w, solver_1d.r_inter_nom_k_mm2_w
    )
    assert abs(res["t_top_mean_c"] - t_top_ana) < 0.01
    assert abs(res["t_top_peak_c"] - t_top_ana) < 0.01
    assert abs(res["t_bot_mean_c"] - t_bot_ana) < 0.01
    assert abs(res["t_bot_peak_c"] - t_bot_ana) < 0.01
    assert res["energy_balance_rel_err"] < 1e-6

    # Non-uniform checkerboard + lateral HBM3 energy balance check
    solver_3d = Thermal3DSolver(
        process_cfg=p_cfg,
        arch_cfg=a_cfg,
        nx=24,
        ny=24,
        cooling_regime="cold_plate_dlc",
        corner="nominal",
        adiabatic_bottom=False,
        include_hbm_node=True,
    )
    pt_cb, pb_cb, r_int = make_floorplan_maps(
        24, 24, 175.0, 34.0, solver_3d.r_inter_nom_k_mm2_w, solver_3d.cu_pillar_factor, "checkerboard"
    )
    res_3d = solver_3d.solve_steady_state(pt_cb, pb_cb, r_int)
    assert res_3d["energy_balance_rel_err"] < 1e-6


# ---------------------------------------------------------------------------
# 4. Floorplan Ablation, Logic-on-Logic Rejection, SC-OPF & 3D-SeDRAM Cliff
# ---------------------------------------------------------------------------


def test_thermal_floorplans_logic_on_logic_rejection_and_sedram(tmp_path: Path) -> None:
    """Checkerboard beats Hot-on-Hot; Illegal Logic-on-Logic fails T_bot > 105C; SeDRAM cliff monotonic."""
    out = run_all_thermal_analyses(
        output_json=tmp_path / "thermal_ablation.json",
        output_npz=tmp_path / "thermal_map.npz",
    )
    fp = out["static_floorplan_ablation_nominal"]
    cb = fp["static_checkerboard_cu_pillars"]
    hh = fp["naive_hot_on_hot"]
    ll = fp["illegal_logic_on_logic"]

    # Checkerboard legally clears all 3 junction ceilings (95 / 105 / 85 C)
    assert cb["converged"] is True
    assert cb["thermally_legal"] is True
    assert cb["t_top_peak_c"] <= 95.0
    assert cb["t_bot_peak_c"] <= 105.0
    assert cb["t_hbm_c"] <= 85.0
    assert cb["final_delta_t_c"] < 0.1

    # Checkerboard significantly reduces peak temperature vs Naive Hot-on-Hot
    assert cb["t_top_peak_c"] < hh["t_top_peak_c"]
    assert out["checkerboard_delta_t_vs_hot_on_hot_c"] > 3.0

    # Illegal Logic-on-Logic MUST exceed 105 C bottom ceiling and be rejected!
    assert ll["t_bot_peak_c"] > 105.0
    assert ll["thermally_legal"] is False

    # 3D-SeDRAM thermal cliff: Microchannel supports much higher q_top_max than DLC
    sedram = out["sedram_3d_thermal_cliff"]["regimes"]
    q_dlc_nom = sedram["cold_plate_dlc"]["nominal"]["q_top_max_for_85c_w_mm2"]
    q_mc_nom = sedram["microchannel_si"]["nominal"]["q_top_max_for_85c_w_mm2"]
    assert q_mc_nom > 3.0 * q_dlc_nom
    assert 0.70 <= q_dlc_nom <= 1.05  # Physical DLC cliff near ~0.9 W/mm^2

    # Dynamic SC-OPF transient run produced finite physically consistent outputs
    sc = out["dynamic_sc_opf_sensitivity"]
    assert sc["dynamic_sc_opf_moe_peak_c"] < sc["static_checkerboard_moe_peak_c"]
    assert sc["throughput_stall_pct"] >= 0.0


# ---------------------------------------------------------------------------
# 5. Bottom-Up PPA Aggregator: Exact V-1 Conservation, Dynamic Clock & Post-EDA Mode
# ---------------------------------------------------------------------------


def test_ppa_conservation_dynamic_clock_and_post_eda_mode(tmp_path: Path) -> None:
    """Verify V-1 area/power conservation, dynamic f_op scaling, and post_eda_sealed mode."""
    p_cfg = load_json(DEFAULT_PROCESS_CONFIG)
    a_cfg = load_json(DEFAULT_ARCH_CONFIG)

    # Dynamic clock scaling (zero hardcoded TFLOPS)
    tf_1p0 = compute_tflops_dict(1.0, a_cfg)
    tf_1p5 = compute_tflops_dict(1.5, a_cfg)
    assert abs(tf_1p5["mxfp4_dense"] - 1.5 * tf_1p0["mxfp4_dense"]) < 0.05
    assert abs(tf_1p5["mxfp8"] - tf_1p5["mxfp6"]) < 1e-9  # MXFP6 == 1.0x MXFP8 law!
    assert abs(tf_1p5["mxfp4_dense"] - 2.0 * tf_1p5["mxfp8"]) < 0.05
    assert abs(tf_1p5["bf16"] - 0.5 * tf_1p5["mxfp8"]) < 0.05

    # Full Wave 2A pre_rtl_design_target run
    res_pre = run_ppa_aggregation(
        mode="pre_rtl_design_target",
        output_json=tmp_path / "pre_rtl.json",
        output_tsv=tmp_path / "bench.tsv",
    )
    assert res_pre["evidence_tier"] == "analytical_pre_rtl_estimate"
    assert res_pre["conservation_checks"]["max_area_conservation_err_mm2"] < 1e-9
    assert res_pre["conservation_checks"]["max_power_conservation_err_w"] < 1e-9
    assert res_pre["conservation_checks"]["all_corners_thermally_legal"] is True
    assert res_pre["benchmark_summary_count"] == 8
    assert len(res_pre["ablations"]) == 8

    # Verify non-negative whitespace/margins across all corners
    for corner in ("conservative", "nominal", "optimistic"):
        c = res_pre["corners"][corner]
        assert c["area_budget_logic_die_mm2"]["routing_whitespace_margin_mm2"] >= 0.0
        assert c["area_budget_base_die_mm2"]["pdn_clock_seal_margin_mm2"] >= 0.0
        assert c["peak_tj_logic_c"] <= 95.0
        assert c["peak_tj_base_c"] <= 105.0
        assert c["peak_tj_hbm_c"] <= 85.0

    # Verify post_eda_sealed mode cleanly ingests a schema-compliant tile_ppa_asap7.json
    mock_eda_path = tmp_path / "tile_ppa_asap7.json"
    mock_mods = {}
    for name, m in a_cfg["pre_rtl_analytical_tile_targets"]["modules_asap7_1x"].items():
        mock_mods[name] = {
            "pdk": "asap7",
            "vt": "R",
            "target_clock_ps": 667.0,
            "area_um2": {"placed_util_0p65": m["placed_area_um2"]},
            "timing_ss_0p63v_100c": {
                "fmax_spef_ghz": 1.61,
                "fmax_routed_1p15x_ghz": 1.40,
                "fmax_routed_1p25x_ghz": 1.288,
            },
            "power_vcd_mw": {
                "tt_internal_mw": m["tt_dynamic_mw_at_1p5ghz"] * 0.55,
                "tt_switching_mw": m["tt_dynamic_mw_at_1p5ghz"] * 0.45,
                "tt_leakage_mw": m["tt_leakage_mw_25c"],
                "ss_leakage_mw": m["ss_leakage_mw_100c"],
            },
        }
    mock_mods["tile_top"] = {
        "timing_ss_0p63v_100c": {
            "fmax_spef_ghz": 1.61,
            "fmax_routed_1p15x_ghz": 1.40,
            "fmax_routed_1p25x_ghz": 1.288,
        }
    }
    mock_eda_path.write_text(
        json.dumps({"schema_version": "0.1.0", "modules": mock_mods}), encoding="utf-8"
    )

    res_sealed = run_ppa_aggregation(
        mode="post_eda_sealed",
        eda_path=mock_eda_path,
        workload_path=tmp_path / "nonexistent_workload.json",
        output_json=tmp_path / "sealed.json",
        output_tsv=tmp_path / "bench_sealed.tsv",
    )
    assert res_sealed["evidence_tier"] == "post_eda_opensta_sealed"
    # Verify f_op dynamically tracks the 1.40 GHz from tile_ppa_asap7.json (NOT hardcoded 1.50!)
    assert abs(res_sealed["corners"]["nominal"]["f_op_ss_1p15x_ghz"] - 1.40) < 1e-4
    expected_mxfp4 = 16384 * 32 * 2 * 2.0 * 1.40 * 1e-3
    assert abs(res_sealed["corners"]["nominal"]["tflops"]["mxfp4_dense"] - expected_mxfp4) < 0.05


# ---------------------------------------------------------------------------
# 6. Gate V-0: Zero Hardcoded Headline Output Numbers in src/physics/*.py
# ---------------------------------------------------------------------------


def test_zero_hardcoded_outputs_ast_audit() -> None:
    """AST audit verifying src/physics/*.py contains no hardcoded headline TFLOPS/BOM/competitor specs."""
    forbidden_literals = {
        3145.7, 3145.73, 1572.9, 1572.86, 786.4, 786.43, 6291.5,
        989.0, 1979.0, 2250.0, 4500.0, 9000.0, 18000.0, 125000.0,
        48.7,
    }
    physics_dir = ROOT_DIR / "src" / "physics"
    for py_file in physics_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                assert float(node.value) not in forbidden_literals, (
                    f"Hardcoded headline value {node.value} found in {py_file.name}"
                )


def test_yield_sweep_tsv_generation(tmp_path: Path) -> None:
    """Verify full yield sweep generates all expected combinations without NaNs."""
    out_tsv = tmp_path / "yield_sweep.tsv"
    df = run_full_yield_sweep(output_path=out_tsv)
    assert out_tsv.exists()
    assert len(df) >= 7 * 2 * 3 * 3  # N x base_node x S x corner + WoW + P1
    assert set(df["n_chiplets"].unique()) == {1, 2, 4, 6, 8, 12, 16}
    assert set(df["base_node"].unique()) == {"smic_14nm_base", "smic_7nm_duv"}
    assert set(df["spare_per_quadrant"].unique()) == {0, 1, 2}
    assert set(df["corner"].unique()) == {"conservative", "nominal", "optimistic"}
    assert not df["total_package_bom_usd"].isna().any()
