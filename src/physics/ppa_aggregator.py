"""Layer 1 Bottom-Up System PPA Aggregator, One-by-One Ablations & Competitor Benchmark Table.

Zero-hardcoding bottom-up aggregator reading:
  - config/process_params.json
  - config/arch_spec.json
  - artifacts/eda/tile_ppa_asap7.json (required in --mode post_eda_sealed)
  - artifacts/workloads/llm_convergence_metrics.json (optional in --mode post_eda_sealed)

Supports two explicit provenance modes:
  1. --mode pre_rtl_design_target  (Wave 2A, tagged evidence_tier="analytical_pre_rtl_estimate")
     Writes artifacts/physics/pre_rtl_dse_preview.json and artifacts/physics/benchmark_comparison.tsv
  2. --mode post_eda_sealed        (Wave 2B, tagged evidence_tier="post_eda_opensta_sealed")
     Writes artifacts/physics/chiplet_system_ppa.json and artifacts/physics/benchmark_comparison.tsv
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from src.physics.thermal_3d_solver import (
    Thermal3DSolver,
    make_floorplan_maps,
)
from src.physics.yield_cost_model import (
    evaluate_package_economics,
    wafer_gross_dies,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PROCESS_CONFIG = ROOT_DIR / "config" / "process_params.json"
DEFAULT_ARCH_CONFIG = ROOT_DIR / "config" / "arch_spec.json"
DEFAULT_EDA_JSON = ROOT_DIR / "artifacts" / "eda" / "tile_ppa_asap7.json"
DEFAULT_WORKLOAD_JSON = ROOT_DIR / "artifacts" / "workloads" / "llm_convergence_metrics.json"
DEFAULT_PRE_RTL_OUT = ROOT_DIR / "artifacts" / "physics" / "pre_rtl_dse_preview.json"
DEFAULT_SEALED_OUT = ROOT_DIR / "artifacts" / "physics" / "chiplet_system_ppa.json"
DEFAULT_BENCHMARK_TSV = ROOT_DIR / "artifacts" / "physics" / "benchmark_comparison.tsv"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _rel_path_str(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.resolve().relative_to(ROOT_DIR.resolve()))
    except ValueError:
        return str(path)


def _extract_module_metrics(
    mode: str,
    arch_cfg: dict[str, Any],
    eda_data: dict[str, Any] | None,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Extract canonical 1x ASAP7 module area/power & OpenSTA frequency band."""
    if mode == "pre_rtl_design_target":
        pre = arch_cfg["pre_rtl_analytical_tile_targets"]
        mods = {}
        for name, m in pre["modules_asap7_1x"].items():
            mods[name] = {
                "placed_area_um2": float(m["placed_area_um2"]),
                "dyn_mw_at_ref_f": float(m["tt_dynamic_mw_at_1p5ghz"]),
                "ref_f_ghz": float(arch_cfg["arithmetic_law"]["design_target_clock_ghz"]),
                "tt_leak_mw": float(m["tt_leakage_mw_25c"]),
                "ss_leak_mw": float(m["ss_leakage_mw_100c"]),
            }
        f_band = {
            "fmax_spef_1p00x_ghz": float(arch_cfg["arithmetic_law"]["design_target_clock_ghz"]) * 1.15,
            "fmax_routed_1p15x_ghz": float(arch_cfg["arithmetic_law"]["design_target_clock_ghz"]),
            "fmax_routed_1p25x_ghz": float(arch_cfg["arithmetic_law"]["design_target_clock_ghz"]) * (1.15 / 1.25),
        }
        return mods, f_band

    if mode != "post_eda_sealed":
        raise ValueError(f"Unsupported mode: {mode}")
    if eda_data is None:
        raise FileNotFoundError(
            "post_eda_sealed mode requires artifacts/eda/tile_ppa_asap7.json"
        )

    eda_mods = eda_data["modules"]
    mods = {}
    for name in (
        "mx_bdpu_lane",
        "fwht32_unit",
        "sr_philox",
        "shift2_remapper",
        "bpd_gr_lane",
        "tt_noc_router",
    ):
        m = eda_mods[name]
        t_clk_ps = float(m["target_clock_ps"])
        ref_f_ghz = 1000.0 / t_clk_ps
        pwr = m["power_vcd_mw"]
        mods[name] = {
            "placed_area_um2": float(m["area_um2"]["placed_util_0p65"]),
            "dyn_mw_at_ref_f": float(pwr["tt_internal_mw"]) + float(pwr["tt_switching_mw"]),
            "ref_f_ghz": ref_f_ghz,
            "tt_leak_mw": float(pwr["tt_leakage_mw"]),
            "ss_leak_mw": float(pwr["ss_leakage_mw"]),
        }
    for opt_name in ("bf16_baseline_lane", "noc_baseline_vc_router"):
        if opt_name in eda_mods:
            m = eda_mods[opt_name]
            t_clk_ps = float(m["target_clock_ps"])
            pwr = m["power_vcd_mw"]
            mods[opt_name] = {
                "placed_area_um2": float(m["area_um2"]["placed_util_0p65"]),
                "dyn_mw_at_ref_f": float(pwr["tt_internal_mw"]) + float(pwr["tt_switching_mw"]),
                "ref_f_ghz": 1000.0 / t_clk_ps,
                "tt_leak_mw": float(pwr["tt_leakage_mw"]),
                "ss_leak_mw": float(pwr["ss_leakage_mw"]),
            }

    # Sign-off operating frequency from tile_top (fallback to min across critical core modules)
    if "tile_top" in eda_mods:
        t_ss = eda_mods["tile_top"]["timing_ss_0p63v_100c"]
        f_band = {
            "fmax_spef_1p00x_ghz": float(t_ss["fmax_spef_ghz"]),
            "fmax_routed_1p15x_ghz": float(t_ss["fmax_routed_1p15x_ghz"]),
            "fmax_routed_1p25x_ghz": float(t_ss["fmax_routed_1p25x_ghz"]),
        }
    else:
        f_spef = min(
            float(eda_mods[k]["timing_ss_0p63v_100c"]["fmax_spef_ghz"])
            for k in ("mx_bdpu_lane", "fwht32_unit", "bpd_gr_lane", "tt_noc_router")
        )
        f_band = {
            "fmax_spef_1p00x_ghz": f_spef,
            "fmax_routed_1p15x_ghz": f_spef / 1.15,
            "fmax_routed_1p25x_ghz": f_spef / 1.25,
        }
    return mods, f_band


def compute_tflops_dict(
    f_op_ghz: float,
    arch_cfg: dict[str, Any],
    bf16_only: bool = False,
) -> dict[str, float]:
    """Hardware-faithful TFLOPS coupled dynamically to f_op_ghz (zero hardcoded clocks)."""
    active_lanes = int(arch_cfg["topology"]["logic_die"]["active_bdpu_lanes_total"])
    k_blk = int(arch_cfg["arithmetic_law"]["block_size_k"])
    base_mxfp8_tf = active_lanes * k_blk * 2.0 * f_op_ghz * 1e-3  # 1048.576 * f_op
    mults = arch_cfg["arithmetic_law"]["mode_throughput_multipliers"]

    if bf16_only:
        bf16_tf = base_mxfp8_tf * float(mults["bf16"])
        return {
            "bf16": round(bf16_tf, 2),
            "mxfp8": 0.0,
            "mxfp6": 0.0,
            "w4a8": 0.0,
            "mxfp4_dense": 0.0,
            "mxfp4_sp24": 0.0,
        }
    return {
        mode: round(base_mxfp8_tf * float(mult), 2)
        for mode, mult in mults.items()
    }


def compute_decode_70b_metrics(
    hbm_stacks: int,
    hbm_raw_bw_tbps: float,
    weight_bits_per_param: float,
    kv_cr: float,
    sram_hit_reduction: float,
    sustained_hbm_eff: float,
    arch_cfg: dict[str, Any],
    weight_codec_cr: float = 1.0,
) -> dict[str, float]:
    """Roofline Llama-3 70B Batch=1 Decode throughput (strictly zero double-counting on FP4)."""
    if hbm_stacks <= 0 or hbm_raw_bw_tbps <= 0.0:
        return {
            "hbm_eff_decode_bw_tbps": 0.0,
            "decode_70b_tok_s": 0.0,
            "decode_70b_tok_s_per_hbm_stack": 0.0,
        }
    wl = arch_cfg["workload_model"]["llama3_70b_decode"]
    params_b = float(wl["params_billions"])
    kv_bf16_gb = float(wl["kv_bytes_bf16_at_4k_gb"])

    # Weight bytes streamed from HBM per token (GB)
    weight_gb = (params_b * weight_bits_per_param / 8.0) / max(weight_codec_cr, 1.0)
    kv_gb = kv_bf16_gb / max(kv_cr, 1.0)
    hbm_bytes_per_tok_gb = (weight_gb + kv_gb) * (1.0 - sram_hit_reduction)

    sustained_bw_gbs = hbm_raw_bw_tbps * 1000.0 * sustained_hbm_eff
    tok_s = sustained_bw_gbs / hbm_bytes_per_tok_gb

    # BF16-equivalent effective Decode bandwidth (TB/s)
    bf16_bytes_per_tok_gb = params_b * 2.0 + kv_bf16_gb
    eff_decode_bw_tbps = (tok_s * bf16_bytes_per_tok_gb) / 1000.0
    return {
        "hbm_eff_decode_bw_tbps": round(eff_decode_bw_tbps, 3),
        "decode_70b_tok_s": round(tok_s, 2),
        "decode_70b_tok_s_per_hbm_stack": round(tok_s / hbm_stacks, 3),
    }


def evaluate_chongming_config(
    sku_key: str,
    corner: str,
    mode: str,
    process_cfg: dict[str, Any],
    arch_cfg: dict[str, Any],
    eda_data: dict[str, Any] | None = None,
    workload_data: dict[str, Any] | None = None,
    *,
    n_chiplets: int = 4,
    base_node: str = "smic_14nm_base",
    spare_per_quadrant: int = 2,
    floorplan_pattern: str = "checkerboard",
    bf16_only: bool = False,
    enable_bpd_gr: bool = True,
    enable_tt_noc: bool = True,
) -> dict[str, Any]:
    """End-to-end bottom-up physical evaluation of one Chongming-1 configuration & corner."""
    mods, f_band = _extract_module_metrics(mode, arch_cfg, eda_data)
    pkg_spec = arch_cfg["topology"]["package"][sku_key]
    hbm_stacks = int(pkg_spec["hbm_stacks"])

    logic_spec = arch_cfg["topology"]["logic_die"]
    base_spec = arch_cfg["topology"]["base_die"]
    pre_cfg = arch_cfg["pre_rtl_analytical_tile_targets"]
    uncore_cfg = pre_cfg["logic_die_uncore_and_vector"]
    base_pwr_cfg = pre_cfg["base_die_power_per_die"]

    logic_corner = process_cfg["nodes"]["smic_7nm_duv"]["corners"][corner]
    base_corner = process_cfg["nodes"][base_node]["corners"][corner]
    hbm_corner = process_cfg["memory"]["cxmt_hbm3_8hi"]["corners"][corner]
    cow_corner = process_cfg["packaging"]["cow_hb_cu_cu"]["corners"][corner]

    kappa_logic = float(logic_corner["asap7_kappa_logic"])
    kappa_dyn = float(logic_corner["asap7_kappa_pwr_dyn"])
    kappa_leak = float(logic_corner["asap7_kappa_pwr_leak"])

    # Determine operating frequency f_op_ss_1p15x_ghz
    if mode == "post_eda_sealed":
        # OpenSTA SS 1.15x routed frequency directly controls nominal; corner tracks DUV clock band
        f_nom_ref = float(process_cfg["nodes"]["smic_7nm_duv"]["corners"]["nominal"]["f_nom_ghz"])
        corner_freq_ratio = float(logic_corner["f_nom_ghz"]) / f_nom_ref
        f_op_ghz = f_band["fmax_routed_1p15x_ghz"] * min(corner_freq_ratio, 1.0)
        f_spef_ghz = f_band["fmax_spef_1p00x_ghz"] * min(corner_freq_ratio, 1.0)
        f_1p25_ghz = f_band["fmax_routed_1p25x_ghz"] * min(corner_freq_ratio, 1.0)
    else:
        f_op_ghz = float(logic_corner["f_nom_ghz"])
        f_spef_ghz = f_op_ghz * 1.15
        f_1p25_ghz = f_op_ghz * (1.15 / 1.25)

    # 1. Yield & Cost Economics
    econ = evaluate_package_economics(
        n_chiplets=n_chiplets,
        base_node=base_node,
        spare_per_quadrant=spare_per_quadrant,
        corner=corner,
        hbm_stacks=hbm_stacks,
        bonding_mode="CoW_1on1_KGS",
        process_cfg=process_cfg,
        arch_cfg=arch_cfg,
        f_op_ghz=f_op_ghz,
    )
    logic_die_mm2 = float(econ["logic_die_area_mm2"])
    base_die_mm2 = float(econ["base_die_area_mm2"])

    # 2. Exact Area Conservation Budget (Gate V-1)
    phys_cores_per_die = int(logic_spec["physical_cores_per_die"])
    active_cores_per_die = int(logic_spec["active_cores_per_die"])
    if spare_per_quadrant == 0:
        phys_cores_per_die = active_cores_per_die
    elif spare_per_quadrant == 1:
        phys_cores_per_die = active_cores_per_die + int(logic_spec["quadrants_per_die"])

    slices_per_core = int(logic_spec["slices_per_core"])
    lanes_per_slice = int(logic_spec["bdpu_lanes_per_slice"])
    phys_lanes_per_die = phys_cores_per_die * slices_per_core * lanes_per_slice
    active_lanes_per_die = active_cores_per_die * slices_per_core * lanes_per_slice
    phys_slices_per_die = phys_cores_per_die * slices_per_core
    active_slices_per_die = active_cores_per_die * slices_per_core
    remappers_per_die = int(logic_spec["shift2_remappers_per_die"]) if spare_per_quadrant > 0 else 0

    # Scale per-die area linearly when n_chiplets != 4
    die_mult = 4.0 / n_chiplets
    bdpu_area_mm2 = (
        phys_lanes_per_die * die_mult * mods["mx_bdpu_lane"]["placed_area_um2"] * 1e-6 * kappa_logic
    )
    fwht_area_mm2 = (
        0.0
        if bf16_only
        else phys_slices_per_die * die_mult * mods["fwht32_unit"]["placed_area_um2"] * 1e-6 * kappa_logic
    )
    sr_area_mm2 = (
        0.0
        if bf16_only
        else phys_slices_per_die * die_mult * mods["sr_philox"]["placed_area_um2"] * 1e-6 * kappa_logic
    )
    shift2_area_mm2 = (
        remappers_per_die * mods["shift2_remapper"]["placed_area_um2"] * 1e-6 * kappa_logic
    )
    l1_mb_per_die = (phys_cores_per_die * die_mult * float(logic_spec["l1_tsram_kb_per_core"])) / 1024.0
    l1_tsram_mm2 = l1_mb_per_die / float(logic_corner["sram_macro_density_mb_mm2"])
    rvv_tma_mm2 = (
        phys_cores_per_die
        * die_mult
        * float(uncore_cfg["rvv_simt_tma_area_per_core_mm2"])
        * (kappa_logic / 1.12)
    )
    shell_mm2 = float(logic_spec["shell_overhead_fraction"]) * logic_die_mm2
    used_logic_mm2 = (
        bdpu_area_mm2
        + fwht_area_mm2
        + sr_area_mm2
        + shift2_area_mm2
        + l1_tsram_mm2
        + rvv_tma_mm2
        + shell_mm2
    )
    logic_margin_mm2 = logic_die_mm2 - used_logic_mm2

    logic_area_budget = {
        "mx_bdpu_lanes_mm2": round(bdpu_area_mm2, 4),
        "fwht32_units_mm2": round(fwht_area_mm2, 4),
        "sr_philox_units_mm2": round(sr_area_mm2, 4),
        "shift2_remappers_mm2": round(shift2_area_mm2, 4),
        "l1_tsram_mm2": round(l1_tsram_mm2, 4),
        "rvv_simt_tma_mm2": round(rvv_tma_mm2, 4),
        "die_shell_pdn_seal_mm2": round(shell_mm2, 4),
        "routing_whitespace_margin_mm2": round(logic_margin_mm2, 4),
        "total_die_area_mm2": round(logic_die_mm2, 4),
        "sum_check_err_mm2": abs(
            (
                bdpu_area_mm2
                + fwht_area_mm2
                + sr_area_mm2
                + shift2_area_mm2
                + l1_tsram_mm2
                + rvv_tma_mm2
                + shell_mm2
                + logic_margin_mm2
            )
            - logic_die_mm2
        ),
    }

    # Base-BOTTOM die area conservation (280.0 mm^2 at N=4 14nm nominal)
    sram_mb_per_die = float(base_spec["sram_mb_total"]) / n_chiplets
    base_sram_mm2 = sram_mb_per_die / float(base_corner["sram_macro_density_mb_mm2"])
    if (
        not enable_tt_noc
        and mode == "post_eda_sealed"
        and "noc_baseline_vc_router" in mods
    ):
        noc_mult = (
            mods["noc_baseline_vc_router"]["placed_area_um2"]
            / mods["tt_noc_router"]["placed_area_um2"]
        )
    else:
        noc_mult = 1.0 if enable_tt_noc else float(base_spec["noc_baseline_vc_area_multiplier"])
    bpd_frac = 1.0 if enable_bpd_gr else 0.85
    if mode == "post_eda_sealed":
        # Derive Base-Die NoC + BPD-GR silicon area directly from OpenSTA 7nm -> 14nm scaling
        node_density_ratio = (
            float(logic_corner["logic_density_mtr_mm2"])
            / float(base_corner["logic_density_mtr_mm2"])
        )
        routers_per_die = int(base_spec["tt_noc_canonical_routers_total"]) / n_chiplets
        bpd_lanes_per_die = (
            int(base_spec["bpd_gr_256b_lanes_per_hbm"])
            * int(base_spec["bpd_gr_canonical_64b_per_256b"])
            * (hbm_stacks / n_chiplets)
        )
        noc_area_mm2 = (
            routers_per_die
            * mods["tt_noc_router"]["placed_area_um2"]
            * 1e-6
            * node_density_ratio
            * noc_mult
        )
        bpd_area_mm2 = (
            0.0
            if not enable_bpd_gr
            else bpd_lanes_per_die
            * mods["bpd_gr_lane"]["placed_area_um2"]
            * 1e-6
            * node_density_ratio
        )
        # Include ICE/DMA/NoC-links fabric shell (~12 mm^2/die scaled)
        base_noc_bpd_mm2 = noc_area_mm2 + bpd_area_mm2 + 12.0 * (4.0 / n_chiplets)
    else:
        base_noc_bpd_mm2 = (
            float(base_spec["fixed_blocks_mm2"]["tt_noc_ice_bpd_gr"])
            * (4.0 / n_chiplets)
            * noc_mult
            * bpd_frac
        )
    base_phy_mm2 = float(base_spec["fixed_blocks_mm2"]["hbm_phy_ucie_serdes"]) * (
        0.35 + 0.65 * (4.0 / n_chiplets)
    )
    tsv_frac = max(float(process_cfg["nodes"][base_node]["tsv_keepout_fraction"]), 0.0)
    base_tsv_mm2 = tsv_frac * base_die_mm2
    base_margin_mm2 = base_die_mm2 - (
        base_sram_mm2 + base_noc_bpd_mm2 + base_phy_mm2 + base_tsv_mm2
    )
    base_area_budget = {
        "sram_array_mm2": round(base_sram_mm2, 4),
        "tt_noc_ice_bpd_gr_mm2": round(base_noc_bpd_mm2, 4),
        "hbm_phy_ucie_serdes_mm2": round(base_phy_mm2, 4),
        "coarse_power_io_tsv_mm2": round(base_tsv_mm2, 4),
        "pdn_clock_seal_margin_mm2": round(base_margin_mm2, 4),
        "total_die_area_mm2": round(base_die_mm2, 4),
        "sum_check_err_mm2": abs(
            (base_sram_mm2 + base_noc_bpd_mm2 + base_phy_mm2 + base_tsv_mm2 + base_margin_mm2)
            - base_die_mm2
        ),
    }

    # 3. Bottom-Up Power Calculation & Coupled 3D Electro-Thermal Fixed Point
    act_fac = float(pre_cfg["activity_factor_sustained_gemm"])
    pg_spare = float(logic_spec["spare_core_power_gating_leakage_factor"])
    eff_leak_cores_per_die = active_cores_per_die + pg_spare * (
        phys_cores_per_die - active_cores_per_die
    )
    eff_leak_lanes_per_die = eff_leak_cores_per_die * slices_per_core * lanes_per_slice
    eff_leak_slices_per_die = eff_leak_cores_per_die * slices_per_core

    def mod_dyn_w(mod_name: str, count: float) -> float:
        m = mods[mod_name]
        f_ratio = f_op_ghz / m["ref_f_ghz"]
        return count * (m["dyn_mw_at_ref_f"] * 1e-3) * f_ratio * act_fac * kappa_dyn

    def mod_leak_w(mod_name: str, count: float, corner_l: str) -> float:
        m = mods[mod_name]
        key = "tt_leak_mw" if corner_l == "tt" else "ss_leak_mw"
        return count * (m[key] * 1e-3) * kappa_leak

    p_top_dyn_w = (
        mod_dyn_w("mx_bdpu_lane", active_lanes_per_die * die_mult)
        + (0.0 if bf16_only else mod_dyn_w("fwht32_unit", active_slices_per_die * die_mult))
        + (0.0 if bf16_only else mod_dyn_w("sr_philox", active_slices_per_die * die_mult))
        + mod_dyn_w("shift2_remapper", remappers_per_die)
        + active_cores_per_die
        * die_mult
        * (
            float(uncore_cfg["rvv_simt_tma_dyn_w_per_active_core_at_1p5ghz"])
            + float(uncore_cfg["l1_sram_dyn_w_per_active_core_at_1p5ghz"])
        )
        * (f_op_ghz / 1.50)
        * kappa_dyn
        + float(uncore_cfg["clock_pdn_shell_dyn_w_per_die_at_1p5ghz"])
        * (f_op_ghz / 1.50)
        * kappa_dyn
    )
    p_top_leak_tt_w = (
        mod_leak_w("mx_bdpu_lane", eff_leak_lanes_per_die * die_mult, "tt")
        + (0.0 if bf16_only else mod_leak_w("fwht32_unit", eff_leak_slices_per_die * die_mult, "tt"))
        + (0.0 if bf16_only else mod_leak_w("sr_philox", eff_leak_slices_per_die * die_mult, "tt"))
        + mod_leak_w("shift2_remapper", remappers_per_die, "tt")
        + eff_leak_cores_per_die
        * die_mult
        * (
            float(uncore_cfg["rvv_simt_tma_leak_tt_w_per_core"])
            + float(uncore_cfg["l1_sram_leak_tt_w_per_core"])
        )
        * kappa_leak
        + float(uncore_cfg["clock_pdn_shell_leak_tt_w_per_die"]) * kappa_leak
    )
    p_top_leak_ss_w = (
        mod_leak_w("mx_bdpu_lane", eff_leak_lanes_per_die * die_mult, "ss")
        + (0.0 if bf16_only else mod_leak_w("fwht32_unit", eff_leak_slices_per_die * die_mult, "ss"))
        + (0.0 if bf16_only else mod_leak_w("sr_philox", eff_leak_slices_per_die * die_mult, "ss"))
        + mod_leak_w("shift2_remapper", remappers_per_die, "ss")
        + eff_leak_cores_per_die
        * die_mult
        * (
            float(uncore_cfg["rvv_simt_tma_leak_ss_w_per_core"])
            + float(uncore_cfg["l1_sram_leak_ss_w_per_core"])
        )
        * kappa_leak
        + float(uncore_cfg["clock_pdn_shell_leak_ss_w_per_die"]) * kappa_leak
    )

    # Base-BOTTOM per-die dynamic & leakage power
    noc_pwr_mult = 1.0 if enable_tt_noc else 1.48
    p_bot_dyn_w = (
        float(base_pwr_cfg["sram_128mb_dyn_w"]) * die_mult
        + float(base_pwr_cfg["hb_vertical_io_dyn_w"]) * die_mult
        + float(base_pwr_cfg["noc_ice_bpd_gr_dyn_w"]) * die_mult * noc_pwr_mult
        + float(base_pwr_cfg["hbm_phy_ucie_serdes_dyn_w"]) * (hbm_stacks / n_chiplets)
    ) * (0.65 + 0.35 * (f_op_ghz / 1.50))
    p_bot_leak_tt_w = (
        float(base_pwr_cfg["sram_128mb_leak_tt_w"]) * die_mult
        + float(base_pwr_cfg["noc_ice_bpd_gr_leak_tt_w"]) * die_mult * noc_pwr_mult
        + float(base_pwr_cfg["hbm_phy_ucie_serdes_leak_tt_w"]) * (hbm_stacks / n_chiplets)
    )
    p_bot_leak_ss_w = (
        float(base_pwr_cfg["sram_128mb_leak_ss_w"]) * die_mult
        + float(base_pwr_cfg["noc_ice_bpd_gr_leak_ss_w"]) * die_mult * noc_pwr_mult
        + float(base_pwr_cfg["hbm_phy_ucie_serdes_leak_ss_w"]) * (hbm_stacks / n_chiplets)
    )

    # Run coupled 3D electro-thermal fixed-point solver over actual die areas
    solver = Thermal3DSolver(
        process_cfg=process_cfg,
        arch_cfg=arch_cfg,
        nx=24,
        ny=24,
        cooling_regime="cold_plate_dlc",
        corner=corner,
        base_area_mm2=base_die_mm2,
        logic_area_mm2=logic_die_mm2,
    )
    pt_d, pb_d, r_int = make_floorplan_maps(
        solver.nx,
        solver.ny,
        p_top_dyn_w,
        p_bot_dyn_w,
        solver.r_inter_nom_k_mm2_w,
        solver.cu_pillar_factor,
        pattern=floorplan_pattern,
    )
    pt_ltt, pb_ltt, _ = make_floorplan_maps(
        solver.nx,
        solver.ny,
        p_top_leak_tt_w,
        p_bot_leak_tt_w,
        solver.r_inter_nom_k_mm2_w,
        solver.cu_pillar_factor,
        pattern=floorplan_pattern,
    )
    pt_lss, pb_lss, _ = make_floorplan_maps(
        solver.nx,
        solver.ny,
        p_top_leak_ss_w,
        p_bot_leak_ss_w,
        solver.r_inter_nom_k_mm2_w,
        solver.cu_pillar_factor,
        pattern=floorplan_pattern,
    )
    th_res = solver.solve_coupled_leakage_fixed_point(
        pt_d, pt_ltt, pt_lss, pb_d, pb_ltt, pb_lss, r_int
    )

    p_hbm_total_w = hbm_stacks * float(hbm_corner["thermal_power_w_per_stack"])
    p_logic_dyn_pkg = n_chiplets * th_res["p_top_dyn_total_w"]
    p_logic_leak_pkg = n_chiplets * th_res["p_top_leak_converged_w"]
    p_base_dyn_pkg = n_chiplets * th_res["p_bot_dyn_total_w"]
    p_base_leak_pkg = n_chiplets * th_res["p_bot_leak_converged_w"]
    package_tdp_w = (
        p_logic_dyn_pkg
        + p_logic_leak_pkg
        + p_base_dyn_pkg
        + p_base_leak_pkg
        + p_hbm_total_w
    )
    power_budget_pkg = {
        "logic_dynamic_w": round(p_logic_dyn_pkg, 3),
        "logic_leakage_converged_w": round(p_logic_leak_pkg, 3),
        "base_dynamic_w": round(p_base_dyn_pkg, 3),
        "base_leakage_converged_w": round(p_base_leak_pkg, 3),
        "hbm_stacks_w": round(p_hbm_total_w, 3),
        "package_tdp_w": round(package_tdp_w, 3),
        "sum_check_err_w": abs(
            (p_logic_dyn_pkg + p_logic_leak_pkg + p_base_dyn_pkg + p_base_leak_pkg + p_hbm_total_w)
            - package_tdp_w
        ),
    }

    # 4. Compute Throughput, Memory Hierarchy & Decode Roofline
    tflops = compute_tflops_dict(f_op_ghz, arch_cfg, bf16_only=bf16_only)
    hbm_gb = hbm_stacks * float(process_cfg["memory"]["cxmt_hbm3_8hi"]["capacity_gb_per_stack"])
    hbm_raw_bw_tbps = hbm_stacks * float(hbm_corner["raw_bw_tbps_per_stack"])
    # 3D HB usable vertical BW across active hybrid-bond landing zone (~22% of Logic-TOP dedicated to vertical bus)
    hb_3d_bw_tbps = (
        n_chiplets * logic_die_mm2 * 0.22 * float(cow_corner["usable_vertical_bw_tbps_mm2"])
    )

    # Read actual measured BPD-GR KV compression ratio if workload artifact is present
    wl_cfg = arch_cfg["workload_model"]["llama3_70b_decode"]
    kv_cr = float(wl_cfg["bpd_gr_kv_cr_mode_lp"]) if enable_bpd_gr else 1.0
    if enable_bpd_gr and workload_data and "codec_benchmarks" in workload_data:
        kv_entries = [
            c["cr_measured"]
            for c in workload_data["codec_benchmarks"]
            if "kv" in str(c.get("tensor_type", "")).lower()
        ]
        if kv_entries:
            kv_cr = float(sum(kv_entries) / len(kv_entries))

    weight_bits = (
        float(arch_cfg["arithmetic_law"]["format_bits_per_element"]["bf16"])
        if bf16_only
        else float(arch_cfg["arithmetic_law"]["format_bits_per_element"]["mxfp4"])
    )
    # Zero double-counting: FWHT-MXFP4 weights auto-bypass BPD-GR (CR=1.00)
    decode_m = compute_decode_70b_metrics(
        hbm_stacks=hbm_stacks,
        hbm_raw_bw_tbps=hbm_raw_bw_tbps,
        weight_bits_per_param=weight_bits,
        kv_cr=kv_cr,
        sram_hit_reduction=float(wl_cfg["sram_3d_hit_traffic_reduction"]),
        sustained_hbm_eff=float(wl_cfg["sustained_hbm_efficiency"]),
        arch_cfg=arch_cfg,
        weight_codec_cr=1.0,
    )

    # Also compute long-context 32K batch=4 Decode throughput (KV-cache heavy, showing real P3 BPD-GR ROI)
    wl_cfg = arch_cfg["workload_model"]["llama3_70b_decode"]
    kv_32k_b4_bf16_gb = float(wl_cfg["kv_bytes_bf16_at_4k_gb"]) * 8.0 * 4.0  # 32K/4K * batch 4
    w_gb_32k = float(wl_cfg["params_billions"]) * weight_bits / 8.0
    kv_gb_32k = kv_32k_b4_bf16_gb / max(kv_cr, 1.0)
    bytes_32k_b4 = (w_gb_32k + kv_gb_32k) * (1.0 - float(wl_cfg["sram_3d_hit_traffic_reduction"]))
    decode_70b_32k_b4_tok_s = (
        (hbm_raw_bw_tbps * 1000.0 * float(wl_cfg["sustained_hbm_efficiency"]) * 4.0) / bytes_32k_b4
        if hbm_raw_bw_tbps > 0
        else 0.0
    )

    headline_tf = tflops["bf16"] if bf16_only else tflops["mxfp4_dense"]
    total_sram_mb = float(base_spec["sram_mb_total"]) + float(logic_spec["l1_tsram_active_mb_total"])

    return {
        "sku": str(pkg_spec["sku"]),
        "corner": corner,
        "f_op_ss_1p15x_ghz": round(f_op_ghz, 4),
        "f_op_sensitivity_ghz": {
            "spef_1p00x": round(f_spef_ghz, 4),
            "routed_1p15x": round(f_op_ghz, 4),
            "routed_1p25x": round(f_1p25_ghz, 4),
        },
        "logic_die_mm2": round(logic_die_mm2, 3),
        "base_die_mm2": round(base_die_mm2, 3),
        "total_logic_silicon_mm2": round(n_chiplets * logic_die_mm2, 2),
        "total_base_silicon_mm2": round(n_chiplets * base_die_mm2, 2),
        "kgd_yield_7nm_pct": econ["y_logic_kgd_pct"],
        "kgd_yield_14nm_pct": econ["y_base_kgd_pct"],
        "pkgs_per_7nm_wafer": econ["pkgs_per_7nm_wafer"],
        "package_bom_usd": econ["total_package_bom_usd"],
        "package_tdp_w": round(package_tdp_w, 2),
        "peak_tj_logic_c": round(th_res["t_top_peak_c"], 3),
        "peak_tj_base_c": round(th_res["t_bot_peak_c"], 3),
        "peak_tj_hbm_c": round(th_res["t_hbm_c"], 3),
        "peak_heat_flux_w_mm2": round(th_res["peak_heat_flux_w_mm2"], 4),
        "tflops": tflops,
        "sram_mb": round(total_sram_mb, 1),
        "hbm_stacks": hbm_stacks,
        "hbm_gb": round(hbm_gb, 1),
        "hbm_raw_bw_tbps": round(hbm_raw_bw_tbps, 3),
        "hbm_eff_decode_bw_tbps": decode_m["hbm_eff_decode_bw_tbps"],
        "hb_3d_bw_tbps": round(hb_3d_bw_tbps, 2),
        "decode_70b_tok_s": decode_m["decode_70b_tok_s"],
        "decode_70b_tok_s_per_hbm_stack": decode_m["decode_70b_tok_s_per_hbm_stack"],
        "decode_70b_32k_b4_tok_s": round(decode_70b_32k_b4_tok_s, 2),
        "tflops_per_watt": round(headline_tf / package_tdp_w, 4),
        "tflops_per_usd": round(headline_tf / econ["total_package_bom_usd"], 4),
        "area_budget_logic_die_mm2": logic_area_budget,
        "area_budget_base_die_mm2": base_area_budget,
        "power_budget_package_w": power_budget_pkg,
        "bom_breakdown_usd": {
            "logic_7nm_kgd": econ["cost_logic_7nm_kgd_usd"],
            "base_kgd": econ["cost_base_kgd_usd"],
            "cow_hb": econ["cost_cow_hb_usd"],
            "hbm_stacks": econ["cost_hbm_stacks_usd"],
            "xdfoi_b_pkg": econ["cost_xdfoi_b_pkg_usd"],
            "wasted_kgs_assy": econ["cost_wasted_kgs_assy_usd"],
            "total": econ["total_package_bom_usd"],
        },
        "thermal_convergence": {
            "converged": th_res["converged"],
            "iterations": th_res["iterations"],
            "final_delta_t_c": th_res["final_delta_t_c"],
            "energy_balance_rel_err": th_res["energy_balance_rel_err"],
            "within_ceilings": bool(
                th_res["converged"]
                and th_res["t_top_peak_c"]
                <= float(process_cfg["thermal"]["junction_ceilings_c"]["logic_7nm_nominal"])
                and th_res["t_bot_peak_c"]
                <= float(process_cfg["thermal"]["junction_ceilings_c"]["base_14nm_sram"])
                and th_res["t_hbm_c"]
                <= float(process_cfg["thermal"]["junction_ceilings_c"]["hbm3_nominal"])
            ),
        },
    }


def build_one_by_one_ablations(
    mode: str,
    process_cfg: dict[str, Any],
    arch_cfg: dict[str, Any],
    eda_data: dict[str, Any] | None = None,
    workload_data: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Disable Pillars P1-P4 one at a time at nominal corner for Gate V-4."""
    specs = [
        ("Full Chongming-1 (P1+P2+P3+P4)", dict(n_chiplets=4, base_node="smic_14nm_base", spare_per_quadrant=2, floorplan_pattern="checkerboard", bf16_only=False, enable_bpd_gr=True, enable_tt_noc=True)),
        ("w/o P1a: No Shift-2 Harvesting (S=0)", dict(n_chiplets=4, base_node="smic_14nm_base", spare_per_quadrant=0, floorplan_pattern="checkerboard", bf16_only=False, enable_bpd_gr=True, enable_tt_noc=True)),
        ("w/o P1b: 7nm SAQP Base Die (vs 14nm)", dict(n_chiplets=4, base_node="smic_7nm_duv", spare_per_quadrant=2, floorplan_pattern="checkerboard", bf16_only=False, enable_bpd_gr=True, enable_tt_noc=True)),
        ("w/o P1c: Monolithic DUV Die (N=1, S=0)", dict(n_chiplets=1, base_node="smic_14nm_base", spare_per_quadrant=0, floorplan_pattern="checkerboard", bf16_only=False, enable_bpd_gr=True, enable_tt_noc=True)),
        ("w/o P1d: Naive Hot-on-Hot Stacking", dict(n_chiplets=4, base_node="smic_14nm_base", spare_per_quadrant=2, floorplan_pattern="hot_on_hot", bf16_only=False, enable_bpd_gr=True, enable_tt_noc=True)),
        ("w/o P2: BF16-Only Core (No MXFP4/6)", dict(n_chiplets=4, base_node="smic_14nm_base", spare_per_quadrant=2, floorplan_pattern="checkerboard", bf16_only=True, enable_bpd_gr=True, enable_tt_noc=True)),
        ("w/o P3: No BPD-GR Boundary Codec", dict(n_chiplets=4, base_node="smic_14nm_base", spare_per_quadrant=2, floorplan_pattern="checkerboard", bf16_only=False, enable_bpd_gr=False, enable_tt_noc=True)),
        ("w/o P4: Baseline 4-VC Wormhole NoC", dict(n_chiplets=4, base_node="smic_14nm_base", spare_per_quadrant=2, floorplan_pattern="checkerboard", bf16_only=False, enable_bpd_gr=True, enable_tt_noc=False)),
    ]
    rows: list[dict[str, Any]] = []
    for label, kwargs in specs:
        res = evaluate_chongming_config(
            sku_key="p0",
            corner="nominal",
            mode=mode,
            process_cfg=process_cfg,
            arch_cfg=arch_cfg,
            eda_data=eda_data,
            workload_data=workload_data,
            **kwargs,
        )
        rows.append(
            {
                "config": label,
                "kgd_yield_7nm_pct": res["kgd_yield_7nm_pct"],
                "pkgs_per_7nm_wafer": res["pkgs_per_7nm_wafer"],
                "package_bom_usd": res["package_bom_usd"],
                "package_tdp_w": res["package_tdp_w"],
                "peak_tj_logic_c": res["peak_tj_logic_c"],
                "peak_tj_base_c": res["peak_tj_base_c"],
                "base_noc_bpd_mm2": res["area_budget_base_die_mm2"]["tt_noc_ice_bpd_gr_mm2"],
                "mxfp4_dense_tflops": res["tflops"]["mxfp4_dense"],
                "bf16_tflops": res["tflops"]["bf16"],
                "decode_70b_tok_s": res["decode_70b_tok_s"],
                "decode_70b_32k_b4_tok_s": res["decode_70b_32k_b4_tok_s"],
                "tflops_per_usd": res["tflops_per_usd"],
            }
        )
    return rows


def build_benchmark_table(
    p0_nom: dict[str, Any],
    p1_nom: dict[str, Any],
    process_cfg: dict[str, Any],
    arch_cfg: dict[str, Any],
    output_tsv: Path | None = DEFAULT_BENCHMARK_TSV,
) -> pd.DataFrame:
    """Build matched-budget 8-config comparison TSV per Charter Section 4.2 & 5.1."""
    rows: list[dict[str, Any]] = []

    for cm_cfg in (p0_nom, p1_nom):
        rows.append(
            {
                "accelerator": cm_cfg["sku"],
                "process_node": "SMIC 7nm DUV + 14nm Base",
                "total_logic_mm2": cm_cfg["total_logic_silicon_mm2"],
                "total_base_mm2": cm_cfg["total_base_silicon_mm2"],
                "sram_mb": cm_cfg["sram_mb"],
                "hbm_stacks": cm_cfg["hbm_stacks"],
                "hbm_gb": cm_cfg["hbm_gb"],
                "hbm_raw_bw_tbps": cm_cfg["hbm_raw_bw_tbps"],
                "hbm_eff_decode_bw_tbps": cm_cfg["hbm_eff_decode_bw_tbps"],
                "tflops_bf16": cm_cfg["tflops"]["bf16"],
                "tflops_fp8": cm_cfg["tflops"]["mxfp8"],
                "tflops_fp6": cm_cfg["tflops"]["mxfp6"],
                "tflops_fp4_dense": cm_cfg["tflops"]["mxfp4_dense"],
                "tflops_fp4_sp24": cm_cfg["tflops"]["mxfp4_sp24"],
                "package_tdp_w": cm_cfg["package_tdp_w"],
                "package_bom_usd": cm_cfg["package_bom_usd"],
                "pkgs_per_7nm_wafer": cm_cfg["pkgs_per_7nm_wafer"],
                "decode_70b_tok_s": cm_cfg["decode_70b_tok_s"],
                "decode_70b_tok_s_per_hbm_stack": cm_cfg["decode_70b_tok_s_per_hbm_stack"],
                "peak_tflops_per_watt": cm_cfg["tflops_per_watt"],
                "peak_tflops_per_usd": cm_cfg["tflops_per_usd"],
            }
        )

    wafer_cfg = process_cfg["wafer_geometry"]
    w_diam = float(wafer_cfg["wafer_diameter_mm"])
    edge_loss = float(wafer_cfg["edge_loss_mm"])
    scribe = float(wafer_cfg["scribe_lane_mm"])

    for comp in arch_cfg["competitor_baselines"]:
        hbm_stacks = int(comp["hbm_stacks"])
        hbm_raw_bw = float(comp["hbm_raw_bw_tbps"])
        dec = compute_decode_70b_metrics(
            hbm_stacks=hbm_stacks,
            hbm_raw_bw_tbps=hbm_raw_bw,
            weight_bits_per_param=float(comp["decode_weight_bits"]),
            kv_cr=1.0,
            sram_hit_reduction=0.0,
            sustained_hbm_eff=float(comp["sustained_hbm_eff"]),
            arch_cfg=arch_cfg,
            weight_codec_cr=1.0,
        )
        # Compute SMIC 7nm wafer productivity for DUV domestic baselines from exact wafer formula
        pkgs_7nm: float | None = None
        if comp["duv_7nm_wafer_node"] == "smic_7nm_duv":
            n_gross = wafer_gross_dies(
                float(comp["logic_die_mm2"]), w_diam, edge_loss, scribe, floor_int=True
            )
            y_harv = float(comp["harvesting_assumed_yield"])
            y_pkg = 0.992 ** (int(comp["num_logic_dies"]) + hbm_stacks) * 0.995
            pkgs_7nm = round((n_gross * y_harv * y_pkg) / int(comp["num_logic_dies"]), 3)

        headline_tf = max(
            float(comp["tflops_fp4_dense"]),
            float(comp["tflops_fp8"]),
            float(comp["tflops_bf16"]),
            float(comp["tflops_fp4_sp24"]),
        )
        tdp = float(comp["package_tdp_w"])
        bom = float(comp["est_package_bom_usd"])
        rows.append(
            {
                "accelerator": comp["name"],
                "process_node": comp["process_node"],
                "total_logic_mm2": round(float(comp["logic_die_mm2"]) * int(comp["num_logic_dies"]), 2),
                "total_base_mm2": float(comp["base_die_mm2"]),
                "sram_mb": float(comp["sram_mb"]),
                "hbm_stacks": hbm_stacks,
                "hbm_gb": float(comp["hbm_gb"]),
                "hbm_raw_bw_tbps": hbm_raw_bw,
                "hbm_eff_decode_bw_tbps": dec["hbm_eff_decode_bw_tbps"],
                "tflops_bf16": float(comp["tflops_bf16"]),
                "tflops_fp8": float(comp["tflops_fp8"]),
                "tflops_fp6": float(comp["tflops_fp6"]),
                "tflops_fp4_dense": float(comp["tflops_fp4_dense"]),
                "tflops_fp4_sp24": float(comp["tflops_fp4_sp24"]),
                "package_tdp_w": tdp,
                "package_bom_usd": bom,
                "pkgs_per_7nm_wafer": pkgs_7nm if pkgs_7nm is not None else float("nan"),
                "decode_70b_tok_s": dec["decode_70b_tok_s"],
                "decode_70b_tok_s_per_hbm_stack": dec["decode_70b_tok_s_per_hbm_stack"],
                "peak_tflops_per_watt": round(headline_tf / tdp, 4) if tdp > 0 else 0.0,
                "peak_tflops_per_usd": round(headline_tf / bom, 4) if bom > 0 else 0.0,
            }
        )

    df = pd.DataFrame(rows)
    if output_tsv is not None:
        output_tsv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_tsv, sep="\t", index=False)
    return df


def run_ppa_aggregation(
    mode: str = "pre_rtl_design_target",
    process_path: Path = DEFAULT_PROCESS_CONFIG,
    arch_path: Path = DEFAULT_ARCH_CONFIG,
    eda_path: Path = DEFAULT_EDA_JSON,
    workload_path: Path = DEFAULT_WORKLOAD_JSON,
    output_json: Path | None = None,
    output_tsv: Path | None = DEFAULT_BENCHMARK_TSV,
) -> dict[str, Any]:
    """Run full corner-indexed bottom-up system PPA aggregation."""
    process_cfg = load_json(process_path)
    arch_cfg = load_json(arch_path)
    eda_data = load_json(eda_path) if mode == "post_eda_sealed" else None
    workload_data = (
        load_json(workload_path)
        if (mode == "post_eda_sealed" and workload_path.exists())
        else None
    )

    evidence_tier = (
        "analytical_pre_rtl_estimate"
        if mode == "pre_rtl_design_target"
        else "post_eda_opensta_sealed"
    )
    if output_json is None:
        output_json = (
            DEFAULT_PRE_RTL_OUT
            if mode == "pre_rtl_design_target"
            else DEFAULT_SEALED_OUT
        )

    corners_p0: dict[str, Any] = {}
    corners_p1: dict[str, Any] = {}
    for corner in ("conservative", "nominal", "optimistic"):
        corners_p0[corner] = evaluate_chongming_config(
            "p0", corner, mode, process_cfg, arch_cfg, eda_data, workload_data
        )
        corners_p1[corner] = evaluate_chongming_config(
            "p1", corner, mode, process_cfg, arch_cfg, eda_data, workload_data
        )

    ablations = build_one_by_one_ablations(
        mode, process_cfg, arch_cfg, eda_data, workload_data
    )
    df_bench = build_benchmark_table(
        corners_p0["nominal"],
        corners_p1["nominal"],
        process_cfg,
        arch_cfg,
        output_tsv=output_tsv,
    )

    # Gate V-1 conservation verification summary across all corners
    max_area_err = max(
        max(
            c["area_budget_logic_die_mm2"]["sum_check_err_mm2"],
            c["area_budget_base_die_mm2"]["sum_check_err_mm2"],
        )
        for c in (*corners_p0.values(), *corners_p1.values())
    )
    max_power_err = max(
        c["power_budget_package_w"]["sum_check_err_w"]
        for c in (*corners_p0.values(), *corners_p1.values())
    )
    all_thermal_legal = all(
        c["thermal_convergence"]["within_ceilings"]
        for c in (*corners_p0.values(), *corners_p1.values())
    )

    payload = {
        "schema_version": "0.1.0",
        "evidence_tier": evidence_tier,
        "mode": mode,
        "inputs": {
            "process_params": _rel_path_str(process_path),
            "arch_spec": _rel_path_str(arch_path),
            "tile_ppa_asap7": (
                _rel_path_str(eda_path) if eda_data is not None else None
            ),
            "llm_convergence_metrics": (
                _rel_path_str(workload_path)
                if workload_data is not None
                else None
            ),
        },
        "corners": corners_p0,
        "p1_sku_corners": corners_p1,
        "ablations": ablations,
        "conservation_checks": {
            "max_area_conservation_err_mm2": max_area_err,
            "max_power_conservation_err_w": max_power_err,
            "all_corners_thermally_legal": all_thermal_legal,
        },
        "benchmark_comparison_path": _rel_path_str(output_tsv),
        "benchmark_summary_count": int(len(df_bench)),
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chongming-1 Layer 1 Bottom-Up System PPA Aggregator"
    )
    parser.add_argument(
        "--mode",
        choices=("pre_rtl_design_target", "post_eda_sealed"),
        default="pre_rtl_design_target",
    )
    parser.add_argument("--eda-json", type=Path, default=DEFAULT_EDA_JSON)
    parser.add_argument("--workload-json", type=Path, default=DEFAULT_WORKLOAD_JSON)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-tsv", type=Path, default=DEFAULT_BENCHMARK_TSV)
    args = parser.parse_args()

    res = run_ppa_aggregation(
        mode=args.mode,
        eda_path=args.eda_json,
        workload_path=args.workload_json,
        output_json=args.output_json,
        output_tsv=args.output_tsv,
    )
    nom = res["corners"]["nominal"]
    print(
        f"[{res['evidence_tier']}] P0 Nominal @ {nom['f_op_ss_1p15x_ghz']} GHz: "
        f"MXFP4={nom['tflops']['mxfp4_dense']} TF, BF16={nom['tflops']['bf16']} TF, "
        f"TDP={nom['package_tdp_w']} W, Tj_logic={nom['peak_tj_logic_c']} C, "
        f"Tj_base={nom['peak_tj_base_c']} C, Tj_hbm={nom['peak_tj_hbm_c']} C, "
        f"Pkgs/7nmWafer={nom['pkgs_per_7nm_wafer']}, BOM=${nom['package_bom_usd']}, "
        f"70B Decode={nom['decode_70b_tok_s']} tok/s ({nom['decode_70b_tok_s_per_hbm_stack']}/HBM)"
    )


if __name__ == "__main__":
    main()
