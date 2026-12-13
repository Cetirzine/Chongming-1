#!/usr/bin/env python3
"""
Chongming-1 (CM1-DUV) — Master ASAP7 7nm EDA Orchestrator (Charter v0.1.0).

Runs the full verified local EDA chain:
  1. Yosys+Slang+Booth+ASAP7 Adder Map+DFFLibMap+ABC Pareto sweep (`run_yosys_asap7.py`)
  2. Rent's-rule + fanout calibrated IEEE 1481 SPEF generation (`gen_wire_spef.py`)
  3. Verilator 5.055 gate-level VCD simulation + OpenSTA 3.2.0 SS+TT timing & VCD power
     (`run_gate_vcd_power.py` + `run_opensta.py`)
  4. Optional EQY formal RTL-vs-ASAP7-gate equivalence (`run_eqy.py`)

Modes:
  --smoke : End-to-end self-contained verification on `eda/tests/smoke_mac16.sv` ->
            `artifacts/eda/eda_infra_smoke.json`
  --suite : Full 9-module Charter v0.1.0 suite -> `artifacts/eda/tile_ppa_asap7.json`
            (exact schema_version "0.1.0" per Section 4.2)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import pathlib
import subprocess
import sys
from typing import Dict, List, Optional

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import gen_wire_spef  # noqa: E402
import run_eqy  # noqa: E402
import run_gate_vcd_power  # noqa: E402
import run_opensta  # noqa: E402
import run_yosys_asap7  # noqa: E402

PKG_TYPES = REPO_ROOT / "rtl/common/pkg_cm1_types.sv"
PKG_ARITH = REPO_ROOT / "rtl/core/pkg_cm1_arith.sv"
FP32_PIPE = REPO_ROOT / "rtl/core/cm1_fp32_add_pipe.sv"
DEFAULT_PARETO_PS = [500.0, 625.0, 667.0, 750.0, 1000.0]

# Canonical 9-module Charter v0.1.0 manifest (includes Wave 2C pkg_cm1_arith + cm1_fp32_add_pipe)
CHARTER_MODULES: Dict[str, Dict] = {
    "mx_bdpu_lane": {
        "rtl": [PKG_TYPES, PKG_ARITH, FP32_PIPE, REPO_ROOT / "rtl/core/mx_bdpu_lane.sv"],
        "eqy": True,
    },
    "bf16_baseline_lane": {
        "rtl": [PKG_TYPES, PKG_ARITH, FP32_PIPE, REPO_ROOT / "rtl/core/bf16_baseline_lane.sv"],
        "eqy": True,
    },
    "fwht32_unit": {
        "rtl": [PKG_TYPES, REPO_ROOT / "rtl/core/fwht32_unit.sv"],
        "eqy": True,
    },
    "sr_philox": {
        "rtl": [PKG_TYPES, REPO_ROOT / "rtl/core/sr_philox.sv"],
        "eqy": True,
    },
    "bpd_gr_lane": {
        "rtl": [PKG_TYPES, REPO_ROOT / "rtl/fabric/bpd_gr_lane.sv"],
        "eqy": True,
    },
    "tt_noc_router": {
        "rtl": [PKG_TYPES, PKG_ARITH, FP32_PIPE, REPO_ROOT / "rtl/fabric/tt_noc_router.sv"],
        "eqy": False,
    },
    "noc_baseline_vc_router": {
        "rtl": [PKG_TYPES, REPO_ROOT / "rtl/fabric/noc_baseline_vc_router.sv"],
        "eqy": False,
    },
    "shift2_remapper": {
        "rtl": [PKG_TYPES, REPO_ROOT / "rtl/fabric/shift2_remapper.sv"],
        "eqy": True,
    },
    "tile_top": {
        "rtl": [
            PKG_TYPES,
            PKG_ARITH,
            FP32_PIPE,
            REPO_ROOT / "rtl/core/mx_bdpu_lane.sv",
            REPO_ROOT / "rtl/core/fwht32_unit.sv",
            REPO_ROOT / "rtl/core/sr_philox.sv",
            REPO_ROOT / "rtl/core/sram_bank_wrap.sv",
            REPO_ROOT / "rtl/fabric/bpd_gr_lane.sv",
            REPO_ROOT / "rtl/fabric/tt_noc_router.sv",
            REPO_ROOT / "rtl/fabric/shift2_remapper.sv",
            REPO_ROOT / "rtl/fabric/tile_top.sv",
        ],
        "eqy": False,
    },
}


def query_tool_versions() -> Dict[str, str]:
    def run_v(cmd: List[str]) -> str:
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            out = (p.stdout or p.stderr).strip().splitlines()
            return out[0] if out else "unknown"
        except Exception:
            return "unknown"

    return {
        "yosys": run_v([str(REPO_ROOT / ".eda_tools/oss-cad-suite/bin/yosys"), "-V"]),
        "opensta": run_v([str(REPO_ROOT / ".eda_tools/bin/sta"), "-version"]),
        "verilator": run_v([str(REPO_ROOT / ".eda_tools/oss-cad-suite/bin/verilator"), "--version"]),
        "eqy": run_v([str(REPO_ROOT / ".eda_tools/oss-cad-suite/bin/eqy"), "--version"]),
        "sby": run_v([str(REPO_ROOT / ".eda_tools/oss-cad-suite/bin/sby"), "--version"]),
    }


def evaluate_module(
    mod_name: str,
    rtl_files: List[pathlib.Path],
    work_dir: pathlib.Path,
    vt: str = "RVT",
    nominal_target_ps: float = 667.0,
    pareto_periods_ps: List[float] = DEFAULT_PARETO_PS,
    cycles: int = 256,
    stim_npz: Optional[pathlib.Path] = None,
    run_eqy_flag: bool = False,
    verify_spef_shift: bool = False,
    include_dirs: Optional[List[pathlib.Path]] = None,
    build_jobs: int = 4,
) -> Dict:
    mod_work = work_dir / mod_name
    synth_dir = mod_work / "synth"
    spef_dir = mod_work / "spef"
    vcd_dir = mod_work / "vcd"

    # Ensure nominal_target_ps is included in pareto_periods_ps
    periods = sorted(set(list(pareto_periods_ps) + [nominal_target_ps]))
    pareto_records: List[Dict] = []
    nominal_synth: Optional[Dict] = None
    nominal_spef: Optional[pathlib.Path] = None
    nominal_spef_meta: Optional[Dict] = None

    stdcell_lib_tt = run_yosys_asap7.get_merged_lib(vt, "TT")

    for p_ps in periods:
        sres = run_yosys_asap7.synthesize_one(
            top=mod_name,
            rtl_files=rtl_files,
            out_dir=synth_dir,
            target_ps=p_ps,
            vt=vt,
            synth_corner="SS",
            include_dirs=include_dirs,
        )
        netlist = pathlib.Path(sres["netlist_path"])
        spef_path = spef_dir / f"{mod_name}_{vt}_{int(round(p_ps))}ps.spef"
        spef_meta = gen_wire_spef.generate_spef(
            verilog_path=netlist,
            spef_out_path=spef_path,
            top_module=mod_name,
            stdcell_lib=stdcell_lib_tt,
            area_um2_override=sres["area_um2"]["total_cell"],
        )

        # Quick dual-corner STA for every Pareto point (default activity)
        sta_pt = run_opensta.run_dual_corner_sta(
            top=mod_name,
            netlist_path=netlist,
            clock_period_ps=p_ps,
            vt=vt,
            spef_path=spef_path,
        )
        pareto_records.append({
            "target_clock_ps": p_ps,
            "area_total_cell_um2": sres["area_um2"]["total_cell"],
            "cell_count_total": sres["cell_counts"]["total"],
            "ss_crit_path_ps": sta_pt["timing_ss_0p63v_100c"]["crit_path_ps"],
            "ss_fmax_spef_ghz": sta_pt["timing_ss_0p63v_100c"]["fmax_spef_ghz"],
            "ss_fmax_routed_1p15x_ghz": sta_pt["timing_ss_0p63v_100c"]["fmax_routed_1p15x_ghz"],
            "tt_fmax_spef_ghz": sta_pt["timing_tt_0p70v_25c"]["fmax_spef_ghz"],
            "tt_total_power_default_mw": sta_pt["power_vcd_mw"]["tt_total_mw"],
        })

        if abs(p_ps - nominal_target_ps) < 1e-6:
            nominal_synth = sres
            nominal_spef = spef_path
            nominal_spef_meta = spef_meta

    assert nominal_synth is not None and nominal_spef is not None

    # Gate-level VCD simulation + OpenSTA SS/TT timing + VCD power on nominal design point
    vcd_sta = run_gate_vcd_power.run_gate_vcd_and_power(
        top=mod_name,
        netlist_path=pathlib.Path(nominal_synth["netlist_path"]),
        clock_period_ps=nominal_target_ps,
        work_dir=vcd_dir,
        vt=vt,
        spef_path=nominal_spef,
        cycles=cycles,
        stim_npz=stim_npz,
        min_vcd_coverage_pct=80.0,
        keep_vcd=False,
        verify_spef_shift=verify_spef_shift,
        build_jobs=build_jobs,
    )

    eqy_res = None
    if run_eqy_flag:
        eqy_res = run_eqy.run_eqy_check(
            top=mod_name,
            rtl_files=rtl_files,
            gate_netlist=pathlib.Path(nominal_synth["netlist_path"]),
            vt=vt,
            include_dirs=include_dirs,
        )
        if eqy_res["status"] != "PASS":
            raise RuntimeError(f"EQY failed for {mod_name}: {eqy_res['log_tail']}")

    return {
        "pdk": "ASAP7_75t_28",
        "vt": vt,
        "target_clock_ps": nominal_target_ps,
        "netlist_path": str(pathlib.Path(nominal_synth["netlist_path"]).relative_to(REPO_ROOT))
        if pathlib.Path(nominal_synth["netlist_path"]).is_relative_to(REPO_ROOT)
        else nominal_synth["netlist_path"],
        "spef_path": str(nominal_spef.relative_to(REPO_ROOT))
        if nominal_spef.is_relative_to(REPO_ROOT)
        else str(nominal_spef),
        "area_um2": nominal_synth["area_um2"],
        "cell_counts": nominal_synth["cell_counts"],
        "area_conservation_diff_pct": nominal_synth["area_conservation_diff_pct"],
        "timing_ss_0p63v_100c": vcd_sta["timing_ss_0p63v_100c"],
        "timing_tt_0p70v_25c": vcd_sta["timing_tt_0p70v_25c"],
        "power_vcd_mw": vcd_sta["power_vcd_mw"],
        "spef_summary": nominal_spef_meta,
        "spef_verification": vcd_sta["spef_verification"],
        "gate_sim_meta": vcd_sta["gate_sim_meta"],
        "eqy": eqy_res,
        "pareto_sweep": pareto_records,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Chongming-1 Master ASAP7 7nm EDA Orchestrator")
    ap.add_argument("--smoke", action="store_true", help="Run verified end-to-end smoke test on smoke_mac16.sv")
    ap.add_argument("--suite", action="store_true", help="Run Charter v0.1.0 9-module suite")
    ap.add_argument("--modules", default=None, help="Comma-separated subset of Charter modules")
    ap.add_argument("--vt", choices=["RVT", "LVT"], default="RVT")
    ap.add_argument("--nominal-ps", type=float, default=667.0)
    ap.add_argument("--pareto", default="500,625,667,750,1000")
    ap.add_argument("--cycles", type=int, default=256)
    ap.add_argument("--stim-npz", type=pathlib.Path, default=None)
    ap.add_argument("--skip-eqy", action="store_true")
    ap.add_argument("-j", "--jobs", type=int, default=4, help="Max concurrent module workers (<=4)")
    ap.add_argument("--work-dir", type=pathlib.Path, default=REPO_ROOT / "eda/work")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    pareto_ps = [float(x.strip()) for x in args.pareto.split(",") if x.strip()]
    versions = query_tool_versions()

    if args.smoke:
        smoke_rtl = [REPO_ROOT / "eda/tests/smoke_mac16.sv"]
        out_path = args.out or (REPO_ROOT / "artifacts/eda/eda_infra_smoke.json")
        mod_res = evaluate_module(
            mod_name="smoke_mac16",
            rtl_files=smoke_rtl,
            work_dir=args.work_dir / "smoke",
            vt=args.vt,
            nominal_target_ps=args.nominal_ps,
            pareto_periods_ps=pareto_ps,
            cycles=args.cycles,
            stim_npz=args.stim_npz,
            run_eqy_flag=not args.skip_eqy,
            verify_spef_shift=True,
        )
        # Hard smoke assertions
        assert mod_res["timing_ss_0p63v_100c"]["fmax_spef_ghz"] > 0.0
        assert mod_res["timing_tt_0p70v_25c"]["fmax_spef_ghz"] > 0.0
        assert mod_res["power_vcd_mw"]["vcd_coverage_pct"] >= 80.0
        assert mod_res["spef_verification"]["spef_shifted_realistically"] is True
        if not args.skip_eqy:
            assert mod_res["eqy"]["status"] == "PASS"

        receipt = {
            "schema_version": "0.1.0",
            "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "status": "PASS",
            "tool_versions": versions,
            "modules": {"smoke_mac16": mod_res},
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"[run_full_eda] SMOKE PASS -> {out_path.relative_to(REPO_ROOT)}")
        return 0

    # Charter suite mode
    selected = (
        [m.strip() for m in args.modules.split(",") if m.strip()]
        if args.modules
        else list(CHARTER_MODULES.keys())
    )
    out_path = args.out or (REPO_ROOT / "artifacts/eda/tile_ppa_asap7.json")
    for m in selected:
        if m not in CHARTER_MODULES:
            raise ValueError(f"Unknown module {m}. Valid: {list(CHARTER_MODULES.keys())}")
        missing = [str(p) for p in CHARTER_MODULES[m]["rtl"] if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing RTL files for {m}: {missing}")

    workers = max(1, min(4, args.jobs, len(selected)))
    per_mod_build_jobs = 1 if workers > 1 else 4
    modules_out: Dict[str, Dict] = {}

    def _run_one(mod_name: str):
        spec = CHARTER_MODULES[mod_name]
        print(f"[run_full_eda] Starting {mod_name} (vt={args.vt}, pareto={pareto_ps}, cycles={args.cycles})...", flush=True)
        res = evaluate_module(
            mod_name=mod_name,
            rtl_files=spec["rtl"],
            work_dir=args.work_dir / "suite",
            vt=args.vt,
            nominal_target_ps=args.nominal_ps,
            pareto_periods_ps=pareto_ps,
            cycles=args.cycles,
            stim_npz=args.stim_npz,
            run_eqy_flag=(spec["eqy"] and not args.skip_eqy),
            verify_spef_shift=(mod_name == "tile_top"),
            include_dirs=[REPO_ROOT / "rtl/common", REPO_ROOT / "rtl/core", REPO_ROOT / "rtl/fabric"],
            build_jobs=per_mod_build_jobs,
        )
        ss = res["timing_ss_0p63v_100c"]
        pw = res["power_vcd_mw"]
        print(
            f"[run_full_eda] DONE {mod_name}: cells={res['cell_counts']['total']} "
            f"(macros={res['cell_counts']['macros']}), area={res['area_um2']['total_cell']:.2f} um^2, "
            f"SS fmax={ss['fmax_spef_ghz']:.3f} GHz (1.15x={ss['fmax_routed_1p15x_ghz']:.3f}), "
            f"VCD cov={pw['vcd_coverage_pct']}%, TT pwr={pw['tt_total_mw']:.3f} mW",
            flush=True,
        )
        return mod_name, res

    if workers == 1:
        for m in selected:
            k, v = _run_one(m)
            modules_out[k] = v
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_one, m) for m in selected]
            for fut in concurrent.futures.as_completed(futs):
                k, v = fut.result()
                modules_out[k] = v

    # Preserve canonical Charter module order
    ordered_modules = {m: modules_out[m] for m in selected}

    payload = {
        "schema_version": "0.1.0",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "tool_versions": versions,
        "modules": ordered_modules,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[run_full_eda] SUITE COMPLETE ({len(modules_out)} modules) -> {out_path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
