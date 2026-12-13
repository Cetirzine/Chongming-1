#!/usr/bin/env python3
"""
Chongming-1 (CM1-DUV) — Standalone OpenSTA 3.2.0 Dual-Corner Timing & VCD Power Runner.

Enforces all Charter v0.1.0 OpenSTA 3.2.0 guardrails:
  - Strict unit isolation: reads ASAP7 stdcell merged .lib (1ps/1ff/1pW) and fakeram7 .lib
    (1ns/1pf/1uW) as SEPARATE read_liberty commands.
  - Uses eda/constraints/tile_base.sdc (NO OpenROAD-only set_wire_rc or remove_from_collection).
  - Loads Rent's-rule/fanout-calibrated IEEE 1481 SPEF via native `read_spef`.
  - Runs BOTH SS (0.63V, 100C) and TT (0.70V, 25C) corners.
  - Supports gate-level `read_vcd` + `report_activity_annotation` (`vcd_coverage_pct` extraction)
    as well as default toggle activity.
  - Computes WNS, TNS, reg2reg critical path delay, fmax_spef_ghz, fmax_routed_1p15x_ghz,
    fmax_routed_1p25x_ghz, and full mW power breakdown (internal/switching/leakage + SRAM).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
STA_BIN = REPO_ROOT / ".eda_tools/bin/sta"
MERGED_DIR = REPO_ROOT / ".eda_tools/pdk/asap7_merged"
BASE_SDC = REPO_ROOT / "eda/constraints/tile_base.sdc"
FAKERAM_LIB = (
    REPO_ROOT
    / ".eda_tools/repos/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/fakeram7_256x256.lib"
)


def get_tool_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    })
    return env


def parse_sta_slack_and_path(txt: str, clock_period_ps: float) -> Dict:
    """Parse WNS, TNS, and critical path delay from OpenSTA output."""
    m_wns = re.search(r"wns\s+(?:max\s+)?([-+]?[0-9.eE+-]+)", txt)
    m_tns = re.search(r"tns\s+(?:max\s+)?([-+]?[0-9.eE+-]+)", txt)
    wns_ps = float(m_wns.group(1)) if m_wns else 0.0
    tns_ps = float(m_tns.group(1)) if m_tns else 0.0

    # Parse reg2reg path section first, then overall path section
    def parse_path_block(section: str) -> Dict:
        if "No paths found." in section or not section.strip():
            return {"found": False}
        m_arr = re.search(r"([-+]?[0-9.]+)\s+data arrival time", section)
        m_req = re.search(r"([-+]?[0-9.]+)\s+data required time", section)
        m_slk = re.search(r"([-+]?[0-9.]+)\s+slack\s+\((MET|VIOLATED)\)", section)
        m_start = re.search(r"Startpoint:\s+(.+)", section)
        m_end = re.search(r"Endpoint:\s+(.+)", section)
        if not m_slk:
            return {"found": False}
        slack = float(m_slk.group(1))
        arr = float(m_arr.group(1)) if m_arr else None
        req = float(m_req.group(1)) if m_req else None
        # Effective single-cycle minimum clock period T_min = clock_period_ps - slack
        # (includes setup + clock uncertainty, exact STA sign-off period)
        crit_path_ps = max(1.0, clock_period_ps - slack)
        return {
            "found": True,
            "arrival_ps": arr,
            "required_ps": req,
            "slack_ps": slack,
            "crit_path_ps": round(crit_path_ps, 3),
            "startpoint": m_start.group(1).strip() if m_start else None,
            "endpoint": m_end.group(1).strip() if m_end else None,
        }

    reg2reg_sec = ""
    overall_sec = ""
    m_r2r = re.search(r"=== REG2REG_START ===(.*?)=== REG2REG_END ===", txt, re.S)
    m_all = re.search(r"=== OVERALL_START ===(.*?)=== OVERALL_END ===", txt, re.S)
    if m_r2r:
        reg2reg_sec = m_r2r.group(1)
    if m_all:
        overall_sec = m_all.group(1)

    r2r = parse_path_block(reg2reg_sec)
    ov = parse_path_block(overall_sec)

    chosen = r2r if r2r.get("found") else ov
    crit_ps = chosen.get("crit_path_ps") if chosen.get("found") else clock_period_ps
    fmax_spef_ghz = 1000.0 / crit_ps if crit_ps and crit_ps > 0 else 0.0

    return {
        "wns_ps": round(wns_ps, 3),
        "tns_ps": round(tns_ps, 3),
        "crit_path_ps": round(crit_ps, 3),
        "crit_path_group": "reg2reg" if r2r.get("found") else "overall",
        "reg2reg_path": r2r,
        "overall_path": ov,
        "fmax_spef_ghz": round(fmax_spef_ghz, 4),
        "fmax_routed_1p15x_ghz": round(fmax_spef_ghz / 1.15, 4),
        "fmax_routed_1p25x_ghz": round(fmax_spef_ghz / 1.25, 4),
    }


def parse_sta_power_mw(txt: str) -> Dict:
    """Parse OpenSTA report_power table (Watts -> mW)."""
    m_blk = re.search(r"=== POWER_START ===(.*?)=== POWER_END ===", txt, re.S)
    sec = m_blk.group(1) if m_blk else txt

    groups = {}
    for gname in ("Sequential", "Combinational", "Clock", "Macro", "Pad", "Total"):
        m = re.search(
            rf"^\s*{gname}\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)",
            sec,
            re.M,
        )
        if m:
            groups[gname.lower()] = {
                "internal_mw": float(m.group(1)) * 1e3,
                "switching_mw": float(m.group(2)) * 1e3,
                "leakage_mw": float(m.group(3)) * 1e3,
                "total_mw": float(m.group(4)) * 1e3,
            }

    tot = groups.get("total", {"internal_mw": 0.0, "switching_mw": 0.0, "leakage_mw": 0.0, "total_mw": 0.0})
    mac = groups.get("macro", {"internal_mw": 0.0, "switching_mw": 0.0, "leakage_mw": 0.0, "total_mw": 0.0})
    return {
        "internal_mw": round(tot["internal_mw"], 6),
        "switching_mw": round(tot["switching_mw"], 6),
        "leakage_mw": round(tot["leakage_mw"], 6),
        "total_mw": round(tot["total_mw"], 6),
        "sram_dynamic_mw": round(mac["internal_mw"] + mac["switching_mw"], 6),
        "sram_leakage_mw": round(mac["leakage_mw"], 6),
        "groups_mw": groups,
    }


def parse_activity_annotation(txt: str) -> Dict:
    """Parse OpenSTA 3.2.0 report_activity_annotation output for VCD coverage percentage."""
    m_blk = re.search(r"=== ACTIVITY_START ===(.*?)=== ACTIVITY_END ===", txt, re.S)
    sec = m_blk.group(1) if m_blk else txt

    counts: Dict[str, int] = {}
    for line in sec.splitlines():
        m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_ -]*?)\s+(\d+)\s*$", line)
        if m:
            key = m.group(1).strip().lower().replace(" ", "_")
            counts[key] = int(m.group(2))

    overall_pct: Optional[float] = None
    direct_vcd_pct: Optional[float] = None
    if counts:
        total = sum(counts.values())
        unann = counts.get("unannotated", 0)
        vcd_cnt = counts.get("vcd", 0)
        if total > 0:
            # Direct VCD coverage (strictly pins annotated directly from VCD, no default fill)
            direct_vcd_pct = 100.0 * vcd_cnt / total
            # Total annotated (VCD + propagated, excluding unannotated/default)
            annotated = total - unann - counts.get("default", 0)
            overall_pct = 100.0 * annotated / total

    # Prefer strict direct VCD coverage if available and >0, else annotated coverage
    reported_pct = direct_vcd_pct if direct_vcd_pct is not None else overall_pct

    return {
        "vcd_coverage_pct": round(reported_pct, 2) if reported_pct is not None else None,
        "direct_vcd_pct": round(direct_vcd_pct, 2) if direct_vcd_pct is not None else None,
        "annotated_incl_propagated_pct": round(overall_pct, 2) if overall_pct is not None else None,
        "counts": counts,
        "raw_report": sec.strip(),
    }


def run_single_corner(
    top: str,
    netlist_path: pathlib.Path,
    vt: str,
    corner: str,
    clock_period_ps: float,
    clk_port: str = "clk",
    spef_path: Optional[pathlib.Path] = None,
    vcd_path: Optional[pathlib.Path] = None,
    vcd_scope: Optional[str] = None,
    macro_libs: Optional[List[pathlib.Path]] = None,
    log_path: Optional[pathlib.Path] = None,
) -> Dict:
    vt_tag = "R" if vt == "RVT" else "L"
    stdcell_lib = MERGED_DIR / f"asap7sc7p5t_{vt}_{corner}.lib"
    if not stdcell_lib.exists():
        raise FileNotFoundError(f"Missing merged Liberty: {stdcell_lib}")

    loaded_macros: List[pathlib.Path] = []
    if macro_libs:
        loaded_macros = [m for m in macro_libs if m.exists()]
    else:
        net_txt = netlist_path.read_text(encoding="utf-8", errors="ignore")
        if "fakeram7_256x256" in net_txt and FAKERAM_LIB.exists():
            loaded_macros = [FAKERAM_LIB]

    tcl_lines = [
        f"read_liberty {stdcell_lib}",
    ]
    for ml in loaded_macros:
        tcl_lines.append(f"read_liberty {ml}")

    tcl_lines.extend([
        f"read_verilog {netlist_path}",
        f"link_design {top}",
        f"set CLK_PORT \"{clk_port}\"",
        f"set CLK_PERIOD_PS {clock_period_ps}",
        f"set DRIVE_CELL \"BUFx2_ASAP7_75t_{vt_tag}\"",
        f"source {BASE_SDC}",
    ])

    if spef_path is not None:
        tcl_lines.append(f"read_spef {spef_path}")

    if vcd_path is not None:
        scope_arg = f"-scope {vcd_scope} " if vcd_scope else ""
        tcl_lines.append(f"read_vcd {scope_arg}{vcd_path}")
        tcl_lines.append('puts "=== ACTIVITY_START ==="')
        tcl_lines.append("report_activity_annotation")
        tcl_lines.append('puts "=== ACTIVITY_END ==="')

    tcl_lines.extend([
        'puts "=== SLACK_START ==="',
        "report_wns -max -digits 3",
        "report_tns -max -digits 3",
        'puts "=== SLACK_END ==="',
        'puts "=== REG2REG_START ==="',
        "if {[llength [all_registers]] > 0} { report_checks -path_group reg2reg -path_delay max -digits 3 } else { puts \"No paths found.\" }",
        'puts "=== REG2REG_END ==="',
        'puts "=== OVERALL_START ==="',
        "report_checks -path_delay max -digits 3",
        'puts "=== OVERALL_END ==="',
        'puts "=== POWER_START ==="',
        "report_power -digits 6",
        'puts "=== POWER_END ==="',
        "exit",
    ])

    with tempfile.NamedTemporaryFile("w", suffix=f"_{top}_{corner}.tcl", delete=False) as tf:
        tf.write("\n".join(tcl_lines) + "\n")
        tcl_file = pathlib.Path(tf.name)

    try:
        proc = subprocess.run(
            [str(STA_BIN), "-exit", str(tcl_file)],
            env=get_tool_env(),
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        tcl_file.unlink(missing_ok=True)

    full_out = proc.stdout + "\n" + proc.stderr
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(full_out, encoding="utf-8")

    # Check for hard OpenSTA errors
    err_lines = [l for l in full_out.splitlines() if l.strip().startswith("Error:")]
    if proc.returncode != 0 or err_lines:
        raise RuntimeError(
            f"OpenSTA failed ({top} {vt}/{corner}, rc={proc.returncode}):\n"
            + "\n".join(err_lines[:10])
            + f"\nFull tail:\n{full_out[-1500:]}"
        )

    timing = parse_sta_slack_and_path(full_out, clock_period_ps)
    power = parse_sta_power_mw(full_out)
    activity = parse_activity_annotation(full_out) if vcd_path is not None else None
    warn_lines = [l.strip() for l in full_out.splitlines() if l.strip().startswith("Warning:")]

    return {
        "corner": corner,
        "vt": vt,
        "clock_period_ps": clock_period_ps,
        "spef_used": str(spef_path) if spef_path else None,
        "vcd_used": str(vcd_path) if vcd_path else None,
        "timing": timing,
        "power_mw": power,
        "vcd_activity": activity,
        "warnings_count": len(warn_lines),
        "warnings_sample": warn_lines[:5],
    }


def run_dual_corner_sta(
    top: str,
    netlist_path: pathlib.Path,
    clock_period_ps: float,
    vt: str = "RVT",
    clk_port: str = "clk",
    spef_path: Optional[pathlib.Path] = None,
    vcd_path: Optional[pathlib.Path] = None,
    vcd_scope: Optional[str] = None,
    macro_libs: Optional[List[pathlib.Path]] = None,
    log_dir: Optional[pathlib.Path] = None,
    verify_spef_shift: bool = False,
) -> Dict:
    ss_log = (log_dir / f"{top}_{vt}_SS_sta.log") if log_dir else None
    tt_log = (log_dir / f"{top}_{vt}_TT_sta.log") if log_dir else None

    ss_res = run_single_corner(
        top=top,
        netlist_path=netlist_path,
        vt=vt,
        corner="SS",
        clock_period_ps=clock_period_ps,
        clk_port=clk_port,
        spef_path=spef_path,
        vcd_path=vcd_path,
        vcd_scope=vcd_scope,
        macro_libs=macro_libs,
        log_path=ss_log,
    )
    tt_res = run_single_corner(
        top=top,
        netlist_path=netlist_path,
        vt=vt,
        corner="TT",
        clock_period_ps=clock_period_ps,
        clk_port=clk_port,
        spef_path=spef_path,
        vcd_path=vcd_path,
        vcd_scope=vcd_scope,
        macro_libs=macro_libs,
        log_path=tt_log,
    )

    spef_check = None
    if verify_spef_shift and spef_path is not None:
        no_spef_ss = run_single_corner(
            top=top,
            netlist_path=netlist_path,
            vt=vt,
            corner="SS",
            clock_period_ps=clock_period_ps,
            clk_port=clk_port,
            spef_path=None,
            vcd_path=None,
            macro_libs=macro_libs,
        )
        d_no = no_spef_ss["timing"]["crit_path_ps"]
        d_sp = ss_res["timing"]["crit_path_ps"]
        spef_check = {
            "ss_crit_no_spef_ps": d_no,
            "ss_crit_with_spef_ps": d_sp,
            "spef_delay_shift_ps": round(d_sp - d_no, 3),
            "spef_delay_shift_pct": round((d_sp - d_no) / max(d_no, 1e-6) * 100.0, 3),
            "spef_shifted_realistically": d_sp > d_no,
        }

    vcd_cov = None
    if tt_res["vcd_activity"] is not None:
        vcd_cov = tt_res["vcd_activity"]["vcd_coverage_pct"]

    return {
        "schema_version": "0.1.0",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "module": top,
        "vt": vt,
        "target_clock_ps": clock_period_ps,
        "timing_ss_0p63v_100c": {
            "wns_ps": ss_res["timing"]["wns_ps"],
            "tns_ps": ss_res["timing"]["tns_ps"],
            "crit_path_ps": ss_res["timing"]["crit_path_ps"],
            "crit_path_group": ss_res["timing"]["crit_path_group"],
            "fmax_spef_ghz": ss_res["timing"]["fmax_spef_ghz"],
            "fmax_routed_1p15x_ghz": ss_res["timing"]["fmax_routed_1p15x_ghz"],
            "fmax_routed_1p25x_ghz": ss_res["timing"]["fmax_routed_1p25x_ghz"],
        },
        "timing_tt_0p70v_25c": {
            "wns_ps": tt_res["timing"]["wns_ps"],
            "tns_ps": tt_res["timing"]["tns_ps"],
            "crit_path_ps": tt_res["timing"]["crit_path_ps"],
            "crit_path_group": tt_res["timing"]["crit_path_group"],
            "fmax_spef_ghz": tt_res["timing"]["fmax_spef_ghz"],
        },
        "power_vcd_mw": {
            "vcd_source": str(vcd_path) if vcd_path else "default_activity_0.1",
            "vcd_coverage_pct": vcd_cov,
            "tt_internal_mw": tt_res["power_mw"]["internal_mw"],
            "tt_switching_mw": tt_res["power_mw"]["switching_mw"],
            "tt_leakage_mw": tt_res["power_mw"]["leakage_mw"],
            "tt_total_mw": tt_res["power_mw"]["total_mw"],
            "ss_internal_mw": ss_res["power_mw"]["internal_mw"],
            "ss_switching_mw": ss_res["power_mw"]["switching_mw"],
            "ss_leakage_mw": ss_res["power_mw"]["leakage_mw"],
            "ss_total_mw": ss_res["power_mw"]["total_mw"],
            "sram_dynamic_mw": tt_res["power_mw"]["sram_dynamic_mw"],
            "sram_leakage_mw": tt_res["power_mw"]["sram_leakage_mw"],
        },
        "spef_verification": spef_check,
        "ss_detail": ss_res,
        "tt_detail": tt_res,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Chongming-1 Standalone OpenSTA 3.2.0 Dual-Corner Runner")
    ap.add_argument("--top", required=True)
    ap.add_argument("--netlist", required=True, type=pathlib.Path)
    ap.add_argument("--clock-ps", type=float, default=667.0)
    ap.add_argument("--clk-port", default="clk")
    ap.add_argument("--vt", choices=["RVT", "LVT"], default="RVT")
    ap.add_argument("--spef", type=pathlib.Path, default=None)
    ap.add_argument("--vcd", type=pathlib.Path, default=None)
    ap.add_argument("--vcd-scope", default=None)
    ap.add_argument("--macro-lib", action="append", default=[], type=pathlib.Path)
    ap.add_argument("--log-dir", type=pathlib.Path, default=None)
    ap.add_argument("--verify-spef-shift", action="store_true")
    ap.add_argument("--json-out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    res = run_dual_corner_sta(
        top=args.top,
        netlist_path=args.netlist,
        clock_period_ps=args.clock_ps,
        vt=args.vt,
        clk_port=args.clk_port,
        spef_path=args.spef,
        vcd_path=args.vcd,
        vcd_scope=args.vcd_scope,
        macro_libs=args.macro_lib,
        log_dir=args.log_dir,
        verify_spef_shift=args.verify_spef_shift,
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    ss = res["timing_ss_0p63v_100c"]
    tt = res["timing_tt_0p70v_25c"]
    pw = res["power_vcd_mw"]
    print(
        f"[run_opensta] {args.top} ({args.vt}): "
        f"SS fmax={ss['fmax_spef_ghz']:.3f} GHz (1.15x={ss['fmax_routed_1p15x_ghz']:.3f}, 1.25x={ss['fmax_routed_1p25x_ghz']:.3f}, crit={ss['crit_path_ps']:.1f}ps), "
        f"TT fmax={tt['fmax_spef_ghz']:.3f} GHz, "
        f"TT pwr={pw['tt_total_mw']:.4f} mW (SS leak={pw['ss_leakage_mw']:.5f} mW, VCD cov={pw['vcd_coverage_pct']}%)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
