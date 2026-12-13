#!/usr/bin/env python3
"""
Chongming-1 (CM1-DUV) — Parameterized Yosys + Slang + ABC ASAP7 7nm Synthesis Runner.

Executes:
  yosys -m slang -> read_slang --top <mod> -> synth -top <mod> -flatten ->
  booth; opt -> extract_fa; techmap -map cells_adders_{R,L}.v; opt ->
  dfflibmap -dont_use SDF* -dont_use ICG* ->
  abc -D <target_ps> -liberty <merged_lib> -constr <abc.constr> ->
  hilomap -> opt_clean -> write_verilog -noattr

Supports single-period synthesis or multi-point Pareto sweep (e.g. 500,625,667,750,1000 ps),
strict unit isolation for fakeram7 macros, and exact cell count & area breakdown JSON.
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
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
YOSYS_BIN = REPO_ROOT / ".eda_tools/oss-cad-suite/bin/yosys"
MERGED_DIR = REPO_ROOT / ".eda_tools/pdk/asap7_merged"
ASAP7_DIR = REPO_ROOT / ".eda_tools/repos/OpenROAD-flow-scripts/flow/platforms/asap7"
FAKERAM_LIB = ASAP7_DIR / "lib/NLDM/fakeram7_256x256.lib"

ABC_LOAD_IN_FF = 3.898
DEFAULT_UTIL_RHO = 0.65


def get_tool_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    })
    return env


def get_merged_lib(vt: str, corner: str) -> pathlib.Path:
    p = MERGED_DIR / f"asap7sc7p5t_{vt}_{corner}.lib"
    if not p.exists():
        raise FileNotFoundError(
            f"Merged ASAP7 lib not found: {p}. Run eda/scripts/prep_asap7_lib.py first."
        )
    return p


def parse_lib_cell_areas(lib_paths: List[pathlib.Path]) -> Dict[str, float]:
    areas: Dict[str, float] = {}
    cell_pat = re.compile(r'^\s*cell\s*\(\s*"?([^"\s)]+)"?\s*\)\s*\{', re.M)
    area_pat = re.compile(r'\barea\s*:\s*([0-9.eE+-]+)\s*;?')
    for lp in lib_paths:
        if not lp.exists():
            continue
        raw = lp.read_text(encoding="utf-8")
        matches = list(cell_pat.finditer(raw))
        for idx, m in enumerate(matches):
            cname = m.group(1).strip()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
            m_a = area_pat.search(raw[m.start():end])
            if m_a:
                areas[cname] = float(m_a.group(1))
    return areas


def classify_cell(ctype: str) -> str:
    low = ctype.lower()
    if "fakeram" in low or "fakeregfile" in low:
        return "macro"
    if any(k in ctype for k in ("DFF", "SDFH", "SDFL", "DHL", "DLL", "ICG")):
        return "seq"
    return "comb"


def analyze_netlist_cells(
    netlist_path: pathlib.Path,
    cell_areas: Dict[str, float],
    util_rho: float = DEFAULT_UTIL_RHO,
) -> Dict:
    txt = netlist_path.read_text(encoding="utf-8")
    # Strip comments
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    txt = re.sub(r"//[^\n]*", "", txt)

    # Match cell instantiations inside module body
    m_mod = re.search(r"\bmodule\s+\S+\s*\(.*?\)\s*;(.*?)\bendmodule\b", txt, re.S)
    body = m_mod.group(1) if m_mod else txt

    decl_kw = {"input", "output", "inout", "wire", "reg", "assign", "parameter", "localparam"}
    counts: Counter = Counter()

    for st in body.split(";"):
        st = st.strip()
        if not st:
            continue
        m = re.match(r"^(\\?\S+)\s+(\\?\S+)\s*\(", st, re.S)
        if not m:
            continue
        ctype = m.group(1).lstrip("\\")
        if ctype in decl_kw:
            continue
        counts[ctype] += 1

    comb_cnt = 0
    seq_cnt = 0
    macro_cnt = 0
    comb_area = 0.0
    seq_area = 0.0
    macro_area = 0.0
    unknown_cells: List[str] = []

    for ctype, n in counts.items():
        area = cell_areas.get(ctype)
        if area is None:
            unknown_cells.append(ctype)
            area = 0.0
        cat = classify_cell(ctype)
        if cat == "macro":
            macro_cnt += n
            macro_area += area * n
        elif cat == "seq":
            seq_cnt += n
            seq_area += area * n
        else:
            comb_cnt += n
            comb_area += area * n

    total_cells = comb_cnt + seq_cnt + macro_cnt
    stdcell_area = comb_area + seq_area
    total_area = stdcell_area + macro_area
    placed_area = total_area / util_rho if util_rho > 0 else total_area

    return {
        "cell_counts": {
            "total": total_cells,
            "dff": seq_cnt,
            "comb": comb_cnt,
            "macros": macro_cnt,
        },
        "area_um2": {
            "comb": round(comb_area, 4),
            "seq": round(seq_area, 4),
            "sram_macros": round(macro_area, 4),
            "total_cell": round(total_area, 4),
            "placed_util_0p65": round(placed_area, 4),
        },
        "top_cell_types": dict(counts.most_common(12)),
        "unknown_cells": unknown_cells,
    }


def synthesize_one(
    top: str,
    rtl_files: List[pathlib.Path],
    out_dir: pathlib.Path,
    target_ps: float,
    vt: str = "RVT",
    synth_corner: str = "SS",
    include_dirs: Optional[List[pathlib.Path]] = None,
    macro_libs: Optional[List[pathlib.Path]] = None,
    use_booth: bool = True,
    use_adder_map: bool = True,
    util_rho: float = DEFAULT_UTIL_RHO,
) -> Dict:
    vt_tag = "R" if vt == "RVT" else "L"
    stdcell_lib = get_merged_lib(vt, synth_corner)
    adder_map = ASAP7_DIR / f"yoSys/cells_adders_{vt_tag}.v"
    drive_cell = f"BUFx2_ASAP7_75t_{vt_tag}"
    tiehi_cell = f"TIEHIx1_ASAP7_75t_{vt_tag}"
    tielo_cell = f"TIELOx1_ASAP7_75t_{vt_tag}"

    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{top}_{vt}_{synth_corner}_{int(round(target_ps))}ps"
    netlist_out = out_dir / f"{tag}_asap7.v"
    abc_constr = out_dir / f"{tag}_abc.constr"
    abc_script = out_dir / f"{tag}_abc.script"
    ys_script = out_dir / f"{tag}_synth.ys"
    log_path = out_dir / f"{tag}_yosys.log"

    abc_constr.write_text(
        f"set_driving_cell {drive_cell}\n"
        f"set_load {ABC_LOAD_IN_FF}\n",
        encoding="utf-8",
    )
    # Timing-driven ABC script (ORFS-style speed flow: preserves logarithmic Brent-Kung
    # prefix adders via `balance` + `&if -g`/`&nf -D` instead of area-collapsing `dc2`).
    abc_script.write_text(
        "strash\n"
        "balance\n"
        "&get -n\n"
        "&st\n"
        "&if -g -K 6\n"
        "&synch2\n"
        f"&nf -D {target_ps}\n"
        "&put\n"
        "buffer\n"
        f"upsize -D {target_ps}\n"
        f"dnsize -D {target_ps}\n"
        "stime -p\n",
        encoding="utf-8",
    )

    # Build read_slang args (define SYNTHESIS so SRAM wrappers instantiate blackbox macros)
    inc_flags = " ".join(f"-I {p}" for p in (include_dirs or []))
    rtl_str = " ".join(str(p) for p in rtl_files)

    # Load blackbox macro libs STRICTLY separately from stdcell lib (never concatenated!)
    macro_cmds = []
    loaded_macro_libs: List[pathlib.Path] = []
    for ml in (macro_libs or []):
        if ml.exists():
            macro_cmds.append(f"read_liberty -lib {ml}")
            loaded_macro_libs.append(ml)

    # Check if RTL mentions fakeram7_256x256 and macro_libs wasn't passed
    if not loaded_macro_libs:
        combined_rtl = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in rtl_files)
        if "fakeram7_256x256" in combined_rtl and FAKERAM_LIB.exists():
            macro_cmds.append(f"read_liberty -lib {FAKERAM_LIB}")
            loaded_macro_libs.append(FAKERAM_LIB)

    script_lines = [
        f"# Auto-generated Chongming-1 ASAP7 synthesis script for {top} @ {target_ps} ps",
        *macro_cmds,
        f"read_slang --unroll-limit 32768 -D SYNTHESIS --top {top} {inc_flags} {rtl_str}".strip(),
        f"hierarchy -check -top {top}",
        f"synth -top {top} -flatten -run :coarse",
        "memory_map",
        "opt",
    ]
    if use_booth:
        script_lines.append("booth")
        script_lines.append("opt")
        script_lines.append("alumacc")
        script_lines.append("opt")
    if use_adder_map and adder_map.exists():
        # Map Booth/CSA $fa cells to ASAP7 FAx1/HAxp5 WITHOUT converting fast prefix CPAs
        # into slow ripple-carry chains (no global extract_fa on $alu carry-propagate adders).
        script_lines.append(f"techmap -map {adder_map}")
    script_lines.extend([
        "techmap",
        "opt -fast",
        f"dfflibmap -liberty {stdcell_lib} -dont_use SDF* -dont_use ICG*",
        "opt",
        f"abc -D {target_ps} -liberty {stdcell_lib} -constr {abc_constr} -script {abc_script}",
        "opt_clean -purge",
        f"hilomap -hicell {tiehi_cell} H -locell {tielo_cell} L",
        f"insbuf -buf {drive_cell} A Y",
        "opt_clean -purge",
        "check -mapped",
        "stat " + f"-liberty {stdcell_lib} " + " ".join(f"-liberty {ml}" for ml in loaded_macro_libs),
        f"write_verilog -noattr -noexpr {netlist_out}",
    ])
    ys_script.write_text("\n".join(script_lines) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(YOSYS_BIN), "-m", "slang", "-s", str(ys_script)],
        env=get_tool_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")

    if proc.returncode != 0 or not netlist_out.exists():
        raise RuntimeError(
            f"Yosys synthesis failed for {top} @ {target_ps}ps (rc={proc.returncode}). "
            f"See {log_path}\nTail:\n{proc.stderr[-1500:]}\n{proc.stdout[-1500:]}"
        )

    # Extract Yosys reported chip area for cross-verification
    m_area = re.search(r"Chip area for module '[^']+':\s*([0-9.]+)", proc.stdout)
    yosys_stat_area = float(m_area.group(1)) if m_area else None

    cell_areas = parse_lib_cell_areas([stdcell_lib] + loaded_macro_libs)
    stats = analyze_netlist_cells(netlist_out, cell_areas, util_rho=util_rho)

    # Check chip area conservation against Yosys stat
    area_diff_pct = None
    if yosys_stat_area is not None and yosys_stat_area > 0:
        area_diff_pct = abs(stats["area_um2"]["total_cell"] - yosys_stat_area) / yosys_stat_area * 100.0

    return {
        "module": top,
        "pdk": "ASAP7_75t_28",
        "vt": vt,
        "synth_corner": synth_corner,
        "target_clock_ps": target_ps,
        "netlist_path": str(netlist_out),
        "yosys_log": str(log_path),
        "runtime_sec": round(elapsed, 3),
        "cell_counts": stats["cell_counts"],
        "area_um2": stats["area_um2"],
        "yosys_stat_area_um2": yosys_stat_area,
        "area_conservation_diff_pct": round(area_diff_pct, 5) if area_diff_pct is not None else None,
        "top_cell_types": stats["top_cell_types"],
        "unknown_cells": stats["unknown_cells"],
        "macro_libs_used": [str(m) for m in loaded_macro_libs],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Chongming-1 Yosys+Slang+ABC ASAP7 synthesis runner")
    ap.add_argument("--top", required=True, help="Top module name")
    ap.add_argument("--rtl", required=True, nargs="+", type=pathlib.Path, help="RTL SV/V source files")
    ap.add_argument("--out-dir", required=True, type=pathlib.Path, help="Output directory")
    ap.add_argument("--target-ps", type=float, default=667.0, help="Single target clock period (ps)")
    ap.add_argument(
        "--pareto",
        default=None,
        help="Comma-separated target periods in ps for Pareto sweep, e.g. 500,625,667,750,1000",
    )
    ap.add_argument("--vt", choices=["RVT", "LVT"], default="RVT")
    ap.add_argument("--corner", choices=["SS", "TT", "FF"], default="SS")
    ap.add_argument("-I", "--incdir", action="append", default=[], type=pathlib.Path)
    ap.add_argument("--macro-lib", action="append", default=[], type=pathlib.Path)
    ap.add_argument("--no-booth", action="store_true")
    ap.add_argument("--no-adder-map", action="store_true")
    ap.add_argument("--json-out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    periods = (
        [float(x.strip()) for x in args.pareto.split(",") if x.strip()]
        if args.pareto
        else [args.target_ps]
    )

    results = []
    for p_ps in periods:
        res = synthesize_one(
            top=args.top,
            rtl_files=args.rtl,
            out_dir=args.out_dir,
            target_ps=p_ps,
            vt=args.vt,
            synth_corner=args.corner,
            include_dirs=args.incdir,
            macro_libs=args.macro_lib,
            use_booth=not args.no_booth,
            use_adder_map=not args.no_adder_map,
        )
        results.append(res)
        print(
            f"[run_yosys_asap7] {args.top} ({args.vt}/{args.corner} @ {p_ps}ps): "
            f"cells={res['cell_counts']['total']} (dff={res['cell_counts']['dff']}, "
            f"comb={res['cell_counts']['comb']}, macros={res['cell_counts']['macros']}), "
            f"area={res['area_um2']['total_cell']:.2f} um^2, time={res['runtime_sec']}s"
        )

    payload = {
        "schema_version": "0.1.0",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "module": args.top,
        "vt": args.vt,
        "synth_corner": args.corner,
        "runs": results,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
