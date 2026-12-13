#!/usr/bin/env python3
"""
Chongming-1 (CM1-DUV) — Gate-Level Verilator 5.055 VCD Stimulus & OpenSTA Power Runner.

Compiles a Yosys-synthesized ASAP7 gate-level netlist (`*_asap7.v` + UDP-free behavioral
ASAP7 stdcell Verilog + `fakeram7_256x256.v`) in Verilator 5.055, drives deterministic
high-toggle stimulus (or real Transformer activation/weight vectors from `.npz`), dumps a
gate-level `.vcd` under `eda/work/`, and runs `run_opensta.py` (`read_vcd`) verifying
`vcd_coverage_pct >= 80%`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
VERILATOR_BIN = REPO_ROOT / ".eda_tools/oss-cad-suite/bin/verilator"
MERGED_DIR = REPO_ROOT / ".eda_tools/pdk/asap7_merged"
FAKERAM_V = (
    REPO_ROOT
    / ".eda_tools/repos/OpenROAD-flow-scripts/flow/platforms/asap7/verilog/fakeram7_256x256.v"
)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_opensta  # noqa: E402


def get_tool_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    })
    return env


def parse_top_ports(netlist_path: pathlib.Path, top: str) -> List[Tuple[str, str, int]]:
    """Return list of (direction, port_name, width_bits) for top module."""
    txt = netlist_path.read_text(encoding="utf-8")
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    txt = re.sub(r"//[^\n]*", "", txt)
    m = re.search(rf"\bmodule\s+{re.escape(top)}\s*\((.*?)\)\s*;(.*?)\bendmodule\b", txt, re.S)
    if not m:
        raise ValueError(f"Module {top} not found in {netlist_path}")
    body = m.group(2)

    ports: List[Tuple[str, str, int]] = []
    for st in body.split(";"):
        st = st.strip()
        md = re.match(
            r"^(input|output|inout)\s+(?:wire\s+|reg\s+|signed\s+)*(?:\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*)?(.*)$",
            st,
            re.S,
        )
        if not md:
            continue
        direction = md.group(1)
        if md.group(2) is not None and md.group(3) is not None:
            width = abs(int(md.group(2)) - int(md.group(3))) + 1
        else:
            width = 1
        for raw_name in md.group(4).split(","):
            pname = raw_name.strip().lstrip("\\")
            if pname:
                ports.append((direction, pname, width))
    return ports


def load_stimulus_words(npz_path: Optional[pathlib.Path], n_words: int = 4096) -> List[int]:
    """Load real Transformer activation/weight/KV/optimizer tensor words from .npz as uint64."""
    if npz_path is None or not npz_path.exists():
        return []
    import numpy as np

    data = np.load(npz_path)
    # Interleave across all available Transformer tensors so every datapath gets real bit distributions
    per_key_cap = max(64, n_words // max(len(data.files), 1))
    words: List[int] = []
    for k in sorted(data.files):
        arr = np.ascontiguousarray(data[k]).view(np.uint8).ravel()
        pad = (-len(arr)) % 8
        if pad:
            arr = np.concatenate([arr, np.zeros(pad, dtype=np.uint8)])
        u64 = arr.view(np.uint64)
        words.extend(int(x) for x in u64[:per_key_cap])
    return words[:n_words]


def generate_cpp_harness(
    top: str,
    ports: List[Tuple[str, str, int]],
    clk_port: str,
    rst_port: Optional[str],
    rst_active_low: bool,
    cycles: int,
    half_period_ps: int,
    vcd_out: pathlib.Path,
    stim_words: List[int],
    seed: int = 20261213,
) -> str:
    """Emit a self-contained Verilator C++ harness driving all inputs and dumping gate-level VCD."""
    inputs = [(name, w) for d, name, w in ports if d == "input"]
    has_clk = any(name == clk_port for name, _ in inputs)

    # Detect reset port automatically if not specified
    detected_rst = rst_port
    detected_low = rst_active_low
    if detected_rst is None:
        for name, w in inputs:
            if w == 1 and name != clk_port:
                low = name.lower()
                if any(k in low for k in ("rst_n", "reset_n", "rstn", "resetn", "aresetn")):
                    detected_rst = name
                    detected_low = True
                    break
                if low in ("rst", "reset", "srst", "arst"):
                    detected_rst = name
                    detected_low = False
                    break

    stim_init = ""
    if stim_words:
        vals = ", ".join(f"0x{w:016x}ULL" for w in stim_words)
        stim_init = f"static const uint64_t STIM_WORDS[] = {{{vals}}};\nstatic const size_t NUM_STIM = {len(stim_words)};\n"
    else:
        stim_init = "static const uint64_t STIM_WORDS[] = {0ULL};\nstatic const size_t NUM_STIM = 0;\n"

    # Build input assignment lines
    drive_lines: List[str] = []
    init_lines: List[str] = []

    for idx, (name, w) in enumerate(inputs):
        if name == clk_port:
            init_lines.append(f"    dut->{name} = 0;")
            continue
        if name == detected_rst:
            init_val = 0 if detected_low else 1
            deassert_val = 1 if detected_low else 0
            init_lines.append(f"    dut->{name} = {init_val};")
            drive_lines.append(f"        dut->{name} = (cyc < 4) ? {init_val} : {deassert_val};")
            continue

        # Heuristic: keep valid/enable high most cycles so internal datapaths toggle actively
        low_n = name.lower()
        is_en = w == 1 and any(k in low_n for k in ("valid", "en", "ce", "ready"))
        is_clr = w == 1 and any(k in low_n for k in ("clr", "clear", "flush"))

        if w <= 64:
            mask = f"((1ULL << {w}) - 1ULL)" if w < 64 else "~0ULL"
            init_lines.append(f"    dut->{name} = 0;")
            if is_en:
                drive_lines.append(f"        dut->{name} = (cyc >= 4 && ((next_word(state, cyc, {idx}) & 0x7ULL) != 0ULL)) ? 1 : 0;")
            elif is_clr:
                drive_lines.append(f"        dut->{name} = ((cyc % 32) == 5) ? 1 : 0;")
            else:
                drive_lines.append(f"        dut->{name} = next_word(state, cyc, {idx}) & {mask};")
        else:
            n_w32 = (w + 31) // 32
            top_bits = w % 32
            top_mask = f"((1U << {top_bits}) - 1U)" if top_bits != 0 else "0xFFFFFFFFU"
            init_lines.append(f"    for (int j = 0; j < {n_w32}; ++j) dut->{name}[j] = 0;")
            drive_lines.append(f"        for (int j = 0; j < {n_w32}; ++j) {{")
            drive_lines.append(f"            uint32_t w32 = static_cast<uint32_t>(next_word(state, cyc, {idx} * 37 + j));")
            drive_lines.append(f"            dut->{name}[j] = (j == {n_w32 - 1}) ? (w32 & {top_mask}) : w32;")
            drive_lines.append("        }")

    clk_high = f"dut->{clk_port} = 1;" if has_clk else ""
    clk_low = f"dut->{clk_port} = 0;" if has_clk else ""

    return f"""#include <cstdint>
#include <cstdio>
#include "V{top}.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

{stim_init}

static inline uint64_t splitmix64(uint64_t &x) {{
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}}

static inline uint64_t next_word(uint64_t &state, int cyc, int salt) {{
    uint64_t r = splitmix64(state);
    if (NUM_STIM > 0) {{
        uint64_t s = STIM_WORDS[(static_cast<size_t>(cyc) * 13 + static_cast<size_t>(salt)) % NUM_STIM];
        return s ^ (r & 0x0101010101010101ULL);
    }}
    return r;
}}

int main(int argc, char **argv) {{
    Verilated::commandArgs(argc, argv);
    Verilated::traceEverOn(true);
    V{top} *dut = new V{top};
    VerilatedVcdC *tfp = new VerilatedVcdC;
    dut->trace(tfp, 99);
    tfp->set_time_unit("1ps");
    tfp->set_time_resolution("1ps");
    tfp->open("{vcd_out}");

    uint64_t sim_time = 0;
    uint64_t state = {seed}ULL;

{chr(10).join(init_lines)}
    dut->eval();
    tfp->dump(sim_time);

    for (int cyc = 0; cyc < {cycles}; ++cyc) {{
{chr(10).join(drive_lines)}
        {clk_low}
        dut->eval();
        sim_time += {half_period_ps};
        tfp->dump(sim_time);

        {clk_high}
        dut->eval();
        sim_time += {half_period_ps};
        tfp->dump(sim_time);
    }}

    tfp->close();
    delete tfp;
    delete dut;
    return 0;
}}
"""


def run_gate_vcd_and_power(
    top: str,
    netlist_path: pathlib.Path,
    clock_period_ps: float,
    work_dir: pathlib.Path,
    vt: str = "RVT",
    clk_port: str = "clk",
    rst_port: Optional[str] = None,
    rst_active_low: bool = True,
    spef_path: Optional[pathlib.Path] = None,
    cycles: int = 256,
    stim_npz: Optional[pathlib.Path] = None,
    min_vcd_coverage_pct: float = 80.0,
    keep_vcd: bool = False,
    verify_spef_shift: bool = False,
    build_jobs: int = 4,
) -> Dict:
    behav_lib = MERGED_DIR / f"asap7sc7p5t_{vt}_behav.v"
    if not behav_lib.exists():
        raise FileNotFoundError(f"Missing behavioral ASAP7 Verilog: {behav_lib}. Run prep_asap7_lib.py.")

    work_dir.mkdir(parents=True, exist_ok=True)
    obj_dir = work_dir / f"obj_{top}_{vt}"
    vcd_path = work_dir / f"{top}_{vt}_gate.vcd"
    cpp_path = work_dir / f"tb_{top}.cpp"

    ports = parse_top_ports(netlist_path, top)
    stim_words = load_stimulus_words(stim_npz)
    half_period_ps = max(10, int(round(clock_period_ps / 2.0)))

    def rel(p: pathlib.Path) -> str:
        rp = p.resolve()
        return str(rp.relative_to(REPO_ROOT)) if rp.is_relative_to(REPO_ROOT) else str(rp)

    cpp_code = generate_cpp_harness(
        top=top,
        ports=ports,
        clk_port=clk_port,
        rst_port=rst_port,
        rst_active_low=rst_active_low,
        cycles=cycles,
        half_period_ps=half_period_ps,
        vcd_out=pathlib.Path(rel(vcd_path)),
        stim_words=stim_words,
    )
    cpp_path.write_text(cpp_code, encoding="utf-8")

    # Include fakeram7 behavioral Verilog if netlist instantiates it (use paths relative to REPO_ROOT
    # so Verilator Makefiles avoid non-ASCII characters in absolute parent directory names).
    verilog_sources = [rel(netlist_path), rel(behav_lib)]
    if "fakeram7_256x256" in netlist_path.read_text(encoding="utf-8", errors="ignore") and FAKERAM_V.exists():
        verilog_sources.append(rel(FAKERAM_V))

    vcmd = [
        str(VERILATOR_BIN),
        "--cc",
        "--exe",
        "--trace",
        "--trace-underscore",
        "--top-module", top,
        "--Mdir", rel(obj_dir),
        "-Wno-TIMESCALEMOD",
        "-Wno-SPECIFYIGN",
        "-Wno-UNOPTFLAT",
        "-Wno-WIDTHEXPAND",
        "-Wno-WIDTHTRUNC",
        "-Wno-MULTITOP",
        "-Wno-DECLFILENAME",
        "-Wno-UNUSED",
        "-Wno-UNDRIVEN",
        "-Wno-MODDUP",
        "-Wno-LATCH",
        "--x-initial", "0",
        "--x-assign", "0",
        *verilog_sources,
        rel(cpp_path),
    ]
    p_cc = subprocess.run(
        vcmd,
        cwd=str(REPO_ROOT),
        env=get_tool_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if p_cc.returncode != 0:
        raise RuntimeError(
            f"Verilator --cc failed for {top}:\n{p_cc.stdout[-1500:]}\n{p_cc.stderr[-1500:]}"
        )

    # Pass a pure-ASCII relative VERILATOR_ROOT to make so Verilator's octal-escaped
    # non-ASCII parent workspace path never breaks `include $(VERILATOR_ROOT)/include/verilated.mk`.
    verilator_share = REPO_ROOT / ".eda_tools/oss-cad-suite/share/verilator"
    rel_vroot = os.path.relpath(verilator_share, obj_dir)
    mk_file = f"V{top}.mk"
    p_make = subprocess.run(
        ["make", "-C", rel(obj_dir), "-f", mk_file, f"VERILATOR_ROOT={rel_vroot}", "-j", str(build_jobs)],
        cwd=str(REPO_ROOT),
        env=get_tool_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if p_make.returncode != 0:
        raise RuntimeError(
            f"Verilator C++ make failed for {top}:\n{p_make.stdout[-1500:]}\n{p_make.stderr[-1500:]}"
        )

    sim_bin = obj_dir / f"V{top}"
    p_sim = subprocess.run(
        [str(sim_bin)],
        cwd=str(REPO_ROOT),
        env=get_tool_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if p_sim.returncode != 0 or not vcd_path.exists():
        raise RuntimeError(
            f"Gate-level VCD simulation failed for {top}:\n{p_sim.stdout}\n{p_sim.stderr}"
        )

    vcd_size_bytes = vcd_path.stat().st_size
    # Verilator default VCD hierarchy is TOP/<top>
    vcd_scope = f"TOP/{top}"

    sta_res = run_opensta.run_dual_corner_sta(
        top=top,
        netlist_path=netlist_path,
        clock_period_ps=clock_period_ps,
        vt=vt,
        clk_port=clk_port,
        spef_path=spef_path,
        vcd_path=vcd_path,
        vcd_scope=vcd_scope,
        log_dir=work_dir / "sta_logs",
        verify_spef_shift=verify_spef_shift,
    )

    cov = sta_res["power_vcd_mw"]["vcd_coverage_pct"]
    if stim_npz and stim_npz.exists():
        sta_res["power_vcd_mw"]["vcd_source"] = rel(stim_npz)
    else:
        sta_res["power_vcd_mw"]["vcd_source"] = f"gate_vcd:{top}:deterministic_splitmix64"
    if not keep_vcd:
        vcd_path.unlink(missing_ok=True)

    sta_res["gate_sim_meta"] = {
        "cycles_simulated": cycles,
        "vcd_scope": vcd_scope,
        "vcd_size_bytes": vcd_size_bytes,
        "vcd_kept": keep_vcd,
        "stim_source": str(stim_npz) if (stim_npz and stim_npz.exists()) else "deterministic_splitmix64",
        "vcd_coverage_pass": (cov is not None and cov >= min_vcd_coverage_pct),
        "min_vcd_coverage_pct": min_vcd_coverage_pct,
    }
    if cov is None or cov < min_vcd_coverage_pct:
        raise AssertionError(
            f"Gate-level VCD coverage {cov}% < required {min_vcd_coverage_pct}% for {top}! "
            f"Activity report: {sta_res['tt_detail']['vcd_activity']}"
        )
    return sta_res


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate-level Verilator VCD simulation + OpenSTA VCD power")
    ap.add_argument("--top", required=True)
    ap.add_argument("--netlist", required=True, type=pathlib.Path)
    ap.add_argument("--clock-ps", type=float, default=667.0)
    ap.add_argument("--clk-port", default="clk")
    ap.add_argument("--rst-port", default=None)
    ap.add_argument("--vt", choices=["RVT", "LVT"], default="RVT")
    ap.add_argument("--spef", type=pathlib.Path, default=None)
    ap.add_argument("--work-dir", type=pathlib.Path, default=REPO_ROOT / "eda/work/vcd_sim")
    ap.add_argument("--cycles", type=int, default=256)
    ap.add_argument("--stim-npz", type=pathlib.Path, default=None)
    ap.add_argument("--min-cov", type=float, default=80.0)
    ap.add_argument("--keep-vcd", action="store_true")
    ap.add_argument("--verify-spef-shift", action="store_true")
    ap.add_argument("--json-out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    res = run_gate_vcd_and_power(
        top=args.top,
        netlist_path=args.netlist,
        clock_period_ps=args.clock_ps,
        work_dir=args.work_dir,
        vt=args.vt,
        clk_port=args.clk_port,
        rst_port=args.rst_port,
        spef_path=args.spef,
        cycles=args.cycles,
        stim_npz=args.stim_npz,
        min_vcd_coverage_pct=args.min_cov,
        keep_vcd=args.keep_vcd,
        verify_spef_shift=args.verify_spef_shift,
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    pw = res["power_vcd_mw"]
    print(
        f"[run_gate_vcd_power] {args.top}: VCD coverage={pw['vcd_coverage_pct']}% (PASS), "
        f"TT total={pw['tt_total_mw']:.4f} mW (int={pw['tt_internal_mw']:.4f}, sw={pw['tt_switching_mw']:.4f}, leak={pw['tt_leakage_mw']:.5f}), "
        f"SS leak={pw['ss_leakage_mw']:.5f} mW"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
