#!/usr/bin/env python3
"""
Chongming-1 (CM1-DUV) — Rent's-Rule & Fanout-Calibrated IEEE 1481 SPEF Generator for ASAP7.

Reads a Yosys post-synthesis gate-level Verilog netlist + ASAP7 setRC.tcl constants
  R_sig = 2.65684e-2 kohm/um, C_sig = 1.65790e-1 ff/um
  R_clk = 2.14161e-2 kohm/um, C_clk = 1.45426e-1 ff/um
and generates a deterministic IEEE 1481 SPEF file directly readable by standalone
OpenSTA 3.2.0 via `read_spef`.

Wire length model:
  - Placed area A_die = A_cell / util_rho (default util_rho = 0.65)
  - Mean cell pitch d_cell = sqrt(A_die / max(N_inst, 1))
  - Rent's rule (p = 0.60) base 2-pin length: L_2 = d_cell * max(2.0, 0.5 * N_inst**(p - 0.5))
  - Per-net Steiner wirelength: L_net(k) = min(1.5 * sqrt(A_die), L_2 * (0.55 + 0.45 * k**0.65))
  - Distributed Pi/star RC network (*CAP + *RES) for every multi-pin net so OpenSTA computes
    both wire capacitive loading AND resistive delay / shielding.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import re
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_SETRC = (
    REPO_ROOT
    / ".eda_tools/repos/OpenROAD-flow-scripts/flow/platforms/asap7/setRC.tcl"
)
DEFAULT_MERGED_LIB = (
    REPO_ROOT / ".eda_tools/pdk/asap7_merged/asap7sc7p5t_RVT_TT.lib"
)
DEFAULT_FAKERAM_LIB = (
    REPO_ROOT
    / ".eda_tools/repos/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/fakeram7_256x256.lib"
)


def parse_setrc_tcl(path: pathlib.Path) -> Dict[str, float]:
    """Parse exact ASAP7 wire R (kohm/um) and C (ff/um) constants from setRC.tcl."""
    txt = path.read_text(encoding="utf-8")
    m_sig = re.search(
        r"set_wire_rc\s+-signal\s+-resistance\s+([0-9.eE+-]+)\s+-capacitance\s+([0-9.eE+-]+)",
        txt,
    )
    m_clk = re.search(
        r"set_wire_rc\s+-clock\s+-resistance\s+([0-9.eE+-]+)\s+-capacitance\s+([0-9.eE+-]+)",
        txt,
    )
    if not m_sig or not m_clk:
        raise ValueError(f"Failed to parse signal/clock wire RC from {path}")
    return {
        "r_sig_kohm_per_um": float(m_sig.group(1)),
        "c_sig_ff_per_um": float(m_sig.group(2)),
        "r_clk_kohm_per_um": float(m_clk.group(1)),
        "c_clk_ff_per_um": float(m_clk.group(2)),
    }


def parse_liberty_pin_dirs_and_areas(
    lib_paths: List[pathlib.Path],
) -> Tuple[Dict[str, Set[str]], Dict[str, float]]:
    """
    Extract output pin names per cell and cell area (um^2) from Liberty files.
    """
    output_pins: Dict[str, Set[str]] = {}
    cell_areas: Dict[str, float] = {}

    cell_pat = re.compile(r'^\s*cell\s*\(\s*"?([^"\s)]+)"?\s*\)\s*\{', re.M)
    area_pat = re.compile(r'\barea\s*:\s*([0-9.eE+-]+)\s*;?')
    pin_pat = re.compile(
        r'\b(?:pin|bus)\s*\(\s*"?([^"\s)]+)"?\s*\)\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}',
        re.S,
    )

    for lp in lib_paths:
        if not lp.exists():
            continue
        raw = lp.read_text(encoding="utf-8")
        # Fast scan cell-by-cell using brace matching
        matches = list(cell_pat.finditer(raw))
        for idx, m in enumerate(matches):
            cname = m.group(1).strip()
            start = m.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
            blk = raw[start:end]
            m_a = area_pat.search(blk)
            if m_a:
                cell_areas[cname] = float(m_a.group(1))
            outs: Set[str] = set()
            # Scan pin/bus direction lines cleanly
            for pm in re.finditer(r'\b(?:pin|bus)\s*\(\s*"?([^"\s)]+)"?\s*\)\s*\{', blk):
                pname = pm.group(1).strip()
                # Search up to next pin or 600 chars for direction : output;
                snippet = blk[pm.end():pm.end() + 600]
                md = re.search(r'\bdirection\s*:\s*(\w+)\s*;', snippet)
                if md and md.group(1) == "output":
                    outs.add(pname)
            output_pins[cname] = outs
    return output_pins, cell_areas


def strip_verilog_comments(txt: str) -> str:
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    txt = re.sub(r"//[^\n]*", "", txt)
    return txt


def clean_ident(tok: str) -> str:
    tok = tok.strip()
    if tok.startswith("\\"):
        tok = tok[1:].strip()
    return tok


def spef_escape(name: str, is_bus_net: bool = False) -> str:
    """
    Escape identifier characters per IEEE 1481 SPEF so OpenSTA read_spef parses cleanly.
    For bus nets like `foo[3]`, keep `[3]` unescaped; escape `[` `]` `/` `:` `$` `.` in non-bus names.
    """
    if is_bus_net:
        m = re.match(r"^(.*)\[(\d+)\]$", name)
        if m:
            base, idx = m.group(1), m.group(2)
            base_esc = re.sub(r"([/\[\]:.$\-])", r"\\\1", base)
            return f"{base_esc}[{idx}]"
    return re.sub(r"([/\[\]:.$\-])", r"\\\1", name)


def expand_net_expr(expr: str) -> List[str]:
    """Expand a Verilog net expression (concatenation, bus slice, single net) into bit nets."""
    expr = expr.strip()
    if not expr:
        return []
    if expr.startswith("{") and expr.endswith("}"):
        inner = expr[1:-1]
        parts = []
        # Split top-level commas
        depth = 0
        cur = []
        for ch in inner:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            if ch == "," and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        if cur:
            parts.append("".join(cur).strip())
        out: List[str] = []
        for p in parts:
            out.extend(expand_net_expr(p))
        return out
    # Constant literal like 1'b0, 1'h0, 1'b1
    if re.match(r"^\d+'[bhdoBHDO][0-9a-fA-FxXzZ_]+$", expr):
        return []
    # Bus slice like foo[7:0]
    m_sl = re.match(r"^(\S+)\s*\[\s*(\d+)\s*:\s*(\d+)\s*\]$", expr)
    if m_sl:
        base = clean_ident(m_sl.group(1))
        hi, lo = int(m_sl.group(2)), int(m_sl.group(3))
        step = -1 if hi >= lo else 1
        return [f"{base}[{i}]" for i in range(hi, lo + step, step)]
    # Single bit index like foo[3] (note escaped names like \foo[3] without space have no slice)
    if expr.startswith("\\"):
        # Escaped identifier ends at whitespace
        m_esc = re.match(r"^\\(\S+)(?:\s*\[\s*(\d+)\s*\])?$", expr)
        if m_esc:
            if m_esc.group(2) is not None:
                return [f"{m_esc.group(1)}[{m_esc.group(2)}]"]
            return [m_esc.group(1)]
    m_bit = re.match(r"^(\S+)\s*\[\s*(\d+)\s*\]$", expr)
    if m_bit:
        return [f"{clean_ident(m_bit.group(1))}[{m_bit.group(2)}]"]
    return [clean_ident(expr)]


def parse_gate_netlist(
    verilog_path: pathlib.Path,
    top_module: Optional[str],
    output_pins_map: Dict[str, Set[str]],
    cell_areas_map: Dict[str, float],
) -> Dict:
    """
    Parse a Yosys post-synthesis flat gate-level Verilog netlist.
    Returns top module name, port list, instances, net->connections, cell area, DFF count.
    """
    raw = strip_verilog_comments(verilog_path.read_text(encoding="utf-8"))
    mod_pat = re.compile(r"\bmodule\s+(\\?\S+)\s*\((.*?)\)\s*;(.*?)\bendmodule\b", re.S)
    modules = list(mod_pat.finditer(raw))
    if not modules:
        raise ValueError(f"No Verilog module found in {verilog_path}")

    chosen = None
    for m in modules:
        mname = clean_ident(m.group(1))
        if top_module is None or mname == top_module:
            chosen = m
            if top_module is not None:
                break
    if chosen is None:
        raise ValueError(f"Module {top_module} not found in {verilog_path}")

    mod_name = clean_ident(chosen.group(1))
    body = chosen.group(3)

    # Track declared vector bus widths for ports and wires
    bus_widths: Dict[str, Tuple[int, int]] = {}
    ports_dir: Dict[str, str] = {}  # bit_net -> 'I' | 'O' | 'B'
    port_bases: Set[str] = set()

    # Split statements by ';'
    stmts = [s.strip() for s in body.split(";") if s.strip()]

    # Union-find for `assign a = b;` alias resolution
    aliases: Dict[str, str] = {}

    # Instances: list of (cell_type, inst_name, [(pin_name, net_expr), ...])
    instances: List[Tuple[str, str, List[Tuple[str, str]]]] = []

    decl_kw = {"input", "output", "inout", "wire", "reg", "localparam", "parameter"}

    for st in stmts:
        # Port or wire declarations
        m_decl = re.match(
            r"^(input|output|inout|wire|reg)\s+(?:wire\s+|reg\s+|signed\s+)*(?:\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*)?(.*)$",
            st,
            re.S,
        )
        if m_decl:
            kw, hi_s, lo_s, rest = m_decl.group(1), m_decl.group(2), m_decl.group(3), m_decl.group(4)
            names = [clean_ident(n) for n in rest.split(",") if n.strip()]
            for n in names:
                if hi_s is not None and lo_s is not None:
                    hi, lo = int(hi_s), int(lo_s)
                    bus_widths[n] = (hi, lo)
                    if kw in ("input", "output", "inout"):
                        d = {"input": "I", "output": "O", "inout": "B"}[kw]
                        port_bases.add(n)
                        step = -1 if hi >= lo else 1
                        for b in range(hi, lo + step, step):
                            ports_dir[f"{n}[{b}]"] = d
                else:
                    if kw in ("input", "output", "inout"):
                        d = {"input": "I", "output": "O", "inout": "B"}[kw]
                        port_bases.add(n)
                        ports_dir[n] = d
            continue

        # assign lhs = rhs
        m_asg = re.match(r"^assign\s+(.+?)\s*=\s*(.+)$", st, re.S)
        if m_asg:
            lhs_bits = expand_net_expr(m_asg.group(1))
            rhs_bits = expand_net_expr(m_asg.group(2))
            if len(lhs_bits) == len(rhs_bits):
                for lb, rb in zip(lhs_bits, rhs_bits):
                    aliases[lb] = rb
            continue

        # Cell instantiation: CELL_TYPE INST_NAME ( .PIN(expr), ... )
        m_inst = re.match(r"^(\\?\S+)\s+(\\?\S+)\s*\((.*)\)$", st, re.S)
        if m_inst:
            ctype = clean_ident(m_inst.group(1))
            if ctype in decl_kw:
                continue
            iname = clean_ident(m_inst.group(2))
            pstr = m_inst.group(3)
            conns: List[Tuple[str, str]] = []
            # Parse .PIN(expr) accounting for nested braces/parens
            i = 0
            n_p = len(pstr)
            while i < n_p:
                dot = pstr.find(".", i)
                if dot < 0:
                    break
                lp = pstr.find("(", dot)
                if lp < 0:
                    break
                pname = clean_ident(pstr[dot + 1:lp])
                depth = 1
                j = lp + 1
                while j < n_p and depth > 0:
                    if pstr[j] == "(":
                        depth += 1
                    elif pstr[j] == ")":
                        depth -= 1
                    j += 1
                expr = pstr[lp + 1:j - 1].strip()
                conns.append((pname, expr))
                i = j
            instances.append((ctype, iname, conns))

    # Build net connectivity: net -> list of (kind 'P'|'I', endpoint_str, direction 'I'|'O'|'B')
    # Note: In OpenSTA, `assign out = net;` keeps both names aliased on the same physical net;
    # attaching SPEF to the canonical net (preferring port name if one exists) matches OpenSTA!
    def resolve_net(net: str) -> str:
        seen = set()
        cur = net
        while cur in aliases and cur not in seen:
            seen.add(cur)
            cur = aliases[cur]
        return cur

    net_conns: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    net_is_bus: Dict[str, bool] = {}

    for pbit, pdir in ports_dir.items():
        canon = resolve_net(pbit)
        # In SPEF *CONN: *P <port> <I|O|B> where I is primary input (driver of internal net), O is primary output (sink)
        net_conns[canon].append(("P", pbit, pdir))
        if "[" in pbit:
            net_is_bus[canon] = True

    total_cell_area = 0.0
    dff_count = 0
    macro_count = 0

    for ctype, iname, conns in instances:
        area = cell_areas_map.get(ctype, 0.0)
        total_cell_area += area
        if any(k in ctype for k in ("DFF", "SDFF", "SDFH", "SDFL", "DHL", "DLL")):
            dff_count += 1
        if "fakeram" in ctype.lower():
            macro_count += 1

        out_pins = output_pins_map.get(ctype, {"Y", "Q", "QN", "SN", "CON", "H", "L", "rd_out"})

        for pname, expr in conns:
            bits = expand_net_expr(expr)
            if not bits:
                continue
            pdir = "O" if pname in out_pins else "I"
            if len(bits) == 1:
                canon = resolve_net(bits[0])
                # Handle bus pin on macro (e.g., .rd_out(wire_bus) where wire_bus is [255:0])
                if canon in bus_widths and "[" not in bits[0]:
                    hi, lo = bus_widths[canon]
                    step = -1 if hi >= lo else 1
                    for b in range(hi, lo + step, step):
                        bnet = resolve_net(f"{canon}[{b}]")
                        net_conns[bnet].append(("I", f"{iname}:{pname}[{b}]", pdir))
                        net_is_bus[bnet] = True
                else:
                    net_conns[canon].append(("I", f"{iname}:{pname}", pdir))
                    if "[" in canon:
                        net_is_bus[canon] = True
            else:
                # Bus pin connected to concatenated expression (MSB first)
                w = len(bits)
                for idx, bit in enumerate(bits):
                    b_idx = w - 1 - idx
                    canon = resolve_net(bit)
                    net_conns[canon].append(("I", f"{iname}:{pname}[{b_idx}]", pdir))
                    if "[" in canon:
                        net_is_bus[canon] = True

    return {
        "module": mod_name,
        "num_instances": len(instances),
        "dff_count": dff_count,
        "macro_count": macro_count,
        "total_cell_area_um2": total_cell_area,
        "net_conns": net_conns,
        "net_is_bus": net_is_bus,
        "bus_widths": bus_widths,
    }


def generate_spef(
    verilog_path: pathlib.Path,
    spef_out_path: pathlib.Path,
    top_module: Optional[str] = None,
    setrc_path: pathlib.Path = DEFAULT_SETRC,
    stdcell_lib: pathlib.Path = DEFAULT_MERGED_LIB,
    macro_libs: Optional[List[pathlib.Path]] = None,
    area_um2_override: Optional[float] = None,
    util_rho: float = 0.65,
    rent_p: float = 0.60,
    clk_net_names: Optional[Set[str]] = None,
) -> Dict:
    rc = parse_setrc_tcl(setrc_path)
    libs = [stdcell_lib]
    if macro_libs:
        libs.extend(macro_libs)
    elif DEFAULT_FAKERAM_LIB.exists():
        libs.append(DEFAULT_FAKERAM_LIB)

    out_pins_map, areas_map = parse_liberty_pin_dirs_and_areas(libs)
    parsed = parse_gate_netlist(verilog_path, top_module, out_pins_map, areas_map)

    n_inst = max(parsed["num_instances"], 1)
    cell_area = (
        area_um2_override
        if (area_um2_override is not None and area_um2_override > 0)
        else max(parsed["total_cell_area_um2"], n_inst * 0.25)
    )
    placed_area = cell_area / util_rho
    die_side_um = math.sqrt(placed_area)
    cell_pitch_um = math.sqrt(placed_area / n_inst)

    # Rent's-rule average 2-pin wirelength (um)
    rent_factor = max(2.0, 0.5 * (n_inst ** (rent_p - 0.5)))
    l2_um = min(0.5 * die_side_um, max(2.0 * cell_pitch_um, cell_pitch_um * rent_factor))

    clk_names = clk_net_names or {"clk", "clock", "i_clk", "clk_i"}

    lines: List[str] = [
        '*SPEF "IEEE 1481-1998"',
        f'*DESIGN "{parsed["module"]}"',
        f'*DATE "{dt.datetime.now(dt.timezone.utc).strftime("%a %b %d %H:%M:%S %Y")}"',
        '*VENDOR "Chongming-1 CM1-DUV EDA"',
        '*PROGRAM "gen_wire_spef.py"',
        '*VERSION "0.1.0"',
        '*DESIGN_FLOW "NETLIST_TYPE_VERILOG"',
        "*DIVIDER /",
        "*DELIMITER :",
        "*BUS_DELIMITER [ ]",
        "*T_UNIT 1 PS",
        "*C_UNIT 1 FF",
        "*R_UNIT 1 KOHM",
        "*L_UNIT 1 HENRY",
        "",
    ]

    total_wire_len_um = 0.0
    total_wire_cap_ff = 0.0
    total_wire_res_kohm = 0.0
    nets_annotated = 0
    max_fanout = 0

    for net_name in sorted(parsed["net_conns"].keys()):
        conns = parsed["net_conns"][net_name]
        # Deduplicate exact duplicate endpoints
        uniq_conns = list(dict.fromkeys(conns))
        if len(uniq_conns) < 2:
            continue

        # Identify drivers vs sinks
        # Primary input ('P', ..., 'I') is a driver; cell output ('I', ..., 'O') is a driver.
        drivers = [
            c for c in uniq_conns if (c[0] == "P" and c[2] == "I") or (c[0] == "I" and c[2] == "O")
        ]
        sinks = [c for c in uniq_conns if c not in drivers]
        if not drivers:
            drivers = [uniq_conns[0]]
            sinks = uniq_conns[1:]
        if not sinks:
            continue

        fanout = len(sinks)
        max_fanout = max(max_fanout, fanout)
        is_clk = net_name.lower() in clk_names

        if is_clk:
            r_per_um = rc["r_clk_kohm_per_um"]
            c_per_um = rc["c_clk_ff_per_um"]
            # H-tree spine estimate for clock net
            l_net_um = max(l2_um, min(2.0 * die_side_um, 0.5 * die_side_um * math.sqrt(fanout) / max(math.sqrt(max(parsed["dff_count"], 1)), 1.0) * 2.0))
        else:
            r_per_um = rc["r_sig_kohm_per_um"]
            c_per_um = rc["c_sig_ff_per_um"]
            l_net_um = min(1.5 * die_side_um, l2_um * (0.55 + 0.45 * (fanout ** 0.65)))

        c_tot_ff = l_net_um * c_per_um
        r_tot_kohm = l_net_um * r_per_um

        total_wire_len_um += l_net_um
        total_wire_cap_ff += c_tot_ff
        total_wire_res_kohm += r_tot_kohm
        nets_annotated += 1

        is_bus = parsed["net_is_bus"].get(net_name, False)
        s_net = spef_escape(net_name, is_bus_net=is_bus)

        def fmt_ep(kind: str, ep: str) -> str:
            if kind == "P":
                return spef_escape(ep, is_bus_net=("[" in ep))
            # Instance pin: inst:pin
            inst, pin = ep.split(":", 1)
            return f"{spef_escape(inst, is_bus_net=False)}:{spef_escape(pin, is_bus_net=('[' in pin))}"

        lines.append(f"*D_NET {s_net} {c_tot_ff:.5f}")
        lines.append("*CONN")
        for kind, ep, d in uniq_conns:
            lines.append(f"*{kind} {fmt_ep(kind, ep)} {d}")

        # Build distributed Pi/star RC tree with an intermediate trunk node
        drv_node = fmt_ep(drivers[0][0], drivers[0][1])
        mid_node = f"{s_net}:1"
        sink_nodes = [fmt_ep(s[0], s[1]) for s in sinks]
        extra_drv_nodes = [fmt_ep(d[0], d[1]) for d in drivers[1:]]

        # Distribute capacitance: 20% driver, 30% trunk midpoint, 50% across sinks
        c_drv = 0.20 * c_tot_ff
        c_mid = 0.30 * c_tot_ff
        c_each_sink = (0.50 * c_tot_ff) / len(sink_nodes)

        lines.append("*CAP")
        cap_idx = 1
        lines.append(f"{cap_idx} {drv_node} {c_drv:.5f}")
        cap_idx += 1
        lines.append(f"{cap_idx} {mid_node} {c_mid:.5f}")
        cap_idx += 1
        for sn in sink_nodes:
            lines.append(f"{cap_idx} {sn} {c_each_sink:.5f}")
            cap_idx += 1

        # Distribute resistance: 40% trunk (driver -> mid), 60% per branch (mid -> sink_i)
        r_trunk = max(1e-6, 0.40 * r_tot_kohm)
        r_branch = max(1e-6, (0.60 * r_tot_kohm) / math.sqrt(len(sink_nodes)))

        lines.append("*RES")
        res_idx = 1
        lines.append(f"{res_idx} {drv_node} {mid_node} {r_trunk:.6f}")
        res_idx += 1
        for edn in extra_drv_nodes:
            lines.append(f"{res_idx} {edn} {mid_node} {r_trunk:.6f}")
            res_idx += 1
        for sn in sink_nodes:
            lines.append(f"{res_idx} {mid_node} {sn} {r_branch:.6f}")
            res_idx += 1

        lines.append("*END")
        lines.append("")

    spef_out_path.parent.mkdir(parents=True, exist_ok=True)
    spef_out_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "module": parsed["module"],
        "spef_path": str(spef_out_path),
        "util_rho": util_rho,
        "rent_p": rent_p,
        "rc_constants": rc,
        "num_instances": parsed["num_instances"],
        "dff_count": parsed["dff_count"],
        "macro_count": parsed["macro_count"],
        "cell_area_um2": round(cell_area, 4),
        "placed_area_um2": round(placed_area, 4),
        "die_side_um": round(die_side_um, 4),
        "base_l2_um": round(l2_um, 4),
        "nets_annotated": nets_annotated,
        "max_fanout": max_fanout,
        "total_wire_len_um": round(total_wire_len_um, 4),
        "total_wire_cap_ff": round(total_wire_cap_ff, 4),
        "total_wire_res_kohm": round(total_wire_res_kohm, 5),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate ASAP7 Rent's-rule SPEF from Yosys netlist")
    ap.add_argument("--netlist", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--top", default=None)
    ap.add_argument("--setrc", default=DEFAULT_SETRC, type=pathlib.Path)
    ap.add_argument("--lib", default=DEFAULT_MERGED_LIB, type=pathlib.Path)
    ap.add_argument("--macro-lib", action="append", default=[], type=pathlib.Path)
    ap.add_argument("--area-um2", type=float, default=None)
    ap.add_argument("--util", type=float, default=0.65)
    ap.add_argument("--rent-p", type=float, default=0.60)
    ap.add_argument("--summary-json", type=pathlib.Path, default=None)
    args = ap.parse_args()

    macro_libs = args.macro_lib if args.macro_lib else ([DEFAULT_FAKERAM_LIB] if DEFAULT_FAKERAM_LIB.exists() else [])
    summary = generate_spef(
        verilog_path=args.netlist,
        spef_out_path=args.out,
        top_module=args.top,
        setrc_path=args.setrc,
        stdcell_lib=args.lib,
        macro_libs=macro_libs,
        area_um2_override=args.area_um2,
        util_rho=args.util,
        rent_p=args.rent_p,
    )
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
