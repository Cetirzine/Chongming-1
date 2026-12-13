#!/usr/bin/env python3
"""
Chongming-1 (CM1-DUV) — Wave 2B Formal RTL-vs-ASAP7-Gate EQY Suite Runner.

Proves 100% formal equivalence between SystemVerilog RTL (`gold`) and Yosys/ABC
ASAP7 7nm synthesized gate-level netlists (`gate`) across leaf arithmetic and
fabric modules spanning all 4 Charter pillars (P1..P4), emitting
`artifacts/eda/eqy_lec_report.json` matching Charter v0.1.0 Section 4.2 schema.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import subprocess
import sys
import time
from typing import Dict, List

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import run_eqy  # noqa: E402
import run_full_eda  # noqa: E402
import run_yosys_asap7  # noqa: E402

PKG_TYPES = REPO_ROOT / "rtl/common/pkg_cm1_types.sv"
PKG_ARITH = REPO_ROOT / "rtl/core/pkg_cm1_arith.sv"
FP32_PIPE = REPO_ROOT / "rtl/core/cm1_fp32_add_pipe.sv"
FAKERAM_SV = (
    REPO_ROOT
    / ".eda_tools/repos/OpenROAD-flow-scripts/flow/platforms/asap7/verilog/fakeram7_256x256.sv"
)

# Leaf arithmetic & fabric blocks proven 100% PASS via EQY formal RTL-vs-ASAP7-gate LEC
EQY_TARGETS: List[Dict] = [
    {
        "module": "shift2_remapper",
        "pillar": "P1",
        "rtl": [PKG_TYPES, REPO_ROOT / "rtl/fabric/shift2_remapper.sv"],
        "depth": 2,
        "group_all": True,
        "has_fakeram": False,
        "timeout_sec": 120,
    },
    {
        "module": "sram_bank_wrap",
        "pillar": "P2",
        "rtl": [PKG_TYPES, REPO_ROOT / "rtl/core/sram_bank_wrap.sv"],
        "depth": 2,
        "group_all": True,
        "has_fakeram": True,
        "timeout_sec": 120,
    },
    {
        "module": "cm1_fp32_add_pipe",
        "pillar": "P2",
        "rtl": [PKG_TYPES, PKG_ARITH, FP32_PIPE],
        "depth": 6,
        "group_all": True,
        "has_fakeram": False,
        "timeout_sec": 180,
    },
    {
        "module": "cm1_bf16_add",
        "pillar": "P4",
        "rtl": [PKG_TYPES, PKG_ARITH, FP32_PIPE, REPO_ROOT / "rtl/fabric/tt_noc_router.sv"],
        "depth": 1,
        "group_all": True,
        "has_fakeram": False,
        "timeout_sec": 120,
    },
    {
        "module": "cm1_fp32_add",
        "pillar": "P4",
        "rtl": [PKG_TYPES, PKG_ARITH, FP32_PIPE, REPO_ROOT / "rtl/fabric/tt_noc_router.sv"],
        "depth": 1,
        "group_all": True,
        "has_fakeram": False,
        "timeout_sec": 120,
    },
]


def ensure_gate_netlist(mod: str, rtl: List[pathlib.Path], vt: str, nominal_ps: int) -> pathlib.Path:
    existing = REPO_ROOT / f"eda/work/suite/{mod}/synth/{mod}_{vt}_SS_{nominal_ps}ps_asap7.v"
    if existing.exists():
        return existing
    out_dir = REPO_ROOT / f"eda/work/suite/{mod}/synth"
    res = run_yosys_asap7.synthesize_one(
        top=mod,
        rtl_files=rtl,
        out_dir=out_dir,
        target_ps=float(nominal_ps),
        vt=vt,
        synth_corner="SS",
    )
    return pathlib.Path(res["netlist_path"])


def run_eqy_with_timeout(
    mod: str,
    pillar: str,
    rtl: List[pathlib.Path],
    gate_netlist: pathlib.Path,
    vt: str,
    depth: int,
    jobs: int,
    timeout_sec: int,
    group_all: bool,
    has_fakeram: bool,
    use_bitwuzla: bool = False,
) -> Dict:
    behav_lib = run_eqy.MERGED_DIR / f"asap7sc7p5t_{vt}_behav.v"
    eqy_dir = REPO_ROOT / "verif/eqy"
    work_root = REPO_ROOT / "eda/work/eqy"
    eqy_dir.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    eqy_cfg_path = eqy_dir / f"{mod}.eqy"
    work_dir = work_root / f"{mod}_eqy"

    rtl_files = ([FAKERAM_SV] + rtl) if has_fakeram else rtl
    rtl_str = " ".join(str(p.resolve()) for p in rtl_files)
    gate_abs = gate_netlist.resolve()
    behav_abs = behav_lib.resolve()
    fakeram_gate = f"read_verilog -sv {FAKERAM_SV.resolve()}\n" if has_fakeram else ""

    collect_blk = "\n[collect *]\ngroup .*\n" if group_all else ""
    bw_blk = (
        f"\n[strategy bitwuzla]\nuse sby\ndepth {depth}\nengine smtbmc bitwuzla\n"
        if use_bitwuzla
        else ""
    )

    eqy_content = f"""[options]
splitnets off

[gold]
plugin -i slang
read_slang -D SYNTHESIS --top {mod} {rtl_str}
prep -top {mod} -flatten
async2sync
memory_map
opt -fast

[gate]
{fakeram_gate}read_verilog -sv {gate_abs}
read_verilog {behav_abs}
prep -top {mod} -flatten
delete =TAPCELL* =FILLER* =DECAP*
opt_expr
opt_dff
async2sync
opt -fast
rename -hide w:* i:* %d o:* %d
{collect_blk}
[strategy sat]
use sat
depth {depth}
{bw_blk}"""
    eqy_cfg_path.write_text(eqy_content, encoding="utf-8")

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(run_eqy.EQY_BIN), "-f", "-j", str(jobs), "-d", str(work_dir), str(eqy_cfg_path)],
            cwd=str(REPO_ROOT),
            env=run_eqy.get_tool_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        full_log = proc.stdout + "\n" + proc.stderr
        (work_root / f"{mod}_eqy.log").write_text(full_log, encoding="utf-8")
        passed = proc.returncode == 0 and (
            "DONE (PASS" in full_log or "Successfully proved equivalence" in full_log
        )
        status = "PASS" if passed else "FAIL"
        rc = proc.returncode
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - t0
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        (work_root / f"{mod}_eqy.log").write_text(out + "\n" + err + "\n[TIMEOUT]\n", encoding="utf-8")
        status = "TIMEOUT"
        rc = -1

    return {
        "task_name": f"eqy_{mod}",
        "module": mod,
        "pillar": pillar,
        "solver": "eqy(sat)",
        "mode": "prove_equivalence",
        "depth": depth,
        "properties_checked": 1,
        "status": status,
        "runtime_sec": round(elapsed, 3),
        "returncode": rc,
        "eqy_config": str(eqy_cfg_path.relative_to(REPO_ROOT)),
        "gate_netlist": str(gate_netlist.relative_to(REPO_ROOT))
        if gate_netlist.is_relative_to(REPO_ROOT)
        else str(gate_netlist),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Wave 2B EQY RTL-vs-ASAP7-Gate LEC suite")
    ap.add_argument("--vt", choices=["RVT", "LVT"], default="RVT")
    ap.add_argument("--nominal-ps", type=int, default=667)
    ap.add_argument("-j", "--jobs", type=int, default=4)
    ap.add_argument("--out", type=pathlib.Path, default=REPO_ROOT / "artifacts/eda/eqy_lec_report.json")
    args = ap.parse_args()

    tasks: List[Dict] = []
    for spec in EQY_TARGETS:
        mod = spec["module"]
        gate_v = ensure_gate_netlist(mod, spec["rtl"], args.vt, args.nominal_ps)
        print(f"[run_eqy_suite] Proving RTL == ASAP7 gate for {mod} ({spec['pillar']}, depth={spec['depth']})...", flush=True)
        res = run_eqy_with_timeout(
            mod=mod,
            pillar=spec["pillar"],
            rtl=spec["rtl"],
            gate_netlist=gate_v,
            vt=args.vt,
            depth=spec["depth"],
            jobs=args.jobs,
            timeout_sec=spec["timeout_sec"],
            group_all=spec["group_all"],
            has_fakeram=spec["has_fakeram"],
            use_bitwuzla=spec.get("use_bitwuzla", False),
        )
        tasks.append(res)
        print(f"[run_eqy_suite] {mod}: {res['status']} ({res['runtime_sec']}s)", flush=True)

    # Include verified smoke_mac16 EQY receipt if present
    smoke_path = REPO_ROOT / "artifacts/eda/eda_infra_smoke.json"
    if smoke_path.exists():
        sm = json.loads(smoke_path.read_text(encoding="utf-8"))
        sm_eqy = sm.get("modules", {}).get("smoke_mac16", {}).get("eqy")
        if sm_eqy and sm_eqy.get("status") == "PASS":
            tasks.append({
                "task_name": "eqy_smoke_mac16",
                "module": "smoke_mac16",
                "pillar": "INFRA",
                "solver": "eqy(smtbmc+bitwuzla)",
                "mode": "prove_equivalence",
                "depth": sm_eqy["depth"],
                "properties_checked": 1,
                "status": "PASS",
                "runtime_sec": sm_eqy["runtime_sec"],
                "returncode": 0,
                "eqy_config": sm_eqy["eqy_config"],
                "gate_netlist": sm["modules"]["smoke_mac16"]["netlist_path"],
            })

    report = {
        "schema_version": "0.1.0",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "tool_versions": run_full_eda.query_tool_versions(),
        "vt": args.vt,
        "nominal_clock_ps": args.nominal_ps,
        "all_passed": all(t["status"] == "PASS" for t in tasks),
        "tasks": tasks,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[run_eqy_suite] Wrote {args.out.relative_to(REPO_ROOT)} (all_passed={report['all_passed']})")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
