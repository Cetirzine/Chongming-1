#!/usr/bin/env python3
"""
Chongming-1 (CM1-DUV) — Formal RTL-vs-ASAP7-Gate Equivalence Checker (EQY).

Generates a reproducible `.eqy` specification under `verif/eqy/<mod>.eqy` comparing:
  - [gold]: Original SystemVerilog RTL loaded via `yosys -m slang` (`read_slang`)
  - [gate]: Synthesized ASAP7 gate-level netlist + UDP-free behavioral ASAP7 stdcells
            (`.eda_tools/pdk/asap7_merged/asap7sc7p5t_{VT}_behav.v`)
and runs `.eda_tools/oss-cad-suite/bin/eqy -f -j 4` to formally prove 100% equivalence.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Dict, List, Optional

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EQY_BIN = REPO_ROOT / ".eda_tools/oss-cad-suite/bin/eqy"
OSS_BIN_DIR = REPO_ROOT / ".eda_tools/oss-cad-suite/bin"
MERGED_DIR = REPO_ROOT / ".eda_tools/pdk/asap7_merged"
FAKERAM_V = (
    REPO_ROOT
    / ".eda_tools/repos/OpenROAD-flow-scripts/flow/platforms/asap7/verilog/fakeram7_256x256.v"
)


def get_tool_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = f"{OSS_BIN_DIR}:{env.get('PATH', '')}"
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    })
    return env


def run_eqy_check(
    top: str,
    rtl_files: List[pathlib.Path],
    gate_netlist: pathlib.Path,
    vt: str = "RVT",
    eqy_dir: pathlib.Path = REPO_ROOT / "verif/eqy",
    work_root: pathlib.Path = REPO_ROOT / "eda/work/eqy",
    include_dirs: Optional[List[pathlib.Path]] = None,
    jobs: int = 4,
    depth: int = 5,
) -> Dict:
    behav_lib = MERGED_DIR / f"asap7sc7p5t_{vt}_behav.v"
    if not behav_lib.exists():
        raise FileNotFoundError(f"Missing behavioral ASAP7 Verilog: {behav_lib}. Run prep_asap7_lib.py.")

    eqy_dir.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    eqy_cfg_path = eqy_dir / f"{top}.eqy"
    work_dir = work_root / f"{top}_eqy"

    inc_flags = " ".join(f"-I {p.resolve()}" for p in (include_dirs or []))
    rtl_str = " ".join(str(p.resolve()) for p in rtl_files)
    gate_abs = gate_netlist.resolve()
    behav_abs = behav_lib.resolve()

    has_fakeram = "fakeram7_256x256" in gate_netlist.read_text(encoding="utf-8", errors="ignore")
    fakeram_gate = f"read_verilog -lib {FAKERAM_V.resolve()}\n" if has_fakeram else ""
    fakeram_gold = f"read_verilog -lib {FAKERAM_V.resolve()}\n" if has_fakeram else ""

    # Note: EQY invokes yosys with plugin slang loaded via `plugin -i slang` inside [gold].
    # In [gate], read behavioral ASAP7 stdcells WITHOUT `-lib` so `prep -top <top> -flatten`
    # inlines all stdcell logic and removes unused stdcell modules cleanly.
    eqy_content = f"""[options]
splitnets off

[gold]
plugin -i slang
{fakeram_gold}read_slang --unroll-limit 32768 --top {top} {inc_flags} {rtl_str}
prep -top {top} -flatten
async2sync
memory_map
opt -fast

[gate]
{fakeram_gate}read_verilog -sv {gate_abs}
read_verilog {behav_abs}
prep -top {top} -flatten
delete =TAPCELL* =FILLER* =DECAP*
opt_expr
opt_dff
async2sync
opt -fast
rename -hide w:* i:* %d o:* %d

[collect *]
group .*

[strategy bitwuzla]
use sby
depth {depth}
engine smtbmc bitwuzla
"""
    eqy_cfg_path.write_text(eqy_content, encoding="utf-8")

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(EQY_BIN), "-f", "-j", str(jobs), "-d", str(work_dir), str(eqy_cfg_path)],
        cwd=str(REPO_ROOT),
        env=get_tool_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    elapsed = time.perf_counter() - t0
    full_log = proc.stdout + "\n" + proc.stderr
    (work_root / f"{top}_eqy.log").write_text(full_log, encoding="utf-8")

    passed = proc.returncode == 0 and ("DONE (PASS" in full_log or "Successfully proved equivalence" in full_log)

    return {
        "task_name": f"eqy_{top}",
        "module": top,
        "vt": vt,
        "solver": "eqy(sat+bitwuzla)",
        "mode": "equivalence",
        "depth": depth,
        "eqy_config": str(eqy_cfg_path.relative_to(REPO_ROOT)) if eqy_cfg_path.is_relative_to(REPO_ROOT) else str(eqy_cfg_path),
        "status": "PASS" if passed else "FAIL",
        "returncode": proc.returncode,
        "runtime_sec": round(elapsed, 3),
        "log_tail": full_log[-1200:],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Chongming-1 Formal RTL-vs-ASAP7-Gate EQY Runner")
    ap.add_argument("--top", required=True)
    ap.add_argument("--rtl", required=True, nargs="+", type=pathlib.Path)
    ap.add_argument("--gate", required=True, type=pathlib.Path)
    ap.add_argument("--vt", choices=["RVT", "LVT"], default="RVT")
    ap.add_argument("-I", "--incdir", action="append", default=[], type=pathlib.Path)
    ap.add_argument("--eqy-dir", type=pathlib.Path, default=REPO_ROOT / "verif/eqy")
    ap.add_argument("--work-root", type=pathlib.Path, default=REPO_ROOT / "eda/work/eqy")
    ap.add_argument("-j", "--jobs", type=int, default=4)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--json-out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    res = run_eqy_check(
        top=args.top,
        rtl_files=args.rtl,
        gate_netlist=args.gate,
        vt=args.vt,
        eqy_dir=args.eqy_dir,
        work_root=args.work_root,
        include_dirs=args.incdir,
        jobs=args.jobs,
        depth=args.depth,
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print(
        f"[run_eqy] {args.top}: status={res['status']} (rc={res['returncode']}, "
        f"runtime={res['runtime_sec']}s, cfg={res['eqy_config']})"
    )
    if res["status"] != "PASS":
        print(res["log_tail"], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
