#!/usr/bin/env python3
"""
Master Verilator 5.055 + cocotb 2.1.0 verification runner for Chongming-1 Fabric RTL.
Runs >= 12,000 vectors per module (0 mismatches) and writes
artifacts/verif/fabric/sim_verify_report.json (Charter v0.1.0 schema 0.1.0).
"""

from __future__ import annotations
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OSS_BIN = ROOT / ".eda_tools" / "oss-cad-suite" / "bin"
os.environ["PATH"] = f"{OSS_BIN}:{os.environ.get('PATH', '')}"
os.environ["OMP_NUM_THREADS"] = "1"
# Override Verilator's octal-escaped UTF-8 VERILATOR_ROOT in Vtop.mk with pure-ASCII relative path
os.environ["MAKEFLAGS"] = "VERILATOR_ROOT=../../../../.eda_tools/oss-cad-suite/share/verilator"
sys.path.insert(0, str(ROOT / "verif" / "fabric"))

from cocotb_tools.runner import get_runner

MODULES = [
    ("shift2_remapper", "test_shift2_remapper"),
    ("bpd_gr_lane", "test_bpd_gr_lane"),
    ("tt_noc_router", "test_tt_noc_router"),
    ("noc_baseline_vc_router", "test_noc_baseline_vc_router"),
]


def main() -> int:
    art_dir = ROOT / "artifacts" / "verif" / "fabric"
    art_dir.mkdir(parents=True, exist_ok=True)
    build_root = ROOT / "verif" / "fabric" / "sim_build"
    build_root.mkdir(parents=True, exist_ok=True)

    pkg_sv = ROOT / "rtl" / "common" / "pkg_cm1_types.sv"
    tasks_summary = []

    for mod, test_mod in MODULES:
        rtl_sv = ROOT / "rtl" / "fabric" / f"{mod}.sv"
        res_json = art_dir / f"sim_{mod}.json"
        if res_json.exists():
            res_json.unlink()

        runner = get_runner("verilator")
        bdir = build_root / mod
        print(f"=== Building & Simulating {mod} (Verilator -j 4 + cocotb 2.1.0) ===", flush=True)
        runner.build(
            sources=[pkg_sv, rtl_sv],
            hdl_toplevel=mod,
            build_dir=bdir,
            build_args=["--sv", "-j", "4", "--build-jobs", "4", "-Wno-fatal"],
            always=True,
        )
        runner.test(
            hdl_toplevel=mod,
            test_module=test_mod,
            build_dir=bdir,
            test_dir=ROOT / "verif" / "fabric",
            extra_env={
                "COCOTB_RESULT_JSON": str(res_json),
                "PYTHONPATH": str(ROOT / "verif" / "fabric"),
                "OMP_NUM_THREADS": "1",
            },
        )
        data = json.loads(res_json.read_text())
        tasks_summary.append({
            "module": data["module"],
            "vectors_tested": data["vectors_tested"],
            "seed": data["seed"],
            "bit_exact_mismatches": data["bit_exact_mismatches"],
            "cycles_simulated": data["cycles_simulated"],
            "status": data["status"],
        })
        print(f"    -> {mod}: {data['vectors_tested']} vectors, {data['bit_exact_mismatches']} mismatches, {data['status']}", flush=True)

    report = {
        "schema_version": "0.1.0",
        "tasks": tasks_summary,
    }
    report_path = art_dir / "sim_verify_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
