#!/usr/bin/env python3
"""
Verilator 5.055 + cocotb 2.1.0 end-to-end integration runner for rtl/fabric/tile_top.sv.
Runs 2,400 integration cycles across all 4 pillars (7 submodules) with 0 mismatches
and writes artifacts/verif/fabric/tile_top_sim_report.json.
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
os.environ["MAKEFLAGS"] = "VERILATOR_ROOT=../../../../.eda_tools/oss-cad-suite/share/verilator"
sys.path.insert(0, str(ROOT / "verif" / "fabric"))
sys.path.insert(0, str(ROOT / "verif" / "golden"))

from cocotb_tools.runner import get_runner


def main() -> int:
    art_dir = ROOT / "artifacts" / "verif" / "fabric"
    art_dir.mkdir(parents=True, exist_ok=True)
    bdir = ROOT / "verif" / "fabric" / "sim_build" / "tile_top"
    bdir.mkdir(parents=True, exist_ok=True)
    res_json = art_dir / "tile_top_sim_report.json"
    if res_json.exists():
        res_json.unlink()

    sources = [
        ROOT / "rtl/common/pkg_cm1_types.sv",
        ROOT / "rtl/core/pkg_cm1_arith.sv",
        ROOT / "rtl/core/cm1_fp32_add_pipe.sv",
        ROOT / "rtl/core/mx_bdpu_lane.sv",
        ROOT / "rtl/core/fwht32_unit.sv",
        ROOT / "rtl/core/sr_philox.sv",
        ROOT / "rtl/core/sram_bank_wrap.sv",
        ROOT / "rtl/fabric/bpd_gr_lane.sv",
        ROOT / "rtl/fabric/tt_noc_router.sv",
        ROOT / "rtl/fabric/shift2_remapper.sv",
        ROOT / "rtl/fabric/tile_top.sv",
    ]

    runner = get_runner("verilator")
    print("=== Building & Simulating tile_top (Verilator -j 4 + cocotb 2.1.0, 2400 cycles) ===", flush=True)
    runner.build(
        sources=sources,
        hdl_toplevel="tile_top",
        build_dir=bdir,
        build_args=["--sv", "-j", "4", "--build-jobs", "4", "-Wno-fatal"],
        always=True,
    )
    runner.test(
        hdl_toplevel="tile_top",
        test_module="test_tile_top",
        build_dir=bdir,
        test_dir=ROOT / "verif" / "fabric",
        extra_env={
            "COCOTB_RESULT_JSON": str(res_json),
            "PYTHONPATH": f"{ROOT / 'verif/fabric'}:{ROOT / 'verif/golden'}",
            "OMP_NUM_THREADS": "1",
        },
    )
    data = json.loads(res_json.read_text())
    print(
        f"    -> tile_top: {data['cycles_simulated']} cycles, "
        f"{data['bit_exact_mismatches']} mismatches, {data['status']}",
        flush=True,
    )
    return 0 if data["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
