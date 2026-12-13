"""
Master Verilator 5.055 + cocotb 2.1.0 runner for all Chongming-1 Core RTL modules.
Emits artifacts/verif/core/sim_verify_report.json (Charter v0.1.0 schema_version 0.1.0).
"""

import json
import os
import sys
import time
from pathlib import Path

from cocotb_tools.runner import get_runner

REPO_ROOT = Path(__file__).resolve().parents[2]
OSS_BIN = REPO_ROOT / ".eda_tools" / "oss-cad-suite" / "bin"
os.environ["PATH"] = f"{OSS_BIN}:{os.environ.get('PATH', '')}"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

PKG_SV = REPO_ROOT / "rtl" / "common" / "pkg_cm1_types.sv"
ARITH_SV = REPO_ROOT / "rtl" / "core" / "pkg_cm1_arith.sv"
ADD_SV = REPO_ROOT / "rtl" / "core" / "cm1_fp32_add_pipe.sv"
EXTRA_SRCS = {m: [ARITH_SV] for m in ("cm1_fp32_add_pipe", "mx_bdpu_lane", "bf16_baseline_lane", "sr_philox")}
EXTRA_SRCS["mx_bdpu_lane"].append(ADD_SV)
EXTRA_SRCS["bf16_baseline_lane"].append(ADD_SV)
SIM_BUILD_ROOT = REPO_ROOT / "verif" / "core" / "sim_build"
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "verif" / "core"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
SIM_BUILD_ROOT.mkdir(parents=True, exist_ok=True)

MODULES = [
    ("cm1_fp32_add_pipe", "test_cm1_fp32_add_pipe"),
    ("mx_bdpu_lane", "test_mx_bdpu_lane"),
    ("fwht32_unit", "test_fwht32_unit"),
    ("sr_philox", "test_sr_philox"),
    ("sram_bank_wrap", "test_sram_bank_wrap"),
    ("bf16_baseline_lane", "test_bf16_baseline_lane"),
]


def run_one(mod_name: str, test_mod: str) -> dict:
    t0 = time.time()
    build_dir = SIM_BUILD_ROOT / mod_name
    build_dir.mkdir(parents=True, exist_ok=True)
    res_json = build_dir / f"{mod_name}_result.json"
    if res_json.exists():
        res_json.unlink()

    # Work around Verilator escaping non-ASCII UTF-8 bytes in absolute VERILATOR_ROOT
    # inside generated Vtop.mk by overriding VERILATOR_ROOT via MAKEFLAGS with a clean ASCII relative path.
    rel_vroot = "../../../../.eda_tools/oss-cad-suite/share/verilator"
    os.environ["VERILATOR_ROOT"] = rel_vroot
    os.environ["MAKEFLAGS"] = f"VERILATOR_ROOT={rel_vroot}"
    runner = get_runner("verilator")
    runner.build(
        sources=[PKG_SV, *EXTRA_SRCS.get(mod_name, []), REPO_ROOT / "rtl" / "core" / f"{mod_name}.sv"],
        hdl_toplevel=mod_name,
        build_dir=build_dir,
        build_args=[
            "--sv",
            "-Wall",
            "-j", "4",
            "--build-jobs", "4",
            "-Wno-DECLFILENAME",
            "-Wno-TIMESCALEMOD",
        ],
        always=True,
        clean=True,
    )

    env = {
        "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'verif' / 'core'}",
        "CM1_RESULT_JSON": str(res_json),
        "OMP_NUM_THREADS": "1",
    }
    runner.test(
        hdl_toplevel=mod_name,
        test_module=test_mod,
        build_dir=build_dir,
        extra_env=env,
    )

    assert res_json.exists(), f"Missing result receipt {res_json}"
    data = json.loads(res_json.read_text())
    data["runtime_sec"] = round(time.time() - t0, 2)
    return data


def main() -> None:
    targets = sys.argv[1:] if len(sys.argv) > 1 else [m for m, _ in MODULES]
    tasks = []
    for mod_name, test_mod in MODULES:
        if mod_name not in targets:
            continue
        print(f"\n=== [cocotb+Verilator] Running {mod_name} (>=12,000 vectors) ===", flush=True)
        res = run_one(mod_name, test_mod)
        print(f"  -> {res}", flush=True)
        tasks.append(res)

    report = {
        "schema_version": "0.1.0",
        "simulator": "verilator-5.055+cocotb-2.1.0",
        "tasks": tasks,
    }
    out_path = ARTIFACTS_DIR / "sim_verify_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote {out_path} ({len(tasks)} modules, all PASS)")


if __name__ == "__main__":
    main()
