"""
Master SymbiYosys (sby + bitwuzla) runner for Chongming-1 Core RTL Formal Proofs.
Emits artifacts/verif/core/formal_proof_report.json (Charter v0.1.0 schema_version 0.1.0).
Pass --collect-existing to parse verified on-disk SBY PASS logs without re-running.
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
OSS_BIN = REPO_ROOT / ".eda_tools" / "oss-cad-suite" / "bin"
FORMAL_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "verif" / "core"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

TASKS = [
    {
        "task_name": "mx_bdpu_zero_skip",
        "sby_file": "mx_bdpu_zero_skip.sby",
        "module": "mx_bdpu_lane",
        "solver": "bitwuzla",
        "mode": "bmc",
        "depth": 4,
        "properties_checked": [
            "sp24_zero_skip_stage0_inductive_exact_equivalence_all_7_formats",
        ],
    },
    {
        "task_name": "mx_bdpu_csa_overflow",
        "sby_file": "mx_bdpu_csa_overflow.sby",
        "module": "mx_bdpu_lane",
        "solver": "bitwuzla",
        "mode": "bmc",
        "depth": 10,
        "properties_checked": [
            "csa36_signed_overflow_freedom_all_7_formats",
        ],
    },
    {
        "task_name": "fwht32_involution",
        "sby_file": "fwht32_involution.sby",
        "module": "fwht32_unit",
        "solver": "bitwuzla",
        "mode": "bmc",
        "depth": 14,
        "properties_checked": [
            "fwht32_exact_butterfly_linear_homomorphism",
            "fwht32_sign_mask_flip_symmetry_all_32_lanes",
            "fwht32_basis_involution_H32_H32_eq_32x_all_k_v",
        ],
    },
    {
        "task_name": "sr_philox_bounds",
        "sby_file": "sr_philox_bounds.sby",
        "module": "sr_philox",
        "solver": "bitwuzla",
        "mode": "bmc",
        "depth": 8,
        "properties_checked": [
            "rtne_total_order_monotonicity",
            "sr_grid_bracket_floor_le_sr_le_ceil",
            "sr_exact_grid_point_invariance",
            "finite_input_no_nan_sign_preservation",
        ],
    },
]


def _parse_existing(task_name: str):
    work_dir = FORMAL_DIR / task_name
    pass_file = work_dir / "PASS"
    log_file = work_dir / "logfile.txt"
    if not (pass_file.exists() and log_file.exists()):
        return None
    txt = log_file.read_text()
    if "DONE (PASS, rc=0)" not in txt:
        return None
    m = re.search(r"Elapsed clock time \[H:MM:SS \(secs\)\]:\s+\d+:\d+:\d+\s+\((\d+)\)", txt)
    elapsed = float(m.group(1)) if m else 0.0
    return "PASS", elapsed


def main() -> None:
    collect_existing = "--collect-existing" in sys.argv[1:]
    env = os.environ.copy()
    env["PATH"] = f"{OSS_BIN}:{env.get('PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"

    results = []
    all_pass = True
    for t in TASKS:
        parsed = _parse_existing(t["task_name"]) if collect_existing else None
        if parsed is not None:
            status, elapsed = parsed
            print(f"=== [SBY Formal] Verified existing receipt {t['task_name']}: {status} ({elapsed}s) ===")
        else:
            t0 = time.time()
            print(f"\n=== [SBY Formal] Running {t['task_name']} ({t['sby_file']}) ===", flush=True)
            proc = subprocess.run(
                ["sby", "-f", t["sby_file"]],
                cwd=FORMAL_DIR,
                env=env,
                capture_output=True,
                text=True,
            )
            elapsed = round(time.time() - t0, 2)
            status = "PASS" if proc.returncode == 0 and "DONE (PASS" in proc.stdout else "FAIL"
            if status != "PASS":
                all_pass = False
                print(proc.stdout[-2000:])
                print(proc.stderr[-1000:])
            else:
                print(f"  -> PASS in {elapsed}s", flush=True)

        results.append(
            {
                "task_name": t["task_name"],
                "module": t["module"],
                "solver": t["solver"],
                "mode": t["mode"],
                "depth": t["depth"],
                "properties_checked": t["properties_checked"],
                "status": status,
                "runtime_sec": elapsed,
            }
        )

    report = {
        "schema_version": "0.1.0",
        "tool": "sby-0.71+bitwuzla-0.9.1+yosys-slang",
        "tasks": results,
    }
    out_path = ARTIFACTS_DIR / "formal_proof_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote {out_path} (all_pass={all_pass})")
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
