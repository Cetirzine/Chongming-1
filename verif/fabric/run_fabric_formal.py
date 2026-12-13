#!/usr/bin/env python3
"""
SymbiYosys (sby + bitwuzla) Formal Verification Runner for Chongming-1 Fabric RTL.
Executes shift2_bijection.sby, bpd_gr_lossless.sby, and tt_noc_safety.sby,
verifies 100% PASS (zero FAIL/UNKNOWN), and emits
artifacts/verif/fabric/formal_proof_report.json (Charter v0.1.0 schema 0.1.0).
"""

from __future__ import annotations
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OSS_BIN = ROOT / ".eda_tools" / "oss-cad-suite" / "bin"
FORMAL_DIR = ROOT / "verif" / "fabric" / "formal"
ART_DIR = ROOT / "artifacts" / "verif" / "fabric"

TASKS = [
    {
        "task_name": "shift2_bijection",
        "sby": "shift2_bijection.sby",
        "module": "shift2_remapper",
        "solver": "bitwuzla",
        "mode": "prove",
        "depth": 5,
        "properties_checked": [
            "repair_ok == ($countones(defect_mask) <= 2) for all 2^18 masks",
            "bounded shift_sel[i] <= 2 and map_phys_idx[i] == i + shift_sel[i]",
            "all 16 logical ports map to healthy physical tiles (<18, !defect[pi])",
            "strict monotonicity pi(0) < pi(1) < ... < pi(15) (injective)",
            "defective physical tiles never asserted valid on ingress",
            "exact bijection egress(ingress(x)) == x with 0 latency skew",
        ],
    },
    {
        "task_name": "bpd_gr_lossless",
        "sby": "bpd_gr_lossless.sby",
        "module": "bpd_gr_lane",
        "solver": "bitwuzla",
        "mode": "bmc",
        "depth": 12,
        "properties_checked": [
            "zero-stall II=1 ready/valid pipeline",
            "exact 3-cycle encode / 3-cycle decode (6-cycle round-trip) latency",
            "total compressed bitlen <= 73b (64b+8b+1b) and payload <= 65b (64b+1b)",
            "raw_bypass flag exact framing on incompressible worst-case inputs",
            "bit-exact lossless round-trip dec_out_data == in_data for all 2^64 inputs",
            "bit-exact differential E8M0 Golomb-Rice round-trip dec_out_exp == in_exp",
        ],
    },
    {
        "task_name": "tt_noc_plane_b_safety",
        "sby": "tt_noc_plane_b_safety.sby",
        "module": "tt_noc_router",
        "solver": "bitwuzla",
        "mode": "prove",
        "depth": 2,
        "properties_checked": [
            "mode_dynamic=1 Plane A crossbar mirrors Plane B XY wormhole grants (A3)",
            "Plane B credit invariant 0 <= cred_p <= 4 & cred + inflight == 4 (B1)",
            "Plane B arbiter grant mutex $onehot0 per output and per input (B2)",
            "Plane B XY DOR strict Y->X turn prohibition N->E, N->W, S->E, S->W impossible (B3)",
            "Plane B global flit conservation & FIFO order/data integrity (B4)",
        ],
    },
    {
        "task_name": "tt_noc_plane_a_ice",
        "sby": "tt_noc_plane_a_ice.sby",
        "module": "tt_noc_router",
        "solver": "bitwuzla",
        "mode": "bmc",
        "depth": 12,
        "properties_checked": [
            "Plane A zero-collision & exact 1-cycle latency for arbitrary GCL writes/prefetch (A1)",
            "Plane A inline ICE fixed ICE_LAT=6 latency, validity & zero-gating across all ops (A2)",
            "Plane A inline ICE exact INT32 sum & metadata pass-through (A2)",
        ],
    },
]


def main() -> int:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PATH"] = f"{OSS_BIN}:{env.get('PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"

    results = []
    all_pass = True

    for spec in TASKS:
        sby_path = FORMAL_DIR / spec["sby"]
        workdir = ART_DIR / f"sby_{spec['task_name']}"
        cmd = [str(OSS_BIN / "sby"), "-f", "-d", str(workdir), str(sby_path)]
        print(f"=== Running SymbiYosys: {spec['task_name']} ===", flush=True)
        t0 = time.monotonic()
        proc = subprocess.run(
            cmd,
            cwd=FORMAL_DIR,
            env=env,
            capture_output=True,
            text=True,
        )
        dt = round(time.monotonic() - t0, 3)

        status_file = workdir / "PASS"
        if proc.returncode == 0 and status_file.exists():
            status = "PASS"
        else:
            status = "FAIL"
            all_pass = False
            print(proc.stdout[-2000:], flush=True)
            print(proc.stderr[-2000:], flush=True)

        print(f"    -> {spec['task_name']}: {status} ({dt:.2f}s)", flush=True)
        results.append({
            "task_name": spec["task_name"],
            "module": spec["module"],
            "solver": spec["solver"],
            "mode": spec["mode"],
            "depth": spec["depth"],
            "properties_checked": spec["properties_checked"],
            "status": status,
            "runtime_sec": dt,
        })

    report = {
        "schema_version": "0.1.0",
        "tasks": results,
    }
    out_path = ART_DIR / "formal_proof_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {out_path}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
