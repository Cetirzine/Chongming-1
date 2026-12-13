"""cocotb 2.1.0 bit-exact testbench for rtl/core/cm1_fp32_add_pipe.sv (12,000 vectors).

The adder has 4 internal register stages and a combinational output stage:
operands applied in iteration n are visible on `y` after the clock edge of
iteration n + 3.
"""

import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from verif.golden.bit_exact_ops import fp32_add_bits

NUM_VECTORS = 12000
SEED = 202606
LAT_ITERS = 4


@cocotb.test()
async def test_cm1_fp32_add_pipe_bit_exact(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.a.value = 0
    dut.b.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)

    rng = np.random.default_rng(SEED)
    corners = [
        0x0000_0000, 0x8000_0000, 0x0000_0001, 0x8000_0001, 0x007F_FFFF, 0x807F_FFFF,
        0x0080_0000, 0x8080_0000, 0x3F80_0000, 0xBF80_0000, 0x7F7F_FFFF, 0xFF7F_FFFF,
        0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0xFFC0_0001, 0x3F80_0001, 0x4B00_0000,
        0x1A00_0000, 0x00FF_FFFF,
    ]
    vectors = [(x, y) for x in corners for y in corners]
    # near-cancellation, exponent-gap sweeps and carry-out cases
    for k in range(-30, 31):
        e = (127 + k) & 0xFF
        vectors.append(((e << 23) | 0x12345, (127 << 23) | 0x7FFFFF))
        vectors.append(((e << 23) | 0x7FFFFF, 0x8000_0000 | (e << 23) | 0x7FFFFE))
    raw = rng.integers(0, 1 << 32, size=NUM_VECTORS, dtype=np.uint32)
    raw2 = rng.integers(0, 1 << 32, size=NUM_VECTORS, dtype=np.uint32)
    k = 0
    while len(vectors) < NUM_VECTORS:
        if k % 3 == 0:                      # raw patterns (incl. subnormals/Inf/NaN)
            vectors.append((int(raw[k]), int(raw2[k])))
        elif k % 3 == 1:                    # same-binade operands (cancellation)
            base = int(raw[k]) & 0x7FFF_FFFF
            vectors.append((base, (int(raw2[k]) & 0x8000_0000) | (base & 0x7F80_0000) | (int(raw2[k]) & 0x7FFFFF)))
        else:                               # moderate exponent gaps
            ea = int(rng.integers(100, 160))
            eb = ea + int(rng.integers(-30, 31))
            vectors.append(((int(raw[k]) & 0x8000_0000) | (ea << 23) | (int(raw[k]) & 0x7FFFFF),
                            (int(raw2[k]) & 0x8000_0000) | ((eb & 0xFF) << 23) | (int(raw2[k]) & 0x7FFFFF)))
        k += 1
    vectors = vectors[:NUM_VECTORS]
    expected = [fp32_add_bits(x, y) for x, y in vectors]

    mismatches = 0
    checked = 0
    total = len(vectors) + LAT_ITERS + 2
    for it in range(total):
        if it < len(vectors):
            dut.a.value = vectors[it][0]
            dut.b.value = vectors[it][1]
        else:
            dut.a.value = 0
            dut.b.value = 0
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        n = it - LAT_ITERS
        if 0 <= n < len(vectors):
            got = int(dut.y.value)
            if got != expected[n]:
                mismatches += 1
                if mismatches <= 5:
                    dut._log.error(f"vec#{n}: {vectors[n][0]:#010x}+{vectors[n][1]:#010x} got={got:#010x} exp={expected[n]:#010x}")
            checked += 1

    assert checked == NUM_VECTORS, f"checked {checked}"
    assert mismatches == 0, f"cm1_fp32_add_pipe had {mismatches} mismatches"

    result_path = os.environ.get("CM1_RESULT_JSON")
    if result_path:
        Path(result_path).write_text(json.dumps({
            "module": "cm1_fp32_add_pipe",
            "vectors_tested": checked,
            "seed": SEED,
            "bit_exact_mismatches": mismatches,
            "cycles_simulated": total + 3,
            "pipeline_latency": LAT_ITERS + 2,
            "status": "PASS",
        }, indent=2))
