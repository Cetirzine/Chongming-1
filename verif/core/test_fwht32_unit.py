"""cocotb 2.1.0 bit-exact testbench for rtl/core/fwht32_unit.sv (>=12,000 vectors)."""

import json
import os
import sys
from pathlib import Path
import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from verif.golden.bit_exact_ops import fwht32_fixed_bits

NUM_VECTORS = 12000
SEED = 202602
PIPE_LATENCY = 5


def _pack_s16s(vals):
    out = 0
    for i, v in enumerate(vals):
        out |= (int(v) & 0xFFFF) << (16 * i)
    return out


def _unpack_s16s(bus):
    out = []
    for i in range(32):
        v = (bus >> (16 * i)) & 0xFFFF
        out.append(v - 0x10000 if (v & 0x8000) else v)
    return out


@cocotb.test()
async def test_fwht32_unit_bit_exact(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    dut.rst_n.value = 0
    dut.valid_in.value = 0
    dut.x_in.value = 0
    dut.sign_mask.value = 0
    dut.shift_en.value = 0
    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    rng = np.random.default_rng(SEED)
    vectors = []

    # Corner cases: impulse, all-ones, alternating, max/min signed 16-bit, involution pairs
    vectors.append(([1] + [0] * 31, 0, 0))
    vectors.append(([100] * 32, 0, 0))
    vectors.append(([100] * 32, 0xFFFF_FFFF, 0))
    vectors.append(([32767] * 32, 0, 1))
    vectors.append(([-32768] * 32, 0, 1))
    vectors.append(([32767, -32768] * 16, 0xAAAA_AAAA, 1))

    # 200 involution round-trip pairs
    for _ in range(200):
        x = rng.integers(-127, 128, size=32).tolist()
        y = fwht32_fixed_bits(x, sign_mask=0, shift_en=False)
        z = fwht32_fixed_bits(y, sign_mask=0, shift_en=False)
        assert z == [32 * v for v in x]
        vectors.append((x, 0, 0))
        vectors.append((y, 0, 0))

    rem = NUM_VECTORS - len(vectors)
    for idx in range(rem):
        shift_en = idx & 1
        lo, hi = (-32768, 32768) if shift_en else (-1000, 1001)
        x = rng.integers(lo, hi, size=32).tolist()
        mask = int(rng.integers(0, 1 << 32))
        vectors.append((x, mask, shift_en))

    expected = [_pack_s16s(fwht32_fixed_bits(x, mask, bool(sh))) for (x, mask, sh) in vectors]

    mismatches = 0
    checked = 0
    total_cycles = len(vectors) + PIPE_LATENCY + 4

    for cyc in range(total_cycles):
        if cyc < len(vectors):
            x, mask, sh = vectors[cyc]
            dut.valid_in.value = 1
            dut.x_in.value = _pack_s16s(x)
            dut.sign_mask.value = mask
            dut.shift_en.value = sh
        else:
            dut.valid_in.value = 0

        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")

        if int(dut.valid_out.value) == 1:
            got = int(dut.y_out.value)
            exp = expected[checked]
            if got != exp:
                mismatches += 1
                if mismatches <= 5:
                    dut._log.error(
                        f"Mismatch vec#{checked}: got={_unpack_s16s(got)[:4]} exp={_unpack_s16s(exp)[:4]}"
                    )
            checked += 1

    assert checked == NUM_VECTORS, f"Checked {checked} != {NUM_VECTORS}"
    assert mismatches == 0, f"fwht32_unit had {mismatches} bit mismatches!"

    result_path = os.environ.get("CM1_RESULT_JSON")
    if result_path:
        Path(result_path).write_text(
            json.dumps(
                {
                    "module": "fwht32_unit",
                    "vectors_tested": checked,
                    "seed": SEED,
                    "bit_exact_mismatches": mismatches,
                    "cycles_simulated": total_cycles + 5,
                    "status": "PASS",
                },
                indent=2,
            )
        )
