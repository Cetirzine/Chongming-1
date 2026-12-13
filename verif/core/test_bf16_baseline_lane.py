"""cocotb 2.1.0 bit-exact testbench for rtl/core/bf16_baseline_lane.sv (>=12,000 vectors)."""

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

from verif.golden.bit_exact_ops import (
    FP32_POS_ZERO,
    bf16_baseline_lane_step,
    float_to_bf16_bits,
)

NUM_VECTORS = 12000
SEED = 202605
PIPE_LATENCY = 36   # BF16_LANE_LATENCY
ACC_SLOTS = 6


def _pack_u16s(vals):
    out = 0
    for i, v in enumerate(vals):
        out |= (int(v) & 0xFFFF) << (16 * i)
    return out


@cocotb.test()
async def test_bf16_baseline_lane_bit_exact(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    dut.rst_n.value = 0
    dut.valid_in.value = 0
    dut.a_data.value = 0
    dut.b_data.value = 0
    dut.acc_clear.value = 0
    dut.acc_en.value = 0
    dut.acc_slot.value = 0
    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    rng = np.random.default_rng(SEED)
    vectors = []

    # Corner cases: zeros, subnormals, Inf, NaN, cancellation, max finite
    one = float_to_bf16_bits(1.0)
    neg_one = float_to_bf16_bits(-1.0)
    vectors.append((0, 0, 1, 1))
    vectors.append((_pack_u16s([one] * 16), _pack_u16s([one] * 16), 1, 1))
    vectors.append((_pack_u16s([one] * 8 + [neg_one] * 8), _pack_u16s([one] * 16), 1, 1))
    vectors.append((_pack_u16s([0x0001] * 16), _pack_u16s([0x0001] * 16), 1, 1))
    vectors.append((_pack_u16s([0x7F7F] * 16), _pack_u16s([one] * 16), 1, 1))
    vectors.append((_pack_u16s([0x7F80] + [one] * 15), _pack_u16s([one] * 16), 1, 1))
    vectors.append((_pack_u16s([0x7F80, 0xFF80] + [one] * 14), _pack_u16s([one] * 16), 1, 1))
    vectors.append((_pack_u16s([0x7FC0] + [one] * 15), _pack_u16s([one] * 16), 1, 1))
    vectors.append((_pack_u16s([0x7F80] + [0] * 15), _pack_u16s([0] * 16), 1, 1))

    rem = NUM_VECTORS - len(vectors)
    for idx in range(rem):
        if idx % 15 == 0:
            a_w = rng.integers(0, 65536, size=16).tolist()
            b_w = rng.integers(0, 65536, size=16).tolist()
        else:
            ea = rng.integers(108, 146, size=16)
            eb = rng.integers(108, 146, size=16)
            sa = rng.integers(0, 2, size=16)
            sb = rng.integers(0, 2, size=16)
            ma = rng.integers(0, 128, size=16)
            mb = rng.integers(0, 128, size=16)
            a_w = ((sa << 15) | (ea << 7) | ma).tolist()
            b_w = ((sb << 15) | (eb << 7) | mb).tolist()
        acc_clear = 1 if (idx % 8 == 0) else 0
        acc_en = 0 if (idx % 17 == 0) else 1
        vectors.append((_pack_u16s(a_w), _pack_u16s(b_w), acc_clear, acc_en))

    acc_model = [FP32_POS_ZERO] * ACC_SLOTS
    expected = []
    for n, (a_bus, b_bus, acc_clear, acc_en) in enumerate(vectors):
        slot = n % ACC_SLOTS
        dot_exp, acc_model[slot] = bf16_baseline_lane_step(
            acc_model[slot], a_bus, b_bus, bool(acc_clear), bool(acc_en)
        )
        expected.append((dot_exp, acc_model[slot], slot))

    mismatches = 0
    checked = 0
    total_cycles = len(vectors) + PIPE_LATENCY + 4

    for cyc in range(total_cycles):
        if cyc < len(vectors):
            a_bus, b_bus, acc_clear, acc_en = vectors[cyc]
            dut.valid_in.value = 1
            dut.a_data.value = a_bus
            dut.b_data.value = b_bus
            dut.acc_clear.value = acc_clear
            dut.acc_en.value = acc_en
            dut.acc_slot.value = cyc % ACC_SLOTS
        else:
            dut.valid_in.value = 0

        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")

        if int(dut.valid_out.value) == 1:
            got_dot = int(dut.dot_out.value)
            got_acc = int(dut.acc_out.value)
            got_slot = int(dut.acc_slot_out.value)
            exp_dot, exp_acc, exp_slot = expected[checked]
            if got_dot != exp_dot or got_acc != exp_acc or got_slot != exp_slot:
                mismatches += 1
                if mismatches <= 5:
                    dut._log.error(
                        f"Mismatch vec#{checked}: dot got={got_dot:#010x} exp={exp_dot:#010x} | "
                        f"acc got={got_acc:#010x} exp={exp_acc:#010x}"
                    )
            checked += 1

    assert checked == NUM_VECTORS, f"Checked {checked} != {NUM_VECTORS}"
    assert mismatches == 0, f"bf16_baseline_lane had {mismatches} bit mismatches!"

    result_path = os.environ.get("CM1_RESULT_JSON")
    if result_path:
        Path(result_path).write_text(
            json.dumps(
                {
                    "module": "bf16_baseline_lane",
                    "vectors_tested": checked,
                    "seed": SEED,
                    "bit_exact_mismatches": mismatches,
                    "cycles_simulated": total_cycles + 5,
                    "pipeline_latency": PIPE_LATENCY,
                    "acc_slots": ACC_SLOTS,
                    "status": "PASS",
                },
                indent=2,
            )
        )
