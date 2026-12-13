"""cocotb 2.1.0 bit-exact testbench for rtl/core/sr_philox.sv (>=12,000 vectors)."""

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
    Cm1Fmt,
    Xoroshiro64PlusBank,
    float_to_fp32_bits,
    sr_philox_quantize_block,
)

NUM_VECTORS = 12000
SEED = 202603
PRNG_SEED64 = 0xDEAD_BEEF_CAFE_BABE
PIPE_LATENCY = 6   # SR_PHILOX_LATENCY


def _pack_u32s(vals):
    out = 0
    for i, v in enumerate(vals):
        out |= (int(v) & 0xFFFF_FFFF) << (32 * i)
    return out


def _pack_bytes(vals):
    out = 0
    for i, v in enumerate(vals):
        out |= (int(v) & 0xFF) << (8 * i)
    return out


@cocotb.test()
async def test_sr_philox_bit_exact(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    dut.rst_n.value = 0
    dut.valid_in.value = 0
    dut.x_in.value = 0
    dut.fmt.value = 0
    dut.sr_en.value = 0
    dut.scale_override_en.value = 0
    dut.scale_override.value = 127
    dut.seed_load.value = 0
    dut.seed_in.value = PRNG_SEED64

    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    # Pulse seed_load to synchronize hardware & golden PRNG
    dut.seed_load.value = 1
    dut.seed_in.value = PRNG_SEED64
    await RisingEdge(dut.clk)
    dut.seed_load.value = 0

    prng = Xoroshiro64PlusBank(PRNG_SEED64)
    rng = np.random.default_rng(SEED)

    vectors = []

    # Corner cases across all 5 MX formats (0..4): zeros, subnormals, Inf, NaN, midpoints, saturation
    special_vals = [
        0x0000_0000, 0x8000_0000, 0x0000_0001, 0x8000_0001, 0x007F_FFFF,
        0x0080_0000, float_to_fp32_bits(0.25), float_to_fp32_bits(0.5),
        float_to_fp32_bits(0.75), float_to_fp32_bits(-0.75), float_to_fp32_bits(1.25),
        float_to_fp32_bits(6.0), float_to_fp32_bits(1000.0), float_to_fp32_bits(-1000.0),
        0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0xFFC0_0001,
    ]
    for fmt in range(5):
        for sr_en in (0, 1):
            blk = (special_vals * 2)[:32]
            vectors.append((blk, fmt, sr_en, 0, 127))
            vectors.append((blk, fmt, sr_en, 1, 127))
            vectors.append(([0x0000_0000] * 32, fmt, sr_en, 0, 127))
            vectors.append(([0x0000_0001] * 32, fmt, sr_en, 0, 127))

    # Midpoint unbiasedness test block (500 beats of 0.25 in MXFP4_E2M1 with scale=127)
    mid_start = len(vectors)
    mid_count = 500
    bits_025 = [float_to_fp32_bits(0.25)] * 32
    for _ in range(mid_count):
        vectors.append((bits_025, int(Cm1Fmt.FMT_MXFP4_E2M1), 1, 1, 127))

    # Fill up to NUM_VECTORS with randomized Gaussian + uniform + raw-bit blocks
    rem = NUM_VECTORS - len(vectors)
    for idx in range(rem):
        fmt = idx % 5
        sr_en = (idx // 5) & 1
        ovr_en = 1 if (idx % 11 == 0) else 0
        ovr_s = int(rng.integers(100, 155)) if ovr_en else 127
        if idx % 13 == 0:
            # Raw 32-bit FP32 patterns (tests subnormals, extremes, Inf/NaN)
            blk = rng.integers(0, 1 << 32, size=32, dtype=np.uint32).tolist()
        else:
            scale_mag = float(2.0 ** int(rng.integers(-8, 9)))
            arr = (rng.standard_normal(32) * scale_mag).astype(np.float32)
            blk = arr.view(np.uint32).tolist()
        vectors.append((blk, fmt, sr_en, ovr_en, ovr_s))

    expected = []
    for (blk, fmt, sr_en, ovr_en, ovr_s) in vectors:
        s_exp, q_exp = sr_philox_quantize_block(
            blk,
            Cm1Fmt(fmt),
            sr_en=bool(sr_en),
            prng=prng,
            scale_override=ovr_s if ovr_en else None,
        )
        expected.append((s_exp, _pack_bytes(q_exp)))

    mismatches = 0
    checked = 0
    mid_ones = 0
    total_cycles = len(vectors) + PIPE_LATENCY + 4

    for cyc in range(total_cycles):
        if cyc < len(vectors):
            blk, fmt, sr_en, ovr_en, ovr_s = vectors[cyc]
            dut.valid_in.value = 1
            dut.x_in.value = _pack_u32s(blk)
            dut.fmt.value = fmt
            dut.sr_en.value = sr_en
            dut.scale_override_en.value = ovr_en
            dut.scale_override.value = ovr_s
        else:
            dut.valid_in.value = 0

        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")

        if int(dut.valid_out.value) == 1:
            got_s = int(dut.scale_e8m0_out.value)
            got_q = int(dut.q_out.value)
            exp_s, exp_q = expected[checked]
            if got_s != exp_s or got_q != exp_q:
                mismatches += 1
                if mismatches <= 5:
                    dut._log.error(
                        f"Mismatch vec#{checked}: fmt={vectors[checked][1]} sr={vectors[checked][2]} "
                        f"scale got={got_s} exp={exp_s} q got={got_q:#066x} exp={exp_q:#066x}"
                    )
            if mid_start <= checked < mid_start + mid_count:
                for lane in range(32):
                    if ((got_q >> (8 * lane)) & 0xFF) == 1:
                        mid_ones += 1
            checked += 1

    assert checked == NUM_VECTORS, f"Checked {checked} != {NUM_VECTORS}"
    assert mismatches == 0, f"sr_philox had {mismatches} bit mismatches!"

    # Verify hardware SR statistical unbiasedness on 500*32 = 16,000 midpoint draws
    mid_prob = mid_ones / (mid_count * 32)
    assert 0.48 < mid_prob < 0.52, f"Hardware SR unbiasedness failed: p={mid_prob:.4f}"

    result_path = os.environ.get("CM1_RESULT_JSON")
    if result_path:
        Path(result_path).write_text(
            json.dumps(
                {
                    "module": "sr_philox",
                    "vectors_tested": checked,
                    "seed": SEED,
                    "bit_exact_mismatches": mismatches,
                    "cycles_simulated": total_cycles + 6,
                    "pipeline_latency": PIPE_LATENCY,
                    "sr_midpoint_empirical_p": round(mid_prob, 5),
                    "status": "PASS",
                },
                indent=2,
            )
        )
