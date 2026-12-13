"""cocotb 2.1.0 bit-exact testbench for rtl/core/mx_bdpu_lane.sv (>=12,000 vectors)."""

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
    FP32_POS_ZERO,
    float_to_bf16_bits,
    mx_bdpu_lane_step,
)

NUM_VECTORS = 12000
SEED = 202601
PIPE_LATENCY = 17   # MX_LANE_LATENCY (valid_in -> valid_out)
ACC_SLOTS = 6       # interleaved FP32 master accumulator slots (spacing contract)


def _pack_bytes(vals):
    out = 0
    for i, v in enumerate(vals):
        out |= (int(v) & 0xFF) << (8 * i)
    return out


def _pack_u16s(vals):
    out = 0
    for i, v in enumerate(vals):
        out |= (int(v) & 0xFFFF) << (16 * i)
    return out


def _make_sp24_mask(rng):
    """Generate a valid 2:4 structured sparsity 32-bit mask (2 ones per 4-bit nibble)."""
    nibbles = [0x3, 0x5, 0x6, 0x9, 0xA, 0xC]
    mask = 0
    for g in range(8):
        mask |= nibbles[int(rng.integers(0, 6))] << (4 * g)
    return mask


def _generate_vectors(num_vecs: int, seed: int):
    rng = np.random.default_rng(seed)
    vecs = []

    # 1. Explicit corner-case vectors (first ~200 vectors)
    # All-zero across all 7 formats
    for fmt in range(7):
        vecs.append((0, 0, 127, 127, fmt, 0, 0xFFFF_FFFF, 1, 1))

    # Max magnitude CSA stress test (32 x max E2M1=6.0, E3M2=28.0, E2M3=7.5, E4M3=448.0, E5M2=57344.0)
    max_codes = {
        Cm1Fmt.FMT_MXFP4_E2M1: 0x07,
        Cm1Fmt.FMT_MXFP6_E3M2: 0x1F,
        Cm1Fmt.FMT_MXFP6_E2M3: 0x1F,
        Cm1Fmt.FMT_MXFP8_E4M3: 0x7E,
        Cm1Fmt.FMT_MXFP8_E5M2: 0x7B,
    }
    for fmt, code in max_codes.items():
        a_max = _pack_bytes([code] * 32)
        b_max = _pack_bytes([code] * 32)
        vecs.append((a_max, b_max, 127, 127, int(fmt), 0, 0xFFFF_FFFF, 1, 1))
        # Exact cancellation: 16 positive + 16 negative
        neg_bit = 0x08 if fmt == Cm1Fmt.FMT_MXFP4_E2M1 else (0x20 if fmt in (Cm1Fmt.FMT_MXFP6_E3M2, Cm1Fmt.FMT_MXFP6_E2M3) else 0x80)
        a_mix = _pack_bytes([code] * 16 + [code | neg_bit] * 16)
        vecs.append((a_mix, b_max, 127, 127, int(fmt), 0, 0xFFFF_FFFF, 1, 1))

    # Scale NaN (0xFF), E4M3 NaN (0x7F), E5M2 Inf (+Inf, -Inf, +Inf + -Inf -> NaN), Inf * 0 -> NaN
    vecs.append((_pack_bytes([0x38] * 32), _pack_bytes([0x38] * 32), 0xFF, 127, int(Cm1Fmt.FMT_MXFP8_E4M3), 0, 0xFFFF_FFFF, 1, 1))
    vecs.append((_pack_bytes([0x7F] + [0x38] * 31), _pack_bytes([0x38] * 32), 127, 127, int(Cm1Fmt.FMT_MXFP8_E4M3), 0, 0xFFFF_FFFF, 1, 1))
    vecs.append((_pack_bytes([0x7C] + [0x3C] * 31), _pack_bytes([0x3C] * 32), 127, 127, int(Cm1Fmt.FMT_MXFP8_E5M2), 0, 0xFFFF_FFFF, 1, 1))
    vecs.append((_pack_bytes([0x7C, 0xFC] + [0x3C] * 30), _pack_bytes([0x3C] * 32), 127, 127, int(Cm1Fmt.FMT_MXFP8_E5M2), 0, 0xFFFF_FFFF, 1, 1))
    vecs.append((_pack_bytes([0x7C] + [0x00] * 31), _pack_bytes([0x00] * 32), 127, 127, int(Cm1Fmt.FMT_MXFP8_E5M2), 0, 0xFFFF_FFFF, 1, 1))

    # Subnormal underflow & overflow scale sweeps
    for sa, sb in [(0, 0), (1, 1), (20, 20), (240, 240), (254, 254)]:
        a_v = _pack_bytes([0x01] * 32)
        b_v = _pack_bytes([0x01] * 32)
        vecs.append((a_v, b_v, sa, sb, int(Cm1Fmt.FMT_MXFP8_E4M3), 0, 0xFFFF_FFFF, 1, 1))

    # BF16 special corners (subnormals, Inf, NaN, max finite)
    bf_max = _pack_u16s([0x7F7F] * 16)
    bf_sub = _pack_u16s([0x0001] * 16)
    bf_one = _pack_u16s([float_to_bf16_bits(1.0)] * 16)
    vecs.append((bf_max, bf_one, 0, 0, int(Cm1Fmt.FMT_BF16), 0, 0xFFFF_FFFF, 1, 1))
    vecs.append((bf_sub, bf_sub, 0, 0, int(Cm1Fmt.FMT_BF16), 0, 0xFFFF_FFFF, 1, 1))
    vecs.append((_pack_u16s([0x7F80] + [0x3F80] * 15), bf_one, 0, 0, int(Cm1Fmt.FMT_BF16), 0, 0xFFFF_FFFF, 1, 1))
    vecs.append((_pack_u16s([0x7FC0] + [0x3F80] * 15), bf_one, 0, 0, int(Cm1Fmt.FMT_BF16), 0, 0xFFFF_FFFF, 1, 1))

    # 2:4 Zero-skip exact equivalence pairs (100 pairs)
    for _ in range(100):
        fmt = int(rng.integers(0, 7))
        mask = _make_sp24_mask(rng)
        sa = int(rng.integers(90, 165))
        sb = int(rng.integers(90, 165))
        if fmt == int(Cm1Fmt.FMT_BF16):
            a_elems = [int(rng.integers(0, 65536)) & 0x7FFF for _ in range(16)]
            # avoid NaN/Inf in equivalence test
            a_elems = [e if ((e >> 7) & 0xFF) != 0xFF else 0x3F80 for e in a_elems]
            b_elems = [int(rng.integers(0, 65536)) & 0x7FFF for _ in range(16)]
            b_elems = [e if ((e >> 7) & 0xFF) != 0xFF else 0x3F80 for e in b_elems]
            a_zeroed = [a_elems[i] if ((mask >> i) & 1) else 0 for i in range(16)]
            vecs.append((_pack_u16s(a_elems), _pack_u16s(b_elems), sa, sb, fmt, 1, mask, 1, 1))
            vecs.append((_pack_u16s(a_zeroed), _pack_u16s(b_elems), sa, sb, fmt, 0, 0xFFFF_FFFF, 1, 1))
        else:
            a_elems = rng.integers(0, 256, size=32).tolist()
            b_elems = rng.integers(0, 256, size=32).tolist()
            a_zeroed = [a_elems[i] if ((mask >> i) & 1) else 0 for i in range(32)]
            vecs.append((_pack_bytes(a_elems), _pack_bytes(b_elems), sa, sb, fmt, 1, mask, 1, 1))
            vecs.append((_pack_bytes(a_zeroed), _pack_bytes(b_elems), sa, sb, fmt, 0, 0xFFFF_FFFF, 1, 1))

    # 2. Fill remaining up to num_vecs with rich randomized streaming vectors
    rem = num_vecs - len(vecs)
    for idx in range(rem):
        fmt = idx % 7
        sp_en = 1 if (idx % 3 == 0) else 0
        mask = _make_sp24_mask(rng) if sp_en else 0xFFFF_FFFF
        # Mix normal dynamic ranges with extreme scales
        if idx % 20 == 0:
            sa = int(rng.integers(0, 256))
            sb = int(rng.integers(0, 256))
        else:
            sa = int(rng.integers(96, 160))
            sb = int(rng.integers(96, 160))

        if fmt == int(Cm1Fmt.FMT_BF16):
            # Mix normal BF16 exponents with occasional subnormals/specials
            if idx % 17 == 0:
                a_words = rng.integers(0, 65536, size=16).tolist()
                b_words = rng.integers(0, 65536, size=16).tolist()
            else:
                ea = rng.integers(110, 145, size=16)
                eb = rng.integers(110, 145, size=16)
                sa_b = rng.integers(0, 2, size=16)
                sb_b = rng.integers(0, 2, size=16)
                ma = rng.integers(0, 128, size=16)
                mb = rng.integers(0, 128, size=16)
                a_words = ((sa_b << 15) | (ea << 7) | ma).tolist()
                b_words = ((sb_b << 15) | (eb << 7) | mb).tolist()
            a_bus = _pack_u16s(a_words)
            b_bus = _pack_u16s(b_words)
        else:
            a_bytes = rng.integers(0, 256, size=32).tolist()
            b_bytes = rng.integers(0, 256, size=32).tolist()
            # Keep E4M3/E5M2 mostly finite except periodic special tests
            if fmt == int(Cm1Fmt.FMT_MXFP8_E4M3) and (idx % 25 != 0):
                a_bytes = [x & 0xFE if (x & 0x7F) == 0x7F else x for x in a_bytes]
                b_bytes = [x & 0xFE if (x & 0x7F) == 0x7F else x for x in b_bytes]
            elif fmt == int(Cm1Fmt.FMT_MXFP8_E5M2) and (idx % 25 != 0):
                a_bytes = [x & 0xFB if ((x >> 2) & 0x1F) == 0x1F else x for x in a_bytes]
                b_bytes = [x & 0xFB if ((x >> 2) & 0x1F) == 0x1F else x for x in b_bytes]
            a_bus = _pack_bytes(a_bytes)
            b_bus = _pack_bytes(b_bytes)

        acc_clear = 1 if (idx % 8 == 0) else 0
        acc_en = 0 if (idx % 19 == 0) else 1
        vecs.append((a_bus, b_bus, sa, sb, fmt, sp_en, mask, acc_clear, acc_en))

    return vecs


@cocotb.test()
async def test_mx_bdpu_lane_bit_exact(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    # Reset
    dut.rst_n.value = 0
    dut.valid_in.value = 0
    dut.a_data.value = 0
    dut.b_data.value = 0
    dut.scale_a.value = 127
    dut.scale_b.value = 127
    dut.fmt.value = 0
    dut.sp24_en.value = 0
    dut.sp24_mask.value = 0xFFFF_FFFF
    dut.acc_clear.value = 0
    dut.acc_en.value = 0
    dut.acc_slot.value = 0

    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    vectors = _generate_vectors(NUM_VECTORS, SEED)

    # Pre-compute golden expected outputs (round-robin slot => legal same-slot spacing = 5)
    acc_model = [FP32_POS_ZERO] * ACC_SLOTS
    expected = []
    for n, (a_bus, b_bus, sa, sb, fmt, sp_en, mask, acc_clear, acc_en) in enumerate(vectors):
        slot = n % ACC_SLOTS
        dot_exp, acc_model[slot] = mx_bdpu_lane_step(
            acc_model[slot], a_bus, b_bus, sa, sb, Cm1Fmt(fmt), bool(sp_en), mask, bool(acc_clear), bool(acc_en)
        )
        expected.append((dot_exp, acc_model[slot], slot))

    mismatches = 0
    checked = 0
    total_cycles = len(vectors) + PIPE_LATENCY + 4

    for cyc in range(total_cycles):
        if cyc < len(vectors):
            a_bus, b_bus, sa, sb, fmt, sp_en, mask, acc_clear, acc_en = vectors[cyc]
            dut.valid_in.value = 1
            dut.a_data.value = a_bus
            dut.b_data.value = b_bus
            dut.scale_a.value = sa
            dut.scale_b.value = sb
            dut.fmt.value = fmt
            dut.sp24_en.value = sp_en
            dut.sp24_mask.value = mask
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
                        f"Mismatch vec#{checked}: fmt={vectors[checked][4]} "
                        f"dot got={got_dot:#010x} exp={exp_dot:#010x} | "
                        f"acc got={got_acc:#010x} exp={exp_acc:#010x}"
                    )
            checked += 1

    assert checked == NUM_VECTORS, f"Checked {checked} != {NUM_VECTORS}"
    assert mismatches == 0, f"mx_bdpu_lane had {mismatches} bit mismatches!"

    result_path = os.environ.get("CM1_RESULT_JSON")
    if result_path:
        Path(result_path).write_text(
            json.dumps(
                {
                    "module": "mx_bdpu_lane",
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
