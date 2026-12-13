"""Verilator + cocotb 2.1.0 bit-exact testbench for rtl/fabric/bpd_gr_lane.sv."""

from __future__ import annotations
import json
import os
import random
from collections import deque
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

from fabric_golden import (
    CODEC_MODE_LOSSLESS,
    CODEC_MODE_PROG_Q1,
    CODEC_MODE_PROG_Q2,
    CODEC_MODE_SPARSE_24,
    BpdGrCodecGolden,
)


def gen_payload_for_mode(rng: random.Random, mode: int, idx: int) -> int:
    if mode == CODEC_MODE_SPARSE_24:
        if idx % 4 == 0:
            # Dense high-entropy vector to force raw_bypass in SPARSE_24 mode
            return rng.getrandbits(64)
        # Valid 2:4 sparse nibble vector (<= 2 non-zero nibbles per 4-nibble group)
        val = 0
        for g in range(4):
            k = rng.randint(0, 2)
            positions = rng.sample(range(4), k)
            for p in positions:
                nib = rng.randint(1, 15)
                val |= nib << (g * 16 + p * 4)
        return val

    cat = idx % 6
    if cat == 0:
        return 0  # all-zero
    if cat == 1:
        return (1 << 64) - 1  # all-ones (-1 in 2's comp -> 0 after XOR-sign!)
    if cat == 2:
        # Smooth small signed 2's complement values in [-15, +15] (high compression!)
        val = 0
        for e in range(8):
            x = rng.randint(-15, 15) & 0xFF
            val |= x << (e * 8)
        return val
    if cat == 3:
        # Medium dynamic range [-63, +63]
        val = 0
        for e in range(8):
            x = rng.randint(-63, 63) & 0xFF
            val |= x << (e * 8)
        return val
    if cat == 4:
        # High-entropy incompressible (like rotated MXFP4 -> hits raw_bypass!)
        return rng.getrandbits(64)
    # Mixed sparse/normal
    val = 0
    for e in range(8):
        x = 0 if rng.random() < 0.5 else (rng.randint(-7, 7) & 0xFF)
        val |= x << (e * 8)
    return val


@cocotb.test()
async def test_bpd_gr_lane_12k(dut):
    seed = 20261214
    rng = random.Random(seed)
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    dut.rst_n.value = 0
    dut.enc_in_valid.value = 0
    dut.enc_in_mode.value = 0
    dut.enc_in_exp_reset.value = 0
    dut.enc_in_exp.value = 0
    dut.enc_in_data.value = 0
    dut.enc_out_ready.value = 1
    dut.dec_in_valid.value = 0
    dut.dec_in_mode.value = 0
    dut.dec_in_exp_reset.value = 0
    dut.dec_in_packet.value = 0
    dut.dec_out_ready.value = 1

    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    golden = BpdGrCodecGolden()

    # Build 12,000 vectors: 3,000 per mode
    vectors = []
    cur_exp = 127
    for mode in (
        CODEC_MODE_LOSSLESS,
        CODEC_MODE_PROG_Q1,
        CODEC_MODE_PROG_Q2,
        CODEC_MODE_SPARSE_24,
    ):
        for i in range(3000):
            exp_reset = 1 if (i == 0 or i % 64 == 0) else 0
            if exp_reset:
                cur_exp = rng.randint(120, 134)
            elif i % 7 == 0:
                # Force escape delta (|delta| >= 4)
                cur_exp = (cur_exp + rng.choice([-20, -8, -5, 5, 11, 42])) & 0xFF
            else:
                cur_exp = (cur_exp + rng.randint(-3, 2)) & 0xFF
            data = gen_payload_for_mode(rng, mode, i)
            vectors.append((mode, exp_reset, cur_exp, data))

    enc_expected = deque()
    dec_expected = deque()

    mismatches = 0
    cycles = 0
    sent_idx = 0
    enc_done = 0
    dec_done = 0
    bypass_count = 0
    compressed_count = 0

    while dec_done < len(vectors):
        # Occasional backpressure on dec_out_ready to test stall-free ready/valid handshakes
        dec_rdy = 0 if (cycles % 29 == 7 and sent_idx < len(vectors)) else 1
        dut.dec_out_ready.value = dec_rdy
        # Connect encoder output -> decoder input with ready/valid handshake
        # Wait: drive enc_out_ready from dec_in_ready! We sample dec_in_ready after combinational settle,
        # or simply mirror dec_rdy (since dec_in_ready == !dec_out_valid || dec_out_ready).
        # Let's drive enc_out_ready = dec_rdy (strictly safe whenever dec_out_ready=dec_rdy).
        dut.enc_out_ready.value = dec_rdy

        # Determine if encoder will accept this cycle (if enc_in_ready)
        await cocotb.triggers.Timer(1, unit="ns")
        enc_can_push = int(dut.enc_in_ready.value) == 1
        dec_can_push = int(dut.dec_in_ready.value) == 1
        enc_has_out = int(dut.enc_out_valid.value) == 1

        # Drive encoder input (with occasional idle bubble every 41 cycles)
        if sent_idx < len(vectors) and (cycles % 41 != 13):
            mode, exp_reset, exp_v, data_v = vectors[sent_idx]
            dut.enc_in_valid.value = 1
            dut.enc_in_mode.value = mode
            dut.enc_in_exp_reset.value = exp_reset
            dut.enc_in_exp.value = exp_v
            dut.enc_in_data.value = data_v
            if enc_can_push:
                rb, bl, pbl, pkt = golden.encode(mode, exp_reset, exp_v, data_v)
                enc_expected.append((cycles, mode, exp_reset, exp_v, data_v, rb, bl, pbl, pkt))
                sent_idx += 1
        else:
            dut.enc_in_valid.value = 0

        # Feed encoder output directly into decoder input when both ready/valid
        if enc_has_out and int(dut.enc_out_ready.value) == 1:
            e_mode = int(dut.enc_out_mode.value)
            e_eres = int(dut.enc_out_exp_reset.value)
            e_rb = int(dut.enc_out_raw_bypass.value)
            e_bl = int(dut.enc_out_bitlen.value)
            e_pbl = int(dut.enc_out_payload_bitlen.value)
            e_pkt = int(dut.enc_out_packet.value)

            exp_cyc, g_mode, g_eres, g_exp, g_data, g_rb, g_bl, g_pbl, g_pkt = enc_expected.popleft()
            enc_done += 1
            if e_rb:
                bypass_count += 1
            else:
                compressed_count += 1

            # Verify bit-exact encoder outputs & +1b ceiling
            if (
                e_mode != g_mode
                or e_eres != g_eres
                or e_rb != g_rb
                or e_bl != g_bl
                or e_pbl != g_pbl
                or e_pkt != g_pkt
                or e_bl > 73
                or e_pbl > 65
            ):
                mismatches += 1
                if mismatches <= 5:
                    dut._log.error(
                        f"ENC mismatch #{enc_done}: rb={e_rb}/{g_rb} bl={e_bl}/{g_bl} pbl={e_pbl}/{g_pbl} pkt=0x{e_pkt:019x}/0x{g_pkt:019x}"
                    )

            dut.dec_in_valid.value = 1
            dut.dec_in_mode.value = e_mode
            dut.dec_in_exp_reset.value = e_eres
            dut.dec_in_packet.value = e_pkt
            if dec_can_push:
                d_exp, d_data = golden.decode(e_mode, e_eres, e_pkt)
                dec_expected.append((g_mode, g_exp, g_data, d_exp, d_data))
        else:
            dut.dec_in_valid.value = 0

        # Check decoder output handshake
        if int(dut.dec_out_valid.value) == 1 and dec_rdy == 1:
            got_mode = int(dut.dec_out_mode.value)
            got_exp = int(dut.dec_out_exp.value)
            got_data = int(dut.dec_out_data.value)
            g_mode, orig_exp, orig_data, exp_d_exp, exp_d_data = dec_expected.popleft()
            dec_done += 1

            if got_mode != g_mode or got_exp != exp_d_exp or got_data != exp_d_data:
                mismatches += 1
                if mismatches <= 5:
                    dut._log.error(
                        f"DEC mismatch #{dec_done} mode={g_mode}: exp={got_exp}/{exp_d_exp} data=0x{got_data:016x}/0x{exp_d_data:016x}"
                    )

            # Mode-specific mathematical guarantees
            if g_mode in (CODEC_MODE_LOSSLESS, CODEC_MODE_SPARSE_24):
                if got_exp != orig_exp or got_data != orig_data:
                    mismatches += 1
            elif g_mode in (CODEC_MODE_PROG_Q1, CODEC_MODE_PROG_Q2):
                max_err = 1 if g_mode == CODEC_MODE_PROG_Q1 else 3
                if got_exp != orig_exp:
                    mismatches += 1
                for e in range(8):
                    orig_b = (orig_data >> (e * 8)) & 0xFF
                    got_b = (got_data >> (e * 8)) & 0xFF
                    # Signed 8-bit difference
                    os_b = orig_b - 256 if orig_b >= 128 else orig_b
                    gs_b = got_b - 256 if got_b >= 128 else got_b
                    if abs(gs_b - os_b) > max_err:
                        mismatches += 1

        await RisingEdge(dut.clk)
        cycles += 1
        assert cycles < 40000, "Simulation watchdog exceeded"

    assert bypass_count > 0 and compressed_count > 0, "Expected both bypass and compressed paths exercised"

    out_path = os.environ.get("COCOTB_RESULT_JSON")
    if out_path:
        Path(out_path).write_text(
            json.dumps(
                {
                    "module": "bpd_gr_lane",
                    "vectors_tested": len(vectors),
                    "seed": seed,
                    "bit_exact_mismatches": mismatches,
                    "cycles_simulated": cycles,
                    "bypass_beats": bypass_count,
                    "compressed_beats": compressed_count,
                    "status": "PASS" if mismatches == 0 else "FAIL",
                },
                indent=2,
            )
        )
    assert mismatches == 0, f"bpd_gr_lane had {mismatches} mismatches"
