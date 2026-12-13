"""Verilator + cocotb 2.1.0 bit-exact testbench for rtl/fabric/tt_noc_router.sv."""

from __future__ import annotations
import json
import os
import random
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

from fabric_golden import (
    ICE_OP_ADD_BF16,
    ICE_OP_ADD_FP32,
    ICE_OP_ADD_INT32,
    ICE_OP_PASS,
    NOC_GCL_DEPTH,
    NOC_PB_FIFO_D,
    NOC_PLANE_A_W,
    NOC_PLANE_B_W,
    NOC_PORTS,
    P_EAST,
    P_LOCAL,
    P_NORTH,
    P_SOUTH,
    P_WEST,
    TtNocRouterGolden,
    encode_gcl_entry,
)


def pack_words(words: list[int], width: int) -> int:
    val = 0
    for idx, w in enumerate(words):
        val |= (w & ((1 << width) - 1)) << (idx * width)
    return val


def unpack_words(val: int, count: int, width: int) -> list[int]:
    mask = (1 << width) - 1
    return [(val >> (idx * width)) & mask for idx in range(count)]


def rand_bf16(rng: random.Random) -> int:
    r = rng.random()
    if r < 0.05:
        return rng.choice([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x3F80, 0xBF80])
    return rng.getrandbits(16)


def rand_fp32(rng: random.Random) -> int:
    r = rng.random()
    if r < 0.05:
        return rng.choice([
            0x00000000,
            0x80000000,
            0x7F800000,
            0xFF800000,
            0x7FC00000,
            0x3F800000,
            0xBF800000,
            0x00800000,
            0x7F7FFFFF,
        ])
    if r < 0.25:
        # Close exponents to stress cancellation and normalization
        sgn = rng.randint(0, 1)
        exp = rng.randint(124, 130)
        frac = rng.getrandbits(23)
        return (sgn << 31) | (exp << 23) | frac
    return rng.getrandbits(32)


@cocotb.test()
async def test_tt_noc_router_12k(dut):
    seed = 20261215
    rng = random.Random(seed)
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    my_x, my_y = 2, 2
    dut.rst_n.value = 0
    dut.my_x.value = my_x
    dut.my_y.value = my_y
    dut.mode_dynamic.value = 0
    dut.pa_run_en.value = 0
    dut.slot_sync_rst.value = 0
    dut.gcl_wr_en.value = 0
    dut.gcl_wr_addr.value = 0
    dut.gcl_wr_data.value = 0
    dut.pa_in_valid.value = 0
    dut.pa_in_data.value = 0
    dut.pb_in_valid.value = 0
    dut.pb_in_flit.value = 0
    dut.pb_credit_in.value = 0

    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    golden = TtNocRouterGolden(my_x=my_x, my_y=my_y)

    # Program all 64 GCL entries covering PASS, BF16, FP32, INT32 across all cardinal ports
    ops = [ICE_OP_PASS, ICE_OP_ADD_BF16, ICE_OP_ADD_FP32, ICE_OP_ADD_INT32]
    remotes = [P_NORTH, P_EAST, P_SOUTH, P_WEST]
    for addr in range(NOC_GCL_DEPTH):
        op = ops[addr % 4]
        rem = remotes[(addr // 4) % 4]
        valid_dsts = [p for p in range(NOC_PORTS) if p != rem]
        dst = valid_dsts[(addr // 16) % len(valid_dsts)]
        codes = [rng.randint(0, 3) for _ in range(NOC_PORTS)]
        entry = encode_gcl_entry(codes, ice_op=op, ice_remote_port=rem, ice_dst_port=dst)

        dut.gcl_wr_en.value = 1
        dut.gcl_wr_addr.value = addr
        dut.gcl_wr_data.value = entry
        golden.step(0, 0, 0, 1, addr, entry, 0, [0] * 5, 0, [0] * 5, 0)
        await RisingEdge(dut.clk)
    dut.gcl_wr_en.value = 0

    # Track upstream credit mirror for Plane B injection and downstream FIFO mirror for credit_in
    upstream_cred = [NOC_PB_FIFO_D] * NOC_PORTS
    downstream_inflight = [0] * NOC_PORTS
    # Multi-flit packet queues per input port
    in_pkt_q = [[] for _ in range(NOC_PORTS)]

    mismatches = 0
    total_vectors = 12000

    for cyc in range(total_vectors):
        if cyc < 4000:
            mode_dyn = 0
        elif cyc < 8000:
            mode_dyn = 1
        else:
            mode_dyn = 1 if ((cyc // 17) % 2 == 1) else 0

        # Generate Plane A data (rich FP32 / dual-BF16 / INT32 / metadata)
        pa_in_valid = rng.getrandbits(NOC_PORTS)
        pa_in_data = []
        for p in range(NOC_PORTS):
            meta = rng.getrandbits(16)
            if cyc % 3 == 0:
                lo = rand_bf16(rng)
                hi = rand_bf16(rng)
                payload32 = (hi << 16) | lo
            else:
                payload32 = rand_fp32(rng)
            pa_in_data.append((meta << 32) | payload32)

        # Generate Plane B legal XY DOR wormhole flits (respecting upstream credits)
        pb_in_valid = 0
        pb_in_flit = [0] * NOC_PORTS
        for p in range(NOC_PORTS):
            if not in_pkt_q[p] and rng.random() < 0.45:
                pkt_len = rng.randint(1, 3)
                # Legal XY coordinates: N/S inputs already have dx == my_x
                dx = my_x if p in (P_NORTH, P_SOUTH) else rng.randint(0, 4)
                dy = rng.randint(0, 4)
                for f_idx in range(pkt_len):
                    head = 1 if f_idx == 0 else 0
                    tail = 1 if f_idx == (pkt_len - 1) else 0
                    if head:
                        fl = (head << 15) | (tail << 14) | (dx << 10) | (dy << 6) | rng.getrandbits(6)
                    else:
                        fl = (head << 15) | (tail << 14) | rng.getrandbits(14)
                    in_pkt_q[p].append(fl)
            if in_pkt_q[p] and upstream_cred[p] > 0:
                pb_in_valid |= (1 << p)
                pb_in_flit[p] = in_pkt_q[p].pop(0)
                upstream_cred[p] -= 1

        # Downstream credit return (simulating downstream consumption with realistic backpressure)
        pb_credit_in = 0
        for o in range(NOC_PORTS):
            if downstream_inflight[o] > 0 and rng.random() < 0.75:
                pb_credit_in |= (1 << o)
                downstream_inflight[o] -= 1

        dut.mode_dynamic.value = mode_dyn
        dut.pa_run_en.value = 1
        dut.slot_sync_rst.value = 0
        dut.pa_in_valid.value = pa_in_valid
        dut.pa_in_data.value = pack_words(pa_in_data, NOC_PLANE_A_W)
        dut.pb_in_valid.value = pb_in_valid
        dut.pb_in_flit.value = pack_words(pb_in_flit, NOC_PLANE_B_W)
        dut.pb_credit_in.value = pb_credit_in

        exp_pav, exp_pad, exp_pbv, exp_pbf, exp_pbc = golden.step(
            mode_dyn, 1, 0, 0, 0, 0, pa_in_valid, pa_in_data, pb_in_valid, pb_in_flit, pb_credit_in
        )

        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")

        got_pav = int(dut.pa_out_valid.value)
        got_pad = unpack_words(int(dut.pa_out_data.value), NOC_PORTS, NOC_PLANE_A_W)
        got_pbv = int(dut.pb_out_valid.value)
        got_pbf = unpack_words(int(dut.pb_out_flit.value), NOC_PORTS, NOC_PLANE_B_W)
        got_pbc = int(dut.pb_credit_out.value)
        got_slot = int(dut.slot_cnt_out.value)
        got_creds = unpack_words(int(dut.pb_cred_cnt_dbg.value), NOC_PORTS, 3)

        # Update credit mirrors from RTL outputs
        for p in range(NOC_PORTS):
            if (got_pbc >> p) & 1:
                upstream_cred[p] += 1
            if (got_pbv >> p) & 1:
                downstream_inflight[p] += 1
            assert 0 <= got_creds[p] <= NOC_PB_FIFO_D

        if (
            got_pav != exp_pav
            or got_pad != exp_pad
            or got_pbv != exp_pbv
            or got_pbf != exp_pbf
            or got_pbc != exp_pbc
            or got_slot != golden.slot_cnt
        ):
            mismatches += 1
            if mismatches <= 5:
                dut._log.error(
                    f"Mismatch cyc={cyc} dyn={mode_dyn}: pav={got_pav:x}/{exp_pav:x} pbv={got_pbv:x}/{exp_pbv:x} pbc={got_pbc:x}/{exp_pbc:x}"
                )
                dut._log.error(f"  got_pad={[hex(x) for x in got_pad]} exp_pad={[hex(x) for x in exp_pad]}")
                dut._log.error(f"  got_pbf={[hex(x) for x in got_pbf]} exp_pbf={[hex(x) for x in exp_pbf]}")

    out_path = os.environ.get("COCOTB_RESULT_JSON")
    if out_path:
        Path(out_path).write_text(
            json.dumps(
                {
                    "module": "tt_noc_router",
                    "vectors_tested": total_vectors,
                    "seed": seed,
                    "bit_exact_mismatches": mismatches,
                    "cycles_simulated": total_vectors + NOC_GCL_DEPTH,
                    "status": "PASS" if mismatches == 0 else "FAIL",
                },
                indent=2,
            )
        )
    assert mismatches == 0, f"tt_noc_router had {mismatches} mismatches"
