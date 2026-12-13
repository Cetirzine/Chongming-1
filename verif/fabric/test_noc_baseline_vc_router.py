"""Verilator + cocotb 2.1.0 bit-exact testbench for rtl/fabric/noc_baseline_vc_router.sv."""

from __future__ import annotations
import json
import os
import random
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

from fabric_golden import (
    NOC_FLIT_W,
    NOC_PORTS,
    P_NORTH,
    P_SOUTH,
    NocBaselineVcRouterGolden,
)

NUM_VCS = 4
FIFO_D = 4


def pack_words(words: list[int], width: int) -> int:
    val = 0
    for idx, w in enumerate(words):
        val |= (w & ((1 << width) - 1)) << (idx * width)
    return val


def unpack_words(val: int, count: int, width: int) -> list[int]:
    mask = (1 << width) - 1
    return [(val >> (idx * width)) & mask for idx in range(count)]


def pack_cred_2d(mat: list[list[int]]) -> int:
    val = 0
    for p in range(NOC_PORTS):
        row = 0
        for v in range(NUM_VCS):
            if mat[p][v]:
                row |= (1 << v)
        val |= row << (p * NUM_VCS)
    return val


def unpack_cred_2d(val: int) -> list[list[int]]:
    res = []
    for p in range(NOC_PORTS):
        row = (val >> (p * NUM_VCS)) & ((1 << NUM_VCS) - 1)
        res.append([(row >> v) & 1 for v in range(NUM_VCS)])
    return res


@cocotb.test()
async def test_noc_baseline_vc_router_12k(dut):
    seed = 20261216
    rng = random.Random(seed)
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    my_x, my_y = 2, 2
    dut.rst_n.value = 0
    dut.my_x.value = my_x
    dut.my_y.value = my_y
    dut.in_valid.value = 0
    dut.in_vc.value = 0
    dut.in_flit.value = 0
    dut.credit_in.value = 0

    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    golden = NocBaselineVcRouterGolden(my_x=my_x, my_y=my_y, num_vcs=NUM_VCS, fifo_depth=FIFO_D)

    up_cred = [[FIFO_D] * NUM_VCS for _ in range(NOC_PORTS)]
    dn_inflight = [[0] * NUM_VCS for _ in range(NOC_PORTS)]
    in_pkt_q = [[[] for _ in range(NUM_VCS)] for _ in range(NOC_PORTS)]

    mismatches = 0
    total_vectors = 12000

    for cyc in range(total_vectors):
        in_valid = 0
        in_vc = [0] * NOC_PORTS
        in_flit = [0] * NOC_PORTS

        for p in range(NOC_PORTS):
            # Populate packets into random idle VCs
            for v in range(NUM_VCS):
                if not in_pkt_q[p][v] and rng.random() < 0.20:
                    pkt_len = rng.randint(1, 3)
                    dx = my_x if p in (P_NORTH, P_SOUTH) else rng.randint(0, 4)
                    dy = rng.randint(0, 4)
                    for f_idx in range(pkt_len):
                        head = 1 if f_idx == 0 else 0
                        tail = 1 if f_idx == (pkt_len - 1) else 0
                        if head:
                            fl = (
                                (head << 63)
                                | (tail << 62)
                                | (v << 60)
                                | (dx << 56)
                                | (dy << 52)
                                | rng.getrandbits(52)
                            )
                        else:
                            fl = (head << 63) | (tail << 62) | (v << 60) | rng.getrandbits(60)
                        in_pkt_q[p][v].append(fl)

            # Pick at most 1 VC on port p that has data and upstream credit
            cands = [v for v in range(NUM_VCS) if in_pkt_q[p][v] and up_cred[p][v] > 0]
            if cands:
                chosen_v = rng.choice(cands)
                in_valid |= (1 << p)
                in_vc[p] = chosen_v
                in_flit[p] = in_pkt_q[p][chosen_v].pop(0)
                up_cred[p][chosen_v] -= 1

        credit_in = [[0] * NUM_VCS for _ in range(NOC_PORTS)]
        for o in range(NOC_PORTS):
            for ov in range(NUM_VCS):
                if dn_inflight[o][ov] > 0 and rng.random() < 0.75:
                    credit_in[o][ov] = 1
                    dn_inflight[o][ov] -= 1

        dut.in_valid.value = in_valid
        dut.in_vc.value = pack_words(in_vc, 2)
        dut.in_flit.value = pack_words(in_flit, NOC_FLIT_W)
        dut.credit_in.value = pack_cred_2d(credit_in)

        exp_ov, exp_ovc, exp_ofl, exp_cout = golden.step(in_valid, in_vc, in_flit, credit_in)

        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")

        got_ov = int(dut.out_valid.value)
        got_ovc = unpack_words(int(dut.out_vc.value), NOC_PORTS, 2)
        got_ofl = unpack_words(int(dut.out_flit.value), NOC_PORTS, NOC_FLIT_W)
        got_cout = unpack_cred_2d(int(dut.credit_out.value))

        for p in range(NOC_PORTS):
            for v in range(NUM_VCS):
                if got_cout[p][v]:
                    up_cred[p][v] += 1
            if (got_ov >> p) & 1:
                dn_inflight[p][got_ovc[p]] += 1

        if got_ov != exp_ov or got_ovc != exp_ovc or got_ofl != exp_ofl or got_cout != exp_cout:
            mismatches += 1
            if mismatches <= 5:
                dut._log.error(
                    f"Mismatch cyc={cyc}: ov={got_ov:x}/{exp_ov:x} ovc={got_ovc}/{exp_ovc}"
                )

    out_path = os.environ.get("COCOTB_RESULT_JSON")
    if out_path:
        Path(out_path).write_text(
            json.dumps(
                {
                    "module": "noc_baseline_vc_router",
                    "vectors_tested": total_vectors,
                    "seed": seed,
                    "bit_exact_mismatches": mismatches,
                    "cycles_simulated": total_vectors,
                    "status": "PASS" if mismatches == 0 else "FAIL",
                },
                indent=2,
            )
        )
    assert mismatches == 0, f"noc_baseline_vc_router had {mismatches} mismatches"
