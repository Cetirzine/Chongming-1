"""Verilator + cocotb 2.1.0 bit-exact testbench for rtl/fabric/shift2_remapper.sv."""

from __future__ import annotations
import json
import os
import random
from itertools import combinations
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

from fabric_golden import (
    SHIFT_N_LOGICAL,
    SHIFT_N_PHYS,
    shift2_compute_map,
    shift2_remapper_step,
)

W = 64
MASK_W = (1 << W) - 1


def pack_words(words: list[int], width: int) -> int:
    val = 0
    for idx, w in enumerate(words):
        val |= (w & ((1 << width) - 1)) << (idx * width)
    return val


def unpack_words(val: int, count: int, width: int) -> list[int]:
    mask = (1 << width) - 1
    return [(val >> (idx * width)) & mask for idx in range(count)]


@cocotb.test()
async def test_shift2_remapper_12k(dut):
    seed = 20261213
    rng = random.Random(seed)
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    dut.rst_n.value = 0
    dut.defect_mask.value = 0
    dut.log_in_valid.value = 0
    dut.log_in_data.value = 0
    dut.phys_in_valid.value = 0
    dut.phys_in_data.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    # Build exhaustive list of all 172 legal defect masks (0, 1, 2 defects)
    legal_masks = [0]
    for i in range(SHIFT_N_PHYS):
        legal_masks.append(1 << i)
    for i, j in combinations(range(SHIFT_N_PHYS), 2):
        legal_masks.append((1 << i) | (1 << j))
    assert len(legal_masks) == 172

    # Build >= 12,000 test vectors: 172 * 60 = 10,320 legal + 1,680 illegal (>=3 defects)
    test_masks: list[int] = []
    for m in legal_masks:
        test_masks.extend([m] * 60)
    while len(test_masks) < 12000:
        k = rng.randint(3, SHIFT_N_PHYS)
        bits = rng.sample(range(SHIFT_N_PHYS), k)
        m = 0
        for b in bits:
            m |= (1 << b)
        test_masks.append(m)

    mismatches = 0
    cycles = 0
    vectors_tested = len(test_masks)

    # Wave 2C timing contract: status outputs are the REGISTERED config of the current
    # defect_mask; the datapath of cycle k uses the config captured from cycle k-1
    # (reset parks the config in the safe/disabled state; the post-reset idle edge with
    # defect_mask=0 has already captured the mask-0 config before the first vector).
    prev_dmask: int | None = 0
    for vec_idx, dmask in enumerate(test_masks):
        log_in_valid = rng.getrandbits(SHIFT_N_LOGICAL)
        log_in_data = [rng.getrandbits(W) for _ in range(SHIFT_N_LOGICAL)]

        dm_eff = prev_dmask if prev_dmask is not None else dmask

        # On half of legal vectors, feed exact ingress output into egress to check bijection round-trip
        pre_rok, _, _, pre_pv, pre_pd, _, _ = shift2_remapper_step(
            dm_eff, log_in_valid, log_in_data, 0, [0] * SHIFT_N_PHYS, W
        )
        if pre_rok and (vec_idx % 2 == 0):
            phys_in_valid = pre_pv
            phys_in_data = list(pre_pd)
        else:
            phys_in_valid = rng.getrandbits(SHIFT_N_PHYS)
            phys_in_data = [rng.getrandbits(W) for _ in range(SHIFT_N_PHYS)]

        # Registered status of the CURRENT mask
        exp_rok, exp_sel, exp_map, _ = shift2_compute_map(dmask)
        # Datapath of the PREVIOUS mask's config
        if prev_dmask is None:
            exp_pv, exp_pd = 0, [0] * SHIFT_N_PHYS
            exp_lv, exp_ld = 0, [0] * SHIFT_N_LOGICAL
            data_rok = False
        else:
            data_rok, _, _, exp_pv, exp_pd, exp_lv, exp_ld = shift2_remapper_step(
                prev_dmask, log_in_valid, log_in_data, phys_in_valid, phys_in_data, W
            )
        prev_dmask = dmask

        dut.defect_mask.value = dmask
        dut.log_in_valid.value = log_in_valid
        dut.log_in_data.value = pack_words(log_in_data, W)
        dut.phys_in_valid.value = phys_in_valid
        dut.phys_in_data.value = pack_words(phys_in_data, W)

        await RisingEdge(dut.clk)
        cycles += 1
        # Wait 1ns after posedge for registered outputs to settle cleanly
        await Timer(1, unit="ns")

        got_rok = int(dut.repair_ok.value)
        got_sel = unpack_words(int(dut.shift_sel.value), SHIFT_N_LOGICAL, 2)
        got_map = unpack_words(int(dut.map_phys_idx.value), SHIFT_N_LOGICAL, 5)
        got_pv = int(dut.phys_out_valid.value)
        got_pd = unpack_words(int(dut.phys_out_data.value), SHIFT_N_PHYS, W)
        got_lv = int(dut.log_out_valid.value)
        got_ld = unpack_words(int(dut.log_out_data.value), SHIFT_N_LOGICAL, W)

        if (
            got_rok != int(exp_rok)
            or got_sel != exp_sel
            or got_map != exp_map
            or got_pv != exp_pv
            or got_pd != exp_pd
            or got_lv != exp_lv
            or got_ld != exp_ld
        ):
            mismatches += 1
            if mismatches <= 5:
                dut._log.error(
                    f"Mismatch at vec {vec_idx} dmask=0x{dmask:05x}: rok={got_rok}/{exp_rok} pv=0x{got_pv:x}/0x{exp_pv:x} lv=0x{got_lv:x}/0x{exp_lv:x}"
                )

        # Explicitly verify bijection egress(ingress(x)) == x when fed back
        if data_rok and pre_rok and (vec_idx % 2 == 0):
            if got_lv != log_in_valid:
                mismatches += 1
            for i in range(SHIFT_N_LOGICAL):
                if ((log_in_valid >> i) & 1) and (got_ld[i] != log_in_data[i]):
                    mismatches += 1

    out_path = os.environ.get("COCOTB_RESULT_JSON")
    if out_path:
        Path(out_path).write_text(
            json.dumps(
                {
                    "module": "shift2_remapper",
                    "vectors_tested": vectors_tested,
                    "seed": seed,
                    "bit_exact_mismatches": mismatches,
                    "cycles_simulated": cycles,
                    "status": "PASS" if mismatches == 0 else "FAIL",
                },
                indent=2,
            )
        )
    assert mismatches == 0, f"shift2_remapper had {mismatches} mismatches"
