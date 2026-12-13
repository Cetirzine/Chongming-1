"""cocotb 2.1.0 bit-exact testbench for rtl/core/sram_bank_wrap.sv (>=12,000 ops)."""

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

from verif.golden.bit_exact_ops import sram_bank_swizzle

NUM_VECTORS = 12000
SEED = 202604


def _rand_256(rng):
    words = rng.integers(0, 1 << 64, size=4, dtype=np.uint64).tolist()
    return words[0] | (words[1] << 64) | (words[2] << 128) | (words[3] << 192)


@cocotb.test()
async def test_sram_bank_wrap_bit_exact(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    dut.rst_n.value = 0
    dut.buf_sel.value = 0
    dut.comp_en.value = 0
    dut.comp_we.value = 0
    dut.comp_xpose.value = 0
    dut.comp_addr.value = 0
    dut.comp_wdata.value = 0
    dut.dma_en.value = 0
    dut.dma_we.value = 0
    dut.dma_xpose.value = 0
    dut.dma_addr.value = 0
    dut.dma_wdata.value = 0

    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    rng = np.random.default_rng(SEED)
    mem_ref = [[0] * 256, [0] * 256]

    # Phase 1: Initialize all 256 words of Bank 0 (compute) & Bank 1 (DMA) simultaneously
    for addr in range(256):
        w0 = _rand_256(rng)
        w1 = _rand_256(rng)
        dut.buf_sel.value = 0
        dut.comp_en.value = 1
        dut.comp_we.value = 1
        dut.comp_xpose.value = 0
        dut.comp_addr.value = addr
        dut.comp_wdata.value = w0
        dut.dma_en.value = 1
        dut.dma_we.value = 1
        dut.dma_xpose.value = 0
        dut.dma_addr.value = addr
        dut.dma_wdata.value = w1
        mem_ref[0][sram_bank_swizzle(addr, False)] = w0
        mem_ref[1][sram_bank_swizzle(addr, False)] = w1
        await RisingEdge(dut.clk)

    # Phase 2: Explicit transpose check — write row-major (r,c), read col-major (c,r)
    mismatches = 0
    tested = 0

    for r in range(16):
        for c in range(16):
            addr_t = (c << 4) | r
            dut.buf_sel.value = 0
            dut.comp_en.value = 1
            dut.comp_we.value = 0
            dut.comp_xpose.value = 1
            dut.comp_addr.value = addr_t
            dut.dma_en.value = 1
            dut.dma_we.value = 0
            dut.dma_xpose.value = 1
            dut.dma_addr.value = addr_t

            exp_c = mem_ref[0][sram_bank_swizzle(addr_t, True)]
            exp_d = mem_ref[1][sram_bank_swizzle(addr_t, True)]
            # Verify transpose physically hits the exact (r, c) row-major slot!
            assert exp_c == mem_ref[0][sram_bank_swizzle((r << 4) | c, False)]

            await RisingEdge(dut.clk)
            await Timer(1, unit="ns")
            if int(dut.comp_rvalid.value) != 1 or int(dut.comp_rdata.value) != exp_c:
                mismatches += 1
            tested += 1
            if int(dut.dma_rvalid.value) != 1 or int(dut.dma_rdata.value) != exp_d:
                mismatches += 1
            tested += 1

    # Phase 3: Randomized simultaneous dual-port ops with frequent buf_sel & xpose toggles
    total_cycles = 256 + 256
    while tested < NUM_VECTORS:
        buf_sel = int(rng.integers(0, 2))
        c_en = 1
        c_we = int(rng.integers(0, 2))
        c_xp = int(rng.integers(0, 2))
        c_addr = int(rng.integers(0, 256))
        c_wd = _rand_256(rng) if c_we else 0

        d_en = 1
        d_we = int(rng.integers(0, 2))
        d_xp = int(rng.integers(0, 2))
        d_addr = int(rng.integers(0, 256))
        d_wd = _rand_256(rng) if d_we else 0

        dut.buf_sel.value = buf_sel
        dut.comp_en.value = c_en
        dut.comp_we.value = c_we
        dut.comp_xpose.value = c_xp
        dut.comp_addr.value = c_addr
        dut.comp_wdata.value = c_wd

        dut.dma_en.value = d_en
        dut.dma_we.value = d_we
        dut.dma_xpose.value = d_xp
        dut.dma_addr.value = d_addr
        dut.dma_wdata.value = d_wd

        c_bank = 1 if buf_sel else 0
        d_bank = 0 if buf_sel else 1
        c_pa = sram_bank_swizzle(c_addr, bool(c_xp))
        d_pa = sram_bank_swizzle(d_addr, bool(d_xp))

        exp_comp = None if c_we else mem_ref[c_bank][c_pa]
        exp_dma = None if d_we else mem_ref[d_bank][d_pa]
        if c_we:
            mem_ref[c_bank][c_pa] = c_wd
        if d_we:
            mem_ref[d_bank][d_pa] = d_wd

        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        total_cycles += 1

        if exp_comp is not None:
            if int(dut.comp_rvalid.value) != 1 or int(dut.comp_rdata.value) != exp_comp:
                mismatches += 1
            tested += 1
        else:
            if int(dut.comp_rvalid.value) != 0:
                mismatches += 1

        if exp_dma is not None:
            if int(dut.dma_rvalid.value) != 1 or int(dut.dma_rdata.value) != exp_dma:
                mismatches += 1
            tested += 1
        else:
            if int(dut.dma_rvalid.value) != 0:
                mismatches += 1

    assert tested >= NUM_VECTORS, f"Tested {tested} < {NUM_VECTORS}"
    assert mismatches == 0, f"sram_bank_wrap had {mismatches} bit mismatches!"

    result_path = os.environ.get("CM1_RESULT_JSON")
    if result_path:
        Path(result_path).write_text(
            json.dumps(
                {
                    "module": "sram_bank_wrap",
                    "vectors_tested": tested,
                    "seed": SEED,
                    "bit_exact_mismatches": mismatches,
                    "cycles_simulated": total_cycles + 5,
                    "status": "PASS",
                },
                indent=2,
            )
        )
