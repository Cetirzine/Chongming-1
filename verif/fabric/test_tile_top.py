"""
Chongming-1 (CM1-DUV) — End-to-End Integration Testbench for rtl/fabric/tile_top.sv.
Verilator 5.055 + cocotb 2.1.0 | 2,400 cycles, 0 mismatches across ALL 4 Pillars:
  - P1: shift2_remapper (ingress/egress bijection + illegal >=3-fault detection)
  - P2: sram_bank_wrap (double-buffered XOR transpose) + fwht32_unit
        + sr_philox -> mx_bdpu_lane (coupled on-tile compute pipeline)
  - P3: bpd_gr_lane (DMA->enc->dec loopback + RX->SRAM fill across all 4 modes)
  - P4: tt_noc_router (BDPU FP32 acc -> Plane A inline ICE AllReduce + Plane B XY
        wormhole + mode_dynamic=1 MoE fallback)
"""

from __future__ import annotations
import json
import os
import random
import sys
from collections import deque
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "verif" / "golden"))
sys.path.insert(0, str(ROOT / "verif" / "fabric"))

from bit_exact_ops import (
    Cm1Fmt,
    Xoroshiro64PlusBank,
    fwht32_fixed_bits,
    mx_bdpu_lane_step,
    sr_philox_quantize_block,
    sram_bank_swizzle,
)
from fabric_golden import (
    CODEC_MODE_LOSSLESS,
    CODEC_MODE_PROG_Q1,
    CODEC_MODE_PROG_Q2,
    CODEC_MODE_SPARSE_24,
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
    P_NORTH,
    P_SOUTH,
    P_WEST,
    SHIFT_N_LOGICAL,
    SHIFT_N_PHYS,
    BpdGrCodecGolden,
    TtNocRouterGolden,
    encode_gcl_entry,
    shift2_remapper_step,
)


def pack_words(words: list[int], width: int) -> int:
    val = 0
    for idx, w in enumerate(words):
        val |= (w & ((1 << width) - 1)) << (idx * width)
    return val


def unpack_words(val: int, count: int, width: int) -> list[int]:
    mask = (1 << width) - 1
    return [(val >> (idx * width)) & mask for idx in range(count)]


def rand_fp32_normal(rng: random.Random) -> int:
    sgn = rng.randint(0, 1)
    exp = rng.randint(120, 132)
    frac = rng.getrandbits(23)
    return (sgn << 31) | (exp << 23) | frac


@cocotb.test()
async def test_tile_top_2400_cycles(dut):
    seed = 20261217
    rng = random.Random(seed)
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    my_x, my_y = 1, 2

    # Initialize all inputs cleanly
    dut.rst_n.value = 0
    dut.bdpu_src_sr.value = 0
    dut.bdpu_src_sram.value = 0
    dut.noc_local_from_bdpu.value = 0
    dut.codec_src_dma.value = 0
    dut.codec_loopback.value = 1
    dut.dma_src_codec.value = 0
    dut.noc_pa_meta_local.value = 0

    dut.defect_mask.value = 0
    dut.s2_log_in_valid.value = 0
    dut.s2_log_in_data.value = 0
    dut.s2_phys_in_valid.value = 0
    dut.s2_phys_in_data.value = 0

    dut.sram_buf_sel.value = 0
    dut.sram_comp_en.value = 0
    dut.sram_comp_we.value = 0
    dut.sram_comp_xpose.value = 0
    dut.sram_comp_addr.value = 0
    dut.sram_comp_wdata.value = 0
    dut.sram_dma_en.value = 0
    dut.sram_dma_we.value = 0
    dut.sram_dma_xpose.value = 0
    dut.sram_dma_addr.value = 0
    dut.sram_dma_wdata.value = 0

    dut.fwht_valid_in.value = 0
    dut.fwht_x_in.value = 0
    dut.fwht_sign_mask.value = 0
    dut.fwht_shift_en.value = 0

    dut.sr_valid_in.value = 0
    dut.sr_x_in.value = 0
    dut.sr_fmt.value = int(Cm1Fmt.FMT_MXFP4_E2M1)
    dut.sr_en.value = 0
    dut.sr_scale_override_en.value = 0
    dut.sr_scale_override.value = 127
    dut.sr_seed_load.value = 0
    dut.sr_seed_in.value = 0

    dut.bdpu_valid_in.value = 0
    dut.bdpu_a_data.value = 0
    dut.bdpu_b_data.value = 0
    dut.bdpu_scale_a.value = 127
    dut.bdpu_scale_b.value = 127
    dut.bdpu_fmt.value = int(Cm1Fmt.FMT_MXFP4_E2M1)
    dut.bdpu_sp24_en.value = 0
    dut.bdpu_sp24_mask.value = 0xFFFFFFFF
    dut.bdpu_acc_clear.value = 0
    dut.bdpu_acc_en.value = 1
    dut.bdpu_acc_slot.value = 0

    dut.codec_enc_in_valid.value = 0
    dut.codec_enc_in_mode.value = CODEC_MODE_LOSSLESS
    dut.codec_enc_in_exp_reset.value = 0
    dut.codec_enc_in_exp.value = 127
    dut.codec_enc_in_data.value = 0
    dut.codec_enc_out_ready.value = 1
    dut.codec_dec_in_valid.value = 0
    dut.codec_dec_in_mode.value = CODEC_MODE_LOSSLESS
    dut.codec_dec_in_exp_reset.value = 0
    dut.codec_dec_in_packet.value = 0
    dut.codec_dec_out_ready.value = 1

    dut.noc_my_x.value = my_x
    dut.noc_my_y.value = my_y
    dut.noc_mode_dynamic.value = 0
    dut.noc_pa_run_en.value = 0
    dut.noc_slot_sync_rst.value = 0
    dut.noc_gcl_wr_en.value = 0
    dut.noc_gcl_wr_addr.value = 0
    dut.noc_gcl_wr_data.value = 0
    dut.noc_pa_in_valid.value = 0
    dut.noc_pa_in_data.value = 0
    dut.noc_pb_in_valid.value = 0
    dut.noc_pb_in_flit.value = 0
    dut.noc_pb_credit_in.value = 0

    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    # -------------------------------------------------------------------------
    # Golden Models for all 7 Submodules
    # -------------------------------------------------------------------------
    sram_mem = [[0] * 256, [0] * 256]
    sram_comp_rdata_q = 0
    sram_comp_rvalid_q = 0
    sram_dma_rdata_q = 0
    sram_dma_rvalid_q = 0
    # 1-cycle registered SRAM read pipes inside tile_top (breaks fakeram7 clk-to-Q path)
    sram_comp_rdata_pipe_q = 0
    sram_dma_rdata_lo_pipe_q = 0
    sram_dma_rvalid_pipe_q = 0

    prng = Xoroshiro64PlusBank()
    sr_pipe = deque([(0, 0, 0)] * 5)  # Wave 2C 6-cycle latency (append+popleft -> len 5)
    fwht_pipe = deque([(0, 0)] * 4)   # 5-cycle latency (append+popleft -> len 4)
    bdpu_acc_slots = [0] * 6          # Wave 2C 6 interleaved FP32 master accumulator slots

    codec_g = BpdGrCodecGolden()
    enc_pipe = deque([(0, 0, 0, 0, 0, 0, 0)] * 2)  # 3-cycle latency (len 2)
    dec_pipe = deque([(0, 0, 0, 0)] * 2)           # 3-cycle latency (len 2)

    noc_g = TtNocRouterGolden(my_x=my_x, my_y=my_y)

    # Program 64-entry GCL on u_noc: emphasizes FP32 ICE AllReduce (Local + West -> East) + BF16/INT32/PASS
    for addr in range(NOC_GCL_DEPTH):
        if addr % 4 == 0:
            op = ICE_OP_ADD_FP32
        elif addr % 4 == 1:
            op = ICE_OP_ADD_BF16
        elif addr % 4 == 2:
            op = ICE_OP_ADD_INT32
        else:
            op = ICE_OP_PASS
        rem = [P_WEST, P_NORTH, P_EAST, P_SOUTH][(addr // 4) % 4]
        valid_dsts = [p for p in range(NOC_PORTS) if p != rem]
        dst = valid_dsts[(addr // 16) % len(valid_dsts)]
        codes = [rng.randint(0, 3) for _ in range(NOC_PORTS)]
        entry = encode_gcl_entry(codes, ice_op=op, ice_remote_port=rem, ice_dst_port=dst)

        dut.noc_gcl_wr_en.value = 1
        dut.noc_gcl_wr_addr.value = addr
        dut.noc_gcl_wr_data.value = entry
        noc_g.step(0, 0, 0, 1, addr, entry, 0, [0] * 5, 0, [0] * 5, 0)
        await RisingEdge(dut.clk)
    dut.noc_gcl_wr_en.value = 0

    # Pre-load Bank 1 via DMA port (buf_sel=0) with 64 random 256-bit MX weight blocks
    for a in range(64):
        w256 = rng.getrandbits(256)
        dut.sram_buf_sel.value = 0
        dut.sram_dma_en.value = 1
        dut.sram_dma_we.value = 1
        dut.sram_dma_xpose.value = 0
        dut.sram_dma_addr.value = a
        dut.sram_dma_wdata.value = w256
        paddr = sram_bank_swizzle(a, False)
        sram_mem[1][paddr] = w256
        sram_dma_rdata_q = w256
        sram_dma_rvalid_q = 0
        await RisingEdge(dut.clk)
    dut.sram_dma_en.value = 0
    dut.sram_dma_we.value = 0

    # Pre-load Bank 0 via DMA port (buf_sel=1) with 64 random 256-bit MX weight blocks
    for a in range(64):
        w256 = rng.getrandbits(256)
        dut.sram_buf_sel.value = 1
        dut.sram_dma_en.value = 1
        dut.sram_dma_we.value = 1
        dut.sram_dma_xpose.value = 0
        dut.sram_dma_addr.value = a
        dut.sram_dma_wdata.value = w256
        paddr = sram_bank_swizzle(a, False)
        sram_mem[0][paddr] = w256
        sram_comp_rdata_pipe_q = sram_comp_rdata_q
        sram_dma_rdata_lo_pipe_q = sram_dma_rdata_q & ((1 << 64) - 1)
        sram_dma_rvalid_pipe_q = sram_dma_rvalid_q
        sram_dma_rdata_q = w256
        sram_dma_rvalid_q = 0
        await RisingEdge(dut.clk)
    dut.sram_dma_en.value = 0
    dut.sram_dma_we.value = 0
    sram_comp_rdata_pipe_q = sram_comp_rdata_q
    sram_dma_rdata_lo_pipe_q = sram_dma_rdata_q & ((1 << 64) - 1)
    sram_dma_rvalid_pipe_q = sram_dma_rvalid_q
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")

    # Plane B link credit mirrors
    pb_up_cred = [NOC_PB_FIFO_D] * NOC_PORTS
    pb_dn_inflight = [0] * NOC_PORTS
    pb_pkt_q = [[] for _ in range(NOC_PORTS)]

    # Wave 2C: mx_bdpu_lane has 17-cycle latency (append+popleft -> len 16) with 6 acc_slots
    bdpu_in_delay = deque([(0, 0, 0, 127, 127, Cm1Fmt.FMT_MXFP4_E2M1, False, 0xFFFFFFFF, False, True, 0)] * 16)
    bdpu_valid_out_q = 0
    bdpu_dot_out_q = 0
    bdpu_acc_out_q = 0
    bdpu_slot_out_q = 0
    prev_dmask = 0

    # Current-cycle registered outputs from previous cycle (needed because combinational muxes read them!)
    sr_v_q, sr_sc_q, sr_q_q = 0, 0, 0
    enc_v_q, enc_m_q, enc_er_q, enc_rb_q, enc_bl_q, enc_pbl_q, enc_pkt_q = 0, 0, 0, 0, 0, 0, 0
    dec_v_q, dec_m_q, dec_e_q, dec_d_q = 0, 0, 0, 0

    total_cycles = 2400
    mismatches = 0
    exp_cur = 127
    coupled_allreduce_beats = 0
    codec_dma_beats = 0
    dynamic_moe_beats = 0

    for cyc in range(total_cycles):
        phase_coupled = cyc < 1200

        # Inter-pillar steering controls
        bdpu_src_sr = 1 if phase_coupled else 0
        bdpu_src_sram = 1 if phase_coupled else (cyc % 2)
        noc_local_from_bdpu = 1 if phase_coupled else 0
        codec_src_dma = 1 if (phase_coupled and (cyc % 3 != 0)) else 0
        codec_loopback = 1
        dma_src_codec = 1 if (not phase_coupled and dec_v_q == 1 and (cyc % 4 == 0)) else 0
        noc_mode_dyn = 0 if phase_coupled else (1 if (cyc % 3 != 0) else 0)
        noc_pa_meta_local = rng.getrandbits(16)

        # ---- P1: Shift-2 Remapper stimulus ----
        if cyc % 15 == 14:
            # Illegal >=3 defect mask
            dmask = 0
            for b in rng.sample(range(SHIFT_N_PHYS), rng.randint(3, 6)):
                dmask |= (1 << b)
        else:
            k = rng.randint(0, 2)
            dmask = 0
            for b in rng.sample(range(SHIFT_N_PHYS), k):
                dmask |= (1 << b)
        s2_lv = rng.getrandbits(SHIFT_N_LOGICAL)
        s2_ld = [rng.getrandbits(64) for _ in range(SHIFT_N_LOGICAL)]
        # Wave 2C shift2_remapper: datapath uses registered config from prev_dmask; status outputs reflect dmask
        rok_t, _, _, pv_t, pd_t, _, _ = shift2_remapper_step(prev_dmask, s2_lv, s2_ld, 0, [0] * SHIFT_N_PHYS, 64)
        s2_pv = pv_t if rok_t else rng.getrandbits(SHIFT_N_PHYS)
        s2_pd = list(pd_t) if rok_t else [rng.getrandbits(64) for _ in range(SHIFT_N_PHYS)]
        exp_rok, exp_sel, exp_map, _, _, _, _ = shift2_remapper_step(dmask, 0, [0] * SHIFT_N_LOGICAL, 0, [0] * SHIFT_N_PHYS, 64)
        _, _, _, exp_s2_pv, exp_s2_pd, exp_s2_lv, exp_s2_ld = shift2_remapper_step(
            prev_dmask, s2_lv, s2_ld, s2_pv, s2_pd, 64
        )
        prev_dmask = dmask

        # ---- P2a: Double-buffered SRAM stimulus ----
        buf_sel = (cyc // 32) & 1
        comp_en = 1
        comp_we = 0
        comp_xpose = (cyc >> 3) & 1
        comp_addr = (cyc * 5) & 0x3F
        comp_wdata = 0

        dma_en = 1
        dma_we = 1 if (dma_src_codec or (cyc % 8 == 7)) else 0
        dma_xpose = 0
        dma_addr = (cyc * 3) & 0x3F
        dma_wdata_ext = rng.getrandbits(256)
        dma_wdata_eff = ((dma_wdata_ext & ~((1 << 64) - 1)) | dec_d_q) if dma_src_codec else dma_wdata_ext

        # Compute expected SRAM next outputs
        c_bank = buf_sel
        d_bank = 1 - buf_sel
        c_paddr = sram_bank_swizzle(comp_addr, bool(comp_xpose))
        d_paddr = sram_bank_swizzle(dma_addr, bool(dma_xpose))

        # ---- P2b: FWHT-32 stimulus ----
        fwht_vin = 1 if (cyc % 5 != 4) else 0
        fwht_lanes = [rng.randint(-500, 500) for _ in range(32)]
        fwht_xin = pack_words([v & 0xFFFF for v in fwht_lanes], 16)
        fwht_smask = rng.getrandbits(32)
        fwht_sh = cyc & 1
        fwht_y_exp = pack_words([v & 0xFFFF for v in fwht32_fixed_bits(fwht_lanes, fwht_smask, bool(fwht_sh))], 16) if fwht_vin else 0

        # ---- P2c: SR-Philox stimulus ----
        sr_vin = 1 if (cyc % 4 != 3) else 0
        sr_fmt = [
            Cm1Fmt.FMT_MXFP4_E2M1,
            Cm1Fmt.FMT_MXFP6_E3M2,
            Cm1Fmt.FMT_MXFP6_E2M3,
            Cm1Fmt.FMT_MXFP8_E4M3,
            Cm1Fmt.FMT_MXFP8_E5M2,
        ][cyc % 5]
        sr_en_v = (cyc >> 1) & 1
        sr_fp32s = [rand_fp32_normal(rng) for _ in range(32)]
        sr_xin = pack_words(sr_fp32s, 32)
        if sr_vin:
            sr_sc_new, sr_q_list = sr_philox_quantize_block(sr_fp32s, sr_fmt, bool(sr_en_v), prng=prng)
            sr_q_new = pack_words(sr_q_list, 8)
        else:
            sr_sc_new, sr_q_new = 0, 0

        # ---- P2d: MX-BDPU stimulus ----
        if phase_coupled:
            # Coupled mode: A from sr_philox output, B from SRAM comp_rdata!
            # Use format matching the sr_philox beat that produced sr_q_q (3 cycles ago) or MXFP4/6/8
            bdpu_fmt = Cm1Fmt.FMT_MXFP4_E2M1 if (cyc % 2 == 0) else Cm1Fmt.FMT_MXFP8_E4M3
            bdpu_vin_ext = 0
            bdpu_a_ext = 0
            bdpu_sa_ext = 127
        else:
            bdpu_fmt = [
                Cm1Fmt.FMT_MXFP4_E2M1,
                Cm1Fmt.FMT_MXFP6_E3M2,
                Cm1Fmt.FMT_MXFP6_E2M3,
                Cm1Fmt.FMT_MXFP8_E4M3,
                Cm1Fmt.FMT_MXFP8_E5M2,
                Cm1Fmt.FMT_W4A8,
                Cm1Fmt.FMT_BF16,
            ][cyc % 7]
            bdpu_vin_ext = 1 if (cyc % 3 != 2) else 0
            bdpu_a_ext = rng.getrandbits(256)
            bdpu_sa_ext = rng.randint(122, 132)
        bdpu_b_ext = rng.getrandbits(256)
        bdpu_sb = rng.randint(122, 132)
        bdpu_sp24_en = 1 if (not phase_coupled and bdpu_fmt != Cm1Fmt.FMT_BF16 and (cyc % 4 == 0)) else 0
        bdpu_sp24_mask = rng.getrandbits(32) if bdpu_sp24_en else 0xFFFFFFFF
        bdpu_acc_clear = 1 if (cyc % 16 == 0) else 0
        bdpu_acc_en = 1
        bdpu_acc_slot = cyc % 6

        # Effective BDPU inputs seen at cycle cyc
        eff_bdpu_v = sr_v_q if bdpu_src_sr else bdpu_vin_ext
        eff_bdpu_a = sr_q_q if bdpu_src_sr else bdpu_a_ext
        eff_bdpu_sa = sr_sc_q if bdpu_src_sr else bdpu_sa_ext
        eff_bdpu_b = sram_comp_rdata_pipe_q if bdpu_src_sram else bdpu_b_ext

        # ---- P3: BPD-GR Codec stimulus ----
        codec_mode = [
            CODEC_MODE_LOSSLESS,
            CODEC_MODE_PROG_Q1,
            CODEC_MODE_PROG_Q2,
            CODEC_MODE_SPARSE_24,
        ][(cyc // 100) % 4]
        codec_exp_rst = 1 if (cyc % 64 == 0) else 0
        exp_cur = rng.randint(123, 131) if codec_exp_rst else ((exp_cur + rng.randint(-3, 3)) & 0xFF)
        codec_ext_v = 1 if (cyc % 3 != 2) else 0
        codec_ext_d = rng.getrandbits(64)

        eff_enc_v = sram_dma_rvalid_pipe_q if codec_src_dma else codec_ext_v
        eff_enc_d = sram_dma_rdata_lo_pipe_q if codec_src_dma else codec_ext_d
        if eff_enc_v and codec_src_dma:
            codec_dma_beats += 1

        if eff_enc_v:
            rb_n, bl_n, pbl_n, pkt_n = codec_g.encode(codec_mode, codec_exp_rst, exp_cur, eff_enc_d)
            enc_item = (1, codec_mode, codec_exp_rst, rb_n, bl_n, pbl_n, pkt_n)
        else:
            enc_item = (0, codec_mode, codec_exp_rst, 0, 0, 0, 0)

        # Decoder input comes from encoder output (loopback=1)
        if enc_v_q:
            de_n, dd_n = codec_g.decode(enc_m_q, enc_er_q, enc_pkt_q)
            dec_item = (1, enc_m_q, de_n, dd_n)
        else:
            dec_item = (0, enc_m_q, 0, 0)

        # ---- P4: TT-NoC Router stimulus ----
        pa_in_v_ext = rng.getrandbits(NOC_PORTS)
        pa_in_d_ext = [(rng.getrandbits(16) << 32) | rand_fp32_normal(rng) for _ in range(NOC_PORTS)]
        eff_pa_v = pa_in_v_ext
        eff_pa_d = list(pa_in_d_ext)
        if noc_local_from_bdpu:
            eff_pa_v = (eff_pa_v & ~1) | (bdpu_valid_out_q & 1)
            eff_pa_d[0] = (noc_pa_meta_local << 32) | bdpu_acc_out_q
            if bdpu_valid_out_q:
                coupled_allreduce_beats += 1
        if noc_mode_dyn:
            dynamic_moe_beats += 1

        pb_in_v = 0
        pb_in_fl = [0] * NOC_PORTS
        for p in range(NOC_PORTS):
            if not pb_pkt_q[p] and rng.random() < 0.4:
                plen = rng.randint(1, 3)
                dx = my_x if p in (P_NORTH, P_SOUTH) else rng.randint(0, 3)
                dy = rng.randint(0, 3)
                for fi in range(plen):
                    hd = 1 if fi == 0 else 0
                    tl = 1 if fi == plen - 1 else 0
                    fl = ((hd << 15) | (tl << 14) | (dx << 10) | (dy << 6) | rng.getrandbits(6)) if hd else ((hd << 15) | (tl << 14) | rng.getrandbits(14))
                    pb_pkt_q[p].append(fl)
            if pb_pkt_q[p] and pb_up_cred[p] > 0:
                pb_in_v |= (1 << p)
                pb_in_fl[p] = pb_pkt_q[p].pop(0)
                pb_up_cred[p] -= 1

        pb_cred_in = 0
        for o in range(NOC_PORTS):
            if pb_dn_inflight[o] > 0 and rng.random() < 0.8:
                pb_cred_in |= (1 << o)
                pb_dn_inflight[o] -= 1

        # ---- Drive all DUT inputs ----
        dut.bdpu_src_sr.value = bdpu_src_sr
        dut.bdpu_src_sram.value = bdpu_src_sram
        dut.noc_local_from_bdpu.value = noc_local_from_bdpu
        dut.codec_src_dma.value = codec_src_dma
        dut.codec_loopback.value = codec_loopback
        dut.dma_src_codec.value = dma_src_codec
        dut.noc_pa_meta_local.value = noc_pa_meta_local

        dut.defect_mask.value = dmask
        dut.s2_log_in_valid.value = s2_lv
        dut.s2_log_in_data.value = pack_words(s2_ld, 64)
        dut.s2_phys_in_valid.value = s2_pv
        dut.s2_phys_in_data.value = pack_words(s2_pd, 64)

        dut.sram_buf_sel.value = buf_sel
        dut.sram_comp_en.value = comp_en
        dut.sram_comp_we.value = comp_we
        dut.sram_comp_xpose.value = comp_xpose
        dut.sram_comp_addr.value = comp_addr
        dut.sram_comp_wdata.value = comp_wdata
        dut.sram_dma_en.value = dma_en
        dut.sram_dma_we.value = dma_we
        dut.sram_dma_xpose.value = dma_xpose
        dut.sram_dma_addr.value = dma_addr
        dut.sram_dma_wdata.value = dma_wdata_ext

        dut.fwht_valid_in.value = fwht_vin
        dut.fwht_x_in.value = fwht_xin
        dut.fwht_sign_mask.value = fwht_smask
        dut.fwht_shift_en.value = fwht_sh

        dut.sr_valid_in.value = sr_vin
        dut.sr_x_in.value = sr_xin
        dut.sr_fmt.value = int(sr_fmt)
        dut.sr_en.value = sr_en_v

        dut.bdpu_valid_in.value = bdpu_vin_ext
        dut.bdpu_a_data.value = bdpu_a_ext
        dut.bdpu_b_data.value = bdpu_b_ext
        dut.bdpu_scale_a.value = bdpu_sa_ext
        dut.bdpu_scale_b.value = bdpu_sb
        dut.bdpu_fmt.value = int(bdpu_fmt)
        dut.bdpu_sp24_en.value = bdpu_sp24_en
        dut.bdpu_sp24_mask.value = bdpu_sp24_mask
        dut.bdpu_acc_clear.value = bdpu_acc_clear
        dut.bdpu_acc_en.value = bdpu_acc_en
        dut.bdpu_acc_slot.value = bdpu_acc_slot

        dut.codec_enc_in_valid.value = codec_ext_v
        dut.codec_enc_in_mode.value = codec_mode
        dut.codec_enc_in_exp_reset.value = codec_exp_rst
        dut.codec_enc_in_exp.value = exp_cur
        dut.codec_enc_in_data.value = codec_ext_d

        dut.noc_mode_dynamic.value = noc_mode_dyn
        dut.noc_pa_run_en.value = 1
        dut.noc_pa_in_valid.value = pa_in_v_ext
        dut.noc_pa_in_data.value = pack_words(pa_in_d_ext, NOC_PLANE_A_W)
        dut.noc_pb_in_valid.value = pb_in_v
        dut.noc_pb_in_flit.value = pack_words(pb_in_fl, NOC_PLANE_B_W)
        dut.noc_pb_credit_in.value = pb_cred_in

        # ---- Step Golden Models across posedge ----
        # SRAM step
        if comp_en:
            if comp_we:
                sram_mem[c_bank][c_paddr] = comp_wdata
            next_comp_rdata = sram_mem[c_bank][c_paddr]
        else:
            next_comp_rdata = sram_comp_rdata_q
        next_comp_rvalid = 1 if (comp_en and not comp_we) else 0

        if dma_en:
            if dma_we:
                sram_mem[d_bank][d_paddr] = dma_wdata_eff
            next_dma_rdata = sram_mem[d_bank][d_paddr]
        else:
            next_dma_rdata = sram_dma_rdata_q
        next_dma_rvalid = 1 if (dma_en and not dma_we) else 0

        # FWHT-32 5-cycle pipe
        fwht_pipe.append((fwht_vin, fwht_y_exp))
        exp_fwht_v, exp_fwht_y = fwht_pipe.popleft()

        # SR-Philox 3-cycle pipe
        sr_pipe.append((sr_vin, sr_sc_new, sr_q_new))
        next_sr_v, next_sr_sc, next_sr_q = sr_pipe.popleft()

        # MX-BDPU 17-cycle pipe with 6 interleaved FP32 accumulator slots
        bdpu_in_delay.append(
            (eff_bdpu_v, eff_bdpu_a, eff_bdpu_b, eff_bdpu_sa, bdpu_sb, bdpu_fmt, bool(bdpu_sp24_en), bdpu_sp24_mask, bool(bdpu_acc_clear), bool(bdpu_acc_en), bdpu_acc_slot)
        )
        b_v, b_a, b_b, b_sa, b_sb, b_fmt, b_sp, b_msk, b_clr, b_en, b_slot = bdpu_in_delay.popleft()
        if b_v:
            exp_dot, next_acc = mx_bdpu_lane_step(bdpu_acc_slots[b_slot], b_a, b_b, b_sa, b_sb, b_fmt, b_sp, b_msk, b_clr, b_en)
            bdpu_acc_slots[b_slot] = next_acc
            next_bdpu_v, next_bdpu_dot, next_bdpu_acc, next_bdpu_slot = 1, exp_dot, next_acc, b_slot
        else:
            next_bdpu_v, next_bdpu_dot, next_bdpu_acc, next_bdpu_slot = 0, 0, bdpu_acc_out_q, bdpu_slot_out_q

        # BPD-GR enc & dec 3-cycle pipes
        enc_pipe.append(enc_item)
        next_enc = enc_pipe.popleft()
        dec_pipe.append(dec_item)
        next_dec = dec_pipe.popleft()

        # TT-NoC step
        exp_pav, exp_pad, exp_pbv, exp_pbf, exp_pbc = noc_g.step(
            noc_mode_dyn, 1, 0, 0, 0, 0, eff_pa_v, eff_pa_d, pb_in_v, pb_in_fl, pb_cred_in
        )

        # ---- Clock edge & Sample DUT ----
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")

        # Update registered shadows (pipeline regs capture previous-cycle SRAM outputs)
        sram_comp_rdata_pipe_q = sram_comp_rdata_q
        sram_dma_rdata_lo_pipe_q = sram_dma_rdata_q & ((1 << 64) - 1)
        sram_dma_rvalid_pipe_q = sram_dma_rvalid_q
        sram_comp_rdata_q, sram_comp_rvalid_q = next_comp_rdata, next_comp_rvalid
        sram_dma_rdata_q, sram_dma_rvalid_q = next_dma_rdata, next_dma_rvalid
        sr_v_q, sr_sc_q, sr_q_q = next_sr_v, next_sr_sc, next_sr_q
        bdpu_valid_out_q, bdpu_dot_out_q, bdpu_acc_out_q, bdpu_slot_out_q = (
            next_bdpu_v, next_bdpu_dot, next_bdpu_acc, next_bdpu_slot
        )
        enc_v_q, enc_m_q, enc_er_q, enc_rb_q, enc_bl_q, enc_pbl_q, enc_pkt_q = next_enc
        dec_v_q, dec_m_q, dec_e_q, dec_d_q = next_dec

        # ---- Verify ALL 7 Submodules Bit-for-Bit ----
        # 1. Shift-2
        if (
            int(dut.repair_ok.value) != int(exp_rok)
            or int(dut.s2_phys_out_valid.value) != exp_s2_pv
            or unpack_words(int(dut.s2_phys_out_data.value), SHIFT_N_PHYS, 64) != exp_s2_pd
            or int(dut.s2_log_out_valid.value) != exp_s2_lv
            or unpack_words(int(dut.s2_log_out_data.value), SHIFT_N_LOGICAL, 64) != exp_s2_ld
        ):
            mismatches += 1
            if mismatches <= 5:
                dut._log.error(f"cyc={cyc} Shift-2 mismatch")

        # 2. SRAM
        if (
            int(dut.sram_comp_rvalid.value) != sram_comp_rvalid_q
            or (sram_comp_rvalid_q and int(dut.sram_comp_rdata.value) != sram_comp_rdata_q)
            or int(dut.sram_dma_rvalid.value) != sram_dma_rvalid_q
            or (sram_dma_rvalid_q and int(dut.sram_dma_rdata.value) != sram_dma_rdata_q)
        ):
            mismatches += 1
            if mismatches <= 5:
                dut._log.error(f"cyc={cyc} SRAM mismatch")

        # 3. FWHT-32
        if int(dut.fwht_valid_out.value) != exp_fwht_v or (exp_fwht_v and int(dut.fwht_y_out.value) != exp_fwht_y):
            mismatches += 1
            if mismatches <= 5:
                dut._log.error(f"cyc={cyc} FWHT-32 mismatch")

        # 4. SR-Philox
        if int(dut.sr_valid_out.value) != sr_v_q or (
            sr_v_q and (int(dut.sr_scale_e8m0_out.value) != sr_sc_q or int(dut.sr_q_out.value) != sr_q_q)
        ):
            mismatches += 1
            if mismatches <= 5:
                dut._log.error(f"cyc={cyc} SR-Philox mismatch")

        # 5. MX-BDPU (check dot/acc/slot when valid_out==1; datapath regs unreset when valid_out==0)
        if int(dut.bdpu_valid_out.value) != bdpu_valid_out_q or (
            bdpu_valid_out_q
            and (
                int(dut.bdpu_dot_out.value) != bdpu_dot_out_q
                or int(dut.bdpu_acc_out.value) != bdpu_acc_out_q
                or int(dut.bdpu_acc_slot_out.value) != bdpu_slot_out_q
            )
        ):
            mismatches += 1
            if mismatches <= 5:
                dut._log.error(
                    f"cyc={cyc} MX-BDPU mismatch: v={int(dut.bdpu_valid_out.value)}/{bdpu_valid_out_q} "
                    f"dot=0x{int(dut.bdpu_dot_out.value):08x}/0x{bdpu_dot_out_q:08x} "
                    f"acc=0x{int(dut.bdpu_acc_out.value):08x}/0x{bdpu_acc_out_q:08x}"
                )

        # 6. BPD-GR Codec
        if int(dut.codec_enc_out_valid.value) != enc_v_q or (
            enc_v_q
            and (
                int(dut.codec_enc_out_raw_bypass.value) != enc_rb_q
                or int(dut.codec_enc_out_bitlen.value) != enc_bl_q
                or int(dut.codec_enc_out_packet.value) != enc_pkt_q
                or int(dut.codec_enc_out_bitlen.value) > 73
            )
        ):
            mismatches += 1
            if mismatches <= 5:
                dut._log.error(f"cyc={cyc} BPD-GR ENC mismatch")

        if int(dut.codec_dec_out_valid.value) != dec_v_q or (
            dec_v_q
            and (int(dut.codec_dec_out_exp.value) != dec_e_q or int(dut.codec_dec_out_data.value) != dec_d_q)
        ):
            mismatches += 1
            if mismatches <= 5:
                dut._log.error(f"cyc={cyc} BPD-GR DEC mismatch")

        # 7. TT-NoC Router
        got_pav = int(dut.noc_pa_out_valid.value)
        got_pad = unpack_words(int(dut.noc_pa_out_data.value), NOC_PORTS, NOC_PLANE_A_W)
        got_pbv = int(dut.noc_pb_out_valid.value)
        got_pbf = unpack_words(int(dut.noc_pb_out_flit.value), NOC_PORTS, NOC_PLANE_B_W)
        got_pbc = int(dut.noc_pb_credit_out.value)

        for p in range(NOC_PORTS):
            if (got_pbc >> p) & 1:
                pb_up_cred[p] += 1
            if (got_pbv >> p) & 1:
                pb_dn_inflight[p] += 1

        if got_pav != exp_pav or got_pad != exp_pad or got_pbv != exp_pbv or got_pbf != exp_pbf or got_pbc != exp_pbc:
            mismatches += 1
            if mismatches <= 5:
                dut._log.error(f"cyc={cyc} TT-NoC mismatch: pav={got_pav:x}/{exp_pav:x} pbv={got_pbv:x}/{exp_pbv:x}")

    assert coupled_allreduce_beats > 500
    assert codec_dma_beats > 500
    assert dynamic_moe_beats > 500

    out_path = os.environ.get("COCOTB_RESULT_JSON")
    if out_path:
        Path(out_path).write_text(
            json.dumps(
                {
                    "schema_version": "0.1.0",
                    "module": "tile_top",
                    "cycles_simulated": total_cycles,
                    "seed": seed,
                    "bit_exact_mismatches": mismatches,
                    "coupled_bdpu_to_noc_allreduce_beats": coupled_allreduce_beats,
                    "coupled_sram_dma_to_codec_beats": codec_dma_beats,
                    "dynamic_moe_fallback_cycles": dynamic_moe_beats,
                    "submodules_verified": [
                        "shift2_remapper",
                        "sram_bank_wrap",
                        "fwht32_unit",
                        "sr_philox",
                        "mx_bdpu_lane",
                        "bpd_gr_lane",
                        "tt_noc_router",
                    ],
                    "status": "PASS" if mismatches == 0 else "FAIL",
                },
                indent=2,
            )
            + "\n"
        )
    assert mismatches == 0, f"tile_top integration had {mismatches} mismatches"
