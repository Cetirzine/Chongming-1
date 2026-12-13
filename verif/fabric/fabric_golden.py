"""
Chongming-1 (CM1-DUV) — Bit-Exact Python Golden Reference Models for Fabric RTL.
Matches rtl/fabric/{shift2_remapper,bpd_gr_lane,tt_noc_router,noc_baseline_vc_router}.sv
Charter v0.1.0 | Zero approximations, 100% bit-exact parity.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple

# Locked constants matching rtl/common/pkg_cm1_types.sv
CODEC_MODE_LOSSLESS  = 0
CODEC_MODE_PROG_Q1   = 1
CODEC_MODE_PROG_Q2   = 2
CODEC_MODE_SPARSE_24 = 3

NOC_PORTS     = 5
NOC_PLANE_A_W = 48
NOC_PLANE_B_W = 16
NOC_FLIT_W    = 64
NOC_GCL_DEPTH = 64
NOC_PB_FIFO_D = 4
ICE_LAT       = 6   # cycles from GCL slot to ICE result on the destination port (Wave 2C)

ICE_OP_PASS      = 0
ICE_OP_ADD_BF16  = 1
ICE_OP_ADD_FP32  = 2
ICE_OP_ADD_INT32 = 3

SHIFT_N_LOGICAL = 16
SHIFT_S_SPARE   = 2
SHIFT_N_PHYS    = 18

P_LOCAL = 0
P_NORTH = 1
P_EAST  = 2
P_SOUTH = 3
P_WEST  = 4


# ============================================================================
# 1. Shift-2 Monotonic Spare-Plane Remapper Golden Model
# ============================================================================
def shift2_compute_map(defect_mask: int) -> Tuple[bool, List[int], List[int], List[int]]:
    """Return (repair_ok, shift_sel[16], map_phys_idx[16], pref_def_sat[18])."""
    acc = 0
    pref_def_sat: List[int] = []
    for j in range(SHIFT_N_PHYS):
        acc += (defect_mask >> j) & 1
        pref_def_sat.append(2 if acc >= 2 else acc)
    repair_ok = acc <= SHIFT_S_SPARE

    shift_sel: List[int] = []
    map_phys_idx: List[int] = []
    for i in range(SHIFT_N_LOGICAL):
        if pref_def_sat[i] == 0:
            s = 0
        elif pref_def_sat[i + 1] == 1:
            s = 1
        else:
            s = 2
        shift_sel.append(s)
        map_phys_idx.append(i + s)
    return repair_ok, shift_sel, map_phys_idx, pref_def_sat


def shift2_remapper_step(
    defect_mask: int,
    log_in_valid: int,
    log_in_data: List[int],
    phys_in_valid: int,
    phys_in_data: List[int],
    w: int = 64,
) -> Tuple[bool, List[int], List[int], int, List[int], int, List[int]]:
    mask_w = (1 << w) - 1
    repair_ok, shift_sel, map_phys_idx, pref_def_sat = shift2_compute_map(defect_mask)

    phys_out_valid = 0
    phys_out_data = [0] * SHIFT_N_PHYS
    for j in range(SHIFT_N_PHYS):
        if repair_ok and (((defect_mask >> j) & 1) == 0):
            s = pref_def_sat[j]
            src_i = j - s
            if 0 <= src_i < SHIFT_N_LOGICAL:
                if (log_in_valid >> src_i) & 1:
                    phys_out_valid |= (1 << j)
                phys_out_data[j] = log_in_data[src_i] & mask_w

    log_out_valid = 0
    log_out_data = [0] * SHIFT_N_LOGICAL
    for i in range(SHIFT_N_LOGICAL):
        if repair_ok:
            src_j = i + shift_sel[i]
            if (phys_in_valid >> src_j) & 1:
                log_out_valid |= (1 << i)
            log_out_data[i] = phys_in_data[src_j] & mask_w

    return (
        repair_ok,
        shift_sel,
        map_phys_idx,
        phys_out_valid,
        phys_out_data,
        log_out_valid,
        log_out_data,
    )


# ============================================================================
# 2. BPD-GR Streaming Codec Golden Model
# ============================================================================
class BpdGrCodecGolden:
    """Bit-exact encoder & decoder model matching rtl/fabric/bpd_gr_lane.sv."""

    def __init__(self) -> None:
        self.enc_prev_exp: int = 127
        self.dec_prev_exp: int = 127

    def reset(self) -> None:
        self.enc_prev_exp = 127
        self.dec_prev_exp = 127

    def encode(
        self, mode: int, exp_reset: int, exp: int, data: int
    ) -> Tuple[int, int, int, int]:
        """Return (raw_bypass, bitlen, payload_bitlen, packet_73b)."""
        exp &= 0xFF
        data &= (1 << 64) - 1

        # 1. Differential E8M0 ZigZag + Golomb-Rice k=1 (4b cap + 4'b1111 escape)
        ref_exp = 127 if exp_reset else self.enc_prev_exp
        self.enc_prev_exp = exp
        delta = (exp - ref_exp) & 0xFF
        sign_ext = 0xFF if (delta & 0x80) else 0x00
        zz = ((delta << 1) & 0xFF) ^ sign_ext
        q = zz >> 1
        r = zz & 1

        if q == 0:
            gr_code_msb = (0 << 11) | (r << 10)
            gr_len = 2
        elif q == 1:
            gr_code_msb = (0b10 << 10) | (r << 9)
            gr_len = 3
        elif q == 2:
            gr_code_msb = (0b110 << 9) | (r << 8)
            gr_len = 4
        else:
            gr_code_msb = (0b1111 << 8) | exp
            gr_len = 12

        # 2. XOR-with-sign bit-plane transposition + Q1/Q2 dropping
        planes = [0] * 8
        for e in range(8):
            elem = (data >> (e * 8)) & 0xFF
            sgn = (elem >> 7) & 1
            planes[7] |= (sgn << e)
            for b in range(7):
                bit = ((elem >> b) & 1) ^ sgn
                planes[b] |= (bit << e)

        if mode == CODEC_MODE_PROG_Q1:
            planes[0] = 0
        elif mode == CODEC_MODE_PROG_Q2:
            planes[0] = 0
            planes[1] = 0

        nz_mask = 0
        for b in range(8):
            if planes[b] != 0:
                nz_mask |= (1 << b)

        # Prefix-sum pack active planes
        active_planes = [planes[b] for b in range(8) if (nz_mask >> b) & 1]
        plane_cnt = len(active_planes)

        packed_bp = nz_mask
        for slot in range(min(7, plane_cnt)):
            packed_bp |= (active_planes[slot] << (8 + slot * 8))

        # 3. 2:4 Sparse nibble compaction
        sp24_ok = True
        sp24_payload = 0
        for g in range(4):
            nibbles = [(data >> (g * 16 + k * 4)) & 0xF for k in range(4)]
            g_nz = 0
            nz_vals = []
            for k, nv in enumerate(nibbles):
                if nv != 0:
                    g_nz |= (1 << k)
                    nz_vals.append(nv)
            if len(nz_vals) > 2:
                sp24_ok = False
            v0 = nz_vals[0] if len(nz_vals) >= 1 else 0
            v1 = nz_vals[1] if len(nz_vals) == 2 else 0
            grp12 = (v1 << 8) | (v0 << 4) | g_nz
            sp24_payload |= (grp12 << (g * 12))

        if mode == CODEC_MODE_SPARSE_24:
            payload_comp = sp24_payload
            payload_bits = 48
            total_bits = 1 + gr_len + 48
            raw_bypass = 1 if (not sp24_ok or total_bits > 73) else 0
        else:
            payload_comp = packed_bp
            payload_bits = 8 + plane_cnt * 8
            total_bits = 1 + gr_len + payload_bits
            raw_bypass = 1 if (plane_cnt > 7 or total_bits > 73) else 0

        if raw_bypass:
            packet = (1 << 72) | (exp << 64) | data
            bitlen = 73
            payload_bitlen = 65
        else:
            if gr_len == 2:
                exp_shifted = ((gr_code_msb >> 10) & 0x3) << 70
            elif gr_len == 3:
                exp_shifted = ((gr_code_msb >> 9) & 0x7) << 69
            elif gr_len == 4:
                exp_shifted = ((gr_code_msb >> 8) & 0xF) << 68
            else:
                exp_shifted = (gr_code_msb & 0xFFF) << 60
            packet = exp_shifted | payload_comp
            bitlen = total_bits
            payload_bitlen = 1 + payload_bits

        return raw_bypass, bitlen, payload_bitlen, packet

    def decode(self, mode: int, exp_reset: int, packet: int) -> Tuple[int, int]:
        """Return (exp_8b, data_64b)."""
        raw_bypass = (packet >> 72) & 1
        body = packet & ((1 << 72) - 1)

        # Decode exponent
        gr_is_esc = False
        gr_raw_exp = (packet >> 60) & 0xFF
        zz = 0
        if ((packet >> 71) & 1) == 0:
            zz = (packet >> 70) & 1
        elif ((packet >> 70) & 1) == 0:
            zz = (1 << 1) | ((packet >> 69) & 1)
        elif ((packet >> 69) & 1) == 0:
            zz = (2 << 1) | ((packet >> 68) & 1)
        else:
            gr_is_esc = True

        inv_zz = (zz >> 1) ^ (0xFF if (zz & 1) else 0x00)
        ref_exp = 127 if exp_reset else self.dec_prev_exp
        if raw_bypass:
            out_exp = (body >> 64) & 0xFF
        elif gr_is_esc:
            out_exp = gr_raw_exp
        else:
            out_exp = (ref_exp + inv_zz) & 0xFF
        self.dec_prev_exp = out_exp

        # Decode data
        if raw_bypass:
            out_data = body & ((1 << 64) - 1)
        elif mode == CODEC_MODE_SPARSE_24:
            out_data = 0
            for g in range(4):
                g_nz = (packet >> (g * 12)) & 0xF
                v0   = (packet >> (g * 12 + 4)) & 0xF
                v1   = (packet >> (g * 12 + 8)) & 0xF
                n0 = v0 if (g_nz & 1) else 0
                n1 = (v1 if (g_nz & 1) else v0) if (g_nz & 2) else 0
                n2 = (v1 if (g_nz & 3) else v0) if (g_nz & 4) else 0
                n3 = (v1 if (g_nz & 7) else v0) if (g_nz & 8) else 0
                out_data |= ((n3 << 12) | (n2 << 8) | (n1 << 4) | n0) << (g * 16)
        else:
            nz_mask = packet & 0xFF
            planes = [0] * 8
            slot = 0
            for b in range(8):
                if (nz_mask >> b) & 1:
                    if slot < 7:
                        planes[b] = (body >> (8 + slot * 8)) & 0xFF
                    slot += 1
            out_data = 0
            for e in range(8):
                sgn = (planes[7] >> e) & 1
                elem = sgn << 7
                for b in range(7):
                    bit = ((planes[b] >> e) & 1) ^ sgn
                    elem |= (bit << b)
                out_data |= (elem << (e * 8))

        return out_exp, out_data


# ============================================================================
# 3. IEEE-754 FTZ + RTNE BF16 & FP32 Adders (Exact Match to cm1_{bf16,fp32}_add)
# ============================================================================
def _fp_add_ftz_rtne(a: int, b: int, frac_bits: int) -> int:
    total_bits = 1 + 8 + frac_bits
    exp_shift = frac_bits
    frac_mask = (1 << frac_bits) - 1
    qnan = (0xFF << frac_bits) | (1 << (frac_bits - 1))

    sa = (a >> (total_bits - 1)) & 1
    ea = (a >> exp_shift) & 0xFF
    fa = a & frac_mask
    sb = (b >> (total_bits - 1)) & 1
    eb = (b >> exp_shift) & 0xFF
    fb = b & frac_mask

    a_zero = (ea == 0)
    b_zero = (eb == 0)
    a_inf  = (ea == 0xFF) and (fa == 0)
    b_inf  = (eb == 0xFF) and (fb == 0)
    a_nan  = (ea == 0xFF) and (fa != 0)
    b_nan  = (eb == 0xFF) and (fb != 0)

    if a_nan or b_nan or (a_inf and b_inf and (sa != sb)):
        return qnan
    if a_inf:
        return (sa << (total_bits - 1)) | (0xFF << exp_shift)
    if b_inf:
        return (sb << (total_bits - 1)) | (0xFF << exp_shift)
    if a_zero and b_zero:
        return (sa & sb) << (total_bits - 1)
    if a_zero:
        return b
    if b_zero:
        return a

    a_ge_b = (ea > eb) or ((ea == eb) and (fa >= fb))
    if a_ge_b:
        s_big, e_big, m_big = sa, ea, (1 << frac_bits) | fa
        s_sml, e_sml, m_sml = sb, eb, (1 << frac_bits) | fb
    else:
        s_big, e_big, m_big = sb, eb, (1 << frac_bits) | fb
        s_sml, e_sml, m_sml = sa, ea, (1 << frac_bits) | fa

    ediff = e_big - e_sml
    ext_w = frac_bits + 4  # 1 implicit + frac_bits + 3 GRS
    big_ext = m_big << 3
    if ediff >= ext_w:
        sml_ext = 0
        sticky = 1
    else:
        pair_shift = ext_w + 3
        shifted = (m_sml << pair_shift) >> ediff
        sml_ext = shifted >> ext_w
        sticky = 1 if (shifted & ((1 << ext_w) - 1)) != 0 else 0

    eff_sub = s_big ^ s_sml
    if eff_sub:
        mag_res = big_ext - sml_ext - sticky
    else:
        mag_res = big_ext + sml_ext

    if mag_res == 0 and not sticky:
        return 0

    top_bit = frac_bits + 4
    if (mag_res >> top_bit) & 1:
        exp_adj = e_big + 1
        mant_pre = (mag_res >> 4) & ((1 << (frac_bits + 1)) - 1)
        g_bit = (mag_res >> 3) & 1
        r_bit = (mag_res >> 2) & 1
        s_bit = (1 if (mag_res & 0x3) else 0) | sticky
    else:
        lzc = top_bit
        for k in range(top_bit):
            if (mag_res >> k) & 1:
                lzc = (top_bit - 1) - k
        norm_sig = (mag_res << lzc) & ((1 << top_bit) - 1)
        exp_adj = e_big - lzc
        mant_pre = (norm_sig >> 3) & ((1 << (frac_bits + 1)) - 1)
        g_bit = (norm_sig >> 2) & 1
        r_bit = (norm_sig >> 1) & 1
        s_bit = (norm_sig & 1) | (0 if eff_sub else sticky)

    round_up = 1 if (g_bit and (r_bit or s_bit or (mant_pre & 1))) else 0
    mant_rnd = mant_pre + round_up
    if (mant_rnd >> (frac_bits + 1)) & 1:
        exp_fin = exp_adj + 1
        frac_out = (mant_rnd >> 1) & frac_mask
    else:
        exp_fin = exp_adj
        frac_out = mant_rnd & frac_mask

    if exp_fin <= 0:
        return s_big << (total_bits - 1)
    if exp_fin >= 255:
        return (s_big << (total_bits - 1)) | (0xFF << exp_shift)
    return (s_big << (total_bits - 1)) | (exp_fin << exp_shift) | frac_out


def bf16_add_golden(a: int, b: int) -> int:
    return _fp_add_ftz_rtne(a & 0xFFFF, b & 0xFFFF, 7)


def fp32_add_golden(a: int, b: int) -> int:
    return _fp_add_ftz_rtne(a & 0xFFFFFFFF, b & 0xFFFFFFFF, 23)


# ============================================================================
# 4. TT-NoC / WaveColl Dual-Plane Router Golden Model
# ============================================================================
def xy_dor_route(in_p: int, dx: int, dy: int, mx: int, my: int) -> int:
    if in_p in (P_NORTH, P_SOUTH):
        if dy > my:
            return P_NORTH
        if dy < my:
            return P_SOUTH
        return P_LOCAL
    if dx > mx:
        return P_EAST
    if dx < mx:
        return P_WEST
    if dy > my:
        return P_NORTH
    if dy < my:
        return P_SOUTH
    return P_LOCAL


def decode_non_self(out_p: int, code: int) -> int:
    return code if code < out_p else (code + 1)


def encode_gcl_entry(
    port_src_codes: List[int],
    ice_op: int = ICE_OP_PASS,
    ice_remote_port: int = P_WEST,
    ice_dst_port: int = P_EAST,
) -> int:
    """Helper to pack a 16-bit GCL entry."""
    val = 0
    for o in range(5):
        val |= (port_src_codes[o] & 0x3) << (o * 2)
    val |= (ice_op & 0x3) << 10
    rem_code = (ice_remote_port - 1) & 0x3
    val |= rem_code << 12
    dst_code = ice_dst_port if ice_dst_port < ice_remote_port else (ice_dst_port - 1)
    val |= (dst_code & 0x3) << 14
    return val


@dataclass
class TtNocRouterGolden:
    my_x: int = 1
    my_y: int = 1
    gcl_mem: List[int] = field(default_factory=lambda: [0] * NOC_GCL_DEPTH)
    slot_cnt: int = 0
    pb_fifo: List[List[int]] = field(default_factory=lambda: [[] for _ in range(NOC_PORTS)])
    pb_cred: List[int] = field(default_factory=lambda: [NOC_PB_FIFO_D] * NOC_PORTS)
    pb_out_locked: List[bool] = field(default_factory=lambda: [False] * NOC_PORTS)
    pb_out_owner: List[int] = field(default_factory=lambda: [0] * NOC_PORTS)
    pb_in_route: List[int] = field(default_factory=lambda: [0] * NOC_PORTS)
    pb_in_active: List[bool] = field(default_factory=lambda: [False] * NOC_PORTS)
    pb_rr_ptr: List[int] = field(default_factory=lambda: [0] * NOC_PORTS)

    # Registered outputs
    pa_out_valid: int = 0
    pa_out_data: List[int] = field(default_factory=lambda: [0] * NOC_PORTS)
    pb_out_valid: int = 0
    pb_out_flit: List[int] = field(default_factory=lambda: [0] * NOC_PORTS)
    pb_credit_out: int = 0

    # Wave 2C: fixed-latency inline-ICE pipeline S0..S4 = (launch, valid, result48, dst_port)
    ice_pipe: List[Tuple[bool, bool, int, int]] = field(
        default_factory=lambda: [(False, False, 0, 0)] * ICE_LAT
    )
    # Wave 2C: registered Plane-B grants (any, src) of the previous cycle -> dynamic Plane A mirror
    gnt_q: List[Tuple[bool, int]] = field(default_factory=lambda: [(False, 0)] * NOC_PORTS)

    def reset(self) -> None:
        self.ice_pipe = [(False, False, 0, 0)] * ICE_LAT
        self.gnt_q = [(False, 0)] * NOC_PORTS
        self.gcl_mem = [0] * NOC_GCL_DEPTH
        self.slot_cnt = 0
        self.pb_fifo = [[] for _ in range(NOC_PORTS)]
        self.pb_cred = [NOC_PB_FIFO_D] * NOC_PORTS
        self.pb_out_locked = [False] * NOC_PORTS
        self.pb_out_owner = [0] * NOC_PORTS
        self.pb_in_route = [0] * NOC_PORTS
        self.pb_in_active = [False] * NOC_PORTS
        self.pb_rr_ptr = [0] * NOC_PORTS
        self.pa_out_valid = 0
        self.pa_out_data = [0] * NOC_PORTS
        self.pb_out_valid = 0
        self.pb_out_flit = [0] * NOC_PORTS
        self.pb_credit_out = 0

    def step(
        self,
        mode_dynamic: int,
        pa_run_en: int,
        slot_sync_rst: int,
        gcl_wr_en: int,
        gcl_wr_addr: int,
        gcl_wr_data: int,
        pa_in_valid: int,
        pa_in_data: List[int],
        pb_in_valid: int,
        pb_in_flit: List[int],
        pb_credit_in: int,
    ) -> Tuple[int, List[int], int, List[int], int]:
        # --- Combinational Plane B arbitration ---
        pb_req_port = [0] * NOC_PORTS
        pb_req_mat = [[False] * NOC_PORTS for _ in range(NOC_PORTS)]
        for i in range(NOC_PORTS):
            if self.pb_fifo[i]:
                fl = self.pb_fifo[i][0]
                dx = (fl >> 10) & 0xF
                dy = (fl >> 6) & 0xF
                tgt = self.pb_in_route[i] if self.pb_in_active[i] else xy_dor_route(i, dx, dy, self.my_x, self.my_y)
                pb_req_port[i] = tgt
                if self.pb_cred[tgt] > 0 and ((not self.pb_out_locked[tgt]) or self.pb_out_owner[tgt] == i):
                    pb_req_mat[tgt][i] = True

        pb_out_gnt_any = [False] * NOC_PORTS
        pb_out_gnt_src = [0] * NOC_PORTS
        pb_in_pop = [False] * NOC_PORTS
        for o in range(NOC_PORTS):
            for step_i in range(NOC_PORTS):
                cand = (self.pb_rr_ptr[o] + step_i) % NOC_PORTS
                if pb_req_mat[o][cand]:
                    pb_out_gnt_any[o] = True
                    pb_out_gnt_src[o] = cand
                    pb_in_pop[cand] = True
                    break

        # --- Combinational Plane A GCL + ICE ---
        gcl_cur = self.gcl_mem[self.slot_cnt]
        ice_op = (gcl_cur >> 10) & 0x3
        ice_remote_port = 1 + ((gcl_cur >> 12) & 0x3)
        ice_dst_port = decode_non_self(ice_remote_port, (gcl_cur >> 14) & 0x3)

        op_a = pa_in_data[0] & ((1 << 48) - 1)
        op_b = pa_in_data[ice_remote_port] & 0xFFFFFFFF
        meta_a = (op_a >> 32) & 0xFFFF
        if ice_op == ICE_OP_ADD_BF16:
            lo = bf16_add_golden(op_a & 0xFFFF, op_b & 0xFFFF)
            hi = bf16_add_golden((op_a >> 16) & 0xFFFF, (op_b >> 16) & 0xFFFF)
            ice_res = (meta_a << 32) | (hi << 16) | lo
        elif ice_op == ICE_OP_ADD_FP32:
            ice_res = (meta_a << 32) | fp32_add_golden(op_a & 0xFFFFFFFF, op_b)
        elif ice_op == ICE_OP_ADD_INT32:
            ice_res = (meta_a << 32) | (((op_a & 0xFFFFFFFF) + op_b) & 0xFFFFFFFF)
        else:
            ice_res = op_a
        ice_val = bool(((pa_in_valid >> 0) & 1) and ((pa_in_valid >> ice_remote_port) & 1))
        ice_launch = (ice_op != ICE_OP_PASS) and (not mode_dynamic)
        ice_out = self.ice_pipe[ICE_LAT - 1]  # entry launched ICE_LAT cycles ago (S5 regs)

        pa_next_valid = 0
        pa_next_data = [0] * NOC_PORTS
        for o in range(NOC_PORTS):
            if mode_dynamic:
                # payload word follows the Plane-B grant by one cycle (registered grant)
                if self.gnt_q[o][0]:
                    pa_next_valid |= (1 << o)
                    pa_next_data[o] = pa_in_data[self.gnt_q[o][1]] & ((1 << 48) - 1)
            elif ice_out[0] and ice_out[3] == o:
                if ice_out[1]:
                    pa_next_valid |= (1 << o)
                    pa_next_data[o] = ice_out[2]
            else:
                gcl_src = decode_non_self(o, (gcl_cur >> (o * 2)) & 0x3)
                if (pa_in_valid >> gcl_src) & 1:
                    pa_next_valid |= (1 << o)
                    pa_next_data[o] = pa_in_data[gcl_src] & ((1 << 48) - 1)

        self.ice_pipe = [(ice_launch, ice_val, ice_res, ice_dst_port)] + self.ice_pipe[:-1]
        self.gnt_q = [(pb_out_gnt_any[o], pb_out_gnt_src[o]) for o in range(NOC_PORTS)]

        # --- Sequential updates ---
        # Snapshot FIFO heads before mutating
        pb_heads = [self.pb_fifo[i][0] if self.pb_fifo[i] else 0 for i in range(NOC_PORTS)]

        next_pb_credit_out = 0
        for i in range(NOC_PORTS):
            do_push = bool((pb_in_valid >> i) & 1) and (len(self.pb_fifo[i]) < NOC_PB_FIFO_D)
            do_pop = pb_in_pop[i]
            if do_pop:
                fl = self.pb_fifo[i].pop(0)
                if (fl >> 14) & 1:
                    self.pb_in_active[i] = False
                elif (fl >> 15) & 1:
                    self.pb_in_active[i] = True
                    self.pb_in_route[i] = pb_req_port[i]
                next_pb_credit_out |= (1 << i)
            if do_push:
                self.pb_fifo[i].append(pb_in_flit[i] & 0xFFFF)

        next_pb_out_valid = 0
        next_pb_out_flit = [0] * NOC_PORTS
        for o in range(NOC_PORTS):
            do_send = pb_out_gnt_any[o]
            if do_send:
                src = pb_out_gnt_src[o]
                fl = pb_heads[src]
                next_pb_out_valid |= (1 << o)
                next_pb_out_flit[o] = fl
                self.pb_rr_ptr[o] = (src + 1) % NOC_PORTS
                if (fl >> 14) & 1:
                    self.pb_out_locked[o] = False
                elif (fl >> 15) & 1:
                    self.pb_out_locked[o] = True
                    self.pb_out_owner[o] = src
            cin = bool((pb_credit_in >> o) & 1)
            if cin and not do_send:
                if self.pb_cred[o] < NOC_PB_FIFO_D:
                    self.pb_cred[o] += 1
            elif do_send and not cin:
                self.pb_cred[o] -= 1

        if gcl_wr_en:
            self.gcl_mem[gcl_wr_addr & 0x3F] = gcl_wr_data & 0xFFFF
        if slot_sync_rst:
            self.slot_cnt = 0
        elif pa_run_en:
            self.slot_cnt = (self.slot_cnt + 1) & 0x3F

        self.pa_out_valid = pa_next_valid
        self.pa_out_data = pa_next_data
        self.pb_out_valid = next_pb_out_valid
        self.pb_out_flit = next_pb_out_flit
        self.pb_credit_out = next_pb_credit_out

        return (
            self.pa_out_valid,
            list(self.pa_out_data),
            self.pb_out_valid,
            list(self.pb_out_flit),
            self.pb_credit_out,
        )


# ============================================================================
# 5. Baseline 4-VC Credit Wormhole Router Golden Model
# ============================================================================
@dataclass
class NocBaselineVcRouterGolden:
    my_x: int = 1
    my_y: int = 1
    num_vcs: int = 4
    fifo_depth: int = 4

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.fifo = [[[] for _ in range(self.num_vcs)] for _ in range(NOC_PORTS)]
        self.vc_active = [[False] * self.num_vcs for _ in range(NOC_PORTS)]
        self.vc_out_port = [[0] * self.num_vcs for _ in range(NOC_PORTS)]
        self.vc_out_vc = [[0] * self.num_vcs for _ in range(NOC_PORTS)]
        self.ov_free = [[True] * self.num_vcs for _ in range(NOC_PORTS)]
        self.out_cred = [[self.fifo_depth] * self.num_vcs for _ in range(NOC_PORTS)]
        self.va_rr_ptr = [0] * NOC_PORTS
        self.sa1_rr_ptr = [0] * NOC_PORTS
        self.sa2_rr_ptr = [0] * NOC_PORTS
        self.out_valid = 0
        self.out_vc = [0] * NOC_PORTS
        self.out_flit = [0] * NOC_PORTS
        self.credit_out = [[0] * self.num_vcs for _ in range(NOC_PORTS)]

    def step(
        self,
        in_valid: int,
        in_vc: List[int],
        in_flit: List[int],
        credit_in: List[List[int]],
    ) -> Tuple[int, List[int], List[int], List[List[int]]]:
        # 1. VA combinational
        va_gnt_en = [False] * NOC_PORTS
        va_gnt_p = [0] * NOC_PORTS
        va_gnt_v = [0] * NOC_PORTS
        va_gnt_ov = [0] * NOC_PORTS
        for o in range(NOC_PORTS):
            free_ov = None
            for ov in range(self.num_vcs):
                if self.ov_free[o][ov]:
                    free_ov = ov
                    break
            if free_ov is not None:
                for step_i in range(NOC_PORTS * self.num_vcs):
                    flat_idx = (self.va_rr_ptr[o] + step_i) % (NOC_PORTS * self.num_vcs)
                    cp = flat_idx >> 2
                    cv = flat_idx & 0x3
                    if self.fifo[cp][cv] and (not self.vc_active[cp][cv]):
                        fl = self.fifo[cp][cv][0]
                        if (fl >> 63) & 1:
                            tgt = xy_dor_route(cp, (fl >> 56) & 0xF, (fl >> 52) & 0xF, self.my_x, self.my_y)
                            if tgt == o:
                                va_gnt_en[o] = True
                                va_gnt_p[o] = cp
                                va_gnt_v[o] = cv
                                va_gnt_ov[o] = free_ov
                                break

        # 2. SA-1 combinational
        sa1_valid = [False] * NOC_PORTS
        sa1_vc = [0] * NOC_PORTS
        sa1_out_p = [0] * NOC_PORTS
        sa1_out_vc = [0] * NOC_PORTS
        for p in range(NOC_PORTS):
            for step_i in range(self.num_vcs):
                cv = (self.sa1_rr_ptr[p] + step_i) & 0x3
                op = self.vc_out_port[p][cv]
                ov = self.vc_out_vc[p][cv]
                if self.vc_active[p][cv] and self.fifo[p][cv] and (self.out_cred[op][ov] > 0):
                    sa1_valid[p] = True
                    sa1_vc[p] = cv
                    sa1_out_p[p] = op
                    sa1_out_vc[p] = ov
                    break

        # 3. SA-2 combinational
        sa2_gnt = [False] * NOC_PORTS
        sa2_in_p = [0] * NOC_PORTS
        sa2_in_vc = [0] * NOC_PORTS
        sa2_out_vc = [0] * NOC_PORTS
        in_vc_pop = [[False] * self.num_vcs for _ in range(NOC_PORTS)]
        for o in range(NOC_PORTS):
            for step_i in range(NOC_PORTS):
                cp = (self.sa2_rr_ptr[o] + step_i) % NOC_PORTS
                if sa1_valid[cp] and sa1_out_p[cp] == o:
                    sa2_gnt[o] = True
                    sa2_in_p[o] = cp
                    sa2_in_vc[o] = sa1_vc[cp]
                    sa2_out_vc[o] = sa1_out_vc[cp]
                    in_vc_pop[cp][sa1_vc[cp]] = True
                    break

        # Snapshot heads before mutating
        heads = [[self.fifo[p][v][0] if self.fifo[p][v] else 0 for v in range(self.num_vcs)] for p in range(NOC_PORTS)]

        # 4a. Input FIFOs
        next_credit_out = [[0] * self.num_vcs for _ in range(NOC_PORTS)]
        for p in range(NOC_PORTS):
            for v in range(self.num_vcs):
                do_push = bool((in_valid >> p) & 1) and (in_vc[p] == v) and (len(self.fifo[p][v]) < self.fifo_depth)
                do_pop = in_vc_pop[p][v]
                if do_pop:
                    self.fifo[p][v].pop(0)
                    self.sa1_rr_ptr[p] = (v + 1) & 0x3
                    next_credit_out[p][v] = 1
                if do_push:
                    self.fifo[p][v].append(in_flit[p] & ((1 << 64) - 1))

        # 4b. VA grants
        for o in range(NOC_PORTS):
            if va_gnt_en[o]:
                gp, gv, gov = va_gnt_p[o], va_gnt_v[o], va_gnt_ov[o]
                self.vc_active[gp][gv] = True
                self.vc_out_port[gp][gv] = o
                self.vc_out_vc[gp][gv] = gov
                self.ov_free[o][gov] = False
                flat_g = (gp << 2) | gv
                self.va_rr_ptr[o] = (flat_g + 1) % (NOC_PORTS * self.num_vcs)

        # 4c. Crossbar & tail release & credits
        next_out_valid = 0
        next_out_vc = [0] * NOC_PORTS
        next_out_flit = [0] * NOC_PORTS
        for o in range(NOC_PORTS):
            if sa2_gnt[o]:
                sp, sv, ov = sa2_in_p[o], sa2_in_vc[o], sa2_out_vc[o]
                fl = heads[sp][sv]
                next_out_valid |= (1 << o)
                next_out_vc[o] = ov
                next_out_flit[o] = ((fl >> 62) << 62) | (ov << 60) | (fl & ((1 << 60) - 1))
                self.sa2_rr_ptr[o] = (sp + 1) % NOC_PORTS
                if (fl >> 62) & 1:
                    self.vc_active[sp][sv] = False
                    self.ov_free[o][ov] = True
            for ov in range(self.num_vcs):
                sent = sa2_gnt[o] and (sa2_out_vc[o] == ov)
                cin = bool(credit_in[o][ov])
                if cin and not sent:
                    if self.out_cred[o][ov] < self.fifo_depth:
                        self.out_cred[o][ov] += 1
                elif sent and not cin:
                    self.out_cred[o][ov] -= 1

        self.out_valid = next_out_valid
        self.out_vc = next_out_vc
        self.out_flit = next_out_flit
        self.credit_out = next_credit_out
        return self.out_valid, list(self.out_vc), list(self.out_flit), [list(r) for r in self.credit_out]
