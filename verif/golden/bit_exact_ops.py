"""
Chongming-1 (CM1-DUV) Bit-Exact Golden Arithmetic & Reference Operators.

Charter v0.1.0 shared contract between:
  - Layer 2 (eng-rtl-core): Verilator 5.055 + cocotb 2.1.0 bit-exact RTL parity
    against rtl/core/{mx_bdpu_lane,fwht32_unit,sr_philox,sram_bank_wrap,bf16_baseline_lane}.sv
  - Layer 4 (eng-ai-workload): PyTorch MPS/CPU LLM pre-training & inference
    convergence ablations (BF16 vs naive MXFP4 vs Chongming-1 FWHT-32+MXFP4/6+36b-CSA+SR
    vs Hopper-14b truncated FP8 accumulation).

All scalar/block reference functions operate on exact integer bit representations
(zero floating-point host rounding ambiguity) to guarantee 0 bit mismatches against RTL.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch  # Optional: available in conda PyTorch env (Layer 4)
except ImportError:
    torch = None


# -----------------------------------------------------------------------------
# Locked Enumerations & Constants (mirroring rtl/common/pkg_cm1_types.sv)
# -----------------------------------------------------------------------------

MX_BLOCK_K = 32
CSA_WIDTH = 36
CSA_FRAC_BITS = 29
CSA_GUARD_BITS = 6

FP32_QNAN = 0x7FC0_0000
FP32_POS_INF = 0x7F80_0000
FP32_NEG_INF = 0xFF80_0000
FP32_POS_ZERO = 0x0000_0000


class Cm1Fmt(IntEnum):
    FMT_MXFP4_E2M1 = 0
    FMT_MXFP6_E3M2 = 1
    FMT_MXFP6_E2M3 = 2
    FMT_MXFP8_E4M3 = 3
    FMT_MXFP8_E5M2 = 4
    FMT_W4A8 = 5
    FMT_BF16 = 6
    FMT_RESERVED = 7


@dataclass(frozen=True)
class MxElemSpec:
    name: str
    total_bits: int
    ebits: int
    mbits: int
    bias: int
    emax_unb: int
    emax_biased: int
    max_mag_code: int
    has_nan: bool
    has_inf: bool


MX_SPECS = {
    Cm1Fmt.FMT_MXFP4_E2M1: MxElemSpec(
        "MXFP4_E2M1", 4, 2, 1, 1, 2, 3, 0b0111, False, False
    ),
    Cm1Fmt.FMT_MXFP6_E3M2: MxElemSpec(
        "MXFP6_E3M2", 6, 3, 2, 3, 4, 7, 0b011111, False, False
    ),
    Cm1Fmt.FMT_MXFP6_E2M3: MxElemSpec(
        "MXFP6_E2M3", 6, 2, 3, 1, 2, 3, 0b011111, False, False
    ),
    Cm1Fmt.FMT_MXFP8_E4M3: MxElemSpec(
        "MXFP8_E4M3", 8, 4, 3, 7, 8, 15, 0x7E, True, False
    ),
    Cm1Fmt.FMT_MXFP8_E5M2: MxElemSpec(
        "MXFP8_E5M2", 8, 5, 2, 15, 15, 30, 0x7B, True, True
    ),
}


# -----------------------------------------------------------------------------
# Bit-Conversion Helpers
# -----------------------------------------------------------------------------

def float_to_fp32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def fp32_bits_to_float(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFF_FFFF))[0]


def float_to_bf16_bits(val: float) -> int:
    """Round float32 to BF16 using IEEE RTNE."""
    u = float_to_fp32_bits(val)
    exp = (u >> 23) & 0xFF
    mant = u & 0x7F_FFFF
    if exp == 0xFF and mant != 0:
        return ((u >> 16) & 0xFFFF) | 0x0040  # quiet NaN
    lsb = (u >> 16) & 1
    rounding_bias = 0x7FFF + lsb
    return ((u + rounding_bias) >> 16) & 0xFFFF


def bf16_bits_to_fp32_bits(b16: int) -> int:
    return (b16 & 0xFFFF) << 16


def bf16_bits_to_float(b16: int) -> float:
    return fp32_bits_to_float(bf16_bits_to_fp32_bits(b16))


def _s16(v: int) -> int:
    v &= 0xFFFF
    return v - 0x10000 if (v & 0x8000) else v


def _s36(v: int) -> int:
    v &= (1 << 36) - 1
    return v - (1 << 36) if (v & (1 << 35)) else v


def _rotl32(x: int, k: int) -> int:
    x &= 0xFFFF_FFFF
    return ((x << k) | (x >> (32 - k))) & 0xFFFF_FFFF


# -----------------------------------------------------------------------------
# Exact IEEE-754 FP32 Adder (Matches rtl/core/cm1_fp32_add.sv bit-for-bit)
# -----------------------------------------------------------------------------

def fp32_add_bits(a_bits: int, b_bits: int) -> int:
    """Bit-exact IEEE-754 single-precision FP32 addition (RTNE, subnormals, Inf/NaN)."""
    a = a_bits & 0xFFFF_FFFF
    b = b_bits & 0xFFFF_FFFF

    sa = (a >> 31) & 1
    ea = (a >> 23) & 0xFF
    ma = a & 0x7F_FFFF

    sb = (b >> 31) & 1
    eb = (b >> 23) & 0xFF
    mb = b & 0x7F_FFFF

    a_nan = (ea == 0xFF) and (ma != 0)
    b_nan = (eb == 0xFF) and (mb != 0)
    a_inf = (ea == 0xFF) and (ma == 0)
    b_inf = (eb == 0xFF) and (mb == 0)

    if a_nan or b_nan:
        return FP32_QNAN
    if a_inf and b_inf:
        return FP32_QNAN if (sa != sb) else ((sa << 31) | FP32_POS_INF)
    if a_inf:
        return (sa << 31) | FP32_POS_INF
    if b_inf:
        return (sb << 31) | FP32_POS_INF

    exp_a = 1 if ea == 0 else ea
    sig_a = ma if ea == 0 else ((1 << 23) | ma)
    exp_b = 1 if eb == 0 else eb
    sig_b = mb if eb == 0 else ((1 << 23) | mb)

    mag_a = (exp_a << 24) | sig_a
    mag_b = (exp_b << 24) | sig_b

    if mag_a >= mag_b:
        s_big, exp_big, sig_big = sa, exp_a, sig_a
        s_sml, exp_sml, sig_sml = sb, exp_b, sig_b
    else:
        s_big, exp_big, sig_big = sb, exp_b, sig_b
        s_sml, exp_sml, sig_sml = sa, exp_a, sig_a

    eff_sub = s_big ^ s_sml
    exp_diff = exp_big - exp_sml

    big27 = sig_big << 3
    sml_full = sig_sml << 3
    if exp_diff == 0:
        sml27 = sml_full
    elif exp_diff >= 27:
        sml27 = 1 if sig_sml != 0 else 0
    else:
        shifted = sml_full >> exp_diff
        sticky = 1 if (sml_full & ((1 << exp_diff) - 1)) != 0 else 0
        sml27 = shifted | sticky

    sum28 = (big27 - sml27) if eff_sub else (big27 + sml27)
    if sum28 == 0:
        zero_sign = sa if (sa == sb) else 0
        return zero_sign << 31

    if sum28 & (1 << 27):
        norm_exp = exp_big + 1
        mant23 = (sum28 >> 4) & 0x7F_FFFF
        g = (sum28 >> 3) & 1
        r = (sum28 >> 2) & 1
        s = 1 if (sum28 & 0x3) != 0 else 0
    else:
        # Leading zero count in 27-bit sum28[26:0]
        lz = 27 - sum28.bit_length()
        if exp_big > lz:
            norm_exp = exp_big - lz
            shifted27 = (sum28 << lz) & ((1 << 27) - 1)
        else:
            lshift = exp_big - 1
            shifted27 = (sum28 << lshift) & ((1 << 27) - 1)
            norm_exp = 1 if (shifted27 & (1 << 26)) else 0
        mant23 = (shifted27 >> 3) & 0x7F_FFFF
        g = (shifted27 >> 2) & 1
        r = (shifted27 >> 1) & 1
        s = shifted27 & 1

    round_up = 1 if (g and (r or s or (mant23 & 1))) else 0
    mant_plus = mant23 + round_up
    carry_m = (mant_plus >> 23) & 1
    mant_final = mant_plus & 0x7F_FFFF
    exp_final = norm_exp + carry_m

    if exp_final >= 255:
        return (s_big << 31) | FP32_POS_INF
    return (s_big << 31) | ((exp_final & 0xFF) << 23) | mant_final


# -----------------------------------------------------------------------------
# Exact BF16 x BF16 -> FP32 Multiplier (Matches rtl/core/bf16_baseline_lane.sv)
# -----------------------------------------------------------------------------

def bf16_mul_to_fp32_bits(a_bf16: int, b_bf16: int) -> int:
    """Bit-exact BF16 x BF16 -> IEEE-754 FP32 product (handles subnormals, Inf/NaN)."""
    a = a_bf16 & 0xFFFF
    b = b_bf16 & 0xFFFF

    sa = (a >> 15) & 1
    ea = (a >> 7) & 0xFF
    ma = a & 0x7F

    sb = (b >> 15) & 1
    eb = (b >> 7) & 0xFF
    mb = b & 0x7F

    sign = sa ^ sb

    a_nan = (ea == 0xFF) and (ma != 0)
    b_nan = (eb == 0xFF) and (mb != 0)
    a_inf = (ea == 0xFF) and (ma == 0)
    b_inf = (eb == 0xFF) and (mb == 0)
    a_zero = (ea == 0) and (ma == 0)
    b_zero = (eb == 0) and (mb == 0)

    if a_nan or b_nan or (a_inf and b_zero) or (b_inf and a_zero):
        return FP32_QNAN
    if a_inf or b_inf:
        return (sign << 31) | FP32_POS_INF
    if a_zero or b_zero:
        return sign << 31

    sig_a = ma if ea == 0 else ((1 << 7) | ma)
    exp_a = -126 if ea == 0 else (ea - 127)
    sig_b = mb if eb == 0 else ((1 << 7) | mb)
    exp_b = -126 if eb == 0 else (eb - 127)

    # 8b x 8b -> 16b Q2.14 significand product
    prod16 = sig_a * sig_b
    # Value = prod16 * 2^(exp_a + exp_b - 14)
    lead_pos = prod16.bit_length() - 1  # 0..15
    exp_unb = (exp_a + exp_b - 14) + lead_pos
    exp_biased = exp_unb + 127

    # Align lead bit to bit 23 (mantissa is 23 bits; prod16 has <=16 bits so exact!)
    sig24 = prod16 << (23 - lead_pos)  # bit 23 is 1, bits 22:0 are mantissa

    if exp_biased >= 255:
        return (sign << 31) | FP32_POS_INF
    if exp_biased <= 0:
        sub_shift = 1 - exp_biased
        if sub_shift >= 26:
            return sign << 31
        shifted = sig24 >> sub_shift
        lost_mask = (1 << sub_shift) - 1
        lost = sig24 & lost_mask
        # Exact RTNE on subnormal right-shift
        half = 1 << (sub_shift - 1)
        round_up = 1 if (lost > half or (lost == half and (shifted & 1))) else 0
        res = shifted + round_up
        if res & (1 << 23):
            return (sign << 31) | (1 << 23) | (res & 0x7F_FFFF)
        return (sign << 31) | (res & 0x7F_FFFF)
    return (sign << 31) | ((exp_biased & 0xFF) << 23) | (sig24 & 0x7F_FFFF)


# -----------------------------------------------------------------------------
# OCP MX Element Decode / Encode (Exact Integer Representation)
# -----------------------------------------------------------------------------

def decode_mx_elem(raw_bits: int, fmt: Cm1Fmt) -> Tuple[int, int, int, bool, bool, bool]:
    """
    Decode a single OCP MX element to unified Q1.3 4-bit significand + unbiased exponent.
    Returns: (sign, sig4_q1_3, exp_unb, is_zero, is_inf, is_nan)
    Value for finite element = (-1)^sign * (sig4 / 8) * 2^exp_unb.
    """
    if fmt == Cm1Fmt.FMT_MXFP4_E2M1:
        b = raw_bits & 0xF
        s = (b >> 3) & 1
        e = (b >> 1) & 0x3
        m = b & 0x1
        if e == 0 and m == 0:
            return (s, 0, 0, True, False, False)
        sig4 = ((1 if e != 0 else 0) << 3) | (m << 2)
        exp_unb = 0 if e == 0 else (e - 1)
        return (s, sig4, exp_unb, False, False, False)

    if fmt == Cm1Fmt.FMT_MXFP6_E3M2:
        b = raw_bits & 0x3F
        s = (b >> 5) & 1
        e = (b >> 2) & 0x7
        m = b & 0x3
        if e == 0 and m == 0:
            return (s, 0, 0, True, False, False)
        sig4 = ((1 if e != 0 else 0) << 3) | (m << 1)
        exp_unb = -2 if e == 0 else (e - 3)
        return (s, sig4, exp_unb, False, False, False)

    if fmt == Cm1Fmt.FMT_MXFP6_E2M3:
        b = raw_bits & 0x3F
        s = (b >> 5) & 1
        e = (b >> 3) & 0x3
        m = b & 0x7
        if e == 0 and m == 0:
            return (s, 0, 0, True, False, False)
        sig4 = ((1 if e != 0 else 0) << 3) | m
        exp_unb = 0 if e == 0 else (e - 1)
        return (s, sig4, exp_unb, False, False, False)

    if fmt == Cm1Fmt.FMT_MXFP8_E4M3:
        b = raw_bits & 0xFF
        s = (b >> 7) & 1
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0xF and m == 0x7:
            return (s, 0, 0, False, False, True)
        if e == 0 and m == 0:
            return (s, 0, 0, True, False, False)
        sig4 = ((1 if e != 0 else 0) << 3) | m
        exp_unb = -6 if e == 0 else (e - 7)
        return (s, sig4, exp_unb, False, False, False)

    if fmt == Cm1Fmt.FMT_MXFP8_E5M2:
        b = raw_bits & 0xFF
        s = (b >> 7) & 1
        e = (b >> 2) & 0x1F
        m = b & 0x3
        if e == 0x1F:
            if m == 0:
                return (s, 0, 0, False, True, False)
            return (s, 0, 0, False, False, True)
        if e == 0 and m == 0:
            return (s, 0, 0, True, False, False)
        sig4 = ((1 if e != 0 else 0) << 3) | (m << 1)
        exp_unb = -14 if e == 0 else (e - 15)
        return (s, sig4, exp_unb, False, False, False)

    raise ValueError(f"decode_mx_elem expects MXFP4/6/8 format, got {fmt}")


def decode_mx_elem_float(raw_bits: int, fmt: Cm1Fmt, scale_e8m0: int = 127) -> float:
    """Decode an OCP MX element with shared E8M0 scale to Python float."""
    if (scale_e8m0 & 0xFF) == 0xFF:
        return float("nan")
    s, sig4, exp_unb, is_zero, is_inf, is_nan = decode_mx_elem(raw_bits, fmt)
    if is_nan:
        return float("nan")
    if is_inf:
        return float("-inf") if s else float("inf")
    if is_zero:
        return -0.0 if s else 0.0
    val = (sig4 / 8.0) * (2.0 ** (exp_unb + ((scale_e8m0 & 0xFF) - 127)))
    return -val if s else val


def decode_bf16_elem(raw_bits: int) -> Tuple[int, int, int, bool, bool, bool]:
    """Decode BF16 element to Q1.7 8-bit significand + unbiased exponent."""
    b = raw_bits & 0xFFFF
    s = (b >> 15) & 1
    e = (b >> 7) & 0xFF
    m = b & 0x7F
    if e == 0xFF:
        if m == 0:
            return (s, 0, 0, False, True, False)
        return (s, 0, 0, False, False, True)
    if e == 0 and m == 0:
        return (s, 0, 0, True, False, False)
    sig8 = ((1 if e != 0 else 0) << 7) | m
    exp_unb = -126 if e == 0 else (e - 127)
    return (s, sig8, exp_unb, False, False, False)


# -----------------------------------------------------------------------------
# 1. MX-BDPU Canonical k=32 Lane (Matches rtl/core/mx_bdpu_lane.sv bit-for-bit)
# -----------------------------------------------------------------------------

def _csa_sum_to_fp32_bits(
    csa_sum: int,
    e_max: int,
    scale_exp: int,
    any_nan: bool,
    any_pos_inf: bool,
    any_neg_inf: bool,
) -> int:
    """Convert 36-bit signed CSA sum * 2^(e_max - 27 + scale_exp) to IEEE-754 FP32 bits."""
    if any_nan or (any_pos_inf and any_neg_inf):
        return FP32_QNAN
    if any_pos_inf:
        return FP32_POS_INF
    if any_neg_inf:
        return FP32_NEG_INF

    csa_signed = _s36(csa_sum)
    if csa_signed == 0:
        return FP32_POS_ZERO

    res_sign = 1 if csa_signed < 0 else 0
    abs_sum = -csa_signed if res_sign else csa_signed
    # abs_sum is strictly < 2^34 (fits in 35 bits [34:0])
    lzc_pos = abs_sum.bit_length() - 1  # 0..34
    norm35 = abs_sum << (34 - lzc_pos)  # bit 34 is implicit 1

    exp_unb = (e_max - 27) + scale_exp + lzc_pos
    exp_biased = exp_unb + 127

    if exp_biased >= 255:
        return (res_sign << 31) | FP32_POS_INF

    if exp_biased <= 0:
        sub_shift = 1 - exp_biased
        if sub_shift >= 26:
            return res_sign << 31
        # norm35 has bit 34 as MSB; target subnormal mantissa bits [22:0] align to [34:12] shifted right by sub_shift
        # Keep 35 bits + sticky:
        shifted = norm35 >> sub_shift
        lost_mask = (1 << sub_shift) - 1
        lost_sticky = 1 if (norm35 & lost_mask) != 0 else 0
        # In shifted[34:0]: bit 34 would be 1.0 (if sub_shift==0, impossible here),
        # bits [33:11] are 23 mantissa bits, bit 10 is guard, bit 9 is round, bits [8:0]|lost_sticky is sticky
        mant23 = (shifted >> 11) & 0x7F_FFFF
        g = (shifted >> 10) & 1
        r = (shifted >> 9) & 1
        s = 1 if ((shifted & 0x1FF) != 0 or lost_sticky) else 0
        round_up = 1 if (g and (r or s or (mant23 & 1))) else 0
        mant_plus = mant23 + round_up
        if mant_plus & (1 << 23):
            return (res_sign << 31) | (1 << 23) | (mant_plus & 0x7F_FFFF)
        return (res_sign << 31) | (mant_plus & 0x7F_FFFF)

    # Normal FP32 (1 <= exp_biased <= 254)
    mant23 = (norm35 >> 11) & 0x7F_FFFF
    g = (norm35 >> 10) & 1
    r = (norm35 >> 9) & 1
    s = 1 if (norm35 & 0x1FF) != 0 else 0
    round_up = 1 if (g and (r or s or (mant23 & 1))) else 0
    mant_plus = mant23 + round_up
    carry_m = (mant_plus >> 23) & 1
    exp_final = exp_biased + carry_m
    if exp_final >= 255:
        return (res_sign << 31) | FP32_POS_INF
    return (res_sign << 31) | ((exp_final & 0xFF) << 23) | (mant_plus & 0x7F_FFFF)


def mx_bdpu_lane_dot_bits(
    a_data_256: int,
    b_data_256: int,
    scale_a: int,
    scale_b: int,
    fmt: Cm1Fmt,
    sp24_en: bool = False,
    sp24_mask: int = 0xFFFF_FFFF,
) -> Tuple[int, int, int]:
    """
    Bit-exact model of rtl/core/mx_bdpu_lane.sv block dot product (pre-accumulator).

    Data packing in a_data_256 / b_data_256:
      - FMT_BF16: 16 x 16-bit BF16 lanes in bits [16*i +: 16] for i=0..15.
      - All MX formats (MXFP4/6/8/W4A8): 32 x 8-bit slots in bits [8*i +: 8] for i=0..31
        (MXFP4 uses lower 4b [3:0]; MXFP6 uses lower 6b [5:0]; MXFP8 uses all 8b;
         W4A8 uses A=E4M3 8b and B=E2M1 lower 4b).

    Returns: (dot_fp32_bits, csa_sum_s36, e_max)
    """
    fmt = Cm1Fmt(fmt)
    scale_a &= 0xFF
    scale_b &= 0xFF

    if fmt == Cm1Fmt.FMT_BF16:
        scale_exp = 0
        any_nan = False
    else:
        scale_exp = scale_a + scale_b - 254
        any_nan = (scale_a == 0xFF) or (scale_b == 0xFF)

    any_pos_inf = False
    any_neg_inf = False

    prods_16 = [0] * 32
    prod_signs = [0] * 32
    prod_exps = [-512] * 32
    prod_nz = [False] * 32

    if fmt == Cm1Fmt.FMT_BF16:
        for i in range(16):
            if sp24_en and (((sp24_mask >> i) & 1) == 0):
                continue
            raw_a = (a_data_256 >> (16 * i)) & 0xFFFF
            raw_b = (b_data_256 >> (16 * i)) & 0xFFFF
            sa, siga, ea, za, infa, nana = decode_bf16_elem(raw_a)
            sb, sigb, eb, zb, infb, nanb = decode_bf16_elem(raw_b)
            ps = sa ^ sb
            if nana or nanb or (infa and zb) or (infb and za):
                any_nan = True
            elif infa or infb:
                if ps:
                    any_neg_inf = True
                else:
                    any_pos_inf = True
            elif not (za or zb):
                prods_16[i] = siga * sigb  # Q2.14
                prod_signs[i] = ps
                prod_exps[i] = ea + eb
                prod_nz[i] = True
    else:
        fmt_a = Cm1Fmt.FMT_MXFP8_E4M3 if fmt == Cm1Fmt.FMT_W4A8 else fmt
        fmt_b = Cm1Fmt.FMT_MXFP4_E2M1 if fmt == Cm1Fmt.FMT_W4A8 else fmt
        for i in range(32):
            if sp24_en and (((sp24_mask >> i) & 1) == 0):
                continue
            raw_a = (a_data_256 >> (8 * i)) & 0xFF
            raw_b = (b_data_256 >> (8 * i)) & 0xFF
            sa, siga, ea, za, infa, nana = decode_mx_elem(raw_a, fmt_a)
            sb, sigb, eb, zb, infb, nanb = decode_mx_elem(raw_b, fmt_b)
            ps = sa ^ sb
            if nana or nanb or (infa and zb) or (infb and za):
                any_nan = True
            elif infa or infb:
                if ps:
                    any_neg_inf = True
                else:
                    any_pos_inf = True
            elif not (za or zb):
                prod8 = siga * sigb  # Q2.6
                prods_16[i] = prod8 << 8  # Q2.14
                prod_signs[i] = ps
                prod_exps[i] = ea + eb
                prod_nz[i] = True

    active_exps = [prod_exps[i] for i in range(32) if prod_nz[i]]
    if not active_exps:
        e_max = 0
        csa_sum = 0
    else:
        e_max = max(active_exps)
        csa_sum = 0
        for i in range(32):
            if not prod_nz[i]:
                continue
            delta = e_max - prod_exps[i]
            if delta >= 29:
                mag29 = 0
            else:
                mag29 = (prods_16[i] << 13) >> delta
            term = -mag29 if prod_signs[i] else mag29
            csa_sum += term

    # Verify provable 36-bit signed CSA overflow freedom: |csa_sum| < 2^34 < 2^35
    assert -(1 << 35) <= csa_sum < (1 << 35), f"CSA overflow: {csa_sum}"
    dot_bits = _csa_sum_to_fp32_bits(
        csa_sum, e_max, scale_exp, any_nan, any_pos_inf, any_neg_inf
    )
    return dot_bits, csa_sum, e_max


def mx_bdpu_lane_step(
    acc_reg_bits: int,
    a_data_256: int,
    b_data_256: int,
    scale_a: int,
    scale_b: int,
    fmt: Cm1Fmt,
    sp24_en: bool = False,
    sp24_mask: int = 0xFFFF_FFFF,
    acc_clear: bool = False,
    acc_en: bool = True,
) -> Tuple[int, int]:
    """One active beat of mx_bdpu_lane: returns (dot_out_bits, next_acc_bits)."""
    dot_bits, _, _ = mx_bdpu_lane_dot_bits(
        a_data_256, b_data_256, scale_a, scale_b, fmt, sp24_en, sp24_mask
    )
    if acc_en:
        base = FP32_POS_ZERO if acc_clear else acc_reg_bits
        next_acc = fp32_add_bits(base, dot_bits)
    else:
        next_acc = acc_reg_bits & 0xFFFF_FFFF
    return dot_bits, next_acc


# -----------------------------------------------------------------------------
# 2. Multiplier-Free FWHT-32 Butterfly (Matches rtl/core/fwht32_unit.sv)
# -----------------------------------------------------------------------------

def fwht32_fixed_bits(
    x_lanes: Sequence[int],
    sign_mask: int = 0,
    shift_en: bool = False,
) -> List[int]:
    """
    Bit-exact 5-stage multiplier-free 32-point Walsh-Hadamard transform:
      y = H_32 (D_s x)   [when shift_en=False]
      y = H_32 (D_s x) / 32 (arithmetic >>> 1 per stage) [when shift_en=True]
    Operates on 32 signed 16-bit integers (exact two's-complement 16-bit wrap).
    """
    assert len(x_lanes) == 32
    cur = []
    for i in range(32):
        v = _s16(int(x_lanes[i]))
        if (sign_mask >> i) & 1:
            v = _s16(-v)
        cur.append(v)

    for stage in range(5):
        stride = 1 << stage
        nxt = [0] * 32
        for base in range(0, 32, 2 * stride):
            for k in range(stride):
                a = cur[base + k]
                b = cur[base + k + stride]
                if shift_en:
                    # 17-bit exact sum/diff then arithmetic shift right by 1
                    nxt[base + k] = _s16((a + b) >> 1)
                    nxt[base + k + stride] = _s16((a - b) >> 1)
                else:
                    nxt[base + k] = _s16(a + b)
                    nxt[base + k + stride] = _s16(a - b)
        cur = nxt
    return cur


# -----------------------------------------------------------------------------
# 3. Philox-Seeded Xoroshiro64+ PRNG + Block-32 E8M0 + RTNE/SR Quantizer
#    (Matches rtl/core/sr_philox.sv bit-for-bit)
# -----------------------------------------------------------------------------

class Xoroshiro64PlusBank:
    """8-lane Xoroshiro64+ PRNG bank with Philox Weyl-constant seed expansion (32 x 8b/cycle)."""

    WEYL_LO = 0x9E37_79B9
    WEYL_HI = 0xBB67_AE85

    def __init__(self, seed64: int = 0x1234_5678_9ABC_DEF0):
        self.s0 = [0] * 8
        self.s1 = [0] * 8
        self.load_seed(seed64)

    def load_seed(self, seed64: int) -> None:
        lo = seed64 & 0xFFFF_FFFF
        hi = (seed64 >> 32) & 0xFFFF_FFFF
        for k in range(8):
            c0 = (self.WEYL_LO * (k + 1)) & 0xFFFF_FFFF
            c1 = (self.WEYL_HI * (k + 1)) & 0xFFFF_FFFF
            self.s0[k] = ((lo ^ c0) | (1 << k)) & 0xFFFF_FFFF
            self.s1[k] = ((hi ^ c1) ^ 0xA5A5_5A5A) & 0xFFFF_FFFF

    def peek_rand8(self) -> List[int]:
        """Return 32 independent 8-bit unsigned random thresholds from current state."""
        out = [0] * 32
        for k in range(8):
            r32 = (self.s0[k] + self.s1[k]) & 0xFFFF_FFFF
            out[4 * k] = r32 & 0xFF
            out[4 * k + 1] = (r32 >> 8) & 0xFF
            out[4 * k + 2] = (r32 >> 16) & 0xFF
            out[4 * k + 3] = (r32 >> 24) & 0xFF
        return out

    def step(self) -> List[int]:
        """Return current 32 x 8-bit thresholds and advance all 8 lanes."""
        out = self.peek_rand8()
        for k in range(8):
            s0 = self.s0[k]
            s1 = self.s1[k]
            t = (s1 ^ s0) & 0xFFFF_FFFF
            self.s0[k] = (_rotl32(s0, 26) ^ t ^ ((t << 9) & 0xFFFF_FFFF)) & 0xFFFF_FFFF
            self.s1[k] = _rotl32(t, 13)
        return out


def extract_block_e8m0_scale(fp32_bits_32: Sequence[int], fmt: Cm1Fmt) -> int:
    """OCP MX v1.0 block-32 shared E8M0 scale extractor (matches sr_philox.sv)."""
    spec = MX_SPECS[Cm1Fmt(fmt)]
    max_exp = 0
    for bits in fp32_bits_32:
        e = (bits >> 23) & 0xFF
        if e != 0xFF and e > max_exp:
            max_exp = e
    if max_exp <= spec.emax_unb:
        return 0
    s = max_exp - spec.emax_unb
    return 254 if s > 254 else s


def quantize_fp32_to_mx_elem(
    fp32_bits: int,
    scale_e8m0: int,
    fmt: Cm1Fmt,
    sr_en: bool = False,
    rand8: int = 0,
) -> int:
    """
    Bit-exact unified grid-index FP32 -> OCP MX element quantizer (exact RTNE or 8-bit SR).
    Matches rtl/core/sr_philox.sv scalar quantizer lane bit-for-bit.
    Returns zero-extended 8-bit element code.
    """
    spec = MX_SPECS[Cm1Fmt(fmt)]
    u = fp32_bits & 0xFFFF_FFFF
    s = (u >> 31) & 1
    e_fp32 = (u >> 23) & 0xFF
    m_fp32 = u & 0x7F_FFFF
    m11 = (m_fp32 >> 12) & 0x7FF
    m_lo_stk = 1 if (m_fp32 & 0xFFF) != 0 else 0
    sign_shift = spec.total_bits - 1

    # Special values
    if e_fp32 == 0xFF:
        if m_fp32 != 0:  # NaN
            if fmt == Cm1Fmt.FMT_MXFP8_E4M3:
                return (s << 7) | 0x7F
            if fmt == Cm1Fmt.FMT_MXFP8_E5M2:
                return (s << 7) | 0x7D
            return (s << sign_shift) | spec.max_mag_code
        else:  # Inf
            if fmt == Cm1Fmt.FMT_MXFP8_E5M2:
                return (s << 7) | 0x7C
            return (s << sign_shift) | spec.max_mag_code

    # Exact zero
    if e_fp32 == 0 and m_fp32 == 0:
        return s << sign_shift

    # FP32 subnormal (< 2^-126): strictly between 0 and smallest MX grid point
    if e_fp32 == 0:
        floor_code = 0
        frac8 = 0
        sticky = 1
        lsb = 0
    else:
        e_tgt = e_fp32 - (scale_e8m0 & 0xFF) + spec.bias

        # Regime 1: Overflow above max normal exponent
        if e_tgt > spec.emax_biased:
            return (s << sign_shift) | spec.max_mag_code

        # Regime 2: Normal target exponent (1 <= e_tgt <= emax_biased)
        if e_tgt >= 1:
            if spec.mbits == 1:
                m_keep = (m11 >> 10) & 0x1
                frac8 = (m11 >> 2) & 0xFF
                sticky = 1 if ((m11 & 0x3) != 0 or m_lo_stk) else 0
            elif spec.mbits == 2:
                m_keep = (m11 >> 9) & 0x3
                frac8 = (m11 >> 1) & 0xFF
                sticky = 1 if ((m11 & 0x1) != 0 or m_lo_stk) else 0
            else:  # mbits == 3
                m_keep = (m11 >> 8) & 0x7
                frac8 = m11 & 0xFF
                sticky = m_lo_stk
            floor_code = (e_tgt << spec.mbits) | m_keep
            lsb = m_keep & 1
        else:
            # Regime 3: Subnormal / underflow (e_tgt <= 0)
            sh = 1 - e_tgt
            if sh >= 13:
                floor_code = 0
                frac8 = 0
                sticky = 1
                lsb = 0
            else:
                wide14 = ((1 << 11) | m11) << 2
                sub_val = (wide14 >> sh) & 0x1FFF
                sub_lost = 1 if ((wide14 & ((1 << sh) - 1)) != 0 or m_lo_stk) else 0
                if spec.mbits == 1:
                    m_keep = (sub_val >> 12) & 0x1
                    frac8 = (sub_val >> 4) & 0xFF
                    sticky = 1 if ((sub_val & 0xF) != 0 or sub_lost) else 0
                elif spec.mbits == 2:
                    m_keep = (sub_val >> 11) & 0x3
                    frac8 = (sub_val >> 3) & 0xFF
                    sticky = 1 if ((sub_val & 0x7) != 0 or sub_lost) else 0
                else:  # mbits == 3
                    m_keep = (sub_val >> 10) & 0x7
                    frac8 = (sub_val >> 2) & 0xFF
                    sticky = 1 if ((sub_val & 0x3) != 0 or sub_lost) else 0
                floor_code = m_keep
                lsb = m_keep & 1

    # Rounding decision
    if sr_en:
        r8 = rand8 & 0xFF
        round_up = 1 if ((frac8 > r8) or ((frac8 == r8) and sticky)) else 0
    else:
        g = (frac8 >> 7) & 1
        r_or_s = 1 if ((frac8 & 0x7F) != 0 or sticky) else 0
        round_up = 1 if (g and (r_or_s or lsb)) else 0

    cand_code = floor_code + round_up
    mag_final = spec.max_mag_code if cand_code > spec.max_mag_code else cand_code
    return (s << sign_shift) | mag_final


def sr_philox_quantize_block(
    fp32_bits_32: Sequence[int],
    fmt: Cm1Fmt,
    sr_en: bool = False,
    prng: Optional[Xoroshiro64PlusBank] = None,
    rand8_override: Optional[Sequence[int]] = None,
    scale_override: Optional[int] = None,
) -> Tuple[int, List[int]]:
    """
    Bit-exact model of rtl/core/sr_philox.sv.
    Returns: (scale_e8m0, q_codes_32)
    """
    assert len(fp32_bits_32) == 32
    scale_e8m0 = (
        (scale_override & 0xFF)
        if scale_override is not None
        else extract_block_e8m0_scale(fp32_bits_32, fmt)
    )
    if rand8_override is not None:
        rands = list(rand8_override)
    elif prng is not None:
        rands = prng.step() if sr_en else prng.peek_rand8()
    else:
        rands = [0] * 32

    q_codes = [
        quantize_fp32_to_mx_elem(fp32_bits_32[i], scale_e8m0, fmt, sr_en, rands[i])
        for i in range(32)
    ]
    return scale_e8m0, q_codes


# -----------------------------------------------------------------------------
# 4. SRAM Bank Wrapper XOR Row/Col Transpose Swizzle (Matches sram_bank_wrap.sv)
# -----------------------------------------------------------------------------

def sram_bank_swizzle(addr: int, xpose_en: bool) -> int:
    """Zero-cycle bijective XOR row/col transpose address swizzle (8-bit addr)."""
    row = (addr >> 4) & 0xF
    col = addr & 0xF
    if not xpose_en:
        return (row << 4) | (col ^ row)
    return (col << 4) | (row ^ col)


# -----------------------------------------------------------------------------
# 5. Matched BF16 k=16 Baseline Lane (Matches rtl/core/bf16_baseline_lane.sv)
# -----------------------------------------------------------------------------

def bf16_baseline_lane_dot_bits(a_data_256: int, b_data_256: int) -> int:
    """
    Bit-exact model of rtl/core/bf16_baseline_lane.sv:
    16 BF16xBF16->FP32 multipliers followed by a 4-level balanced IEEE FP32 adder tree.
    """
    lvl0 = [
        bf16_mul_to_fp32_bits(
            (a_data_256 >> (16 * i)) & 0xFFFF,
            (b_data_256 >> (16 * i)) & 0xFFFF,
        )
        for i in range(16)
    ]
    lvl1 = [fp32_add_bits(lvl0[2 * i], lvl0[2 * i + 1]) for i in range(8)]
    lvl2 = [fp32_add_bits(lvl1[2 * i], lvl1[2 * i + 1]) for i in range(4)]
    lvl3 = [fp32_add_bits(lvl2[2 * i], lvl2[2 * i + 1]) for i in range(2)]
    return fp32_add_bits(lvl3[0], lvl3[1])


def bf16_baseline_lane_step(
    acc_reg_bits: int,
    a_data_256: int,
    b_data_256: int,
    acc_clear: bool = False,
    acc_en: bool = True,
) -> Tuple[int, int]:
    dot_bits = bf16_baseline_lane_dot_bits(a_data_256, b_data_256)
    if acc_en:
        base = FP32_POS_ZERO if acc_clear else acc_reg_bits
        next_acc = fp32_add_bits(base, dot_bits)
    else:
        next_acc = acc_reg_bits & 0xFFFF_FFFF
    return dot_bits, next_acc


# -----------------------------------------------------------------------------
# 6. Hopper WGMMA 14-Bit Truncated FP8 Accumulation Simulator (Layer 4 Ablation)
# -----------------------------------------------------------------------------

def hopper_14b_accum_dot(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    group_k: int = 32,
    mant_bits: int = 13,
) -> float:
    """
    Simulate Hopper H100 FP8 WGMMA ~14-bit (1 implicit + 13 mantissa = 22-bit FP22)
    truncated intra-group accumulation exposed by DeepSeek-V3.

    Each group of `group_k` products is aligned to max exponent and truncated
    (round-toward-zero) to `mant_bits` fractional bits below max exponent (14 bits
    total significand) before FP32 promotion — reproducing systematic downward/drift
    bias compared to Chongming-1's 36-bit CSA (+15 extra aligned mantissa bits).
    """
    a = np.asarray(a_vals, dtype=np.float64).ravel()
    b = np.asarray(b_vals, dtype=np.float64).ravel()
    assert a.size == b.size
    acc = np.float32(0.0)
    n = a.size
    for start in range(0, n, group_k):
        prods = a[start : start + group_k] * b[start : start + group_k]
        max_abs = float(np.max(np.abs(prods))) if prods.size else 0.0
        if max_abs == 0.0:
            continue
        e_max = int(np.floor(np.log2(max_abs)))
        # Truncate each product to 14-bit significand aligned to e_max (step = 2^(e_max - mant_bits))
        step = 2.0 ** (e_max - mant_bits)
        # Round-toward-zero truncation (matching Hopper WGMMA fixed-point truncation)
        trunc_prods = np.trunc(prods / step) * step
        group_sum = float(np.sum(trunc_prods))
        # Also truncate group_sum to 14-bit significand before FP32 master promotion
        if group_sum != 0.0:
            e_sum = int(np.floor(np.log2(abs(group_sum))))
            step_s = 2.0 ** (e_sum - mant_bits)
            group_sum = np.trunc(group_sum / step_s) * step_s
        acc = np.float32(acc + np.float32(group_sum))
    return float(acc)


# -----------------------------------------------------------------------------
# 7. Fast Vectorized NumPy / PyTorch Helpers (For Layer 4 eng-ai-workload)
# -----------------------------------------------------------------------------

def _hadamard32_matrix_np() -> np.ndarray:
    """Normalized 32x32 Walsh-Hadamard matrix H_32 / sqrt(32)."""
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(5):
        h = np.block([[h, h], [h, -h]])
    return h / np.float32(np.sqrt(32.0))


_H32_NP = _hadamard32_matrix_np()


def fwht32_numpy(x: np.ndarray, sign_vec: Optional[np.ndarray] = None) -> np.ndarray:
    """Apply normalized H_32 D_s along the last dimension (size multiple of 32)."""
    orig_shape = x.shape
    assert orig_shape[-1] % 32 == 0, "Last dim must be a multiple of 32"
    xf = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    if sign_vec is not None:
        xf = xf * np.asarray(sign_vec, dtype=np.float32).reshape(1, 32)
    out = xf @ _H32_NP.T
    return out.reshape(orig_shape)


def mx_quantize_dequantize_numpy(
    x: np.ndarray,
    fmt: Cm1Fmt,
    sr_en: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Fast vectorized OCP MX block-32 quantize-then-dequantize matching sr_philox.sv
    (E8M0 shared scale + exact grid levels + RTNE or unbiased SR).
    """
    spec = MX_SPECS[Cm1Fmt(fmt)]
    orig_shape = x.shape
    assert orig_shape[-1] % 32 == 0, "Last dim must be multiple of 32"
    xf = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    abs_x = np.abs(xf)
    max_abs = np.max(abs_x, axis=-1, keepdims=True)

    # Extract unbiased floor(log2(max_abs)) matching FP32 exponent field
    with np.errstate(divide="ignore"):
        max_exp = np.floor(np.log2(np.maximum(max_abs, 2.0 ** -126))).astype(np.int32)
    scale_exp = np.clip(max_exp - spec.emax_unb, -127, 127)
    scale_exp = np.where(max_abs == 0.0, 0, scale_exp)
    scale = np.ldexp(np.ones_like(scale_exp, dtype=np.float32), scale_exp)

    scaled = xf / scale
    sgn = np.sign(scaled)
    mag = np.abs(scaled)

    # Max representable magnitude for format
    if fmt == Cm1Fmt.FMT_MXFP4_E2M1:
        max_val, min_norm_exp = 6.0, 0
    elif fmt == Cm1Fmt.FMT_MXFP6_E3M2:
        max_val, min_norm_exp = 28.0, -2
    elif fmt == Cm1Fmt.FMT_MXFP6_E2M3:
        max_val, min_norm_exp = 7.5, 0
    elif fmt == Cm1Fmt.FMT_MXFP8_E4M3:
        max_val, min_norm_exp = 448.0, -6
    elif fmt == Cm1Fmt.FMT_MXFP8_E5M2:
        max_val, min_norm_exp = 57344.0, -14
    else:
        raise ValueError(f"Unsupported MX format {fmt}")

    mag = np.minimum(mag, max_val)
    with np.errstate(divide="ignore"):
        e = np.floor(np.log2(np.maximum(mag, 2.0 ** -126)))
    e_eff = np.maximum(e, min_norm_exp)
    step = np.ldexp(np.ones_like(e_eff, dtype=np.float32), (e_eff - spec.mbits).astype(np.int32))
    q_steps = mag / step

    if sr_en:
        if rng is None:
            rng = np.random.default_rng(42)
        u = rng.random(q_steps.shape, dtype=np.float32)
        q_int = np.floor(q_steps + u)
    else:
        q_int = np.rint(q_steps)

    q_mag = np.minimum(q_int * step, max_val)
    out = np.where(xf == 0.0, 0.0, sgn * q_mag) * scale
    return out.astype(np.float32).reshape(orig_shape)


if torch is not None:
    _H32_TORCH_CACHE = {}

    def _get_h32_torch(device: "torch.device") -> "torch.Tensor":
        key = str(device)
        if key not in _H32_TORCH_CACHE:
            _H32_TORCH_CACHE[key] = torch.from_numpy(_H32_NP).to(device=device, dtype=torch.float32)
        return _H32_TORCH_CACHE[key]

    def fwht32_torch(x: "torch.Tensor", sign_vec: Optional["torch.Tensor"] = None) -> "torch.Tensor":
        """Vectorized PyTorch MPS/CPU normalized FWHT-32 rotation (float32 safe on MPS)."""
        orig_shape = x.shape
        assert orig_shape[-1] % 32 == 0, "Last dim must be multiple of 32"
        xf = x.to(torch.float32).reshape(-1, 32)
        if sign_vec is not None:
            xf = xf * sign_vec.to(device=xf.device, dtype=torch.float32).reshape(1, 32)
        h = _get_h32_torch(xf.device)
        return (xf @ h.t()).reshape(orig_shape)

    def mx_quantize_dequantize_torch(
        x: "torch.Tensor",
        fmt: Cm1Fmt,
        sr_en: bool = False,
    ) -> "torch.Tensor":
        """
        Vectorized PyTorch MPS/CPU OCP MX block-32 quantize-dequantize
        matching sr_philox.sv (strictly float32 for Apple Silicon MPS compatibility).
        """
        spec = MX_SPECS[Cm1Fmt(fmt)]
        orig_shape = x.shape
        assert orig_shape[-1] % 32 == 0, "Last dim must be multiple of 32"
        xf = x.to(torch.float32).reshape(-1, 32)
        abs_x = xf.abs()
        max_abs = abs_x.amax(dim=-1, keepdim=True)
        max_exp = torch.floor(torch.log2(torch.clamp(max_abs, min=2.0 ** -126)))
        scale_exp = torch.clamp(max_exp - float(spec.emax_unb), min=-127.0, max=127.0)
        scale_exp = torch.where(max_abs == 0.0, torch.zeros_like(scale_exp), scale_exp)
        scale = torch.exp2(scale_exp)

        scaled = xf / scale
        sgn = torch.sign(scaled)
        mag = scaled.abs()

        if fmt == Cm1Fmt.FMT_MXFP4_E2M1:
            max_val, min_norm_exp = 6.0, 0.0
        elif fmt == Cm1Fmt.FMT_MXFP6_E3M2:
            max_val, min_norm_exp = 28.0, -2.0
        elif fmt == Cm1Fmt.FMT_MXFP6_E2M3:
            max_val, min_norm_exp = 7.5, 0.0
        elif fmt == Cm1Fmt.FMT_MXFP8_E4M3:
            max_val, min_norm_exp = 448.0, -6.0
        elif fmt == Cm1Fmt.FMT_MXFP8_E5M2:
            max_val, min_norm_exp = 57344.0, -14.0
        else:
            raise ValueError(f"Unsupported MX format {fmt}")

        mag = torch.clamp(mag, max=max_val)
        e = torch.floor(torch.log2(torch.clamp(mag, min=2.0 ** -126)))
        e_eff = torch.clamp(e, min=min_norm_exp)
        step = torch.exp2(e_eff - float(spec.mbits))
        q_steps = mag / step

        if sr_en:
            u = torch.rand_like(q_steps)
            q_int = torch.floor(q_steps + u)
        else:
            q_int = torch.round(q_steps)

        q_mag = torch.clamp(q_int * step, max=max_val)
        out = torch.where(xf == 0.0, torch.zeros_like(xf), sgn * q_mag) * scale
        return out.reshape(orig_shape)

    def hopper_fp8_matmul_torch(
        a: "torch.Tensor",
        b: "torch.Tensor",
        group_k: int = 32,
        mant_bits: int = 13,
    ) -> "torch.Tensor":
        """
        Vectorized PyTorch MPS/CPU Hopper WGMMA 14-bit truncated FP8 accumulation
        matmul (A @ B^T, A:[..., M, K], B:[N, K]) for Layer 4 training ablation.
        """
        af = mx_quantize_dequantize_torch(a.to(torch.float32), Cm1Fmt.FMT_MXFP8_E4M3, sr_en=False)
        bf = mx_quantize_dequantize_torch(b.to(torch.float32), Cm1Fmt.FMT_MXFP8_E4M3, sr_en=False)
        K = af.shape[-1]
        assert K % group_k == 0
        acc = torch.zeros((*af.shape[:-1], bf.shape[0]), device=af.device, dtype=torch.float32)
        for s in range(0, K, group_k):
            # Exact FP32 block dot then simulate 14-bit RTZ truncation per K=32 tile
            blk = torch.matmul(af[..., s : s + group_k], bf[:, s : s + group_k].t())
            mag = blk.abs()
            e = torch.floor(torch.log2(torch.clamp(mag, min=2.0 ** -126)))
            step = torch.exp2(e - float(mant_bits))
            blk_trunc = torch.where(mag == 0.0, torch.zeros_like(blk), torch.trunc(blk / step) * step)
            acc = acc + blk_trunc
        return acc


# -----------------------------------------------------------------------------
# Self-Test Entrypoint
# -----------------------------------------------------------------------------

def _self_test() -> None:
    rng = np.random.default_rng(2026)

    # 1. Verify fp32_add_bits matches IEEE-754 float32 on 20,000 random + corner pairs
    corners = [
        0x0000_0000, 0x8000_0000, 0x0000_0001, 0x8000_0001, 0x007F_FFFF,
        0x0080_0000, 0x3F80_0000, 0xBF80_0000, 0x7F7F_FFFF, 0xFF7F_FFFF,
        0x7F80_0000, 0xFF80_0000, 0x7FC0_0000,
    ]
    for a in corners:
        for b in corners:
            got = fp32_add_bits(a, b)
            fa = fp32_bits_to_float(a)
            fb = fp32_bits_to_float(b)
            ref_f = np.float32(fa) + np.float32(fb)
            ref = struct.unpack("<I", struct.pack("<f", float(ref_f)))[0]
            if np.isnan(ref_f):
                assert got == FP32_QNAN, f"NaN mismatch {a:#x}+{b:#x} -> {got:#x}"
            else:
                assert got == ref, f"Corner add mismatch {a:#x}+{b:#x}: got {got:#x} ref {ref:#x}"

    raw_a = rng.integers(0, 1 << 32, size=20000, dtype=np.uint32)
    raw_b = rng.integers(0, 1 << 32, size=20000, dtype=np.uint32)
    for ua, ub in zip(raw_a.tolist(), raw_b.tolist()):
        got = fp32_add_bits(ua, ub)
        ref_f = np.float32(fp32_bits_to_float(ua)) + np.float32(fp32_bits_to_float(ub))
        if np.isnan(ref_f):
            assert got == FP32_QNAN
        else:
            ref = struct.unpack("<I", struct.pack("<f", float(ref_f)))[0]
            assert got == ref, f"Random add mismatch {ua:#x}+{ub:#x}: got {got:#x} ref {ref:#x}"

    # 2. Verify BF16 mul -> FP32
    for _ in range(5000):
        ba = int(rng.integers(0, 1 << 16))
        bb = int(rng.integers(0, 1 << 16))
        got = bf16_mul_to_fp32_bits(ba, bb)
        ref_f = np.float32(bf16_bits_to_float(ba)) * np.float32(bf16_bits_to_float(bb))
        if np.isnan(ref_f):
            assert got == FP32_QNAN
        else:
            ref = struct.unpack("<I", struct.pack("<f", float(ref_f)))[0]
            assert got == ref, f"BF16 mul mismatch {ba:#x}*{bb:#x}: got {got:#x} ref {ref:#x}"

    # 3. Verify FWHT-32 involution
    x = rng.integers(-127, 128, size=32).tolist()
    y = fwht32_fixed_bits(x, sign_mask=0, shift_en=False)
    z = fwht32_fixed_bits(y, sign_mask=0, shift_en=False)
    assert z == [32 * v for v in x], "FWHT-32 involution failed"

    # 4. Verify SR unbiasedness on 0.25 in MXFP4_E2M1 (midpoint between 0.0 and 0.5)
    prng = Xoroshiro64PlusBank(0xCAFE_BABE_1234_5678)
    bits_025 = [float_to_fp32_bits(0.25)] * 32
    hits = 0
    trials = 1000
    for _ in range(trials):
        _, codes = sr_philox_quantize_block(
            bits_025, Cm1Fmt.FMT_MXFP4_E2M1, sr_en=True, prng=prng, scale_override=127
        )
        hits += sum(1 for c in codes if c == 1)
    mean_p = hits / (trials * 32)
    assert 0.48 < mean_p < 0.52, f"SR bias check failed: {mean_p}"

    # 5. Verify SRAM XOR swizzle transpose bijection
    for r in range(16):
        for c in range(16):
            assert sram_bank_swizzle((r << 4) | c, False) == sram_bank_swizzle((c << 4) | r, True)

    print("bit_exact_ops.py self-test PASSED (20k FP32 adds, 5k BF16 muls, FWHT-32, SR, SRAM swizzle)")


if __name__ == "__main__":
    _self_test()
