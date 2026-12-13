"""
Chongming-1 (CM1-DUV) Fast PyTorch MPS/CPU MX-BDPU Layers & Bit-Exact Reference Operators.

Implements Chongming-1's hardware arithmetic pipeline (Charter v0.1.0, Pillar P2):
  1. Online multiplier-free FWHT-32 Walsh-Hadamard rotation (H_32 D_s / sqrt(32))
     plus exact int16 hardware butterfly (`fwht32_fixed_torch`) matching `fwht32_unit.sv`.
  2. OCP MX v1.0 k=32 block quantization (`MXFP4 E2M1`, `MXFP6 E3M2/E2M3`, `MXFP8 E4M3/E5M2`,
     `W4A8`) with exact E8M0 shared scale extraction and 8-bit Philox Stochastic Rounding
     (`sr_philox.sv`).
  3. 36-bit max-exponent-aligned exact intra-block CSA superaccumulator (`mx_bdpu_csa_dot_torch`)
     matching `mx_bdpu_lane.sv` / `verif/golden/bit_exact_ops.py` to 0 ULP.
  4. Hopper WGMMA 14-bit RTZ truncated FP8 accumulation emulator (`hopper_14b_matmul_torch`)
     for direct numerical ablation against Chongming-1's 36-bit CSA.
  5. Unified `Cm1MxLinear` autograd module supporting all 6 Charter H2 training regimes on
     Apple Silicon M5 Max MPS (`dtype=torch.float32`, zero float64 on MPS).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from verif.golden.bit_exact_ops import (
    Cm1Fmt,
    MX_BLOCK_K,
    MX_SPECS,
)

# -----------------------------------------------------------------------------
# Format Metadata Tables
# -----------------------------------------------------------------------------

_FORMAT_PARAMS = {
    Cm1Fmt.FMT_MXFP4_E2M1: (2, 1, 1, 2, 3, 6.0, 0, 0b0111, 4),
    Cm1Fmt.FMT_MXFP6_E3M2: (3, 2, 3, 4, 7, 28.0, -2, 0b011111, 6),
    Cm1Fmt.FMT_MXFP6_E2M3: (2, 3, 1, 2, 3, 7.5, 0, 0b011111, 6),
    Cm1Fmt.FMT_MXFP8_E4M3: (4, 3, 7, 8, 15, 448.0, -6, 0x7E, 8),
    Cm1Fmt.FMT_MXFP8_E5M2: (5, 2, 15, 15, 30, 57344.0, -14, 0x7B, 8),
}

_H32_NORM_CACHE: dict[str, torch.Tensor] = {}


def _build_hadamard32_np() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(5):
        h = np.block([[h, h], [h, -h]])
    return h / np.float32(math.sqrt(32.0))


_H32_NORM_NP = _build_hadamard32_np()


def get_h32_matrix(device: torch.device) -> torch.Tensor:
    key = str(device)
    if key not in _H32_NORM_CACHE:
        _H32_NORM_CACHE[key] = torch.from_numpy(_H32_NORM_NP).to(
            device=device, dtype=torch.float32
        )
    return _H32_NORM_CACHE[key]


# -----------------------------------------------------------------------------
# 1. FWHT-32: Exact Hardware Int16 Butterfly + Fast MPS Float32 Rotation
# -----------------------------------------------------------------------------

def _wrap_s16_torch(x: torch.Tensor) -> torch.Tensor:
    """Exact 16-bit signed two's-complement wrap in int32."""
    u = x & 0xFFFF
    return torch.where((u & 0x8000) != 0, u - 0x10000, u)


def fwht32_fixed_torch(
    x_int16: torch.Tensor,
    sign_mask: int = 0,
    shift_en: bool = False,
) -> torch.Tensor:
    """
    Bit-exact vectorized PyTorch port of `fwht32_unit.sv` / `fwht32_fixed_bits`.
    Accepts tensor of shape `[..., 32]` (integer), returns int32 tensor with exact
    signed 16-bit values (0 bit mismatch vs RTL).
    """
    assert x_int16.shape[-1] == 32
    orig_shape = x_int16.shape
    cur = _wrap_s16_torch(x_int16.to(torch.int32).reshape(-1, 32))

    if sign_mask != 0:
        bits = torch.tensor(
            [(sign_mask >> i) & 1 for i in range(32)],
            device=cur.device,
            dtype=torch.int32,
        ).view(1, 32)
        cur = torch.where(bits != 0, _wrap_s16_torch(-cur), cur)

    for stage in range(5):
        stride = 1 << stage
        v = cur.view(-1, 32 // (2 * stride), 2, stride)
        a = v[:, :, 0, :]
        b = v[:, :, 1, :]
        if shift_en:
            # Arithmetic right shift by 1 (Python `>> 1` floors toward -inf for signed ints)
            s_add = (a + b) >> 1
            s_sub = (a - b) >> 1
        else:
            s_add = a + b
            s_sub = a - b
        cur = torch.stack((_wrap_s16_torch(s_add), _wrap_s16_torch(s_sub)), dim=2).reshape(
            -1, 32
        )

    return cur.reshape(orig_shape)


def fwht32_rotate_torch(
    x: torch.Tensor,
    sign_vec: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Fast GPU-vectorized orthogonal Walsh-Hadamard rotation along last dim (k=32):
      y = (x * D_s) @ (H_32 / sqrt(32))^T
    Strictly float32 for Apple M5 Max MPS compatibility.
    """
    orig_shape = x.shape
    assert orig_shape[-1] % 32 == 0, f"Last dim {orig_shape[-1]} must be multiple of 32"
    xf = x.to(torch.float32).reshape(-1, 32)
    if sign_vec is not None:
        xf = xf * sign_vec.to(device=xf.device, dtype=torch.float32).view(1, 32)
    h = get_h32_matrix(xf.device)
    return (xf @ h.t()).reshape(orig_shape)


# -----------------------------------------------------------------------------
# 2. Vectorized Philox-Style 8-Bit PRNG + Bit-Exact OCP MX Block-32 Quantizer
# -----------------------------------------------------------------------------

def philox_rand8_torch(
    shape: Tuple[int, ...],
    seed: int,
    step_counter: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Fast deterministic Philox-inspired counter-based 8-bit uniform PRNG on MPS/CPU.
    Uses pure int32 Weyl-keyed bijective mixing (zero float64) matching sr_philox.sv's
    8-bit uniform threshold semantics in [0, 255].
    """
    numel = 1
    for d in shape:
        numel *= d
    idx = torch.arange(numel, device=device, dtype=torch.int32)
    # 2-round counter-based bijective mixer (signed int32 wrap is identical mod 2^32)
    k0 = int((seed ^ (step_counter * 0x9E3779B9)) & 0x7FFFFFFF)
    k1 = int(((seed >> 1) ^ (step_counter * 0xBB67AE85)) & 0x7FFFFFFF)
    x = idx ^ k0
    x = (x * 0x45D9F3B) ^ (torch.bitwise_right_shift(x, 16) & 0xFFFF)
    x = (x ^ k1) * 0x27D4EB2D
    x = x ^ (torch.bitwise_right_shift(x, 15) & 0x1FFFF)
    return (x & 0xFF).reshape(shape)


def mx_quantize_block_exact_codes(
    x_fp32: torch.Tensor,
    fmt: Cm1Fmt,
    sr_en: bool = False,
    rand8: Optional[torch.Tensor] = None,
    scale_override: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Bit-exact vectorized PyTorch port of `sr_philox_quantize_block` / `sr_philox.sv`.
    Operates directly on IEEE-754 float32 bit patterns (int32 views) so outputs match
    `verif/golden/bit_exact_ops.py` with 0 bit mismatches across RTNE and SR!

    Args:
      x_fp32: `[..., 32]` float32 tensor (CPU or MPS).
      fmt: OCP MX element format (`MXFP4_E2M1`, `MXFP6_E3M2`, `MXFP6_E2M3`, `MXFP8_E4M3`, `MXFP8_E5M2`).
      sr_en: Enable 8-bit Stochastic Rounding.
      rand8: Optional `[..., 32]` int32 tensor of 8-bit thresholds in `[0, 255]`.
      scale_override: Optional `[..., 1]` int32 E8M0 scale override in `[0, 254]`.

    Returns:
      scale_e8m0: `[..., 1]` int32 E8M0 shared scales.
      q_codes: `[..., 32]` int32 zero-extended element codes (identical to RTL bit-for-bit).
    """
    fmt = Cm1Fmt(fmt)
    spec = MX_SPECS[fmt]
    orig_shape = x_fp32.shape
    assert orig_shape[-1] == 32, f"Expected last dim 32, got {orig_shape[-1]}"

    xf = x_fp32.contiguous().to(torch.float32).reshape(-1, 32)
    u = xf.view(torch.int32)
    s = (torch.bitwise_right_shift(u, 31) & 1)
    e_fp32 = (torch.bitwise_right_shift(u, 23) & 0xFF)
    m_fp32 = u & 0x7FFFFF
    m11 = (torch.bitwise_right_shift(m_fp32, 12) & 0x7FF)
    m_lo_stk = (m_fp32 & 0xFFF) != 0
    sign_shift = spec.total_bits - 1

    # Shared E8M0 scale extraction (ignoring NaN/Inf e==255)
    if scale_override is not None:
        scale_e8m0 = (scale_override.to(device=xf.device, dtype=torch.int32).reshape(-1, 1) & 0xFF)
    else:
        e_finite = torch.where(e_fp32 == 0xFF, torch.zeros_like(e_fp32), e_fp32)
        max_exp = e_finite.amax(dim=-1, keepdim=True)
        scale_e8m0 = torch.where(
            max_exp <= spec.emax_unb,
            torch.zeros_like(max_exp),
            torch.clamp(max_exp - spec.emax_unb, max=254),
        )

    e_tgt = e_fp32 - scale_e8m0 + spec.bias

    # Regime 2: Normal target exponent (1 <= e_tgt <= emax_biased)
    if spec.mbits == 1:
        m_keep_norm = (m11 >> 10) & 0x1
        frac8_norm = (m11 >> 2) & 0xFF
        stk_norm = ((m11 & 0x3) != 0) | m_lo_stk
    elif spec.mbits == 2:
        m_keep_norm = (m11 >> 9) & 0x3
        frac8_norm = (m11 >> 1) & 0xFF
        stk_norm = ((m11 & 0x1) != 0) | m_lo_stk
    else:  # mbits == 3
        m_keep_norm = (m11 >> 8) & 0x7
        frac8_norm = m11 & 0xFF
        stk_norm = m_lo_stk

    floor_norm = (torch.clamp(e_tgt, min=0) << spec.mbits) | m_keep_norm
    lsb_norm = m_keep_norm & 1

    # Regime 3: Subnormal / underflow (e_tgt <= 0)
    sh = torch.clamp(1 - e_tgt, min=0, max=30)
    sh_safe = torch.clamp(sh, min=0, max=12)
    wide14 = ((1 << 11) | m11) << 2
    sub_val = (wide14 >> sh_safe) & 0x1FFF
    lost_mask = (1 << sh_safe) - 1
    sub_lost = ((wide14 & lost_mask) != 0) | m_lo_stk

    if spec.mbits == 1:
        m_keep_sub = (sub_val >> 12) & 0x1
        frac8_sub = (sub_val >> 4) & 0xFF
        stk_sub = ((sub_val & 0xF) != 0) | sub_lost
    elif spec.mbits == 2:
        m_keep_sub = (sub_val >> 11) & 0x3
        frac8_sub = (sub_val >> 3) & 0xFF
        stk_sub = ((sub_val & 0x7) != 0) | sub_lost
    else:
        m_keep_sub = (sub_val >> 10) & 0x7
        frac8_sub = (sub_val >> 2) & 0xFF
        stk_sub = ((sub_val & 0x3) != 0) | sub_lost

    is_deep_under = (e_fp32 == 0) | (sh >= 13)
    floor_sub = torch.where(is_deep_under, torch.zeros_like(m_keep_sub), m_keep_sub)
    frac8_sub = torch.where(is_deep_under, torch.zeros_like(frac8_sub), frac8_sub)
    stk_sub = torch.where(is_deep_under, torch.ones_like(stk_sub), stk_sub)
    lsb_sub = torch.where(is_deep_under, torch.zeros_like(m_keep_sub), m_keep_sub & 1)

    is_norm = (e_fp32 != 0) & (e_tgt >= 1)
    floor_code = torch.where(is_norm, floor_norm, floor_sub)
    frac8 = torch.where(is_norm, frac8_norm, frac8_sub)
    sticky = torch.where(is_norm, stk_norm, stk_sub)
    lsb = torch.where(is_norm, lsb_norm, lsb_sub)

    # Rounding decision
    if sr_en:
        if rand8 is None:
            r8 = torch.randint(0, 256, frac8.shape, device=xf.device, dtype=torch.int32)
        else:
            r8 = (rand8.to(device=xf.device, dtype=torch.int32).reshape(-1, 32) & 0xFF)
        round_up = ((frac8 > r8) | ((frac8 == r8) & sticky)).to(torch.int32)
    else:
        g = (frac8 >> 7) & 1
        r_or_s = ((frac8 & 0x7F) != 0) | sticky
        round_up = ((g != 0) & (r_or_s | (lsb != 0))).to(torch.int32)

    cand_code = floor_code + round_up
    mag_final = torch.clamp(cand_code, max=spec.max_mag_code)
    code = (s << sign_shift) | mag_final

    # Special cases: Overflow, exact zero, Inf, NaN
    is_overflow = (e_fp32 != 0) & (e_fp32 != 0xFF) & (e_tgt > spec.emax_biased)
    is_zero = (e_fp32 == 0) & (m_fp32 == 0)
    is_inf = (e_fp32 == 0xFF) & (m_fp32 == 0)
    is_nan = (e_fp32 == 0xFF) & (m_fp32 != 0)

    max_code = (s << sign_shift) | spec.max_mag_code
    code = torch.where(is_overflow, max_code, code)
    code = torch.where(is_zero, s << sign_shift, code)

    if fmt == Cm1Fmt.FMT_MXFP8_E5M2:
        inf_code = (s << 7) | 0x7C
        nan_code = (s << 7) | 0x7D
    elif fmt == Cm1Fmt.FMT_MXFP8_E4M3:
        inf_code = max_code
        nan_code = (s << 7) | 0x7F
    else:
        inf_code = max_code
        nan_code = max_code

    code = torch.where(is_inf, inf_code, code)
    code = torch.where(is_nan, nan_code, code)

    out_scale_shape = orig_shape[:-1] + (1,)
    return scale_e8m0.reshape(out_scale_shape), code.reshape(orig_shape)


def decode_mx_codes_to_sig_exp(
    codes: torch.Tensor, fmt: Cm1Fmt
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Vectorized exact decode of OCP MX codes into Q1.3 4-bit significand + unbiased exp,
    matching `decode_mx_elem` in `verif/golden/bit_exact_ops.py` bit-for-bit.
    Returns: (sign, sig4, exp_unb, is_zero, is_inf, is_nan)
    """
    fmt = Cm1Fmt(fmt)
    c = codes.to(torch.int32)
    false_t = torch.zeros_like(c, dtype=torch.bool)

    if fmt == Cm1Fmt.FMT_MXFP4_E2M1:
        b = c & 0xF
        s = (b >> 3) & 1
        e = (b >> 1) & 0x3
        m = b & 0x1
        is_zero = (e == 0) & (m == 0)
        sig4 = torch.where(is_zero, torch.zeros_like(b), ((e != 0).to(torch.int32) << 3) | (m << 2))
        exp_unb = torch.where(e == 0, torch.zeros_like(b), e - 1)
        return s, sig4, exp_unb, is_zero, false_t, false_t

    if fmt == Cm1Fmt.FMT_MXFP6_E3M2:
        b = c & 0x3F
        s = (b >> 5) & 1
        e = (b >> 2) & 0x7
        m = b & 0x3
        is_zero = (e == 0) & (m == 0)
        sig4 = torch.where(is_zero, torch.zeros_like(b), ((e != 0).to(torch.int32) << 3) | (m << 1))
        exp_unb = torch.where(e == 0, torch.full_like(b, -2), e - 3)
        return s, sig4, exp_unb, is_zero, false_t, false_t

    if fmt == Cm1Fmt.FMT_MXFP6_E2M3:
        b = c & 0x3F
        s = (b >> 5) & 1
        e = (b >> 3) & 0x3
        m = b & 0x7
        is_zero = (e == 0) & (m == 0)
        sig4 = torch.where(is_zero, torch.zeros_like(b), ((e != 0).to(torch.int32) << 3) | m)
        exp_unb = torch.where(e == 0, torch.zeros_like(b), e - 1)
        return s, sig4, exp_unb, is_zero, false_t, false_t

    if fmt == Cm1Fmt.FMT_MXFP8_E4M3:
        b = c & 0xFF
        s = (b >> 7) & 1
        e = (b >> 3) & 0xF
        m = b & 0x7
        is_nan = (e == 0xF) & (m == 0x7)
        is_zero = (e == 0) & (m == 0)
        sig4 = torch.where(
            is_zero | is_nan, torch.zeros_like(b), ((e != 0).to(torch.int32) << 3) | m
        )
        exp_unb = torch.where(e == 0, torch.full_like(b, -6), e - 7)
        return s, sig4, exp_unb, is_zero, false_t, is_nan

    if fmt == Cm1Fmt.FMT_MXFP8_E5M2:
        b = c & 0xFF
        s = (b >> 7) & 1
        e = (b >> 2) & 0x1F
        m = b & 0x3
        is_inf = (e == 0x1F) & (m == 0)
        is_nan = (e == 0x1F) & (m != 0)
        is_zero = (e == 0) & (m == 0)
        sig4 = torch.where(
            is_zero | is_inf | is_nan,
            torch.zeros_like(b),
            ((e != 0).to(torch.int32) << 3) | (m << 1),
        )
        exp_unb = torch.where(e == 0, torch.full_like(b, -14), e - 15)
        return s, sig4, exp_unb, is_zero, is_inf, is_nan

    raise ValueError(f"Unsupported MX format: {fmt}")


def mx_bdpu_csa_block_dot_torch(
    a_codes: torch.Tensor,
    b_codes: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    fmt: Cm1Fmt,
    sp24_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Bit-exact vectorized PyTorch port of `mx_bdpu_lane.sv`'s 36-bit max-exponent-aligned
    signed CSA superaccumulator (0 ULP mismatch vs `mx_bdpu_lane_dot_bits`!).

    Runs in exact int64 on CPU (for bit-exact hardware verification & parity tests).
    Args:
      a_codes, b_codes: `[N, 32]` int32 codes (or `[N, 16]` BF16 codes when fmt==FMT_BF16)
      scale_a, scale_b: `[N]` or `[N, 1]` int32 E8M0 scales
      fmt: Cm1Fmt (MXFP4/6/8/W4A8)
      sp24_mask: optional `[N, 32]` bool mask (True = active lane)
    Returns:
      dot_fp32: `[N]` float32 exact block dot product
      csa_sum_s36: `[N]` int64 exact 36-bit signed CSA sum
      e_max: `[N]` int64 exact max product exponent
    """
    fmt = Cm1Fmt(fmt)
    assert fmt != Cm1Fmt.FMT_BF16, "Use MX formats (MXFP4/6/8/W4A8) for 32-lane CSA dot"
    fmt_a = Cm1Fmt.FMT_MXFP8_E4M3 if fmt == Cm1Fmt.FMT_W4A8 else fmt
    fmt_b = Cm1Fmt.FMT_MXFP4_E2M1 if fmt == Cm1Fmt.FMT_W4A8 else fmt

    a_c = a_codes.to(device="cpu", dtype=torch.int32).reshape(-1, 32)
    b_c = b_codes.to(device="cpu", dtype=torch.int32).reshape(-1, 32)
    sa_e = (scale_a.to(device="cpu", dtype=torch.int64).reshape(-1) & 0xFF)
    sb_e = (scale_b.to(device="cpu", dtype=torch.int64).reshape(-1) & 0xFF)

    sa, siga, ea, za, infa, nana = decode_mx_codes_to_sig_exp(a_c, fmt_a)
    sb, sigb, eb, zb, infb, nanb = decode_mx_codes_to_sig_exp(b_c, fmt_b)

    active = (
        sp24_mask.to(device="cpu", dtype=torch.bool).reshape(-1, 32)
        if sp24_mask is not None
        else torch.ones_like(za, dtype=torch.bool)
    )
    ps = (sa ^ sb).to(torch.int64)
    prod_nz = active & (~za) & (~zb) & (~nana) & (~nanb) & (~infa) & (~infb)

    prod8 = siga.to(torch.int64) * sigb.to(torch.int64)
    prods_16 = torch.where(prod_nz, prod8 << 8, torch.zeros_like(prod8))
    prod_exps = torch.where(
        prod_nz, ea.to(torch.int64) + eb.to(torch.int64), torch.full_like(prod8, -512)
    )

    any_nz = prod_nz.any(dim=-1)
    e_max_raw = prod_exps.amax(dim=-1)
    e_max = torch.where(any_nz, e_max_raw, torch.zeros_like(e_max_raw))

    delta = e_max.unsqueeze(-1) - prod_exps
    delta_safe = torch.clamp(delta, min=0, max=29)
    mag29 = torch.where(
        prod_nz & (delta < 29),
        (prods_16 << 13) >> delta_safe,
        torch.zeros_like(prods_16),
    )
    terms = torch.where(ps != 0, -mag29, mag29)
    csa_sum = terms.sum(dim=-1)

    # Exact float32 conversion from (csa_sum * 2^(e_max - 27 + scale_exp)) via IEEE float64->float32
    # Wait: csa_sum has at most 35 significant bits, so float64 represents csa_sum * 2^exp with 0 rounding error,
    # and casting to float32 executes exact IEEE-754 RTNE!
    scale_exp = sa_e + sb_e - 254
    total_exp = (e_max - 27 + scale_exp).numpy()
    csa_np = csa_sum.numpy().astype(np.float64)
    # Handle exact NaN/Inf flags identical to RTL
    elem_nan = active & (nana | nanb | (infa & zb) | (infb & za))
    elem_inf = active & (~elem_nan) & (infa | infb)
    any_nan = ((sa_e == 0xFF) | (sb_e == 0xFF) | elem_nan.any(dim=-1)).numpy()
    any_pos_inf = (elem_inf & (ps == 0)).any(dim=-1).numpy()
    any_neg_inf = (elem_inf & (ps != 0)).any(dim=-1).numpy()

    with np.errstate(over="ignore", under="ignore"):
        val64 = np.ldexp(csa_np, total_exp.astype(np.int32))
        dot32 = val64.astype(np.float32)

    dot32 = np.where(any_pos_inf, np.float32(np.inf), dot32)
    dot32 = np.where(any_neg_inf, np.float32(-np.inf), dot32)
    dot32 = np.where(any_nan | (any_pos_inf & any_neg_inf), np.float32(np.nan), dot32)
    return torch.from_numpy(dot32), csa_sum, e_max


def mx_quantize_dequantize_fast_mps(
    x: torch.Tensor,
    fmt: Cm1Fmt,
    sr_en: bool = False,
    seed: int = 0,
    step_counter: int = 0,
    rand8: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    High-throughput GPU-vectorized OCP MX block-32 quantize-dequantize for M5 Max MPS.
    Strictly float32/int32 (zero float64). Matches `sr_philox.sv` E8M0 shared scale,
    exact grid levels, RTNE, and 8-bit Philox Stochastic Rounding!
    """
    fmt = Cm1Fmt(fmt)
    if fmt == Cm1Fmt.FMT_BF16:
        return x.to(torch.bfloat16).to(torch.float32)

    orig_shape = x.shape
    assert orig_shape[-1] % 32 == 0, f"Last dim {orig_shape[-1]} must be multiple of 32"
    xf = x.to(torch.float32).reshape(-1, 32)
    _, mbits, _, emax_unb, _, max_val, min_norm_exp, _, _ = _FORMAT_PARAMS[fmt]

    abs_x = xf.abs()
    max_abs = abs_x.amax(dim=-1, keepdim=True)
    # Match extract_block_e8m0_scale: floor(log2(max_abs)) - emax_unb clamped to [-127, 127]
    max_exp = torch.floor(torch.log2(torch.clamp(max_abs, min=2.0 ** -126)))
    scale_exp = torch.clamp(max_exp - float(emax_unb), min=-127.0, max=127.0)
    scale_exp = torch.where(max_abs == 0.0, torch.zeros_like(scale_exp), scale_exp)
    scale = torch.exp2(scale_exp)

    scaled = xf / scale
    sgn = torch.sign(scaled)
    mag = torch.clamp(scaled.abs(), max=max_val)

    e = torch.floor(torch.log2(torch.clamp(mag, min=2.0 ** -126)))
    e_eff = torch.clamp(e, min=float(min_norm_exp))
    step = torch.exp2(e_eff - float(mbits))
    q_steps = mag / step

    if sr_en:
        if rand8 is not None:
            r8 = rand8.to(device=xf.device, dtype=torch.float32).reshape(-1, 32)
        else:
            r8 = philox_rand8_torch(q_steps.shape, seed, step_counter, xf.device).to(
                torch.float32
            )
        # Matches `round_up = (frac8 > r8) | ((frac8 == r8) & sticky)` with 8-bit resolution
        q_floor = torch.floor(q_steps)
        frac = q_steps - q_floor
        round_up = (frac * 256.0 > (r8 + 1e-6)).to(torch.float32)
        q_int = q_floor + round_up
    else:
        q_int = torch.round(q_steps)

    q_mag = torch.clamp(q_int * step, max=max_val)
    out = torch.where(xf == 0.0, torch.zeros_like(xf), sgn * q_mag) * scale
    return out.reshape(orig_shape)


# -----------------------------------------------------------------------------
# 3. Hopper WGMMA 14-Bit Truncated FP8 Accumulation Emulator (MPS-Vectorized)
# -----------------------------------------------------------------------------

def _trunc_14b_rtz(t: torch.Tensor, mant_bits: int = 13) -> torch.Tensor:
    """Round-toward-zero truncation to (1 + mant_bits)-bit significand (FP22 / Hopper WGMMA)."""
    mag = t.abs()
    e = torch.floor(torch.log2(torch.clamp(mag, min=2.0 ** -126)))
    step = torch.exp2(e - float(mant_bits))
    return torch.where(mag == 0.0, torch.zeros_like(t), torch.trunc(t / step) * step)


def _quantize_hopper_per_tensor_fp8(x: torch.Tensor, fmt: Cm1Fmt) -> torch.Tensor:
    """
    Authentic NVIDIA Hopper H100 per-tensor FP8 E4M3/E5M2 quantization (H100 lacks
    hardware OCP MX k=32 microscaling, so a single per-tensor scale governs the whole tile).
    """
    xf = x.to(torch.float32)
    _, mbits, _, _, _, max_val, min_norm_exp, _, _ = _FORMAT_PARAMS[Cm1Fmt(fmt)]
    amax = xf.abs().amax()
    scale = torch.clamp(amax / max_val, min=2.0 ** -126)
    scaled = xf / scale
    sgn = torch.sign(scaled)
    mag = torch.clamp(scaled.abs(), max=max_val)
    e = torch.floor(torch.log2(torch.clamp(mag, min=2.0 ** -126)))
    e_eff = torch.clamp(e, min=float(min_norm_exp))
    step = torch.exp2(e_eff - float(mbits))
    q_mag = torch.clamp(torch.round(mag / step) * step, max=max_val)
    return torch.where(xf == 0.0, torch.zeros_like(xf), sgn * q_mag) * scale


def hopper_14b_matmul_torch(
    a: torch.Tensor,
    b: torch.Tensor,
    fmt_a: Cm1Fmt = Cm1Fmt.FMT_MXFP8_E4M3,
    fmt_b: Cm1Fmt = Cm1Fmt.FMT_MXFP8_E4M3,
    group_k: int = 32,
    mant_bits: int = 13,
    promote_every_groups: int = 16,
) -> torch.Tensor:
    """
    GPU-vectorized Hopper H100 WGMMA FP8 14-bit RTZ accumulation matmul (`A @ B^T`).
    Simulates Hopper's internal 14-bit fixed-point WGMMA accumulator (1 implicit + 13 mantissa
    bits, round-toward-zero) across K-tiles before FP32 promotion, plus authentic Hopper
    per-tensor FP8 E4M3/E5M2 quantization (H100 lacks hardware OCP MX k=32 microscaling).
    Uses adaptive K-chunking (128-element WGMMA macro-tiles for large K, 32 for small K)
    to saturate all 40 Apple M5 Max MPS cores with minimal kernel-launch overhead.
    """
    af = _quantize_hopper_per_tensor_fp8(a, fmt_a)
    bf = _quantize_hopper_per_tensor_fp8(b, fmt_b)
    orig_prefix = af.shape[:-1]
    K = af.shape[-1]
    N = bf.shape[0]
    assert K % group_k == 0

    a2d = af.reshape(-1, K)
    M = a2d.shape[0]

    # Use 128-element WGMMA macro-tiles (matching DeepSeek-V3's 4x32 WGMMA tile) when K>=256
    tile_k = 128 if (K >= 256 and K % 128 == 0) else group_k
    n_tiles = K // tile_k
    promote_tiles = max(1, (promote_every_groups * group_k) // tile_k)

    acc_fp32 = torch.zeros((M, N), device=af.device, dtype=torch.float32)
    wgmma_acc = torch.zeros((M, N), device=af.device, dtype=torch.float32)
    t_in_blk = 0
    for t in range(n_tiles):
        s = t * tile_k
        blk = torch.matmul(a2d[:, s : s + tile_k], bf[:, s : s + tile_k].t())
        blk_t = _trunc_14b_rtz(blk, mant_bits=mant_bits)
        wgmma_acc = _trunc_14b_rtz(wgmma_acc + blk_t, mant_bits=mant_bits)
        t_in_blk += 1
        if t_in_blk == promote_tiles or (t + 1) == n_tiles:
            acc_fp32 = acc_fp32 + wgmma_acc
            wgmma_acc.zero_()
            t_in_blk = 0

    return acc_fp32.reshape(*orig_prefix, N)


# -----------------------------------------------------------------------------
# 4. Unified `Cm1MxLinear` Autograd Layer for Charter H2 Training Ablations
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class Cm1LinearConfig:
    regime_name: str
    precision_mode: str
    fwd_act_fmt: Cm1Fmt
    fwd_wt_fmt: Cm1Fmt
    bwd_grad_fmt: Cm1Fmt
    bwd_wt_fmt: Cm1Fmt
    bwd_act_fmt: Cm1Fmt
    fwht_on: bool
    sr_on: bool
    acc_bits: int  # 32 (BF16/FP32), 14 (Hopper WGMMA RTZ), 36 (Chongming-1 CSA + FP32)
    hopper_promote_groups: int = 8  # Hopper standard WGMMA K-loop before FP32 promotion


REGIME_CONFIGS: dict[str, Cm1LinearConfig] = {
    "bf16_baseline": Cm1LinearConfig(
        regime_name="bf16_baseline",
        precision_mode="BF16",
        fwd_act_fmt=Cm1Fmt.FMT_BF16,
        fwd_wt_fmt=Cm1Fmt.FMT_BF16,
        bwd_grad_fmt=Cm1Fmt.FMT_BF16,
        bwd_wt_fmt=Cm1Fmt.FMT_BF16,
        bwd_act_fmt=Cm1Fmt.FMT_BF16,
        fwht_on=False,
        sr_on=False,
        acc_bits=32,
    ),
    "hopper_fp8_14b_trunc": Cm1LinearConfig(
        regime_name="hopper_fp8_14b_trunc",
        precision_mode="FP8_E4M3_E5M2",
        fwd_act_fmt=Cm1Fmt.FMT_MXFP8_E4M3,
        fwd_wt_fmt=Cm1Fmt.FMT_MXFP8_E4M3,
        bwd_grad_fmt=Cm1Fmt.FMT_MXFP8_E5M2,
        bwd_wt_fmt=Cm1Fmt.FMT_MXFP8_E4M3,
        bwd_act_fmt=Cm1Fmt.FMT_MXFP8_E4M3,
        fwht_on=False,
        sr_on=False,
        acc_bits=14,
        hopper_promote_groups=16,  # Full K=512+ WGMMA accumulation without DeepSeek-V3 workaround
    ),
    "naive_mxfp4_no_fwht_no_sr": Cm1LinearConfig(
        regime_name="naive_mxfp4_no_fwht_no_sr",
        precision_mode="MXFP4_E2M1",
        fwd_act_fmt=Cm1Fmt.FMT_MXFP4_E2M1,
        fwd_wt_fmt=Cm1Fmt.FMT_MXFP4_E2M1,
        bwd_grad_fmt=Cm1Fmt.FMT_MXFP4_E2M1,
        bwd_wt_fmt=Cm1Fmt.FMT_MXFP4_E2M1,
        bwd_act_fmt=Cm1Fmt.FMT_MXFP4_E2M1,
        fwht_on=False,
        sr_on=False,
        acc_bits=36,
    ),
    "cm1_mxfp4_fwht_sr_36bcsa": Cm1LinearConfig(
        regime_name="cm1_mxfp4_fwht_sr_36bcsa",
        precision_mode="MXFP4_E2M1",
        fwd_act_fmt=Cm1Fmt.FMT_MXFP4_E2M1,
        fwd_wt_fmt=Cm1Fmt.FMT_MXFP4_E2M1,
        bwd_grad_fmt=Cm1Fmt.FMT_MXFP4_E2M1,
        bwd_wt_fmt=Cm1Fmt.FMT_MXFP4_E2M1,
        bwd_act_fmt=Cm1Fmt.FMT_MXFP4_E2M1,
        fwht_on=True,
        sr_on=True,
        acc_bits=36,
    ),
    "cm1_hybrid_mxfp4fwd_mxfp6bwd": Cm1LinearConfig(
        regime_name="cm1_hybrid_mxfp4fwd_mxfp6bwd",
        precision_mode="MXFP4_FWD_MXFP6_BWD",
        fwd_act_fmt=Cm1Fmt.FMT_MXFP4_E2M1,
        fwd_wt_fmt=Cm1Fmt.FMT_MXFP4_E2M1,
        bwd_grad_fmt=Cm1Fmt.FMT_MXFP6_E3M2,
        bwd_wt_fmt=Cm1Fmt.FMT_MXFP6_E3M2,
        bwd_act_fmt=Cm1Fmt.FMT_MXFP6_E3M2,
        fwht_on=True,
        sr_on=True,
        acc_bits=36,
    ),
    "cm1_mxfp8_fwht_36bcsa": Cm1LinearConfig(
        regime_name="cm1_mxfp8_fwht_36bcsa",
        precision_mode="MXFP8_E4M3_E5M2",
        fwd_act_fmt=Cm1Fmt.FMT_MXFP8_E4M3,
        fwd_wt_fmt=Cm1Fmt.FMT_MXFP8_E4M3,
        bwd_grad_fmt=Cm1Fmt.FMT_MXFP8_E5M2,
        bwd_wt_fmt=Cm1Fmt.FMT_MXFP8_E4M3,
        bwd_act_fmt=Cm1Fmt.FMT_MXFP8_E4M3,
        fwht_on=True,
        sr_on=True,
        acc_bits=36,
    ),
}


def _matmul_regime(
    a: torch.Tensor,
    b: torch.Tensor,
    fmt_a: Cm1Fmt,
    fmt_b: Cm1Fmt,
    fwht_on: bool,
    sr_a: bool,
    sr_b: bool,
    acc_bits: int,
    sign_vec: Optional[torch.Tensor],
    seed: int,
    step_counter: int,
    hopper_promote_groups: int,
) -> torch.Tensor:
    """
    Compute `a @ b^T` under the specified Chongming-1 or baseline hardware arithmetic regime.
    Contraction dimension is `a.shape[-1] == b.shape[-1]` (multiple of 32).
    """
    if acc_bits == 14:
        return hopper_14b_matmul_torch(
            a,
            b,
            fmt_a=fmt_a,
            fmt_b=fmt_b,
            group_k=MX_BLOCK_K,
            mant_bits=13,
            promote_every_groups=hopper_promote_groups,
        )

    a_in = fwht32_rotate_torch(a, sign_vec) if fwht_on else a
    b_in = fwht32_rotate_torch(b, sign_vec) if fwht_on else b

    qa = mx_quantize_dequantize_fast_mps(
        a_in, fmt_a, sr_en=sr_a, seed=seed, step_counter=step_counter
    )
    qb = mx_quantize_dequantize_fast_mps(
        b_in, fmt_b, sr_en=sr_b, seed=seed ^ 0x5A5A5A5A, step_counter=step_counter
    )
    return torch.matmul(qa, qb.t())


class _Cm1MxLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        cfg: Cm1LinearConfig,
        sign_fwd: torch.Tensor,
        sign_dx: torch.Tensor,
        sign_dw: torch.Tensor,
        seed: int,
        step_counter: int,
    ) -> torch.Tensor:
        ctx.cfg = cfg
        ctx.seed = seed
        ctx.step_counter = step_counter
        ctx.has_bias = bias is not None
        ctx.save_for_backward(x, weight, sign_dx, sign_dw)

        x2d = x.reshape(-1, x.shape[-1])
        y2d = _matmul_regime(
            x2d,
            weight,
            fmt_a=cfg.fwd_act_fmt,
            fmt_b=cfg.fwd_wt_fmt,
            fwht_on=cfg.fwht_on,
            sr_a=False,
            sr_b=False,
            acc_bits=cfg.acc_bits,
            sign_vec=sign_fwd,
            seed=seed,
            step_counter=step_counter,
            hopper_promote_groups=cfg.hopper_promote_groups,
        )
        if bias is not None:
            y2d = y2d + bias.to(torch.float32)
        return y2d.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, sign_dx, sign_dw = ctx.saved_tensors
        cfg: Cm1LinearConfig = ctx.cfg
        seed: int = ctx.seed
        step_counter: int = ctx.step_counter

        dy2d = grad_out.contiguous().to(torch.float32).reshape(-1, grad_out.shape[-1])
        x2d = x.contiguous().to(torch.float32).reshape(-1, x.shape[-1])

        # dX = dY @ W  (contraction along N = weight.shape[0], multiple of 32)
        wt_t = weight.t().contiguous()  # [K, N]
        dx2d = _matmul_regime(
            dy2d,
            wt_t,
            fmt_a=cfg.bwd_grad_fmt,
            fmt_b=cfg.bwd_wt_fmt,
            fwht_on=cfg.fwht_on and (weight.shape[0] % 32 == 0),
            sr_a=cfg.sr_on,
            sr_b=False,
            acc_bits=cfg.acc_bits,
            sign_vec=sign_dx,
            seed=seed + 17,
            step_counter=step_counter,
            hopper_promote_groups=cfg.hopper_promote_groups,
        )
        grad_x = dx2d.reshape(x.shape)

        # dW = dY^T @ X  (contraction along BT = dy2d.shape[0])
        dy_t = dy2d.t().contiguous()  # [N, BT]
        x_t = x2d.t().contiguous()  # [K, BT]
        bt_aligned = (dy_t.shape[-1] % 32) == 0
        if not bt_aligned:
            pad = 32 - (dy_t.shape[-1] % 32)
            dy_t = F.pad(dy_t, (0, pad))
            x_t = F.pad(x_t, (0, pad))

        grad_w = _matmul_regime(
            dy_t,
            x_t,
            fmt_a=cfg.bwd_grad_fmt,
            fmt_b=cfg.bwd_act_fmt,
            fwht_on=cfg.fwht_on,
            sr_a=cfg.sr_on,
            sr_b=False,
            acc_bits=cfg.acc_bits,
            sign_vec=sign_dw,
            seed=seed + 31,
            step_counter=step_counter,
            hopper_promote_groups=cfg.hopper_promote_groups,
        )

        grad_b = dy2d.sum(dim=0) if ctx.has_bias else None
        return grad_x, grad_w, grad_b, None, None, None, None, None, None


class Cm1MxLinear(nn.Module):
    """
    Chongming-1 `MX-BDPU` Linear layer with master FP32 weights, deterministic per-layer
    FWHT-32 random Rademacher sign vectors, OCP MX k=32 quantization, and Philox SR.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        cfg: Cm1LinearConfig,
        bias: bool = False,
        layer_seed: int = 20261213,
    ) -> None:
        super().__init__()
        assert in_features % 32 == 0, f"in_features ({in_features}) must be multiple of 32"
        assert out_features % 32 == 0, f"out_features ({out_features}) must be multiple of 32"
        self.in_features = in_features
        self.out_features = out_features
        self.cfg = cfg
        self.layer_seed = layer_seed
        self._step_counter = 0

        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

        # Deterministic Rademacher +/-1 sign vectors for FWHT-32 (D_s)
        rng = np.random.default_rng(layer_seed)
        s_fwd = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=32)
        s_dx = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=32)
        s_dw = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=32)
        self.register_buffer("sign_fwd", torch.from_numpy(s_fwd))
        self.register_buffer("sign_dx", torch.from_numpy(s_dx))
        self.register_buffer("sign_dw", torch.from_numpy(s_dw))

        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._step_counter += 1
        return _Cm1MxLinearFn.apply(
            x,
            self.weight,
            self.bias,
            self.cfg,
            self.sign_fwd,
            self.sign_dx,
            self.sign_dw,
            self.layer_seed,
            self._step_counter,
        )
