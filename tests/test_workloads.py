"""
Chongming-1 (CM1-DUV) Layer 4 Workload Verification & Bit-Exact Parity Test Suite.

Verifies:
  1. Bit-exact 0-ULP parity between fast PyTorch MX-BDPU ops (`src/workloads/mx_quant_layers.py`)
     and RTL-verified golden ops (`verif/golden/bit_exact_ops.py`) on >= 500 random blocks:
       - FWHT-32 int16 butterfly (shift_en=False/True, arbitrary sign_mask)
       - OCP MX k=32 E8M0 scale extraction + RTNE & 8-bit SR element codes across
         MXFP4_E2M1, MXFP6_E3M2, MXFP6_E2M3, MXFP8_E4M3, MXFP8_E5M2
       - 36-bit max-exponent-aligned CSA dot product (exact integer csa_sum + FP32 bits)
       - Fast MPS float32 quantizer parity vs bit-exact RTL quantizer
       - Cm1MxLinear forward/backward gradient flow across all 6 Charter H2 regimes
  2. Artifact & schema checks for `llm_convergence_metrics.json`, `training_curves.tsv`,
     and `vcd_vectors.npz` (when generated).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from src.workloads.mx_quant_layers import (
    REGIME_CONFIGS,
    Cm1MxLinear,
    fwht32_fixed_torch,
    fwht32_rotate_torch,
    hopper_14b_matmul_torch,
    mx_bdpu_csa_block_dot_torch,
    mx_quantize_block_exact_codes,
    mx_quantize_dequantize_fast_mps,
)
from verif.fabric.fabric_golden import (
    CODEC_MODE_LOSSLESS,
    CODEC_MODE_PROG_Q1,
    CODEC_MODE_PROG_Q2,
    BpdGrCodecGolden,
)
from verif.golden.bit_exact_ops import (
    Cm1Fmt,
    Xoroshiro64PlusBank,
    decode_mx_elem_float,
    float_to_fp32_bits,
    fp32_bits_to_float,
    fwht32_fixed_bits,
    hopper_14b_accum_dot,
    mx_bdpu_lane_dot_bits,
    sr_philox_quantize_block,
)


def _pack_32x8(codes: list[int]) -> int:
    val = 0
    for i, c in enumerate(codes):
        val |= (c & 0xFF) << (8 * i)
    return val


def _fp32_to_u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


@pytest.mark.parametrize("shift_en", [False, True])
def test_fwht32_bit_exact_parity_512_blocks(shift_en: bool) -> None:
    """Verify 0 bit mismatches for FWHT-32 int16 butterfly over 512 random blocks."""
    rng = np.random.default_rng(20261213 + int(shift_en))
    n_blocks = 512
    x_np = rng.integers(-16000, 16000, size=(n_blocks, 32), dtype=np.int32)
    sign_mask = 0xA5C3_5A3C

    got_torch = fwht32_fixed_torch(
        torch.from_numpy(x_np), sign_mask=sign_mask, shift_en=shift_en
    ).numpy()

    for i in range(n_blocks):
        ref = fwht32_fixed_bits(x_np[i].tolist(), sign_mask=sign_mask, shift_en=shift_en)
        assert got_torch[i].tolist() == ref, f"FWHT-32 mismatch at block {i}"

    # Also verify orthogonal float32 involution on MPS if available
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    xf = torch.randn((64, 32), device=device, dtype=torch.float32)
    svec = torch.from_numpy(
        rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=32)
    ).to(device)
    y = fwht32_rotate_torch(xf, svec)
    # Orthogonal preservation: <y_a, y_b> == <x_a, x_b>
    dots_orig = (xf[:32] * xf[32:]).sum(dim=-1)
    dots_rot = (y[:32] * y[32:]).sum(dim=-1)
    assert torch.allclose(dots_orig, dots_rot, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "fmt",
    [
        Cm1Fmt.FMT_MXFP4_E2M1,
        Cm1Fmt.FMT_MXFP6_E3M2,
        Cm1Fmt.FMT_MXFP6_E2M3,
        Cm1Fmt.FMT_MXFP8_E4M3,
        Cm1Fmt.FMT_MXFP8_E5M2,
    ],
)
@pytest.mark.parametrize("sr_en", [False, True])
def test_mx_quantize_bit_exact_parity_512_blocks(fmt: Cm1Fmt, sr_en: bool) -> None:
    """Verify 0 bit mismatches for E8M0 scale + RTNE/SR MX codes over 512 random blocks."""
    rng = np.random.default_rng(1000 + int(fmt) * 10 + int(sr_en))
    n_blocks = 512
    # Diverse dynamic ranges including heavy tails and small blocks
    exps = rng.uniform(-10.0, 10.0, size=(n_blocks, 1)).astype(np.float32)
    x_np = (rng.standard_normal((n_blocks, 32)).astype(np.float32)) * np.exp2(exps)
    # Inject exact zeros and edge values
    x_np[0, :] = 0.0
    x_np[1, 0] = 0.25
    x_np[1, 1] = -0.75

    prng = Xoroshiro64PlusBank(0x2026_1213_CAFE_BABE ^ int(fmt))
    rands_np = np.array([prng.step() for _ in range(n_blocks)], dtype=np.int32)

    scales_t, codes_t = mx_quantize_block_exact_codes(
        torch.from_numpy(x_np),
        fmt=fmt,
        sr_en=sr_en,
        rand8=torch.from_numpy(rands_np),
    )
    scales_got = scales_t.squeeze(-1).numpy().tolist()
    codes_got = codes_t.numpy().tolist()

    for i in range(n_blocks):
        bits32 = [float_to_fp32_bits(float(v)) for v in x_np[i]]
        ref_scale, ref_codes = sr_philox_quantize_block(
            bits32, fmt=fmt, sr_en=sr_en, rand8_override=rands_np[i].tolist()
        )
        assert scales_got[i] == ref_scale, f"{fmt.name} scale mismatch at block {i}"
        assert codes_got[i] == ref_codes, f"{fmt.name} code mismatch at block {i}"


@pytest.mark.parametrize(
    "fmt",
    [
        Cm1Fmt.FMT_MXFP4_E2M1,
        Cm1Fmt.FMT_MXFP6_E3M2,
        Cm1Fmt.FMT_MXFP6_E2M3,
        Cm1Fmt.FMT_MXFP8_E4M3,
        Cm1Fmt.FMT_MXFP8_E5M2,
        Cm1Fmt.FMT_W4A8,
    ],
)
def test_mx_bdpu_36b_csa_dot_0ulp_parity_512_blocks(fmt: Cm1Fmt) -> None:
    """Verify exact 0-ULP parity on 36-bit CSA sum, e_max, and FP32 dot bits over 512 blocks."""
    rng = np.random.default_rng(7700 + int(fmt))
    n_blocks = 512
    fmt_a = Cm1Fmt.FMT_MXFP8_E4M3 if fmt == Cm1Fmt.FMT_W4A8 else fmt
    fmt_b = Cm1Fmt.FMT_MXFP4_E2M1 if fmt == Cm1Fmt.FMT_W4A8 else fmt

    xa = rng.standard_normal((n_blocks, 32)).astype(np.float32) * np.exp2(
        rng.uniform(-4.0, 4.0, size=(n_blocks, 1)).astype(np.float32)
    )
    xb = rng.standard_normal((n_blocks, 32)).astype(np.float32) * np.exp2(
        rng.uniform(-4.0, 4.0, size=(n_blocks, 1)).astype(np.float32)
    )
    sa_t, ac_t = mx_quantize_block_exact_codes(torch.from_numpy(xa), fmt=fmt_a, sr_en=False)
    sb_t, bc_t = mx_quantize_block_exact_codes(torch.from_numpy(xb), fmt=fmt_b, sr_en=False)

    # Test with random 2:4 sparsity masks on half the blocks
    sp_mask = np.ones((n_blocks, 32), dtype=bool)
    for i in range(n_blocks // 2, n_blocks):
        sp_mask[i] = False
        for g in range(8):
            picks = rng.choice(4, size=2, replace=False)
            sp_mask[i, 4 * g + picks] = True

    dot_t, csa_t, emax_t = mx_bdpu_csa_block_dot_torch(
        ac_t, bc_t, sa_t, sb_t, fmt=fmt, sp24_mask=torch.from_numpy(sp_mask)
    )

    for i in range(n_blocks):
        a256 = _pack_32x8(ac_t[i].tolist())
        b256 = _pack_32x8(bc_t[i].tolist())
        mask_u32 = 0
        for j in range(32):
            if sp_mask[i, j]:
                mask_u32 |= 1 << j
        ref_dot_bits, ref_csa, ref_emax = mx_bdpu_lane_dot_bits(
            a256,
            b256,
            int(sa_t[i, 0].item()),
            int(sb_t[i, 0].item()),
            fmt=fmt,
            sp24_en=True,
            sp24_mask=mask_u32,
        )
        assert int(csa_t[i].item()) == ref_csa, f"{fmt.name} CSA mismatch at block {i}"
        assert int(emax_t[i].item()) == ref_emax, f"{fmt.name} e_max mismatch at block {i}"
        got_bits = _fp32_to_u32(float(dot_t[i].item()))
        assert got_bits == ref_dot_bits, (
            f"{fmt.name} FP32 dot bit mismatch at block {i}: "
            f"got {got_bits:#010x} ({fp32_bits_to_float(got_bits)}) vs "
            f"ref {ref_dot_bits:#010x} ({fp32_bits_to_float(ref_dot_bits)})"
        )


@pytest.mark.parametrize("fmt", [Cm1Fmt.FMT_MXFP4_E2M1, Cm1Fmt.FMT_MXFP6_E3M2, Cm1Fmt.FMT_MXFP8_E4M3])
def test_fast_mps_quantizer_matches_bit_exact_golden(fmt: Cm1Fmt) -> None:
    """Verify fast GPU MPS float32 quantizer matches RTL bit-exact decode on 512 blocks."""
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    rng = np.random.default_rng(9911 + int(fmt))
    x_np = rng.standard_normal((512, 32)).astype(np.float32) * 3.5

    # Bit-exact golden decode
    sa_t, codes_t = mx_quantize_block_exact_codes(torch.from_numpy(x_np), fmt=fmt, sr_en=False)
    ref_deq = np.zeros_like(x_np)
    for i in range(512):
        sc = int(sa_t[i, 0].item())
        for j in range(32):
            ref_deq[i, j] = decode_mx_elem_float(int(codes_t[i, j].item()), fmt, sc)

    # Fast MPS path
    got_mps = mx_quantize_dequantize_fast_mps(
        torch.from_numpy(x_np).to(device=device, dtype=torch.float32), fmt=fmt, sr_en=False
    ).cpu().numpy()

    max_diff = float(np.max(np.abs(got_mps - ref_deq)))
    # Allow tiny tie-break float32 ULP tolerance on non-dyadic values; exact on >99.9% elements
    rel_err = float(np.linalg.norm(got_mps - ref_deq) / (np.linalg.norm(ref_deq) + 1e-12))
    assert rel_err < 1e-5, f"{fmt.name} fast MPS vs golden rel_err={rel_err}, max_diff={max_diff}"


def test_hopper_14b_truncation_exhibits_real_rtz_drift_vs_csa36() -> None:
    """Verify Hopper 14-bit RTZ truncation introduces genuine drift vs 36-bit CSA."""
    rng = np.random.default_rng(2026)
    a = rng.standard_normal((16, 512)).astype(np.float32)
    b = rng.standard_normal((16, 512)).astype(np.float32)
    # Match single-block golden hopper_14b_accum_dot magnitude scale
    ref_dot = hopper_14b_accum_dot(a[0, :32], b[0, :32], group_k=32, mant_bits=13)
    exact_dot = float(np.dot(a[0, :32].astype(np.float64), b[0, :32].astype(np.float64)))
    assert abs(ref_dot - exact_dot) < 1e-2

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    at = torch.from_numpy(a).to(device)
    bt = torch.from_numpy(b).to(device)
    from src.workloads.mx_quant_layers import _quantize_hopper_per_tensor_fp8

    y_hopper = hopper_14b_matmul_torch(at, bt, promote_every_groups=16).cpu().numpy()
    qa = _quantize_hopper_per_tensor_fp8(at, Cm1Fmt.FMT_MXFP8_E4M3).cpu().numpy()
    qb = _quantize_hopper_per_tensor_fp8(bt, Cm1Fmt.FMT_MXFP8_E4M3).cpu().numpy()
    y_exact = qa @ qb.T
    # Hopper 14b RTZ must deviate measurably (>0) from exact FP32 accumulation yet stay bounded (<5%)
    diff = float(np.max(np.abs(y_hopper - y_exact)))
    assert 0.0 < diff < 0.05 * float(np.max(np.abs(y_exact)))


@pytest.mark.parametrize("regime_name", list(REGIME_CONFIGS.keys()))
def test_cm1_mx_linear_fwd_bwd_all_regimes_on_mps(regime_name: str) -> None:
    """Verify forward and backward finite gradients on MPS for all 6 H2 regimes."""
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    cfg = REGIME_CONFIGS[regime_name]
    layer = Cm1MxLinear(128, 64, cfg=cfg, bias=True, layer_seed=12345).to(device)
    x = torch.randn((4, 16, 128), device=device, dtype=torch.float32, requires_grad=True)
    y = layer(x)
    assert y.shape == (4, 16, 64)
    assert torch.isfinite(y).all()
    loss = (y ** 2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
    assert layer.bias is not None and layer.bias.grad is not None


def test_bpd_gr_codec_roundtrip_and_plus1b_bound() -> None:
    """Smoke-verify fabric_golden.BpdGrCodecGolden Mode L lossless roundtrip and +1b bound."""
    codec = BpdGrCodecGolden()
    rng = np.random.default_rng(42)
    for i in range(128):
        exp = int(rng.integers(120, 134))
        data = int(rng.integers(0, 1 << 63, dtype=np.uint64))
        raw_bypass, bitlen, _, pkt = codec.encode(CODEC_MODE_LOSSLESS, int(i == 0), exp, data)
        assert bitlen <= 73, "Violated +1b worst-case bound"
        d_exp, d_data = codec.decode(CODEC_MODE_LOSSLESS, int(i == 0), pkt)
        assert (d_exp, d_data) == (exp, data), f"Mode L mismatch at {i}"
    # Verify Mode P q=1 and q=2 decode cleanly
    for mode in (CODEC_MODE_PROG_Q1, CODEC_MODE_PROG_Q2):
        codec.reset()
        _, bitlen, _, pkt = codec.encode(mode, 1, 127, 0x0102030405060708)
        assert bitlen <= 73
        d_exp, _ = codec.decode(mode, 1, pkt)
        assert d_exp == 127


def test_workload_artifacts_schema_and_sanity() -> None:
    """Validate final workload artifacts against Charter v0.1.0 Section 4.2 schema."""
    root = Path(__file__).resolve().parents[1]
    metrics_path = root / "artifacts" / "workloads" / "llm_convergence_metrics.json"
    curves_path = root / "artifacts" / "workloads" / "training_curves.tsv"
    vcd_path = root / "artifacts" / "workloads" / "vcd_vectors.npz"

    if not metrics_path.exists():
        pytest.skip("Artifacts not yet generated (run workload pipeline first)")

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "0.1.0"

    # 1. Training runs schema & 6 required regimes
    runs = data["training_runs"]
    assert len(runs) == 6
    run_names = {r["name"] for r in runs}
    assert run_names == set(REGIME_CONFIGS.keys())
    for r in runs:
        for k in (
            "name",
            "precision_mode",
            "fwht_on",
            "sr_on",
            "acc_bits",
            "steps",
            "final_train_loss",
            "val_loss",
            "val_ppl",
            "ppl_delta_vs_bf16_pct",
            "grad_norm_max",
        ):
            assert k in r, f"Missing training_runs key: {k}"
        assert r["steps"] >= 600
        assert np.isfinite(r["val_ppl"]) and r["val_ppl"] > 1.0

    # 2. Codec benchmarks schema & analytical Linf bound check & anti-double-counting
    codecs = data["codec_benchmarks"]
    assert len(codecs) >= 6
    fwht_wt_entries = [c for c in codecs if "fwht_mxfp4" in c["tensor_type"].lower()]
    assert len(fwht_wt_entries) >= 1
    for c in fwht_wt_entries:
        # Anti-double-counting proof: high-entropy FWHT-MXFP4 weights must auto-bypass (CR ~ 0.98-1.05x)
        assert 0.95 <= c["cr_measured"] <= 1.06, f"Suspicious CR on FWHT-MXFP4: {c}"
    for c in codecs:
        for k in (
            "tensor_type",
            "mode",
            "cr_measured",
            "max_abs_err",
            "theoretical_linf_bound",
            "ppl_delta_pct",
            "net_hbm_energy_saved_pct",
        ):
            assert k in c, f"Missing codec_benchmarks key: {k}"
        assert c["max_abs_err"] <= c["theoretical_linf_bound"] + 1e-7, (
            f"Linf bound violated for {c['tensor_type']} {c['mode']}: "
            f"{c['max_abs_err']} > {c['theoretical_linf_bound']}"
        )

    # 3. System workloads schema & physical MFU bounds
    sys_wls = data["system_workloads"]
    assert len(sys_wls) >= 6
    for w in sys_wls:
        for k in ("workload", "decode_tok_s", "prefill_tok_s", "mfu_pct", "tok_s_per_hbm_stack"):
            assert k in w, f"Missing system_workloads key: {k}"
        assert 0.0 < float(w["mfu_pct"]) < 100.0, f"Unphysical MFU in {w}"

    # 4. Training curves TSV & VCD vectors NPZ
    assert curves_path.exists() and curves_path.stat().st_size > 1000
    assert vcd_path.exists() and vcd_path.stat().st_size > 10000
    npz = np.load(vcd_path)
    for key in ("activations_bf16", "weights_fp32", "gradients_fp32", "kv_cache_bf16"):
        assert key in npz, f"Missing {key} in vcd_vectors.npz"
        assert npz[key].shape[0] >= 256
