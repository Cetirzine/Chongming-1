"""
Chongming-1 (CM1-DUV) Layer 4 Real PyTorch MPS LLM Pre-Training Convergence & VCD Export.

Tests Charter v0.1.0 Hypothesis H2:
  Trains a real ~19.9M-parameter Llama-style Transformer LLM (RoPE + RMSNorm + SwiGLU + 4:1 GQA)
  on real English prose (WikiText-2-raw-v1, byte-level BPE vocab=4096, deterministic seed 20261213)
  on Apple M5 Max 40-core Metal 4 GPU (PyTorch MPS, strictly float32) across 6 honest regimes:
    1. bf16_baseline
    2. hopper_fp8_14b_trunc
    3. naive_mxfp4_no_fwht_no_sr
    4. cm1_mxfp4_fwht_sr_36bcsa
    5. cm1_hybrid_mxfp4fwd_mxfp6bwd
    6. cm1_mxfp8_fwht_36bcsa

Also exports:
  - `artifacts/workloads/training_curves.tsv` (full per-step train/val loss & grad norms)
  - `artifacts/workloads/training_results.json` (intermediate real H2 summary)
  - `artifacts/workloads/vcd_vectors.npz` (>=512 real activation, weight, gradient, KV-cache,
    SwiGLU, AdamW optimizer state, and FWHT-MXFP4 rotated weight vectors for gate-level VCD
    power in OpenSTA 3.2.0 and real tensor BPD-GR compression auditing)
  - `artifacts/workloads/bf16_baseline_ckpt.pt` (trained model weights for exact Mode P KV PPL audit)
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from src.workloads.mx_quant_layers import (
    REGIME_CONFIGS,
    Cm1LinearConfig,
    Cm1MxLinear,
    fwht32_rotate_torch,
    mx_quantize_block_exact_codes,
)
from verif.golden.bit_exact_ops import Cm1Fmt

ROOT_DIR = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = ROOT_DIR / "artifacts" / "workloads"
CORPUS_DIR = ARTIFACT_DIR / "corpus_cache"
GPU_LOCK_PATH = Path("/tmp/cm1_gpu_lease.lock")

WIKITEXT2_URLS = {
    "train": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet",
    "val": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/validation-00000-of-00001.parquet",
}
FALLBACK_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


# -----------------------------------------------------------------------------
# Global MPS GPU Mutual-Exclusion Advisory Lock
# -----------------------------------------------------------------------------

@contextlib.contextmanager
def acquire_gpu_lease(lock_path: Path = GPU_LOCK_PATH):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


# -----------------------------------------------------------------------------
# Real Open English Corpus & Deterministic BPE Tokenizer
# -----------------------------------------------------------------------------

def prepare_real_corpus(
    corpus_dir: Path = CORPUS_DIR,
    vocab_size: int = 4096,
) -> Tuple[np.ndarray, np.ndarray, str, Path]:
    """
    Download/load real WikiText-2-raw-v1 English Wikipedia corpus (fallback to TinyShakespeare
    if HF is unreachable; NEVER synthetic noise) and tokenize with deterministic byte-level BPE.
    """
    corpus_dir.mkdir(parents=True, exist_ok=True)
    train_txt = corpus_dir / "wikitext2_train.txt"
    val_txt = corpus_dir / "wikitext2_val.txt"
    tok_path = corpus_dir / f"bpe_tokenizer_{vocab_size}.json"
    train_ids_path = corpus_dir / f"train_tokens_{vocab_size}.npy"
    val_ids_path = corpus_dir / f"val_tokens_{vocab_size}.npy"
    meta_path = corpus_dir / "corpus_meta.json"

    if train_ids_path.exists() and val_ids_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return (
            np.load(train_ids_path),
            np.load(val_ids_path),
            meta["corpus_name"],
            tok_path,
        )

    corpus_name = "Salesforce/wikitext-2-raw-v1"
    if not (train_txt.exists() and val_txt.exists()):
        try:
            for split, url in WIKITEXT2_URLS.items():
                pq_path = corpus_dir / f"wikitext2_{split}.parquet"
                if not pq_path.exists():
                    urllib.request.urlretrieve(url, pq_path)
                df = pd.read_parquet(pq_path)
                text = "\n".join(t for t in df["text"].tolist() if isinstance(t, str) and t.strip())
                (train_txt if split == "train" else val_txt).write_text(text, encoding="utf-8")
        except Exception as exc:
            print(f"[corpus] WikiText-2 download failed ({exc}); falling back to TinyShakespeare.")
            corpus_name = "tinyshakespeare_public_domain"
            raw_path = corpus_dir / "tinyshakespeare.txt"
            if not raw_path.exists():
                urllib.request.urlretrieve(FALLBACK_SHAKESPEARE_URL, raw_path)
            full_text = raw_path.read_text(encoding="utf-8")
            cut = int(0.9 * len(full_text))
            train_txt.write_text(full_text[:cut], encoding="utf-8")
            val_txt.write_text(full_text[cut:], encoding="utf-8")

    # Train deterministic byte-level BPE tokenizer on train split
    if tok_path.exists():
        tokenizer = Tokenizer.from_file(str(tok_path))
    else:
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=["<|endoftext|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tokenizer.train([str(train_txt)], trainer)
        tokenizer.save(str(tok_path))

    train_text = train_txt.read_text(encoding="utf-8")
    val_text = val_txt.read_text(encoding="utf-8")
    train_ids = np.array(tokenizer.encode(train_text).ids, dtype=np.int32)
    val_ids = np.array(tokenizer.encode(val_text).ids, dtype=np.int32)

    np.save(train_ids_path, train_ids)
    np.save(val_ids_path, val_ids)
    meta_path.write_text(
        json.dumps(
            {
                "corpus_name": corpus_name,
                "vocab_size": vocab_size,
                "train_chars": len(train_text),
                "val_chars": len(val_text),
                "train_tokens": int(train_ids.size),
                "val_tokens": int(val_ids.size),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return train_ids, val_ids, corpus_name, tok_path


# -----------------------------------------------------------------------------
# Real Llama-Style Transformer (RoPE + RMSNorm + SwiGLU + GQA)
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class LlamaConfig:
    vocab_size: int = 4096
    d_model: int = 512
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 2  # 4:1 Grouped-Query Attention (GQA)
    d_ff: int = 1280     # SwiGLU hidden dim (multiple of 32)
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    rms_eps: float = 1e-5


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(norm + self.eps) * self.weight


def _precompute_rope(head_dim: int, max_seq_len: int, theta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    T = x.shape[2]
    c = cos[:T].unsqueeze(0).unsqueeze(0)
    s = sin[:T].unsqueeze(0).unsqueeze(0)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class LlamaAttention(nn.Module):
    def __init__(self, cfg: LlamaConfig, lin_cfg: Cm1LinearConfig, seed_base: int) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads

        self.wq = Cm1MxLinear(cfg.d_model, cfg.n_heads * self.head_dim, lin_cfg, layer_seed=seed_base + 1)
        self.wk = Cm1MxLinear(cfg.d_model, cfg.n_kv_heads * self.head_dim, lin_cfg, layer_seed=seed_base + 2)
        self.wv = Cm1MxLinear(cfg.d_model, cfg.n_kv_heads * self.head_dim, lin_cfg, layer_seed=seed_base + 3)
        self.wo = Cm1MxLinear(cfg.n_heads * self.head_dim, cfg.d_model, lin_cfg, layer_seed=seed_base + 4)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_transform: Optional[Any] = None,
        capture_dict: Optional[Dict[str, torch.Tensor]] = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if kv_transform is not None:
            k = kv_transform(k)
            v = kv_transform(v)

        if capture_dict is not None:
            capture_dict[f"kv_k_l{layer_idx}"] = k.detach().cpu()
            capture_dict[f"kv_v_l{layer_idx}"] = v.detach().cpu()

        if self.n_rep > 1:
            k_rep = k.repeat_interleave(self.n_rep, dim=1)
            v_rep = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_rep, v_rep = k, v

        out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.wo(out)


class LlamaSwiGLU(nn.Module):
    def __init__(self, cfg: LlamaConfig, lin_cfg: Cm1LinearConfig, seed_base: int) -> None:
        super().__init__()
        self.w_gate = Cm1MxLinear(cfg.d_model, cfg.d_ff, lin_cfg, layer_seed=seed_base + 5)
        self.w_up = Cm1MxLinear(cfg.d_model, cfg.d_ff, lin_cfg, layer_seed=seed_base + 6)
        self.w_down = Cm1MxLinear(cfg.d_ff, cfg.d_model, lin_cfg, layer_seed=seed_base + 7)

    def forward(
        self,
        x: torch.Tensor,
        capture_dict: Optional[Dict[str, torch.Tensor]] = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        h = F.silu(self.w_gate(x)) * self.w_up(x)
        if capture_dict is not None:
            capture_dict[f"swiglu_l{layer_idx}"] = h.detach().cpu()
        return self.w_down(h)


class LlamaBlock(nn.Module):
    def __init__(self, cfg: LlamaConfig, lin_cfg: Cm1LinearConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        seed_base = 20261213 + layer_idx * 100
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.attn = LlamaAttention(cfg, lin_cfg, seed_base)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.ffn = LlamaSwiGLU(cfg, lin_cfg, seed_base)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_transform: Optional[Any] = None,
        capture_dict: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        h_in = self.attn_norm(x)
        if capture_dict is not None:
            capture_dict[f"act_l{self.layer_idx}"] = h_in.detach().cpu()
        x = x + self.attn(h_in, cos, sin, kv_transform=kv_transform, capture_dict=capture_dict, layer_idx=self.layer_idx)
        x = x + self.ffn(self.ffn_norm(x), capture_dict=capture_dict, layer_idx=self.layer_idx)
        return x


class ChongmingLlamaLM(nn.Module):
    def __init__(self, cfg: LlamaConfig, lin_cfg: Cm1LinearConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.lin_cfg = lin_cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [LlamaBlock(cfg, lin_cfg, i) for i in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        cos, sin = _precompute_rope(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)

        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        # Residual projection scaling (1 / sqrt(2 * n_layers))
        res_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.wo.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=res_std)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_transform: Optional[Any] = None,
        capture_dict: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin, kv_transform=kv_transform, capture_dict=capture_dict)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return logits, loss


# -----------------------------------------------------------------------------
# Deterministic Batch Sampling & Evaluation
# -----------------------------------------------------------------------------

def sample_batch(
    tokens: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = tokens.size - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    x_np = np.stack([tokens[s : s + seq_len] for s in starts], axis=0)
    y_np = np.stack([tokens[s + 1 : s + 1 + seq_len] for s in starts], axis=0)
    return (
        torch.from_numpy(x_np).to(device=device, dtype=torch.long),
        torch.from_numpy(y_np).to(device=device, dtype=torch.long),
    )


@torch.no_grad()
def evaluate_val_loss(
    model: ChongmingLlamaLM,
    val_tokens: np.ndarray,
    batch_size: int,
    seq_len: int,
    n_batches: int,
    device: torch.device,
    kv_transform: Optional[Any] = None,
) -> float:
    model.eval()
    rng = np.random.default_rng(99991213)
    losses = []
    for _ in range(n_batches):
        xb, yb = sample_batch(val_tokens, batch_size, seq_len, rng, device)
        _, loss = model(xb, yb, kv_transform=kv_transform)
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


def _fp32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype(np.uint16)


def _sample_blocks_32(tensor_fp32: np.ndarray, n_blocks: int, rng: np.random.Generator) -> np.ndarray:
    flat = np.ascontiguousarray(tensor_fp32, dtype=np.float32).reshape(-1)
    usable = (flat.size // 32) * 32
    blocks = flat[:usable].reshape(-1, 32)
    idx = rng.choice(blocks.shape[0], size=min(n_blocks, blocks.shape[0]), replace=False)
    return np.ascontiguousarray(blocks[idx], dtype=np.float32)


def export_real_vcd_and_codec_tensors(
    bf16_model: ChongmingLlamaLM,
    bf16_opt: torch.optim.AdamW,
    val_tokens: np.ndarray,
    device: torch.device,
    out_npz_path: Path,
    n_blocks: int = 512,
) -> Dict[str, Any]:
    """
    Capture >=512 real k=32 tensor blocks directly from the trained Transformer (activations,
    SwiGLU sparse activations, weights, gradients, K/V caches, AdamW optimizer states, AND
    FWHT-32 rotated MXFP4 weights) for:
      - Layer 3 gate-level Verilator VCD switching power (`eng-eda-infra`)
      - Layer 4 BPD-GR bit-exact real tensor compression audit (`bench_bpd_gr_tensors.py`)
    """
    bf16_model.eval()
    rng_eval = np.random.default_rng(20261213)
    xb, yb = sample_batch(val_tokens, batch_size=8, seq_len=bf16_model.cfg.max_seq_len, rng=rng_eval, device=device)

    capture: Dict[str, torch.Tensor] = {}
    bf16_model.zero_grad(set_to_none=True)
    _, loss = bf16_model(xb, yb, capture_dict=capture)
    loss.backward()

    rng_s = np.random.default_rng(7772026)

    # Concatenate real layer activations, SwiGLU activations, KV caches, weights, gradients, optimizer states
    acts_all = np.concatenate([capture[f"act_l{i}"].numpy().reshape(-1, 32) for i in range(bf16_model.cfg.n_layers)], axis=0)
    swiglu_all = np.concatenate([capture[f"swiglu_l{i}"].numpy().reshape(-1, 32) for i in range(bf16_model.cfg.n_layers)], axis=0)
    kv_all = np.concatenate(
        [capture[f"kv_k_l{i}"].numpy().reshape(-1, 32) for i in range(bf16_model.cfg.n_layers)]
        + [capture[f"kv_v_l{i}"].numpy().reshape(-1, 32) for i in range(bf16_model.cfg.n_layers)],
        axis=0,
    )

    wt_list = []
    grad_list = []
    opt_m_list = []
    opt_v_list = []
    rot_wt_list = []
    for blk in bf16_model.blocks:
        for lin in (blk.attn.wq, blk.attn.wk, blk.attn.wv, blk.attn.wo, blk.ffn.w_gate, blk.ffn.w_up, blk.ffn.w_down):
            w_cpu = lin.weight.detach().cpu()
            wt_list.append(w_cpu.numpy().reshape(-1, 32))
            if lin.weight.grad is not None:
                grad_list.append(lin.weight.grad.detach().cpu().numpy().reshape(-1, 32))
            # FWHT-32 rotated weight blocks (exact hardware rotation)
            w_rot = fwht32_rotate_torch(w_cpu, lin.sign_fwd.detach().cpu()).numpy().reshape(-1, 32)
            rot_wt_list.append(w_rot)
            st = bf16_opt.state.get(lin.weight, {})
            if "exp_avg" in st:
                opt_m_list.append(st["exp_avg"].detach().cpu().numpy().reshape(-1, 32))
            if "exp_avg_sq" in st:
                opt_v_list.append(st["exp_avg_sq"].detach().cpu().numpy().reshape(-1, 32))

    acts_blk = _sample_blocks_32(acts_all, n_blocks, rng_s)
    swiglu_blk = _sample_blocks_32(swiglu_all, n_blocks, rng_s)
    kv_blk = _sample_blocks_32(kv_all, n_blocks, rng_s)
    wt_blk = _sample_blocks_32(np.concatenate(wt_list, axis=0), n_blocks, rng_s)
    grad_blk = _sample_blocks_32(np.concatenate(grad_list, axis=0), n_blocks, rng_s)
    rot_wt_blk = _sample_blocks_32(np.concatenate(rot_wt_list, axis=0), n_blocks, rng_s)
    opt_blk = _sample_blocks_32(
        np.concatenate(opt_m_list + opt_v_list, axis=0), n_blocks, rng_s
    )

    # Bit-exact OCP MX codes & E8M0 scales for VCD hardware vector driving + codec audit
    act_s4, act_c4 = mx_quantize_block_exact_codes(torch.from_numpy(acts_blk), Cm1Fmt.FMT_MXFP4_E2M1, sr_en=False)
    wt_s4, wt_c4 = mx_quantize_block_exact_codes(torch.from_numpy(wt_blk), Cm1Fmt.FMT_MXFP4_E2M1, sr_en=False)
    rot_s4, rot_c4 = mx_quantize_block_exact_codes(torch.from_numpy(rot_wt_blk), Cm1Fmt.FMT_MXFP4_E2M1, sr_en=False)
    kv_s8, kv_c8 = mx_quantize_block_exact_codes(torch.from_numpy(kv_blk), Cm1Fmt.FMT_MXFP8_E4M3, sr_en=False)
    act_s8, act_c8 = mx_quantize_block_exact_codes(torch.from_numpy(acts_blk), Cm1Fmt.FMT_MXFP8_E4M3, sr_en=False)

    np.savez_compressed(
        out_npz_path,
        activations_fp32=acts_blk,
        activations_bf16=_fp32_to_bf16_u16(acts_blk),
        activations_mxfp4_codes=act_c4.numpy().astype(np.uint8),
        activations_mxfp4_scales=act_s4.squeeze(-1).numpy().astype(np.uint8),
        activations_mxfp8_codes=act_c8.numpy().astype(np.uint8),
        activations_mxfp8_scales=act_s8.squeeze(-1).numpy().astype(np.uint8),
        swiglu_acts_fp32=swiglu_blk,
        swiglu_acts_bf16=_fp32_to_bf16_u16(swiglu_blk),
        weights_fp32=wt_blk,
        weights_bf16=_fp32_to_bf16_u16(wt_blk),
        weights_mxfp4_codes=wt_c4.numpy().astype(np.uint8),
        weights_mxfp4_scales=wt_s4.squeeze(-1).numpy().astype(np.uint8),
        fwht_mxfp4_rot_weights_fp32=rot_wt_blk,
        fwht_mxfp4_rot_weights_codes=rot_c4.numpy().astype(np.uint8),
        fwht_mxfp4_rot_weights_scales=rot_s4.squeeze(-1).numpy().astype(np.uint8),
        gradients_fp32=grad_blk,
        gradients_bf16=_fp32_to_bf16_u16(grad_blk),
        kv_cache_fp32=kv_blk,
        kv_cache_bf16=_fp32_to_bf16_u16(kv_blk),
        kv_cache_fp8_codes=kv_c8.numpy().astype(np.uint8),
        kv_cache_fp8_scales=kv_s8.squeeze(-1).numpy().astype(np.uint8),
        adamw_state_fp32=opt_blk,
    )
    return {
        "vcd_vectors_path": str(out_npz_path.relative_to(ROOT_DIR)),
        "num_blocks_per_tensor": int(n_blocks),
        "elements_per_block": 32,
        "capture_val_loss": float(loss.item()),
    }


# -----------------------------------------------------------------------------
# Main 6-Regime Training Orchestrator
# -----------------------------------------------------------------------------

def train_single_regime(
    regime_name: str,
    model_cfg: LlamaConfig,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    eval_every: int,
    val_batches: int,
    device: torch.device,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], ChongmingLlamaLM, torch.optim.AdamW]:
    lin_cfg = REGIME_CONFIGS[regime_name]

    # Exact deterministic initialization across all 6 regimes (identical starting weights & batches!)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "mps":
        torch.mps.manual_seed(seed)

    model = ChongmingLlamaLM(model_cfg, lin_cfg).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, eps=1e-8
    )

    warmup_steps = max(20, int(0.08 * steps))
    min_lr = lr * 0.1

    def get_lr(step_i: int) -> float:
        if step_i < warmup_steps:
            return lr * float(step_i + 1) / float(warmup_steps)
        prog = float(step_i - warmup_steps) / float(max(1, steps - warmup_steps))
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    rng = np.random.default_rng(seed)
    curves: List[Dict[str, Any]] = []
    grad_norm_max = 0.0
    train_loss_ema = 0.0
    t0 = time.perf_counter()

    model.train()
    for step_i in range(1, steps + 1):
        cur_lr = get_lr(step_i - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        xb, yb = sample_batch(train_tokens, batch_size, model_cfg.max_seq_len, rng, device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(xb, yb)
        loss.backward()

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if math.isfinite(gnorm) and gnorm > grad_norm_max:
            grad_norm_max = gnorm
        optimizer.step()

        l_val = float(loss.item())
        train_loss_ema = l_val if step_i == 1 else (0.9 * train_loss_ema + 0.1 * l_val)

        val_loss_now: Optional[float] = None
        if step_i == 1 or (step_i % eval_every == 0) or (step_i == steps):
            val_loss_now = evaluate_val_loss(
                model, val_tokens, batch_size, model_cfg.max_seq_len, val_batches, device
            )
            if step_i in (1, eval_every, steps // 2, steps):
                elapsed = time.perf_counter() - t0
                print(
                    f"[{regime_name:30s}] step {step_i:4d}/{steps} | "
                    f"train={l_val:.4f} (ema={train_loss_ema:.4f}) | "
                    f"val={val_loss_now:.4f} (ppl={math.exp(min(val_loss_now, 20.0)):.2f}) | "
                    f"gnorm={gnorm:.3f} | {elapsed:.1f}s",
                    flush=True,
                )

        curves.append(
            {
                "regime": regime_name,
                "step": step_i,
                "lr": round(cur_lr, 6),
                "train_loss": round(l_val, 5),
                "train_loss_ema": round(train_loss_ema, 5),
                "val_loss": round(val_loss_now, 5) if val_loss_now is not None else "",
                "grad_norm": round(gnorm, 5),
            }
        )

    # Final validation evaluation over deterministic val batches
    final_val_loss = evaluate_val_loss(
        model, val_tokens, batch_size, model_cfg.max_seq_len, val_batches * 2, device
    )
    final_val_ppl = math.exp(min(final_val_loss, 20.0))
    elapsed_total = time.perf_counter() - t0

    summary = {
        "name": regime_name,
        "precision_mode": lin_cfg.precision_mode,
        "fwht_on": lin_cfg.fwht_on,
        "sr_on": lin_cfg.sr_on,
        "acc_bits": lin_cfg.acc_bits,
        "steps": steps,
        "final_train_loss": round(train_loss_ema, 5),
        "val_loss": round(final_val_loss, 5),
        "val_ppl": round(final_val_ppl, 4),
        "ppl_delta_vs_bf16_pct": 0.0,  # filled after bf16 baseline completes
        "grad_norm_max": round(grad_norm_max, 4),
        "wall_time_sec": round(elapsed_total, 2),
    }
    return summary, curves, model, optimizer


def run_all_regimes(
    steps: int = 700,
    batch_size: int = 12,
    lr: float = 6e-4,
    seed: int = 20261213,
    eval_every: int = 100,
    val_batches: int = 16,
    regimes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    model_cfg = LlamaConfig()

    train_tokens, val_tokens, corpus_name, tok_path = prepare_real_corpus(
        CORPUS_DIR, vocab_size=model_cfg.vocab_size
    )
    regime_list = regimes or list(REGIME_CONFIGS.keys())

    # Count parameters cleanly
    tmp_model = ChongmingLlamaLM(model_cfg, REGIME_CONFIGS["bf16_baseline"])
    n_params = sum(p.numel() for p in tmp_model.parameters())
    del tmp_model

    print(
        f"=== Chongming-1 Layer 4 Real LLM Convergence Campaign ===\n"
        f"Device: {device} (MPS={torch.backends.mps.is_available()}) | "
        f"Model: Llama-style {n_params / 1e6:.2f}M params (L={model_cfg.n_layers}, D={model_cfg.d_model}, "
        f"H={model_cfg.n_heads}/{model_cfg.n_kv_heads} GQA, FF={model_cfg.d_ff})\n"
        f"Corpus: {corpus_name} (train={train_tokens.size:,} toks, val={val_tokens.size:,} toks) | "
        f"Steps={steps}, BS={batch_size}, Seq={model_cfg.max_seq_len}, Seed={seed}",
        flush=True,
    )

    summaries: List[Dict[str, Any]] = []
    all_curves: List[Dict[str, Any]] = []
    vcd_meta: Dict[str, Any] = {}

    with acquire_gpu_lease():
        for rname in regime_list:
            summary, curves, model, optimizer = train_single_regime(
                rname,
                model_cfg,
                train_tokens,
                val_tokens,
                steps=steps,
                batch_size=batch_size,
                lr=lr,
                seed=seed,
                eval_every=eval_every,
                val_batches=val_batches,
                device=device,
            )
            summaries.append(summary)
            all_curves.extend(curves)

            if rname == "bf16_baseline":
                ckpt_path = ARTIFACT_DIR / "bf16_baseline_ckpt.pt"
                torch.save(
                    {
                        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "model_cfg": asdict(model_cfg),
                        "val_loss": summary["val_loss"],
                        "val_ppl": summary["val_ppl"],
                        "seed": seed,
                    },
                    ckpt_path,
                )
                vcd_meta = export_real_vcd_and_codec_tensors(
                    model,
                    optimizer,
                    val_tokens,
                    device,
                    ARTIFACT_DIR / "vcd_vectors.npz",
                    n_blocks=512,
                )
                print(f"[export] Saved checkpoint & real VCD/codec tensors: {vcd_meta}", flush=True)

            del model, optimizer
            if device.type == "mps":
                torch.mps.empty_cache()

    # Compute exact ppl_delta_vs_bf16_pct
    bf16_ppl = next((s["val_ppl"] for s in summaries if s["name"] == "bf16_baseline"), summaries[0]["val_ppl"])
    for s in summaries:
        s["ppl_delta_vs_bf16_pct"] = round(100.0 * (s["val_ppl"] - bf16_ppl) / bf16_ppl, 3)

    # Write training_curves.tsv
    curves_df = pd.DataFrame(all_curves)
    curves_path = ARTIFACT_DIR / "training_curves.tsv"
    curves_df.to_csv(curves_path, sep="\t", index=False)

    out_payload = {
        "schema_version": "0.1.0",
        "provenance": {
            "device": str(device),
            "torch_version": torch.__version__,
            "seed": seed,
            "corpus_name": corpus_name,
            "tokenizer_path": str(tok_path.relative_to(ROOT_DIR)),
            "train_tokens": int(train_tokens.size),
            "val_tokens": int(val_tokens.size),
            "model_config": asdict(model_cfg),
            "param_count": int(n_params),
            "batch_size": batch_size,
            "tokens_per_step": batch_size * model_cfg.max_seq_len,
            "total_tokens_trained_per_regime": steps * batch_size * model_cfg.max_seq_len,
            "lr": lr,
            "vcd_export": vcd_meta,
        },
        "training_runs": summaries,
    }
    res_path = ARTIFACT_DIR / "training_results.json"
    res_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\n=== H2 Real Training Results Written to {res_path} ===")
    for s in summaries:
        print(
            f"  {s['name']:30s} | val_loss={s['val_loss']:.4f} | val_ppl={s['val_ppl']:7.3f} | "
            f"delta_vs_bf16={s['ppl_delta_vs_bf16_pct']:+6.2f}% | grad_max={s['grad_norm_max']:.3f} | {s['wall_time_sec']}s"
        )
    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Chongming-1 Layer 4 Real LLM Convergence Suite")
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--val-batches", type=int, default=16)
    parser.add_argument("--regimes", nargs="*", default=None)
    args = parser.parse_args()
    run_all_regimes(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        eval_every=args.eval_every,
        val_batches=args.val_batches,
        regimes=args.regimes,
    )


if __name__ == "__main__":
    main()
