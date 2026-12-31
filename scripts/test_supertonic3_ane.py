#!/usr/bin/env python3
"""Edge-case unit tests for Supertonic 3 Pure-ANE CoreML conversion & evaluation helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_supertonic3_ane as b  # noqa: E402
import eval_supertonic3_ane as ev  # noqa: E402


def test_bucket_selection_boundaries() -> None:
    assert b.select_text_bucket(0) == 64
    assert b.select_text_bucket(1) == 64
    assert b.select_text_bucket(64) == 64
    assert b.select_text_bucket(65) == 128
    assert b.select_text_bucket(128) == 128
    assert b.select_text_bucket(129) == 256
    assert b.select_text_bucket(999) == 256

    assert b.select_lat_bucket(0) == 64
    assert b.select_lat_bucket(64) == 64
    assert b.select_lat_bucket(65) == 128
    assert b.select_lat_bucket(128) == 128
    assert b.select_lat_bucket(129) == 256
    assert b.select_lat_bucket(999) == 256

    assert b.select_ve_bucket(42, 34)[0] == "t64_l64"
    assert b.select_ve_bucket(65, 34)[0] == "t128_l128"
    assert b.select_ve_bucket(123, 97)[0] == "t128_l128"
    assert b.select_ve_bucket(156, 127)[0] == "t256_l128"
    assert b.select_ve_bucket(999, 999)[0] == "t256_l128"


def test_layernorm_nchw_fp16_safe_extremes() -> None:
    w = np.linspace(0.5, 1.5, 16, dtype=np.float32)
    b_vec = np.linspace(-0.2, 0.2, 16, dtype=np.float32)
    ln = b.LayerNormNCHW(w, b_vec, eps=1e-6, fp16_safe=True)
    ln_ref = b.LayerNormNCHW(w, b_vec, eps=1e-6, fp16_safe=False)

    torch.manual_seed(0)
    x = torch.randn(1, 16, 1, 8)
    assert torch.allclose(ln(x), ln_ref(x), atol=1e-3, rtol=1e-3)

    # Zero input -> finite (no NaN) in both FP32 and native FP16
    x0 = torch.zeros(1, 16, 1, 4)
    assert torch.isfinite(ln(x0)).all()
    assert torch.isfinite(ln(x0).half()).all()
    ln_half = b.LayerNormNCHW(w, b_vec, eps=1e-6, fp16_safe=True).half()
    assert torch.isfinite(ln_half(torch.zeros(1, 16, 1, 4, dtype=torch.float16))).all()

    # Tiny & huge inputs (huge would overflow standard FP16 variance) -> finite
    x_tiny = torch.full((1, 16, 1, 4), 1e-6)
    x_huge = torch.randn(1, 16, 1, 4) * 1000.0
    assert torch.isfinite(ln(x_tiny)).all()
    assert torch.isfinite(ln(x_huge)).all()


def test_fold_batchnorm_into_conv1d_parity_and_zero_var() -> None:
    rng = np.random.default_rng(7)
    bn_w = rng.normal(size=(8,)).astype(np.float32)
    bn_b = rng.normal(size=(8,)).astype(np.float32)
    bn_mean = rng.normal(size=(8,)).astype(np.float32)
    bn_var = (rng.random(size=(8,)) + 0.05).astype(np.float32)
    conv_w = rng.normal(size=(12, 8, 3)).astype(np.float32)
    conv_b = rng.normal(size=(12,)).astype(np.float32)

    x = torch.from_numpy(rng.normal(size=(1, 8, 1, 10)).astype(np.float32))
    # Reference: BN -> causal replicate pad(2,0) -> Conv
    inv_std = torch.from_numpy(1.0 / np.sqrt(bn_var + 1e-5)).view(1, 8, 1, 1)
    x_bn = (x - torch.from_numpy(bn_mean).view(1, 8, 1, 1)) * inv_std * torch.from_numpy(bn_w).view(1, 8, 1, 1) + torch.from_numpy(bn_b).view(1, 8, 1, 1)
    c_ref = b.make_conv1d_as_2d(conv_w, conv_b)
    y_ref = c_ref(b.replicate_pad_w_nchw(x_bn, 2, 0))

    fw, fb = b.fold_batchnorm_into_conv1d(bn_w, bn_b, bn_mean, bn_var, conv_w, conv_b, eps=1e-5)
    c_fold = b.make_conv1d_as_2d(fw, fb)
    y_fold = c_fold(b.replicate_pad_w_nchw(x, 2, 0))
    assert torch.allclose(y_ref, y_fold, atol=1e-4, rtol=1e-4)

    # Zero variance edge case must stay finite
    fw0, fb0 = b.fold_batchnorm_into_conv1d(np.ones(8), np.zeros(8), np.zeros(8), np.zeros(8), conv_w, conv_b, eps=1e-5)
    assert np.isfinite(fw0).all() and np.isfinite(fb0).all()


@pytest.mark.parametrize("T,w", [(2, 4), (4, 4), (5, 4), (16, 4)])
def test_rel_pos_skew_matches_naive_reference(T: int, w: int) -> None:
    torch.manual_seed(13)
    H = 2
    q_rel = torch.randn(1, H, T, 2 * w + 1)
    got_abs = b.RelPosSelfAttnNCHW._rel_k_to_abs(q_rel, T, w)
    ref_abs = torch.zeros(1, H, T, T)
    for i in range(T):
        for j in range(T):
            d = j - i
            if abs(d) <= w:
                ref_abs[:, :, i, j] = q_rel[:, :, i, d + w]
    assert torch.allclose(got_abs, ref_abs, atol=1e-6)

    p = torch.randn(1, H, T, T)
    got_rel = b.RelPosSelfAttnNCHW._abs_to_rel(p, T, w)
    ref_rel = torch.zeros(1, H, T, 2 * w + 1)
    for i in range(T):
        for r in range(2 * w + 1):
            j = i + r - w
            if 0 <= j < T:
                ref_rel[:, :, i, r] = p[:, :, i, j]
    assert torch.allclose(got_rel, ref_rel, atol=1e-6)


def test_rope_and_text_encoder_boundaries() -> None:
    theta = np.linspace(10.0, 0.01, 32, dtype=np.float32)
    # valid_len=0 must not divide by zero
    c0, s0 = b.compute_supertonic_rope(0, 8, theta)
    assert c0.shape == (1, 1, 8, 32) and np.isfinite(c0).all() and np.isfinite(s0).all()
    c1, s1 = b.compute_supertonic_rope(1, 4, theta)
    assert np.allclose(c1[0, 0, 0], 1.0) and np.allclose(s1[0, 0, 0], 0.0)

    # Unicode indexer edge cases: empty string, German umlauts (NFKD splits ü -> u + combining diaeresis), unknown chars
    indexer = [-1] * 256
    for idx, ch in enumerate("<>/abcdefghijklmnopqrstuvwxyz "):
        indexer[ord(ch)] = idx
    assert ev.encode_supertonic_text("", "en", indexer).shape == (1, 0)
    ids_de = ev.encode_supertonic_text("über €", "de", indexer)
    assert ids_de.shape[0] == 1 and ids_de.shape[1] >= 4
    assert (ids_de >= 0).all()


def test_audio_metrics_edge_cases() -> None:
    t = np.linspace(0, 1.0, 4410, dtype=np.float32)
    sig = 0.2 * np.sin(2 * np.pi * 440 * t)
    same = ev.compute_audio_metrics(sig, sig)
    assert same["wav_snr_db"] >= 100.0
    assert same["stft_snr_db"] >= 100.0
    assert same["cosine_sim"] == pytest.approx(1.0)

    noisy = sig + 0.02 * np.cos(2 * np.pi * 880 * t)
    m = ev.compute_audio_metrics(sig, noisy)
    assert 15.0 < m["wav_snr_db"] < 25.0
    assert 15.0 < m["stft_snr_db"] < 25.0

    # Empty & mismatched lengths
    empty = ev.compute_audio_metrics(np.array([]), sig)
    assert empty["samples_compared"] == 0
    trunc = ev.compute_audio_metrics(sig, sig[:2000])
    assert trunc["samples_compared"] == 2000
    assert trunc["wav_snr_db"] >= 100.0


@pytest.mark.parametrize("W,L", [(1, 0), (1, 1), (16, 0), (16, 1), (16, 5), (16, 16)])
def test_valid_edge_masks_edge_cases(W: int, L: int) -> None:
    mask = torch.zeros(1, 1, 1, W)
    if L > 0:
        mask[:, :, :, :L] = 1.0
    last_oh, inv_m = b.compute_valid_edge_masks(mask, W)
    assert last_oh.shape == (1, 1, 1, W)
    assert inv_m.shape == (1, 1, 1, W)
    expected_oh = torch.zeros(1, 1, 1, W)
    if L > 0:
        expected_oh[:, :, :, L - 1] = 1.0
    assert torch.equal(last_oh, expected_oh)
    assert torch.equal(inv_m, 1.0 - mask)


@pytest.mark.parametrize("dilation", [1, 4, 8])
def test_convnext_valid_edge_matches_unpadded(dilation: int) -> None:
    rng = np.random.default_rng(19 + dilation)
    dim, hidden, k = 8, 16, 5
    inits = {
        "blk.dwconv.weight": rng.normal(scale=0.3, size=(dim, 1, k)).astype(np.float32),
        "blk.dwconv.bias": rng.normal(scale=0.1, size=(dim,)).astype(np.float32),
        "blk.norm.norm.weight": (rng.normal(scale=0.1, size=(dim,)) + 1.0).astype(np.float32),
        "blk.norm.norm.bias": rng.normal(scale=0.1, size=(dim,)).astype(np.float32),
        "blk.pwconv1.weight": rng.normal(scale=0.2, size=(hidden, dim, 1)).astype(np.float32),
        "blk.pwconv1.bias": rng.normal(scale=0.1, size=(hidden,)).astype(np.float32),
        "blk.pwconv2.weight": rng.normal(scale=0.2, size=(dim, hidden, 1)).astype(np.float32),
        "blk.pwconv2.bias": rng.normal(scale=0.1, size=(dim,)).astype(np.float32),
        "blk.gamma": (rng.normal(scale=0.1, size=(1, dim, 1)) + 0.5).astype(np.float32),
    }
    blk = b.ConvNeXtBlockNCHW(inits, "blk", dilation=dilation, fp16_safe=False, causal=False).eval()
    L, W = 13, 32
    x_unpad = torch.from_numpy(rng.normal(size=(2, dim, 1, L)).astype(np.float32))
    x_pad = torch.zeros(2, dim, 1, W)
    x_pad[:, :, :, :L] = x_unpad
    # Garbage in padded tail must also be ignored
    x_pad[:, :, :, L:] = 999.0
    m_unpad = torch.ones(2, 1, 1, L)
    m_pad = torch.zeros(2, 1, 1, W)
    m_pad[:, :, :, :L] = 1.0
    with torch.no_grad():
        y_unpad = blk(x_unpad, m_unpad)
        y_pad = blk(x_pad, m_pad)
    assert torch.allclose(y_pad[:, :, :, :L], y_unpad, atol=1e-5, rtol=1e-5)
    assert torch.equal(y_pad[:, :, :, L:], torch.zeros(2, dim, 1, W - L))

    # Causal block (Vocoder) has pad_right=0 and ignores right-edge fill
    blk_causal = b.ConvNeXtBlockNCHW(inits, "blk", dilation=dilation, fp16_safe=False, causal=True).eval()
    assert blk_causal.pad_right == 0
    with torch.no_grad():
        yc_unpad = blk_causal(x_unpad, None)
        yc_pad = blk_causal(x_pad, None)
    assert torch.allclose(yc_pad[:, :, :, :L], yc_unpad, atol=1e-5, rtol=1e-5)
