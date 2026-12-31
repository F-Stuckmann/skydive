#!/usr/bin/env python3
"""Unified evaluation & solo benchmark harness for Supertonic 3 CoreML ANE A vs B vs B+.

Supports one independent arm per invocation (matching `macq` one-job-per-lease rules):
  - onnx_cpu          : Official ONNX Runtime FP32 CPU baseline
  - path_a_ane        : aufklarer/Supertonic-3-CoreML-FP16 (CPU_AND_NE, 0% GPU)
  - path_a_all        : aufklarer/Supertonic-3-CoreML-FP16 (ALL, may touch GPU)
  - path_b_base       : Custom Pure-ANE V2 (DP+TE+ve_base_fp16 x8+Vocoder_v2)
  - path_b_hoist      : Path B+1 (DP+TE+CondPrecompute+ve_hoist_fp16 x8+Vocoder_v2)
  - path_b_hoist_w8   : Path B+1+W8 (ve_hoist_w8 x8+Vocoder_v2)
  - path_b_unroll8    : Path B+2 (DP+TE+CondPrecompute+ve_unroll8_fp16 x1+Vocoder_v2)
  - path_b_unroll8_w8 : Path B+3 (ve_unroll8_w8 x1+Vocoder_v2)
  - path_b_unroll8_w8_vow8 : Path B+3 + Vocoder_v2_w8

Measures (warmup=3, timed=10, median & p95):
  - Per-stage latency (dp_ms, te_ms, cond_ms, ve_ms, vo_ms, total_ms), RTFx
  - Controlled shared-noise audio fidelity vs ONNX FP32 gold ref:
      * Magnitude-STFT SNR (dB)
      * Waveform SNR (dB)
      * Log-Mel L1
      * Max abs error
      * Cosine similarity
  - Bundle disk MB, idle RSS MB, peak RSS MB, power state (`pmset`).
Merges arm results atomically into `Benchmarks/results/supertonic3_ane_ab_benchmark.json`.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import pathlib
import re
import resource
import subprocess
import sys
import time
import unicodedata
from datetime import datetime, timezone
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_supertonic3_ane as b  # noqa: E402

DEFAULT_BENCH_ROOT = REPO_ROOT / "experiments" / "models" / "supertonic3-bench"
DEFAULT_RESULTS_JSON = REPO_ROOT / "Benchmarks" / "results" / "supertonic3_ane_ab_benchmark.json"


# ---------------------------------------------------------------------------
# Pure text/audio helpers (unit-tested in test_supertonic3_ane.py)
# ---------------------------------------------------------------------------

def encode_supertonic_text(text: str, lang: str, indexer: list[int]) -> np.ndarray:
    """NFKD-normalize and map `<lang>{text}</lang>` via `unicode_indexer.json`."""
    if not text:
        return np.zeros((1, 0), dtype=np.int64)
    normalized = unicodedata.normalize("NFKD", f"<{lang}>{text}</{lang}>")
    ids = [int(indexer[ord(ch)]) for ch in normalized if ord(ch) < len(indexer) and indexer[ord(ch)] >= 0]
    return np.asarray([ids], dtype=np.int64)


def compute_audio_metrics(ref_wav: np.ndarray, got_wav: np.ndarray, sample_rate: int = 44100) -> dict[str, float]:
    """Compute Waveform SNR, Magnitude-STFT SNR (dB), Log-Mel/STFT L1, max|d|, and cosine similarity."""
    r = np.asarray(ref_wav, dtype=np.float64).reshape(-1)
    g = np.asarray(got_wav, dtype=np.float64).reshape(-1)
    n = min(r.size, g.size)
    if n == 0:
        return {
            "wav_snr_db": 0.0,
            "stft_snr_db": 0.0,
            "log_stft_l1": float("inf"),
            "max_abs_err": float("inf"),
            "cosine_sim": 0.0,
            "samples_compared": 0,
        }
    r = r[:n]
    g = g[:n]
    diff = r - g
    eps = 1e-12
    r_pow = float(np.sum(r * r))
    d_pow = float(np.sum(diff * diff))
    wav_snr = 10.0 * math.log10((r_pow + eps) / (d_pow + eps)) if d_pow > 0 else 120.0
    max_abs = float(np.max(np.abs(diff)))
    denom = math.sqrt(r_pow * float(np.sum(g * g))) + eps
    cos_sim = float(np.dot(r, g) / denom)

    # Magnitude STFT (n_fft=1024, hop=256, Hann window)
    n_fft = 1024
    hop = 256
    if n < n_fft:
        r_pad = np.pad(r, (0, n_fft - n))
        g_pad = np.pad(g, (0, n_fft - n))
    else:
        r_pad, g_pad = r, g
    win = np.hanning(n_fft)
    frames = max(1, (r_pad.size - n_fft) // hop + 1)
    r_mag = []
    g_mag = []
    for i in range(frames):
        s = i * hop
        rf = np.abs(np.fft.rfft(r_pad[s : s + n_fft] * win))
        gf = np.abs(np.fft.rfft(g_pad[s : s + n_fft] * win))
        r_mag.append(rf)
        g_mag.append(gf)
    rm = np.stack(r_mag, axis=0)
    gm = np.stack(g_mag, axis=0)
    md = rm - gm
    rm_pow = float(np.sum(rm * rm))
    md_pow = float(np.sum(md * md))
    stft_snr = 10.0 * math.log10((rm_pow + eps) / (md_pow + eps)) if md_pow > 0 else 120.0
    log_stft_l1 = float(np.mean(np.abs(np.log(rm + 1e-5) - np.log(gm + 1e-5))))

    return {
        "wav_snr_db": round(wav_snr, 3),
        "stft_snr_db": round(stft_snr, 3),
        "log_stft_l1": round(log_stft_l1, 5),
        "max_abs_err": round(max_abs, 6),
        "cosine_sim": round(cos_sim, 6),
        "samples_compared": int(n),
    }


def _detect_power_state() -> dict[str, Any]:
    power_source = "Unknown"
    powermode = 0
    try:
        batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=3).stdout
        m = re.search(r"'([^']+)'", batt)
        if m:
            power_source = m.group(1)
    except Exception:
        pass
    try:
        pm = subprocess.run(["pmset", "-g"], capture_output=True, text=True, timeout=3).stdout
        m = re.search(r"powermode\s+(\d+)", pm)
        if m:
            powermode = int(m.group(1))
    except Exception:
        pass
    return {"power_source": power_source, "powermode": powermode, "is_low_power_mode": powermode == 1}


def _dir_size_mb(path: pathlib.Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024)


def _current_rss_mb() -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(subprocess.os.getpid())], text=True)
        return float(out.strip()) / 1024.0
    except Exception:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _stats_ms(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
    }


def _merge_results(results_path: pathlib.Path, arm_name: str, payload: dict[str, Any]) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = results_path.with_suffix(".lock")
    with open(lock_path, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if results_path.exists():
            data = json.loads(results_path.read_text(encoding="utf-8"))
        else:
            data = {"schema": 1, "arms": {}}
        data["updatedAt"] = datetime.now(timezone.utc).isoformat()
        data["powerState"] = _detect_power_state()
        data["arms"][arm_name] = payload
        tmp = results_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp.replace(results_path)
        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# Arm runners
# ---------------------------------------------------------------------------

def run_onnx_cpu(bench_root: pathlib.Path, gold_manifest: list[dict], warmup: int, iters: int) -> dict[str, Any]:
    import onnxruntime as ort
    onnx_dir = bench_root / "onnx_ref" / "onnx"
    gold_dir = bench_root / "gold_ref"
    so = ort.SessionOptions()
    so.intra_op_num_threads = 0
    s_dp = ort.InferenceSession(str(onnx_dir / "duration_predictor.onnx"), so, providers=["CPUExecutionProvider"])
    s_te = ort.InferenceSession(str(onnx_dir / "text_encoder.onnx"), so, providers=["CPUExecutionProvider"])
    s_ve = ort.InferenceSession(str(onnx_dir / "vector_estimator.onnx"), so, providers=["CPUExecutionProvider"])
    s_vo = ort.InferenceSession(str(onnx_dir / "vocoder.onnx"), so, providers=["CPUExecutionProvider"])
    idle_rss = _current_rss_mb()
    bundle_mb = sum(_dir_size_mb(onnx_dir / f) for f in ["duration_predictor.onnx", "text_encoder.onnx", "vector_estimator.onnx", "vocoder.onnx"])

    prompts_out = {}
    for entry in gold_manifest:
        pid = entry["id"]
        ref = np.load(gold_dir / f"{pid}.npz")
        tids, tmask, sdp, sttl, z0, lmask = ref["text_ids"], ref["text_mask"], ref["style_dp"], ref["style_ttl"], ref["z0"], ref["latent_mask"]

        def _once():
            t0 = time.perf_counter()
            dur = s_dp.run(None, {"text_ids": tids, "style_dp": sdp, "text_mask": tmask})[0]
            t1 = time.perf_counter()
            te = s_te.run(None, {"text_ids": tids, "style_ttl": sttl, "text_mask": tmask})[0]
            t2 = time.perf_counter()
            xt = z0.copy()
            for s in range(8):
                xt = s_ve.run(None, {
                    "noisy_latent": xt, "text_emb": te, "style_ttl": sttl,
                    "latent_mask": lmask, "text_mask": tmask,
                    "current_step": np.array([float(s)], dtype=np.float32),
                    "total_step": np.array([8.0], dtype=np.float32),
                })[0]
            t3 = time.perf_counter()
            wav = s_vo.run(None, {"latent": xt})[0]
            t4 = time.perf_counter()
            return (t1-t0)*1e3, (t2-t1)*1e3, 0.0, (t3-t2)*1e3, (t4-t3)*1e3, (t4-t0)*1e3, dur, wav

        for _ in range(warmup):
            _once()
        timings = [_once() for _ in range(iters)]
        wav_last = timings[-1][7]
        tot_s = _stats_ms([x[5] for x in timings])["median_ms"] / 1000.0
        prompts_out[pid] = {
            "duration_s": round(float(entry["duration_s"]), 4),
            "text_len": entry["text_len"],
            "lat_len": entry["lat_len"],
            "dp_ms": _stats_ms([x[0] for x in timings]),
            "te_ms": _stats_ms([x[1] for x in timings]),
            "cond_ms": _stats_ms([x[2] for x in timings]),
            "ve_ms": _stats_ms([x[3] for x in timings]),
            "vo_ms": _stats_ms([x[4] for x in timings]),
            "total_ms": _stats_ms([x[5] for x in timings]),
            "rtfx": round(float(entry["duration_s"]) / max(tot_s, 1e-6), 2),
            "metrics": compute_audio_metrics(ref["wav"], wav_last),
        }
    return {
        "arm": "onnx_cpu",
        "compute_units": "cpu_ort_fp32",
        "bundle_mb": round(bundle_mb, 2),
        "idle_rss_mb": round(idle_rss, 1),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "prompts": prompts_out,
    }


def run_path_a(bench_root: pathlib.Path, gold_manifest: list[dict], compute_units: str, warmup: int, iters: int) -> dict[str, Any]:
    import coremltools as ct
    cu = ct.ComputeUnit.CPU_AND_NE if compute_units == "cpu_and_ne" else ct.ComputeUnit.ALL
    comp_dir = bench_root / "path_a_fp16_compiled"
    gold_dir = bench_root / "gold_ref"
    m_dp = ct.models.CompiledMLModel(str(comp_dir / "DurationPredictor.mlmodelc"), compute_units=cu)
    m_te = ct.models.CompiledMLModel(str(comp_dir / "TextEncoder.mlmodelc"), compute_units=cu)
    m_ve = ct.models.CompiledMLModel(str(comp_dir / "VectorEstimator.mlmodelc"), compute_units=cu)
    m_vo = ct.models.CompiledMLModel(str(comp_dir / "Vocoder.mlmodelc"), compute_units=cu)
    idle_rss = _current_rss_mb()
    bundle_mb = _dir_size_mb(comp_dir)

    prompts_out = {}
    for entry in gold_manifest:
        pid = entry["id"]
        T = int(entry["text_len"])
        if T > 128:
            prompts_out[pid] = {"skipped": "Path A TextEncoder/DurationPredictor hardcoded to text_len=128", "text_len": T}
            continue
        ref = np.load(gold_dir / f"{pid}.npz")
        L = int(entry["lat_len"])
        tids_p = np.zeros((1, 128), dtype=np.int32)
        tids_p[0, :T] = ref["text_ids"][0].astype(np.int32)
        tmask_p = np.zeros((1, 1, 128), dtype=np.float32)
        tmask_p[0, 0, :T] = 1.0
        sdp = ref["style_dp"].astype(np.float32)
        sttl = ref["style_ttl"].astype(np.float32)
        z0 = ref["z0"].astype(np.float32)
        lmask = ref["latent_mask"].astype(np.float32)
        total_step = np.array([8.0], dtype=np.float32)
        step_arrs = [np.array([float(s)], dtype=np.float32) for s in range(8)]

        def _once():
            t0 = time.perf_counter()
            _ = m_dp.predict({"text_ids": tids_p, "style_dp": sdp, "text_mask": tmask_p})
            t1 = time.perf_counter()
            te_out = m_te.predict({"text_ids": tids_p, "style_ttl": sttl, "text_mask": tmask_p})["text_emb"]
            t2 = time.perf_counter()
            xt = z0.copy()
            for s in range(8):
                xt = m_ve.predict({
                    "noisy_latent": xt,
                    "text_emb": te_out,
                    "style_ttl": sttl,
                    "latent_mask": lmask,
                    "text_mask": tmask_p,
                    "current_step": step_arrs[s],
                    "total_step": total_step,
                })["denoised_latent"]
            t3 = time.perf_counter()
            wav = m_vo.predict({"latent": xt})["wav"]
            t4 = time.perf_counter()
            return (t1-t0)*1e3, (t2-t1)*1e3, 0.0, (t3-t2)*1e3, (t4-t3)*1e3, (t4-t0)*1e3, wav

        for _ in range(warmup):
            _once()
        timings = [_once() for _ in range(iters)]
        wav_last = timings[-1][6]
        tot_s = _stats_ms([x[5] for x in timings])["median_ms"] / 1000.0
        # Also compute unpadded-text-emb vs padded-text-emb metrics (both vs ONNX gold ref!)
        prompts_out[pid] = {
            "duration_s": round(float(entry["duration_s"]), 4),
            "text_len": T,
            "lat_len": L,
            "dp_ms": _stats_ms([x[0] for x in timings]),
            "te_ms": _stats_ms([x[1] for x in timings]),
            "cond_ms": _stats_ms([x[2] for x in timings]),
            "ve_ms": _stats_ms([x[3] for x in timings]),
            "vo_ms": _stats_ms([x[4] for x in timings]),
            "total_ms": _stats_ms([x[5] for x in timings]),
            "rtfx": round(float(entry["duration_s"]) / max(tot_s, 1e-6), 2),
            "metrics": compute_audio_metrics(ref["wav"], wav_last),
        }
    return {
        "arm": f"path_a_{'ane' if compute_units=='cpu_and_ne' else 'all'}",
        "compute_units": compute_units,
        "bundle_mb": round(bundle_mb, 2),
        "idle_rss_mb": round(idle_rss, 1),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "prompts": prompts_out,
    }


def _make_attn_bias_f16(mask_1d: np.ndarray, size: int) -> np.ndarray:
    m = mask_1d.reshape(1, 1, 1, size)
    return np.where(m > 0.5, 0.0, -1e4).astype(np.float16)


def run_path_b_arm(bench_root: pathlib.Path, gold_manifest: list[dict], arm: str, warmup: int, iters: int) -> dict[str, Any]:
    import coremltools as ct
    cu = ct.ComputeUnit.CPU_AND_NE
    pb = bench_root / "path_b"
    gold_dir = bench_root / "gold_ref"

    arm_cfg = {
        "path_b_base": ("ve_base_fp16", False, 1, "Vocoder_v2"),
        "path_b_hoist": ("ve_hoist_fp16", True, 1, "Vocoder_v2"),
        "path_b_hoist_w8": ("ve_hoist_w8", True, 1, "Vocoder_v2"),
        "path_b_unroll8": ("ve_unroll8_fp16", True, 8, "Vocoder_v2"),
        "path_b_unroll8_w8": ("ve_unroll8_w8", True, 8, "Vocoder_v2"),
        "path_b_unroll8_w8_vow8": ("ve_unroll8_w8", True, 8, "Vocoder_v2_w8"),
    }[arm]
    ve_name, is_hoisted, unroll_n, vo_name = arm_cfg

    dp_tbl = np.fromfile(pb / "dp_char_embed.bin", dtype=np.float16).reshape(-1, 64)
    te_tbl = np.fromfile(pb / "te_char_embed.bin", dtype=np.float16).reshape(-1, 256)
    rope_theta = np.fromfile(pb / "rope_theta.bin", dtype=np.float32)

    dps = {tb: ct.models.CompiledMLModel(str(pb / "DurationPredictor_v2.mlmodelc"), compute_units=cu, function_name=f"t{tb}") for tb in b.TEXT_BUCKETS}
    tes = {tb: ct.models.CompiledMLModel(str(pb / "TextEncoder_v2.mlmodelc"), compute_units=cu, function_name=f"t{tb}") for tb in b.TEXT_BUCKETS}
    vos = {lb: ct.models.CompiledMLModel(str(pb / f"{vo_name}.mlmodelc"), compute_units=cu, function_name=f"l{lb}") for lb in b.LAT_BUCKETS}
    conds = {tb: ct.models.CompiledMLModel(str(pb / "CondPrecompute_v2.mlmodelc"), compute_units=cu, function_name=f"t{tb}") for tb in b.TEXT_BUCKETS} if is_hoisted else {}
    ves = {fn: ct.models.CompiledMLModel(str(pb / f"{ve_name}.mlmodelc"), compute_units=cu, function_name=fn) for fn, _, _ in b.VE_BUCKETS}

    idle_rss = _current_rss_mb()
    used_models = ["DurationPredictor_v2.mlmodelc", "TextEncoder_v2.mlmodelc", f"{vo_name}.mlmodelc", f"{ve_name}.mlmodelc"]
    if is_hoisted:
        used_models.append("CondPrecompute_v2.mlmodelc")
    bundle_mb = sum(_dir_size_mb(pb / m) for m in used_models)

    prompts_out = {}
    for entry in gold_manifest:
        pid = entry["id"]
        ref = np.load(gold_dir / f"{pid}.npz")
        T = int(entry["text_len"])
        L = int(entry["lat_len"])
        tb = b.select_text_bucket(T)
        ve_fn, ve_tb, ve_lb = b.select_ve_bucket(T, L)
        vo_lb = b.select_lat_bucket(L)
        assert ve_tb == tb, f"Expected ve_tb==tb ({ve_tb}!={tb})"

        tids_p = np.zeros(tb, dtype=np.int64)
        tids_p[:T] = ref["text_ids"][0]
        tmask_1d = np.zeros(tb, dtype=np.float16)
        tmask_1d[:T] = 1.0
        tmask_4d = tmask_1d.reshape(1, 1, 1, tb)
        tmask_dp = np.concatenate([np.ones(1, dtype=np.float16), tmask_1d], axis=0)
        dp_bias = np.where(tmask_dp.reshape(1, 1, 1, tb + 1) > 0.5, 0.0, -1e4).astype(np.float16)
        dp_bias = np.broadcast_to(dp_bias, (1, 1, tb + 1, tb + 1)).copy()
        te_bias = np.where(tmask_4d > 0.5, 0.0, -1e4).astype(np.float16)
        te_bias = np.broadcast_to(te_bias, (1, 1, tb, tb)).copy()
        k_bias = np.where(tmask_4d > 0.5, 0.0, -1e4).astype(np.float16)

        dp_char = dp_tbl[tids_p].T.reshape(1, 64, 1, tb).copy()
        te_char = te_tbl[tids_p].T.reshape(1, 256, 1, tb).copy()
        sdp_flat = ref["style_dp"].reshape(1, 128, 1, 1).astype(np.float16)
        sttl = ref["style_ttl"].transpose(0, 2, 1)[:, :, None, :].astype(np.float16).copy()

        z0_p = np.zeros((1, 144, 1, ve_lb), dtype=np.float16)
        z0_p[:, :, 0, :L] = ref["z0"].astype(np.float16)
        lmask_p = np.zeros((1, 1, 1, ve_lb), dtype=np.float16)
        lmask_p[:, :, :, :L] = 1.0

        cos_q, sin_q = [x.astype(np.float16) for x in b.compute_supertonic_rope(L, ve_lb, rope_theta)]
        cos_k, sin_k = [x.astype(np.float16) for x in b.compute_supertonic_rope(T, tb, rope_theta)]
        step_f16 = [np.array([float(s)], dtype=np.float16) for s in range(8)]
        t_f16 = [np.array([float(s) / 8.0], dtype=np.float16) for s in range(8)]

        m_dp, m_te, m_vo, m_ve = dps[tb], tes[tb], vos[vo_lb], ves[ve_fn]
        m_cond = conds[tb] if is_hoisted else None

        def _once():
            t0 = time.perf_counter()
            _ = m_dp.predict({"char_embeds": dp_char, "style_dp_flat": sdp_flat, "text_mask": tmask_4d, "attn_bias": dp_bias})
            t1 = time.perf_counter()
            te_out = m_te.predict({"char_embeds": te_char, "style_ttl": sttl, "text_mask": tmask_4d, "attn_bias": te_bias})["text_emb"]
            t2 = time.perf_counter()
            if is_hoisted:
                c_out = m_cond.predict({"text_emb": te_out, "style_ttl": sttl, "cos_k": cos_k, "sin_k": sin_k})
                tk, tv, sk, sv = c_out["text_k_all"], c_out["text_v_all"], c_out["style_k_all"], c_out["style_v_all"]
            t3 = time.perf_counter()
            if not is_hoisted:
                xt = z0_p
                for s in range(8):
                    xt = m_ve.predict({
                        "noisy_latent": xt, "text_emb": te_out, "style_ttl": sttl,
                        "latent_mask": lmask_p, "text_mask": tmask_4d,
                        "cos_q": cos_q, "sin_q": sin_q, "cos_k": cos_k, "sin_k": sin_k,
                        "current_step": step_f16[s],
                    })["denoised_latent"]
            elif unroll_n == 1:
                xt = z0_p
                for s in range(8):
                    xt = m_ve.predict({
                        "noisy_latent": xt, "text_k_all": tk, "text_v_all": tv,
                        "style_k_all": sk, "style_v_all": sv,
                        "latent_mask": lmask_p, "k_bias": k_bias,
                        "cos_q": cos_q, "sin_q": sin_q, "cos_k": cos_k, "sin_k": sin_k,
                        "t_scalar": t_f16[s],
                    })["denoised_latent"]
            else:
                xt = m_ve.predict({
                    "noisy_latent": z0_p, "text_k_all": tk, "text_v_all": tv,
                    "style_k_all": sk, "style_v_all": sv,
                    "latent_mask": lmask_p, "k_bias": k_bias,
                    "cos_q": cos_q, "sin_q": sin_q, "cos_k": cos_k, "sin_k": sin_k,
                })["denoised_latent"]
            t4 = time.perf_counter()
            if vo_lb != ve_lb:
                vo_in = np.zeros((1, 144, 1, vo_lb), dtype=np.float16)
                vo_in[:, :, :, :ve_lb] = xt
            else:
                vo_in = xt
            wav = m_vo.predict({"latent": vo_in})["wav"]
            t5 = time.perf_counter()
            return (t1-t0)*1e3, (t2-t1)*1e3, (t3-t2)*1e3, (t4-t3)*1e3, (t5-t4)*1e3, (t5-t0)*1e3, wav, xt

        for _ in range(warmup):
            _once()
        timings = [_once() for _ in range(iters)]
        wav_last = timings[-1][6][:, : L * 3072].astype(np.float32)
        xt_last = timings[-1][7][:, :, 0, :L].astype(np.float32)
        tot_s = _stats_ms([x[5] for x in timings])["median_ms"] / 1000.0

        # Controlled shared-noise VE+Vocoder check feeding EXACT gold `text_emb` (eliminating
        # Supertonic's right-edge text-pad boundary difference so pure FP16/W8 ODE SNR is isolated).
        te_gold_p = np.zeros((1, 256, 1, tb), dtype=np.float16)
        te_gold_p[:, :, 0, :T] = ref["text_emb"].astype(np.float16)
        if not is_hoisted:
            xt_c = z0_p
            for s in range(8):
                xt_c = m_ve.predict({
                    "noisy_latent": xt_c, "text_emb": te_gold_p, "style_ttl": sttl,
                    "latent_mask": lmask_p, "text_mask": tmask_4d,
                    "cos_q": cos_q, "sin_q": sin_q, "cos_k": cos_k, "sin_k": sin_k,
                    "current_step": step_f16[s],
                })["denoised_latent"]
        else:
            c_g = m_cond.predict({"text_emb": te_gold_p, "style_ttl": sttl, "cos_k": cos_k, "sin_k": sin_k})
            tk_g, tv_g, sk_g, sv_g = c_g["text_k_all"], c_g["text_v_all"], c_g["style_k_all"], c_g["style_v_all"]
            if unroll_n == 1:
                xt_c = z0_p
                for s in range(8):
                    xt_c = m_ve.predict({
                        "noisy_latent": xt_c, "text_k_all": tk_g, "text_v_all": tv_g,
                        "style_k_all": sk_g, "style_v_all": sv_g,
                        "latent_mask": lmask_p, "k_bias": k_bias,
                        "cos_q": cos_q, "sin_q": sin_q, "cos_k": cos_k, "sin_k": sin_k,
                        "t_scalar": t_f16[s],
                    })["denoised_latent"]
            else:
                xt_c = m_ve.predict({
                    "noisy_latent": z0_p, "text_k_all": tk_g, "text_v_all": tv_g,
                    "style_k_all": sk_g, "style_v_all": sv_g,
                    "latent_mask": lmask_p, "k_bias": k_bias,
                    "cos_q": cos_q, "sin_q": sin_q, "cos_k": cos_k, "sin_k": sin_k,
                })["denoised_latent"]
        vo_c_in = xt_c if vo_lb == ve_lb else np.pad(xt_c, ((0, 0), (0, 0), (0, 0), (0, vo_lb - ve_lb)))
        wav_c = m_vo.predict({"latent": vo_c_in})["wav"][:, : L * 3072].astype(np.float32)

        # Also isolate pure Vocoder FP16/W8 SNR on exact gold `xt_final`
        xt_gold_p = np.zeros((1, 144, 1, vo_lb), dtype=np.float16)
        xt_gold_p[:, :, 0, :L] = ref["xt_final"].astype(np.float16)
        wav_vo_only = m_vo.predict({"latent": xt_gold_p})["wav"][:, : L * 3072].astype(np.float32)

        prompts_out[pid] = {
            "duration_s": round(float(entry["duration_s"]), 4),
            "text_len": T,
            "lat_len": L,
            "bucket": ve_fn,
            "dp_ms": _stats_ms([x[0] for x in timings]),
            "te_ms": _stats_ms([x[1] for x in timings]),
            "cond_ms": _stats_ms([x[2] for x in timings]),
            "ve_ms": _stats_ms([x[3] for x in timings]),
            "vo_ms": _stats_ms([x[4] for x in timings]),
            "total_ms": _stats_ms([x[5] for x in timings]),
            "rtfx": round(float(entry["duration_s"]) / max(tot_s, 1e-6), 2),
            "metrics_vs_unpadded_gold": compute_audio_metrics(ref["wav"], wav_last),
            "metrics_controlled_ve_vo": compute_audio_metrics(ref["wav"], wav_c),
            "metrics_vocoder_only": compute_audio_metrics(ref["wav"], wav_vo_only),
            "xt_max_abs_err": round(float(np.max(np.abs(xt_last - ref["xt_final"]))), 5),
            "xt_ctrl_max_abs_err": round(float(np.max(np.abs(xt_c[:, :, 0, :L].astype(np.float32) - ref["xt_final"]))), 5),
        }
    return {
        "arm": arm,
        "compute_units": "cpu_and_ne",
        "bundle_mb": round(bundle_mb, 2),
        "idle_rss_mb": round(idle_rss, 1),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "prompts": prompts_out,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=[
        "onnx_cpu", "path_a_ane", "path_a_all",
        "path_b_base", "path_b_hoist", "path_b_hoist_w8",
        "path_b_unroll8", "path_b_unroll8_w8", "path_b_unroll8_w8_vow8",
    ])
    ap.add_argument("--bench-root", type=pathlib.Path, default=DEFAULT_BENCH_ROOT)
    ap.add_argument("--results-json", type=pathlib.Path, default=DEFAULT_RESULTS_JSON)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args(argv)

    gold_manifest = json.loads((args.bench_root / "gold_ref" / "manifest.json").read_text())
    sys.stderr.write(f"[macq:phase] {'cpu' if args.arm=='onnx_cpu' else 'ane'}\n")
    sys.stderr.write(f"[macq:progress] msg=benchmarking {args.arm}\n")
    sys.stderr.flush()

    if args.arm == "onnx_cpu":
        payload = run_onnx_cpu(args.bench_root, gold_manifest, args.warmup, args.iters)
    elif args.arm == "path_a_ane":
        payload = run_path_a(args.bench_root, gold_manifest, "cpu_and_ne", args.warmup, args.iters)
    elif args.arm == "path_a_all":
        payload = run_path_a(args.bench_root, gold_manifest, "all", args.warmup, args.iters)
    else:
        payload = run_path_b_arm(args.bench_root, gold_manifest, args.arm, args.warmup, args.iters)

    _merge_results(args.results_json, args.arm, payload)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
