#!/usr/bin/env python3
"""Evaluates and benchmarks Pure-ANE CoreML V2 Cohere Transcribe 2 Nano with:
  - Silero VAD v6.2 ONNX silence gate (verifying 0/6 hallucinations on `leak6`)
  - Canonical Aho-Corasick shallow-fusion context biasing (batched B=4 beam search)
  - English (21 flagged clips) + German auto-LID check
  - Solo latency (`melMs`, `encoderMs`, `prefillMs`, `decodeMs`, `postHangoverMs`, `xRT`)
    and RAM/disk footprint (`rss_idle_mb`, `rss_peak_mb`, `footprint_mb`, `bundle_mb`).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import soundfile as sf

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import build_cohere2_nano_ane as b  # noqa: E402
import eval_asr_wer_flags as ev  # noqa: E402

DEFAULT_BUNDLE_DIR = b.DEFAULT_OUT_DIR
DEFAULT_VAD_PATH = pathlib.Path("/tmp/skydive-asr-eval/tinyasr_models/silero_vad.onnx")
DEFAULT_OUT_JSON = REPO_ROOT / "Benchmarks/results/cohere2_nano_ane_benchmark.json"


# ---------------------------------------------------------------------------
# Silero VAD speech gate (ONNX)
# ---------------------------------------------------------------------------

class SileroVADGate:
    """Lightweight Silero VAD v5/v6 ONNX speech gate for silence/sigh rejection."""

    def __init__(self, onnx_path: pathlib.Path, threshold: float = 0.5, min_speech_frames: int = 3) -> None:
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.threshold = float(threshold)
        self.min_speech_frames = int(min_speech_frames)
        input_names = [i.name for i in self.sess.get_inputs()]
        self.is_v5 = "state" in input_names

    def check_speech(self, audio_16k: np.ndarray) -> tuple[bool, float, int]:
        """Return `(has_speech, max_prob, speech_frame_count)`."""
        chunk = 512
        sr = np.array(16000, dtype=np.int64)
        max_prob = 0.0
        speech_frames = 0

        if self.is_v5:
            state = np.zeros((2, 1, 128), dtype=np.float32)
            context = np.zeros((1, 64), dtype=np.float32)
            for off in range(0, len(audio_16k), chunk):
                seg = audio_16k[off : off + chunk]
                if len(seg) < chunk:
                    seg = np.pad(seg, (0, chunk - len(seg)))
                x = np.concatenate([context, seg.astype(np.float32)[None, :]], axis=1)
                context = x[:, -64:]
                out, state = self.sess.run(None, {"input": x, "state": state, "sr": sr})
                p = float(out[0, 0])
                if p > max_prob:
                    max_prob = p
                if p >= self.threshold:
                    speech_frames += 1
        else:
            h = np.zeros((2, 1, 64), dtype=np.float32)
            c = np.zeros((2, 1, 64), dtype=np.float32)
            for off in range(0, len(audio_16k), chunk):
                seg = audio_16k[off : off + chunk]
                if len(seg) < chunk:
                    seg = np.pad(seg, (0, chunk - len(seg)))
                out, h, c = self.sess.run(None, {"input": seg.astype(np.float32)[None, :], "sr": sr, "h": h, "c": c})
                p = float(out[0, 0])
                if p > max_prob:
                    max_prob = p
                if p >= self.threshold:
                    speech_frames += 1

        return (speech_frames >= self.min_speech_frames, max_prob, speech_frames)


# ---------------------------------------------------------------------------
# Pure-ANE CoreML V2 runner
# ---------------------------------------------------------------------------

def _log_softmax_np(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32, copy=False)
    m = np.max(xf, axis=-1, keepdims=True)
    e = np.exp(xf - m)
    return (xf - m) - np.log(np.sum(e, axis=-1, keepdims=True) + 1e-12)


def _dir_size_mb(path: pathlib.Path) -> float:
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total / (1024 * 1024)


def _current_rss_mb() -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(subprocess.os.getpid())], text=True)
        return float(out.strip()) / 1024.0
    except Exception:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _peak_rss_mb() -> float:
    # macOS ru_maxrss is in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


class Cohere2NanoANERunner:
    def __init__(self, bundle_dir: pathlib.Path, compute_units: str = "cpu_and_ne") -> None:
        import coremltools as ct
        from transformers import AutoProcessor

        cu_map = {
            "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
            "all": ct.ComputeUnit.ALL,
            "cpu_only": ct.ComputeUnit.CPU_ONLY,
        }
        cu = cu_map[compute_units]
        self.bundle_dir = bundle_dir
        self.compute_units = compute_units
        self.processor = AutoProcessor.from_pretrained(str(bundle_dir))
        self.tokenizer = self.processor.tokenizer
        self.eos_id = int(self.tokenizer.eos_token_id)
        self.embeddings = np.fromfile(
            str(bundle_dir / "decoder_token_embeddings.bin"), dtype=np.float16
        ).reshape(b.VOCAB_SIZE, b.DEC_DIM)
        self.cos_all, self.sin_all = b.build_rope_tables(b.MAX_DEC_SEQ, b.DEC_HEAD_DIM)
        self.cos_all_f16 = self.cos_all.astype(np.float16)
        self.sin_all_f16 = self.sin_all.astype(np.float16)

        enc_path = str(bundle_dir / "CohereEncoder_v2.mlmodelc")
        dec_path = str(bundle_dir / "CohereDecoder_v2.mlmodelc")
        self.encoders = {
            name: ct.models.CompiledMLModel(enc_path, compute_units=cu, function_name=name)
            for name, _, _ in b.ENCODER_BUCKETS
        }
        self.dec_prefill = ct.models.CompiledMLModel(dec_path, compute_units=cu, function_name="prefill")
        self.dec_b1 = ct.models.CompiledMLModel(dec_path, compute_units=cu, function_name="decode_b1")
        self.dec_b4 = ct.models.CompiledMLModel(dec_path, compute_units=cu, function_name="decode_b4")

        # Prompt IDs for auto language + clean transcript mode (includes decoder_start_token_id=13764)
        cfg_json = json.loads((bundle_dir / "config.json").read_text(encoding="utf-8"))
        dec_start = int(cfg_json.get("decoder_start_token_id", 13764))
        tpl_ids = self.processor.tokenizer.encode(
            "<|startofcontext|><|startoftranscript|><|pnc|><|clean|><|unklang|>",
            add_special_tokens=False,
        )
        self.prompt_ids_auto_clean = [dec_start] + [int(i) for i in tpl_ids]
        assert len(self.prompt_ids_auto_clean) == b.PREFILL_T, (
            f"Expected {b.PREFILL_T} prompt tokens, got {self.prompt_ids_auto_clean}"
        )

    def _embed_tokens(self, token_ids: list[int]) -> np.ndarray:
        # [B, 1024, 1, T] FP16
        arr = self.embeddings[np.asarray(token_ids, dtype=np.int64)]  # [B*T, 1024]
        return arr[:, :, None, None].astype(np.float16)

    def _encode(self, audio_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float]:
        t0 = time.perf_counter()
        fe_out = self.processor.feature_extractor(
            audio_16k, sampling_rate=16000, return_attention_mask=True, return_tensors="np"
        )
        feats = fe_out["input_features"]  # [1, T_raw, 128]
        mel_ms = (time.perf_counter() - t0) * 1000.0
        valid_mel = b.valid_mel_frame_count(int(feats.shape[1]), fe_out.get("attention_mask"))
        bname, t_mel, t_enc = b.select_encoder_bucket(valid_mel)

        mel_pad = np.zeros((1, 1, t_mel, b.NUM_MEL_BINS), dtype=np.float16)
        mel_pad[0, 0, :valid_mel, :] = feats[0, :valid_mel, :].astype(np.float16)
        masks = b.build_subsampling_masks(valid_mel, t_mel)
        valid_enc = int(masks["valid_enc_frames"])

        t1 = time.perf_counter()
        out = self.encoders[bname].predict({
            "mel_features": mel_pad,
            "sub_mask_0": masks["sub_mask_0"],
            "sub_mask_1": masks["sub_mask_1"],
            "sub_mask_2": masks["sub_mask_2"],
            "enc_valid_mask": masks["enc_valid_mask"],
            "enc_attn_bias": masks["enc_attn_bias"],
        })
        enc_ms = (time.perf_counter() - t1) * 1000.0

        ck_pad = np.zeros((b.DEC_LAYERS, b.DEC_HEADS, b.DEC_HEAD_DIM, b.MAX_ENC_FRAMES), dtype=np.float16)
        cv_pad = np.zeros((b.DEC_LAYERS, b.DEC_HEADS, b.MAX_ENC_FRAMES, b.DEC_HEAD_DIM), dtype=np.float16)
        ck_pad[:, :, :, :t_enc] = np.asarray(out["cross_k"], dtype=np.float16)
        cv_pad[:, :, :t_enc, :] = np.asarray(out["cross_v"], dtype=np.float16)
        cross_bias = np.full((1, 1, 1, b.MAX_ENC_FRAMES), -1e4, dtype=np.float16)
        cross_bias[:, :, :, :valid_enc] = 0.0
        return ck_pad, cv_pad, cross_bias, valid_enc, mel_ms, enc_ms

    def _prefill(
        self,
        ck_pad: np.ndarray,
        cv_pad: np.ndarray,
        cross_bias: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        p_ids = self.prompt_ids_auto_clean
        t_len = len(p_ids)
        in_emb = self.embeddings[np.asarray(p_ids, dtype=np.int64)].T.reshape(1, b.DEC_DIM, 1, t_len)
        sa_bias = np.full((1, 1, t_len, b.MAX_DEC_SEQ), -1e4, dtype=np.float16)
        for r in range(t_len):
            sa_bias[0, 0, r, : r + 1] = 0.0
        w_mask = np.zeros((1, 1, b.MAX_DEC_SEQ, t_len), dtype=np.float16)
        for r in range(t_len):
            w_mask[0, 0, r, r] = 1.0

        t0 = time.perf_counter()
        out = self.dec_prefill.predict({
            "input_embeds": np.ascontiguousarray(in_emb, dtype=np.float16),
            "cross_k": ck_pad,
            "cross_v": cv_pad,
            "cross_attn_bias": cross_bias,
            "past_k": np.zeros((1, b.DEC_LAYERS, b.DEC_KV_HEADS, b.MAX_DEC_SEQ, b.DEC_HEAD_DIM), dtype=np.float16),
            "past_v": np.zeros((1, b.DEC_LAYERS, b.DEC_KV_HEADS, b.MAX_DEC_SEQ, b.DEC_HEAD_DIM), dtype=np.float16),
            "cos": self.cos_all_f16[:, :, :t_len, :],
            "sin": self.sin_all_f16[:, :, :t_len, :],
            "self_attn_bias": sa_bias,
            "write_mask": w_mask,
        })
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        return (
            np.asarray(out["logits"], dtype=np.float32),
            np.asarray(out["present_k"], dtype=np.float16),
            np.asarray(out["present_v"], dtype=np.float16),
            prefill_ms,
        )

    def transcribe(
        self,
        audio_16k: np.ndarray,
        graph: ev.AhoCorasickContextGraph | None = None,
        beam_size: int = 4,
        max_new_tokens: int = 160,
    ) -> dict[str, Any]:
        ck_pad, cv_pad, cross_bias, valid_enc, mel_ms, enc_ms = self._encode(audio_16k)
        logits_0, pk1, pv1, prefill_ms = self._prefill(ck_pad, cv_pad, cross_bias)

        max_steps = min(max_new_tokens, b.MAX_DEC_SEQ - b.PREFILL_T)
        t_dec0 = time.perf_counter()

        if beam_size == 1:
            gen_ids: list[int] = []
            nxt = int(np.argmax(logits_0[0]))
            pk, pv = pk1, pv1
            pos = b.PREFILL_T
            while nxt != self.eos_id and len(gen_ids) < max_steps:
                gen_ids.append(nxt)
                if len(gen_ids) >= max_steps:
                    break
                sa_bias = np.full((1, 1, 1, b.MAX_DEC_SEQ), -1e4, dtype=np.float16)
                sa_bias[0, 0, 0, : pos + 1] = 0.0
                w_mask = np.zeros((1, 1, b.MAX_DEC_SEQ, 1), dtype=np.float16)
                w_mask[0, 0, pos, 0] = 1.0
                out = self.dec_b1.predict({
                    "input_embeds": self._embed_tokens([nxt]),
                    "cross_k": ck_pad,
                    "cross_v": cv_pad,
                    "cross_attn_bias": cross_bias,
                    "past_k": pk,
                    "past_v": pv,
                    "cos": self.cos_all_f16[:, :, pos : pos + 1, :],
                    "sin": self.sin_all_f16[:, :, pos : pos + 1, :],
                    "self_attn_bias": sa_bias,
                    "write_mask": w_mask,
                })
                logits = np.asarray(out["logits"], dtype=np.float32)
                pk = np.asarray(out["present_k"], dtype=np.float16)
                pv = np.asarray(out["present_v"], dtype=np.float16)
                nxt = int(np.argmax(logits[0]))
                pos += 1
            best_tokens = gen_ids
        else:
            assert beam_size == 4
            lp0 = _log_softmax_np(logits_0[0])
            if graph is not None:
                ov, d_def = graph.score_next_tokens(0)
                if d_def != 0.0:
                    lp0 = lp0 + d_def
                for tok_id, delta in ov.items():
                    if 0 <= tok_id < b.VOCAB_SIZE:
                        lp0[tok_id] += delta - d_def
                # EOS refund at root is 0
                lp0[self.eos_id] += graph.finalize(0) - ov.get(self.eos_id, d_def)

            top4 = np.argsort(lp0)[-4:][::-1]
            beams: list[dict[str, Any]] = []
            for tid in top4:
                t_i = int(tid)
                ac_s = graph.step(0, t_i)[0] if (graph is not None and t_i != self.eos_id) else 0
                beams.append({
                    "tokens": [t_i],
                    "score": float(lp0[t_i]),
                    "ac_state": ac_s,
                    "done": (t_i == self.eos_id),
                })

            pk = np.repeat(pk1, 4, axis=0)
            pv = np.repeat(pv1, 4, axis=0)
            pos = b.PREFILL_T

            for _step in range(1, max_steps):
                if all(bm["done"] for bm in beams):
                    break
                last_toks = [bm["tokens"][-1] for bm in beams]
                sa_bias = np.full((1, 1, 1, b.MAX_DEC_SEQ), -1e4, dtype=np.float16)
                sa_bias[0, 0, 0, : pos + 1] = 0.0
                w_mask = np.zeros((1, 1, b.MAX_DEC_SEQ, 1), dtype=np.float16)
                w_mask[0, 0, pos, 0] = 1.0
                out = self.dec_b4.predict({
                    "input_embeds": self._embed_tokens(last_toks),
                    "cross_k": ck_pad,
                    "cross_v": cv_pad,
                    "cross_attn_bias": cross_bias,
                    "past_k": pk,
                    "past_v": pv,
                    "cos": self.cos_all_f16[:, :, pos : pos + 1, :],
                    "sin": self.sin_all_f16[:, :, pos : pos + 1, :],
                    "self_attn_bias": sa_bias,
                    "write_mask": w_mask,
                })
                logits_b = np.asarray(out["logits"], dtype=np.float32)  # [4, V]
                pk_next = np.asarray(out["present_k"], dtype=np.float16)
                pv_next = np.asarray(out["present_v"], dtype=np.float16)

                candidates: list[dict[str, Any]] = []
                for bi, bm in enumerate(beams):
                    if bm["done"]:
                        candidates.append({"parent": bi, **bm})
                        continue
                    lp = _log_softmax_np(logits_b[bi])
                    ac_s = bm["ac_state"]
                    if graph is not None:
                        ov, d_def = graph.score_next_tokens(ac_s)
                        if d_def != 0.0:
                            lp = lp + d_def
                        for tok_id, delta in ov.items():
                            if 0 <= tok_id < b.VOCAB_SIZE:
                                lp[tok_id] += delta - d_def
                        eos_fix = graph.finalize(ac_s) - ov.get(self.eos_id, d_def)
                        lp[self.eos_id] += eos_fix
                    top_k = np.argpartition(lp, -4)[-4:]
                    for tid in top_k:
                        t_i = int(tid)
                        if t_i == self.eos_id:
                            candidates.append({
                                "parent": bi,
                                "tokens": bm["tokens"] + [t_i],
                                "score": bm["score"] + float(lp[t_i]),
                                "ac_state": ac_s,
                                "done": True,
                            })
                        else:
                            n_ac = graph.step(ac_s, t_i)[0] if graph is not None else 0
                            candidates.append({
                                "parent": bi,
                                "tokens": bm["tokens"] + [t_i],
                                "score": bm["score"] + float(lp[t_i]),
                                "ac_state": n_ac,
                                "done": False,
                            })

                candidates.sort(key=lambda z: z["score"], reverse=True)
                chosen = candidates[:4]
                parent_idx = [c["parent"] for c in chosen]
                pk = b.reorder_beam_kv(pk_next, parent_idx)
                pv = b.reorder_beam_kv(pv_next, parent_idx)
                beams = [{k: c[k] for k in ("tokens", "score", "ac_state", "done")} for c in chosen]
                pos += 1

            best_bm = max(
                beams,
                key=lambda bm: bm["score"] + (0.0 if bm["done"] or graph is None else graph.finalize(bm["ac_state"])),
            )
            best_tokens = [t for t in best_bm["tokens"] if t != self.eos_id]

        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        text = self.tokenizer.decode(best_tokens, skip_special_tokens=True).strip()
        return {
            "text": text,
            "generatedTokens": len(best_tokens),
            "validEncFrames": valid_enc,
            "melMs": mel_ms,
            "encoderMs": enc_ms,
            "prefillMs": prefill_ms,
            "decodeMs": decode_ms,
            "postHangoverMs": prefill_ms + decode_ms,
            "totalMs": mel_ms + enc_ms + prefill_ms + decode_ms,
        }


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = int(round((len(s) - 1) * min(max(p, 0.0), 1.0)))
    return s[idx]


def run_eval_and_bench(args: argparse.Namespace) -> dict[str, Any]:
    log = ev.make_logger("cohere2_ane")
    bundle_dir: pathlib.Path = args.bundle_dir
    clips = ev.load_manifest()
    bundle_mb = _dir_size_mb(bundle_dir)

    with log.phase("cpu", f"loading Pure-ANE bundle ({bundle_mb:.1f} MiB)"):
        runner = Cohere2NanoANERunner(bundle_dir, compute_units=args.compute_units)
        vad = SileroVADGate(args.vad_path, threshold=args.vad_threshold, min_speech_frames=args.vad_min_frames)
    rss_idle_mb = _current_rss_mb()

    # Warmup all 3 encoder buckets & decoder functions
    with log.phase("ane", "warming up Pure-ANE CoreML models"):
        audio_warm, _ = sf.read(clips[0].wav_path, dtype="float32")
        runner.transcribe(audio_warm, graph=None, beam_size=1, max_new_tokens=8)
        runner.transcribe(audio_warm, graph=None, beam_size=4, max_new_tokens=8)

    encode_fn = lambda s: runner.tokenizer.encode(s, add_special_tokens=False)

    # Arm 1: B=1 greedy (0-context) with Silero VAD gate
    # Arm 2: B=4 AC context biasing (score=1.3) with Silero VAD gate
    arms_out: list[dict[str, Any]] = []
    for arm_name, use_ctx, beam in [
        ("cohere2_ane_0t_b1_vad", False, 1),
        ("cohere2_ane_ctx_b4_vad", True, 4),
    ]:
        scored: list[dict[str, Any]] = []
        timings: list[dict[str, Any]] = []
        vad_passed = 0
        vad_blocked_speech = 0
        vad_blocked_leak = 0
        with log.phase("ane", f"evaluating {arm_name} ({args.compute_units})"):
            with log.progress(total=len(clips), desc=arm_name, echo=True) as prog:
                for idx, clip in enumerate(clips, 1):
                    audio, _ = sf.read(clip.wav_path, dtype="float32")
                    if audio.ndim > 1:
                        audio = audio.mean(axis=1)
                    dur_s = len(audio) / 16000.0
                    has_speech, max_p, sp_frames = vad.check_speech(audio)
                    if not has_speech:
                        if clip.cohort == "leak6":
                            vad_blocked_leak += 1
                        else:
                            vad_blocked_speech += 1
                        rec = ev.score_clip_prediction(clip, "")
                        rec["vadBlocked"] = True
                        rec["vadMaxProb"] = round(max_p, 4)
                        rec["vadSpeechFrames"] = sp_frames
                        scored.append(rec)
                        prog.update(idx, msg=f"{arm_name} {idx}/{len(clips)} VAD-skip {clip.id[-6:]}")
                        continue

                    if clip.cohort != "leak6":
                        vad_passed += 1
                    graph = None
                    phrases: list[str] = []
                    if use_ctx:
                        phrases = ev.extract_context_phrases(
                            encode_fn, b.VOCAB_SIZE, clip.window_title, clip.raw_window_text
                        )
                        if phrases:
                            graph = ev.AhoCorasickContextGraph.from_phrases(
                                encode_fn, phrases, score=args.ctx_score
                            )
                    res = runner.transcribe(audio, graph=graph, beam_size=beam)
                    rec = ev.score_clip_prediction(clip, res["text"])
                    rec["vadBlocked"] = False
                    rec["vadMaxProb"] = round(max_p, 4)
                    rec["vadSpeechFrames"] = sp_frames
                    rec["contextPhraseCount"] = len(phrases)
                    rec["timings"] = {
                        k: round(float(res[k]), 2)
                        for k in ("melMs", "encoderMs", "prefillMs", "decodeMs", "postHangoverMs", "totalMs")
                    }
                    rec["generatedTokens"] = res["generatedTokens"]
                    scored.append(rec)
                    if clip.cohort in ("today6", "curated8"):
                        timings.append({**res, "audioDurationSeconds": dur_s})
                    prog.update(idx, msg=f"{arm_name} {idx}/{len(clips)} {clip.id[-6:]} {res['totalMs']:.0f}ms")

        summary = ev.summarize_scored_clips(
            arm_name=arm_name,
            model_id="CohereLabs/cohere-transcribe-2.0-nano (CoreML V2)",
            context_mode=(
                f"AC ctx + Silero VAD ({args.compute_units}, beam={beam}, score={args.ctx_score:g})"
                if use_ctx
                else f"0t + Silero VAD ({args.compute_units}, beam={beam})"
            ),
            scored_clips=scored,
        )
        total_dur = sum(t["audioDurationSeconds"] for t in timings)
        total_sec = sum(t["totalMs"] for t in timings) / 1000.0
        total_dec_sec = sum(t["decodeMs"] for t in timings) / 1000.0
        total_gen = sum(t["generatedTokens"] for t in timings)
        p50_total = _percentile([t["totalMs"] for t in timings], 0.50)
        p50_post = _percentile([t["postHangoverMs"] for t in timings], 0.50)
        summary["perf"] = {
            "meanMelMs": sum(t["melMs"] for t in timings) / max(1, len(timings)),
            "meanEncoderMs": sum(t["encoderMs"] for t in timings) / max(1, len(timings)),
            "meanPrefillMs": sum(t["prefillMs"] for t in timings) / max(1, len(timings)),
            "meanDecodeMs": sum(t["decodeMs"] for t in timings) / max(1, len(timings)),
            "p50TotalMs": p50_total,
            "p95TotalMs": _percentile([t["totalMs"] for t in timings], 0.95),
            "p50PostHangoverMs": p50_post,
            "p95PostHangoverMs": _percentile([t["postHangoverMs"] for t in timings], 0.95),
            "e2eVAD750FullMs": p50_total + 750.0 + 20.0,
            "e2eVAD750HangoverMs": p50_post + 750.0 + 20.0,
            "decodeTokPerSec": (total_gen / total_dec_sec) if total_dec_sec > 0 else 0.0,
            "realtimeFactorX": (total_dur / total_sec) if total_sec > 0 else 0.0,
            "vadBlockedLeakCount": vad_blocked_leak,
            "vadBlockedSpeechCount": vad_blocked_speech,
        }
        arms_out.append(summary)

    # Optional German auto-LID check
    de_result = None
    if args.de_wav and args.de_wav.exists():
        de_audio, _ = sf.read(str(args.de_wav), dtype="float32")
        if de_audio.ndim > 1:
            de_audio = de_audio.mean(axis=1)
        de_out = runner.transcribe(de_audio, graph=None, beam_size=4)
        de_result = {"wav": str(args.de_wav), "predicted": de_out["text"], "totalMs": round(de_out["totalMs"], 1)}
        log.info(f"German auto-LID check: {de_result['predicted']!r} ({de_result['totalMs']} ms)")

    rss_peak_mb = _peak_rss_mb()
    report = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "bundleDir": str(bundle_dir),
        "computeUnits": args.compute_units,
        "memory": {
            "bundleDiskMB": round(bundle_mb, 1),
            "idleRSSMB": round(rss_idle_mb, 1),
            "peakRSSMB": round(rss_peak_mb, 1),
        },
        "germanAutoLIDCheck": de_result,
        "arms": arms_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n=== Cohere Transcribe 2 Nano Pure-ANE Report ({args.compute_units}) ===")
    print(f"Bundle Disk: {bundle_mb:.1f} MiB | Idle RSS: {rss_idle_mb:.1f} MB | Peak RSS: {rss_peak_mb:.1f} MB")
    for a in arms_out:
        p = a["perf"]
        print(
            f"  {a['armName']:24s} | WER14={a['meanWERAll14']*100:4.2f}% "
            f"(T6={a['today6WER']*100:4.2f}% C8={a['curated8WER']*100:4.2f}%) "
            f"| terms={a['termMatched']}/{a['termTotal']} sil={a['silenceHallucinations']}/{a['silenceTotal']} "
            f"leaks={a['leakTermHits']} | enc={p['meanEncoderMs']:5.1f}ms pre={p['meanPrefillMs']:4.1f}ms "
            f"dec={p['meanDecodeMs']:5.1f}ms | p50={p['p50TotalMs']:5.1f}ms post={p['p50PostHangoverMs']:5.1f}ms "
            f"E2E-Full={p['e2eVAD750FullMs']:6.1f}ms E2E-Pre={p['e2eVAD750HangoverMs']:6.1f}ms "
            f"xRT={p['realtimeFactorX']:4.1f}x tok/s={p['decodeTokPerSec']:5.1f}"
        )
    print(f"Wrote {args.out_json}")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Eval & benchmark Pure-ANE CoreML V2 Cohere 2 Nano.")
    ap.add_argument("--bundle-dir", type=pathlib.Path, default=DEFAULT_BUNDLE_DIR)
    ap.add_argument("--vad-path", type=pathlib.Path, default=DEFAULT_VAD_PATH)
    ap.add_argument("--vad-threshold", type=float, default=0.5)
    ap.add_argument("--vad-min-frames", type=int, default=3)
    ap.add_argument("--ctx-score", type=float, default=ev.DEFAULT_CONTEXT_SCORE)
    ap.add_argument("--compute-units", choices=["cpu_and_ne", "all", "cpu_only"], default="cpu_and_ne")
    ap.add_argument("--de-wav", type=pathlib.Path, default=pathlib.Path("/tmp/skydive-asr-eval/de_test.wav"))
    ap.add_argument("--out-json", type=pathlib.Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args(argv)
    run_eval_and_bench(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
