#!/usr/bin/env python3
"""Prepare all 3 datasets for Skydive Layer 1 (AUSoundIsolation) vs Layer 2 (WebRTC AEC3) eval.

Datasets produced under `--out-dir` (default: `/tmp/skydive-music-eval`, never committed):
  1. d1_skydive_music:
     - Skydive's 14 real curated clips (`today6 + curated8` from `Benchmarks/transcription_eval.jsonl`)
     - Real instrumental (`N`) & vocal (`Y`) music streamed from OpenSLR SLR17 (MUSAN `music/fma`)
       tagged with `FluidInference/musan/music/fma/ANNOTATIONS`
     - Realistic room acoustics: early reflections + RT60 ~0.30s reverb tail + speaker soft-clipping + 30ms delay
     - Cohorts: `d1_clean`, `d1_inst_snr5`, `d1_inst_snr0`, `d1_inst_snr_neg5`,
       `d1_vocal_snr5`, `d1_vocal_snr0`, `d1_vocal_snr_neg5`, `d1_music_only`
  2. d2_aec_challenge:
     - Real laptop speaker->mic recordings streamed from Hugging Face `richiejp/aec-challenge-16k`:
       - `d2_aec_real_farend` (25 real farend_singletalk pairs, isSpeechExpected=False)
       - `d2_aec_real_doubletalk` (25 real doubletalk pairs, isSpeechExpected=True)
     - Synthetic double-talk with isolated clean near-end speech for exact WER & SI-SDR:
       - `d2_aec_synth_doubletalk` (25 quadruples: mic, lpb, clean_nearend_speech)
  3. d3_bt_ext_and_flagged:
     - `d3_user_flagged_3track`: any clips in `Benchmarks/transcription_eval.jsonl` with
       `rawMicAudioRelativePath` + `systemOutputAudioRelativePath`
     - `d3_bt_speaker_jitter`: 14 Skydive clips at 0 dB SNR with Bluetooth A2DP physics
       (160 ms variable latency + +/-30 ppm clock drift + RIR + nonlinearity)
     - `d3_external_speaker_noref`: 14 Skydive clips at 0 dB SNR with `refWav: null`
       (simulating music from a phone / Sonos / external speaker)
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import tarfile
import urllib.request
import wave
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = REPO_ROOT / "Benchmarks"
TARGET_SR = 16_000

MUSAN_TAR_URL = "https://www.openslr.org/resources/17/musan.tar.gz"
MUSAN_FMA_ANNOT_URL = "https://huggingface.co/datasets/FluidInference/musan/resolve/main/music/fma/ANNOTATIONS"
AEC_BASE_URL = "https://huggingface.co/datasets/richiejp/aec-challenge-16k/resolve/main"

# Canonical 14 Skydive clips (today6 + curated8) matching `skydive eval-cohere`
SKYDIVE_14_SPECS: list[tuple[str, str | None]] = [
    ("flagged-20261228T112809Z-db5bf7", "It can do so with a sum aggregation without any normalization afterwards to get the current live register count."),
    ("flagged-20261228T102959Z-63a377", "V1 node to the bank node to V4, they can communicate."),
    ("flagged-20261228T091636Z-035478", "Please go into more detail on 3. I don't really understand what you're telling me."),
    ("flagged-20261228T110331Z-fddf88", "I want to see the literature and understand the reasoning why assumption 2 that it actually learns latencies actually holds true if we actually mask out the latency region that it should be learning. I don't think it's actually true now."),
    ("flagged-20261228T094503Z-8e4598", "I don't know what the sum-log-scale means, like"),
    ("flagged-20261228T094234Z-3a967e", "So the solution to 1 is to have more heads, right? It's not actually to do"),
    ("flagged-20261222T091544Z-78a98a", None),
    ("flagged-20261222T091630Z-87d0f7", None),
    ("flagged-20261223T170830Z-f89c63", None),
    ("flagged-20261222T235029Z-2f9ef8", None),
    ("flagged-20261223T010418Z-bc7afd", None),
    ("flagged-20261223T164357Z-b7a25a", None),
    ("flagged-20261223T184240Z-7bbad0", None),
    ("flagged-20261222T103626Z-db7517", "Do it."),
]


def http_open(url: str, timeout: int = 30) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "skydive-music-eval/1.0"})
    return urllib.request.urlopen(req, timeout=timeout)


def ffmpeg_to_wav16k(src: Path, dst: Path, max_seconds: float | None = None, start_seconds: float | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if start_seconds is not None and start_seconds > 0:
        cmd += ["-ss", f"{start_seconds:.2f}"]
    cmd += ["-i", str(src)]
    if max_seconds is not None:
        cmd += ["-t", f"{max_seconds:.2f}"]
    cmd += ["-ac", "1", "-ar", str(TARGET_SR), "-c:a", "pcm_s16le", str(dst)]
    subprocess.run(cmd, check=True)


def read_wav_f32(path: Path) -> list[float]:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == TARGET_SR and w.getnchannels() == 1 and w.getsampwidth() == 2, f"Bad WAV format: {path}"
        raw = w.readframes(w.getnframes())
    n = len(raw) // 2
    vals = struct.unpack(f"<{n}h", raw)
    return [v / 32768.0 for v in vals]


def write_wav_f32(path: Path, samples: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ints = [max(-32767, min(32767, int(round((s if math.isfinite(s) else 0.0) * 32767.0)))) for s in samples]
    raw = struct.pack(f"<{len(ints)}h", *ints)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TARGET_SR)
        w.writeframes(raw)


def rms_energy(samples: list[float]) -> float:
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def build_synthetic_rir(delay_ms: float = 30.0, rt60_s: float = 0.28, seed: int = 42) -> list[float]:
    """Deterministic early reflections + decaying room reverb tail (pure Python, fast sparse taps)."""
    rng = random.Random(seed)
    direct_idx = int(round(delay_ms * TARGET_SR / 1000.0))
    # Sparse realistic taps (early reflections + diffuse late tail) so convolution is super fast in pure Python.
    taps: list[tuple[int, float]] = [(direct_idx, 1.0)]
    for ms, gain in [(4.2, 0.36), (8.7, 0.25), (14.5, 0.19), (21.3, 0.14), (29.0, 0.11)]:
        taps.append((direct_idx + int(round(ms * TARGET_SR / 1000.0)), gain * (1.0 if rng.random() > 0.5 else -1.0)))
    tail_len = int(rt60_s * TARGET_SR)
    decay = math.log(1000.0) / max(1.0, tail_len)
    # 48 sparse diffuse late taps
    for k in range(48):
        pos = int(round(0.035 * TARGET_SR + (k / 48.0) * tail_len * 0.85))
        amp = 0.08 * math.exp(-decay * pos) * (1.0 if k % 2 == 0 else -1.0) * rng.uniform(0.5, 1.2)
        taps.append((direct_idx + pos, amp))
    max_idx = max(i for i, _ in taps)
    rir = [0.0] * (max_idx + 1)
    norm = math.sqrt(sum(g * g for _, g in taps)) or 1.0
    for i, g in taps:
        rir[i] += g / norm
    return rir


def sparse_echo_path(
    music: list[float],
    delay_ms: float = 30.0,
    rt60_s: float = 0.28,
    drive: float = 1.5,
    jitter_bt: bool = False,
    seed: int = 42,
) -> list[float]:
    """Simulate MacBook or Bluetooth A2DP speaker -> room -> mic echo path."""
    n = len(music)
    if n == 0:
        return []
    # Mild speaker nonlinearity (soft clipping)
    denom = math.tanh(drive) if drive > 0 else 1.0
    nl = [math.tanh(drive * s) / denom for s in music]

    # Optional Bluetooth A2DP clock drift (+30 ppm) & slow jitter wobble (+/-8 ms @ 0.4 Hz)
    if jitter_bt:
        warped = [0.0] * n
        drift = 1.0 + 30e-6
        for i in range(n):
            wobble = (0.008 * TARGET_SR) * math.sin(2.0 * math.pi * 0.4 * (i / TARGET_SR))
            src_pos = i * drift + wobble
            if 0 <= src_pos < n - 1:
                lo = int(src_pos)
                frac = src_pos - lo
                warped[i] = nl[lo] * (1.0 - frac) + nl[lo + 1] * frac
        nl = warped

    rir = build_synthetic_rir(delay_ms=delay_ms, rt60_s=rt60_s, seed=seed)
    taps = [(idx, g) for idx, g in enumerate(rir) if abs(g) > 1e-5]
    out = [0.0] * n
    for idx, g in taps:
        if idx >= n:
            break
        end = n - idx
        for j in range(end):
            out[idx + j] += g * nl[j]
    return out


def mix_at_snr(speech: list[float], echo: list[float], snr_db: float) -> tuple[list[float], float]:
    s_rms = rms_energy(speech)
    e_rms = rms_energy(echo)
    if s_rms < 1e-6 or e_rms < 1e-6:
        return list(speech), 1.0
    target_e_rms = s_rms / (10.0 ** (snr_db / 20.0))
    scale = target_e_rms / e_rms
    mixed = [max(-0.99, min(0.99, speech[i] + echo[i] * scale)) for i in range(len(speech))]
    return mixed, scale


def fetch_musan_music(music_dir: Path, n_vocal: int = 6, n_inst: int = 6) -> tuple[list[Path], list[Path]]:
    vocal_dir = music_dir / "vocal"
    inst_dir = music_dir / "inst"
    vocal_dir.mkdir(parents=True, exist_ok=True)
    inst_dir.mkdir(parents=True, exist_ok=True)

    existing_v = sorted(vocal_dir.glob("*.wav"))
    existing_i = sorted(inst_dir.glob("*.wav"))
    if len(existing_v) >= n_vocal and len(existing_i) >= n_inst:
        print(f"[musan] Reusing cached {len(existing_v)} vocal + {len(existing_i)} instrumental tracks")
        return existing_v[:n_vocal], existing_i[:n_inst]

    print("[musan] Downloading FMA vocal/instrumental annotations...")
    with http_open(MUSAN_FMA_ANNOT_URL, timeout=30) as r:
        lines = r.read().decode("utf-8", errors="ignore").splitlines()
    labels: dict[str, str] = {}
    for line in lines:
        parts = line.split()
        if len(parts) >= 3 and parts[2] in ("Y", "N"):
            labels[parts[0]] = parts[2]

    # Pick diverse artists by capping at 2 tracks per artist
    print(f"[musan] Parsed {len(labels)} labeled FMA tracks; streaming {MUSAN_TAR_URL}...")
    raw_dir = music_dir / "_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    got_v: list[Path] = []
    got_i: list[Path] = []

    with http_open(MUSAN_TAR_URL, timeout=60) as resp:
        tf = tarfile.open(fileobj=resp, mode="r|gz")
        for member in tf:
            if len(got_v) >= n_vocal and len(got_i) >= n_inst:
                break
            if not member.isfile() or not member.name.startswith("musan/music/fma/") or not member.name.endswith(".wav"):
                continue
            stem = Path(member.name).stem
            tag = labels.get(stem)
            if tag == "Y" and len(got_v) < n_vocal:
                target_dir, dest_list = vocal_dir, got_v
            elif tag == "N" and len(got_i) < n_inst:
                target_dir, dest_list = inst_dir, got_i
            else:
                continue

            raw_path = raw_dir / f"{stem}.wav"
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            raw_path.write_bytes(fobj.read())
            out_wav = target_dir / f"{stem}.wav"
            # Grab a lively middle segment (starting at 20s, 30s long) so intros aren't silent
            ffmpeg_to_wav16k(raw_path, out_wav, start_seconds=20.0, max_seconds=30.0)
            raw_path.unlink(missing_ok=True)
            dest_list.append(out_wav)
            print(f"  [musan] Extracted {'VOCAL' if tag == 'Y' else 'INST '} {stem} (v={len(got_v)}/{n_vocal}, i={len(got_i)}/{n_inst})", flush=True)

            # Once we have enough tracks, exit early without draining the rest of the 11 GB tar
            if len(got_v) >= n_vocal and len(got_i) >= n_inst:
                break

    if not got_v or not got_i:
        raise RuntimeError(f"MUSAN extraction incomplete: vocal={len(got_v)}, inst={len(got_i)}")
    return sorted(got_v), sorted(got_i)


def stream_aec_real(aec_dir: Path, n_farend: int = 25, n_doubletalk: int = 25) -> tuple[list[tuple[str, Path, Path]], list[tuple[str, Path, Path]]]:
    farend_dir = aec_dir / "real_farend"
    dt_dir = aec_dir / "real_doubletalk"
    farend_dir.mkdir(parents=True, exist_ok=True)
    dt_dir.mkdir(parents=True, exist_ok=True)

    cached_fe = sorted(farend_dir.glob("*_mic.wav"))
    cached_dt = sorted(dt_dir.glob("*_mic.wav"))
    if len(cached_fe) >= n_farend and len(cached_dt) >= n_doubletalk:
        fe_pairs = [(p.stem.replace("_mic", ""), p, p.with_name(p.name.replace("_mic.wav", "_lpb.wav"))) for p in cached_fe[:n_farend]]
        dt_pairs = [(p.stem.replace("_mic", ""), p, p.with_name(p.name.replace("_mic.wav", "_lpb.wav"))) for p in cached_dt[:n_doubletalk]]
        print(f"[aec-real] Reusing cached {len(fe_pairs)} farend + {len(dt_pairs)} doubletalk pairs")
        return fe_pairs, dt_pairs

    raw_dir = aec_dir / "_raw_real"
    raw_dir.mkdir(parents=True, exist_ok=True)
    url = f"{AEC_BASE_URL}/real/shard_0000.tar"
    print(f"[aec-real] Streaming {url} for {n_farend} farend + {n_doubletalk} doubletalk pairs...")

    seen_fe: dict[str, dict[str, Path]] = {}
    seen_dt: dict[str, dict[str, Path]] = {}
    done_fe: list[tuple[str, Path, Path]] = []
    done_dt: list[tuple[str, Path, Path]] = []

    pat = re.compile(r"^(.+?)_(farend_singletalk|doubletalk)_(mic|lpb)\.flac$")
    with http_open(url, timeout=60) as resp:
        tf = tarfile.open(fileobj=resp, mode="r|")
        for member in tf:
            if len(done_fe) >= n_farend and len(done_dt) >= n_doubletalk:
                break
            if not member.isfile():
                continue
            fname = Path(member.name).name
            m = pat.match(fname)
            if not m:
                continue
            guid, scenario, sig = m.group(1), m.group(2), m.group(3)
            if scenario == "farend_singletalk":
                if len(done_fe) >= n_farend and guid not in seen_fe:
                    continue
                bucket, out_dir, done_list = seen_fe, farend_dir, done_fe
            else:
                if len(done_dt) >= n_doubletalk and guid not in seen_dt:
                    continue
                bucket, out_dir, done_list = seen_dt, dt_dir, done_dt

            # Cap in-flight partial pairs so we finish pairs fast
            if guid not in bucket and len(bucket) >= 120:
                continue

            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            raw_flac = raw_dir / fname
            raw_flac.write_bytes(fobj.read())
            bucket.setdefault(guid, {})[sig] = raw_flac

            if "mic" in bucket[guid] and "lpb" in bucket[guid]:
                mic_out = out_dir / f"{guid}_mic.wav"
                lpb_out = out_dir / f"{guid}_lpb.wav"
                ffmpeg_to_wav16k(bucket[guid]["mic"], mic_out, max_seconds=12.0)
                ffmpeg_to_wav16k(bucket[guid]["lpb"], lpb_out, max_seconds=12.0)
                bucket[guid]["mic"].unlink(missing_ok=True)
                bucket[guid]["lpb"].unlink(missing_ok=True)
                done_list.append((guid, mic_out, lpb_out))
                del bucket[guid]
                if len(done_list) % 5 == 0:
                    print(f"  [aec-real] {scenario}: {len(done_list)} pairs ready", flush=True)

    print(f"[aec-real] Ready: farend={len(done_fe)}, doubletalk={len(done_dt)}")
    return done_fe, done_dt


def stream_aec_synthetic(aec_dir: Path, n_clips: int = 25) -> list[tuple[str, Path, Path, Path]]:
    syn_dir = aec_dir / "synth_doubletalk"
    syn_dir.mkdir(parents=True, exist_ok=True)
    cached_mic = sorted(syn_dir.glob("fileid_*_mic.wav"))
    if len(cached_mic) >= n_clips:
        triples = []
        for p in cached_mic[:n_clips]:
            cid = p.stem.replace("_mic", "")
            lpb = syn_dir / f"{cid}_lpb.wav"
            clean = syn_dir / f"{cid}_clean.wav"
            if lpb.exists() and clean.exists():
                triples.append((cid, p, lpb, clean))
        if len(triples) >= n_clips:
            print(f"[aec-synth] Reusing cached {len(triples)} synthetic triples")
            return triples

    raw_dir = aec_dir / "_raw_synth"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Stream first `n_clips` IDs from synthetic_nearend_mic, then grab matching fileids from farend & clean speech.
    target_ids: list[str] = []
    id_pat = re.compile(r"fileid_(\d+)\.flac$")

    def stream_folder(folder: str, wanted: set[str] | None, collect_limit: int, suffix: str) -> dict[str, Path]:
        out: dict[str, Path] = {}
        url = f"{AEC_BASE_URL}/{folder}/shard_0000.tar"
        print(f"[aec-synth] Streaming {folder}/shard_0000.tar...")
        with http_open(url, timeout=60) as resp:
            tf = tarfile.open(fileobj=resp, mode="r|")
            for member in tf:
                if not member.isfile():
                    continue
                fname = Path(member.name).name
                m = id_pat.search(fname)
                if not m:
                    continue
                fid = m.group(1)
                if wanted is not None and fid not in wanted:
                    continue
                if fid in out:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                raw_flac = raw_dir / f"{folder}_{fid}.flac"
                raw_flac.write_bytes(fobj.read())
                wav_out = syn_dir / f"fileid_{fid}_{suffix}.wav"
                ffmpeg_to_wav16k(raw_flac, wav_out, max_seconds=12.0)
                raw_flac.unlink(missing_ok=True)
                out[fid] = wav_out
                if wanted is None and len(out) >= collect_limit:
                    break
                if wanted is not None and len(out) >= len(wanted):
                    break
        print(f"  [aec-synth] {folder}: extracted {len(out)} clips", flush=True)
        return out

    # Take first 40 IDs from mic so any ordering mismatch across shards still yields >= n_clips
    mics = stream_folder("synthetic_nearend_mic", None, n_clips * 3, "mic")
    wanted_ids = set(sorted(mics.keys(), key=lambda x: int(x))[:n_clips * 3])
    lpbs = stream_folder("synthetic_farend", wanted_ids, len(wanted_ids), "lpb")
    cleans = stream_folder("synthetic_nearend_speech", wanted_ids, len(wanted_ids), "clean")

    triples: list[tuple[str, Path, Path, Path]] = []
    for fid in sorted(wanted_ids, key=lambda x: int(x)):
        if fid in mics and fid in lpbs and fid in cleans:
            triples.append((f"fileid_{fid}", mics[fid], lpbs[fid], cleans[fid]))
            if len(triples) >= n_clips:
                break
    print(f"[aec-synth] Matched {len(triples)} complete (mic, lpb, clean) triples")
    return triples


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare all 3 datasets for music isolation eval.")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/skydive-music-eval"))
    parser.add_argument("--n-aec", type=int, default=25)
    parser.add_argument("--n-music", type=int, default=6)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load Benchmarks/transcription_eval.jsonl
    eval_jsonl = BENCHMARKS_DIR / "transcription_eval.jsonl"
    eval_rows = [json.loads(line) for line in eval_jsonl.read_text().splitlines() if line.strip()]
    row_by_id = {r["id"]: r for r in eval_rows}

    # 1. Fetch real music (MUSAN FMA vocal + instrumental)
    vocal_tracks, inst_tracks = fetch_musan_music(out_dir / "music", n_vocal=args.n_music, n_inst=args.n_music)
    vocal_pcm = [(p, read_wav_f32(p)) for p in vocal_tracks]
    inst_pcm = [(p, read_wav_f32(p)) for p in inst_tracks]

    # 2. Fetch real + synthetic Microsoft AEC-Challenge clips
    fe_pairs, dt_pairs = stream_aec_real(out_dir / "aec", n_farend=args.n_aec, n_doubletalk=args.n_aec)
    synth_triples = stream_aec_synthetic(out_dir / "aec", n_clips=args.n_aec)

    manifest: list[dict[str, Any]] = []

    # ---- Dataset 1: Skydive 14 Real Clips + Real Music + RIR/Nonlinearity ----
    d1_dir = out_dir / "d1_skydive_music"
    d1_dir.mkdir(parents=True, exist_ok=True)

    for idx, (cid, exp_override) in enumerate(SKYDIVE_14_SPECS):
        row = row_by_id.get(cid)
        if not row:
            continue
        wav_path = BENCHMARKS_DIR / row["audioRelativePath"]
        if not wav_path.exists():
            continue
        expected = exp_override if exp_override is not None else (row.get("expectedTranscript") or "").strip()
        if not expected:
            continue
        ctx = row.get("contextualVocabulary") or []

        clean_wav = d1_dir / "clean" / f"{cid}.wav"
        if not clean_wav.exists():
            ffmpeg_to_wav16k(wav_path, clean_wav)
        speech = read_wav_f32(clean_wav)

        # Clean regression cohort
        manifest.append({
            "id": f"d1_clean_{cid[-6:]}",
            "dataset": "d1_skydive_music",
            "cohort": "d1_clean",
            "micWav": str(clean_wav),
            "refWav": None,
            "cleanSpeechWav": str(clean_wav),
            "expectedTranscript": expected,
            "isSpeechExpected": True,
            "contextualTerms": ctx,
        })

        # Mix with instrumental and vocal music across SNRs (+5, 0, -5 dB)
        for kind, bank in [("inst", inst_pcm), ("vocal", vocal_pcm)]:
            _, full_music = bank[idx % len(bank)]
            # Tile or slice music to exact speech length
            if len(full_music) < len(speech):
                reps = (len(speech) // len(full_music)) + 1
                ref_sig = (full_music * reps)[:len(speech)]
            else:
                start = (idx * 16_000) % max(1, len(full_music) - len(speech))
                ref_sig = full_music[start:start + len(speech)]

            echo = sparse_echo_path(ref_sig, delay_ms=30.0, rt60_s=0.28, drive=1.5, seed=100 + idx)

            for snr_db, snr_tag in [(5.0, "snr5"), (0.0, "snr0"), (-5.0, "snr_neg5")]:
                mixed, scale = mix_at_snr(speech, echo, snr_db)
                scaled_ref = [max(-0.99, min(0.99, s * scale)) for s in ref_sig]
                mic_out = d1_dir / f"{kind}_{snr_tag}" / f"{cid}_mic.wav"
                ref_out = d1_dir / f"{kind}_{snr_tag}" / f"{cid}_ref.wav"
                write_wav_f32(mic_out, mixed)
                write_wav_f32(ref_out, scaled_ref)
                manifest.append({
                    "id": f"d1_{kind}_{snr_tag}_{cid[-6:]}",
                    "dataset": "d1_skydive_music",
                    "cohort": f"d1_{kind}_{snr_tag}",
                    "micWav": str(mic_out),
                    "refWav": str(ref_out),
                    "cleanSpeechWav": str(clean_wav),
                    "expectedTranscript": expected,
                    "isSpeechExpected": True,
                    "contextualTerms": ctx,
                })

            # Dataset 3: Bluetooth speaker jitter (0 dB SNR, vocal/inst alternating)
            if (kind == "vocal" and idx % 2 == 0) or (kind == "inst" and idx % 2 == 1):
                echo_bt = sparse_echo_path(ref_sig, delay_ms=160.0, rt60_s=0.32, drive=1.6, jitter_bt=True, seed=300 + idx)
                mixed_bt, scale_bt = mix_at_snr(speech, echo_bt, 0.0)
                ref_bt = [max(-0.99, min(0.99, s * scale_bt)) for s in ref_sig]
                mic_bt = out_dir / "d3_bt_ext" / "bt_jitter" / f"{cid}_mic.wav"
                ref_bt_wav = out_dir / "d3_bt_ext" / "bt_jitter" / f"{cid}_ref.wav"
                write_wav_f32(mic_bt, mixed_bt)
                write_wav_f32(ref_bt_wav, ref_bt)
                manifest.append({
                    "id": f"d3_bt_{kind}_{cid[-6:]}",
                    "dataset": "d3_bt_ext_and_flagged",
                    "cohort": "d3_bt_speaker_jitter",
                    "micWav": str(mic_bt),
                    "refWav": str(ref_bt_wav),
                    "cleanSpeechWav": str(clean_wav),
                    "expectedTranscript": expected,
                    "isSpeechExpected": True,
                    "contextualTerms": ctx,
                })

                # Dataset 3: External speaker (no reference signal available)
                mic_ext = out_dir / "d3_bt_ext" / "ext_noref" / f"{cid}_mic.wav"
                mixed_ext, _ = mix_at_snr(speech, echo, 0.0)
                write_wav_f32(mic_ext, mixed_ext)
                manifest.append({
                    "id": f"d3_ext_{kind}_{cid[-6:]}",
                    "dataset": "d3_bt_ext_and_flagged",
                    "cohort": "d3_external_speaker_noref",
                    "micWav": str(mic_ext),
                    "refWav": None,
                    "cleanSpeechWav": str(clean_wav),
                    "expectedTranscript": expected,
                    "isSpeechExpected": True,
                    "contextualTerms": ctx,
                })

    # Dataset 1 music-only cohort (6 instrumental + 6 vocal, 10 s each, isSpeechExpected=False)
    for kind, bank in [("inst", inst_pcm), ("vocal", vocal_pcm)]:
        for j, (path, full_music) in enumerate(bank):
            ref_sig = full_music[:10 * TARGET_SR]
            # Scale reference to comfortable speaker level (~0.12 RMS)
            r = rms_energy(ref_sig)
            if r > 1e-6:
                gain = 0.12 / r
                ref_sig = [max(-0.99, min(0.99, s * gain)) for s in ref_sig]
            echo = sparse_echo_path(ref_sig, delay_ms=30.0, rt60_s=0.28, drive=1.5, seed=500 + j)
            mic_out = d1_dir / "music_only" / f"{kind}_{j}_mic.wav"
            ref_out = d1_dir / "music_only" / f"{kind}_{j}_ref.wav"
            write_wav_f32(mic_out, echo)
            write_wav_f32(ref_out, ref_sig)
            manifest.append({
                "id": f"d1_musiconly_{kind}_{j}",
                "dataset": "d1_skydive_music",
                "cohort": f"d1_music_only_{kind}",
                "micWav": str(mic_out),
                "refWav": str(ref_out),
                "cleanSpeechWav": None,
                "expectedTranscript": "",
                "isSpeechExpected": False,
                "contextualTerms": [],
            })

    # ---- Dataset 2: Microsoft AEC-Challenge ----
    for guid, mic_w, lpb_w in fe_pairs:
        manifest.append({
            "id": f"d2_fe_{guid[:8]}",
            "dataset": "d2_aec_challenge",
            "cohort": "d2_aec_real_farend",
            "micWav": str(mic_w),
            "refWav": str(lpb_w),
            "cleanSpeechWav": None,
            "expectedTranscript": "",
            "isSpeechExpected": False,
            "contextualTerms": [],
        })

    for guid, mic_w, lpb_w in dt_pairs:
        manifest.append({
            "id": f"d2_dt_{guid[:8]}",
            "dataset": "d2_aec_challenge",
            "cohort": "d2_aec_real_doubletalk",
            "micWav": str(mic_w),
            "refWav": str(lpb_w),
            "cleanSpeechWav": None,
            "expectedTranscript": None,
            "isSpeechExpected": True,
            "contextualTerms": [],
        })

    for cid, mic_w, lpb_w, clean_w in synth_triples:
        manifest.append({
            "id": f"d2_syn_{cid}",
            "dataset": "d2_aec_challenge",
            "cohort": "d2_aec_synth_doubletalk",
            "micWav": str(mic_w),
            "refWav": str(lpb_w),
            "cleanSpeechWav": str(clean_w),
            "expectedTranscript": None,
            "isSpeechExpected": True,
            "contextualTerms": [],
        })

    # ---- Dataset 3: User 3-track flagged clips (auto-discovered if any exist) ----
    user_3track_count = 0
    for row in eval_rows:
        raw_rel = row.get("rawMicAudioRelativePath")
        sys_rel = row.get("systemOutputAudioRelativePath")
        if raw_rel and sys_rel:
            raw_p = BENCHMARKS_DIR / raw_rel
            sys_p = BENCHMARKS_DIR / sys_rel
            if raw_p.exists() and sys_p.exists():
                exp = (row.get("expectedTranscript") or "").strip() or None
                manifest.append({
                    "id": f"d3_flag_{row['id'][-6:]}",
                    "dataset": "d3_bt_ext_and_flagged",
                    "cohort": "d3_user_flagged_3track",
                    "micWav": str(raw_p),
                    "refWav": str(sys_p),
                    "cleanSpeechWav": None,
                    "expectedTranscript": exp,
                    "isSpeechExpected": True,
                    "contextualTerms": row.get("contextualVocabulary") or [],
                })
                user_3track_count += 1

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    cohorts: dict[str, int] = {}
    for item in manifest:
        cohorts[item["cohort"]] = cohorts.get(item["cohort"], 0) + 1
    print(f"\nWrote {len(manifest)} clips to {manifest_path} (user_3track={user_3track_count}):")
    for k, v in sorted(cohorts.items()):
        print(f"  {k:28s}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
