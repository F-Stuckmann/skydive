#!/usr/bin/env python3
"""Reusable Word Error Rate (WER) evaluation harness for Skydive flagged clips.

Compares candidate open-source ASR models against Skydive's current production
default (`Whisper Large v3 + Turbo Spec V2`, 62-token context prompt, Pure ANE
and GPU-Enc variants) using the exact canonical normalization, Levenshtein WER,
and whole-word term recall formulas from:
  - Sources/SkydiveCore/Telemetry/FlaggedDatasetCuration.swift
  - Sources/SkydiveCore/Eval/NNEvaluator.swift
  - Sources/SkydiveCLI/SkydiveCLI.swift (lines 1026-1085)

Supports independent per-model runs (one `macq` job per `--arm`) writing shard
JSONs to `Benchmarks/results/asr_wer_flags_<arm>.json`, plus `--aggregate` to
combine shards with existing Skydive default baseline JSONs.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "Benchmarks"
DEFAULT_RESULTS_DIR = DEFAULT_BENCHMARKS_DIR / "results"


# ---------------------------------------------------------------------------
# Graceful macq native logging fallback
# ---------------------------------------------------------------------------

class _NullProgress:
    def __init__(self, total: int, desc: str = "", echo: bool = True) -> None:
        self.total = total
        self.desc = desc
        self.echo = echo

    def __enter__(self) -> "_NullProgress":
        return self

    def __exit__(self, *_: Any) -> None:
        return None

    def update(self, step: int, msg: str = "") -> None:
        if self.echo:
            print(f"[macq:progress] {step}/{self.total} msg={msg}", file=sys.stderr, flush=True)


class _NullJobLogger:
    def __init__(self, prefix: str = "eval") -> None:
        self.prefix = prefix

    @contextlib.contextmanager
    def phase(self, phase_name: str, msg: str = "") -> Iterator[None]:
        print(f"[macq:phase] {phase_name}", file=sys.stderr, flush=True)
        if msg:
            print(f"[macq:progress] msg={msg}", file=sys.stderr, flush=True)
        yield

    def progress(self, total: int, desc: str = "", echo: bool = True) -> _NullProgress:
        return _NullProgress(total=total, desc=desc, echo=echo)

    def info(self, msg: str) -> None:
        print(f"[{self.prefix}] {msg}", flush=True)

    def warning(self, msg: str) -> None:
        print(f"[{self.prefix}] WARN: {msg}", file=sys.stderr, flush=True)


def make_logger(prefix: str) -> Any:
    try:
        from mac_work_scheduler import get_job_logger  # type: ignore

        return get_job_logger(prefix)
    except Exception:
        return _NullJobLogger(prefix)


# ---------------------------------------------------------------------------
# Canonical normalization, WER, term recall, and hallucination checks
# ---------------------------------------------------------------------------

def normalize_for_comparison(text: str) -> str:
    """Exact port of TranscriptConsensusAnalyzer.normalizeForComparison(.normalizedWords)."""
    trimmed = text.strip()
    if not trimmed:
        return ""

    unified = (
        trimmed
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201C", '"')
        .replace("\u201D", '"')
        .replace("\u2014", " ")
        .replace("\u2013", " ")
    )
    lower = unified.lower()
    tokens: list[str] = []
    current: list[str] = []

    def flush() -> None:
        cleaned = "".join(current).strip("'-")
        if cleaned:
            tokens.append(cleaned)
        current.clear()

    for ch in lower:
        if ch.isalnum() or ch == "'":
            current.append(ch)
        else:
            flush()
    flush()
    return " ".join(tokens)


def levenshtein_edits(ref_words: list[str], hyp_words: list[str]) -> tuple[int, int]:
    """Return (edit_distance, ref_word_count) between normalized word sequences."""
    m = len(ref_words)
    n = len(hyp_words)
    if m == 0:
        return (n, 0)
    if n == 0:
        return (m, m)

    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        e_word = ref_words[i - 1]
        for j in range(1, n + 1):
            cost = 0 if e_word == hyp_words[j - 1] else 1
            del_cost = prev[j] + 1
            ins_cost = curr[j - 1] + 1
            sub_cost = prev[j - 1] + cost
            curr[j] = del_cost if del_cost <= ins_cost and del_cost <= sub_cost else (
                ins_cost if ins_cost <= sub_cost else sub_cost
            )
        prev, curr = curr, prev
    return (prev[n], m)


def word_error_rate(predicted: str, expected: str) -> float:
    """Exact port of EvalMetricsMath.wordErrorRate."""
    pred_words = normalize_for_comparison(predicted).split()
    exp_words = normalize_for_comparison(expected).split()
    if not exp_words and not pred_words:
        return 0.0
    if not exp_words or not pred_words:
        return 1.0
    edits, ref_len = levenshtein_edits(exp_words, pred_words)
    return float(edits) / float(ref_len)


def term_recall(predicted: str, target_terms: list[str]) -> tuple[int, int, float]:
    """Exact port of EvalMetricsMath.termRecall."""
    normalized_terms = [t for t in (normalize_for_comparison(x) for x in target_terms) if t]
    if not normalized_terms:
        return (0, 0, 1.0)
    norm_pred = normalize_for_comparison(predicted)
    padded_pred = f" {norm_pred} "
    matched = sum(1 for term in normalized_terms if f" {term} " in padded_pred)
    return (matched, len(normalized_terms), float(matched) / float(len(normalized_terms)))


def is_hallucinated_silence(predicted: str) -> bool:
    """True if normalized prediction on a silence/noise clip contains any spoken words."""
    return bool(normalize_for_comparison(predicted))


def leaked_terms(predicted: str, leak_check_terms: list[str]) -> list[str]:
    norm_pred = normalize_for_comparison(predicted)
    if not norm_pred:
        return []
    padded = f" {norm_pred} "
    hits: list[str] = []
    for term in leak_check_terms:
        norm_term = normalize_for_comparison(term)
        if norm_term and f" {norm_term} " in padded:
            hits.append(term)
    return hits


# ---------------------------------------------------------------------------
# Canonical 20-clip manifest (+ bonus extra1 approved Dec 28 clip)
# ---------------------------------------------------------------------------

ADVERSARIAL_LEAK_TERMS = [
    "Parakeet", "Canary", "Skydive", "Antigravity", "Google Colab",
    "Claude Code", "sum aggregation", "V1", "V4", "fix 1", "sLSE",
]

# Matches Sources/SkydiveCLI/SkydiveCLI.swift lines 1026-1085 verbatim.
CANONICAL_SPECS: list[dict[str, Any]] = [
    # Cohort 1 — Today's 6 synced speech clips (2026-12-28)
    {
        "id": "flagged-20261228T112809Z-db5bf7",
        "cohort": "today6",
        "expectedOverride": "It can do so with a sum aggregation without any normalization afterwards to get the current live register count.",
        "targetTerms": ["sum aggregation", "live register"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261228T102959Z-63a377",
        "cohort": "today6",
        "expectedOverride": "V1 node to the bank node to V4, they can communicate.",
        "targetTerms": ["V1", "bank node", "V4"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261228T091636Z-035478",
        "cohort": "today6",
        "expectedOverride": "Please go into more detail on 3. I don't really understand what you're telling me.",
        "targetTerms": ["more detail"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261228T110331Z-fddf88",
        "cohort": "today6",
        "expectedOverride": "I want to see the literature and understand the reasoning why assumption 2 that it actually learns latencies actually holds true if we actually mask out the latency region that it should be learning. I don't think it's actually true now.",
        "targetTerms": ["assumption 2", "latencies", "latency region"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261228T094503Z-8e4598",
        "cohort": "today6",
        "expectedOverride": "I don't know what the sum-log-scale means, like",
        "targetTerms": ["sum-log-scale"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261228T094234Z-3a967e",
        "cohort": "today6",
        "expectedOverride": "So the solution to 1 is to have more heads, right? It's not actually to do",
        "targetTerms": ["heads"],
        "leakCheckTerms": [],
    },
    # Cohort 2 — 8 earlier curated real-speech clips
    {
        "id": "flagged-20261222T091544Z-78a98a",
        "cohort": "curated8",
        "expectedOverride": None,
        "targetTerms": ["distillation", "thread"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261222T091630Z-87d0f7",
        "cohort": "curated8",
        "expectedOverride": None,
        "targetTerms": ["Colab"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261223T170830Z-f89c63",
        "cohort": "curated8",
        "expectedOverride": None,
        "targetTerms": ["Google Colab"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261222T235029Z-2f9ef8",
        "cohort": "curated8",
        "expectedOverride": None,
        "targetTerms": ["ridge"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261223T010418Z-bc7afd",
        "cohort": "curated8",
        "expectedOverride": None,
        "targetTerms": ["transformer", "baseline"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261223T164357Z-b7a25a",
        "cohort": "curated8",
        "expectedOverride": None,
        "targetTerms": ["higher tier", "lower tier"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261223T184240Z-7bbad0",
        "cohort": "curated8",
        "expectedOverride": None,
        "targetTerms": ["streaming"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261222T103626Z-db7517",
        "cohort": "curated8",
        "expectedOverride": "Do it.",
        "targetTerms": [],
        "leakCheckTerms": [],
    },
    # Cohort 3 — 6 silence / sigh / noise clips
    {
        "id": "flagged-20261224T103710Z-9085f2",
        "cohort": "leak6",
        "expectedOverride": "",
        "targetTerms": [],
        "leakCheckTerms": ADVERSARIAL_LEAK_TERMS,
    },
    {
        "id": "flagged-20261224T104409Z-2a54b5",
        "cohort": "leak6",
        "expectedOverride": "",
        "targetTerms": [],
        "leakCheckTerms": ADVERSARIAL_LEAK_TERMS,
    },
    {
        "id": "flagged-20261224T105200Z-a2cb5c",
        "cohort": "leak6",
        "expectedOverride": "",
        "targetTerms": [],
        "leakCheckTerms": ADVERSARIAL_LEAK_TERMS,
    },
    {
        "id": "flagged-20261224T110031Z-494330",
        "cohort": "leak6",
        "expectedOverride": "",
        "targetTerms": [],
        "leakCheckTerms": ADVERSARIAL_LEAK_TERMS,
    },
    {
        "id": "flagged-20261228T095427Z-39b07a",
        "cohort": "leak6",
        "expectedOverride": "",
        "targetTerms": [],
        "leakCheckTerms": ADVERSARIAL_LEAK_TERMS,
    },
    {
        "id": "flagged-20261228T093403Z-8a1c2d",
        "cohort": "leak6",
        "expectedOverride": "",
        "targetTerms": [],
        "leakCheckTerms": ADVERSARIAL_LEAK_TERMS,
    },
    # Bonus cohort — audio-verified Dec 28 approved clip (reported separately so overall14 stays apples-to-apples)
    {
        "id": "flagged-20261228T210303Z-92c76c",
        "cohort": "extra1",
        "expectedOverride": "Well, okay, that is a clutter word.",
        "targetTerms": [],
        "leakCheckTerms": [],
    },
]


@dataclass
class EvalClip:
    id: str
    cohort: str
    expected: str
    target_terms: list[str]
    leak_check_terms: list[str]
    wav_path: str


def load_manifest(benchmarks_dir: Path = DEFAULT_BENCHMARKS_DIR) -> list[EvalClip]:
    jsonl_path = benchmarks_dir / "transcription_eval.jsonl"
    by_id: dict[str, dict[str, Any]] = {}
    if jsonl_path.exists():
        for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line.startswith("{"):
                continue
            obj = json.loads(line)
            if obj.get("id"):
                by_id[obj["id"]] = obj

    clips: list[EvalClip] = []
    for spec in CANONICAL_SPECS:
        cid = spec["id"]
        row = by_id.get(cid, {})
        rel = row.get("audioRelativePath")
        if rel:
            wav_path = benchmarks_dir / rel
        else:
            slug = cid.removeprefix("flagged-")
            wav_path = benchmarks_dir / "samples" / "flagged" / slug / "utterance.wav"
        if not wav_path.exists():
            raise FileNotFoundError(f"Missing WAV for {cid}: {wav_path}")

        expected = (
            spec["expectedOverride"]
            if spec["expectedOverride"] is not None
            else str(row.get("expectedTranscript") or "")
        )
        clips.append(
            EvalClip(
                id=cid,
                cohort=spec["cohort"],
                expected=expected,
                target_terms=list(spec["targetTerms"]),
                leak_check_terms=list(spec["leakCheckTerms"]),
                wav_path=str(wav_path),
            )
        )
    return clips


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def score_clip_prediction(clip: EvalClip, predicted: str, error: str | None = None) -> dict[str, Any]:
    pred_clean = (predicted or "").strip()
    if clip.cohort == "leak6":
        hallucinated = is_hallucinated_silence(pred_clean)
        leaks = leaked_terms(pred_clean, clip.leak_check_terms)
        return {
            "id": clip.id,
            "cohort": clip.cohort,
            "expected": clip.expected,
            "predicted": pred_clean,
            "wer": None,
            "edits": None,
            "refWords": 0,
            "hypWords": len(normalize_for_comparison(pred_clean).split()),
            "matchedTerms": 0,
            "totalTerms": 0,
            "hallucinated": hallucinated,
            "leakedTerms": leaks,
            "error": error,
        }

    exp_words = normalize_for_comparison(clip.expected).split()
    hyp_words = normalize_for_comparison(pred_clean).split()
    wer = word_error_rate(pred_clean, clip.expected)
    edits, ref_len = levenshtein_edits(exp_words, hyp_words)
    matched, total, _ = term_recall(pred_clean, clip.target_terms)
    return {
        "id": clip.id,
        "cohort": clip.cohort,
        "expected": clip.expected,
        "predicted": pred_clean,
        "wer": wer,
        "edits": edits,
        "refWords": ref_len,
        "hypWords": len(hyp_words),
        "matchedTerms": matched,
        "totalTerms": total,
        "hallucinated": False,
        "leakedTerms": [],
        "error": error,
    }


def summarize_scored_clips(
    arm_name: str,
    model_id: str,
    context_mode: str,
    scored_clips: list[dict[str, Any]],
) -> dict[str, Any]:
    def mean_wer(items: list[dict[str, Any]]) -> float | None:
        vals = [float(x["wer"]) for x in items if x.get("wer") is not None]
        return (sum(vals) / len(vals)) if vals else None

    def corpus_wer(items: list[dict[str, Any]]) -> float | None:
        total_ref = sum(int(x.get("refWords") or 0) for x in items if x.get("wer") is not None)
        if total_ref == 0:
            return None
        total_edits = sum(int(x.get("edits") or 0) for x in items if x.get("wer") is not None)
        return float(total_edits) / float(total_ref)

    today6 = [c for c in scored_clips if c["cohort"] == "today6"]
    curated8 = [c for c in scored_clips if c["cohort"] == "curated8"]
    overall14 = today6 + curated8
    extra1 = [c for c in scored_clips if c["cohort"] == "extra1"]
    all15 = overall14 + extra1
    leak6 = [c for c in scored_clips if c["cohort"] == "leak6"]

    term_matched = sum(int(c.get("matchedTerms") or 0) for c in overall14)
    term_total = sum(int(c.get("totalTerms") or 0) for c in overall14)
    hallucinated_count = sum(1 for c in leak6 if c.get("hallucinated"))
    leak_term_hits = sum(len(c.get("leakedTerms") or []) for c in leak6)
    error_count = sum(1 for c in scored_clips if c.get("error"))

    return {
        "armName": arm_name,
        "modelId": model_id,
        "contextMode": context_mode,
        "meanWERAll14": mean_wer(overall14),
        "today6WER": mean_wer(today6),
        "curated8WER": mean_wer(curated8),
        "corpusWERAll14": corpus_wer(overall14),
        "extra1WER": mean_wer(extra1),
        "meanWERAll15": mean_wer(all15),
        "corpusWERAll15": corpus_wer(all15),
        "termMatched": term_matched,
        "termTotal": term_total,
        "termRecallRate": (float(term_matched) / float(term_total)) if term_total > 0 else 1.0,
        "silenceHallucinations": hallucinated_count,
        "silenceTotal": len(leak6),
        "leakTermHits": leak_term_hits,
        "errorCount": error_count,
        "clips": scored_clips,
    }


def write_arm_shard(results_dir: Path, shard_name: str, arms: list[dict[str, Any]], meta: dict[str, Any] | None = None) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"asr_wer_flags_{shard_name}.json"
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "shardName": shard_name,
        "metadata": meta or {},
        "arms": arms,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# Baseline ingestion from existing Skydive Whisper V2 Spec JSONs
# ---------------------------------------------------------------------------

def load_skydive_baseline_arms(results_dir: Path) -> list[dict[str, Any]]:
    sources = [
        (
            results_dir / "whisper_v2_spec_t16_ane.json",
            "large_v2_spec_hangover",
            "skydive_default_ane_62t",
            "Whisper Large v3 + Turbo Spec V2 (Pure ANE)",
            "62t prompt (production default)",
        ),
        (
            results_dir / "whisper_v2_spec_t16_ane.json",
            "turbo_v2_62t",
            "skydive_turbo_ane_62t",
            "Whisper Large v3 Turbo V2 (Pure ANE)",
            "62t prompt",
        ),
        (
            results_dir / "whisper_v2_spec_t16_gpu_enc.json",
            "large_v2_spec_hangover",
            "skydive_default_gpu_enc_62t",
            "Whisper Large v3 + Turbo Spec V2 (GPU-Enc)",
            "62t prompt",
        ),
        (
            results_dir / "whisper_ab_turbo_vs_large.json",
            "turbo_0t",
            "skydive_turbo_ane_0t",
            "Whisper Large v3 Turbo V1 (Pure ANE)",
            "0t prompt (existing baseline)",
        ),
        (
            results_dir / "whisper_ab_turbo_vs_large.json",
            "large_v3_0t",
            "skydive_large_v3_ane_0t",
            "Whisper Large v3 Full V1 (Pure ANE)",
            "0t prompt (existing baseline)",
        ),
    ]
    out: list[dict[str, Any]] = []
    for path, source_arm, display_arm, model_id, ctx_mode in sources:
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        matched_arm = next((a for a in data.get("arms", []) if a.get("armName") == source_arm), None)
        if not matched_arm:
            continue
        clips = matched_arm.get("clips", [])
        curated_wers = [float(c["wer"]) for c in clips if c.get("cohort") == "curated8" and c.get("wer") is not None]
        curated_mean = (sum(curated_wers) / len(curated_wers)) if curated_wers else None
        out.append({
            "armName": display_arm,
            "modelId": model_id,
            "contextMode": ctx_mode,
            "meanWERAll14": matched_arm.get("overallSpeechWER"),
            "today6WER": matched_arm.get("today6WER"),
            "curated8WER": curated_mean,
            "corpusWERAll14": None,  # source JSON did not persist raw predicted text / edit counts
            "extra1WER": None,
            "meanWERAll15": None,
            "corpusWERAll15": None,
            "termMatched": matched_arm.get("termMatched", 0),
            "termTotal": matched_arm.get("termTotal", 0),
            "termRecallRate": matched_arm.get("termRecallRate", 0.0),
            "silenceHallucinations": None,
            "silenceTotal": len([c for c in clips if c.get("cohort") == "leak6"]),
            "leakTermHits": matched_arm.get("leakCount", 0),
            "errorCount": 0,
            "sourceFile": str(path.name),
            "clips": clips,
        })
    return out


# ---------------------------------------------------------------------------
# Model runners
# ---------------------------------------------------------------------------

def parse_tinyasr_output(raw_stdout: str) -> str:
    """Parse JSON word-array lines emitted by tinyasr_cli into a clean transcript."""
    stripped = (raw_stdout or "").strip()
    if not stripped:
        return ""
    tokens: list[tuple[str, bool]] = []
    parsed_any_json = False
    for line in stripped.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("["):
            try:
                arr = json.loads(line)
                if isinstance(arr, list):
                    parsed_any_json = True
                    for item in arr:
                        if isinstance(item, dict) and "text" in item:
                            txt = str(item["text"])
                            join_flag = bool(item.get("join", False))
                            if txt:
                                tokens.append((txt, join_flag))
                    continue
            except json.JSONDecodeError:
                pass
        if not parsed_any_json:
            tokens.append((line, False))

    if not tokens:
        return ""
    parts: list[str] = []
    for txt, join_flag in tokens:
        if not parts or join_flag or txt in ("\n", "\n\n"):
            parts.append(txt)
        else:
            parts.append(" " + txt)
    return "".join(parts).strip()


def run_tinyasr(
    clips: list[EvalClip],
    tinyasr_bin: str,
    tinyasr_model: str,
    tinyasr_vad: str | None,
    lang: str,
    beam: int,
    log: Any,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    with log.phase("cpu", f"evaluating tinyasr ({lang}) on {len(clips)} clips"):
        with log.progress(total=len(clips), desc="tinyasr", echo=True) as prog:
            for idx, clip in enumerate(clips, 1):
                cmd = [
                    tinyasr_bin,
                    "--model", tinyasr_model,
                    "--lang", lang,
                    "--beam", str(beam),
                    "--wav", clip.wav_path,
                ]
                if tinyasr_vad:
                    cmd.extend(["--vad", tinyasr_vad])
                try:
                    proc = subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        timeout=120,
                        check=False,
                    )
                    if proc.returncode != 0:
                        err = (proc.stderr or proc.stdout).strip()[:300]
                        scored.append(score_clip_prediction(clip, "", error=f"exit {proc.returncode}: {err}"))
                    else:
                        text = parse_tinyasr_output(proc.stdout)
                        scored.append(score_clip_prediction(clip, text))
                except Exception as exc:
                    scored.append(score_clip_prediction(clip, "", error=str(exc)))
                prog.update(idx, msg=f"tinyasr {idx}/{len(clips)} {clip.id[-6:]}")

    arm = summarize_scored_clips(
        arm_name=f"tinyasr_{lang}_b{beam}",
        model_id=f"TelegramMessenger/TinyASR ({Path(tinyasr_model).name}, beam={beam})",
        context_mode=f"0t (lang={lang})",
        scored_clips=scored,
    )
    return [arm]


def _pick_torch_device(log: Any, device_override: str = "auto") -> str:
    if device_override != "auto":
        return device_override
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    log.warning("Neither MPS nor CUDA available; falling back to CPU")
    return "cpu"


def run_cohere2_nano(clips: list[EvalClip], log: Any, device_override: str = "auto") -> list[dict[str, Any]]:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    model_id = "CohereLabs/cohere-transcribe-2.0-nano"
    device = _pick_torch_device(log, device_override)
    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32

    with log.phase("cpu", f"loading {model_id}"):
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=dtype)
        model.to(device)
        model.eval()

    arms: list[dict[str, Any]] = []
    modes: list[tuple[str, str | None]] = [("auto", None), ("en", "en")]
    total_steps = len(clips) * len(modes)
    step = 0

    phase_name = "gpu" if device in ("mps", "cuda") else "cpu"
    with log.phase(phase_name, f"evaluating {model_id} on {device}"):
        with log.progress(total=total_steps, desc="cohere2_nano", echo=True) as prog:
            for mode_label, lang_arg in modes:
                scored: list[dict[str, Any]] = []
                for clip in clips:
                    step += 1
                    try:
                        inputs = processor.apply_transcription_request(
                            clip.wav_path,
                            language=lang_arg,
                            transcript_mode="clean",
                        )
                        inputs = inputs.to(device=model.device, dtype=model.dtype)
                        with torch.inference_mode():
                            gen_out = model.generate(**inputs)
                        decode_kwargs: dict[str, Any] = {"skip_special_tokens": True}
                        if "audio_chunk_index" in inputs:
                            decode_kwargs["audio_chunk_index"] = inputs["audio_chunk_index"]
                        decoded = processor.decode(gen_out, **decode_kwargs)
                        if isinstance(decoded, list):
                            text = str(decoded[0]) if decoded else ""
                        else:
                            text = str(decoded)
                        scored.append(score_clip_prediction(clip, text))
                    except Exception as exc:
                        scored.append(score_clip_prediction(clip, "", error=f"{type(exc).__name__}: {exc}"))
                    prog.update(step, msg=f"cohere2_nano/{mode_label} {step}/{total_steps} {clip.id[-6:]}")

                arms.append(summarize_scored_clips(
                    arm_name=f"cohere2_nano_{mode_label}",
                    model_id=model_id,
                    context_mode=f"0t (lang={mode_label}, clean)",
                    scored_clips=scored,
                ))
    return arms


def _extract_gigaam_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if hasattr(val, "text"):
        return str(getattr(val, "text") or "")
    if isinstance(val, dict) and "text" in val:
        return str(val["text"] or "")
    return str(val)


def _load_gigaam_v2_from_snapshot(model_id: str, revision: str, device: str) -> Any:
    """Load GigaAM-Multilingual-v2 directly from HF snapshot to avoid transformers 5.x meta-device bug."""
    import importlib.util
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    try:
        snap_dir = snapshot_download(model_id, revision=revision, local_files_only=True)
    except Exception:
        snap_dir = snapshot_download(model_id, revision=revision, local_files_only=False)
    snap = Path(snap_dir)

    mod_name = "gigaam_multilingual_v2_remote"
    if mod_name in sys.modules:
        mod = sys.modules[mod_name]
    else:
        spec = importlib.util.spec_from_file_location(mod_name, str(snap / "modeling_gigaam.py"))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load module spec from {snap / 'modeling_gigaam.py'}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)

    cfg_dict = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    config = mod.GigaAMConfig(**cfg_dict)
    config._tokenizer_paths = {
        Path(node["model_path"]).name: str(snap / Path(node["model_path"]).name)
        for node in config.cfg.get("decodings", {}).values()
        if node.get("model_path")
    }
    model = mod.GigaAMModel(config)
    state_dict = load_file(str(snap / "model.safetensors"), device="cpu")
    model.load_state_dict(state_dict, strict=True)
    if hasattr(model.model, "heads"):
        model.model.default_language = None
        object.__setattr__(
            model,
            "_longform_vad_asset_paths",
            (str(snap / "vad.safetensors"), str(snap / "vad_config.json")),
        )
    model.model.float()
    model.model.cfg.encoder_autocast_dtype = "float32"
    if device != "cpu":
        model.to(device)
    model.eval()
    return model


def run_gigaam_v2(clips: list[EvalClip], log: Any, device_override: str = "auto") -> list[dict[str, Any]]:
    import torch

    model_id = "ai-sage/GigaAM-Multilingual-v2"
    device = _pick_torch_device(log, device_override)
    loaded_device = device
    # PyTorch 2.x arm64 CPU oneDNN raises "could not create a primitive" on RNN-T LSTM decode.
    if device == "cpu" and hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.enabled = False

    with log.phase("cpu", f"loading {model_id} (revision=rnnt) from snapshot"):
        try:
            model = _load_gigaam_v2_from_snapshot(model_id, revision="rnnt", device=device)
        except Exception as exc:
            if device == "cpu":
                raise
            log.warning(f"Failed loading {model_id} on {device} ({exc}); falling back to CPU")
            loaded_device = "cpu"
            model = _load_gigaam_v2_from_snapshot(model_id, revision="rnnt", device="cpu")

    auto_raw_scored: list[dict[str, Any]] = []
    auto_e2e_scored: list[dict[str, Any]] = []
    en_e2e_scored: list[dict[str, Any]] = []
    phase_name = "gpu" if loaded_device in ("mps", "cuda") else "cpu"

    total_steps = len(clips) * 2
    step = 0

    with log.phase(phase_name, f"evaluating {model_id} on {loaded_device}"):
        with log.progress(total=total_steps, desc="gigaam_v2", echo=True) as prog:
            for clip in clips:
                step += 1
                try:
                    with torch.inference_mode():
                        res = model.transcribe(clip.wav_path, language=None)
                    if isinstance(res, dict):
                        raw_text = _extract_gigaam_text(res.get("raw"))
                        e2e_text = _extract_gigaam_text(res.get("e2e"))
                    else:
                        raw_text = _extract_gigaam_text(res)
                        e2e_text = raw_text
                    auto_raw_scored.append(score_clip_prediction(clip, raw_text))
                    auto_e2e_scored.append(score_clip_prediction(clip, e2e_text))
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                    auto_raw_scored.append(score_clip_prediction(clip, "", error=err))
                    auto_e2e_scored.append(score_clip_prediction(clip, "", error=err))
                prog.update(step, msg=f"gigaam_v2/auto {step}/{total_steps} {clip.id[-6:]}")

            for clip in clips:
                step += 1
                try:
                    with torch.inference_mode():
                        res = model.transcribe(clip.wav_path, language="en")
                    if isinstance(res, dict):
                        e2e_text = _extract_gigaam_text(res.get("e2e"))
                    else:
                        e2e_text = _extract_gigaam_text(res)
                    en_e2e_scored.append(score_clip_prediction(clip, e2e_text))
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                    en_e2e_scored.append(score_clip_prediction(clip, "", error=err))
                prog.update(step, msg=f"gigaam_v2/en {step}/{total_steps} {clip.id[-6:]}")

    return [
        summarize_scored_clips(
            arm_name="gigaam_multilingual_v2_auto_e2e",
            model_id=model_id,
            context_mode=f"0t (rnnt, auto, e2e head, {loaded_device})",
            scored_clips=auto_e2e_scored,
        ),
        summarize_scored_clips(
            arm_name="gigaam_multilingual_v2_auto_raw",
            model_id=model_id,
            context_mode=f"0t (rnnt, auto, raw head, {loaded_device})",
            scored_clips=auto_raw_scored,
        ),
        summarize_scored_clips(
            arm_name="gigaam_multilingual_v2_en_e2e",
            model_id=model_id,
            context_mode=f"0t (rnnt, en, e2e head, {loaded_device})",
            scored_clips=en_e2e_scored,
        ),
    ]


def run_whisper_large_v3_0t(clips: list[EvalClip], log: Any, device_override: str = "auto") -> list[dict[str, Any]]:
    import soundfile as sf
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    model_id = "openai/whisper-large-v3"
    device = _pick_torch_device(log, device_override)
    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32

    with log.phase("cpu", f"loading {model_id}"):
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=dtype)
        model.to(device)
        model.eval()

    arms: list[dict[str, Any]] = []
    modes: list[tuple[str, dict[str, Any]]] = [
        ("auto", {"task": "transcribe"}),
        ("en", {"task": "transcribe", "language": "english"}),
    ]
    total_steps = len(clips) * len(modes)
    step = 0
    phase_name = "gpu" if device in ("mps", "cuda") else "cpu"

    with log.phase(phase_name, f"evaluating {model_id} (0t) on {device}"):
        with log.progress(total=total_steps, desc="whisper_v3_0t", echo=True) as prog:
            for mode_label, gen_kwargs in modes:
                scored: list[dict[str, Any]] = []
                for clip in clips:
                    step += 1
                    try:
                        audio, sr = sf.read(clip.wav_path, dtype="float32")
                        if audio.ndim > 1:
                            audio = audio.mean(axis=1)
                        feats = processor(audio, sampling_rate=sr, return_tensors="pt").input_features
                        feats = feats.to(device=model.device, dtype=model.dtype)
                        with torch.inference_mode():
                            gen_ids = model.generate(feats, **gen_kwargs)
                        text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
                        scored.append(score_clip_prediction(clip, text))
                    except Exception as exc:
                        scored.append(score_clip_prediction(clip, "", error=f"{type(exc).__name__}: {exc}"))
                    prog.update(step, msg=f"whisper_v3_0t/{mode_label} {step}/{total_steps} {clip.id[-6:]}")

                arms.append(summarize_scored_clips(
                    arm_name=f"whisper_large_v3_0t_{mode_label}",
                    model_id=model_id,
                    context_mode=f"0t (lang={mode_label})",
                    scored_clips=scored,
                ))
    return arms


# ---------------------------------------------------------------------------
# Aggregation and reporting
# ---------------------------------------------------------------------------

def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:5.2f}%" if val is not None else "  n/a "


def aggregate_results(results_dir: Path = DEFAULT_RESULTS_DIR) -> dict[str, Any]:
    arms: list[dict[str, Any]] = load_skydive_baseline_arms(results_dir)
    shard_files = sorted(results_dir.glob("asr_wer_flags_*.json"))
    for sf_path in shard_files:
        if sf_path.name == "asr_wer_flags_comparison.json":
            continue
        data = json.loads(sf_path.read_text(encoding="utf-8"))
        for arm in data.get("arms", []):
            arm_copy = dict(arm)
            arm_copy["sourceFile"] = sf_path.name
            arms.append(arm_copy)

    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "arms": arms,
    }
    out_path = results_dir / "asr_wer_flags_comparison.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Print markdown summary table
    print("\n| Arm | Context | Mean WER (14) | Today-6 | Curated-8 | Corpus WER (14) | Extra-1 | Term Recall | Silence Halluc | Errors |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in arms:
        sil = (
            f"{a['silenceHallucinations']}/{a['silenceTotal']}"
            if a.get("silenceHallucinations") is not None
            else f"n/a (leaks={a.get('leakTermHits', 0)})"
        )
        term = f"{a.get('termMatched', 0)}/{a.get('termTotal', 0)}"
        print(
            f"| `{a['armName']}` | {a.get('contextMode', '')} "
            f"| {_fmt_pct(a.get('meanWERAll14'))} "
            f"| {_fmt_pct(a.get('today6WER'))} "
            f"| {_fmt_pct(a.get('curated8WER'))} "
            f"| {_fmt_pct(a.get('corpusWERAll14'))} "
            f"| {_fmt_pct(a.get('extra1WER'))} "
            f"| {term} "
            f"| {sil} "
            f"| {a.get('errorCount', 0)} |"
        )
    print(f"\nWrote {out_path}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate ASR models on Skydive flagged WER benchmark.")
    parser.add_argument(
        "--arm",
        choices=["tinyasr", "cohere2_nano", "gigaam_v2", "whisper_large_v3_0t"],
        help="Single model arm to evaluate.",
    )
    parser.add_argument("--aggregate", action="store_true", help="Aggregate shards + baselines.")
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--tinyasr-bin", type=str, default="/tmp/skydive-asr-eval/tinyasr_cli")
    parser.add_argument("--tinyasr-model", type=str, default="")
    parser.add_argument("--tinyasr-vad", type=str, default="")
    parser.add_argument("--tinyasr-lang", type=str, default="en")
    parser.add_argument("--tinyasr-beam", type=int, default=4)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
        help="Torch inference device override (cpu keeps pure FP32 local execution).",
    )
    args = parser.parse_args(argv)

    if args.aggregate:
        aggregate_results(args.results_dir)
        return 0

    if not args.arm:
        parser.error("Provide either --arm <model> or --aggregate.")

    log = make_logger(f"wer_{args.arm}")
    clips = load_manifest(args.benchmarks_dir)
    log.info(f"Loaded {len(clips)} clips from {args.benchmarks_dir}")

    if args.arm == "tinyasr":
        if not args.tinyasr_model:
            parser.error("--tinyasr-model is required for --arm tinyasr.")
        arms = run_tinyasr(
            clips=clips,
            tinyasr_bin=args.tinyasr_bin,
            tinyasr_model=args.tinyasr_model,
            tinyasr_vad=args.tinyasr_vad or None,
            lang=args.tinyasr_lang,
            beam=args.tinyasr_beam,
            log=log,
        )
    elif args.arm == "cohere2_nano":
        arms = run_cohere2_nano(clips=clips, log=log, device_override=args.device)
    elif args.arm == "gigaam_v2":
        arms = run_gigaam_v2(clips=clips, log=log, device_override=args.device)
    elif args.arm == "whisper_large_v3_0t":
        arms = run_whisper_large_v3_0t(clips=clips, log=log, device_override=args.device)
    else:
        parser.error(f"Unknown arm: {args.arm}")
        return 2

    out_path = write_arm_shard(args.results_dir, args.arm, arms)
    log.info(f"Wrote {out_path}")
    for a in arms:
        log.info(
            f"Summary {a['armName']}: mean14={_fmt_pct(a['meanWERAll14'])} "
            f"today6={_fmt_pct(a['today6WER'])} cur8={_fmt_pct(a['curated8WER'])} "
            f"corpus14={_fmt_pct(a['corpusWERAll14'])} term={a['termMatched']}/{a['termTotal']} "
            f"sil={a['silenceHallucinations']}/{a['silenceTotal']} errors={a['errorCount']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
