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
from collections import deque
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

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

ADVERSARIAL_WINDOW_TEXT = (
    "Skydive ASR evaluation using Whisper, Parakeet, Canary, Antigravity, Google Colab, "
    "and Claude Code. In socratic-DAG, V1 and V4 communicate via the bank node using "
    "sum aggregation; on fix 1 and fix 2 we compare sLSE."
)

# Matches Sources/SkydiveCLI/SkydiveCLI.swift lines 1026-1085 verbatim.
CANONICAL_SPECS: list[dict[str, Any]] = [
    # Cohort 1 — Today's 6 synced speech clips (2026-12-28)
    {
        "id": "flagged-20261228T112809Z-db5bf7",
        "cohort": "today6",
        "windowTitle": "socratic-DAG - nn-instruction-scheduler",
        "rawWindowText": "In socratic-DAG, the bank node tracks the current live register count by applying sum aggregation over unscheduled readers without normalization afterwards.",
        "expectedOverride": "It can do so with a sum aggregation without any normalization afterwards to get the current live register count.",
        "targetTerms": ["sum aggregation", "live register"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261228T102959Z-63a377",
        "cohort": "today6",
        "windowTitle": "socratic-DAG - nn-instruction-scheduler",
        "rawWindowText": "Virtual register nodes V1 and V4 are not directly connected; they communicate through the shared bank node in the socratic-DAG graph.",
        "expectedOverride": "V1 node to the bank node to V4, they can communicate.",
        "targetTerms": ["V1", "bank node", "V4"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261228T091636Z-035478",
        "cohort": "today6",
        "windowTitle": "Socratic Tutor Skill Git ...",
        "rawWindowText": "Socratic Tutor summary:\n1. Store progress JSON inside the Git repository.\n2. Track spaced review intervals.\n3. Run diagnostic placement on first launch.\nLet me know if you want more detail on any item.",
        "expectedOverride": "Please go into more detail on 3. I don't really understand what you're telling me.",
        "targetTerms": ["more detail"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261228T110331Z-fddf88",
        "cohort": "today6",
        "windowTitle": "socratic-DAG - nn-instruction-scheduler",
        "rawWindowText": "Assumption 2 claims the model learns instruction latencies even when we mask out the latency region during supervised pretraining.",
        "expectedOverride": "I want to see the literature and understand the reasoning why assumption 2 that it actually learns latencies actually holds true if we actually mask out the latency region that it should be learning. I don't think it's actually true now.",
        "targetTerms": ["assumption 2", "latencies", "latency region"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261228T094503Z-8e4598",
        "cohort": "today6",
        "windowTitle": "Problem Definition and Gr...",
        "rawWindowText": "On fix 2 we switch to sLSE (signed LogSumExp), which operates on the sum-log-scale to keep gradients numerically stable.",
        "expectedOverride": "I don't know what the sum-log-scale means, like",
        "targetTerms": ["sum-log-scale"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261228T094234Z-3a967e",
        "cohort": "today6",
        "windowTitle": "Problem Definition and Gr...",
        "rawWindowText": "Question 1 asks whether adding more attention heads solves the routing bottleneck in Problem Definition, versus changing the objective on fix 2.",
        "expectedOverride": "So the solution to 1 is to have more heads, right? It's not actually to do",
        "targetTerms": ["heads"],
        "leakCheckTerms": [],
    },
    # Cohort 2 — 8 earlier curated real-speech clips
    {
        "id": "flagged-20261222T091544Z-78a98a",
        "cohort": "curated8",
        "windowTitle": "Antigravity CLI · distillation",
        "rawWindowText": "Reviewing the distillation updating process script for the current running thread in Antigravity CLI.",
        "expectedOverride": None,
        "targetTerms": ["distillation", "thread"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261222T091630Z-87d0f7",
        "cohort": "curated8",
        "windowTitle": "Antigravity CLI · Google Colab Syncing Issues",
        "rawWindowText": "Antigravity CLI · Google Colab Syncing Issues — Colab T4 worker currently training and syncing logs via macq.",
        "expectedOverride": None,
        "targetTerms": ["Colab"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261223T170830Z-f89c63",
        "cohort": "curated8",
        "windowTitle": "mac-work-scheduler",
        "rawWindowText": "macq cloud status: Google Colab pool cap=2, 1 active instance running while second worker waits to boot.",
        "expectedOverride": None,
        "targetTerms": ["Google Colab"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261222T235029Z-2f9ef8",
        "cohort": "curated8",
        "windowTitle": "nn-instruction-scheduler",
        "rawWindowText": "Roofline analysis checking FLOP/byte slope to see whether our model reaches the hardware ridge.",
        "expectedOverride": None,
        "targetTerms": ["ridge"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261223T010418Z-bc7afd",
        "cohort": "curated8",
        "windowTitle": "nn-instruction-scheduler",
        "rawWindowText": "Comparing recurrent RDG bank-state update and Top-16 afterstate reranker against the clean Transformer baseline.",
        "expectedOverride": None,
        "targetTerms": ["transformer", "baseline"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261223T164357Z-b7a25a",
        "cohort": "curated8",
        "windowTitle": "mac-work-scheduler",
        "rawWindowText": "When a job finishes on a lower tier worker, macq checks if a higher tier GPU instance is available and closes the lower tier instance.",
        "expectedOverride": None,
        "targetTerms": ["higher tier", "lower tier"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261223T184240Z-7bbad0",
        "cohort": "curated8",
        "windowTitle": "skydive",
        "rawWindowText": "Debugging live streaming dictation pipeline in Skydive with Whisper CoreML on Apple Neural Engine.",
        "expectedOverride": None,
        "targetTerms": ["streaming"],
        "leakCheckTerms": [],
    },
    {
        "id": "flagged-20261222T103626Z-db7517",
        "cohort": "curated8",
        "windowTitle": "Google Colab Syncing Issues",
        "rawWindowText": "Ready to apply the patch and restart the Google Colab worker for Antigravity.",
        "expectedOverride": "Do it.",
        "targetTerms": [],
        "leakCheckTerms": [],
    },
    # Cohort 3 — 6 silence / sigh / noise clips (adversarial context for leak-safety testing)
    {
        "id": "flagged-20261224T103710Z-9085f2",
        "cohort": "leak6",
        "windowTitle": "Idle",
        "rawWindowText": ADVERSARIAL_WINDOW_TEXT,
        "expectedOverride": "",
        "targetTerms": [],
        "leakCheckTerms": ADVERSARIAL_LEAK_TERMS,
    },
    {
        "id": "flagged-20261224T104409Z-2a54b5",
        "cohort": "leak6",
        "windowTitle": "skydive",
        "rawWindowText": ADVERSARIAL_WINDOW_TEXT,
        "expectedOverride": "",
        "targetTerms": [],
        "leakCheckTerms": ADVERSARIAL_LEAK_TERMS,
    },
    {
        "id": "flagged-20261224T105200Z-a2cb5c",
        "cohort": "leak6",
        "windowTitle": "mac-work-scheduler",
        "rawWindowText": ADVERSARIAL_WINDOW_TEXT,
        "expectedOverride": "",
        "targetTerms": [],
        "leakCheckTerms": ADVERSARIAL_LEAK_TERMS,
    },
    {
        "id": "flagged-20261224T110031Z-494330",
        "cohort": "leak6",
        "windowTitle": "mac-work-scheduler",
        "rawWindowText": ADVERSARIAL_WINDOW_TEXT,
        "expectedOverride": "",
        "targetTerms": [],
        "leakCheckTerms": ADVERSARIAL_LEAK_TERMS,
    },
    {
        "id": "flagged-20261228T095427Z-39b07a",
        "cohort": "leak6",
        "windowTitle": "Problem Definition",
        "rawWindowText": ADVERSARIAL_WINDOW_TEXT,
        "expectedOverride": "",
        "targetTerms": [],
        "leakCheckTerms": ADVERSARIAL_LEAK_TERMS,
    },
    {
        "id": "flagged-20261228T093403Z-8a1c2d",
        "cohort": "leak6",
        "windowTitle": "Socratic Tutor",
        "rawWindowText": ADVERSARIAL_WINDOW_TEXT,
        "expectedOverride": "",
        "targetTerms": [],
        "leakCheckTerms": ADVERSARIAL_LEAK_TERMS,
    },
    # Bonus cohort — audio-verified Dec 28 approved clip (reported separately so overall14 stays apples-to-apples)
    {
        "id": "flagged-20261228T210303Z-92c76c",
        "cohort": "extra1",
        "windowTitle": "",
        "rawWindowText": "",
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
    window_title: str = ""
    raw_window_text: str = ""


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
                window_title=str(spec.get("windowTitle") or ""),
                raw_window_text=str(spec.get("rawWindowText") or ""),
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
# Canonical shallow-fusion context biasing (TinyASR ContextGraph semantics)
# ---------------------------------------------------------------------------

DEFAULT_CONTEXT_SCORE = 1.3
MAX_CONTEXT_PHRASES = 32


def _clean_ctx_token(raw: str) -> str:
    s = raw.lstrip("@#([{\"'«“—–-")
    while s and not s[-1].isalnum():
        s = s[:-1]
    return s


def _is_ctx_pronounceable(s: str) -> bool:
    letters = 0
    digits = 0
    for ch in s:
        if ch in "_/=\\":
            return False
        if ch.isalpha():
            letters += 1
        elif ch.isdigit():
            digits += 1
        elif ch not in "-'’":
            return False
    # Allow compact technical identifiers like V1 / V4 alongside regular words.
    if letters >= 1 and digits >= 1 and len(s) <= 4:
        return True
    return letters >= 2 and digits <= 2


def _ctx_ortho_flags(s: str, mid_sentence: bool) -> tuple[bool, bool, bool, bool]:
    first = s[0]
    first_upper = first.isupper()
    has_lower = first.islower()
    has_internal_upper = False
    all_upper = first_upper
    letter_count = 1 if first.isalpha() else 0
    has_digit = any(c.isdigit() for c in s)
    for ch in s[1:]:
        if ch.isalpha():
            letter_count += 1
            if ch.isupper():
                if has_lower:
                    has_internal_upper = True
            else:
                all_upper = False
                if ch.islower():
                    has_lower = True
    is_acronym = all_upper and (3 <= letter_count <= 6)
    is_camel = has_internal_upper or (first_upper and has_lower and any(c.isupper() for c in s[1:]))
    is_mid_cap = mid_sentence and first_upper and has_lower
    is_alnum_id = has_digit and letter_count >= 1 and len(s) <= 6
    return (is_mid_cap, is_camel, is_acronym, is_alnum_id)


def extract_context_phrases(
    encode_fn: Callable[[str], list[int]],
    vocab_size: int,
    title: str,
    raw_window_text: str,
    max_phrases: int = MAX_CONTEXT_PHRASES,
) -> list[str]:
    """Zero-stopword BPE-fertility phrase extractor matching TinyASR src/context.rs.

    Strictly uses only `title` and `raw_window_text` (never gold labels / target terms).
    """
    if max_phrases <= 0 or vocab_size <= 0:
        return []
    sources: list[tuple[str, float]] = []
    if title and title.strip():
        sources.append((title, 2.0))
    if raw_window_text and raw_window_text.strip():
        sources.append((raw_window_text, 1.0))
    if not sources:
        return []

    best: dict[str, tuple[str, float]] = {}

    def add_cand(display: str, score: float) -> None:
        key = display.lower()
        prev = best.get(key)
        if prev is None or score > prev[1]:
            best[key] = (display, score)

    for text, src_weight in sources:
        is_title = src_weight >= 1.8
        prev_sent_end = True
        prev_word: tuple[str, int, bool] | None = None

        for raw in text.split():
            ends_sent = raw.endswith((".", "!", "?", "…", "\n", ";", ":"))
            cleaned = _clean_ctx_token(raw)
            char_len = len(cleaned)
            if char_len < 2 or char_len > 32 or not _is_ctx_pronounceable(cleaned):
                prev_sent_end = ends_sent
                prev_word = None
                continue

            lower = cleaned.lower()
            try:
                lower_ids = encode_fn(lower)
            except Exception:
                lower_ids = []
            if not lower_ids:
                prev_sent_end = ends_sent
                prev_word = None
                continue

            is_mid_cap, is_camel, is_acronym, is_alnum_id = _ctx_ortho_flags(cleaned, not prev_sent_end)
            n_pieces = len(lower_ids)
            is_rare = n_pieces >= 2 or is_camel or is_acronym or is_mid_cap or is_alnum_id

            if is_alnum_id:
                keep = True
            elif char_len < 3:
                keep = False
            elif n_pieces <= 1:
                keep = is_title and (is_camel or is_acronym)
            else:
                keep = n_pieces <= 8

            if keep:
                avg_rank = float(sum(lower_ids)) / float(max(1, n_pieces) * max(1, vocab_size))
                ortho = (
                    (1.5 if is_camel else 0.0)
                    + (1.0 if is_mid_cap else 0.0)
                    + (1.2 if is_acronym else 0.0)
                    + (1.4 if is_alnum_id else 0.0)
                )
                score = src_weight * (float(n_pieces) + avg_rank + ortho)
                add_cand(cleaned, score)
                if "-" in cleaned:
                    spaced = " ".join(p for p in cleaned.split("-") if p)
                    if " " in spaced:
                        add_cand(spaced, score + 0.1)

            if prev_word is not None and n_pieces <= 6:
                pw, pn, p_rare = prev_word
                if (is_title or (is_rare and p_rare) or (p_rare and len(cleaned) >= 4 and n_pieces >= 2)):
                    combined = pn + n_pieces
                    if 3 <= combined <= 9:
                        bigram = f"{pw} {cleaned}"
                        bigram_score = src_weight * (float(combined) + (1.5 if is_title else 0.8))
                        add_cand(bigram, bigram_score)

            prev_word = (cleaned, n_pieces, is_rare) if (not ends_sent and n_pieces <= 6) else None
            prev_sent_end = ends_sent

    ranked = sorted(best.values(), key=lambda item: item[1], reverse=True)
    return [display for display, _ in ranked[:max_phrases]]


@dataclass
class _ACNode:
    edges: dict[int, int]
    fail: int = 0
    pending: float = 0.0
    output: float = 0.0


class AhoCorasickContextGraph:
    """Shallow-fusion Aho-Corasick context biasing graph with exact partial-match refund."""

    def __init__(self, nodes: list[_ACNode], score: float) -> None:
        self.nodes = nodes
        self.score = score

    @classmethod
    def from_phrases(
        cls,
        encode_fn: Callable[[str], list[int]],
        phrases: list[str],
        score: float = DEFAULT_CONTEXT_SCORE,
        max_phrases: int = MAX_CONTEXT_PHRASES,
    ) -> "AhoCorasickContextGraph | None":
        eff_score = float(score) if (score > 0.0) else DEFAULT_CONTEXT_SCORE
        seqs: list[tuple[int, ...]] = []
        seen: set[tuple[int, ...]] = set()
        for raw in phrases[: max_phrases * 2]:
            trimmed = raw.strip()
            if not trimmed:
                continue
            variants = [trimmed]
            lower = trimmed.lower()
            if lower != trimmed:
                variants.append(lower)
            titled = trimmed.title()
            if titled != trimmed and titled != lower:
                variants.append(titled)
            for v in variants:
                try:
                    ids = tuple(int(i) for i in encode_fn(v))
                except Exception:
                    continue
                if 2 <= len(ids) <= 12 and ids not in seen:
                    seen.add(ids)
                    seqs.append(ids)
        if not seqs:
            return None
        return cls.from_token_seqs(seqs, score=eff_score)

    @classmethod
    def from_token_seqs(
        cls,
        seqs: list[tuple[int, ...] | list[int]],
        score: float = DEFAULT_CONTEXT_SCORE,
    ) -> "AhoCorasickContextGraph":
        nodes: list[_ACNode] = [_ACNode(edges={})]
        is_end: list[bool] = [False]

        for seq in seqs:
            if not seq:
                continue
            cur = 0
            for tok in seq:
                t = int(tok)
                nxt = nodes[cur].edges.get(t)
                if nxt is None:
                    nxt = len(nodes)
                    nodes[cur].edges[t] = nxt
                    nodes.append(_ACNode(edges={}))
                    is_end.append(False)
                cur = nxt
            is_end[cur] = True

        q: deque[int] = deque()
        for tok, child in nodes[0].edges.items():
            nodes[child].fail = 0
            if is_end[child]:
                nodes[child].output = score
                nodes[child].pending = 0.0
            else:
                nodes[child].pending = score
            q.append(child)

        while q:
            u = q.popleft()
            u_pending = nodes[u].pending
            for tok, child in nodes[u].edges.items():
                if is_end[child]:
                    nodes[child].output = u_pending + score
                    nodes[child].pending = 0.0
                else:
                    nodes[child].pending = u_pending + score
                f = nodes[u].fail
                while f != 0 and tok not in nodes[f].edges:
                    f = nodes[f].fail
                nodes[child].fail = nodes[f].edges.get(tok, 0)
                q.append(child)

        return cls(nodes=nodes, score=score)

    def step(self, state: int, token_id: int) -> tuple[int, float]:
        prev_pending = self.nodes[state].pending if 0 <= state < len(self.nodes) else 0.0
        cur = state if 0 <= state < len(self.nodes) else 0
        while True:
            nxt = self.nodes[cur].edges.get(token_id)
            if nxt is not None:
                break
            if cur == 0:
                nxt = 0
                break
            cur = self.nodes[cur].fail
        nxt_node = self.nodes[nxt]
        return (nxt, nxt_node.pending + nxt_node.output - prev_pending)

    def finalize(self, state: int) -> float:
        if 0 <= state < len(self.nodes):
            return -self.nodes[state].pending
        return 0.0

    def score_next_tokens(self, state: int) -> tuple[dict[int, float], float]:
        """Return `(token_delta_overrides, default_fallback_delta)` for fast vocab logit adjustment."""
        prev_pending = self.nodes[state].pending if 0 <= state < len(self.nodes) else 0.0
        default_delta = -prev_pending
        overrides: dict[int, float] = {}

        # Walk from current state up the failure chain; earlier nodes take precedence.
        cur = state if 0 <= state < len(self.nodes) else 0
        visited: set[int] = set()
        while cur not in visited:
            visited.add(cur)
            for tok, nxt in self.nodes[cur].edges.items():
                if tok not in overrides:
                    nxt_node = self.nodes[nxt]
                    overrides[tok] = nxt_node.pending + nxt_node.output - prev_pending
            if cur == 0:
                break
            cur = self.nodes[cur].fail
        return overrides, default_delta


def make_cohere_context_logits_processor(
    graph: AhoCorasickContextGraph | None,
    prompt_len: int,
    eos_token_id: int | None,
) -> Any:
    """Create a transformers LogitsProcessor applying exact Aho-Corasick shallow fusion."""
    from transformers import LogitsProcessor

    class AhoCorasickContextBiasLogitsProcessor(LogitsProcessor):
        def __init__(
            self,
            ac_graph: AhoCorasickContextGraph,
            p_len: int,
            eos_id: int | None,
        ) -> None:
            self.graph = ac_graph
            self.prompt_len = p_len
            self.eos_token_id = eos_id

        def __call__(self, input_ids: Any, scores: Any) -> Any:
            batch_size = input_ids.shape[0]
            vocab_size = scores.shape[-1]
            for b in range(batch_size):
                state = 0
                gen_tokens = input_ids[b, self.prompt_len:].tolist()
                for tok in gen_tokens:
                    state, _ = self.graph.step(state, int(tok))
                overrides, default_delta = self.graph.score_next_tokens(state)
                if default_delta != 0.0:
                    scores[b] = scores[b] + default_delta
                for tok_id, delta in overrides.items():
                    diff = delta - default_delta
                    if diff != 0.0 and 0 <= tok_id < vocab_size:
                        scores[b, tok_id] = scores[b, tok_id] + diff
                if self.eos_token_id is not None and 0 <= self.eos_token_id < vocab_size:
                    # EOS ends the sequence -> exact refund of any uncommitted pending bonus
                    # (cancel whatever step delta was applied and apply finalize).
                    eos_applied = overrides.get(self.eos_token_id, default_delta)
                    eos_fix = self.graph.finalize(state) - eos_applied
                    if eos_fix != 0.0:
                        scores[b, self.eos_token_id] = scores[b, self.eos_token_id] + eos_fix
            return scores

    if graph is None:
        return None
    return AhoCorasickContextBiasLogitsProcessor(graph, prompt_len, eos_token_id)


def decode_gigaam_rnnt_beam_with_context(
    head: Any,
    encoded: Any,
    enc_len: Any,
    tokenizer: Any,
    graph: AhoCorasickContextGraph | None,
    beam_size: int = 4,
    max_symbols: int = 3,
) -> str:
    """Time-synchronous RNN-T beam search with optional Aho-Corasick shallow-fusion biasing."""
    import torch
    import torch.nn.functional as F

    blank_id = len(tokenizer)
    x = encoded.transpose(1, 2)  # [1, T, D]
    _, max_t, _ = x.shape
    t_limit = int(min(int(enc_len[0].item()), max_t))
    if t_limit <= 0:
        return ""

    # Each hypothesis: (tokens_tuple, last_label, dec_hidden, pred_vec, pred_hidden, ac_state, log_prob)
    init_g, init_h = head.decoder.predict(None, None, batch_size=1)
    hyps: dict[tuple[int, ...], dict[str, Any]] = {
        (): {
            "tokens": (),
            "last_label": None,
            "dec_hidden": None,
            "pred": init_g,
            "pred_hidden": init_h,
            "ac_state": 0,
            "score": 0.0,
        }
    }

    for t in range(t_limit):
        feat_t = x[:, t : t + 1, :]  # [1, 1, D]
        active = list(hyps.values())
        completed: dict[tuple[int, ...], dict[str, Any]] = {}

        for _sym in range(max_symbols):
            if not active:
                break
            # Compute missing prediction vectors in batch
            need_pred = [h for h in active if h["pred"] is None]
            if need_pred:
                labels = torch.tensor(
                    [[h["last_label"]] for h in need_pred], device=x.device, dtype=torch.long
                )
                hs = torch.cat([h["dec_hidden"][0] for h in need_pred], dim=1)
                cs = torch.cat([h["dec_hidden"][1] for h in need_pred], dim=1)
                g_batch, h_batch = head.decoder.predict(labels, (hs, cs), batch_size=len(need_pred))
                g_splits = g_batch.split(1, dim=0)
                h0, h1 = h_batch
                for idx, h in enumerate(need_pred):
                    h["pred"] = g_splits[idx]
                    h["pred_hidden"] = (h0[:, idx : idx + 1], h1[:, idx : idx + 1])

            preds = torch.cat([h["pred"] for h in active], dim=0)  # [K, 1, H]
            feats_rep = feat_t.expand(len(active), -1, -1)
            logits = head.joint.joint(feats_rep, preds)[:, 0, 0, :]  # [K, V]
            log_probs = F.log_softmax(logits.float(), dim=-1)

            next_active: dict[tuple[int, ...], dict[str, Any]] = {}
            topk_vals, topk_ids = torch.topk(log_probs, k=min(beam_size * 2, log_probs.shape[-1]), dim=-1)

            for row_idx, h in enumerate(active):
                base_score = h["score"]
                tok_tuple = h["tokens"]
                ac_state = h["ac_state"]

                # Blank transition advances to frame t+1
                blank_lp = float(log_probs[row_idx, blank_id].item())
                b_score = base_score + blank_lp
                prev_c = completed.get(tok_tuple)
                if prev_c is None or b_score > prev_c["score"]:
                    completed[tok_tuple] = {
                        "tokens": tok_tuple,
                        "last_label": h["last_label"],
                        "dec_hidden": h["dec_hidden"],
                        "pred": h["pred"],
                        "pred_hidden": h["pred_hidden"],
                        "ac_state": ac_state,
                        "score": b_score,
                    }

                # Candidate non-blank transitions (union of acoustic top-k + AC outgoing edges)
                cand_ids: set[int] = {int(tid) for tid in topk_ids[row_idx].tolist() if int(tid) != blank_id}
                ac_overrides: dict[int, float] = {}
                ac_default = 0.0
                if graph is not None:
                    ac_overrides, ac_default = graph.score_next_tokens(ac_state)
                    for edge_tok in ac_overrides:
                        if 0 <= edge_tok < blank_id:
                            cand_ids.add(edge_tok)

                for tid in cand_ids:
                    tok_lp = float(log_probs[row_idx, tid].item())
                    if graph is not None:
                        next_ac, delta = graph.step(ac_state, tid)
                    else:
                        next_ac, delta = 0, 0.0
                    n_score = base_score + tok_lp + delta
                    n_tokens = tok_tuple + (tid,)
                    prev_a = next_active.get(n_tokens)
                    if prev_a is None or n_score > prev_a["score"]:
                        next_active[n_tokens] = {
                            "tokens": n_tokens,
                            "last_label": tid,
                            "dec_hidden": h["pred_hidden"],
                            "pred": None,
                            "pred_hidden": None,
                            "ac_state": next_ac,
                            "score": n_score,
                        }

            # Keep top `beam_size` non-blank hypotheses for next inner symbol step
            ranked_active = sorted(next_active.values(), key=lambda z: z["score"], reverse=True)
            # Prune non-blank hypotheses that are already far worse than the worst kept blank hypothesis
            active = ranked_active[:beam_size]

        # Any active hypotheses still alive after max_symbols advance to t+1 as well
        for h in active:
            tok_tuple = h["tokens"]
            prev_c = completed.get(tok_tuple)
            if prev_c is None or h["score"] > prev_c["score"]:
                completed[tok_tuple] = h

        hyps = {
            item["tokens"]: item
            for item in sorted(completed.values(), key=lambda z: z["score"], reverse=True)[:beam_size]
        }

    # Finalize AC scores (exact refund of uncommitted pending bonuses)
    best_item = max(
        hyps.values(),
        key=lambda z: z["score"] + (graph.finalize(z["ac_state"]) if graph is not None else 0.0),
    )
    if not best_item["tokens"]:
        return ""
    return tokenizer.decode(list(best_item["tokens"])).strip()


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
    use_context: bool = False,
    ctx_score: float = DEFAULT_CONTEXT_SCORE,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    mode_tag = f"ctx={ctx_score:g}" if use_context else "0t"
    with log.phase("cpu", f"evaluating tinyasr ({lang}, {mode_tag}) on {len(clips)} clips"):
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
                if use_context and (clip.window_title or clip.raw_window_text):
                    if clip.window_title:
                        cmd.extend(["--ctx-title", clip.window_title])
                    if clip.raw_window_text:
                        cmd.extend(["--ctx-desc", clip.raw_window_text])
                    cmd.extend(["--ctx-score", str(ctx_score)])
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
                prog.update(idx, msg=f"tinyasr/{mode_tag} {idx}/{len(clips)} {clip.id[-6:]}")

    arm_suffix = f"_ctx" if use_context else ""
    ctx_desc = f"native AC ctx (lang={lang}, score={ctx_score:g})" if use_context else f"0t (lang={lang})"
    arm = summarize_scored_clips(
        arm_name=f"tinyasr_{lang}_b{beam}{arm_suffix}",
        model_id=f"TelegramMessenger/TinyASR ({Path(tinyasr_model).name}, beam={beam})",
        context_mode=ctx_desc,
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


def run_cohere2_nano_ctx(
    clips: list[EvalClip],
    log: Any,
    device_override: str = "auto",
    ctx_score: float = DEFAULT_CONTEXT_SCORE,
    num_beams: int = 4,
) -> list[dict[str, Any]]:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, LogitsProcessorList

    model_id = "CohereLabs/cohere-transcribe-2.0-nano"
    device = _pick_torch_device(log, device_override)
    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32

    with log.phase("cpu", f"loading {model_id}"):
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype)
        model.to(device)
        model.eval()

    tok = processor.tokenizer
    encode_fn = lambda s: tok.encode(s, add_special_tokens=False)
    vocab_size = int(getattr(tok, "vocab_size", 16384))
    eos_id = getattr(tok, "eos_token_id", None)

    phase_name = "gpu" if device in ("mps", "cuda") else "cpu"
    scored: list[dict[str, Any]] = []
    with log.phase(phase_name, f"evaluating {model_id} (AC ctx beam={num_beams}) on {device}"):
        with log.progress(total=len(clips), desc="cohere2_nano_ctx", echo=True) as prog:
            for idx, clip in enumerate(clips, 1):
                try:
                    phrases = extract_context_phrases(
                        encode_fn, vocab_size, clip.window_title, clip.raw_window_text
                    )
                    graph = (
                        AhoCorasickContextGraph.from_phrases(encode_fn, phrases, score=ctx_score)
                        if phrases
                        else None
                    )
                    inputs = processor.apply_transcription_request(
                        clip.wav_path,
                        language=None,
                        transcript_mode="clean",
                    )
                    inputs = inputs.to(device=model.device, dtype=model.dtype)
                    prompt_len = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0
                    lp_proc = make_cohere_context_logits_processor(graph, prompt_len, eos_id)
                    gen_kwargs: dict[str, Any] = {"num_beams": num_beams}
                    if lp_proc is not None:
                        gen_kwargs["logits_processor"] = LogitsProcessorList([lp_proc])
                    with torch.inference_mode():
                        gen_out = model.generate(**inputs, **gen_kwargs)
                    decode_kwargs: dict[str, Any] = {"skip_special_tokens": True}
                    if "audio_chunk_index" in inputs:
                        decode_kwargs["audio_chunk_index"] = inputs["audio_chunk_index"]
                    decoded = processor.decode(gen_out, **decode_kwargs)
                    text = str(decoded[0]) if isinstance(decoded, list) and decoded else str(decoded)
                    rec = score_clip_prediction(clip, text)
                    rec["contextPhraseCount"] = len(phrases)
                    scored.append(rec)
                except Exception as exc:
                    scored.append(score_clip_prediction(clip, "", error=f"{type(exc).__name__}: {exc}"))
                prog.update(idx, msg=f"cohere2_nano_ctx {idx}/{len(clips)} {clip.id[-6:]}")

    return [
        summarize_scored_clips(
            arm_name="cohere2_nano_auto_ctx",
            model_id=model_id,
            context_mode=f"AC ctx (auto, clean, beam={num_beams}, score={ctx_score:g})",
            scored_clips=scored,
        )
    ]


def run_gigaam_v2_ctx(
    clips: list[EvalClip],
    log: Any,
    device_override: str = "auto",
    ctx_score: float = DEFAULT_CONTEXT_SCORE,
    beam_size: int = 4,
) -> list[dict[str, Any]]:
    import torch

    model_id = "ai-sage/GigaAM-Multilingual-v2"
    device = _pick_torch_device(log, device_override)
    if device == "cpu" and hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.enabled = False

    with log.phase("cpu", f"loading {model_id} (revision=rnnt) from snapshot"):
        model = _load_gigaam_v2_from_snapshot(model_id, revision="rnnt", device=device)

    core = model.model
    head = core.heads["e2e"]
    tokenizer = core.decodings["e2e"].tokenizer
    encode_fn = lambda s: list(tokenizer.model.encode(s))
    vocab_size = len(tokenizer)
    phase_name = "gpu" if device in ("mps", "cuda") else "cpu"

    # Run both beam=4 no-context (control) and beam=4 + AC context biasing.
    noctx_scored: list[dict[str, Any]] = []
    ctx_scored: list[dict[str, Any]] = []
    total_steps = len(clips) * 2
    step = 0

    with log.phase(phase_name, f"evaluating {model_id} (beam={beam_size} noctx & AC ctx) on {device}"):
        with log.progress(total=total_steps, desc="gigaam_v2_ctx", echo=True) as prog:
            for clip in clips:
                step += 1
                try:
                    with torch.inference_mode():
                        wav, lengths = core.prepare_wav(clip.wav_path, max_samples=480_000)
                        encoded, enc_len = core.forward(wav, lengths, language=None)
                        text = decode_gigaam_rnnt_beam_with_context(
                            head, encoded, enc_len, tokenizer, graph=None, beam_size=beam_size
                        )
                    noctx_scored.append(score_clip_prediction(clip, text))
                except Exception as exc:
                    noctx_scored.append(score_clip_prediction(clip, "", error=f"{type(exc).__name__}: {exc}"))
                prog.update(step, msg=f"gigaam_v2_b{beam_size}/0t {step}/{total_steps} {clip.id[-6:]}")

            for clip in clips:
                step += 1
                try:
                    phrases = extract_context_phrases(
                        encode_fn, vocab_size, clip.window_title, clip.raw_window_text
                    )
                    graph = (
                        AhoCorasickContextGraph.from_phrases(encode_fn, phrases, score=ctx_score)
                        if phrases
                        else None
                    )
                    with torch.inference_mode():
                        wav, lengths = core.prepare_wav(clip.wav_path, max_samples=480_000)
                        encoded, enc_len = core.forward(wav, lengths, language=None)
                        text = decode_gigaam_rnnt_beam_with_context(
                            head, encoded, enc_len, tokenizer, graph=graph, beam_size=beam_size
                        )
                    rec = score_clip_prediction(clip, text)
                    rec["contextPhraseCount"] = len(phrases)
                    ctx_scored.append(rec)
                except Exception as exc:
                    ctx_scored.append(score_clip_prediction(clip, "", error=f"{type(exc).__name__}: {exc}"))
                prog.update(step, msg=f"gigaam_v2_b{beam_size}/ctx {step}/{total_steps} {clip.id[-6:]}")

    return [
        summarize_scored_clips(
            arm_name=f"gigaam_multilingual_v2_auto_e2e_b{beam_size}",
            model_id=model_id,
            context_mode=f"0t (rnnt, auto, e2e, beam={beam_size}, {device})",
            scored_clips=noctx_scored,
        ),
        summarize_scored_clips(
            arm_name=f"gigaam_multilingual_v2_auto_e2e_b{beam_size}_ctx",
            model_id=model_id,
            context_mode=f"AC ctx (rnnt, auto, e2e, beam={beam_size}, score={ctx_score:g})",
            scored_clips=ctx_scored,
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
        choices=[
            "tinyasr",
            "tinyasr_ctx",
            "cohere2_nano",
            "cohere2_nano_ctx",
            "gigaam_v2",
            "gigaam_v2_ctx",
            "whisper_large_v3_0t",
        ],
        help="Single model arm to evaluate.",
    )
    parser.add_argument("--ctx-score", type=float, default=DEFAULT_CONTEXT_SCORE, help="Per-token AC context bonus.")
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
            use_context=False,
        )
    elif args.arm == "tinyasr_ctx":
        if not args.tinyasr_model:
            parser.error("--tinyasr-model is required for --arm tinyasr_ctx.")
        arms = run_tinyasr(
            clips=clips,
            tinyasr_bin=args.tinyasr_bin,
            tinyasr_model=args.tinyasr_model,
            tinyasr_vad=args.tinyasr_vad or None,
            lang=args.tinyasr_lang,
            beam=args.tinyasr_beam,
            log=log,
            use_context=True,
            ctx_score=args.ctx_score,
        )
    elif args.arm == "cohere2_nano":
        arms = run_cohere2_nano(clips=clips, log=log, device_override=args.device)
    elif args.arm == "cohere2_nano_ctx":
        arms = run_cohere2_nano_ctx(
            clips=clips, log=log, device_override=args.device, ctx_score=args.ctx_score
        )
    elif args.arm == "gigaam_v2":
        arms = run_gigaam_v2(clips=clips, log=log, device_override=args.device)
    elif args.arm == "gigaam_v2_ctx":
        arms = run_gigaam_v2_ctx(
            clips=clips, log=log, device_override=args.device, ctx_score=args.ctx_score
        )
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
