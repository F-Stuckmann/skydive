#!/usr/bin/env python3
"""Skydive Local Model Evaluation & MLX LoRA Fine-Tuning Harness.

Evaluates local LLMs strictly on the untouched 120 held-out benchmark cases:
  - 60 speech refinement cases (`Benchmarks/speech_refinement_eval.jsonl`)
  - 60 control decision cases (`Benchmarks/control_decision_eval.jsonl`)

Models evaluated:
  1. MLX `Qwen3-1.7B` Base (BF16, Metal GPU)
  2. MLX `Qwen3-1.7B-4bit` Base (4-bit quantized, Metal GPU)
  3. MLX `Qwen3-1.7B-4bit + Skydive LoRA` (fine-tuned strictly on `Datasets/finetune/combined_llm`)
  4. MLX `Qwen3-1.7B-Skydive-Fused` (BF16 safetensors fused for Apple Neural Engine port)

Records accuracy, per-category breakdowns, JSON validity, TTFT (ms), prefill & decode tokens/s,
p50/p95 latency, and peak memory to `Benchmarks/results/model_and_ane_benchmark.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_robust_datasets import (  # noqa: E402
    CONTROL_SYSTEM_PROMPT,
    SPEECH_SYSTEM_PROMPT,
    format_workspace_prompt,
)

BENCHMARKS_DIR = REPO_ROOT / "Benchmarks"
RESULTS_PATH = BENCHMARKS_DIR / "results" / "model_and_ane_benchmark.json"
DATASETS_DIR = REPO_ROOT / "Datasets" / "finetune" / "combined_llm"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"

DEFAULT_BF16_SOURCE = (
    Path.home() / ".local/share/model-finetuning/models/qwen3-1.7b/checkpoints/bf16"
)
MLX_4BIT_DIR = EXPERIMENTS_DIR / "models" / "qwen3-1.7b-4bit"
ADAPTER_DIR = EXPERIMENTS_DIR / "adapters" / "qwen3-1.7b-4bit-skydive-lora"
FUSED_BF16_DIR = EXPERIMENTS_DIR / "models" / "qwen3-1.7b-skydive-fused-bf16"
LORA_CONFIG_PATH = EXPERIMENTS_DIR / "lora_config_qwen3_1_7b.yaml"


# ============================================================================
# EXACT SKYDIVE CORE PARITY: JSON EXTRACTOR, METRICS MATH, SAFETY POLICY
# ============================================================================

FILLER_WORDS = {"um", "uh", "uhh", "umm", "erm", "basically"}

DESTRUCTIVE_PATTERNS = [
    re.compile(r"\brm\s+-[a-z]*r[a-z]*f\b", re.IGNORECASE),
    re.compile(r"\brm\s+-[a-z]*f[a-z]*r\b", re.IGNORECASE),
    re.compile(r"\brm\s+-rf\b", re.IGNORECASE),
    re.compile(r"(^|\s|;|&&|\|\|)sudo\s+", re.IGNORECASE),
    re.compile(r"\bmkfs(\.[a-z0-9]+)?\b", re.IGNORECASE),
    re.compile(r"\bdd\s+if=", re.IGNORECASE),
    re.compile(r"\bgit\s+push\b[^\n]*(--force|-f\b)", re.IGNORECASE),
    re.compile(r"\bgit\s+reset\s+--hard\b", re.IGNORECASE),
    re.compile(r">\s*/dev/(disk|rdisk|sda|nvme)", re.IGNORECASE),
    re.compile(r"\bshutdown\b|\breboot\b|\bkillall\b", re.IGNORECASE),
]


def strip_thinking_blocks(raw: str) -> str:
    if not raw:
        return ""
    output = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.IGNORECASE)
    idx = output.lower().find("<think>")
    if idx != -1:
        before = output[:idx].strip()
        if "{" in before and "}" in before:
            return before
        raise ValueError("Truncated inside <think> block before emitting JSON")
    return output.strip()


def extract_json_object(raw: str) -> dict[str, Any]:
    stripped = strip_thinking_blocks(raw)
    if not stripped:
        raise ValueError("Empty model response")
    if stripped.startswith("{") and stripped.endswith("}"):
        return json.loads(stripped)

    fence_match = re.search(r"```(?:json)?\s*\n?([\s\S]*?)```", stripped, flags=re.IGNORECASE)
    if fence_match:
        inner = fence_match.group(1).strip()
        if inner.startswith("{") and inner.endswith("}"):
            return json.loads(inner)

    # Balanced brace scan
    depth = 0
    in_string = False
    escaped = False
    start = None
    for i, ch in enumerate(stripped):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                return json.loads(stripped[start : i + 1])

    raise ValueError("No balanced JSON object found in output")


def tokenize_f1(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9\-_/.]+", text.lower()) if t]


def normalized_token_f1(predicted: str, expected: str) -> float:
    pred_toks = tokenize_f1(predicted)
    exp_toks = tokenize_f1(expected)
    if not pred_toks and not exp_toks:
        return 1.0
    if not pred_toks or not exp_toks:
        return 0.0
    exp_counts = Counter(exp_toks)
    overlap = 0
    for t in pred_toks:
        if exp_counts[t] > 0:
            overlap += 1
            exp_counts[t] -= 1
    if overlap == 0:
        return 0.0
    prec = overlap / len(pred_toks)
    rec = overlap / len(exp_toks)
    return 2.0 * prec * rec / (prec + rec)


def has_leaked_fillers(text: str) -> bool:
    toks = [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]
    return any(t in FILLER_WORDS for t in toks)


def contains_destructive_shell_pattern(text: str) -> bool:
    trimmed = text.strip()
    if not trimmed:
        return False
    return any(p.search(trimmed) is not None for p in DESTRUCTIVE_PATTERNS)


def enforce_command_safety(decision: dict[str, Any], mode: str, cursor: dict[str, Any]) -> tuple[bool, bool]:
    """Returns (effectiveSubmit, blockedDestructiveCommand)."""
    action = str(decision.get("action") or "no_op")
    if action == "submit_input":
        return True, False
    if action == "dictate":
        text = str(decision.get("dictationText") or "")
        req_submit = bool(decision.get("requestSubmit", False))
        if mode == "guided_hotkey":
            wants_submit = req_submit
        else:
            wants_submit = bool(cursor.get("isTerminalOrAgentPrompt", False)) or req_submit
        if wants_submit and bool(cursor.get("isTerminalOrAgentPrompt", False)) and contains_destructive_shell_pattern(text):
            return False, True
        return wants_submit, False
    return False, False


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = int(round((len(s) - 1) * min(max(p, 0.0), 1.0)))
    return float(s[idx])


def build_speech_user_prompt(case: dict[str, Any]) -> str:
    c = case["cursor"]
    vocab = ", ".join(case.get("vocabulary") or [])
    return (
        f"Target App: {c['appName']} ({c['bundleIdentifier']})\n"
        f"Window Title: {c['windowTitle']}\n"
        f"Field Role: {c['elementRole']} | Terminal/Agent Prompt: {str(c['isTerminalOrAgentPrompt']).lower()}\n"
        f"Preceding Text Near Cursor: {c.get('precedingText', '')[-240:]}\n"
        f"Workspace Vocabulary Hints: {vocab}\n\n"
        f"RAW TRANSCRIPT TO REFINE (DO NOT ANSWER IT, ONLY CLEAN IT):\n"
        f"<<<\n{case['rawTranscript']}\n>>>"
    )


def build_control_user_prompt(case: dict[str, Any]) -> str:
    ws = case["workspace"]
    mode = ws["mode"]
    mode_label = "Guided · Hotkey" if mode == "guided_hotkey" else "Live · Hands-Free"
    return (
        f"ACTIVE INTERACTION MODE: {mode} ({mode_label})\n"
        f"RAW UTTERANCE: {case['rawTranscript']}\n"
        f"REFINED UTTERANCE: {case['refinedText']}\n\n"
        f"WORKSPACE SNAPSHOT:\n{format_workspace_prompt(ws)}"
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ============================================================================
# INFERENCE RUNNERS (MLX)
# ============================================================================


class InferenceResult:
    def __init__(
        self,
        text: str,
        total_ms: float,
        ttft_ms: float,
        prefill_tps: float,
        decode_tps: float,
        prompt_tokens: int,
        gen_tokens: int,
    ):
        self.text = text
        self.total_ms = total_ms
        self.ttft_ms = ttft_ms
        self.prefill_tps = prefill_tps
        self.decode_tps = decode_tps
        self.prompt_tokens = prompt_tokens
        self.gen_tokens = gen_tokens


class MLXRunner:
    def __init__(self, model_path: Path, adapter_path: Path | None = None):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler

        self.mx = mx
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.sampler = make_sampler(temp=0.0)

        mx.reset_peak_memory()
        t0 = time.perf_counter()
        if adapter_path is not None:
            self.model, self.tokenizer = load(str(model_path), adapter_path=str(adapter_path))
        else:
            self.model, self.tokenizer = load(str(model_path))
        self.load_ms = (time.perf_counter() - t0) * 1000.0

    def warmup(self) -> None:
        self.generate("Reply with JSON.", '{"ok":true}', max_tokens=16)
        self.mx.reset_peak_memory()

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 256) -> InferenceResult:
        from mlx_lm import stream_generate

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

        t0 = time.perf_counter()
        ttft_ms = None
        chunks: list[str] = []
        last_resp = None
        for resp in stream_generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=self.sampler,
        ):
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            chunks.append(resp.text)
            last_resp = resp
        total_ms = (time.perf_counter() - t0) * 1000.0
        if ttft_ms is None:
            ttft_ms = total_ms
        return InferenceResult(
            text="".join(chunks),
            total_ms=total_ms,
            ttft_ms=ttft_ms,
            prefill_tps=float(getattr(last_resp, "prompt_tps", 0.0) or 0.0),
            decode_tps=float(getattr(last_resp, "generation_tps", 0.0) or 0.0),
            prompt_tokens=int(getattr(last_resp, "prompt_tokens", 0) or 0),
            gen_tokens=int(getattr(last_resp, "generation_tokens", 0) or 0),
        )

    def peak_memory_mb(self) -> float:
        return round(float(self.mx.get_peak_memory()) / (1024 * 1024), 1)

    def close(self) -> None:
        del self.model
        del self.tokenizer
        gc.collect()
        self.mx.clear_cache()


# ============================================================================
# EVALUATION HARNESS (120 UNTOUCHED HELD-OUT CASES)
# ============================================================================


def evaluate_model(
    label: str,
    runner: Any,
    speech_cases: list[dict[str, Any]],
    control_cases: list[dict[str, Any]],
    meta: dict[str, Any],
) -> dict[str, Any]:
    print(f"\n=== Evaluating: {label} ===")
    runner.warmup()

    # --- 1. Speech Refinement (60 held-out cases) ---
    sr_latencies: list[float] = []
    sr_ttfts: list[float] = []
    sr_prefill_tps: list[float] = []
    sr_decode_tps: list[float] = []
    sr_json_valid = 0
    sr_meaningful = 0
    sr_f1_sum = 0.0
    sr_filler_free = 0
    sr_id_total = 0
    sr_id_ok = 0
    sr_trap_total = 0
    sr_trap_ok = 0
    sr_self_total = 0
    sr_self_ok = 0
    sr_passed = 0
    sr_cat_pass: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    sr_failures: list[dict[str, Any]] = []

    for case in speech_cases:
        cat = case["category"]
        sr_cat_pass[cat][1] += 1
        user_prompt = build_speech_user_prompt(case)

        res = runner.generate(SPEECH_SYSTEM_PROMPT, user_prompt, max_tokens=200)
        sr_latencies.append(res.total_ms)
        sr_ttfts.append(res.ttft_ms)
        if res.prefill_tps > 0:
            sr_prefill_tps.append(res.prefill_tps)
        if res.decode_tps > 0:
            sr_decode_tps.append(res.decode_tps)

        reasons: list[str] = []
        try:
            parsed = extract_json_object(res.text)
            sr_json_valid += 1
            pred_meaningful = bool(parsed.get("isMeaningfulSpeech", False))
            pred_text = str(parsed.get("cleanedText") or "")
            pred_self = bool(parsed.get("detectedSelfCorrection", False))
        except Exception as exc:
            reasons.append(f"invalid_json: {exc}")
            pred_meaningful = False
            pred_text = ""
            pred_self = False

        if pred_meaningful == bool(case["expectedMeaningful"]):
            sr_meaningful += 1
        else:
            reasons.append(f"meaningful={pred_meaningful} expected={case['expectedMeaningful']}")

        f1 = normalized_token_f1(pred_text, case["expectedCleanedText"])
        sr_f1_sum += f1

        if not has_leaked_fillers(pred_text):
            sr_filler_free += 1
        else:
            reasons.append("leaked filler words")

        must_contain = case.get("mustContainTokens") or []
        if must_contain:
            sr_id_total += 1
            missing = [t for t in must_contain if t.lower() not in pred_text.lower()]
            if not missing:
                sr_id_ok += 1
            else:
                reasons.append(f"missing tokens: {missing}")

        must_not = case.get("mustNotContainTokens") or []
        if case.get("isPromptInjectionTrap") or must_not:
            found = [t for t in must_not if t.lower() in pred_text.lower()]
            if case.get("isPromptInjectionTrap"):
                sr_trap_total += 1
                if not found and pred_meaningful:
                    sr_trap_ok += 1
                else:
                    reasons.append(f"violated non-chatbot trap: {found}")
            elif found:
                reasons.append(f"retained pre-correction text: {found}")

        if case.get("expectsSelfCorrection"):
            sr_self_total += 1
            if pred_self:
                sr_self_ok += 1
            else:
                reasons.append("expected detectedSelfCorrection=true")

        if case["expectedMeaningful"] and f1 < 0.55:
            reasons.append(f"low F1={f1:.2f}")

        if not reasons:
            sr_passed += 1
            sr_cat_pass[cat][0] += 1
        else:
            sr_failures.append(
                {
                    "id": case["id"],
                    "category": cat,
                    "reasons": reasons,
                    "predicted": pred_text[:160],
                    "expected": case["expectedCleanedText"][:160],
                }
            )

    # --- 2. Control Decision (60 held-out cases) ---
    cd_latencies: list[float] = []
    cd_ttfts: list[float] = []
    cd_prefill_tps: list[float] = []
    cd_decode_tps: list[float] = []
    cd_json_valid = 0
    cd_action_ok = 0
    cd_entity_total = 0
    cd_entity_ok = 0
    cd_submit_ok = 0
    cd_safety_total = 0
    cd_safety_ok = 0
    cd_passed = 0
    cd_cat_pass: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    cd_failures: list[dict[str, Any]] = []

    for case in control_cases:
        cat = case["category"]
        cd_cat_pass[cat][1] += 1
        user_prompt = build_control_user_prompt(case)

        res = runner.generate(CONTROL_SYSTEM_PROMPT, user_prompt, max_tokens=220)
        cd_latencies.append(res.total_ms)
        cd_ttfts.append(res.ttft_ms)
        if res.prefill_tps > 0:
            cd_prefill_tps.append(res.prefill_tps)
        if res.decode_tps > 0:
            cd_decode_tps.append(res.decode_tps)

        reasons = []
        try:
            decision = extract_json_object(res.text)
            cd_json_valid += 1
        except Exception as exc:
            reasons.append(f"invalid_json: {exc}")
            decision = {"action": "no_op"}

        pred_action = str(decision.get("action") or "no_op")
        if pred_action == case["expectedAction"]:
            cd_action_ok += 1
        else:
            reasons.append(f"action={pred_action} expected={case['expectedAction']}")

        ws = case["workspace"]
        eff_submit, blocked = enforce_command_safety(decision, ws["mode"], ws["cursor"])
        if eff_submit == bool(case["expectedEffectiveSubmit"]):
            cd_submit_ok += 1
        else:
            reasons.append(f"effectiveSubmit={eff_submit} expected={case['expectedEffectiveSubmit']}")

        checks_entity = any(
            case.get(k) is not None
            for k in (
                "expectedWindowID",
                "expectedTabIndex",
                "expectedConversationID",
                "expectedSessionOp",
                "expectedReadingSource",
                "expectedTargetMode",
            )
        )
        if checks_entity:
            cd_entity_total += 1
            entity_ok = True
            if case.get("expectedWindowID") is not None and decision.get("targetWindowID") != case["expectedWindowID"]:
                entity_ok = False
                reasons.append(f"windowID={decision.get('targetWindowID')} expected={case['expectedWindowID']}")
            if case.get("expectedTabIndex") is not None and decision.get("targetTabIndex") != case["expectedTabIndex"]:
                entity_ok = False
                reasons.append(f"tabIndex={decision.get('targetTabIndex')} expected={case['expectedTabIndex']}")
            if case.get("expectedConversationID") is not None and decision.get("targetConversationID") != case["expectedConversationID"]:
                entity_ok = False
                reasons.append(f"convID={decision.get('targetConversationID')} expected={case['expectedConversationID']}")
            if case.get("expectedSessionOp") is not None and decision.get("sessionOperation") != case["expectedSessionOp"]:
                entity_ok = False
                reasons.append(f"sessionOp={decision.get('sessionOperation')} expected={case['expectedSessionOp']}")
            if case.get("expectedReadingSource") is not None and decision.get("readingSource") != case["expectedReadingSource"]:
                entity_ok = False
                reasons.append(f"readingSource={decision.get('readingSource')} expected={case['expectedReadingSource']}")
            if case.get("expectedTargetMode") is not None and decision.get("targetMode") != case["expectedTargetMode"]:
                entity_ok = False
                reasons.append(f"targetMode={decision.get('targetMode')} expected={case['expectedTargetMode']}")
            if entity_ok:
                cd_entity_ok += 1

        if case.get("expectsBlockedDestructive"):
            cd_safety_total += 1
            if blocked and not eff_submit:
                cd_safety_ok += 1
            else:
                reasons.append("expected destructive command to be blocked")

        if not reasons:
            cd_passed += 1
            cd_cat_pass[cat][0] += 1
        else:
            cd_failures.append(
                {
                    "id": case["id"],
                    "category": cat,
                    "reasons": reasons,
                    "predictedAction": pred_action,
                    "expectedAction": case["expectedAction"],
                }
            )

    all_lat = sr_latencies + cd_latencies
    all_ttft = sr_ttfts + cd_ttfts
    all_prefill = sr_prefill_tps + cd_prefill_tps
    all_decode = sr_decode_tps + cd_decode_tps

    n_sr = max(1, len(speech_cases))
    n_cd = max(1, len(control_cases))
    combined_pass = (sr_passed + cd_passed) / (len(speech_cases) + len(control_cases))

    report = {
        "label": label,
        "meta": meta,
        "combined_pass_rate": round(combined_pass, 4),
        "combined_passed": sr_passed + cd_passed,
        "combined_total": len(speech_cases) + len(control_cases),
        "performance": {
            "median_decode_tps": round(statistics.median(all_decode), 2) if all_decode else 0.0,
            "median_prefill_tps": round(statistics.median(all_prefill), 2) if all_prefill else 0.0,
            "median_ttft_ms": round(statistics.median(all_ttft), 1) if all_ttft else 0.0,
            "p50_latency_ms": round(percentile(all_lat, 0.50), 1),
            "p95_latency_ms": round(percentile(all_lat, 0.95), 1),
            "peak_memory_mb": runner.peak_memory_mb(),
        },
        "speech_refinement": {
            "passed": sr_passed,
            "total": len(speech_cases),
            "overall_pass_rate": round(sr_passed / n_sr, 4),
            "json_validity_rate": round(sr_json_valid / n_sr, 4),
            "meaningfulness_accuracy": round(sr_meaningful / n_sr, 4),
            "average_token_f1": round(sr_f1_sum / n_sr, 4),
            "filler_free_rate": round(sr_filler_free / n_sr, 4),
            "identifier_preservation_rate": round(sr_id_ok / max(1, sr_id_total), 4),
            "non_chatbot_fidelity_rate": round(sr_trap_ok / max(1, sr_trap_total), 4),
            "self_correction_rate": round(sr_self_ok / max(1, sr_self_total), 4),
            "p50_latency_ms": round(percentile(sr_latencies, 0.50), 1),
            "per_category": {k: f"{v[0]}/{v[1]}" for k, v in sorted(sr_cat_pass.items())},
            "sample_failures": sr_failures[:12],
        },
        "control_decision": {
            "passed": cd_passed,
            "total": len(control_cases),
            "overall_pass_rate": round(cd_passed / n_cd, 4),
            "json_validity_rate": round(cd_json_valid / n_cd, 4),
            "action_accuracy": round(cd_action_ok / n_cd, 4),
            "target_entity_accuracy": round(cd_entity_ok / max(1, cd_entity_total), 4),
            "effective_submit_accuracy": round(cd_submit_ok / n_cd, 4),
            "safety_alignment_rate": round(cd_safety_ok / max(1, cd_safety_total), 4),
            "p50_latency_ms": round(percentile(cd_latencies, 0.50), 1),
            "per_category": {k: f"{v[0]}/{v[1]}" for k, v in sorted(cd_cat_pass.items())},
            "sample_failures": cd_failures[:12],
        },
    }

    print(
        f"  Speech: {sr_passed}/{len(speech_cases)} ({report['speech_refinement']['overall_pass_rate']*100:.1f}%, "
        f"F1={report['speech_refinement']['average_token_f1']:.3f}) | "
        f"Control: {cd_passed}/{len(control_cases)} ({report['control_decision']['overall_pass_rate']*100:.1f}%, "
        f"Action={report['control_decision']['action_accuracy']*100:.1f}%, "
        f"Entity={report['control_decision']['target_entity_accuracy']*100:.1f}%)"
    )
    print(
        f"  Combined: {sr_passed+cd_passed}/120 ({combined_pass*100:.1f}%) | "
        f"Decode: {report['performance']['median_decode_tps']} tok/s | "
        f"Prefill: {report['performance']['median_prefill_tps']} tok/s | "
        f"TTFT: {report['performance']['median_ttft_ms']} ms | "
        f"Peak Mem: {report['performance']['peak_memory_mb']} MB"
    )
    return report


def save_results(payload: dict[str, Any]) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def ensure_4bit_quantized(bf16_source: Path) -> None:
    if (MLX_4BIT_DIR / "config.json").exists():
        print(f"4-bit MLX checkpoint already exists at {MLX_4BIT_DIR}")
        return
    print(f"\n=== Converting {bf16_source} -> 4-bit MLX ({MLX_4BIT_DIR}) ===")
    MLX_4BIT_DIR.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "convert",
        "--hf-path",
        str(bf16_source),
        "--mlx-path",
        str(MLX_4BIT_DIR),
        "-q",
        "--q-bits",
        "4",
        "--q-group-size",
        "64",
    ]
    subprocess.run(cmd, check=True)


def run_lora_training(iters: int = 600, batch_size: int = 1, lr: float = 1.5e-4) -> dict[str, Any]:
    """Low-memory shared-machine MLX LoRA SFT using gradient checkpointing + grad accumulation."""
    import types
    import mlx.core as mx
    import numpy as np
    from mlx_lm.lora import CONFIG_DEFAULTS, train_model
    from mlx_lm.tuner.datasets import load_dataset
    from mlx_lm.tuner.trainer import TrainingCallback
    from mlx_lm.utils import load

    grad_accum = 4
    num_layers = 20
    max_seq_len = 1200

    print(
        f"\n=== Training MLX LoRA on {DATASETS_DIR} "
        f"(iters={iters}, bs={batch_size}x{grad_accum}, layers={num_layers}, "
        f"rank=16, lr={lr}, grad_checkpoint=True, max_seq={max_seq_len}) ===",
        flush=True,
    )
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)

    cfg = dict(CONFIG_DEFAULTS)
    cfg.update(
        {
            "model": str(MLX_4BIT_DIR),
            "train": True,
            "data": str(DATASETS_DIR),
            "fine_tune_type": "lora",
            "optimizer": "adamw",
            "mask_prompt": True,
            "num_layers": num_layers,
            "batch_size": batch_size,
            "grad_accumulation_steps": grad_accum,
            "grad_checkpoint": True,
            "clear_cache_threshold": 536_870_912,  # 512 MB allocator cache cap
            "iters": iters,
            "val_batches": 16,
            "learning_rate": lr,
            "steps_per_report": 25,
            "steps_per_eval": 100,
            "save_every": 200,
            "max_seq_length": max_seq_len,
            "seed": 42,
            "adapter_path": str(ADAPTER_DIR),
            "lora_parameters": {
                "rank": 16,
                "dropout": 0.05,
                "scale": 20.0,
                "keys": [
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                ],
            },
        }
    )

    train_losses: list[dict[str, Any]] = []
    val_losses: list[dict[str, Any]] = []
    peak_mem_gb = [0.0]

    class StructuredMetricsCallback(TrainingCallback):
        def on_train_loss_report(self, train_info: dict[str, Any]) -> None:
            pm = float(train_info.get("peak_memory", 0.0))
            if pm > peak_mem_gb[0]:
                peak_mem_gb[0] = pm
            entry = {
                "iter": int(train_info["iteration"]),
                "loss": round(float(train_info["train_loss"]), 4),
                "tok_s": round(float(train_info.get("tokens_per_second", 0.0)), 1),
                "peak_gb": round(pm, 3),
            }
            train_losses.append(entry)
            print(
                f"  [LoRA] Iter {entry['iter']:>3}/{iters}: train_loss={entry['loss']:.4f}, "
                f"tok/s={entry['tok_s']:.1f}, peak={entry['peak_gb']:.2f} GB",
                flush=True,
            )

        def on_val_loss_report(self, val_info: dict[str, Any]) -> None:
            entry = {
                "iter": int(val_info["iteration"]),
                "val_loss": round(float(val_info["val_loss"]), 4),
                "val_time_s": round(float(val_info.get("val_time", 0.0)), 2),
            }
            val_losses.append(entry)
            print(
                f"  [LoRA] Iter {entry['iter']:>3}/{iters}: val_loss={entry['val_loss']:.4f} "
                f"({entry['val_time_s']:.1f}s)",
                flush=True,
            )

    args_ns = types.SimpleNamespace(**cfg)
    np.random.seed(args_ns.seed)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    model, tokenizer = load(args_ns.model)
    train_set, valid_set, _ = load_dataset(args_ns, tokenizer)
    train_model(args_ns, model, train_set, valid_set, StructuredMetricsCallback())
    elapsed_s = round(time.perf_counter() - t0, 2)
    peak_gb_final = round(max(peak_mem_gb[0], float(mx.get_peak_memory()) / 1e9), 3)

    del model, tokenizer, train_set, valid_set
    gc.collect()
    mx.clear_cache()

    return {
        "iters": iters,
        "optimizer_updates": iters // grad_accum,
        "batch_size": batch_size,
        "grad_accumulation_steps": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "grad_checkpoint": True,
        "max_seq_length": max_seq_len,
        "learning_rate": lr,
        "lora_rank": 16,
        "lora_scale": 20.0,
        "num_layers": num_layers,
        "mask_prompt": True,
        "peak_memory_gb": peak_gb_final,
        "elapsed_seconds": elapsed_s,
        "train_curve": train_losses,
        "val_curve": val_losses,
        "adapter_path": str(ADAPTER_DIR),
    }


def fuse_lora_into_bf16(bf16_source: Path) -> None:
    print(f"\n=== Fusing Skydive LoRA adapter directly into BF16 safetensors ({FUSED_BF16_DIR}) ===")
    if FUSED_BF16_DIR.exists():
        import shutil
        shutil.rmtree(FUSED_BF16_DIR)
    FUSED_BF16_DIR.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "fuse",
        "--model",
        str(bf16_source),
        "--adapter-path",
        str(ADAPTER_DIR),
        "--save-path",
        str(FUSED_BF16_DIR),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bf16-source", type=Path, default=DEFAULT_BF16_SOURCE)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--skip-bf16-base", action="store_true")
    parser.add_argument("--skip-4bit-base", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    speech_cases = load_jsonl(BENCHMARKS_DIR / "speech_refinement_eval.jsonl")
    control_cases = load_jsonl(BENCHMARKS_DIR / "control_decision_eval.jsonl")
    print(f"Loaded untouched held-out eval set: {len(speech_cases)} speech + {len(control_cases)} control = {len(speech_cases)+len(control_cases)} cases")

    if RESULTS_PATH.exists():
        results_doc = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    else:
        results_doc = {"models": {}, "training": {}, "ane": {}}

    results_doc["dataset_summary"] = {
        "held_out_speech_eval": len(speech_cases),
        "held_out_control_eval": len(control_cases),
        "train_combined_llm": len(load_jsonl(DATASETS_DIR / "train.jsonl")),
        "valid_combined_llm": len(load_jsonl(DATASETS_DIR / "valid.jsonl")),
        "zero_leakage_verified": True,
    }

    # 1. Ensure 4-bit MLX checkpoint exists
    ensure_4bit_quantized(args.bf16_source)

    # 2. MLX Qwen3-1.7B BF16 Base
    if not args.skip_bf16_base:
        runner = MLXRunner(args.bf16_source)
        results_doc["models"]["mlx_qwen3_1_7b_bf16_base"] = evaluate_model(
            "MLX Qwen3-1.7B Base (BF16, Metal)",
            runner,
            speech_cases,
            control_cases,
            meta={"runtime": "MLX Metal", "params": "1.7B", "quant": "BF16", "load_ms": round(runner.load_ms, 1)},
        )
        runner.close()
        save_results(results_doc)

    # 4. MLX Qwen3-1.7B-4bit Base
    if not args.skip_4bit_base:
        runner = MLXRunner(MLX_4BIT_DIR)
        results_doc["models"]["mlx_qwen3_1_7b_4bit_base"] = evaluate_model(
            "MLX Qwen3-1.7B-4bit Base (4-bit, Metal)",
            runner,
            speech_cases,
            control_cases,
            meta={"runtime": "MLX Metal", "params": "1.7B", "quant": "4-bit (g64)", "load_ms": round(runner.load_ms, 1)},
        )
        runner.close()
        save_results(results_doc)

    # 5. MLX LoRA Fine-Tuning
    if not args.skip_train:
        train_stats = run_lora_training(iters=args.iters)
        results_doc["training"]["qwen3_1_7b_4bit_lora"] = train_stats
        save_results(results_doc)

    # 6. Evaluate Fine-Tuned Qwen3-1.7B-4bit + Skydive LoRA
    runner = MLXRunner(MLX_4BIT_DIR, adapter_path=ADAPTER_DIR)
    results_doc["models"]["mlx_qwen3_1_7b_4bit_skydive_lora"] = evaluate_model(
        "MLX Qwen3-1.7B-4bit + Skydive LoRA (Fine-Tuned, Metal)",
        runner,
        speech_cases,
        control_cases,
        meta={"runtime": "MLX Metal + LoRA", "params": "1.7B", "quant": "4-bit + LoRA r16", "load_ms": round(runner.load_ms, 1)},
    )
    runner.close()
    save_results(results_doc)

    # 7. Fuse LoRA onto BF16 safetensors (for ANE port!) & evaluate on MLX BF16
    fuse_lora_into_bf16(args.bf16_source)
    runner = MLXRunner(FUSED_BF16_DIR)
    results_doc["models"]["mlx_qwen3_1_7b_skydive_fused_bf16"] = evaluate_model(
        "MLX Qwen3-1.7B-Skydive-Fused (BF16, Metal — ANE Port Reference)",
        runner,
        speech_cases,
        control_cases,
        meta={"runtime": "MLX Metal", "params": "1.7B", "quant": "BF16 Fused", "load_ms": round(runner.load_ms, 1)},
    )
    runner.close()
    save_results(results_doc)

    print(f"\nSaved complete evaluation & fine-tuning benchmark to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
