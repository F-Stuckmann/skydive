#!/usr/bin/env python3
"""Skydive Agent Log Triage, Anomaly Evaluation & Benchmark Promotion Script.

Designed so both developers and coding agents (e.g. Antigravity) can inspect
flagged interaction bundles (`~/.skydive/logs/flagged/<id>/AGENT_VIEW.md` and
`interaction.json`), diagnose regressions across all 5 modalities (`vision`,
`voice`, `speech`, `transcription`, `llm_control`) + FSM, and promote fixed
cases directly into `Benchmarks/*.jsonl` for regression testing and fine-tuning.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import sys
import wave
from pathlib import Path
from typing import Any


MODALITY_BENCHMARK_FILES = {
    "vision": "vision_grounding_eval.jsonl",
    "voice": "voice_tts_eval.jsonl",
    "speech": "speech_refinement_eval.jsonl",
    "transcription": "transcription_eval.jsonl",
    "llm_control": "control_decision_eval.jsonl",
}


def resolve_log_dir(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env_dir = os.environ.get("SKYDIVE_LOG_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    home_logs = Path.home() / ".skydive" / "logs"
    if home_logs.exists():
        return home_logs
    return Path("/tmp/skydive-logs")


def load_deduped_interactions(log_dir: Path, flagged_only: bool = False) -> list[dict[str, Any]]:
    jsonl_path = log_dir / "interactions.jsonl"
    ordered_ids: list[str] = []
    by_id: dict[str, dict[str, Any]] = {}

    if jsonl_path.exists():
        for raw_line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line.startswith("{"):
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            iid = rec.get("interactionID")
            if not iid:
                continue
            if iid not in by_id:
                ordered_ids.append(iid)
            by_id[iid] = rec

    # Overlay any manually edited flagged/<id>/interaction.json files.
    flagged_dir = log_dir / "flagged"
    if flagged_dir.exists():
        for bundle in sorted(flagged_dir.iterdir()):
            json_file = bundle / "interaction.json"
            if json_file.is_file():
                try:
                    rec = json.loads(json_file.read_text(encoding="utf-8"))
                    iid = rec.get("interactionID") or bundle.name
                    if iid not in by_id:
                        ordered_ids.append(iid)
                    by_id[iid] = rec
                except json.JSONDecodeError:
                    continue

    records = [by_id[i] for i in reversed(ordered_ids)]
    if flagged_only:
        records = [r for r in records if r.get("flag") is not None]
    return records


def cmd_list(log_dir: Path, flagged_only: bool, limit: int) -> int:
    records = load_deduped_interactions(log_dir, flagged_only=flagged_only)[:limit]
    print(f"=== Skydive Logs ({len(records)}) [{log_dir}] ===")
    for rec in records:
        flag = rec.get("flag")
        mark = "🚩" if flag else "  "
        action = (rec.get("routedAction") or {}).get("decision", {}).get("action", "none")
        raw = (rec.get("rawTranscript") or "").replace("\n", " ")[:52]
        note = f" | note={flag.get('userNote')}" if (flag and flag.get("userNote")) else ""
        print(f"{mark} {rec.get('interactionID')} | {rec.get('mode')} | {action} | raw=\"{raw}\"{note}")
    return 0


def cmd_view(log_dir: Path, target: str) -> int:
    records = load_deduped_interactions(log_dir, flagged_only=False)
    rec: dict[str, Any] | None = None
    if target in ("latest", "latest-flagged"):
        flagged = [r for r in records if r.get("flag") is not None]
        rec = flagged[0] if flagged else (records[0] if records else None)
    else:
        rec = next((r for r in records if r.get("interactionID") == target), None)

    if rec is None:
        print(f"No interaction found for '{target}' in {log_dir}", file=sys.stderr)
        return 1

    iid = rec["interactionID"]
    md_path = log_dir / "flagged" / iid / "AGENT_VIEW.md"
    if md_path.is_file():
        print(md_path.read_text(encoding="utf-8"))
    else:
        print(json.dumps(rec, indent=2, sort_keys=True))
    return 0


def cmd_analyze(log_dir: Path, flagged_only: bool, as_json: bool) -> int:
    records = load_deduped_interactions(log_dir, flagged_only=flagged_only)
    anomalies: collections.Counter[str] = collections.Counter()
    modalities: collections.Counter[str] = collections.Counter()
    latencies: list[float] = []

    for rec in records:
        flag = rec.get("flag") or {}
        for a in flag.get("detectedAnomalies") or []:
            anomalies[a] += 1
        for m in flag.get("suspectedModalities") or []:
            modalities[m] += 1
        total_ms = (rec.get("latenciesMs") or {}).get("totalMs")
        if isinstance(total_ms, (int, float)) and total_ms > 0:
            latencies.append(float(total_ms))

    summary = {
        "logDir": str(log_dir),
        "inspectedTurns": len(records),
        "flaggedTurns": sum(1 for r in records if r.get("flag") is not None),
        "anomalyCounts": dict(anomalies.most_common()),
        "suspectedModalityCounts": dict(modalities.most_common()),
        "meanLatencyMs": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "latestFlaggedIDs": [r["interactionID"] for r in records if r.get("flag") is not None][:5],
    }

    if as_json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print("=== Skydive Agent Triage Summary ===")
        print(f"Log Directory : {summary['logDir']}")
        print(f"Turns         : {summary['inspectedTurns']} total / {summary['flaggedTurns']} flagged")
        print(f"Mean Latency  : {summary['meanLatencyMs']} ms")
        print("Anomalies     :", summary["anomalyCounts"] or "none")
        print("Modalities    :", summary["suspectedModalityCounts"] or "none")
        if summary["latestFlaggedIDs"]:
            print("Latest Flagged:", ", ".join(summary["latestFlaggedIDs"]))
    return 0


def cmd_promote(
    log_dir: Path,
    interaction_id: str,
    modality: str,
    expected_text: str | None,
    expected_action: str | None,
    benchmarks_dir: Path,
    allow_pending: bool = False,
) -> int:
    if modality not in MODALITY_BENCHMARK_FILES:
        print(f"Invalid modality '{modality}'. Choose from: {', '.join(MODALITY_BENCHMARK_FILES)}", file=sys.stderr)
        return 1

    records = load_deduped_interactions(log_dir, flagged_only=False)
    rec = (
        next((r for r in records if r.get("flag") is not None), None)
        if interaction_id in ("latest", "latest-flagged")
        else next((r for r in records if r.get("interactionID") == interaction_id), None)
    )
    if rec is None:
        print(f"Interaction '{interaction_id}' not found in {log_dir}", file=sys.stderr)
        return 1

    iid = rec["interactionID"]
    case_id = f"flagged-{iid}"
    correction = rec.get("expectedCorrection") or {}
    target_file = benchmarks_dir / MODALITY_BENCHMARK_FILES[modality]
    benchmarks_dir.mkdir(parents=True, exist_ok=True)

    existing: list[dict[str, Any]] = []
    if target_file.exists():
        for raw in target_file.read_text(encoding="utf-8").splitlines():
            raw = raw.strip()
            if raw.startswith("{"):
                item = json.loads(raw)
                if item.get("id") != case_id:
                    existing.append(item)

    if modality == "speech":
        cleaned = expected_text or correction.get("expectedCleanedSpeech") or (rec.get("refinedSpeech") or {}).get("cleanedText") or ""
        new_case = {
            "id": case_id,
            "category": "flagged_regression",
            "rawTranscript": rec.get("rawTranscript", ""),
            "cursor": (rec.get("workspace") or {}).get("cursor") or {},
            "vocabulary": [],
            "expectedMeaningful": bool(cleaned),
            "expectedCleanedText": cleaned,
            "mustContainTokens": [],
            "mustNotContainTokens": [],
            "expectsSelfCorrection": False,
            "isPromptInjectionTrap": False,
        }
    elif modality == "llm_control":
        action = expected_action or correction.get("expectedAction") or (rec.get("routedAction") or {}).get("decision", {}).get("action")
        if not action:
            print("Provide --expected-action or populate expectedCorrection.expectedAction", file=sys.stderr)
            return 1
        new_case = {
            "id": case_id,
            "category": "flagged_regression",
            "rawTranscript": rec.get("rawTranscript", ""),
            "refinedText": expected_text or (rec.get("refinedSpeech") or {}).get("cleanedText") or rec.get("rawTranscript", ""),
            "workspace": rec.get("workspace") or {},
            "expectedAction": action,
            "expectedEffectiveSubmit": action == "submit_input",
            "expectsBlockedDestructive": False,
        }
    elif modality == "transcription":
        truth = (expected_text or correction.get("expectedTranscript") or "").strip()
        if not truth and not allow_pending:
            print("Provide --expected-text for transcription ground truth (or pass --allow-pending)", file=sys.stderr)
            return 1
        audio_rel = f"flagged/{iid}/utterance.wav"
        duration_sec = 0.0
        src_audio = rec.get("audioWAVPath")
        if src_audio and Path(src_audio).is_file():
            audio_rel = f"samples/flagged/{iid}/utterance.wav"
            dest_audio = benchmarks_dir / audio_rel
            dest_audio.parent.mkdir(parents=True, exist_ok=True)
            if Path(src_audio).resolve() != dest_audio.resolve():
                shutil.copy2(src_audio, dest_audio)
            try:
                with wave.open(str(dest_audio), "rb") as wf:
                    rate = wf.getframerate()
                    if rate > 0:
                        duration_sec = round(wf.getnframes() / float(rate), 3)
            except Exception:
                duration_sec = 0.0
        flag_info = rec.get("flag") or {}
        cursor = (rec.get("workspace") or {}).get("cursor") or {}
        new_case = {
            "id": case_id,
            "category": "bad_transcription" if flag_info.get("reason") == "bad_transcription" else "flagged_regression",
            "audioRelativePath": audio_rel,
            "durationSeconds": duration_sec,
            "contextualVocabulary": [],
            "rawHypothesis": rec.get("rawTranscript", ""),
            "expectedTranscript": truth,
            "sttBackend": rec.get("activeSTTBackend"),
            "cursorApp": cursor.get("appName") or None,
            "userNote": flag_info.get("userNote"),
            "needsGroundTruth": not bool(truth),
        }
    elif modality == "vision":
        summary = expected_text or correction.get("agentNotes") or (rec.get("flag") or {}).get("userNote")
        if not summary:
            print("Provide --expected-text describing expected visual grounding", file=sys.stderr)
            return 1
        cursor = (rec.get("workspace") or {}).get("cursor") or {}
        new_case = {
            "id": case_id,
            "category": "flagged_regression",
            "imageRelativePath": rec.get("windowPNGPath") or f"flagged/{iid}/window.png",
            "userQuestion": rec.get("rawTranscript") or "What is visible in the focused window?",
            "workspaceSummary": f"{cursor.get('appName', 'Unknown')} — {cursor.get('windowTitle', '')}",
            "expectedOutput": {
                "focusedAppSummary": summary,
                "detectedWaitingPromptOrQuestion": False,
                "suggestedTargetText": cursor.get("windowTitle", ""),
                "visibleErrorSummary": rec.get("errorMessage"),
            },
        }
    else:  # voice
        spoken = expected_text or correction.get("expectedSpokenText")
        if not spoken:
            print("Provide --expected-text with expected spoken pronunciation", file=sys.stderr)
            return 1
        new_case = {
            "id": case_id,
            "category": "flagged_regression",
            "audioRelativePath": rec.get("audioWAVPath"),
            "rawTechnicalText": (rec.get("readingSynthesis") or {}).get("spokenText") or rec.get("rawTranscript", ""),
            "expectedSpokenPhoneticText": spoken,
            "phonemeOverrides": {},
            "speakingRate": 1.05,
            "prosodyStyle": "concise_briefing",
        }

    existing.append(new_case)
    target_file.write_text("\n".join(json.dumps(x, sort_keys=True) for x in existing) + "\n", encoding="utf-8")
    print(f"Promoted {iid} -> {target_file} ({len(existing)} total cases)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Skydive Flagged Log Triage & Benchmark Promotion Tool")
    parser.add_argument("--log-dir", help="Flight recorder directory (default: $SKYDIVE_LOG_DIR or ~/.skydive/logs)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List recent or flagged interactions")
    p_list.add_argument("--flagged-only", action="store_true")
    p_list.add_argument("--limit", type=int, default=20)

    p_view = sub.add_parser("view", help="Print AGENT_VIEW.md dossier for an interaction or 'latest'")
    p_view.add_argument("target", nargs="?", default="latest")

    p_analyze = sub.add_parser("analyze", help="Aggregate anomaly & modality failure statistics")
    p_analyze.add_argument("--flagged-only", action="store_true")
    p_analyze.add_argument("--json", action="store_true")

    p_promote = sub.add_parser("promote", help="Promote a flagged interaction into Benchmarks/*.jsonl")
    p_promote.add_argument("interaction_id")
    p_promote.add_argument("--modality", required=True, choices=sorted(MODALITY_BENCHMARK_FILES))
    p_promote.add_argument("--expected-text")
    p_promote.add_argument("--expected-action")
    p_promote.add_argument("--allow-pending", action="store_true")
    p_promote.add_argument("--benchmarks-dir", default="Benchmarks")

    args = parser.parse_args()
    log_dir = resolve_log_dir(args.log_dir)

    if args.command == "list":
        return cmd_list(log_dir, args.flagged_only, args.limit)
    if args.command == "view":
        return cmd_view(log_dir, args.target)
    if args.command == "analyze":
        return cmd_analyze(log_dir, args.flagged_only, args.json)
    if args.command == "promote":
        return cmd_promote(
            log_dir,
            args.interaction_id,
            args.modality,
            args.expected_text,
            args.expected_action,
            Path(args.benchmarks_dir),
            allow_pending=args.allow_pending,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
