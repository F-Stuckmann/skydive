#!/usr/bin/env python3
"""Skydive Apple Neural Engine (ANE) Repo Evaluation & Port Benchmark.

Evaluates:
  1. `maderix/ANE` low-level ANE silicon microbenchmarks (`inmem_peak` FP16 TFLOPS,
     `ane_int8_bench` INT8 W8A8 TOPS vs FP16 speedup) on this Apple Silicon Mac.
  2. `skyfallsin/ane.cpp` (forked from `johnmai-dev/ANE-LM`) running our ported
     fine-tuned `Qwen3-1.7B-Skydive-Fused` (`safetensors` -> ANE FP16 blobs):
       - Weight conversion time (`ane.cpp convert`)
       - Cold MIL compile + load time vs warm cached load time
       - W-lane prefill batching sweep (`ANE_PREFILL_BATCH=4, 16, 32`)
       - Peak resident RAM (MB) & 0 MB Metal GPU VRAM
       - Live held-out Skydive accuracy (Speech Refinement + Control Decision)
         using the exact same `evaluate_model` scorer as `eval_and_finetune_mlx.py`!

Saves all results into `Benchmarks/results/model_and_ane_benchmark.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_robust_datasets import CONTROL_SYSTEM_PROMPT, SPEECH_SYSTEM_PROMPT  # noqa: E402
from eval_and_finetune_mlx import (  # noqa: E402
    BENCHMARKS_DIR,
    FUSED_BF16_DIR,
    RESULTS_PATH,
    InferenceResult,
    build_control_user_prompt,
    build_speech_user_prompt,
    evaluate_model,
    load_jsonl,
    save_results,
)

ANE_CPP_BIN = REPO_ROOT / "experiments" / "ane_repos" / "ane.cpp" / "build" / "ane.cpp"
MADERIX_BUILD_DIR = REPO_ROOT / "experiments" / "ane_repos" / "maderix-ANE" / "build"


def run_maderix_microbenchmarks() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("inmem_peak", "ane_int8_bench"):
        bin_path = MADERIX_BUILD_DIR / name
        if not bin_path.exists():
            out[name] = {"available": False, "error": f"Binary not found at {bin_path}"}
            continue
        print(f"\n=== Running maderix/ANE microbenchmark: {name} ===", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(bin_path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        elapsed_s = round(time.perf_counter() - t0, 2)
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        print(combined, flush=True)
        out[name] = {
            "available": True,
            "exit_code": proc.returncode,
            "elapsed_s": elapsed_s,
            "raw_output": combined[:4000],
        }
        # Extract peak TFLOPS / TOPS numbers if present
        tflops = [float(m) for m in re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*(?:TFLOPS|TOPS)", combined, re.IGNORECASE)]
        if tflops:
            out[name]["peak_tops_or_tflops"] = max(tflops)
    return out


def run_weight_conversion(model_dir: Path) -> dict[str, Any]:
    ane_weights_dir = model_dir / "ane_weights"
    if ane_weights_dir.exists() and any(ane_weights_dir.iterdir()):
        print(f"ANE FP16 weights already converted at {ane_weights_dir}", flush=True)
        return {"already_converted": True, "path": str(ane_weights_dir)}
    print(f"\n=== Pre-converting BF16 safetensors -> ANE FP16 blobs ({model_dir}) ===", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(ANE_CPP_BIN), "convert", "--model", str(model_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    print(combined, flush=True)
    return {
        "already_converted": False,
        "elapsed_ms": elapsed_ms,
        "output": combined[-500:],
        "path": str(ane_weights_dir),
    }


class ANEStdioRunner:
    """Drives `ane.cpp eval-stdio` in a single persistent warm ANE process."""

    def __init__(
        self,
        model_dir: Path,
        prefill_batch: int = 16,
        direct_eval: bool = True,
        use_ane_cache: bool = True,
    ):
        self.model_dir = model_dir
        self.prefill_batch = prefill_batch
        self.direct_eval = direct_eval
        self.use_ane_cache = use_ane_cache
        self._peak_rss_mb = 0.0
        self._req_counter = 0

        env = os.environ.copy()
        env["ANE_PREFILL_BATCH"] = str(prefill_batch)
        env["ANE_USE_DIRECT_EVAL"] = "1" if direct_eval else "0"

        cmd = [str(ANE_CPP_BIN), "eval-stdio", "--model", str(model_dir)]
        if not use_ane_cache:
            cmd.append("--no-ane-cache")

        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self.ps_proc = psutil.Process(self.proc.pid)

        assert self.proc.stdout is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            err_tail = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"ane.cpp eval-stdio exited before ready. stderr:\n{err_tail}")
        ready_obj = json.loads(ready_line)
        self.load_ms = float(ready_obj.get("load_ms", (time.perf_counter() - t0) * 1000.0))
        self._sample_rss()

    def _sample_rss(self) -> None:
        try:
            rss_mb = self.ps_proc.memory_info().rss / (1024 * 1024)
            if rss_mb > self._peak_rss_mb:
                self._peak_rss_mb = rss_mb
        except Exception:
            pass

    def warmup(self) -> None:
        self.generate("Reply with JSON.", '{"ok":true}', max_tokens=16)

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 220) -> InferenceResult:
        self._req_counter += 1
        req = {
            "id": str(self._req_counter),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temp": 0.0,
            "enable_thinking": False,
        }
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()

        resp_line = self.proc.stdout.readline()
        if not resp_line:
            err_tail = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"ane.cpp eval-stdio crashed on request #{self._req_counter}. stderr:\n{err_tail}")

        data = json.loads(resp_line)
        self._sample_rss()
        if self._req_counter % 10 == 0:
            print(
                f"  [ANE progress] req #{self._req_counter}: "
                f"prefill={data.get('prompt_tps', 0):.1f} tok/s, "
                f"decode={data.get('generation_tps', 0):.1f} tok/s, "
                f"ttft={data.get('ttft_ms', 0):.0f} ms, "
                f"rss={self._peak_rss_mb:.0f} MB",
                flush=True,
            )

        return InferenceResult(
            text=str(data.get("text") or ""),
            total_ms=float(data.get("total_ms") or 0.0),
            ttft_ms=float(data.get("ttft_ms") or 0.0),
            prefill_tps=float(data.get("prompt_tps") or 0.0),
            decode_tps=float(data.get("generation_tps") or 0.0),
            prompt_tokens=int(data.get("prompt_tokens") or 0),
            gen_tokens=int(data.get("generation_tokens") or 0),
        )

    def peak_memory_mb(self) -> float:
        self._sample_rss()
        return round(self._peak_rss_mb, 1)

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def stratified_subset(cases: list[dict[str, Any]], target_count: int) -> list[dict[str, Any]]:
    """Deterministic category-balanced subset preserving every failure category."""
    if len(cases) <= target_count:
        return list(cases)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cases:
        by_cat[c["category"]].append(c)
    selected: list[dict[str, Any]] = []
    # Round-robin across sorted categories so every category is represented proportionally
    cats = sorted(by_cat.keys())
    idx = 0
    while len(selected) < target_count:
        added_any = False
        for cat in cats:
            if idx < len(by_cat[cat]) and len(selected) < target_count:
                selected.append(by_cat[cat][idx])
                added_any = True
        if not added_any:
            break
        idx += 1
    return selected


def run_prefill_batch_sweep(
    model_dir: Path,
    speech_cases: list[dict[str, Any]],
    control_cases: list[dict[str, Any]],
) -> tuple[dict[str, Any], int]:
    """Sweeps ANE_PREFILL_BATCH in {4, 16, 32} and returns (sweep_results, best_batch)."""
    print("\n=== Sweeping ANE_PREFILL_BATCH (4, 16, 32) on Qwen3-1.7B-Skydive-Fused ===", flush=True)
    probe_prompts = [
        (SPEECH_SYSTEM_PROMPT, build_speech_user_prompt(speech_cases[10]), 120),
        (CONTROL_SYSTEM_PROMPT, build_control_user_prompt(control_cases[0]), 160),
        (CONTROL_SYSTEM_PROMPT, build_control_user_prompt(control_cases[25]), 160),
    ]

    sweep: dict[str, Any] = {}
    best_batch = 16
    best_total_ms = float("inf")

    for batch in (4, 16, 32):
        runner = ANEStdioRunner(model_dir, prefill_batch=batch, direct_eval=True, use_ane_cache=True)
        runner.warmup()
        prefill_vals, decode_vals, ttft_vals, total_vals = [], [], [], []
        for sys_p, usr_p, max_t in probe_prompts:
            res = runner.generate(sys_p, usr_p, max_tokens=max_t)
            prefill_vals.append(res.prefill_tps)
            decode_vals.append(res.decode_tps)
            ttft_vals.append(res.ttft_ms)
            total_vals.append(res.total_ms)
        rss = runner.peak_memory_mb()
        load_ms = runner.load_ms
        runner.close()

        med_total = statistics.median(total_vals)
        sweep[f"batch_{batch}"] = {
            "prefill_batch": batch,
            "load_ms": round(load_ms, 1),
            "median_prefill_tps": round(statistics.median(prefill_vals), 2),
            "median_decode_tps": round(statistics.median(decode_vals), 2),
            "median_ttft_ms": round(statistics.median(ttft_vals), 1),
            "median_total_ms": round(med_total, 1),
            "peak_rss_mb": rss,
        }
        print(
            f"  ANE_PREFILL_BATCH={batch:>2}: load={load_ms:.0f}ms | "
            f"prefill={sweep[f'batch_{batch}']['median_prefill_tps']} tok/s | "
            f"decode={sweep[f'batch_{batch}']['median_decode_tps']} tok/s | "
            f"ttft={sweep[f'batch_{batch}']['median_ttft_ms']} ms | "
            f"total={med_total:.0f} ms | RSS={rss} MB",
            flush=True,
        )
        if med_total < best_total_ms:
            best_total_ms = med_total
            best_batch = batch

    return sweep, best_batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=FUSED_BF16_DIR)
    parser.add_argument("--skip-maderix", action="store_true")
    parser.add_argument("--max-eval-minutes", type=float, default=11.0)
    args = parser.parse_args()

    if not ANE_CPP_BIN.exists():
        raise SystemExit(f"ane.cpp binary not found at {ANE_CPP_BIN}")

    speech_cases = load_jsonl(BENCHMARKS_DIR / "speech_refinement_eval.jsonl")
    control_cases = load_jsonl(BENCHMARKS_DIR / "control_decision_eval.jsonl")

    if RESULTS_PATH.exists():
        results_doc = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    else:
        results_doc = {"models": {}, "training": {}, "ane": {}}

    ane_section = results_doc.setdefault("ane", {})

    # 1. maderix/ANE silicon microbenchmarks
    if not args.skip_maderix:
        ane_section["maderix_microbenchmarks"] = run_maderix_microbenchmarks()
        save_results(results_doc)

    # 2. Pre-convert BF16 safetensors -> ANE FP16 blobs
    ane_section["weight_conversion"] = run_weight_conversion(args.model_dir)
    save_results(results_doc)

    # 3. Sweep ANE_PREFILL_BATCH (also builds persistent ANE compile cache on first run!)
    sweep, best_batch = run_prefill_batch_sweep(args.model_dir, speech_cases, control_cases)
    ane_section["prefill_batch_sweep"] = sweep
    ane_section["selected_prefill_batch"] = best_batch
    save_results(results_doc)

    # Decide full 120 vs stratified 60 based on measured per-case time so run stays fast & crisp
    est_ms_per_case = sweep[f"batch_{best_batch}"]["median_total_ms"]
    est_120_min = (est_ms_per_case * 120.0) / 60_000.0
    if est_120_min <= args.max_eval_minutes:
        eval_speech = speech_cases
        eval_control = control_cases
        eval_scope = "full_120"
    else:
        eval_speech = stratified_subset(speech_cases, 30)
        eval_control = stratified_subset(control_cases, 30)
        eval_scope = "stratified_60"

    print(
        f"\n=== Running ANE Port Held-Out Eval ({eval_scope}: {len(eval_speech)} speech + {len(eval_control)} control, "
        f"ANE_PREFILL_BATCH={best_batch}, est {est_120_min:.1f} min for 120) ===",
        flush=True,
    )

    runner = ANEStdioRunner(args.model_dir, prefill_batch=best_batch, direct_eval=True, use_ane_cache=True)
    warm_load_ms = round(runner.load_ms, 1)
    ane_report = evaluate_model(
        f"ANE Port (ane.cpp) Qwen3-1.7B-Skydive-Fused (FP16 ANE, batch={best_batch})",
        runner,
        eval_speech,
        eval_control,
        meta={
            "runtime": "Apple Neural Engine (skyfallsin/ane.cpp, _ANEInMemoryModel)",
            "params": "1.7B",
            "quant": "FP16 ANE (0 MB Metal GPU VRAM)",
            "prefill_batch": best_batch,
            "warm_load_ms": warm_load_ms,
            "cold_first_load_ms": sweep["batch_4"]["load_ms"],
            "gpu_vram_mb": 0.0,
            "eval_scope": eval_scope,
        },
    )
    runner.close()

    results_doc["models"]["ane_qwen3_1_7b_skydive_fused_fp16"] = ane_report
    ane_section["ported_model_summary"] = {
        "model_dir": str(args.model_dir),
        "eval_scope": eval_scope,
        "cold_first_load_ms": sweep["batch_4"]["load_ms"],
        "warm_cached_load_ms": warm_load_ms,
        "gpu_vram_mb": 0.0,
        "peak_rss_mb": ane_report["performance"]["peak_memory_mb"],
        "combined_pass_rate": ane_report["combined_pass_rate"],
        "speech_pass_rate": ane_report["speech_refinement"]["overall_pass_rate"],
        "control_pass_rate": ane_report["control_decision"]["overall_pass_rate"],
        "median_prefill_tps": ane_report["performance"]["median_prefill_tps"],
        "median_decode_tps": ane_report["performance"]["median_decode_tps"],
        "median_ttft_ms": ane_report["performance"]["median_ttft_ms"],
    }
    save_results(results_doc)
    print(f"\nSaved complete ANE benchmark to {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
