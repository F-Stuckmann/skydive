#!/usr/bin/env python3
"""Evaluates the clean Master-Weight-Free Streaming 4-Bit Folded model (no over-scaled E2E-QP)
with shared-machine-safe `completion_batch_size=8` (~2.2 GB RAM, zero swap) and measures:
  1) Exact 120-case untouched held-out accuracy (comparing vs BF16 Fused 74.2% / 95.0% Action)
  2) Clean single-turn interactive voice latency (Cold Fused vs System KV vs Workspace KV)
  3) Calibrated low-LR (`1e-6`) E2E-QP scale/bias stability check (matching Apple mlx-lm DWQ LR).
"""

from __future__ import annotations

import gc
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_unflatten

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eval_and_finetune_mlx import (  # noqa: E402
    BENCHMARKS_DIR,
    DATASETS_DIR,
    EXPERIMENTS_DIR,
    MLX_4BIT_DIR,
    RESULTS_PATH,
    load_jsonl,
    save_results,
)
from turbo_mlx_posttrain_and_infer import (  # noqa: E402
    CONTROL_SYSTEM_PROMPT,
    SPEECH_SYSTEM_PROMPT,
    TURBO_LORA_ADAPTER_DIR,
    benchmark_single_turn_interactive_modes,
    build_nothink_tokenized_dataset,
    build_prompt_tokens,
    build_shared_prefix_cache,
    build_speech_user_prompt,
    build_control_user_prompt,
    run_turbo_training_loop,
    score_predictions,
    unfreeze_e2eqp_params,
)

CLEAN_FOLDED_4BIT_DIR = EXPERIMENTS_DIR / "models" / "qwen3-1.7b-4bit-turbo-folded-clean"


def main() -> None:
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.utils import save

    speech_cases = load_jsonl(BENCHMARKS_DIR / "speech_refinement_eval.jsonl")
    control_cases = load_jsonl(BENCHMARKS_DIR / "control_decision_eval.jsonl")
    results_doc = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    # 1. Master-Weight-Free Streaming 4-bit Fold (0 BF16 weights!)
    print("=== Streaming Per-Tensor 4-Bit Fold (0 BF16 Master Weights) ===", flush=True)
    model, tokenizer, config = load(
        str(MLX_4BIT_DIR), adapter_path=str(TURBO_LORA_ADAPTER_DIR), return_config=True
    )
    t_fold = time.perf_counter()
    folded = 0
    for name, mod in list(model.named_modules()):
        if hasattr(mod, "fuse"):
            fq = mod.fuse(dequantize=False)
            model.update_modules(tree_unflatten([(name, fq)]))
            mx.eval(fq.parameters())
            folded += 1
    fold_ms = round((time.perf_counter() - t_fold) * 1000.0, 1)

    if CLEAN_FOLDED_4BIT_DIR.exists():
        shutil.rmtree(CLEAN_FOLDED_4BIT_DIR)
    save(CLEAN_FOLDED_4BIT_DIR, str(MLX_4BIT_DIR), model, tokenizer, config, donate_model=False)
    print(f"Folded {folded} matrices in {fold_ms} ms -> {CLEAN_FOLDED_4BIT_DIR}", flush=True)

    # 2. Verify E2E-QP stability at Apple DWQ-calibrated LR = 1e-6 (15 quick steps)
    train_items = build_nothink_tokenized_dataset(DATASETS_DIR / "train.jsonl", tokenizer)
    valid_items = build_nothink_tokenized_dataset(DATASETS_DIR / "valid.jsonl", tokenizer)
    unfreeze_e2eqp_params(model, num_layers=16)
    e2e_calib = run_turbo_training_loop(
        model=model,
        train_items=train_items,
        valid_items=valid_items,
        steps=16,
        batch_size=2,
        lr_max=1e-6,
        lr_min=2e-7,
        warmup_steps=4,
        grad_checkpoint_enabled=True,
        tag="E2E-QP-Calibrated-1e-6",
    )
    results_doc["training"]["qwen3_1_7b_4bit_e2eqp_calibrated_1e6"] = e2e_calib
    del model, tokenizer
    gc.collect()
    mx.clear_cache()

    # 3. Evaluate Clean Standalone 4-bit Folded Model with swap-free batch_size=8
    print("\n=== Swap-Free Turbo Batched Eval (completion_batch_size=8): Clean 4-bit Folded ===", flush=True)
    mx.reset_peak_memory()
    t_load = time.perf_counter()
    model, tokenizer = load(str(CLEAN_FOLDED_4BIT_DIR))
    load_ms = round((time.perf_counter() - t_load) * 1000.0, 1)
    sampler = make_sampler(temp=0.0)

    sr_tokens = [build_prompt_tokens(tokenizer, SPEECH_SYSTEM_PROMPT, build_speech_user_prompt(c)) for c in speech_cases]
    cd_tokens = [build_prompt_tokens(tokenizer, CONTROL_SYSTEM_PROMPT, build_control_user_prompt(c)) for c in control_cases]

    sr_plen = min(len(t) for t in sr_tokens)
    while sr_plen > 0 and len({tuple(t[:sr_plen]) for t in sr_tokens}) > 1:
        sr_plen -= 1
    cd_plen = min(len(t) for t in cd_tokens)
    while cd_plen > 0 and len({tuple(t[:cd_plen]) for t in cd_tokens}) > 1:
        cd_plen -= 1

    _ = batch_generate(model, tokenizer, prompts=[sr_tokens[0]], max_tokens=16, sampler=sampler)
    mx.reset_peak_memory()

    t0 = time.perf_counter()
    sr_pc = build_shared_prefix_cache(model, sr_tokens[0][:sr_plen])
    sr_resp = batch_generate(
        model, tokenizer,
        prompts=[t[sr_plen:] for t in sr_tokens],
        prompt_caches=[sr_pc] * len(sr_tokens),
        max_tokens=160, sampler=sampler,
        completion_batch_size=8, prefill_batch_size=4,
    )
    cd_pc = build_shared_prefix_cache(model, cd_tokens[0][:cd_plen])
    cd_resp = batch_generate(
        model, tokenizer,
        prompts=[t[cd_plen:] for t in cd_tokens],
        prompt_caches=[cd_pc] * len(cd_tokens),
        max_tokens=180, sampler=sampler,
        completion_batch_size=8, prefill_batch_size=4,
    )
    wall_s = time.perf_counter() - t0
    gen_toks = sr_resp.stats.generation_tokens + cd_resp.stats.generation_tokens
    gen_time = sr_resp.stats.generation_time + cd_resp.stats.generation_time
    prompt_toks = sr_resp.stats.prompt_tokens + cd_resp.stats.prompt_tokens
    prompt_time = sr_resp.stats.prompt_time + cd_resp.stats.prompt_time
    agg_decode = gen_toks / max(1e-6, gen_time)
    agg_prefill = prompt_toks / max(1e-6, prompt_time)
    peak_mb = round(float(mx.get_peak_memory()) / (1024 * 1024), 1)

    perf = {
        "mode": "swap_free_turbo_batch8_plus_prefix_kv",
        "total_120_cases_wall_s": round(wall_s, 2),
        "avg_latency_per_case_ms": round((wall_s / 120.0) * 1000.0, 1),
        "aggregate_decode_tps": round(agg_decode, 2),
        "aggregate_prefill_tps": round(agg_prefill, 2),
        "peak_memory_mb": peak_mb,
        "load_ms": load_ms,
        "streaming_fold_ms": fold_ms,
    }
    print(
        f"  [Clean 4-bit Folded Batch=8] 120 cases in {wall_s:.2f}s ({perf['avg_latency_per_case_ms']} ms/case) | "
        f"Agg Decode: {agg_decode:.1f} tok/s | Prefill: {agg_prefill:.1f} tok/s | Peak Mem: {peak_mb} MB",
        flush=True,
    )
    report = score_predictions(
        "MLX Qwen3-1.7B-4bit Streaming-Folded Clean (Standalone 4-bit, No BF16 Master Weights)",
        speech_cases, sr_resp.texts, control_cases, cd_resp.texts, perf,
        meta={
            "runtime": "MLX Metal Turbo (Standalone 4-bit + Prefix KV + Batch=8)",
            "params": "1.7B",
            "quant": "4-bit Standalone Folded (0 Adapters)",
            "uses_bf16_master_weights": False,
        },
    )
    results_doc["models"]["mlx_qwen3_1_7b_4bit_turbo_folded_clean"] = report

    del model, tokenizer, sr_pc, cd_pc
    gc.collect()
    mx.clear_cache()

    # 4. Clean Single-Turn Interactive Voice Latency (Cold vs System KV vs Workspace KV)
    interactive = benchmark_single_turn_interactive_modes(CLEAN_FOLDED_4BIT_DIR, speech_cases, control_cases)
    base_lora_perf = results_doc["models"]["mlx_qwen3_1_7b_4bit_skydive_lora"]["performance"]
    base_decode = base_lora_perf["median_decode_tps"]
    base_ttft = base_lora_perf["median_ttft_ms"]
    base_p50 = base_lora_perf["p50_latency_ms"]

    results_doc["turbo_speedup_benchmark_clean"] = {
        "interactive_single_turn": interactive,
        "speedup_ratios_vs_baseline_unfused_lora": {
            "single_stream_decode_tps_speedup": round(
                interactive["standalone_4bit_fused_cold_prefill"]["median_decode_tps"] / base_decode, 2
            ),
            "interactive_ttft_speedup_workspace_kv": round(
                base_ttft / max(1e-6, interactive["full_workspace_prefix_kv_cached"]["median_ttft_ms"]), 2
            ),
            "interactive_p50_turn_latency_speedup_workspace_kv": round(
                base_p50 / max(1e-6, interactive["full_workspace_prefix_kv_cached"]["p50_turn_latency_ms"]), 2
            ),
            "batched_aggregate_decode_tps_speedup": round(agg_decode / base_decode, 2),
            "eval_120_cases_wall_clock_speedup": round((base_p50 * 120.0 / 1000.0) / max(1e-6, wall_s), 2),
        },
    }
    save_results(results_doc)
    print("\n=== CLEAN SPEEDUP SUMMARY VS BASELINE UNFUSED LORA ===", flush=True)
    for k, v in results_doc["turbo_speedup_benchmark_clean"]["speedup_ratios_vs_baseline_unfused_lora"].items():
        print(f"  {k}: {v}x", flush=True)


if __name__ == "__main__":
    main()
