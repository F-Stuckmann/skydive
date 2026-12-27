#!/usr/bin/env python3
"""Master-Weight-Free Direct Quantized Post-Training for Apple Silicon (MLX).

Implements two literature-backed methods for post-training an ALREADY-QUANTIZED
4-bit model directly on-device WITHOUT ever loading or materializing full-precision
(BF16/FP16) base weights — essential when the unquantized model (e.g., 14B/32B/70B)
exceeds shared device RAM:

  Method A — Pure `E2E-QP` (EfficientQAT ACL 2025 + MLX DWQ Scale/Bias SFT):
      Keeps packed 4-bit uint32 integer weights strictly frozen and unfreezes ONLY
      the affine quantization `scales` and `biases` of `nn.QuantizedLinear` (+ norms)
      across the top N layers. Trains end-to-end with masked SFT loss + cosine LR
      decay, updating the 4-bit model in-place (zero BF16 master weights, zero
      runtime adapter overhead).

  Method B — Streaming Per-Tensor 4-Bit Adapter Fold (QA-LoRA style) + `E2E-QP` Polish:
      Loads ONLY the 4-bit quantized model + LoRA adapter, folds each `LoRALinear`
      into a standalone 4-bit `nn.QuantizedLinear` ONE tensor at a time via
      `m.fuse(dequantize=False)` (<25 MB transient scratch, never materializing BF16
      weights), then runs a short `E2E-QP` scale/bias SFT polish pass directly on the
      folded 4-bit model to recover 4-bit re-quantization rounding error.

Evaluates both standalone native 4-bit outputs on Skydive's untouched 120 held-out cases
and saves metrics to `Benchmarks/results/model_and_ane_benchmark.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eval_and_finetune_mlx import (  # noqa: E402
    ADAPTER_DIR,
    BENCHMARKS_DIR,
    DATASETS_DIR,
    EXPERIMENTS_DIR,
    MLX_4BIT_DIR,
    RESULTS_PATH,
    MLXRunner,
    evaluate_model,
    load_jsonl,
    save_results,
)

E2EQP_OUT_DIR = EXPERIMENTS_DIR / "models" / "qwen3-1.7b-4bit-e2eqp"
FOLDED_E2EQP_OUT_DIR = EXPERIMENTS_DIR / "models" / "qwen3-1.7b-4bit-folded-e2eqp"


def unfreeze_quantization_params(model: nn.Module, num_layers: int = 20) -> int:
    """Freezes all packed 4-bit integer weights and unfreezes ONLY affine `scales`/`biases` + norms."""
    model.freeze()
    target_layers = model.layers[-max(num_layers, 0) :] if num_layers > 0 else model.layers

    def _unfreeze_module(_, m: nn.Module) -> None:
        if isinstance(m, nn.QuantizedLinear) and getattr(m, "mode", "affine") == "affine":
            m.unfreeze(keys=["scales", "biases"], recurse=False)
        elif isinstance(m, (nn.RMSNorm, nn.LayerNorm)):
            m.unfreeze(recurse=False)

    for layer in target_layers:
        layer.apply_to_modules(_unfreeze_module)

    if hasattr(model, "model") and hasattr(model.model, "norm"):
        model.model.norm.unfreeze(recurse=False)

    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    total = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(
        f"  [E2E-QP] Trainable quantization params (scales/biases/norms): "
        f"{trainable/1e6:.3f}M / {total/1e6:.3f}M ({100.0*trainable/max(1,total):.2f}%)",
        flush=True,
    )
    return trainable


def run_e2eqp_sft(
    model: nn.Module,
    tokenizer: Any,
    iters: int,
    lr_start: float,
    lr_end: float,
    num_layers: int,
    grad_accum: int = 4,
    max_seq_len: int = 1200,
    val_batches: int = 16,
    seed: int = 42,
    tag: str = "E2E-QP",
) -> dict[str, Any]:
    from mlx_lm.tuner.datasets import CacheDataset, load_dataset
    from mlx_lm.tuner.trainer import TrainingArgs, TrainingCallback, train

    trainable_count = unfreeze_quantization_params(model, num_layers=num_layers)
    np.random.seed(seed)
    mx.random.seed(seed)

    ds_args = types.SimpleNamespace(
        data=str(DATASETS_DIR),
        train=True,
        test=False,
        mask_prompt=True,
        hf_dataset=False,
    )
    train_set, valid_set, _ = load_dataset(ds_args, tokenizer)

    schedule = optim.cosine_decay(init=lr_start, decay_steps=max(1, iters // grad_accum), end=lr_end)
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.01)

    train_curve: list[dict[str, Any]] = []
    val_curve: list[dict[str, Any]] = []
    peak_gb = [0.0]

    class MetricsCB(TrainingCallback):
        def on_train_loss_report(self, info: dict[str, Any]) -> None:
            pm = float(info.get("peak_memory", 0.0))
            peak_gb[0] = max(peak_gb[0], pm)
            entry = {
                "iter": int(info["iteration"]),
                "loss": round(float(info["train_loss"]), 4),
                "tok_s": round(float(info.get("tokens_per_second", 0.0)), 1),
                "peak_gb": round(pm, 3),
            }
            train_curve.append(entry)
            print(
                f"  [{tag}] Iter {entry['iter']:>3}/{iters}: train_loss={entry['loss']:.4f}, "
                f"tok/s={entry['tok_s']:.1f}, peak={entry['peak_gb']:.2f} GB",
                flush=True,
            )

        def on_val_loss_report(self, info: dict[str, Any]) -> None:
            entry = {
                "iter": int(info["iteration"]),
                "val_loss": round(float(info["val_loss"]), 4),
                "val_time_s": round(float(info.get("val_time", 0.0)), 2),
            }
            val_curve.append(entry)
            print(
                f"  [{tag}] Iter {entry['iter']:>3}/{iters}: val_loss={entry['val_loss']:.4f} "
                f"({entry['val_time_s']:.1f}s)",
                flush=True,
            )

    tmp_adapter = EXPERIMENTS_DIR / f"_tmp_{tag.lower().replace('-', '_')}_weights.safetensors"
    training_args = TrainingArgs(
        batch_size=1,
        iters=iters,
        val_batches=val_batches,
        steps_per_report=25,
        steps_per_eval=max(50, iters // 3),
        steps_per_save=iters + 1,  # We save the full native 4-bit checkpoint at end via mlx_lm.utils.save
        adapter_file=str(tmp_adapter),
        max_seq_length=max_seq_len,
        grad_checkpoint=True,
        grad_accumulation_steps=grad_accum,
        clear_cache_threshold=536_870_912,
    )

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    train(
        model=model,
        args=training_args,
        optimizer=optimizer,
        train_dataset=CacheDataset(train_set),
        val_dataset=CacheDataset(valid_set),
        training_callback=MetricsCB(),
    )
    elapsed_s = round(time.perf_counter() - t0, 2)
    final_peak_gb = round(max(peak_gb[0], float(mx.get_peak_memory()) / 1e9), 3)
    if tmp_adapter.exists():
        tmp_adapter.unlink()

    return {
        "method": tag,
        "uses_bf16_master_weights": False,
        "trainable_params": trainable_count,
        "iters": iters,
        "optimizer_updates": iters // grad_accum,
        "lr_start": lr_start,
        "lr_end": lr_end,
        "num_layers": num_layers,
        "peak_memory_gb": final_peak_gb,
        "elapsed_seconds": elapsed_s,
        "train_curve": train_curve,
        "val_curve": val_curve,
    }


def run_method_a_pure_e2eqp(
    quantized_model_dir: Path,
    speech_cases: list[dict[str, Any]],
    control_cases: list[dict[str, Any]],
    iters: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from mlx_lm.utils import load, save

    print(f"\n=== Method A: Pure E2E-QP Direct 4-Bit Scale/Bias Post-Training (NO BF16 Master Weights) ===", flush=True)
    model, tokenizer, config = load(str(quantized_model_dir), return_config=True)
    assert "quantization" in config, "Expected a pre-quantized 4-bit model directory!"

    train_stats = run_e2eqp_sft(
        model=model,
        tokenizer=tokenizer,
        iters=iters,
        lr_start=1.5e-4,
        lr_end=1e-5,
        num_layers=20,
        tag="E2E-QP-Direct-4bit",
    )

    if E2EQP_OUT_DIR.exists():
        import shutil
        shutil.rmtree(E2EQP_OUT_DIR)
    save(E2EQP_OUT_DIR, str(quantized_model_dir), model, tokenizer, config, donate_model=False)
    print(f"Saved standalone native 4-bit E2E-QP checkpoint to {E2EQP_OUT_DIR}", flush=True)

    del model, tokenizer
    gc.collect()
    mx.clear_cache()

    runner = MLXRunner(E2EQP_OUT_DIR)
    eval_report = evaluate_model(
        "MLX Qwen3-1.7B-4bit Direct E2E-QP (Scales/Biases SFT, No BF16 Master Weights)",
        runner,
        speech_cases,
        control_cases,
        meta={
            "runtime": "MLX Metal (Standalone 4-bit, 0 Adapters)",
            "params": "1.7B",
            "quant": "4-bit E2E-QP (scales/biases trained directly)",
            "uses_bf16_master_weights": False,
            "load_ms": round(runner.load_ms, 1),
        },
    )
    runner.close()
    return train_stats, eval_report


def pick_best_adapter_dir(adapter_dir: Path, results_doc: dict[str, Any]) -> Path:
    """Selects lowest val-loss saved adapter checkpoint if an intermediate checkpoint clearly beat final."""
    val_curve = results_doc.get("training", {}).get("qwen3_1_7b_4bit_lora", {}).get("val_curve", [])
    if not val_curve:
        return adapter_dir
    best_pt = min(val_curve, key=lambda x: x.get("val_loss", 999.0))
    best_iter = int(best_pt.get("iter", 0))
    # save_every=200 saves 0000200_adapters.safetensors, 0000400_adapters.safetensors, etc.
    # val_curve logs iteration = it - 1 (e.g., 199 for iter 200).
    rounded = ((best_iter + 1 + 50) // 200) * 200
    candidate = adapter_dir / f"{rounded:07d}_adapters.safetensors"
    final_val = val_curve[-1].get("val_loss", 999.0)
    if candidate.exists() and best_pt["val_loss"] + 0.02 < final_val:
        import shutil
        best_dir = EXPERIMENTS_DIR / "adapters" / f"qwen3-1.7b-4bit-skydive-lora-best-iter{rounded}"
        best_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(adapter_dir / "adapter_config.json", best_dir / "adapter_config.json")
        shutil.copy2(candidate, best_dir / "adapters.safetensors")
        print(
            f"Selected lowest-val-loss LoRA checkpoint iter {rounded} "
            f"(val_loss={best_pt['val_loss']:.4f} vs final {final_val:.4f})",
            flush=True,
        )
        return best_dir
    return adapter_dir


def run_method_b_streaming_fold_and_e2eqp_polish(
    quantized_model_dir: Path,
    adapter_dir: Path,
    speech_cases: list[dict[str, Any]],
    control_cases: list[dict[str, Any]],
    polish_iters: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from mlx_lm.utils import load, save

    print(
        f"\n=== Method B: Streaming Per-Tensor 4-Bit Fold + E2E-QP Scale/Bias Polish (NO BF16 Master Weights) ===",
        flush=True,
    )
    model, tokenizer, config = load(str(quantized_model_dir), adapter_path=str(adapter_dir), return_config=True)
    assert "quantization" in config, "Expected a pre-quantized 4-bit model directory!"

    # Streaming layer-by-layer fold directly back to 4-bit QuantizedLinear (dequantize=False -> <25 MB scratch per matrix!)
    t_fold = time.perf_counter()
    folded_count = 0
    for name, module in list(model.named_modules()):
        if hasattr(module, "fuse"):
            fused_q = module.fuse(dequantize=False)
            model.update_modules(tree_unflatten([(name, fused_q)]))
            mx.eval(fused_q.parameters())
            folded_count += 1
    fold_ms = round((time.perf_counter() - t_fold) * 1000.0, 1)
    mx.clear_cache()
    print(
        f"  [Streaming Fold] Folded {folded_count} LoRA matrices in-place into 4-bit QuantizedLinear "
        f"in {fold_ms:.1f} ms (0 BF16 base model loaded).",
        flush=True,
    )

    polish_stats = run_e2eqp_sft(
        model=model,
        tokenizer=tokenizer,
        iters=polish_iters,
        lr_start=5e-5,
        lr_end=5e-6,
        num_layers=20,
        tag="Folded-4bit-E2E-QP-Polish",
    )
    polish_stats["folded_matrices"] = folded_count
    polish_stats["streaming_fold_ms"] = fold_ms
    polish_stats["source_adapter_dir"] = str(adapter_dir)

    if FOLDED_E2EQP_OUT_DIR.exists():
        import shutil
        shutil.rmtree(FOLDED_E2EQP_OUT_DIR)
    save(FOLDED_E2EQP_OUT_DIR, str(quantized_model_dir), model, tokenizer, config, donate_model=False)
    print(f"Saved standalone native 4-bit Folded+E2E-QP checkpoint to {FOLDED_E2EQP_OUT_DIR}", flush=True)

    del model, tokenizer
    gc.collect()
    mx.clear_cache()

    runner = MLXRunner(FOLDED_E2EQP_OUT_DIR)
    eval_report = evaluate_model(
        "MLX Qwen3-1.7B-4bit Streaming-Folded + E2E-QP Polish (Standalone 4-bit, No BF16 Master Weights)",
        runner,
        speech_cases,
        control_cases,
        meta={
            "runtime": "MLX Metal (Standalone 4-bit, 0 Adapters)",
            "params": "1.7B",
            "quant": "4-bit Folded + E2E-QP Polish",
            "uses_bf16_master_weights": False,
            "load_ms": round(runner.load_ms, 1),
        },
    )
    runner.close()
    return polish_stats, eval_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quantized-model", type=Path, default=MLX_4BIT_DIR)
    parser.add_argument("--adapter-dir", type=Path, default=ADAPTER_DIR)
    parser.add_argument("--e2eqp-iters", type=int, default=400)
    parser.add_argument("--polish-iters", type=int, default=150)
    parser.add_argument("--skip-method-a", action="store_true")
    parser.add_argument("--skip-method-b", action="store_true")
    args = parser.parse_args()

    speech_cases = load_jsonl(BENCHMARKS_DIR / "speech_refinement_eval.jsonl")
    control_cases = load_jsonl(BENCHMARKS_DIR / "control_decision_eval.jsonl")

    if RESULTS_PATH.exists():
        results_doc = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    else:
        results_doc = {"models": {}, "training": {}, "ane": {}}

    if not args.skip_method_a:
        stats_a, report_a = run_method_a_pure_e2eqp(
            args.quantized_model, speech_cases, control_cases, iters=args.e2eqp_iters
        )
        results_doc["training"]["qwen3_1_7b_4bit_direct_e2eqp"] = stats_a
        results_doc["models"]["mlx_qwen3_1_7b_4bit_direct_e2eqp"] = report_a
        save_results(results_doc)

    if not args.skip_method_b:
        best_adapter = pick_best_adapter_dir(args.adapter_dir, results_doc)
        stats_b, report_b = run_method_b_streaming_fold_and_e2eqp_polish(
            args.quantized_model, best_adapter, speech_cases, control_cases, polish_iters=args.polish_iters
        )
        results_doc["training"]["qwen3_1_7b_4bit_folded_e2eqp"] = stats_b
        results_doc["models"]["mlx_qwen3_1_7b_4bit_folded_e2eqp"] = report_b
        save_results(results_doc)

    print(f"\nSaved direct quantized post-training results to {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
