#!/usr/bin/env python3
"""Stages pre-compiled Apple Neural Engine (CoreML, 0% GPU) Whisper Large v3 & Large v3 Turbo
bundles from `argmaxinc/whisperkit-coreml` + Whisper v3 multilingual `tokenizer.json` into
`experiments/models/whisper-large-v3-turbo-ane/` and `experiments/models/whisper-large-v3-ane/`.
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
from huggingface_hub import hf_hub_download, snapshot_download

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

VARIANTS = {
    "turbo": ("openai_whisper-large-v3-v20240930_turbo_632MB", "whisper-large-v3-turbo-ane"),
    "large-v3": ("openai_whisper-large-v3_947MB", "whisper-large-v3-ane"),
}


def stage_variant(key: str, force: bool = False) -> pathlib.Path:
    sub, target_name = VARIANTS[key]
    dst = REPO_ROOT / "experiments" / "models" / target_name
    if force and dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    snap = pathlib.Path(snapshot_download("argmaxinc/whisperkit-coreml", allow_patterns=[f"{sub}/**"]))
    src = snap / sub
    for item in src.iterdir():
        out = dst / item.name
        if out.exists():
            continue
        if item.is_dir():
            shutil.copytree(item, out)
        else:
            shutil.copy2(item, out)
    tok_dst = dst / "tokenizer.json"
    if not tok_dst.exists():
        tok = hf_hub_download("openai/whisper-large-v3-turbo", "tokenizer.json")
        shutil.copy2(tok, tok_dst)
    print(f"Staged {key} CoreML ANE bundle -> {dst}")
    return dst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["turbo", "large-v3", "all"], default="turbo")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    keys = ["turbo", "large-v3"] if args.variant == "all" else [args.variant]
    for k in keys:
        stage_variant(k, force=args.force)


if __name__ == "__main__":
    main()
