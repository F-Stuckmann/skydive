# Skydive for macOS

A local-model, voice-first macOS desktop agent inspired by OpenAI Skydive — built natively in Swift 6 for Apple Silicon (macOS 26/27+) with a **stochastic-first** architecture, **Cohere Transcribe 2 Nano Pure-ANE (`0% GPU`) + Aho-Corasick Context Biasing (`B=4`) + Silero Neural VAD** dictation, a pure deterministic Control FSM, and a separated Neural Network Eval & MLX LoRA fine-tuning harness.

## Highlights

- **Default Dictation Stack (`Cohere2NanoANEBackend` + Dual-Path Layer 2 AEC3 + Silero Neural VAD v6.2)**:
  - Runs 100% locally and zero-Python on Apple Neural Engine (`CPU_AND_NE`, **0% GPU**) with batched **`B=4` Aho-Corasick shallow-fusion context biasing** fed directly from focused window context & custom vocabulary (with exact partial-match & EOS refund for zero phantom leaks).
  - Supports **14 languages including English & German with automatic language ID** (`auto` + `clean` mode), lazy-loaded static encoder buckets (`encode_10s`, `encode_20s`, `encode_35s`), speculative VAD-hangover pre-encode, Dual-Path Layer 2 **Music Echo Cancellation (AEC3)** combining linear STT subtraction with utterance-level Silero VAD gating, and hardware macOS Acoustic Echo Cancellation (`AVAudioInputNode.setVoiceProcessingEnabled(true)`).
  - Measured on Skydive's verified 20-clip flagged benchmark (Release, solo ANE): **`1.72%` corpus WER (`4/233`)**, **`0/6` silence hallucinations**, **`0` context leaks**, **`9.5 ms` encoder / `3.4 ms` prefill / `113.3 ms` full p50**, **`495.7 MB` physical footprint / `797.4 MB` peak RSS**, and **`~528–530 MB` disk bundle** — converted directly from Hugging Face `CohereLabs/cohere-transcribe-2.0-nano` in pure Swift (`Cohere2NanoSafetensorsToCoreMLV2Converter`).
  - Legacy `WhisperCoreMLANEBackend` (`SKYDIVE_STT_ENGINE=whisper_ane`), `Qwen3ASRHybridBackend` (`SKYDIVE_STT_ENGINE=qwen3_ane`), and native macOS Apple `SpeechAnalyzer` (`SKYDIVE_STT_ENGINE=apple`) remain available as overrides/fallbacks.
- **Supertonic 3 Pure-ANE TTS, Read Selected Text & Press-to-Bind Hotkeys**:
  - Native on-device **Supertonic 3 TTS** converted from ONNX to CoreML V2 (`CPU_AND_NE`) with fast-first-chunk splitting, parallel ANE loading, natural structure-aware pauses between headings/paragraphs/lists, live Reading Mode volume control (`0%–100%`), menu bar voice selector & speed controls with live persistence, and Apple-native **Read Selected Text** reader mode (`Option+Shift+R`) with playback generation isolation.
  - **Universal Selective Background Audio Ducking** via Core Audio Process Tap (`CATapDescription` + `.mutedWhenTapped`) smoothly lowers other apps' audio during dictation and reading across MacBook speakers, Bluetooth A2DP (preserving stereo quality without dropping to HFP/SCO), USB DACs, and HDMI while keeping Skydive's own reading voice at full Reading Volume.
  - Interactive press-to-bind hotkey configuration for every action in the Menu Bar popover, plus single canonical app installation with local dev auto-downgrade protection.
- **100% Local Stochastic LLM Stack (Unified Abstraction)** — with **Automatic Pressure-Aware Memory Management**:
  - Automatically probes and fails over across **Metal+ANE Single-Encoder (`Qwen3-1.7B-4bit`)**, **Apple `FoundationModels`** (`DynamicGenerationSchema`), **LM Studio** (`127.0.0.1:1234`), and **MLX / `fm serve`** (`127.0.0.1:8080`).
  - No manual Low Memory Mode toggle needed: Skydive runs **Cohere 2 Nano Pure-ANE + Silero VAD** (~0.85 GB idle) alongside a single **shared zero-copy `--low-memory` mmap Q4 Qwen3-1.7B LLM** (~2.3–2.5 GB peak), lazy-loads **Supertonic 3 TTS** on first speak, auto-unloads idle LLM (90 s) & TTS (120 s), defers Context LLM during dictation, and automatically evicts idle weights under macOS memory pressure (`.warning`: LLM/TTS; `.critical`: STT).
- **Two Switchable Modes Driven by Pure `SkydiveControlFSM`**:
  - **Mode 1 — Guided · Hotkey (`Option+Space`)**: Toggle listening, stochastically route commands vs cleaned dictation, and stage text at the active cursor without pressing Enter until you say *"send it"* / *"run it"*.
  - **Mode 2 — Live · Hands-Free**: Continuous listening with VAD **barge-in** (speaking immediately halts TTS reading) and auto-submit for terminal/agent prompts (protected by deterministic destructive-command gating into `.awaitingDestructiveConfirmation`).
  - Switch modes anytime via `Option+Shift+Space`, the non-activating floating HUD, Menu Bar, or voice.
- **Universal Cursor Dictation + Stochastic Speech Cleanup**:
  - Works **wherever there is a cursor** across macOS (`Terminal.app`, Cursor, VS Code, Safari, Chrome, Notes, Slack, etc.) with filler removal, self-correction resolution, and non-chatbot fidelity.
- **Separated NN Eval, Fine-Tuning & FSM/Use-Case Testing**:
  - `swift test` verifies pure FSM state transitions, Cohere mel/tokenizer/Aho-Corasick/pure-Swift CoreML converter, Silero VAD DSP, NN metrics scorers, MLX LoRA export, and multi-turn use-case scenarios independently.
  - `skydive eval` benchmarks real local LLMs on `Benchmarks/speech_refinement_eval.jsonl` and `Benchmarks/control_decision_eval.jsonl`; `skydive eval-cohere` benchmarks Cohere 2 Nano Pure-ANE on flagged clips or custom WAVs.
  - `Benchmarks/` is local-only and git-ignored, because flagged voice recordings and transcripts are saved there. Tests that need it are skipped when it is absent.
  - `skydive export-finetune` writes MLX-LM LoRA `train.jsonl` & `valid.jsonl` to fine-tune fast local models (`mlx-community/Qwen3-1.7B-4bit`, `Qwen3-4B-Instruct-2507-4bit`).

## Download & Install (`v0.8.0`)

Install Skydive `v0.8.0` (`.app`, `skydive` CLI, `qwen3_metal_single_encoder` & `libskydive_aec3` helpers, and default local models **Cohere Transcribe 2 Nano Pure-ANE** + **Qwen3-1.7B-4bit Metal+ANE** + **Supertonic 3 TTS Pure-ANE** + **Silero VAD v6.2**):

```bash
# One-line standalone install — Releases (default; verifies SHA-256 and downloads default local models)
curl -fsSL https://github.com/F-Stuckmann/skydive/releases/latest/download/install.sh | bash

# Or install Head (Nightly), which always tracks master HEAD
curl -fsSL https://github.com/F-Stuckmann/skydive/releases/download/nightly/install.sh | bash -s -- --channel head

# Or build a local release bundle (.zip, .dmg, install.sh, SHA256SUMS.txt)
./scripts/build_release_bundle.sh
```

### Direct Downloads (`v0.8.0`)

- **Release Notes**: [Skydive v0.8.0](https://github.com/F-Stuckmann/skydive/releases/tag/v0.8.0) · [Latest Release](https://github.com/F-Stuckmann/skydive/releases/latest)
- **macOS Disk Image (`.dmg`)**: [Skydive-v0.8.0-macos-arm64.dmg](https://github.com/F-Stuckmann/skydive/releases/download/v0.8.0/Skydive-v0.8.0-macos-arm64.dmg)
- **macOS App Archive (`.zip`)**: [Skydive-v0.8.0-macos-arm64.zip](https://github.com/F-Stuckmann/skydive/releases/download/v0.8.0/Skydive-v0.8.0-macos-arm64.zip)
- **Standalone Installer Script**: [install.sh](https://github.com/F-Stuckmann/skydive/releases/download/v0.8.0/install.sh)
- **SHA-256 Checksums**: [SHA256SUMS.txt](https://github.com/F-Stuckmann/skydive/releases/download/v0.8.0/SHA256SUMS.txt)

Pick between two mutually exclusive channels under **Updates & Default Models** in the Menu Bar popover — **Releases** (tracks major and minor `vX.Y.0` GitHub releases only) or **Head (Nightly)** (always tracks `master` `HEAD`, auto-rebuilt on every push to `master` with automatic source-build fallback when Xcode Command Line Tools are installed) — updates install automatically over public HTTPS with no GitHub login or `git` required. You can also switch or check via CLI:

```bash
skydive version
skydive update --check
skydive update
skydive update --channel head     # or: --channel releases
skydive memory status
skydive memory context off   # optional: zero-RAM vocabulary priming (~1.0 GB peak)
skydive memory verify
skydive models status
skydive models download --default      # downloads Cohere 2 Nano Pure-ANE + Qwen3-1.7B-4bit + Silero VAD
skydive models download --model cohere # download/convert only Cohere 2 Nano Pure-ANE (~530 MB on disk)
```

## Quick Start

```bash
# Build and run all unit/FSM/Cohere/Whisper/Eval/Use-Case test suites
swift build
swift test

# Launch the non-activating floating HUD + menu bar app
swift run skydive-app

# Inspect local LLM & Cohere 2 Nano Pure-ANE + Silero VAD stack health
swift run skydive status

# Evaluate Cohere 2 Nano Pure-ANE + Aho-Corasick Ctx (B=4) + Silero VAD on flagged clips or a custom WAV
swift run skydive eval-cohere
swift run skydive eval-cohere --wav /path/to/audio.wav

# Generate the synthetic held-out eval suites into Benchmarks/ (git-ignored).
# Warning: this overwrites Benchmarks/*_eval.jsonl, including any cases you flagged yourself.
python3 scripts/build_robust_datasets.py

# Benchmark your local LLM on Speech Cleanup, Control Routing & Multi-Turn Use Cases
swift run skydive eval --suite all --benchmarks-dir Benchmarks

# Export compact 5-modality fine-tuning datasets (`vision`, `voice`, `speech`, `transcription`, `llm_control`)
swift run skydive export-finetune --modality all --output-dir ./finetune-data

# Flag a bug anytime (HUD 🚩 button, ⌥⇧F shortcut, voice "flag that", or CLI) and inspect with an agent
swift run skydive logs flag --note "wrong terminal tab selected"
swift run skydive logs show latest
python3 scripts/triage_flagged_logs.py analyze
swift run skydive logs promote latest --modality llm_control --expected-action navigate_terminal --benchmarks-dir Benchmarks
```

## Key Environment Variables
- `SKYDIVE_STT_ENGINE`: Default is Cohere 2 Nano Pure-ANE (`cohere`); override with `whisper_ane`, `qwen3_ane`, or `apple`.
- `SKYDIVE_COHERE_ANE_DIR`: Custom path to a compiled `cohere-transcribe-2.0-nano-ane` CoreML V2 bundle.
- `SKYDIVE_COHERE_BEAM_SIZE` / `SKYDIVE_COHERE_CTX_SCORE`: Beam width (default `4`) and Aho-Corasick bias score (default `1.3`).
- `SKYDIVE_COHERE_VAD_THRESHOLD` / `SKYDIVE_COHERE_VAD_MIN_FRAMES`: Silero VAD offline gate (defaults `0.50` / `3`).
- `SKYDIVE_LLM_IDLE_UNLOAD_SECONDS`: Idle unload timeout in seconds for the shared Qwen3 Metal LLM (default `90`; `0` disables).
- `SKYDIVE_TTS_IDLE_UNLOAD_SECONDS`: Idle unload timeout in seconds for lazy-loaded Supertonic 3 Pure-ANE TTS (default `120`; `0` disables).
- `SKYDIVE_WINDOW_CONTEXT_LLM`: Set `0` to disable `WindowContextSummarizer` LLM calls and feed focused window text + custom vocabulary directly into Aho-Corasick context biasing at 0 MB LLM RAM.
- `SKYDIVE_MEMORY_PROFILE`: `compact` (default, ~2.0 GB combined across all 5 modalities; prioritizes <=4B 4-bit models) or `standard`.
- `SKYDIVE_LOG_DIR`: Flight-recorder log & flagged bundle directory (default `~/.skydive/logs`).
- `SKYDIVE_LLM_BASE_URL` / `SKYDIVE_MODEL`: Local OpenAI-compatible LLM server (e.g. `http://127.0.0.1:1234/v1` or `http://127.0.0.1:8080/v1`).
- `SKYDIVE_TTS_URL`: Optional local neural TTS endpoint (`/v1/audio/speech`, e.g., Kokoro-MLX).
- `ANTIGRAVITY_LS_ADDRESS` & `ANTIGRAVITY_CSRF_TOKEN`: Automatically inherited inside Antigravity sessions.

See [docs/MACOS_STOCHASTIC_ARCHITECTURE.md](docs/MACOS_STOCHASTIC_ARCHITECTURE.md) for the full audit, FSM diagram, and evaluation/fine-tuning architecture.

## License

MIT. See [LICENSE](LICENSE).
