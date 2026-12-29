# Skydive for macOS

A local-model, voice-first macOS desktop agent inspired by OpenAI Skydive — built natively in Swift 6 for Apple Silicon (macOS 26/27+) with a **stochastic-first** architecture, Codex-grade Whisper + CoreAudio AEC dictation, a pure deterministic Control FSM, and a separated Neural Network Eval & MLX LoRA fine-tuning harness.

## Highlights

- **Codex-Grade Dictation Stack (`WhisperSpeechInputBackend` + CoreAudio AEC)**:
  - Hardware macOS Acoustic Echo Cancellation (`AVAudioInputNode.setVoiceProcessingEnabled(true)`), `HysteresisVAD` (click-resistant onset + `0.75s` mid-thought pause hangover), pure-Swift 16 kHz WAV encoding, and dynamic technical vocabulary `initial_prompt`.
  - Runs 100% locally via `/v1/audio/transcriptions` (`mlx-community/whisper-large-v3-turbo` / `whisper.cpp` server) or direct local CLI (`mlx_whisper`, `whisper-cli`, `/opt/homebrew/bin/whisper`), with optional opt-in OpenAI `gpt-4o-transcribe` Codex parity (`SKYDIVE_STT_PROVIDER=openai`) and Apple `SpeechAnalyzer` fallback.
- **100% Local Stochastic LLM Stack (Unified Abstraction)** — with optional **≤ 4 GB Low-Memory Mode**:
  - Automatically probes and fails over across **Apple `FoundationModels`** (`DynamicGenerationSchema`), **LM Studio** (`127.0.0.1:1234`), and **MLX / `fm serve`** (`127.0.0.1:8080`).
  - Toggle **Low Memory Mode (≤ 4 GB RAM)** anytime from the Menu Bar, first-run model setup sheet, `skydive memory low`, or `SKYDIVE_LOW_MEMORY=1`: dynamically allocates the 4 GB budget to the best Whisper model (full **Whisper Large-v3 + Turbo Speculative Pair** whenever LLM Cleanup is OFF, with a strict Turbo ↔ Context-LLM mutex when **Window Context LLM** is ON; **Standalone Whisper Large-v3 Full** + one shared `--low-memory` mmap Q4 LLM when LLM Cleanup or Agent mode is ON).
- **Two Switchable Modes Driven by Pure `SkydiveControlFSM`**:
  - **Mode 1 — Guided · Hotkey (`Option+Space`)**: Toggle listening, stochastically route commands vs cleaned dictation, and stage text at the active cursor without pressing Enter until you say *"send it"* / *"run it"*.
  - **Mode 2 — Live · Hands-Free**: Continuous listening with VAD **barge-in** (speaking immediately halts TTS reading) and auto-submit for terminal/agent prompts (protected by deterministic destructive-command gating into `.awaitingDestructiveConfirmation`).
  - Switch modes anytime via `Option+Shift+Space`, the non-activating floating HUD, Menu Bar, or voice.
- **Universal Cursor Dictation + Stochastic Speech Cleanup**:
  - Works **wherever there is a cursor** across macOS (`Terminal.app`, Cursor, VS Code, Safari, Chrome, Notes, Slack, etc.) with filler removal, self-correction resolution, and non-chatbot fidelity.
- **Separated NN Eval, Fine-Tuning & FSM/Use-Case Testing**:
  - `swift test` verifies pure FSM state transitions, Whisper/WAV/VAD DSP, NN metrics scorers, MLX LoRA export, and multi-turn use-case scenarios independently.
  - `skydive eval` benchmarks real local LLMs on `Benchmarks/speech_refinement_eval.jsonl` and `Benchmarks/control_decision_eval.jsonl` (built-in suites are used if the files are absent).
  - `Benchmarks/` is local-only and git-ignored, because flagged voice recordings and transcripts are saved there. Tests that need it are skipped when it is absent.
  - `skydive export-finetune` writes MLX-LM LoRA `train.jsonl` & `valid.jsonl` to fine-tune fast local models (`mlx-community/Qwen3-1.7B-4bit`, `Qwen3-4B-Instruct-2507-4bit`).

## Download & Install (macOS Release Bundle)

Install the latest Skydive release bundle (`.app`, `skydive` CLI, `qwen3_metal_single_encoder` helper, and default local models **Whisper Large v3 Turbo ANE** + **Qwen3-1.7B-4bit Metal+ANE**):

```bash
# One-line standalone install — Releases (default; verifies SHA-256 and downloads default local models)
curl -fsSL https://github.com/F-Stuckmann/skydive/releases/latest/download/install.sh | bash

# Or install Head (Nightly), which always tracks master HEAD
curl -fsSL https://github.com/F-Stuckmann/skydive/releases/download/nightly/install.sh | bash -s -- --channel head

# Or build a local release bundle (.zip, .dmg, install.sh, SHA256SUMS.txt)
./scripts/build_release_bundle.sh
```

Pick between two mutually exclusive channels under **Updates & Default Models** in the Menu Bar popover — **Releases** (tagged `v*` GitHub releases) or **Head (Nightly)** (always tracks `master` `HEAD`, auto-rebuilt on every push to `master` with automatic source-build fallback when Xcode Command Line Tools are installed) — updates install automatically over public HTTPS with no GitHub login or `git` required. You can also switch or check via CLI:

```bash
skydive version
skydive update --check
skydive update
skydive update --channel head     # or: --channel releases
skydive memory status
skydive memory low      # or: skydive memory full / skydive memory verify
skydive models status
skydive models download --default      # add --low-memory to skip 1.6 GB Large-v3 verifier
```

## Quick Start

```bash
# Build and run all 10 unit/FSM/Whisper/Eval/Use-Case test suites
swift build
swift test

# Launch the non-activating floating HUD + menu bar app
swift run skydive-app

# Inspect local LLM & Whisper+AEC STT stack health
swift run skydive status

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
- `SKYDIVE_LOW_MEMORY`: Set `1` to enforce the dynamic **≤ 4 GB RAM** budget (always picks the best Whisper model; uses `--low-memory` mmap Q4 LLM and Turbo ↔ Context-LLM mutex).
- `SKYDIVE_WINDOW_CONTEXT_LLM`: Set `0` to disable `WindowContextSummarizer` LLM calls and use zero-RAM custom vocabulary + heuristics instead.
- `SKYDIVE_MEMORY_PROFILE`: `compact` (default, ~2.0 GB combined across all 5 modalities; prioritizes <=4B 4-bit models), `low_memory` / `4gb`, or `standard`.
- `SKYDIVE_LOG_DIR`: Flight-recorder log & flagged bundle directory (default `~/.skydive/logs`).
- `SKYDIVE_LLM_BASE_URL` / `SKYDIVE_MODEL`: Local OpenAI-compatible LLM server (e.g. `http://127.0.0.1:1234/v1` or `http://127.0.0.1:8080/v1`).
- `SKYDIVE_STT_BASE_URL` / `SKYDIVE_STT_MODEL` / `SKYDIVE_WHISPER_BIN`: Local Whisper HTTP server or binary (`mlx_whisper`, `whisper-cli`, `/opt/homebrew/bin/whisper`).
- `SKYDIVE_STT_PROVIDER=openai` + `OPENAI_API_KEY`: Optional opt-in Codex cloud parity (`gpt-4o-transcribe`).
- `SKYDIVE_TTS_URL`: Optional local neural TTS endpoint (`/v1/audio/speech`, e.g., Kokoro-MLX).
- `ANTIGRAVITY_LS_ADDRESS` & `ANTIGRAVITY_CSRF_TOKEN`: Automatically inherited inside Antigravity sessions.

See [docs/MACOS_STOCHASTIC_ARCHITECTURE.md](docs/MACOS_STOCHASTIC_ARCHITECTURE.md) for the full audit, FSM diagram, and evaluation/fine-tuning architecture.

## License

MIT. See [LICENSE](LICENSE).
