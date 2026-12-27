# macOS 27.3 Local-Model & Stochastic-First Architecture

This document records the empirical macOS 27.3 capability audit on Apple Silicon (Apple M4 Max, 36 GB Unified Memory), the binary audit of Codex & Claude Code voice modes, and Skydive's separated **Pure Control FSM** vs **Neural Network Evaluation & LoRA Fine-Tuning** architecture.

---

## 1. Empirical macOS 27.3 Local AI & Desktop API Matrix

| Layer | Native macOS 27.3 Framework / Binary | Open-Weights Local Alternative (M4 Max 36 GB) | Skydive Canonical Interface |
| --- | --- | --- | --- |
| **Structured LLM / VLM** | `FoundationModels.framework` (`SystemLanguageModel`, `LanguageModelSession`, `DynamicGenerationSchema`, `GeneratedContent.jsonString`), `_Vision_FoundationModels`, `/usr/bin/fm` | **Default Primary**: Zero-Python Native `MetalDirectDecodeBackend` (`hybrid_ane_overlapped` default: live `24 MiB` ANE SRAM pre-draft ∥ Single-Encoder Metal GPU `W8` verify at **`99.2%–101.4%`** DRAM roofline, **`217.3 tok/s`** live held-out / **`301.2 tok/s`** peak, built-in C++ Qwen3 BPE tokenizer; optional `Q4_G64` `303 tok/s`), `ANE` (`ANEDirectModelBackend`, `SKYDIVE_PREFER_ANE=1`), `MLX` / `fm serve` (`127.0.0.1:8080`) + VLM PNG failover | `StochasticModelBackend` + `CompositeStochasticBackend` (`MetalDirectDecodeBackend` default primary, `ANEDirectModelBackend`) |
| **Speech-to-Text + AEC + VAD** | CoreAudio Voice Processing AU (`AVAudioInputNode.setVoiceProcessingEnabled(true)` hardware AEC) + `Speech.framework` (`SpeechAnalyzer`, `SpeechTranscriber`, `SpeechDetector`) | **Primary**: Local Whisper (`mlx-community/whisper-large-v3-turbo` via `/v1/audio/transcriptions` or `mlx_whisper` / `whisper-cli` / `/opt/homebrew/bin/whisper`) + `HysteresisVAD` + `TechnicalVocabularyPromptBuilder` (plus optional OpenAI `gpt-4o-transcribe` Codex parity) | `SpeechInputBackend` (`CompositeSpeechInputBackend`, `WhisperSpeechInputBackend`) |
| **Text-to-Speech (Reading)** | `AVFAudio`: `AVSpeechSynthesizer` (0ms startup, `.immediate` stop for instant barge-in) | Local neural TTS (`/v1/audio/speech`, e.g., Kokoro-82M MLX) | `SpeechOutputBackend` (`AVSpeechOutputBackend`, `LocalHTTPNeuralTTSBackend`) |
| **GUI Perception & Actuation (3-Tier)** | **Tier 1**: `ApplicationServices` `AXUIElement` Semantic Tree (`<2 ms`, coordinate-free `AXPress`/`AXShowMenu`) + **Tier 2**: `ScreenCaptureKit` + ANE `Vision.framework` (`VNRecognizeTextRequest` OCR fusion, `~10–18 ms`, 0 MB VLM RAM) | **Tier 3 (Lazy, ~5% of UI)**: Set-of-Marks (`[1],[2]...`) annotated crop -> `SmolVLM2-500M` / `_Vision_FoundationModels` | `GUIPerceptionProvider`, `MacOSHybridGUIPerceptionEngine`, `GUIActuator`, `MacOSGUIActuator` |
| **Universal Cursor Inspection** | `ApplicationServices` (`AXUIElementCopySystemWide`, `kAXFocusedUIElementAttribute`, `kAXSelectedTextAttribute`, `kAXValueAttribute`) | — | `CursorInspector` (`AXCursorInspector`) |
| **Universal Text Injection** | Writable `kAXSelectedTextAttribute` fast-path + snapshot-preserving `NSPasteboard` + `CGEvent` (`Cmd+V` / `Return`) | — | `UniversalTextInjector` |
| **Terminal & Window Control** | `Terminal.app` (`Terminal.sdef` via AppleScript), `CGWindowListCopyWindowInfo`, `AXUIElement`, `ScreenCaptureKit` (`SCScreenshotManager`) | — | `TerminalSurfaceProvider`, `ScreenCaptureProvider` |
| **Antigravity Session API** | Local Connect HTTP+JSON `ConversationService` + `~/.gemini/antigravity-cli/brain/<id>/.system_generated/logs/transcript.jsonl` + `agy --conversation <id>` | — | `AntigravitySessionClient` |

---

## 2. Dictation Reliability Audit: Codex & Claude Code vs Apple Speech

Auditing the locally installed binaries on this machine revealed why Codex Voice Mode and Claude Code `/voice` outperform raw Apple dictation for developer workflows:

- **Codex (`0.179.0`, `codex-resources/voice/bin/codex-voice-host`)**: Uses CoreAudio + `sonora-aec3` (Acoustic Echo Cancellation) + Opus over WebRTC streaming to OpenAI's cloud Whisper/Realtime (`gpt-4o-transcribe` / `whisper-large-v3`) backend.
- **Claude Code (`2.1.301`, `/voice`)**: Streams microphone audio over the network to Anthropic's cloud transcription backend.
- **Why Apple `SFSpeechRecognizer` / `SpeechTranscriber` fell short**: Tuned for consumer messaging (mangling flags like `--disable-sandbox`, file names, and terms like *"Claude Code"* -> *"command code"*), lacked hardware AEC in v1, and chopped natural mid-sentence thinking pauses.
- **Skydive v2 Swap (`WhisperSpeechInputBackend`)**:
  1. Enables macOS CoreAudio hardware **Voice Processing / AEC** (`try? engine.inputNode.setVoiceProcessingEnabled(true)`) before reading the input bus format — matching `sonora-aec3` echo cancellation natively on Apple Silicon.
  2. Segments speech with deterministic **`HysteresisVAD`** (requiring 2 consecutive onset frames so keyboard clicks never falsely interrupt TTS, and holding a `0.75s` silence hangover so pauses mid-sentence stay intact).
  3. Encodes 16 kHz mono Int16 RIFF/WAVE in pure Swift (`PCM16WAVEncoder`) and transcribes using **Whisper (`mlx-community/whisper-large-v3-turbo` / `/opt/homebrew/bin/whisper` / `/v1/audio/transcriptions`)** biased with `TechnicalVocabularyPromptBuilder` (`initial_prompt` seeded with active code/workspace symbols), with optional opt-in OpenAI `gpt-4o-transcribe` parity (`SKYDIVE_STT_PROVIDER=openai`) and Apple `SpeechAnalyzer` demoted to last-resort fallback.

---

## 3. Clean Separation: Pure Control FSM vs Neural Networks vs Use-Case Scenarios

Skydive strictly separates deterministic control flow from stochastic Neural Network policies so each layer can be tested, benchmarked, and fine-tuned independently:

```mermaid
stateDiagram-v2
    [*] --> idle
    idle --> listening: primaryHotkeyPressed / setMode(liveHandsFree)
    listening --> idle: primaryHotkeyPressed / setMode(guidedHotkey) / micStartFailed
    listening --> inferring: finalTranscript(raw)
    speaking --> listening: vadSpeechDetected(true) [Barge-In -> stopSpeakingImmediately]
    speaking --> idle: ttsFinished (Mode 1) / stopReadingRequested
    speaking --> listening: ttsFinished (Mode 2 micActive)
    inferring --> executingActuator: nnInferenceSucceeded(action != noOp)
    inferring --> listening: nnInferenceSucceeded(noOp) [micActive]
    inferring --> idle: nnInferenceSucceeded(noOp) [!micActive]
    executingActuator --> speaking: actuatorSucceeded(speakingHeadline)
    executingActuator --> awaitingDestructiveConfirmation: actuatorSucceeded(blockedDestructiveCommand)
    executingActuator --> listening: actuatorSucceeded [micActive]
    executingActuator --> idle: actuatorSucceeded [!micActive]
    awaitingDestructiveConfirmation --> listening: confirm / cancel [micActive]
    awaitingDestructiveConfirmation --> idle: confirm / cancel [!micActive]
```

### Three Orthogonal Test & Evaluation Layers
1. **Pure Deterministic FSM Tests (`FSMStateTests.swift`)**: Calls `SkydiveControlFSM.reduce(state:event:) -> (state, [SkydiveFSMEffect])` directly with zero async I/O and zero LLMs. Verifies every transition, barge-in cutoff, destructive command confirmation gate, and error recovery in <5 ms.
2. **Isolated Neural Network Evaluation & LoRA Fine-Tuning (`NNEvaluator.swift`, `FineTuningExporter.swift`, `Benchmarks/*.jsonl`)**:
   - Benchmarks any local LLM (`Qwen3-1.7B-4bit`, `Qwen3-4B`, Apple `FoundationModels`, LM Studio / MLX) independently on **Speech Cleanup** (Token F1, filler leakage, technical identifier preservation, self-correction rate, non-chatbot prompt-injection fidelity, p50/p95 latency) and **Control Decision Routing** (action accuracy, target window/session entity resolution, submit flag accuracy, destructive safety alignment).
   - `skydive export-finetune` exports deterministic `train.jsonl` & `valid.jsonl` ready for `mlx_lm.lora` fine-tuning on Apple Silicon.
3. **End-to-End Multi-Turn Use-Case Scenarios (`UseCaseScenarioRunner.swift`, `UseCaseScenarioTests.swift`)**: Runs complete multi-step user journeys through the real `SkydiveOrchestrator` + `SkydiveControlFSM` with virtual OS doubles — accepting either a deterministic NN oracle (in `swift test`) or a live local LLM (`skydive eval --suite use-cases`).

---

## 4. Shared-Machine Small-Footprint Memory Budget (`MemoryFootprintProfile.compact`) & Verified Runtime Matrix

Because Skydive shares Unified Memory with Xcode, multiple Antigravity (`agy`), Codex, Claude Code, Docker, and browser sessions, `.compact` is the default profile (**~2.0–2.2 GB active footprint**). Full empirical model, direct-quantized post-training, and Apple Neural Engine benchmarks are documented in [`docs/MODEL_AND_ANE_EVALUATION_REPORT.md`](./MODEL_AND_ANE_EVALUATION_REPORT.md), and the explicit Harness Engineering architecture (`Sources/SkydiveCore/Harness/`) is documented in [`docs/HARNESS_ENGINEERING_ARCHITECTURE.md`](./HARNESS_ENGINEERING_ARCHITECTURE.md).

### Verified Single-Backbone (`Qwen3-1.7B-Skydive`) Runtime & >=95% Prefill + E2E Decode Roofline Matrix (Apple M4 Max, macOS 27.3)

| Canonical Mode (`Qwen3-1.7B-Skydive`) | Held-Out Accuracy | Prefill / Compute Roofline | E2E Decode Roofline (`decode_roofline_e2e.json`) | Short-Context Peak / Real Held-Out Decode | Peak RAM / GPU VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| **1. Default Hybrid GPU + ANE (`hybrid_ane_overlapped`: Live `24 MiB` ANE SRAM Draft ∥ Metal GPU `W8` Verify + C++ BPE)** | **17/20 (85.0%)** · **20/20 (100%) exact greedy & C++ BPE parity** | **96.4% AC** (`48.41 / 50.21 TOPS`: GPU 11.88 + ANE 36.53) | **99.2%** Verify (`326.10 / 328.59 GB/s`) | **301.2 tok/s** *(peak)* · **217.31 tok/s** *(real 20-case, `1.55×` vs B=1)* | **1.64 GB** `W8` (`0 GB/s` ANE SRAM contention) |
| **2. Pure GPU Version (`MetalDirectDecodeBackend`, `Batch=1` `W8` + Compact `Q4_G64` / Fused FP16 Prefill)** | **17/20 (85.0%)** `W8` *(100% JSON)* · **87–89/120 (72.5–74.2%)** full 120 | **98.7–99.4%** (`11.90 TFLOPS`) | **101.4%** `W8` (`333.21 / 328.59 GB/s`) · *90.3% `Q4_G64`* | **192.62 tok/s** *(peak)* / **140.31 tok/s** *(real)* `W8` · **303.19 tok/s** `Q4_G64` | **1.64 GB** `W8` / **0.92 GB** `Q4` private |
| **3. ANE Version (`ane.cpp` + `1024`-Tiled SRAM Prefill + `40×24 MiB` Cold-DRAM Decode `h16`)** | **47/60 (78.3%)** *(strat)* · **`cos=0.99977`** | **96.9–99.8%** FP16 (`18.42 TFLOPS`) · **96.1–100%** W8A8 (`36.53 TOPS`) | **100.6%** Cold-DRAM (`79.62 / 79.14 GB/s`) | **79.09 tok/s** *(1-stream)* / **2,531 lane-tok/s** *(`SP=32`)* · **`0.312 ms/pass`** `24 MiB` SRAM drafter | **5.41 GB RSS / 0 MB GPU** |

### 3-Tier macOS GUI Interaction Architecture (`GUIInteractionEngine.swift`)
1. **Tier 1 — Native macOS Accessibility Semantic Tree (`AXUIElement`, `<2 ms`, 0 MB RAM, ~85% of apps)**: Bounded BFS extracts structured text (`AXRole`, `AXTitle`, `AXDescription`, `AXValue`, `AXBounds`, `AXActions`) and executes coordinate-free `AXPress` / `AXShowMenu` / `kAXFocusedAttribute` / `kAXValueAttribute` without hijacking the mouse.
2. **Tier 2 — Hardware ANE `Vision.framework` OCR Fusion (`VNRecognizeTextRequest`, `~10–18 ms`, 0 MB VLM RAM, ~10–12% of apps)**: Escalates automatically on opaque Electron/Canvas/custom views or missing AX labels, converts Vision bottom-left normalized boxes to top-left screen coordinates, and deduplicates (`IoU >= 0.45`) with AX nodes into one unified text table for `Qwen3-1.7B-Skydive`.
3. **Tier 3 — Lazy Compact Set-of-Marks VLM (`~5%` of UI)**: Escalates only for purely visual/unlabeled affordances (unlabeled SVG icons, charts, color badges), rendering numbered `[1], [2], ...` Set-of-Marks tags onto candidate regions so a compact VLM selects discrete IDs instead of regressing raw pixels.

| Modality | Default Compact Model | Est. RAM | Residency Policy |
| --- | --- | --- | --- |
| `llm_control` | `Qwen3-1.7B-4bit-Skydive-Folded` (`mlx-community/Qwen3-1.7B-4bit` base) | ~1,050–2,190 MB | Resident folded 4-bit backbone (`selectBestModel` deprioritizes >=14B/32B models); optional `SKYDIVE_PREFER_ANE=1` offload |
| `speech` | Folded in-place into shared 1.7B 4-bit weights (0 adapter runtime overhead) | 0 MB delta | Streaming-folded (`207.1 ms`, 0 BF16 master weights) |
| `transcription` | Parakeet TDT 0.6B v3 (`127.0.0.1:5093/v1`) / `whisper-large-v3-turbo-q4` | ~480–650 MB | Resident on Metal/ANE with developer `initial_prompt` + CoreAudio hardware AEC |
| `vision` | `mlx-community/SmolVLM2-500M-Video-Instruct-mlx` | ~420 MB | Lazy-loaded on 960x600 window capture, evicted after idle |
| `voice` | `AVSpeechSynthesizer` / `Kokoro-82M-4bit` | 0–90 MB | Zero-RAM native TTS or 90 MB neural TTS + `voice_lexicon.json` |

---

## 5. Flight-Recorder Logging, One-Click/Hotkey Flagging (`⌥⇧F`) & Agent Fix Flywheel

Every turn is recorded into `~/.skydive/logs/interactions.jsonl` (`SKYDIVE_LOG_DIR`) with FSM transitions, latencies, workspace snapshot, and rolling WAV/PNG artifacts (pruned to last 25 unflagged turns).

When a bug occurs:
1. Click **`🚩 Flag`** on the non-activating HUD, press **`⌥⇧F`**, say **`"flag that"`**, or run `skydive logs flag --note "..."`.
2. Skydive permanently pins `utterance.wav`, `window.png`, `interaction.json`, and an agent-optimized **`AGENT_VIEW.md`** dossier into `~/.skydive/logs/flagged/<id>/` (even on cold start before any speech turn!).
3. An AI agent (such as Antigravity) inspects logs via `skydive logs show latest` or `python3 scripts/triage_flagged_logs.py analyze`, diagnoses root causes across FSM & all 5 NN modalities, promotes the fix into `Benchmarks/*.jsonl` via `skydive logs promote`, and re-exports all 5 fine-tuning datasets via `skydive export-finetune --modality all`.

