# Skydive Harness Engineering Architecture & Review Audit

> **Core Principle:** `Agent = Probabilistic Model + Deterministic Harness`
> Local small-footprint LLMs (~1.7B–8B) provide language understanding, speech refinement, and fuzzy intent routing, while **Skydive's Harness Layer (`Sources/SkydiveCore/Harness/`)** supplies everything neural networks inherently lack: canonical versioned prompt contracts, context-rot compaction budgets, per-backend circuit breakers, hard async deadlines, Two-Tier schema + world-state validation, bounded self-correction repair loops, pre-actuator focus-shift desynchronization guards, span telemetry, offline deterministic trace replay, and CI regression gates.

---

## 1. Literature Synthesis — Harness Engineering 101 Requirements

Synthesizing production lessons from **OpenAI's Agentic Engineering**, **Anthropic's Managed Agents & Agent-Computer Interface (ACI)**, and **Martin Fowler's Deterministic Sensor / Shift-Left Verification patterns**, a production-grade agent harness must enforce six structural invariants:

1. **Narrow, Explicit Protocol Boundaries (Mechanical Architecture Constraints):** Every layer — *Prompt Contracts*, *Model Resilience*, *Validation & Repair*, *Safety Policy*, *Actuator Integrity*, and *Evaluation/Replay* — must sit behind explicit, narrow protocols so model weights, runtimes (MLX, ANE, FoundationModels), and OS actuators can evolve or be tested independently.
2. **Single Canonical Prompt Contract & Context Compaction Budgets:** System prompts and workspace formatting caps must be versioned and content-hashed in one place, mechanically verified across runtime and offline training/eval harnesses to eliminate silent train/serve skew and context rot.
3. **Two-Tier Output Validation + Bounded Self-Correction (`maxRetries <= 2`):**
   - **Tier 1 (Syntax & Schema):** Strict JSON extraction (`<think>`-safe) and typed decoding.
   - **Tier 2 (Semantic & World-State Grounding + Degeneration Sensors):** Verify referenced entity IDs (`windowID`, `tabIndex`, `conversationID`) exist in the live `WorkspaceSnapshot`, required fields are non-empty, and outputs contain no neural repetition loops (e.g., `"Er: Er: Er: Er:"`) or length explosions. On failure, return a concise deterministic error listing valid workspace IDs for **at most 1 bounded repair attempt**.
4. **Resilience via Circuit Breakers & Hard Deadlines:** Track per-backend consecutive failures (`closed -> open -> halfOpen`) so dead local ports fail fast in `0 ms` instead of cascading multi-second timeouts across every voice turn, and wrap every model call in a strict async cancellation deadline.
5. **Zero Silent Failures & State-Desynchronization Protection:** Never swallow actuator errors (`try?`) or report phantom success on missing/hallucinated targets. Re-verify world state (e.g., active focused macOS cursor) immediately prior to irreversible actions (`submit: true` Return keystrokes).
6. **Full Span Observability, Offline Deterministic Replay & Shift-Left CI Gates:** Record contract hashes, repair attempts, and validation issues inside structured interaction traces so CI can replay traces deterministically in milliseconds with **zero live LLM calls** and block regressions quantitatively.

---

## 2. Explicit Harness Interface Architecture

```mermaid
flowchart TD
    UI["SkydiveApp HUD / Global Hotkeys / SkydiveCLI"] --> Orch["SkydiveOrchestrator (Effect Interpreter)"]
    Orch --> FSM["SkydiveControlFSM (Pure Value-Type State Machine)"]
    Orch --> Harness["ExecutionHarnessProtocol (SkydiveExecutionHarness)"]

    subgraph HarnessLayer ["Sources/SkydiveCore/Harness/ (Deterministic Runtime Body)"]
        Contracts["PromptContractProviding\n(CanonicalPromptContractRegistry + ContextBudgetPolicy)"]
        Validator["SemanticValidating\n(DeterministicSemanticValidator)"]
        Repair["BoundedSemanticRepairEngine\n(maxRepairAttempts=1 + ExecutionDeadline)"]
        Breaker["BackendCircuitBreaking\n(BackendCircuitBreaker: closed/open/halfOpen)"]
        Safety["CommandSafetyPolicy\n(Mode 1/2 + Destructive Shell Blocker)"]
        ActGate["ActuatorIntegrityChecking\n(ActuatorIntegrityGate: Focus-Shift & Target Precheck)"]
    end

    Harness --> Contracts
    Harness --> Repair
    Repair --> Breaker
    Breaker --> Models["StochasticModelBackend\n(MLX / ANE ane.cpp / FoundationModels)"]
    Models --> Validator
    Validator -->|"Tier-2 Error (<=1 retry)"| Repair
    Validator -->|"Valid"| Safety
    Safety --> Orch

    Orch --> ActGate
    ActGate -->|"Verified"| Actuators["OS Actuators\n(UniversalTextInjector / Terminal / Antigravity / TTS)"]
    ActGate -->|"Focus Shifted -> Downgrade Submit\nMissing Target -> .actuatorFailed"| FSM

    Orch --> Recorder["InteractionFlightRecorder\n(interactions.jsonl + HarnessStepSpan + AGENT_VIEW.md)"]
    Recorder --> Replay["DeterministicReplayHarness\n(0 LLM Calls / 0 OS Side Effects)"]
    Replay --> CIGate["HarnessRegressionGate\n(skydive harness verify)"]
```

### Canonical Harness Modules & Interfaces

| Module | Public Protocols & Types | Responsibility |
| :--- | :--- | :--- |
| [HarnessInterfaces.swift](../Sources/SkydiveCore/Harness/HarnessInterfaces.swift) | `PromptContractProviding`, `SemanticValidating`, `BackendCircuitBreaking`, `ActuatorIntegrityChecking`, `ExecutionHarnessProtocol`, `ContextBudgetPolicy`, `HarnessExecutionBudget`, `HarnessStepSpan`, `ReplayVerificationReport`, `RegressionGateVerdict` | Explicit narrow protocol boundaries decoupling probabilistic models from deterministic control, safety, and telemetry. |
| [PromptContractRegistry.swift](../Sources/SkydiveCore/Harness/PromptContractRegistry.swift) | `CanonicalPromptContractRegistry` | Single source of truth for versioned, FNV-1a-hashed system prompts and `ContextBudgetPolicy` workspace compaction (exported to [prompt_contracts.json](../Tests/Fixtures/prompt_contracts.json)). |
| [ValidationRepairAndCircuitBreaker.swift](../Sources/SkydiveCore/Harness/ValidationRepairAndCircuitBreaker.swift) | `ExecutionDeadline`, `BackendCircuitBreaker`, `DeterministicSemanticValidator`, `BoundedSemanticRepairEngine`, `ActuatorIntegrityGate` | Hard async timeouts, per-backend circuit breaking, Tier-2 world-state/degeneration checks, bounded 1-retry repair loop, and focus-shift desynchronization protection. |
| [ExecutionReplayAndGateHarness.swift](../Sources/SkydiveCore/Harness/ExecutionReplayAndGateHarness.swift) | `SkydiveExecutionHarness`, `DeterministicReplayHarness`, `HarnessRegressionGate` | Unified runtime execution harness, offline deterministic trace replay verifier, and quantitative CI regression gate. |

---

## 3. Harness Engineering Review Round — All Defects Found & Fixed

During our structured audit of `SkydiveCore`, `SkydiveCLI`, and our Python training/evaluation scripts against Harness Engineering 101, we identified and fixed **8 concrete failure-causing defects**:

| # | Failure Mode (Before Review) | Impact if Unfixed | Canonical Remediation Implemented |
| :--- | :--- | :--- | :--- |
| **1** | **Swift↔Python Prompt Contract Drift**: `StochasticIntentRouter.swift` and `scripts/build_robust_datasets.py` had diverged wording and terminal tail limits (`280` vs `220` chars). | Fine-tuned models see slightly different prompt syntax at runtime than during training/eval. | Consolidated into [PromptContractRegistry.swift](../Sources/SkydiveCore/Harness/PromptContractRegistry.swift) + [prompt_contracts.json](../Tests/Fixtures/prompt_contracts.json), mechanically enforced by [HarnessEngineeringTests.swift](../Tests/SkydiveCoreTests/HarnessEngineeringTests.swift). |
| **2** | **Silent Entity Hallucinations & Phantom `.actuatorSucceeded`**: `navigateTerminal` and `executeSessionOperation` in [SkydiveOrchestrator.swift](../Sources/SkydiveCore/Orchestrator/SkydiveOrchestrator.swift) used `try?` / `guard ... else { break }` and dispatched `.actuatorSucceeded` even when `targetWindowID=9999` or `targetConversationID=nil`. | Agent falsely claims navigation/pin/rename succeeded when nothing happened. | Added `DeterministicSemanticValidator` + `ActuatorIntegrityGate.verifyNavigationTarget` / `verifySessionOperation` and replaced every `try?` / silent `break` with explicit `.actuatorFailed(...)` transitions. |
| **3** | **No Tier-2 Semantic Validation or Bounded Repair Loop**: One-shot JSON decode accepted degenerate loops (`"Er: Er: Er: Er:..."`), non-empty text when `isMeaningfulSpeech=false`, and hallucinated IDs without repair. | Small local models degrade into garbage injections or silent fallback on easily fixable mistakes. | Built `DeterministicSemanticValidator` (entity grounding + n-gram loop sensor + length explosion guard) + `BoundedSemanticRepairEngine` (strictly capped at `maxRepairAttempts = 1` with valid workspace IDs fed back). |
| **4** | **Cascading Timeouts (No Circuit Breaker or Call Deadline)**: [CompositeStochasticBackend.swift](../Sources/SkydiveCore/Stochastic/CompositeStochasticBackend.swift) retried every dead local port sequentially twice per utterance with no timeout ceiling. | 3 unreachable local servers could stall a single voice turn for 90+ seconds. | Integrated `BackendCircuitBreaker` (`closed -> open -> halfOpen`, skipping open backends in `0 ms`) and `ExecutionDeadline.run(timeoutSeconds:)` via `withThrowingTaskGroup`. |
| **5** | **Mid-Inference Cursor State Desynchronization**: Mode 2 auto-submit (`Return`) executed against the cursor snapshot captured 300–1,000 ms earlier. | Clicking from Terminal into Slack/Mail while the LLM is thinking could press `Return` and send an unintended message. | `SkydiveOrchestrator` now re-inspects the live cursor via `ActuatorIntegrityGate.verifyCursorBeforeInjection` right before `submit: true`; any app/window focus shift automatically downgrades `submit` to `false` (safe staging + warning). |
| **6** | **Stranded FSM on Audio/STT Error**: `handleSpeechEvent(.error(let msg))` only set `state.lastError` without transitioning `SkydiveControlFSM`. | Microphone hardware disconnect left the FSM stuck in `.listening`. | Dispatches `.micStartFailed(message)` when `fsmContext.micActive` is true, cleanly returning FSM to `.idle` with `lastError` recorded. |
| **7** | **Incomplete Trace Spans & No Deterministic Replay**: [InteractionFlightRecorder.swift](../Sources/SkydiveCore/Telemetry/InteractionFlightRecorder.swift) lacked contract version hashes, repair spans, and an offline CI replay engine. | Impossible to distinguish prompt drift from model error or replay production bugs deterministically in CI. | Added backward-compatible `promptContractVersion` + `harnessSpans` to `InteractionTraceRecord` & `AGENT_VIEW.md`, plus `DeterministicReplayHarness`, `HarnessRegressionGate`, and `skydive harness contracts|replay|verify`. |
| **8** | **Unbounded Training Memory on Shared Machine**: `bs=4` across 28 layers climbed to `9.38 GB` on a shared 36 GB Mac, causing macOS unified-memory swap thrashing. | Training speed dropped >8x under OS swap pressure. | Added shared-machine memory-budget policy (`bs=2`, `16` layers, `TAIL_WINDOW=160`, 256 MB Metal cache cap) in [turbo_mlx_posttrain_and_infer.py](../scripts/turbo_mlx_posttrain_and_infer.py). |

---

## 4. Verification & Shift-Left CI Gate Commands

```bash
# 1. Run all 15 Swift unit test suites (60 tests, including HarnessEngineeringTests)
swift test

# 2. Export / verify canonical Swift <-> Python prompt contracts
skydive harness contracts --write Tests/Fixtures/prompt_contracts.json

# 3. Deterministically replay recorded traces offline (0 LLM calls, 0 OS side effects) & enforce CI gate
skydive harness verify --limit 50
```
