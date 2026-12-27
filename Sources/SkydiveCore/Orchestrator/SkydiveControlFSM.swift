import Foundation

/// Explicit finite control phases of Skydive, completely decoupled from Neural Network inference
/// and macOS I/O side effects so FSM behavior can be exhaustively verified independently.
public enum SkydiveControlPhase: Codable, Sendable, Equatable {
    case idle
    case listening(partialTranscript: String)
    case inferring(rawTranscript: String)
    case executingActuator(action: IntentActionKind)
    case speaking(headline: String)
    case awaitingDestructiveConfirmation(stagedCommand: String)

    public var isSpeaking: Bool {
        if case .speaking = self { return true }
        return false
    }

    public var isProcessing: Bool {
        switch self {
        case .inferring, .executingActuator:
            return true
        case .idle, .listening, .speaking, .awaitingDestructiveConfirmation:
            return false
        }
    }

    public var isListeningPhase: Bool {
        if case .listening = self { return true }
        return false
    }
}

/// Pure value-type state snapshot owned by `SkydiveControlFSM`.
public struct SkydiveFSMContext: Codable, Sendable, Equatable {
    public var mode: InteractionMode
    public var phase: SkydiveControlPhase
    public var micActive: Bool
    public var lastError: String?

    public init(
        mode: InteractionMode = .guidedHotkey,
        phase: SkydiveControlPhase = .idle,
        micActive: Bool = false,
        lastError: String? = nil
    ) {
        self.mode = mode
        self.phase = phase
        self.micActive = micActive
        self.lastError = lastError
    }

    /// Resting phase when no inference/speaking/confirmation is active.
    public var restingPhase: SkydiveControlPhase {
        micActive ? .listening(partialTranscript: "") : .idle
    }

    /// True whenever Skydive has an active dictation/insertion session that bare `Escape` should abort
    /// (microphone listening, inference/refinement in flight, actuator/paste executing, or a staged
    /// destructive command awaiting confirmation). Strictly `false` when idle so bare `Escape` passes
    /// through untouched to the focused application.
    public var hasAbortableVoiceOrInsertion: Bool {
        if micActive { return true }
        switch phase {
        case .listening, .inferring, .executingActuator, .awaitingDestructiveConfirmation:
            return true
        case .idle, .speaking:
            return false
        }
    }
}

/// All deterministic input events accepted by `SkydiveControlFSM.reduce`.
public enum SkydiveFSMEvent: Sendable, Equatable {
    case primaryHotkeyPressed
    case abortCurrentInsertion
    case setMode(InteractionMode)
    case toggleMode
    case micStarted
    case micStartFailed(String)
    case micStopped
    case vadSpeechDetected(Bool)
    case partialTranscript(String)
    case finalTranscript(String)
    case nnInferenceSucceeded(refined: RefinedSpeechResult, routed: RoutedSkydiveAction)
    case actuatorSucceeded(startedSpeakingHeadline: String?, blockedDestructiveCommand: String?)
    case actuatorFailed(String)
    case readingStarted(headline: String)
    case stopReadingRequested
    case ttsFinished
    case confirmStagedDestructiveCommand
    case cancelStagedDestructiveCommand
    case focusTargetChanged
}

/// Typed side effects returned by `SkydiveControlFSM.reduce` for the orchestrator to execute.
public enum SkydiveFSMEffect: Sendable, Equatable {
    case startMicrophone
    case stopMicrophone
    case discardBufferedVoiceAndAbortInsertion
    case stopSpeakingImmediately
    case runNNPipeline(rawTranscript: String)
    case executeActuator(routed: RoutedSkydiveAction)
    case submitConfirmedDestructiveCommand
}

/// Pure deterministic Finite State Machine for Skydive's control plane.
/// Zero async work, zero I/O, zero Neural Network dependencies — 100% unit-testable in isolation.
public enum SkydiveControlFSM {
    private static let spokenConfirmPhrases: Set<String> = [
        "confirm", "yes confirm", "yes run it", "yes execute", "execute confirmed", "confirm run",
    ]

    private static let spokenCancelPhrases: Set<String> = [
        "cancel", "abort", "nevermind", "never mind", "no", "stop", "don't run it",
    ]

    public static func reduce(
        state: SkydiveFSMContext,
        event: SkydiveFSMEvent
    ) -> (state: SkydiveFSMContext, effects: [SkydiveFSMEffect]) {
        var next = state
        var effects: [SkydiveFSMEffect] = []

        switch event {
        case .primaryHotkeyPressed:
            next.lastError = nil
            // Always interrupt ongoing TTS reading immediately on hotkey press.
            if state.phase.isSpeaking {
                effects.append(.stopSpeakingImmediately)
            }
            if case .awaitingDestructiveConfirmation = state.phase {
                next.phase = next.restingPhase
                return (next, effects)
            }
            if state.micActive {
                next.micActive = false
                next.phase = .idle
                effects.append(.stopMicrophone)
            } else {
                next.micActive = true
                next.phase = .listening(partialTranscript: "")
                effects.append(.startMicrophone)
            }

        case .abortCurrentInsertion:
            guard state.hasAbortableVoiceOrInsertion else {
                return (state, [])
            }
            next.lastError = nil
            // Keep `micActive` unchanged so dictation stays open with a clean slate while
            // dropping all buffered voice and aborting any in-flight inference/insertion.
            if state.micActive {
                if !state.phase.isSpeaking {
                    next.phase = .listening(partialTranscript: "")
                }
            } else {
                next.phase = .idle
            }
            effects.append(.discardBufferedVoiceAndAbortInsertion)

        case .setMode(let targetMode):
            guard state.mode != targetMode else {
                return (state, [])
            }
            next.mode = targetMode
            switch targetMode {
            case .liveHandsFree:
                if !state.micActive {
                    next.micActive = true
                    if state.phase == .idle {
                        next.phase = .listening(partialTranscript: "")
                    }
                    effects.append(.startMicrophone)
                }
            case .guidedHotkey:
                if state.micActive {
                    next.micActive = false
                    if state.phase.isListeningPhase {
                        next.phase = .idle
                    }
                    effects.append(.stopMicrophone)
                }
            }

        case .toggleMode:
            return reduce(state: state, event: .setMode(state.mode.toggled))

        case .micStarted:
            next.micActive = true
            next.lastError = nil
            if state.phase == .idle {
                next.phase = .listening(partialTranscript: "")
            }

        case .micStartFailed(let reason):
            next.micActive = false
            next.lastError = reason
            if state.phase.isListeningPhase {
                next.phase = .idle
            }

        case .micStopped:
            next.micActive = false
            if state.phase.isListeningPhase {
                next.phase = .idle
            }

        case .vadSpeechDetected(let detected):
            // Instant deterministic barge-in whenever VAD detects speech during TTS playback.
            if detected && state.phase.isSpeaking {
                effects.append(.stopSpeakingImmediately)
                next.phase = next.restingPhase
            }

        case .partialTranscript(let partial):
            if state.phase == .idle || state.phase.isListeningPhase {
                next.phase = .listening(partialTranscript: partial)
            }

        case .finalTranscript(let raw):
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else {
                if state.phase.isListeningPhase {
                    next.phase = next.restingPhase
                }
                return (next, [])
            }

            if case .awaitingDestructiveConfirmation = state.phase {
                let normalized = trimmed
                    .lowercased()
                    .trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespacesAndNewlines))
                if spokenConfirmPhrases.contains(normalized) {
                    next.phase = next.restingPhase
                    effects.append(.submitConfirmedDestructiveCommand)
                    return (next, effects)
                }
                if spokenCancelPhrases.contains(normalized) {
                    next.phase = next.restingPhase
                    return (next, [])
                }
                // Any other fresh utterance supersedes the stale destructive confirmation.
            }

            if state.phase.isSpeaking {
                effects.append(.stopSpeakingImmediately)
            }
            next.lastError = nil
            next.phase = .inferring(rawTranscript: trimmed)
            effects.append(.runNNPipeline(rawTranscript: trimmed))

        case .nnInferenceSucceeded(_, let routed):
            if routed.decision.action == .noOp {
                next.phase = next.restingPhase
            } else {
                next.phase = .executingActuator(action: routed.decision.action)
                effects.append(.executeActuator(routed: routed))
            }

        case .actuatorSucceeded(let speakingHeadline, let blockedDestructive):
            if let stagedCmd = blockedDestructive, !stagedCmd.isEmpty {
                next.phase = .awaitingDestructiveConfirmation(stagedCommand: stagedCmd)
            } else if let headline = speakingHeadline, !headline.isEmpty {
                next.phase = .speaking(headline: headline)
            } else {
                next.phase = next.restingPhase
            }

        case .actuatorFailed(let reason):
            next.lastError = reason
            next.phase = next.restingPhase

        case .readingStarted(let headline):
            next.phase = .speaking(headline: headline)

        case .stopReadingRequested:
            effects.append(.stopSpeakingImmediately)
            if state.phase.isSpeaking {
                next.phase = next.restingPhase
            }

        case .ttsFinished:
            if state.phase.isSpeaking {
                next.phase = next.restingPhase
            }

        case .confirmStagedDestructiveCommand:
            guard case .awaitingDestructiveConfirmation = state.phase else {
                return (state, [])
            }
            next.phase = next.restingPhase
            effects.append(.submitConfirmedDestructiveCommand)

        case .cancelStagedDestructiveCommand:
            if case .awaitingDestructiveConfirmation = state.phase {
                next.phase = next.restingPhase
            }

        case .focusTargetChanged:
            // Changing focus drops any in-flight partial/inference/staged confirmation from the previous
            // window and treats the new focus as a fresh listening start while keeping the mic active.
            next.lastError = nil
            if state.micActive {
                if !state.phase.isSpeaking {
                    next.phase = .listening(partialTranscript: "")
                }
            } else if case .awaitingDestructiveConfirmation = state.phase {
                next.phase = .idle
            }
        }

        return (next, effects)
    }
}
