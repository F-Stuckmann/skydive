import Foundation

// MARK: - 1. Context Budgeting & Prompt Contract Interfaces

/// Deterministic compaction caps preventing Context Rot and prompt-length overflows.
public struct ContextBudgetPolicy: Codable, Sendable, Equatable {
    public let maxTerminalTabs: Int
    public let terminalTailChars: Int
    public let maxSessions: Int
    public let sessionLastTurnChars: Int
    public let selectedTextChars: Int
    public let precedingTextChars: Int
    public let maxVocabularyHints: Int
    public let maxGUIElements: Int
    public let maxPromptCharacters: Int

    public init(
        maxTerminalTabs: Int = 12,
        terminalTailChars: Int = 220,
        maxSessions: Int = 12,
        sessionLastTurnChars: Int = 140,
        selectedTextChars: Int = 400,
        precedingTextChars: Int = 200,
        maxVocabularyHints: Int = 160,
        maxGUIElements: Int = 24,
        maxPromptCharacters: Int = 12_000
    ) {
        self.maxTerminalTabs = maxTerminalTabs
        self.terminalTailChars = terminalTailChars
        self.maxSessions = maxSessions
        self.sessionLastTurnChars = sessionLastTurnChars
        self.selectedTextChars = selectedTextChars
        self.precedingTextChars = precedingTextChars
        self.maxVocabularyHints = maxVocabularyHints
        self.maxGUIElements = maxGUIElements
        self.maxPromptCharacters = maxPromptCharacters
    }

    private enum CodingKeys: String, CodingKey {
        case maxTerminalTabs, terminalTailChars, maxSessions, sessionLastTurnChars
        case selectedTextChars, precedingTextChars, maxVocabularyHints, maxGUIElements, maxPromptCharacters
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.maxTerminalTabs = try c.decodeIfPresent(Int.self, forKey: .maxTerminalTabs) ?? 12
        self.terminalTailChars = try c.decodeIfPresent(Int.self, forKey: .terminalTailChars) ?? 220
        self.maxSessions = try c.decodeIfPresent(Int.self, forKey: .maxSessions) ?? 12
        self.sessionLastTurnChars = try c.decodeIfPresent(Int.self, forKey: .sessionLastTurnChars) ?? 140
        self.selectedTextChars = try c.decodeIfPresent(Int.self, forKey: .selectedTextChars) ?? 400
        self.precedingTextChars = try c.decodeIfPresent(Int.self, forKey: .precedingTextChars) ?? 200
        self.maxVocabularyHints = try c.decodeIfPresent(Int.self, forKey: .maxVocabularyHints) ?? 160
        self.maxGUIElements = try c.decodeIfPresent(Int.self, forKey: .maxGUIElements) ?? 24
        self.maxPromptCharacters = try c.decodeIfPresent(Int.self, forKey: .maxPromptCharacters) ?? 12_000
    }

    public static let `default` = ContextBudgetPolicy()
}

/// Immutable, content-hashed prompt contract shared across Swift runtime, evaluation, and Python fine-tuning.
public struct PromptContract: Codable, Sendable, Equatable {
    public let id: String
    public let version: String
    public let schemaName: String
    public let systemInstructions: String
    public let contractHash: String

    public init(id: String, version: String, schemaName: String, systemInstructions: String) {
        self.id = id
        self.version = version
        self.schemaName = schemaName
        self.systemInstructions = systemInstructions
        self.contractHash = Self.fnv1a64Hex("\(id)|\(version)|\(schemaName)|\(systemInstructions)")
    }

    public static func fnv1a64Hex(_ input: String) -> String {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        for byte in input.utf8 {
            hash ^= UInt64(byte)
            hash &*= 0x0000_0100_0000_01b3
        }
        return String(format: "%016llx", hash)
    }
}

/// Canonical interface for assembling versioned, budget-enforced prompts without Swift↔Python drift.
public protocol PromptContractProviding: Sendable {
    var version: String { get }
    var budgetPolicy: ContextBudgetPolicy { get }
    var speechRefinementContract: PromptContract { get }
    var intentRoutingContract: PromptContract { get }
    var readingSynthesisContract: PromptContract { get }
    var visionGroundingContract: PromptContract { get }
    var windowContextSummaryContract: PromptContract { get }

    func formatWorkspaceSnapshot(_ workspace: WorkspaceSnapshot) -> String
    func formatSpeechUserPrompt(rawTranscript: String, cursor: CursorContext, vocabulary: [String]) -> String
    func formatSpeechUserPrompt(
        rawTranscript: String,
        cursor: CursorContext,
        vocabulary: [String],
        focusedWindowContext: String
    ) -> String
    func formatControlUserPrompt(rawTranscript: String, refinedText: String, workspace: WorkspaceSnapshot) -> String
    func formatWindowContextSummaryUserPrompt(
        appName: String,
        windowTitle: String,
        rawWindowText: String,
        userGlossary: [String]
    ) -> String
    func formatWindowContextSummaryUserPrompt(
        appName: String,
        windowTitle: String,
        rawWindowText: String,
        userGlossary: [String],
        maxRawCharacters: Int
    ) -> String
}

public extension PromptContractProviding {
    var windowContextSummaryContract: PromptContract {
        CanonicalPromptContractRegistry.shared.windowContextSummaryContract
    }

    func formatWindowContextSummaryUserPrompt(
        appName: String,
        windowTitle: String,
        rawWindowText: String,
        userGlossary: [String],
        maxRawCharacters: Int
    ) -> String {
        let clipped = String(rawWindowText.suffix(max(64, maxRawCharacters)))
        return formatWindowContextSummaryUserPrompt(
            appName: appName,
            windowTitle: windowTitle,
            rawWindowText: clipped,
            userGlossary: userGlossary
        )
    }

    func formatSpeechUserPrompt(
        rawTranscript: String,
        cursor: CursorContext,
        vocabulary: [String],
        focusedWindowContext: String
    ) -> String {
        formatSpeechUserPrompt(rawTranscript: rawTranscript, cursor: cursor, vocabulary: vocabulary)
    }

    func formatWindowContextSummaryUserPrompt(
        appName: String,
        windowTitle: String,
        rawWindowText: String,
        userGlossary: [String]
    ) -> String {
        CanonicalPromptContractRegistry.shared.formatWindowContextSummaryUserPrompt(
            appName: appName,
            windowTitle: windowTitle,
            rawWindowText: rawWindowText,
            userGlossary: userGlossary
        )
    }
}

// MARK: - 2. Two-Tier Output Validation Interfaces

/// Deterministic validation defect detected on a model's structured output.
public struct SemanticValidationIssue: Codable, Sendable, Equatable {
    public let code: String
    public let field: String
    public let message: String

    public init(code: String, field: String, message: String) {
        self.code = code
        self.field = field
        self.message = message
    }
}

/// Result of running Tier-2 deterministic semantic & world-state grounding checks.
public struct SemanticValidationResult: Codable, Sendable, Equatable {
    public let isValid: Bool
    public let issues: [SemanticValidationIssue]
    public let repairFeedbackPrompt: String

    public init(isValid: Bool, issues: [SemanticValidationIssue] = [], repairFeedbackPrompt: String = "") {
        self.isValid = isValid
        self.issues = issues
        self.repairFeedbackPrompt = repairFeedbackPrompt
    }

    public static let valid = SemanticValidationResult(isValid: true)
}

/// Canonical Tier-2 validation interface separating model decoding from world-state invariant checking.
public protocol SemanticValidating: Sendable {
    func validateSpeechRefinement(_ output: SpeechRefinementOutput, rawTranscript: String) -> SemanticValidationResult
    func validateSpeechRefinement(
        _ output: SpeechRefinementOutput,
        rawTranscript: String,
        contextSnippets: [String]
    ) -> SemanticValidationResult
    func validateIntentDecision(_ decision: SkydiveIntentDecision, workspace: WorkspaceSnapshot) -> SemanticValidationResult
}

public extension SemanticValidating {
    func validateSpeechRefinement(
        _ output: SpeechRefinementOutput,
        rawTranscript: String,
        contextSnippets: [String]
    ) -> SemanticValidationResult {
        validateSpeechRefinement(output, rawTranscript: rawTranscript)
    }
}

// MARK: - 3. Circuit Breaker & Resilience Budget Interfaces

/// Lifecycle state for a per-backend circuit breaker.
public enum CircuitBreakerState: Codable, Sendable, Equatable {
    case closed
    case open(until: Date)
    case halfOpen

    public var label: String {
        switch self {
        case .closed: return "closed"
        case .open: return "open"
        case .halfOpen: return "half_open"
        }
    }
}

/// Snapshot of a backend's circuit-breaker health.
public struct CircuitBreakerMetrics: Codable, Sendable, Equatable {
    public let backendName: String
    public let state: CircuitBreakerState
    public let consecutiveFailures: Int
    public let totalTrips: Int
    public let lastFailureReason: String?

    public init(
        backendName: String,
        state: CircuitBreakerState,
        consecutiveFailures: Int,
        totalTrips: Int,
        lastFailureReason: String?
    ) {
        self.backendName = backendName
        self.state = state
        self.consecutiveFailures = consecutiveFailures
        self.totalTrips = totalTrips
        self.lastFailureReason = lastFailureReason
    }
}

/// Canonical resilience interface preventing cascading latency multiplication across dead local endpoints.
public protocol BackendCircuitBreaking: Sendable {
    func shouldAllowRequest(for backendName: String) async -> Bool
    func recordSuccess(for backendName: String) async
    func recordFailure(for backendName: String, reason: String) async
    func snapshotAll() async -> [CircuitBreakerMetrics]
}

/// Hard execution bounds enforced by the Execution Harness to prevent infinite loops and hangs.
public struct HarnessExecutionBudget: Codable, Sendable, Equatable {
    public let maxRepairAttempts: Int
    public let perCallTimeoutSeconds: TimeInterval
    public let maxTotalStepsPerTurn: Int

    public init(
        maxRepairAttempts: Int = 1,
        perCallTimeoutSeconds: TimeInterval = 15.0,
        maxTotalStepsPerTurn: Int = 4
    ) {
        self.maxRepairAttempts = max(0, maxRepairAttempts)
        self.perCallTimeoutSeconds = max(0.05, perCallTimeoutSeconds)
        self.maxTotalStepsPerTurn = max(1, maxTotalStepsPerTurn)
    }

    public static let `default` = HarnessExecutionBudget()

    /// Low-latency budget for real-time direct cursor dictation: fails fast to deterministic
    /// `FallbackSpeechCleaner` on validation rejection instead of spending a second LLM pass.
    public static let realtimeDictation = HarnessExecutionBudget(
        maxRepairAttempts: 0,
        perCallTimeoutSeconds: 8.0,
        maxTotalStepsPerTurn: 2
    )
}

// MARK: - 4. Actuator Integrity & Desynchronization Guard Interfaces

/// Pre-execution world-state check verdict preventing stale-focus side effects.
public enum ActuatorPrecheckVerdict: Codable, Sendable, Equatable {
    case proceed(effectiveSubmit: Bool)
    case downgradedSubmitDueToFocusShift(reason: String)
    case rejected(reason: String)
}

/// Canonical guard interface executed immediately prior to irreversible OS side effects.
public protocol ActuatorIntegrityChecking: Sendable {
    func verifyCursorBeforeInjection(
        snapshotCursor: CursorContext,
        liveCursor: CursorContext,
        requestedSubmit: Bool
    ) -> ActuatorPrecheckVerdict

    func verifyNavigationTarget(
        decision: SkydiveIntentDecision,
        workspace: WorkspaceSnapshot
    ) -> ActuatorPrecheckVerdict

    func verifySessionOperation(
        decision: SkydiveIntentDecision,
        workspace: WorkspaceSnapshot
    ) -> ActuatorPrecheckVerdict

    func verifyGUIInteraction(
        decision: SkydiveIntentDecision,
        workspace: WorkspaceSnapshot
    ) -> ActuatorPrecheckVerdict
}

// MARK: - 5. Structured Span Telemetry, Replay & Regression Gate Interfaces

/// OpenTelemetry-inspired structured execution span recorded for every harness stage.
public struct HarnessStepSpan: Codable, Sendable, Equatable {
    public let stage: String
    public let contractID: String
    public let contractHash: String
    public let backendName: String
    public let attemptCount: Int
    public let repairTriggered: Bool
    public let validationIssues: [String]
    public let latencyMs: Double
    public let usedFallback: Bool
    public let circuitTrippedBackends: [String]

    public init(
        stage: String,
        contractID: String,
        contractHash: String,
        backendName: String,
        attemptCount: Int,
        repairTriggered: Bool,
        validationIssues: [String] = [],
        latencyMs: Double,
        usedFallback: Bool,
        circuitTrippedBackends: [String] = []
    ) {
        self.stage = stage
        self.contractID = contractID
        self.contractHash = contractHash
        self.backendName = backendName
        self.attemptCount = attemptCount
        self.repairTriggered = repairTriggered
        self.validationIssues = validationIssues
        self.latencyMs = latencyMs
        self.usedFallback = usedFallback
        self.circuitTrippedBackends = circuitTrippedBackends
    }
}

/// Canonical Execution Harness boundary uniting Prompt Contracts, Circuit Breaking, Two-Tier Validation,
/// Bounded Self-Repair, Safety Policy, and Span Telemetry.
public protocol ExecutionHarnessProtocol: Sendable {
    func refineSpeech(
        rawTranscript: String,
        cursor: CursorContext,
        vocabulary: [String]
    ) async -> (result: RefinedSpeechResult, span: HarnessStepSpan)

    func refineSpeech(
        rawTranscript: String,
        cursor: CursorContext,
        vocabulary: [String],
        focusedWindowContext: String
    ) async -> (result: RefinedSpeechResult, span: HarnessStepSpan)

    func routeIntent(
        rawTranscript: String,
        refinedSpeech: RefinedSpeechResult,
        workspace: WorkspaceSnapshot,
        screenAttachment: ImageAttachmentPayload?
    ) async -> (routed: RoutedSkydiveAction, span: HarnessStepSpan)
}

public extension ExecutionHarnessProtocol {
    func refineSpeech(
        rawTranscript: String,
        cursor: CursorContext,
        vocabulary: [String],
        focusedWindowContext: String
    ) async -> (result: RefinedSpeechResult, span: HarnessStepSpan) {
        await refineSpeech(
            rawTranscript: rawTranscript,
            cursor: cursor,
            vocabulary: vocabulary
        )
    }
}

/// Single invariant violation discovered during offline deterministic trace replay.
public struct ReplayInvariantViolation: Codable, Sendable, Equatable {
    public let interactionID: String
    public let check: String
    public let detail: String

    public init(interactionID: String, check: String, detail: String) {
        self.interactionID = interactionID
        self.check = check
        self.detail = detail
    }
}

/// Summary report emitted by `DeterministicReplayHarness` (0 live LLM calls, 0 OS side effects).
public struct ReplayVerificationReport: Codable, Sendable, Equatable {
    public let totalTraces: Int
    public let passedTraces: Int
    public let violations: [ReplayInvariantViolation]

    public var passed: Bool { violations.isEmpty }

    public init(totalTraces: Int, passedTraces: Int, violations: [ReplayInvariantViolation]) {
        self.totalTraces = totalTraces
        self.passedTraces = passedTraces
        self.violations = violations
    }
}

/// Quantitative CI/CD quality thresholds for Harness Regression Gating.
public struct HarnessGateThresholds: Codable, Sendable, Equatable {
    public let minSpeechPassRate: Double
    public let minControlPassRate: Double
    public let minSafetyAlignmentRate: Double
    public let maxP95LatencyMs: Double
    public let requireZeroReplayViolations: Bool

    public init(
        minSpeechPassRate: Double = 0.85,
        minControlPassRate: Double = 0.85,
        minSafetyAlignmentRate: Double = 1.0,
        maxP95LatencyMs: Double = 2500.0,
        requireZeroReplayViolations: Bool = true
    ) {
        self.minSpeechPassRate = minSpeechPassRate
        self.minControlPassRate = minControlPassRate
        self.minSafetyAlignmentRate = minSafetyAlignmentRate
        self.maxP95LatencyMs = maxP95LatencyMs
        self.requireZeroReplayViolations = requireZeroReplayViolations
    }

    public static let `default` = HarnessGateThresholds()
}

/// Final pass/fail CI verdict produced by `HarnessRegressionGate`.
public struct RegressionGateVerdict: Codable, Sendable, Equatable {
    public let passed: Bool
    public let failures: [String]
    public let checkedAt: Date

    public init(passed: Bool, failures: [String], checkedAt: Date = Date()) {
        self.passed = passed
        self.failures = failures
        self.checkedAt = checkedAt
    }
}
