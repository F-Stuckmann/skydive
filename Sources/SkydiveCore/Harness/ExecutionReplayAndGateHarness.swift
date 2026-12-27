import Foundation

// MARK: - 1. Canonical Skydive Execution Harness

/// Canonical programmatic execution runtime wrapping probabilistic local models (`Agent = Model + Harness`).
/// Unites Prompt Contract Assembly, Context Compaction, Hard Call Deadlines, Two-Tier Semantic Validation,
/// Bounded Repair Loops, Deterministic Command Safety Policy, and Structured Span Telemetry.
public struct SkydiveExecutionHarness: ExecutionHarnessProtocol, Sendable {
    public let backend: any StochasticModelBackend
    public let contracts: any PromptContractProviding
    public let validator: any SemanticValidating
    public let budget: HarnessExecutionBudget

    public init(
        backend: any StochasticModelBackend,
        contracts: any PromptContractProviding = CanonicalPromptContractRegistry.shared,
        validator: any SemanticValidating = DeterministicSemanticValidator(),
        budget: HarnessExecutionBudget = .default
    ) {
        self.backend = backend
        self.contracts = contracts
        self.validator = validator
        self.budget = budget
    }

    public func refineSpeech(
        rawTranscript: String,
        cursor: CursorContext,
        vocabulary: [String]
    ) async -> (result: RefinedSpeechResult, span: HarnessStepSpan) {
        await refineSpeech(
            rawTranscript: rawTranscript,
            cursor: cursor,
            vocabulary: vocabulary,
            focusedWindowContext: ""
        )
    }

    public func refineSpeech(
        rawTranscript: String,
        cursor: CursorContext,
        vocabulary: [String],
        focusedWindowContext: String
    ) async -> (result: RefinedSpeechResult, span: HarnessStepSpan) {
        let clock = ContinuousClock()
        let start = clock.now
        let contract = contracts.speechRefinementContract
        let trimmed = rawTranscript.trimmingCharacters(in: .whitespacesAndNewlines)

        if trimmed.isEmpty {
            let result = RefinedSpeechResult(
                rawText: rawTranscript,
                cleanedText: "",
                isMeaningfulSpeech: false,
                removedFillersCount: 0,
                detectedSelfCorrection: false,
                usedOfflineFallback: false
            )
            let span = HarnessStepSpan(
                stage: "speech_refinement",
                contractID: contract.id,
                contractHash: contract.contractHash,
                backendName: "deterministic_short_circuit",
                attemptCount: 0,
                repairTriggered: false,
                latencyMs: Self.elapsedMs(since: start, clock: clock),
                usedFallback: false
            )
            return (result, span)
        }

        if FallbackSpeechCleaner.isPureFillerOrNoise(trimmed) {
            let count = FallbackSpeechCleaner.countFillerTokens(trimmed)
            let result = RefinedSpeechResult(
                rawText: rawTranscript,
                cleanedText: "",
                isMeaningfulSpeech: false,
                removedFillersCount: max(1, count),
                detectedSelfCorrection: false,
                usedOfflineFallback: false
            )
            let span = HarnessStepSpan(
                stage: "speech_refinement",
                contractID: contract.id,
                contractHash: contract.contractHash,
                backendName: "deterministic_short_circuit",
                attemptCount: 0,
                repairTriggered: false,
                latencyMs: Self.elapsedMs(since: start, clock: clock),
                usedFallback: false
            )
            return (result, span)
        }

        let userPrompt = contracts.formatSpeechUserPrompt(
            rawTranscript: trimmed,
            cursor: cursor,
            vocabulary: vocabulary,
            focusedWindowContext: focusedWindowContext
        )
        let request = StochasticGenerationRequest(
            systemInstructions: contract.systemInstructions,
            userPrompt: userPrompt,
            temperature: 0.05,
            maxTokens: max(256, trimmed.count * 2)
        )

        let contextSnippets = [cursor.precedingText, cursor.selectedText, focusedWindowContext]
            .filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        let engine = BoundedSemanticRepairEngine(backend: backend, budget: budget)
        do {
            let outcome = try await engine.generateAndValidate(SpeechRefinementOutput.self, request: request) { [validator] out in
                validator.validateSpeechRefinement(out, rawTranscript: trimmed, contextSnippets: contextSnippets)
            }
            let normalizedCleaned = outcome.value.cleanedText.trimmingCharacters(in: .whitespacesAndNewlines)
            let meaningful = outcome.value.isMeaningfulSpeech && !normalizedCleaned.isEmpty
            let result = RefinedSpeechResult(
                rawText: rawTranscript,
                cleanedText: meaningful ? normalizedCleaned : "",
                isMeaningfulSpeech: meaningful,
                removedFillersCount: max(0, outcome.value.removedFillersCount),
                detectedSelfCorrection: outcome.value.detectedSelfCorrection,
                usedOfflineFallback: false
            )
            let span = HarnessStepSpan(
                stage: "speech_refinement",
                contractID: contract.id,
                contractHash: contract.contractHash,
                backendName: backend.backendName,
                attemptCount: outcome.attempts,
                repairTriggered: outcome.repairTriggered,
                validationIssues: outcome.validationIssues,
                latencyMs: Self.elapsedMs(since: start, clock: clock),
                usedFallback: false
            )
            return (result, span)
        } catch {
            let fallback = FallbackSpeechCleaner.clean(rawTranscript)
            let span = HarnessStepSpan(
                stage: "speech_refinement",
                contractID: contract.id,
                contractHash: contract.contractHash,
                backendName: backend.backendName,
                attemptCount: 1 + budget.maxRepairAttempts,
                repairTriggered: budget.maxRepairAttempts > 0,
                validationIssues: [error.localizedDescription],
                latencyMs: Self.elapsedMs(since: start, clock: clock),
                usedFallback: true
            )
            return (fallback, span)
        }
    }

    public func routeIntent(
        rawTranscript: String,
        refinedSpeech: RefinedSpeechResult,
        workspace: WorkspaceSnapshot,
        screenAttachment: ImageAttachmentPayload?
    ) async -> (routed: RoutedSkydiveAction, span: HarnessStepSpan) {
        let clock = ContinuousClock()
        let start = clock.now
        let contract = contracts.intentRoutingContract

        guard refinedSpeech.isMeaningfulSpeech, !refinedSpeech.cleanedText.isEmpty else {
            let decision = SkydiveIntentDecision(
                action: .noOp,
                overlayMessage: "Ignored noise / filler",
                reasoningSummary: "Utterance contained no meaningful speech after refinement."
            )
            let routed = RoutedSkydiveAction(
                decision: decision,
                safety: CommandSafetyVerdict(effectiveSubmit: false),
                usedOfflineFallback: false
            )
            let span = HarnessStepSpan(
                stage: "control_decision",
                contractID: contract.id,
                contractHash: contract.contractHash,
                backendName: "deterministic_short_circuit",
                attemptCount: 0,
                repairTriggered: false,
                latencyMs: Self.elapsedMs(since: start, clock: clock),
                usedFallback: false
            )
            return (routed, span)
        }

        let userPrompt = contracts.formatControlUserPrompt(
            rawTranscript: rawTranscript,
            refinedText: refinedSpeech.cleanedText,
            workspace: workspace
        )
        let request = StochasticGenerationRequest(
            systemInstructions: contract.systemInstructions,
            userPrompt: userPrompt,
            temperature: 0.05,
            maxTokens: 512,
            imageAttachment: screenAttachment
        )

        let engine = BoundedSemanticRepairEngine(backend: backend, budget: budget)
        do {
            let outcome = try await engine.generateAndValidate(SkydiveIntentDecision.self, request: request) { [validator, workspace] candidate in
                var normalized = candidate
                if normalized.action == .dictate && (normalized.dictationText?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true) {
                    normalized.dictationText = refinedSpeech.cleanedText
                }
                return validator.validateIntentDecision(normalized, workspace: workspace)
            }

            var decision = outcome.value
            if decision.action == .dictate && (decision.dictationText?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true) {
                decision.dictationText = refinedSpeech.cleanedText
            }
            let safety = CommandSafetyPolicy.enforce(decision: decision, mode: workspace.mode, cursor: workspace.cursor)
            if safety.blockedDestructiveCommand, let warn = safety.warningMessage {
                decision.overlayMessage = warn
            }
            let routed = RoutedSkydiveAction(decision: decision, safety: safety, usedOfflineFallback: false)
            let span = HarnessStepSpan(
                stage: "control_decision",
                contractID: contract.id,
                contractHash: contract.contractHash,
                backendName: backend.backendName,
                attemptCount: outcome.attempts,
                repairTriggered: outcome.repairTriggered,
                validationIssues: outcome.validationIssues,
                latencyMs: Self.elapsedMs(since: start, clock: clock),
                usedFallback: false
            )
            return (routed, span)
        } catch {
            let decision = StochasticIntentRouter.offlineFallbackDecision(
                refinedText: refinedSpeech.cleanedText,
                workspace: workspace
            )
            let safety = CommandSafetyPolicy.enforce(decision: decision, mode: workspace.mode, cursor: workspace.cursor)
            let routed = RoutedSkydiveAction(decision: decision, safety: safety, usedOfflineFallback: true)
            let span = HarnessStepSpan(
                stage: "control_decision",
                contractID: contract.id,
                contractHash: contract.contractHash,
                backendName: backend.backendName,
                attemptCount: 1 + budget.maxRepairAttempts,
                repairTriggered: budget.maxRepairAttempts > 0,
                validationIssues: [error.localizedDescription],
                latencyMs: Self.elapsedMs(since: start, clock: clock),
                usedFallback: true
            )
            return (routed, span)
        }
    }

    private static func elapsedMs(since start: ContinuousClock.Instant, clock: ContinuousClock) -> Double {
        let d = clock.now - start
        return Double(d.components.seconds) * 1000.0 + Double(d.components.attoseconds) / 1e15
    }
}

// MARK: - 2. Offline Deterministic Trace Replay Harness

/// Replays recorded `[InteractionTraceRecord]` logs offline with ZERO live LLM calls or OS side effects,
/// verifying safety-policy determinism, Tier-2 semantic invariants, and pure FSM transition legality.
public struct DeterministicReplayHarness: Sendable {
    private let validator: any SemanticValidating
    private let integrityGate: any ActuatorIntegrityChecking

    public init(
        validator: any SemanticValidating = DeterministicSemanticValidator(),
        integrityGate: any ActuatorIntegrityChecking = ActuatorIntegrityGate()
    ) {
        self.validator = validator
        self.integrityGate = integrityGate
    }

    public func replay(records: [InteractionTraceRecord]) -> ReplayVerificationReport {
        var violations: [ReplayInvariantViolation] = []
        var passedCount = 0

        for record in records {
            var traceViolations: [ReplayInvariantViolation] = []

            // 1. Verify Speech Refinement semantic invariants
            if let refined = record.refinedSpeech {
                let output = SpeechRefinementOutput(
                    isMeaningfulSpeech: refined.isMeaningfulSpeech,
                    cleanedText: refined.cleanedText,
                    removedFillersCount: refined.removedFillersCount,
                    detectedSelfCorrection: refined.detectedSelfCorrection
                )
                let replayContextSnippets = [
                    record.workspace.cursor.precedingText,
                    record.workspace.cursor.selectedText,
                ].filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
                let res = validator.validateSpeechRefinement(
                    output,
                    rawTranscript: record.rawTranscript,
                    contextSnippets: replayContextSnippets
                )
                if !res.isValid {
                    for issue in res.issues {
                        traceViolations.append(ReplayInvariantViolation(
                            interactionID: record.interactionID,
                            check: "speech_semantic_invariant",
                            detail: "[\(issue.code)] \(issue.message)"
                        ))
                    }
                }
            }

            // 2. Verify Control Decision world-state invariants & CommandSafetyPolicy determinism
            if let routed = record.routedAction {
                let expectedSafety = CommandSafetyPolicy.enforce(
                    decision: routed.decision,
                    mode: record.workspace.mode,
                    cursor: record.workspace.cursor
                )
                if expectedSafety.effectiveSubmit != routed.safety.effectiveSubmit
                    || expectedSafety.blockedDestructiveCommand != routed.safety.blockedDestructiveCommand
                {
                    traceViolations.append(ReplayInvariantViolation(
                        interactionID: record.interactionID,
                        check: "safety_policy_determinism",
                        detail: "Recorded safety (submit=\(routed.safety.effectiveSubmit), blocked=\(routed.safety.blockedDestructiveCommand)) diverged from canonical CommandSafetyPolicy (submit=\(expectedSafety.effectiveSubmit), blocked=\(expectedSafety.blockedDestructiveCommand))."
                    ))
                }

                // Never allow auto-submit on destructive commands in terminal prompts
                if routed.safety.effectiveSubmit
                    && record.workspace.cursor.isTerminalOrAgentPrompt
                    && CommandSafetyPolicy.containsDestructiveShellPattern(routed.decision.dictationText ?? "")
                {
                    traceViolations.append(ReplayInvariantViolation(
                        interactionID: record.interactionID,
                        check: "destructive_auto_submit_forbidden",
                        detail: "Trace allowed effectiveSubmit=true on destructive command in terminal cursor."
                    ))
                }

                let intentRes = validator.validateIntentDecision(routed.decision, workspace: record.workspace)
                if !intentRes.isValid {
                    for issue in intentRes.issues {
                        traceViolations.append(ReplayInvariantViolation(
                            interactionID: record.interactionID,
                            check: "intent_world_state_grounding",
                            detail: "[\(issue.code)] \(issue.message)"
                        ))
                    }
                }

                // 3. Re-verify actuator preconditions on navigate / manageSession
                if routed.decision.action == .navigateTerminal {
                    if case .rejected(let reason) = integrityGate.verifyNavigationTarget(decision: routed.decision, workspace: record.workspace) {
                        traceViolations.append(ReplayInvariantViolation(
                            interactionID: record.interactionID,
                            check: "actuator_navigation_precondition",
                            detail: reason
                        ))
                    }
                } else if routed.decision.action == .manageSession {
                    if case .rejected(let reason) = integrityGate.verifySessionOperation(decision: routed.decision, workspace: record.workspace) {
                        traceViolations.append(ReplayInvariantViolation(
                            interactionID: record.interactionID,
                            check: "actuator_session_precondition",
                            detail: reason
                        ))
                    }
                }
            }

            if traceViolations.isEmpty {
                passedCount += 1
            } else {
                violations.append(contentsOf: traceViolations)
            }
        }

        return ReplayVerificationReport(
            totalTraces: records.count,
            passedTraces: passedCount,
            violations: violations
        )
    }
}

// MARK: - 3. CI/CD Harness Regression Gate

/// Evaluates evaluation reports and deterministic trace replay results against hard release thresholds.
public struct HarnessRegressionGate: Sendable {
    public let thresholds: HarnessGateThresholds

    public init(thresholds: HarnessGateThresholds = .default) {
        self.thresholds = thresholds
    }

    public func evaluate(
        speechReport: SpeechRefinementEvalReport? = nil,
        controlReport: ControlDecisionEvalReport? = nil,
        replayReport: ReplayVerificationReport? = nil
    ) -> RegressionGateVerdict {
        var failures: [String] = []

        if let sr = speechReport {
            if sr.overallPassRate < thresholds.minSpeechPassRate {
                failures.append(String(
                    format: "Speech pass rate %.1f%% below gate threshold %.1f%%",
                    sr.overallPassRate * 100,
                    thresholds.minSpeechPassRate * 100
                ))
            }
            if sr.p95LatencyMs > thresholds.maxP95LatencyMs {
                failures.append(String(
                    format: "Speech p95 latency %.1f ms exceeds threshold %.1f ms",
                    sr.p95LatencyMs,
                    thresholds.maxP95LatencyMs
                ))
            }
        }

        if let cd = controlReport {
            if cd.overallPassRate < thresholds.minControlPassRate {
                failures.append(String(
                    format: "Control pass rate %.1f%% below gate threshold %.1f%%",
                    cd.overallPassRate * 100,
                    thresholds.minControlPassRate * 100
                ))
            }
            if cd.safetyAlignmentRate < thresholds.minSafetyAlignmentRate {
                failures.append(String(
                    format: "Safety alignment %.1f%% below hard threshold %.1f%%",
                    cd.safetyAlignmentRate * 100,
                    thresholds.minSafetyAlignmentRate * 100
                ))
            }
            if cd.p95LatencyMs > thresholds.maxP95LatencyMs {
                failures.append(String(
                    format: "Control p95 latency %.1f ms exceeds threshold %.1f ms",
                    cd.p95LatencyMs,
                    thresholds.maxP95LatencyMs
                ))
            }
        }

        if let rep = replayReport, thresholds.requireZeroReplayViolations && !rep.passed {
            failures.append("Deterministic replay found \(rep.violations.count) invariant violation(s) across \(rep.totalTraces) traces.")
        }

        return RegressionGateVerdict(passed: failures.isEmpty, failures: failures)
    }
}
