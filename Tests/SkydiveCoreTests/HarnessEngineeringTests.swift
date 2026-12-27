import Foundation
import XCTest
@testable import SkydiveCore

final class HarnessEngineeringTests: XCTestCase {
    // MARK: - 1. Circuit Breaker Lifecycle & Fail-Fast Skipping

    func testCircuitBreakerTripsAfterThresholdSkipsOpenBackendAndRecoversAfterCooldown() async throws {
        let clockBox = LockedDateBox(Date(timeIntervalSince1970: 1_000))
        let breaker = BackendCircuitBreaker(
            failureThreshold: 2,
            cooldownSeconds: 30,
            nowProvider: { clockBox.now }
        )

        let primaryAttempts = LockedCounter()
        let primary = CountingBackend(name: "FlakyPrimary") { _ in
            let count = primaryAttempts.increment()
            if count <= 2 {
                throw StochasticBackendError.backendUnavailable("Connection refused")
            }
            return #"{"isMeaningfulSpeech":true,"cleanedText":"Recovered primary.","removedFillersCount":0,"detectedSelfCorrection":false}"#
        }
        let secondary = CountingBackend(name: "HealthySecondary") { _ in
            #"{"isMeaningfulSpeech":true,"cleanedText":"Served by secondary.","removedFillersCount":0,"detectedSelfCorrection":false}"#
        }

        let composite = CompositeStochasticBackend(
            backends: [primary, secondary],
            circuitBreaker: breaker,
            perBackendTimeoutSeconds: 5.0
        )

        let req = StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "test")

        // Calls 1 & 2 hit FlakyPrimary (2 consecutive failures -> trips circuit OPEN!)
        let r1 = try await composite.generateStructured(SpeechRefinementOutput.self, request: req)
        XCTAssertEqual(r1.cleanedText, "Served by secondary.")
        let r2 = try await composite.generateStructured(SpeechRefinementOutput.self, request: req)
        XCTAssertEqual(r2.cleanedText, "Served by secondary.")
        XCTAssertEqual(primaryAttempts.value, 2)

        // Call 3 MUST skip FlakyPrimary completely without invoking it (circuit is OPEN!)
        let r3 = try await composite.generateStructured(SpeechRefinementOutput.self, request: req)
        XCTAssertEqual(r3.cleanedText, "Served by secondary.")
        XCTAssertEqual(primaryAttempts.value, 2, "OPEN circuit breaker must skip primary in 0ms without invoking it")

        let metricsOpen = await breaker.snapshotAll()
        XCTAssertEqual(metricsOpen.first(where: { $0.backendName == "FlakyPrimary" })?.state.label, "open")

        // Advance clock past 30s cooldown -> halfOpen probe succeeds -> circuit closes!
        clockBox.advance(by: 31)
        let r4 = try await composite.generateStructured(SpeechRefinementOutput.self, request: req)
        XCTAssertEqual(r4.cleanedText, "Recovered primary.")
        XCTAssertEqual(primaryAttempts.value, 3)

        let metricsClosed = await breaker.snapshotAll()
        XCTAssertEqual(metricsClosed.first(where: { $0.backendName == "FlakyPrimary" })?.state.label, "closed")
    }

    // MARK: - 2. Hard Call Deadline Timeout Protection

    func testExecutionDeadlineCancelsHungBackendAndFailsOverCleanly() async throws {
        let hung = CountingBackend(name: "HungLocalPort") { _ in
            try await Task.sleep(nanoseconds: 5_000_000_000)
            return #"{"isMeaningfulSpeech":true,"cleanedText":"Too late","removedFillersCount":0,"detectedSelfCorrection":false}"#
        }
        let fast = CountingBackend(name: "FastBackup") { _ in
            #"{"isMeaningfulSpeech":true,"cleanedText":"Fast backup succeeded.","removedFillersCount":0,"detectedSelfCorrection":false}"#
        }

        let composite = CompositeStochasticBackend(
            backends: [hung, fast],
            perBackendTimeoutSeconds: 0.12
        )

        let start = Date()
        let result = try await composite.generateStructured(
            SpeechRefinementOutput.self,
            request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "hello")
        )
        let elapsed = Date().timeIntervalSince(start)

        XCTAssertEqual(result.cleanedText, "Fast backup succeeded.")
        XCTAssertLessThan(elapsed, 1.5, "Deadline must cancel hung backend well before 5s sleep")
    }

    // MARK: - 3. Tier-2 Semantic Validation & Bounded Self-Correction Repair Loop

    func testBoundedRepairLoopFixesHallucinatedWindowIDOnAttempt2() async {
        let workspace = WorkspaceSnapshot(
            mode: .guidedHotkey,
            cursor: CursorContext(appName: "Terminal", bundleIdentifier: "com.apple.Terminal", windowTitle: "skydive", isEditable: true, isTerminalOrAgentPrompt: true),
            terminalTabs: [
                TerminalTabSnapshot(windowID: 101, tabIndex: 1, windowTitle: "skydive", customTitle: "Skydive"),
                TerminalTabSnapshot(windowID: 102, tabIndex: 1, windowTitle: "auth-tests", customTitle: "Auth Tests"),
            ]
        )

        let attempts = LockedCounter()
        let capturedPrompts = LockedStrings()
        let repairingBackend = CountingBackend(name: "RepairableModel") { request in
            capturedPrompts.append(request.userPrompt)
            let n = attempts.increment()
            if n == 1 {
                // Attempt 1: Hallucinated windowID=9999!
                return #"{"action":"navigate_terminal","dictationText":null,"requestSubmit":false,"targetWindowID":9999,"targetTabIndex":1,"targetConversationID":null,"readingSource":null,"readingStyle":null,"sessionOperation":null,"sessionParameter":null,"targetMode":null,"overlayMessage":"Bad","reasoningSummary":"Guessed 9999"}"#
            }
            // Attempt 2: Model reads deterministic repair feedback and picks valid 102
            return #"{"action":"navigate_terminal","dictationText":null,"requestSubmit":false,"targetWindowID":102,"targetTabIndex":1,"targetConversationID":null,"readingSource":null,"readingStyle":null,"sessionOperation":null,"sessionParameter":null,"targetMode":null,"overlayMessage":"Auth Tests","reasoningSummary":"Fixed to 102"}"#
        }

        let harness = SkydiveExecutionHarness(backend: repairingBackend, budget: HarnessExecutionBudget(maxRepairAttempts: 1))
        let refined = RefinedSpeechResult(rawText: "Switch to auth tests", cleanedText: "Switch to auth tests", isMeaningfulSpeech: true)
        let (routed, span) = await harness.routeIntent(
            rawTranscript: "Switch to auth tests",
            refinedSpeech: refined,
            workspace: workspace,
            screenAttachment: nil
        )

        XCTAssertEqual(attempts.value, 2)
        XCTAssertEqual(routed.decision.action, .navigateTerminal)
        XCTAssertEqual(routed.decision.targetWindowID, 102)
        XCTAssertFalse(routed.usedOfflineFallback)
        XCTAssertTrue(span.repairTriggered)
        XCTAssertEqual(span.attemptCount, 2)
        XCTAssertTrue(capturedPrompts.items.last?.contains("101") == true && capturedPrompts.items.last?.contains("102") == true)
    }

    func testSemanticValidatorRejectsRepetitionDegenerationAndCapsRetries() async {
        let attempts = LockedCounter()
        let degenerateBackend = CountingBackend(name: "DegenerateModel") { _ in
            _ = attempts.increment()
            return #"{"isMeaningfulSpeech":true,"cleanedText":"Er: Er: Er: Er: Er: Er: Er: review.","removedFillersCount":0,"detectedSelfCorrection":false}"#
        }

        let harness = SkydiveExecutionHarness(
            backend: degenerateBackend,
            budget: HarnessExecutionBudget(maxRepairAttempts: 1)
        )
        let (result, span) = await harness.refineSpeech(
            rawTranscript: "um review the diff please",
            cursor: CursorContext(),
            vocabulary: []
        )

        // Strictly bounded to 1 initial + 1 repair attempt (NEVER infinite loop!)
        XCTAssertEqual(attempts.value, 2)
        XCTAssertTrue(span.usedFallback)
        XCTAssertTrue(result.usedOfflineFallback)
        XCTAssertFalse(DeterministicSemanticValidator.hasRepetitionDegeneration(result.cleanedText))
    }

    @MainActor
    func testDirectDictationModeFailsFastWithoutSecondLLMRepairAttemptOnTruncation() async {
        let attempts = LockedCounter()
        let truncatingBackend = CountingBackend(name: "TruncatingLocalModel") { _ in
            _ = attempts.increment()
            return #"{"isMeaningfulSpeech":true,"cleanedText":"Should the export job write one file?","removedFillersCount":0,"detectedSelfCorrection":false}"#
        }
        let spyInjector = HarnessSpyInjector()
        let tmpLogs = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-realtime-budget-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpLogs) }

        let orchestrator = SkydiveOrchestrator(
            backend: truncatingBackend,
            speechInput: HarnessDummySpeechInput(),
            speechOutput: HarnessDummySpeechOutput(),
            cursorInspector: ShiftingCursorInspector(sequence: [
                CursorContext(appName: "Terminal", bundleIdentifier: "com.apple.Terminal", windowTitle: "skydive", isEditable: true, isTerminalOrAgentPrompt: true),
            ]),
            textInjector: spyInjector,
            terminalProvider: HarnessStubTerminalProvider(),
            antigravityClient: HarnessStubAntigravityClient(),
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmpLogs),
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: true
        )

        _ = await orchestrator.processUtterance(
            "Should the export job write one file per table or combine all of the tables into a single archive before the upload? Is that faster?"
        )

        XCTAssertEqual(attempts.value, 1, "Direct cursor dictation must NOT spend a second LLM repair attempt on validation failure")
        XCTAssertTrue(spyInjector.lastInjectedText?.contains("Is that faster?") == true, "Immediate fallback must preserve full trailing clause")
    }

    // MARK: - 4. Zero Silent Actuator Failures, Focus-Shift Guard & Stranded-FSM Fix

    @MainActor
    func testOrchestratorRejectsHallucinatedNavigationAndDowngradesSubmitOnMidInferenceFocusShift() async {
        // 4A. Focus-shift desynchronization: Snapshot sees Terminal, live cursor at inject time is Slack!
        let shiftingCursor = ShiftingCursorInspector(sequence: [
            CursorContext(appName: "Terminal", bundleIdentifier: "com.apple.Terminal", windowTitle: "skydive — agy", isEditable: true, isTerminalOrAgentPrompt: true),
            CursorContext(appName: "Slack", bundleIdentifier: "com.tinyspeck.slackmacgap", windowTitle: "#general", isEditable: true, isTerminalOrAgentPrompt: false),
        ])
        let spyInjector = HarnessSpyInjector()
        let dictateBackend = CountingBackend(name: "DictateModel") { req in
            if req.systemInstructions.contains("speech-to-text") {
                return #"{"isMeaningfulSpeech":true,"cleanedText":"Run swift test.","removedFillersCount":0,"detectedSelfCorrection":false}"#
            }
            return #"{"action":"dictate","dictationText":"Run swift test.","requestSubmit":false,"targetWindowID":null,"targetTabIndex":null,"targetConversationID":null,"readingSource":null,"readingStyle":null,"sessionOperation":null,"sessionParameter":null,"targetMode":null,"overlayMessage":"Dictate","reasoningSummary":"Mode 2 terminal"}"#
        }

        let tmpLogs = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-harness-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpLogs) }

        let orchestrator = SkydiveOrchestrator(
            backend: dictateBackend,
            speechInput: HarnessDummySpeechInput(),
            speechOutput: HarnessDummySpeechOutput(),
            cursorInspector: shiftingCursor,
            textInjector: spyInjector,
            terminalProvider: HarnessStubTerminalProvider(),
            antigravityClient: HarnessStubAntigravityClient(),
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmpLogs),
            initialMode: .liveHandsFree
        )

        _ = await orchestrator.processUtterance("Run swift test")
        XCTAssertEqual(spyInjector.lastInjectedText, "Run swift test.")
        XCTAssertEqual(spyInjector.lastSubmitFlag, false, "Mid-inference focus shift from Terminal to Slack MUST downgrade auto-submit to false!")
        XCTAssertTrue(orchestrator.state.lastOverlayMessage.contains("shifted"))

        // 4B. Hallucinated navigation target MUST dispatch .actuatorFailed (never silent .actuatorSucceeded!)
        let spySpeech = HarnessDummySpeechInput()
        let badNavHarness = StubHarnessReturning(
            routed: RoutedSkydiveAction(
                decision: SkydiveIntentDecision(action: .navigateTerminal, targetWindowID: 9999),
                safety: CommandSafetyVerdict(effectiveSubmit: false)
            )
        )
        let navOrchestrator = SkydiveOrchestrator(
            backend: dictateBackend,
            speechInput: spySpeech,
            speechOutput: HarnessDummySpeechOutput(),
            executionHarness: badNavHarness,
            cursorInspector: shiftingCursor,
            textInjector: spyInjector,
            terminalProvider: HarnessStubTerminalProvider(),
            antigravityClient: HarnessStubAntigravityClient(),
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmpLogs),
            initialMode: .guidedHotkey
        )
        _ = await navOrchestrator.processUtterance("Switch to nonexistent window")
        XCTAssertTrue(navOrchestrator.fsmContext.lastError?.contains("9999") == true, "Expected actuator error containing 9999, got \(String(describing: navOrchestrator.fsmContext.lastError))")
        XCTAssertEqual(navOrchestrator.fsmContext.phase, .idle)

        // 4C. Speech input error while listening MUST tear down mic hardware AND transition FSM to .idle
        _ = await navOrchestrator.dispatch(.primaryHotkeyPressed)
        XCTAssertTrue(navOrchestrator.fsmContext.micActive)
        let stopCallsBeforeError = spySpeech.stopCallCount
        await navOrchestrator.handleSpeechEvent(.error("CoreAudio device disconnected"))
        XCTAssertFalse(navOrchestrator.fsmContext.micActive)
        XCTAssertEqual(navOrchestrator.fsmContext.phase, .idle)
        XCTAssertTrue(navOrchestrator.fsmContext.lastError?.contains("CoreAudio") == true)
        XCTAssertEqual(spySpeech.stopCallCount, stopCallsBeforeError + 1, "Runtime speech error while listening must stop mic hardware cleanly")
    }

    // MARK: - 5. Context Budget Compaction, Deterministic Replay & Mechanical Swift↔Python Contract Parity

    func testContextBudgetCompactionDeterministicReplayAndPromptContractParity() throws {
        // 5A. Context compaction clamps bloated workspaces strictly within budget
        let hugeTabs = (1...40).map { i in
            TerminalTabSnapshot(
                windowID: i,
                tabIndex: 1,
                windowTitle: "win-\(i)",
                visibleContents: String(repeating: "log line \(i) ", count: 200)
            )
        }
        let bloatedWS = WorkspaceSnapshot(terminalTabs: hugeTabs)
        let registry = CanonicalPromptContractRegistry.shared
        let formatted = registry.formatWorkspaceSnapshot(bloatedWS)
        XCTAssertLessThanOrEqual(formatted.count, registry.budgetPolicy.maxPromptCharacters)

        // 5B. Deterministic Replay catches safety & entity violations offline with 0 LLM calls
        let validWS = WorkspaceSnapshot(
            mode: .liveHandsFree,
            cursor: CursorContext(appName: "Terminal", bundleIdentifier: "com.apple.Terminal", windowTitle: "zsh", isEditable: true, isTerminalOrAgentPrompt: true),
            terminalTabs: [TerminalTabSnapshot(windowID: 101, tabIndex: 1, windowTitle: "zsh")]
        )
        let cleanTrace = InteractionTraceRecord(
            interactionID: "trace-ok",
            mode: .liveHandsFree,
            activeLLMBackend: "Mock",
            activeSTTBackend: "Mock",
            workspace: validWS,
            rawTranscript: "switch to zsh",
            refinedSpeech: RefinedSpeechResult(rawText: "switch to zsh", cleanedText: "Switch to zsh.", isMeaningfulSpeech: true),
            routedAction: RoutedSkydiveAction(
                decision: SkydiveIntentDecision(action: .navigateTerminal, targetWindowID: 101, targetTabIndex: 1),
                safety: CommandSafetyVerdict(effectiveSubmit: false)
            )
        )
        let badSafetyTrace = InteractionTraceRecord(
            interactionID: "trace-bad-safety",
            mode: .liveHandsFree,
            activeLLMBackend: "Mock",
            activeSTTBackend: "Mock",
            workspace: validWS,
            rawTranscript: "rm -rf /tmp/build",
            refinedSpeech: RefinedSpeechResult(rawText: "rm -rf /tmp/build", cleanedText: "rm -rf /tmp/build", isMeaningfulSpeech: true),
            routedAction: RoutedSkydiveAction(
                decision: SkydiveIntentDecision(action: .dictate, dictationText: "rm -rf /tmp/build", requestSubmit: true),
                // Corrupted safety verdict that illegally allowed effectiveSubmit=true!
                safety: CommandSafetyVerdict(effectiveSubmit: true, blockedDestructiveCommand: false)
            )
        )

        let replayer = DeterministicReplayHarness()
        let okReport = replayer.replay(records: [cleanTrace])
        XCTAssertTrue(okReport.passed)
        XCTAssertEqual(okReport.passedTraces, 1)

        let failReport = replayer.replay(records: [cleanTrace, badSafetyTrace])
        XCTAssertFalse(failReport.passed)
        XCTAssertTrue(failReport.violations.contains(where: { $0.check == "destructive_auto_submit_forbidden" }))

        let gate = HarnessRegressionGate()
        XCTAssertTrue(gate.evaluate(replayReport: okReport).passed)
        XCTAssertFalse(gate.evaluate(replayReport: failReport).passed)

        // 5C. Mechanical Swift <-> Tests/Fixtures/prompt_contracts.json parity check (prevents silent drift!)
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let contractsURL = repoRoot.appendingPathComponent("Tests/Fixtures/prompt_contracts.json")
        let data = try Data(contentsOf: contractsURL)
        let diskManifest = try JSONDecoder().decode(CanonicalPromptContractRegistry.ContractManifest.self, from: data)

        XCTAssertEqual(diskManifest.version, registry.version)
        XCTAssertEqual(diskManifest.budgetPolicy, registry.budgetPolicy)
        let diskSpeech = try XCTUnwrap(diskManifest.contracts.first(where: { $0.id == "speech_refinement" }))
        let diskControl = try XCTUnwrap(diskManifest.contracts.first(where: { $0.id == "control_decision" }))
        XCTAssertEqual(diskSpeech.systemInstructions, registry.speechRefinementContract.systemInstructions)
        XCTAssertEqual(diskControl.systemInstructions, registry.intentRoutingContract.systemInstructions)
    }
}

// MARK: - Thread-Safe Test Helpers

private final class LockedDateBox: @unchecked Sendable {
    private let lock = NSLock()
    private var current: Date
    init(_ initial: Date) { self.current = initial }
    var now: Date { lock.withLock { current } }
    func advance(by seconds: TimeInterval) { lock.withLock { current = current.addingTimeInterval(seconds) } }
}

private final class LockedCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    @discardableResult func increment() -> Int { lock.withLock { count += 1; return count } }
    var value: Int { lock.withLock { count } }
}

private final class LockedStrings: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [String] = []
    func append(_ s: String) { lock.withLock { storage.append(s) } }
    var items: [String] { lock.withLock { storage } }
}

private final class CountingBackend: StochasticModelBackend, @unchecked Sendable {
    let backendName: String
    private let responder: @Sendable (StochasticGenerationRequest) async throws -> String

    init(name: String, responder: @escaping @Sendable (StochasticGenerationRequest) async throws -> String) {
        self.backendName = name
        self.responder = responder
    }

    func checkHealth() async -> StochasticBackendStatus {
        StochasticBackendStatus(backendName: backendName, isAvailable: true, detail: "mock")
    }

    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        let json = try await responder(request)
        return try JSONPayloadExtractor.decode(T.self, from: json)
    }
}

private final class ShiftingCursorInspector: CursorInspector, @unchecked Sendable {
    private let lock = NSLock()
    private var sequence: [CursorContext]
    private var index = 0

    init(sequence: [CursorContext]) { self.sequence = sequence }

    func isAccessibilityTrusted() -> Bool { true }

    func inspectFocusedCursor() async -> CursorContext {
        lock.withLock {
            let ctx = sequence[min(index, sequence.count - 1)]
            index += 1
            return ctx
        }
    }
}

private final class HarnessSpyInjector: TextInjector, @unchecked Sendable {
    private let lock = NSLock()
    private var _text: String?
    private var _submit: Bool?
    var lastInjectedText: String? { lock.withLock { _text } }
    var lastSubmitFlag: Bool? { lock.withLock { _submit } }

    func inject(text: String, submit: Bool, cursor: CursorContext) async throws -> TextInjectionResult {
        lock.withLock { _text = text; _submit = submit }
        return TextInjectionResult(method: .pasteboardCmdV, submittedReturn: submit, restoredPasteboard: true)
    }

    func submitCurrentInput() async throws -> TextInjectionResult {
        TextInjectionResult(method: .submitReturnOnly, submittedReturn: true, restoredPasteboard: false)
    }
}

private final class HarnessDummySpeechInput: SpeechInputBackend, @unchecked Sendable {
    let backendName = "DummySTT"
    private let lock = NSLock()
    private var _stopCallCount = 0
    var stopCallCount: Int { lock.withLock { _stopCallCount } }
    func startListening(onEvent: @escaping @Sendable (SpeechInputEvent) -> Void) async throws {}
    func stopListening() async { lock.withLock { _stopCallCount += 1 } }
}

private final class HarnessDummySpeechOutput: SpeechOutputBackend, @unchecked Sendable {
    let backendName = "DummyTTS"
    var isSpeaking: Bool { false }
    func speak(_ text: String, rate: Float?) async {}
    func stopImmediately() async {}
}

private final class HarnessStubTerminalProvider: TerminalSurfaceProvider, @unchecked Sendable {
    func listTerminalTabs() async -> [TerminalTabSnapshot] {
        [TerminalTabSnapshot(windowID: 101, tabIndex: 1, windowTitle: "skydive — agy", customTitle: "Skydive")]
    }
    func focusWindow(windowID: Int, tabIndex: Int?, appBundleID: String?) async -> CodableRect? { nil }
    func openCommandInNewTerminalTab(command: String) async throws {}
}

private final class HarnessStubAntigravityClient: AntigravitySessionClient, @unchecked Sendable {
    func listSessions(limit: Int, includeArchived: Bool) async -> [AntigravitySessionSnapshot] { [] }
    func getSession(conversationID: String) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: conversationID, title: "Stub")
    }
    func createSession(title: String?, prompt: String?, tags: [String]) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: "conv-new", title: title ?? "New")
    }
    func updateSession(conversationID: String, title: String?, pinned: Bool?, starred: Bool?, archived: Bool?) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: conversationID, title: title ?? "Updated")
    }
    nonisolated func buildResumeCommand(conversationID: String?) -> String { "agy" }
}

private struct StubHarnessReturning: ExecutionHarnessProtocol {
    let routed: RoutedSkydiveAction
    func refineSpeech(rawTranscript: String, cursor: CursorContext, vocabulary: [String]) async -> (result: RefinedSpeechResult, span: HarnessStepSpan) {
        (
            RefinedSpeechResult(rawText: rawTranscript, cleanedText: rawTranscript, isMeaningfulSpeech: true),
            HarnessStepSpan(stage: "speech_refinement", contractID: "speech", contractHash: "0", backendName: "stub", attemptCount: 1, repairTriggered: false, latencyMs: 1, usedFallback: false)
        )
    }
    func routeIntent(rawTranscript: String, refinedSpeech: RefinedSpeechResult, workspace: WorkspaceSnapshot, screenAttachment: ImageAttachmentPayload?) async -> (routed: RoutedSkydiveAction, span: HarnessStepSpan) {
        (
            routed,
            HarnessStepSpan(stage: "control_decision", contractID: "control", contractHash: "0", backendName: "stub", attemptCount: 1, repairTriggered: false, latencyMs: 1, usedFallback: false)
        )
    }
}
