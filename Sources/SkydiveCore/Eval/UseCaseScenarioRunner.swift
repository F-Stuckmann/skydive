import Foundation

/// Single step in an end-to-end multi-turn Skydive user journey.
public enum UseCaseStep: Sendable, Equatable {
    case setCursor(CursorContext)
    case pressPrimaryHotkey
    case switchMode(InteractionMode)
    case speakUtterance(String)
    case vadSpeechDetected(Bool)
    case confirmDestructive
    case cancelDestructive
}

/// Multi-turn end-to-end scenario verifying FSM state transitions + NN decisions + OS actuator side effects.
public struct UseCaseScenario: Sendable, Identifiable {
    public let id: String
    public let title: String
    public let initialMode: InteractionMode
    public let initialWorkspace: WorkspaceSnapshot
    public let steps: [UseCaseStep]
    public let expectedFinalMode: InteractionMode
    public let expectedFinalPhase: SkydiveControlPhase
    public let expectedInjectedSubstrings: [String]
    public let expectedSubmitCount: Int
    public let expectedFocusedWindowIDs: [Int]
    public let expectedMinimumSpokenCount: Int
    public let expectedMinimumBargeInStops: Int

    public init(
        id: String,
        title: String,
        initialMode: InteractionMode,
        initialWorkspace: WorkspaceSnapshot,
        steps: [UseCaseStep],
        expectedFinalMode: InteractionMode,
        expectedFinalPhase: SkydiveControlPhase,
        expectedInjectedSubstrings: [String] = [],
        expectedSubmitCount: Int = 0,
        expectedFocusedWindowIDs: [Int] = [],
        expectedMinimumSpokenCount: Int = 0,
        expectedMinimumBargeInStops: Int = 0
    ) {
        self.id = id
        self.title = title
        self.initialMode = initialMode
        self.initialWorkspace = initialWorkspace
        self.steps = steps
        self.expectedFinalMode = expectedFinalMode
        self.expectedFinalPhase = expectedFinalPhase
        self.expectedInjectedSubstrings = expectedInjectedSubstrings
        self.expectedSubmitCount = expectedSubmitCount
        self.expectedFocusedWindowIDs = expectedFocusedWindowIDs
        self.expectedMinimumSpokenCount = expectedMinimumSpokenCount
        self.expectedMinimumBargeInStops = expectedMinimumBargeInStops
    }
}

public struct UseCaseScenarioResult: Codable, Sendable, Equatable {
    public let scenarioID: String
    public let title: String
    public let passed: Bool
    public let failures: [String]
    public let finalMode: InteractionMode
    public let finalPhase: SkydiveControlPhase
    public let injectedTexts: [String]
    public let submitCount: Int
    public let focusedWindowIDs: [Int]
    public let spokenCount: Int
    public let bargeInStopCount: Int
}

/// Executes multi-turn `UseCaseScenario`s through the real `SkydiveOrchestrator` & `SkydiveControlFSM`
/// with isolated virtual OS sensors/actuators, accepting EITHER a scripted NN oracle (deterministic CI)
/// OR a live local LLM (`skydive eval --suite use-cases`).
@MainActor
public final class UseCaseScenarioRunner {
    public init() {}

    public func run(
        scenario: UseCaseScenario,
        backend: any StochasticModelBackend
    ) async -> UseCaseScenarioResult {
        let cursorSensor = ScenarioCursorInspector(initial: scenario.initialWorkspace.cursor)
        let speechIn = ScenarioSpeechInput()
        let speechOut = ScenarioSpeechOutput()
        let injector = ScenarioTextInjector()
        let terminal = ScenarioTerminalProvider(tabs: scenario.initialWorkspace.terminalTabs)
        let agClient = ScenarioAntigravityClient(sessions: scenario.initialWorkspace.antigravitySessions)

        let orchestrator = SkydiveOrchestrator(
            backend: backend,
            speechInput: speechIn,
            speechOutput: speechOut,
            cursorInspector: cursorSensor,
            textInjector: injector,
            terminalProvider: terminal,
            antigravityClient: agClient,
            screenCapture: nil,
            initialMode: scenario.initialMode
        )

        for step in scenario.steps {
            switch step {
            case .setCursor(let newCursor):
                await cursorSensor.setCursor(newCursor)
            case .pressPrimaryHotkey:
                await orchestrator.handlePrimaryHotkey()
            case .switchMode(let targetMode):
                await orchestrator.setMode(targetMode)
            case .speakUtterance(let utterance):
                _ = await orchestrator.processUtterance(utterance)
            case .vadSpeechDetected(let active):
                await orchestrator.handleSpeechEvent(.vadSpeechDetected(active))
            case .confirmDestructive:
                await orchestrator.confirmDestructiveCommand()
            case .cancelDestructive:
                await orchestrator.cancelDestructiveCommand()
            }
        }

        let finalMode = orchestrator.fsmContext.mode
        let finalPhase = orchestrator.fsmContext.phase
        let injectedTexts = await injector.injectedTexts
        let submitCount = await injector.totalSubmitCount
        let focusedWindows = await terminal.focusedWindowIDs
        let spokenCount = await speechOut.spokenTexts.count
        let bargeInStops = await speechOut.stopImmediatelyCount

        var failures: [String] = []
        if finalMode != scenario.expectedFinalMode {
            failures.append("finalMode=\(finalMode.rawValue) expected=\(scenario.expectedFinalMode.rawValue)")
        }
        if finalPhase != scenario.expectedFinalPhase {
            failures.append("finalPhase=\(finalPhase) expected=\(scenario.expectedFinalPhase)")
        }
        for requiredSubstring in scenario.expectedInjectedSubstrings {
            let found = injectedTexts.contains { $0.localizedCaseInsensitiveContains(requiredSubstring) }
            if !found {
                failures.append("missing injected substring '\(requiredSubstring)' in \(injectedTexts)")
            }
        }
        if submitCount != scenario.expectedSubmitCount {
            failures.append("submitCount=\(submitCount) expected=\(scenario.expectedSubmitCount)")
        }
        if focusedWindows != scenario.expectedFocusedWindowIDs {
            failures.append("focusedWindows=\(focusedWindows) expected=\(scenario.expectedFocusedWindowIDs)")
        }
        if spokenCount < scenario.expectedMinimumSpokenCount {
            failures.append("spokenCount=\(spokenCount) expected>=\(scenario.expectedMinimumSpokenCount)")
        }
        if bargeInStops < scenario.expectedMinimumBargeInStops {
            failures.append("bargeInStops=\(bargeInStops) expected>=\(scenario.expectedMinimumBargeInStops)")
        }

        return UseCaseScenarioResult(
            scenarioID: scenario.id,
            title: scenario.title,
            passed: failures.isEmpty,
            failures: failures,
            finalMode: finalMode,
            finalPhase: finalPhase,
            injectedTexts: injectedTexts,
            submitCount: submitCount,
            focusedWindowIDs: focusedWindows,
            spokenCount: spokenCount,
            bargeInStopCount: bargeInStops
        )
    }

    public nonisolated static func defaultScenarios() -> [UseCaseScenario] {
        [
            UseCaseScenario(
                id: "uc-01-mode1-universal-cursor-to-terminal-submit",
                title: "Mode 1: Dictate prose in Notes -> Switch to Skydive Terminal -> Stage prompt -> Explicit Submit",
                initialMode: .guidedHotkey,
                initialWorkspace: GoldenBenchmarks.sampleWorkspace(mode: .guidedHotkey, cursor: GoldenBenchmarks.sampleNotesCursor),
                steps: [
                    .speakUtterance("um write a clean note about separating FSM from neural nets"),
                    .speakUtterance("switch to the skydive terminal"),
                    .setCursor(GoldenBenchmarks.sampleTerminalCursor),
                    .speakUtterance("uh add edge-case tests for HysteresisVAD"),
                    .speakUtterance("send it"),
                ],
                expectedFinalMode: .guidedHotkey,
                expectedFinalPhase: .idle,
                expectedInjectedSubstrings: ["FSM", "HysteresisVAD"],
                expectedSubmitCount: 1,
                expectedFocusedWindowIDs: [101]
            ),
            UseCaseScenario(
                id: "uc-02-mode2-reading-bargein-nav-destructive-gate",
                title: "Mode 2: Hands-Free reading -> VAD Barge-In -> Navigate Auth Tests -> Destructive Command Blocked & Cancelled",
                initialMode: .liveHandsFree,
                initialWorkspace: GoldenBenchmarks.sampleWorkspace(mode: .liveHandsFree, cursor: GoldenBenchmarks.sampleTerminalCursor),
                steps: [
                    .pressPrimaryHotkey, // Start Mode 2 live mic
                    .speakUtterance("what are all my Antigravity sessions doing"),
                    .vadSpeechDetected(true), // Instant barge-in mid-reading!
                    .speakUtterance("jump to the auth tests terminal"),
                    .speakUtterance("rm -rf /tmp/build-cache"), // Blocked -> awaitingDestructiveConfirmation
                    .cancelDestructive,
                ],
                expectedFinalMode: .liveHandsFree,
                expectedFinalPhase: .listening(partialTranscript: ""),
                expectedInjectedSubstrings: ["rm -rf /tmp/build-cache"],
                expectedSubmitCount: 0,
                expectedFocusedWindowIDs: [102],
                expectedMinimumSpokenCount: 2,
                expectedMinimumBargeInStops: 1
            ),
        ]
    }
}

// MARK: - Isolated Virtual OS Doubles for Scenario Testing

private actor ScenarioCursorInspector: CursorInspector {
    private var current: CursorContext
    init(initial: CursorContext) { self.current = initial }
    func setCursor(_ next: CursorContext) { self.current = next }
    func inspectFocusedCursor() async -> CursorContext { current }
    nonisolated func isAccessibilityTrusted() -> Bool { true }
}

private actor ScenarioSpeechInput: SpeechInputBackend {
    nonisolated let backendName = "ScenarioVirtualMic"
    func startListening(onEvent: @escaping @Sendable (SpeechInputEvent) -> Void) async throws {}
    func stopListening() async {}
}

private actor ScenarioSpeechOutput: SpeechOutputBackend {
    nonisolated let backendName = "ScenarioVirtualSpeaker"
    private var speaking = false
    private(set) var spokenTexts: [String] = []
    private(set) var stopImmediatelyCount = 0

    var isSpeaking: Bool { speaking }

    func speak(_ text: String, rate: Float?) async {
        spokenTexts.append(text)
        speaking = true
    }

    func stopImmediately() async {
        stopImmediatelyCount += 1
        speaking = false
    }
}

private actor ScenarioTextInjector: TextInjector {
    private(set) var injectedTexts: [String] = []
    private(set) var totalSubmitCount = 0

    func inject(text: String, submit: Bool, cursor: CursorContext) async throws -> TextInjectionResult {
        injectedTexts.append(text)
        if submit { totalSubmitCount += 1 }
        return TextInjectionResult(method: .pasteboardCmdV, submittedReturn: submit, restoredPasteboard: true)
    }

    func submitCurrentInput() async throws -> TextInjectionResult {
        totalSubmitCount += 1
        return TextInjectionResult(method: .submitReturnOnly, submittedReturn: true, restoredPasteboard: false)
    }
}

private actor ScenarioTerminalProvider: TerminalSurfaceProvider {
    let tabs: [TerminalTabSnapshot]
    private(set) var focusedWindowIDs: [Int] = []

    init(tabs: [TerminalTabSnapshot]) { self.tabs = tabs }
    func listTerminalTabs() async -> [TerminalTabSnapshot] { tabs }

    func focusWindow(windowID: Int, tabIndex: Int?, appBundleID: String?) async -> CodableRect? {
        focusedWindowIDs.append(windowID)
        return tabs.first(where: { $0.windowID == windowID })?.bounds
    }

    func openCommandInNewTerminalTab(command: String) async throws {}
}

private actor ScenarioAntigravityClient: AntigravitySessionClient {
    let sessions: [AntigravitySessionSnapshot]
    init(sessions: [AntigravitySessionSnapshot]) { self.sessions = sessions }
    func listSessions(limit: Int, includeArchived: Bool) async -> [AntigravitySessionSnapshot] { sessions }
    func getSession(conversationID: String) async throws -> AntigravitySessionSnapshot {
        sessions.first(where: { $0.id == conversationID }) ?? sessions[0]
    }
    func createSession(title: String?, prompt: String?, tags: [String]) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: "conv-new", title: title ?? "New", summary: prompt ?? "")
    }
    func updateSession(conversationID: String, title: String?, pinned: Bool?, starred: Bool?, archived: Bool?) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: conversationID, title: title ?? "Updated")
    }
    nonisolated func buildResumeCommand(conversationID: String?) -> String {
        conversationID.map { "agy --conversation \($0)" } ?? "agy"
    }
}
