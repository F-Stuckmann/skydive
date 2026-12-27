import Foundation
import XCTest
@testable import SkydiveCore

@MainActor
final class OrchestratorBargeInAndReaderTests: XCTestCase {
    func testVADSpeechDetectedImmediatelyHaltsOngoingTTSReadingBargeIn() async {
        let speechOut = MockSpeechOutputBackend()
        let orchestrator = makeOrchestrator(
            backend: MockStochasticBackend(behavior: .respondJSON(#"{"spokenText":"Your build finished cleanly.","headline":"Build summary","hasUrgentQuestionOrError":false}"#)),
            speechOutput: speechOut
        )

        _ = await orchestrator.readSourceAloud(source: .allSessionsOverview, speakAudio: true)
        let speakingBefore = await speechOut.isSpeaking
        XCTAssertTrue(speakingBefore)
        XCTAssertTrue(orchestrator.state.isSpeaking)

        // User starts speaking (VAD triggers) -> instant Skydive barge-in!
        await orchestrator.handleSpeechEvent(.vadSpeechDetected(true))

        let speakingAfter = await speechOut.isSpeaking
        let stopCount = await speechOut.stopImmediatelyCount
        XCTAssertFalse(speakingAfter)
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertEqual(stopCount, 1)
    }

    func testMode1GuidedStagesDictationThenExplicitSubmitPressesReturn() async {
        let backend = MockStochasticBackend(behavior: .handler { schemaName, req in
            if schemaName == SpeechRefinementOutput.schemaName {
                if req.userPrompt.contains("send it") {
                    return #"{"isMeaningfulSpeech":true,"cleanedText":"Send it.","removedFillersCount":0,"detectedSelfCorrection":false}"#
                }
                return #"{"isMeaningfulSpeech":true,"cleanedText":"Add edge-case tests for barge-in.","removedFillersCount":2,"detectedSelfCorrection":false}"#
            }
            if req.userPrompt.contains("Send it.") {
                return #"{"action":"submit_input","requestSubmit":true,"overlayMessage":"Submit prompt","reasoningSummary":"User asked to submit."}"#
            }
            return #"{"action":"dictate","dictationText":"Add edge-case tests for barge-in.","requestSubmit":false,"overlayMessage":"Staged prompt","reasoningSummary":"Mode 1 stages dictation."}"#
        })

        let injector = RecordingTextInjector()
        let orchestrator = makeOrchestrator(
            backend: backend,
            textInjector: injector,
            initialMode: .guidedHotkey
        )

        await orchestrator.processUtterance("um uh add edge-case tests for barge-in")
        let injectedAfterFirst = await injector.injectedEvents
        XCTAssertEqual(injectedAfterFirst.count, 1)
        XCTAssertEqual(injectedAfterFirst[0].text, "Add edge-case tests for barge-in.")
        XCTAssertFalse(injectedAfterFirst[0].submit, "Mode 1 must stage without submitting")

        await orchestrator.processUtterance("send it")
        let submitOnlyCount = await injector.submitOnlyCount
        XCTAssertEqual(submitOnlyCount, 1)
    }

    func testMode2HandsFreeNavigatesWindowAndEmitsHighlightOverlay() async {
        let backend = MockStochasticBackend(behavior: .handler { schemaName, _ in
            if schemaName == SpeechRefinementOutput.schemaName {
                return #"{"isMeaningfulSpeech":true,"cleanedText":"Jump to the skydive terminal.","removedFillersCount":0,"detectedSelfCorrection":false}"#
            }
            return #"{"action":"navigate_terminal","requestSubmit":false,"targetWindowID":77,"targetTabIndex":1,"overlayMessage":"Focused skydive","reasoningSummary":"Matched window 77."}"#
        })

        let terminal = MockTerminalSurfaceProvider(
            tabs: [
                TerminalTabSnapshot(
                    windowID: 77,
                    tabIndex: 1,
                    windowTitle: "skydive — agy",
                    bounds: CodableRect(x: 50, y: 60, width: 900, height: 650)
                ),
            ]
        )

        var highlightedRect: CodableRect?
        var highlightedLabel: String?

        let orchestrator = makeOrchestrator(
            backend: backend,
            terminalProvider: terminal,
            initialMode: .liveHandsFree
        )
        orchestrator.onWindowHighlight = { rect, label in
            highlightedRect = rect
            highlightedLabel = label
        }

        await orchestrator.processUtterance("jump to the skydive terminal")

        let focused = await terminal.focusedWindowIDs
        XCTAssertEqual(focused, [77])
        XCTAssertEqual(highlightedRect, CodableRect(x: 50, y: 60, width: 900, height: 650))
        XCTAssertEqual(highlightedLabel, "skydive — agy")
    }

    func testReadingSelectedCursorTextAnywhereOnMacOS() async {
        let backend = MockStochasticBackend(
            behavior: .respondJSON(#"{"spokenText":"The selected note explains the two Skydive interaction modes.","headline":"Safari selection","hasUrgentQuestionOrError":false}"#)
        )
        let speechOut = MockSpeechOutputBackend()
        let cursor = MockCursorInspector(
            context: CursorContext(
                appName: "Safari",
                bundleIdentifier: "com.apple.Safari",
                windowTitle: "Design Doc",
                elementRole: "AXWebArea",
                selectedText: "Mode 1 uses a hotkey to stage text. Mode 2 runs continuously with barge-in.",
                isEditable: false,
                isTerminalOrAgentPrompt: false
            )
        )

        let orchestrator = makeOrchestrator(
            backend: backend,
            speechOutput: speechOut,
            cursorInspector: cursor
        )

        let result = await orchestrator.readSourceAloud(source: .selectedText, speakAudio: true)
        XCTAssertEqual(result.headline, "Safari selection")
        let spoken = await speechOut.spokenTexts
        XCTAssertEqual(spoken, ["The selected note explains the two Skydive interaction modes."])
    }

    // MARK: - Helpers

    private func makeOrchestrator(
        backend: any StochasticModelBackend,
        speechInput: any SpeechInputBackend = MockSpeechInputBackend(),
        speechOutput: any SpeechOutputBackend = MockSpeechOutputBackend(),
        cursorInspector: any CursorInspector = MockCursorInspector(),
        textInjector: any TextInjector = RecordingTextInjector(),
        terminalProvider: any TerminalSurfaceProvider = MockTerminalSurfaceProvider(),
        antigravityClient: any AntigravitySessionClient = MockAntigravitySessionClient(),
        initialMode: InteractionMode = .guidedHotkey
    ) -> SkydiveOrchestrator {
        SkydiveOrchestrator(
            backend: backend,
            speechInput: speechInput,
            speechOutput: speechOutput,
            cursorInspector: cursorInspector,
            textInjector: textInjector,
            terminalProvider: terminalProvider,
            antigravityClient: antigravityClient,
            screenCapture: nil,
            initialMode: initialMode
        )
    }
}

// MARK: - Orchestrator Mocks

actor MockSpeechInputBackend: SpeechInputBackend {
    nonisolated let backendName = "MockSpeechInput"
    private(set) var listening = false
    func startListening(onEvent: @escaping @Sendable (SpeechInputEvent) -> Void) async throws {
        listening = true
    }
    func stopListening() async {
        listening = false
    }
}

actor MockSpeechOutputBackend: SpeechOutputBackend {
    nonisolated let backendName = "MockSpeechOutput"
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

struct MockCursorInspector: CursorInspector, Sendable {
    let context: CursorContext
    init(
        context: CursorContext = CursorContext(
            appName: "Terminal",
            bundleIdentifier: "com.apple.Terminal",
            windowTitle: "skydive — agy",
            isEditable: true,
            isTerminalOrAgentPrompt: true
        )
    ) {
        self.context = context
    }
    func inspectFocusedCursor() async -> CursorContext { context }
    func isAccessibilityTrusted() -> Bool { true }
}

actor RecordingTextInjector: TextInjector {
    struct InjectedEvent: Sendable, Equatable {
        let text: String
        let submit: Bool
    }
    private(set) var injectedEvents: [InjectedEvent] = []
    private(set) var submitOnlyCount = 0

    func inject(text: String, submit: Bool, cursor: CursorContext) async throws -> TextInjectionResult {
        injectedEvents.append(InjectedEvent(text: text, submit: submit))
        return TextInjectionResult(method: .pasteboardCmdV, submittedReturn: submit, restoredPasteboard: true)
    }

    func submitCurrentInput() async throws -> TextInjectionResult {
        submitOnlyCount += 1
        return TextInjectionResult(method: .submitReturnOnly, submittedReturn: true, restoredPasteboard: false)
    }
}

actor MockTerminalSurfaceProvider: TerminalSurfaceProvider {
    let tabs: [TerminalTabSnapshot]
    private(set) var focusedWindowIDs: [Int] = []
    private(set) var openedCommands: [String] = []

    init(tabs: [TerminalTabSnapshot] = []) {
        self.tabs = tabs
    }

    func listTerminalTabs() async -> [TerminalTabSnapshot] { tabs }

    func focusWindow(windowID: Int, tabIndex: Int?, appBundleID: String?) async -> CodableRect? {
        focusedWindowIDs.append(windowID)
        return tabs.first(where: { $0.windowID == windowID })?.bounds
    }

    func openCommandInNewTerminalTab(command: String) async throws {
        openedCommands.append(command)
    }
}

actor MockAntigravitySessionClient: AntigravitySessionClient {
    let sessions: [AntigravitySessionSnapshot]

    init(
        sessions: [AntigravitySessionSnapshot] = [
            AntigravitySessionSnapshot(
                id: "conv-1",
                title: "Skydive Local",
                summary: "Building local Skydive in Swift",
                runState: "RUN_STATE_IDLE",
                recentMessages: [TranscriptTurnSummary(role: "assistant", text: "All tests passed.")]
            ),
        ]
    ) {
        self.sessions = sessions
    }

    func listSessions(limit: Int, includeArchived: Bool) async -> [AntigravitySessionSnapshot] { sessions }
    func getSession(conversationID: String) async throws -> AntigravitySessionSnapshot {
        sessions.first(where: { $0.id == conversationID }) ?? sessions[0]
    }
    func createSession(title: String?, prompt: String?, tags: [String]) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: "conv-new", title: title ?? "New Session", summary: prompt ?? "")
    }
    func updateSession(conversationID: String, title: String?, pinned: Bool?, starred: Bool?, archived: Bool?) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: conversationID, title: title ?? "Updated", pinned: pinned ?? false, starred: starred ?? false, archived: archived ?? false)
    }
    nonisolated func buildResumeCommand(conversationID: String?) -> String {
        if let conversationID { return "agy --conversation \(conversationID)" }
        return "agy"
    }
}
