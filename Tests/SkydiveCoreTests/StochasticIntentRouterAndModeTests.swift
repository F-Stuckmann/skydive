import Foundation
import XCTest
@testable import SkydiveCore

final class StochasticIntentRouterAndModeTests: XCTestCase {
    func testMode1GuidedStagesByDefaultWhileMode2LiveAutoSubmitsInTerminal() {
        let terminalCursor = CursorContext(
            appName: "Terminal",
            bundleIdentifier: "com.apple.Terminal",
            isEditable: true,
            isTerminalOrAgentPrompt: true
        )
        let notesCursor = CursorContext(
            appName: "Notes",
            bundleIdentifier: "com.apple.Notes",
            elementRole: "AXTextArea",
            isEditable: true,
            isTerminalOrAgentPrompt: false
        )

        let dictateDecision = SkydiveIntentDecision(
            action: .dictate,
            dictationText: "Run the Swift unit tests and summarize failures.",
            requestSubmit: false
        )

        // Mode 1 (Guided Hotkey): stages without Return in terminal
        let mode1Terminal = CommandSafetyPolicy.enforce(decision: dictateDecision, mode: .guidedHotkey, cursor: terminalCursor)
        XCTAssertFalse(mode1Terminal.effectiveSubmit)
        XCTAssertFalse(mode1Terminal.blockedDestructiveCommand)

        // Mode 1 (Guided Hotkey) with explicit requestSubmit = true: submits Return
        var explicitSubmitDecision = dictateDecision
        explicitSubmitDecision.requestSubmit = true
        let mode1Explicit = CommandSafetyPolicy.enforce(decision: explicitSubmitDecision, mode: .guidedHotkey, cursor: terminalCursor)
        XCTAssertTrue(mode1Explicit.effectiveSubmit)

        // Mode 2 (Live Hands-Free) in terminal: auto-submits!
        let mode2Terminal = CommandSafetyPolicy.enforce(decision: dictateDecision, mode: .liveHandsFree, cursor: terminalCursor)
        XCTAssertTrue(mode2Terminal.effectiveSubmit)
        XCTAssertFalse(mode2Terminal.blockedDestructiveCommand)

        // Mode 2 (Live Hands-Free) in non-terminal prose editor (Notes): does NOT press spurious Enter unless asked
        let mode2Notes = CommandSafetyPolicy.enforce(decision: dictateDecision, mode: .liveHandsFree, cursor: notesCursor)
        XCTAssertFalse(mode2Notes.effectiveSubmit)
    }

    func testCommandSafetyPolicyBlocksDestructiveShellCommandsEvenInLiveMode() {
        let terminalCursor = CursorContext(
            appName: "Terminal",
            bundleIdentifier: "com.apple.Terminal",
            isEditable: true,
            isTerminalOrAgentPrompt: true
        )

        let dangerousCommands = [
            "rm -rf /tmp/something",
            "sudo rm -r /var/log",
            "git push origin main --force",
            "git reset --hard HEAD~3",
            "dd if=/dev/zero of=/dev/disk2",
            "mkfs.ext4 /dev/sda1",
        ]

        for cmd in dangerousCommands {
            let decision = SkydiveIntentDecision(
                action: .dictate,
                dictationText: cmd,
                requestSubmit: true
            )
            let verdict = CommandSafetyPolicy.enforce(
                decision: decision,
                mode: .liveHandsFree,
                cursor: terminalCursor
            )
            XCTAssertFalse(verdict.effectiveSubmit, "Must block auto-submit for: \(cmd)")
            XCTAssertTrue(verdict.blockedDestructiveCommand, "Must flag destructive command: \(cmd)")
            XCTAssertNotNil(verdict.warningMessage)
        }
    }

    func testIntentRouterHandlesNavigationModeSwitchAndOfflineFallback() async {
        // 1. Stochastic window navigation routing
        let navJSON = """
        {
          "action": "navigate_terminal",
          "requestSubmit": false,
          "targetWindowID": 42,
          "targetTabIndex": 2,
          "overlayMessage": "Focused skydive tests tab",
          "reasoningSummary": "Matched window 42 tab 2 running swift test."
        }
        """
        let navRouter = StochasticIntentRouter(backend: MockStochasticBackend(behavior: .respondJSON(navJSON)))
        let workspace = WorkspaceSnapshot(
            mode: .guidedHotkey,
            cursor: CursorContext(appName: "Safari", bundleIdentifier: "com.apple.Safari", isEditable: true, isTerminalOrAgentPrompt: false),
            terminalTabs: [
                TerminalTabSnapshot(windowID: 42, tabIndex: 2, windowTitle: "skydive", processes: ["swift", "agy"], isFrontmost: false),
            ]
        )
        let refined = RefinedSpeechResult(rawText: "go to the skydive tests tab", cleanedText: "Go to the skydive tests tab.", isMeaningfulSpeech: true)
        let routed = await navRouter.route(rawTranscript: "go to the skydive tests tab", refinedSpeech: refined, workspace: workspace)

        XCTAssertEqual(routed.decision.action, .navigateTerminal)
        XCTAssertEqual(routed.decision.targetWindowID, 42)
        XCTAssertEqual(routed.decision.targetTabIndex, 2)
        XCTAssertFalse(routed.usedOfflineFallback)

        // 2. Offline fallback still recognizes mode switching & explicit submit
        let offlineRouter = StochasticIntentRouter(backend: MockStochasticBackend(behavior: .fail(.backendUnavailable("offline"))))
        let switchRefined = RefinedSpeechResult(rawText: "switch to hands-free mode", cleanedText: "Switch to hands-free mode.", isMeaningfulSpeech: true)
        let switchRouted = await offlineRouter.route(rawTranscript: "switch to hands-free mode", refinedSpeech: switchRefined, workspace: workspace)
        XCTAssertTrue(switchRouted.usedOfflineFallback)
        XCTAssertEqual(switchRouted.decision.action, .switchMode)
        XCTAssertEqual(switchRouted.decision.targetMode, .liveHandsFree)

        let submitRefined = RefinedSpeechResult(rawText: "send it", cleanedText: "Send it.", isMeaningfulSpeech: true)
        let submitRouted = await offlineRouter.route(rawTranscript: "send it", refinedSpeech: submitRefined, workspace: workspace)
        XCTAssertEqual(submitRouted.decision.action, .submitInput)
        XCTAssertTrue(submitRouted.safety.effectiveSubmit)
    }

    func testIntentRouterTurnsNonMeaningfulSpeechIntoNoOp() async {
        let router = StochasticIntentRouter(backend: MockStochasticBackend(behavior: .fail(.backendUnavailable("should not be invoked"))))
        let emptySpeech = RefinedSpeechResult(rawText: "um", cleanedText: "", isMeaningfulSpeech: false)
        let routed = await router.route(rawTranscript: "um", refinedSpeech: emptySpeech, workspace: WorkspaceSnapshot())
        XCTAssertEqual(routed.decision.action, .noOp)
        XCTAssertFalse(routed.safety.effectiveSubmit)
    }
}
