import Foundation
import XCTest
@testable import SkydiveCore

final class AutomaticContextSwitchingTests: XCTestCase {
    // MARK: - Canonical Active-Context Resolution Edge Cases

    func testWorkspaceSnapshotResolvesSelectedTabThirdPartyTerminalAndNonTerminalApps() {
        let tab1Unselected = TerminalTabSnapshot(
            windowID: 10,
            tabIndex: 1,
            windowTitle: "demo-ml-pipeline — model-distill",
            customTitle: "Skill Distill",
            isSelected: false,
            isFrontmost: true,
            visibleContents: "Evaluating ResidualGraphNet checkpoint",
            appBundleID: "com.apple.Terminal",
            appName: "Terminal"
        )
        let tab2Selected = TerminalTabSnapshot(
            windowID: 10,
            tabIndex: 2,
            windowTitle: "skydive — swift test",
            customTitle: "Skydive Build",
            isSelected: true,
            isFrontmost: true,
            visibleContents: "\u{001B}[32m✓ Qwen3ASRHybridBackend passed\u{001B}[0m",
            appBundleID: "com.apple.Terminal",
            appName: "Terminal"
        )
        let ghosttyWin = TerminalTabSnapshot(
            windowID: 20,
            tabIndex: 1,
            windowTitle: "demo-job-queue — daemon",
            isSelected: true,
            isFrontmost: false,
            appBundleID: "com.mitchellh.ghostty",
            appName: "Ghostty"
        )

        // 1. Same Terminal.app window with 2 tabs: must resolve selected Tab 2, NOT unselected Tab 1!
        let inTerminalTab2 = WorkspaceSnapshot(
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "skydive — swift test",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            ),
            terminalTabs: [tab1Unselected, tab2Selected, ghosttyWin]
        )
        XCTAssertEqual(inTerminalTab2.focusedTerminalTab?.id, tab2Selected.id)
        XCTAssertEqual(inTerminalTab2.activeTerminalTab?.id, tab2Selected.id)

        // 2. Switching focus to Ghostty resolves Ghostty even when Apple Terminal tabs exist
        let inGhostty = WorkspaceSnapshot(
            cursor: CursorContext(
                appName: "Ghostty",
                bundleIdentifier: "com.mitchellh.ghostty",
                windowTitle: "demo-job-queue — daemon",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            ),
            terminalTabs: [tab1Unselected, tab2Selected, ghosttyWin]
        )
        XCTAssertEqual(inGhostty.focusedTerminalTab?.id, ghosttyWin.id)
        XCTAssertEqual(inGhostty.activeTerminalTab?.id, ghosttyWin.id)

        // 3. Switching focus to Safari (non-terminal app): focusedTerminalTab MUST be nil so Safari's ASR
        //    vocabulary is not polluted, while activeTerminalTab still resolves Terminal Tab 2 for reading!
        let inSafari = WorkspaceSnapshot(
            cursor: CursorContext(
                appName: "Safari",
                bundleIdentifier: "com.apple.Safari",
                windowTitle: "Swift Concurrency Guide",
                isEditable: false,
                isTerminalOrAgentPrompt: false
            ),
            terminalTabs: [tab1Unselected, tab2Selected, ghosttyWin]
        )
        XCTAssertNil(inSafari.focusedTerminalTab)
        XCTAssertEqual(inSafari.activeTerminalTab?.id, tab2Selected.id)

        // 4. Empty workspace & unknown cursor edge cases -> safe nil
        let empty = WorkspaceSnapshot()
        XCTAssertNil(empty.focusedTerminalTab)
        XCTAssertNil(empty.activeTerminalTab)
        XCTAssertNil(empty.matchedActiveSession)
        XCTAssertFalse(empty.cursor.focusIdentity.isKnown)
    }

    func testContextualVocabularySwitchesCleanlyBetweenTerminalsWithoutCrossTabBleed() {
        let terminalATab = TerminalTabSnapshot(
            windowID: 1,
            tabIndex: 1,
            windowTitle: "demo-ml-pipeline — model-distill",
            isSelected: true,
            isFrontmost: false,
            visibleContents: "Running ResidualGraphNet on Google Colab",
            appBundleID: "com.apple.Terminal",
            appName: "Terminal"
        )
        let terminalBTab = TerminalTabSnapshot(
            windowID: 2,
            tabIndex: 1,
            windowTitle: "skydive — CoreML",
            isSelected: true,
            isFrontmost: true,
            visibleContents: "\u{001B}[36mBuilding Qwen3ASRHybridBackend and WhisperMelSpectrogram\u{001B}[0m",
            appBundleID: "com.apple.Terminal",
            appName: "Terminal"
        )
        let sessionA = AntigravitySessionSnapshot(
            id: "aaaa1111-0000-0000-0000-000000000001",
            title: "Demo ML Pipeline Model Distill",
            projectId: "demo-ml-pipeline",
            tags: ["distill", "colab"]
        )
        let sessionB = AntigravitySessionSnapshot(
            id: "bbbb2222-0000-0000-0000-000000000002",
            title: "Skydive Context Switching",
            projectId: "skydive",
            tags: ["coreml", "swift"]
        )

        // Focused on Terminal B -> vocabulary must contain Terminal B's title, buffer, & matched session B,
        // and MUST NOT bleed Terminal A's stale terms in direct dictation mode!
        let snapshotB = WorkspaceSnapshot(
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "skydive — CoreML",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            ),
            terminalTabs: [terminalATab, terminalBTab],
            antigravitySessions: [sessionA, sessionB]
        )
        XCTAssertEqual(snapshotB.matchedActiveSession?.id, sessionB.id)

        let vocabB = Set(ContextualVocabularyBuilder.extract(from: snapshotB, includeBackgroundTerminals: false).map { $0.lowercased() })
        XCTAssertTrue(vocabB.contains("coreml"), "Must include focused Terminal B title term: \(vocabB)")
        XCTAssertTrue(vocabB.contains("qwen3asrhybridbackend"), "Must include focused Terminal B visible buffer term: \(vocabB)")
        XCTAssertTrue(vocabB.contains("whispermelspectrogram"), "Must include focused Terminal B visible buffer term: \(vocabB)")
        XCTAssertFalse(vocabB.contains("residualgraphnet"), "Background Terminal A buffer must NOT bleed into Terminal B: \(vocabB)")
        XCTAssertFalse(vocabB.contains("model-distill"), "Background Terminal A title must NOT bleed into Terminal B: \(vocabB)")

        // In Agent+Dictation mode (`includeBackgroundTerminals: true`), Terminal B terms still lead
        // while background Terminal A title is appended for voice navigation ("switch to model-distill").
        let agentVocabB = ContextualVocabularyBuilder.extract(from: snapshotB, includeBackgroundTerminals: true)
        let agentVocabLower = agentVocabB.map { $0.lowercased() }
        XCTAssertTrue(agentVocabLower.contains("model-distill"), "Agent mode should retain background terminal titles for voice navigation: \(agentVocabB)")
        if let idxB = agentVocabLower.firstIndex(of: "coreml"),
           let idxA = agentVocabLower.firstIndex(of: "model-distill")
        {
            XCTAssertLessThan(idxB, idxA, "Focused terminal terms must rank ahead of background tabs")
        }

        // Now switch focus to Terminal A -> vocabulary automatically switches to Terminal A!
        let snapshotA = WorkspaceSnapshot(
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "demo-ml-pipeline — model-distill",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            ),
            terminalTabs: [
                TerminalTabSnapshot(
                    windowID: 1,
                    tabIndex: 1,
                    windowTitle: "demo-ml-pipeline — model-distill",
                    isSelected: true,
                    isFrontmost: true,
                    visibleContents: "Running ResidualGraphNet on Google Colab",
                    appBundleID: "com.apple.Terminal",
                    appName: "Terminal"
                ),
                TerminalTabSnapshot(
                    windowID: 2,
                    tabIndex: 1,
                    windowTitle: "skydive — CoreML",
                    isSelected: true,
                    isFrontmost: false,
                    visibleContents: "Building Qwen3ASRHybridBackend",
                    appBundleID: "com.apple.Terminal",
                    appName: "Terminal"
                ),
            ],
            antigravitySessions: [sessionA, sessionB]
        )
        XCTAssertEqual(snapshotA.matchedActiveSession?.id, sessionA.id)

        let vocabA = Set(ContextualVocabularyBuilder.extract(from: snapshotA, includeBackgroundTerminals: false).map { $0.lowercased() })
        XCTAssertTrue(vocabA.contains("model-distill"))
        XCTAssertTrue(vocabA.contains("residualgraphnet"))
        XCTAssertTrue(vocabA.contains("colab"))
        XCTAssertFalse(vocabA.contains("qwen3asrhybridbackend"), "Previous Terminal B must NOT bleed into Terminal A: \(vocabA)")
    }

    // MARK: - Orchestrator Live Automatic Context Switching

    @MainActor
    func testSwitchingTerminalsWhileListeningUpdatesWorkspacePushesASRVocabularyAndResetsChunkSpacing() async {
        let cursorMock = MutableCursorInspectorMock(
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "demo-ml-pipeline — model-distill",
                elementRole: "AXTextArea",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            )
        )
        let terminalMock = MutableTerminalProviderMock(
            tabs: [
                TerminalTabSnapshot(
                    windowID: 1,
                    tabIndex: 1,
                    windowTitle: "demo-ml-pipeline — model-distill",
                    isSelected: true,
                    isFrontmost: true,
                    visibleContents: "Training ResidualGraphNet on Colab",
                    appBundleID: "com.apple.Terminal",
                    appName: "Terminal"
                ),
                TerminalTabSnapshot(
                    windowID: 2,
                    tabIndex: 1,
                    windowTitle: "skydive — CoreML",
                    isSelected: true,
                    isFrontmost: false,
                    visibleContents: "Compiling Qwen3ASRHybridBackend",
                    appBundleID: "com.apple.Terminal",
                    appName: "Terminal"
                ),
            ]
        )
        let speechMock = ContextTrackingSpeechInputMock()
        let injectorMock = ContextTrackingInjectorMock()
        let focusObserver = ManualFocusObserverMock()

        let orchestrator = SkydiveOrchestrator(
            backend: ContextTestNoOpLLMBackend(),
            speechInput: speechMock,
            speechOutput: ContextTestSilentOutput(),
            cursorInspector: cursorMock,
            textInjector: injectorMock,
            terminalProvider: terminalMock,
            antigravityClient: ContextTestEmptyAntigravityClient(),
            screenCapture: nil,
            focusObserver: focusObserver,
            focusChangeDebounceNanoseconds: 0,
            flightRecorder: InteractionFlightRecorder(
                rootDirectory: FileManager.default.temporaryDirectory
                    .appendingPathComponent("skydive-ctx-switch-live-\(UUID().uuidString)")
            ),
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false
        )

        // Start automatic focus monitoring + initial refresh in Terminal A
        orchestrator.startFocusMonitoring()
        XCTAssertTrue(focusObserver.isObserving)
        _ = await orchestrator.refreshWorkspaceSnapshot()
        XCTAssertEqual(orchestrator.state.workspace.cursor.windowTitle, "demo-ml-pipeline — model-distill")

        // Press Fn+Space to start live streaming dictation in Terminal A
        await orchestrator.handlePrimaryHotkey()
        XCTAssertTrue(orchestrator.state.isListening)
        let initialVocab = Set(orchestrator.state.workspace.contextualVocabulary.map { $0.lowercased() })
        XCTAssertTrue(initialVocab.contains("residualgraphnet"))
        XCTAssertFalse(initialVocab.contains("qwen3asrhybridbackend"))

        // Dictate chunk 1 into Terminal A
        await speechMock.emitFinal("Check the Colab run.")
        try? await Task.sleep(nanoseconds: 50_000_000)

        // User switches to Terminal B WHILE still listening (within < 1 second of previous refresh!)
        await cursorMock.setCursor(
            CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "skydive — CoreML",
                elementRole: "AXTextArea",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            )
        )
        await terminalMock.setTabs([
            TerminalTabSnapshot(
                windowID: 1,
                tabIndex: 1,
                windowTitle: "demo-ml-pipeline — model-distill",
                isSelected: true,
                isFrontmost: false,
                visibleContents: "Training ResidualGraphNet on Colab",
                appBundleID: "com.apple.Terminal",
                appName: "Terminal"
            ),
            TerminalTabSnapshot(
                windowID: 2,
                tabIndex: 1,
                windowTitle: "skydive — CoreML",
                isSelected: true,
                isFrontmost: true,
                visibleContents: "Compiling Qwen3ASRHybridBackend",
                appBundleID: "com.apple.Terminal",
                appName: "Terminal"
            ),
        ])

        // macOS focus observer fires a focused-window-changed event!
        focusObserver.emit(
            FocusChangeEvent(
                trigger: .focusedWindowChanged,
                bundleIdentifier: "com.apple.Terminal",
                appName: "Terminal"
            )
        )
        try? await Task.sleep(nanoseconds: 80_000_000)

        // Workspace context (for downstream LLM/router) MUST have switched automatically to Terminal B,
        // and STT transcription buffer MUST have been reset!
        XCTAssertEqual(orchestrator.state.workspace.cursor.windowTitle, "skydive — CoreML")
        XCTAssertEqual(orchestrator.state.workspace.focusedTerminalTab?.windowID, 2)
        let resetCount = await speechMock.focusResetCount
        XCTAssertGreaterThanOrEqual(resetCount, 1, "Switching terminals while listening MUST reset STT buffers")

        let latestVocab = Set(orchestrator.state.workspace.contextualVocabulary.map { $0.lowercased() })
        XCTAssertTrue(latestVocab.contains("coreml"), "Updated workspace context must contain Terminal B title: \(latestVocab)")
        XCTAssertTrue(latestVocab.contains("qwen3asrhybridbackend"), "Updated workspace context must contain Terminal B buffer: \(latestVocab)")
        XCTAssertFalse(latestVocab.contains("residualgraphnet"), "Old Terminal A vocabulary must be replaced: \(latestVocab)")

        // Dictate chunk 2 into Terminal B -> MUST NOT prepend a stray leading space from Terminal A's chunk!
        await speechMock.emitFinal("Run Swift tests.")
        try? await Task.sleep(nanoseconds: 50_000_000)

        let injections = await injectorMock.records
        XCTAssertEqual(injections.count, 2)
        XCTAssertEqual(injections[0].text, "Check the Colab run.")
        XCTAssertEqual(injections[1].text, "Run Swift tests.", "First utterance after switching terminals must NOT have a leading space")

        await orchestrator.handlePrimaryHotkey()
        orchestrator.stopFocusMonitoring()
        XCTAssertFalse(focusObserver.isObserving)
    }

    @MainActor
    func testIdleFocusSwitchPreloadsNextTerminalContextSelfActivationIsIgnoredAndNonTerminalSkipsTerminalPoll() async {
        let cursorMock = MutableCursorInspectorMock(
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "terminal-one",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            )
        )
        let terminalMock = MutableTerminalProviderMock(
            tabs: [
                TerminalTabSnapshot(
                    windowID: 1,
                    tabIndex: 1,
                    windowTitle: "terminal-one",
                    isSelected: true,
                    isFrontmost: true,
                    visibleContents: "AlphaServiceModule",
                    appBundleID: "com.apple.Terminal",
                    appName: "Terminal"
                ),
            ]
        )
        let speechMock = ContextTrackingSpeechInputMock()
        let focusObserver = ManualFocusObserverMock()

        let orchestrator = SkydiveOrchestrator(
            backend: ContextTestNoOpLLMBackend(),
            speechInput: speechMock,
            speechOutput: ContextTestSilentOutput(),
            cursorInspector: cursorMock,
            textInjector: ContextTrackingInjectorMock(),
            terminalProvider: terminalMock,
            antigravityClient: ContextTestEmptyAntigravityClient(),
            screenCapture: nil,
            focusObserver: focusObserver,
            ignoredFocusBundleIDs: ["com.skydive.app"],
            focusChangeDebounceNanoseconds: 0,
            flightRecorder: InteractionFlightRecorder(
                rootDirectory: FileManager.default.temporaryDirectory
                    .appendingPathComponent("skydive-ctx-switch-idle-\(UUID().uuidString)")
            ),
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false
        )

        orchestrator.startFocusMonitoring()
        _ = await orchestrator.refreshWorkspaceSnapshot()
        let initialTerminalCalls = await terminalMock.listCallCount

        // 1. While IDLE, switch to Terminal 2 -> workspace updates automatically, zero STT push while mic is off
        await cursorMock.setCursor(
            CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "terminal-two",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            )
        )
        await terminalMock.setTabs([
            TerminalTabSnapshot(
                windowID: 2,
                tabIndex: 1,
                windowTitle: "terminal-two",
                isSelected: true,
                isFrontmost: true,
                visibleContents: "BetaKernelPipeline",
                appBundleID: "com.apple.Terminal",
                appName: "Terminal"
            ),
        ])
        await orchestrator.handleFocusChange(
            FocusChangeEvent(trigger: .windowTitleChanged, bundleIdentifier: "com.apple.Terminal", appName: "Terminal")
        )

        XCTAssertEqual(orchestrator.state.workspace.cursor.windowTitle, "terminal-two")
        XCTAssertEqual(orchestrator.state.workspace.focusedTerminalTab?.windowID, 2)
        let resetsWhileIdle = await speechMock.focusResetCount
        XCTAssertEqual(resetsWhileIdle, 0, "Must not reset STT buffers while microphone is off")
        let callsAfterTerminalSwitch = await terminalMock.listCallCount
        XCTAssertEqual(callsAfterTerminalSwitch, initialTerminalCalls + 1)

        // Pressing Fn+Space now immediately has Terminal 2's workspace context hot for downstream LLM/router!
        await orchestrator.handlePrimaryHotkey()
        let hotStartVocab = Set(orchestrator.state.workspace.contextualVocabulary.map { $0.lowercased() })
        XCTAssertTrue(hotStartVocab.contains("betakernelpipeline"), "Idle focus switch must pre-populate Terminal 2 workspace vocabulary: \(hotStartVocab)")
        await orchestrator.handlePrimaryHotkey()

        // 2. Self-activation (clicking Skydive's own Menu Bar / HUD) MUST NOT clobber Terminal 2!
        await cursorMock.setCursor(
            CursorContext(
                appName: "Skydive",
                bundleIdentifier: "com.skydive.app",
                windowTitle: "Skydive HUD",
                isEditable: false,
                isTerminalOrAgentPrompt: false
            )
        )
        await orchestrator.handleFocusChange(
            FocusChangeEvent(trigger: .appActivated, bundleIdentifier: "com.skydive.app", appName: "Skydive")
        )
        XCTAssertEqual(orchestrator.state.workspace.cursor.windowTitle, "terminal-two", "Self-activation must preserve real user target context")
        XCTAssertEqual(orchestrator.state.workspace.cursor.bundleIdentifier, "com.apple.Terminal")

        // 3. Switching to a non-terminal app (Safari) updates cursor with ZERO unnecessary Terminal osascript calls!
        await cursorMock.setCursor(
            CursorContext(
                appName: "Safari",
                bundleIdentifier: "com.apple.Safari",
                windowTitle: "Apple Developer Docs",
                isEditable: false,
                isTerminalOrAgentPrompt: false
            )
        )
        let callsBeforeSafari = await terminalMock.listCallCount
        await orchestrator.handleFocusChange(
            FocusChangeEvent(trigger: .appActivated, bundleIdentifier: "com.apple.Safari", appName: "Safari")
        )
        let callsAfterSafari = await terminalMock.listCallCount
        XCTAssertEqual(orchestrator.state.workspace.cursor.appName, "Safari")
        XCTAssertEqual(orchestrator.state.workspace.cursor.windowTitle, "Apple Developer Docs")
        XCTAssertNil(orchestrator.state.workspace.focusedTerminalTab)
        XCTAssertEqual(callsAfterSafari, callsBeforeSafari, "Switching to non-terminal app must not run unnecessary Terminal osascript listing")

        orchestrator.stopFocusMonitoring()
    }

    @MainActor
    func testRapidFocusSwitchCancelsStaleSlowTerminalSnapshotSoLatestTerminalWins() async {
        let cursorMock = MutableCursorInspectorMock(
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "slow-terminal-B",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            )
        )
        let sequencedTerminals = SequencedDelayTerminalProviderMock(
            responses: [
                // 1st call (Terminal B) is slow (220ms) and stale
                (
                    delayNanoseconds: 220_000_000,
                    tabs: [
                        TerminalTabSnapshot(
                            windowID: 2,
                            tabIndex: 1,
                            windowTitle: "slow-terminal-B",
                            isSelected: true,
                            isFrontmost: true,
                            visibleContents: "StaleSlowTerminalTerm",
                            appBundleID: "com.apple.Terminal",
                            appName: "Terminal"
                        ),
                    ]
                ),
                // 2nd call (Terminal C) is fast (10ms) and current
                (
                    delayNanoseconds: 10_000_000,
                    tabs: [
                        TerminalTabSnapshot(
                            windowID: 3,
                            tabIndex: 1,
                            windowTitle: "fast-terminal-C",
                            isSelected: true,
                            isFrontmost: true,
                            visibleContents: "FreshFinalTerminalTerm",
                            appBundleID: "com.apple.Terminal",
                            appName: "Terminal"
                        ),
                    ]
                ),
            ]
        )
        let speechMock = ContextTrackingSpeechInputMock()

        let orchestrator = SkydiveOrchestrator(
            backend: ContextTestNoOpLLMBackend(),
            speechInput: speechMock,
            speechOutput: ContextTestSilentOutput(),
            cursorInspector: cursorMock,
            textInjector: ContextTrackingInjectorMock(),
            terminalProvider: sequencedTerminals,
            antigravityClient: ContextTestEmptyAntigravityClient(),
            screenCapture: nil,
            focusChangeDebounceNanoseconds: 0,
            flightRecorder: InteractionFlightRecorder(
                rootDirectory: FileManager.default.temporaryDirectory
                    .appendingPathComponent("skydive-ctx-switch-race-\(UUID().uuidString)")
            ),
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false
        )

        // Trigger slow Terminal B refresh in flight...
        let staleTask = Task {
            await orchestrator.handleFocusChange(
                FocusChangeEvent(trigger: .focusedWindowChanged, bundleIdentifier: "com.apple.Terminal", appName: "Terminal")
            )
        }
        try? await Task.sleep(nanoseconds: 25_000_000)

        // ...before Terminal B returns, user rapidly switches to Terminal C!
        await cursorMock.setCursor(
            CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "fast-terminal-C",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            )
        )
        await orchestrator.handleFocusChange(
            FocusChangeEvent(trigger: .focusedWindowChanged, bundleIdentifier: "com.apple.Terminal", appName: "Terminal")
        )

        // Wait for the slow Terminal B task to finish and verify it NEVER overwrote Terminal C!
        await staleTask.value

        XCTAssertEqual(orchestrator.state.workspace.cursor.windowTitle, "fast-terminal-C")
        XCTAssertEqual(orchestrator.state.workspace.focusedTerminalTab?.windowID, 3)
        let vocab = Set(orchestrator.state.workspace.contextualVocabulary.map { $0.lowercased() })
        XCTAssertTrue(vocab.contains("freshfinalterminalterm"), "Latest Terminal C must remain active: \(vocab)")
        XCTAssertFalse(vocab.contains("staleslowterminalterm"), "Out-of-order slow Terminal B snapshot must be discarded: \(vocab)")
    }

    // MARK: - Strict Audio Drop & Focus-Epoch Isolation Guarantees

    func testQwen3ASRHybridBackendDropsBufferedVADManualAndRingAudioOnFocusReset() async {
        let dummyCfg = Qwen3ASRConfiguration(
            aneModelDirectory: "/nonexistent/ane",
            metalBinaryPath: "/nonexistent/bin",
            metalWeightsPath: "/nonexistent/weights.bin",
            tokenizerPath: "/nonexistent/tok.json"
        )
        let backend = Qwen3ASRHybridBackend(configuration: dummyCfg)
        await backend.debugUseEnergyVAD()
        let recordedEvents = LockedEventRecorder()

        // 1. Feed sustained loud speech into continuousVAD (enough frames to enter active speech!)
        let loudFrame = [Float](repeating: 0.05, count: 1600) // 100ms @ 16kHz, RMS=0.05 >> onset 0.01
        for _ in 0..<5 {
            await backend.debugIngestSyntheticAudio(
                samples: loudFrame,
                captureMode: .continuousVAD,
                handler: { recordedEvents.append($0) }
            )
        }
        let beforeVADReset = await backend.debugInspectBufferState()
        XCTAssertTrue(beforeVADReset.vadSpeaking, "VAD must be mid-utterance before focus switch")

        // 2. Focus changes -> resetTranscriptionForFocusChange MUST drop VAD speech, clear ring buffer,
        //    bump session epoch, and emit vadSpeechDetected(false)!
        await backend.resetTranscriptionForFocusChange()
        let afterVADReset = await backend.debugInspectBufferState()
        XCTAssertEqual(afterVADReset.epoch, beforeVADReset.epoch + 1)
        XCTAssertFalse(afterVADReset.vadSpeaking, "In-flight VAD speech buffer MUST be dropped on focus change")
        XCTAssertFalse(afterVADReset.hasCapturedWAV, "Captured WAV ring buffer MUST be cleared on focus change")
        XCTAssertTrue(recordedEvents.events.contains(.vadSpeechDetected(false)))

        // 3. Also verify manualToggle recorder drops mid-recording audio on focus reset
        await backend.debugIngestSyntheticAudio(
            samples: loudFrame,
            captureMode: .manualToggle,
            handler: { recordedEvents.append($0) }
        )
        let beforeManualReset = await backend.debugInspectBufferState()
        XCTAssertFalse(beforeManualReset.manualRecorderEmpty)

        await backend.resetTranscriptionForFocusChange()
        let afterManualReset = await backend.debugInspectBufferState()
        XCTAssertTrue(afterManualReset.manualRecorderEmpty, "Manual toggle audio buffer MUST be dropped on focus change")
        XCTAssertEqual(afterManualReset.epoch, beforeManualReset.epoch + 1)
    }

    @MainActor
    func testFocusSwitchDropsMidUtterancePartialAndResetsTranscriptionLikeFreshHotkey() async {
        let cursorMock = MutableCursorInspectorMock(
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "terminal-A",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            )
        )
        let speechMock = ContextTrackingSpeechInputMock()
        let injectorMock = ContextTrackingInjectorMock()
        let focusObserver = ManualFocusObserverMock()

        let orchestrator = SkydiveOrchestrator(
            backend: ContextTestNoOpLLMBackend(),
            speechInput: speechMock,
            speechOutput: ContextTestSilentOutput(),
            cursorInspector: cursorMock,
            textInjector: injectorMock,
            terminalProvider: MutableTerminalProviderMock(tabs: []),
            antigravityClient: ContextTestEmptyAntigravityClient(),
            screenCapture: nil,
            focusObserver: focusObserver,
            focusChangeDebounceNanoseconds: 0,
            flightRecorder: InteractionFlightRecorder(
                rootDirectory: FileManager.default.temporaryDirectory
                    .appendingPathComponent("skydive-focus-drop-partial-\(UUID().uuidString)")
            ),
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false
        )

        orchestrator.startFocusMonitoring()
        _ = await orchestrator.refreshWorkspaceSnapshot()
        await orchestrator.handlePrimaryHotkey()
        XCTAssertTrue(orchestrator.state.isListening)

        // User is mid-sentence in Terminal A
        await speechMock.emitPartial("half spoken sentence in terminal A")
        try? await Task.sleep(nanoseconds: 40_000_000)
        XCTAssertEqual(orchestrator.state.livePartialTranscript, "half spoken sentence in terminal A")

        // User switches to Terminal B mid-sentence!
        await cursorMock.setCursor(
            CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "terminal-B",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            )
        )
        focusObserver.emit(
            FocusChangeEvent(trigger: .focusedWindowChanged, bundleIdentifier: "com.apple.Terminal", appName: "Terminal")
        )
        try? await Task.sleep(nanoseconds: 60_000_000)

        // Partial from Terminal A MUST be cleared, STT reset MUST have been invoked, mic stays active, 0 leaks injected!
        XCTAssertEqual(orchestrator.state.livePartialTranscript, "")
        XCTAssertTrue(orchestrator.state.isListening, "Microphone must stay active like a fresh hotkey start in Terminal B")
        XCTAssertEqual(orchestrator.state.fsmPhase, .listening(partialTranscript: ""))
        let resets = await speechMock.focusResetCount
        XCTAssertEqual(resets, 1, "Focus change while listening MUST invoke resetTranscriptionForFocusChange")
        let injected = await injectorMock.records
        XCTAssertTrue(injected.isEmpty, "Mid-sentence partial from Terminal A must NEVER be injected into Terminal B")

        await orchestrator.handlePrimaryHotkey()
        orchestrator.stopFocusMonitoring()
    }

    @MainActor
    func testInFlightLLMRefinementAndPreObserverRaceTranscriptAreDroppedOnFocusSwitch() async {
        let cursorMock = MutableCursorInspectorMock(
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "terminal-A",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            )
        )
        let speechMock = ContextTrackingSpeechInputMock()
        let injectorMock = ContextTrackingInjectorMock()
        let slowLLM = SlowDelayRefineBackendMock(delayNanoseconds: 160_000_000)

        let orchestrator = SkydiveOrchestrator(
            backend: slowLLM,
            speechInput: speechMock,
            speechOutput: ContextTestSilentOutput(),
            cursorInspector: cursorMock,
            textInjector: injectorMock,
            terminalProvider: MutableTerminalProviderMock(tabs: []),
            antigravityClient: ContextTestEmptyAntigravityClient(),
            screenCapture: nil,
            focusChangeDebounceNanoseconds: 0,
            flightRecorder: InteractionFlightRecorder(
                rootDirectory: FileManager.default.temporaryDirectory
                    .appendingPathComponent("skydive-focus-drop-race-\(UUID().uuidString)")
            ),
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: true
        )

        _ = await orchestrator.refreshWorkspaceSnapshot()
        await orchestrator.handlePrimaryHotkey()
        XCTAssertTrue(orchestrator.state.isListening)

        // Case 1: Utterance from Terminal A enters slow LLM refinement; midway through, user switches to Terminal B!
        let slowUtteranceTask = Task {
            await orchestrator.handleSpeechEvent(.finalTranscript("stale terminal A utterance during refine"))
        }
        try? await Task.sleep(nanoseconds: 35_000_000)

        await cursorMock.setCursor(
            CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "terminal-B",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            )
        )
        await orchestrator.handleFocusChange(
            FocusChangeEvent(trigger: .focusedWindowChanged, bundleIdentifier: "com.apple.Terminal", appName: "Terminal")
        )
        await slowUtteranceTask.value

        var injected = await injectorMock.records
        XCTAssertTrue(injected.isEmpty, "In-flight Terminal A utterance MUST be dropped when focus switches during LLM refinement: \(injected)")

        // Case 2 (Pre-observer race): User is now listening in Terminal B, clicks Terminal C BEFORE
        // macOS delivers the focus notification, and a stale Terminal B finalTranscript arrives!
        await cursorMock.setCursor(
            CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "terminal-C",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            )
        )
        let resetsBeforeRace = await speechMock.focusResetCount
        await orchestrator.handleSpeechEvent(.finalTranscript("stale terminal B utterance arriving late"))

        injected = await injectorMock.records
        XCTAssertTrue(injected.isEmpty, "Stale Terminal B transcript arriving after focus moved to Terminal C MUST be dropped: \(injected)")
        let resetsAfterRace = await speechMock.focusResetCount
        XCTAssertEqual(resetsAfterRace, resetsBeforeRace + 1, "Pre-observer mismatch must automatically reset STT for Terminal C")
        XCTAssertEqual(orchestrator.state.workspace.cursor.windowTitle, "terminal-C")

        // Case 3: Fresh audio now spoken in Terminal C MUST inject cleanly!
        orchestrator.setSpeechRefinementEnabled(false)
        await orchestrator.handleSpeechEvent(.finalTranscript("Fresh Terminal C command."))
        injected = await injectorMock.records
        XCTAssertEqual(injected.count, 1)
        XCTAssertEqual(injected[0].text, "Fresh Terminal C command.")

        await orchestrator.handlePrimaryHotkey()
    }

    @MainActor
    func testSpinnerFlickerInSameWindowDoesNotResetAudioWhileDistinctWindowBoundsDo() async {
        let win1Bounds = CodableRect(x: 0, y: 40, width: 800, height: 600)
        let win2Bounds = CodableRect(x: 820, y: 40, width: 800, height: 600)
        let cursorMock = MutableCursorInspectorMock(
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "⠋ skydive — agy",
                isEditable: true,
                isTerminalOrAgentPrompt: true,
                windowBounds: win1Bounds
            )
        )
        let speechMock = ContextTrackingSpeechInputMock()
        let orchestrator = SkydiveOrchestrator(
            backend: ContextTestNoOpLLMBackend(),
            speechInput: speechMock,
            speechOutput: ContextTestSilentOutput(),
            cursorInspector: cursorMock,
            textInjector: ContextTrackingInjectorMock(),
            terminalProvider: MutableTerminalProviderMock(tabs: []),
            antigravityClient: ContextTestEmptyAntigravityClient(),
            screenCapture: nil,
            focusChangeDebounceNanoseconds: 0,
            flightRecorder: InteractionFlightRecorder(
                rootDirectory: FileManager.default.temporaryDirectory
                    .appendingPathComponent("skydive-spinner-vs-bounds-\(UUID().uuidString)")
            ),
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false
        )

        _ = await orchestrator.refreshWorkspaceSnapshot()
        await orchestrator.handlePrimaryHotkey()
        await speechMock.emitPartial("keep this live partial")
        try? await Task.sleep(nanoseconds: 30_000_000)
        XCTAssertEqual(orchestrator.state.livePartialTranscript, "keep this live partial")

        // 1. Braille spinner tick in the SAME window (same bounds, only ⠋ -> ⠙) MUST NOT drop audio!
        await cursorMock.setCursor(
            CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "⠙ skydive — agy",
                isEditable: true,
                isTerminalOrAgentPrompt: true,
                windowBounds: win1Bounds
            )
        )
        await orchestrator.handleFocusChange(
            FocusChangeEvent(trigger: .windowTitleChanged, bundleIdentifier: "com.apple.Terminal", appName: "Terminal")
        )
        let resetsAfterSpinner = await speechMock.focusResetCount
        XCTAssertEqual(resetsAfterSpinner, 0, "CLI spinner flicker in the same window must NOT drop active dictation")
        XCTAssertEqual(orchestrator.state.livePartialTranscript, "keep this live partial")

        // 2. Switching to a DIFFERENT window with the IDENTICAL title (distinct windowBounds) MUST drop & reset!
        await cursorMock.setCursor(
            CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "skydive — agy",
                isEditable: true,
                isTerminalOrAgentPrompt: true,
                windowBounds: win2Bounds
            )
        )
        await orchestrator.handleFocusChange(
            FocusChangeEvent(trigger: .focusedWindowChanged, bundleIdentifier: "com.apple.Terminal", appName: "Terminal")
        )
        let resetsAfterSecondWindow = await speechMock.focusResetCount
        XCTAssertEqual(resetsAfterSecondWindow, 1, "Switching to another window with identical title MUST reset transcription")
        XCTAssertEqual(orchestrator.state.livePartialTranscript, "")

        await orchestrator.handlePrimaryHotkey()
    }

    func testFSMFocusTargetChangedResetsListeningInferringAndDestructiveStatesCleanly() {
        // 1. Listening with partial -> clears partial, keeps mic active
        let listeningWithPartial = SkydiveFSMContext(mode: .guidedHotkey, phase: .listening(partialTranscript: "old words"), micActive: true)
        let (r1, e1) = SkydiveControlFSM.reduce(state: listeningWithPartial, event: .focusTargetChanged)
        XCTAssertTrue(r1.micActive)
        XCTAssertEqual(r1.phase, .listening(partialTranscript: ""))
        XCTAssertTrue(e1.isEmpty)

        // 2. Inferring while mic active -> drops back to clean listening
        let inferring = SkydiveFSMContext(mode: .guidedHotkey, phase: .inferring(rawTranscript: "old"), micActive: true)
        let (r2, _) = SkydiveControlFSM.reduce(state: inferring, event: .focusTargetChanged)
        XCTAssertEqual(r2.phase, .listening(partialTranscript: ""))
        XCTAssertTrue(r2.micActive)

        // 3. Staged destructive confirmation while idle -> disarmed to idle
        let stagedIdle = SkydiveFSMContext(mode: .guidedHotkey, phase: .awaitingDestructiveConfirmation(stagedCommand: "rm -rf /tmp/x"), micActive: false)
        let (r3, _) = SkydiveControlFSM.reduce(state: stagedIdle, event: .focusTargetChanged)
        XCTAssertEqual(r3.phase, .idle)
        XCTAssertFalse(r3.micActive)
    }

    func testFocusTargetIdentityNormalizesTransientEditorDotsStatusIconsAndTerminalGeometry() {
        // VS Code unsaved dot ● toggling during auto-save must NOT look like a focus switch
        let dirty = FocusTargetIdentity(bundleIdentifier: "com.microsoft.VSCode", appName: "Code", windowTitle: "● SpeechInputBackend.swift — skydive")
        let clean = FocusTargetIdentity(bundleIdentifier: "com.microsoft.VSCode", appName: "Code", windowTitle: "SpeechInputBackend.swift — skydive")
        XCTAssertEqual(dirty, clean)

        // Terminal window resize geometry suffix ("— 120×40" vs "— 145x42") must NOT drop active dictation
        let termSmall = FocusTargetIdentity(bundleIdentifier: "com.apple.Terminal", appName: "Terminal", windowTitle: "skydive — zsh — 120×40")
        let termLarge = FocusTargetIdentity(bundleIdentifier: "com.apple.Terminal", appName: "Terminal", windowTitle: "skydive — zsh — 145x42")
        XCTAssertEqual(termSmall, termLarge)

        // CLI status glyph ticks (⏳ / ✓ / braille spinner) must normalize identically while distinct tabs remain distinct
        let working = FocusTargetIdentity(bundleIdentifier: "com.apple.Terminal", appName: "Terminal", windowTitle: "⏳ Antigravity CLI · Skydive")
        let done = FocusTargetIdentity(bundleIdentifier: "com.apple.Terminal", appName: "Terminal", windowTitle: "✓ Antigravity CLI · Skydive")
        let otherTab = FocusTargetIdentity(bundleIdentifier: "com.apple.Terminal", appName: "Terminal", windowTitle: "✓ Antigravity CLI · OtherRepo")
        XCTAssertEqual(working, done)
        XCTAssertNotEqual(done, otherTab)
    }

    func testFocusTargetIdentityNormalizationEdgeCasesHashabilityAndWindowIDFocusedTabMatching() {
        // 1. macOS Terminal active-process & subprocess chains ("— agy ▸ Python", "— agy ▸ ssh", "— agy", "— -zsh")
        //    must normalize identically so running commands in an active terminal never wipes dictation.
        let termIdle = FocusTargetIdentity(
            bundleIdentifier: "com.apple.Terminal",
            appName: "Terminal",
            windowTitle: "demo-job-queue — Antigravity CLI · Fix crashing worker — agy — 114×38",
            isTerminalOrAgentPrompt: true
        )
        let termAgyChild = FocusTargetIdentity(
            bundleIdentifier: "com.apple.Terminal",
            appName: "Terminal",
            windowTitle: "demo-job-queue — Antigravity CLI · Fix crashing worker — agy ▸ agy — 114×38",
            isTerminalOrAgentPrompt: true
        )
        let termPythonChild = FocusTargetIdentity(
            bundleIdentifier: "com.apple.Terminal",
            appName: "Terminal",
            windowTitle: "demo-job-queue — Antigravity CLI · Fix crashing worker — agy ▸ Python — 114×38",
            isTerminalOrAgentPrompt: true
        )
        let termSSHChild = FocusTargetIdentity(
            bundleIdentifier: "com.apple.Terminal",
            appName: "Terminal",
            windowTitle: "demo-job-queue — Antigravity CLI · Fix crashing worker — ssh build-server — 114×38",
            isTerminalOrAgentPrompt: true
        )
        let termOtherSession = FocusTargetIdentity(
            bundleIdentifier: "com.apple.Terminal",
            appName: "Terminal",
            windowTitle: "demo-ml-pipeline — Antigravity CLI · ML Pipeline Regression Analysis — agy — 92×55",
            isTerminalOrAgentPrompt: true
        )
        XCTAssertEqual(termIdle, termAgyChild)
        XCTAssertEqual(termAgyChild, termPythonChild)
        XCTAssertEqual(termPythonChild, termSSHChild)
        XCTAssertEqual(Set([termIdle, termAgyChild, termPythonChild, termSSHChild]).count, 1)
        XCTAssertNotEqual(termIdle, termOtherSession)

        // 2. Dingbat/star CLI spinners (✵, ✳, ✶, ✻, ✦) & unread notification badges ((1), (99+), [3])
        let star1 = FocusTargetIdentity(bundleIdentifier: "com.apple.Terminal", appName: "Terminal", windowTitle: "✵ skydive — agy", isTerminalOrAgentPrompt: true)
        let star2 = FocusTargetIdentity(bundleIdentifier: "com.apple.Terminal", appName: "Terminal", windowTitle: "✻ skydive — agy", isTerminalOrAgentPrompt: true)
        XCTAssertEqual(star1, star2)
        XCTAssertEqual(star1.hashValue, star2.hashValue)

        let slack1 = FocusTargetIdentity(bundleIdentifier: "com.tinyspeck.slackmacgap", appName: "Slack", windowTitle: "(1) #engineering — Slack")
        let slack99 = FocusTargetIdentity(bundleIdentifier: "com.tinyspeck.slackmacgap", appName: "Slack", windowTitle: "(99+) #engineering — Slack")
        let slackClean = FocusTargetIdentity(bundleIdentifier: "com.tinyspeck.slackmacgap", appName: "Slack", windowTitle: "#engineering — Slack")
        XCTAssertEqual(slack1, slack99)
        XCTAssertEqual(slack99, slackClean)
        XCTAssertEqual(Set([slack1, slack99, slackClean]).count, 1)

        // Edge case: pure badge with no trailing title must NOT collapse to empty string
        XCTAssertEqual(FocusTargetIdentity.normalizeWindowTitle("(3)"), "(3)")
        XCTAssertEqual(FocusTargetIdentity.normalizeWindowTitle(""), "")

        // 3. OS-native windowID + tab slot identity: Hashable soundness even when windowTitle & bounds differ
        let osWinA = FocusTargetIdentity(
            bundleIdentifier: "com.apple.Terminal",
            appName: "Terminal",
            windowTitle: "skydive — Antigravity CLI — agy — 114×38",
            isTerminalOrAgentPrompt: true,
            windowBounds: CodableRect(x: 225, y: 354, width: 1063, height: 768),
            windowID: 74,
            selectedTabIndex: 1,
            tabCount: 1
        )
        let osWinARenamedResized = FocusTargetIdentity(
            bundleIdentifier: "com.apple.Terminal",
            appName: "Terminal",
            windowTitle: "skydive — Antigravity CLI · Update release notes — agy ▸ swift-frontend — 120×40",
            isTerminalOrAgentPrompt: true,
            windowBounds: CodableRect(x: 230, y: 350, width: 1100, height: 800),
            windowID: 74,
            selectedTabIndex: 1,
            tabCount: 1
        )
        let osWinBStacked = FocusTargetIdentity(
            bundleIdentifier: "com.apple.Terminal",
            appName: "Terminal",
            windowTitle: "skydive — Antigravity CLI — agy — 114×38",
            isTerminalOrAgentPrompt: true,
            windowBounds: CodableRect(x: 225, y: 354, width: 1063, height: 768),
            windowID: 69,
            selectedTabIndex: 1,
            tabCount: 1
        )
        XCTAssertEqual(osWinA, osWinARenamedResized)
        XCTAssertEqual(osWinA.hashValue, osWinARenamedResized.hashValue)
        XCTAssertEqual(osWinA.sessionKey, osWinARenamedResized.sessionKey)
        XCTAssertEqual(Set([osWinA, osWinARenamedResized]).count, 1)
        XCTAssertNotEqual(osWinA, osWinBStacked, "Distinct OS windowIDs stacked at identical bounds must remain distinct")

        // 4. WorkspaceSnapshot.focusedTerminalTab matches by windowID + selectedTabIndex even after subprocess title drift
        let tab74 = TerminalTabSnapshot(
            windowID: 74,
            tabIndex: 1,
            windowTitle: "demo-job-queue — Antigravity CLI · Fix crashing worker — agy ▸ agy — 114×38",
            isSelected: true,
            isFrontmost: false,
            appBundleID: "com.apple.Terminal",
            appName: "Terminal"
        )
        let tab69 = TerminalTabSnapshot(
            windowID: 69,
            tabIndex: 1,
            windowTitle: "skydive — Antigravity CLI — agy — 114×38",
            isSelected: true,
            isFrontmost: true,
            appBundleID: "com.apple.Terminal",
            appName: "Terminal"
        )
        let snap = WorkspaceSnapshot(
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "demo-job-queue — Antigravity CLI · Fix crashing worker — agy ▸ Python — 114×38",
                isEditable: true,
                isTerminalOrAgentPrompt: true,
                windowID: 74,
                selectedTabIndex: 1,
                tabCount: 1
            ),
            terminalTabs: [tab69, tab74]
        )
        XCTAssertEqual(snap.focusedTerminalTab?.windowID, 74)
    }

    @MainActor
    func testTerminalSubprocessTitleChurnDoesNotDropActiveDictationOrCancelTranscription() async {
        // Reproduces the failure where Terminal.app mutated its window title
        // ("— agy ▸ agy" -> "— agy ▸ Python" -> "— agy ▸ ssh" -> "— agy ▸ osascript") while an agent
        // executed commands in the focused terminal during active dictation.
        let bounds = CodableRect(x: 225, y: 354, width: 1063, height: 768)
        let cursorMock = MutableCursorInspectorMock(
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "demo-job-queue — Antigravity CLI · Fix crashing worker — agy — 114×38",
                elementRole: "AXTextArea",
                isEditable: true,
                isTerminalOrAgentPrompt: true,
                windowBounds: bounds
            )
        )
        let terminalMock = MutableTerminalProviderMock(
            tabs: [
                TerminalTabSnapshot(
                    windowID: 74,
                    tabIndex: 1,
                    windowTitle: "demo-job-queue — Antigravity CLI · Fix crashing worker — agy — 114×38",
                    isSelected: true,
                    isFrontmost: true,
                    visibleContents: "Rebuilding worker venv",
                    bounds: bounds,
                    appBundleID: "com.apple.Terminal",
                    appName: "Terminal"
                ),
            ]
        )
        let speechMock = ContextTrackingSpeechInputMock()
        let injectorMock = ContextTrackingInjectorMock()
        let slowLLM = SlowDelayRefineBackendMock(delayNanoseconds: 120_000_000)

        let orchestrator = SkydiveOrchestrator(
            backend: slowLLM,
            speechInput: speechMock,
            speechOutput: ContextTestSilentOutput(),
            cursorInspector: cursorMock,
            textInjector: injectorMock,
            terminalProvider: terminalMock,
            antigravityClient: ContextTestEmptyAntigravityClient(),
            screenCapture: nil,
            focusChangeDebounceNanoseconds: 0,
            flightRecorder: InteractionFlightRecorder(
                rootDirectory: FileManager.default.temporaryDirectory
                    .appendingPathComponent("skydive-subprocess-churn-\(UUID().uuidString)")
            ),
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: true
        )

        _ = await orchestrator.refreshWorkspaceSnapshot()
        let terminalCallsBefore = await terminalMock.listCallCount
        await orchestrator.handlePrimaryHotkey()
        XCTAssertTrue(orchestrator.state.isListening)

        // Start a real utterance entering slow LLM refinement while Terminal.app rapidly churns subprocess titles!
        await speechMock.emitPartial("remove the old cache folder from the staging servers")
        try? await Task.sleep(nanoseconds: 25_000_000)

        let utteranceTask = Task {
            await orchestrator.handleSpeechEvent(.finalTranscript("remove the old cache folder from the staging servers"))
        }
        try? await Task.sleep(nanoseconds: 20_000_000)

        let churnTitles = [
            "demo-job-queue — Antigravity CLI · Fix crashing worker — agy ▸ agy — 114×38",
            "demo-job-queue — Antigravity CLI · Fix crashing worker — agy ▸ Python — 114×38",
            "demo-job-queue — Antigravity CLI · Fix crashing worker — agy ▸ ssh — 114×38",
            "demo-job-queue — Antigravity CLI · Fix crashing worker — agy ▸ osascript — 114×38",
            "demo-job-queue — Antigravity CLI · Fix crashing worker — agy ▸ swift-frontend — 114×38",
            "demo-job-queue — Antigravity CLI · Fix crashing worker — -zsh — 114×38",
        ]
        for title in churnTitles {
            await cursorMock.setCursor(
                CursorContext(
                    appName: "Terminal",
                    bundleIdentifier: "com.apple.Terminal",
                    windowTitle: title,
                    elementRole: "AXTextArea",
                    isEditable: true,
                    isTerminalOrAgentPrompt: true,
                    windowBounds: bounds
                )
            )
            await orchestrator.handleFocusChange(
                FocusChangeEvent(trigger: .windowTitleChanged, bundleIdentifier: "com.apple.Terminal", appName: "Terminal")
            )
        }

        await utteranceTask.value

        let resets = await speechMock.focusResetCount
        XCTAssertEqual(resets, 0, "Subprocess title churn in the same Terminal window MUST NEVER reset STT audio")
        let terminalCallsAfter = await terminalMock.listCallCount
        XCTAssertEqual(terminalCallsAfter, terminalCallsBefore, "Volatile subprocess title churn must not spam Terminal osascript refreshes")
        let injected = await injectorMock.records
        XCTAssertEqual(injected.count, 1, "In-flight transcription must complete and inject despite rapid Terminal subprocess title updates")

        await orchestrator.handlePrimaryHotkey()
    }

    @MainActor
    func testSameOSWindowAndTabPreservesDictationOnOSCTitleChangeWhileStackedWindowOrTabSwitchResets() async {
        let stackedBounds = CodableRect(x: 225, y: 354, width: 1063, height: 768)
        let resizedBounds = CodableRect(x: 240, y: 360, width: 1120, height: 810)
        let cursorMock = MutableCursorInspectorMock(
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "skydive — Antigravity CLI — agy — 114×38",
                elementRole: "AXTextArea",
                isEditable: true,
                isTerminalOrAgentPrompt: true,
                windowBounds: stackedBounds,
                windowID: 74,
                selectedTabIndex: 1,
                tabCount: 1
            )
        )
        let speechMock = ContextTrackingSpeechInputMock()
        let injectorMock = ContextTrackingInjectorMock()

        let orchestrator = SkydiveOrchestrator(
            backend: ContextTestNoOpLLMBackend(),
            speechInput: speechMock,
            speechOutput: ContextTestSilentOutput(),
            cursorInspector: cursorMock,
            textInjector: injectorMock,
            terminalProvider: MutableTerminalProviderMock(tabs: []),
            antigravityClient: ContextTestEmptyAntigravityClient(),
            screenCapture: nil,
            focusChangeDebounceNanoseconds: 0,
            flightRecorder: InteractionFlightRecorder(
                rootDirectory: FileManager.default.temporaryDirectory
                    .appendingPathComponent("skydive-os-window-tab-\(UUID().uuidString)")
            ),
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false
        )

        _ = await orchestrator.refreshWorkspaceSnapshot()
        await orchestrator.handlePrimaryHotkey()
        await speechMock.emitPartial("keep this speech alive")
        try? await Task.sleep(nanoseconds: 25_000_000)

        // 1. Same OS window (74) & same single tab (1/1): dramatic OSC title update + window resize MUST NOT reset!
        await cursorMock.setCursor(
            CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "skydive — Antigravity CLI · Update release notes — agy ▸ swift — 128×42",
                elementRole: "AXTextArea",
                isEditable: true,
                isTerminalOrAgentPrompt: true,
                windowBounds: resizedBounds,
                windowID: 74,
                selectedTabIndex: 1,
                tabCount: 1
            )
        )
        await orchestrator.handleFocusChange(
            FocusChangeEvent(trigger: .windowTitleChanged, bundleIdentifier: "com.apple.Terminal", appName: "Terminal")
        )
        var resets = await speechMock.focusResetCount
        XCTAssertEqual(resets, 0, "In-place OSC title update & resize on same OS window/tab must NOT reset dictation")
        XCTAssertEqual(orchestrator.state.livePartialTranscript, "keep this speech alive")

        await orchestrator.handleSpeechEvent(.finalTranscript("Still in window 74."))
        var injected = await injectorMock.records
        XCTAssertEqual(injected.map(\.text), ["Still in window 74."])

        // 2. Real switch to a DIFFERENT stacked Terminal window (windowID 69) at IDENTICAL bounds & title -> MUST reset!
        await speechMock.emitPartial("stale window 74 partial")
        try? await Task.sleep(nanoseconds: 25_000_000)
        await cursorMock.setCursor(
            CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "skydive — Antigravity CLI · Update release notes — agy ▸ swift — 128×42",
                elementRole: "AXTextArea",
                isEditable: true,
                isTerminalOrAgentPrompt: true,
                windowBounds: resizedBounds,
                windowID: 69,
                selectedTabIndex: 1,
                tabCount: 1
            )
        )
        await orchestrator.handleFocusChange(
            FocusChangeEvent(trigger: .focusedWindowChanged, bundleIdentifier: "com.apple.Terminal", appName: "Terminal")
        )
        resets = await speechMock.focusResetCount
        XCTAssertEqual(resets, 1, "Switching to a stacked window with different windowID MUST reset STT")
        XCTAssertEqual(orchestrator.state.livePartialTranscript, "")

        // 3. Opening a new tab (Cmd+T) inside window 69 (tabCount 1->2, selectedTabIndex 1->2) -> MUST reset!
        await cursorMock.setCursor(
            CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "skydive — -zsh — 128×42",
                elementRole: "AXTextArea",
                isEditable: true,
                isTerminalOrAgentPrompt: true,
                windowBounds: resizedBounds,
                windowID: 69,
                selectedTabIndex: 2,
                tabCount: 2
            )
        )
        await orchestrator.handleFocusChange(
            FocusChangeEvent(trigger: .windowTitleChanged, bundleIdentifier: "com.apple.Terminal", appName: "Terminal")
        )
        resets = await speechMock.focusResetCount
        XCTAssertEqual(resets, 2, "Opening a new tab inside the same window MUST reset STT")

        // 4. Switching tabs inside window 69 (selectedTabIndex 2->1) -> MUST reset!
        await cursorMock.setCursor(
            CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "skydive — Antigravity CLI — agy — 128×42",
                elementRole: "AXTextArea",
                isEditable: true,
                isTerminalOrAgentPrompt: true,
                windowBounds: resizedBounds,
                windowID: 69,
                selectedTabIndex: 1,
                tabCount: 2
            )
        )
        await orchestrator.handleFocusChange(
            FocusChangeEvent(trigger: .windowTitleChanged, bundleIdentifier: "com.apple.Terminal", appName: "Terminal")
        )
        resets = await speechMock.focusResetCount
        XCTAssertEqual(resets, 3, "Switching tabs inside the same window MUST reset STT")

        // 5. Fresh speech in Tab 1 of Window 69 MUST inject cleanly without stray leading space!
        await orchestrator.handleSpeechEvent(.finalTranscript("Fresh tab 1 command."))
        injected = await injectorMock.records
        XCTAssertEqual(injected.map(\.text), ["Still in window 74.", "Fresh tab 1 command."])

        await orchestrator.handlePrimaryHotkey()
    }
}

// MARK: - Local Test Doubles

@MainActor
private final class ManualFocusObserverMock: WorkspaceFocusObserver {
    private(set) var isObserving = false
    private var handler: (@MainActor (FocusChangeEvent) -> Void)?

    func startObserving(onFocusChange: @escaping @MainActor (FocusChangeEvent) -> Void) {
        isObserving = true
        handler = onFocusChange
    }

    func stopObserving() {
        isObserving = false
        handler = nil
    }

    func emit(_ event: FocusChangeEvent) {
        guard isObserving else { return }
        handler?(event)
    }
}

private actor MutableCursorInspectorMock: CursorInspector {
    private var cursor: CursorContext
    init(cursor: CursorContext) { self.cursor = cursor }
    func setCursor(_ next: CursorContext) { cursor = next }
    func inspectFocusedCursor() async -> CursorContext { cursor }
    nonisolated func isAccessibilityTrusted() -> Bool { true }
}

private actor MutableTerminalProviderMock: TerminalSurfaceProvider {
    private var tabs: [TerminalTabSnapshot]
    private(set) var listCallCount: Int = 0
    init(tabs: [TerminalTabSnapshot]) { self.tabs = tabs }
    func setTabs(_ next: [TerminalTabSnapshot]) { tabs = next }
    func listTerminalTabs() async -> [TerminalTabSnapshot] {
        listCallCount += 1
        return tabs
    }
    func focusWindow(windowID: Int, tabIndex: Int?, appBundleID: String?) async -> CodableRect? {
        tabs.first(where: { $0.windowID == windowID })?.bounds
    }
    func openCommandInNewTerminalTab(command: String) async throws {}
}

private actor SequencedDelayTerminalProviderMock: TerminalSurfaceProvider {
    private let responses: [(delayNanoseconds: UInt64, tabs: [TerminalTabSnapshot])]
    private var nextIndex: Int = 0

    init(responses: [(delayNanoseconds: UInt64, tabs: [TerminalTabSnapshot])]) {
        self.responses = responses
    }

    func listTerminalTabs() async -> [TerminalTabSnapshot] {
        let idx = min(nextIndex, max(0, responses.count - 1))
        nextIndex += 1
        guard !responses.isEmpty else { return [] }
        let entry = responses[idx]
        if entry.delayNanoseconds > 0 {
            try? await Task.sleep(nanoseconds: entry.delayNanoseconds)
        }
        return entry.tabs
    }

    func focusWindow(windowID: Int, tabIndex: Int?, appBundleID: String?) async -> CodableRect? { nil }
    func openCommandInNewTerminalTab(command: String) async throws {}
}

private actor ContextTrackingSpeechInputMock: SpeechInputBackend {
    nonisolated let backendName = "ContextTrackingMock"
    private(set) var focusResetCount: Int = 0
    private var handler: (@Sendable (SpeechInputEvent) -> Void)?

    func startListening(
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        try await startListening(captureMode: .continuousVAD, onEvent: onEvent)
    }

    func startListening(
        captureMode: SpeechCaptureMode,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        handler = onEvent
    }

    func stopListening() async {
        handler = nil
    }

    func resetTranscriptionForFocusChange() async {
        focusResetCount += 1
    }

    func emitPartial(_ text: String) {
        handler?(.partialTranscript(text))
    }

    func emitFinal(_ text: String) {
        handler?(.finalTranscript(text))
    }
}

private final class LockedEventRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [SpeechInputEvent] = []
    var events: [SpeechInputEvent] {
        lock.lock()
        defer { lock.unlock() }
        return storage
    }
    func append(_ event: SpeechInputEvent) {
        lock.lock()
        storage.append(event)
        lock.unlock()
    }
}

private actor SlowDelayRefineBackendMock: StochasticModelBackend {
    nonisolated let backendName = "SlowDelayRefineMock"
    let delayNanoseconds: UInt64
    init(delayNanoseconds: UInt64) { self.delayNanoseconds = delayNanoseconds }

    func checkHealth() async -> StochasticBackendStatus {
        StochasticBackendStatus(backendName: backendName, isAvailable: true, detail: "ok", activeModel: "mock")
    }

    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        try? await Task.sleep(nanoseconds: delayNanoseconds)
        if T.self == SpeechRefinementOutput.self {
            return SpeechRefinementOutput(
                isMeaningfulSpeech: true,
                cleanedText: "Refined stale text.",
                removedFillersCount: 0,
                detectedSelfCorrection: false
            ) as! T
        }
        throw StochasticBackendError.backendUnavailable("Unexpected schema \(T.schemaName)")
    }
}

private actor ContextTrackingInjectorMock: TextInjector {
    struct Record: Sendable, Equatable {
        let text: String
        let submit: Bool
    }
    private(set) var records: [Record] = []

    func inject(text: String, submit: Bool, cursor: CursorContext) async throws -> TextInjectionResult {
        records.append(Record(text: text, submit: submit))
        return TextInjectionResult(method: .pasteboardCmdV, submittedReturn: submit, restoredPasteboard: true)
    }

    func submitCurrentInput() async throws -> TextInjectionResult {
        TextInjectionResult(method: .submitReturnOnly, submittedReturn: true)
    }
}

private actor ContextTestNoOpLLMBackend: StochasticModelBackend {
    nonisolated let backendName = "ContextTestNoOpLLM"
    func checkHealth() async -> StochasticBackendStatus {
        StochasticBackendStatus(backendName: backendName, isAvailable: true, detail: "ok", activeModel: "mock")
    }
    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        throw StochasticBackendError.backendUnavailable("Not invoked in raw streaming test")
    }
}

private actor ContextTestSilentOutput: SpeechOutputBackend {
    nonisolated let backendName = "ContextTestSilent"
    var isSpeaking: Bool { false }
    func speak(_ text: String, rate: Float?) async {}
    func stopImmediately() async {}
}

private struct ContextTestEmptyAntigravityClient: AntigravitySessionClient {
    func listSessions(limit: Int, includeArchived: Bool) async -> [AntigravitySessionSnapshot] { [] }
    func getSession(conversationID: String) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: conversationID, title: "")
    }
    func createSession(title: String?, prompt: String?, tags: [String]) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: "mock", title: title ?? "")
    }
    func updateSession(conversationID: String, title: String?, pinned: Bool?, starred: Bool?, archived: Bool?) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: conversationID, title: title ?? "")
    }
    func buildResumeCommand(conversationID: String?) -> String { "agy" }
}
