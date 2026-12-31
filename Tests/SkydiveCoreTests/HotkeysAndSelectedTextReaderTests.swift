import Foundation
import XCTest
@testable import SkydiveCore

final class HotkeysAndSelectedTextReaderTests: XCTestCase {
    // MARK: - Version Consistency

    func testVersionMatchesVersionFile() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let versionText = try String(contentsOf: repoRoot.appendingPathComponent("VERSION"), encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        XCTAssertFalse(versionText.isEmpty)
        XCTAssertEqual(SkydiveBuildInfo.defaultVersion, versionText)
        let parsed = try XCTUnwrap(SemanticVersion.parse(versionText))
        XCTAssertTrue(parsed.isMajorMinorRelease, "VERSION must be a major.minor release (X.Y.0), got \(versionText)")
        XCTAssertTrue(GitHubPublicParsers.isTrackedMajorMinorReleaseTag("v\(versionText)"))
    }

    // MARK: - All-Action Configurable Hotkeys & Matcher

    func testDefaultBindingsCoverAllFourConfigurableActions() {
        let cfg = SkydiveHotkeyConfiguration.default
        var matcher = GlobalHotkeyEventMatcher(bindings: cfg.buildBindings())

        // 1. Primary voice toggle (Fn + Space)
        let primary = matcher.handleKeyEvent(keyCode: HotkeyChord.spacebarKeyCode, kind: .keyDown, modifiers: [.fn])
        XCTAssertTrue(primary.shouldConsumeEvent)
        XCTAssertEqual(primary.triggeredAction, .primaryVoiceToggle)
        // Autorepeat swallowed without duplicate trigger
        let repeatEvt = matcher.handleKeyEvent(keyCode: HotkeyChord.spacebarKeyCode, kind: .keyDown, modifiers: [.fn], isAutorepeat: true)
        XCTAssertTrue(repeatEvt.shouldConsumeEvent)
        XCTAssertNil(repeatEvt.triggeredAction)
        // Orphaned keyUp consumed even after modifiers released
        let upEvt = matcher.handleKeyEvent(keyCode: HotkeyChord.spacebarKeyCode, kind: .keyUp, modifiers: [])
        XCTAssertTrue(upEvt.shouldConsumeEvent)

        // 2. Read selected text (Option + Shift + R) — works with both Left and Right Option
        let readLeft = matcher.handleKeyEvent(keyCode: HotkeyChord.keyRCode, kind: .keyDown, modifiers: [.option, .shift], optionSide: .left)
        XCTAssertEqual(readLeft.triggeredAction, .readSelectedText)
        XCTAssertTrue(matcher.handleKeyEvent(keyCode: HotkeyChord.keyRCode, kind: .keyUp, modifiers: []).shouldConsumeEvent)

        let readRight = matcher.handleKeyEvent(keyCode: HotkeyChord.keyRCode, kind: .keyDown, modifiers: [.option, .shift], optionSide: .right)
        XCTAssertEqual(readRight.triggeredAction, .readSelectedText)
        XCTAssertTrue(matcher.handleKeyEvent(keyCode: HotkeyChord.keyRCode, kind: .keyUp, modifiers: []).shouldConsumeEvent)

        // 3. Switch mode (Option + Shift + Space)
        XCTAssertEqual(
            matcher.handleKeyEvent(keyCode: HotkeyChord.spacebarKeyCode, kind: .keyDown, modifiers: [.option, .shift]).triggeredAction,
            .toggleInteractionMode
        )
        _ = matcher.handleKeyEvent(keyCode: HotkeyChord.spacebarKeyCode, kind: .keyUp, modifiers: [])

        // 4. Flag last interaction (Option + Shift + F)
        XCTAssertEqual(
            matcher.handleKeyEvent(keyCode: HotkeyChord.keyFCode, kind: .keyDown, modifiers: [.option, .shift]).triggeredAction,
            .flagLastInteraction
        )
    }

    func testRebindingConflictsResetAndLegacyMigration() throws {
        var cfg = SkydiveHotkeyConfiguration.default
        let f8 = HotkeyChord(keyCode: 100, modifiers: [], displayName: "F8")
        let ctrlOptR = HotkeyChord(keyCode: HotkeyChord.keyRCode, modifiers: [.control, .option], displayName: "Ctrl + Option + R")
        let optK = HotkeyChord(keyCode: 40, modifiers: [.option], displayName: "Option + K")

        // Rebind Read Selected Text to F8
        cfg.setChord(f8, optionSide: .left, for: .readSelectedText)
        XCTAssertTrue(cfg.isCustomized(action: .readSelectedText))
        XCTAssertNil(cfg.optionSide(for: .readSelectedText))

        // Multi-modifier Option chord normalizes optionSide to nil
        cfg.setChord(ctrlOptR, optionSide: .right, for: .flagLastInteraction)
        XCTAssertNil(cfg.optionSide(for: .flagLastInteraction))

        // Single-modifier Option chord preserves side
        cfg.setChord(optK, optionSide: .left, for: .toggleInteractionMode)
        XCTAssertEqual(cfg.optionSide(for: .toggleInteractionMode), .left)

        var matcher = GlobalHotkeyEventMatcher(bindings: cfg.buildBindings())
        // Old Option+Shift+R passes through
        XCTAssertEqual(
            matcher.handleKeyEvent(keyCode: HotkeyChord.keyRCode, kind: .keyDown, modifiers: [.option, .shift]),
            .passThrough
        )
        // New F8 triggers readSelectedText
        XCTAssertEqual(
            matcher.handleKeyEvent(keyCode: 100, kind: .keyDown, modifiers: []).triggeredAction,
            .readSelectedText
        )
        // Ctrl+Option+R fires with either side
        XCTAssertEqual(
            matcher.handleKeyEvent(keyCode: HotkeyChord.keyRCode, kind: .keyDown, modifiers: [.control, .option], optionSide: .left).triggeredAction,
            .flagLastInteraction
        )
        // Option+K strictly requires left Option
        XCTAssertEqual(
            matcher.handleKeyEvent(keyCode: 40, kind: .keyDown, modifiers: [.option], optionSide: .right),
            .passThrough
        )
        XCTAssertEqual(
            matcher.handleKeyEvent(keyCode: 40, kind: .keyDown, modifiers: [.option], optionSide: .left).triggeredAction,
            .toggleInteractionMode
        )

        // Conflict detection ignores self and catches collisions
        XCTAssertNil(cfg.conflictingAction(for: f8, optionSide: nil, excluding: .readSelectedText))
        XCTAssertEqual(cfg.conflictingAction(for: f8, optionSide: nil, excluding: .flagLastInteraction), .readSelectedText)
        XCTAssertEqual(cfg.conflictingAction(for: ctrlOptR, optionSide: .left, excluding: .readSelectedText), .flagLastInteraction)

        // Single-action reset leaves other customizations intact
        cfg.resetChord(for: .readSelectedText)
        XCTAssertFalse(cfg.isCustomized(action: .readSelectedText))
        XCTAssertTrue(cfg.isCustomized(action: .flagLastInteraction))
        XCTAssertTrue(cfg.isCustomized(action: .toggleInteractionMode))

        // Carbon modifier mapping
        XCTAssertNil(HotkeyKeyCodeCatalog.carbonModifiers(for: [.fn, .option]))
        XCTAssertEqual(HotkeyKeyCodeCatalog.carbonModifiers(for: [.option, .shift]), 2048 | 512)
        XCTAssertEqual(HotkeyKeyCodeCatalog.carbonModifiers(for: [.command, .control]), 256 | 4096)
        XCTAssertEqual(HotkeyKeyCodeCatalog.carbonModifiers(for: []), 0)

        // Legacy v0.4.0 JSON migration
        let legacyJSON = """
        {
          "defaultPrimaryChord": { "keyCode": 49, "modifiers": 1, "displayName": "Fn + Space" },
          "keyboardOverrides": [],
          "enablePerKeyboardOverrides": true,
          "syncWithKarabiner": false
        }
        """
        let migrated = try JSONDecoder().decode(SkydiveHotkeyConfiguration.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(migrated.readSelectedTextChord, .optionShiftR)
        XCTAssertEqual(migrated.toggleInteractionModeChord, .optionShiftSpace)
        XCTAssertEqual(migrated.flagLastInteractionChord, .optionShiftF)
        XCTAssertFalse(migrated.syncWithKarabiner)
    }

    // MARK: - Apple-Native SelectedTextReader Edge Cases

    func testSelectedTextReaderAXTiersAndClipboardFallback() async {
        // Tier 1: Direct AX skips pasteboard entirely
        let pbDirect = MockReaderPasteboard(items: [PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data("keep".utf8)])], initialCount: 10)
        let copyCounter = CopyCallCounter()
        let directReader = AppleNativeSelectedTextCaptureProvider(
            axReader: { ("Hello AX Direct", .accessibilityDirect, "Notes") },
            pasteboard: pbDirect,
            copyKeystroke: { await copyCounter.increment() }
        )
        let r1 = await directReader.captureSelectedText()
        XCTAssertEqual(r1.text, "Hello AX Direct")
        XCTAssertEqual(r1.source, .accessibilityDirect)
        XCTAssertEqual(r1.appName, "Notes")
        XCTAssertFalse(r1.restoredPasteboard)
        let directCopies = await copyCounter.count
        XCTAssertEqual(directCopies, 0)

        // Tier 2 & 3 pass through without clipboard touch
        let paramReader = AppleNativeSelectedTextCaptureProvider(
            axReader: { ("Range text", .accessibilityParameterizedRange, "Xcode") },
            pasteboard: pbDirect,
            copyKeystroke: { await copyCounter.increment() }
        )
        let paramResult = await paramReader.captureSelectedText()
        XCTAssertEqual(paramResult.source, .accessibilityParameterizedRange)

        let webReader = AppleNativeSelectedTextCaptureProvider(
            axReader: { ("Safari paragraph", .accessibilityWebMarkerRange, "Safari") },
            pasteboard: pbDirect,
            copyKeystroke: { await copyCounter.increment() }
        )
        let webResult = await webReader.captureSelectedText()
        XCTAssertEqual(webResult.source, .accessibilityWebMarkerRange)

        // Tier 4: Clipboard fallback restores multi-UTI clipboard intact
        let original = [
            PasteboardItemSnapshot(payloads: [
                "public.utf8-plain-text": Data("Original clipboard".utf8),
                "public.html": Data("<b>Original</b>".utf8),
            ])
        ]
        let pbFallback = MockReaderPasteboard(items: original, initialCount: 5)
        let fallbackReader = AppleNativeSelectedTextCaptureProvider(
            axReader: { ("", .none, "PDFViewer") },
            pasteboard: pbFallback,
            copyKeystroke: {
                await pbFallback.simulateAppCopy("Copied PDF passage")
            },
            pollIntervalNanoseconds: 1_000_000,
            maxPollAttempts: 3
        )
        let r4 = await fallbackReader.captureSelectedText()
        XCTAssertEqual(r4.text, "Copied PDF passage")
        XCTAssertEqual(r4.source, .pasteboardCopyFallback)
        XCTAssertTrue(r4.restoredPasteboard)
        let restoredAfter = await pbFallback.currentItems
        XCTAssertEqual(restoredAfter, original)

        // Empty selection: changeCount never moves -> clipboard untouched, returns .none
        let pbEmpty = MockReaderPasteboard(items: original, initialCount: 7)
        let emptyReader = AppleNativeSelectedTextCaptureProvider(
            axReader: { ("", .none, "Finder") },
            pasteboard: pbEmpty,
            copyKeystroke: {},
            pollIntervalNanoseconds: 1_000_000,
            maxPollAttempts: 2
        )
        let rEmpty = await emptyReader.captureSelectedText()
        XCTAssertTrue(rEmpty.isEmpty)
        XCTAssertEqual(rEmpty.source, .none)
        XCTAssertFalse(rEmpty.restoredPasteboard)
        let restoreCallsEmpty = await pbEmpty.restoreCalls
        XCTAssertEqual(restoreCallsEmpty, 0)

        // Whitespace-only copied text -> restores clipboard and returns .none
        let pbWS = MockReaderPasteboard(items: original, initialCount: 9)
        let wsReader = AppleNativeSelectedTextCaptureProvider(
            axReader: { ("", .none, "Chrome") },
            pasteboard: pbWS,
            copyKeystroke: { await pbWS.simulateAppCopy("   \n\t  ") },
            pollIntervalNanoseconds: 1_000_000,
            maxPollAttempts: 2
        )
        let rWS = await wsReader.captureSelectedText()
        XCTAssertTrue(rWS.isEmpty)
        XCTAssertTrue(rWS.restoredPasteboard)
        let restoredWS = await pbWS.currentItems
        XCTAssertEqual(restoredWS, original)

        // Disabled fallback never invokes copyKeystroke
        let noFallbackCounter = CopyCallCounter()
        let noFallback = AppleNativeSelectedTextCaptureProvider(
            axReader: { ("", .none, "Terminal") },
            pasteboard: pbEmpty,
            copyKeystroke: { await noFallbackCounter.increment() },
            allowPasteboardFallback: false
        )
        let nfResult = await noFallback.captureSelectedText()
        XCTAssertTrue(nfResult.isEmpty)
        let nfCount = await noFallbackCounter.count
        XCTAssertEqual(nfCount, 0)

        // Throwing copyKeystroke degrades cleanly
        let throwingReader = AppleNativeSelectedTextCaptureProvider(
            axReader: { ("", .none, "App") },
            pasteboard: pbEmpty,
            copyKeystroke: { throw KeystrokeSynthesisError.accessibilityPermissionRequired }
        )
        let throwResult = await throwingReader.captureSelectedText()
        XCTAssertEqual(throwResult.source, .none)
    }

    // MARK: - Orchestrator Reader Mode Toggle & Edge Cases

    @MainActor
    func testOrchestratorReadSelectedTextStartsAndTogglesStop() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-reader-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let mockTTS = MockToggleSpeechOutput()
        let mockCapture = MockSelectedTextProvider(nextResult: .empty(appName: "Notes"))
        let mockObserver = MockSelectionObserver()
        let orchestrator = SkydiveOrchestrator(
            backend: ReaderDummyBackend(),
            speechInput: ReaderDummySpeechInput(),
            speechOutput: mockTTS,
            selectedTextCapture: mockCapture,
            screenCapture: nil,
            selectionObserver: mockObserver,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp
        )

        // Empty selection arms Auto-Read Selection Mode without speaking
        let empty = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertTrue(empty.isEmpty)
        XCTAssertTrue(orchestrator.state.isAutoReadSelectionEnabled)
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertEqual(orchestrator.state.lastOverlayMessage, "Reading mode active — highlight text to read")
        XCTAssertEqual(mockObserver.startCalls, 1)
        XCTAssertEqual(mockObserver.isObserving, true)
        let spokenCount0 = await mockTTS.spokenTexts.count
        XCTAssertEqual(spokenCount0, 0)

        // Pressing hotkey again while armed & idle disarms Auto-Read Mode and stops observer
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertFalse(orchestrator.state.isAutoReadSelectionEnabled)
        XCTAssertEqual(mockObserver.isObserving, false)
        XCTAssertEqual(mockObserver.stopCalls, 1)

        // Non-empty selection arms Auto-Read Mode AND speaks immediately
        await mockCapture.setNext(SelectedTextCaptureResult(text: "Read this aloud.", source: .accessibilityDirect, appName: "Safari"))
        let captured = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertEqual(captured.text, "Read this aloud.")
        XCTAssertTrue(orchestrator.state.isAutoReadSelectionEnabled)
        XCTAssertTrue(orchestrator.state.isSpeaking)
        XCTAssertEqual(orchestrator.state.lastOverlayMessage, "Reading selection (Safari)")
        XCTAssertEqual(mockObserver.startCalls, 2)
        let spokenTexts = await mockTTS.spokenTexts
        XCTAssertEqual(spokenTexts, ["Read this aloud."])

        // Pressing hotkey again while speaking stops playback immediately AND disarms observer
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertFalse(orchestrator.state.isAutoReadSelectionEnabled)
        XCTAssertEqual(mockObserver.isObserving, false)
        let stopCount = await mockTTS.stopCalls
        XCTAssertEqual(stopCount, 2)
    }

    @MainActor
    func testSecondReadHotkeyDuringCaptureAbortsWithoutSpeaking() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-reader-cap-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let mockTTS = MockToggleSpeechOutput()
        let gatedCapture = GatedSelectedTextProvider()
        let orchestrator = SkydiveOrchestrator(
            backend: ReaderDummyBackend(),
            speechInput: ReaderDummySpeechInput(),
            speechOutput: mockTTS,
            selectedTextCapture: gatedCapture,
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp
        )

        let firstPress = Task { @MainActor in
            await orchestrator.handleReadSelectedTextHotkey()
        }
        await gatedCapture.waitUntilCaptureStarted()
        XCTAssertTrue(orchestrator.isReadingActiveOrStarting)

        // Second press arrives while captureSelectedText() is still suspended
        let second = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertTrue(second.isEmpty)
        XCTAssertFalse(orchestrator.isReadingActiveOrStarting)
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertEqual(orchestrator.state.lastOverlayMessage, "Reading stopped")

        // Now capture resolves with non-empty text -> must NOT start speaking
        await gatedCapture.resume(with: SelectedTextCaptureResult(text: "Should never be spoken", source: .accessibilityDirect, appName: "Safari"))
        let firstResult = await firstPress.value
        XCTAssertTrue(firstResult.isEmpty)

        let spokenTexts = await mockTTS.spokenTexts
        XCTAssertTrue(spokenTexts.isEmpty)
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertEqual(orchestrator.fsmContext.phase, .idle)
        XCTAssertEqual(orchestrator.state.lastOverlayMessage, "Reading stopped")
    }

    @MainActor
    func testSecondReadHotkeyWhileSpeakSuspendedStopsAndStaysIdle() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-reader-spk-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let gatedTTS = GatedSpeechOutput()
        let capture = MockSelectedTextProvider(
            nextResult: SelectedTextCaptureResult(text: "Delayed start text.", source: .accessibilityDirect, appName: "Notes")
        )
        let orchestrator = SkydiveOrchestrator(
            backend: ReaderDummyBackend(),
            speechInput: ReaderDummySpeechInput(),
            speechOutput: gatedTTS,
            selectedTextCapture: capture,
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp
        )

        let firstPress = Task { @MainActor in
            await orchestrator.handleReadSelectedTextHotkey()
        }
        await gatedTTS.waitUntilSpeakStarted()
        XCTAssertTrue(orchestrator.isReadingActiveOrStarting)
        XCTAssertTrue(orchestrator.state.isSpeaking)

        // Second press stops immediately while speak() is still suspended
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertFalse(orchestrator.isReadingActiveOrStarting)
        let stopsAfterPress2 = await gatedTTS.stopCalls
        XCTAssertGreaterThanOrEqual(stopsAfterPress2, 1)

        // Unwind speak() -> state must remain stopped and idle
        await gatedTTS.resumeSpeak(stillSpeaking: true)
        _ = await firstPress.value

        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertEqual(orchestrator.fsmContext.phase, .idle)
        let finalSpeaking = await gatedTTS.isSpeaking
        XCTAssertFalse(finalSpeaking)
    }

    @MainActor
    func testImmediateStopReadingTokenLifecycle() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-reader-tok-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let mockTTS = MockToggleSpeechOutput()
        let capture = MockSelectedTextProvider(
            nextResult: SelectedTextCaptureResult(text: "Hello token stop.", source: .accessibilityDirect, appName: "Xcode")
        )
        let orchestrator = SkydiveOrchestrator(
            backend: ReaderDummyBackend(),
            speechInput: ReaderDummySpeechInput(),
            speechOutput: mockTTS,
            selectedTextCapture: capture,
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp
        )

        // Idle -> returns nil
        XCTAssertNil(orchestrator.beginImmediateStopReadingIfActive())

        // Active speaking -> returns non-nil token and synchronously clears state + FSM phase
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertTrue(orchestrator.state.isSpeaking)
        XCTAssertEqual(orchestrator.fsmContext.phase, .speaking(headline: "Reading selection (Xcode)"))

        let token = orchestrator.beginImmediateStopReadingIfActive()
        XCTAssertNotNil(token)
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertEqual(orchestrator.fsmContext.phase, .idle)
        XCTAssertEqual(orchestrator.state.lastOverlayMessage, "Reading stopped")

        if let token {
            await orchestrator.finishImmediateStopReading(token: token)
        }
        let stopCalls = await mockTTS.stopCalls
        XCTAssertEqual(stopCalls, 1)
        let ttsSpeaking = await mockTTS.isSpeaking
        XCTAssertFalse(ttsSpeaking)
    }

    @MainActor
    func testReadHotkeyStopsReadSourceAloudAndPreviewAndNaturalCompletionClearsState() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-reader-src-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let mockTTS = MockToggleSpeechOutput()
        let orchestrator = SkydiveOrchestrator(
            backend: MockReaderJSONBackend(),
            speechInput: ReaderDummySpeechInput(),
            speechOutput: mockTTS,
            selectedTextCapture: MockSelectedTextProvider(nextResult: .empty()),
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp
        )

        // 1. readSourceAloud() -> read hotkey stops it
        _ = await orchestrator.readSourceAloud(source: .allSessionsOverview, speakAudio: true)
        XCTAssertTrue(orchestrator.state.isSpeaking)
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertFalse(orchestrator.state.isSpeaking)
        let stopAfterSource = await mockTTS.stopCalls
        XCTAssertEqual(stopAfterSource, 1)

        // 2. readSourceAloud() natural completion clears state.isSpeaking via speakingMonitorTask
        _ = await orchestrator.readSourceAloud(source: .allSessionsOverview, speakAudio: true)
        XCTAssertTrue(orchestrator.state.isSpeaking)
        await mockTTS.setSpeaking(false)
        for _ in 0..<15 {
            if !orchestrator.state.isSpeaking { break }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertEqual(orchestrator.fsmContext.phase, .idle)

        // 3. previewSpeechVoice() -> read hotkey stops it
        await orchestrator.previewSpeechVoice()
        XCTAssertTrue(orchestrator.state.isSpeaking)
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertFalse(orchestrator.state.isSpeaking)
        let stopAfterPreview = await mockTTS.stopCalls
        XCTAssertEqual(stopAfterPreview, 2)
    }

    @MainActor
    func testSupertonic3BackendMultiChunkStopAndGenerationIsolation() async throws {
        let controller = GatedSupertonic3Controller()
        let playerSpy = ChunkPlayerSpy()
        let cfg = Supertonic3ANEConfiguration(
            modelDirectory: "/nonexistent/supertonic-3-ane",
            maxChunkCharacters: 45
        )
        let backend = Supertonic3NativeANESpeechOutputBackend(
            configuration: cfg,
            engineController: controller,
            testChunkPlayer: { data, gen in
                await playerSpy.play(data: data, generation: gen)
            }
        )

        // Idempotent stop when idle
        await backend.stopImmediately()
        await backend.stopImmediately()
        let idleSpeaking = await backend.isSpeaking
        XCTAssertFalse(idleSpeaking)

        // Part A: Multi-chunk stop during chunk 0 -> chunks 1 & 2 never play
        let multiChunkText = "First sentence is long enough to be chunk zero. Second sentence is another distinct chunk. Third sentence should never play aloud."
        await backend.speak(multiChunkText, rate: nil)
        await playerSpy.waitUntilPlayedCount(atLeast: 1)
        let speakingMid = await backend.isSpeaking
        XCTAssertTrue(speakingMid)

        await backend.stopImmediately()
        await playerSpy.releaseCurrentPlay()
        try await Task.sleep(nanoseconds: 80_000_000)

        let playedCountAfterStop = await playerSpy.playedEvents.count
        XCTAssertEqual(playedCountAfterStop, 1, "Chunks 1 and 2 must never play after stopImmediately()")
        let speakingAfterStop = await backend.isSpeaking
        XCTAssertFalse(speakingAfterStop)

        // Part B: Slow synth #1 -> stop -> start #2 -> slow synth #1 finishes late -> must NOT clobber #2
        await playerSpy.reset()
        await controller.enableGateForNextSynth()
        await backend.speak("Old slow session one.", rate: nil)
        await controller.waitUntilGatedSynthStarted()

        await backend.stopImmediately()
        await backend.speak(multiChunkText, rate: nil)
        await playerSpy.waitUntilPlayedCount(atLeast: 1)
        let gen2 = await playerSpy.playedEvents[0].generation

        // Release old slow synth #1; its defer MUST NOT wipe #2's speakingState or playbackTask
        await controller.releaseGatedSynth()
        try await Task.sleep(nanoseconds: 60_000_000)

        let speakingGen2StillAlive = await backend.isSpeaking
        XCTAssertTrue(speakingGen2StillAlive, "Stale playback #1 defer must not clear active playback #2 state")

        // Now stop #2 -> must cancel #2's loop immediately so chunk 1 never plays
        await backend.stopImmediately()
        await playerSpy.releaseCurrentPlay()
        try await Task.sleep(nanoseconds: 80_000_000)

        let finalEvents = await playerSpy.playedEvents
        XCTAssertEqual(finalEvents.count, 1)
        XCTAssertEqual(finalEvents.first?.generation, gen2)
        let finalSpeaking = await backend.isSpeaking
        XCTAssertFalse(finalSpeaking)
    }

    @MainActor
    func testLocalHTTPBackendMultiChunkStopAndGenerationIsolation() async throws {
        let fakeWAV = PCM16WAVEncoder.encodeMonoWAV(samples: [0.0, 0.1, -0.1, 0.0], sampleRate: 24_000)
        let synthGate = SlowHTTPSynthGate(wavData: fakeWAV)
        let playerSpy = ChunkPlayerSpy()
        let backend = LocalHTTPNeuralTTSBackend(
            maxChunkCharacters: 45,
            firstChunkTargetCharacters: 28,
            testChunkSynthesizer: { text, _, _ in
                await synthGate.synthesize(text: text)
            },
            testChunkPlayer: { data, gen in
                await playerSpy.play(data: data, generation: gen)
            }
        )

        // Idempotent stop when idle
        await backend.stopImmediately()
        await backend.stopImmediately()
        let idleSpeaking = await backend.isSpeaking
        XCTAssertFalse(idleSpeaking)

        let multiChunkText = "Alpha chunk one is long enough to stand alone. Beta chunk two should not play after stop. Gamma chunk three must stay silent."

        // Start slow synth #1 -> stop -> start #2 -> release #1 -> #2 remains active and stoppable
        await synthGate.enableGateForNextCall()
        await backend.speak("Slow HTTP session one.", rate: nil)
        await synthGate.waitUntilGatedCallStarted()

        await backend.stopImmediately()
        await backend.speak(multiChunkText, rate: nil)
        await playerSpy.waitUntilPlayedCount(atLeast: 1)

        await synthGate.releaseGatedCall()
        try await Task.sleep(nanoseconds: 60_000_000)

        let speakingStillActive = await backend.isSpeaking
        XCTAssertTrue(speakingStillActive, "Stale HTTP playback #1 defer must not clear active playback #2")

        await backend.stopImmediately()
        await playerSpy.releaseCurrentPlay()
        try await Task.sleep(nanoseconds: 80_000_000)

        let playedAfterStop = await playerSpy.playedEvents.count
        XCTAssertEqual(playedAfterStop, 1, "Subsequent chunks must never play after stopImmediately()")
        let speakingAfterStop = await backend.isSpeaking
        XCTAssertFalse(speakingAfterStop)
    }

    @MainActor
    func testAVSpeechOutputBackendIdleStopIsIdempotent() async {
        let backend = AVSpeechOutputBackend()
        let before = await backend.isSpeaking
        XCTAssertFalse(before)
        await backend.stopImmediately()
        await backend.stopImmediately()
        let after = await backend.isSpeaking
        XCTAssertFalse(after)
    }

    // MARK: - Function/Navigation Key Modifier Normalization

    func testFunctionAndNavigationKeysStripSyntheticFnWhileRegularKeysPreserveIt() {
        let f8KeyCode: UInt16 = 100
        // Standalone F8 matches even when macOS attaches synthetic .fn flag
        var cfg = SkydiveHotkeyConfiguration.default
        cfg.setChord(
            HotkeyChord(keyCode: f8KeyCode, modifiers: [.fn], displayName: "Fn + F8"),
            optionSide: nil,
            for: .readSelectedText
        )
        XCTAssertEqual(cfg.readSelectedTextChord.modifiers, [])
        XCTAssertEqual(cfg.readSelectedTextChord.displayName, "F8")

        // Option + F8 with synthetic .fn strips .fn while preserving .option and side
        cfg.setChord(
            HotkeyChord(keyCode: f8KeyCode, modifiers: [.fn, .option], displayName: "Fn + Option + F8"),
            optionSide: .left,
            for: .flagLastInteraction
        )
        XCTAssertEqual(cfg.flagLastInteractionChord.modifiers, [.option])
        XCTAssertEqual(cfg.flagLastInteractionOptionSide, .left)
        XCTAssertEqual(cfg.flagLastInteractionChord.displayName, "Left Option + F8")

        // Per-keyboard override also strips synthetic .fn on function keys
        cfg.setOverride(
            for: .razerOrnataChroma,
            deviceName: "Razer Ornata Chroma",
            chord: HotkeyChord(keyCode: f8KeyCode, modifiers: [.fn], displayName: "Fn + F8")
        )
        let razerOverride = cfg.override(for: .razerOrnataChroma)
        XCTAssertEqual(razerOverride?.chord.modifiers, [])
        XCTAssertEqual(razerOverride?.chord.displayName, "F8")

        // Conflict detection compares normalized modifiers
        XCTAssertEqual(
            cfg.conflictingAction(
                for: HotkeyChord(keyCode: f8KeyCode, modifiers: [.fn], displayName: "Fn + F8"),
                optionSide: nil,
                excluding: .toggleInteractionMode
            ),
            .readSelectedText
        )
        XCTAssertEqual(
            cfg.conflictingAction(
                for: HotkeyChord(keyCode: f8KeyCode, modifiers: [.option], displayName: "Option + F8"),
                optionSide: .left,
                excluding: .toggleInteractionMode
            ),
            .flagLastInteraction
        )

        var matcher = GlobalHotkeyEventMatcher(bindings: cfg.buildBindings())
        // F8 event with synthetic .fn matches standalone F8 binding
        let f8Hit = matcher.handleKeyEvent(keyCode: f8KeyCode, kind: .keyDown, modifiers: [.fn])
        XCTAssertEqual(f8Hit.triggeredAction, .readSelectedText)
        _ = matcher.handleKeyEvent(keyCode: f8KeyCode, kind: .keyUp, modifiers: [])

        // Option + F8 matches with and without synthetic .fn
        XCTAssertEqual(
            matcher.handleKeyEvent(keyCode: f8KeyCode, kind: .keyDown, modifiers: [.option, .fn], optionSide: .left).triggeredAction,
            .flagLastInteraction
        )
        _ = matcher.handleKeyEvent(keyCode: f8KeyCode, kind: .keyUp, modifiers: [])
        XCTAssertEqual(
            matcher.handleKeyEvent(keyCode: f8KeyCode, kind: .keyDown, modifiers: [.option], optionSide: .left).triggeredAction,
            .flagLastInteraction
        )
        _ = matcher.handleKeyEvent(keyCode: f8KeyCode, kind: .keyUp, modifiers: [])

        // Legacy persisted Fn + F8 binding matches plain F8 event (and vice versa)
        var legacyMatcher = GlobalHotkeyEventMatcher(bindings: [
            GlobalHotkeyEventMatcher.Binding(
                chord: HotkeyChord(keyCode: f8KeyCode, modifiers: [.fn], displayName: "Fn + F8"),
                action: .readSelectedText
            ),
        ])
        XCTAssertEqual(
            legacyMatcher.handleKeyEvent(keyCode: f8KeyCode, kind: .keyDown, modifiers: []).triggeredAction,
            .readSelectedText
        )

        // Navigation keys strip synthetic .fn
        for navCode: UInt16 in [115, 116, 117, 119, 121, 123, 124, 125, 126] {
            XCTAssertEqual(
                HotkeyKeyCodeCatalog.normalizedModifiers(for: navCode, rawModifiers: [.fn, .shift]),
                [.shift],
                "Expected synthetic .fn to be stripped for keyCode \(navCode)"
            )
        }

        // Ordinary keys (Space, R) preserve .fn strictly
        XCTAssertEqual(
            HotkeyKeyCodeCatalog.normalizedModifiers(for: HotkeyChord.spacebarKeyCode, rawModifiers: [.fn]),
            [.fn]
        )
        XCTAssertEqual(
            HotkeyKeyCodeCatalog.normalizedModifiers(for: HotkeyChord.keyRCode, rawModifiers: [.fn, .option]),
            [.fn, .option]
        )
        var fnSpaceMatcher = GlobalHotkeyEventMatcher(bindings: [
            GlobalHotkeyEventMatcher.Binding(chord: .fnSpace, action: .primaryVoiceToggle),
        ])
        XCTAssertEqual(
            fnSpaceMatcher.handleKeyEvent(keyCode: HotkeyChord.spacebarKeyCode, kind: .keyDown, modifiers: []),
            .passThrough
        )
        XCTAssertEqual(
            fnSpaceMatcher.handleKeyEvent(keyCode: HotkeyChord.spacebarKeyCode, kind: .keyDown, modifiers: [.fn]).triggeredAction,
            .primaryVoiceToggle
        )
    }

    // MARK: - SelectedTextReader Tier 4A (AXMenuBar Copy) & Tier 4B (Modifier-Release Wait + Cmd+C)

    func testSelectedTextReaderMenuCopyAndModifierReleaseFallbacks() async throws {
        // Codable & raw value round-trip for accessibilityMenuCopyFallback
        XCTAssertEqual(SelectedTextCaptureSource.accessibilityMenuCopyFallback.rawValue, "ax_menu_copy_fallback")
        let encodedSource = try JSONEncoder().encode(SelectedTextCaptureSource.accessibilityMenuCopyFallback)
        let decodedSource = try JSONDecoder().decode(SelectedTextCaptureSource.self, from: encodedSource)
        XCTAssertEqual(decodedSource, .accessibilityMenuCopyFallback)

        let original = [
            PasteboardItemSnapshot(payloads: [
                "public.utf8-plain-text": Data("Original clipboard".utf8),
                "public.html": Data("<i>Original</i>".utf8),
            ]),
        ]

        // 1. Tier 4A succeeds -> returns .accessibilityMenuCopyFallback, restores clipboard,
        //    and does NOT call waitForModifiersRelease or copyKeystroke
        let pbMenu = MockReaderPasteboard(items: original, initialCount: 1)
        let logMenu = EventOrderLog()
        let menuReader = AppleNativeSelectedTextCaptureProvider(
            axReader: { ("", .none, "Safari") },
            pasteboard: pbMenu,
            axMenuCopyAction: {
                await logMenu.append("axMenuCopy")
                await pbMenu.simulateAppCopy("Tweet text via Edit->Copy")
                return true
            },
            waitForModifiersRelease: {
                await logMenu.append("waitModifiers")
            },
            copyKeystroke: {
                await logMenu.append("cmdC")
            },
            pollIntervalNanoseconds: 1_000_000,
            maxPollAttempts: 4
        )
        let rMenu = await menuReader.captureSelectedText()
        XCTAssertEqual(rMenu.text, "Tweet text via Edit->Copy")
        XCTAssertEqual(rMenu.source, .accessibilityMenuCopyFallback)
        XCTAssertTrue(rMenu.restoredPasteboard)
        let menuEvents = await logMenu.events
        XCTAssertEqual(menuEvents, ["axMenuCopy"])
        let pbMenuAfter = await pbMenu.currentItems
        XCTAssertEqual(pbMenuAfter, original)

        // 2. Tier 4A returns false -> calls waitForModifiersRelease BEFORE copyKeystroke
        let pbWait = MockReaderPasteboard(items: original, initialCount: 2)
        let logWait = EventOrderLog()
        let waitReader = AppleNativeSelectedTextCaptureProvider(
            axReader: { ("", .none, "Safari") },
            pasteboard: pbWait,
            axMenuCopyAction: {
                await logWait.append("axMenuCopy")
                return false
            },
            waitForModifiersRelease: {
                await logWait.append("waitModifiers")
            },
            copyKeystroke: {
                await logWait.append("cmdC")
                await pbWait.simulateAppCopy("Copied after modifier release")
            },
            pollIntervalNanoseconds: 1_000_000,
            maxPollAttempts: 4
        )
        let rWait = await waitReader.captureSelectedText()
        XCTAssertEqual(rWait.text, "Copied after modifier release")
        XCTAssertEqual(rWait.source, .pasteboardCopyFallback)
        XCTAssertTrue(rWait.restoredPasteboard)
        let waitEvents = await logWait.events
        XCTAssertEqual(waitEvents, ["axMenuCopy", "waitModifiers", "cmdC"])
        let pbWaitAfter = await pbWait.currentItems
        XCTAssertEqual(pbWaitAfter, original)

        // 3. Tier 4A returns true but changeCount never moves -> falls through cleanly to Tier 4B
        let pbFallthrough = MockReaderPasteboard(items: original, initialCount: 3)
        let logFallthrough = EventOrderLog()
        let fallthroughReader = AppleNativeSelectedTextCaptureProvider(
            axReader: { ("", .none, "Safari") },
            pasteboard: pbFallthrough,
            axMenuCopyAction: {
                await logFallthrough.append("axMenuCopy")
                return true
            },
            waitForModifiersRelease: {
                await logFallthrough.append("waitModifiers")
            },
            copyKeystroke: {
                await logFallthrough.append("cmdC")
                await pbFallthrough.simulateAppCopy("Tier 4B rescued selection")
            },
            pollIntervalNanoseconds: 1_000_000,
            maxPollAttempts: 2
        )
        let rFallthrough = await fallthroughReader.captureSelectedText()
        XCTAssertEqual(rFallthrough.text, "Tier 4B rescued selection")
        XCTAssertEqual(rFallthrough.source, .pasteboardCopyFallback)
        XCTAssertTrue(rFallthrough.restoredPasteboard)
        let fallthroughEvents = await logFallthrough.events
        XCTAssertEqual(fallthroughEvents, ["axMenuCopy", "waitModifiers", "cmdC"])

        // 4. Tier 4A copies whitespace-only text -> restores clipboard and returns .empty without Tier 4B
        let pbMenuWS = MockReaderPasteboard(items: original, initialCount: 4)
        let logMenuWS = EventOrderLog()
        let menuWSReader = AppleNativeSelectedTextCaptureProvider(
            axReader: { ("", .none, "Safari") },
            pasteboard: pbMenuWS,
            axMenuCopyAction: {
                await logMenuWS.append("axMenuCopy")
                await pbMenuWS.simulateAppCopy("   \n\t  ")
                return true
            },
            waitForModifiersRelease: {
                await logMenuWS.append("waitModifiers")
            },
            copyKeystroke: {
                await logMenuWS.append("cmdC")
            },
            pollIntervalNanoseconds: 1_000_000,
            maxPollAttempts: 2
        )
        let rMenuWS = await menuWSReader.captureSelectedText()
        XCTAssertTrue(rMenuWS.isEmpty)
        XCTAssertEqual(rMenuWS.source, .none)
        XCTAssertTrue(rMenuWS.restoredPasteboard)
        let menuWSEvents = await logMenuWS.events
        XCTAssertEqual(menuWSEvents, ["axMenuCopy"])
        let pbMenuWSAfter = await pbMenuWS.currentItems
        XCTAssertEqual(pbMenuWSAfter, original)

        // 5. Cancellation during waitForModifiersRelease -> returns .empty without copyKeystroke or restore
        let pbCancel = MockReaderPasteboard(items: original, initialCount: 5)
        let logCancel = EventOrderLog()
        let waitGate = CancellationWaitGate()
        let cancelReader = AppleNativeSelectedTextCaptureProvider(
            axReader: { ("", .none, "Safari") },
            pasteboard: pbCancel,
            axMenuCopyAction: {
                await logCancel.append("axMenuCopy")
                return false
            },
            waitForModifiersRelease: {
                await logCancel.append("waitModifiers")
                await waitGate.waitUntilCancelled()
            },
            copyKeystroke: {
                await logCancel.append("cmdC")
            },
            pollIntervalNanoseconds: 1_000_000,
            maxPollAttempts: 2
        )
        let cancelTask = Task { await cancelReader.captureSelectedText() }
        await waitGate.waitUntilStarted()
        cancelTask.cancel()
        let rCancel = await cancelTask.value
        XCTAssertTrue(rCancel.isEmpty)
        XCTAssertEqual(rCancel.source, .none)
        XCTAssertFalse(rCancel.restoredPasteboard)
        let cancelEvents = await logCancel.events
        XCTAssertEqual(cancelEvents, ["axMenuCopy", "waitModifiers"])
        let cancelRestores = await pbCancel.restoreCalls
        XCTAssertEqual(cancelRestores, 0)

        // 6. allowPasteboardFallback: false -> invokes none of axMenuCopy, waitForModifiersRelease, copyKeystroke
        let logDisabled = EventOrderLog()
        let disabledReader = AppleNativeSelectedTextCaptureProvider(
            axReader: { ("", .none, "Safari") },
            pasteboard: pbCancel,
            axMenuCopyAction: {
                await logDisabled.append("axMenuCopy")
                return true
            },
            waitForModifiersRelease: {
                await logDisabled.append("waitModifiers")
            },
            copyKeystroke: {
                await logDisabled.append("cmdC")
            },
            allowPasteboardFallback: false
        )
        let rDisabled = await disabledReader.captureSelectedText()
        XCTAssertTrue(rDisabled.isEmpty)
        let disabledEvents = await logDisabled.events
        XCTAssertTrue(disabledEvents.isEmpty)
    }

    @MainActor
    func testSecondReadHotkeyCancelsInFlightCaptureTaskWithoutSpeakingOrCopy() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-reader-cancel-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let mockTTS = MockToggleSpeechOutput()
        let pb = MockReaderPasteboard(
            items: [PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data("keep".utf8)])],
            initialCount: 42
        )
        let waitGate = CancellationWaitGate()
        let log = EventOrderLog()
        let provider = AppleNativeSelectedTextCaptureProvider(
            axReader: { ("", .none, "Safari") },
            pasteboard: pb,
            axMenuCopyAction: { false },
            waitForModifiersRelease: {
                await log.append("waitModifiers")
                await waitGate.waitUntilCancelled()
            },
            copyKeystroke: {
                await log.append("cmdC")
                await pb.simulateAppCopy("Should never run")
            },
            pollIntervalNanoseconds: 1_000_000,
            maxPollAttempts: 2
        )
        let orchestrator = SkydiveOrchestrator(
            backend: ReaderDummyBackend(),
            speechInput: ReaderDummySpeechInput(),
            speechOutput: mockTTS,
            selectedTextCapture: provider,
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp
        )

        let firstPress = Task { @MainActor in
            await orchestrator.handleReadSelectedTextHotkey()
        }
        await waitGate.waitUntilStarted()
        XCTAssertTrue(orchestrator.isReadingActiveOrStarting)

        // Second press cancels the in-flight capture task immediately
        _ = await orchestrator.handleReadSelectedTextHotkey()
        let sawCancellation = await waitGate.observedCancellation
        XCTAssertTrue(sawCancellation, "Second read hotkey must cancel activeReadCaptureTask")

        let firstResult = await firstPress.value
        XCTAssertTrue(firstResult.isEmpty)
        let events = await log.events
        XCTAssertEqual(events, ["waitModifiers"], "Cancelled capture must never invoke copyKeystroke")
        let spoken = await mockTTS.spokenTexts
        XCTAssertTrue(spoken.isEmpty)
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertEqual(orchestrator.state.lastOverlayMessage, "Reading stopped")
    }

    // MARK: - Auto-Read Selection Mode (Classifier, Per-Call Fallback, Live Orchestrator Flow)

    func testSelectionGestureClassifierEdgeCases() {
        var classifier = SelectionGestureClassifier(minimumDragDistance: 6.0)

        // Plain single click -> nil
        classifier.handleMouseDown(at: CGPoint(x: 100, y: 100))
        XCTAssertTrue(classifier.isMouseDown)
        XCTAssertNil(classifier.handleMouseUp(at: CGPoint(x: 100, y: 100), clickCount: 1))
        XCTAssertFalse(classifier.isMouseDown)

        // Micro-jitter (< 6 pt) -> nil
        classifier.handleMouseDown(at: CGPoint(x: 100, y: 100))
        classifier.handleMouseDragged(to: CGPoint(x: 103, y: 104)) // distance = 5.0
        XCTAssertNil(classifier.handleMouseUp(at: CGPoint(x: 103, y: 104), clickCount: 1))

        // Drag >= 6 pt -> .mouseDrag
        classifier.handleMouseDown(at: CGPoint(x: 10, y: 10))
        classifier.handleMouseDragged(to: CGPoint(x: 16, y: 10)) // distance = 6.0
        XCTAssertEqual(classifier.handleMouseUp(at: CGPoint(x: 16, y: 10), clickCount: 1), .mouseDrag)

        // Drag out and back to start -> still .mouseDrag
        classifier.handleMouseDown(at: CGPoint(x: 50, y: 50))
        classifier.handleMouseDragged(to: CGPoint(x: 80, y: 50))
        XCTAssertEqual(classifier.handleMouseUp(at: CGPoint(x: 50, y: 50), clickCount: 1), .mouseDrag)

        // Double-click -> .mouseMultiClick
        classifier.handleMouseDown(at: CGPoint(x: 20, y: 20))
        XCTAssertEqual(classifier.handleMouseUp(at: CGPoint(x: 20, y: 20), clickCount: 2), .mouseMultiClick)

        // Triple-click -> .mouseMultiClick
        classifier.handleMouseDown(at: CGPoint(x: 20, y: 20))
        XCTAssertEqual(classifier.handleMouseUp(at: CGPoint(x: 20, y: 20), clickCount: 3), .mouseMultiClick)

        // Orphaned mouseUp without prior mouseDown
        XCTAssertNil(classifier.handleMouseUp(at: CGPoint(x: 10, y: 10), clickCount: 1))
        XCTAssertEqual(classifier.handleMouseUp(at: CGPoint(x: 10, y: 10), clickCount: 2), .mouseMultiClick)

        // reset() clears in-progress drag state
        classifier.handleMouseDown(at: CGPoint(x: 0, y: 0))
        classifier.handleMouseDragged(to: CGPoint(x: 100, y: 100))
        classifier.reset()
        XCTAssertFalse(classifier.isMouseDown)
        XCTAssertNil(classifier.handleMouseUp(at: CGPoint(x: 0, y: 0), clickCount: 1))
    }

    func testSelectedTextReaderPerCallPasteboardFallbackOverride() async {
        let original = [
            PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data("keep".utf8)]),
        ]
        let pb = MockReaderPasteboard(items: original, initialCount: 1)
        let log = EventOrderLog()

        // Instance allows fallback, but per-call override false blocks Tiers 4A & 4B completely
        let readerAllowed = AppleNativeSelectedTextCaptureProvider(
            axReader: { ("", .none, "Safari") },
            pasteboard: pb,
            axMenuCopyAction: {
                await log.append("axMenuCopy")
                return true
            },
            waitForModifiersRelease: {
                await log.append("waitModifiers")
            },
            copyKeystroke: {
                await log.append("cmdC")
                await pb.simulateAppCopy("Should never copy")
            },
            allowPasteboardFallback: true,
            pollIntervalNanoseconds: 1_000_000,
            maxPollAttempts: 2
        )
        let suppressed = await readerAllowed.captureSelectedText(allowPasteboardFallback: false)
        XCTAssertTrue(suppressed.isEmpty)
        let suppressedEvents = await log.events
        XCTAssertTrue(suppressedEvents.isEmpty)

        // Instance disallows fallback, so per-call override true still stays disabled
        let logDenied = EventOrderLog()
        let readerDenied = AppleNativeSelectedTextCaptureProvider(
            axReader: { ("", .none, "Safari") },
            pasteboard: pb,
            axMenuCopyAction: {
                await logDenied.append("axMenuCopy")
                return true
            },
            copyKeystroke: {
                await logDenied.append("cmdC")
            },
            allowPasteboardFallback: false
        )
        let denied = await readerDenied.captureSelectedText(allowPasteboardFallback: true)
        XCTAssertTrue(denied.isEmpty)
        let deniedEvents = await logDenied.events
        XCTAssertTrue(deniedEvents.isEmpty)
    }

    @MainActor
    func testOrchestratorAutoReadSelectionLiveFlowInterruptDedupAndNaturalFinish() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-autoread-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let mockTTS = MockToggleSpeechOutput()
        let spyCapture = FallbackSpySelectedTextProvider()
        let mockObserver = MockSelectionObserver()
        let clock = MutableClock(start: Date(timeIntervalSince1970: 1_000))

        let orchestrator = SkydiveOrchestrator(
            backend: ReaderDummyBackend(),
            speechInput: ReaderDummySpeechInput(),
            speechOutput: mockTTS,
            selectedTextCapture: spyCapture,
            screenCapture: nil,
            selectionObserver: mockObserver,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp,
            nowProvider: { clock.now }
        )

        // Helper to wait for spokenTexts count to reach expected count
        func waitForSpoken(_ expected: [String]) async {
            for _ in 0..<40 {
                let current = await mockTTS.spokenTexts
                if current == expected { return }
                try? await Task.sleep(nanoseconds: 20_000_000)
            }
        }

        // 1. Hotkey with empty selection arms observer without speaking
        await spyCapture.setNext(.empty(appName: "Safari"))
        let armed = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertTrue(armed.isEmpty)
        XCTAssertTrue(orchestrator.state.isAutoReadSelectionEnabled)
        XCTAssertTrue(mockObserver.isObserving)
        XCTAssertEqual(orchestrator.state.lastOverlayMessage, "Reading mode active — highlight text to read")

        // 2. Highlight text A later via mouseDrag -> speaks A automatically (with fallback allowed)
        await spyCapture.setNext(SelectedTextCaptureResult(text: "Passage A", source: .accessibilityDirect, appName: "Safari"))
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        await waitForSpoken(["Passage A"])
        var spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Passage A"])
        let lastFallbackA = await spyCapture.recordedFallbackFlags.last
        XCTAssertEqual(lastFallbackA, true)
        XCTAssertTrue(orchestrator.state.isSpeaking)

        // 3. While speaking A, duplicate mouseDrag of A is ignored (does not interrupt/re-speak)
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        try await Task.sleep(nanoseconds: 60_000_000)
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Passage A"])

        // 4. While speaking A, empty drag occurs -> does NOT interrupt A
        await spyCapture.setNext(.empty(appName: "Safari"))
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        try await Task.sleep(nanoseconds: 60_000_000)
        XCTAssertTrue(orchestrator.state.isSpeaking)
        XCTAssertEqual(orchestrator.state.lastOverlayMessage, "Reading selection (Safari)")

        // 5. While speaking A, highlight text B via AX event -> interrupts A and speaks B (fallback=false)
        await spyCapture.setNext(SelectedTextCaptureResult(text: "Passage B", source: .accessibilityWebMarkerRange, appName: "Safari"))
        mockObserver.emit(SelectionChangeEvent(trigger: .accessibilitySelectionChanged, allowPasteboardFallback: false))
        await waitForSpoken(["Passage A", "Passage B"])
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Passage A", "Passage B"])
        let lastFallbackB = await spyCapture.recordedFallbackFlags.last
        XCTAssertEqual(lastFallbackB, false)

        // 6. Natural TTS finish clears isSpeaking and FSM .idle, BUT keeps Auto-Read armed!
        await mockTTS.setSpeaking(false)
        for _ in 0..<20 {
            if !orchestrator.state.isSpeaking { break }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertEqual(orchestrator.fsmContext.phase, .idle)
        XCTAssertTrue(orchestrator.state.isAutoReadSelectionEnabled)
        XCTAssertEqual(orchestrator.state.lastOverlayMessage, "Reading mode active — highlight text to read")

        // 7. Duplicate AX event with same (app, text) while idle is ignored
        mockObserver.emit(SelectionChangeEvent(trigger: .accessibilitySelectionChanged, allowPasteboardFallback: false))
        try await Task.sleep(nanoseconds: 60_000_000)
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Passage A", "Passage B"])

        // 8. Duplicate mouseDrag of B within 1.5 s while idle is ignored
        clock.advance(by: 0.8)
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        try await Task.sleep(nanoseconds: 60_000_000)
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Passage A", "Passage B"])

        // 9. Re-drag or multi-click of still-highlighted B after > 1.5 s (or 60 s) when idle must NOT re-read B
        clock.advance(by: 2.0)
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        try await Task.sleep(nanoseconds: 60_000_000)
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Passage A", "Passage B"])

        clock.advance(by: 60.0)
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseMultiClick, allowPasteboardFallback: true))
        try await Task.sleep(nanoseconds: 60_000_000)
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Passage A", "Passage B"])

        // 10. Highlight C after natural finish speaks C automatically
        await spyCapture.setNext(SelectedTextCaptureResult(text: "Passage C", source: .accessibilityDirect, appName: "Notes"))
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseMultiClick, allowPasteboardFallback: true))
        await waitForSpoken(["Passage A", "Passage B", "Passage C"])
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Passage A", "Passage B", "Passage C"])

        // Finish C naturally
        await mockTTS.setSpeaking(false)
        for _ in 0..<20 {
            if !orchestrator.state.isSpeaking { break }
            try await Task.sleep(nanoseconds: 50_000_000)
        }

        // Transitioning back to B after reading C counts as a new selection and reads B once
        await spyCapture.setNext(SelectedTextCaptureResult(text: "Passage B", source: .accessibilityDirect, appName: "Safari"))
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        await waitForSpoken(["Passage A", "Passage B", "Passage C", "Passage B"])
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Passage A", "Passage B", "Passage C", "Passage B"])

        // Finish B naturally
        await mockTTS.setSpeaking(false)
        for _ in 0..<20 {
            if !orchestrator.state.isSpeaking { break }
            try await Task.sleep(nanoseconds: 50_000_000)
        }

        // 11. Selection event while dictating (isListening == true) is ignored
        await orchestrator.handlePrimaryHotkey()
        XCTAssertTrue(orchestrator.state.isListening)
        await spyCapture.setNext(SelectedTextCaptureResult(text: "During dictation", source: .accessibilityDirect, appName: "Safari"))
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        try await Task.sleep(nanoseconds: 60_000_000)
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Passage A", "Passage B", "Passage C", "Passage B"])
        await orchestrator.handlePrimaryHotkey()
        XCTAssertFalse(orchestrator.state.isListening)

        // 12. beginImmediateStopReadingIfActive() while armed & idle returns non-nil token & stops observer
        XCTAssertTrue(orchestrator.state.isAutoReadSelectionEnabled)
        XCTAssertFalse(orchestrator.state.isSpeaking)
        let stopToken = orchestrator.beginImmediateStopReadingIfActive()
        XCTAssertNotNil(stopToken)
        XCTAssertFalse(orchestrator.state.isAutoReadSelectionEnabled)
        XCTAssertFalse(mockObserver.isObserving)
        XCTAssertEqual(mockObserver.stopCalls, 1)
        if let stopToken {
            await orchestrator.finishImmediateStopReading(token: stopToken)
        }
    }

    // MARK: - Abort & Re-Enable Drop Semantics

    @MainActor
    func testAbortThenReenableDropsSameHighlightedSelectionForDirectAndAutoRead() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-abort-drop-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let mockTTS = MockToggleSpeechOutput()
        let spyCapture = FallbackSpySelectedTextProvider()
        let mockObserver = MockSelectionObserver()
        let clock = MutableClock(start: Date(timeIntervalSince1970: 2_000))

        let orchestrator = SkydiveOrchestrator(
            backend: ReaderDummyBackend(),
            speechInput: ReaderDummySpeechInput(),
            speechOutput: mockTTS,
            selectedTextCapture: spyCapture,
            screenCapture: nil,
            selectionObserver: mockObserver,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp,
            nowProvider: { clock.now }
        )

        func waitForSpoken(_ expected: [String]) async {
            for _ in 0..<40 {
                let current = await mockTTS.spokenTexts
                if current == expected { return }
                try? await Task.sleep(nanoseconds: 20_000_000)
            }
        }

        // Part A: Direct hotkey starts reading Passage A -> hotkey aborts -> hotkey re-enables with A still selected
        await spyCapture.setNext(SelectedTextCaptureResult(text: "Passage A", source: .accessibilityDirect, appName: "Safari"))
        let started = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertEqual(started.text, "Passage A")
        XCTAssertTrue(orchestrator.state.isSpeaking)
        var spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Passage A"])

        // Abort active reading via hotkey
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertFalse(orchestrator.state.isAutoReadSelectionEnabled)

        // Re-enable while Passage A is STILL highlighted -> must drop A and arm idle!
        let reenabled = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertTrue(reenabled.isEmpty)
        XCTAssertTrue(orchestrator.state.isAutoReadSelectionEnabled)
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertEqual(orchestrator.state.lastOverlayMessage, "Reading mode active — highlight text to read")
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Passage A"], "Aborted reading must not continue or re-speak on re-enable")

        // Stray AX selection notification for untouched Passage A must be ignored
        mockObserver.emit(SelectionChangeEvent(trigger: .accessibilitySelectionChanged, allowPasteboardFallback: false))
        try await Task.sleep(nanoseconds: 60_000_000)
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Passage A"])

        // Selecting a new passage B reads immediately
        await spyCapture.setNext(SelectedTextCaptureResult(text: "Passage B", source: .accessibilityDirect, appName: "Safari"))
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        await waitForSpoken(["Passage A", "Passage B"])
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Passage A", "Passage B"])

        // Part B: Auto-Read highlight-started reading B -> hotkey aborts -> hotkey re-enables with B still selected
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertFalse(orchestrator.state.isAutoReadSelectionEnabled)

        let reenabledB = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertTrue(reenabledB.isEmpty)
        XCTAssertTrue(orchestrator.state.isAutoReadSelectionEnabled)
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertEqual(orchestrator.state.lastOverlayMessage, "Reading mode active — highlight text to read")
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Passage A", "Passage B"], "Auto-Read aborted selection must also be dropped on re-enable")

        // Dragging or multi-clicking still-selected B after > 1.5s must NOT re-read B
        clock.advance(by: 2.0)
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        try await Task.sleep(nanoseconds: 60_000_000)
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Passage A", "Passage B"])

        clock.advance(by: 10.0)
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseMultiClick, allowPasteboardFallback: true))
        try await Task.sleep(nanoseconds: 60_000_000)
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Passage A", "Passage B"])
    }

    func testReadSelectionSignatureNormalizationAndMatchingEdgeCases() {
        // Empty, whitespace-only, and NBSP-only texts return nil
        XCTAssertNil(ReadSelectionSignature(appName: "Safari", text: ""))
        XCTAssertNil(ReadSelectionSignature(appName: "Safari", text: "   \t\r\n  "))
        XCTAssertNil(ReadSelectionSignature(appName: "Safari", text: "\u{00A0}\u{202F}\u{2007}"))
        XCTAssertNil(ReadSelectionSignature(result: .empty(appName: "Safari")))

        // CRLF, CR, tabs, repeated spaces, and special spaces normalize identically
        let sAX = ReadSelectionSignature(appName: " Safari ", text: "Hello\u{00A0}world!\r\nSecond\tline.")
        let sClip = ReadSelectionSignature(appName: "Safari", text: "  Hello   world!\rSecond\u{202F}\u{2007}line.\n")
        XCTAssertNotNil(sAX)
        XCTAssertNotNil(sClip)
        XCTAssertEqual(sAX, sClip)
        XCTAssertEqual(sAX?.normalizedText, "Hello world! Second line.")
        XCTAssertEqual(sAX?.appName, "Safari")
        XCTAssertTrue(sAX!.matches(sClip!))

        // Empty appName matches non-empty appName symmetrically
        let sEmptyApp = ReadSelectionSignature(appName: "", text: "Hello world! Second line.")
        XCTAssertNotNil(sEmptyApp)
        XCTAssertTrue(sAX!.matches(sEmptyApp!))
        XCTAssertTrue(sEmptyApp!.matches(sAX!))

        // Distinct non-empty appNames do not match
        let sNotes = ReadSelectionSignature(appName: "Notes", text: "Hello world! Second line.")
        XCTAssertNotNil(sNotes)
        XCTAssertFalse(sAX!.matches(sNotes!))
        XCTAssertFalse(sNotes!.matches(sAX!))

        // Case differences do not match
        let sLower = ReadSelectionSignature(appName: "Safari", text: "hello world! second line.")
        XCTAssertNotNil(sLower)
        XCTAssertFalse(sAX!.matches(sLower!))
    }

    @MainActor
    func testAutoReadNeverRereadsSameSelectionAcrossTriggersDelaysWhitespaceOrEmptyTransientCaptures() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-autoread-dedup-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let mockTTS = MockToggleSpeechOutput()
        let spyCapture = FallbackSpySelectedTextProvider()
        let mockObserver = MockSelectionObserver()
        let clock = MutableClock(start: Date(timeIntervalSince1970: 5_000))

        let orchestrator = SkydiveOrchestrator(
            backend: ReaderDummyBackend(),
            speechInput: ReaderDummySpeechInput(),
            speechOutput: mockTTS,
            selectedTextCapture: spyCapture,
            screenCapture: nil,
            selectionObserver: mockObserver,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp,
            nowProvider: { clock.now }
        )

        func waitForSpoken(_ expected: [String]) async {
            for _ in 0..<40 {
                let current = await mockTTS.spokenTexts
                if current == expected { return }
                try? await Task.sleep(nanoseconds: 20_000_000)
            }
        }

        // Initial read via hotkey with multiline text (keeps line breaks verbatim for TTS pause splitting)
        let originalMultiline = "Heading One\n\nFirst sentence.\nSecond sentence."
        await spyCapture.setNext(SelectedTextCaptureResult(text: originalMultiline, source: .accessibilityDirect, appName: "Antigravity"))
        _ = await orchestrator.handleReadSelectedTextHotkey()
        var spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, [originalMultiline])

        // Finish naturally
        await mockTTS.setSpeaking(false)
        for _ in 0..<20 {
            if !orchestrator.state.isSpeaking { break }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertTrue(orchestrator.state.isAutoReadSelectionEnabled)

        // mouseDrag after 10s -> skipped
        clock.advance(by: 10.0)
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        try await Task.sleep(nanoseconds: 60_000_000)
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, [originalMultiline])

        // mouseMultiClick after 60s -> skipped
        clock.advance(by: 60.0)
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseMultiClick, allowPasteboardFallback: true))
        try await Task.sleep(nanoseconds: 60_000_000)
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, [originalMultiline])

        // AX event with CRLF/NBSP whitespace drift and empty appName -> skipped
        let driftedText = "Heading\u{00A0}One\r\n  First\t\tsentence.\rSecond\u{202F}sentence."
        await spyCapture.setNext(SelectedTextCaptureResult(text: driftedText, source: .accessibilityMenuCopyFallback, appName: ""))
        mockObserver.emit(SelectionChangeEvent(trigger: .accessibilitySelectionChanged, allowPasteboardFallback: false))
        try await Task.sleep(nanoseconds: 60_000_000)
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, [originalMultiline])

        // Transient empty capture followed by same selection on mouseDrag -> still skipped
        await spyCapture.setNext(.empty(appName: "Antigravity"))
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        try await Task.sleep(nanoseconds: 60_000_000)

        await spyCapture.setNext(SelectedTextCaptureResult(text: originalMultiline, source: .accessibilityDirect, appName: "Antigravity"))
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        try await Task.sleep(nanoseconds: 60_000_000)
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, [originalMultiline])

        // Same text in a different app IS read
        await spyCapture.setNext(SelectedTextCaptureResult(text: originalMultiline, source: .accessibilityDirect, appName: "Notes"))
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        await waitForSpoken([originalMultiline, originalMultiline])
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, [originalMultiline, originalMultiline])

        // Switch to text B -> reads B
        await spyCapture.setNext(SelectedTextCaptureResult(text: "Passage B", source: .accessibilityDirect, appName: "Antigravity"))
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        await waitForSpoken([originalMultiline, originalMultiline, "Passage B"])
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, [originalMultiline, originalMultiline, "Passage B"])

        // Switch back to text A -> reads A once, then duplicate drag of A is skipped
        await spyCapture.setNext(SelectedTextCaptureResult(text: originalMultiline, source: .accessibilityDirect, appName: "Antigravity"))
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        await waitForSpoken([originalMultiline, originalMultiline, "Passage B", originalMultiline])
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, [originalMultiline, originalMultiline, "Passage B", originalMultiline])

        clock.advance(by: 30.0)
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        try await Task.sleep(nanoseconds: 60_000_000)
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, [originalMultiline, originalMultiline, "Passage B", originalMultiline])
    }

    @MainActor
    func testReadSelectedTextHotkeyDefersSelectionObserverUntilInitialCaptureCompletes() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-defer-observer-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let mockTTS = MockToggleSpeechOutput()
        let gatedCapture = GatedSelectedTextProvider()
        let mockObserver = MockSelectionObserver()
        let orchestrator = SkydiveOrchestrator(
            backend: ReaderDummyBackend(),
            speechInput: ReaderDummySpeechInput(),
            speechOutput: mockTTS,
            selectedTextCapture: gatedCapture,
            screenCapture: nil,
            selectionObserver: mockObserver,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp
        )

        let firstPress = Task { @MainActor in
            await orchestrator.handleReadSelectedTextHotkey()
        }
        await gatedCapture.waitUntilCaptureStarted()

        // Observer must NOT be started while initial capture is still in flight
        XCTAssertFalse(mockObserver.isObserving)
        XCTAssertEqual(mockObserver.startCalls, 0)

        // Direct call to handleObservedSelectionChange during initial capture is ignored
        orchestrator.handleObservedSelectionChange(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        try await Task.sleep(nanoseconds: 40_000_000)
        var spoken = await mockTTS.spokenTexts
        XCTAssertTrue(spoken.isEmpty)

        // Complete initial capture -> observer now starts WITH lastAutoReadSignature populated
        await gatedCapture.setSubsequentResult(SelectedTextCaptureResult(text: "Initial passage", source: .accessibilityDirect, appName: "Safari"))
        await gatedCapture.resume(with: SelectedTextCaptureResult(text: "Initial passage", source: .accessibilityDirect, appName: "Safari"))
        let result = await firstPress.value
        XCTAssertEqual(result.text, "Initial passage")
        XCTAssertTrue(mockObserver.isObserving)
        XCTAssertEqual(mockObserver.startCalls, 1)
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Initial passage"])

        // Immediate duplicate selection event after capture completes must NOT trigger a second read
        mockObserver.emit(SelectionChangeEvent(trigger: .mouseDrag, allowPasteboardFallback: true))
        try await Task.sleep(nanoseconds: 60_000_000)
        let captureCalls = await gatedCapture.captureCallCount
        XCTAssertEqual(captureCalls, 2)
        spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Initial passage"])
    }

    @MainActor
    func testAbortThenReenableReadsDifferentTextOrDifferentAppImmediately() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-abort-diff-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let mockTTS = MockToggleSpeechOutput()
        let spyCapture = FallbackSpySelectedTextProvider()
        let orchestrator = SkydiveOrchestrator(
            backend: ReaderDummyBackend(),
            speechInput: ReaderDummySpeechInput(),
            speechOutput: mockTTS,
            selectedTextCapture: spyCapture,
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp
        )

        // Start & abort "Shared text" in Safari
        await spyCapture.setNext(SelectedTextCaptureResult(text: "Shared text", source: .accessibilityDirect, appName: "Safari"))
        _ = await orchestrator.handleReadSelectedTextHotkey()
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertFalse(orchestrator.state.isSpeaking)

        // Re-enable with DIFFERENT text in same app -> reads immediately
        await spyCapture.setNext(SelectedTextCaptureResult(text: "Brand new text", source: .accessibilityDirect, appName: "Safari"))
        let resDiffText = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertEqual(resDiffText.text, "Brand new text")
        XCTAssertTrue(orchestrator.state.isSpeaking)

        // Abort "Brand new text" in Safari
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertFalse(orchestrator.state.isSpeaking)

        // Re-enable with SAME text in a DIFFERENT app -> reads immediately
        await spyCapture.setNext(SelectedTextCaptureResult(text: "Brand new text", source: .accessibilityDirect, appName: "Notes"))
        let resDiffApp = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertEqual(resDiffApp.text, "Brand new text")
        XCTAssertTrue(orchestrator.state.isSpeaking)

        let spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Shared text", "Brand new text", "Brand new text"])
    }

    @MainActor
    func testNaturalFinishToggleOffThenReenableReadsSameTextAgain() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-natural-reenable-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let mockTTS = MockToggleSpeechOutput()
        let spyCapture = FallbackSpySelectedTextProvider()
        let orchestrator = SkydiveOrchestrator(
            backend: ReaderDummyBackend(),
            speechInput: ReaderDummySpeechInput(),
            speechOutput: mockTTS,
            selectedTextCapture: spyCapture,
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp
        )

        await spyCapture.setNext(SelectedTextCaptureResult(text: "Replay me.", source: .accessibilityDirect, appName: "Notes"))
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertTrue(orchestrator.state.isSpeaking)

        // Finish naturally
        await mockTTS.setSpeaking(false)
        for _ in 0..<20 {
            if !orchestrator.state.isSpeaking { break }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertTrue(orchestrator.state.isAutoReadSelectionEnabled)

        // Toggle off while idle (NOT an abort of active speech)
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertFalse(orchestrator.state.isAutoReadSelectionEnabled)

        // Re-enable with same selection -> must read again
        let replayed = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertEqual(replayed.text, "Replay me.")
        XCTAssertTrue(orchestrator.state.isSpeaking)
        let spoken = await mockTTS.spokenTexts
        XCTAssertEqual(spoken, ["Replay me.", "Replay me."])
    }

    @MainActor
    func testLateUnwindingSpeakAfterAbortAndReenableIdleStopsOldSpeech() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-late-speak-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let gatedTTS = GatedSpeechOutput()
        let spyCapture = FallbackSpySelectedTextProvider()
        let orchestrator = SkydiveOrchestrator(
            backend: ReaderDummyBackend(),
            speechInput: ReaderDummySpeechInput(),
            speechOutput: gatedTTS,
            selectedTextCapture: spyCapture,
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp
        )

        // Start reading; suspend inside speak()
        await spyCapture.setNext(SelectedTextCaptureResult(text: "Stale delayed text", source: .accessibilityDirect, appName: "Safari"))
        let firstPress = Task { @MainActor in
            await orchestrator.handleReadSelectedTextHotkey()
        }
        await gatedTTS.waitUntilSpeakStarted()

        // Abort reading
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertFalse(orchestrator.state.isAutoReadSelectionEnabled)
        XCTAssertFalse(orchestrator.state.isSpeaking)

        // Re-enable Auto-Read with empty selection (isReadingActiveOrStarting is now TRUE while idle)
        await spyCapture.setNext(.empty(appName: "Safari"))
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertTrue(orchestrator.state.isAutoReadSelectionEnabled)
        XCTAssertFalse(orchestrator.state.isSpeaking)

        // Now old speak() finally returns stillSpeaking: true -> MUST stop old speech and keep Auto-Read armed!
        await gatedTTS.resumeSpeak(stillSpeaking: true)
        _ = await firstPress.value

        let ttsSpeaking = await gatedTTS.isSpeaking
        XCTAssertFalse(ttsSpeaking, "Late-unwinding speak() must be stopped even when Auto-Read is re-enabled idle")
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertTrue(orchestrator.state.isAutoReadSelectionEnabled)
        XCTAssertEqual(orchestrator.fsmContext.phase, .idle)
    }

    @MainActor
    func testRapidImmediateStopThenReenableBeforeFinishHandlesSameAndNewSelection() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-rapid-token-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let mockTTS = MockToggleSpeechOutput()
        let spyCapture = FallbackSpySelectedTextProvider()
        let orchestrator = SkydiveOrchestrator(
            backend: ReaderDummyBackend(),
            speechInput: ReaderDummySpeechInput(),
            speechOutput: mockTTS,
            selectedTextCapture: spyCapture,
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp
        )

        // Subcase A: Same selection still highlighted -> pending stop drains, old reading dropped,
        // late finishImmediateStopReading does not clobber overlay message.
        await spyCapture.setNext(SelectedTextCaptureResult(text: "Same old passage", source: .accessibilityDirect, appName: "Safari"))
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertTrue(orchestrator.state.isSpeaking)

        let stopTokenA = try XCTUnwrap(orchestrator.beginImmediateStopReadingIfActive())
        // Re-enable BEFORE finishImmediateStopReading runs
        let reenableA = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertTrue(reenableA.isEmpty)
        XCTAssertTrue(orchestrator.state.isAutoReadSelectionEnabled)
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertEqual(orchestrator.state.lastOverlayMessage, "Reading mode active — highlight text to read")

        await orchestrator.finishImmediateStopReading(token: stopTokenA)
        XCTAssertTrue(orchestrator.state.isAutoReadSelectionEnabled)
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertEqual(orchestrator.state.lastOverlayMessage, "Reading mode active — highlight text to read")
        let spokenA = await mockTTS.spokenTexts
        XCTAssertEqual(spokenA, ["Same old passage"])
        let stopsA = await mockTTS.stopCalls
        XCTAssertEqual(stopsA, 1)

        // Subcase B: New selection highlighted -> pending stop drains, new selection speaks,
        // late finishImmediateStopReading does NOT kill the new reading.
        await spyCapture.setNext(SelectedTextCaptureResult(text: "Fresh passage", source: .accessibilityDirect, appName: "Safari"))
        let freshStart = await orchestrator.handleReadSelectedTextHotkey()
        // Wait—handleReadSelectedTextHotkey above disarmed because Auto-Read was ON; re-enable fresh now.
        XCTAssertTrue(freshStart.isEmpty)
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertTrue(orchestrator.state.isSpeaking)

        let stopTokenB = try XCTUnwrap(orchestrator.beginImmediateStopReadingIfActive())
        await spyCapture.setNext(SelectedTextCaptureResult(text: "Brand new passage", source: .accessibilityDirect, appName: "Safari"))
        let reenableB = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertEqual(reenableB.text, "Brand new passage")
        XCTAssertTrue(orchestrator.state.isSpeaking)

        // Now late finishImmediateStopReading from old token arrives -> MUST NOT kill new reading!
        await orchestrator.finishImmediateStopReading(token: stopTokenB)
        XCTAssertTrue(orchestrator.state.isSpeaking, "Late finishImmediateStopReading must not stop the new reading")
        let ttsSpeakingB = await mockTTS.isSpeaking
        XCTAssertTrue(ttsSpeakingB)
        XCTAssertEqual(orchestrator.state.lastOverlayMessage, "Reading selection (Safari)")
    }

    @MainActor
    func testSynchronousImmediateStopOnSupertonic3AndLocalHTTPBackends() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-sync-stop-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let multiChunkText = "First chunk is long enough to stand completely alone. Second chunk must never play after abort. Third chunk must also remain silent."

        // 1. Supertonic3NativeANESpeechOutputBackend
        let stController = GatedSupertonic3Controller()
        let stPlayer = ChunkPlayerSpy()
        let stCfg = Supertonic3ANEConfiguration(modelDirectory: "/nonexistent/supertonic-3-ane", maxChunkCharacters: 45)
        let stBackend = Supertonic3NativeANESpeechOutputBackend(
            configuration: stCfg,
            engineController: stController,
            testChunkPlayer: { data, gen in
                await stPlayer.play(data: data, generation: gen)
            }
        )
        let stCapture = FallbackSpySelectedTextProvider()
        await stCapture.setNext(SelectedTextCaptureResult(text: multiChunkText, source: .accessibilityDirect, appName: "Safari"))
        let stOrch = SkydiveOrchestrator(
            backend: ReaderDummyBackend(),
            speechInput: ReaderDummySpeechInput(),
            speechOutput: stBackend,
            selectedTextCapture: stCapture,
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp
        )

        _ = await stOrch.handleReadSelectedTextHotkey()
        await stPlayer.waitUntilPlayedCount(atLeast: 1)
        let stSpeakingBefore = await stBackend.isSpeaking
        XCTAssertTrue(stSpeakingBefore)

        // beginImmediateStopReadingIfActive() MUST synchronously clear backend.isSpeaking BEFORE finishImmediateStopReading runs
        let stToken = try XCTUnwrap(stOrch.beginImmediateStopReadingIfActive())
        let stSpeakingRightAfterBegin = await stBackend.isSpeaking
        XCTAssertFalse(stSpeakingRightAfterBegin, "Supertonic3 backend must stop synchronously in beginImmediateStopReadingIfActive()")

        // Re-enable immediately while same text is still selected -> dropped, no extra chunks
        _ = await stOrch.handleReadSelectedTextHotkey()
        await stPlayer.releaseCurrentPlay()
        await stOrch.finishImmediateStopReading(token: stToken)
        try await Task.sleep(nanoseconds: 80_000_000)

        let stPlayedCount = await stPlayer.playedEvents.count
        XCTAssertEqual(stPlayedCount, 1, "Aborted Supertonic3 chunks must never continue after re-enable")
        XCTAssertTrue(stOrch.state.isAutoReadSelectionEnabled)
        XCTAssertFalse(stOrch.state.isSpeaking)

        // 2. LocalHTTPNeuralTTSBackend
        let fakeWAV = PCM16WAVEncoder.encodeMonoWAV(samples: [0.0, 0.1, -0.1, 0.0], sampleRate: 24_000)
        let httpGate = SlowHTTPSynthGate(wavData: fakeWAV)
        let httpPlayer = ChunkPlayerSpy()
        let httpBackend = LocalHTTPNeuralTTSBackend(
            maxChunkCharacters: 45,
            firstChunkTargetCharacters: 28,
            testChunkSynthesizer: { text, _, _ in
                await httpGate.synthesize(text: text)
            },
            testChunkPlayer: { data, gen in
                await httpPlayer.play(data: data, generation: gen)
            }
        )
        let httpCapture = FallbackSpySelectedTextProvider()
        await httpCapture.setNext(SelectedTextCaptureResult(text: multiChunkText, source: .accessibilityDirect, appName: "Notes"))
        let httpOrch = SkydiveOrchestrator(
            backend: ReaderDummyBackend(),
            speechInput: ReaderDummySpeechInput(),
            speechOutput: httpBackend,
            selectedTextCapture: httpCapture,
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp
        )

        _ = await httpOrch.handleReadSelectedTextHotkey()
        await httpPlayer.waitUntilPlayedCount(atLeast: 1)
        let httpSpeakingBefore = await httpBackend.isSpeaking
        XCTAssertTrue(httpSpeakingBefore)

        let httpToken = try XCTUnwrap(httpOrch.beginImmediateStopReadingIfActive())
        let httpSpeakingRightAfterBegin = await httpBackend.isSpeaking
        XCTAssertFalse(httpSpeakingRightAfterBegin, "LocalHTTP backend must stop synchronously in beginImmediateStopReadingIfActive()")

        _ = await httpOrch.handleReadSelectedTextHotkey()
        await httpPlayer.releaseCurrentPlay()
        await httpOrch.finishImmediateStopReading(token: httpToken)
        try await Task.sleep(nanoseconds: 80_000_000)

        let httpPlayedCount = await httpPlayer.playedEvents.count
        XCTAssertEqual(httpPlayedCount, 1, "Aborted LocalHTTP chunks must never continue after re-enable")
        XCTAssertTrue(httpOrch.state.isAutoReadSelectionEnabled)
        XCTAssertFalse(httpOrch.state.isSpeaking)
    }

    @MainActor
    func testAbortDuringReadSourceAloudSynthesisDropsOldReading() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-abort-synth-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let gatedBackend = GatedReaderJSONBackend()
        let mockTTS = MockToggleSpeechOutput()
        let capture = FallbackSpySelectedTextProvider()
        await capture.setNext(.empty(appName: "Safari"))
        let orchestrator = SkydiveOrchestrator(
            backend: gatedBackend,
            speechInput: ReaderDummySpeechInput(),
            speechOutput: mockTTS,
            selectedTextCapture: capture,
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp
        )

        let readTask = Task { @MainActor in
            await orchestrator.readSourceAloud(source: .allSessionsOverview, speakAudio: true)
        }
        await gatedBackend.waitUntilStarted()
        XCTAssertTrue(orchestrator.isReadingActiveOrStarting)

        // Abort via hotkey during synthesis
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertFalse(orchestrator.isReadingActiveOrStarting)

        // Re-enable Auto-Read (idle)
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertTrue(orchestrator.state.isAutoReadSelectionEnabled)
        XCTAssertFalse(orchestrator.state.isSpeaking)

        // Now synthesis finishes -> must be dropped and never spoken!
        await gatedBackend.resume(json: #"{"spokenText":"Stale overview summary.","headline":"Overview","hasUrgentQuestionOrError":false}"#)
        _ = await readTask.value

        let spoken = await mockTTS.spokenTexts
        XCTAssertTrue(spoken.isEmpty, "Synthesis aborted mid-flight must never be spoken after re-enable")
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertTrue(orchestrator.state.isAutoReadSelectionEnabled)
    }
}

@MainActor
private final class MockSelectionObserver: SelectionChangeObserver {
    private(set) var isObserving = false
    private(set) var startCalls = 0
    private(set) var stopCalls = 0
    private var handler: (@MainActor (SelectionChangeEvent) -> Void)?

    func startObserving(onSelectionChange: @escaping @MainActor (SelectionChangeEvent) -> Void) {
        isObserving = true
        startCalls += 1
        handler = onSelectionChange
    }

    func stopObserving() {
        isObserving = false
        stopCalls += 1
        handler = nil
    }

    func emit(_ event: SelectionChangeEvent) {
        handler?(event)
    }
}

private final class MutableClock: @unchecked Sendable {
    private let lock = NSLock()
    private var current: Date

    init(start: Date) {
        self.current = start
    }

    var now: Date {
        lock.lock()
        defer { lock.unlock() }
        return current
    }

    func advance(by seconds: TimeInterval) {
        lock.lock()
        current = current.addingTimeInterval(seconds)
        lock.unlock()
    }
}

private actor FallbackSpySelectedTextProvider: SelectedTextCaptureProvider {
    private var nextResult: SelectedTextCaptureResult = .empty()
    private(set) var recordedFallbackFlags: [Bool] = []

    func setNext(_ result: SelectedTextCaptureResult) {
        nextResult = result
    }

    func captureSelectedText() async -> SelectedTextCaptureResult {
        await captureSelectedText(allowPasteboardFallback: true)
    }

    func captureSelectedText(allowPasteboardFallback: Bool) async -> SelectedTextCaptureResult {
        recordedFallbackFlags.append(allowPasteboardFallback)
        return nextResult
    }
}

private actor EventOrderLog {
    private(set) var events: [String] = []
    func append(_ name: String) { events.append(name) }
}

private actor CancellationWaitGate {
    private var started = false
    private(set) var observedCancellation = false
    private var startWaiters: [CheckedContinuation<Void, Never>] = []
    private var cancelContinuation: CheckedContinuation<Void, Never>?

    func waitUntilStarted() async {
        if started { return }
        await withCheckedContinuation { cont in
            startWaiters.append(cont)
        }
    }

    func waitUntilCancelled() async {
        started = true
        let waiters = startWaiters
        startWaiters.removeAll()
        for w in waiters { w.resume() }

        await withTaskCancellationHandler {
            await withCheckedContinuation { cont in
                if Task.isCancelled {
                    observedCancellation = true
                    cont.resume()
                    return
                }
                cancelContinuation = cont
            }
        } onCancel: {
            Task { await self.markCancelled() }
        }
    }

    private func markCancelled() {
        observedCancellation = true
        cancelContinuation?.resume()
        cancelContinuation = nil
    }
}

private actor CopyCallCounter {
    private(set) var count = 0
    func increment() { count += 1 }
}

private actor MockReaderPasteboard: PasteboardDriver {
    private(set) var currentItems: [PasteboardItemSnapshot]
    private var changeCount: Int
    private var stringValue: String?
    private(set) var restoreCalls = 0

    init(items: [PasteboardItemSnapshot], initialCount: Int) {
        self.currentItems = items
        self.changeCount = initialCount
    }

    func currentChangeCount() async -> Int { changeCount }
    func snapshotItems() async -> [PasteboardItemSnapshot] { currentItems }
    func writeString(_ text: String) async -> Int {
        stringValue = text
        changeCount += 1
        return changeCount
    }
    func readString() async -> String? { stringValue }
    func simulateAppCopy(_ text: String) {
        stringValue = text
        currentItems = [PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data(text.utf8)])]
        changeCount += 1
    }
    func restoreItems(_ items: [PasteboardItemSnapshot]) async {
        restoreCalls += 1
        currentItems = items
        changeCount += 1
    }
}

private actor MockSelectedTextProvider: SelectedTextCaptureProvider {
    private var nextResult: SelectedTextCaptureResult
    init(nextResult: SelectedTextCaptureResult) { self.nextResult = nextResult }
    func setNext(_ r: SelectedTextCaptureResult) { nextResult = r }
    func captureSelectedText() async -> SelectedTextCaptureResult { nextResult }
}

private actor MockToggleSpeechOutput: SpeechOutputBackend {
    nonisolated let backendName = "Mock TTS"
    private(set) var spokenTexts: [String] = []
    private(set) var stopCalls = 0
    private var speaking = false
    var isSpeaking: Bool { speaking }
    func setSpeaking(_ value: Bool) { speaking = value }
    func speak(_ text: String, rate: Float?) async {
        spokenTexts.append(text)
        speaking = true
    }
    func stopImmediately() async {
        stopCalls += 1
        speaking = false
    }
}

private struct ReaderDummyBackend: StochasticModelBackend {
    let backendName = "Dummy"
    func checkHealth() async -> StochasticBackendStatus {
        StochasticBackendStatus(backendName: backendName, isAvailable: false, detail: "dummy")
    }
    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        throw StochasticBackendError.invalidResponse("dummy")
    }
}

private struct ReaderDummySpeechInput: SpeechInputBackend {
    let backendName = "Dummy STT"
    func startListening(onEvent: @escaping @Sendable (SpeechInputEvent) -> Void) async throws {}
    func stopListening() async {}
}

private actor GatedSelectedTextProvider: SelectedTextCaptureProvider {
    private var started = false
    private(set) var captureCallCount = 0
    private var subsequentResult: SelectedTextCaptureResult?
    private var startWaiters: [CheckedContinuation<Void, Never>] = []
    private var captureContinuation: CheckedContinuation<SelectedTextCaptureResult, Never>?

    func setSubsequentResult(_ result: SelectedTextCaptureResult) {
        subsequentResult = result
    }

    func captureSelectedText() async -> SelectedTextCaptureResult {
        captureCallCount += 1
        if started, let subsequentResult {
            return subsequentResult
        }
        started = true
        let waiters = startWaiters
        startWaiters.removeAll()
        for w in waiters { w.resume() }
        return await withCheckedContinuation { cont in
            captureContinuation = cont
        }
    }

    func waitUntilCaptureStarted() async {
        if started { return }
        await withCheckedContinuation { cont in
            startWaiters.append(cont)
        }
    }

    func resume(with result: SelectedTextCaptureResult) {
        captureContinuation?.resume(returning: result)
        captureContinuation = nil
    }
}

private actor GatedSpeechOutput: SpeechOutputBackend {
    nonisolated let backendName = "Gated TTS"
    private var speaking = false
    private var speakStarted = false
    private(set) var stopCalls = 0
    private var startWaiters: [CheckedContinuation<Void, Never>] = []
    private var speakContinuation: CheckedContinuation<Bool, Never>?

    var isSpeaking: Bool { speaking }

    func speak(_ text: String, rate: Float?) async {
        speakStarted = true
        let waiters = startWaiters
        startWaiters.removeAll()
        for w in waiters { w.resume() }
        let shouldBeSpeaking = await withCheckedContinuation { cont in
            speakContinuation = cont
        }
        speaking = shouldBeSpeaking
    }

    func waitUntilSpeakStarted() async {
        if speakStarted { return }
        await withCheckedContinuation { cont in
            startWaiters.append(cont)
        }
    }

    func resumeSpeak(stillSpeaking: Bool) {
        speakContinuation?.resume(returning: stillSpeaking)
        speakContinuation = nil
    }

    func stopImmediately() async {
        stopCalls += 1
        speaking = false
    }
}

private struct MockReaderJSONBackend: StochasticModelBackend {
    let backendName = "MockReaderJSON"
    func checkHealth() async -> StochasticBackendStatus {
        StochasticBackendStatus(backendName: backendName, isAvailable: true, detail: "mock")
    }
    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        let json = #"{"spokenText":"All sessions look healthy.","headline":"Overview","hasUrgentQuestionOrError":false}"#
        return try JSONDecoder().decode(T.self, from: Data(json.utf8))
    }
}

private actor GatedReaderJSONBackend: StochasticModelBackend {
    nonisolated let backendName = "GatedReaderJSON"
    private var started = false
    private var startWaiters: [CheckedContinuation<Void, Never>] = []
    private var responseContinuation: CheckedContinuation<String, Never>?

    func checkHealth() async -> StochasticBackendStatus {
        StochasticBackendStatus(backendName: backendName, isAvailable: true, detail: "mock")
    }

    func waitUntilStarted() async {
        if started { return }
        await withCheckedContinuation { cont in
            startWaiters.append(cont)
        }
    }

    func resume(json: String) {
        responseContinuation?.resume(returning: json)
        responseContinuation = nil
    }

    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        started = true
        let waiters = startWaiters
        startWaiters.removeAll()
        for w in waiters { w.resume() }
        let json = await withCheckedContinuation { cont in
            responseContinuation = cont
        }
        return try JSONDecoder().decode(T.self, from: Data(json.utf8))
    }
}

private actor GatedSupertonic3Controller: Supertonic3ANEEngineControlling {
    private let wav = PCM16WAVEncoder.encodeMonoWAV(samples: [0.0, 0.2, -0.2, 0.0], sampleRate: 44_100)
    private var gateNext = false
    private var gatedStarted = false
    private var startWaiters: [CheckedContinuation<Void, Never>] = []
    private var gateContinuation: CheckedContinuation<Void, Never>?

    func prewarm() async {}
    func unloadModels() async {}

    func enableGateForNextSynth() {
        gateNext = true
        gatedStarted = false
    }

    func waitUntilGatedSynthStarted() async {
        if gatedStarted { return }
        await withCheckedContinuation { cont in
            startWaiters.append(cont)
        }
    }

    func releaseGatedSynth() {
        gateContinuation?.resume()
        gateContinuation = nil
    }

    func synthesizeWAV(text: String, voice: String?, speed: Float?) async -> Data? {
        if gateNext {
            gateNext = false
            gatedStarted = true
            let waiters = startWaiters
            startWaiters.removeAll()
            for w in waiters { w.resume() }
            await withCheckedContinuation { cont in
                gateContinuation = cont
            }
        }
        return wav
    }
}

private actor SlowHTTPSynthGate {
    private let wavData: Data
    private var gateNext = false
    private var gatedStarted = false
    private var startWaiters: [CheckedContinuation<Void, Never>] = []
    private var gateContinuation: CheckedContinuation<Void, Never>?

    init(wavData: Data) {
        self.wavData = wavData
    }

    func enableGateForNextCall() {
        gateNext = true
        gatedStarted = false
    }

    func waitUntilGatedCallStarted() async {
        if gatedStarted { return }
        await withCheckedContinuation { cont in
            startWaiters.append(cont)
        }
    }

    func releaseGatedCall() {
        gateContinuation?.resume()
        gateContinuation = nil
    }

    func synthesize(text: String) async -> Data? {
        if gateNext {
            gateNext = false
            gatedStarted = true
            let waiters = startWaiters
            startWaiters.removeAll()
            for w in waiters { w.resume() }
            await withCheckedContinuation { cont in
                gateContinuation = cont
            }
        }
        return wavData
    }
}

private actor ChunkPlayerSpy {
    struct Event: Sendable {
        let data: Data
        let generation: UInt64
    }
    private(set) var playedEvents: [Event] = []
    private var countWaiters: [(target: Int, cont: CheckedContinuation<Void, Never>)] = []
    private var currentPlay: (generation: UInt64, cont: CheckedContinuation<Void, Never>)?
    private var cancelledGenerations: Set<UInt64> = []

    func reset() {
        playedEvents.removeAll()
        cancelledGenerations.removeAll()
        currentPlay?.cont.resume()
        currentPlay = nil
    }

    func play(data: Data, generation: UInt64) async {
        playedEvents.append(Event(data: data, generation: generation))
        let ready = countWaiters.filter { playedEvents.count >= $0.target }
        countWaiters.removeAll { playedEvents.count >= $0.target }
        for r in ready { r.cont.resume() }
        await withTaskCancellationHandler {
            await withCheckedContinuation { cont in
                if Task.isCancelled || cancelledGenerations.contains(generation) {
                    cont.resume()
                    return
                }
                currentPlay = (generation: generation, cont: cont)
            }
        } onCancel: {
            Task { await self.cancelPlay(generation: generation) }
        }
    }

    func waitUntilPlayedCount(atLeast target: Int) async {
        if playedEvents.count >= target { return }
        await withCheckedContinuation { cont in
            countWaiters.append((target: target, cont: cont))
        }
    }

    func cancelPlay(generation: UInt64) {
        cancelledGenerations.insert(generation)
        if let active = currentPlay, active.generation == generation {
            currentPlay = nil
            active.cont.resume()
        }
    }

    func releaseCurrentPlay() {
        if let active = currentPlay {
            cancelledGenerations.insert(active.generation)
            currentPlay = nil
            active.cont.resume()
        }
    }
}

final class HIDKeyboardObserverLifecycleAndTrackerTests: XCTestCase {
    func testInitialGrantStartsOnceAndSuppressesDuplicatePollsWhileStartingOrActive() {
        var lifecycle = HIDKeyboardObserverLifecycle()
        XCTAssertEqual(lifecycle.state, .idle)

        // Not granted while idle -> .none
        XCTAssertEqual(lifecycle.evaluatePoll(isInputMonitoringGranted: false, now: 10), .none)
        XCTAssertEqual(lifecycle.state, .idle)

        // First grant -> .start(gen1)
        XCTAssertEqual(lifecycle.evaluatePoll(isInputMonitoringGranted: true, now: 10), .start(generation: 1))
        XCTAssertEqual(lifecycle.state, .starting(generation: 1))

        // Repeated polls while starting -> .none
        XCTAssertEqual(lifecycle.evaluatePoll(isInputMonitoringGranted: true, now: 12), .none)
        XCTAssertEqual(lifecycle.evaluatePoll(isInputMonitoringGranted: true, now: 100), .none)

        // Stale generation completion is ignored
        XCTAssertFalse(lifecycle.recordStartSucceeded(generation: 999))
        XCTAssertEqual(lifecycle.state, .starting(generation: 1))

        // Matching generation transitions to active
        XCTAssertTrue(lifecycle.recordStartSucceeded(generation: 1))
        XCTAssertEqual(lifecycle.state, .active(generation: 1))

        // Repeated polls while active -> .none
        XCTAssertEqual(lifecycle.evaluatePoll(isInputMonitoringGranted: true, now: 200), .none)
        XCTAssertFalse(lifecycle.recordStartFailed(generation: 1, now: 200))
        XCTAssertEqual(lifecycle.state, .active(generation: 1))
    }

    func testFailureBackoffProgressionAndMaxAttemptsCap() {
        var lifecycle = HIDKeyboardObserverLifecycle(
            backoffScheduleSeconds: [5, 15, 45, 120, 300],
            maxAttempts: 5
        )
        let expectedDelays: [TimeInterval] = [5, 15, 45, 120, 300]
        var now: TimeInterval = 100

        for (index, delay) in expectedDelays.enumerated() {
            let attempt = index + 1
            let expectedGen = UInt64(attempt)
            XCTAssertEqual(
                lifecycle.evaluatePoll(isInputMonitoringGranted: true, now: now),
                .start(generation: expectedGen)
            )
            // Stale failure ignored
            XCTAssertFalse(lifecycle.recordStartFailed(generation: expectedGen + 1, now: now))
            // Valid failure records backoff
            XCTAssertTrue(lifecycle.recordStartFailed(generation: expectedGen, now: now))
            XCTAssertEqual(
                lifecycle.state,
                .failedBackoff(attempts: attempt, nextRetryAt: now + delay)
            )

            // Polling strictly before nextRetryAt stays suppressed
            XCTAssertEqual(
                lifecycle.evaluatePoll(isInputMonitoringGranted: true, now: now + delay - 0.01),
                .none
            )
            now += delay
        }

        // After hitting maxAttempts (5), even far-future polls stop retrying permanently
        XCTAssertEqual(
            lifecycle.evaluatePoll(isInputMonitoringGranted: true, now: now + 10_000),
            .none
        )
        XCTAssertEqual(
            lifecycle.state,
            .failedBackoff(attempts: 5, nextRetryAt: now)
        )
    }

    func testRevocationAndResetBackoffTransitions() {
        var lifecycle = HIDKeyboardObserverLifecycle(backoffScheduleSeconds: [5, 15], maxAttempts: 2)

        // Revoke during .starting -> .teardown
        XCTAssertEqual(lifecycle.evaluatePoll(isInputMonitoringGranted: true, now: 1), .start(generation: 1))
        XCTAssertEqual(lifecycle.evaluatePoll(isInputMonitoringGranted: false, now: 2), .teardown)
        XCTAssertEqual(lifecycle.state, .idle)

        // Revoke during .active -> .teardown
        XCTAssertEqual(lifecycle.evaluatePoll(isInputMonitoringGranted: true, now: 3), .start(generation: 2))
        XCTAssertTrue(lifecycle.recordStartSucceeded(generation: 2))
        XCTAssertEqual(lifecycle.evaluatePoll(isInputMonitoringGranted: false, now: 4), .teardown)
        XCTAssertEqual(lifecycle.state, .idle)

        // Exhaust backoff, then revoke -> .none and clears backoff so re-grant starts immediately
        XCTAssertEqual(lifecycle.evaluatePoll(isInputMonitoringGranted: true, now: 10), .start(generation: 3))
        XCTAssertTrue(lifecycle.recordStartFailed(generation: 3, now: 10))
        XCTAssertEqual(lifecycle.evaluatePoll(isInputMonitoringGranted: true, now: 15), .start(generation: 4))
        XCTAssertTrue(lifecycle.recordStartFailed(generation: 4, now: 15))
        XCTAssertEqual(lifecycle.evaluatePoll(isInputMonitoringGranted: true, now: 500), .none)

        XCTAssertEqual(lifecycle.evaluatePoll(isInputMonitoringGranted: false, now: 501), .none)
        XCTAssertEqual(lifecycle.state, .idle)
        XCTAssertEqual(lifecycle.evaluatePoll(isInputMonitoringGranted: true, now: 502), .start(generation: 5))

        // resetBackoff leaves .starting and .active untouched
        lifecycle.resetBackoff()
        XCTAssertEqual(lifecycle.state, .starting(generation: 5))
        XCTAssertTrue(lifecycle.recordStartSucceeded(generation: 5))
        lifecycle.resetBackoff()
        XCTAssertEqual(lifecycle.state, .active(generation: 5))

        // resetBackoff clears .failedBackoff
        lifecycle.markStopped()
        XCTAssertEqual(lifecycle.state, .idle)
        XCTAssertEqual(lifecycle.evaluatePoll(isInputMonitoringGranted: true, now: 600), .start(generation: 6))
        XCTAssertTrue(lifecycle.recordStartFailed(generation: 6, now: 600))
        lifecycle.resetBackoff()
        XCTAssertEqual(lifecycle.state, .idle)
        XCTAssertEqual(lifecycle.evaluatePoll(isInputMonitoringGranted: true, now: 601), .start(generation: 7))
    }

    func testLifecycleEdgeInputsInvalidTimestampsAndSchedules() {
        // Empty backoff schedule falls back to 5.0s; maxAttempts=0 means unlimited retries
        var unlimited = HIDKeyboardObserverLifecycle(backoffScheduleSeconds: [], maxAttempts: 0)
        XCTAssertEqual(unlimited.evaluatePoll(isInputMonitoringGranted: true, now: .nan), .start(generation: 1))
        XCTAssertTrue(unlimited.recordStartFailed(generation: 1, now: .infinity))
        XCTAssertEqual(unlimited.state, .failedBackoff(attempts: 1, nextRetryAt: 5.0))
        XCTAssertEqual(unlimited.evaluatePoll(isInputMonitoringGranted: true, now: 4.9), .none)
        XCTAssertEqual(unlimited.evaluatePoll(isInputMonitoringGranted: true, now: 5.0), .start(generation: 2))

        // Negative and NaN delays fall back to 5.0s
        var badDelays = HIDKeyboardObserverLifecycle(backoffScheduleSeconds: [-10, .nan], maxAttempts: 3)
        XCTAssertEqual(badDelays.evaluatePoll(isInputMonitoringGranted: true, now: 10), .start(generation: 1))
        XCTAssertTrue(badDelays.recordStartFailed(generation: 1, now: 10))
        XCTAssertEqual(badDelays.state, .failedBackoff(attempts: 1, nextRetryAt: 15.0))
        XCTAssertEqual(badDelays.evaluatePoll(isInputMonitoringGranted: true, now: 15.0), .start(generation: 2))
        XCTAssertTrue(badDelays.recordStartFailed(generation: 2, now: 15.0))
        XCTAssertEqual(badDelays.state, .failedBackoff(attempts: 2, nextRetryAt: 20.0))
    }

    func testLockedRecentKeyboardDeviceTrackerBehaviorAndConcurrency() async {
        let tracker = LockedRecentKeyboardDeviceTracker(maxAgeSeconds: 0.25)
        let razer = KeyboardDeviceIdentifier.razerOrnataChroma
        let apple = KeyboardDeviceIdentifier.appleInternalKeyboard

        XCTAssertNil(tracker.currentDevice(at: 1.0))

        tracker.recordKeyActivity(device: razer, at: 10.0)
        XCTAssertEqual(tracker.currentDevice(at: 10.1), razer)
        XCTAssertEqual(tracker.currentDevice(at: 10.25), razer)
        XCTAssertNil(tracker.currentDevice(at: 10.26)) // stale
        XCTAssertNil(tracker.currentDevice(at: 9.99))  // before timestamp

        // Virtual keyboard clears attribution
        tracker.recordKeyActivity(device: apple, at: 20.0, isVirtualKeyboard: true)
        XCTAssertNil(tracker.currentDevice(at: 20.05))

        // Reset clears attribution
        tracker.recordKeyActivity(device: apple, at: 30.0)
        XCTAssertEqual(tracker.currentDevice(at: 30.1), apple)
        tracker.reset()
        XCTAssertNil(tracker.currentDevice(at: 30.1))

        // Concurrent multi-task read/write stress
        await withTaskGroup(of: Void.self) { group in
            for i in 0..<8 {
                let device = (i % 2 == 0) ? razer : apple
                group.addTask {
                    for step in 0..<500 {
                        let t = Double(step) * 0.01
                        tracker.recordKeyActivity(device: device, at: t)
                        _ = tracker.currentDevice(at: t + 0.05)
                    }
                }
            }
        }
        tracker.reset()
        XCTAssertNil(tracker.currentDevice(at: 100.0))
    }
}
