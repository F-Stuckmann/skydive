import AVFAudio
import Foundation
import XCTest
@testable import SkydiveCore

final class DictationHotkeyAndMenuBarFlowTests: XCTestCase {
    // MARK: - Fn + Space Global Hotkey Matcher Edge Cases

    func testFnSpaceMatcherTriggersOnceConsumesDownAndUpAndHandlesOutOfOrderRelease() {
        var matcher = GlobalHotkeyEventMatcher(bindings: [
            .init(chord: .fnSpace, action: .primaryVoiceToggle),
        ])

        // 1. Standard sequence matching Karabiner trace: Fn down -> Space down -> Space up -> Fn up
        let down = matcher.handleKeyEvent(
            keyCode: HotkeyChord.spacebarKeyCode,
            kind: .keyDown,
            modifiers: [.fn],
            isAutorepeat: false
        )
        XCTAssertTrue(down.shouldConsumeEvent)
        XCTAssertEqual(down.triggeredAction, .primaryVoiceToggle)

        // 2. Autorepeat while holding Fn + Space must be consumed WITHOUT firing a second toggle
        let repeatDown = matcher.handleKeyEvent(
            keyCode: HotkeyChord.spacebarKeyCode,
            kind: .keyDown,
            modifiers: [.fn],
            isAutorepeat: true
        )
        XCTAssertTrue(repeatDown.shouldConsumeEvent)
        XCTAssertNil(repeatDown.triggeredAction)

        let up = matcher.handleKeyEvent(
            keyCode: HotkeyChord.spacebarKeyCode,
            kind: .keyUp,
            modifiers: [.fn]
        )
        XCTAssertTrue(up.shouldConsumeEvent)
        XCTAssertNil(up.triggeredAction)

        // 3. Out-of-order release: user releases Fn BEFORE releasing Space -> orphaned Space keyUp MUST still be consumed!
        let secondDown = matcher.handleKeyEvent(
            keyCode: HotkeyChord.spacebarKeyCode,
            kind: .keyDown,
            modifiers: [.fn]
        )
        XCTAssertEqual(secondDown.triggeredAction, .primaryVoiceToggle)
        let orphanedUp = matcher.handleKeyEvent(
            keyCode: HotkeyChord.spacebarKeyCode,
            kind: .keyUp,
            modifiers: [] // Fn already released!
        )
        XCTAssertTrue(orphanedUp.shouldConsumeEvent)
        XCTAssertNil(orphanedUp.triggeredAction)

        // 4. Subsequent normal Spacebar press passes through untouched
        let normalDown = matcher.handleKeyEvent(keyCode: HotkeyChord.spacebarKeyCode, kind: .keyDown, modifiers: [])
        let normalUp = matcher.handleKeyEvent(keyCode: HotkeyChord.spacebarKeyCode, kind: .keyUp, modifiers: [])
        XCTAssertEqual(normalDown, .passThrough)
        XCTAssertEqual(normalUp, .passThrough)
    }

    func testFnSpaceMatcherRejectsExtraModifiersWrongKeysAndResetsCleanly() {
        var matcher = GlobalHotkeyEventMatcher()

        // Bare space, Cmd+Space (Spotlight), Option+Space, Fn+Cmd+Space, Fn+Shift+Space, Fn+Return must pass through
        let nonMatching: [(UInt16, HotkeyModifiers)] = [
            (HotkeyChord.spacebarKeyCode, []),
            (HotkeyChord.spacebarKeyCode, [.command]),
            (HotkeyChord.spacebarKeyCode, [.option]),
            (HotkeyChord.spacebarKeyCode, [.fn, .command]),
            (HotkeyChord.spacebarKeyCode, [.fn, .shift]),
            (HotkeyChord.spacebarKeyCode, [.fn, .option]),
            (HotkeyChord.keyFCode, [.fn]),
            (36, [.fn]), // Return
        ]
        for (code, mods) in nonMatching {
            let outcome = matcher.handleKeyEvent(keyCode: code, kind: .keyDown, modifiers: mods)
            XCTAssertEqual(outcome, .passThrough, "Unexpected match for keyCode=\(code) mods=\(mods)")
        }

        // Reset clears suppressed state (e.g. after CGEventTap timeout)
        _ = matcher.handleKeyEvent(keyCode: HotkeyChord.spacebarKeyCode, kind: .keyDown, modifiers: [.fn])
        matcher.reset()
        let upAfterReset = matcher.handleKeyEvent(keyCode: HotkeyChord.spacebarKeyCode, kind: .keyUp, modifiers: [])
        XCTAssertEqual(upAfterReset, .passThrough)
    }

    func testEscapeMatcherOnlyConsumesBareEscapeWhenAbortContextIsActiveAndHandlesAutorepeatAndOrphanedUp() {
        var matcher = GlobalHotkeyEventMatcher()
        let esc = HotkeyKeyCodeCatalog.escapeKeyCode

        // 1. When idle (isAbortContextActive == false), bare Escape MUST pass through untouched on every keyboard
        let devices: [KeyboardDeviceIdentifier?] = [.appleInternalKeyboard, .razerOrnataChroma, nil]
        for device in devices {
            let idleDown = matcher.handleKeyEvent(
                keyCode: esc,
                kind: .keyDown,
                modifiers: [],
                sourceDevice: device,
                isAbortContextActive: false
            )
            let idleUp = matcher.handleKeyEvent(
                keyCode: esc,
                kind: .keyUp,
                modifiers: [],
                sourceDevice: device,
                isAbortContextActive: false
            )
            XCTAssertEqual(idleDown, .passThrough, "Idle Escape keyDown must pass through for device=\(String(describing: device))")
            XCTAssertEqual(idleUp, .passThrough, "Idle Escape keyUp must pass through for device=\(String(describing: device))")
        }

        // 2. When active, bare Escape consumes keyDown, triggers .abortCurrentInsertion once,
        //    swallows autorepeat, and still consumes matching keyUp even after abort context becomes idle!
        for device in devices {
            let activeDown = matcher.handleKeyEvent(
                keyCode: esc,
                kind: .keyDown,
                modifiers: [],
                isAutorepeat: false,
                sourceDevice: device,
                isAbortContextActive: true
            )
            XCTAssertTrue(activeDown.shouldConsumeEvent)
            XCTAssertEqual(activeDown.triggeredAction, .abortCurrentInsertion)

            let repeatDown = matcher.handleKeyEvent(
                keyCode: esc,
                kind: .keyDown,
                modifiers: [],
                isAutorepeat: true,
                sourceDevice: device,
                isAbortContextActive: false // even if abort already transitioned to idle while held!
            )
            XCTAssertTrue(repeatDown.shouldConsumeEvent)
            XCTAssertNil(repeatDown.triggeredAction)

            let orphanedUp = matcher.handleKeyEvent(
                keyCode: esc,
                kind: .keyUp,
                modifiers: [],
                sourceDevice: device,
                isAbortContextActive: false
            )
            XCTAssertTrue(orphanedUp.shouldConsumeEvent, "Matching Escape keyUp must be swallowed so focused app sees no orphan")
            XCTAssertNil(orphanedUp.triggeredAction)
        }

        // 3. Modified Escape combos (Cmd+Esc, Option+Esc, Ctrl+Esc, Shift+Esc, Fn+Esc) ALWAYS pass through
        let modifiedCombos: [HotkeyModifiers] = [[.command], [.option], [.control], [.shift], [.fn], [.command, .option]]
        for mods in modifiedCombos {
            let outcome = matcher.handleKeyEvent(
                keyCode: esc,
                kind: .keyDown,
                modifiers: mods,
                isAbortContextActive: true
            )
            XCTAssertEqual(outcome, .passThrough, "Modified Escape (\(mods)) must pass through untouched")
        }

        // 4. Subsequent idle Escape passes through cleanly after previous Escape finished
        XCTAssertEqual(
            matcher.handleKeyEvent(keyCode: esc, kind: .keyDown, modifiers: [], isAbortContextActive: false),
            .passThrough
        )

        // 5. Reset clears suppressed Escape state cleanly
        _ = matcher.handleKeyEvent(keyCode: esc, kind: .keyDown, modifiers: [], isAbortContextActive: true)
        matcher.reset()
        XCTAssertEqual(
            matcher.handleKeyEvent(keyCode: esc, kind: .keyUp, modifiers: [], isAbortContextActive: false),
            .passThrough
        )
    }

    func testDeviceScopedRazerLeftOptionSpaceTriggersOnlyOnRazerAndNeverOnAppleOrVirtualKeyboards() {
        var matcher = GlobalHotkeyEventMatcher() // uses defaultBindings (Fn+Space + Razer-only Left Option+Space)

        // 1. Razer Ornata Chroma (5426:542) + Left Option + Space -> triggers & consumes down, autorepeat, and orphaned up
        let razerDown = matcher.handleKeyEvent(
            keyCode: HotkeyChord.spacebarKeyCode,
            kind: .keyDown,
            modifiers: [.option],
            isAutorepeat: false,
            sourceDevice: .razerOrnataChroma,
            optionSide: .left
        )
        XCTAssertTrue(razerDown.shouldConsumeEvent)
        XCTAssertEqual(razerDown.triggeredAction, .primaryVoiceToggle)

        let razerRepeat = matcher.handleKeyEvent(
            keyCode: HotkeyChord.spacebarKeyCode,
            kind: .keyDown,
            modifiers: [.option],
            isAutorepeat: true,
            sourceDevice: .razerOrnataChroma,
            optionSide: .left
        )
        XCTAssertTrue(razerRepeat.shouldConsumeEvent)
        XCTAssertNil(razerRepeat.triggeredAction)

        // Out-of-order release (Left Option released before Space) -> must still consume Space keyUp
        let razerOrphanedUp = matcher.handleKeyEvent(
            keyCode: HotkeyChord.spacebarKeyCode,
            kind: .keyUp,
            modifiers: [],
            sourceDevice: nil,
            optionSide: nil
        )
        XCTAssertTrue(razerOrphanedUp.shouldConsumeEvent)
        XCTAssertNil(razerOrphanedUp.triggeredAction)

        // 2. Apple Internal Keyboard, Apple Magic Keyboard, unknown/virtual (nil), and other USB keyboards
        //    MUST NOT trigger on Left Option + Space
        let nonRazerDevices: [KeyboardDeviceIdentifier?] = [
            .appleInternalKeyboard,
            .appleMagicKeyboard,
            KeyboardDeviceIdentifier(vendorID: 1133, productID: 49974), // Logitech G213
            nil, // unknown or Karabiner virtual keyboard
        ]
        for device in nonRazerDevices {
            let outcome = matcher.handleKeyEvent(
                keyCode: HotkeyChord.spacebarKeyCode,
                kind: .keyDown,
                modifiers: [.option],
                sourceDevice: device,
                optionSide: .left
            )
            XCTAssertEqual(outcome, .passThrough, "Left Option + Space must NOT trigger for device=\(String(describing: device))")
        }

        // 3. On Razer Ornata Chroma, Right Option + Space, Both Options + Space, unknown option side,
        //    Option + Shift + Space (⌥⇧Space secondary shortcut), and Option + Cmd + Space MUST pass through
        let rejectedRazerCases: [(UInt16, HotkeyModifiers, HotkeyModifierSide?)] = [
            (HotkeyChord.spacebarKeyCode, [.option], .right),
            (HotkeyChord.spacebarKeyCode, [.option], .both),
            (HotkeyChord.spacebarKeyCode, [.option], nil),
            (HotkeyChord.spacebarKeyCode, [.option, .shift], .left),
            (HotkeyChord.spacebarKeyCode, [.option, .command], .left),
            (HotkeyChord.spacebarKeyCode, [.option, .control], .left),
            (HotkeyChord.spacebarKeyCode, [], nil),
            (HotkeyChord.keyFCode, [.option], .left),
        ]
        for (code, mods, side) in rejectedRazerCases {
            let outcome = matcher.handleKeyEvent(
                keyCode: code,
                kind: .keyDown,
                modifiers: mods,
                sourceDevice: .razerOrnataChroma,
                optionSide: side
            )
            XCTAssertEqual(outcome, .passThrough, "Unexpected Razer match for code=\(code) mods=\(mods) side=\(String(describing: side))")
        }

        // 4. Apple keyboards continue to trigger on Fn + Space regardless of sourceDevice
        let appleFnSpace = matcher.handleKeyEvent(
            keyCode: HotkeyChord.spacebarKeyCode,
            kind: .keyDown,
            modifiers: [.fn],
            sourceDevice: .appleInternalKeyboard,
            optionSide: nil
        )
        XCTAssertTrue(appleFnSpace.shouldConsumeEvent)
        XCTAssertEqual(appleFnSpace.triggeredAction, .primaryVoiceToggle)
    }

    func testRecentKeyboardDeviceTrackerHandlesFreshStaleVirtualAndResetEdgeCases() {
        var tracker = RecentKeyboardDeviceTracker(maxAgeSeconds: 0.25)

        // Initially empty
        XCTAssertNil(tracker.currentDevice(at: 10.0))

        // Fresh Razer activity within 0.25s window
        tracker.recordKeyActivity(device: .razerOrnataChroma, at: 10.0, isVirtualKeyboard: false)
        XCTAssertEqual(tracker.currentDevice(at: 10.0), .razerOrnataChroma)
        XCTAssertEqual(tracker.currentDevice(at: 10.25), .razerOrnataChroma)

        // Stale past maxAgeSeconds or clock-skew before recorded timestamp -> returns nil
        XCTAssertNil(tracker.currentDevice(at: 10.251))
        XCTAssertNil(tracker.currentDevice(at: 9.99))

        // Switching to Apple keyboard immediately overrides Razer
        tracker.recordKeyActivity(device: .appleInternalKeyboard, at: 10.1, isVirtualKeyboard: false)
        XCTAssertEqual(tracker.currentDevice(at: 10.15), .appleInternalKeyboard)

        // Karabiner virtual keyboard event clears physical attribution so device-scoped bindings cannot misfire
        tracker.recordKeyActivity(device: .razerOrnataChroma, at: 10.2, isVirtualKeyboard: false)
        tracker.recordKeyActivity(device: .appleInternalKeyboard, at: 10.21, isVirtualKeyboard: true)
        XCTAssertNil(tracker.currentDevice(at: 10.22))

        // Explicit reset clears state
        tracker.recordKeyActivity(device: .razerOrnataChroma, at: 10.3, isVirtualKeyboard: false)
        tracker.reset()
        XCTAssertNil(tracker.currentDevice(at: 10.31))
    }

    func testHotkeyKeyCodeCatalogValidationFormattingAndBuiltInDeviceIdentityEdgeCases() throws {
        // Bare typing keys, Escape, and modifier-only keys must be rejected
        XCTAssertFalse(HotkeyKeyCodeCatalog.isValidHotkey(keyCode: HotkeyChord.spacebarKeyCode, modifiers: []))
        XCTAssertFalse(HotkeyKeyCodeCatalog.isValidHotkey(keyCode: 0, modifiers: [])) // 'A'
        XCTAssertFalse(HotkeyKeyCodeCatalog.isValidHotkey(keyCode: HotkeyKeyCodeCatalog.escapeKeyCode, modifiers: []))
        XCTAssertFalse(HotkeyKeyCodeCatalog.isValidHotkey(keyCode: HotkeyKeyCodeCatalog.escapeKeyCode, modifiers: [.command]))
        for modKey in HotkeyKeyCodeCatalog.modifierOnlyKeyCodes {
            XCTAssertFalse(HotkeyKeyCodeCatalog.isValidHotkey(keyCode: modKey, modifiers: [.option]))
        }

        // Standalone function keys (F1..F20) and modifier+key chords are valid
        XCTAssertTrue(HotkeyKeyCodeCatalog.isValidHotkey(keyCode: 96, modifiers: []))  // F5
        XCTAssertTrue(HotkeyKeyCodeCatalog.isValidHotkey(keyCode: 105, modifiers: [])) // F13
        XCTAssertTrue(HotkeyKeyCodeCatalog.isValidHotkey(keyCode: HotkeyChord.spacebarKeyCode, modifiers: [.option]))
        XCTAssertTrue(HotkeyKeyCodeCatalog.isValidHotkey(keyCode: 2, modifiers: [.control, .shift])) // Ctrl+Shift+D

        // Display formatting & Karabiner key mapping edge cases
        XCTAssertEqual(
            HotkeyKeyCodeCatalog.formatChord(keyCode: 49, modifiers: [.option], optionSide: .left),
            "Left Option + Space"
        )
        XCTAssertEqual(
            HotkeyKeyCodeCatalog.formatChord(keyCode: 49, modifiers: [.option], optionSide: .right),
            "Right Option + Space"
        )
        XCTAssertEqual(HotkeyKeyCodeCatalog.formatChord(keyCode: 96, modifiers: []), "F5")
        XCTAssertEqual(HotkeyKeyCodeCatalog.keyDisplayName(for: 999), "Key(999)")
        XCTAssertNil(HotkeyKeyCodeCatalog.karabinerKeyCode(for: 999))
        XCTAssertEqual(HotkeyKeyCodeCatalog.karabinerKeyCode(for: 49), "spacebar")

        // Apple Silicon built-in keyboard (-1, -1, isBuiltIn: true) matches canonical .appleInternalKeyboard
        // and NEVER collides with Karabiner virtual keyboard (1452, 591, isBuiltIn: false)
        let spiBuiltIn = KeyboardDeviceIdentifier(vendorID: -1, productID: -1, isBuiltIn: true)
        let virtualKarabiner = KeyboardDeviceIdentifier(vendorID: 1452, productID: 591, isBuiltIn: false)
        XCTAssertEqual(spiBuiltIn, .appleInternalKeyboard)
        XCTAssertEqual(spiBuiltIn.storageKey, "built_in")
        XCTAssertNotEqual(virtualKarabiner, .appleInternalKeyboard)

        // Legacy JSON without isBuiltIn decodes cleanly as isBuiltIn = false
        let legacyData = Data(#"{"vendorID":5426,"productID":542}"#.utf8)
        let decodedLegacy = try JSONDecoder().decode(KeyboardDeviceIdentifier.self, from: legacyData)
        XCTAssertEqual(decodedLegacy, .razerOrnataChroma)
        XCTAssertFalse(decodedLegacy.isBuiltIn)
    }

    func testHotkeyConfigurationStoreOverwriteExclusionAndKarabinerSyncEdgeCases() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-hotkey-cfg-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let storeURL = tempDir.appendingPathComponent("hotkey_config.json")
        let store = HotkeyConfigurationStore(fileURL: storeURL)

        // 1. Missing config file returns defaults
        let initial = store.load()
        XCTAssertEqual(initial.defaultPrimaryChord, .fnSpace)
        XCTAssertEqual(initial.override(for: .razerOrnataChroma)?.chord.keyCode, HotkeyChord.spacebarKeyCode)

        // 2. Overwriting Apple Internal Keyboard to Ctrl+Space supersedes Fn+Space on Apple Internal Keyboard
        //    while preserving Fn+Space for Karabiner virtualized / unknown sourceDevice (nil)
        var config = initial
        let ctrlSpace = HotkeyChord(keyCode: HotkeyChord.spacebarKeyCode, modifiers: [.control], displayName: "Ctrl + Space")
        config.setOverride(for: .appleInternalKeyboard, deviceName: "Apple Internal Keyboard", chord: ctrlSpace)
        XCTAssertTrue(store.save(config))
        XCTAssertEqual(store.load(), config)

        var matcher = GlobalHotkeyEventMatcher(bindings: config.buildBindings())
        // Apple Internal Keyboard: Fn+Space is excluded because Apple Internal has an explicit override!
        XCTAssertEqual(
            matcher.handleKeyEvent(
                keyCode: HotkeyChord.spacebarKeyCode,
                kind: .keyDown,
                modifiers: [.fn],
                sourceDevice: .appleInternalKeyboard
            ),
            .passThrough
        )
        // Apple Internal Keyboard: Ctrl+Space triggers!
        XCTAssertEqual(
            matcher.handleKeyEvent(
                keyCode: HotkeyChord.spacebarKeyCode,
                kind: .keyDown,
                modifiers: [.control],
                sourceDevice: .appleInternalKeyboard
            ).triggeredAction,
            .primaryVoiceToggle
        )
        // Unknown / Karabiner virtual sourceDevice: Fn+Space still triggers global default!
        XCTAssertEqual(
            matcher.handleKeyEvent(
                keyCode: HotkeyChord.spacebarKeyCode,
                kind: .keyDown,
                modifiers: [.fn],
                sourceDevice: nil
            ).triggeredAction,
            .primaryVoiceToggle
        )

        // 3. Corrupted config file falls back gracefully to default
        try Data("not-valid-json{{{".utf8).write(to: storeURL)
        XCTAssertEqual(store.load().defaultPrimaryChord, .fnSpace)

        // 4. Karabiner sync: missing file skips without creating file
        let missingKarabiner = tempDir.appendingPathComponent("missing_karabiner.json")
        XCTAssertEqual(
            KarabinerHotkeySync.sync(configuration: config, karabinerConfigURL: missingKarabiner),
            .skippedConfigNotFound
        )
        XCTAssertFalse(FileManager.default.fileExists(atPath: missingKarabiner.path))

        // 5. Karabiner sync preserves user rules, migrates legacy Razer rule, writes managed USB + built-in rules
        let karabinerURL = tempDir.appendingPathComponent("karabiner.json")
        let seedKarabinerJSON = """
        {
          "profiles": [
            {
              "name": "Default profile",
              "selected": true,
              "complex_modifications": {
                "rules": [
                  { "description": "User custom word-skip rule", "manipulators": [] },
                  { "description": "Razer Ornata Chroma: Left Option+Space -> Fn+Space (Skydive dictation toggle)", "manipulators": [] }
                ]
              }
            }
          ]
        }
        """
        try Data(seedKarabinerJSON.utf8).write(to: karabinerURL)

        let syncResult = KarabinerHotkeySync.sync(configuration: config, karabinerConfigURL: karabinerURL)
        XCTAssertEqual(syncResult, .synced(ruleCount: 2))

        let syncedRoot = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: karabinerURL)) as? [String: Any]
        )
        let syncedProfiles = try XCTUnwrap(syncedRoot["profiles"] as? [[String: Any]])
        let syncedComplex = try XCTUnwrap(syncedProfiles[0]["complex_modifications"] as? [String: Any])
        let syncedRules = try XCTUnwrap(syncedComplex["rules"] as? [[String: Any]])
        let descriptions = syncedRules.compactMap { $0["description"] as? String }
        XCTAssertTrue(descriptions.contains("User custom word-skip rule"), "User rules must be preserved untouched")
        XCTAssertFalse(
            descriptions.contains("Razer Ornata Chroma: Left Option+Space -> Fn+Space (Skydive dictation toggle)"),
            "Legacy Skydive rule must be cleanly migrated"
        )
        XCTAssertEqual(descriptions.filter { $0.hasPrefix(KarabinerHotkeySync.managedRulePrefix) }.count, 2)

        // 6. Disabling syncWithKarabiner removes all managed rules while preserving user rules
        config.syncWithKarabiner = false
        XCTAssertEqual(
            KarabinerHotkeySync.sync(configuration: config, karabinerConfigURL: karabinerURL),
            .synced(ruleCount: 0)
        )
        let clearedRoot = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: karabinerURL)) as? [String: Any]
        )
        let clearedProfiles = try XCTUnwrap(clearedRoot["profiles"] as? [[String: Any]])
        let clearedRules = try XCTUnwrap((clearedProfiles[0]["complex_modifications"] as? [String: Any])?["rules"] as? [[String: Any]])
        XCTAssertEqual(clearedRules.count, 1)
        XCTAssertEqual(clearedRules[0]["description"] as? String, "User custom word-skip rule")
    }

    // MARK: - Manual Toggle Utterance Recorder Edge Cases

    func testManualUtteranceRecorderRetainsSoftSpeechAndMidSentencePausesAndRejectsSilence() {
        var recorder = ManualUtteranceRecorder(silencePeakFloor: 0.002, maxDurationSeconds: 2.0)

        // Empty / invalid sample rate -> safe no-op
        XCTAssertFalse(recorder.append(monoSamples: [], sampleRate: 16_000))
        XCTAssertFalse(recorder.append(monoSamples: [0.5], sampleRate: 0))
        XCTAssertNil(recorder.flush())

        // Pure digital silence below floor -> rejected on flush
        let silence = [Float](repeating: 0.0005, count: 1600)
        XCTAssertTrue(recorder.append(monoSamples: silence, sampleRate: 16_000))
        XCTAssertFalse(recorder.hasAudibleSignal)
        XCTAssertNil(recorder.flush())

        // Soft speech (0.006, well below HysteresisVAD onset 0.022) + 1.0s thinking pause + more soft speech -> fully retained!
        let softSpeech = [Float](repeating: 0.006, count: 8_000) // 0.5s
        let thinkingPause = [Float](repeating: 0.0, count: 16_000) // 1.0s
        recorder.append(monoSamples: softSpeech, sampleRate: 16_000)
        recorder.append(monoSamples: thinkingPause, sampleRate: 16_000)
        recorder.append(monoSamples: softSpeech, sampleRate: 16_000)
        XCTAssertTrue(recorder.hasAudibleSignal)

        // Exceeding maxDurationSeconds (2.0s) must cap cleanly without growing unbounded
        let overflow = [Float](repeating: 0.1, count: 16_000)
        XCTAssertFalse(recorder.append(monoSamples: overflow, sampleRate: 16_000))

        let flushed = recorder.flush()
        XCTAssertEqual(flushed?.count, 32_000) // exactly 2.0s at 16 kHz

        // Idempotent second flush returns nil
        XCTAssertNil(recorder.flush())
    }

    // MARK: - Direct Cursor Dictation End-to-End Flow

    @MainActor
    func testDirectCursorDictationStreamsLivePhrasesWhileActiveAndDisablesOnSecondHotkey() async {
        let speechMock = CapturingToggleSpeechInputMock()
        let injectorMock = RecordingTextInjectorMock()
        let cursorMock = FixedCursorInspectorMock(
            cursor: CursorContext(
                appName: "Slack",
                bundleIdentifier: "com.tinyspeck.slackmacgap",
                windowTitle: "#engineering",
                elementRole: "AXTextArea",
                isEditable: true,
                isTerminalOrAgentPrompt: false
            )
        )
        let llmMock = CountingRefineOnlyBackendMock()

        let orchestrator = SkydiveOrchestrator(
            backend: llmMock,
            speechInput: speechMock,
            speechOutput: SilentSpeechOutputMock(),
            cursorInspector: cursorMock,
            textInjector: injectorMock,
            terminalProvider: EmptyTerminalProviderMock(),
            antigravityClient: EmptyAntigravityClientMock(),
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(
                rootDirectory: FileManager.default.temporaryDirectory
                    .appendingPathComponent("skydive-direct-dictation-\(UUID().uuidString)")
            ),
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: true
        )

        // 1. First Fn+Space press enables live streaming dictation in `.continuousVAD` capture mode
        await orchestrator.handlePrimaryHotkey()
        XCTAssertTrue(orchestrator.state.isListening)
        let recordedCaptureMode = await speechMock.lastCaptureMode
        XCTAssertEqual(recordedCaptureMode, .continuousVAD)

        // 2. Speaking phrase 1 WHILE dictation is still enabled streams immediately to the cursor (NO 2nd hotkey needed!)
        await speechMock.emitLiveTranscript("um please open the terminal and read the session status")
        try? await Task.sleep(nanoseconds: 60_000_000)

        XCTAssertTrue(orchestrator.state.isListening, "Dictation must stay active until 2nd hotkey press")
        var injected = await injectorMock.injectedRecords
        XCTAssertEqual(injected.count, 1)
        XCTAssertEqual(injected[0].text, "Please open the terminal and read the session status.")
        XCTAssertEqual(injected[0].submit, false)
        XCTAssertEqual(injected[0].cursorApp, "Slack")

        // Route intent must NEVER have been invoked in directCursorDictation mode (only 1 LLM call for speech refine)
        let callCountAfterFirst = await llmMock.callCount
        XCTAssertEqual(callCountAfterFirst, 1)

        // 3. Turning off LLM cleanup streams raw STT instantaneously with 0 additional LLM calls + leading space separator!
        orchestrator.setSpeechRefinementEnabled(false)
        await speechMock.emitLiveTranscript("Commit all changes now.")
        try? await Task.sleep(nanoseconds: 60_000_000)

        XCTAssertTrue(orchestrator.state.isListening)
        injected = await injectorMock.injectedRecords
        XCTAssertEqual(injected.count, 2)
        XCTAssertEqual(injected[1].text, " Commit all changes now.", "Consecutive streamed phrase into same cursor must prepend separating space")
        let callCountAfterRaw = await llmMock.callCount
        XCTAssertEqual(callCountAfterRaw, 1, "Raw streaming mode must bypass LLM completely")

        // 4. Second Fn+Space press disables dictation IMMEDIATELY with ZERO post-stop pasting
        await speechMock.setTranscriptOnStop("Thanks!")
        await orchestrator.handlePrimaryHotkey()
        try? await Task.sleep(nanoseconds: 60_000_000)
        XCTAssertFalse(orchestrator.state.isListening)
        let injectedAfterStop = await injectorMock.injectedRecords
        XCTAssertEqual(injectedAfterStop.count, 2, "Stopping the hotkey must NEVER paste trailing/flushed text")
        let lastDiscardFlag = await speechMock.lastStopDiscardPending
        XCTAssertEqual(lastDiscardFlag, true, "Direct dictation stop must instruct STT backend to discard pending audio")

        // 5. Pure filler speech when LLM cleanup is enabled must NOT inject anything at cursor
        orchestrator.setSpeechRefinementEnabled(true)
        let fillerResult = await orchestrator.processUtterance("um uh")
        XCTAssertEqual(fillerResult.decision.action, .noOp)
        let injectedAfterFiller = await injectorMock.injectedRecords
        XCTAssertEqual(injectedAfterFiller.count, 2)

        // 6. StreamingChunkSpacer edge cases
        XCTAssertEqual(StreamingChunkSpacer.formatChunk("   ", hasPreviousChunkInSession: true), "")
        XCTAssertEqual(StreamingChunkSpacer.formatChunk("Hello", hasPreviousChunkInSession: false), "Hello")
        XCTAssertEqual(StreamingChunkSpacer.formatChunk("world", hasPreviousChunkInSession: true), " world")
        XCTAssertEqual(StreamingChunkSpacer.formatChunk(", right?", hasPreviousChunkInSession: true), ", right?")
    }

    func testUniversalTextInjectorRestoresClipboardWhenKeystrokeSynthesisFails() async {
        let original = [PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data("keep-me-safe".utf8)])]
        let pb = FailingFlowPasteboardMock(initialItems: original)
        let failingKeys = FailingKeystrokeSynthesizerMock()
        let ax = DisabledAXSetterMock()

        let injector = UniversalTextInjector(
            pasteboard: pb,
            keystrokes: failingKeys,
            axSetter: ax,
            submitDelayNanoseconds: 0,
            restoreDelayNanoseconds: 0
        )

        do {
            _ = try await injector.inject(text: "dictated text", submit: false, cursor: CursorContext())
            XCTFail("Expected accessibilityPermissionRequired error")
        } catch let err as KeystrokeSynthesisError {
            XCTAssertEqual(err, .accessibilityPermissionRequired)
        } catch {
            XCTFail("Unexpected error type: \(error)")
        }

        let finalClipboard = await pb.currentItems
        XCTAssertEqual(finalClipboard, original, "Clipboard must be restored when Cmd+V fails due to missing Accessibility")
    }

    // MARK: - Codex / Command Code Voice Processing & Supertonic TTS Edge Cases

    func testAudioSignalProcessorRMSNormalizationPeakGuardAndFadeEdges() {
        // 1. Empty and digital silence edge cases
        XCTAssertTrue(AudioSignalProcessor.normalizeRMS([]).isEmpty)
        XCTAssertFalse(AudioSignalProcessor.hasAudiblePeak([]))
        XCTAssertFalse(AudioSignalProcessor.hasAudiblePeak([0.0, 5e-5, -9e-5]))
        XCTAssertFalse(AudioSignalProcessor.hasAudiblePeak([Float.nan, Float.infinity]))
        XCTAssertTrue(AudioSignalProcessor.hasAudiblePeak([0.0, 2e-4, 0.0]))

        // 2. Quiet mic speech boosted toward -20 dBFS (0.1 RMS), capped at maxGain=4.0
        let veryQuiet = [Float](repeating: 0.01, count: 1600) // RMS=0.01, target=0.1 -> 10x desired, capped at 4x -> 0.04
        let boosted = AudioSignalProcessor.normalizeRMS(veryQuiet, targetRMSdBFS: -20.0, maxGain: 4.0, ceiling: 0.98)
        XCTAssertEqual(boosted[0], 0.04, accuracy: 0.001)

        // 3. Loud clipping signal clamped to ceiling=0.98
        let loud = [Float](repeating: 0.9, count: 1600)
        let attenuated = AudioSignalProcessor.normalizeRMS(loud, targetRMSdBFS: -20.0, maxGain: 4.0, ceiling: 0.98)
        XCTAssertEqual(attenuated[0], 0.1, accuracy: 0.002)

        // 4. Anti-pop 6 ms WAV edge fade ramps first & last samples to 0 while keeping mid-body intact
        let nonZeroSignal = [Float](repeating: 0.5, count: 1600) // 100 ms @ 16 kHz -> 6 ms fade = 96 samples
        let rawWAV = PCM16WAVEncoder.encode16kHzMonoWAV(samples: nonZeroSignal, sourceSampleRate: 16_000)
        let fadedWAV = AudioSignalProcessor.applyFadeEdgesPCM16WAV(rawWAV, fadeMs: 6.0)
        XCTAssertEqual(fadedWAV.count, rawWAV.count)
        let firstSample = fadedWAV.subdata(in: 44..<46).withUnsafeBytes { $0.load(as: Int16.self).littleEndian }
        let midOffset = 44 + 800 * 2
        let midSample = fadedWAV.subdata(in: midOffset..<(midOffset + 2)).withUnsafeBytes { $0.load(as: Int16.self).littleEndian }
        let lastOffset = fadedWAV.count - 2
        let lastSample = fadedWAV.subdata(in: lastOffset..<(lastOffset + 2)).withUnsafeBytes { $0.load(as: Int16.self).littleEndian }
        XCTAssertEqual(firstSample, 0, "First PCM sample must be ramped to 0 to eliminate onset pop")
        XCTAssertEqual(lastSample, 0, "Last PCM sample must be ramped to 0 to eliminate offset pop")
        XCTAssertGreaterThan(midSample, 15_000, "Mid-body audio amplitude must be preserved")

        // Non-WAV / truncated inputs returned untouched without crashing
        let garbage = Data("not a wav".utf8)
        XCTAssertEqual(AudioSignalProcessor.applyFadeEdgesPCM16WAV(garbage, fadeMs: 6.0), garbage)
    }

    func testSpokenChunkSplitterPreflightMemoryAndChannelMapConversion() throws {
        // 1. ~180-char sentence chunking
        XCTAssertTrue(AudioSignalProcessor.splitForSpokenChunks("   \n\t ").isEmpty)
        let longText = "First sentence finishes quickly. Second sentence adds technical detail about the Apple Neural Engine pipeline. Third sentence explains that streaming without 30 second padding keeps latency below 150 milliseconds on M4 Max."
        let chunks = AudioSignalProcessor.splitForSpokenChunks(longText, maxCharacters: 120)
        XCTAssertGreaterThanOrEqual(chunks.count, 2)
        for chunk in chunks {
            XCTAssertLessThanOrEqual(chunk.count, 120)
        }

        // 2. Audio memory pre-flight (success & simulated ENOMEM failure)
        XCTAssertNoThrow(try AudioMemoryPreflight.validateMemoryLock(lockFn: { _, _ in 0 }, unlockFn: { _, _ in 0 }))
        XCTAssertThrowsError(try AudioMemoryPreflight.validateMemoryLock(
            lockFn: { _, _ in errno = ENOMEM; return -1 },
            unlockFn: { _, _ in 0 }
        ))

        // 3. Channel-map fix (`converter.channelMap = [0]`) across 1..3 discrete channels (matching native_voice_audio.swift)
        for count in 1...3 {
            let layout = AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_DiscreteInOrder | UInt32(count))!
            let source = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000, interleaved: false, channelLayout: layout)
            let converter = try XCTUnwrap(VoiceProcessingAudioCapture.makeMono16kConverter(from: source))
            let input = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: source, frameCapacity: 512))
            let output = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: VoiceProcessingAudioCapture.targetFormat, frameCapacity: 512))
            input.frameLength = 512
            for ch in 0..<count {
                for i in 0..<512 {
                    input.floatChannelData![ch][i] = (ch == 0) ? 0.25 : 0.75
                }
            }
            try converter.convert(to: output, from: input)
            XCTAssertEqual(output.frameLength, 512)
            XCTAssertEqual(output.floatChannelData![0][256], 0.25, accuracy: 0.001)
        }
    }

    @MainActor
    func testSupertonicDefaultTTSConfigurationFromEnvironment() {
        let defaultTTS = LocalHTTPNeuralTTSBackend.makeFromEnvironment([:])
        XCTAssertTrue(defaultTTS.backendName.contains("Supertonic 3"))
        XCTAssertTrue(defaultTTS.backendName.contains("F4"))
        XCTAssertTrue(defaultTTS.backendName.contains("8766"))

        let customTTS = LocalHTTPNeuralTTSBackend.makeFromEnvironment([
            "SUPERTONIC_URL": "http://127.0.0.1:9999",
            "SUPERTONIC_VOICE": "M2",
        ])
        XCTAssertTrue(customTTS.backendName.contains("M2"))
        XCTAssertTrue(customTTS.backendName.contains("9999"))
    }

    func testTranscriptionANERooflineArtifactMeets95PercentGate() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // SkydiveCoreTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // repo root
        let artifactURL = repoRoot.appendingPathComponent("Benchmarks/results/transcription_ane_roofline.json")
        guard FileManager.default.fileExists(atPath: artifactURL.path) else {
            throw XCTSkip("Benchmarks/results/transcription_ane_roofline.json not found (local-only artifact; generate it with scripts/roofline_transcription_ane.py)")
        }
        let data = try Data(contentsOf: artifactURL)
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(json["bucketing_enabled"] as? Bool, false)
        XCTAssertEqual(json["all_95_roofline_gates_passed"] as? Bool, true)

        let benchmarks = try XCTUnwrap(json["benchmarks"] as? [String: [String: Any]])
        for key in ["ane_fp16_compute", "ane_w8a8_int8_compute", "ane_24layer_unbucketed_streaming_encoder"] {
            let entry = try XCTUnwrap(benchmarks[key], "Missing benchmark entry \(key)")
            let ratio = try XCTUnwrap(entry["utilization_ratio"] as? Double)
            XCTAssertGreaterThanOrEqual(ratio, 0.95, "\(key) must achieve >= 95% ANE roofline, got \(ratio)")
            if let cos = entry["cosine_similarity"] as? Double {
                XCTAssertGreaterThanOrEqual(cos, 0.999, "\(key) numerical fidelity cosine must be >= 0.999")
            }
        }
    }

    // MARK: - Immediate Non-Blocking Mic Startup & Context-Leakage Defense in Orchestrator

    @MainActor
    func testHotkeyStartsMicrophoneImmediatelyWithoutBlockingOnSlowWorkspaceRefresh() async {
        let speechMock = CapturingToggleSpeechInputMock()
        let slowTerminals = SlowTerminalProviderMock(delayNanoseconds: 450_000_000)
        let slowSessions = SlowAntigravityClientMock(delayNanoseconds: 450_000_000)
        let cursorMock = FixedCursorInspectorMock(
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "skydive — agy",
                elementRole: "AXTextArea",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            )
        )

        let orchestrator = SkydiveOrchestrator(
            backend: CountingRefineOnlyBackendMock(),
            speechInput: speechMock,
            speechOutput: SilentSpeechOutputMock(),
            cursorInspector: cursorMock,
            textInjector: RecordingTextInjectorMock(),
            terminalProvider: slowTerminals,
            antigravityClient: slowSessions,
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(
                rootDirectory: FileManager.default.temporaryDirectory
                    .appendingPathComponent("skydive-instant-mic-\(UUID().uuidString)")
            ),
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false
        )

        // Prewarm runs asynchronously and invokes backend.prewarm() once (idempotent)
        orchestrator.prewarmSpeechBackend()
        orchestrator.prewarmSpeechBackend()

        let startClock = ContinuousClock()
        let t0 = startClock.now
        await orchestrator.handlePrimaryHotkey()
        let elapsed = startClock.now - t0
        let elapsedMs = Double(elapsed.components.seconds) * 1000.0 + Double(elapsed.components.attoseconds) / 1e15

        XCTAssertTrue(orchestrator.state.isListening)
        let startCount = await speechMock.startCallCount
        XCTAssertEqual(startCount, 1)
        XCTAssertLessThan(
            elapsedMs,
            200.0,
            "Hotkey press MUST open microphone immediately without waiting for 450ms Terminal/Antigravity refresh (took \(elapsedMs) ms)"
        )

        // Wait for background context refresh to complete and verify workspace context updated for downstream LLM/router!
        try? await Task.sleep(nanoseconds: 650_000_000)
        let flattened = Set(orchestrator.state.workspace.contextualVocabulary.map { $0.lowercased() })
        XCTAssertTrue(flattened.contains("distillation") || flattened.contains("colab"), "Refreshed workspace context must include discovered terminal/session terms: \(flattened)")

        let prewarmCalls = await speechMock.prewarmCallCount
        XCTAssertEqual(prewarmCalls, 1)

        await orchestrator.handlePrimaryHotkey()
        XCTAssertFalse(orchestrator.state.isListening)
    }

    @MainActor
    func testOrchestratorNeverSuppressesNaturalSpeechOverlappingPrecedingNoteText() async throws {
        let speechMock = CapturingToggleSpeechInputMock()
        let injectorMock = RecordingTextInjectorMock()
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-no-false-leak-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempRoot) }
        let benchmarksDir = tempRoot.appendingPathComponent("Benchmarks")
        let cursorMock = FixedCursorInspectorMock(
            cursor: CursorContext(
                appName: "Notes",
                bundleIdentifier: "com.apple.Notes",
                windowTitle: "All iCloud – 12 notes",
                elementRole: "AXTextArea",
                precedingText: "Der Garten braucht dieses Jahr mehr Wasser. Im Sommer gibt es dort oft sehr viel zu gießen und deshalb planen wir eine neue Bewässerung.",
                isEditable: true,
                isTerminalOrAgentPrompt: false
            )
        )

        let orchestrator = SkydiveOrchestrator(
            backend: CountingRefineOnlyBackendMock(),
            speechInput: speechMock,
            speechOutput: SilentSpeechOutputMock(),
            cursorInspector: cursorMock,
            textInjector: injectorMock,
            terminalProvider: EmptyTerminalProviderMock(),
            antigravityClient: EmptyAntigravityClientMock(),
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tempRoot),
            benchmarksDirectory: benchmarksDir,
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false
        )

        await orchestrator.handlePrimaryHotkey()
        XCTAssertTrue(orchestrator.state.isListening)

        // Regression: sentence reusing 5+ tokens ("gibt es dort oft sehr viel zu gießen") from preceding Notes text
        // MUST pass straight through to the cursor without any false-positive context-leak suppression.
        let overlappedSentence = "bei Hitze gibt es dort oft sehr viel zu gießen,"
        await speechMock.emitLiveTranscript(overlappedSentence)
        try? await Task.sleep(nanoseconds: 90_000_000)

        let injected = await injectorMock.injectedRecords
        XCTAssertEqual(injected.count, 1, "Legitimate speech overlapping preceding note text must NEVER be suppressed")
        XCTAssertEqual(injected[0].text, overlappedSentence)
        XCTAssertTrue(orchestrator.state.isListening)
        XCTAssertFalse(orchestrator.state.isProcessing)

        // Ensure zero auto-flagged false context leaks were recorded
        let flaggedInteractions = await orchestrator.flightRecorder.listInteractions(flaggedOnly: true, limit: 10)
        XCTAssertTrue(flaggedInteractions.isEmpty)

        await orchestrator.handlePrimaryHotkey()
    }

    // MARK: - Strict No-Paste-After-Hotkey-Stop Edge Cases

    @MainActor
    func testStoppingHotkeyGuaranteesZeroPastingAcrossStopFlushLateEventsInFlightRefinementAndMidFlightInjection() async throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-no-paste-after-stop-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let speechMock = CapturingToggleSpeechInputMock()
        let slowLLM = SlowRefineBackendMock(delayNanoseconds: 120_000_000)
        let pb = SlowWritePasteboardMock(
            initialItems: [PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data("user-clipboard".utf8)])],
            writeDelayNanoseconds: 100_000_000
        )
        let keys = CountingKeystrokeSynthesizerMock()
        let injector = UniversalTextInjector(
            pasteboard: pb,
            keystrokes: keys,
            axSetter: DisabledAXSetterMock(),
            submitDelayNanoseconds: 0,
            restoreDelayNanoseconds: 0
        )
        let cursorMock = FixedCursorInspectorMock(
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "skydive — agy",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            )
        )

        let orchestrator = SkydiveOrchestrator(
            backend: slowLLM,
            speechInput: speechMock,
            speechOutput: SilentSpeechOutputMock(),
            cursorInspector: cursorMock,
            textInjector: injector,
            terminalProvider: EmptyTerminalProviderMock(),
            antigravityClient: EmptyAntigravityClientMock(),
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmpDir),
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: true
        )

        // 1. Utterance mid-LLM-refinement when user stops the hotkey -> MUST abort without pasting!
        await orchestrator.handlePrimaryHotkey()
        XCTAssertTrue(orchestrator.state.isListening)
        await speechMock.emitLiveTranscript("should be aborted during slow LLM refine")
        try? await Task.sleep(nanoseconds: 25_000_000)
        await orchestrator.handlePrimaryHotkey() // Stop hotkey while LLM refine is in flight!
        try? await Task.sleep(nanoseconds: 150_000_000)

        var cmdVCount = await keys.commandVCount
        XCTAssertEqual(cmdVCount, 0, "Stopping hotkey during LLM refinement must NEVER paste")
        XCTAssertFalse(orchestrator.state.isListening)
        XCTAssertFalse(orchestrator.state.isProcessing)

        // 2. Late direct handleSpeechEvent after hotkey stopped -> MUST NOT paste!
        await orchestrator.handleSpeechEvent(.finalTranscript("stale post-stop transcript"))
        cmdVCount = await keys.commandVCount
        XCTAssertEqual(cmdVCount, 0, "Post-stop handleSpeechEvent must NEVER paste")

        // 3. Utterance ALREADY inside UniversalTextInjector.inject() (suspended on pasteboard write)
        //    when user stops the hotkey -> MUST cancel BEFORE Cmd+V and restore clipboard!
        orchestrator.setSpeechRefinementEnabled(false)
        await pb.setWriteDelay(2_000_000_000)
        await pb.armWriteEnteredSignal()
        await orchestrator.handlePrimaryHotkey()
        await speechMock.emitLiveTranscript("cancel me before cmd+v fires")
        await pb.waitUntilWriteEntered() // Guaranteed suspended inside SlowWritePasteboardMock.writeString
        await orchestrator.handlePrimaryHotkey() // Stop hotkey mid-injection!
        try? await Task.sleep(nanoseconds: 130_000_000)

        cmdVCount = await keys.commandVCount
        XCTAssertEqual(cmdVCount, 0, "Stopping hotkey while inject() is suspended before Cmd+V must cancel paste cleanly")
        XCTAssertNil(orchestrator.state.lastError, "Cancelling an in-flight paste on hotkey stop must not surface an error")
        let restoredClipboard = await pb.currentItems
        XCTAssertEqual(
            restoredClipboard.first?.payloads["public.utf8-plain-text"].flatMap { String(data: $0, encoding: .utf8) },
            "user-clipboard",
            "User's original clipboard must be restored after cancelled mid-flight injection"
        )

        // 4. Qwen3ASRHybridBackend.stopListening(discardPending: true) drops buffered VAD speech immediately without emitting!
        let qwenBackend = Qwen3ASRHybridBackend(
            configuration: Qwen3ASRConfiguration(
                aneModelDirectory: "/nonexistent/ane",
                metalBinaryPath: "/nonexistent/metal",
                metalWeightsPath: "/nonexistent/weights",
                tokenizerPath: "/nonexistent/tokenizer"
            )
        )
        await qwenBackend.debugUseEnergyVAD()
        let emittedEvents = StopEventBox()
        let activeSpeech = [Float](repeating: 0.08, count: 16_000) // 1.0s active speech (no trailing silence -> held in VAD)
        await qwenBackend.debugIngestSyntheticAudio(
            samples: activeSpeech,
            captureMode: .continuousVAD
        ) { event in
            emittedEvents.append(event)
        }
        let stateBeforeStop = await qwenBackend.debugInspectBufferState()
        XCTAssertTrue(stateBeforeStop.vadSpeaking, "Active speech should be buffered in VAD prior to stop")

        await qwenBackend.stopListening(discardPending: true)
        let stateAfterStop = await qwenBackend.debugInspectBufferState()
        XCTAssertFalse(stateAfterStop.vadSpeaking, "stopListening(discardPending: true) must clear VAD buffer")
        XCTAssertFalse(stateAfterStop.hasCapturedWAV, "stopListening(discardPending: true) must clear live ring buffer")
        XCTAssertEqual(stateAfterStop.epoch, stateBeforeStop.epoch + 1, "stopListening(discardPending: true) must bump epoch")
        let emittedFinalCount = emittedEvents.snapshot().filter {
            if case .finalTranscript = $0 { return true }
            return false
        }.count
        XCTAssertEqual(emittedFinalCount, 0, "stopListening(discardPending: true) must NEVER emit a finalTranscript")
    }

    // MARK: - Escape Abort Edge Cases (Drop Voice & Abort Insertion While Keeping Mic Active)

    @MainActor
    func testEscapeAbortDropsVoiceAbortsRefinementAndMidFlightPasteWhileKeepingMicActive() async throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-escape-abort-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let speechMock = CapturingToggleSpeechInputMock()
        let slowLLM = SlowRefineBackendMock(delayNanoseconds: 120_000_000)
        let pb = SlowWritePasteboardMock(
            initialItems: [PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data("user-clipboard".utf8)])],
            writeDelayNanoseconds: 100_000_000
        )
        let keys = CountingKeystrokeSynthesizerMock()
        let injector = UniversalTextInjector(
            pasteboard: pb,
            keystrokes: keys,
            axSetter: DisabledAXSetterMock(),
            submitDelayNanoseconds: 0,
            restoreDelayNanoseconds: 0
        )
        let cursorMock = FixedCursorInspectorMock(
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "skydive — agy",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            )
        )

        let orchestrator = SkydiveOrchestrator(
            backend: slowLLM,
            speechInput: speechMock,
            speechOutput: SilentSpeechOutputMock(),
            cursorInspector: cursorMock,
            textInjector: injector,
            terminalProvider: EmptyTerminalProviderMock(),
            antigravityClient: EmptyAntigravityClientMock(),
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmpDir),
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false
        )

        // 1. Idle Escape is a strict no-op (and hotkey tap should not intercept Escape when idle)
        XCTAssertFalse(orchestrator.hasAbortableVoiceOrInsertion)
        XCTAssertFalse(orchestrator.state.hasAbortableVoiceOrInsertion)
        let idleAborted = await orchestrator.handleAbortCurrentInsertion()
        XCTAssertFalse(idleAborted)
        let initialDiscardCount = await speechMock.discardBufferedVoiceCallCount
        XCTAssertEqual(initialDiscardCount, 0)

        // 2. Start live dictation and insert an initial phrase so session spacing state is established
        await orchestrator.handlePrimaryHotkey()
        XCTAssertTrue(orchestrator.state.isListening)
        XCTAssertTrue(orchestrator.hasAbortableVoiceOrInsertion)

        await pb.setWriteDelay(0)
        await speechMock.emitLiveTranscript("First phrase.")
        try? await Task.sleep(nanoseconds: 60_000_000)
        var cmdVCount = await keys.commandVCount
        XCTAssertEqual(cmdVCount, 1)

        // 3. Escape while listening with partial transcript -> drops buffered voice, clears partial, KEEPS MIC ACTIVE!
        await orchestrator.handleSpeechEvent(.partialTranscript("never mind this part"))
        XCTAssertEqual(orchestrator.state.livePartialTranscript, "never mind this part")
        let listeningAborted = await orchestrator.handleAbortCurrentInsertion()
        XCTAssertTrue(listeningAborted)
        XCTAssertTrue(orchestrator.state.isListening, "Escape abort MUST keep microphone active")
        XCTAssertEqual(orchestrator.state.livePartialTranscript, "")
        XCTAssertEqual(orchestrator.state.lastOverlayMessage, "Aborted — listening...")
        let discardCountAfterListening = await speechMock.discardBufferedVoiceCallCount
        XCTAssertEqual(discardCountAfterListening, 1)

        // 4. Escape mid-LLM refinement -> aborts insertion, keeps mic active, ZERO paste!
        orchestrator.setSpeechRefinementEnabled(true)
        await speechMock.emitLiveTranscript("abort during slow LLM refinement")
        try? await Task.sleep(nanoseconds: 25_000_000)
        let refineAborted = await orchestrator.handleAbortCurrentInsertion()
        XCTAssertTrue(refineAborted)
        try? await Task.sleep(nanoseconds: 140_000_000)

        cmdVCount = await keys.commandVCount
        XCTAssertEqual(cmdVCount, 1, "Escape during LLM refinement must NEVER paste")
        XCTAssertTrue(orchestrator.state.isListening, "Mic must remain active after aborting refinement")
        XCTAssertFalse(orchestrator.state.isProcessing)
        XCTAssertNil(orchestrator.state.lastError)

        // 5. Escape mid-injection (while UniversalTextInjector is suspended writing clipboard BEFORE Cmd+V) ->
        //    cancels paste before Cmd+V, restores user's original clipboard immediately, and KEEPS MIC ACTIVE!
        orchestrator.setSpeechRefinementEnabled(false)
        await pb.setWriteDelay(2_000_000_000)
        await pb.armWriteEnteredSignal()
        await speechMock.emitLiveTranscript("abort me right before cmd+v")
        await pb.waitUntilWriteEntered() // Guaranteed suspended inside SlowWritePasteboardMock.writeString

        let pasteAborted = await orchestrator.handleAbortCurrentInsertion()
        XCTAssertTrue(pasteAborted)
        try? await Task.sleep(nanoseconds: 130_000_000)

        cmdVCount = await keys.commandVCount
        XCTAssertEqual(cmdVCount, 1, "Escape during clipboard write before Cmd+V must abort paste completely")
        XCTAssertTrue(orchestrator.state.isListening, "Mic must remain active after aborting mid-flight paste")
        XCTAssertNil(orchestrator.state.lastError, "Escape abort must not surface a cursor injection error")
        let restoredClipboard = await pb.currentItems
        XCTAssertEqual(
            restoredClipboard.first?.payloads["public.utf8-plain-text"].flatMap { String(data: $0, encoding: .utf8) },
            "user-clipboard",
            "User's original clipboard must be immediately restored after Escape cancels paste"
        )

        // 6. Rapid double-Escape while discardBufferedVoice is async: stale event emitted mid-discard is dropped,
        //    and once discard finishes, fresh voice spoken afterward inserts cleanly with separating space!
        await pb.setWriteDelay(0)
        await speechMock.setDiscardDelay(60_000_000)
        await speechMock.setTranscriptDuringDiscard("stale event emitted during discard")
        let token1 = try XCTUnwrap(orchestrator.beginImmediateAbort())
        let finish1 = Task { await orchestrator.finishImmediateAbort(token: token1) }
        try? await Task.sleep(nanoseconds: 15_000_000)
        let token2 = try XCTUnwrap(orchestrator.beginImmediateAbort())
        let finish2 = Task { await orchestrator.finishImmediateAbort(token: token2) }
        await finish1.value
        await finish2.value
        try? await Task.sleep(nanoseconds: 50_000_000)

        cmdVCount = await keys.commandVCount
        XCTAssertEqual(cmdVCount, 1, "Events emitted during rapid double-Escape discard window must NEVER paste")
        XCTAssertTrue(orchestrator.state.isListening)

        // Now speak a fresh phrase after Escape -> MUST insert cleanly!
        await speechMock.setDiscardDelay(0)
        await speechMock.emitLiveTranscript("Second phrase.")
        try? await Task.sleep(nanoseconds: 60_000_000)
        cmdVCount = await keys.commandVCount
        XCTAssertEqual(cmdVCount, 2, "Fresh speech after Escape abort must insert normally while mic stayed active")
        let lastWritten = await pb.lastWrittenString
        XCTAssertEqual(lastWritten, " Second phrase.", "Session chunk spacer must remain intact after Escape abort")

        // 7. Stop dictation -> now idle again, Escape no longer intercepted
        await orchestrator.handlePrimaryHotkey()
        XCTAssertFalse(orchestrator.state.isListening)
        XCTAssertFalse(orchestrator.hasAbortableVoiceOrInsertion)
    }

    @MainActor
    func testEscapeAbortsManualTogglePostStopFinalizationWithoutPasting() async throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-escape-manual-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let speechMock = CapturingToggleSpeechInputMock()
        await speechMock.setStopDelay(100_000_000)
        await speechMock.setTranscriptOnStop("should be dropped when escape pressed during manual stop")
        let injectorMock = RecordingTextInjectorMock()

        let orchestrator = SkydiveOrchestrator(
            backend: CountingRefineOnlyBackendMock(),
            speechInput: speechMock,
            speechOutput: SilentSpeechOutputMock(),
            cursorInspector: FixedCursorInspectorMock(
                cursor: CursorContext(
                    appName: "Terminal",
                    bundleIdentifier: "com.apple.Terminal",
                    windowTitle: "skydive",
                    isEditable: true,
                    isTerminalOrAgentPrompt: true
                )
            ),
            textInjector: injectorMock,
            terminalProvider: EmptyTerminalProviderMock(),
            antigravityClient: EmptyAntigravityClientMock(),
            screenCapture: nil,
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmpDir),
            initialMode: .guidedHotkey,
            initialDeliveryMode: .agentAndDictation,
            initialSpeechRefinementEnabled: true
        )

        // Start manualToggle recording
        await orchestrator.handlePrimaryHotkey()
        let mode = await speechMock.lastCaptureMode
        XCTAssertEqual(mode, .manualToggle)

        // Press Fn+Space to stop (begins 100ms finalizing in stopListening(discardPending: false))
        let stopTask = Task { await orchestrator.handlePrimaryHotkey() }
        try? await Task.sleep(nanoseconds: 25_000_000)
        XCTAssertTrue(orchestrator.hasAbortableVoiceOrInsertion, "Post-stop finalization must be abortable by Escape")

        // Press Escape during finalization -> MUST abort with zero paste and return to idle!
        let aborted = await orchestrator.handleAbortCurrentInsertion()
        XCTAssertTrue(aborted)
        await stopTask.value
        try? await Task.sleep(nanoseconds: 60_000_000)

        let injected = await injectorMock.injectedRecords
        XCTAssertTrue(injected.isEmpty, "Escape during manualToggle post-stop finalization must NEVER paste")
        XCTAssertFalse(orchestrator.state.isListening)
        XCTAssertFalse(orchestrator.state.isProcessing)
        XCTAssertFalse(orchestrator.hasAbortableVoiceOrInsertion)
    }

    func testWhisperAndQwen3BackendsDiscardBufferedVoiceClearsVADManualRecorderAndWAVWithoutEmitting() async {
        let activeSpeech = [Float](repeating: 0.08, count: 16_000) // 1.0s active speech

        // 1. WhisperCoreMLANEBackend (continuousVAD & manualToggle)
        let whisperBackend = WhisperCoreMLANEBackend(
            configuration: WhisperCoreMLANEConfiguration(
                variant: .largeV3Turbo,
                modelDirectory: "/nonexistent/whisper"
            )
        )
        await whisperBackend.debugUseEnergyVAD()
        let whisperEvents = StopEventBox()
        await whisperBackend.debugIngestSyntheticAudio(
            samples: activeSpeech,
            captureMode: .continuousVAD
        ) { whisperEvents.append($0) }

        let whisperBeforeVAD = await whisperBackend.debugInspectBufferState()
        XCTAssertTrue(whisperBeforeVAD.vadSpeaking)
        XCTAssertTrue(whisperBeforeVAD.hasLiveAudioSamples)

        await whisperBackend.discardBufferedVoice()
        let whisperAfterVAD = await whisperBackend.debugInspectBufferState()
        XCTAssertFalse(whisperAfterVAD.vadSpeaking, "Whisper discardBufferedVoice must reset VAD buffer")
        XCTAssertFalse(whisperAfterVAD.hasLiveAudioSamples, "Whisper discardBufferedVoice must clear live audio samples")
        XCTAssertFalse(whisperAfterVAD.hasCapturedWAV, "Whisper discardBufferedVoice must clear capture ring buffer")
        XCTAssertEqual(whisperAfterVAD.epoch, whisperBeforeVAD.epoch + 1)

        await whisperBackend.debugIngestSyntheticAudio(
            samples: activeSpeech,
            captureMode: .manualToggle
        ) { whisperEvents.append($0) }
        let whisperBeforeManual = await whisperBackend.debugInspectBufferState()
        XCTAssertFalse(whisperBeforeManual.manualRecorderEmpty)

        await whisperBackend.discardBufferedVoice()
        let whisperAfterManual = await whisperBackend.debugInspectBufferState()
        XCTAssertTrue(whisperAfterManual.manualRecorderEmpty, "Whisper discardBufferedVoice must clear manualRecorder")
        XCTAssertEqual(whisperAfterManual.epoch, whisperBeforeManual.epoch + 1)

        let whisperFinals = whisperEvents.snapshot().filter {
            if case .finalTranscript = $0 { return true }
            return false
        }
        XCTAssertTrue(whisperFinals.isEmpty, "Whisper discardBufferedVoice must NEVER emit a finalTranscript")

        // 2. Qwen3ASRHybridBackend (continuousVAD & manualToggle)
        let qwenBackend = Qwen3ASRHybridBackend(
            configuration: Qwen3ASRConfiguration(
                aneModelDirectory: "/nonexistent/ane",
                metalBinaryPath: "/nonexistent/metal",
                metalWeightsPath: "/nonexistent/weights",
                tokenizerPath: "/nonexistent/tokenizer"
            )
        )
        await qwenBackend.debugUseEnergyVAD()
        let qwenEvents = StopEventBox()
        await qwenBackend.debugIngestSyntheticAudio(
            samples: activeSpeech,
            captureMode: .continuousVAD
        ) { qwenEvents.append($0) }

        let qwenBeforeVAD = await qwenBackend.debugInspectBufferState()
        XCTAssertTrue(qwenBeforeVAD.vadSpeaking)

        await qwenBackend.discardBufferedVoice()
        let qwenAfterVAD = await qwenBackend.debugInspectBufferState()
        XCTAssertFalse(qwenAfterVAD.vadSpeaking, "Qwen3 discardBufferedVoice must reset VAD buffer")
        XCTAssertFalse(qwenAfterVAD.hasCapturedWAV, "Qwen3 discardBufferedVoice must clear capture ring buffer")
        XCTAssertEqual(qwenAfterVAD.epoch, qwenBeforeVAD.epoch + 1)

        await qwenBackend.debugIngestSyntheticAudio(
            samples: activeSpeech,
            captureMode: .manualToggle
        ) { qwenEvents.append($0) }
        let qwenBeforeManual = await qwenBackend.debugInspectBufferState()
        XCTAssertFalse(qwenBeforeManual.manualRecorderEmpty)

        await qwenBackend.discardBufferedVoice()
        let qwenAfterManual = await qwenBackend.debugInspectBufferState()
        XCTAssertTrue(qwenAfterManual.manualRecorderEmpty, "Qwen3 discardBufferedVoice must clear manualRecorder")
        XCTAssertEqual(qwenAfterManual.epoch, qwenBeforeManual.epoch + 1)

        let qwenFinals = qwenEvents.snapshot().filter {
            if case .finalTranscript = $0 { return true }
            return false
        }
        XCTAssertTrue(qwenFinals.isEmpty, "Qwen3 discardBufferedVoice must NEVER emit a finalTranscript")
    }
}

// MARK: - Local Test Doubles

private actor CapturingToggleSpeechInputMock: SpeechInputBackend {
    nonisolated let backendName = "CapturingToggleMock"
    private(set) var lastCaptureMode: SpeechCaptureMode?
    private(set) var lastStopDiscardPending: Bool?
    private(set) var startCallCount: Int = 0
    private(set) var prewarmCallCount: Int = 0
    private(set) var discardBufferedVoiceCallCount: Int = 0
    private var handler: (@Sendable (SpeechInputEvent) -> Void)?
    private var transcriptOnStop: String?
    private var transcriptDuringDiscard: String?
    private var discardDelayNanoseconds: UInt64 = 0
    private var stopDelayNanoseconds: UInt64 = 0
    private var capturedWAV: Data?

    func setTranscriptOnStop(_ text: String) {
        transcriptOnStop = text
    }

    func setTranscriptDuringDiscard(_ text: String?) {
        transcriptDuringDiscard = text
    }

    func setDiscardDelay(_ nanoseconds: UInt64) {
        discardDelayNanoseconds = nanoseconds
    }

    func setStopDelay(_ nanoseconds: UInt64) {
        stopDelayNanoseconds = nanoseconds
    }

    func setCapturedWAV(_ wav: Data?) {
        capturedWAV = wav
    }

    func emitLiveTranscript(_ text: String) {
        handler?(.finalTranscript(text))
    }

    func prewarm() async {
        prewarmCallCount += 1
    }

    func discardBufferedVoice() async {
        discardBufferedVoiceCallCount += 1
        if let midDiscardText = transcriptDuringDiscard, let handler {
            transcriptDuringDiscard = nil
            handler(.finalTranscript(midDiscardText))
        }
        if discardDelayNanoseconds > 0 {
            try? await Task.sleep(nanoseconds: discardDelayNanoseconds)
        }
    }

    func lastCapturedWAVData() async -> Data? {
        capturedWAV
    }

    func consumeCapturedWAVData() async -> Data? {
        capturedWAV
    }

    func startListening(
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        try await startListening(captureMode: .continuousVAD, onEvent: onEvent)
    }

    func startListening(
        captureMode: SpeechCaptureMode,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        startCallCount += 1
        lastCaptureMode = captureMode
        handler = onEvent
    }

    func stopListening() async {
        await stopListening(discardPending: false)
    }

    func stopListening(discardPending: Bool) async {
        lastStopDiscardPending = discardPending
        if stopDelayNanoseconds > 0 {
            try? await Task.sleep(nanoseconds: stopDelayNanoseconds)
        }
        if let text = transcriptOnStop, let handler {
            transcriptOnStop = nil
            // Intentionally emit even if discardPending == true to verify SkydiveOrchestrator's
            // canonical epoch/state barrier still blocks any post-stop paste!
            handler(.finalTranscript(text))
        }
        handler = nil
    }
}

private struct SlowTerminalProviderMock: TerminalSurfaceProvider {
    let delayNanoseconds: UInt64
    func listTerminalTabs() async -> [TerminalTabSnapshot] {
        try? await Task.sleep(nanoseconds: delayNanoseconds)
        return [
            TerminalTabSnapshot(
                windowID: 1,
                tabIndex: 1,
                windowTitle: "Google Colab Distillation Pipeline",
                isFrontmost: true
            ),
        ]
    }
    func focusWindow(windowID: Int, tabIndex: Int?, appBundleID: String?) async -> CodableRect? { nil }
    func openCommandInNewTerminalTab(command: String) async throws {}
}

private struct SlowAntigravityClientMock: AntigravitySessionClient {
    let delayNanoseconds: UInt64
    func listSessions(limit: Int, includeArchived: Bool) async -> [AntigravitySessionSnapshot] {
        try? await Task.sleep(nanoseconds: delayNanoseconds)
        return [
            AntigravitySessionSnapshot(id: "s1", title: "Google Colab Notebook Sync"),
        ]
    }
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

private actor RecordingTextInjectorMock: TextInjector {
    struct Record: Sendable, Equatable {
        let text: String
        let submit: Bool
        let cursorApp: String
    }
    private(set) var injectedRecords: [Record] = []

    func inject(text: String, submit: Bool, cursor: CursorContext) async throws -> TextInjectionResult {
        injectedRecords.append(Record(text: text, submit: submit, cursorApp: cursor.appName))
        return TextInjectionResult(method: .pasteboardCmdV, submittedReturn: submit, restoredPasteboard: true)
    }

    func submitCurrentInput() async throws -> TextInjectionResult {
        TextInjectionResult(method: .submitReturnOnly, submittedReturn: true)
    }
}

private struct FixedCursorInspectorMock: CursorInspector {
    let cursor: CursorContext
    func inspectFocusedCursor() async -> CursorContext { cursor }
    func isAccessibilityTrusted() -> Bool { true }
}

private actor CountingRefineOnlyBackendMock: StochasticModelBackend {
    nonisolated let backendName = "CountingRefineMock"
    private(set) var callCount: Int = 0

    func checkHealth() async -> StochasticBackendStatus {
        StochasticBackendStatus(backendName: backendName, isAvailable: true, detail: "ok", activeModel: "mock")
    }

    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        callCount += 1
        if T.self == SpeechRefinementOutput.self {
            if request.userPrompt.contains("um uh") {
                return SpeechRefinementOutput(
                    isMeaningfulSpeech: false,
                    cleanedText: "",
                    removedFillersCount: 2,
                    detectedSelfCorrection: false
                ) as! T
            }
            return SpeechRefinementOutput(
                isMeaningfulSpeech: true,
                cleanedText: "Please open the terminal and read the session status.",
                removedFillersCount: 1,
                detectedSelfCorrection: false
            ) as! T
        }
        throw StochasticBackendError.backendUnavailable("Unexpected routeIntent call in directCursorDictation mode")
    }
}

private actor SilentSpeechOutputMock: SpeechOutputBackend {
    nonisolated let backendName = "SilentMock"
    var isSpeaking: Bool { false }
    func speak(_ text: String, rate: Float?) async {}
    func stopImmediately() async {}
}

private struct EmptyTerminalProviderMock: TerminalSurfaceProvider {
    func listTerminalTabs() async -> [TerminalTabSnapshot] { [] }
    func focusWindow(windowID: Int, tabIndex: Int?, appBundleID: String?) async -> CodableRect? { nil }
    func openCommandInNewTerminalTab(command: String) async throws {}
}

private struct EmptyAntigravityClientMock: AntigravitySessionClient {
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

private actor FailingFlowPasteboardMock: PasteboardDriver {
    private(set) var currentItems: [PasteboardItemSnapshot]
    private var changeCount = 1
    init(initialItems: [PasteboardItemSnapshot]) { self.currentItems = initialItems }
    func currentChangeCount() async -> Int { changeCount }
    func snapshotItems() async -> [PasteboardItemSnapshot] { currentItems }
    func writeString(_ text: String) async -> Int {
        changeCount += 1
        currentItems = [PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data(text.utf8)])]
        return changeCount
    }
    func restoreItems(_ items: [PasteboardItemSnapshot]) async {
        changeCount += 1
        currentItems = items
    }
}

private struct FailingKeystrokeSynthesizerMock: KeystrokeSynthesizer {
    func postCommandV() async throws { throw KeystrokeSynthesisError.accessibilityPermissionRequired }
    func postReturnKey() async throws { throw KeystrokeSynthesisError.accessibilityPermissionRequired }
}

private struct DisabledAXSetterMock: AXTextSetter {
    func tryInsertDirectlyAtFocusedCursor(_ text: String) async -> Bool { false }
}

private actor SlowRefineBackendMock: StochasticModelBackend {
    nonisolated let backendName = "SlowRefineMock"
    let delayNanoseconds: UInt64

    init(delayNanoseconds: UInt64) {
        self.delayNanoseconds = delayNanoseconds
    }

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
                cleanedText: "Refined late text.",
                removedFillersCount: 0,
                detectedSelfCorrection: false
            ) as! T
        }
        throw StochasticBackendError.backendUnavailable("Unexpected schema")
    }
}

private actor SlowWritePasteboardMock: PasteboardDriver {
    private(set) var currentItems: [PasteboardItemSnapshot]
    private(set) var lastWrittenString: String?
    private var changeCount: Int = 1
    private var writeDelayNanoseconds: UInt64
    private var writeEnteredContinuation: CheckedContinuation<Void, Never>?
    private var writeEnteredPending = false

    init(initialItems: [PasteboardItemSnapshot], writeDelayNanoseconds: UInt64) {
        self.currentItems = initialItems
        self.writeDelayNanoseconds = writeDelayNanoseconds
    }

    func setWriteDelay(_ nanoseconds: UInt64) {
        writeDelayNanoseconds = nanoseconds
    }

    func armWriteEnteredSignal() {
        writeEnteredPending = false
    }

    func waitUntilWriteEntered() async {
        if writeEnteredPending {
            writeEnteredPending = false
            return
        }
        await withCheckedContinuation { continuation in
            writeEnteredContinuation = continuation
        }
    }

    func currentChangeCount() async -> Int { changeCount }
    func snapshotItems() async -> [PasteboardItemSnapshot] { currentItems }

    func writeString(_ text: String) async -> Int {
        if let continuation = writeEnteredContinuation {
            writeEnteredContinuation = nil
            writeEnteredPending = false
            continuation.resume()
        } else {
            writeEnteredPending = true
        }
        if writeDelayNanoseconds > 0 {
            try? await Task.sleep(nanoseconds: writeDelayNanoseconds)
        }
        changeCount += 1
        lastWrittenString = text
        currentItems = [PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data(text.utf8)])]
        return changeCount
    }

    func restoreItems(_ items: [PasteboardItemSnapshot]) async {
        changeCount += 1
        currentItems = items
    }
}

private actor CountingKeystrokeSynthesizerMock: KeystrokeSynthesizer {
    private(set) var commandVCount: Int = 0
    private(set) var returnCount: Int = 0

    func postCommandV() async throws { commandVCount += 1 }
    func postReturnKey() async throws { returnCount += 1 }
}

private final class StopEventBox: @unchecked Sendable {
    private let lock = NSLock()
    private var events: [SpeechInputEvent] = []

    func append(_ event: SpeechInputEvent) {
        lock.lock()
        events.append(event)
        lock.unlock()
    }

    func snapshot() -> [SpeechInputEvent] {
        lock.lock()
        defer { lock.unlock() }
        return events
    }
}
