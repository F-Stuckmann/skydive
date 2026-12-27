import Foundation
import XCTest
@testable import SkydiveCore

final class FlightRecorderAndFlaggingTests: XCTestCase {
    func testColdStartFlaggingWithoutPriorInteractionsCreatesDiagnosticBundleAndScreenshot() async throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-cold-flag-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let recorder = InteractionFlightRecorder(rootDirectory: tmpDir, maxUnflaggedArtifacts: 2)
        await recorder.recordFSMTransition(
            FSMTransitionRecord(
                eventDescription: "micStartFailed(permission denied)",
                fromPhase: .listening(partialTranscript: ""),
                toPhase: .idle,
                effectsSummary: []
            )
        )

        let fakePNG = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
        let fallbackState = SkydiveStateSnapshot(
            mode: .guidedHotkey,
            lastError: "Microphone permission denied"
        )

        let bundle = try await recorder.flagLatestInteraction(
            source: .globalHotkey,
            note: "Mic didn't capture anything when I pressed Option+Space",
            fallbackState: fallbackState,
            fallbackScreenshot: ImageAttachmentPayload(pngData: fakePNG)
        )

        XCTAssertTrue(FileManager.default.fileExists(atPath: bundle.agentViewMarkdownPath))
        XCTAssertTrue(FileManager.default.fileExists(atPath: bundle.interactionJSONPath))
        XCTAssertNotNil(bundle.pinnedImagePath)
        XCTAssertTrue(FileManager.default.fileExists(atPath: bundle.pinnedImagePath!))
        XCTAssertTrue(bundle.detectedAnomalies.contains("stt_or_microphone_error"))
        XCTAssertTrue(bundle.suspectedModalities.contains(.transcription))

        let md = try String(contentsOfFile: bundle.agentViewMarkdownPath, encoding: .utf8)
        XCTAssertTrue(md.contains("## FSM State Transition Trace"))
        XCTAssertTrue(md.contains("Mic didn't capture anything"))
        XCTAssertTrue(md.contains("skydive logs promote"))
    }

    func testFlaggingPinsAudioAndScreenshotAcrossUnflaggedArtifactPruning() async throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-pin-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let recorder = InteractionFlightRecorder(rootDirectory: tmpDir, maxUnflaggedArtifacts: 2)
        let wavBytes = PCM16WAVEncoder.encode16kHzMonoWAV(samples: [Float](repeating: 0.1, count: 160), sourceSampleRate: 16_000)
        let pngBytes = Data([0x89, 0x50, 0x4E, 0x47, 0x01, 0x02, 0x03])

        // 1. Record first interaction with WAV + PNG and flag it immediately
        _ = await recorder.recordInteraction(
            mode: .liveHandsFree,
            activeLLMBackend: "Qwen3-1.7B-4bit",
            activeSTTBackend: "Whisper+AEC",
            workspace: GoldenBenchmarks.sampleWorkspace(),
            rawTranscript: "um open the auth tab",
            refinedSpeech: RefinedSpeechResult(rawText: "um open the auth tab", cleanedText: "um open the auth tab", isMeaningfulSpeech: true),
            routedAction: RoutedSkydiveAction(
                decision: SkydiveIntentDecision(action: .navigateTerminal, targetWindowID: nil),
                safety: CommandSafetyVerdict(effectiveSubmit: false)
            ),
            readingSynthesis: nil,
            actuatorSummary: "No window matched",
            errorMessage: nil,
            latenciesMs: InteractionLatencyBreakdown(refineMs: 32, routeMs: 41, actuatorMs: 2, totalMs: 75),
            audioWAVData: wavBytes,
            windowPNGData: pngBytes
        )

        let bundle = try await recorder.flagLatestInteraction(source: .hudButton, note: "Leaked 'um' and missed window 102")
        XCTAssertTrue(bundle.detectedAnomalies.contains("leaked_filler_words"))
        XCTAssertTrue(bundle.detectedAnomalies.contains("missing_navigation_target"))
        XCTAssertTrue(bundle.suspectedModalities.contains(.speech))
        XCTAssertTrue(bundle.suspectedModalities.contains(.llmControl))
        XCTAssertTrue(bundle.suspectedModalities.contains(.vision))

        // 2. Record 4 more unflagged turns with artifacts to trigger rolling pruning (maxUnflaggedArtifacts = 2)
        for i in 0..<4 {
            _ = await recorder.recordInteraction(
                mode: .guidedHotkey,
                activeLLMBackend: "Qwen3-1.7B-4bit",
                activeSTTBackend: "Whisper+AEC",
                workspace: GoldenBenchmarks.sampleWorkspace(),
                rawTranscript: "turn \(i)",
                refinedSpeech: nil,
                routedAction: nil,
                readingSynthesis: nil,
                actuatorSummary: "ok",
                errorMessage: nil,
                latenciesMs: InteractionLatencyBreakdown(),
                audioWAVData: wavBytes
            )
        }

        // Pinned flagged WAV & PNG MUST survive pruning!
        XCTAssertTrue(FileManager.default.fileExists(atPath: bundle.pinnedAudioPath!))
        XCTAssertTrue(FileManager.default.fileExists(atPath: bundle.pinnedImagePath!))
        let flaggedList = await recorder.listInteractions(flaggedOnly: true, limit: 10)
        XCTAssertEqual(flaggedList.count, 1)
        XCTAssertEqual(flaggedList[0].interactionID, bundle.interactionID)
    }

    @MainActor
    func testSpokenFlagThatFlagsPreviousInteractionInsteadOfDictatingFlagThat() async throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-voice-flag-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let recorder = InteractionFlightRecorder(rootDirectory: tmpDir)
        let backend = MockStochasticBackend(behavior: .handler { schemaName, _ in
            if schemaName == SpeechRefinementOutput.schemaName {
                return #"{"isMeaningfulSpeech":true,"cleanedText":"Switch to auth tests.","removedFillersCount":0,"detectedSelfCorrection":false}"#
            }
            return #"{"action":"navigate_terminal","requestSubmit":false,"targetWindowID":101,"overlayMessage":"Wrong window","reasoningSummary":"Picked 101 by mistake"}"#
        })

        let orchestrator = SkydiveOrchestrator(
            backend: backend,
            speechInput: MockSpeechInputBackend(),
            speechOutput: MockSpeechOutputBackend(),
            cursorInspector: MockCursorInspector(),
            textInjector: RecordingTextInjector(),
            terminalProvider: MockTerminalSurfaceProvider(),
            antigravityClient: MockAntigravitySessionClient(),
            screenCapture: nil,
            flightRecorder: recorder,
            initialMode: .liveHandsFree
        )

        // Turn 1: Buggy navigation turn
        _ = await orchestrator.processUtterance("switch to auth tests")
        let buggyID = orchestrator.state.lastInteractionID
        XCTAssertNotNil(buggyID)

        // Turn 2: User says "flag that it picked window 101 instead of 102"
        _ = await orchestrator.processUtterance("flag that it picked window 101 instead of 102")

        XCTAssertEqual(orchestrator.state.lastFlaggedBundle?.interactionID, buggyID, "Voice 'flag that' must flag the PREVIOUS turn, not itself!")
        let loaded = await recorder.loadInteraction(idOrLatest: "latest")
        XCTAssertEqual(loaded?.record.rawTranscript, "switch to auth tests")
        XCTAssertEqual(loaded?.record.flag?.source, .voiceCommand)
        XCTAssertEqual(loaded?.record.flag?.userNote, "it picked window 101 instead of 102")
    }

    func testPromoterAppendsFlaggedRecordToAllFiveBenchmarkFilesDeduplicated() async throws {
        let logDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-prom-log-\(UUID().uuidString)")
        let benchDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-prom-bench-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: logDir)
            try? FileManager.default.removeItem(at: benchDir)
        }

        let recorder = InteractionFlightRecorder(rootDirectory: logDir)
        let rec = await recorder.recordInteraction(
            mode: .guidedHotkey,
            activeLLMBackend: "Qwen3-1.7B-4bit",
            activeSTTBackend: "Whisper+AEC",
            workspace: GoldenBenchmarks.sampleWorkspace(),
            rawTranscript: "um switch to command code window",
            refinedSpeech: RefinedSpeechResult(rawText: "um switch to command code window", cleanedText: "Switch to command code window.", isMeaningfulSpeech: true),
            routedAction: RoutedSkydiveAction(
                decision: SkydiveIntentDecision(action: .dictate, dictationText: "Switch to command code window."),
                safety: CommandSafetyVerdict(effectiveSubmit: false)
            ),
            readingSynthesis: ReadingSynthesisOutput(spokenText: "Switched to Claude Code", headline: "Nav"),
            actuatorSummary: "Wrongly dictated instead of navigating",
            errorMessage: nil,
            latenciesMs: InteractionLatencyBreakdown(refineMs: 12, routeMs: 22, actuatorMs: 3, totalMs: 37)
        )
        _ = try await recorder.flagLatestInteraction(source: .hudButton, note: "Should navigate to Claude Code")

        // Promote across all 5 modalities (and promote speech twice to verify idempotent deduplication!)
        let speechURL = try await FlaggedLogPromoter.promote(
            interactionID: rec.interactionID,
            modality: .speech,
            overrideExpectedText: "Switch to the Claude Code window.",
            recorder: recorder,
            benchmarksDirectory: benchDir
        )
        _ = try await FlaggedLogPromoter.promote(
            interactionID: rec.interactionID,
            modality: .speech,
            overrideExpectedText: "Switch to the Claude Code window.",
            recorder: recorder,
            benchmarksDirectory: benchDir
        )
        let loadedSpeech = try GoldenBenchmarks.loadJSONL(SpeechRefinementEvalCase.self, from: speechURL)
        XCTAssertEqual(loadedSpeech.count, 1, "Re-promoting same flagged ID must deduplicate")

        let controlURL = try await FlaggedLogPromoter.promote(
            interactionID: rec.interactionID,
            modality: .llmControl,
            overrideExpectedAction: .navigateTerminal,
            recorder: recorder,
            benchmarksDirectory: benchDir
        )
        let loadedControl = try GoldenBenchmarks.loadJSONL(ControlDecisionEvalCase.self, from: controlURL)
        XCTAssertEqual(loadedControl.first?.expectedAction, .navigateTerminal)

        let asrURL = try await FlaggedLogPromoter.promote(
            interactionID: rec.interactionID,
            modality: .transcription,
            overrideExpectedText: "switch to Claude Code window",
            recorder: recorder,
            benchmarksDirectory: benchDir
        )
        let loadedASR = try GoldenBenchmarks.loadJSONL(TranscriptionEvalCase.self, from: asrURL)
        XCTAssertEqual(loadedASR.first?.expectedTranscript, "switch to Claude Code window")

        let visURL = try await FlaggedLogPromoter.promote(
            interactionID: rec.interactionID,
            modality: .vision,
            overrideExpectedText: "Claude Code terminal window visible on right monitor",
            recorder: recorder,
            benchmarksDirectory: benchDir
        )
        let loadedVis = try GoldenBenchmarks.loadJSONL(VisionGroundingEvalCase.self, from: visURL)
        XCTAssertEqual(loadedVis.first?.expectedOutput.focusedAppSummary, "Claude Code terminal window visible on right monitor")

        let voiceURL = try await FlaggedLogPromoter.promote(
            interactionID: rec.interactionID,
            modality: .voice,
            overrideExpectedText: "Switched to Claude Code window.",
            recorder: recorder,
            benchmarksDirectory: benchDir
        )
        let loadedVoice = try GoldenBenchmarks.loadJSONL(VoiceTTSEvalCase.self, from: voiceURL)
        XCTAssertEqual(loadedVoice.first?.expectedSpokenPhoneticText, "Switched to Claude Code window.")

        // Missing interaction ID throws typed error
        do {
            _ = try await FlaggedLogPromoter.promote(
                interactionID: "does-not-exist",
                modality: .speech,
                overrideExpectedText: "x",
                recorder: recorder,
                benchmarksDirectory: benchDir
            )
            XCTFail("Expected missing interaction ID to throw")
        } catch let err as PromotionError {
            XCTAssertEqual(err, .interactionNotFound("does-not-exist"))
        }
    }

    @MainActor
    func testMenuBarFlagAutomaticallyAddsBadTranscriptionAndAudioToEvalDataset() async throws {
        let logDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-menubar-flag-log-\(UUID().uuidString)")
        let benchDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-menubar-flag-bench-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: logDir)
            try? FileManager.default.removeItem(at: benchDir)
        }

        let recorder = InteractionFlightRecorder(rootDirectory: logDir)
        let wavBytes = PCM16WAVEncoder.encode16kHzMonoWAV(
            samples: [Float](repeating: 0.15, count: 24_000), // 1.5s @ 16 kHz
            sourceSampleRate: 16_000
        )

        let recorded = await recorder.recordInteraction(
            mode: .guidedHotkey,
            activeLLMBackend: "Bypassed (Instant Raw Streaming)",
            activeSTTBackend: "Apple SpeechAnalyzer (ANE · 0% GPU)",
            workspace: GoldenBenchmarks.sampleWorkspace(),
            rawTranscript: "Please open the read me file.",
            refinedSpeech: RefinedSpeechResult(
                rawText: "Please open the read me file.",
                cleanedText: "Please open the read me file.",
                isMeaningfulSpeech: true
            ),
            routedAction: RoutedSkydiveAction(
                decision: SkydiveIntentDecision(
                    action: .dictate,
                    dictationText: "Please open the read me file.",
                    reasoningSummary: "Direct cursor dictation mode streamed raw STT directly into the active cursor (LLM bypassed)."
                ),
                safety: CommandSafetyVerdict(effectiveSubmit: false)
            ),
            readingSynthesis: nil,
            actuatorSummary: "Inserted into Terminal",
            errorMessage: nil,
            latenciesMs: InteractionLatencyBreakdown(totalMs: 120),
            audioWAVData: wavBytes
        )

        let orchestrator = SkydiveOrchestrator(
            backend: MockStochasticBackend(behavior: .handler { _, _ in "{}" }),
            speechInput: MockSpeechInputBackend(),
            speechOutput: MockSpeechOutputBackend(),
            cursorInspector: MockCursorInspector(),
            textInjector: RecordingTextInjector(),
            terminalProvider: MockTerminalSurfaceProvider(),
            antigravityClient: MockAntigravitySessionClient(),
            screenCapture: nil,
            flightRecorder: recorder,
            benchmarksDirectory: benchDir,
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false
        )

        // 1. One-click Menu Bar flag automatically identifies bad transcription AND adds to transcription_eval.jsonl
        let flaggedBundle = await orchestrator.flagLastInteraction(source: .menuBarButton)
        let bundle = try XCTUnwrap(flaggedBundle)
        XCTAssertTrue(bundle.addedToEvalDataset)
        XCTAssertEqual(bundle.evalDatasetCaseID, "flagged-\(recorded.interactionID)")
        XCTAssertEqual(bundle.evalDatasetTotalCases, 1)
        XCTAssertEqual(bundle.suspectedModalities.first, .transcription)
        XCTAssertTrue(bundle.detectedAnomalies.contains("user_flagged_bad_transcription"))
        XCTAssertEqual(try XCTUnwrap(bundle.audioDurationSeconds), 1.5, accuracy: 0.01)

        let evalFile = benchDir.appendingPathComponent("transcription_eval.jsonl")
        let casesAfterFlag = try GoldenBenchmarks.loadJSONL(TranscriptionEvalCase.self, from: evalFile)
        XCTAssertEqual(casesAfterFlag.count, 1)
        let firstCase = try XCTUnwrap(casesAfterFlag.first)
        XCTAssertEqual(firstCase.id, "flagged-\(recorded.interactionID)")
        XCTAssertEqual(firstCase.category, "bad_transcription")
        XCTAssertEqual(firstCase.rawHypothesis, "Please open the read me file.")
        XCTAssertEqual(firstCase.expectedTranscript, "")
        XCTAssertEqual(firstCase.needsGroundTruth, true)
        XCTAssertEqual(firstCase.durationSeconds, 1.5, accuracy: 0.01)
        XCTAssertEqual(firstCase.audioRelativePath, "samples/flagged/\(recorded.interactionID)/utterance.wav")
        XCTAssertEqual(firstCase.sttBackend, "Apple SpeechAnalyzer (ANE · 0% GPU)")
        XCTAssertEqual(firstCase.cursorApp, "Terminal")
        XCTAssertTrue(
            FileManager.default.fileExists(
                atPath: benchDir.appendingPathComponent(firstCase.audioRelativePath).path
            ),
            "Pinned WAV audio must be copied alongside transcription_eval.jsonl for future model evals"
        )

        // 2. Re-flagging the same interaction deduplicates cleanly (no duplicate rows)
        _ = await orchestrator.flagLastInteraction(source: .menuBarButton)
        let casesAfterReflag = try GoldenBenchmarks.loadJSONL(TranscriptionEvalCase.self, from: evalFile)
        XCTAssertEqual(casesAfterReflag.count, 1)

        // 3. Providing optional expected transcript right in the Menu Bar updates both bundle and eval dataset in place
        let savedBundle = await orchestrator.saveExpectedTranscript(
            interactionID: recorded.interactionID,
            expectedTranscript: "Please open the README file."
        )
        let updatedBundle = try XCTUnwrap(savedBundle)
        XCTAssertEqual(updatedBundle.expectedTranscript, "Please open the README file.")

        let casesAfterCorrection = try GoldenBenchmarks.loadJSONL(TranscriptionEvalCase.self, from: evalFile)
        XCTAssertEqual(casesAfterCorrection.count, 1)
        XCTAssertEqual(casesAfterCorrection[0].expectedTranscript, "Please open the README file.")
        XCTAssertEqual(casesAfterCorrection[0].needsGroundTruth, false)
    }

    @MainActor
    func testFlaggingSpecificOlderRecentTranscriptionSelectsExactTurnAndHandlesMissingID() async throws {
        let logDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-older-flag-log-\(UUID().uuidString)")
        let benchDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-older-flag-bench-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: logDir)
            try? FileManager.default.removeItem(at: benchDir)
        }

        let recorder = InteractionFlightRecorder(rootDirectory: logDir)
        let wav1 = PCM16WAVEncoder.encode16kHzMonoWAV(samples: [Float](repeating: 0.1, count: 16_000), sourceSampleRate: 16_000) // 1.0s
        let wav2 = PCM16WAVEncoder.encode16kHzMonoWAV(samples: [Float](repeating: 0.1, count: 32_000), sourceSampleRate: 16_000) // 2.0s

        let turn1 = await recorder.recordInteraction(
            mode: .guidedHotkey,
            activeLLMBackend: "Bypassed",
            activeSTTBackend: "Apple SpeechAnalyzer",
            workspace: GoldenBenchmarks.sampleWorkspace(),
            rawTranscript: "Please open the read me file.",
            refinedSpeech: RefinedSpeechResult(rawText: "Please open the read me file.", cleanedText: "Please open the read me file.", isMeaningfulSpeech: true),
            routedAction: nil,
            readingSynthesis: nil,
            actuatorSummary: "Inserted",
            errorMessage: nil,
            latenciesMs: InteractionLatencyBreakdown(),
            audioWAVData: wav1
        )
        let turn2 = await recorder.recordInteraction(
            mode: .guidedHotkey,
            activeLLMBackend: "Bypassed",
            activeSTTBackend: "Apple SpeechAnalyzer",
            workspace: GoldenBenchmarks.sampleWorkspace(),
            rawTranscript: "The nightly backup finished early.",
            refinedSpeech: RefinedSpeechResult(rawText: "The nightly backup finished early.", cleanedText: "The nightly backup finished early.", isMeaningfulSpeech: true),
            routedAction: nil,
            readingSynthesis: nil,
            actuatorSummary: "Inserted",
            errorMessage: nil,
            latenciesMs: InteractionLatencyBreakdown(),
            audioWAVData: wav2
        )

        let orchestrator = SkydiveOrchestrator(
            backend: MockStochasticBackend(behavior: .handler { _, _ in "{}" }),
            speechInput: MockSpeechInputBackend(),
            speechOutput: MockSpeechOutputBackend(),
            cursorInspector: MockCursorInspector(),
            textInjector: RecordingTextInjector(),
            terminalProvider: MockTerminalSurfaceProvider(),
            antigravityClient: MockAntigravitySessionClient(),
            screenCapture: nil,
            flightRecorder: recorder,
            benchmarksDirectory: benchDir
        )

        // Flag the OLDER turn (turn1) specifically, NOT turn2
        let flaggedOlder = await orchestrator.flagTranscription(interactionID: turn1.interactionID, source: .menuBarButton)
        let bundle = try XCTUnwrap(flaggedOlder)
        XCTAssertEqual(bundle.interactionID, turn1.interactionID)
        XCTAssertEqual(bundle.rawTranscript, "Please open the read me file.")
        XCTAssertEqual(try XCTUnwrap(bundle.audioDurationSeconds), 1.0, accuracy: 0.01)

        // Recent transcriptions list must mark turn1 as flagged & in eval dataset, leaving turn2 unflagged
        let recent = orchestrator.state.recentTranscriptions
        XCTAssertEqual(recent.first(where: { $0.id == turn1.interactionID })?.isFlagged, true)
        XCTAssertEqual(recent.first(where: { $0.id == turn1.interactionID })?.addedToEvalDataset, true)
        XCTAssertEqual(recent.first(where: { $0.id == turn2.interactionID })?.isFlagged, false)

        // Non-existent interaction ID must fail safely without corrupting the dataset
        let missing = await orchestrator.flagTranscription(interactionID: "non-existent-id", source: .menuBarButton)
        XCTAssertNil(missing)
        XCTAssertNotNil(orchestrator.state.lastError)

        let evalCases = try GoldenBenchmarks.loadJSONL(
            TranscriptionEvalCase.self,
            from: benchDir.appendingPathComponent("transcription_eval.jsonl")
        )
        XCTAssertEqual(evalCases.count, 1)
        XCTAssertEqual(evalCases[0].id, "flagged-\(turn1.interactionID)")
    }

    func testBadTranscriptionEdgeCasesWAVParsingMissingAudioWhitespaceAndDirectoryPrecedence() async throws {
        // 1. WAV duration parser edge cases (valid, empty, truncated, garbage)
        let valid2s = PCM16WAVEncoder.encode16kHzMonoWAV(
            samples: [Float](repeating: 0.05, count: 32_000),
            sourceSampleRate: 16_000
        )
        XCTAssertEqual(try XCTUnwrap(PCM16WAVEncoder.wavDurationSeconds(data: valid2s)), 2.0, accuracy: 0.001)
        XCTAssertNil(PCM16WAVEncoder.wavDurationSeconds(data: Data()))
        XCTAssertNil(PCM16WAVEncoder.wavDurationSeconds(data: Data(repeating: 0x00, count: 20)))
        XCTAssertNil(PCM16WAVEncoder.wavDurationSeconds(data: Data("not a wav file at all, even when longer than 44 bytes!!".utf8)))

        // 2. Flagging without audio WAV + whitespace expected transcript keeps needsGroundTruth = true and duration = 0.0
        let logDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-edge-flag-log-\(UUID().uuidString)")
        let benchDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-edge-flag-bench-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: logDir)
            try? FileManager.default.removeItem(at: benchDir)
        }

        let recorder = InteractionFlightRecorder(rootDirectory: logDir)
        let noAudioRec = await recorder.recordInteraction(
            mode: .guidedHotkey,
            activeLLMBackend: "Bypassed",
            activeSTTBackend: "Apple SpeechAnalyzer",
            workspace: GoldenBenchmarks.sampleWorkspace(),
            rawTranscript: "misheard phrase without wav",
            refinedSpeech: RefinedSpeechResult(rawText: "misheard phrase without wav", cleanedText: "misheard phrase without wav", isMeaningfulSpeech: true),
            routedAction: RoutedSkydiveAction(
                decision: SkydiveIntentDecision(
                    action: .dictate,
                    dictationText: "misheard phrase without wav",
                    reasoningSummary: "Direct cursor dictation mode streamed raw STT directly into the active cursor (LLM bypassed)."
                ),
                safety: CommandSafetyVerdict(effectiveSubmit: false)
            ),
            readingSynthesis: nil,
            actuatorSummary: "Inserted",
            errorMessage: nil,
            latenciesMs: InteractionLatencyBreakdown(),
            audioWAVData: nil
        )

        // Direct dictation turn without explicit flagReason must still diagnose as .transcription (not .llmControl!)
        let unflaggedDiag = LogAnomalyAnalyzer.analyze(noAudioRec)
        XCTAssertEqual(unflaggedDiag.suspectedModalities, [.transcription])

        let bundle = try await recorder.flagInteraction(
            id: noAudioRec.interactionID,
            source: .menuBarButton,
            reason: .badTranscription,
            expectedTranscript: "   \n\t  ",
            autoAddToBenchmarksDirectory: benchDir
        )
        XCTAssertNil(bundle.pinnedAudioPath)
        XCTAssertNil(bundle.evalDatasetAudioPath)
        XCTAssertEqual(bundle.audioDurationSeconds, 0.0)

        let cases = try GoldenBenchmarks.loadJSONL(
            TranscriptionEvalCase.self,
            from: benchDir.appendingPathComponent("transcription_eval.jsonl")
        )
        XCTAssertEqual(cases.count, 1)
        XCTAssertEqual(cases[0].durationSeconds, 0.0)
        XCTAssertEqual(cases[0].expectedTranscript, "")
        XCTAssertEqual(cases[0].needsGroundTruth, true)

        // Strict promotion without allowPendingGroundTruth still requires expected text
        do {
            _ = try await FlaggedLogPromoter.promote(
                interactionID: noAudioRec.interactionID,
                modality: .transcription,
                overrideExpectedText: nil,
                allowPendingGroundTruth: false,
                recorder: recorder,
                benchmarksDirectory: benchDir
            )
            XCTFail("Strict promotion without expectedTranscript must throw missingExpectedCorrection")
        } catch let err as PromotionError {
            if case .missingExpectedCorrection = err {
                // expected
            } else {
                XCTFail("Unexpected PromotionError: \(err)")
            }
        }

        // 3. defaultBenchmarksDirectory precedence checks
        let fallbackRoot = logDir
        let fromExplicit = FlaggedLogPromoter.defaultBenchmarksDirectory(
            environment: ["SKYDIVE_BENCHMARKS_DIR": "/tmp/custom-bench", "SKYDIVE_REPO_ROOT": "/tmp/repo"],
            currentDirectory: "/nonexistent",
            fallbackRoot: fallbackRoot
        )
        XCTAssertEqual(fromExplicit.path, "/tmp/custom-bench")

        let fromRepoRoot = FlaggedLogPromoter.defaultBenchmarksDirectory(
            environment: ["SKYDIVE_REPO_ROOT": "/tmp/my-skydive-repo"],
            currentDirectory: "/nonexistent",
            fallbackRoot: fallbackRoot
        )
        XCTAssertEqual(fromRepoRoot.path, "/tmp/my-skydive-repo/Benchmarks")

        let fromFallback = FlaggedLogPromoter.defaultBenchmarksDirectory(
            environment: [:],
            currentDirectory: "/nonexistent-cwd-without-benchmarks",
            fallbackRoot: fallbackRoot
        )
        XCTAssertEqual(fromFallback.path, fallbackRoot.appendingPathComponent("eval_dataset").path)
    }

    // MARK: - Post-Disable Drain Barrier & 2-Minute Retention Grace Period (Option 2A + 3A)

    @MainActor
    func testDisableDictationFollowedImmediatelyByFlagDrainsSlowTailFlushAndSavesLastTranscription() async throws {
        let logDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-drain-flag-log-\(UUID().uuidString)")
        let benchDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-drain-flag-bench-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: logDir)
            try? FileManager.default.removeItem(at: benchDir)
        }

        let clock = MutableRetentionTestClock(initialDate: Date(timeIntervalSince1970: 1_750_000_000))
        let recorder = InteractionFlightRecorder(
            rootDirectory: logDir,
            unflaggedRetentionSeconds: 120.0,
            nowProvider: { clock.now }
        )
        let speechMock = DelayedFlushSpeechInputMock()
        let injector = RecordingTextInjector()

        let orchestrator = SkydiveOrchestrator(
            backend: MockStochasticBackend(behavior: .handler { schemaName, _ in
                if schemaName == SpeechRefinementOutput.schemaName {
                    return #"{"isMeaningfulSpeech":true,"cleanedText":"second misheard tail phrase","removedFillersCount":0,"detectedSelfCorrection":false}"#
                }
                return #"{"action":"no_op","requestSubmit":false,"overlayMessage":"Done","reasoningSummary":"Manual toggle stop drain test"}"#
            }),
            speechInput: speechMock,
            speechOutput: MockSpeechOutputBackend(),
            cursorInspector: MockCursorInspector(),
            textInjector: injector,
            terminalProvider: MockTerminalSurfaceProvider(),
            antigravityClient: MockAntigravitySessionClient(),
            screenCapture: nil,
            flightRecorder: recorder,
            benchmarksDirectory: benchDir,
            initialMode: .guidedHotkey,
            initialDeliveryMode: .agentAndDictation,
            initialSpeechRefinementEnabled: true,
            nowProvider: { clock.now }
        )

        // 1. Start dictation and emit an earlier phrase (N-1)
        await orchestrator.handlePrimaryHotkey()
        XCTAssertTrue(orchestrator.state.isListening)
        let wav1 = PCM16WAVEncoder.encode16kHzMonoWAV(samples: [Float](repeating: 0.1, count: 16_000), sourceSampleRate: 16_000) // 1.0s
        await speechMock.emitLiveTranscript("first earlier phrase", wav: wav1)
        await orchestrator.drainPendingDictationWorkBeforeFlagging()

        // 2. Configure a slow trailing flush (120 ms) when dictation is disabled (N)
        let wav2 = PCM16WAVEncoder.encode16kHzMonoWAV(samples: [Float](repeating: 0.2, count: 40_000), sourceSampleRate: 16_000) // 2.5s
        await speechMock.configureStopFlush(
            delayNanoseconds: 120_000_000,
            event: .finalTranscript("second misheard tail phrase"),
            wav: wav2
        )

        // 3. Fire Disable Dictation AND immediately fire Flag concurrently while stopListening() is still flushing!
        clock.advance(by: 5.0)
        let stopTask = Task { @MainActor in
            await orchestrator.handlePrimaryHotkey()
        }
        try? await Task.sleep(nanoseconds: 15_000_000)
        let flagTask = Task { @MainActor in
            await orchestrator.flagLastInteraction(source: .globalHotkey)
        }

        await stopTask.value
        let rawFlagged = await flagTask.value
        let flagged = try XCTUnwrap(rawFlagged)

        // Flag MUST have drained the slow tail flush and saved N ("second misheard tail phrase"), NOT N-1!
        XCTAssertEqual(flagged.rawTranscript, "second misheard tail phrase")
        XCTAssertEqual(try XCTUnwrap(flagged.audioDurationSeconds), 2.5, accuracy: 0.02)
        XCTAssertTrue(flagged.addedToEvalDataset)
        XCTAssertFalse(orchestrator.state.isListening)
        XCTAssertEqual(orchestrator.state.unflaggedRetentionExpiresAt, clock.now.addingTimeInterval(120.0))
        orchestrator.cancelRetentionTimer()
    }

    @MainActor
    func testDisableDictationWithEmptyASRTailSpeechCapturesMissedAudioForFlagging() async throws {
        let logDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-missed-tail-log-\(UUID().uuidString)")
        let benchDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-missed-tail-bench-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: logDir)
            try? FileManager.default.removeItem(at: benchDir)
        }

        let recorder = InteractionFlightRecorder(rootDirectory: logDir, unflaggedRetentionSeconds: 120.0)
        let speechMock = DelayedFlushSpeechInputMock()
        let injector = RecordingTextInjector()

        let orchestrator = SkydiveOrchestrator(
            backend: MockStochasticBackend(behavior: .handler { _, _ in "{}" }),
            speechInput: speechMock,
            speechOutput: MockSpeechOutputBackend(),
            cursorInspector: MockCursorInspector(),
            textInjector: injector,
            terminalProvider: MockTerminalSurfaceProvider(),
            antigravityClient: MockAntigravitySessionClient(),
            screenCapture: nil,
            flightRecorder: recorder,
            benchmarksDirectory: benchDir,
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false
        )

        await orchestrator.handlePrimaryHotkey()
        let wav1 = PCM16WAVEncoder.encode16kHzMonoWAV(samples: [Float](repeating: 0.1, count: 16_000), sourceSampleRate: 16_000)
        await speechMock.emitLiveTranscript("previous phrase", wav: wav1)
        await orchestrator.drainPendingDictationWorkBeforeFlagging()
        let injectedBeforeStop = await injector.injectedEvents.count
        XCTAssertEqual(injectedBeforeStop, 1)

        // Tail speech had audible audio, but ASR returned empty -> emits `.missedSpeechAudio(wav)` on stop
        let missedWAV = PCM16WAVEncoder.encode16kHzMonoWAV(samples: [Float](repeating: 0.18, count: 28_000), sourceSampleRate: 16_000) // 1.75s
        await speechMock.configureStopFlush(
            delayNanoseconds: 40_000_000,
            event: .missedSpeechAudio(missedWAV),
            wav: nil
        )

        await orchestrator.handlePrimaryHotkey()
        let injectedAfterStop = await injector.injectedEvents.count
        XCTAssertEqual(injectedAfterStop, 1, "Missed empty-ASR speech must NOT inject anything into the cursor")

        let rawFlagged = await orchestrator.flagLastInteraction(source: .globalHotkey)
        let flagged = try XCTUnwrap(rawFlagged)
        XCTAssertEqual(flagged.rawTranscript, "")
        XCTAssertEqual(try XCTUnwrap(flagged.audioDurationSeconds), 1.75, accuracy: 0.02)
        XCTAssertTrue(flagged.detectedAnomalies.contains("empty_transcript_with_audio"))
        XCTAssertTrue(FileManager.default.fileExists(atPath: try XCTUnwrap(flagged.pinnedAudioPath)))
        orchestrator.cancelRetentionTimer()
    }

    @MainActor
    func testOption3AGracePeriodPausesDuringActiveDictationResetsOnDisableAndPurgesAtExactBoundary() async throws {
        let logDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-grace-boundary-log-\(UUID().uuidString)")
        let benchDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-grace-boundary-bench-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: logDir)
            try? FileManager.default.removeItem(at: benchDir)
        }

        let start = Date(timeIntervalSince1970: 1_750_000_000)
        let clock = MutableRetentionTestClock(initialDate: start)
        let recorder = InteractionFlightRecorder(
            rootDirectory: logDir,
            unflaggedRetentionSeconds: 120.0,
            nowProvider: { clock.now }
        )
        let speechMock = DelayedFlushSpeechInputMock()

        let orchestrator = SkydiveOrchestrator(
            backend: MockStochasticBackend(behavior: .handler { _, _ in "{}" }),
            speechInput: speechMock,
            speechOutput: MockSpeechOutputBackend(),
            cursorInspector: MockCursorInspector(),
            textInjector: RecordingTextInjector(),
            terminalProvider: MockTerminalSurfaceProvider(),
            antigravityClient: MockAntigravitySessionClient(),
            screenCapture: nil,
            flightRecorder: recorder,
            benchmarksDirectory: benchDir,
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false,
            nowProvider: { clock.now }
        )

        // Start dictation at t = 0
        await orchestrator.handlePrimaryHotkey()
        XCTAssertTrue(orchestrator.state.isListening)
        XCTAssertNil(orchestrator.state.unflaggedRetentionExpiresAt)

        // Utterance recorded at t = 10s while still dictating
        clock.advance(by: 10.0)
        let wav = PCM16WAVEncoder.encode16kHzMonoWAV(samples: [Float](repeating: 0.12, count: 16_000), sourceSampleRate: 16_000)
        await speechMock.emitLiveTranscript("long dictation session phrase", wav: wav)
        await orchestrator.drainPendingDictationWorkBeforeFlagging()

        let recordedID = try XCTUnwrap(orchestrator.state.lastInteractionID)
        let stagedDir = recorder.artifactsDirectoryURL.appendingPathComponent(recordedID)
        XCTAssertTrue(FileManager.default.fileExists(atPath: stagedDir.appendingPathComponent("utterance.wav").path))
        // Option 2A: unflagged transcripts must NEVER be written to persistent interactions.jsonl!
        XCTAssertFalse(FileManager.default.fileExists(atPath: recorder.interactionsLogURL.path))

        // Advance to t = 200s (> 120s!) while STILL dictating -> Option 3A pauses expiration!
        clock.advance(by: 190.0)
        let midSessionPurge = await orchestrator.purgeExpiredUnflaggedTranscriptionsIfNeeded()
        XCTAssertTrue(midSessionPurge.purgedInteractionIDs.isEmpty)
        XCTAssertTrue(FileManager.default.fileExists(atPath: stagedDir.appendingPathComponent("utterance.wav").path))
        XCTAssertTrue(orchestrator.state.hasFlaggableRecentTranscription)
        XCTAssertNil(orchestrator.state.unflaggedRetentionExpiresAt)

        // Disable dictation at t = 200s -> resets full 120s grace window to t = 320s
        await orchestrator.handlePrimaryHotkey()
        XCTAssertFalse(orchestrator.state.isListening)
        XCTAssertEqual(orchestrator.state.unflaggedRetentionExpiresAt, start.addingTimeInterval(320.0))

        // At t = 319.9s (0.1s before boundary): still alive and flaggable
        clock.advance(by: 119.9)
        let beforeBoundary = await orchestrator.purgeExpiredUnflaggedTranscriptionsIfNeeded()
        XCTAssertTrue(beforeBoundary.purgedInteractionIDs.isEmpty)
        XCTAssertTrue(FileManager.default.fileExists(atPath: stagedDir.appendingPathComponent("utterance.wav").path))
        XCTAssertTrue(orchestrator.state.hasFlaggableRecentTranscription)

        // At t = 320.0s (exact 2-minute boundary): WAV + ephemeral transcript purged & UI cleared!
        clock.advance(by: 0.1)
        let atBoundary = await orchestrator.purgeExpiredUnflaggedTranscriptionsIfNeeded()
        XCTAssertEqual(atBoundary.purgedInteractionIDs, [recordedID])
        XCTAssertFalse(FileManager.default.fileExists(atPath: stagedDir.path))
        XCTAssertFalse(orchestrator.state.hasFlaggableRecentTranscription)
        XCTAssertNil(orchestrator.state.lastInteractionID)
        XCTAssertEqual(orchestrator.state.lastRawTranscript, "")
        XCTAssertEqual(orchestrator.state.lastRefinedText, "")
        XCTAssertTrue(orchestrator.state.recentTranscriptions.isEmpty)
        XCTAssertNil(orchestrator.state.unflaggedRetentionExpiresAt)

        // Pressing Flag after the grace period is a strict silent no-op (no error, no files created!)
        let noOpFlag = await orchestrator.flagLastInteraction(source: .globalHotkey)
        XCTAssertNil(noOpFlag)
        XCTAssertNil(orchestrator.state.lastError)
        XCTAssertFalse(FileManager.default.fileExists(atPath: recorder.flaggedDirectoryURL.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: benchDir.appendingPathComponent("transcription_eval.jsonl").path))
        orchestrator.cancelRetentionTimer()
    }

    @MainActor
    func testFlaggedInteractionSurvivesGracePeriodExpiryWhileUnflaggedPeersAreDeletedAndFlagBecomesNoOp() async throws {
        let logDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-flagged-survives-log-\(UUID().uuidString)")
        let benchDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-flagged-survives-bench-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: logDir)
            try? FileManager.default.removeItem(at: benchDir)
        }

        let clock = MutableRetentionTestClock(initialDate: Date(timeIntervalSince1970: 1_750_000_000))
        let recorder = InteractionFlightRecorder(
            rootDirectory: logDir,
            unflaggedRetentionSeconds: 120.0,
            nowProvider: { clock.now }
        )
        let orchestrator = SkydiveOrchestrator(
            backend: MockStochasticBackend(behavior: .handler { _, _ in "{}" }),
            speechInput: MockSpeechInputBackend(),
            speechOutput: MockSpeechOutputBackend(),
            cursorInspector: MockCursorInspector(),
            textInjector: RecordingTextInjector(),
            terminalProvider: MockTerminalSurfaceProvider(),
            antigravityClient: MockAntigravitySessionClient(),
            screenCapture: nil,
            flightRecorder: recorder,
            benchmarksDirectory: benchDir,
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false,
            nowProvider: { clock.now }
        )

        let wav = PCM16WAVEncoder.encode16kHzMonoWAV(samples: [Float](repeating: 0.1, count: 16_000), sourceSampleRate: 16_000)
        let flaggedRec = await recorder.recordInteraction(
            mode: .guidedHotkey,
            activeLLMBackend: "Bypassed",
            activeSTTBackend: "Qwen3-ASR",
            workspace: GoldenBenchmarks.sampleWorkspace(),
            rawTranscript: "misheard keep me",
            refinedSpeech: RefinedSpeechResult(rawText: "misheard keep me", cleanedText: "misheard keep me", isMeaningfulSpeech: true),
            routedAction: nil,
            readingSynthesis: nil,
            actuatorSummary: "Inserted",
            errorMessage: nil,
            latenciesMs: InteractionLatencyBreakdown(),
            audioWAVData: wav
        )
        let unflaggedRec = await recorder.recordInteraction(
            mode: .guidedHotkey,
            activeLLMBackend: "Bypassed",
            activeSTTBackend: "Qwen3-ASR",
            workspace: GoldenBenchmarks.sampleWorkspace(),
            rawTranscript: "ephemeral delete me",
            refinedSpeech: RefinedSpeechResult(rawText: "ephemeral delete me", cleanedText: "ephemeral delete me", isMeaningfulSpeech: true),
            routedAction: nil,
            readingSynthesis: nil,
            actuatorSummary: "Inserted",
            errorMessage: nil,
            latenciesMs: InteractionLatencyBreakdown(),
            audioWAVData: wav
        )

        // Flag turn 1 explicitly within the grace window
        let rawBundle = await orchestrator.flagTranscription(interactionID: flaggedRec.interactionID, source: .menuBarButton)
        let bundle = try XCTUnwrap(rawBundle)
        // Ephemeral copy in artifacts/ is removed immediately once pinned to flagged/
        XCTAssertFalse(FileManager.default.fileExists(atPath: recorder.artifactsDirectoryURL.appendingPathComponent(flaggedRec.interactionID).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: try XCTUnwrap(bundle.pinnedAudioPath)))

        // Advance past 2 minutes and purge
        clock.advance(by: 121.0)
        _ = await orchestrator.purgeExpiredUnflaggedTranscriptionsIfNeeded()

        // Unflagged turn 2 is completely gone from disk; flagged turn 1 survives permanently!
        XCTAssertFalse(FileManager.default.fileExists(atPath: recorder.artifactsDirectoryURL.appendingPathComponent(unflaggedRec.interactionID).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: try XCTUnwrap(bundle.pinnedAudioPath)))
        XCTAssertTrue(FileManager.default.fileExists(atPath: bundle.interactionJSONPath))
        let persistedFlagged = await recorder.listInteractions(flaggedOnly: true, limit: 10)
        XCTAssertEqual(persistedFlagged.map(\.interactionID), [flaggedRec.interactionID])

        // Pressing Flag (latest) after grace window expires is a silent no-op (does NOT re-flag turn 1!)
        let noOpAfterExpiry = await orchestrator.flagLastInteraction(source: .globalHotkey)
        XCTAssertNil(noOpAfterExpiry)
        XCTAssertNil(orchestrator.state.lastError)

        // Attempting to explicitly flag the purged unflagged ID returns nil cleanly without corrupting eval dataset
        let missingPurgedFlag = await orchestrator.flagTranscription(interactionID: unflaggedRec.interactionID, source: .menuBarButton)
        XCTAssertNil(missingPurgedFlag)
        let evalCases = try GoldenBenchmarks.loadJSONL(
            TranscriptionEvalCase.self,
            from: benchDir.appendingPathComponent("transcription_eval.jsonl")
        )
        XCTAssertEqual(evalCases.count, 1)
        XCTAssertEqual(evalCases[0].id, "flagged-\(flaggedRec.interactionID)")
        orchestrator.cancelRetentionTimer()
    }

    @MainActor
    func testRetentionEdgeCasesEnvParsingZeroAndNilTTLCrashRestartLegacyCompactionAndLiveTimer() async throws {
        // 1. Environment variable parsing edge cases
        XCTAssertEqual(InteractionFlightRecorder.resolveDefaultRetentionSeconds(environment: [:]), 120.0)
        XCTAssertEqual(InteractionFlightRecorder.resolveDefaultRetentionSeconds(environment: ["SKYDIVE_UNFLAGGED_RETENTION_SECONDS": "45"]), 45.0)
        XCTAssertEqual(InteractionFlightRecorder.resolveDefaultRetentionSeconds(environment: ["SKYDIVE_UNFLAGGED_RETENTION_SECONDS": "0"]), 0.0)
        XCTAssertNil(InteractionFlightRecorder.resolveDefaultRetentionSeconds(environment: ["SKYDIVE_UNFLAGGED_RETENTION_SECONDS": "none"]))
        XCTAssertNil(InteractionFlightRecorder.resolveDefaultRetentionSeconds(environment: ["SKYDIVE_UNFLAGGED_RETENTION_SECONDS": "OFF"]))
        XCTAssertEqual(InteractionFlightRecorder.resolveDefaultRetentionSeconds(environment: ["SKYDIVE_UNFLAGGED_RETENTION_SECONDS": "-10"]), 120.0)
        XCTAssertEqual(InteractionFlightRecorder.resolveDefaultRetentionSeconds(environment: ["SKYDIVE_UNFLAGGED_RETENTION_SECONDS": "invalid"]), 120.0)

        let wav = PCM16WAVEncoder.encode16kHzMonoWAV(samples: [Float](repeating: 0.1, count: 8_000), sourceSampleRate: 16_000)

        // 2. Zero TTL expires immediately when idle; nil TTL never expires
        let zeroDir = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-zero-ttl-\(UUID().uuidString)")
        let nilDir = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-nil-ttl-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: zeroDir)
            try? FileManager.default.removeItem(at: nilDir)
        }

        let clock = MutableRetentionTestClock(initialDate: Date(timeIntervalSince1970: 1_750_000_000))
        let zeroRecorder = InteractionFlightRecorder(rootDirectory: zeroDir, unflaggedRetentionSeconds: 0.0, nowProvider: { clock.now })
        let zeroRec = await zeroRecorder.recordInteraction(
            mode: .guidedHotkey,
            activeLLMBackend: "Bypassed",
            activeSTTBackend: "ANE",
            workspace: GoldenBenchmarks.sampleWorkspace(),
            rawTranscript: "instant expire",
            refinedSpeech: nil,
            routedAction: nil,
            readingSynthesis: nil,
            actuatorSummary: "ok",
            errorMessage: nil,
            latenciesMs: InteractionLatencyBreakdown(),
            audioWAVData: wav
        )
        let hasZeroFlaggable = await zeroRecorder.hasFlaggableRecentInteraction()
        XCTAssertFalse(hasZeroFlaggable)
        XCTAssertFalse(FileManager.default.fileExists(atPath: zeroRecorder.artifactsDirectoryURL.appendingPathComponent(zeroRec.interactionID).path))

        let nilRecorder = InteractionFlightRecorder(rootDirectory: nilDir, unflaggedRetentionSeconds: nil, nowProvider: { clock.now })
        _ = await nilRecorder.recordInteraction(
            mode: .guidedHotkey,
            activeLLMBackend: "Bypassed",
            activeSTTBackend: "ANE",
            workspace: GoldenBenchmarks.sampleWorkspace(),
            rawTranscript: "never expire",
            refinedSpeech: nil,
            routedAction: nil,
            readingSynthesis: nil,
            actuatorSummary: "ok",
            errorMessage: nil,
            latenciesMs: InteractionLatencyBreakdown(),
            audioWAVData: wav
        )
        clock.advance(by: 36_000.0) // +10 hours
        let hasNilFlaggable = await nilRecorder.hasFlaggableRecentInteraction()
        XCTAssertTrue(hasNilFlaggable)

        // 3. Crash-restart recovery (process died while dictation was active/paused) + legacy JSONL compaction
        let restartDir = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-crash-restart-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: restartDir) }

        let t0 = Date(timeIntervalSince1970: 1_750_010_000)
        let crashClock = MutableRetentionTestClock(initialDate: t0)
        let firstRecorder = InteractionFlightRecorder(rootDirectory: restartDir, unflaggedRetentionSeconds: 120.0, nowProvider: { crashClock.now })
        _ = await firstRecorder.setDictationSessionActive(true)
        let crashedRec = await firstRecorder.recordInteraction(
            mode: .guidedHotkey,
            activeLLMBackend: "Bypassed",
            activeSTTBackend: "ANE",
            workspace: GoldenBenchmarks.sampleWorkspace(),
            rawTranscript: "crashed mid dictation",
            refinedSpeech: nil,
            routedAction: nil,
            readingSynthesis: nil,
            actuatorSummary: "ok",
            errorMessage: nil,
            latenciesMs: InteractionLatencyBreakdown(),
            audioWAVData: wav
        )

        // Seed legacy interactions.jsonl with 1 old flagged record and 1 old unflagged record
        let oldFlagged = InteractionTraceRecord(
            interactionID: "20260101T000000Z-flag01",
            timestamp: t0.addingTimeInterval(-600),
            mode: .guidedHotkey,
            activeLLMBackend: "Bypassed",
            activeSTTBackend: "ANE",
            rawTranscript: "keep flagged legacy",
            flag: InteractionFlagInfo(flaggedAt: t0.addingTimeInterval(-590), source: .menuBarButton)
        )
        let oldUnflagged = InteractionTraceRecord(
            interactionID: "20260101T000001Z-unfl01",
            timestamp: t0.addingTimeInterval(-600),
            mode: .guidedHotkey,
            activeLLMBackend: "Bypassed",
            activeSTTBackend: "ANE",
            rawTranscript: "purge legacy unflagged"
        )
        let enc = JSONEncoder()
        enc.dateEncodingStrategy = .iso8601
        var legacyData = Data()
        legacyData.append(try enc.encode(oldFlagged))
        legacyData.append(0x0A)
        legacyData.append(try enc.encode(oldUnflagged))
        legacyData.append(0x0A)
        try legacyData.write(to: firstRecorder.interactionsLogURL)

        // Simulate app restart 130 seconds later
        crashClock.advance(by: 130.0)
        let restartedRecorder = InteractionFlightRecorder(rootDirectory: restartDir, unflaggedRetentionSeconds: 120.0, nowProvider: { crashClock.now })
        _ = await restartedRecorder.purgeExpiredUnflaggedData()
        XCTAssertFalse(FileManager.default.fileExists(atPath: restartedRecorder.artifactsDirectoryURL.appendingPathComponent(crashedRec.interactionID).path))
        let hasAfterRestart = await restartedRecorder.hasFlaggableRecentInteraction()
        XCTAssertFalse(hasAfterRestart)
        let surviving = await restartedRecorder.listInteractions(flaggedOnly: false, limit: 20)
        XCTAssertEqual(surviving.map(\.interactionID), [oldFlagged.interactionID], "Legacy unflagged JSONL entry must be compacted away while flagged entry survives")

        // 4. Live wall-clock background purge timer automatically deletes audio after grace period
        let liveDir = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-live-timer-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: liveDir) }
        let liveRecorder = InteractionFlightRecorder(rootDirectory: liveDir, unflaggedRetentionSeconds: 0.08)
        let liveSpeech = DelayedFlushSpeechInputMock()
        let liveOrchestrator = SkydiveOrchestrator(
            backend: MockStochasticBackend(behavior: .handler { _, _ in "{}" }),
            speechInput: liveSpeech,
            speechOutput: MockSpeechOutputBackend(),
            cursorInspector: MockCursorInspector(),
            textInjector: RecordingTextInjector(),
            terminalProvider: MockTerminalSurfaceProvider(),
            antigravityClient: MockAntigravitySessionClient(),
            screenCapture: nil,
            flightRecorder: liveRecorder,
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false
        )

        await liveOrchestrator.handlePrimaryHotkey()
        await liveSpeech.emitLiveTranscript("auto expire via live timer", wav: wav)
        await liveOrchestrator.drainPendingDictationWorkBeforeFlagging()
        let liveID = try XCTUnwrap(liveOrchestrator.state.lastInteractionID)
        await liveOrchestrator.handlePrimaryHotkey() // starts 0.08s real timer

        try? await Task.sleep(nanoseconds: 220_000_000)
        XCTAssertFalse(liveOrchestrator.state.hasFlaggableRecentTranscription)
        XCTAssertFalse(FileManager.default.fileExists(atPath: liveRecorder.artifactsDirectoryURL.appendingPathComponent(liveID).path))
        XCTAssertEqual(liveOrchestrator.state.lastRefinedText, "")
        liveOrchestrator.cancelRetentionTimer()
    }
}

private final class MutableRetentionTestClock: @unchecked Sendable {
    private let lock = NSLock()
    private var current: Date

    init(initialDate: Date) {
        self.current = initialDate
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

private actor DelayedFlushSpeechInputMock: SpeechInputBackend {
    nonisolated let backendName = "DelayedFlushSpeechInputMock"

    private var handler: (@Sendable (SpeechInputEvent) -> Void)?
    private var queuedWAVs: [Data] = []
    private var latestWAV: Data?
    private var stopDelayNanoseconds: UInt64 = 0
    private var stopFlushEvent: SpeechInputEvent?
    private var stopFlushWAV: Data?

    func configureStopFlush(delayNanoseconds: UInt64, event: SpeechInputEvent?, wav: Data?) {
        self.stopDelayNanoseconds = delayNanoseconds
        self.stopFlushEvent = event
        self.stopFlushWAV = wav
    }

    func emitLiveTranscript(_ text: String, wav: Data?) {
        if let wav {
            queuedWAVs.append(wav)
            latestWAV = wav
        }
        handler?(.finalTranscript(text))
    }

    func startListening(
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        handler = onEvent
    }

    func startListening(
        captureMode: SpeechCaptureMode,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        handler = onEvent
    }

    func stopListening() async {
        let delay = stopDelayNanoseconds
        let event = stopFlushEvent
        let wav = stopFlushWAV
        stopDelayNanoseconds = 0
        stopFlushEvent = nil
        stopFlushWAV = nil

        if delay > 0 {
            try? await Task.sleep(nanoseconds: delay)
        }
        if let wav {
            queuedWAVs.append(wav)
            latestWAV = wav
        }
        if let event {
            handler?(event)
        }
        handler = nil
    }

    func lastCapturedWAVData() async -> Data? {
        latestWAV
    }

    func consumeCapturedWAVData() async -> Data? {
        if !queuedWAVs.isEmpty {
            return queuedWAVs.removeFirst()
        }
        return latestWAV
    }
}
