import Foundation
import XCTest
@testable import SkydiveCore

final class WhisperCoreMLANEBackendTests: XCTestCase {
    private func repoRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // SkydiveCoreTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // repo root
    }

    // MARK: - 1. Configuration & Factory Routing Edge Cases

    func testWhisperConfigurationEnvRoutingAndMissingArtifactEdgeCases() {
        // Explicit non-whisper engines return nil for WhisperCoreMLANEConfiguration
        XCTAssertNil(WhisperCoreMLANEConfiguration.fromEnvironment(["SKYDIVE_STT_ENGINE": "apple"]))
        XCTAssertNil(WhisperCoreMLANEConfiguration.fromEnvironment(["SKYDIVE_STT_ENGINE": "qwen3_ane_only"]))
        XCTAssertNil(WhisperCoreMLANEConfiguration.fromEnvironment(["SKYDIVE_STT_ENGINE": "qwen3_hybrid"]))

        // Nonexistent explicit directory returns nil cleanly
        XCTAssertNil(WhisperCoreMLANEConfiguration.fromEnvironment([
            "SKYDIVE_STT_ENGINE": "whisper_large_v3_turbo_ane",
            "SKYDIVE_WHISPER_ANE_DIR": "/nonexistent/whisper-bundle",
        ]))

        // Clamping boundary values in initializer
        let clamped = WhisperCoreMLANEConfiguration(
            variant: .largeV3,
            modelDirectory: "/tmp/empty",
            language: "de",
            maxTokens: 2,
            maxPromptTokens: 999
        )
        XCTAssertEqual(clamped.maxTokens, 16)
        XCTAssertEqual(clamped.maxPromptTokens, 224)
        XCTAssertFalse(clamped.hasRequiredArtifacts)

        // SpeechInputBackendFactory honors explicit Apple override
        let appleBackend = SpeechInputBackendFactory.makeDefault(environment: ["SKYDIVE_STT_ENGINE": "apple"])
        XCTAssertTrue(appleBackend.backendName.localizedCaseInsensitiveContains("Apple SpeechAnalyzer"))
    }

    // MARK: - 2. Triple Anti-Hallucination & Silence Rejection Guard Edge Cases

    func testHallucinationGuardSilenceEnergyAndLoopCutoffEdgeCases() {
        // Empty and pure-zero audio fail speech energy check
        XCTAssertFalse(WhisperHallucinationGuard.hasSpeechEnergy(samples: []))
        XCTAssertFalse(WhisperHallucinationGuard.hasSpeechEnergy(samples: [Float](repeating: 0, count: 1600)))
        XCTAssertFalse(WhisperHallucinationGuard.hasSpeechEnergy(samples: [Float](repeating: 0.0005, count: 1600)))

        // Real speech-level sine wave passes energy gate
        let speech = (0..<1600).map { i in Float(sin(Double(i) * 0.1)) * 0.08 }
        XCTAssertTrue(WhisperHallucinationGuard.hasSpeechEnergy(samples: speech))

        // Quiet short off-axis utterance (160ms @ ~0.0035 RMS, peak 0.012) padded with 1.15s silence MUST pass windowed fallback
        var paddedShort = [Float](repeating: 0.0001, count: 9_600) // 0.6s leading silence
        paddedShort.append(contentsOf: (0..<2_560).map { i in Float(sin(Double(i) * 0.13)) * 0.012 }) // 160ms quiet speech
        paddedShort.append(contentsOf: [Float](repeating: 0.0001, count: 8_800)) // 0.55s trailing silence
        XCTAssertTrue(
            WhisperHallucinationGuard.hasSpeechEnergy(samples: paddedShort),
            "Short quiet off-axis utterance padded with pre-roll+hangover silence must pass windowed energy check"
        )

        // Single-frame click (10ms, peak=0.015 >= minPeakAmplitude, whole-clip RMS=0.0015 < minRMS) inside silence
        // MUST fail windowed fallback (only 1 active 20ms window < 5 required).
        var clickInSilence = [Float](repeating: 0.0001, count: 16_000)
        for i in 4_000..<4_160 {
            clickInSilence[i] = 0.015
        }
        XCTAssertFalse(WhisperHallucinationGuard.hasSpeechEnergy(samples: clickInSilence))

        // Sub-peak ambient noise fails even when long
        let subPeak = (0..<16_000).map { i in Float(sin(Double(i) * 0.1)) * 0.005 }
        XCTAssertFalse(WhisperHallucinationGuard.hasSpeechEnergy(samples: subPeak))

        // Runaway single-token repetition detected at 6 identical tail tokens, not 5
        XCTAssertFalse(WhisperHallucinationGuard.isRunawayTokenLoop([10, 20, 42, 42, 42, 42, 42]))
        XCTAssertTrue(WhisperHallucinationGuard.isRunawayTokenLoop([10, 20, 42, 42, 42, 42, 42, 42]))

        // Runaway multi-token cycle (e.g. "Area Bay Area Bay Area Bay") detected cleanly
        XCTAssertTrue(WhisperHallucinationGuard.isRunawayTokenLoop([1, 5, 100, 200, 100, 200, 100, 200]))
        XCTAssertTrue(WhisperHallucinationGuard.isRunawayTokenLoop([7, 8, 9, 10, 7, 8, 9, 10, 7, 8, 9, 10]))

        // Normal non-repeating sentence is never falsely flagged
        XCTAssertFalse(WhisperHallucinationGuard.isRunawayTokenLoop([12, 45, 78, 91, 102, 45, 78, 33, 19, 204]))
    }

    func testHallucinationGuardCompressionRatioAndSuppressionVerdicts() {
        // Normal English/German text has low compression ratio and passes
        let normal = "Where does the Google Maps tile exporter write its log files on the M4 Max?"
        let normalRatio = WhisperHallucinationGuard.compressionRatio(of: normal)
        XCTAssertLessThan(normalRatio, 1.8)
        XCTAssertNil(WhisperHallucinationGuard.suppressionReason(
            text: normal,
            noSpeechProb: 0.05,
            avgLogProb: -0.22,
            compressionRatio: normalRatio,
            hitLoopCutoff: false
        ))

        // Repetitive hallucination yields high compression ratio and is suppressed
        let spam = String(repeating: "Bay Area ", count: 40)
        let spamRatio = WhisperHallucinationGuard.compressionRatio(of: spam)
        XCTAssertGreaterThan(spamRatio, 2.2)
        let spamReason = WhisperHallucinationGuard.suppressionReason(
            text: spam,
            noSpeechProb: 0.1,
            avgLogProb: -0.3,
            compressionRatio: spamRatio,
            hitLoopCutoff: false
        )
        XCTAssertNotNil(spamReason)
        XCTAssertTrue(spamReason?.contains("compression_ratio") == true)

        // Empty output, loop cutoff, high noSpeechProb, and very low avgLogProb all suppress cleanly
        XCTAssertEqual(
            WhisperHallucinationGuard.suppressionReason(text: "   ", noSpeechProb: 0, avgLogProb: 0, compressionRatio: 1, hitLoopCutoff: false),
            "empty_output"
        )
        XCTAssertEqual(
            WhisperHallucinationGuard.suppressionReason(text: "hello", noSpeechProb: 0, avgLogProb: -0.2, compressionRatio: 1, hitLoopCutoff: true),
            "repetition_loop_cutoff"
        )
        XCTAssertTrue(
            WhisperHallucinationGuard.suppressionReason(text: "hello", noSpeechProb: 0.82, avgLogProb: -0.3, compressionRatio: 1, hitLoopCutoff: false)?
                .contains("high_no_speech_prob") == true
        )
        XCTAssertTrue(
            WhisperHallucinationGuard.suppressionReason(text: "hello", noSpeechProb: 0.65, avgLogProb: -1.15, compressionRatio: 1, hitLoopCutoff: false)?
                .contains("no_speech_and_low_logprob") == true
        )
        XCTAssertTrue(
            WhisperHallucinationGuard.suppressionReason(text: "gibberish", noSpeechProb: 0.2, avgLogProb: -1.5, compressionRatio: 1.2, hitLoopCutoff: false)?
                .contains("very_low_avg_logprob") == true
        )
    }

    func testWhisperLanguageConfidenceAndNonSpeechPhantomSuppressionEdgeCases() {
        // Boundary: empty / tiny logits array returns default en with 0 confidence safely
        let emptyLang = WhisperHallucinationGuard.detectLanguageAndConfidence(fromSOTLogits: [])
        XCTAssertEqual(emptyLang.bestLanguageTokenID, 50259)
        XCTAssertEqual(emptyLang.confidence, 0)

        // Confident English speech SOT logits -> ~0.99+ confidence
        var speechLogits = [Float](repeating: -10.0, count: WhisperBPETokenizer.vocabSize)
        speechLogits[50259] = 12.0 // <|en|>
        speechLogits[50261] = 4.0  // <|de|>
        let speechLang = WhisperHallucinationGuard.detectLanguageAndConfidence(fromSOTLogits: speechLogits)
        XCTAssertEqual(speechLang.bestLanguageTokenID, 50259)
        XCTAssertGreaterThan(speechLang.confidence, 0.99)

        // Diffuse keyboard-click SOT logits (spread across en/ru/fr/es) -> low confidence (<0.55)
        var clickLogits = [Float](repeating: -6.0, count: WhisperBPETokenizer.vocabSize)
        clickLogits[50259] = 1.0 // <|en|>
        clickLogits[50263] = 0.5 // <|ru|>
        clickLogits[50265] = 0.4 // <|fr|>
        clickLogits[50262] = 0.3 // <|es|>
        let clickLang = WhisperHallucinationGuard.detectLanguageAndConfidence(fromSOTLogits: clickLogits)
        XCTAssertEqual(clickLang.bestLanguageTokenID, 50259)
        XCTAssertLessThan(clickLang.confidence, 0.50)

        // Structural fix: diffuse languageConfidence alone MUST NOT reject real speech at ANY duration
        for dur in [0.9, 1.1, 1.59, 2.24] {
            XCTAssertNil(
                WhisperHallucinationGuard.suppressionReason(
                    text: "Open the build script and check line eighty five.",
                    noSpeechProb: 0.02,
                    avgLogProb: -0.88,
                    compressionRatio: 1.1,
                    hitLoopCutoff: false,
                    languageConfidence: 0.46,
                    firstTokenLogProb: -0.95,
                    audioDurationSeconds: dur,
                    step0EOSProb: 0.02
                ),
                "Low languageConfidence must not suppress real speech at duration \(dur)s"
            )
            XCTAssertNil(
                WhisperHallucinationGuard.suppressionReason(
                    text: "git push",
                    noSpeechProb: 0.01,
                    avgLogProb: -0.45,
                    compressionRatio: 1.0,
                    hitLoopCutoff: false,
                    languageConfidence: 0.42,
                    firstTokenLogProb: -0.60,
                    audioDurationSeconds: dur,
                    step0EOSProb: 0.01
                ),
                "Low languageConfidence must not suppress short command at duration \(dur)s"
            )
        }

        // Whisper-native step-0 <|endoftext|> probability suppresses non-speech structurally
        XCTAssertTrue(
            WhisperHallucinationGuard.suppressionReason(
                text: "Okay.",
                noSpeechProb: 0.0,
                avgLogProb: -0.20,
                compressionRatio: 1.0,
                hitLoopCutoff: false,
                languageConfidence: 0.99,
                audioDurationSeconds: 2.0,
                step0EOSProb: 0.75
            )?.contains("whisper_step0_eos") == true
        )
        XCTAssertTrue(
            WhisperHallucinationGuard.suppressionReason(
                text: "Okay.",
                noSpeechProb: 0.0,
                avgLogProb: -0.60,
                compressionRatio: 1.0,
                hitLoopCutoff: false,
                languageConfidence: 0.99,
                audioDurationSeconds: 2.0,
                step0EOSProb: 0.55
            )?.contains("whisper_step0_eos") == true
        )
        XCTAssertNil(
            WhisperHallucinationGuard.suppressionReason(
                text: "Open the project",
                noSpeechProb: 0.0,
                avgLogProb: -0.20,
                compressionRatio: 1.0,
                hitLoopCutoff: false,
                languageConfidence: 0.99,
                audioDurationSeconds: 2.0,
                step0EOSProb: 0.55
            )
        )
        XCTAssertNil(
            WhisperHallucinationGuard.suppressionReason(
                text: "Open the project",
                noSpeechProb: 0.0,
                avgLogProb: -0.45,
                compressionRatio: 1.0,
                hitLoopCutoff: false,
                languageConfidence: 0.99,
                audioDurationSeconds: 2.0,
                step0EOSProb: 0.02
            )
        )

        // Known silence/click phantoms ("Thank you.") are suppressed strictly via Whisper's native
        // speech/decoding signals (step0EOSProb / noSpeechProb / firstTokenLogProb / avgLogProb)
        XCTAssertTrue(
            WhisperHallucinationGuard.suppressionReason(
                text: "Thank you.",
                noSpeechProb: 0.0,
                avgLogProb: -0.25,
                compressionRatio: 1.0,
                hitLoopCutoff: false,
                languageConfidence: 0.99,
                firstTokenLogProb: -0.20,
                audioDurationSeconds: 1.0,
                step0EOSProb: 0.35
            )?.contains("whisper_non_speech_phantom") == true
        )
        XCTAssertTrue(
            WhisperHallucinationGuard.suppressionReason(
                text: "Thank you.",
                noSpeechProb: 0.45,
                avgLogProb: -0.25,
                compressionRatio: 1.0,
                hitLoopCutoff: false,
                languageConfidence: 0.99,
                firstTokenLogProb: -0.20,
                audioDurationSeconds: 1.0,
                step0EOSProb: 0.0
            )?.contains("whisper_non_speech_phantom") == true
        )
        XCTAssertTrue(
            WhisperHallucinationGuard.suppressionReason(
                text: "Thank you.",
                noSpeechProb: 0.0,
                avgLogProb: -0.36,
                compressionRatio: 1.0,
                hitLoopCutoff: false,
                languageConfidence: 0.99,
                firstTokenLogProb: -0.98,
                audioDurationSeconds: 1.0,
                step0EOSProb: 0.0
            )?.contains("whisper_non_speech_phantom") == true
        )

        // Genuine spoken "Thank you." passes even with low languageConfidence
        XCTAssertNil(
            WhisperHallucinationGuard.suppressionReason(
                text: "Thank you.",
                noSpeechProb: 0.01,
                avgLogProb: -0.18,
                compressionRatio: 1.0,
                hitLoopCutoff: false,
                languageConfidence: 0.45,
                firstTokenLogProb: -0.15,
                audioDurationSeconds: 1.2,
                step0EOSProb: 0.01
            )
        )

        // Punctuation-only / empty phantom detection
        XCTAssertTrue(WhisperHallucinationGuard.isKnownNonSpeechPhantom("..."))
        XCTAssertTrue(WhisperHallucinationGuard.isKnownNonSpeechPhantom("Thank you!"))
        XCTAssertFalse(WhisperHallucinationGuard.isKnownNonSpeechPhantom("Deploy the ANE backend"))

        // Other hallucination/silence guards MUST still suppress at 2.24 s
        XCTAssertTrue(
            WhisperHallucinationGuard.suppressionReason(
                text: "Open the project",
                noSpeechProb: 0.82,
                avgLogProb: -0.30,
                compressionRatio: 1.0,
                hitLoopCutoff: false,
                languageConfidence: 0.46,
                audioDurationSeconds: 2.24
            )?.contains("high_no_speech_prob") == true
        )
        XCTAssertTrue(
            WhisperHallucinationGuard.suppressionReason(
                text: "Open the project",
                noSpeechProb: 0.02,
                avgLogProb: -1.45,
                compressionRatio: 1.0,
                hitLoopCutoff: false,
                languageConfidence: 0.90,
                audioDurationSeconds: 2.24
            )?.contains("very_low_avg_logprob") == true
        )
        XCTAssertTrue(
            WhisperHallucinationGuard.suppressionReason(
                text: String(repeating: "Loop test ", count: 30),
                noSpeechProb: 0.02,
                avgLogProb: -0.20,
                compressionRatio: 3.0,
                hitLoopCutoff: false,
                languageConfidence: 0.90,
                audioDurationSeconds: 2.24
            )?.contains("high_compression_ratio") == true
        )
        XCTAssertEqual(
            WhisperHallucinationGuard.suppressionReason(
                text: "Open the project",
                noSpeechProb: 0.02,
                avgLogProb: -0.20,
                compressionRatio: 1.0,
                hitLoopCutoff: true,
                languageConfidence: 0.90,
                audioDurationSeconds: 2.24
            ),
            "repetition_loop_cutoff"
        )
    }

    func testWhisperBeamScoringCapturesUnmaskedStep0EOSProb() throws {
        let tokPath = SkydiveArtifactPaths.resolveModelArtifact(
            modelRelativeSubpath: "whisper-large-v3-ane/tokenizer.json",
            legacyRelativePath: "experiments/models/whisper-large-v3-ane/tokenizer.json"
        )
        let tokURL = URL(fileURLWithPath: tokPath)
        guard FileManager.default.fileExists(atPath: tokURL.path) else {
            throw XCTSkip("Local Whisper tokenizer.json not found in default models directory")
        }
        let tokenizer = try WhisperBPETokenizer(tokenizerURL: tokURL)
        let vocab = WhisperBPETokenizer.vocabSize

        // EOS dominates on step 0 -> returns > 0.90 AND still masks EOS out afterwards
        var eosLogits = [Float](repeating: -10.0, count: vocab)
        eosLogits[WhisperBPETokenizer.eosTokenID] = 10.0
        eosLogits[100] = 2.0
        let highEOS = WhisperBeamScoring.maskLogits(&eosLogits, tokenizer: tokenizer, isFirstStep: true, vocabSize: vocab)
        XCTAssertGreaterThan(highEOS, 0.90)
        XCTAssertEqual(eosLogits[WhisperBPETokenizer.eosTokenID], -.greatestFiniteMagnitude, "EOS must still be masked out on step 0 after sampling its probability")

        // Speech token dominates on step 0 -> returns < 0.01
        var speechLogits = [Float](repeating: -10.0, count: vocab)
        speechLogits[WhisperBPETokenizer.eosTokenID] = 1.0
        speechLogits[100] = 10.0
        let lowEOS = WhisperBeamScoring.maskLogits(&speechLogits, tokenizer: tokenizer, isFirstStep: true, vocabSize: vocab)
        XCTAssertLessThan(lowEOS, 0.01)

        // Subsequent steps (isFirstStep: false) always return 0.0 and leave EOS unmasked
        var step2Logits = [Float](repeating: -10.0, count: vocab)
        step2Logits[WhisperBPETokenizer.eosTokenID] = 10.0
        let step2EOS = WhisperBeamScoring.maskLogits(&step2Logits, tokenizer: tokenizer, isFirstStep: false, vocabSize: vocab)
        XCTAssertEqual(step2EOS, 0.0)
        XCTAssertEqual(step2Logits[WhisperBPETokenizer.eosTokenID], 10.0)
    }

    func testSuppressedWhisperTranscriptIsLoggedWithRejectedText() async throws {
        final class MockSuppressedRunner: WhisperANERunnerProtocol, @unchecked Sendable {
            func transcribe(
                samples: [Float],
                configuration: WhisperCoreMLANEConfiguration
            ) throws -> WhisperANETranscriptionResult {
                WhisperANETranscriptionResult(
                    text: "",
                    variant: .largeV3Turbo,
                    detectedLanguage: "en",
                    audioDurationSeconds: 1.2,
                    melMs: 1,
                    encoderMs: 1,
                    decodeMs: 1,
                    totalMs: 3,
                    generatedTokenCount: 5,
                    noSpeechProb: 0.01,
                    step0EOSProb: 0.84,
                    languageConfidence: 0.46,
                    firstTokenLogProb: -0.90,
                    avgLogProb: -0.88,
                    compressionRatio: 1.0,
                    suppressedAsSilenceOrHallucination: true,
                    suppressionReason: "whisper_step0_eos(eos=0.84,lp=-0.88)",
                    suppressedText: "Audible rejected phrase"
                )
            }
        }

        let tempLogURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-suppressed-log-\(UUID().uuidString).log")
        let previousLogURL = SkydiveRuntimeLogger.shared.currentLogFileURL
        SkydiveRuntimeLogger.shared.configure(logFileURL: tempLogURL, enabled: true)
        defer {
            SkydiveRuntimeLogger.shared.configure(logFileURL: previousLogURL, enabled: false)
            try? FileManager.default.removeItem(at: tempLogURL)
        }

        let cfg = WhisperCoreMLANEConfiguration(variant: .largeV3Turbo, modelDirectory: "/tmp/mock-whisper")
        let backend = WhisperCoreMLANEBackend(configuration: cfg, preloadedEngine: MockSuppressedRunner())
        let samples = [Float](repeating: 0.02, count: 19_200)
        await backend.debugProcessPendingUtterance(samples: samples, handler: { _ in })

        let lines = SkydiveRuntimeLogger.shared.recentLines(limit: 40)
        let matching = lines.first {
            $0.contains("[stt.whisper]")
                && $0.contains("suppressed reason=whisper_step0_eos")
                && $0.contains("eos=0.84")
                && $0.contains("text=\"Audible rejected phrase\"")
        }
        XCTAssertNotNil(matching, "Expected suppressed log line to include rejected text and eos; got: \(lines)")
    }

    // MARK: - 3. Pure-Swift Whisper BPE Tokenizer Edge Cases (Multilingual UTF-8 + Language Codes)

    func testWhisperBPETokenizerRoundTripAndMultilingualResolution() throws {
        let tokURL = URL(fileURLWithPath: SkydiveArtifactPaths.resolveModelArtifact(
            modelRelativeSubpath: "whisper-large-v3-ane/tokenizer.json",
            legacyRelativePath: "experiments/models/whisper-large-v3-ane/tokenizer.json"
        ))
        let genURL = URL(fileURLWithPath: SkydiveArtifactPaths.resolveModelArtifact(
            modelRelativeSubpath: "whisper-large-v3-ane/generation_config.json",
            legacyRelativePath: "experiments/models/whisper-large-v3-ane/generation_config.json"
        ))
        guard FileManager.default.fileExists(atPath: tokURL.path) else {
            throw XCTSkip("Local Whisper tokenizer.json not found in default models directory")
        }

        let tokenizer = try WhisperBPETokenizer(tokenizerURL: tokURL, generationConfigURL: genURL)

        // Language resolution: auto -> nil, English & German aliases -> exact Whisper v3 special IDs
        XCTAssertNil(tokenizer.resolveLanguageTokenID("auto"))
        XCTAssertNil(tokenizer.resolveLanguageTokenID(""))
        XCTAssertEqual(tokenizer.resolveLanguageTokenID("en"), 50259)
        XCTAssertEqual(tokenizer.resolveLanguageTokenID("English"), 50259)
        XCTAssertEqual(tokenizer.resolveLanguageTokenID("de"), 50261)
        XCTAssertEqual(tokenizer.resolveLanguageTokenID("German"), 50261)
        XCTAssertEqual(tokenizer.resolveLanguageTokenID("Deutsch"), 50261)

        // Round-trip English technical glossary + German UTF-8 umlauts & Eszett
        let sample = " LLM, LLMs, Qwen3-ASR, Größe, Überprüfung, Straße"
        let ids = tokenizer.encode(sample)
        XCTAssertFalse(ids.isEmpty)
        XCTAssertEqual(tokenizer.decode(ids), sample)

        // Special & timestamp tokens (>= 50257) are stripped during text decode
        let withSpecials = [WhisperBPETokenizer.sotTokenID, 50259, WhisperBPETokenizer.transcribeTokenID] + ids + [WhisperBPETokenizer.eosTokenID, 50365]
        XCTAssertEqual(tokenizer.decode(withSpecials), sample)
        XCTAssertEqual(tokenizer.encode(""), [])
    }

    // MARK: - 4. Backend Error Path Edge Cases

    func testWhisperBackendRejectsEmptyAudioAndInvalidWAV() async {
        let cfg = WhisperCoreMLANEConfiguration(
            variant: .largeV3Turbo,
            modelDirectory: "/nonexistent/whisper-ane"
        )
        let backend = WhisperCoreMLANEBackend(configuration: cfg)

        do {
            _ = try await backend.transcribe(samples: [])
            XCTFail("Expected emptyAudio error")
        } catch let err as WhisperCoreMLANEError {
            XCTAssertEqual(err.localizedDescription, WhisperCoreMLANEError.emptyAudio.localizedDescription)
        } catch {
            XCTFail("Unexpected error: \(error)")
        }

        do {
            _ = try await backend.transcribe(wavData: Data([0x01, 0x02, 0x03]))
            XCTFail("Expected invalidWAVData error")
        } catch let err as WhisperCoreMLANEError {
            XCTAssertEqual(err.localizedDescription, WhisperCoreMLANEError.invalidWAVData.localizedDescription)
        } catch {
            XCTFail("Unexpected error: \(error)")
        }
    }

    // MARK: - 5. Large Glossary Headroom & >=95% Compute-Bound ANE Roofline Gate

    func testLargeUserGlossaryNeverStarvesFocusedTerminalDynamicVocabulary() {
        let largeGlossary = (1...45).map { "CustomAcronym\($0)" }
        let workspace = WorkspaceSnapshot(
            mode: .guidedHotkey,
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "skydive — swift",
                elementRole: "AXTextArea",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            ),
            terminalTabs: [
                TerminalTabSnapshot(
                    windowID: 1,
                    tabIndex: 1,
                    windowTitle: "skydive — swift",
                    customTitle: "Skydive",
                    tty: "/dev/ttys001",
                    processes: ["zsh", "swift"],
                    isBusy: false,
                    isSelected: true,
                    isFrontmost: true,
                    visibleContents: "Compiling WhisperCoreMLANEBackend and UniqueTerminalTokenXYZ"
                ),
            ]
        )
        let extracted = ContextualVocabularyBuilder.extract(
            from: workspace,
            userGlossary: largeGlossary,
            maxTerms: 32
        )
        XCTAssertEqual(extracted.count, 32)
        XCTAssertTrue(extracted.contains("CustomAcronym1"), "Top user glossary terms must remain highest priority")
        XCTAssertTrue(
            extracted.contains("WhisperCoreMLANEBackend") || extracted.contains("UniqueTerminalTokenXYZ"),
            "Large user glossary must reserve headroom for active focused-terminal terms: \(extracted)"
        )
    }

    func testWhisperANEComputeBoundRooflinePasses95PercentGate() throws {
        let reportURL = repoRootURL().appendingPathComponent("Benchmarks/results/whisper_ane_roofline.json")
        guard FileManager.default.fileExists(atPath: reportURL.path) else {
            throw XCTSkip("Benchmarks/results/whisper_ane_roofline.json not found (local-only artifact; generate it with scripts/roofline_whisper_ane.py)")
        }
        let data = try Data(contentsOf: reportURL)
        let root = try XCTUnwrap(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(root["all_95_roofline_gates_passed"] as? Bool, true)

        let analysis = try XCTUnwrap(root["compute_bound_analysis"] as? [String: Any])
        XCTAssertEqual(analysis["strictly_compute_bound"] as? Bool, true)
        let margin = try XCTUnwrap((analysis["encoder_compute_bound_margin_w8a8_x"] as? NSNumber)?.doubleValue)
        XCTAssertGreaterThan(margin, 5.0, "Whisper T=1500 encoder must sit well above the ANE W8A8 compute-bound ridge point")

        let benchmarks = try XCTUnwrap(root["benchmarks"] as? [String: [String: Any]])
        var measurements: [RooflineModeMeasurement] = []
        for (name, b) in benchmarks.sorted(by: { $0.key < $1.key }) {
            let ratio = try XCTUnwrap((b["utilization_ratio"] as? NSNumber)?.doubleValue)
            let cos = try XCTUnwrap((b["cosine_similarity"] as? NSNumber)?.doubleValue)
            let measured = ((b["measured_tops"] ?? b["measured_tflops"]) as? NSNumber)?.doubleValue ?? 0
            let ceiling = ((b["ceiling_tops"] ?? b["ceiling_tflops"]) as? NSNumber)?.doubleValue ?? 1
            XCTAssertEqual(b["is_compute_bound"] as? Bool, true, "\(name) must be compute-bound")
            XCTAssertGreaterThanOrEqual(ratio, 0.95, "\(name) fell below 95% ANE roofline")
            XCTAssertGreaterThanOrEqual(cos, 0.999, "\(name) fell below 0.999 cosine fidelity")
            measurements.append(RooflineModeMeasurement(
                mode: name,
                metricName: "TOPS",
                measuredValue: measured,
                ceilingValue: ceiling,
                utilizationRatio: ratio,
                cosineSimilarity: cos
            ))
        }
        let gate = RooflineGateEvaluator(minUtilizationRatio: 0.95, minCosineSimilarity: 0.999)
        let verdict = gate.evaluate(measurements: measurements)
        XCTAssertTrue(verdict.passed, "Whisper ANE compute-bound roofline gate failed: \(verdict.failures.joined(separator: "; "))")
    }

    // MARK: - 6. WAV-Queue Synchronization & Noise-Floor Feedback

    func testWhisperWAVQueueStaysStrictlySynchronizedAcrossSuppressedAndEmptyUtterances() async throws {
        final class MockWhisperRunner: WhisperANERunnerProtocol, @unchecked Sendable {
            private let lock = NSLock()
            private var outputs: [WhisperANETranscriptionResult]
            private var index = 0

            init(outputs: [WhisperANETranscriptionResult]) {
                self.outputs = outputs
            }

            func transcribe(
                samples: [Float],
                configuration: WhisperCoreMLANEConfiguration
            ) throws -> WhisperANETranscriptionResult {
                lock.lock()
                defer { lock.unlock() }
                let out = outputs[min(index, outputs.count - 1)]
                index += 1
                return out
            }
        }

        func makeResult(text: String, dur: Double, suppressed: String? = nil) -> WhisperANETranscriptionResult {
            WhisperANETranscriptionResult(
                text: text,
                variant: .largeV3Turbo,
                detectedLanguage: "en",
                audioDurationSeconds: dur,
                melMs: 1,
                encoderMs: 1,
                decodeMs: 1,
                totalMs: 3,
                generatedTokenCount: text.isEmpty ? 0 : 4,
                noSpeechProb: suppressed != nil ? 0.0 : 0.01,
                languageConfidence: suppressed != nil ? 0.45 : 0.99,
                firstTokenLogProb: suppressed != nil ? -1.5 : -0.1,
                avgLogProb: suppressed != nil ? -1.1 : -0.1,
                compressionRatio: 1.0,
                suppressedAsSilenceOrHallucination: suppressed != nil,
                suppressionReason: suppressed
            )
        }

        let mock = MockWhisperRunner(outputs: [
            makeResult(text: "First valid utterance", dur: 3.0),
            makeResult(text: "", dur: 2.19, suppressed: "low_speech_confidence_non_speech(lc=0.45)"),
            makeResult(text: "", dur: 1.0),
            makeResult(text: "Second valid utterance", dur: 1.5),
        ])

        let cfg = WhisperCoreMLANEConfiguration(variant: .largeV3Turbo, modelDirectory: "/tmp/mock-whisper")
        let backend = WhisperCoreMLANEBackend(configuration: cfg, preloadedEngine: mock)
        let initialFloor = await backend.debugNoiseFloorEstimate()

        final class Collector: @unchecked Sendable {
            private let lock = NSLock()
            var finals: [String] = []
            func append(_ s: String) {
                lock.lock()
                finals.append(s)
                lock.unlock()
            }
        }
        let collector = Collector()
        let handler: @Sendable (SpeechInputEvent) -> Void = { event in
            if case .finalTranscript(let text) = event {
                collector.append(text)
            }
        }

        let valid1 = [Float](repeating: 0.02, count: 48_000)      // 3.0s
        let noiseClip = [Float](repeating: 0.004, count: 35_040)  // 2.19s (suppressed)
        let emptyClip = [Float](repeating: 0.003, count: 16_000)  // 1.0s (empty)
        let valid2 = [Float](repeating: 0.025, count: 24_000)     // 1.5s

        await backend.debugUseEnergyVAD()
        await backend.debugProcessPendingUtterance(samples: valid1, handler: handler)
        let afterValid1 = await backend.lastCapturedWAVData()
        XCTAssertEqual(afterValid1?.count, 96_044)

        await backend.debugProcessPendingUtterance(samples: noiseClip, handler: handler)
        let afterNoise = await backend.lastCapturedWAVData()
        XCTAssertEqual(afterNoise?.count, 96_044, "Suppressed clip must not overwrite latestWAV")

        await backend.debugProcessPendingUtterance(samples: emptyClip, handler: handler)
        let afterEmpty = await backend.lastCapturedWAVData()
        XCTAssertEqual(afterEmpty?.count, 96_044, "Empty clip must not overwrite latestWAV")

        await backend.debugProcessPendingUtterance(samples: valid2, handler: handler)
        let afterValid2 = await backend.lastCapturedWAVData()
        XCTAssertEqual(afterValid2?.count, 48_044)

        XCTAssertEqual(collector.finals, ["First valid utterance", "Second valid utterance"])

        let rawWav1 = await backend.consumeCapturedWAVData()
        let existentialBackend: any SpeechInputBackend = backend
        let rawWav2 = await existentialBackend.consumeCapturedWAVData()
        let wav1 = try XCTUnwrap(rawWav1)
        let wav2 = try XCTUnwrap(rawWav2)
        let dur1 = try XCTUnwrap(PCM16WAVEncoder.wavDurationSeconds(data: wav1))
        let dur2 = try XCTUnwrap(PCM16WAVEncoder.wavDurationSeconds(data: wav2))
        XCTAssertEqual(dur1, 3.0, accuracy: 0.01, "First consumed WAV must match valid1 (3.0s), never shifted")
        XCTAssertEqual(dur2, 1.5, accuracy: 0.01, "Second consumed WAV (via existential) must match valid2 (1.5s), never suppressed 2.19s noise")

        let afterFloor = await backend.debugNoiseFloorEstimate()
        XCTAssertGreaterThan(afterFloor, initialFloor, "Suppressed non-speech segment must raise adaptive noise floor")
    }

    // MARK: - Option 2 Decoding Primitives, Trie Biasing & Eval Metrics Edge Cases

    func testWhisperDecodingOptionsClampingEdgeCases() {
        let def = WhisperDecodingOptions.default
        XCTAssertEqual(def.beamSize, 1)
        XCTAssertNil(def.confidenceBeamThreshold)
        XCTAssertTrue(def.trieBiasTerms.isEmpty)
        XCTAssertTrue(def.promptTerms.isEmpty)

        let low = WhisperDecodingOptions(
            beamSize: 0,
            confidenceBeamThreshold: -0.7,
            lengthPenalty: -1.5,
            trieBiasTerms: ["V1"],
            trieRootBias: -2.0,
            trieContinuationBias: -0.5,
            trieRootPlausibilityMargin: -3.0,
            trieContinuationPlausibilityMargin: -4.0
        )
        XCTAssertEqual(low.beamSize, 1)
        XCTAssertEqual(low.lengthPenalty, 0.0)
        XCTAssertEqual(low.trieRootBias, 0.0)
        XCTAssertEqual(low.trieContinuationBias, 0.0)
        XCTAssertEqual(low.trieRootPlausibilityMargin, 0.0)
        XCTAssertEqual(low.trieContinuationPlausibilityMargin, 0.0)

        let high = WhisperDecodingOptions(
            beamSize: 99,
            trieRootBias: 20.0,
            trieContinuationBias: 99.0
        )
        XCTAssertEqual(high.beamSize, 6)
        XCTAssertEqual(high.trieRootBias, 8.0)
        XCTAssertEqual(high.trieContinuationBias, 8.0)
    }

    func testWhisperHotwordBiasTrieMultiTokenAndPlausibilityGateEdgeCases() {
        // Empty, whitespace-only, and single-char terms produce an empty trie
        let emptyTrie = WhisperHotwordBiasTrie(terms: ["", "   ", "a", "V"], encode: { _ in [1, 2] })
        XCTAssertTrue(emptyTrie.isEmpty)
        var emptyLogits: [Float] = [0.0, 1.0, 2.0]
        XCTAssertFalse(emptyTrie.applyBias(
            to: &emptyLogits,
            activeNodes: [],
            rootBias: 1.2,
            continuationBias: 2.2,
            rootMargin: 4.0,
            continuationMargin: 5.0
        ))

        // Deterministic synthetic tokenizer mapping:
        // " sum" -> [10], " aggregation" -> [20]
        // "sum aggregation" -> [11, 20]
        // " sum aggregation" -> [10, 20]
        // "Sum aggregation" -> [12, 20]
        // " Sum aggregation" -> [13, 20]
        // Also add overlapping prefix " sum log" -> [10, 30] and " aggregation" -> [20]
        func fakeEncode(_ s: String) -> [Int] {
            switch s {
            case " sum aggregation": return [10, 20]
            case "sum aggregation": return [11, 20]
            case " Sum aggregation": return [13, 20]
            case "Sum aggregation": return [12, 20]
            case " sum log": return [10, 30]
            case "sum log": return [11, 30]
            case " Sum log": return [13, 30]
            case "Sum log": return [12, 30]
            case " aggregation": return [20]
            case "aggregation": return [20]
            case " Aggregation": return [21]
            case "Aggregation": return [21]
            default: return []
            }
        }

        let trie = WhisperHotwordBiasTrie(
            terms: ["sum aggregation", "sum log", "aggregation"],
            encode: fakeEncode
        )
        XCTAssertFalse(trie.isEmpty)

        // 1. Plausibility gate blocks bias when token logit < maxLogit - margin (silence/unrelated speech)
        var gatedLogits = [Float](repeating: -10.0, count: 40)
        gatedLogits[5] = 0.0 // unrelated high-confidence token
        gatedLogits[10] = -4.5 // outside rootMargin=4.0
        let didBiasGated = trie.applyBias(
            to: &gatedLogits,
            activeNodes: [],
            rootBias: 1.2,
            continuationBias: 2.2,
            rootMargin: 4.0,
            continuationMargin: 5.0
        )
        XCTAssertFalse(didBiasGated)
        XCTAssertEqual(gatedLogits[10], -4.5, accuracy: 1e-6)

        // 2. Root bias fires when within rootMargin
        var rootLogits = [Float](repeating: -10.0, count: 40)
        rootLogits[5] = 0.0
        rootLogits[10] = -3.0 // within rootMargin=4.0
        let didBiasRoot = trie.applyBias(
            to: &rootLogits,
            activeNodes: [],
            rootBias: 1.2,
            continuationBias: 2.2,
            rootMargin: 4.0,
            continuationMargin: 5.0
        )
        XCTAssertTrue(didBiasRoot)
        XCTAssertEqual(rootLogits[10], -1.8, accuracy: 1e-5)

        // 3. Advancing on token 10 activates continuation node covering BOTH 20 and 30;
        //    token 20 is also reachable from root -> must receive max(1.2, 2.2) = 2.2, NEVER 3.4!
        let activeAfter10 = trie.advance(activeNodes: [], with: 10)
        XCTAssertEqual(activeAfter10.count, 1)
        // Re-advancing with the same node list deduplicates cleanly
        let activeDupCheck = trie.advance(activeNodes: activeAfter10 + activeAfter10, with: 10)
        XCTAssertEqual(activeDupCheck.count, 1)

        var contLogits = [Float](repeating: -10.0, count: 40)
        contLogits[5] = 0.0
        contLogits[20] = -4.0 // within continuationMargin=5.0 AND rootMargin=4.0
        contLogits[30] = -4.8 // within continuationMargin=5.0 only
        let didBiasCont = trie.applyBias(
            to: &contLogits,
            activeNodes: activeAfter10,
            rootBias: 1.2,
            continuationBias: 2.2,
            rootMargin: 4.0,
            continuationMargin: 5.0
        )
        XCTAssertTrue(didBiasCont)
        XCTAssertEqual(contLogits[20], -1.8, accuracy: 1e-5, "Must apply max bias (2.2), never double-add root+continuation")
        XCTAssertEqual(contLogits[30], -2.6, accuracy: 1e-5)

        // Advancing into leaf token 30 returns empty active list (no dangling leaf nodes)
        let activeAfterLeaf = trie.advance(activeNodes: activeAfter10, with: 30)
        XCTAssertTrue(activeAfterLeaf.isEmpty)
    }

    func testEvalMetricsWordErrorRateAndTermRecallEdgeCases() {
        // WER edge cases
        XCTAssertEqual(EvalMetricsMath.wordErrorRate(predicted: "", expected: ""), 0.0, accuracy: 1e-9)
        XCTAssertEqual(EvalMetricsMath.wordErrorRate(predicted: "hello", expected: ""), 1.0, accuracy: 1e-9)
        XCTAssertEqual(EvalMetricsMath.wordErrorRate(predicted: "", expected: "hello"), 1.0, accuracy: 1e-9)
        XCTAssertEqual(
            EvalMetricsMath.wordErrorRate(predicted: "V1 node, to the bank node to V4!", expected: "v1 node to the bank node to v4"),
            0.0,
            accuracy: 1e-9
        )
        XCTAssertEqual(
            EvalMetricsMath.wordErrorRate(predicted: "The one node", expected: "V1 node"),
            1.0, // 1 insertion ("the") + 1 substitution ("one"->"v1") = 2/2
            accuracy: 1e-9
        )
        XCTAssertEqual(
            EvalMetricsMath.wordErrorRate(predicted: "a b c", expected: "a x c d"),
            0.5, // 1 sub + 1 del = 2/4
            accuracy: 1e-9
        )

        // Term recall edge cases
        let emptyRecall = EvalMetricsMath.termRecall(predicted: "anything", targetTerms: [])
        XCTAssertEqual(emptyRecall.total, 0)
        XCTAssertEqual(emptyRecall.rate, 1.0, accuracy: 1e-9)

        let partial = EvalMetricsMath.termRecall(
            predicted: "It uses a sum aggregation for the live register count.",
            targetTerms: ["sum aggregation", "live register", "V4"]
        )
        XCTAssertEqual(partial.matched, 2)
        XCTAssertEqual(partial.total, 3)
        XCTAssertEqual(partial.rate, 2.0 / 3.0, accuracy: 1e-6)

        // Whole-word boundary: "V1" must NOT match "V10"
        let boundary = EvalMetricsMath.termRecall(predicted: "Check node V10 now", targetTerms: ["V1"])
        XCTAssertEqual(boundary.matched, 0)
        XCTAssertEqual(boundary.rate, 0.0, accuracy: 1e-9)
    }

    func testWhisperBackendForwardsDecodingOptionsToRunner() async throws {
        final class OptionCapturingRunner: WhisperANERunnerProtocol, @unchecked Sendable {
            private let lock = NSLock()
            var capturedOptions: [WhisperDecodingOptions] = []

            func transcribe(
                samples: [Float],
                configuration: WhisperCoreMLANEConfiguration
            ) throws -> WhisperANETranscriptionResult {
                try transcribe(samples: samples, configuration: configuration, decodingOptions: .default)
            }

            func transcribe(
                samples: [Float],
                configuration: WhisperCoreMLANEConfiguration,
                decodingOptions: WhisperDecodingOptions
            ) throws -> WhisperANETranscriptionResult {
                lock.lock()
                capturedOptions.append(decodingOptions)
                lock.unlock()
                return WhisperANETranscriptionResult(
                    text: "ok",
                    variant: configuration.variant,
                    detectedLanguage: "en",
                    audioDurationSeconds: 1.0,
                    melMs: 1,
                    encoderMs: 1,
                    decodeMs: 1,
                    totalMs: 3,
                    generatedTokenCount: 1,
                    noSpeechProb: 0.01,
                    avgLogProb: -0.1,
                    compressionRatio: 1.0
                )
            }
        }

        let runner = OptionCapturingRunner()
        let cfg = WhisperCoreMLANEConfiguration(variant: .largeV3Turbo, modelDirectory: "/tmp/mock-whisper")
        let backend = WhisperCoreMLANEBackend(configuration: cfg, preloadedEngine: runner)
        let samples = [Float](repeating: 0.05, count: 1600)

        _ = try await backend.transcribe(samples: samples)
        let custom = WhisperDecodingOptions(
            beamSize: 4,
            confidenceBeamThreshold: -0.7,
            lengthPenalty: 0.8,
            trieBiasTerms: ["sum aggregation", "V1", "V4"],
            trieRootBias: 1.5,
            trieContinuationBias: 2.5,
            promptTerms: ["socratic-DAG"]
        )
        _ = try await backend.transcribe(samples: samples, decodingOptions: custom)

        XCTAssertEqual(runner.capturedOptions.count, 2)
        XCTAssertEqual(runner.capturedOptions[0], .default)
        XCTAssertEqual(runner.capturedOptions[1], custom)
    }

    func testLiveProcessUtteranceForwardsInitialContextPromptAndTrieBiasTermsAndClearsOnFocusReset() async {
        final class OptionCapturingRunner: WhisperANERunnerProtocol, @unchecked Sendable {
            private let lock = NSLock()
            var capturedOptions: [WhisperDecodingOptions] = []

            func transcribe(
                samples: [Float],
                configuration: WhisperCoreMLANEConfiguration
            ) throws -> WhisperANETranscriptionResult {
                try transcribe(samples: samples, configuration: configuration, decodingOptions: .default)
            }

            func transcribe(
                samples: [Float],
                configuration: WhisperCoreMLANEConfiguration,
                decodingOptions: WhisperDecodingOptions
            ) throws -> WhisperANETranscriptionResult {
                lock.lock()
                capturedOptions.append(decodingOptions)
                lock.unlock()
                return WhisperANETranscriptionResult(
                    text: "sum aggregation",
                    variant: configuration.variant,
                    detectedLanguage: "en",
                    audioDurationSeconds: 1.0,
                    melMs: 1,
                    encoderMs: 1,
                    decodeMs: 1,
                    totalMs: 3,
                    generatedTokenCount: 2,
                    noSpeechProb: 0.01,
                    avgLogProb: -0.1,
                    compressionRatio: 1.0
                )
            }

            func snapshot() -> [WhisperDecodingOptions] {
                lock.lock()
                defer { lock.unlock() }
                return capturedOptions
            }
        }

        let runner = OptionCapturingRunner()
        let cfg = WhisperCoreMLANEConfiguration(variant: .largeV3Turbo, modelDirectory: "/tmp/mock-whisper")
        let backend = WhisperCoreMLANEBackend(configuration: cfg, preloadedEngine: runner)
        let samples = [Float](repeating: 0.05, count: 1600)

        // 1. Default state: context-free greedy with no trie terms
        await backend.debugProcessPendingUtterance(samples: samples) { _ in }

        // 2. Both prose context and keyTerms populated: forwards both + echo guard
        await backend.updateInitialContextPrompt(
            "Working on socratic-DAG.",
            keyTerms: ["sum aggregation", "V1", "V4"]
        )
        await backend.debugProcessPendingUtterance(samples: samples) { _ in }

        // 3. Edge case: whitespace-only prose with non-empty keyTerms still activates trie bias + nil prompt
        await backend.updateInitialContextPrompt("   ", keyTerms: ["V1"])
        await backend.debugProcessPendingUtterance(samples: samples) { _ in }

        // 4. Focus reset clears both prose prompt and trie bias terms back to .default
        await backend.resetTranscriptionForFocusChange()
        await backend.debugProcessPendingUtterance(samples: samples) { _ in }

        let captured = runner.snapshot()
        XCTAssertEqual(captured.count, 4)

        XCTAssertEqual(captured[0], .default)
        XCTAssertNil(captured[0].initialPromptText)
        XCTAssertTrue(captured[0].trieBiasTerms.isEmpty)

        XCTAssertEqual(captured[1].initialPromptText, "Working on socratic-DAG.")
        XCTAssertEqual(captured[1].trieBiasTerms, ["sum aggregation", "V1", "V4"])
        XCTAssertTrue(captured[1].enablePromptEchoGuard)

        XCTAssertNil(captured[2].initialPromptText)
        XCTAssertEqual(captured[2].trieBiasTerms, ["V1"])
        XCTAssertTrue(captured[2].enablePromptEchoGuard)

        XCTAssertEqual(captured[3], .default)
        XCTAssertNil(captured[3].initialPromptText)
        XCTAssertTrue(captured[3].trieBiasTerms.isEmpty)
    }

    func testWhisperV2PrefillChunkPlannerAndMaxPromptTokensEdgeCases() {
        // Empty / invalid inputs
        XCTAssertTrue(WhisperV2PrefillChunkPlanner.planChunks(prefixLength: 0, prefillT: 64).isEmpty)
        XCTAssertTrue(WhisperV2PrefillChunkPlanner.planChunks(prefixLength: -5, prefillT: 64).isEmpty)
        XCTAssertTrue(WhisperV2PrefillChunkPlanner.planChunks(prefixLength: 10, prefillT: 0).isEmpty)

        // Single token (context-free <|sot|>) right-aligned into slot 63
        XCTAssertEqual(
            WhisperV2PrefillChunkPlanner.planChunks(prefixLength: 1, prefillT: 64),
            [WhisperV2PrefillChunkPlanner.PrefillChunk(startIndex: 0, count: 1, padCount: 63)]
        )

        // Exact single full chunk (62 prompt + startofprev + sot = 64)
        XCTAssertEqual(
            WhisperV2PrefillChunkPlanner.planChunks(prefixLength: 64, prefillT: 64),
            [WhisperV2PrefillChunkPlanner.PrefillChunk(startIndex: 0, count: 64, padCount: 0)]
        )

        // Spillover by 1 token (65 = 64 + 1 right-aligned)
        XCTAssertEqual(
            WhisperV2PrefillChunkPlanner.planChunks(prefixLength: 65, prefillT: 64),
            [
                WhisperV2PrefillChunkPlanner.PrefillChunk(startIndex: 0, count: 64, padCount: 0),
                WhisperV2PrefillChunkPlanner.PrefillChunk(startIndex: 64, count: 1, padCount: 63),
            ]
        )

        // Exact 2 full chunks (128 = 64 + 64)
        XCTAssertEqual(
            WhisperV2PrefillChunkPlanner.planChunks(prefixLength: 128, prefillT: 64),
            [
                WhisperV2PrefillChunkPlanner.PrefillChunk(startIndex: 0, count: 64, padCount: 0),
                WhisperV2PrefillChunkPlanner.PrefillChunk(startIndex: 64, count: 64, padCount: 0),
            ]
        )

        // Max V2 Turbo prompt (160 prompt + startofprev + sot = 162 = 64 + 64 + 34)
        let maxV2 = WhisperV2PrefillChunkPlanner.planChunks(prefixLength: 162, prefillT: 64)
        XCTAssertEqual(
            maxV2,
            [
                WhisperV2PrefillChunkPlanner.PrefillChunk(startIndex: 0, count: 64, padCount: 0),
                WhisperV2PrefillChunkPlanner.PrefillChunk(startIndex: 64, count: 64, padCount: 0),
                WhisperV2PrefillChunkPlanner.PrefillChunk(startIndex: 128, count: 34, padCount: 30),
            ]
        )
        XCTAssertEqual(maxV2.reduce(0) { $0 + $1.count }, 162)

        // Configuration maxPromptTokens clamping (0...224, default 60 so startofprev + 60 + sot + lang + transcribe == 64)
        let negCfg = WhisperCoreMLANEConfiguration(modelDirectory: "/tmp/m", maxPromptTokens: -10)
        let defCfg = WhisperCoreMLANEConfiguration(modelDirectory: "/tmp/m")
        let fullCfg = WhisperCoreMLANEConfiguration(modelDirectory: "/tmp/m", maxPromptTokens: 224)
        let highCfg = WhisperCoreMLANEConfiguration(modelDirectory: "/tmp/m", maxPromptTokens: 500)
        XCTAssertEqual(negCfg.maxPromptTokens, 0)
        XCTAssertEqual(defCfg.maxPromptTokens, 60)
        XCTAssertEqual(fullCfg.maxPromptTokens, 224)
        XCTAssertEqual(highCfg.maxPromptTokens, 224)

        // Per-call override clamping (nil or 0...224)
        XCTAssertNil(WhisperDecodingOptions.default.maxPromptTokensOverride)
        XCTAssertEqual(WhisperDecodingOptions(maxPromptTokensOverride: -5).maxPromptTokensOverride, 0)
        XCTAssertEqual(WhisperDecodingOptions(maxPromptTokensOverride: 160).maxPromptTokensOverride, 160)
        XCTAssertEqual(WhisperDecodingOptions(maxPromptTokensOverride: 999).maxPromptTokensOverride, 224)
    }

    func testWhisperSpeculativeVerifierAndTrailingSilenceGateEdgeCases() {
        let eos = WhisperBPETokenizer.eosTokenID

        // 1. evaluateBatch: empty predictions
        let emptyEval = WhisperSpeculativeVerifier.evaluateBatch(draftWindow: [1, 2], targetPredictions: [], eosTokenID: eos)
        XCTAssertTrue(emptyEval.acceptedTokens.isEmpty)
        XCTAssertEqual(emptyEval.matchedDraftCount, 0)
        XCTAssertFalse(emptyEval.hitEOS)

        // 2. evaluateBatch: full match + bonus token
        let allMatch = WhisperSpeculativeVerifier.evaluateBatch(
            draftWindow: [10, 20, 30],
            targetPredictions: [10, 20, 30, 40],
            eosTokenID: eos
        )
        XCTAssertEqual(allMatch.acceptedTokens, [10, 20, 30, 40])
        XCTAssertEqual(allMatch.matchedDraftCount, 3)
        XCTAssertFalse(allMatch.hitEOS)

        // 3. evaluateBatch: mismatch at index 0 returns correction only
        let mismatch0 = WhisperSpeculativeVerifier.evaluateBatch(
            draftWindow: [10, 20, 30],
            targetPredictions: [99, 20, 30, 40],
            eosTokenID: eos
        )
        XCTAssertEqual(mismatch0.acceptedTokens, [99])
        XCTAssertEqual(mismatch0.matchedDraftCount, 0)
        XCTAssertFalse(mismatch0.hitEOS)

        // 4. evaluateBatch: mid-batch mismatch accepts matching prefix + 1 correction
        let mismatchMid = WhisperSpeculativeVerifier.evaluateBatch(
            draftWindow: [10, 20, 30, 40],
            targetPredictions: [10, 20, 77, 40, 50],
            eosTokenID: eos
        )
        XCTAssertEqual(mismatchMid.acceptedTokens, [10, 20, 77])
        XCTAssertEqual(mismatchMid.matchedDraftCount, 2)
        XCTAssertFalse(mismatchMid.hitEOS)

        // 5. evaluateBatch: EOS inside accepted prefix terminates cleanly
        let eosHit = WhisperSpeculativeVerifier.evaluateBatch(
            draftWindow: [10, 20, 30],
            targetPredictions: [10, eos, 30, 40],
            eosTokenID: eos
        )
        XCTAssertEqual(eosHit.acceptedTokens, [10])
        XCTAssertEqual(eosHit.matchedDraftCount, 1)
        XCTAssertTrue(eosHit.hitEOS)

        // 6. evaluateBatch: empty draft window accepts single target token
        let noDraft = WhisperSpeculativeVerifier.evaluateBatch(
            draftWindow: [],
            targetPredictions: [55],
            eosTokenID: eos
        )
        XCTAssertEqual(noDraft.acceptedTokens, [55])
        XCTAssertEqual(noDraft.matchedDraftCount, 0)
        XCTAssertFalse(noDraft.hitEOS)

        // 7. nextDraftWindow: exact continuation + lookahead re-alignment + out-of-range
        let draft = [1, 2, 99, 4, 5, 6, 7]
        let exact = WhisperSpeculativeVerifier.nextDraftWindow(
            draftTokens: draft,
            cursor: 0,
            lastConfirmedToken: nil,
            maxDraftCount: 3
        )
        XCTAssertEqual(exact.alignedCursor, 0)
        XCTAssertEqual(exact.draftWindow, [1, 2, 99])

        let realigned = WhisperSpeculativeVerifier.nextDraftWindow(
            draftTokens: draft,
            cursor: 2,
            lastConfirmedToken: 4, // diverged by 1 token (99 -> target), re-sync after 4
            maxDraftCount: 3
        )
        XCTAssertEqual(realigned.alignedCursor, 4)
        XCTAssertEqual(realigned.draftWindow, [5, 6, 7])

        let pastEnd = WhisperSpeculativeVerifier.nextDraftWindow(
            draftTokens: draft,
            cursor: 99,
            lastConfirmedToken: 7,
            maxDraftCount: 3
        )
        XCTAssertTrue(pastEnd.draftWindow.isEmpty)

        // 8. isTrailingAudioPureSilence boundary cases
        XCTAssertFalse(WhisperSpeculativeVerifier.isTrailingAudioPureSilence(fullSamples: [0, 0], preEncodedSampleCount: 0, maxTrailingRMS: 0.01))
        XCTAssertFalse(WhisperSpeculativeVerifier.isTrailingAudioPureSilence(fullSamples: [0, 0], preEncodedSampleCount: 5, maxTrailingRMS: 0.01))
        XCTAssertTrue(WhisperSpeculativeVerifier.isTrailingAudioPureSilence(fullSamples: [0.5, 0.5], preEncodedSampleCount: 2, maxTrailingRMS: 0.001))
        let quietTail = [Float](repeating: 0.5, count: 100) + [Float](repeating: 0.0008, count: 400)
        XCTAssertTrue(WhisperSpeculativeVerifier.isTrailingAudioPureSilence(fullSamples: quietTail, preEncodedSampleCount: 100, maxTrailingRMS: 0.004))
        let loudTail = [Float](repeating: 0.5, count: 100) + [Float](repeating: 0.05, count: 400)
        XCTAssertFalse(WhisperSpeculativeVerifier.isTrailingAudioPureSilence(fullSamples: loudTail, preEncodedSampleCount: 100, maxTrailingRMS: 0.004))
    }

    func testWhisperComputePreferencePersistenceAndRoutingSplit() {
        let suiteName = "skydive.test.whisperCompute.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        // Default is pure ANE (0% GPU)
        XCTAssertEqual(WhisperComputePreference.loadPersisted(from: defaults), .pureANE)
        XCTAssertEqual(WhisperComputePreference.pureANE.encoderComputeUnits, .cpuAndNeuralEngine)
        XCTAssertEqual(WhisperComputePreference.pureANE.decoderComputeUnits, .cpuAndNeuralEngine)
        XCTAssertFalse(WhisperComputePreference.pureANE.isGPUAccelerated)

        // GPU accelerated routes ONLY encoder to GPU; decoder stays on ANE
        XCTAssertEqual(WhisperComputePreference.gpuAccelerated.encoderComputeUnits, .cpuAndGPU)
        XCTAssertEqual(WhisperComputePreference.gpuAccelerated.decoderComputeUnits, .cpuAndNeuralEngine)
        XCTAssertTrue(WhisperComputePreference.gpuAccelerated.isGPUAccelerated)

        // Persistence round-trip
        WhisperComputePreference.persist(.gpuAccelerated, to: defaults)
        XCTAssertEqual(WhisperComputePreference.loadPersisted(from: defaults), .gpuAccelerated)
        WhisperComputePreference.persist(.pureANE, to: defaults)
        XCTAssertEqual(WhisperComputePreference.loadPersisted(from: defaults), .pureANE)

        // Env override precedence & invalid fallback
        XCTAssertEqual(WhisperComputePreference.resolve(environment: ["SKYDIVE_WHISPER_GPU_ACCEL": "1"], defaultPreference: .pureANE), .gpuAccelerated)
        XCTAssertEqual(WhisperComputePreference.resolve(environment: ["SKYDIVE_WHISPER_GPU_ACCEL": "gpu"], defaultPreference: .pureANE), .gpuAccelerated)
        XCTAssertEqual(WhisperComputePreference.resolve(environment: ["SKYDIVE_WHISPER_GPU_ACCEL": "0"], defaultPreference: .gpuAccelerated), .pureANE)
        XCTAssertEqual(WhisperComputePreference.resolve(environment: ["SKYDIVE_WHISPER_GPU_ACCEL": "ane"], defaultPreference: .gpuAccelerated), .pureANE)
        XCTAssertEqual(WhisperComputePreference.resolve(environment: ["SKYDIVE_WHISPER_GPU_ACCEL": "bogus"], defaultPreference: .gpuAccelerated), .gpuAccelerated)
        XCTAssertEqual(WhisperComputePreference.resolve(environment: [:], defaultPreference: .pureANE), .pureANE)
    }

    func testLegacyWhisperV1DisabledByDefault() throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appendingPathComponent("skydive-v1-check-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        for dirName in ["MelSpectrogram.mlmodelc", "AudioEncoder.mlmodelc", "TextDecoder.mlmodelc"] {
            try fm.createDirectory(at: tmp.appendingPathComponent(dirName), withIntermediateDirectories: true)
        }
        try Data("{}".utf8).write(to: tmp.appendingPathComponent("tokenizer.json"))

        let defaultCfg = WhisperCoreMLANEConfiguration(variant: .largeV3Turbo, modelDirectory: tmp.path)
        XCTAssertTrue(defaultCfg.hasLegacyV1Artifacts)
        XCTAssertFalse(defaultCfg.hasV2ComputeBoundArtifacts)
        XCTAssertFalse(defaultCfg.hasRequiredArtifacts, "Legacy V1 must be disabled by default")

        let optInCfg = WhisperCoreMLANEConfiguration(variant: .largeV3Turbo, modelDirectory: tmp.path, allowLegacyV1: true)
        XCTAssertTrue(optInCfg.hasRequiredArtifacts, "Explicit opt-in allows V1")

        let envDisabled = WhisperCoreMLANEConfiguration.fromEnvironment(["SKYDIVE_WHISPER_ANE_DIR": tmp.path])
        XCTAssertNil(envDisabled)
        let envOptIn = WhisperCoreMLANEConfiguration.fromEnvironment([
            "SKYDIVE_WHISPER_ANE_DIR": tmp.path,
            "SKYDIVE_ALLOW_LEGACY_WHISPER_V1": "1",
        ])
        XCTAssertNotNil(envOptIn)
    }

    func testWhisperSpeculativePairDefaultRoutingAndFocusReset() async throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appendingPathComponent("skydive-spec-pair-\(UUID().uuidString)", isDirectory: true)
        let turboDir = tmp.appendingPathComponent("whisper-large-v3-turbo-ane", isDirectory: true)
        let largeDir = tmp.appendingPathComponent("whisper-large-v3-ane", isDirectory: true)
        try fm.createDirectory(at: turboDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: largeDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        func touchV2(_ dir: URL, splitEncoder: Bool) throws {
            let dirs = splitEncoder
                ? ["MelSpectrogram.mlmodelc", "AudioEncoder.mlmodelc", "CrossKVProjector_v2.mlmodelc", "TextDecoder_v2.mlmodelc"]
                : ["MelSpectrogram.mlmodelc", "AudioEncoder_v2.mlmodelc", "TextDecoder_v2.mlmodelc"]
            for d in dirs {
                try fm.createDirectory(at: dir.appendingPathComponent(d), withIntermediateDirectories: true)
            }
            for f in ["decoder_token_embeddings.bin", "decoder_pos_embeddings.bin", "v2_config.json", "tokenizer.json"] {
                try Data("{}".utf8).write(to: dir.appendingPathComponent(f))
            }
        }
        try touchV2(turboDir, splitEncoder: true)
        try touchV2(largeDir, splitEncoder: false)

        let env = [
            "SKYDIVE_MODELS_DIR": tmp.path,
            "SKYDIVE_REPO_ROOT": tmp.appendingPathComponent("no-repo").path,
        ]
        // Default selects WhisperSpeculativePairBackend with requested compute preference
        let defaultBackend = SpeechInputBackendFactory.makeDefault(environment: env, computePreference: .gpuAccelerated)
        guard let specBackend = defaultBackend as? WhisperSpeculativePairBackend else {
            return XCTFail("Expected WhisperSpeculativePairBackend as default, got \(type(of: defaultBackend))")
        }
        let specCfg = specBackend.configuration
        XCTAssertEqual(specCfg.computePreference, .gpuAccelerated)
        XCTAssertEqual(specCfg.drafter.computePreference, .gpuAccelerated)
        XCTAssertEqual(specCfg.verifier.computePreference, .gpuAccelerated)
        XCTAssertEqual(specBackend.offlineModelFamily, "whisper")
        XCTAssertTrue(specBackend.backendName.contains("GPU Enc + ANE Dec"))

        let status = SpeechInputBackendFactory.checkDefaultStatus(environment: env, computePreference: .pureANE)
        XCTAssertTrue(status.isAvailable)
        XCTAssertTrue(status.name.contains("Pure ANE"))

        // Explicit engine overrides disable pair routing
        XCTAssertNil(WhisperSpeculativePairConfiguration.fromEnvironment([
            "SKYDIVE_MODELS_DIR": tmp.path,
            "SKYDIVE_REPO_ROOT": tmp.appendingPathComponent("no-repo").path,
            "SKYDIVE_STT_ENGINE": "whisper_turbo_ane",
        ]))
        XCTAssertNil(WhisperSpeculativePairConfiguration.fromEnvironment([
            "SKYDIVE_MODELS_DIR": tmp.path,
            "SKYDIVE_REPO_ROOT": tmp.appendingPathComponent("no-repo").path,
            "SKYDIVE_STT_ENGINE": "whisper_large_v3_ane",
        ]))
        XCTAssertNil(WhisperSpeculativePairConfiguration.fromEnvironment([
            "SKYDIVE_MODELS_DIR": tmp.path,
            "SKYDIVE_REPO_ROOT": tmp.appendingPathComponent("no-repo").path,
            "SKYDIVE_WHISPER_ANE_DIR": largeDir.path,
        ]))

        // Missing verifier falls back to single Turbo V2 backend
        try fm.removeItem(at: largeDir)
        let fallbackBackend = SpeechInputBackendFactory.makeDefault(environment: env, computePreference: .pureANE)
        XCTAssertTrue(fallbackBackend is WhisperCoreMLANEBackend)

        // Focus reset and discardBufferedVoice clear hangover cleanly
        let drafterEngine = StubPairWhisperRunner(outputText: "draft")
        let verifierEngine = StubPairWhisperRunner(outputText: "verified")
        let pairCfg = WhisperSpeculativePairConfiguration(
            drafter: WhisperCoreMLANEConfiguration(variant: .largeV3Turbo, modelDirectory: turboDir.path),
            verifier: WhisperCoreMLANEConfiguration(variant: .largeV3, modelDirectory: largeDir.path)
        )
        let pair = WhisperSpeculativePairBackend(
            configuration: pairCfg,
            drafter: WhisperCoreMLANEBackend(configuration: pairCfg.drafter, preloadedEngine: drafterEngine),
            verifier: WhisperCoreMLANEBackend(configuration: pairCfg.verifier, preloadedEngine: verifierEngine)
        )
        await pair.updateInitialContextPrompt("Using Metal", keyTerms: ["CoreML"])
        await pair.resetTranscriptionForFocusChange()
        let hasHangover = await pair.debugHasInFlightHangoverTask()
        XCTAssertFalse(hasHangover)

        // Synthetic utterance flows through verifier cleanly
        let collected = LockedTranscripts()
        let speech = [Float](repeating: 0.05, count: 8_000)
        await pair.debugProcessUtterance(samples: speech, handler: { event in
            if case .finalTranscript(let text) = event {
                collected.append(text)
            }
        })
        XCTAssertEqual(collected.values, ["verified"])
    }

    func testWhisperSpeculativePairFallbackDraftsLongHangoverMissAndSkipsShortUtterances() async throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appendingPathComponent("skydive-spec-fallback-\(UUID().uuidString)", isDirectory: true)
        let turboDir = tmp.appendingPathComponent("whisper-large-v3-turbo-ane", isDirectory: true)
        let largeDir = tmp.appendingPathComponent("whisper-large-v3-ane", isDirectory: true)
        try fm.createDirectory(at: turboDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: largeDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        let drafterEngine = StubPairWhisperRunner(outputText: "draft", outputTokenIDs: [101, 102, 103])
        let verifierEngine = StubPairWhisperRunner(outputText: "verified", outputTokenIDs: [101, 102, 103])
        let pairCfg = WhisperSpeculativePairConfiguration(
            drafter: WhisperCoreMLANEConfiguration(variant: .largeV3Turbo, modelDirectory: turboDir.path),
            verifier: WhisperCoreMLANEConfiguration(variant: .largeV3, modelDirectory: largeDir.path)
        )
        let pair = WhisperSpeculativePairBackend(
            configuration: pairCfg,
            drafter: WhisperCoreMLANEBackend(configuration: pairCfg.drafter, preloadedEngine: drafterEngine),
            verifier: WhisperCoreMLANEBackend(configuration: pairCfg.verifier, preloadedEngine: verifierEngine)
        )

        // Default hangover silence threshold is lowered to 0.15s for greater overlap.
        XCTAssertEqual(pairCfg.minHangoverSilenceSeconds, 0.15, accuracy: 1e-6)

        // 1. Long utterance (2.0s = 32_000 samples) with hangover miss triggers fallback Turbo draft.
        let longSpeech = [Float](repeating: 0.05, count: 32_000)
        let longCollected = LockedTranscripts()
        await pair.debugProcessUtterance(
            samples: longSpeech,
            hangoverResult: nil,
            completionReason: .maxDuration,
            handler: { event in
                if case .finalTranscript(let text) = event { longCollected.append(text) }
            }
        )
        XCTAssertEqual(longCollected.values, ["verified"])
        XCTAssertEqual(drafterEngine.transcribeCalls, 1)
        XCTAssertEqual(verifierEngine.recordedDraftTokens.last, [101, 102, 103])

        // 2. Short utterance (0.5s = 8_000 samples) with hangover miss skips fallback Turbo draft.
        let shortSpeech = [Float](repeating: 0.05, count: 8_000)
        let shortCollected = LockedTranscripts()
        await pair.debugProcessUtterance(
            samples: shortSpeech,
            hangoverResult: nil,
            completionReason: .hangover,
            handler: { event in
                if case .finalTranscript(let text) = event { shortCollected.append(text) }
            }
        )
        XCTAssertEqual(shortCollected.values, ["verified"])
        XCTAssertEqual(drafterEngine.transcribeCalls, 1, "Short utterances (< 1.5s) must skip fallback Turbo draft")
        XCTAssertEqual(verifierEngine.recordedDraftTokens.last, [])
    }

    func testPromptSentenceBoundaryTruncationAndPrefixEchoGuardEdgeCases() throws {
        // 1. Prefix-fragment echo guard edge cases
        let prompt = "Path A now uses p50 and p80 over a 0.40s trailing window."
        XCTAssertTrue(
            WhisperHallucinationGuard.isLikelyPromptEcho(
                transcript: "uses p50. Well, the second sentence didn't actually work.",
                promptText: prompt
            ),
            "Leading prompt fragment followed by actual speech must be caught as prompt echo"
        )
        XCTAssertFalse(
            WhisperHallucinationGuard.isLikelyPromptEcho(
                transcript: "We should check p50 latency soon. That sounds good.",
                promptText: prompt
            ),
            "Normal speech sharing a single technical term must NOT trigger echo guard"
        )
        XCTAssertFalse(
            WhisperHallucinationGuard.isLikelyPromptEcho(
                transcript: "Can we check p50 latency?",
                promptText: prompt
            )
        )
        XCTAssertFalse(
            WhisperHallucinationGuard.isLikelyPromptEcho(
                transcript: "It is. Really.",
                promptText: "It is a test window."
            ),
            "Pure stopword leading fragment must NOT trigger echo guard"
        )

        // 2. Sentence/word boundary truncation and terminal punctuation (when tokenizer.json exists)
        let tokURL = URL(fileURLWithPath: SkydiveArtifactPaths.resolveModelArtifact(
            modelRelativeSubpath: "whisper-large-v3-turbo-ane/tokenizer.json",
            legacyRelativePath: "experiments/models/whisper-large-v3-turbo-ane/tokenizer.json"
        ))
        guard FileManager.default.fileExists(atPath: tokURL.path) else { return }
        let tokenizer = try WhisperBPETokenizer(tokenizerURL: tokURL)

        // maxTokens == 0 yields empty prompt
        let empty = WhisperBeamScoring.resolvePromptTextAndIDs(
            options: WhisperDecodingOptions(initialPromptText: "Working on CoreML"),
            tokenizer: tokenizer,
            maxTokens: 0
        )
        XCTAssertEqual(empty.text, "")
        XCTAssertTrue(empty.tokenIDs.isEmpty)

        // Unterminated prose gets terminal period
        let short = WhisperBeamScoring.resolvePromptTextAndIDs(
            options: WhisperDecodingOptions(initialPromptText: "Working on Whisper V2, CoreML:"),
            tokenizer: tokenizer,
            maxTokens: 60
        )
        XCTAssertTrue(short.text.hasSuffix("."), "Expected terminal period, got '\(short.text)'")
        XCTAssertFalse(short.text.contains(":."), "Dangling colon should be stripped before period")
        XCTAssertLessThanOrEqual(short.tokenIDs.count, 60)

        // Term list gets terminal period
        let terms = WhisperBeamScoring.resolvePromptTextAndIDs(
            options: WhisperDecodingOptions(promptTerms: ["Skydive", "CoreML", "MLState"]),
            tokenizer: tokenizer,
            maxTokens: 60
        )
        XCTAssertTrue(terms.text.hasSuffix("."))

        // Long multi-sentence prompt truncates cleanly at sentence/word boundary within maxTokens
        let longProse = "We are optimizing Skydive voice dictation on Apple Neural Engine with Whisper Large V3. "
            + "Path A now uses p50 and p80 percentile tracking over a 0.40s trailing window and avoids mid-sentence truncation completely."
        let truncated = WhisperBeamScoring.resolvePromptTextAndIDs(
            options: WhisperDecodingOptions(initialPromptText: longProse),
            tokenizer: tokenizer,
            maxTokens: 24
        )
        XCTAssertTrue(truncated.text.hasSuffix("."), "Truncated prompt must end cleanly with period: '\(truncated.text)'")
        XCTAssertLessThanOrEqual(truncated.tokenIDs.count, 24)
        XCTAssertTrue(truncated.text.contains("Whisper Large V3."))
    }

    func testIsTrailingAudioPureSilenceFrameWiseAndBoundaryEdgeCases() {
        let rate = 16_000.0
        let preSamples = 1_600

        // 1. Boundary conditions
        XCTAssertFalse(WhisperSpeculativeVerifier.isTrailingAudioPureSilence(fullSamples: [], preEncodedSampleCount: 0, maxTrailingRMS: 0.01))
        XCTAssertFalse(WhisperSpeculativeVerifier.isTrailingAudioPureSilence(fullSamples: [Float](repeating: 0, count: 100), preEncodedSampleCount: 0, maxTrailingRMS: 0.01))
        XCTAssertFalse(WhisperSpeculativeVerifier.isTrailingAudioPureSilence(fullSamples: [Float](repeating: 0, count: 100), preEncodedSampleCount: 101, maxTrailingRMS: 0.01))
        XCTAssertTrue(WhisperSpeculativeVerifier.isTrailingAudioPureSilence(fullSamples: [Float](repeating: 0.1, count: 100), preEncodedSampleCount: 100, maxTrailingRMS: 0.0))

        // 2. Pure silence tail returns true
        let pureSilence = [Float](repeating: 0.05, count: preSamples) + [Float](repeating: 0.001, count: Int(rate * 0.6))
        XCTAssertTrue(WhisperSpeculativeVerifier.isTrailingAudioPureSilence(
            fullSamples: pureSilence,
            preEncodedSampleCount: preSamples,
            maxTrailingRMS: 0.005,
            sampleRate: rate
        ))

        // 3. Negative threshold rejects any non-zero tail
        XCTAssertFalse(WhisperSpeculativeVerifier.isTrailingAudioPureSilence(
            fullSamples: pureSilence,
            preEncodedSampleCount: preSamples,
            maxTrailingRMS: -0.01,
            sampleRate: rate
        ))

        // 4. CRITICAL DEFECT #2 REGRESSION: short 60 ms speech burst diluted inside 540 ms silence.
        // Whole-tail mean RMS is ~0.0047 (< 0.006), BUT the 60 ms burst frames have RMS 0.015 (> 0.006).
        // Frame-wise check MUST return false so speculative pre-encode never drops late trailing words.
        var dilutedTail = [Float](repeating: 0.0005, count: Int(rate * 0.54))
        dilutedTail.append(contentsOf: [Float](repeating: 0.015, count: Int(rate * 0.06)))
        let combined = [Float](repeating: 0.05, count: preSamples) + dilutedTail
        let wholeTailRMS = HysteresisVAD.computeRMS(dilutedTail)
        XCTAssertLessThan(wholeTailRMS, 0.006, "Precondition: whole-tail mean RMS must fall below threshold")
        XCTAssertFalse(WhisperSpeculativeVerifier.isTrailingAudioPureSilence(
            fullSamples: combined,
            preEncodedSampleCount: preSamples,
            maxTrailingRMS: 0.006,
            sampleRate: rate
        ), "Frame-wise tail check must reject a late 60 ms word diluted inside longer silence")
    }
}

private final class StubPairWhisperRunner: WhisperANERunnerProtocol, @unchecked Sendable {
    let outputText: String
    let outputTokenIDs: [Int]
    private let lock = NSLock()
    private var _transcribeCalls = 0
    private var _recordedDraftTokens: [[Int]] = []

    var transcribeCalls: Int {
        lock.lock(); defer { lock.unlock() }; return _transcribeCalls
    }
    var recordedDraftTokens: [[Int]] {
        lock.lock(); defer { lock.unlock() }; return _recordedDraftTokens
    }

    init(outputText: String, outputTokenIDs: [Int] = []) {
        self.outputText = outputText
        self.outputTokenIDs = outputTokenIDs
    }

    func preEncode(samples: [Float]) throws -> PreEncodedWhisperChunk? { nil }

    func transcribe(samples: [Float], configuration: WhisperCoreMLANEConfiguration) throws -> WhisperANETranscriptionResult {
        try transcribe(samples: samples, configuration: configuration, decodingOptions: .default)
    }

    func transcribe(samples: [Float], configuration: WhisperCoreMLANEConfiguration, decodingOptions: WhisperDecodingOptions) throws -> WhisperANETranscriptionResult {
        lock.lock()
        _transcribeCalls += 1
        lock.unlock()
        return makeResult(samples: samples, configuration: configuration)
    }

    func transcribeWithHints(
        samples: [Float],
        configuration: WhisperCoreMLANEConfiguration,
        decodingOptions: WhisperDecodingOptions,
        preEncoded: PreEncodedWhisperChunk?,
        draftSpeechTokens: [Int]
    ) throws -> WhisperANETranscriptionResult {
        lock.lock()
        _transcribeCalls += 1
        _recordedDraftTokens.append(draftSpeechTokens)
        lock.unlock()
        return makeResult(samples: samples, configuration: configuration)
    }

    private func makeResult(samples: [Float], configuration: WhisperCoreMLANEConfiguration) -> WhisperANETranscriptionResult {
        WhisperANETranscriptionResult(
            text: outputText,
            variant: configuration.variant,
            detectedLanguage: "en",
            audioDurationSeconds: Double(samples.count) / 16_000.0,
            melMs: 0,
            encoderMs: 0,
            decodeMs: 0,
            totalMs: 1,
            generatedTokenCount: max(1, outputTokenIDs.count),
            noSpeechProb: 0.01,
            firstTokenLogProb: -0.1,
            minTokenLogProb: -0.1,
            avgLogProb: -0.1,
            compressionRatio: 1.0,
            suppressedAsSilenceOrHallucination: false,
            suppressionReason: nil,
            usedBeamRescore: false,
            generatedTokenIDs: outputTokenIDs
        )
    }
}

private final class LockedTranscripts: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [String] = []
    func append(_ value: String) {
        lock.lock(); storage.append(value); lock.unlock()
    }
    var values: [String] {
        lock.lock(); defer { lock.unlock() }; return storage
    }
}
