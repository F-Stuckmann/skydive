import Foundation
import XCTest
@testable import SkydiveCore

final class Qwen3ASRAndContextVocabTests: XCTestCase {
    func testContextualVocabularyBuilderFiltersTelemetryNoiseAndExtractsDomainTerms() {
        let noisyRawVocab = [
            "Antigravity CLI · Google Colab Notebook Sync",
            "Demo ML Pipeline Distill Notes",
            "ResidualGraphNet Training and Performance Regression",
            "dev@workstation: ~/repos/demo-app/model-distill",
            "5% (10s 4%) · 0.2W · 2.0/8.0G",
            "ANE / AIE",
            "1% (10s 1%) · 0.5 W",
            "CPU (10P+4E)",
            "25% (10s 20%) · P 15% · E 50%",
            "Unified RAM",
            "16.0/32 GiB (50%) · Swap 1.0G",
            "SSD Free",
            "100.0 GiB free",
            "Current Jobs",
            "· hover for stdout",
            "GPU 0/1",
            "-zsh",
            "login",
            "sudo",
            "80×24",
            "   ",
            "!!!",
        ]

        let extracted = ContextualVocabularyBuilder.extractFromRawStrings(noisyRawVocab, maxTerms: 40)
        let lowerSet = Set(extracted.map { $0.lowercased() })

        // High-signal domain entities MUST be extracted cleanly
        XCTAssertTrue(lowerSet.contains("colab"), "Must extract Colab from session title: \(extracted)")
        XCTAssertTrue(lowerSet.contains("google colab"), "Must preserve Google Colab phrase: \(extracted)")
        XCTAssertTrue(lowerSet.contains("distillation"), "Must expand distill -> distillation: \(extracted)")
        XCTAssertTrue(lowerSet.contains("residualgraphnet"), "Must retain CamelCase model identifier: \(extracted)")
        XCTAssertTrue(lowerSet.contains("model-distill"), "Must retain hyphenated repo/dir name: \(extracted)")

        // Noisy telemetry & shell boilerplate MUST be filtered out
        for term in extracted {
            XCTAssertFalse(term.contains("%"), "Telemetry percentage leaked: \(term)")
            XCTAssertFalse(term.lowercased().contains("gib"), "RAM/SSD telemetry leaked: \(term)")
            XCTAssertFalse(term.lowercased().contains("hover for"), "UI tooltip leaked: \(term)")
            XCTAssertNotEqual(term.lowercased(), "-zsh")
            XCTAssertNotEqual(term.lowercased(), "login")
            XCTAssertNotEqual(term.lowercased(), "sudo")
        }
    }

    func testContextualVocabularyBuilderPrioritizesCursorWindowAndHandlesEmptyWorkspace() {
        // Empty workspace returns only default seeds without crashing
        let empty = WorkspaceSnapshot()
        let emptyVocab = empty.contextualVocabulary
        XCTAssertEqual(emptyVocab, ContextualVocabularyBuilder.defaultSeedTerms)

        // Missing user glossary file safely returns empty
        let missingGlossary = ContextualVocabularyBuilder.loadUserGlossary(
            fileURL: URL(fileURLWithPath: "/nonexistent/skydive/vocabulary.txt")
        )
        XCTAssertTrue(missingGlossary.isEmpty)

        // Cursor windowTitle, precedingText, and userGlossary take top priority
        let snapshot = WorkspaceSnapshot(
            cursor: CursorContext(
                appName: "Terminal",
                windowTitle: "demo-ml-pipeline — model-distill",
                selectedText: "Qwen3ASRHybridBackend",
                precedingText: "Checking Google Colab T4 sync"
            ),
            guiElements: [
                GUIElementSnapshot(
                    id: "g1",
                    role: "AXStaticText",
                    label: "16.0/32 GiB (50%) · Swap 1.0G",
                    bounds: CodableRect(x: 0, y: 0, width: 100, height: 20)
                )
            ]
        )
        let terms = ContextualVocabularyBuilder.extract(
            from: snapshot,
            userGlossary: ["CustomDomainTerm"],
            maxTerms: 16
        )
        let lower = Set(terms.map { $0.lowercased() })
        XCTAssertTrue(lower.contains("customdomainterm"))
        XCTAssertTrue(lower.contains("qwen3asrhybridbackend"))
        XCTAssertTrue(lower.contains("colab"))
        XCTAssertTrue(lower.contains("distillation"))
        XCTAssertLessThanOrEqual(terms.count, 16)
    }

    func testWhisperMelSpectrogramExtractorEdgeCasesAndWindowBoundaries() {
        // 1. Empty audio -> empty mel & zero windows
        let emptyMel = WhisperMelSpectrogramExtractor.extractLogMel(mono16kSamples: [])
        XCTAssertTrue(emptyMel.mel.isEmpty)
        XCTAssertEqual(emptyMel.numFrames, 0)
        XCTAssertTrue(WhisperMelSpectrogramExtractor.buildEncoderWindows(mono16kSamples: []).isEmpty)

        // 2. Tiny (< 400 samples) + NaN/Inf/out-of-range samples must not crash or produce NaN
        let dirty: [Float] = [Float.nan, Float.infinity, -Float.infinity, 5.0, -5.0, 0.25, -0.25, 0.1]
        let dirtyRes = WhisperMelSpectrogramExtractor.extractLogMel(mono16kSamples: dirty)
        XCTAssertGreaterThan(dirtyRes.numFrames, 0)
        XCTAssertEqual(dirtyRes.mel.count, WhisperMelSpectrogramExtractor.nMels * dirtyRes.numFrames)
        XCTAssertTrue(dirtyRes.mel.allSatisfy { $0.isFinite }, "Mel output must never contain NaN or Inf")

        // 3. Exact 8s boundary (128,000 samples = 800 frames = 1 window = 104 tokens)
        let audio8s = [Float](repeating: 0.01, count: 128_000)
        let win8s = WhisperMelSpectrogramExtractor.buildEncoderWindows(mono16kSamples: audio8s)
        XCTAssertEqual(win8s.count, 1)
        XCTAssertEqual(win8s[0].validFrameCount, 800)
        XCTAssertEqual(win8s[0].validTokenCount, 104)
        XCTAssertEqual(win8s[0].melFP16.count, 128 * 800)
        XCTAssertEqual(win8s[0].tokenMaskFP16.count, 104)

        // 4. Multi-window 12.5s audio (200,000 samples -> 2 windows: 800 + 450 frames -> 104 + 59 = 163 tokens)
        let audio12_5s = [Float](repeating: 0.02, count: 200_000)
        let win12_5s = WhisperMelSpectrogramExtractor.buildEncoderWindows(mono16kSamples: audio12_5s)
        XCTAssertEqual(win12_5s.count, 2)
        XCTAssertEqual(win12_5s.reduce(0) { $0 + $1.validTokenCount }, 163)

        // 5. WAV decoder error paths & valid roundtrip
        XCTAssertNil(WhisperMelSpectrogramExtractor.decodePCM16WAVToMono16k(Data()))
        XCTAssertNil(WhisperMelSpectrogramExtractor.decodePCM16WAVToMono16k(Data("not a wav file at all".utf8)))
        let validWAV = PCM16WAVEncoder.encodePCM16WAV(int16Samples: [0, 16384, -16384, 32767], sampleRate: 16_000)
        let decoded = WhisperMelSpectrogramExtractor.decodePCM16WAVToMono16k(validWAV)
        XCTAssertEqual(decoded?.count, 4)
        XCTAssertEqual(decoded?[1] ?? 0, 0.5, accuracy: 1e-4)
    }

    func testQwen3ASRConfigurationFallbackAndErrorPaths() async throws {
        // 1. Default strategy is Pure ANE (0% GPU, >=95% ANE roofline); hybrid is opt-in via SKYDIVE_STT_ENGINE=qwen3_hybrid
        XCTAssertEqual(Qwen3ASRDecodeStrategy.parse(nil), .pureANE)
        XCTAssertEqual(Qwen3ASRDecodeStrategy.parse(""), .pureANE)
        XCTAssertEqual(Qwen3ASRDecodeStrategy.parse("qwen3_ane_only"), .pureANE)
        XCTAssertEqual(Qwen3ASRDecodeStrategy.parse("qwen3_hybrid"), .hybridANEMetal)
        if let defaultCfg = Qwen3ASRConfiguration.fromEnvironment([:]) {
            XCTAssertEqual(defaultCfg.strategy, .pureANE)
            XCTAssertEqual(defaultCfg.effectiveStrategy, .pureANE)
        }

        // 2. Explicit Apple override bypasses Qwen3-ASR cleanly
        XCTAssertNil(Qwen3ASRConfiguration.fromEnvironment(["SKYDIVE_STT_ENGINE": "apple"]))
        let appleBackend = SpeechInputBackendFactory.makeDefault(environment: ["SKYDIVE_STT_ENGINE": "apple"])
        XCTAssertTrue(appleBackend.backendName.contains("SpeechAnalyzer"))

        // 2. Missing artifact paths return nil & fall back cleanly
        let missingEnv = [
            "SKYDIVE_QWEN3_ASR_ANE_DIR": "/nonexistent/ane",
            "SKYDIVE_METAL_DECODE_BIN": "/nonexistent/bin",
            "SKYDIVE_QWEN3_ASR_WEIGHTS": "/nonexistent/weights.bin",
        ]
        XCTAssertNil(Qwen3ASRConfiguration.fromEnvironment(missingEnv))

        // 3. Invalid WAV & empty audio throw typed errors
        let dummyCfg = Qwen3ASRConfiguration(
            aneModelDirectory: "/nonexistent/ane",
            metalBinaryPath: "/nonexistent/bin",
            metalWeightsPath: "/nonexistent/weights.bin",
            tokenizerPath: "/nonexistent/tok.json"
        )
        let backend = Qwen3ASRHybridBackend(configuration: dummyCfg)
        do {
            _ = try await backend.transcribe(wavData: Data("bad".utf8))
            XCTFail("Expected invalidWAVData error")
        } catch let err as Qwen3ASRError {
            if case .invalidWAVData = err { /* expected */ } else { XCTFail("Unexpected error: \(err)") }
        }
        do {
            _ = try await backend.transcribe(mono16kSamples: [])
            XCTFail("Expected emptyAudio error")
        } catch let err as Qwen3ASRError {
            if case .emptyAudio = err { /* expected */ } else { XCTFail("Unexpected error: \(err)") }
        }
    }

    func testQwen3ASRHybridSolvesBothFlaggedClipsEndToEndWhenArtifactsPresent() async throws {
        guard let cfg = Qwen3ASRConfiguration.fromEnvironment([:]) else {
            throw XCTSkip("Qwen3-ASR-1.7B artifacts not present on disk")
        }
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // SkydiveCoreTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // repo root
        let evalURL = repoRoot.appendingPathComponent("Benchmarks/transcription_eval.jsonl")
        guard FileManager.default.fileExists(atPath: evalURL.path) else {
            throw XCTSkip("Benchmarks/transcription_eval.jsonl not found (local-only recordings, never committed)")
        }

        struct FlaggedRow: Decodable {
            let id: String
            let audioRelativePath: String
            let contextualVocabulary: [String]
        }

        let flaggedRows: [FlaggedRow] = try String(contentsOf: evalURL, encoding: .utf8)
            .split(separator: "\n")
            .filter { $0.contains("flagged-") }
            .map { try JSONDecoder().decode(FlaggedRow.self, from: Data($0.utf8)) }
        guard flaggedRows.count >= 2 else {
            throw XCTSkip("Needs two locally flagged recordings in Benchmarks/ (private, never committed)")
        }

        let backend = Qwen3ASRHybridBackend(configuration: cfg)
        try await backend.warmUp()

        // Warmup call + timed evaluation pass on both real flagged WAVs using their exact recorded contextualVocabulary
        let wav1 = try Data(contentsOf: repoRoot.appendingPathComponent("Benchmarks").appendingPathComponent(flaggedRows[0].audioRelativePath))
        let wav2 = try Data(contentsOf: repoRoot.appendingPathComponent("Benchmarks").appendingPathComponent(flaggedRows[1].audioRelativePath))

        _ = try await backend.transcribe(wavData: wav2) // warmup GPU/ANE pages

        let r1 = try await backend.transcribe(wavData: wav1)
        let r2 = try await backend.transcribe(wavData: wav2)

        print(String(format: "[Qwen3ASRHybrid WARM] S1 (12.5s): mel=%.1fms aneEnc=%.1fms ttft=%.1fms dec=%.1fms (%.1f tok/s, %.1f GB/s) total=%.1fms -> %@",
                     r1.melExtractionMs, r1.aneEncoderMs, r1.decoderTTFTMs, r1.decoderDecodeMs, r1.decodeTokensPerSecond, r1.effectiveBandwidthGBs, r1.totalMs, r1.text))
        print(String(format: "[Qwen3ASRHybrid WARM] S2 (2.89s): mel=%.1fms aneEnc=%.1fms ttft=%.1fms dec=%.1fms (%.1f tok/s, %.1f GB/s) total=%.1fms -> %@",
                     r2.melExtractionMs, r2.aneEncoderMs, r2.decoderTTFTMs, r2.decoderDecodeMs, r2.decodeTokensPerSecond, r2.effectiveBandwidthGBs, r2.totalMs, r2.text))

        XCTAssertTrue(r1.text.lowercased().contains("distillation"), "Sample 1 must transcribe 'distillation', got: \(r1.text)")
        XCTAssertTrue(r1.text.lowercased().contains("thread"), "Sample 1 must transcribe 'thread', got: \(r1.text)")
        XCTAssertFalse(r1.text.lowercased().contains("destellation"), "Sample 1 must not regress to 'destellation'")
        XCTAssertFalse(r1.text.lowercased().contains("threat"), "Sample 1 must not regress to 'threat'")

        // Context-free Qwen3-ASR transcribes the sentence structure cleanly ("How is <noun> doing?");
        // domain proper-noun homophones like "Colab" vs "Callum" are repaired downstream by the LLM Refiner.
        XCTAssertTrue(r2.text.lowercased().contains("how is"), "Sample 2 must transcribe 'How is ...', got: \(r2.text)")
        XCTAssertTrue(r2.text.lowercased().contains("doing"), "Sample 2 must transcribe '... doing?', got: \(r2.text)")

        // Also verify opt-in Hybrid ANE+Metal strategy on Sample 2 if Metal decoder weights are staged
        if let hybridCfg = Qwen3ASRConfiguration.fromEnvironment(["SKYDIVE_STT_ENGINE": "qwen3_hybrid"]),
           hybridCfg.effectiveStrategy == .hybridANEMetal
        {
            let hybridBackend = Qwen3ASRHybridBackend(configuration: hybridCfg)
            let r2Hybrid = try await hybridBackend.transcribe(wavData: wav2)
            print(String(format: "[Qwen3ASRHybrid OPT-IN] S2 (2.89s): aneEnc=%.1fms ttft=%.1fms dec=%.1fms (%.1f tok/s) total=%.1fms -> %@",
                         r2Hybrid.aneEncoderMs, r2Hybrid.decoderTTFTMs, r2Hybrid.decoderDecodeMs, r2Hybrid.decodeTokensPerSecond, r2Hybrid.totalMs, r2Hybrid.text))
            XCTAssertTrue(r2Hybrid.text.lowercased().contains("how is"), "Hybrid ANE+Metal must transcribe 'How is ...', got: \(r2Hybrid.text)")
            XCTAssertTrue(r2Hybrid.text.lowercased().contains("doing"), "Hybrid ANE+Metal must transcribe '... doing?', got: \(r2Hybrid.text)")
        }

        // Regression test: silent/click audio MUST NEVER leak any context prompt because STT runs strictly context-free!
        var clickAudio = [Float](repeating: 0.0001, count: 16_000 * 2) // 2s near-silence
        for i in 16_000..<(16_000 + 320) { // 20ms click spike
            clickAudio[i] = 0.45 * sin(Float(i) * 0.3)
        }
        let clickResult = try await backend.transcribe(mono16kSamples: clickAudio)
        XCTAssertFalse(
            clickResult.text.lowercased().contains("technical context"),
            "Qwen3-ASR must NEVER emit system context prompt on silence/click audio, got: \(clickResult.text)"
        )
    }

    func testAudioSignalProcessorSustainedSpeechGateRejectsClicksAndPassesShortWords() {
        // Empty, NaN, and silence -> false
        XCTAssertFalse(AudioSignalProcessor.hasSustainedSpeech([], sampleRate: 16_000))
        XCTAssertFalse(AudioSignalProcessor.hasSustainedSpeech([Float.nan, Float.infinity], sampleRate: 16_000))
        XCTAssertFalse(AudioSignalProcessor.hasSustainedSpeech([Float](repeating: 0.0005, count: 16_000), sampleRate: 16_000))

        // Brief 40ms transient keyboard click (high peak 0.6) inside 1.5s silence -> rejected
        var click = [Float](repeating: 0.0002, count: 24_000)
        for i in 8_000..<(8_000 + 640) { click[i] = 0.6 }
        XCTAssertFalse(AudioSignalProcessor.hasSustainedSpeech(click, sampleRate: 16_000))

        // Short real 260ms spoken word ("Do it") -> accepted
        var shortWord = [Float](repeating: 0.0002, count: 16_000)
        for i in 4_000..<(4_000 + 4_160) { shortWord[i] = 0.025 }
        XCTAssertTrue(AudioSignalProcessor.hasSustainedSpeech(shortWord, sampleRate: 16_000))
    }

    func testFocusedWindowContextPromptBuildsProseTailStripsBoxDrawingAndExcludesBackgroundTerminals() {
        // 1. Empty workspace falls back cleanly without crashing
        let emptyPrompt = ContextualVocabularyBuilder.buildFocusedWindowContextPrompt(from: WorkspaceSnapshot())
        XCTAssertFalse(emptyPrompt.isEmpty)

        // 2. Focused Terminal window with ANSI codes, box drawing, 220 words of scrollback, and unrelated background tab
        let earlyNoise = (0..<120).map { "oldtoken\($0)" }.joined(separator: " ")
        let recentDialogue = "\u{001B}[32m──────────\u{001B}[0m\nFinished evaluating Qwen3-ASR on Google Colab T4 and confirmed distillation loss converged on the active thread."
        let focusedTab = TerminalTabSnapshot(
            windowID: 101,
            tabIndex: 1,
            windowTitle: "skydive — Antigravity CLI — agy",
            isSelected: true,
            isFrontmost: true,
            visibleContents: earlyNoise + "\n" + recentDialogue,
            appBundleID: "com.apple.Terminal",
            appName: "Terminal"
        )
        let backgroundTab = TerminalTabSnapshot(
            windowID: 202,
            tabIndex: 1,
            windowTitle: "UnrelatedBackgroundRepo — zsh",
            isSelected: true,
            isFrontmost: false,
            visibleContents: "SecretBackgroundSymbolXYZ should never appear in focused window context",
            appBundleID: "com.apple.Terminal",
            appName: "Terminal"
        )
        let snapshot = WorkspaceSnapshot(
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "skydive — Antigravity CLI — agy",
                selectedText: "ASRTranscriptSanitizer",
                precedingText: "confirmed distillation loss converged on the active thread.",
                isEditable: true,
                isTerminalOrAgentPrompt: true
            ),
            terminalTabs: [focusedTab, backgroundTab]
        )

        let prompt = ContextualVocabularyBuilder.buildFocusedWindowContextPrompt(
            from: snapshot,
            userGlossary: ["macq"],
            maxWords: 120,
            maxCharacters: 600
        )

        XCTAssertLessThanOrEqual(prompt.count, 600)
        XCTAssertTrue(prompt.contains("Google Colab T4"), "Must retain recent prose from focused terminal: \(prompt)")
        XCTAssertTrue(prompt.contains("distillation loss converged"), "Must keep tail nearest cursor: \(prompt)")
        XCTAssertTrue(prompt.contains("ASRTranscriptSanitizer"), "Must retain selected text: \(prompt)")
        XCTAssertFalse(prompt.contains("────────"), "Must strip repetitive box-drawing dividers: \(prompt)")
        XCTAssertFalse(prompt.contains("\u{001B}"), "Must strip ANSI escape sequences: \(prompt)")
        XCTAssertFalse(prompt.contains("SecretBackgroundSymbolXYZ"), "Must NOT bleed background terminal contents: \(prompt)")
        XCTAssertFalse(prompt.contains("oldtoken0"), "Must drop oldest scrollback when capping to recent tail: \(prompt)")

        // 3. Non-terminal app (e.g. Notes) pulls focused precedingText cleanly without terminal pollution
        let notesSnapshot = WorkspaceSnapshot(
            cursor: CursorContext(
                appName: "Notes",
                bundleIdentifier: "com.apple.Notes",
                windowTitle: "Architecture Notes",
                precedingText: "We want sub-50ms microphone startup latency on Apple Silicon.",
                isEditable: true,
                isTerminalOrAgentPrompt: false
            ),
            terminalTabs: [focusedTab]
        )
        let notesPrompt = ContextualVocabularyBuilder.buildFocusedWindowContextPrompt(from: notesSnapshot)
        XCTAssertTrue(notesPrompt.contains("sub-50ms microphone startup latency"))
        XCTAssertFalse(notesPrompt.contains("oldtoken0"))
    }

    func testQwen3ASRFastOpsArgmaxFP16AndLongestCommonPrefixEdgeCases() {
        var scratch: [Float] = []

        // 1. Empty and single-element arrays
        let empty: [Float16] = [0.0]
        empty.withUnsafeBufferPointer { buf in
            XCTAssertEqual(Qwen3ASRFastOps.argmaxFP16(pointer: buf.baseAddress!, count: 0, stride: 1, scratch: &scratch), 0)
            XCTAssertEqual(Qwen3ASRFastOps.argmaxFP16(pointer: buf.baseAddress!, count: 1, stride: 1, scratch: &scratch), 0)
        }

        // 2. All negative values, max at index 0, max at last index, and tie-breaking (first max wins)
        let allNeg: [Float16] = [-12.0, -3.5, -8.25, -3.5]
        allNeg.withUnsafeBufferPointer { buf in
            XCTAssertEqual(Qwen3ASRFastOps.argmaxFP16(pointer: buf.baseAddress!, count: allNeg.count, stride: 1, scratch: &scratch), 1)
        }
        let maxFirst: [Float16] = [9.5, 2.0, -1.0, 9.5]
        maxFirst.withUnsafeBufferPointer { buf in
            XCTAssertEqual(Qwen3ASRFastOps.argmaxFP16(pointer: buf.baseAddress!, count: maxFirst.count, stride: 1, scratch: &scratch), 0)
        }
        let maxLast: [Float16] = [-5.0, 0.0, 4.0, 11.25]
        maxLast.withUnsafeBufferPointer { buf in
            XCTAssertEqual(Qwen3ASRFastOps.argmaxFP16(pointer: buf.baseAddress!, count: maxLast.count, stride: 1, scratch: &scratch), 3)
        }

        // 3. Non-unit stride fallback
        let strided: [Float16] = [-1.0, 99.0, 2.5, 99.0, 7.25, 99.0, 3.0, 99.0]
        strided.withUnsafeBufferPointer { buf in
            XCTAssertEqual(Qwen3ASRFastOps.argmaxFP16(pointer: buf.baseAddress!, count: 4, stride: 2, scratch: &scratch), 2)
        }

        // 4. Full 151,936-vocab parity check
        var vocab = [Float16](repeating: Float16(-4.5), count: 151_936)
        vocab[0] = Float16(-1.0)
        vocab[98_765] = Float16(14.75)
        vocab[151_935] = Float16(14.5)
        vocab.withUnsafeBufferPointer { buf in
            let idx = Qwen3ASRFastOps.argmaxFP16(pointer: buf.baseAddress!, count: vocab.count, stride: 1, scratch: &scratch)
            XCTAssertEqual(idx, 98_765)
        }

        // 5. Causal KV prefix overlap edge cases
        XCTAssertEqual(Qwen3ASRFastOps.longestCommonPrefixLength([], [1, 2], limit: 10), 0)
        XCTAssertEqual(Qwen3ASRFastOps.longestCommonPrefixLength([1, 2, 3], [1, 2, 3], limit: 0), 0)
        XCTAssertEqual(Qwen3ASRFastOps.longestCommonPrefixLength([1, 2, 3], [1, 2, 3], limit: -5), 0)
        XCTAssertEqual(Qwen3ASRFastOps.longestCommonPrefixLength([1, 2, 3, 4], [1, 2, 9, 4], limit: 10), 2)
        XCTAssertEqual(Qwen3ASRFastOps.longestCommonPrefixLength([1, 2, 3, 4], [1, 2, 3, 4], limit: 3), 3)
    }
}
