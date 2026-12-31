import Foundation
import XCTest
@testable import SkydiveCore

final class Supertonic3CoreMLANEBackendTests: XCTestCase {
    // MARK: - Text Processor Edge Cases

    func testTextProcessorNormalizationAndPunctuation() {
        XCTAssertEqual(Supertonic3TextProcessor.normalizeText(""), "")
        XCTAssertEqual(Supertonic3TextProcessor.normalizeText("   \n\t  "), "")
        XCTAssertEqual(
            Supertonic3TextProcessor.normalizeText("“Hello” — it’s  a   test\u{0007}"),
            "\"Hello\" , it's a test."
        )
        // Preserves existing terminal punctuation
        XCTAssertEqual(Supertonic3TextProcessor.normalizeText("Already done!"), "Already done!")
        XCTAssertEqual(Supertonic3TextProcessor.normalizeText("Question?"), "Question?")
        XCTAssertEqual(Supertonic3TextProcessor.normalizeText("Ellipsis…"), "Ellipsis…")
        XCTAssertEqual(Supertonic3TextProcessor.normalizeText("Colon:"), "Colon:")
        XCTAssertEqual(Supertonic3TextProcessor.normalizeText("In this case,"), "In this case,")
    }

    func testTextProcessorLanguageDetectionAndOverrides() {
        XCTAssertEqual(Supertonic3TextProcessor.detectLanguage(for: "Hello world.", preferred: "auto"), "en")
        XCTAssertEqual(Supertonic3TextProcessor.detectLanguage(for: "Über den Wolken.", preferred: "auto"), "de")
        XCTAssertEqual(Supertonic3TextProcessor.detectLanguage(for: "Das ist nicht gut und auch teuer.", preferred: "auto"), "de")
        // Explicit valid override wins over auto-detection
        XCTAssertEqual(Supertonic3TextProcessor.detectLanguage(for: "Hello world.", preferred: "fr"), "fr")
        XCTAssertEqual(Supertonic3TextProcessor.detectLanguage(for: "Hello world.", preferred: "KO"), "ko")
        // Unsupported override falls back to auto-detection
        XCTAssertEqual(Supertonic3TextProcessor.detectLanguage(for: "Hello world.", preferred: "xx"), "en")
        XCTAssertEqual(Supertonic3TextProcessor.detectLanguage(for: "Schöne Grüße.", preferred: "xx"), "de")
    }

    func testTextProcessorEncodeTextNFKDAndTruncation() {
        var indexer = [Int](repeating: -1, count: 256)
        // Map ASCII printable subset needed for tags + body
        let chars = "<>/abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .!?"
        for (i, scalar) in chars.unicodeScalars.enumerated() {
            indexer[Int(scalar.value)] = i
        }
        // Combining acute accent (U+0301) is > 255 so NFKD decomposes 'é' into 'e' + skipped combining mark.
        XCTAssertTrue(Supertonic3TextProcessor.encodeText("", language: "en", unicodeIndexer: indexer).isEmpty)
        XCTAssertTrue(Supertonic3TextProcessor.encodeText("   ", language: "en", unicodeIndexer: indexer).isEmpty)
        XCTAssertTrue(Supertonic3TextProcessor.encodeText("Hi", language: "en", unicodeIndexer: []).isEmpty)
        XCTAssertTrue(Supertonic3TextProcessor.encodeText("Hi", language: "en", unicodeIndexer: indexer, maxTokens: 0).isEmpty)

        let cafe = Supertonic3TextProcessor.encodeText("café", language: "en", unicodeIndexer: indexer)
        let cafePlain = Supertonic3TextProcessor.encodeText("cafe", language: "en", unicodeIndexer: indexer)
        XCTAssertEqual(cafe, cafePlain, "NFKD decomposition should map café cleanly when combining mark is unmapped")

        // Truncation preserves opening `<en>` and closing `</en>` tags
        let longText = String(repeating: "a", count: 300)
        let truncated = Supertonic3TextProcessor.encodeText(longText, language: "en", unicodeIndexer: indexer, maxTokens: 32)
        XCTAssertEqual(truncated.count, 32)
        let openTag = ["<", "e", "n", ">"].map { indexer[Int($0.unicodeScalars.first!.value)] }
        let closeTag = ["<", "/", "e", "n", ">"].map { indexer[Int($0.unicodeScalars.first!.value)] }
        XCTAssertEqual(Array(truncated.prefix(4)), openTag)
        XCTAssertEqual(Array(truncated.suffix(5)), closeTag)

        // Very small maxTokens prefix-clamps cleanly without crashing
        let tiny = Supertonic3TextProcessor.encodeText("hello", language: "en", unicodeIndexer: indexer, maxTokens: 5)
        XCTAssertEqual(tiny.count, 5)
    }

    // MARK: - Bucket Selector & RoPE Edge Cases

    func testBucketSelectorBoundariesAndRoPE() {
        XCTAssertEqual(Supertonic3BucketSelector.selectTextBucket(for: 0), 64)
        XCTAssertEqual(Supertonic3BucketSelector.selectTextBucket(for: 64), 64)
        XCTAssertEqual(Supertonic3BucketSelector.selectTextBucket(for: 65), 128)
        XCTAssertEqual(Supertonic3BucketSelector.selectTextBucket(for: 128), 128)
        XCTAssertEqual(Supertonic3BucketSelector.selectTextBucket(for: 129), 256)
        XCTAssertEqual(Supertonic3BucketSelector.selectTextBucket(for: 400), 256)

        XCTAssertEqual(Supertonic3BucketSelector.selectLatentBucket(for: 1), 64)
        XCTAssertEqual(Supertonic3BucketSelector.selectLatentBucket(for: 64), 64)
        XCTAssertEqual(Supertonic3BucketSelector.selectLatentBucket(for: 65), 128)
        XCTAssertEqual(Supertonic3BucketSelector.selectLatentBucket(for: 200), 256)

        XCTAssertEqual(Supertonic3BucketSelector.selectVEBucket(textLen: 42, latLen: 34).name, "t64_l64")
        XCTAssertEqual(Supertonic3BucketSelector.selectVEBucket(textLen: 64, latLen: 64).name, "t64_l64")
        XCTAssertEqual(Supertonic3BucketSelector.selectVEBucket(textLen: 65, latLen: 34).name, "t128_l128")
        XCTAssertEqual(Supertonic3BucketSelector.selectVEBucket(textLen: 42, latLen: 65).name, "t128_l128")
        XCTAssertEqual(Supertonic3BucketSelector.selectVEBucket(textLen: 129, latLen: 100).name, "t256_l128")
        XCTAssertEqual(Supertonic3BucketSelector.selectVEBucket(textLen: 400, latLen: 200).name, "t256_l128")

        // Duration-to-latent guards against invalid values and extreme speeds
        XCTAssertEqual(Supertonic3BucketSelector.latentLength(forDurationSeconds: -1, speed: 1.0), 8) // 0.5s fallback
        XCTAssertEqual(Supertonic3BucketSelector.latentLength(forDurationSeconds: 0, speed: 1.0), 8)
        XCTAssertEqual(Supertonic3BucketSelector.latentLength(forDurationSeconds: .nan, speed: .nan), 8)
        XCTAssertEqual(Supertonic3BucketSelector.latentLength(forDurationSeconds: .infinity, speed: 1.0), 8)
        XCTAssertEqual(Supertonic3BucketSelector.latentLength(forDurationSeconds: 999, speed: 0.1), 128)
        XCTAssertEqual(Supertonic3BucketSelector.latentLength(forDurationSeconds: 0.001, speed: 10.0), 1)

        // RoPE at t=0 is always cos=1, sin=0; validLen=0 guarded
        let theta = (0..<32).map { Float($0 + 1) * 0.1 }
        let rope = Supertonic3BucketSelector.computeRoPE(validLen: 0, bucketLen: 4, theta: theta)
        XCTAssertEqual(rope.cos.count, 4 * 32)
        XCTAssertEqual(rope.sin.count, 4 * 32)
        for d in 0..<32 {
            XCTAssertEqual(Float(rope.cos[d]), 1.0, accuracy: 1e-3)
            XCTAssertEqual(Float(rope.sin[d]), 0.0, accuracy: 1e-3)
        }
        // At t=1 with validLen=0 (clamped denom=1) -> pos=1.0, angle[0] = 0.1
        XCTAssertEqual(Float(rope.cos[32]), cosf(0.1), accuracy: 2e-3)
        XCTAssertEqual(Float(rope.sin[32]), sinf(0.1), accuracy: 2e-3)
        // With validLen=2 -> at t=1, pos=0.5, angle[0] = 0.05
        let rope2 = Supertonic3BucketSelector.computeRoPE(validLen: 2, bucketLen: 4, theta: theta)
        XCTAssertEqual(Float(rope2.cos[32]), cosf(0.05), accuracy: 2e-3)
        XCTAssertEqual(Float(rope2.sin[32]), sinf(0.05), accuracy: 2e-3)
    }

    // MARK: - Voice Style Parser Edge Cases

    func testVoiceStyleParseValidatesLayoutAndErrors() throws {
        // Valid synthetic voice style JSON
        var ttl = [[[Double]]](repeating: [[Double]](repeating: [Double](repeating: 0.0, count: 256), count: 50), count: 1)
        ttl[0][3][7] = 0.42
        var dp = [[[Double]]](repeating: [[Double]](repeating: [Double](repeating: 0.0, count: 16), count: 8), count: 1)
        dp[0][2][5] = -0.25
        let validObj: [String: Any] = [
            "style_ttl": ["dims": [1, 50, 256], "data": ttl],
            "style_dp": ["dims": [1, 8, 16], "data": dp],
        ]
        let validData = try JSONSerialization.data(withJSONObject: validObj)
        let style = try Supertonic3VoiceStyle.parse(data: validData)
        // Verify NCHW transpose: [1, 50, 256] (s=3, c=7) -> [c * 50 + s]
        XCTAssertEqual(Float(style.styleTTL_NCHW[7 * 50 + 3]), 0.42, accuracy: 1e-3)
        // Verify DP flatten: [1, 8, 16] (r=2, k=5) -> [2 * 16 + 5]
        XCTAssertEqual(Float(style.styleDPFlat[2 * 16 + 5]), -0.25, accuracy: 1e-3)

        // Malformed JSON
        XCTAssertThrowsError(try Supertonic3VoiceStyle.parse(data: Data("not-json".utf8))) { err in
            guard case Supertonic3ANEError.invalidVoiceStyle = err else {
                return XCTFail("Expected invalidVoiceStyle, got \(err)")
            }
        }
        // Wrong dims
        let badDims: [String: Any] = [
            "style_ttl": ["dims": [1, 10, 256], "data": ttl],
            "style_dp": ["dims": [1, 8, 16], "data": dp],
        ]
        let badDimsData = try JSONSerialization.data(withJSONObject: badDims)
        XCTAssertThrowsError(try Supertonic3VoiceStyle.parse(data: badDimsData))
    }

    // MARK: - Native Sample-Rate WAV Encoder

    func testPCM16WAVEncoderEncodeMonoWAV() {
        let emptyWAV = PCM16WAVEncoder.encodeMonoWAV(samples: [], sampleRate: 44_100)
        XCTAssertEqual(emptyWAV.count, 44)
        XCTAssertEqual(String(data: emptyWAV.subdata(in: 0..<4), encoding: .ascii), "RIFF")
        XCTAssertEqual(String(data: emptyWAV.subdata(in: 8..<12), encoding: .ascii), "WAVE")
        let rate = emptyWAV.subdata(in: 24..<28).withUnsafeBytes { $0.load(as: UInt32.self).littleEndian }
        XCTAssertEqual(rate, 44_100)

        let wav = PCM16WAVEncoder.encodeMonoWAV(samples: [0.0, 2.0, -2.0, .nan, .infinity], sampleRate: 44_100)
        XCTAssertEqual(wav.count, 44 + 5 * 2)
        let pcm = wav.subdata(in: 44..<wav.count).withUnsafeBytes { raw -> [Int16] in
            let ptr = raw.bindMemory(to: Int16.self)
            return (0..<5).map { Int16(littleEndian: ptr[$0]) }
        }
        XCTAssertEqual(pcm, [0, 32767, -32767, 0, 0])
    }

    // MARK: - Configuration & Factory Routing

    @MainActor
    func testConfigurationAndFactoryRouting() throws {
        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("s3-ane-cfg-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tmpDir) }
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)

        // Missing bundle -> fromEnvironment returns nil, factory falls back to HTTP/AVSpeech
        XCTAssertNil(Supertonic3ANEConfiguration.fromEnvironment(["SKYDIVE_SUPERTONIC_ANE_DIR": tmpDir.path]))
        let fallbackBackend = SpeechOutputBackendFactory.makeDefault(environment: ["SKYDIVE_SUPERTONIC_ANE_DIR": tmpDir.path])
        XCTAssertTrue(fallbackBackend is LocalHTTPNeuralTTSBackend)

        // Create fake complete bundle layout (FP16 + W8)
        for dirName in [
            "DurationPredictor_v2.mlmodelc",
            "TextEncoder_v2.mlmodelc",
            "CondPrecompute_v2.mlmodelc",
            "ve_unroll8_fp16.mlmodelc",
            "ve_unroll8_w8.mlmodelc",
            "Vocoder_v2.mlmodelc",
            "voice_styles",
        ] {
            try fm.createDirectory(at: tmpDir.appendingPathComponent(dirName), withIntermediateDirectories: true)
        }
        for fileName in ["dp_char_embed.bin", "te_char_embed.bin", "rope_theta.bin", "unicode_indexer.json", "voice_styles/F4.json", "voice_styles/M2.json"] {
            try Data("ok".utf8).write(to: tmpDir.appendingPathComponent(fileName))
        }

        // Default selects Native ANE FP16 F4
        let defBackend = SpeechOutputBackendFactory.makeDefault(environment: ["SKYDIVE_SUPERTONIC_ANE_DIR": tmpDir.path])
        XCTAssertTrue(defBackend is Supertonic3NativeANESpeechOutputBackend)
        XCTAssertTrue(defBackend.backendName.contains("Supertonic 3 Native ANE"))
        XCTAssertTrue(defBackend.backendName.contains("F4"))
        XCTAssertFalse(defBackend.backendName.contains("W8"))

        // Variant W8 + custom voice M2
        let w8Backend = SpeechOutputBackendFactory.makeDefault(environment: [
            "SKYDIVE_SUPERTONIC_ANE_DIR": tmpDir.path,
            "SKYDIVE_TTS_VARIANT": "w8",
            "SUPERTONIC_VOICE": "M2",
        ])
        XCTAssertTrue(w8Backend.backendName.contains("M2"))
        XCTAssertTrue(w8Backend.backendName.contains("W8"))

        // Explicit apple override
        let appleBackend = SpeechOutputBackendFactory.makeDefault(environment: [
            "SKYDIVE_SUPERTONIC_ANE_DIR": tmpDir.path,
            "SKYDIVE_TTS_ENGINE": "apple",
        ])
        XCTAssertTrue(appleBackend is AVSpeechOutputBackend)

        // Explicit http/daemon override
        let httpBackend = SpeechOutputBackendFactory.makeDefault(environment: [
            "SKYDIVE_SUPERTONIC_ANE_DIR": tmpDir.path,
            "SKYDIVE_TTS_ENGINE": "http",
        ])
        XCTAssertTrue(httpBackend is LocalHTTPNeuralTTSBackend)

        // Explicit SUPERTONIC_URL selects HTTP unless SKYDIVE_TTS_ENGINE forces ane
        let urlBackend = SpeechOutputBackendFactory.makeDefault(environment: [
            "SKYDIVE_SUPERTONIC_ANE_DIR": tmpDir.path,
            "SUPERTONIC_URL": "http://127.0.0.1:9999",
        ])
        XCTAssertTrue(urlBackend is LocalHTTPNeuralTTSBackend)
        let forcedANE = SpeechOutputBackendFactory.makeDefault(environment: [
            "SKYDIVE_SUPERTONIC_ANE_DIR": tmpDir.path,
            "SUPERTONIC_URL": "http://127.0.0.1:9999",
            "SKYDIVE_TTS_ENGINE": "ane",
        ])
        XCTAssertTrue(forcedANE is Supertonic3NativeANESpeechOutputBackend)
    }

    @MainActor
    func testNativeBackendEmptyTextAndStopAreSafe() async {
        let cfg = Supertonic3ANEConfiguration(modelDirectory: "/nonexistent/supertonic-3-ane")
        let backend = Supertonic3NativeANESpeechOutputBackend(configuration: cfg)
        await backend.speak("   \n\t  ", rate: nil)
        let speaking = await backend.isSpeaking
        XCTAssertFalse(speaking)
        await backend.stopImmediately()
        await backend.unloadModels()
    }

    // MARK: - Live ANE Synthesis Verification

    func testLiveANESynthesisProducesFiniteAudibleAudioAndIsFast() throws {
        guard let cfg = Supertonic3ANEConfiguration.fromEnvironment() else {
            throw XCTSkip("Supertonic 3 Native ANE bundle not installed locally")
        }
        let engine = try Supertonic3CoreMLANEEngine(configuration: cfg)
        defer { engine.unloadModels() }
        try engine.prewarm()

        // Deterministic repeatability with fixed seed (English)
        let en1 = try engine.synthesize(
            text: "Hello, Supertonic three is running natively on the Apple Neural Engine.",
            language: "en",
            seed: 42
        )
        let en2 = try engine.synthesize(
            text: "Hello, Supertonic three is running natively on the Apple Neural Engine.",
            language: "en",
            seed: 42
        )
        XCTAssertEqual(en1.sampleRate, 44_100)
        XCTAssertEqual(en1.language, "en")
        XCTAssertTrue(en1.samples.allSatisfy(\.isFinite))
        XCTAssertTrue(AudioSignalProcessor.hasAudiblePeak(en1.samples, minPeak: 0.05), "Expected audible speech peak")
        XCTAssertEqual(en1.samples.count, en2.samples.count)
        XCTAssertEqual(en1.samples.first, en2.samples.first)
        XCTAssertLessThan(en2.totalMs, 150.0, "Warm ANE synthesis should finish in <150 ms, got \(en2.totalMs) ms")

        // German synthesis + WAV encoding
        let deWAV = try engine.synthesizeWAV(
            text: "Guten Tag, das ist ein schneller Test auf der Neural Engine.",
            language: "de",
            seed: 7
        )
        XCTAssertGreaterThan(deWAV.count, 44 + 44_100)
        XCTAssertEqual(String(data: deWAV.subdata(in: 0..<4), encoding: .ascii), "RIFF")
        let wavRate = deWAV.subdata(in: 24..<28).withUnsafeBytes { $0.load(as: UInt32.self).littleEndian }
        XCTAssertEqual(wavRate, 44_100)

        // Live ANE check: cold parallel load, idempotent prewarm, and warm t64_l64 & t128_l128 synthesis.
        let coldEngine = try Supertonic3CoreMLANEEngine(configuration: cfg)
        defer { coldEngine.unloadModels() }
        let coldRes = try coldEngine.synthesize(text: "Ready now.", language: "en", seed: 1)
        XCTAssertTrue(coldRes.wasColdLoad)
        XCTAssertEqual(coldRes.bucketName, "t64_l64")
        XCTAssertGreaterThan(coldRes.modelLoadMs, 0.0)
        try coldEngine.prewarmFastBucket()
        try coldEngine.prewarm()
        let warmFast = try coldEngine.synthesize(text: "Ready now.", language: "en", seed: 1)
        XCTAssertFalse(warmFast.wasColdLoad)
        XCTAssertEqual(warmFast.bucketName, "t64_l64")
        XCTAssertLessThan(warmFast.totalMs, 100.0, "Warm t64_l64 synthesis should finish in <100 ms, got \(warmFast.totalMs) ms")
        let warmStd = try coldEngine.synthesize(
            text: "This is a medium length sentence that routes cleanly into the standard prewarmed bucket.",
            language: "en",
            seed: 2
        )
        XCTAssertFalse(warmStd.wasColdLoad)
        XCTAssertEqual(warmStd.bucketName, "t128_l128")
        XCTAssertLessThan(warmStd.totalMs, 150.0, "Warm t128_l128 synthesis should finish in <150 ms, got \(warmStd.totalMs) ms")
    }

    // MARK: - Fast-First-Chunk Splitting, Config & Pipelined Playback Edge Cases

    func testFastFirstChunkSentenceSplitterEdgeCases() {
        // 1. Empty / whitespace / newline-only inputs
        XCTAssertTrue(AudioSignalProcessor.splitForSpokenChunks("").isEmpty)
        XCTAssertTrue(AudioSignalProcessor.splitForSpokenChunks("   \n\t\r\n  ").isEmpty)

        // 2. Multi-sentence short text (<= 180 chars) MUST emit Sentence 1 alone as Chunk 0
        let multiShort = "Short intro sentence. Second sentence follows right after. Third sentence wraps it up."
        let multiChunks = AudioSignalProcessor.splitForSpokenChunks(multiShort)
        XCTAssertEqual(multiChunks.first, "Short intro sentence.")
        XCTAssertEqual(multiChunks.count, 2)
        XCTAssertLessThanOrEqual(multiChunks[0].count, 52)
        for chunk in multiChunks {
            XCTAssertLessThanOrEqual(chunk.count, 114)
        }

        // 3. Short Sentence 1 fits t64_l64 with `<en>...</en>` tags included
        var indexer = [Int](repeating: 1, count: 256)
        indexer[Int(".".unicodeScalars.first!.value)] = 2
        let encoded0 = Supertonic3TextProcessor.encodeText(multiChunks[0], language: "en", unicodeIndexer: indexer)
        XCTAssertLessThanOrEqual(encoded0.count, 64)

        // 4. Medium unpunctuated Sentence 1 (55..114 chars) stays intact and fits t128_l128
        let medium = "This medium sentence has no internal commas or semicolons and should stay completely intact for prosody."
        XCTAssertGreaterThan(medium.count, 55)
        XCTAssertLessThanOrEqual(medium.count, 114)
        let medChunks = AudioSignalProcessor.splitForSpokenChunks(medium + " Next sentence.")
        XCTAssertEqual(medChunks.first, medium)
        let encodedMed = Supertonic3TextProcessor.encodeText(medChunks[0], language: "en", unicodeIndexer: indexer)
        XCTAssertLessThanOrEqual(encodedMed.count, 128)

        // 5. Long Sentence 1 splits at strong clause boundaries (`;`, `:`, `—`) inside target
        let semi = "First clause wraps up cleanly here; the second clause adds much more explanation about what comes next in the flow."
        let semiChunks = AudioSignalProcessor.splitForSpokenChunks(semi)
        XCTAssertEqual(semiChunks.first, "First clause wraps up cleanly here;")
        XCTAssertTrue(semiChunks.allSatisfy { !$0.isEmpty && $0.count <= 114 })

        let colon = "Key takeaway for startup latency: split the first sentence into a compact chunk before synthesizing the rest."
        let colonChunks = AudioSignalProcessor.splitForSpokenChunks(colon)
        XCTAssertEqual(colonChunks.first, "Key takeaway for startup latency:")

        let emDash = "Startup felt noticeably sluggish — mostly because cold models loaded sequentially on the very first read."
        let emDashChunks = AudioSignalProcessor.splitForSpokenChunks(emDash)
        XCTAssertEqual(emDashChunks.first, "Startup felt noticeably sluggish")

        // 6. Long Sentence 1 with comma splits at comma inside target
        let comma = "Before loading the larger bucket, Skydive dispatches the fast chunk immediately for instant playback."
        let commaChunks = AudioSignalProcessor.splitForSpokenChunks(comma)
        XCTAssertEqual(commaChunks.first, "Before loading the larger bucket,")

        // 7. Overly long unbroken token (> 114 chars) hard-splits strictly <= maxCharacters
        let unbroken = String(repeating: "x", count: 260)
        let unbrokenChunks = AudioSignalProcessor.splitForSpokenChunks(unbroken)
        XCTAssertEqual(unbrokenChunks.map(\.count), [114, 114, 32])
        XCTAssertTrue(unbrokenChunks.allSatisfy { $0.count <= 114 })

        // 8. Tiny lead-in (< 16 chars) merges cleanly with Sentence 2 within target
        let stub = "Note: Ready now. Next sentence continues the detailed explanation for the user."
        let stubChunks = AudioSignalProcessor.splitForSpokenChunks(stub)
        XCTAssertEqual(stubChunks.first, "Note: Ready now.")
        let hiStub = "Hi. Welcome back to Skydive reading mode. Here is the rest of your text."
        let hiChunks = AudioSignalProcessor.splitForSpokenChunks(hiStub)
        XCTAssertEqual(hiChunks.first, "Hi. Welcome back to Skydive reading mode.")

        // 9. Multi-line bullet list without periods preserves individual line boundaries
        let bullets = "First bullet item\nSecond bullet item\nThird bullet item"
        let bulletChunks = AudioSignalProcessor.splitForSpokenChunks(bullets)
        XCTAssertEqual(bulletChunks, ["First bullet item", "Second bullet item", "Third bullet item"])

        // 10. Decimals, versions, IPs, filenames, and abbreviations do NOT spuriously split
        let techSentence = "Dr. Smith tested v0.5.4 at 127.0.0.1 with 3.14 seconds e.g. inside foo.swift today."
        let techChunks = AudioSignalProcessor.splitForSpokenChunks(techSentence)
        XCTAssertEqual(techChunks, [techSentence])
    }

    func testSupertonic3ConfigurationChunkDefaultsAndClamping() {
        let def = Supertonic3ANEConfiguration()
        XCTAssertEqual(def.maxChunkCharacters, 114)
        XCTAssertEqual(def.firstChunkTargetCharacters, 52)

        let clampedLow = Supertonic3ANEConfiguration(maxChunkCharacters: 10, firstChunkTargetCharacters: 5)
        XCTAssertEqual(clampedLow.maxChunkCharacters, 40)
        XCTAssertEqual(clampedLow.firstChunkTargetCharacters, 24)

        let clampedHigh = Supertonic3ANEConfiguration(maxChunkCharacters: 90, firstChunkTargetCharacters: 200)
        XCTAssertEqual(clampedHigh.maxChunkCharacters, 90)
        XCTAssertEqual(clampedHigh.firstChunkTargetCharacters, 90)
    }

    @MainActor
    func testNativeBackendUsesFastFirstChunkPipelinesAndStopsCleanly() async throws {
        let spyController = SpySupertonicEngineController()
        let cfg = Supertonic3ANEConfiguration(modelDirectory: "/nonexistent/supertonic-3-ane")
        let backend = Supertonic3NativeANESpeechOutputBackend(
            configuration: cfg,
            engineController: spyController
        )

        let text = "Short first sentence. Second sentence is synthesized while the first one plays. Third sentence completes the test."
        await backend.speak(text, rate: nil)

        for _ in 0..<40 {
            let calls = await spyController.synthesizedTexts
            if calls.count >= 2 { break }
            try await Task.sleep(nanoseconds: 15_000_000)
        }

        let calls = await spyController.synthesizedTexts
        XCTAssertGreaterThanOrEqual(calls.count, 2, "Expected Chunk 1 to pipeline while Chunk 0 plays")
        XCTAssertEqual(calls.first, "Short first sentence.", "Chunk 0 must be only the first sentence, not packed to 180 chars")

        await backend.stopImmediately()
        let speakingAfterStop = await backend.isSpeaking
        XCTAssertFalse(speakingAfterStop)
    }

    // MARK: - Voice & Speed Preferences, Discovery & Live Orchestrator Switching

    func testSpeechOutputPreferencesPersistenceClampingAndEnvOverrides() {
        let suiteName = "com.skydive.tests.speechprefs.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        // Unset defaults
        XCTAssertEqual(SpeechOutputPreferences.loadPersistedVoice(from: defaults), "F4")
        XCTAssertEqual(SpeechOutputPreferences.loadPersistedSpeed(from: defaults), 1.05, accuracy: 1e-5)

        // Round-trip persistence
        SpeechOutputPreferences.persistVoice(" M3 ", to: defaults)
        SpeechOutputPreferences.persistSpeed(1.35, to: defaults)
        XCTAssertEqual(SpeechOutputPreferences.loadPersistedVoice(from: defaults), "M3")
        XCTAssertEqual(SpeechOutputPreferences.loadPersistedSpeed(from: defaults), 1.35, accuracy: 1e-5)

        // Voice normalization edge cases
        XCTAssertEqual(SpeechOutputPreferences.normalizeVoice(nil), "F4")
        XCTAssertEqual(SpeechOutputPreferences.normalizeVoice(""), "F4")
        XCTAssertEqual(SpeechOutputPreferences.normalizeVoice("   \n\t "), "F4")
        XCTAssertEqual(SpeechOutputPreferences.normalizeVoice(" M2 "), "M2")

        // Speed clamping edge cases
        XCTAssertEqual(SpeechOutputPreferences.clampSpeed(.nan), 1.05, accuracy: 1e-5)
        XCTAssertEqual(SpeechOutputPreferences.clampSpeed(.infinity), 1.05, accuracy: 1e-5)
        XCTAssertEqual(SpeechOutputPreferences.clampSpeed(-.infinity), 1.05, accuracy: 1e-5)
        XCTAssertEqual(SpeechOutputPreferences.clampSpeed(-5.0), 0.50, accuracy: 1e-5)
        XCTAssertEqual(SpeechOutputPreferences.clampSpeed(0.0), 0.50, accuracy: 1e-5)
        XCTAssertEqual(SpeechOutputPreferences.clampSpeed(0.49), 0.50, accuracy: 1e-5)
        XCTAssertEqual(SpeechOutputPreferences.clampSpeed(0.50), 0.50, accuracy: 1e-5)
        XCTAssertEqual(SpeechOutputPreferences.clampSpeed(2.00), 2.00, accuracy: 1e-5)
        XCTAssertEqual(SpeechOutputPreferences.clampSpeed(3.50), 2.00, accuracy: 1e-5)

        // Env precedence & invalid env fallback
        XCTAssertEqual(
            SpeechOutputPreferences.resolveVoice(
                environment: ["SUPERTONIC_VOICE": "F1", "SKYDIVE_TTS_VOICE": "M5"],
                defaults: defaults
            ),
            "F1"
        )
        XCTAssertEqual(
            SpeechOutputPreferences.resolveVoice(
                environment: ["SKYDIVE_TTS_VOICE": "M5"],
                defaults: defaults
            ),
            "M5"
        )
        XCTAssertEqual(
            SpeechOutputPreferences.resolveVoice(
                environment: ["SUPERTONIC_VOICE": "   "],
                defaults: defaults
            ),
            "M3"
        )
        XCTAssertEqual(
            SpeechOutputPreferences.resolveSpeed(
                environment: ["SKYDIVE_TTS_SPEED": "1.6"],
                defaults: defaults
            ),
            1.6,
            accuracy: 1e-5
        )
        XCTAssertEqual(
            SpeechOutputPreferences.resolveSpeed(
                environment: ["SKYDIVE_TTS_SPEED": "not-a-number"],
                defaults: defaults
            ),
            1.35,
            accuracy: 1e-5
        )
        XCTAssertEqual(
            SpeechOutputPreferences.resolveSpeed(
                environment: ["SKYDIVE_TTS_SPEED": "nan"],
                defaults: defaults
            ),
            1.35,
            accuracy: 1e-5
        )
    }

    func testSpeechVoiceOptionDiscoveryAndOrderingEdgeCases() throws {
        // nil, missing, and empty directories all fall back cleanly to 10 defaults
        XCTAssertEqual(SpeechVoiceOption.discoverInstalledVoices(in: nil), SpeechVoiceOption.supertonicDefaults)
        XCTAssertEqual(
            SpeechVoiceOption.discoverInstalledVoices(in: URL(fileURLWithPath: "/nonexistent/voice_styles")),
            SpeechVoiceOption.supertonicDefaults
        )

        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("s3-voices-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tmpDir) }
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        XCTAssertEqual(SpeechVoiceOption.discoverInstalledVoices(in: tmpDir), SpeechVoiceOption.supertonicDefaults)

        // Subset + custom + non-json files ignored + deterministic Female -> Male -> Custom order
        for name in ["m2.json", "F1.json", "CustomNarrator.json", "notes.txt", ".DS_Store"] {
            try Data("{}".utf8).write(to: tmpDir.appendingPathComponent(name))
        }
        let discovered = SpeechVoiceOption.discoverInstalledVoices(in: tmpDir)
        XCTAssertEqual(discovered.map(\.id), ["F1", "M2", "CustomNarrator"])
        XCTAssertEqual(discovered.map(\.group), ["Female", "Male", "Custom"])
        XCTAssertEqual(discovered.map(\.label), ["Female 1", "Male 2", "CustomNarrator"])
    }

    @MainActor
    func testSpeechBackendsAndOrchestratorApplyVoiceAndSpeedLive() async throws {
        // 1. All 3 concrete backends accept live updates + clamping/empty edge cases
        let aneCfg = Supertonic3ANEConfiguration(modelDirectory: "/nonexistent/supertonic-3-ane")
        let aneBackend = Supertonic3NativeANESpeechOutputBackend(configuration: aneCfg)
        await aneBackend.applyVoicePreferences(voice: "M4", speed: 1.4)
        XCTAssertTrue(aneBackend.backendName.contains("M4"))
        XCTAssertTrue(aneBackend.backendName.contains("1.40x"))
        await aneBackend.applyVoicePreferences(voice: "   ", speed: 99.0)
        XCTAssertTrue(aneBackend.backendName.contains("F4"))
        XCTAssertTrue(aneBackend.backendName.contains("2.00x"))

        let httpBackend = LocalHTTPNeuralTTSBackend()
        await httpBackend.applyVoicePreferences(voice: "M2", speed: 0.85)
        XCTAssertTrue(httpBackend.backendName.contains("M2"))
        XCTAssertTrue(httpBackend.backendName.contains("0.85x"))

        let avBackend = AVSpeechOutputBackend()
        await avBackend.applyVoicePreferences(voice: "F2", speed: 1.25)
        XCTAssertTrue(avBackend.backendName.contains("1.25x"))

        // 2. Orchestrator setters persist, apply live, and preview toggles speak/stop
        let suiteName = "com.skydive.tests.orchvoice.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let spy = SpyVoiceSpeechOutputBackend()
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-voice-orch-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let orch = SkydiveOrchestrator(
            backend: NoopVoiceLLMBackend(),
            speechInput: NoopVoiceSpeechInputBackend(),
            speechOutput: spy,
            flightRecorder: InteractionFlightRecorder(rootDirectory: dir),
            benchmarksDirectory: dir
        )

        orch.setSpeechVoice(" M1 ", persistTo: defaults)
        orch.setSpeechSpeed(1.5, persistTo: defaults)
        XCTAssertEqual(orch.state.speechVoice, "M1")
        XCTAssertEqual(orch.state.speechSpeed, 1.5, accuracy: 1e-5)
        XCTAssertEqual(SpeechOutputPreferences.loadPersistedVoice(from: defaults), "M1")
        XCTAssertEqual(SpeechOutputPreferences.loadPersistedSpeed(from: defaults), 1.5, accuracy: 1e-5)

        for _ in 0..<20 {
            let count = await spy.appliedCount
            if count >= 2 { break }
            try await Task.sleep(nanoseconds: 20_000_000)
        }
        let lastApplied = await spy.lastApplied
        XCTAssertEqual(lastApplied?.voice, "M1")
        XCTAssertEqual(lastApplied?.speed ?? 0, 1.5, accuracy: 1e-5)

        // First preview speaks sample text; second preview while speaking stops immediately
        await orch.previewSpeechVoice()
        let firstSpoken = await spy.lastSpokenText
        XCTAssertTrue(firstSpoken?.contains("M1") == true)
        XCTAssertTrue(firstSpoken?.contains("1.50") == true)
        XCTAssertTrue(orch.state.isSpeaking)

        await orch.previewSpeechVoice()
        let stops = await spy.stopCount
        XCTAssertEqual(stops, 1)
        XCTAssertFalse(orch.state.isSpeaking)
    }

    // MARK: - Natural Reading Mode Pauses (Chunker, Speed Scaling, Backends & Abort)

    func testSpokenChunksWithPausesStructureAndBoundaries() {
        // 1. Empty, whitespace, and divider-only inputs return []
        XCTAssertTrue(AudioSignalProcessor.splitForSpokenChunksWithPauses("").isEmpty)
        XCTAssertTrue(AudioSignalProcessor.splitForSpokenChunksWithPauses("   \n\t\r\n  ").isEmpty)
        XCTAssertTrue(AudioSignalProcessor.splitForSpokenChunksWithPauses("---\n***\n___\n>   ").isEmpty)

        // 2. Markdown ATX headings (with closing ###), Setext headings, inline **bold** cleanup
        //    without breaking math, and blockquote stripping.
        let markdown = """
        # Welcome Title ##

        > **Important note:** calculate 2 * 3 = 6 before proceeding.

        Setext Heading
        ===

        Subheading
        ---

        Final paragraph here.
        """
        let mdChunks = AudioSignalProcessor.splitForSpokenChunksWithPauses(markdown)
        XCTAssertEqual(mdChunks.map(\.text), [
            "Welcome Title",
            "Important note: calculate 2 * 3 = 6 before proceeding.",
            "Setext Heading",
            "Subheading",
            "Final paragraph here.",
        ])
        XCTAssertEqual(mdChunks.map(\.boundaryAfter), [
            .heading,
            .paragraph,
            .heading,
            .heading,
            .endOfText,
        ])

        // 3. Plain-text Safari/PDF article: standalone title + blank line + multi-sentence paragraph
        //    + colon subtitle + bullet list + numbered list + final paragraph.
        let article = """
        Architecture Overview

        First sentence introduces the system cleanly. Second sentence explains why pauses matter for listening.

        Key Highlights:
        - Distinct pause after headings
        - Crisp beat between bullets
        1. First numbered step
        2. Second numbered step

        Final closing line.
        """
        let artChunks = AudioSignalProcessor.splitForSpokenChunksWithPauses(article, maxCharacters: 114, firstChunkTargetCharacters: 52)
        XCTAssertEqual(artChunks.first?.text, "Architecture Overview")
        XCTAssertEqual(artChunks.first?.boundaryAfter, .heading)
        XCTAssertTrue(artChunks.allSatisfy { !$0.text.isEmpty && $0.text.count <= 114 })
        XCTAssertEqual(artChunks.last?.text, "Final closing line.")
        XCTAssertEqual(artChunks.last?.boundaryAfter, .endOfText)

        let byText = Dictionary(uniqueKeysWithValues: artChunks.map { ($0.text, $0.boundaryAfter) })
        XCTAssertEqual(byText["Key Highlights:"], .heading)
        XCTAssertEqual(byText["Distinct pause after headings"], .lineBreak)
        XCTAssertEqual(byText["Crisp beat between bullets"], .lineBreak)
        XCTAssertEqual(byText["1. First numbered step"], .lineBreak)
        XCTAssertEqual(byText["2. Second numbered step"], .paragraph)
        // Paragraph break before Key Highlights
        let secondSentenceChunk = artChunks.first(where: { $0.text.contains("Second sentence") })
        XCTAssertEqual(secondSentenceChunk?.boundaryAfter, .paragraph)

        // 4. Plain-text ALL CAPS heading immediately followed by body line
        let allCaps = "ABSTRACT\nThis study evaluates reading cadence across technical documents."
        let allCapsChunks = AudioSignalProcessor.splitForSpokenChunksWithPauses(allCaps)
        XCTAssertEqual(allCapsChunks.map(\.text), [
            "ABSTRACT",
            "This study evaluates reading cadence across technical documents.",
        ])
        XCTAssertEqual(allCapsChunks.map(\.boundaryAfter), [.heading, .endOfText])

        // 5. Soft-wrapped PDF prose merges seamlessly without spurious .lineBreak pauses
        let softWrapped = "This sentence wraps across\ntwo lines seamlessly.\n\nAnd after a comma,\nNext line continues."
        let wrappedChunks = AudioSignalProcessor.splitForSpokenChunksWithPauses(softWrapped, maxCharacters: 140, firstChunkTargetCharacters: nil)
        XCTAssertFalse(wrappedChunks.contains(where: { $0.boundaryAfter == .lineBreak }))
        XCTAssertEqual(wrappedChunks.map(\.text), [
            "This sentence wraps across two lines seamlessly.",
            "And after a comma, Next line continues.",
        ])
        XCTAssertEqual(wrappedChunks.map(\.boundaryAfter), [.paragraph, .endOfText])

        // 6. Intra-sentence clause split on long first sentence gets .continuation (0.0s pause)
        let longClause = "First clause wraps up cleanly here; the second clause adds much more explanation about what comes next in the flow."
        let clauseChunks = AudioSignalProcessor.splitForSpokenChunksWithPauses(longClause)
        XCTAssertEqual(clauseChunks.first?.boundaryAfter, .continuation)
        XCTAssertEqual(clauseChunks.first?.pauseAfterSeconds(atSpeed: 1.0), 0.0)
        XCTAssertEqual(clauseChunks.last?.boundaryAfter, .endOfText)

        // 7. Short heading followed by blank line NEVER merges with the next paragraph
        let shortHeading = "Note\n\nWelcome back to Skydive reading mode."
        let shortHeadingChunks = AudioSignalProcessor.splitForSpokenChunksWithPauses(shortHeading)
        XCTAssertEqual(shortHeadingChunks.map(\.text), ["Note", "Welcome back to Skydive reading mode."])
        XCTAssertEqual(shortHeadingChunks.map(\.boundaryAfter), [.heading, .endOfText])

        // 8. joinPreservingBoundaries keeps structural separators for fallback
        let joined = SpokenTextChunk.joinPreservingBoundaries(shortHeadingChunks[...])
        XCTAssertEqual(joined, "Note\n\nWelcome back to Skydive reading mode.")
        let bulletsOnly = AudioSignalProcessor.splitForSpokenChunksWithPauses("- Alpha\n- Beta")
        XCTAssertEqual(SpokenTextChunk.joinPreservingBoundaries(bulletsOnly[...]), "Alpha\nBeta")
    }

    func testSpokenPausePolicySpeedScalingEdgeCases() {
        XCTAssertEqual(SpokenPausePolicy.basePauseSeconds(for: .continuation), 0.0)
        XCTAssertEqual(SpokenPausePolicy.basePauseSeconds(for: .sentence), 0.14)
        XCTAssertEqual(SpokenPausePolicy.basePauseSeconds(for: .lineBreak), 0.30)
        XCTAssertEqual(SpokenPausePolicy.basePauseSeconds(for: .paragraph), 0.50)
        XCTAssertEqual(SpokenPausePolicy.basePauseSeconds(for: .heading), 0.62)
        XCTAssertEqual(SpokenPausePolicy.basePauseSeconds(for: .endOfText), 0.0)

        // Speed clamping: 0.5x scales by capped 1.5x, 2.0x scales by 0.5x, 1.0x is 1.0x
        XCTAssertEqual(SpokenPausePolicy.effectivePauseSeconds(baseSeconds: 0.50, speed: 0.5), 0.75, accuracy: 1e-6)
        XCTAssertEqual(SpokenPausePolicy.effectivePauseSeconds(baseSeconds: 0.50, speed: 1.0), 0.50, accuracy: 1e-6)
        XCTAssertEqual(SpokenPausePolicy.effectivePauseSeconds(baseSeconds: 0.50, speed: 1.05), 0.50 / 1.05, accuracy: 1e-5)
        XCTAssertEqual(SpokenPausePolicy.effectivePauseSeconds(baseSeconds: 0.50, speed: 1.5), 0.50 / 1.5, accuracy: 1e-5)
        XCTAssertEqual(SpokenPausePolicy.effectivePauseSeconds(baseSeconds: 0.50, speed: 2.0), 0.25, accuracy: 1e-6)

        // Invalid speeds fall back to default 1.05x (or clamp to [0.5, 2.0])
        let defaultScaled = SpokenPausePolicy.effectivePauseSeconds(baseSeconds: 0.50, speed: SpeechOutputPreferences.defaultSpeed)
        XCTAssertEqual(SpokenPausePolicy.effectivePauseSeconds(baseSeconds: 0.50, speed: .nan), defaultScaled, accuracy: 1e-6)
        XCTAssertEqual(SpokenPausePolicy.effectivePauseSeconds(baseSeconds: 0.50, speed: .infinity), defaultScaled, accuracy: 1e-6)
        XCTAssertEqual(SpokenPausePolicy.effectivePauseSeconds(baseSeconds: 0.50, speed: -5.0), 0.75, accuracy: 1e-6)
        XCTAssertEqual(SpokenPausePolicy.effectivePauseSeconds(baseSeconds: 0.50, speed: 0.0), 0.75, accuracy: 1e-6)

        // Invalid base pauses return 0.0
        for badBase in [0.0, -1.0, .nan, .infinity, -.infinity] {
            XCTAssertEqual(SpokenPausePolicy.effectivePauseSeconds(baseSeconds: badBase, speed: 1.0), 0.0)
        }
    }

    @MainActor
    func testSupertonic3AndHTTPBackendsExecuteNaturalPausesAndAbortDuringPause() async throws {
        let sample = """
        # Title One

        First paragraph body here.

        - Bullet A
        - Bullet B
        """
        let expectedChunks = AudioSignalProcessor.splitForSpokenChunksWithPauses(sample, maxCharacters: 114, firstChunkTargetCharacters: 52)
        let speed: Float = 1.0
        let expectedPauses = expectedChunks.dropLast().map { $0.pauseAfterSeconds(atSpeed: speed) }.filter { $0 > 0.005 }
        XCTAssertEqual(expectedPauses.count, 3)

        let dummyWAV = PCM16WAVEncoder.encodeMonoWAV(samples: [Float](repeating: 0.0, count: 441), sampleRate: 44_100)

        // 1. Supertonic3NativeANESpeechOutputBackend executes exact pauses (none after final chunk)
        let aneSpy = SpySupertonicEngineController()
        let aneEvents = PlaybackPauseEventLog()
        let aneCfg = Supertonic3ANEConfiguration(modelDirectory: "/nonexistent/supertonic-3-ane", speed: speed)
        let aneBackend = Supertonic3NativeANESpeechOutputBackend(
            configuration: aneCfg,
            engineController: aneSpy,
            testChunkPlayer: { _, _ in
                aneEvents.recordPlay()
            },
            testPauseHandler: { seconds, _ in
                aneEvents.recordPause(seconds)
            }
        )
        await aneBackend.speak(sample, rate: speed)
        for _ in 0..<50 {
            if aneEvents.playCount >= expectedChunks.count { break }
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        try await Task.sleep(nanoseconds: 30_000_000)
        XCTAssertEqual(aneEvents.playCount, expectedChunks.count)
        XCTAssertEqual(aneEvents.pauses.count, expectedPauses.count)
        for (actual, expected) in zip(aneEvents.pauses, expectedPauses) {
            XCTAssertEqual(actual, expected, accuracy: 1e-6)
        }

        // Abort while waiting inside a pause prevents subsequent chunks from playing
        let aneAbortEvents = PlaybackPauseEventLog()
        var anePauseGate: CheckedContinuation<Void, Never>?
        let aneAbortBackend = Supertonic3NativeANESpeechOutputBackend(
            configuration: aneCfg,
            engineController: aneSpy,
            testChunkPlayer: { _, _ in
                aneAbortEvents.recordPlay()
            },
            testPauseHandler: { seconds, _ in
                aneAbortEvents.recordPause(seconds)
                await withCheckedContinuation { cont in
                    anePauseGate = cont
                }
            }
        )
        await aneAbortBackend.speak(sample, rate: speed)
        for _ in 0..<50 {
            if anePauseGate != nil { break }
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        XCTAssertEqual(aneAbortEvents.playCount, 1)
        aneAbortBackend.stopSynchronouslyForImmediateAbort()
        anePauseGate?.resume()
        anePauseGate = nil
        try await Task.sleep(nanoseconds: 40_000_000)
        XCTAssertEqual(aneAbortEvents.playCount, 1, "Abort during pause must not play chunk 2")

        // 2. LocalHTTPNeuralTTSBackend executes exact pauses and aborts cleanly during pause
        let httpEvents = PlaybackPauseEventLog()
        let httpBackend = LocalHTTPNeuralTTSBackend(
            speed: speed,
            maxChunkCharacters: 114,
            firstChunkTargetCharacters: 52,
            testChunkSynthesizer: { _, _, _ in dummyWAV },
            testChunkPlayer: { _, _ in
                httpEvents.recordPlay()
            },
            testPauseHandler: { seconds, _ in
                httpEvents.recordPause(seconds)
            }
        )
        await httpBackend.speak(sample, rate: speed)
        for _ in 0..<50 {
            if httpEvents.playCount >= expectedChunks.count { break }
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        try await Task.sleep(nanoseconds: 30_000_000)
        XCTAssertEqual(httpEvents.playCount, expectedChunks.count)
        XCTAssertEqual(httpEvents.pauses.count, expectedPauses.count)
        for (actual, expected) in zip(httpEvents.pauses, expectedPauses) {
            XCTAssertEqual(actual, expected, accuracy: 1e-6)
        }

        let httpAbortEvents = PlaybackPauseEventLog()
        var httpPauseGate: CheckedContinuation<Void, Never>?
        let httpAbortBackend = LocalHTTPNeuralTTSBackend(
            speed: speed,
            maxChunkCharacters: 114,
            firstChunkTargetCharacters: 52,
            testChunkSynthesizer: { _, _, _ in dummyWAV },
            testChunkPlayer: { _, _ in
                httpAbortEvents.recordPlay()
            },
            testPauseHandler: { seconds, _ in
                httpAbortEvents.recordPause(seconds)
                await withCheckedContinuation { cont in
                    httpPauseGate = cont
                }
            }
        )
        await httpAbortBackend.speak(sample, rate: speed)
        for _ in 0..<50 {
            if httpPauseGate != nil { break }
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        XCTAssertEqual(httpAbortEvents.playCount, 1)
        httpAbortBackend.stopSynchronouslyForImmediateAbort()
        httpPauseGate?.resume()
        httpPauseGate = nil
        try await Task.sleep(nanoseconds: 40_000_000)
        XCTAssertEqual(httpAbortEvents.playCount, 1, "Abort during HTTP pause must not play chunk 2")
    }

    @MainActor
    func testAVSpeechOutputBackendBuildUtterancesSetsPostUtteranceDelay() {
        XCTAssertTrue(AVSpeechOutputBackend.buildUtterances(for: "   \n ", speed: 1.0, rate: 0.5, voice: nil).isEmpty)

        let text = """
        # Section Title

        Paragraph one ends cleanly.

        - Item one
        - Item two
        """
        let utterances = AVSpeechOutputBackend.buildUtterances(for: text, speed: 1.0, rate: 0.5, voice: nil)
        XCTAssertEqual(utterances.map(\.speechString), [
            "Section Title",
            "Paragraph one ends cleanly.",
            "Item one",
            "Item two",
        ])
        XCTAssertEqual(utterances[0].postUtteranceDelay, SpokenPausePolicy.headingSeconds, accuracy: 1e-6)
        XCTAssertEqual(utterances[1].postUtteranceDelay, SpokenPausePolicy.paragraphSeconds, accuracy: 1e-6)
        XCTAssertEqual(utterances[2].postUtteranceDelay, SpokenPausePolicy.lineBreakSeconds, accuracy: 1e-6)
        XCTAssertEqual(utterances[3].postUtteranceDelay, 0.0, accuracy: 1e-6)
        XCTAssertGreaterThan(utterances[0].postUtteranceDelay, utterances[1].postUtteranceDelay)
        XCTAssertGreaterThan(utterances[1].postUtteranceDelay, utterances[2].postUtteranceDelay)
        XCTAssertGreaterThan(utterances[2].postUtteranceDelay, utterances[3].postUtteranceDelay)
    }

    @MainActor
    func testSpeechOutputVolumePreferencesBackendLiveApplicationAndOrchestrator() async throws {
        let suiteName = "com.skydive.tests.speechvol.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        // 1. Default & clamping [0.0, 1.0]
        XCTAssertEqual(SpeechOutputPreferences.loadPersistedVolume(from: defaults), 1.0, accuracy: 1e-6)
        XCTAssertEqual(SpeechOutputPreferences.clampVolume(-0.5), 0.0, accuracy: 1e-6)
        XCTAssertEqual(SpeechOutputPreferences.clampVolume(0.0), 0.0, accuracy: 1e-6)
        XCTAssertEqual(SpeechOutputPreferences.clampVolume(0.65), 0.65, accuracy: 1e-6)
        XCTAssertEqual(SpeechOutputPreferences.clampVolume(1.5), 1.0, accuracy: 1e-6)
        XCTAssertEqual(SpeechOutputPreferences.clampVolume(.nan), 1.0, accuracy: 1e-6)
        XCTAssertEqual(SpeechOutputPreferences.clampVolume(.infinity), 1.0, accuracy: 1e-6)

        SpeechOutputPreferences.persistVolume(0.45, to: defaults)
        XCTAssertEqual(SpeechOutputPreferences.loadPersistedVolume(from: defaults), 0.45, accuracy: 1e-6)
        XCTAssertEqual(
            SpeechOutputPreferences.resolveVolume(environment: ["SKYDIVE_TTS_VOLUME": "0.30"], defaults: defaults),
            0.30,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            SpeechOutputPreferences.resolveVolume(environment: ["SKYDIVE_TTS_VOLUME": "bad"], defaults: defaults),
            0.45,
            accuracy: 1e-6
        )

        // 2. AVSpeechOutputBackend propagates clamped volume to every utterance
        let utterances = AVSpeechOutputBackend.buildUtterances(
            for: "# Heading\n\nBody text.",
            speed: 1.0,
            rate: 0.5,
            volume: 0.40,
            voice: nil
        )
        XCTAssertEqual(utterances.count, 2)
        for u in utterances {
            XCTAssertEqual(u.volume, 0.40, accuracy: 1e-6)
        }

        // 3. Supertonic 3 ANE & HTTP backends apply volume live and clamp invalid values
        let aneCfg = Supertonic3ANEConfiguration(modelDirectory: "/nonexistent/supertonic-3-ane")
        let aneBackend = Supertonic3NativeANESpeechOutputBackend(configuration: aneCfg, volume: 0.80)
        XCTAssertEqual(aneBackend.currentOutputVolume, 0.80, accuracy: 1e-6)
        await aneBackend.applyOutputVolume(0.25)
        XCTAssertEqual(aneBackend.currentOutputVolume, 0.25, accuracy: 1e-6)
        await aneBackend.applyOutputVolume(9.0)
        XCTAssertEqual(aneBackend.currentOutputVolume, 1.0, accuracy: 1e-6)

        let httpBackend = LocalHTTPNeuralTTSBackend(volume: 0.70)
        XCTAssertEqual(httpBackend.currentOutputVolume, 0.70, accuracy: 1e-6)
        await httpBackend.applyOutputVolume(-1.0)
        XCTAssertEqual(httpBackend.currentOutputVolume, 0.0, accuracy: 1e-6)

        // 4. Orchestrator setSpeechVolume persists and pushes live to speechOutput
        let spy = SpyVoiceSpeechOutputBackend()
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-vol-orch-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let orch = SkydiveOrchestrator(
            backend: NoopVoiceLLMBackend(),
            speechInput: NoopVoiceSpeechInputBackend(),
            speechOutput: spy,
            flightRecorder: InteractionFlightRecorder(rootDirectory: dir),
            benchmarksDirectory: dir
        )
        orch.setSpeechVolume(0.35, persistTo: defaults)
        XCTAssertEqual(orch.state.speechVolume, 0.35, accuracy: 1e-6)
        XCTAssertEqual(SpeechOutputPreferences.loadPersistedVolume(from: defaults), 0.35, accuracy: 1e-6)
        for _ in 0..<20 {
            let vol = await spy.lastVolume
            if vol != nil { break }
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        let appliedVol = await spy.lastVolume
        XCTAssertEqual(appliedVol ?? -1, 0.35, accuracy: 1e-6)
    }
}

@MainActor
private final class PlaybackPauseEventLog {
    private(set) var playCount = 0
    private(set) var pauses: [Double] = []

    func recordPlay() {
        playCount += 1
    }

    func recordPause(_ seconds: Double) {
        pauses.append(seconds)
    }
}

private actor SpyVoiceSpeechOutputBackend: SpeechOutputBackend {
    nonisolated let backendName = "SpyVoiceTTS"
    private(set) var speaking = false
    private(set) var lastApplied: (voice: String, speed: Float)?
    private(set) var lastVolume: Float?
    private(set) var appliedCount = 0
    private(set) var lastSpokenText: String?
    private(set) var stopCount = 0

    var isSpeaking: Bool { speaking }

    func speak(_ text: String, rate: Float?) async {
        lastSpokenText = text
        speaking = true
    }

    func stopImmediately() async {
        stopCount += 1
        speaking = false
    }

    func applyVoicePreferences(voice: String, speed: Float) async {
        lastApplied = (voice, speed)
        appliedCount += 1
    }

    func applyOutputVolume(_ volume: Float) async {
        lastVolume = volume
    }
}

private struct NoopVoiceLLMBackend: StochasticModelBackend {
    let backendName = "NoopVoiceLLM"
    func checkHealth() async -> StochasticBackendStatus {
        StochasticBackendStatus(backendName: backendName, isAvailable: false, detail: "noop")
    }
    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        throw StochasticBackendError.invalidResponse("noop")
    }
}

private actor SpySupertonicEngineController: Supertonic3ANEEngineControlling {
    private(set) var synthesizedTexts: [String] = []
    private(set) var prewarmCount = 0
    private(set) var unloadCount = 0

    func prewarm() async {
        prewarmCount += 1
    }

    func synthesizeWAV(text: String, voice: String?, speed: Float?) async -> Data? {
        synthesizedTexts.append(text)
        // Produce 0.3s of quiet valid 44.1 kHz mono PCM16 WAV so AVAudioPlayer plays long enough for Chunk 1 to pipeline.
        let samples = [Float](repeating: 0.0, count: 13_230)
        return PCM16WAVEncoder.encodeMonoWAV(samples: samples, sampleRate: 44_100)
    }

    func unloadModels() async {
        unloadCount += 1
    }
}

private actor NoopVoiceSpeechInputBackend: SpeechInputBackend {
    nonisolated let backendName = "NoopVoiceSTT"
    func startListening(onEvent: @escaping @Sendable (SpeechInputEvent) -> Void) async throws {}
    func stopListening() async {}
    func cancel() async {}
}
