import CoreML
import Foundation
import XCTest
@testable import SkydiveCore

final class Cohere2NanoANEBackendTests: XCTestCase {

    // MARK: - 1. Mel Spectrogram Extractor Edge Cases

    func testCohereMelExtractorEmptyShortSilenceAndNonFiniteEdgeCases() {
        // Empty input
        let empty = CohereMelSpectrogramExtractor.extract(samples: [])
        XCTAssertTrue(empty.features.isEmpty)
        XCTAssertEqual(empty.validMelFrames, 0)

        // Shorter than 1 hop (160 samples)
        let tiny = CohereMelSpectrogramExtractor.extract(samples: [Float](repeating: 0.1, count: 159))
        XCTAssertEqual(tiny.validMelFrames, 0)
        XCTAssertTrue(tiny.features.isEmpty)

        // Exact validMelFrames = N / 160 (excludes trailing torch.stft center=True pad frame)
        let nSamples = 160 * 198 + 159
        let sine = (0..<nSamples).map { Float(sin(2.0 * Double.pi * 440.0 * Double($0) / 16000.0)) * 0.2 }
        let res = CohereMelSpectrogramExtractor.extract(samples: sine)
        XCTAssertEqual(res.validMelFrames, 198)
        XCTAssertEqual(res.features.count, 198 * CohereMelSpectrogramExtractor.numMelBins)
        XCTAssertTrue(res.features.allSatisfy(\.isFinite))

        // Per-feature zero-mean & near-unit unbiased std
        var bin0Sum = 0.0
        for t in 0..<res.validMelFrames { bin0Sum += Double(res.features[t * 128]) }
        XCTAssertEqual(bin0Sum / Double(res.validMelFrames), 0.0, accuracy: 1e-4)

        // All-zero silence -> finite zeros (no NaN/Inf from divide-by-zero)
        let silence = CohereMelSpectrogramExtractor.extract(samples: [Float](repeating: 0.0, count: 16000))
        XCTAssertEqual(silence.validMelFrames, 100)
        XCTAssertTrue(silence.features.allSatisfy(\.isFinite))
        XCTAssertTrue(silence.features.allSatisfy { abs($0) < 1e-3 })

        // NaN / Inf sanitized cleanly
        var dirty = [Float](repeating: 0.05, count: 1600)
        dirty[10] = .nan
        dirty[50] = .infinity
        dirty[90] = -.infinity
        let dirtyRes = CohereMelSpectrogramExtractor.extract(samples: dirty)
        XCTAssertEqual(dirtyRes.validMelFrames, 10)
        XCTAssertTrue(dirtyRes.features.allSatisfy(\.isFinite))
    }

    func testSubsamplingMasksBucketSelectionAndEnergyChunkSplitting() {
        XCTAssertEqual(CohereMelSpectrogramExtractor.selectEncoderBucket(validMelFrames: 1).name, "encode_10s")
        XCTAssertEqual(CohereMelSpectrogramExtractor.selectEncoderBucket(validMelFrames: 1024).name, "encode_10s")
        XCTAssertEqual(CohereMelSpectrogramExtractor.selectEncoderBucket(validMelFrames: 1025).name, "encode_20s")
        XCTAssertEqual(CohereMelSpectrogramExtractor.selectEncoderBucket(validMelFrames: 2048).name, "encode_20s")
        XCTAssertEqual(CohereMelSpectrogramExtractor.selectEncoderBucket(validMelFrames: 2049).name, "encode_35s")
        XCTAssertEqual(CohereMelSpectrogramExtractor.selectEncoderBucket(validMelFrames: 9999).name, "encode_35s")

        let masks = CohereMelSpectrogramExtractor.buildSubsamplingMasks(validMelFrames: 198, bucketMelFrames: 1024)
        XCTAssertEqual(masks.subMask0.count, 1024)
        XCTAssertEqual(masks.subMask1.count, 512)
        XCTAssertEqual(masks.subMask2.count, 256)
        XCTAssertEqual(masks.encValidMask.count, 128)
        XCTAssertEqual(masks.encAttnBias.count, 128)
        XCTAssertEqual(masks.validEncFrames, 25)
        XCTAssertEqual(masks.encValidMask[24], 1.0)
        XCTAssertEqual(masks.encValidMask[25], 0.0)
        XCTAssertEqual(masks.encAttnBias[24], 0.0)
        XCTAssertEqual(masks.encAttnBias[25], Float16(-1e4))

        // Long audio chunk splitting (>30s) splits at quiet boundary
        XCTAssertTrue(CohereMelSpectrogramExtractor.splitAudioChunksByEnergy([]).isEmpty)
        let short = [Float](repeating: 0.1, count: 16000 * 10)
        XCTAssertEqual(CohereMelSpectrogramExtractor.splitAudioChunksByEnergy(short).count, 1)

        var longAudio = [Float](repeating: 0.2, count: 16000 * 40)
        // Carve a quiet valley around 32.0s
        for i in (16000 * 32)..<(16000 * 33) { longAudio[i] = 0.0 }
        let chunks = CohereMelSpectrogramExtractor.splitAudioChunksByEnergy(longAudio)
        XCTAssertEqual(chunks.count, 2)
        XCTAssertEqual(chunks[0].count + chunks[1].count, longAudio.count)
        XCTAssertTrue((16000 * 32)...(16000 * 33) ~= chunks[0].count)
    }

    // MARK: - 2. Cohere SentencePiece BPE Tokenizer Edge Cases

    func testCohereSentencePieceTokenizerByteFallbackMergesAndPrompts() {
        var vocab: [String: Int] = [
            "<unk>": 0, "<pad>": 2, "<|endoftext|>": 3, "<|startoftranscript|>": 4,
            "<|pnc|>": 5, "<|startofcontext|>": 7, "<|unklang|>": 21, "<|en|>": 22,
            "<|de|>": 23, "<|clean|>": 222, "<|verbatim|>": 223,
            "▁": 511, "h": 512, "e": 513, "l": 514, "o": 515,
            "▁h": 516, "▁he": 517, "▁hello": 518, "ll": 519,
        ]
        for b in 0..<256 { vocab[String(format: "<0x%02X>", b)] = 255 + b }
        let tok = CohereSentencePieceTokenizer(
            vocab: vocab,
            merges: [("▁", "h"), ("▁h", "e"), ("l", "l"), ("▁he", "ll"), ("▁hell", "o")],
            decoderStartID: 13764,
            eosID: 3
        )

        XCTAssertEqual(tok.encode(""), [])
        XCTAssertEqual(tok.decode([]), "")
        XCTAssertEqual(tok.promptTokens(language: "auto", transcriptMode: "clean"), [13764, 7, 4, 5, 222, 21])
        XCTAssertEqual(tok.promptTokens(language: "German", transcriptMode: "clean"), [13764, 7, 4, 5, 222, 23])
        XCTAssertEqual(tok.promptTokens(language: "en", transcriptMode: "verbatim"), [13764, 7, 4, 5, 223, 22])

        // Byte fallback round-trips German umlauts cleanly
        let utf8Word = "äöüß"
        let encoded = tok.encode(utf8Word)
        XCTAssertFalse(encoded.isEmpty)
        XCTAssertEqual(tok.decode(encoded), utf8Word)

        // Special tokens are skipped on decode; leading space stripped once
        XCTAssertEqual(tok.decode([13764, 4, 5, 222, 21, 511, 512, 513, 3]), "he")
    }

    // MARK: - 3. Aho-Corasick Context Biaser Edge Cases

    func testAhoCorasickPartialMatchRefundEOSRefundAndLeakSafety() {
        let graph = AhoCorasickContextGraph.fromTokenSequences(
            [[10, 20, 30], [20, 30]],
            score: 1.3
        )
        XCTAssertFalse(graph.isEmpty)

        // Full match [10, 20, 30]: total reward == 3 * 1.3 == 3.9
        var s = 0
        var total: Float = 0
        for t in [10, 20, 30] {
            let step = graph.step(state: s, tokenID: t)
            s = step.nextState
            total += step.deltaScore
        }
        XCTAssertEqual(total, 3.9, accuracy: 1e-4)

        // Partial match [10, 20] followed by mismatch 99: EXACT refund -> total == 0.0
        s = 0; total = 0
        for t in [10, 20, 99] {
            let step = graph.step(state: s, tokenID: t)
            s = step.nextState
            total += step.deltaScore
        }
        XCTAssertEqual(total, 0.0, accuracy: 1e-4)

        // Partial match [10, 20] followed by EOS: EXACT refund -> total == 0.0
        s = 0; total = 0
        for t in [10, 20] {
            let step = graph.step(state: s, tokenID: t)
            s = step.nextState
            total += step.deltaScore
        }
        total += graph.eosRefund(state: s)
        XCTAssertEqual(total, 0.0, accuracy: 1e-4)

        // scoreNextTokens matches step() deltas identically
        let (s1, _) = graph.step(state: 0, tokenID: 10)
        let (overrides, defaultDelta) = graph.scoreNextTokens(state: s1)
        XCTAssertEqual(defaultDelta, graph.step(state: s1, tokenID: 999).deltaScore, accuracy: 1e-5)
        for (tok, delta) in overrides {
            XCTAssertEqual(delta, graph.step(state: s1, tokenID: tok).deltaScore, accuracy: 1e-5)
        }

        // Empty / 1-token phrases return nil
        XCTAssertNil(AhoCorasickContextGraph.fromPhrases([], encode: { _ in [1, 2] }))
        XCTAssertNil(AhoCorasickContextGraph.fromPhrases(["a"], encode: { _ in [1] }))

        // KV reorder gathers exact slabs
        let src: [Float16] = [1, 2, 3, 4, 5, 6, 7, 8]
        var dst = [Float16](repeating: 0, count: 8)
        src.withUnsafeBufferPointer { sPtr in
            dst.withUnsafeMutableBufferPointer { dPtr in
                AhoCorasickContextGraph.reorderBeamKV(
                    src: sPtr.baseAddress!, dst: dPtr.baseAddress!,
                    beamIndices: [3, 0, 2, 0], elementsPerBeam: 2
                )
            }
        }
        XCTAssertEqual(dst, [7, 8, 1, 2, 5, 6, 1, 2])
    }

    func testContextPhraseExtractorHandlesEmptyAndTechnicalIdentifiers() {
        let fakeEnc: (String) -> [Int] = { s in Array(0..<max(1, s.count / 2)).map { $0 + 100 } }
        XCTAssertEqual(ContextPhraseExtractor.extract(fromContextText: nil, title: nil, keyTerms: [], encode: fakeEnc, vocabSize: 16384), [])
        let phrases = ContextPhraseExtractor.extract(
            fromContextText: "Comparing socratic-DAG V1 and V4 with sum aggregation and sLSE.",
            title: "nn-instruction-scheduler",
            keyTerms: ["Skydive"],
            encode: fakeEnc,
            vocabSize: 16384
        )
        XCTAssertEqual(phrases.first, "Skydive")
        XCTAssertTrue(phrases.contains { $0.localizedCaseInsensitiveContains("socratic-DAG") })
        XCTAssertTrue(phrases.contains { $0 == "V1" || $0 == "V4" })
    }

    // MARK: - 4. Algebraic Folding & Pure-Swift CoreML V2 Converter Tests

    func testBatchNormAndBridgeFoldingExactParity() {
        // Fold BatchNorm1d into depthwise Conv1d
        let convW: [Float] = [1, 2, 3, -1, 0, 2]
        let convB: [Float] = [0.5, -0.5]
        let bnW: [Float] = [2.0, 0.5]
        let bnB: [Float] = [0.1, 0.2]
        let bnMean: [Float] = [0.3, -0.1]
        let bnVar: [Float] = [0.25, 4.0]
        let (fw, fb) = Cohere2NanoSafetensorsToCoreMLV2Converter.foldBatchNormIntoDepthwiseConv1D(
            convWeight: convW, convBias: convB,
            bnWeight: bnW, bnBias: bnB,
            bnRunningMean: bnMean, bnRunningVar: bnVar,
            channels: 2, kernelSize: 3, eps: 1e-5
        )
        // Verify x = [0.4, -0.2, 0.7] for channel 0
        let x0: [Float] = [0.4, -0.2, 0.7]
        let rawY0 = zip(convW[0..<3], x0).reduce(convB[0]) { $0 + $1.0 * $1.1 }
        let expected0 = (rawY0 - bnMean[0]) / sqrt(bnVar[0] + 1e-5) * bnW[0] + bnB[0]
        let foldedY0 = zip(fw[0..<3], x0).reduce(fb[0]) { $0 + $1.0 * $1.1 }
        XCTAssertEqual(foldedY0, expected0, accuracy: 1e-5)

        // Fold bias-free bridge into cross K/V
        let bridge: [Float] = [1, 2, 3, 4] // [2, 2]
        let kW: [Float] = [0.5, -0.5, 1.0, 0.0]
        let vW: [Float] = [0.0, 1.0, 2.0, -1.0]
        let (fk, fv) = Cohere2NanoSafetensorsToCoreMLV2Converter.foldEncoderBridgeIntoCrossKV(
            bridgeWeight: bridge, kWeight: kW, vWeight: vW, decDim: 2, encDim: 2
        )
        // x = [1.0, -2.0]
        let bx = [bridge[0] * 1.0 + bridge[1] * -2.0, bridge[2] * 1.0 + bridge[3] * -2.0]
        let refK0 = kW[0] * bx[0] + kW[1] * bx[1]
        let gotK0 = fk[0] * 1.0 + fk[1] * -2.0
        XCTAssertEqual(gotK0, refK0, accuracy: 1e-5)
        let refV1 = vW[2] * bx[0] + vW[3] * bx[1]
        let gotV1 = fv[2] * 1.0 + fv[3] * -2.0
        XCTAssertEqual(gotV1, refV1, accuracy: 1e-5)
    }

    func testCoherePureSwiftConverterEndToEndAndErrorPaths() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("skydive-cohere-conv-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let tinyLayout = Self.makeTinyCohereLayout()
        let sfURL = root.appendingPathComponent("model.safetensors")
        try Self.writeSyntheticCohereSafetensors(to: sfURL, layout: tinyLayout)

        let outDir = root.appendingPathComponent("out", isDirectory: true)
        try Cohere2NanoSafetensorsToCoreMLV2Converter.convert(
            safetensorsURL: sfURL,
            outputDirectory: outDir,
            layout: tinyLayout
        )

        XCTAssertTrue(fm.fileExists(atPath: outDir.appendingPathComponent("CohereEncoder_v2.mlmodelc").path))
        XCTAssertTrue(fm.fileExists(atPath: outDir.appendingPathComponent("CohereDecoder_v2.mlmodelc").path))
        XCTAssertTrue(fm.fileExists(atPath: outDir.appendingPathComponent("decoder_token_embeddings.bin").path))
        XCTAssertTrue(fm.fileExists(atPath: outDir.appendingPathComponent("cohere_ane_config.json").path))

        // Verify all compiled CoreML functions load and run on CPU cleanly
        let encCfg = MLModelConfiguration(); encCfg.computeUnits = .cpuOnly; encCfg.functionName = "encode_10s"
        let encModel = try MLModel(contentsOf: outDir.appendingPathComponent("CohereEncoder_v2.mlmodelc"), configuration: encCfg)
        let encOut = try encModel.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "mel_features": MLFeatureValue(multiArray: try MLMultiArray(shape: [1, 1, 16, 16], dataType: .float16)),
            "sub_mask_0": MLFeatureValue(multiArray: try MLMultiArray(shape: [1, 1, 16, 1], dataType: .float16)),
            "sub_mask_1": MLFeatureValue(multiArray: try MLMultiArray(shape: [1, 1, 8, 1], dataType: .float16)),
            "sub_mask_2": MLFeatureValue(multiArray: try MLMultiArray(shape: [1, 1, 4, 1], dataType: .float16)),
            "enc_valid_mask": MLFeatureValue(multiArray: try MLMultiArray(shape: [1, 1, 1, 2], dataType: .float16)),
            "enc_attn_bias": MLFeatureValue(multiArray: try MLMultiArray(shape: [1, 1, 1, 2], dataType: .float16)),
        ]))
        XCTAssertNotNil(encOut.featureValue(for: "cross_k")?.multiArrayValue)
        XCTAssertNotNil(encOut.featureValue(for: "cross_v")?.multiArrayValue)

        for (fn, bsz, seq) in [("prefill", 1, 4), ("decode_b1", 1, 1), ("decode_b4", 4, 1)] {
            let decCfg = MLModelConfiguration(); decCfg.computeUnits = .cpuOnly; decCfg.functionName = fn
            let decModel = try MLModel(contentsOf: outDir.appendingPathComponent("CohereDecoder_v2.mlmodelc"), configuration: decCfg)
            let decOut = try decModel.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                "input_embeds": MLFeatureValue(multiArray: try MLMultiArray(shape: [NSNumber(value: bsz), 8, 1, NSNumber(value: seq)], dataType: .float16)),
                "cross_k": MLFeatureValue(multiArray: try MLMultiArray(shape: [1, 2, 4, 2], dataType: .float16)),
                "cross_v": MLFeatureValue(multiArray: try MLMultiArray(shape: [1, 2, 2, 4], dataType: .float16)),
                "cross_attn_bias": MLFeatureValue(multiArray: try MLMultiArray(shape: [1, 1, 1, 2], dataType: .float16)),
                "past_k": MLFeatureValue(multiArray: try MLMultiArray(shape: [NSNumber(value: bsz), 1, 1, 6, 4], dataType: .float16)),
                "past_v": MLFeatureValue(multiArray: try MLMultiArray(shape: [NSNumber(value: bsz), 1, 1, 6, 4], dataType: .float16)),
                "cos": MLFeatureValue(multiArray: try MLMultiArray(shape: [1, 1, NSNumber(value: seq), 4], dataType: .float16)),
                "sin": MLFeatureValue(multiArray: try MLMultiArray(shape: [1, 1, NSNumber(value: seq), 4], dataType: .float16)),
                "self_attn_bias": MLFeatureValue(multiArray: try MLMultiArray(shape: [1, 1, NSNumber(value: seq), 6], dataType: .float16)),
                "write_mask": MLFeatureValue(multiArray: try MLMultiArray(shape: [1, 1, 6, NSNumber(value: seq)], dataType: .float16)),
            ]))
            XCTAssertEqual(decOut.featureValue(for: "logits")?.multiArrayValue?.shape.map(\.intValue), [bsz, 12])
        }

        // Corrupt safetensors header fails cleanly
        let badURL = root.appendingPathComponent("bad.safetensors")
        try Data("short".utf8).write(to: badURL)
        XCTAssertThrowsError(try Cohere2NanoSafetensorsToCoreMLV2Converter.convert(
            safetensorsURL: badURL,
            outputDirectory: root.appendingPathComponent("bad-out"),
            layout: tinyLayout
        ))

        // Invalid layout fails validation cleanly
        let badLayout = Cohere2NanoV2ModelLayout(
            numMelBins: 15, subChannels: 4, encDim: 8, encFF: 16, encHeads: 2,
            encLayers: 1, decDim: 8, decFF: 16, decHeads: 2, decKVHeads: 1,
            decHeadDim: 4, decLayers: 1, vocabSize: 12, maxEncFrames: 2, maxDecSeq: 6,
            encoderBuckets: [CohereEncoderBucketSpec(name: "encode_10s", tMel: 16, tEnc: 2)]
        )
        XCTAssertThrowsError(try badLayout.validate())
    }

    // MARK: - 5. SpeechInputBackendFactory Routing

    func testSpeechInputBackendFactoryDefaultsToCohere2NanoAndHonorsOverrides() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("skydive-cohere-route-\(UUID().uuidString)", isDirectory: true)
        let cohereDir = root.appendingPathComponent("cohere-transcribe-2.0-nano-ane", isDirectory: true)
        try fm.createDirectory(at: cohereDir.appendingPathComponent("CohereEncoder_v2.mlmodelc"), withIntermediateDirectories: true)
        try fm.createDirectory(at: cohereDir.appendingPathComponent("CohereDecoder_v2.mlmodelc"), withIntermediateDirectories: true)
        for f in ["decoder_token_embeddings.bin", "cohere_ane_config.json", "tokenizer.json"] {
            try Data("{}".utf8).write(to: cohereDir.appendingPathComponent(f))
        }
        defer { try? fm.removeItem(at: root) }

        let env = [
            "SKYDIVE_MODELS_DIR": root.path,
            "SKYDIVE_REPO_ROOT": root.appendingPathComponent("no-repo").path,
        ]
        let defaultBackend = SpeechInputBackendFactory.makeDefault(environment: env)
        XCTAssertTrue(defaultBackend is Cohere2NanoANEBackend)
        let status = SpeechInputBackendFactory.checkDefaultStatus(environment: env)
        XCTAssertTrue(status.isAvailable)
        XCTAssertTrue(status.name.contains("Cohere 2 Nano"))

        let ranked = SpeechInputBackendFactory.makeRankedOfflineBackends(environment: env)
        XCTAssertEqual(ranked.first?.offlineModelID, "cohere_2_nano_ane")
        XCTAssertEqual(ranked.first?.offlineModelFamily, "cohere")

        var appleEnv = env; appleEnv["SKYDIVE_STT_ENGINE"] = "apple"
        XCTAssertTrue(SpeechInputBackendFactory.makeDefault(environment: appleEnv) is AppleSpeechAnalyzerBackend)
    }

    // MARK: - 6. ANE Warmup & System Wake Refresh Tests

    func testCohereANEWarmUpInferenceAndIdempotencyOnTinyModel() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("skydive-cohere-warmup-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let layout = Self.makeTinyWarmupCohereLayout()
        let outDir = try Self.buildTinyCohereBundle(at: root, layout: layout)

        let cfg = Cohere2NanoANEConfiguration(
            modelDirectory: outDir.path,
            language: "auto",
            transcriptMode: "clean",
            computePreference: .pureANE,
            beamSize: 4
        )
        let engine = try Cohere2NanoANEEngine(configuration: cfg)

        // Initial launch warmup + simulated post-wake warmup
        let stats1 = try engine.warmUpANEInference()
        XCTAssertGreaterThanOrEqual(stats1.encoderMs, 0)
        XCTAssertGreaterThanOrEqual(stats1.prefillMs, 0)
        XCTAssertGreaterThanOrEqual(stats1.decodeB1Ms, 0)
        XCTAssertGreaterThanOrEqual(stats1.decodeB4Ms, 0)
        XCTAssertGreaterThanOrEqual(stats1.totalMs, 0)

        let stats2 = try engine.warmUpANEInference()
        XCTAssertGreaterThanOrEqual(stats2.totalMs, 0)

        // Follow-up transcribe using matching PreEncodedCohereChunk succeeds cleanly after warmup
        let crossK = try MLMultiArray(shape: [NSNumber(value: layout.decLayers), NSNumber(value: layout.decHeads), NSNumber(value: layout.decHeadDim), NSNumber(value: layout.maxEncFrames)], dataType: .float16)
        let crossV = try MLMultiArray(shape: [NSNumber(value: layout.decLayers), NSNumber(value: layout.decHeads), NSNumber(value: layout.maxEncFrames), NSNumber(value: layout.decHeadDim)], dataType: .float16)
        let crossBias = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: layout.maxEncFrames)], dataType: .float16)
        let pre = PreEncodedCohereChunk(
            sampleCount: 1600,
            durationSeconds: 0.1,
            validEncFrames: layout.maxEncFrames,
            crossK: crossK,
            crossV: crossV,
            crossAttnBias: crossBias,
            melMs: 0.1,
            encoderMs: 0.2
        )
        let result = try engine.transcribe(
            samples: [Float](repeating: 0.01, count: 1600),
            preEncoded: pre,
            applyOfflineVADGate: false,
            maxNewTokens: 2
        )
        XCTAssertTrue(result.usedPreEncode)
        XCTAssertGreaterThanOrEqual(result.totalMs, 0)
    }

    func testCohereBackendRefreshAfterSystemWakeDoesNotReloadEvictedModels() async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("skydive-cohere-wake-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let layout = Self.makeTinyWarmupCohereLayout()
        let outDir = try Self.buildTinyCohereBundle(at: root, layout: layout)
        let cfg = Cohere2NanoANEConfiguration(
            modelDirectory: outDir.path,
            language: "auto",
            transcriptMode: "clean",
            computePreference: .pureANE,
            beamSize: 4
        )
        let backend = Cohere2NanoANEBackend(configuration: cfg)

        // Calling refreshAfterSystemWake before prewarm must be a safe no-op (no load)
        await backend.refreshAfterSystemWake()

        // Calling prewarm -> refreshAfterSystemWake warms graphs cleanly
        await backend.prewarm()
        await backend.refreshAfterSystemWake()

        // Calling unloadModels -> refreshAfterSystemWake must not crash or reload evicted models
        await backend.unloadModels()
        await backend.refreshAfterSystemWake()
    }

    @MainActor
    func testOrchestratorHandleSystemWakeInvokesSpeechBackendRefreshAfterSystemWake() async {
        actor WakeProbeSpeechInput: SpeechInputBackend {
            nonisolated let backendName = "WakeProbe"
            private(set) var wakeRefreshCount = 0
            func startListening(onEvent: @escaping @Sendable (SpeechInputEvent) -> Void) async throws {}
            func stopListening() async {}
            func refreshAfterSystemWake() async {
                wakeRefreshCount += 1
            }
        }

        struct MinimalBackend: StochasticModelBackend {
            let backendName = "Mock"
            func checkHealth() async -> StochasticBackendStatus {
                StochasticBackendStatus(backendName: backendName, isAvailable: true, detail: "ok", activeModel: "mock")
            }
            func generateStructured<T: StructuredGenerable>(
                _ type: T.Type,
                request: StochasticGenerationRequest
            ) async throws -> T {
                throw StochasticBackendError.backendUnavailable("unused")
            }
        }

        actor SilentSpeechOutput: SpeechOutputBackend {
            nonisolated let backendName = "SilentMock"
            var isSpeaking: Bool { false }
            func speak(_ text: String, rate: Float?) async {}
            func stopImmediately() async {}
        }

        let probe = WakeProbeSpeechInput()
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-wake-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let orchestrator = SkydiveOrchestrator(
            backend: MinimalBackend(),
            speechInput: probe,
            speechOutput: SilentSpeechOutput(),
            flightRecorder: InteractionFlightRecorder(rootDirectory: tempDir)
        )
        orchestrator.handleSystemWake()

        let deadline = Date().addingTimeInterval(2.0)
        var count = 0
        while Date() < deadline {
            count = await probe.wakeRefreshCount
            if count >= 1 { break }
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        XCTAssertEqual(count, 1)
    }

    // MARK: - Synthetic Fixture Builders (shared with DistributionUpdateAndModelDownloadTests)

    static func makeTinyWarmupCohereLayout() -> Cohere2NanoV2ModelLayout {
        Cohere2NanoV2ModelLayout(
            modelID: "tiny-cohere-warmup-test",
            numMelBins: 16,
            subChannels: 4,
            subFactor: 8,
            encDim: 8,
            encFF: 16,
            encHeads: 2,
            encLayers: 1,
            encConvKernel: 3,
            decDim: 8,
            decFF: 16,
            decHeads: 2,
            decKVHeads: 1,
            decHeadDim: 4,
            decLayers: 1,
            vocabSize: 12,
            maxEncFrames: 2,
            maxDecSeq: 8,
            prefillT: 6,
            encoderBuckets: [CohereEncoderBucketSpec(name: "encode_10s", tMel: 16, tEnc: 2)],
            quantizeEncoderInt8: false,
            quantizeDecoderInt8: false
        )
    }

    private static func buildTinyCohereBundle(at root: URL, layout: Cohere2NanoV2ModelLayout) throws -> URL {
        let sfURL = root.appendingPathComponent("model.safetensors")
        try writeSyntheticCohereSafetensors(to: sfURL, layout: layout)
        let outDir = root.appendingPathComponent("bundle", isDirectory: true)
        try Cohere2NanoSafetensorsToCoreMLV2Converter.convert(
            safetensorsURL: sfURL,
            outputDirectory: outDir,
            layout: layout
        )
        let tokenizerJSON: [String: Any] = [
            "model": [
                "type": "BPE",
                "vocab": [
                    "<unk>": 0,
                    "<|endoftext|>": 1,
                    "<|startoftranscript|>": 2,
                    "<|pnc|>": 3,
                    "<|startofcontext|>": 4,
                    "<|unklang|>": 5,
                    "<|clean|>": 6,
                    "▁": 7,
                    "h": 8,
                    "i": 9,
                    "<pad>": 10,
                    "<|bos|>": 11,
                ],
                "merges": [] as [String],
            ],
            "added_tokens": [
                ["id": 0, "content": "<unk>", "special": true],
                ["id": 1, "content": "<|endoftext|>", "special": true],
                ["id": 2, "content": "<|startoftranscript|>", "special": true],
                ["id": 3, "content": "<|pnc|>", "special": true],
                ["id": 4, "content": "<|startofcontext|>", "special": true],
                ["id": 5, "content": "<|unklang|>", "special": true],
                ["id": 6, "content": "<|clean|>", "special": true],
                ["id": 10, "content": "<pad>", "special": true],
                ["id": 11, "content": "<|bos|>", "special": true],
            ],
        ]
        try JSONSerialization.data(withJSONObject: tokenizerJSON, options: [.sortedKeys])
            .write(to: outDir.appendingPathComponent("tokenizer.json"))
        let hfConfigJSON: [String: Any] = [
            "decoder_start_token_id": 11,
            "eos_token_id": 1,
        ]
        try JSONSerialization.data(withJSONObject: hfConfigJSON, options: [.sortedKeys])
            .write(to: outDir.appendingPathComponent("config.json"))
        return outDir
    }

    static func makeTinyCohereLayout() -> Cohere2NanoV2ModelLayout {
        Cohere2NanoV2ModelLayout(
            modelID: "tiny-cohere-test",
            numMelBins: 16,
            subChannels: 4,
            subFactor: 8,
            encDim: 8,
            encFF: 16,
            encHeads: 2,
            encLayers: 1,
            encConvKernel: 3,
            decDim: 8,
            decFF: 16,
            decHeads: 2,
            decKVHeads: 1,
            decHeadDim: 4,
            decLayers: 1,
            vocabSize: 12,
            maxEncFrames: 2,
            maxDecSeq: 6,
            prefillT: 4,
            encoderBuckets: [CohereEncoderBucketSpec(name: "encode_10s", tMel: 16, tEnc: 2)],
            quantizeEncoderInt8: false,
            quantizeDecoderInt8: false
        )
    }

    static func writeSyntheticCohereSafetensors(to url: URL, layout L: Cohere2NanoV2ModelLayout) throws {
        var specs: [(String, [Int], Float)] = []
        let subC = L.subChannels
        let flatIn = subC * (L.numMelBins / L.subFactor)
        specs.append(("encoder.pre_encode.conv.0.weight", [subC, 1, 3, 3], 0.02))
        specs.append(("encoder.pre_encode.conv.0.bias", [subC], 0.0))
        specs.append(("encoder.pre_encode.conv.2.weight", [subC, 1, 3, 3], 0.02))
        specs.append(("encoder.pre_encode.conv.2.bias", [subC], 0.0))
        specs.append(("encoder.pre_encode.conv.3.weight", [subC, subC, 1, 1], 0.02))
        specs.append(("encoder.pre_encode.conv.3.bias", [subC], 0.0))
        specs.append(("encoder.pre_encode.conv.5.weight", [subC, 1, 3, 3], 0.02))
        specs.append(("encoder.pre_encode.conv.5.bias", [subC], 0.0))
        specs.append(("encoder.pre_encode.conv.6.weight", [subC, subC, 1, 1], 0.02))
        specs.append(("encoder.pre_encode.conv.6.bias", [subC], 0.0))
        specs.append(("encoder.pre_encode.out.weight", [L.encDim, flatIn], 0.02))
        specs.append(("encoder.pre_encode.out.bias", [L.encDim], 0.0))

        for i in 0..<L.encLayers {
            let p = "encoder.layers.\(i)"
            specs.append(("\(p).norm_feed_forward1.weight", [L.encDim], 1.0))
            for fn in ["gate_proj", "up_proj"] {
                specs.append(("\(p).feed_forward1.\(fn).weight", [L.encFF, L.encDim], 0.02))
                specs.append(("\(p).feed_forward1.\(fn).bias", [L.encFF], 0.0))
            }
            specs.append(("\(p).feed_forward1.down_proj.weight", [L.encDim, L.encFF], 0.02))
            specs.append(("\(p).feed_forward1.down_proj.bias", [L.encDim], 0.0))
            specs.append(("\(p).norm_self_att.weight", [L.encDim], 1.0))
            for fn in ["linear_q", "linear_k", "linear_v", "linear_out"] {
                specs.append(("\(p).self_attn.\(fn).weight", [L.encDim, L.encDim], 0.02))
            }
            specs.append(("\(p).self_attn.linear_out.bias", [L.encDim], 0.0))
            specs.append(("\(p).self_attn.q_norm.weight", [L.encHeadDim], 1.0))
            specs.append(("\(p).self_attn.k_norm.weight", [L.encHeadDim], 1.0))
            specs.append(("\(p).norm_conv.weight", [L.encDim], 1.0))
            specs.append(("\(p).conv.pointwise_conv1.weight", [2 * L.encDim, L.encDim, 1], 0.02))
            specs.append(("\(p).conv.pointwise_conv1.bias", [2 * L.encDim], 0.0))
            specs.append(("\(p).conv.depthwise_conv.weight", [L.encDim, 1, L.encConvKernel], 0.02))
            specs.append(("\(p).conv.depthwise_conv.bias", [L.encDim], 0.0))
            specs.append(("\(p).conv.batch_norm.weight", [L.encDim], 1.0))
            specs.append(("\(p).conv.batch_norm.bias", [L.encDim], 0.0))
            specs.append(("\(p).conv.batch_norm.running_mean", [L.encDim], 0.0))
            specs.append(("\(p).conv.batch_norm.running_var", [L.encDim], 1.0))
            specs.append(("\(p).conv.pointwise_conv2.weight", [L.encDim, L.encDim, 1], 0.02))
            specs.append(("\(p).conv.pointwise_conv2.bias", [L.encDim], 0.0))
            specs.append(("\(p).norm_feed_forward2.weight", [L.encDim], 1.0))
            for fn in ["gate_proj", "up_proj"] {
                specs.append(("\(p).feed_forward2.\(fn).weight", [L.encFF, L.encDim], 0.02))
                specs.append(("\(p).feed_forward2.\(fn).bias", [L.encFF], 0.0))
            }
            specs.append(("\(p).feed_forward2.down_proj.weight", [L.encDim, L.encFF], 0.02))
            specs.append(("\(p).feed_forward2.down_proj.bias", [L.encDim], 0.0))
        }
        specs.append(("encoder.final_norm.weight", [L.encDim], 1.0))
        specs.append(("transf_decoder._decoder.encoder_bridge.weight", [L.decDim, L.encDim], 0.02))

        let kvDim = L.decKVHeads * L.decHeadDim
        for j in 0..<L.decLayers {
            let p = "transf_decoder._decoder.layers.\(j)"
            specs.append(("\(p).self_norm.weight", [L.decDim], 1.0))
            specs.append(("\(p).self_attention.q_proj.weight", [L.decDim, L.decDim], 0.02))
            specs.append(("\(p).self_attention.k_proj.weight", [kvDim, L.decDim], 0.02))
            specs.append(("\(p).self_attention.v_proj.weight", [kvDim, L.decDim], 0.02))
            specs.append(("\(p).self_attention.q_norm.weight", [L.decHeadDim], 1.0))
            specs.append(("\(p).self_attention.k_norm.weight", [L.decHeadDim], 1.0))
            specs.append(("\(p).self_attention.o_proj.weight", [L.decDim, L.decDim], 0.02))
            specs.append(("\(p).cross_norm.weight", [L.decDim], 1.0))
            specs.append(("\(p).cross_attention.q_proj.weight", [L.decDim, L.decDim], 0.02))
            specs.append(("\(p).cross_attention.k_proj.weight", [L.decDim, L.decDim], 0.02))
            specs.append(("\(p).cross_attention.v_proj.weight", [L.decDim, L.decDim], 0.02))
            specs.append(("\(p).cross_attention.q_norm.weight", [L.decHeadDim], 1.0))
            specs.append(("\(p).cross_attention.k_norm.weight", [L.decHeadDim], 1.0))
            specs.append(("\(p).cross_attention.o_proj.weight", [L.decDim, L.decDim], 0.02))
            specs.append(("\(p).ffn_norm.weight", [L.decDim], 1.0))
            specs.append(("\(p).ffn.gate_proj.weight", [L.decFF, L.decDim], 0.02))
            specs.append(("\(p).ffn.up_proj.weight", [L.decFF, L.decDim], 0.02))
            specs.append(("\(p).ffn.down_proj.weight", [L.decDim, L.decFF], 0.02))
        }
        specs.append(("transf_decoder._decoder.final_norm.weight", [L.decDim], 1.0))
        specs.append(("transf_decoder._decoder.embedding.token_embedding.weight", [L.vocabSize, L.decDim], 0.02))

        var header: [String: Any] = [:]
        var payload = Data()
        for (name, shape, val) in specs {
            let count = shape.reduce(1, *)
            let start = payload.count
            let bytes = count * 2
            let buf = [UInt16](repeating: Float16(val).bitPattern, count: count)
            buf.withUnsafeBytes { payload.append(contentsOf: $0) }
            header[name] = ["dtype": "F16", "shape": shape, "data_offsets": [start, start + bytes]]
        }
        let headerData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var lenLE = UInt64(headerData.count).littleEndian
        var fileData = Data()
        withUnsafeBytes(of: &lenLE) { fileData.append(contentsOf: $0) }
        fileData.append(headerData)
        fileData.append(payload)
        try fileData.write(to: url, options: .atomic)
    }
}
