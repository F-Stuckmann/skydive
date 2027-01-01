import Accelerate
import CoreML
import Foundation

public enum CohereCoreMLANEError: Error, Sendable, LocalizedError {
    case missingArtifacts(String)
    case emptyAudio
    case invalidWAVData
    case tokenizerLoadFailed(String)
    case inferenceFailed(String)

    public var errorDescription: String? {
        switch self {
        case .missingArtifacts(let detail): return "Cohere 2 Nano CoreML ANE artifacts missing: \(detail)"
        case .emptyAudio: return "Audio input is empty"
        case .invalidWAVData: return "Invalid PCM16 WAV input"
        case .tokenizerLoadFailed(let detail): return "Cohere tokenizer failed to load: \(detail)"
        case .inferenceFailed(let detail): return "Cohere 2 Nano CoreML ANE inference failed: \(detail)"
        }
    }
}

/// Configuration for Skydive's default Pure-ANE Cohere Transcribe 2 Nano STT backend.
public struct Cohere2NanoANEConfiguration: Sendable, Equatable {
    public static let defaultRelativeDirectory = "experiments/models/cohere-transcribe-2.0-nano-ane"
    public static let defaultModelSubpath = "cohere-transcribe-2.0-nano-ane"

    public let modelDirectory: String
    public let language: String
    public let transcriptMode: String
    public let computePreference: WhisperComputePreference
    public let beamSize: Int
    public let contextBiasScore: Float
    public let vadSpeechThreshold: Float
    public let vadMinSpeechFrames: Int

    public init(
        modelDirectory: String = Cohere2NanoANEConfiguration.defaultRelativeDirectory,
        language: String = "auto",
        transcriptMode: String = "clean",
        computePreference: WhisperComputePreference = .pureANE,
        beamSize: Int = ContextBiasingConfiguration.default.beamSize,
        contextBiasScore: Float = ContextBiasingConfiguration.default.score,
        vadSpeechThreshold: Float = 0.50,
        vadMinSpeechFrames: Int = 3
    ) {
        self.modelDirectory = modelDirectory
        self.language = language
        self.transcriptMode = transcriptMode
        self.computePreference = computePreference
        self.beamSize = max(1, min(4, beamSize))
        self.contextBiasScore = max(0.0, contextBiasScore)
        self.vadSpeechThreshold = max(0.0, min(1.0, vadSpeechThreshold))
        self.vadMinSpeechFrames = max(1, vadMinSpeechFrames)
    }

    public var directoryURL: URL { URL(fileURLWithPath: modelDirectory, isDirectory: true) }
    public var encoderModelURL: URL { directoryURL.appendingPathComponent("CohereEncoder_v2.mlmodelc", isDirectory: true) }
    public var decoderModelURL: URL { directoryURL.appendingPathComponent("CohereDecoder_v2.mlmodelc", isDirectory: true) }
    public var tokenEmbeddingsURL: URL { directoryURL.appendingPathComponent("decoder_token_embeddings.bin") }
    public var configURL: URL { directoryURL.appendingPathComponent("cohere_ane_config.json") }
    public var hfConfigURL: URL { directoryURL.appendingPathComponent("config.json") }
    public var tokenizerURL: URL { directoryURL.appendingPathComponent("tokenizer.json") }

    public var displayName: String {
        let modeLabel = computePreference == .pureANE ? "Pure ANE" : "GPU+ANE"
        return "Cohere 2 Nano (\(modeLabel) · B=\(beamSize) AC Ctx)"
    }

    public var hasRequiredArtifacts: Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: encoderModelURL.path)
            && fm.fileExists(atPath: decoderModelURL.path)
            && fm.fileExists(atPath: tokenEmbeddingsURL.path)
            && fm.fileExists(atPath: configURL.path)
            && fm.fileExists(atPath: tokenizerURL.path)
    }

    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment,
        defaultComputePreference: WhisperComputePreference = .pureANE
    ) -> Cohere2NanoANEConfiguration? {
        let rawEngine = env["SKYDIVE_STT_ENGINE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() ?? ""
        if rawEngine == "apple" || rawEngine == "speechanalyzer"
            || rawEngine.hasPrefix("whisper") || rawEngine.hasPrefix("qwen3")
        {
            return nil
        }

        let computePref = WhisperComputePreference.resolve(environment: env, defaultPreference: defaultComputePreference)
        let language = env["SKYDIVE_STT_LANGUAGE"]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "auto"
        let explicitDir = env["SKYDIVE_COHERE_ANE_DIR"]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let resolvedDir: String
        let found: Bool
        if !explicitDir.isEmpty {
            resolvedDir = (explicitDir as NSString).expandingTildeInPath
            found = FileManager.default.fileExists(atPath: resolvedDir)
        } else {
            let r = SkydiveArtifactPaths.resolveModelArtifactWithSource(
                modelRelativeSubpath: defaultModelSubpath,
                legacyRelativePath: defaultRelativeDirectory,
                environment: env
            )
            resolvedDir = r.path
            found = (r.source != .missing)
        }
        guard found else { return nil }

        let beamSize = env["SKYDIVE_COHERE_BEAM_SIZE"].flatMap(Int.init) ?? 4
        let biasScore = env["SKYDIVE_COHERE_CTX_SCORE"].flatMap(Float.init) ?? ContextBiasingConfiguration.default.score
        let vadThresh = env["SKYDIVE_COHERE_VAD_THRESHOLD"].flatMap(Float.init) ?? 0.50
        let vadMinFrames = env["SKYDIVE_COHERE_VAD_MIN_FRAMES"].flatMap(Int.init) ?? 3

        let cfg = Cohere2NanoANEConfiguration(
            modelDirectory: resolvedDir,
            language: language.isEmpty ? "auto" : language,
            transcriptMode: "clean",
            computePreference: computePref,
            beamSize: beamSize,
            contextBiasScore: biasScore,
            vadSpeechThreshold: vadThresh,
            vadMinSpeechFrames: vadMinFrames
        )
        return cfg.hasRequiredArtifacts ? cfg : nil
    }
}

/// Detailed telemetry returned by `Cohere2NanoANEEngine.transcribe(...)`.
public struct CohereANETranscriptionResult: Codable, Sendable, Equatable {
    public let text: String
    public let audioDurationSeconds: Double
    public let melMs: Double
    public let encoderMs: Double
    public let prefillMs: Double
    public let decodeMs: Double
    public let totalMs: Double
    public let generatedTokenCount: Int
    public let usedBeamSearch: Bool
    public let suppressedAsSilence: Bool
    public let suppressionReason: String?
    public let maxVADProbability: Float
    public let usedPreEncode: Bool
    public let generatedTokenIDs: [Int]
}

/// Timing breakdown returned by `Cohere2NanoANEEngine.warmUpANEInference()`.
public struct CohereANEWarmupStats: Sendable, Equatable {
    public let encoderMs: Double
    public let prefillMs: Double
    public let decodeB1Ms: Double
    public let decodeB4Ms: Double
    public let totalMs: Double

    public init(
        encoderMs: Double,
        prefillMs: Double,
        decodeB1Ms: Double,
        decodeB4Ms: Double,
        totalMs: Double
    ) {
        self.encoderMs = encoderMs
        self.prefillMs = prefillMs
        self.decodeB1Ms = decodeB1Ms
        self.decodeB4Ms = decodeB4Ms
        self.totalMs = totalMs
    }
}

public struct PreEncodedCohereChunk: @unchecked Sendable {
    public let sampleCount: Int
    public let durationSeconds: Double
    public let validEncFrames: Int
    public let crossK: MLMultiArray
    public let crossV: MLMultiArray
    public let crossAttnBias: MLMultiArray
    public let melMs: Double
    public let encoderMs: Double
}

/// Pure-ANE CoreML V2 runtime for Cohere Transcribe 2 Nano with batched `B=4` Aho-Corasick context biasing.
public final class Cohere2NanoANEEngine: @unchecked Sendable {
    public let configuration: Cohere2NanoANEConfiguration
    public let tokenizer: CohereSentencePieceTokenizer
    public let promptTokenIDs: [Int]

    private let decLayers: Int
    private let decHeads: Int
    private let decKVHeads: Int
    private let decHeadDim: Int
    private let decDim: Int
    private let vocabSize: Int
    private let maxEncFrames: Int
    private let maxDecSeq: Int
    private let prefillT: Int
    private let kvElementsPerBeam: Int

    private let embeddingsFP16: [Float16]
    private let cosAllFP16: [Float16]
    private let sinAllFP16: [Float16]
    private let encoderComputeUnits: MLComputeUnits
    private var encoders: [String: MLModel]
    private let decPrefill: MLModel
    private let decB1: MLModel
    private let decB4: MLModel
    private let sileroVAD: SileroCoreMLSpeechScorer?
    private let lock = NSLock()

    public init(configuration: Cohere2NanoANEConfiguration) throws {
        guard configuration.hasRequiredArtifacts else {
            throw CohereCoreMLANEError.missingArtifacts(configuration.modelDirectory)
        }
        self.configuration = configuration

        // Parse cohere_ane_config.json
        let cfgData = try Data(contentsOf: configuration.configURL)
        guard let cfgObj = try JSONSerialization.jsonObject(with: cfgData) as? [String: Any] else {
            throw CohereCoreMLANEError.missingArtifacts("Invalid JSON at \(configuration.configURL.path)")
        }
        self.decLayers = (cfgObj["dec_layers"] as? Int) ?? 4
        self.decHeads = (cfgObj["dec_heads"] as? Int) ?? 8
        self.decKVHeads = (cfgObj["dec_kv_heads"] as? Int) ?? 4
        self.decHeadDim = (cfgObj["dec_head_dim"] as? Int) ?? 128
        self.decDim = (cfgObj["dec_dim"] as? Int) ?? 1024
        self.vocabSize = (cfgObj["vocab_size"] as? Int) ?? CohereSentencePieceTokenizer.defaultVocabSize
        self.maxEncFrames = (cfgObj["max_enc_frames"] as? Int) ?? CohereMelSpectrogramExtractor.maxEncFrames
        self.maxDecSeq = (cfgObj["max_dec_seq"] as? Int) ?? 192
        self.prefillT = (cfgObj["prefill_t"] as? Int) ?? 6
        self.kvElementsPerBeam = self.decLayers * self.decKVHeads * self.maxDecSeq * self.decHeadDim

        // Load tokenizer & prompt tokens
        let hfCfg = FileManager.default.fileExists(atPath: configuration.hfConfigURL.path) ? configuration.hfConfigURL : nil
        self.tokenizer = try CohereSentencePieceTokenizer(tokenizerURL: configuration.tokenizerURL, configURL: hfCfg)
        self.promptTokenIDs = self.tokenizer.promptTokens(
            language: configuration.language,
            transcriptMode: configuration.transcriptMode
        )

        // Load FP16 token embeddings [vocabSize, decDim]
        let embData = try Data(contentsOf: configuration.tokenEmbeddingsURL)
        let expectedEmbCount = self.vocabSize * self.decDim
        guard embData.count == expectedEmbCount * MemoryLayout<UInt16>.stride else {
            throw CohereCoreMLANEError.missingArtifacts(
                "decoder_token_embeddings.bin size mismatch: got \(embData.count), expected \(expectedEmbCount * 2)"
            )
        }
        var emb = [Float16](repeating: 0, count: expectedEmbCount)
        embData.withUnsafeBytes { raw in
            let src = raw.bindMemory(to: UInt16.self)
            for i in 0..<expectedEmbCount {
                emb[i] = Float16(bitPattern: src[i])
            }
        }
        self.embeddingsFP16 = emb

        // Precompute RoPE tables [maxDecSeq, decHeadDim]
        let rope = Cohere2NanoSafetensorsToCoreMLV2Converter.buildRoPETables(
            seqLen: self.maxDecSeq,
            headDim: self.decHeadDim
        )
        self.cosAllFP16 = rope.cos.map { Float16($0) }
        self.sinAllFP16 = rope.sin.map { Float16($0) }

        // Load multi-function CoreML models strictly on CPU_AND_NE (0% GPU by default!)
        // Eagerly load only encode_10s; encode_20s and encode_35s load lazily on demand to minimize idle RAM.
        let tLoad0 = CFAbsoluteTimeGetCurrent()
        let encUnits: MLComputeUnits = configuration.computePreference == .gpuAccelerated ? .cpuAndGPU : .cpuAndNeuralEngine
        let decUnits: MLComputeUnits = .cpuAndNeuralEngine
        self.encoderComputeUnits = encUnits

        var loadedEnc: [String: MLModel] = [:]
        let defaultBucket = CohereMelSpectrogramExtractor.encoderBuckets[0].name
        let mCfg = MLModelConfiguration()
        mCfg.computeUnits = encUnits
        mCfg.functionName = defaultBucket
        do {
            loadedEnc[defaultBucket] = try MLModel(contentsOf: configuration.encoderModelURL, configuration: mCfg)
        } catch {
            throw CohereCoreMLANEError.inferenceFailed("Load encoder/\(defaultBucket) (\(encUnits.perfLabel)): \(error.localizedDescription)")
        }
        self.encoders = loadedEnc

        func loadDec(_ fnName: String) throws -> MLModel {
            let mCfg = MLModelConfiguration()
            mCfg.computeUnits = decUnits
            mCfg.functionName = fnName
            do {
                return try MLModel(contentsOf: configuration.decoderModelURL, configuration: mCfg)
            } catch {
                throw CohereCoreMLANEError.inferenceFailed("Load decoder/\(fnName) (\(decUnits.perfLabel)): \(error.localizedDescription)")
            }
        }
        self.decPrefill = try loadDec("prefill")
        self.decB1 = try loadDec("decode_b1")
        self.decB4 = try loadDec("decode_b4")
        self.sileroVAD = SileroCoreMLSpeechScorer.loadDefault()

        let loadMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0)
        SkydiveRuntimeLogger.shared.info(
            "stt.cohere2",
            String(format: "loaded Cohere 2 Nano V2 (enc=%@, dec=%@, vad=%@, %.0fms)",
                   encUnits.perfLabel, decUnits.perfLabel, self.sileroVAD != nil ? "silero" : "energy", loadMs)
        )
        SkydivePerformanceLogger.shared.recordModelLoad(
            ModelLoadPerfPayload(
                component: "cohere2_nano_ane",
                variant: "cohere-transcribe-2.0-nano",
                computeUnits: encUnits.perfLabel,
                totalMs: loadMs,
                wasReload: false
            )
        )
    }

    /// Runs Silero Neural VAD (falling back to energy gate when Silero bundle is unavailable) over 16 kHz audio.
    /// Matches Skydive's verified `SileroVADGate` (`threshold = 0.50`, `minSpeechFrames = 3`).
    public func maxSpeechProbability(samples: [Float]) -> (maxProb: Float, hasSpeech: Bool) {
        guard !samples.isEmpty else { return (0.0, false) }
        if let vad = sileroVAD {
            vad.resetState()
            let chunkSize = vad.chunkSampleCount
            var maxProb: Float = 0.0
            var speechFrames = 0
            var offset = 0
            while offset < samples.count {
                let end = min(offset + chunkSize, samples.count)
                let slice = Array(samples[offset..<end])
                let p = vad.predictSpeechProbability(chunk16k: slice)
                if p > maxProb { maxProb = p }
                if p >= configuration.vadSpeechThreshold {
                    speechFrames += 1
                    if speechFrames >= configuration.vadMinSpeechFrames {
                        return (maxProb, true)
                    }
                }
                offset = end
            }
            return (maxProb, speechFrames >= configuration.vadMinSpeechFrames)
        }
        let hasEnergy = WhisperHallucinationGuard.hasSpeechEnergy(samples: samples)
        return (hasEnergy ? 1.0 : 0.0, hasEnergy)
    }

    /// Executes a 1-step zero-input dummy prediction across `encode_10s`, `prefill`, `decode_b1`,
    /// and (when `beamSize >= 4`) `decode_b4` so CoreML/ANE materializes compiled programs and
    /// IOSurfaces ahead of the user's first utterance (both at launch and after sleep/wake).
    @discardableResult
    public func warmUpANEInference() throws -> CohereANEWarmupStats {
        lock.lock()
        defer { lock.unlock() }

        let tAll0 = CFAbsoluteTimeGetCurrent()
        let defaultBucket = CohereMelSpectrogramExtractor.encoderBuckets[0].name
        guard let encModel = encoders[defaultBucket] else {
            throw CohereCoreMLANEError.inferenceFailed("Encoder bucket \(defaultBucket) is not loaded")
        }

        let melShape = encModel.modelDescription.inputDescriptionsByName["mel_features"]?.multiArrayConstraint?.shape.map(\.intValue)
        let tMel = (melShape?.count == 4 && melShape![2] > 0) ? melShape![2] : CohereMelSpectrogramExtractor.encoderBuckets[0].tMel
        let numMels = (melShape?.count == 4 && melShape![3] > 0) ? melShape![3] : CohereMelSpectrogramExtractor.numMelBins

        let stats = try autoreleasepool { () -> (Double, Double, Double, Double) in
            let masks = CohereMelSpectrogramExtractor.buildSubsamplingMasks(
                validMelFrames: min(8, tMel),
                bucketMelFrames: tMel
            )
            let melArr = try MLMultiArray(shape: [1, 1, NSNumber(value: tMel), NSNumber(value: numMels)], dataType: .float16)
            zeroFill(melArr)
            let sub0Arr = try makeFP16Array(shape: [1, 1, tMel, 1], values: masks.subMask0)
            let sub1Arr = try makeFP16Array(shape: [1, 1, masks.subMask1.count, 1], values: masks.subMask1)
            let sub2Arr = try makeFP16Array(shape: [1, 1, masks.subMask2.count, 1], values: masks.subMask2)
            let encValidArr = try makeFP16Array(shape: [1, 1, 1, masks.bucketEncFrames], values: masks.encValidMask)
            let encBiasArr = try makeFP16Array(shape: [1, 1, 1, masks.bucketEncFrames], values: masks.encAttnBias)

            let encProvider = try MLDictionaryFeatureProvider(dictionary: [
                "mel_features": MLFeatureValue(multiArray: melArr),
                "sub_mask_0": MLFeatureValue(multiArray: sub0Arr),
                "sub_mask_1": MLFeatureValue(multiArray: sub1Arr),
                "sub_mask_2": MLFeatureValue(multiArray: sub2Arr),
                "enc_valid_mask": MLFeatureValue(multiArray: encValidArr),
                "enc_attn_bias": MLFeatureValue(multiArray: encBiasArr),
            ])
            let tEnc0 = CFAbsoluteTimeGetCurrent()
            _ = try encModel.prediction(from: encProvider)
            let encMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tEnc0) * 1000.0)

            let crossK = try MLMultiArray(shape: [NSNumber(value: decLayers), NSNumber(value: decHeads), NSNumber(value: decHeadDim), NSNumber(value: maxEncFrames)], dataType: .float16)
            let crossV = try MLMultiArray(shape: [NSNumber(value: decLayers), NSNumber(value: decHeads), NSNumber(value: maxEncFrames), NSNumber(value: decHeadDim)], dataType: .float16)
            let crossBias = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: maxEncFrames)], dataType: .float16)
            zeroFill(crossK)
            zeroFill(crossV)
            zeroFill(crossBias)

            let preEmb = try MLMultiArray(shape: [1, NSNumber(value: decDim), 1, NSNumber(value: prefillT)], dataType: .float16)
            let pastK1 = try MLMultiArray(shape: [1, NSNumber(value: decLayers), NSNumber(value: decKVHeads), NSNumber(value: maxDecSeq), NSNumber(value: decHeadDim)], dataType: .float16)
            let pastV1 = try MLMultiArray(shape: [1, NSNumber(value: decLayers), NSNumber(value: decKVHeads), NSNumber(value: maxDecSeq), NSNumber(value: decHeadDim)], dataType: .float16)
            let cosPre = try MLMultiArray(shape: [1, 1, NSNumber(value: prefillT), NSNumber(value: decHeadDim)], dataType: .float16)
            let sinPre = try MLMultiArray(shape: [1, 1, NSNumber(value: prefillT), NSNumber(value: decHeadDim)], dataType: .float16)
            let saBiasPre = try MLMultiArray(shape: [1, 1, NSNumber(value: prefillT), NSNumber(value: maxDecSeq)], dataType: .float16)
            let wMaskPre = try MLMultiArray(shape: [1, 1, NSNumber(value: maxDecSeq), NSNumber(value: prefillT)], dataType: .float16)
            zeroFill(preEmb)
            zeroFill(pastK1)
            zeroFill(pastV1)
            zeroFill(cosPre)
            zeroFill(sinPre)
            zeroFill(saBiasPre)
            zeroFill(wMaskPre)

            let preProvider = try MLDictionaryFeatureProvider(dictionary: [
                "input_embeds": MLFeatureValue(multiArray: preEmb),
                "cross_k": MLFeatureValue(multiArray: crossK),
                "cross_v": MLFeatureValue(multiArray: crossV),
                "cross_attn_bias": MLFeatureValue(multiArray: crossBias),
                "past_k": MLFeatureValue(multiArray: pastK1),
                "past_v": MLFeatureValue(multiArray: pastV1),
                "cos": MLFeatureValue(multiArray: cosPre),
                "sin": MLFeatureValue(multiArray: sinPre),
                "self_attn_bias": MLFeatureValue(multiArray: saBiasPre),
                "write_mask": MLFeatureValue(multiArray: wMaskPre),
            ])
            let tPre0 = CFAbsoluteTimeGetCurrent()
            _ = try decPrefill.prediction(from: preProvider)
            let preMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tPre0) * 1000.0)

            let stepEmb1 = try MLMultiArray(shape: [1, NSNumber(value: decDim), 1, 1], dataType: .float16)
            let cosStep = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: decHeadDim)], dataType: .float16)
            let sinStep = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: decHeadDim)], dataType: .float16)
            let saBias1 = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: maxDecSeq)], dataType: .float16)
            let wMask1 = try MLMultiArray(shape: [1, 1, NSNumber(value: maxDecSeq), 1], dataType: .float16)
            zeroFill(stepEmb1)
            zeroFill(cosStep)
            zeroFill(sinStep)
            zeroFill(saBias1)
            zeroFill(wMask1)

            let b1Provider = try MLDictionaryFeatureProvider(dictionary: [
                "input_embeds": MLFeatureValue(multiArray: stepEmb1),
                "cross_k": MLFeatureValue(multiArray: crossK),
                "cross_v": MLFeatureValue(multiArray: crossV),
                "cross_attn_bias": MLFeatureValue(multiArray: crossBias),
                "past_k": MLFeatureValue(multiArray: pastK1),
                "past_v": MLFeatureValue(multiArray: pastV1),
                "cos": MLFeatureValue(multiArray: cosStep),
                "sin": MLFeatureValue(multiArray: sinStep),
                "self_attn_bias": MLFeatureValue(multiArray: saBias1),
                "write_mask": MLFeatureValue(multiArray: wMask1),
            ])
            let tB10 = CFAbsoluteTimeGetCurrent()
            _ = try decB1.prediction(from: b1Provider)
            let b1Ms = max(0.0, (CFAbsoluteTimeGetCurrent() - tB10) * 1000.0)

            var b4Ms = 0.0
            if configuration.beamSize >= 4 {
                let stepEmb4 = try MLMultiArray(shape: [4, NSNumber(value: decDim), 1, 1], dataType: .float16)
                let pastK4 = try MLMultiArray(shape: [4, NSNumber(value: decLayers), NSNumber(value: decKVHeads), NSNumber(value: maxDecSeq), NSNumber(value: decHeadDim)], dataType: .float16)
                let pastV4 = try MLMultiArray(shape: [4, NSNumber(value: decLayers), NSNumber(value: decKVHeads), NSNumber(value: maxDecSeq), NSNumber(value: decHeadDim)], dataType: .float16)
                zeroFill(stepEmb4)
                zeroFill(pastK4)
                zeroFill(pastV4)

                let b4Provider = try MLDictionaryFeatureProvider(dictionary: [
                    "input_embeds": MLFeatureValue(multiArray: stepEmb4),
                    "cross_k": MLFeatureValue(multiArray: crossK),
                    "cross_v": MLFeatureValue(multiArray: crossV),
                    "cross_attn_bias": MLFeatureValue(multiArray: crossBias),
                    "past_k": MLFeatureValue(multiArray: pastK4),
                    "past_v": MLFeatureValue(multiArray: pastV4),
                    "cos": MLFeatureValue(multiArray: cosStep),
                    "sin": MLFeatureValue(multiArray: sinStep),
                    "self_attn_bias": MLFeatureValue(multiArray: saBias1),
                    "write_mask": MLFeatureValue(multiArray: wMask1),
                ])
                let tB40 = CFAbsoluteTimeGetCurrent()
                _ = try decB4.prediction(from: b4Provider)
                b4Ms = max(0.0, (CFAbsoluteTimeGetCurrent() - tB40) * 1000.0)
            }

            return (encMs, preMs, b1Ms, b4Ms)
        }

        let totalMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tAll0) * 1000.0)
        SkydiveRuntimeLogger.shared.info(
            "stt.cohere2",
            String(
                format: "warmed ANE graphs (enc=%.1fms pre=%.1fms b1=%.1fms b4=%.1fms total=%.0fms)",
                stats.0, stats.1, stats.2, stats.3, totalMs
            )
        )
        return CohereANEWarmupStats(
            encoderMs: stats.0,
            prefillMs: stats.1,
            decodeB1Ms: stats.2,
            decodeB4Ms: stats.3,
            totalMs: totalMs
        )
    }

    public func preEncode(samples: [Float]) throws -> PreEncodedCohereChunk {
        lock.lock()
        defer { lock.unlock() }
        return try encodeLocked(samples: samples)
    }

    private func encodeLocked(samples: [Float]) throws -> PreEncodedCohereChunk {
        let tMel0 = CFAbsoluteTimeGetCurrent()
        let (feats, validMel) = CohereMelSpectrogramExtractor.extract(samples: samples)
        let melMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tMel0) * 1000.0)
        guard validMel > 0 else {
            throw CohereCoreMLANEError.emptyAudio
        }

        let bucket = CohereMelSpectrogramExtractor.selectEncoderBucket(validMelFrames: validMel)
        let encModel: MLModel
        if let cached = encoders[bucket.name] {
            encModel = cached
        } else {
            let tLazy0 = CFAbsoluteTimeGetCurrent()
            let mCfg = MLModelConfiguration()
            mCfg.computeUnits = encoderComputeUnits
            mCfg.functionName = bucket.name
            let loaded: MLModel
            do {
                loaded = try MLModel(contentsOf: configuration.encoderModelURL, configuration: mCfg)
            } catch {
                throw CohereCoreMLANEError.inferenceFailed("Load encoder/\(bucket.name) (\(encoderComputeUnits.perfLabel)): \(error.localizedDescription)")
            }
            let lazyMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tLazy0) * 1000.0)
            SkydiveRuntimeLogger.shared.info(
                "stt.cohere2",
                String(format: "lazy-loaded encoder/%@ (%.0fms)", bucket.name, lazyMs)
            )
            SkydivePerformanceLogger.shared.recordModelLoad(
                ModelLoadPerfPayload(
                    component: "cohere2_nano_ane_\(bucket.name)",
                    variant: "cohere-transcribe-2.0-nano",
                    computeUnits: encoderComputeUnits.perfLabel,
                    totalMs: lazyMs,
                    wasReload: false
                )
            )
            encoders[bucket.name] = loaded
            encModel = loaded
        }
        let masks = CohereMelSpectrogramExtractor.buildSubsamplingMasks(validMelFrames: validMel, bucketMelFrames: bucket.tMel)

        let numMels = CohereMelSpectrogramExtractor.numMelBins
        let melArr = try MLMultiArray(shape: [1, 1, NSNumber(value: bucket.tMel), NSNumber(value: numMels)], dataType: .float16)
        zeroFill(melArr)
        let melPtr = melArr.dataPointer.assumingMemoryBound(to: Float16.self)
        for t in 0..<min(validMel, bucket.tMel) {
            let rowOff = t * numMels
            for m in 0..<numMels {
                melPtr[rowOff + m] = Float16(feats[rowOff + m])
            }
        }

        let sub0Arr = try makeFP16Array(shape: [1, 1, bucket.tMel, 1], values: masks.subMask0)
        let sub1Arr = try makeFP16Array(shape: [1, 1, masks.subMask1.count, 1], values: masks.subMask1)
        let sub2Arr = try makeFP16Array(shape: [1, 1, masks.subMask2.count, 1], values: masks.subMask2)
        let encValidArr = try makeFP16Array(shape: [1, 1, 1, bucket.tEnc], values: masks.encValidMask)
        let encBiasArr = try makeFP16Array(shape: [1, 1, 1, bucket.tEnc], values: masks.encAttnBias)

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "mel_features": MLFeatureValue(multiArray: melArr),
            "sub_mask_0": MLFeatureValue(multiArray: sub0Arr),
            "sub_mask_1": MLFeatureValue(multiArray: sub1Arr),
            "sub_mask_2": MLFeatureValue(multiArray: sub2Arr),
            "enc_valid_mask": MLFeatureValue(multiArray: encValidArr),
            "enc_attn_bias": MLFeatureValue(multiArray: encBiasArr),
        ])

        let tEnc0 = CFAbsoluteTimeGetCurrent()
        let out = try autoreleasepool {
            try encModel.prediction(from: provider)
        }
        let encMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tEnc0) * 1000.0)

        guard let ckRaw = out.featureValue(for: "cross_k")?.multiArrayValue,
              let cvRaw = out.featureValue(for: "cross_v")?.multiArrayValue
        else {
            throw CohereCoreMLANEError.inferenceFailed("Encoder missing cross_k / cross_v outputs")
        }

        let ckPad = try MLMultiArray(shape: [NSNumber(value: decLayers), NSNumber(value: decHeads), NSNumber(value: decHeadDim), NSNumber(value: maxEncFrames)], dataType: .float16)
        let cvPad = try MLMultiArray(shape: [NSNumber(value: decLayers), NSNumber(value: decHeads), NSNumber(value: maxEncFrames), NSNumber(value: decHeadDim)], dataType: .float16)
        zeroFill(ckPad)
        zeroFill(cvPad)

        // Copy [L, H, HD, tEnc] -> [L, H, HD, maxEncFrames]
        let ckSrc = ckRaw.dataPointer.assumingMemoryBound(to: Float16.self)
        let ckDst = ckPad.dataPointer.assumingMemoryBound(to: Float16.self)
        let ckS0 = ckRaw.strides[0].intValue, ckS1 = ckRaw.strides[1].intValue, ckS2 = ckRaw.strides[2].intValue, ckS3 = ckRaw.strides[3].intValue
        let ckD0 = ckPad.strides[0].intValue, ckD1 = ckPad.strides[1].intValue, ckD2 = ckPad.strides[2].intValue, ckD3 = ckPad.strides[3].intValue
        for l in 0..<decLayers {
            for h in 0..<decHeads {
                for d in 0..<decHeadDim {
                    let sBase = l * ckS0 + h * ckS1 + d * ckS2
                    let dBase = l * ckD0 + h * ckD1 + d * ckD2
                    for t in 0..<bucket.tEnc {
                        ckDst[dBase + t * ckD3] = ckSrc[sBase + t * ckS3]
                    }
                }
            }
        }

        // Copy [L, H, tEnc, HD] -> [L, H, maxEncFrames, HD]
        let cvSrc = cvRaw.dataPointer.assumingMemoryBound(to: Float16.self)
        let cvDst = cvPad.dataPointer.assumingMemoryBound(to: Float16.self)
        let cvS0 = cvRaw.strides[0].intValue, cvS1 = cvRaw.strides[1].intValue, cvS2 = cvRaw.strides[2].intValue, cvS3 = cvRaw.strides[3].intValue
        let cvD0 = cvPad.strides[0].intValue, cvD1 = cvPad.strides[1].intValue, cvD2 = cvPad.strides[2].intValue, cvD3 = cvPad.strides[3].intValue
        for l in 0..<decLayers {
            for h in 0..<decHeads {
                for t in 0..<bucket.tEnc {
                    let sBase = l * cvS0 + h * cvS1 + t * cvS2
                    let dBase = l * cvD0 + h * cvD1 + t * cvD2
                    for d in 0..<decHeadDim {
                        cvDst[dBase + d * cvD3] = cvSrc[sBase + d * cvS3]
                    }
                }
            }
        }

        var crossBiasVals = [Float16](repeating: Float16(-1e4), count: maxEncFrames)
        let validEnc = min(masks.validEncFrames, maxEncFrames)
        for t in 0..<validEnc { crossBiasVals[t] = 0.0 }
        let crossBias = try makeFP16Array(shape: [1, 1, 1, maxEncFrames], values: crossBiasVals)

        return PreEncodedCohereChunk(
            sampleCount: samples.count,
            durationSeconds: Double(samples.count) / Double(CohereMelSpectrogramExtractor.sampleRate),
            validEncFrames: validEnc,
            crossK: ckPad,
            crossV: cvPad,
            crossAttnBias: crossBias,
            melMs: melMs,
            encoderMs: encMs
        )
    }

    public func transcribe(
        samples: [Float],
        contextGraph: AhoCorasickContextGraph? = nil,
        preEncoded: PreEncodedCohereChunk? = nil,
        applyOfflineVADGate: Bool = false,
        beamSizeOverride: Int? = nil,
        maxNewTokens: Int = 160
    ) throws -> CohereANETranscriptionResult {
        guard !samples.isEmpty else {
            throw CohereCoreMLANEError.emptyAudio
        }
        let tTotal0 = CFAbsoluteTimeGetCurrent()
        let audioDur = Double(samples.count) / Double(CohereMelSpectrogramExtractor.sampleRate)

        var maxProb: Float = 1.0
        if applyOfflineVADGate {
            let vadResult = maxSpeechProbability(samples: samples)
            maxProb = vadResult.maxProb
            if !vadResult.hasSpeech {
                let totalMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tTotal0) * 1000.0)
                return CohereANETranscriptionResult(
                    text: "",
                    audioDurationSeconds: audioDur,
                    melMs: 0, encoderMs: 0, prefillMs: 0, decodeMs: 0, totalMs: totalMs,
                    generatedTokenCount: 0,
                    usedBeamSearch: false,
                    suppressedAsSilence: true,
                    suppressionReason: String(format: "vad_silence(max_p=%.2f)", maxProb),
                    maxVADProbability: maxProb,
                    usedPreEncode: false,
                    generatedTokenIDs: []
                )
            }
        }

        // Split >30s clips on quiet energy boundaries (fast path for typical dictation utterances <= 30s).
        let chunks = (preEncoded != nil) ? [samples] : CohereMelSpectrogramExtractor.splitAudioChunksByEnergy(samples)
        var texts: [String] = []
        var allTokens: [Int] = []
        var sumMel = 0.0, sumEnc = 0.0, sumPrefill = 0.0, sumDec = 0.0
        var usedBeam = false

        lock.lock()
        defer { lock.unlock() }

        let requestedBeam = beamSizeOverride ?? configuration.beamSize
        let useBeam = (requestedBeam >= 4) && (contextGraph != nil && !(contextGraph!.isEmpty))

        // Also free transient outputs promptly inside autoreleasepool per chunk.
        for (ci, chunkSamples) in chunks.enumerated() {
            let (chunkToks, pMs, dMs, encodedMelMs, encodedEncMs): ([Int], Double, Double, Double, Double) = try autoreleasepool {
                let pre = (ci == 0 ? preEncoded : nil)
                let encoded = try (pre ?? encodeLocked(samples: chunkSamples))
                let (toks, pm, dm) = try decodeSingleChunkLocked(
                    encoded: encoded,
                    contextGraph: contextGraph,
                    useBeam4: useBeam,
                    maxNewTokens: maxNewTokens
                )
                return (toks, pm, dm, encoded.melMs, encoded.encoderMs)
            }
            sumMel += encodedMelMs
            sumEnc += encodedEncMs
            sumPrefill += pMs
            sumDec += dMs
            if useBeam { usedBeam = true }
            allTokens.append(contentsOf: chunkToks)
            let decoded = tokenizer.decode(chunkToks).trimmingCharacters(in: .whitespacesAndNewlines)
            if !decoded.isEmpty { texts.append(decoded) }
        }

        let totalMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tTotal0) * 1000.0)
        let joined = texts.joined(separator: " ")
        return CohereANETranscriptionResult(
            text: joined,
            audioDurationSeconds: audioDur,
            melMs: sumMel,
            encoderMs: sumEnc,
            prefillMs: sumPrefill,
            decodeMs: sumDec,
            totalMs: totalMs,
            generatedTokenCount: allTokens.count,
            usedBeamSearch: usedBeam,
            suppressedAsSilence: false,
            suppressionReason: nil,
            maxVADProbability: maxProb,
            usedPreEncode: preEncoded != nil,
            generatedTokenIDs: allTokens
        )
    }

    private func decodeSingleChunkLocked(
        encoded: PreEncodedCohereChunk,
        contextGraph: AhoCorasickContextGraph?,
        useBeam4: Bool,
        maxNewTokens: Int
    ) throws -> (tokens: [Int], prefillMs: Double, decodeMs: Double) {
        let tLen = prefillT
        guard promptTokenIDs.count == tLen else {
            throw CohereCoreMLANEError.inferenceFailed("Prompt token count \(promptTokenIDs.count) != prefillT \(tLen)")
        }

        // Build prefill input_embeds [1, decDim, 1, prefillT]
        let preEmb = try MLMultiArray(shape: [1, NSNumber(value: decDim), 1, NSNumber(value: tLen)], dataType: .float16)
        let preEmbPtr = preEmb.dataPointer.assumingMemoryBound(to: Float16.self)
        for t in 0..<tLen {
            let tid = promptTokenIDs[t]
            let srcOff = tid * decDim
            for d in 0..<decDim {
                preEmbPtr[d * tLen + t] = embeddingsFP16[srcOff + d]
            }
        }

        let zeroPK1 = try MLMultiArray(shape: [1, NSNumber(value: decLayers), NSNumber(value: decKVHeads), NSNumber(value: maxDecSeq), NSNumber(value: decHeadDim)], dataType: .float16)
        let zeroPV1 = try MLMultiArray(shape: [1, NSNumber(value: decLayers), NSNumber(value: decKVHeads), NSNumber(value: maxDecSeq), NSNumber(value: decHeadDim)], dataType: .float16)
        zeroFill(zeroPK1)
        zeroFill(zeroPV1)

        let cosPre = try makeFP16Array(shape: [1, 1, tLen, decHeadDim], values: Array(cosAllFP16[0..<(tLen * decHeadDim)]))
        let sinPre = try makeFP16Array(shape: [1, 1, tLen, decHeadDim], values: Array(sinAllFP16[0..<(tLen * decHeadDim)]))

        var saBiasPre = [Float16](repeating: Float16(-1e4), count: tLen * maxDecSeq)
        for r in 0..<tLen {
            let rowOff = r * maxDecSeq
            for c in 0...r { saBiasPre[rowOff + c] = 0.0 }
        }
        var wMaskPre = [Float16](repeating: 0.0, count: maxDecSeq * tLen)
        for r in 0..<tLen { wMaskPre[r * tLen + r] = 1.0 }

        let preProvider = try MLDictionaryFeatureProvider(dictionary: [
            "input_embeds": MLFeatureValue(multiArray: preEmb),
            "cross_k": MLFeatureValue(multiArray: encoded.crossK),
            "cross_v": MLFeatureValue(multiArray: encoded.crossV),
            "cross_attn_bias": MLFeatureValue(multiArray: encoded.crossAttnBias),
            "past_k": MLFeatureValue(multiArray: zeroPK1),
            "past_v": MLFeatureValue(multiArray: zeroPV1),
            "cos": MLFeatureValue(multiArray: cosPre),
            "sin": MLFeatureValue(multiArray: sinPre),
            "self_attn_bias": MLFeatureValue(multiArray: try makeFP16Array(shape: [1, 1, tLen, maxDecSeq], values: saBiasPre)),
            "write_mask": MLFeatureValue(multiArray: try makeFP16Array(shape: [1, 1, maxDecSeq, tLen], values: wMaskPre)),
        ])

        let tP0 = CFAbsoluteTimeGetCurrent()
        let preOut = try autoreleasepool { try decPrefill.prediction(from: preProvider) }
        let prefillMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tP0) * 1000.0)

        guard let logits0Arr = preOut.featureValue(for: "logits")?.multiArrayValue,
              let pk1Arr = preOut.featureValue(for: "present_k")?.multiArrayValue,
              let pv1Arr = preOut.featureValue(for: "present_v")?.multiArrayValue
        else {
            throw CohereCoreMLANEError.inferenceFailed("Decoder prefill missing outputs")
        }

        let maxSteps = min(maxNewTokens, maxDecSeq - tLen)
        let eosID = tokenizer.eosID
        let tDec0 = CFAbsoluteTimeGetCurrent()

        if !useBeam4 {
            // Fast B=1 greedy path
            var genIDs: [Int] = []
            var nextTok = argmaxRow(logits0Arr, row: 0, width: vocabSize)
            var pk = try cloneContiguousFP16(pk1Arr, shape: [1, decLayers, decKVHeads, maxDecSeq, decHeadDim])
            var pv = try cloneContiguousFP16(pv1Arr, shape: [1, decLayers, decKVHeads, maxDecSeq, decHeadDim])
            let stepEmb = try MLMultiArray(shape: [1, NSNumber(value: decDim), 1, 1], dataType: .float16)
            let saBias = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: maxDecSeq)], dataType: .float16)
            let wMask = try MLMultiArray(shape: [1, 1, NSNumber(value: maxDecSeq), 1], dataType: .float16)
            let cosStep = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: decHeadDim)], dataType: .float16)
            let sinStep = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: decHeadDim)], dataType: .float16)

            var pos = tLen
            while nextTok != eosID && genIDs.count < maxSteps {
                genIDs.append(nextTok)
                if genIDs.count >= maxSteps || WhisperHallucinationGuard.isRunawayTokenLoop(genIDs) { break }
                writeTokenEmbeddings(tokens: [nextTok], into: stepEmb)
                writeStepMasksAndRoPE(pos: pos, saBias: saBias, wMask: wMask, cosStep: cosStep, sinStep: sinStep)

                let provider = try MLDictionaryFeatureProvider(dictionary: [
                    "input_embeds": MLFeatureValue(multiArray: stepEmb),
                    "cross_k": MLFeatureValue(multiArray: encoded.crossK),
                    "cross_v": MLFeatureValue(multiArray: encoded.crossV),
                    "cross_attn_bias": MLFeatureValue(multiArray: encoded.crossAttnBias),
                    "past_k": MLFeatureValue(multiArray: pk),
                    "past_v": MLFeatureValue(multiArray: pv),
                    "cos": MLFeatureValue(multiArray: cosStep),
                    "sin": MLFeatureValue(multiArray: sinStep),
                    "self_attn_bias": MLFeatureValue(multiArray: saBias),
                    "write_mask": MLFeatureValue(multiArray: wMask),
                ])
                let out = try autoreleasepool { try decB1.prediction(from: provider) }
                guard let lArr = out.featureValue(for: "logits")?.multiArrayValue,
                      let nPK = out.featureValue(for: "present_k")?.multiArrayValue,
                      let nPV = out.featureValue(for: "present_v")?.multiArrayValue
                else { break }
                pk = nPK
                pv = nPV
                nextTok = argmaxRow(lArr, row: 0, width: vocabSize)
                pos += 1
            }
            return (genIDs, prefillMs, max(0.0, (CFAbsoluteTimeGetCurrent() - tDec0) * 1000.0))
        }

        // Batched B=4 beam search with exact Aho-Corasick shallow fusion + partial-match & EOS refund
        let beamWidth = 4
        var lp0 = logSoftmaxRow(logits0Arr, row: 0, width: vocabSize)
        if let graph = contextGraph {
            let (ov, dDef) = graph.scoreNextTokens(state: 0)
            if dDef != 0 {
                for i in 0..<lp0.count { lp0[i] += dDef }
            }
            for (tid, delta) in ov where tid >= 0 && tid < vocabSize {
                lp0[tid] += delta - dDef
            }
            let eosBase = ov[eosID] ?? dDef
            lp0[eosID] += graph.eosRefund(state: 0) - eosBase
        }

        struct BeamState {
            var tokens: [Int]
            var score: Float
            var acState: Int
            var done: Bool
        }

        let top4 = topKIndices(lp0, k: beamWidth)
        var beams: [BeamState] = top4.map { tid in
            let nextAC = (tid != eosID) ? (contextGraph?.step(state: 0, tokenID: tid).nextState ?? 0) : 0
            return BeamState(tokens: [tid], score: lp0[tid], acState: nextAC, done: tid == eosID)
        }

        let b4Shape: [NSNumber] = [NSNumber(value: beamWidth), NSNumber(value: decLayers), NSNumber(value: decKVHeads), NSNumber(value: maxDecSeq), NSNumber(value: decHeadDim)]
        let pkBuf = try MLMultiArray(shape: b4Shape, dataType: .float16)
        let pvBuf = try MLMultiArray(shape: b4Shape, dataType: .float16)
        let pkTmp = try MLMultiArray(shape: b4Shape, dataType: .float16)
        let pvTmp = try MLMultiArray(shape: b4Shape, dataType: .float16)
        repeatBatch1ToB4(src: pk1Arr, dst: pkBuf, beamWidth: beamWidth)
        repeatBatch1ToB4(src: pv1Arr, dst: pvBuf, beamWidth: beamWidth)

        let stepEmb = try MLMultiArray(shape: [NSNumber(value: beamWidth), NSNumber(value: decDim), 1, 1], dataType: .float16)
        let saBias = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: maxDecSeq)], dataType: .float16)
        let wMask = try MLMultiArray(shape: [1, 1, NSNumber(value: maxDecSeq), 1], dataType: .float16)
        let cosStep = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: decHeadDim)], dataType: .float16)
        let sinStep = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: decHeadDim)], dataType: .float16)

        var pos = tLen
        for _ in 1..<maxSteps {
            if beams.allSatisfy({ $0.done }) { break }
            let lastToks = beams.map { $0.tokens.last ?? eosID }
            writeTokenEmbeddings(tokens: lastToks, into: stepEmb)
            writeStepMasksAndRoPE(pos: pos, saBias: saBias, wMask: wMask, cosStep: cosStep, sinStep: sinStep)

            let provider = try MLDictionaryFeatureProvider(dictionary: [
                "input_embeds": MLFeatureValue(multiArray: stepEmb),
                "cross_k": MLFeatureValue(multiArray: encoded.crossK),
                "cross_v": MLFeatureValue(multiArray: encoded.crossV),
                "cross_attn_bias": MLFeatureValue(multiArray: encoded.crossAttnBias),
                "past_k": MLFeatureValue(multiArray: pkBuf),
                "past_v": MLFeatureValue(multiArray: pvBuf),
                "cos": MLFeatureValue(multiArray: cosStep),
                "sin": MLFeatureValue(multiArray: sinStep),
                "self_attn_bias": MLFeatureValue(multiArray: saBias),
                "write_mask": MLFeatureValue(multiArray: wMask),
            ])
            let out = try autoreleasepool { try decB4.prediction(from: provider) }
            guard let lArr = out.featureValue(for: "logits")?.multiArrayValue,
                  let nPK = out.featureValue(for: "present_k")?.multiArrayValue,
                  let nPV = out.featureValue(for: "present_v")?.multiArrayValue
            else { break }

            struct Candidate {
                let parent: Int
                let state: BeamState
            }
            var candidates: [Candidate] = []
            candidates.reserveCapacity(beamWidth * beamWidth)

            for bi in 0..<beamWidth {
                let bm = beams[bi]
                if bm.done {
                    candidates.append(Candidate(parent: bi, state: bm))
                    continue
                }
                var lp = logSoftmaxRow(lArr, row: bi, width: vocabSize)
                if let graph = contextGraph {
                    let (ov, dDef) = graph.scoreNextTokens(state: bm.acState)
                    if dDef != 0 {
                        for i in 0..<lp.count { lp[i] += dDef }
                    }
                    for (tid, delta) in ov where tid >= 0 && tid < vocabSize {
                        lp[tid] += delta - dDef
                    }
                    let eosBase = ov[eosID] ?? dDef
                    lp[eosID] += graph.eosRefund(state: bm.acState) - eosBase
                }
                for tid in topKIndices(lp, k: beamWidth) {
                    let isDone = (tid == eosID) || WhisperHallucinationGuard.isRunawayTokenLoop(bm.tokens + [tid])
                    let nextAC = isDone ? 0 : (contextGraph?.step(state: bm.acState, tokenID: tid).nextState ?? 0)
                    candidates.append(Candidate(
                        parent: bi,
                        state: BeamState(
                            tokens: bm.tokens + [tid],
                            score: bm.score + lp[tid],
                            acState: nextAC,
                            done: isDone
                        )
                    ))
                }
            }

            candidates.sort { $0.state.score > $1.state.score }
            let chosen = Array(candidates.prefix(beamWidth))
            let parents = chosen.map(\.parent)
            beams = chosen.map(\.state)

            copyContiguousFP16(src: nPK, dst: pkTmp, expectedTotal: beamWidth * kvElementsPerBeam)
            copyContiguousFP16(src: nPV, dst: pvTmp, expectedTotal: beamWidth * kvElementsPerBeam)
            AhoCorasickContextGraph.reorderBeamKV(
                src: pkTmp.dataPointer.assumingMemoryBound(to: Float16.self),
                dst: pkBuf.dataPointer.assumingMemoryBound(to: Float16.self),
                beamIndices: parents,
                elementsPerBeam: kvElementsPerBeam
            )
            AhoCorasickContextGraph.reorderBeamKV(
                src: pvTmp.dataPointer.assumingMemoryBound(to: Float16.self),
                dst: pvBuf.dataPointer.assumingMemoryBound(to: Float16.self),
                beamIndices: parents,
                elementsPerBeam: kvElementsPerBeam
            )
            pos += 1
        }

        // Apply final EOS refund for any still-open beams before selecting winner.
        var bestIdx = 0
        var bestScore = -Float.greatestFiniteMagnitude
        for (i, bm) in beams.enumerated() {
            let finalScore = bm.score + (bm.done ? 0 : (contextGraph?.eosRefund(state: bm.acState) ?? 0))
            if finalScore > bestScore {
                bestScore = finalScore
                bestIdx = i
            }
        }
        let cleaned = beams[bestIdx].tokens.prefix { $0 != eosID }
        return (Array(cleaned), prefillMs, max(0.0, (CFAbsoluteTimeGetCurrent() - tDec0) * 1000.0))
    }

    // MARK: - Tensor Helpers

    private func zeroFill(_ arr: MLMultiArray) {
        let ptr = arr.dataPointer.assumingMemoryBound(to: UInt16.self)
        memset(ptr, 0, arr.count * MemoryLayout<UInt16>.stride)
    }

    private func makeFP16Array(shape: [Int], values: [Float16]) throws -> MLMultiArray {
        let arr = try MLMultiArray(shape: shape.map(NSNumber.init(value:)), dataType: .float16)
        precondition(arr.count == values.count)
        let dst = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        _ = values.withUnsafeBufferPointer { src in
            memcpy(dst, src.baseAddress!, values.count * MemoryLayout<Float16>.stride)
        }
        return arr
    }

    private func writeTokenEmbeddings(tokens: [Int], into arr: MLMultiArray) {
        let dst = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for (b, tid) in tokens.enumerated() {
            let safeID = (tid >= 0 && tid < vocabSize) ? tid : CohereSentencePieceTokenizer.unkTokenID
            let srcOff = safeID * decDim
            let dstOff = b * decDim
            _ = embeddingsFP16.withUnsafeBufferPointer { src in
                memcpy(dst.advanced(by: dstOff), src.baseAddress!.advanced(by: srcOff), decDim * MemoryLayout<Float16>.stride)
            }
        }
    }

    private func writeStepMasksAndRoPE(
        pos: Int,
        saBias: MLMultiArray,
        wMask: MLMultiArray,
        cosStep: MLMultiArray,
        sinStep: MLMultiArray
    ) {
        let saPtr = saBias.dataPointer.assumingMemoryBound(to: Float16.self)
        let negInf = Float16(-1e4)
        for i in 0..<maxDecSeq {
            saPtr[i] = (i <= pos) ? 0.0 : negInf
        }
        let wmPtr = wMask.dataPointer.assumingMemoryBound(to: Float16.self)
        memset(wmPtr, 0, maxDecSeq * MemoryLayout<Float16>.stride)
        if pos >= 0 && pos < maxDecSeq {
            wmPtr[pos] = 1.0
        }
        let rOff = min(max(0, pos), maxDecSeq - 1) * decHeadDim
        let cPtr = cosStep.dataPointer.assumingMemoryBound(to: Float16.self)
        let sPtr = sinStep.dataPointer.assumingMemoryBound(to: Float16.self)
        _ = cosAllFP16.withUnsafeBufferPointer { src in
            memcpy(cPtr, src.baseAddress!.advanced(by: rOff), decHeadDim * MemoryLayout<Float16>.stride)
        }
        _ = sinAllFP16.withUnsafeBufferPointer { src in
            memcpy(sPtr, src.baseAddress!.advanced(by: rOff), decHeadDim * MemoryLayout<Float16>.stride)
        }
    }

    private func cloneContiguousFP16(_ src: MLMultiArray, shape: [Int]) throws -> MLMultiArray {
        let dst = try MLMultiArray(shape: shape.map(NSNumber.init(value:)), dataType: .float16)
        copyContiguousFP16(src: src, dst: dst, expectedTotal: dst.count)
        return dst
    }

    private func copyContiguousFP16(src: MLMultiArray, dst: MLMultiArray, expectedTotal: Int) {
        let sPtr = src.dataPointer.assumingMemoryBound(to: Float16.self)
        let dPtr = dst.dataPointer.assumingMemoryBound(to: Float16.self)
        let strides = src.strides.map(\.intValue)
        let shape = src.shape.map(\.intValue)
        var isPacked = true
        var running = 1
        for i in stride(from: shape.count - 1, through: 0, by: -1) {
            if strides[i] != running { isPacked = false; break }
            running *= shape[i]
        }
        if isPacked {
            memcpy(dPtr, sPtr, expectedTotal * MemoryLayout<Float16>.stride)
            return
        }
        // Strided 5D fallback [B, L, KVH, M, HD]
        var idx = 0
        for b in 0..<shape[0] {
            for l in 0..<shape[1] {
                for h in 0..<shape[2] {
                    for t in 0..<shape[3] {
                        let base = b * strides[0] + l * strides[1] + h * strides[2] + t * strides[3]
                        for d in 0..<shape[4] {
                            dPtr[idx] = sPtr[base + d * strides[4]]
                            idx += 1
                        }
                    }
                }
            }
        }
    }

    private func repeatBatch1ToB4(src: MLMultiArray, dst: MLMultiArray, beamWidth: Int) {
        let tmpPtr = UnsafeMutablePointer<Float16>.allocate(capacity: kvElementsPerBeam)
        defer { tmpPtr.deallocate() }
        let sPtr = src.dataPointer.assumingMemoryBound(to: Float16.self)
        let strides = src.strides.map(\.intValue)
        let shape = src.shape.map(\.intValue)
        var idx = 0
        for l in 0..<shape[1] {
            for h in 0..<shape[2] {
                for t in 0..<shape[3] {
                    let base = l * strides[1] + h * strides[2] + t * strides[3]
                    for d in 0..<shape[4] {
                        tmpPtr[idx] = sPtr[base + d * strides[4]]
                        idx += 1
                    }
                }
            }
        }
        let dPtr = dst.dataPointer.assumingMemoryBound(to: Float16.self)
        let bytes = kvElementsPerBeam * MemoryLayout<Float16>.stride
        for b in 0..<beamWidth {
            memcpy(dPtr.advanced(by: b * kvElementsPerBeam), tmpPtr, bytes)
        }
    }

    private func argmaxRow(_ arr: MLMultiArray, row: Int, width: Int) -> Int {
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        let rowStride = arr.strides[0].intValue
        let colStride = arr.strides.count > 1 ? arr.strides[1].intValue : 1
        let base = row * rowStride
        var bestIdx = 0
        var bestVal: Float = -.greatestFiniteMagnitude
        for i in 0..<width {
            let v = Float(ptr[base + i * colStride])
            if v.isFinite && v > bestVal {
                bestVal = v
                bestIdx = i
            }
        }
        return bestIdx
    }

    private func logSoftmaxRow(_ arr: MLMultiArray, row: Int, width: Int) -> [Float] {
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        let rowStride = arr.strides[0].intValue
        let colStride = arr.strides.count > 1 ? arr.strides[1].intValue : 1
        let base = row * rowStride
        var out = [Float](repeating: 0, count: width)
        var maxV: Float = -.greatestFiniteMagnitude
        for i in 0..<width {
            let v = Float(ptr[base + i * colStride])
            let clean = v.isFinite ? v : -1e4
            out[i] = clean
            if clean > maxV { maxV = clean }
        }
        var shifted = [Float](repeating: 0, count: width)
        var negMax = -maxV
        vDSP_vsadd(out, 1, &negMax, &shifted, 1, vDSP_Length(width))
        var exps = [Float](repeating: 0, count: width)
        var count32 = Int32(width)
        vvexpf(&exps, shifted, &count32)
        var sumExp: Float = 0
        vDSP_sve(exps, 1, &sumExp, vDSP_Length(width))
        var negLogSum = -logf(max(sumExp, 1e-30))
        vDSP_vsadd(shifted, 1, &negLogSum, &out, 1, vDSP_Length(width))
        return out
    }

    private func topKIndices(_ values: [Float], k: Int) -> [Int] {
        var topIdx = [Int](repeating: 0, count: k)
        var topVal = [Float](repeating: -.greatestFiniteMagnitude, count: k)
        for i in 0..<values.count {
            let v = values[i]
            if v <= topVal[k - 1] { continue }
            var pos = k - 1
            while pos > 0 && v > topVal[pos - 1] {
                topVal[pos] = topVal[pos - 1]
                topIdx[pos] = topIdx[pos - 1]
                pos -= 1
            }
            topVal[pos] = v
            topIdx[pos] = i
        }
        return topIdx
    }
}

// MARK: - Live SpeechInputBackend Actor

private struct PendingCohereUtterance: Sendable {
    let epoch: UInt64
    let samples: [Float]
    let preEncodeTask: Task<PreEncodedCohereChunk?, Never>?
    let maxTrailingRMS: Float
    let trailingSafeForPreEncode: Bool
    let enqueuedAtUptime: CFAbsoluteTime
    let hangoverDurationMs: Double
    let completionReason: HysteresisVAD.CompletionReason
    let vadFrames: Int
    let vadAvgFrameMs: Double
    let vadMaxFrameMs: Double
    let handler: @Sendable (SpeechInputEvent) -> Void
}

/// Skydive's default live & offline STT backend:
/// Cohere Transcribe 2 Nano Pure-ANE (`0% GPU`) + Aho-Corasick Context Biasing (`B=4`) + Silero Neural VAD.
public actor Cohere2NanoANEBackend: OfflineCapableSpeechInputBackend {
    public nonisolated let backendName: String
    public nonisolated let configuration: Cohere2NanoANEConfiguration

    public nonisolated var offlineModelID: String { "cohere_2_nano_ane" }
    public nonisolated var offlineModelFamily: String { "cohere" }
    public nonisolated var offlineDisplayName: String { backendName }
    public nonisolated var isOfflineTranscriptionAvailable: Bool { configuration.hasRequiredArtifacts }

    private let captureBuffer: LosslessAudioCaptureRingBuffer
    private let frameSink: WhisperAudioFrameSink
    private var voiceCapture: VoiceProcessingAudioCapture?
    private var reusableCapture: VoiceProcessingAudioCapture?
    private var activeCaptureMode: SpeechCaptureMode = .continuousVAD
    private var activeEventHandler: (@Sendable (SpeechInputEvent) -> Void)?
    private var sessionEpoch: UInt64 = 0
    private var vad = HysteresisVAD.makeLiveDictationVAD(maxUtteranceSeconds: 30.0)
    private var manualRecorder = ManualUtteranceRecorder(silencePeakFloor: 0.0015, maxDurationSeconds: 60.0)
    private var manualVADControlSamples: [Float] = []
    private var lastSpeechActive = false

    private var activeContextPrompt: String?
    private var activeKeyTerms: [String] = []
    private var cachedContextGraph: AhoCorasickContextGraph?
    private var contextGraphDirty: Bool = false

    private var loadedEngine: Cohere2NanoANEEngine?
    private var warmUpTask: Task<Cohere2NanoANEEngine, Error>?
    private var hasWarmedANEGraphs: Bool = false
    private var sessionStartedAtUptime: CFAbsoluteTime?
    private var sessionIngestedBuffers: Int = 0
    private var sessionIngestedSamples: Int = 0
    private var sessionMaxPeak: Float = 0
    private var sessionCompletedUtterances: Int = 0
    private var speculativePreEncodeTask: Task<PreEncodedCohereChunk?, Never>?
    private var speculativePreEncodeEpoch: UInt64 = 0
    private var audioConsumerTask: Task<Void, Never>?
    private var transcriptionContinuation: AsyncStream<PendingCohereUtterance>.Continuation?
    private var transcriptionWorkerTask: Task<Void, Never>?
    private var utterancePerfQueue: [STTUtterancePerfSnapshot] = []

    public init(configuration: Cohere2NanoANEConfiguration) {
        self.configuration = configuration
        self.backendName = configuration.displayName
        let ring = LosslessAudioCaptureRingBuffer(maxDurationSeconds: 60.0, maxQueuedUtterances: 8)
        self.captureBuffer = ring
        self.frameSink = WhisperAudioFrameSink(captureBuffer: ring)
    }

    public static func checkStaticStatus(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        defaultComputePreference: WhisperComputePreference = .pureANE
    ) -> SpeechBackendStatus? {
        guard let cfg = Cohere2NanoANEConfiguration.fromEnvironment(
            environment,
            defaultComputePreference: defaultComputePreference
        ) else {
            return nil
        }
        return SpeechBackendStatus(
            name: cfg.displayName,
            isAvailable: true,
            isLocal: true,
            detail: "Cohere 2 Nano Pure-ANE + Aho-Corasick Ctx (B=\(cfg.beamSize)) + Silero VAD (0% GPU, EN+DE+12 auto-LID)"
        )
    }

    public func lastCapturedWAVData() async -> Data? {
        captureBuffer.latestCapturedWAVData()
    }

    public func consumeCapturedWAVData() async -> Data? {
        captureBuffer.consumeNextUtteranceWAV()
    }

    public func lastCapturedAudio() async -> CapturedUtteranceAudio? {
        captureBuffer.latestCapturedAudio()
    }

    public func consumeCapturedAudio() async -> CapturedUtteranceAudio? {
        captureBuffer.consumeNextUtteranceAudio()
    }

    public func consumeLastUtterancePerfMetrics() async -> STTUtterancePerfSnapshot? {
        guard !utterancePerfQueue.isEmpty else { return nil }
        return utterancePerfQueue.removeFirst()
    }

    private func ensureWarmUpTask() {
        if loadedEngine != nil || warmUpTask != nil { return }
        let cfg = self.configuration
        warmUpTask = Task.detached(priority: .userInitiated) {
            try Cohere2NanoANEEngine(configuration: cfg)
        }
    }

    private func waitForLoadedEngine() async throws -> Cohere2NanoANEEngine {
        if let existing = loadedEngine { return existing }
        ensureWarmUpTask()
        let engine = try await warmUpTask!.value
        loadedEngine = engine
        if contextGraphDirty {
            rebuildContextGraph(using: engine.tokenizer)
        }
        return engine
    }

    public func prewarm() async {
        let capture = reusableCapture ?? VoiceProcessingAudioCapture()
        reusableCapture = capture
        async let audioPrime: Void = Task.detached(priority: .utility) {
            capture.prewarm(outputFormat: VoiceProcessingAudioCapture.targetFormat)
        }.value
        if let engine = try? await waitForLoadedEngine(), !hasWarmedANEGraphs {
            let didWarm = await Task.detached(priority: .utility) { () -> Bool in
                do {
                    _ = try engine.warmUpANEInference()
                    return true
                } catch {
                    SkydiveRuntimeLogger.shared.warn(
                        "stt.cohere2",
                        "ANE graph warmup failed: \(error.localizedDescription)"
                    )
                    return false
                }
            }.value
            if didWarm && loadedEngine === engine {
                hasWarmedANEGraphs = true
            }
        }
        await audioPrime
    }

    public func unloadModels() async {
        speculativePreEncodeTask?.cancel()
        speculativePreEncodeTask = nil
        warmUpTask?.cancel()
        warmUpTask = nil
        loadedEngine = nil
        hasWarmedANEGraphs = false
        cachedContextGraph = nil
        contextGraphDirty = true
    }

    public func refreshAudioStandby() async {
        let capture = reusableCapture ?? VoiceProcessingAudioCapture()
        reusableCapture = capture
        await Task.detached(priority: .utility) {
            capture.refreshStandbyCapture(outputFormat: VoiceProcessingAudioCapture.targetFormat)
        }.value
    }

    public func refreshAfterSystemWake() async {
        await refreshAudioStandby()
        // Never interrupt active capture or reload weights evicted by memory pressure.
        guard voiceCapture == nil, let engine = loadedEngine else { return }
        let didWarm = await Task.detached(priority: .utility) { () -> Bool in
            do {
                _ = try engine.warmUpANEInference()
                return true
            } catch {
                SkydiveRuntimeLogger.shared.warn(
                    "stt.cohere2",
                    "post-wake ANE graph warmup failed: \(error.localizedDescription)"
                )
                return false
            }
        }.value
        if didWarm && loadedEngine === engine {
            hasWarmedANEGraphs = true
        }
    }

    private func resetSessionCaptureTelemetry(started: Bool) {
        sessionStartedAtUptime = started ? CFAbsoluteTimeGetCurrent() : nil
        sessionIngestedBuffers = 0
        sessionIngestedSamples = 0
        sessionMaxPeak = 0
        sessionCompletedUtterances = 0
    }

    private func logSilentOrStalledSessionIfNeeded(reason: String) {
        guard let startedAt = sessionStartedAtUptime, sessionCompletedUtterances == 0 else { return }
        let dur = max(0.0, CFAbsoluteTimeGetCurrent() - startedAt)
        guard dur >= 1.5 else { return }
        if sessionIngestedBuffers == 0 {
            SkydiveRuntimeLogger.shared.warn(
                "stt.cohere2",
                String(format: "session %@ with 0 audio buffers received (dur=%.1fs)", reason, dur)
            )
        } else if sessionMaxPeak < 1e-6 {
            SkydiveRuntimeLogger.shared.warn(
                "stt.cohere2",
                String(
                    format: "session %@ with all-zero silent audio (buffers=%d samples=%d dur=%.1fs)",
                    reason, sessionIngestedBuffers, sessionIngestedSamples, dur
                )
            )
        } else if dur >= 2.0 {
            SkydiveRuntimeLogger.shared.info(
                "stt.cohere2",
                String(
                    format: "session %@ with no VAD utterances (buffers=%d samples=%d peak=%.4f lastVADProb=%.2f dur=%.1fs)",
                    reason, sessionIngestedBuffers, sessionIngestedSamples, sessionMaxPeak, vad.lastSpeechProbability, dur
                )
            )
        }
    }

    public func updateInitialContextPrompt(_ contextPrompt: String?, keyTerms: [String]) async {
        let trimmed = contextPrompt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        activeContextPrompt = trimmed.isEmpty ? nil : trimmed
        activeKeyTerms = keyTerms
        if let engine = loadedEngine {
            rebuildContextGraph(using: engine.tokenizer)
        } else {
            contextGraphDirty = true
        }
    }

    private func rebuildContextGraph(using tokenizer: CohereSentencePieceTokenizer) {
        let phrases = ContextPhraseExtractor.extract(
            fromContextText: activeContextPrompt,
            keyTerms: activeKeyTerms,
            encode: { tokenizer.encode($0) },
            vocabSize: tokenizer.vocabSize
        )
        cachedContextGraph = AhoCorasickContextGraph.fromPhrases(
            phrases,
            encode: { tokenizer.encode($0) },
            score: configuration.contextBiasScore
        )
        contextGraphDirty = false
    }

    public func resetTranscriptionForFocusChange() async {
        activeContextPrompt = nil
        activeKeyTerms = []
        cachedContextGraph = nil
        contextGraphDirty = false
        await discardBufferedVoice()
    }

    public func discardBufferedVoice() async {
        logSilentOrStalledSessionIfNeeded(reason: "reset_for_focus_or_abort")
        sessionEpoch &+= 1
        let newEpoch = sessionEpoch
        utterancePerfQueue.removeAll()
        vad.resetUtterancePreservingNoiseFloor()
        manualRecorder.reset()
        manualVADControlSamples.removeAll(keepingCapacity: true)
        resetSessionCaptureTelemetry(started: voiceCapture != nil)
        if lastSpeechActive {
            lastSpeechActive = false
            activeEventHandler?(.vadSpeechDetected(false))
        }
        audioConsumerTask?.cancel()
        audioConsumerTask = nil
        speculativePreEncodeTask?.cancel()
        speculativePreEncodeTask = nil
        transcriptionContinuation?.finish()
        transcriptionContinuation = nil
        transcriptionWorkerTask?.cancel()
        transcriptionWorkerTask = nil

        guard voiceCapture != nil, let handler = activeEventHandler else {
            frameSink.replace(epoch: newEpoch, continuation: nil, resetCaptureBuffer: true)
            return
        }
        let (audioStream, audioCont) = AsyncStream.makeStream(of: (epoch: UInt64, samples: [Float], vadControl: [Float]?).self)
        frameSink.replace(epoch: newEpoch, continuation: audioCont, resetCaptureBuffer: true)
        startTranscriptionWorker(expectedEpoch: newEpoch)
        audioConsumerTask = Task { [weak self] in
            for await item in audioStream {
                guard let self else { break }
                await self.ingestAudioSamples(item.samples, vadControl: item.vadControl, epoch: item.epoch, onEvent: handler)
            }
        }
    }

    public func transcribe(
        samples: [Float],
        contextText: String? = nil,
        keyTerms: [String] = [],
        applyOfflineVADGate: Bool = true,
        beamSizeOverride: Int? = nil
    ) async throws -> CohereANETranscriptionResult {
        let engine = try await waitForLoadedEngine()
        let graph: AhoCorasickContextGraph?
        if contextText != nil || !keyTerms.isEmpty {
            let phrases = ContextPhraseExtractor.extract(
                fromContextText: contextText,
                keyTerms: keyTerms,
                encode: { engine.tokenizer.encode($0) },
                vocabSize: engine.tokenizer.vocabSize
            )
            graph = AhoCorasickContextGraph.fromPhrases(
                phrases,
                encode: { engine.tokenizer.encode($0) },
                score: configuration.contextBiasScore
            )
        } else {
            graph = cachedContextGraph
        }
        return try await Task.detached(priority: .userInitiated) {
            try engine.transcribe(
                samples: samples,
                contextGraph: graph,
                preEncoded: nil,
                applyOfflineVADGate: applyOfflineVADGate,
                beamSizeOverride: beamSizeOverride
            )
        }.value
    }

    public func transcribeOfflineWAV(url: URL, contextualVocabulary: [String]) async throws -> String {
        guard configuration.hasRequiredArtifacts else {
            throw OfflineASRError.modelUnavailable("Cohere 2 Nano CoreML ANE artifacts not found at \(configuration.modelDirectory)")
        }
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw OfflineASRError.missingAudioFile(url.path)
        }
        let wavData = try Data(contentsOf: url)
        guard let samples = CohereMelSpectrogramExtractor.decodePCM16WAVToMono16k(wavData) else {
            throw CohereCoreMLANEError.invalidWAVData
        }
        let result = try await transcribe(
            samples: samples,
            contextText: nil,
            keyTerms: contextualVocabulary,
            applyOfflineVADGate: true
        )
        return result.text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public func startListening(onEvent: @escaping @Sendable (SpeechInputEvent) -> Void) async throws {
        try await startListening(captureMode: .continuousVAD, requireEchoCancellation: false, onEvent: onEvent)
    }

    public func startListening(captureMode: SpeechCaptureMode, onEvent: @escaping @Sendable (SpeechInputEvent) -> Void) async throws {
        try await startListening(captureMode: captureMode, requireEchoCancellation: false, onEvent: onEvent)
    }

    public func startListening(
        captureMode: SpeechCaptureMode,
        requireEchoCancellation: Bool,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        guard configuration.hasRequiredArtifacts else {
            throw SpeechInputError.recognizerUnavailable("Cohere 2 Nano CoreML ANE bundle missing at \(configuration.modelDirectory)")
        }
        await stopListening(discardPending: true)
        sessionEpoch &+= 1
        let startEpoch = sessionEpoch
        activeCaptureMode = captureMode
        activeEventHandler = onEvent
        vad.reset()
        manualRecorder.reset()
        manualVADControlSamples.removeAll(keepingCapacity: true)
        lastSpeechActive = false
        utterancePerfQueue.removeAll()
        resetSessionCaptureTelemetry(started: true)
        ensureWarmUpTask()

        let (audioStream, audioCont) = AsyncStream.makeStream(of: (epoch: UInt64, samples: [Float], vadControl: [Float]?).self)
        frameSink.replace(epoch: startEpoch, continuation: audioCont, resetCaptureBuffer: true)
        startTranscriptionWorker(expectedEpoch: startEpoch)

        audioConsumerTask = Task { [weak self] in
            for await item in audioStream {
                guard let self else { break }
                await self.ingestAudioSamples(item.samples, vadControl: item.vadControl, epoch: item.epoch, onEvent: onEvent)
            }
        }

        let capture = reusableCapture ?? VoiceProcessingAudioCapture()
        reusableCapture = capture
        let sink = self.frameSink
        let ring = self.captureBuffer
        do {
            try capture.startBuffers(
                outputFormat: VoiceProcessingAudioCapture.targetFormat,
                requireEchoCancellation: requireEchoCancellation,
                onRawMicSamples: { samples, sr, hostNs in
                    ring.appendRawMicFloats(samples, sampleRate: sr, hostTimeNs: hostNs)
                },
                onSystemOutputSamples: { samples, hostNs in
                    ring.appendSystemOutputFloats(samples, hostTimeNs: hostNs)
                },
                onVADControlSamples: { ctrl in
                    sink.setPendingVADControl(ctrl)
                },
                onCaptureError: { errMsg in onEvent(.error(errMsg)) }
            ) { buffer in
                sink.appendAndYield(buffer: buffer)
            }
            voiceCapture = capture
        } catch {
            frameSink.replace(epoch: startEpoch, continuation: nil, resetCaptureBuffer: true)
            audioConsumerTask?.cancel()
            audioConsumerTask = nil
            speculativePreEncodeTask?.cancel()
            speculativePreEncodeTask = nil
            transcriptionContinuation?.finish()
            transcriptionContinuation = nil
            transcriptionWorkerTask?.cancel()
            transcriptionWorkerTask = nil
            activeEventHandler = nil
            resetSessionCaptureTelemetry(started: false)
            throw error
        }
    }

    public func stopListening() async {
        await stopListening(discardPending: false)
    }

    public func stopListening(discardPending: Bool) async {
        logSilentOrStalledSessionIfNeeded(reason: discardPending ? "stopped_discard" : "stopped_flush")
        let stopEpoch = sessionEpoch
        if discardPending { sessionEpoch &+= 1 }

        voiceCapture?.stop()
        voiceCapture = nil
        frameSink.replace(epoch: sessionEpoch, continuation: nil, resetCaptureBuffer: discardPending)

        if discardPending {
            audioConsumerTask?.cancel()
            audioConsumerTask = nil
            speculativePreEncodeTask?.cancel()
            speculativePreEncodeTask = nil
            transcriptionContinuation?.finish()
            transcriptionContinuation = nil
            transcriptionWorkerTask?.cancel()
            transcriptionWorkerTask = nil
            vad.reset()
            manualRecorder.reset()
            manualVADControlSamples.removeAll(keepingCapacity: true)
            lastSpeechActive = false
            activeEventHandler = nil
            resetSessionCaptureTelemetry(started: false)
            return
        }

        if let consumer = audioConsumerTask {
            await consumer.value
            audioConsumerTask = nil
        }

        if let handler = activeEventHandler {
            let finalSamples: [Float]?
            if activeCaptureMode == .manualToggle {
                let flushed = manualRecorder.flush()
                if flushed != nil, !manualVADControlSamples.isEmpty, let scorer = vad.neuralScorer,
                   !DualPathVADGate.hasSustainedSpeech(vadSignal16k: manualVADControlSamples, scorer: scorer)
                {
                    SkydiveRuntimeLogger.shared.info("stt.cohere2", "dual-path utterance gate suppressed speaker-only segment")
                    finalSamples = nil
                } else {
                    finalSamples = flushed
                }
                manualVADControlSamples.removeAll(keepingCapacity: true)
            } else {
                finalSamples = vad.flush()
            }
            if let utterance = finalSamples, !utterance.isEmpty {
                let vadStats = vad.consumeNeuralVADTimingStats()
                transcriptionContinuation?.yield(PendingCohereUtterance(
                    epoch: stopEpoch,
                    samples: utterance,
                    preEncodeTask: nil,
                    maxTrailingRMS: 0,
                    trailingSafeForPreEncode: false,
                    enqueuedAtUptime: CFAbsoluteTimeGetCurrent(),
                    hangoverDurationMs: vad.lastUtteranceHangoverMs,
                    completionReason: activeCaptureMode == .continuousVAD ? vad.lastCompletionReason : .flushed,
                    vadFrames: vadStats.frames,
                    vadAvgFrameMs: vadStats.avgMs,
                    vadMaxFrameMs: vadStats.maxMs,
                    handler: handler
                ))
            }
        }

        transcriptionContinuation?.finish()
        transcriptionContinuation = nil
        if let worker = transcriptionWorkerTask {
            await worker.value
            transcriptionWorkerTask = nil
        }
        vad.reset()
        manualRecorder.reset()
        utterancePerfQueue.removeAll()
        if lastSpeechActive {
            lastSpeechActive = false
            activeEventHandler?(.vadSpeechDetected(false))
        }
        activeEventHandler = nil
        resetSessionCaptureTelemetry(started: false)
    }

    private func startTranscriptionWorker(expectedEpoch: UInt64) {
        transcriptionContinuation?.finish()
        transcriptionWorkerTask?.cancel()
        let (stream, cont) = AsyncStream.makeStream(of: PendingCohereUtterance.self)
        transcriptionContinuation = cont
        transcriptionWorkerTask = Task { [weak self] in
            for await job in stream {
                guard !Task.isCancelled, let self else { break }
                guard await self.isCurrentEpoch(job.epoch, expected: expectedEpoch) else { continue }
                await self.processUtterance(job)
            }
        }
    }

    private func isCurrentEpoch(_ jobEpoch: UInt64, expected: UInt64) -> Bool {
        sessionEpoch == expected && jobEpoch == sessionEpoch
    }

    private func ingestAudioSamples(
        _ samples: [Float],
        vadControl: [Float]? = nil,
        epoch: UInt64,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) {
        guard epoch == sessionEpoch, !samples.isEmpty else { return }
        sessionIngestedBuffers += 1
        sessionIngestedSamples += samples.count
        for s in samples where s.isFinite {
            let mag = abs(s)
            if mag > sessionMaxPeak { sessionMaxPeak = mag }
        }
        let sampleRate = VoiceProcessingAudioCapture.targetSampleRate

        switch activeCaptureMode {
        case .manualToggle:
            manualRecorder.append(monoSamples: samples, sampleRate: sampleRate)
            if let vadControl {
                manualVADControlSamples.append(contentsOf: vadControl)
                let maxControl = Int(sampleRate * 60.0)
                if manualVADControlSamples.count > maxControl {
                    manualVADControlSamples.removeFirst(manualVADControlSamples.count - maxControl)
                }
            }
            let isTalking = HysteresisVAD.computeRMS(vadControl ?? samples) >= 0.004
            if isTalking != lastSpeechActive {
                lastSpeechActive = isTalking
                onEvent(.vadSpeechDetected(isTalking))
            }
        case .continuousVAD:
            let actions = vad.processFrames(monoSamples: samples, vadControlSamples: vadControl, sampleRate: sampleRate)
            var didComplete = false
            for action in actions {
                switch action {
                case .none, .speechContinuing:
                    break
                case .speechStarted:
                    if !lastSpeechActive {
                        lastSpeechActive = true
                        onEvent(.vadSpeechDetected(true))
                    }
                case .utteranceComplete(let completed):
                    didComplete = true
                    let pendingPre = (speculativePreEncodeEpoch == epoch) ? speculativePreEncodeTask : nil
                    speculativePreEncodeTask = nil
                    let maxTailRMS = vad.lastPreEncodeMaxTrailingRMS
                    let trailingSafe = vad.lastUtteranceTrailingSafeForPreEncode
                    if lastSpeechActive {
                        lastSpeechActive = false
                        onEvent(.vadSpeechDetected(false))
                    }
                    let passesGate: Bool = vad.usesNeuralVAD
                        ? AudioSignalProcessor.hasAudiblePeak(completed, minPeak: 0.001)
                        : AudioSignalProcessor.hasSustainedSpeech(completed, sampleRate: sampleRate, minActiveSeconds: 0.10, frameRMSFloor: vad.sustainedSpeechGateThresholds.frameRMSFloor, minPeak: vad.sustainedSpeechGateThresholds.minPeak)
                    guard passesGate else {
                        pendingPre?.cancel()
                        continue
                    }
                    _ = captureBuffer.snapshotLiveMonoFloatSamples(clearLiveBuffer: true)
                    sessionCompletedUtterances += 1
                    let vadStats = vad.consumeNeuralVADTimingStats()
                    transcriptionContinuation?.yield(PendingCohereUtterance(
                        epoch: epoch,
                        samples: completed,
                        preEncodeTask: pendingPre,
                        maxTrailingRMS: maxTailRMS,
                        trailingSafeForPreEncode: trailingSafe,
                        enqueuedAtUptime: CFAbsoluteTimeGetCurrent(),
                        hangoverDurationMs: vad.lastUtteranceHangoverMs,
                        completionReason: vad.lastCompletionReason,
                        vadFrames: vadStats.frames,
                        vadAvgFrameMs: vadStats.avgMs,
                        vadMaxFrameMs: vadStats.maxMs,
                        handler: onEvent
                    ))
                }
            }
            if !didComplete {
                if vad.currentSilenceDuration == 0 {
                    speculativePreEncodeTask?.cancel()
                    speculativePreEncodeTask = nil
                } else if speculativePreEncodeTask == nil,
                          let engine = loadedEngine,
                          let candidate = vad.takePreEncodeCandidateIfReady(minSilenceSeconds: 0.25, minSpeechSeconds: 0.35),
                          candidate.count <= 480_000
                {
                    speculativePreEncodeEpoch = epoch
                    speculativePreEncodeTask = Task.detached(priority: .userInitiated) {
                        try? engine.preEncode(samples: candidate)
                    }
                }
            }
        }
    }

    private func processUtterance(_ job: PendingCohereUtterance) async {
        let workStart = CFAbsoluteTimeGetCurrent()
        let queueWaitMs = max(0.0, (workStart - job.enqueuedAtUptime) * 1000.0)
        do {
            let engine = try await waitForLoadedEngine()
            var usablePre: PreEncodedCohereChunk? = nil
            var hangoverWaitMs = 0.0
            var missReason = "no_hangover_task"
            if let preTask = job.preEncodeTask {
                let w0 = CFAbsoluteTimeGetCurrent()
                if let cand = await preTask.value {
                    hangoverWaitMs = max(0.0, (CFAbsoluteTimeGetCurrent() - w0) * 1000.0)
                    let tailOK = vad.usesNeuralVAD
                        ? job.trailingSafeForPreEncode
                        : (job.trailingSafeForPreEncode && WhisperSpeculativeVerifier.isTrailingAudioPureSilence(fullSamples: job.samples, preEncodedSampleCount: cand.sampleCount, maxTrailingRMS: job.maxTrailingRMS))
                    if tailOK {
                        usablePre = cand
                        missReason = "none"
                    } else {
                        missReason = "tail_not_silent"
                    }
                } else {
                    hangoverWaitMs = max(0.0, (CFAbsoluteTimeGetCurrent() - w0) * 1000.0)
                    missReason = "empty_result"
                }
            }

            let graph = cachedContextGraph
            let useOfflineGate = (activeCaptureMode == .manualToggle)
            let preForRun = usablePre
            let result = try await Task.detached(priority: .userInitiated) {
                try engine.transcribe(
                    samples: job.samples,
                    contextGraph: graph,
                    preEncoded: preForRun,
                    applyOfflineVADGate: useOfflineGate
                )
            }.value

            guard !Task.isCancelled, job.epoch == sessionEpoch else { return }
            let nowUptime = CFAbsoluteTimeGetCurrent()
            let sttWallMs = max(0.0, (nowUptime - job.enqueuedAtUptime) * 1000.0)
            let genToks = result.generatedTokenCount
            let perf = STTUtterancePerfSnapshot(
                engine: "cohere2_nano_ane",
                variant: "cohere-transcribe-2.0-nano",
                computeMode: configuration.computePreference.rawValue,
                vadMode: vad.usesNeuralVAD ? "silero" : "energy",
                completionReason: job.completionReason.rawValue,
                audioDurationSec: result.audioDurationSeconds,
                hangoverDurationMs: job.hangoverDurationMs,
                queueWaitMs: queueWaitMs,
                preEncodeHit: usablePre != nil,
                preEncodeMissReason: missReason,
                hangoverWaitMs: hangoverWaitMs,
                hangoverPreEncodeMs: usablePre.map { $0.melMs + $0.encoderMs } ?? 0.0,
                normalizeMs: 0.0,
                melMs: result.melMs,
                encoderCoreMs: result.encoderMs,
                crossKVMs: 0.0,
                encoderTotalMs: result.encoderMs,
                sotDetectMs: 0.0,
                prefillMs: result.prefillMs,
                prefillChunks: 1,
                promptTokens: engine.promptTokenIDs.count,
                decodeLoopMs: result.decodeMs,
                echoGuardRedecodeMs: 0.0,
                generatedTokens: genToks,
                usedBeamRescore: result.usedBeamSearch,
                msPerToken: genToks > 0 ? (result.decodeMs / Double(genToks)) : 0.0,
                sttWallMs: sttWallMs,
                sttPostSpeechEstimateMs: job.hangoverDurationMs + sttWallMs,
                vadFramesScored: job.vadFrames,
                vadAvgFrameMs: job.vadAvgFrameMs,
                vadMaxFrameMs: job.vadMaxFrameMs,
                suppressedReason: result.suppressionReason,
                emittedAtUptimeSeconds: nowUptime
            )
            SkydivePerformanceLogger.shared.recordSTTUtterance(perf)

            let cleaned = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !result.suppressedAsSilence && !cleaned.isEmpty {
                let diag = (voiceCapture ?? reusableCapture)?.currentCaptureDiagnostics() ?? CapturedAudioDiagnostics()
                captureBuffer.recordUtteranceAudio(
                    samples: job.samples,
                    sampleRate: VoiceProcessingAudioCapture.targetSampleRate,
                    diagnostics: diag,
                    clearLiveBuffer: false
                )
                utterancePerfQueue.append(perf)
                if utterancePerfQueue.count > 16 { utterancePerfQueue.removeFirst(utterancePerfQueue.count - 16) }
                SkydiveRuntimeLogger.shared.info(
                    "stt.cohere2",
                    String(format: "final dur=%.2fs enc=%.1fms pre=%.1fms dec=%.1fms beam=%@ text=\"%@\"",
                           result.audioDurationSeconds, result.encoderMs, result.prefillMs, result.decodeMs,
                           result.usedBeamSearch ? "4" : "1", cleaned)
                )
                job.handler(.finalTranscript(cleaned))
            }
        } catch {
            guard !Task.isCancelled, job.epoch == sessionEpoch else { return }
            SkydiveRuntimeLogger.shared.error("stt.cohere2", "failed: \(error.localizedDescription)")
            job.handler(.error("Cohere 2 Nano ANE failed: \(error.localizedDescription)"))
        }
    }
}
