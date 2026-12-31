import CoreML
import Foundation

/// Typed errors emitted by the native in-process Supertonic 3 Pure-ANE CoreML TTS engine.
public enum Supertonic3ANEError: Error, Sendable, LocalizedError, Equatable {
    case missingArtifacts(String)
    case emptyText
    case invalidVoiceStyle(String)
    case invalidTokenizer(String)
    case inferenceFailed(String)

    public var errorDescription: String? {
        switch self {
        case .missingArtifacts(let detail):
            return "Supertonic 3 Native ANE artifacts missing: \(detail)"
        case .emptyText:
            return "Input text is empty"
        case .invalidVoiceStyle(let detail):
            return "Invalid Supertonic 3 voice style JSON: \(detail)"
        case .invalidTokenizer(let detail):
            return "Invalid Supertonic 3 unicode indexer: \(detail)"
        case .inferenceFailed(let detail):
            return "Supertonic 3 Native ANE inference failed: \(detail)"
        }
    }
}

/// VectorEstimator precision variant for the native in-process Supertonic 3 Pure-ANE bundle.
public enum Supertonic3ANEVariant: String, Codable, Sendable, Equatable {
    /// Winning default (`ve_unroll8_fp16.mlmodelc`): highest FP16 ODE fidelity, 100% ANE, ~43 ms / 207x RTFx.
    case fp16 = "fp16"
    /// Compact optional (`ve_unroll8_w8.mlmodelc`): -61 MB disk, ~41 ms / 217x RTFx, slight VE SNR drop.
    case w8 = "w8"
}

/// Configuration for Skydive's native in-process Supertonic 3 Pure-ANE TTS backend (0% GPU, no daemon).
public struct Supertonic3ANEConfiguration: Sendable, Equatable {
    public static let defaultRelativeDirectory = "experiments/models/supertonic-3-ane"
    public static let defaultModelSubpath = "supertonic-3-ane"
    public static let defaultVoice = "F4"
    public static let defaultSpeed: Float = 1.05
    public static let defaultFadeMs: Double = 6.0
    public static let defaultMaxChunkCharacters = 114
    public static let defaultFirstChunkTargetCharacters = 52

    /// Canonical single source of truth for the default FP16 Supertonic 3 Pure-ANE bundle layout.
    public static let requiredRelativeFiles: [String] = [
        "DurationPredictor_v2.mlmodelc",
        "TextEncoder_v2.mlmodelc",
        "CondPrecompute_v2.mlmodelc",
        "ve_unroll8_fp16.mlmodelc",
        "Vocoder_v2.mlmodelc",
        "dp_char_embed.bin",
        "te_char_embed.bin",
        "rope_theta.bin",
        "unicode_indexer.json",
        "voice_styles/F4.json",
    ]

    public let modelDirectory: String
    public let voice: String
    public let defaultLanguage: String
    public let speed: Float
    public let variant: Supertonic3ANEVariant
    public let fadeMs: Double
    public let maxChunkCharacters: Int
    public let firstChunkTargetCharacters: Int

    public init(
        modelDirectory: String = Supertonic3ANEConfiguration.defaultRelativeDirectory,
        voice: String = Supertonic3ANEConfiguration.defaultVoice,
        defaultLanguage: String = "auto",
        speed: Float = Supertonic3ANEConfiguration.defaultSpeed,
        variant: Supertonic3ANEVariant = .fp16,
        fadeMs: Double = Supertonic3ANEConfiguration.defaultFadeMs,
        maxChunkCharacters: Int = Supertonic3ANEConfiguration.defaultMaxChunkCharacters,
        firstChunkTargetCharacters: Int = Supertonic3ANEConfiguration.defaultFirstChunkTargetCharacters
    ) {
        self.modelDirectory = modelDirectory
        let trimmedVoice = voice.trimmingCharacters(in: .whitespacesAndNewlines)
        self.voice = trimmedVoice.isEmpty ? Self.defaultVoice : trimmedVoice
        let trimmedLang = defaultLanguage.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        self.defaultLanguage = trimmedLang.isEmpty ? "auto" : trimmedLang
        let safeSpeed = speed.isFinite ? speed : Self.defaultSpeed
        self.speed = max(0.5, min(2.0, safeSpeed))
        self.variant = variant
        self.fadeMs = fadeMs.isFinite ? max(0.0, min(50.0, fadeMs)) : Self.defaultFadeMs
        self.maxChunkCharacters = max(40, maxChunkCharacters)
        self.firstChunkTargetCharacters = max(24, min(firstChunkTargetCharacters, self.maxChunkCharacters))
    }

    public var directoryURL: URL { URL(fileURLWithPath: modelDirectory, isDirectory: true) }
    public var durationPredictorURL: URL { directoryURL.appendingPathComponent("DurationPredictor_v2.mlmodelc", isDirectory: true) }
    public var textEncoderURL: URL { directoryURL.appendingPathComponent("TextEncoder_v2.mlmodelc", isDirectory: true) }
    public var condPrecomputeURL: URL { directoryURL.appendingPathComponent("CondPrecompute_v2.mlmodelc", isDirectory: true) }
    public var vectorEstimatorURL: URL {
        let name = (variant == .w8) ? "ve_unroll8_w8.mlmodelc" : "ve_unroll8_fp16.mlmodelc"
        return directoryURL.appendingPathComponent(name, isDirectory: true)
    }
    public var vocoderURL: URL { directoryURL.appendingPathComponent("Vocoder_v2.mlmodelc", isDirectory: true) }
    public var dpCharEmbedURL: URL { directoryURL.appendingPathComponent("dp_char_embed.bin") }
    public var teCharEmbedURL: URL { directoryURL.appendingPathComponent("te_char_embed.bin") }
    public var ropeThetaURL: URL { directoryURL.appendingPathComponent("rope_theta.bin") }
    public var unicodeIndexerURL: URL { directoryURL.appendingPathComponent("unicode_indexer.json") }
    public var voiceStylesDirectoryURL: URL { directoryURL.appendingPathComponent("voice_styles", isDirectory: true) }

    public func voiceStyleURL(for requestedVoice: String? = nil) -> URL {
        let target = (requestedVoice?.trimmingCharacters(in: .whitespacesAndNewlines)).flatMap {
            $0.isEmpty ? nil : $0
        } ?? voice
        let safeName = target.hasSuffix(".json") ? target : "\(target).json"
        let candidate = voiceStylesDirectoryURL.appendingPathComponent(safeName)
        if FileManager.default.fileExists(atPath: candidate.path) {
            return candidate
        }
        return voiceStylesDirectoryURL.appendingPathComponent("\(Self.defaultVoice).json")
    }

    public var displayName: String {
        let variantSuffix = (variant == .w8) ? " · W8" : ""
        return "Supertonic 3 Native ANE (\(voice)\(variantSuffix) · 0% GPU)"
    }

    public var hasRequiredArtifacts: Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: durationPredictorURL.path)
            && fm.fileExists(atPath: textEncoderURL.path)
            && fm.fileExists(atPath: condPrecomputeURL.path)
            && fm.fileExists(atPath: vectorEstimatorURL.path)
            && fm.fileExists(atPath: vocoderURL.path)
            && fm.fileExists(atPath: dpCharEmbedURL.path)
            && fm.fileExists(atPath: teCharEmbedURL.path)
            && fm.fileExists(atPath: ropeThetaURL.path)
            && fm.fileExists(atPath: unicodeIndexerURL.path)
            && fm.fileExists(atPath: voiceStyleURL().path)
    }

    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment,
        defaults: UserDefaults = SkydiveMemoryBudgetMode.sharedPreferencesStore()
    ) -> Supertonic3ANEConfiguration? {
        let rawEngine = env["SKYDIVE_TTS_ENGINE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() ?? ""
        if rawEngine == "apple" || rawEngine == "avspeech"
            || rawEngine == "http" || rawEngine == "daemon"
        {
            return nil
        }

        let explicitDir = env["SKYDIVE_SUPERTONIC_ANE_DIR"]?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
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

        let voice = SpeechOutputPreferences.resolveVoice(environment: env, defaults: defaults)
        let lang = env["SKYDIVE_TTS_LANGUAGE"]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "auto"
        let speed = SpeechOutputPreferences.resolveSpeed(environment: env, defaults: defaults)
        let rawVariant = env["SKYDIVE_TTS_VARIANT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() ?? "fp16"
        let variant: Supertonic3ANEVariant = (rawVariant == "w8") ? .w8 : .fp16

        let cfg = Supertonic3ANEConfiguration(
            modelDirectory: resolvedDir,
            voice: voice,
            defaultLanguage: lang,
            speed: speed,
            variant: variant
        )
        return cfg.hasRequiredArtifacts ? cfg : nil
    }
}

/// Pure text normalization, language detection, and NFKD unicode-index encoding for Supertonic 3.
public enum Supertonic3TextProcessor {
    public static let supportedLanguages: Set<String> = [
        "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es",
        "et", "fi", "fr", "hi", "hr", "hu", "id", "it", "lt", "lv",
        "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi",
    ]

    private static let germanFunctionWords: Set<String> = [
        "und", "der", "die", "das", "nicht", "ist", "ich", "mit", "für", "auf",
        "eine", "ein", "auch", "oder", "wird", "dass", "sind", "aber", "von", "zu",
    ]

    private static let germanSpecialChars: Set<Character> = ["ä", "ö", "ü", "Ä", "Ö", "Ü", "ß"]

    private static let terminalPunctuation: Set<Character> = [
        ".", "!", "?", "…", ";", ":", ",", "\"", "'", ")", "]",
    ]

    public static func detectLanguage(for text: String, preferred: String = "auto") -> String {
        let pref = preferred.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if !pref.isEmpty && pref != "auto" && supportedLanguages.contains(pref) {
            return pref
        }
        if text.contains(where: { germanSpecialChars.contains($0) }) {
            return "de"
        }
        let words = text
            .lowercased()
            .split(whereSeparator: { !$0.isLetter })
        var deHits = 0
        for word in words {
            if germanFunctionWords.contains(String(word)) {
                deHits += 1
                if deHits >= 2 {
                    return "de"
                }
            }
        }
        return "en"
    }

    public static func normalizeText(_ text: String) -> String {
        var cleaned = ""
        cleaned.reserveCapacity(text.count + 2)
        for scalar in text.unicodeScalars {
            switch scalar.value {
            case 0x201C, 0x201D, 0x201E, 0x201F: // curly double quotes
                cleaned.append("\"")
            case 0x2018, 0x2019, 0x201A, 0x201B: // curly single quotes
                cleaned.append("'")
            case 0x2013, 0x2014: // en-dash, em-dash
                cleaned.append(", ")
            case 0x0000...0x0008, 0x000B, 0x000C, 0x000E...0x001F, 0x007F:
                continue
            default:
                cleaned.unicodeScalars.append(scalar)
            }
        }

        let collapsed = cleaned
            .split(whereSeparator: { $0.isWhitespace || $0.isNewline })
            .joined(separator: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !collapsed.isEmpty else { return "" }

        if let last = collapsed.last, terminalPunctuation.contains(last) {
            return collapsed
        }
        return collapsed + "."
    }

    public static func encodeText(
        _ text: String,
        language: String,
        unicodeIndexer: [Int],
        maxTokens: Int = 256
    ) -> [Int] {
        guard maxTokens > 0, !unicodeIndexer.isEmpty else { return [] }
        let normalized = normalizeText(text)
        guard !normalized.isEmpty else { return [] }

        let safeLang = supportedLanguages.contains(language.lowercased()) ? language.lowercased() : "en"

        func mapNFKD(_ s: String) -> [Int] {
            let decomposed = s.decomposedStringWithCompatibilityMapping
            var ids: [Int] = []
            ids.reserveCapacity(decomposed.unicodeScalars.count)
            for scalar in decomposed.unicodeScalars {
                let code = Int(scalar.value)
                if code >= 0 && code < unicodeIndexer.count {
                    let id = unicodeIndexer[code]
                    if id >= 0 {
                        ids.append(id)
                    }
                }
            }
            return ids
        }

        let openTag = mapNFKD("<\(safeLang)>")
        let body = mapNFKD(normalized)
        let closeTag = mapNFKD("</\(safeLang)>")
        let combined = openTag + body + closeTag
        if combined.count <= maxTokens {
            return combined
        }
        if maxTokens < openTag.count + closeTag.count || maxTokens < 10 {
            return Array(combined.prefix(maxTokens))
        }
        let maxBody = max(0, maxTokens - openTag.count - closeTag.count)
        return openTag + Array(body.prefix(maxBody)) + closeTag
    }
}

/// Static bucket selection, duration-to-latent sizing, and length-normalized RoPE computation.
public enum Supertonic3BucketSelector {
    public static let sampleRate = 44_100
    public static let chunkSamples = 3_072
    public static let latentChannels = 144
    public static let ropeHalfDim = 32
    public static let textBuckets: [Int] = [64, 128, 256]
    public static let latBuckets: [Int] = [64, 128, 256]
    public static let maxVELatentLength = 128
    public static let veBuckets: [(name: String, textBucket: Int, latBucket: Int)] = [
        ("t64_l64", 64, 64),
        ("t128_l128", 128, 128),
        ("t256_l128", 256, 128),
    ]

    public static func selectTextBucket(for textLen: Int) -> Int {
        for b in textBuckets where textLen <= b {
            return b
        }
        return textBuckets[textBuckets.count - 1]
    }

    public static func selectLatentBucket(for latLen: Int) -> Int {
        for b in latBuckets where latLen <= b {
            return b
        }
        return latBuckets[latBuckets.count - 1]
    }

    public static func selectVEBucket(textLen: Int, latLen: Int) -> (name: String, textBucket: Int, latBucket: Int) {
        for entry in veBuckets where textLen <= entry.textBucket && latLen <= entry.latBucket {
            return entry
        }
        return veBuckets[veBuckets.count - 1]
    }

    public static func latentLength(
        forDurationSeconds duration: Float,
        speed: Float = 1.0,
        maxLatentLen: Int = maxVELatentLength
    ) -> Int {
        let safeMax = max(1, maxLatentLen)
        let safeDur: Float = (duration.isFinite && duration > 0) ? duration : 0.5
        let safeSpeed: Float = max(0.5, min(2.0, speed.isFinite ? speed : 1.0))
        let effDur = Double(safeDur / safeSpeed)
        let raw = Int(ceil((effDur * Double(sampleRate)) / Double(chunkSamples)))
        return max(1, min(safeMax, raw))
    }

    /// Computes length-normalized RoPE cos/sin tables `[bucketLen * 32]` in FP16,
    /// matching `vector_estimator.onnx` (`pos = arange(bucketLen) / max(validLen, 1)`).
    public static func computeRoPE(
        validLen: Int,
        bucketLen: Int,
        theta: [Float]
    ) -> (cos: [Float16], sin: [Float16]) {
        let dim = min(ropeHalfDim, theta.count)
        let total = max(0, bucketLen) * ropeHalfDim
        var cosOut = [Float16](repeating: 1, count: total)
        var sinOut = [Float16](repeating: 0, count: total)
        let denom = Float(max(validLen, 1))
        for t in 0..<max(0, bucketLen) {
            let pos = Float(t) / denom
            let base = t * ropeHalfDim
            for d in 0..<dim {
                let angle = pos * theta[d]
                cosOut[base + d] = Float16(cosf(angle))
                sinOut[base + d] = Float16(sinf(angle))
            }
        }
        return (cosOut, sinOut)
    }
}

/// Pre-transposed Supertonic 3 speaker voice style buffers ready for zero-copy NCHW CoreML inputs.
public struct Supertonic3VoiceStyle: Sendable, Equatable {
    public static let styleTTLSeq = 50
    public static let styleTTLChannels = 256
    public static let styleDPCount = 128 // [1, 8, 16]

    /// Layout `[c * 50 + s]` matching CoreML `[1, 256, 1, 50]`.
    public let styleTTL_NCHW: [Float16]
    /// Row-major flattened `[1, 8, 16]` -> `[128]` matching CoreML `[1, 128, 1, 1]`.
    public let styleDPFlat: [Float16]

    public init(styleTTL_NCHW: [Float16], styleDPFlat: [Float16]) throws {
        guard styleTTL_NCHW.count == Self.styleTTLChannels * Self.styleTTLSeq else {
            throw Supertonic3ANEError.invalidVoiceStyle("style_ttl must contain \(Self.styleTTLChannels * Self.styleTTLSeq) elements")
        }
        guard styleDPFlat.count == Self.styleDPCount else {
            throw Supertonic3ANEError.invalidVoiceStyle("style_dp must contain \(Self.styleDPCount) elements")
        }
        self.styleTTL_NCHW = styleTTL_NCHW
        self.styleDPFlat = styleDPFlat
    }

    public static func load(from url: URL) throws -> Supertonic3VoiceStyle {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw Supertonic3ANEError.invalidVoiceStyle("Unable to read \(url.path): \(error.localizedDescription)")
        }
        return try parse(data: data)
    }

    public static func parse(data: Data) throws -> Supertonic3VoiceStyle {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw Supertonic3ANEError.invalidVoiceStyle("Top-level JSON must be an object")
        }
        guard let ttlObj = root["style_ttl"] as? [String: Any],
              let ttlDims = ttlObj["dims"] as? [Int],
              ttlDims == [1, styleTTLSeq, styleTTLChannels],
              let ttlRaw = ttlObj["data"] as? [[[NSNumber]]],
              ttlRaw.count == 1,
              ttlRaw[0].count == styleTTLSeq
        else {
            throw Supertonic3ANEError.invalidVoiceStyle("style_ttl must have dims [1, 50, 256]")
        }
        guard let dpObj = root["style_dp"] as? [String: Any],
              let dpDims = dpObj["dims"] as? [Int],
              dpDims == [1, 8, 16],
              let dpRaw = dpObj["data"] as? [[[NSNumber]]],
              dpRaw.count == 1,
              dpRaw[0].count == 8
        else {
            throw Supertonic3ANEError.invalidVoiceStyle("style_dp must have dims [1, 8, 16]")
        }

        var ttlNCHW = [Float16](repeating: 0, count: styleTTLChannels * styleTTLSeq)
        for s in 0..<styleTTLSeq {
            let row = ttlRaw[0][s]
            guard row.count == styleTTLChannels else {
                throw Supertonic3ANEError.invalidVoiceStyle("style_ttl row \(s) has length \(row.count), expected \(styleTTLChannels)")
            }
            for c in 0..<styleTTLChannels {
                let v = row[c].floatValue
                guard v.isFinite else {
                    throw Supertonic3ANEError.invalidVoiceStyle("style_ttl contains non-finite value at (\(s), \(c))")
                }
                ttlNCHW[c * styleTTLSeq + s] = Float16(v)
            }
        }

        var dpFlat = [Float16](repeating: 0, count: styleDPCount)
        for r in 0..<8 {
            let row = dpRaw[0][r]
            guard row.count == 16 else {
                throw Supertonic3ANEError.invalidVoiceStyle("style_dp row \(r) has length \(row.count), expected 16")
            }
            for k in 0..<16 {
                let v = row[k].floatValue
                guard v.isFinite else {
                    throw Supertonic3ANEError.invalidVoiceStyle("style_dp contains non-finite value at (\(r), \(k))")
                }
                dpFlat[r * 16 + k] = Float16(v)
            }
        }

        return try Supertonic3VoiceStyle(styleTTL_NCHW: ttlNCHW, styleDPFlat: dpFlat)
    }
}

/// Deterministic SplitMix64 + Box-Muller Gaussian noise generator for flow-matching latents.
public enum Supertonic3GaussianNoise {
    private struct SplitMix64 {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        mutating func nextUniformOpen01() -> Double {
            let u = Double(next() >> 11) * (1.0 / 9_007_199_254_740_992.0) // 2^53
            return max(1e-12, min(1.0 - 1e-12, u))
        }
    }

    /// Returns `[144 * bucketLen]` FP16 noise where `t < latLen` is `N(0, 1)` and `t >= latLen` is `0`.
    public static func generateLatentNoise(
        latLen: Int,
        bucketLen: Int,
        seed: UInt64? = nil
    ) -> [Float16] {
        let validT = max(0, min(latLen, bucketLen))
        let total = Supertonic3BucketSelector.latentChannels * max(0, bucketLen)
        var out = [Float16](repeating: 0, count: total)
        let initSeed: UInt64
        if let seed {
            initSeed = seed
        } else {
            var sys = SystemRandomNumberGenerator()
            initSeed = sys.next()
        }
        var rng = SplitMix64(state: initSeed)
        let twoPi = 2.0 * Double.pi
        var hasSpare = false
        var spare: Double = 0.0

        func nextNormal() -> Float {
            if hasSpare {
                hasSpare = false
                return Float(spare)
            }
            let u1 = rng.nextUniformOpen01()
            let u2 = rng.nextUniformOpen01()
            let mag = sqrt(-2.0 * log(u1))
            let z0 = mag * cos(twoPi * u2)
            spare = mag * sin(twoPi * u2)
            hasSpare = true
            return Float(z0)
        }

        for c in 0..<Supertonic3BucketSelector.latentChannels {
            let base = c * bucketLen
            for t in 0..<validT {
                out[base + t] = Float16(nextNormal())
            }
        }
        return out
    }
}

/// Output and per-stage latency telemetry from `Supertonic3CoreMLANEEngine.synthesize(...)`.
public struct Supertonic3SynthesisResult: Sendable, Equatable {
    public let samples: [Float]
    public let sampleRate: Int
    public let durationSeconds: Double
    public let bucketName: String
    public let language: String
    public let dpMs: Double
    public let teMs: Double
    public let condMs: Double
    public let veMs: Double
    public let voMs: Double
    public let totalMs: Double
    public let rtfx: Double
    public let modelLoadMs: Double
    public let wasColdLoad: Bool

    public init(
        samples: [Float],
        sampleRate: Int,
        durationSeconds: Double,
        bucketName: String,
        language: String,
        dpMs: Double,
        teMs: Double,
        condMs: Double,
        veMs: Double,
        voMs: Double,
        totalMs: Double,
        rtfx: Double,
        modelLoadMs: Double = 0.0,
        wasColdLoad: Bool = false
    ) {
        self.samples = samples
        self.sampleRate = sampleRate
        self.durationSeconds = durationSeconds
        self.bucketName = bucketName
        self.language = language
        self.dpMs = dpMs
        self.teMs = teMs
        self.condMs = condMs
        self.veMs = veMs
        self.voMs = voMs
        self.totalMs = totalMs
        self.rtfx = rtfx
        self.modelLoadMs = modelLoadMs
        self.wasColdLoad = wasColdLoad
    }
}

private final class Supertonic3DPBucketResources: @unchecked Sendable {
    let textBucket: Int
    let model: MLModel
    let charEmbeds: MLMultiArray
    let styleDPFlat: MLMultiArray
    let textMask: MLMultiArray
    let attnBias: MLMultiArray
    let durOut: MLMultiArray
    let options: MLPredictionOptions

    init(textBucket tb: Int, model: MLModel) throws {
        self.textBucket = tb
        self.model = model
        self.charEmbeds = try MLMultiArray(shape: [1, 64, 1, NSNumber(value: tb)], dataType: .float16)
        self.styleDPFlat = try MLMultiArray(shape: [1, 128, 1, 1], dataType: .float16)
        self.textMask = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: tb)], dataType: .float16)
        self.attnBias = try MLMultiArray(shape: [1, 1, NSNumber(value: tb + 1), NSNumber(value: tb + 1)], dataType: .float16)
        self.durOut = try MLMultiArray(shape: [1], dataType: .float16)
        let opts = MLPredictionOptions()
        opts.outputBackings = ["duration": durOut]
        self.options = opts
    }
}

private final class Supertonic3VEBucketResources: @unchecked Sendable {
    let name: String
    let textBucket: Int
    let latBucket: Int
    let teModel: MLModel
    let condModel: MLModel
    let veModel: MLModel
    let voModel: MLModel

    // Inputs
    let teCharEmbeds: MLMultiArray
    let styleTTL: MLMultiArray
    let textMask: MLMultiArray
    let teAttnBias: MLMultiArray
    let cosK: MLMultiArray
    let sinK: MLMultiArray
    let cosQ: MLMultiArray
    let sinQ: MLMultiArray
    let noisyLatent: MLMultiArray
    let latentMask: MLMultiArray
    let kBias: MLMultiArray

    // Zero-copy outputBackings chained between stages
    let teOut: MLMultiArray
    let textKAll: MLMultiArray
    let textVAll: MLMultiArray
    let styleKAll: MLMultiArray
    let styleVAll: MLMultiArray
    let xtOut: MLMultiArray
    let wavOut: MLMultiArray

    let teOptions: MLPredictionOptions
    let condOptions: MLPredictionOptions
    let veOptions: MLPredictionOptions
    let voOptions: MLPredictionOptions

    init(
        name: String,
        textBucket tb: Int,
        latBucket lb: Int,
        teModel: MLModel,
        condModel: MLModel,
        veModel: MLModel,
        voModel: MLModel
    ) throws {
        self.name = name
        self.textBucket = tb
        self.latBucket = lb
        self.teModel = teModel
        self.condModel = condModel
        self.veModel = veModel
        self.voModel = voModel

        let tbN = NSNumber(value: tb)
        let lbN = NSNumber(value: lb)
        let wavN = NSNumber(value: lb * Supertonic3BucketSelector.chunkSamples)

        self.teCharEmbeds = try MLMultiArray(shape: [1, 256, 1, tbN], dataType: .float16)
        self.styleTTL = try MLMultiArray(shape: [1, 256, 1, 50], dataType: .float16)
        self.textMask = try MLMultiArray(shape: [1, 1, 1, tbN], dataType: .float16)
        self.teAttnBias = try MLMultiArray(shape: [1, 1, tbN, tbN], dataType: .float16)
        self.cosK = try MLMultiArray(shape: [1, 1, tbN, 32], dataType: .float16)
        self.sinK = try MLMultiArray(shape: [1, 1, tbN, 32], dataType: .float16)
        self.cosQ = try MLMultiArray(shape: [1, 1, lbN, 32], dataType: .float16)
        self.sinQ = try MLMultiArray(shape: [1, 1, lbN, 32], dataType: .float16)
        self.noisyLatent = try MLMultiArray(shape: [1, 144, 1, lbN], dataType: .float16)
        self.latentMask = try MLMultiArray(shape: [1, 1, 1, lbN], dataType: .float16)
        self.kBias = try MLMultiArray(shape: [1, 1, 1, tbN], dataType: .float16)

        self.teOut = try MLMultiArray(shape: [1, 256, 1, tbN], dataType: .float16)
        self.textKAll = try MLMultiArray(shape: [4, 8, 64, tbN], dataType: .float16)
        self.textVAll = try MLMultiArray(shape: [4, 8, tbN, 64], dataType: .float16)
        self.styleKAll = try MLMultiArray(shape: [4, 2, 128, 50], dataType: .float16)
        self.styleVAll = try MLMultiArray(shape: [4, 2, 50, 128], dataType: .float16)
        self.xtOut = try MLMultiArray(shape: [1, 144, 1, lbN], dataType: .float16)
        self.wavOut = try MLMultiArray(shape: [1, wavN], dataType: .float16)

        let teOpts = MLPredictionOptions()
        teOpts.outputBackings = ["text_emb": teOut]
        self.teOptions = teOpts

        let condOpts = MLPredictionOptions()
        condOpts.outputBackings = [
            "text_k_all": textKAll,
            "text_v_all": textVAll,
            "style_k_all": styleKAll,
            "style_v_all": styleVAll,
        ]
        self.condOptions = condOpts

        let veOpts = MLPredictionOptions()
        veOpts.outputBackings = ["denoised_latent": xtOut]
        self.veOptions = veOpts

        let voOpts = MLPredictionOptions()
        voOpts.outputBackings = ["wav": wavOut]
        self.voOptions = voOpts
    }
}

/// Pure-ANE CoreML V2 runtime for Supertonic 3 (Path B+2: hoisted + 8-step in-graph unrolled ODE,
/// shared weights, zero-copy `outputBackings`, strictly `cpuAndNeuralEngine` / 0% GPU).
public final class Supertonic3CoreMLANEEngine: @unchecked Sendable {
    public let configuration: Supertonic3ANEConfiguration

    private let dpCharTable: [Float16]
    private let dpVocabSize: Int
    private let teCharTable: [Float16]
    private let teVocabSize: Int
    private let ropeTheta: [Float]
    private let unicodeIndexer: [Int]
    private let defaultVoiceStyle: Supertonic3VoiceStyle
    private var voiceStyleCache: [String: Supertonic3VoiceStyle] = [:]

    private var dpModels: [Int: MLModel] = [:]
    private var teModels: [Int: MLModel] = [:]
    private var condModels: [Int: MLModel] = [:]
    private var veModels: [String: MLModel] = [:]
    private var voModels: [Int: MLModel] = [:]
    private var dpBuckets: [Int: Supertonic3DPBucketResources] = [:]
    private var veBuckets: [String: Supertonic3VEBucketResources] = [:]
    private var warmedBuckets: Set<String> = []
    private let lock = NSLock()

    public init(configuration: Supertonic3ANEConfiguration) throws {
        guard configuration.hasRequiredArtifacts else {
            throw Supertonic3ANEError.missingArtifacts(configuration.modelDirectory)
        }
        self.configuration = configuration

        // Load FP16 embedding tables ([vocab, 64] and [vocab, 256]).
        let dpTable = try Self.loadFP16Binary(url: configuration.dpCharEmbedURL, dim: 64)
        self.dpCharTable = dpTable.values
        self.dpVocabSize = dpTable.rows

        let teTable = try Self.loadFP16Binary(url: configuration.teCharEmbedURL, dim: 256)
        self.teCharTable = teTable.values
        self.teVocabSize = teTable.rows

        // Load RoPE theta ([32] FP32).
        let thetaData = try Data(contentsOf: configuration.ropeThetaURL)
        guard thetaData.count == Supertonic3BucketSelector.ropeHalfDim * MemoryLayout<Float>.stride else {
            throw Supertonic3ANEError.missingArtifacts(
                "rope_theta.bin size mismatch: got \(thetaData.count), expected \(Supertonic3BucketSelector.ropeHalfDim * 4)"
            )
        }
        self.ropeTheta = thetaData.withUnsafeBytes { raw in
            let src = raw.bindMemory(to: UInt32.self)
            return (0..<Supertonic3BucketSelector.ropeHalfDim).map { Float(bitPattern: UInt32(littleEndian: src[$0])) }
        }

        // Load unicode_indexer.json.
        let idxData = try Data(contentsOf: configuration.unicodeIndexerURL)
        guard let idxArray = try? JSONSerialization.jsonObject(with: idxData) as? [Int], !idxArray.isEmpty else {
            throw Supertonic3ANEError.invalidTokenizer("Expected non-empty JSON Int array at \(configuration.unicodeIndexerURL.path)")
        }
        self.unicodeIndexer = idxArray

        // Load default speaker style.
        let style = try Supertonic3VoiceStyle.load(from: configuration.voiceStyleURL())
        self.defaultVoiceStyle = style
        self.voiceStyleCache[configuration.voice.lowercased()] = style
    }

    /// Preloads and warms the fast `t64_l64` bucket (parallel load + one tiny ANE warm-up prediction).
    public func prewarmFastBucket() throws {
        try prewarmBucket(
            dpTB: 64,
            veName: "t64_l64",
            tb: 64,
            lb: 64,
            warmupText: "Hi."
        )
    }

    /// Preloads and warms the standard `t128_l128` bucket (parallel load + one ANE warm-up prediction).
    public func prewarmStandardBucket() throws {
        try prewarmBucket(
            dpTB: 128,
            veName: "t128_l128",
            tb: 128,
            lb: 128,
            warmupText: "Skydive speech synthesis is ready on Apple Neural Engine now."
        )
    }

    /// Preloads and warms both `t64_l64` and `t128_l128` buckets on ANE (idempotent) for 0 ms cold start.
    public func prewarm() throws {
        try prewarmFastBucket()
        try prewarmStandardBucket()
    }

    private func prewarmBucket(
        dpTB: Int,
        veName: String,
        tb: Int,
        lb: Int,
        warmupText: String
    ) throws {
        let shouldRunWarmup: Bool
        lock.lock()
        do {
            _ = try ensureFullBucketLoadedLocked(dpTB: dpTB, veName: veName, tb: tb, lb: lb)
            shouldRunWarmup = !warmedBuckets.contains(veName)
            lock.unlock()
        } catch {
            lock.unlock()
            throw error
        }

        if shouldRunWarmup {
            let res = try synthesize(text: warmupText, language: "en", seed: 0)
            lock.lock()
            warmedBuckets.insert(veName)
            warmedBuckets.insert(res.bucketName)
            lock.unlock()
        }
    }

    /// Releases all compiled CoreML models and pre-allocated `MLMultiArray` buffers immediately.
    public func unloadModels() {
        lock.lock()
        defer { lock.unlock() }
        dpBuckets.removeAll(keepingCapacity: false)
        veBuckets.removeAll(keepingCapacity: false)
        dpModels.removeAll(keepingCapacity: false)
        teModels.removeAll(keepingCapacity: false)
        condModels.removeAll(keepingCapacity: false)
        veModels.removeAll(keepingCapacity: false)
        voModels.removeAll(keepingCapacity: false)
        warmedBuckets.removeAll(keepingCapacity: false)
    }

    /// Synthesizes native 44.1 kHz mono float samples on ANE (`cpuAndNeuralEngine`, 0% GPU).
    public func synthesize(
        text: String,
        language: String? = nil,
        voice: String? = nil,
        speed: Float? = nil,
        seed: UInt64? = nil
    ) throws -> Supertonic3SynthesisResult {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw Supertonic3ANEError.emptyText
        }

        let resolvedLang = Supertonic3TextProcessor.detectLanguage(
            for: trimmed,
            preferred: language ?? configuration.defaultLanguage
        )
        let tokenIDs = Supertonic3TextProcessor.encodeText(
            trimmed,
            language: resolvedLang,
            unicodeIndexer: unicodeIndexer,
            maxTokens: 256
        )
        guard !tokenIDs.isEmpty else {
            throw Supertonic3ANEError.emptyText
        }

        let tStart = Self.nowMs()
        let validT = tokenIDs.count
        let clampedSpeed = max(0.5, min(2.0, (speed?.isFinite == true ? speed! : configuration.speed)))

        lock.lock()
        defer { lock.unlock() }

        let style = try resolveVoiceStyleLocked(voice: voice)

        // Preload DP + predicted VE bucket in a single parallel batch so cold start doesn't pay 5x sequential loads.
        let dpTB = Supertonic3BucketSelector.selectTextBucket(for: validT)
        let predictedVE = Self.predictedVEBucket(forTextBucket: dpTB)
        let loaded = try ensureFullBucketLoadedLocked(
            dpTB: dpTB,
            veName: predictedVE.name,
            tb: predictedVE.textBucket,
            lb: predictedVE.latBucket
        )
        var totalModelLoadMs = loaded.loadMs
        var wasColdLoad = loaded.wasCold
        let dpRes = loaded.dp

        fillCharEmbeds(
            into: dpRes.charEmbeds,
            tokenIDs: tokenIDs,
            table: dpCharTable,
            vocabSize: dpVocabSize,
            channels: 64,
            bucketLen: dpTB
        )
        fillStyleDP(into: dpRes.styleDPFlat, style: style)
        fillMask1D(into: dpRes.textMask, validLen: validT, bucketLen: dpTB)
        fillDPAttnBias(into: dpRes.attnBias, validLen: validT, bucketLen: dpTB)

        let dpProvider = try MLDictionaryFeatureProvider(dictionary: [
            "char_embeds": dpRes.charEmbeds,
            "style_dp_flat": dpRes.styleDPFlat,
            "text_mask": dpRes.textMask,
            "attn_bias": dpRes.attnBias,
        ])
        let t0 = Self.nowMs()
        _ = try dpRes.model.prediction(from: dpProvider, options: dpRes.options)
        let t1 = Self.nowMs()

        let rawDur = Float(dpRes.durOut.dataPointer.assumingMemoryBound(to: Float16.self)[0])
        let effectiveDur = max(0.05, (rawDur.isFinite && rawDur > 0 ? rawDur : 0.5) / clampedSpeed)
        let validL = Supertonic3BucketSelector.latentLength(
            forDurationSeconds: effectiveDur,
            speed: 1.0,
            maxLatentLen: Supertonic3BucketSelector.maxVELatentLength
        )

        // Select VE bucket and match TE/CondPrecompute to the exact same text dimension `tb`.
        let veSel = Supertonic3BucketSelector.selectVEBucket(textLen: validT, latLen: validL)
        let tb = veSel.textBucket
        let lb = veSel.latBucket
        let veRes: Supertonic3VEBucketResources
        if veSel.name == predictedVE.name {
            veRes = loaded.ve
        } else {
            let extraLoad = try loadVEBucketLocked(name: veSel.name, textBucket: tb, latBucket: lb)
            veRes = extraLoad.res
            if extraLoad.wasCold {
                wasColdLoad = true
                totalModelLoadMs += extraLoad.loadMs
            }
        }

        // Fill TE, CondPrecompute, and VE inputs using actual MLMultiArray strides.
        fillCharEmbeds(
            into: veRes.teCharEmbeds,
            tokenIDs: tokenIDs,
            table: teCharTable,
            vocabSize: teVocabSize,
            channels: 256,
            bucketLen: tb
        )
        fillStyleTTL(into: veRes.styleTTL, style: style)
        fillMask1D(into: veRes.textMask, validLen: validT, bucketLen: tb)
        fillTEAttnBias(into: veRes.teAttnBias, validLen: validT, bucketLen: tb)

        let ropeK = Supertonic3BucketSelector.computeRoPE(validLen: validT, bucketLen: tb, theta: ropeTheta)
        let ropeQ = Supertonic3BucketSelector.computeRoPE(validLen: validL, bucketLen: lb, theta: ropeTheta)
        fillRoPE(into: veRes.cosK, values: ropeK.cos, bucketLen: tb)
        fillRoPE(into: veRes.sinK, values: ropeK.sin, bucketLen: tb)
        fillRoPE(into: veRes.cosQ, values: ropeQ.cos, bucketLen: lb)
        fillRoPE(into: veRes.sinQ, values: ropeQ.sin, bucketLen: lb)

        let noise = Supertonic3GaussianNoise.generateLatentNoise(latLen: validL, bucketLen: lb, seed: seed)
        fillLatent(into: veRes.noisyLatent, values: noise, bucketLen: lb)
        fillMask1D(into: veRes.latentMask, validLen: validL, bucketLen: lb)
        fillKBias(into: veRes.kBias, validLen: validT, bucketLen: tb)

        // Stage 2: Text Encoder -> veRes.teOut (zero-copy).
        let teProvider = try MLDictionaryFeatureProvider(dictionary: [
            "char_embeds": veRes.teCharEmbeds,
            "style_ttl": veRes.styleTTL,
            "text_mask": veRes.textMask,
            "attn_bias": veRes.teAttnBias,
        ])
        let t2 = Self.nowMs()
        _ = try veRes.teModel.prediction(from: teProvider, options: veRes.teOptions)
        let t3 = Self.nowMs()

        // Stage 3: Hoisted cross-attention K/V + style K/V precompute -> zero-copy backings.
        let condProvider = try MLDictionaryFeatureProvider(dictionary: [
            "text_emb": veRes.teOut,
            "style_ttl": veRes.styleTTL,
            "cos_k": veRes.cosK,
            "sin_k": veRes.sinK,
        ])
        _ = try veRes.condModel.prediction(from: condProvider, options: veRes.condOptions)
        let t4 = Self.nowMs()

        // Stage 4: 8-step in-graph unrolled ODE VectorEstimator (single ANE dispatch) -> veRes.xtOut.
        let veProvider = try MLDictionaryFeatureProvider(dictionary: [
            "noisy_latent": veRes.noisyLatent,
            "text_k_all": veRes.textKAll,
            "text_v_all": veRes.textVAll,
            "style_k_all": veRes.styleKAll,
            "style_v_all": veRes.styleVAll,
            "latent_mask": veRes.latentMask,
            "k_bias": veRes.kBias,
            "cos_q": veRes.cosQ,
            "sin_q": veRes.sinQ,
            "cos_k": veRes.cosK,
            "sin_k": veRes.sinK,
        ])
        _ = try veRes.veModel.prediction(from: veProvider, options: veRes.veOptions)
        let t5 = Self.nowMs()

        // Stage 5: Causal FP16 Vocoder -> veRes.wavOut.
        let voProvider = try MLDictionaryFeatureProvider(dictionary: [
            "latent": veRes.xtOut,
        ])
        _ = try veRes.voModel.prediction(from: voProvider, options: veRes.voOptions)
        let t6 = Self.nowMs()

        let maxSamples = validL * Supertonic3BucketSelector.chunkSamples
        let targetSamples = min(
            maxSamples,
            max(1, Int((Double(effectiveDur) * Double(Supertonic3BucketSelector.sampleRate)).rounded()))
        )
        var samples = extractWAVSamples(from: veRes.wavOut, count: targetSamples)
        Self.applyFadeInPlace(&samples, sampleRate: Supertonic3BucketSelector.sampleRate, fadeMs: configuration.fadeMs)

        let audioDurationS = Double(samples.count) / Double(Supertonic3BucketSelector.sampleRate)
        let totalMs = max(0.001, t6 - tStart)
        return Supertonic3SynthesisResult(
            samples: samples,
            sampleRate: Supertonic3BucketSelector.sampleRate,
            durationSeconds: audioDurationS,
            bucketName: veSel.name,
            language: resolvedLang,
            dpMs: t1 - t0,
            teMs: t3 - t2,
            condMs: t4 - t3,
            veMs: t5 - t4,
            voMs: t6 - t5,
            totalMs: totalMs,
            rtfx: audioDurationS / (totalMs / 1_000.0),
            modelLoadMs: totalModelLoadMs,
            wasColdLoad: wasColdLoad
        )
    }

    /// Synthesizes native 44.1 kHz mono PCM16 RIFF/WAVE bytes.
    public func synthesizeWAV(
        text: String,
        language: String? = nil,
        voice: String? = nil,
        speed: Float? = nil,
        seed: UInt64? = nil
    ) throws -> Data {
        let result = try synthesize(text: text, language: language, voice: voice, speed: speed, seed: seed)
        return PCM16WAVEncoder.encodeMonoWAV(samples: result.samples, sampleRate: result.sampleRate)
    }

    // MARK: - Private Loading & Stride-Safe Buffer Writers

    private func resolveVoiceStyleLocked(voice: String?) throws -> Supertonic3VoiceStyle {
        guard let requested = voice?.trimmingCharacters(in: .whitespacesAndNewlines), !requested.isEmpty else {
            return defaultVoiceStyle
        }
        let key = requested.lowercased()
        if let cached = voiceStyleCache[key] {
            return cached
        }
        let url = configuration.voiceStyleURL(for: requested)
        let loaded = try Supertonic3VoiceStyle.load(from: url)
        voiceStyleCache[key] = loaded
        return loaded
    }

    private static func predictedVEBucket(forTextBucket dpTB: Int) -> (name: String, textBucket: Int, latBucket: Int) {
        switch dpTB {
        case ...64: return ("t64_l64", 64, 64)
        case ...128: return ("t128_l128", 128, 128)
        default: return ("t256_l128", 256, 128)
        }
    }

    private final class ConcurrentModelLoadState: @unchecked Sendable {
        let lock = NSLock()
        var loaded: [String: MLModel] = [:]
        var firstError: Error?
    }

    private static func loadModelsConcurrently(
        _ specs: [(key: String, url: URL, functionName: String)]
    ) throws -> [String: MLModel] {
        guard !specs.isEmpty else { return [:] }
        if specs.count == 1 {
            let spec = specs[0]
            return [spec.key: try loadCoreMLFunction(at: spec.url, functionName: spec.functionName)]
        }

        let state = ConcurrentModelLoadState()
        DispatchQueue.concurrentPerform(iterations: specs.count) { idx in
            let spec = specs[idx]
            do {
                let model = try loadCoreMLFunction(at: spec.url, functionName: spec.functionName)
                state.lock.lock()
                state.loaded[spec.key] = model
                state.lock.unlock()
            } catch {
                state.lock.lock()
                if state.firstError == nil {
                    state.firstError = error
                }
                state.lock.unlock()
            }
        }

        if let error = state.firstError {
            throw error
        }
        return state.loaded
    }

    private func ensureFullBucketLoadedLocked(
        dpTB: Int,
        veName: String,
        tb: Int,
        lb: Int
    ) throws -> (dp: Supertonic3DPBucketResources, ve: Supertonic3VEBucketResources, wasCold: Bool, loadMs: Double) {
        if let existingDP = dpBuckets[dpTB], let existingVE = veBuckets[veName] {
            return (existingDP, existingVE, false, 0.0)
        }

        let t0 = Self.nowMs()
        var specs: [(key: String, url: URL, functionName: String)] = []

        if dpModels[dpTB] == nil {
            specs.append(("dp_\(dpTB)", configuration.durationPredictorURL, "t\(dpTB)"))
        }
        if teModels[tb] == nil {
            specs.append(("te_\(tb)", configuration.textEncoderURL, "t\(tb)"))
        }
        if condModels[tb] == nil {
            specs.append(("cond_\(tb)", configuration.condPrecomputeURL, "t\(tb)"))
        }
        if veModels[veName] == nil {
            specs.append(("ve_\(veName)", configuration.vectorEstimatorURL, veName))
        }
        if voModels[lb] == nil {
            specs.append(("vo_\(lb)", configuration.vocoderURL, "l\(lb)"))
        }

        let wasCold = !specs.isEmpty
        if wasCold {
            let loaded = try Self.loadModelsConcurrently(specs)
            if let m = loaded["dp_\(dpTB)"] { dpModels[dpTB] = m }
            if let m = loaded["te_\(tb)"] { teModels[tb] = m }
            if let m = loaded["cond_\(tb)"] { condModels[tb] = m }
            if let m = loaded["ve_\(veName)"] { veModels[veName] = m }
            if let m = loaded["vo_\(lb)"] { voModels[lb] = m }
        }

        let dpRes: Supertonic3DPBucketResources
        if let existingDP = dpBuckets[dpTB] {
            dpRes = existingDP
        } else {
            guard let model = dpModels[dpTB] else {
                throw Supertonic3ANEError.inferenceFailed("DurationPredictor#t\(dpTB) missing after load")
            }
            let created = try Supertonic3DPBucketResources(textBucket: dpTB, model: model)
            dpBuckets[dpTB] = created
            dpRes = created
        }

        let veRes: Supertonic3VEBucketResources
        if let existingVE = veBuckets[veName] {
            veRes = existingVE
        } else {
            guard let te = teModels[tb],
                  let cond = condModels[tb],
                  let ve = veModels[veName],
                  let vo = voModels[lb]
            else {
                throw Supertonic3ANEError.inferenceFailed("VE bucket \(veName) models missing after load")
            }
            let created = try Supertonic3VEBucketResources(
                name: veName,
                textBucket: tb,
                latBucket: lb,
                teModel: te,
                condModel: cond,
                veModel: ve,
                voModel: vo
            )
            veBuckets[veName] = created
            veRes = created
        }

        let loadMs = wasCold ? (Self.nowMs() - t0) : 0.0
        return (dpRes, veRes, wasCold, loadMs)
    }

    private func loadVEBucketLocked(
        name: String,
        textBucket tb: Int,
        latBucket lb: Int
    ) throws -> (res: Supertonic3VEBucketResources, wasCold: Bool, loadMs: Double) {
        if let existing = veBuckets[name] {
            return (existing, false, 0.0)
        }
        let t0 = Self.nowMs()
        var specs: [(key: String, url: URL, functionName: String)] = []
        if teModels[tb] == nil {
            specs.append(("te_\(tb)", configuration.textEncoderURL, "t\(tb)"))
        }
        if condModels[tb] == nil {
            specs.append(("cond_\(tb)", configuration.condPrecomputeURL, "t\(tb)"))
        }
        if veModels[name] == nil {
            specs.append(("ve_\(name)", configuration.vectorEstimatorURL, name))
        }
        if voModels[lb] == nil {
            specs.append(("vo_\(lb)", configuration.vocoderURL, "l\(lb)"))
        }
        let wasCold = !specs.isEmpty
        if wasCold {
            let loaded = try Self.loadModelsConcurrently(specs)
            if let m = loaded["te_\(tb)"] { teModels[tb] = m }
            if let m = loaded["cond_\(tb)"] { condModels[tb] = m }
            if let m = loaded["ve_\(name)"] { veModels[name] = m }
            if let m = loaded["vo_\(lb)"] { voModels[lb] = m }
        }
        guard let te = teModels[tb],
              let cond = condModels[tb],
              let ve = veModels[name],
              let vo = voModels[lb]
        else {
            throw Supertonic3ANEError.inferenceFailed("VE bucket \(name) models missing after load")
        }
        let res = try Supertonic3VEBucketResources(
            name: name,
            textBucket: tb,
            latBucket: lb,
            teModel: te,
            condModel: cond,
            veModel: ve,
            voModel: vo
        )
        veBuckets[name] = res
        let loadMs = wasCold ? (Self.nowMs() - t0) : 0.0
        return (res, wasCold, loadMs)
    }

    private static func loadCoreMLFunction(at url: URL, functionName: String) throws -> MLModel {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        cfg.functionName = functionName
        do {
            return try MLModel(contentsOf: url, configuration: cfg)
        } catch {
            throw Supertonic3ANEError.inferenceFailed("Failed to load \(url.lastPathComponent)#\(functionName): \(error.localizedDescription)")
        }
    }

    private static func loadFP16Binary(url: URL, dim: Int) throws -> (values: [Float16], rows: Int) {
        let data = try Data(contentsOf: url)
        let strideBytes = MemoryLayout<UInt16>.stride
        guard data.count > 0, data.count % (dim * strideBytes) == 0 else {
            throw Supertonic3ANEError.missingArtifacts(
                "\(url.lastPathComponent) byte length \(data.count) is not divisible by \(dim * strideBytes)"
            )
        }
        let count = data.count / strideBytes
        var out = [Float16](repeating: 0, count: count)
        data.withUnsafeBytes { raw in
            let src = raw.bindMemory(to: UInt16.self)
            for i in 0..<count {
                out[i] = Float16(bitPattern: UInt16(littleEndian: src[i]))
            }
        }
        return (out, count / dim)
    }

    private func fillCharEmbeds(
        into array: MLMultiArray,
        tokenIDs: [Int],
        table: [Float16],
        vocabSize: Int,
        channels: Int,
        bucketLen: Int
    ) {
        let ptr = array.dataPointer.assumingMemoryBound(to: Float16.self)
        let s = array.strides.map(\.intValue)
        let sC = s[1]
        let sT = s[3]
        let validT = min(tokenIDs.count, bucketLen)
        for c in 0..<channels {
            let rowBase = c * sC
            for t in 0..<validT {
                let rawID = tokenIDs[t]
                let id = (rawID >= 0 && rawID < vocabSize) ? rawID : 0
                ptr[rowBase + t * sT] = table[id * channels + c]
            }
            for t in validT..<bucketLen {
                ptr[rowBase + t * sT] = 0
            }
        }
    }

    private func fillStyleDP(into array: MLMultiArray, style: Supertonic3VoiceStyle) {
        let ptr = array.dataPointer.assumingMemoryBound(to: Float16.self)
        let sC = array.strides[1].intValue
        for c in 0..<Supertonic3VoiceStyle.styleDPCount {
            ptr[c * sC] = style.styleDPFlat[c]
        }
    }

    private func fillStyleTTL(into array: MLMultiArray, style: Supertonic3VoiceStyle) {
        let ptr = array.dataPointer.assumingMemoryBound(to: Float16.self)
        let s = array.strides.map(\.intValue)
        let sC = s[1]
        let sS = s[3]
        let seq = Supertonic3VoiceStyle.styleTTLSeq
        for c in 0..<Supertonic3VoiceStyle.styleTTLChannels {
            let dstBase = c * sC
            let srcBase = c * seq
            for k in 0..<seq {
                ptr[dstBase + k * sS] = style.styleTTL_NCHW[srcBase + k]
            }
        }
    }

    private func fillMask1D(into array: MLMultiArray, validLen: Int, bucketLen: Int) {
        let ptr = array.dataPointer.assumingMemoryBound(to: Float16.self)
        let sT = array.strides[3].intValue
        let clamped = max(0, min(validLen, bucketLen))
        for t in 0..<clamped {
            ptr[t * sT] = 1.0
        }
        for t in clamped..<bucketLen {
            ptr[t * sT] = 0.0
        }
    }

    private func fillKBias(into array: MLMultiArray, validLen: Int, bucketLen: Int) {
        let ptr = array.dataPointer.assumingMemoryBound(to: Float16.self)
        let sT = array.strides[3].intValue
        let clamped = max(0, min(validLen, bucketLen))
        let negInf = Float16(-10_000.0)
        for t in 0..<clamped {
            ptr[t * sT] = 0.0
        }
        for t in clamped..<bucketLen {
            ptr[t * sT] = negInf
        }
    }

    private func fillDPAttnBias(into array: MLMultiArray, validLen: Int, bucketLen: Int) {
        let ptr = array.dataPointer.assumingMemoryBound(to: Float16.self)
        let s = array.strides.map(\.intValue)
        let sRow = s[2]
        let sCol = s[3]
        let n = bucketLen + 1
        let validCols = min(n, 1 + max(0, validLen))
        let negInf = Float16(-10_000.0)
        for r in 0..<n {
            let rowBase = r * sRow
            // Column 0 is always valid (prepended style token).
            for c in 0..<validCols {
                ptr[rowBase + c * sCol] = 0.0
            }
            for c in validCols..<n {
                ptr[rowBase + c * sCol] = negInf
            }
        }
    }

    private func fillTEAttnBias(into array: MLMultiArray, validLen: Int, bucketLen: Int) {
        let ptr = array.dataPointer.assumingMemoryBound(to: Float16.self)
        let s = array.strides.map(\.intValue)
        let sRow = s[2]
        let sCol = s[3]
        let validCols = max(0, min(validLen, bucketLen))
        let negInf = Float16(-10_000.0)
        for r in 0..<bucketLen {
            let rowBase = r * sRow
            for c in 0..<validCols {
                ptr[rowBase + c * sCol] = 0.0
            }
            for c in validCols..<bucketLen {
                ptr[rowBase + c * sCol] = negInf
            }
        }
    }

    private func fillRoPE(into array: MLMultiArray, values: [Float16], bucketLen: Int) {
        let ptr = array.dataPointer.assumingMemoryBound(to: Float16.self)
        let s = array.strides.map(\.intValue)
        let sT = s[2]
        let sD = s[3]
        let half = Supertonic3BucketSelector.ropeHalfDim
        for t in 0..<bucketLen {
            let dstBase = t * sT
            let srcBase = t * half
            for d in 0..<half {
                ptr[dstBase + d * sD] = values[srcBase + d]
            }
        }
    }

    private func fillLatent(into array: MLMultiArray, values: [Float16], bucketLen: Int) {
        let ptr = array.dataPointer.assumingMemoryBound(to: Float16.self)
        let s = array.strides.map(\.intValue)
        let sC = s[1]
        let sT = s[3]
        for c in 0..<Supertonic3BucketSelector.latentChannels {
            let dstBase = c * sC
            let srcBase = c * bucketLen
            for t in 0..<bucketLen {
                ptr[dstBase + t * sT] = values[srcBase + t]
            }
        }
    }

    private func extractWAVSamples(from array: MLMultiArray, count: Int) -> [Float] {
        let ptr = array.dataPointer.assumingMemoryBound(to: Float16.self)
        let sT = array.strides[1].intValue
        let maxAvail = array.shape[1].intValue
        let n = max(0, min(count, maxAvail))
        var out = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let v = Float(ptr[i * sT])
            out[i] = v.isFinite ? max(-1.0, min(1.0, v)) : 0.0
        }
        return out
    }

    private static func applyFadeInPlace(_ samples: inout [Float], sampleRate: Int, fadeMs: Double) {
        guard fadeMs > 0 else { return }
        let fadeSamples = Int(Double(sampleRate) * fadeMs / 1_000.0)
        guard fadeSamples > 0, samples.count > fadeSamples * 2 else { return }
        let lastIdx = samples.count - 1
        for i in 0..<fadeSamples {
            let g = Float(i) / Float(fadeSamples)
            samples[i] *= g
            samples[lastIdx - i] *= g
        }
    }

    private static func nowMs() -> Double {
        Double(DispatchTime.now().uptimeNanoseconds) / 1_000_000.0
    }
}
