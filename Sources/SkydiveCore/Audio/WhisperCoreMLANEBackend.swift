import Accelerate
import AVFAudio
import Compression
import CoreML
import Foundation

/// Compute-unit routing preference for Whisper CoreML V2 engines.
///
/// Measured on Apple Silicon:
/// - `pureANE` (`0% GPU`): encoders and decoders both run on `.cpuAndNeuralEngine`.
/// - `gpuAccelerated`: encoders move to `.cpuAndGPU` (`-162 to -204 ms` per utterance!), while
///   decoders remain on `.cpuAndNeuralEngine` (strictly faster than GPU and avoids the CoreML
///   `.all` `.functionName` compilation error on Large-v3 `decode`).
public enum WhisperComputePreference: String, Codable, Sendable, Equatable {
    case pureANE = "ane"
    case gpuAccelerated = "gpu"

    public static let userDefaultsKey = "skydive.whisperGPUAccelerationEnabled"

    public var isGPUAccelerated: Bool { self == .gpuAccelerated }

    public var encoderComputeUnits: MLComputeUnits {
        switch self {
        case .pureANE: return .cpuAndNeuralEngine
        case .gpuAccelerated: return .cpuAndGPU
        }
    }

    /// Always `.cpuAndNeuralEngine` (faster than GPU on autoregressive/verify decode and avoids `.all` failure on Large-v3).
    public var decoderComputeUnits: MLComputeUnits {
        .cpuAndNeuralEngine
    }

    public var displayTag: String {
        switch self {
        case .pureANE: return "Pure ANE · 0% GPU"
        case .gpuAccelerated: return "GPU Enc + ANE Dec"
        }
    }

    public static func loadPersisted(
        from defaults: UserDefaults = .standard
    ) -> WhisperComputePreference {
        defaults.bool(forKey: userDefaultsKey) ? .gpuAccelerated : .pureANE
    }

    public static func persist(
        _ preference: WhisperComputePreference,
        to defaults: UserDefaults = .standard
    ) {
        defaults.set(preference.isGPUAccelerated, forKey: userDefaultsKey)
    }

    public static func resolve(
        environment: [String: String],
        defaultPreference: WhisperComputePreference = .pureANE
    ) -> WhisperComputePreference {
        if let raw = environment["SKYDIVE_WHISPER_GPU_ACCEL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(), !raw.isEmpty
        {
            if raw == "1" || raw == "true" || raw == "yes" || raw == "on" || raw == "gpu" {
                return .gpuAccelerated
            }
            if raw == "0" || raw == "false" || raw == "no" || raw == "off" || raw == "ane" {
                return .pureANE
            }
        }
        return defaultPreference
    }
}

/// Variant selector for Skydive's native Pure-ANE CoreML Whisper backend (`0% GPU` by default).
public enum WhisperCoreMLANEVariant: String, Codable, Sendable, Equatable {
    /// OpenAI Whisper Large v3 Turbo (809M, 32-layer encoder + 4-layer decoder, 99 languages, V2 CoreML ANE).
    case largeV3Turbo = "whisper_large_v3_turbo_ane"
    /// OpenAI Whisper Large v3 Full (1.55B, 32-layer encoder + 32-layer decoder, 99 languages, V2 CoreML ANE).
    case largeV3 = "whisper_large_v3_ane"

    public var displayName: String {
        displayName(computePreference: .pureANE)
    }

    public func displayName(computePreference: WhisperComputePreference) -> String {
        switch self {
        case .largeV3Turbo: return "Whisper Large v3 Turbo V2 (\(computePreference.displayTag) · 99 langs)"
        case .largeV3: return "Whisper Large v3 V2 (\(computePreference.displayTag) · 99 langs)"
        }
    }

    public var defaultRelativeDirectory: String {
        switch self {
        case .largeV3Turbo: return "experiments/models/whisper-large-v3-turbo-ane"
        case .largeV3: return "experiments/models/whisper-large-v3-ane"
        }
    }
}

/// Configuration for `WhisperCoreMLANEBackend` (native Swift CoreML V2, zero Python, `0% GPU` by default).
public struct WhisperCoreMLANEConfiguration: Sendable, Equatable {
    public let variant: WhisperCoreMLANEVariant
    public let modelDirectory: String
    /// `"auto"` for automatic 99-language detection (English, German, etc.), or explicit code/name like `"en"`, `"de"`, `"English"`, `"German"`.
    public let language: String
    public let maxTokens: Int
    public let maxPromptTokens: Int
    public let noSpeechThreshold: Float
    public let logProbThreshold: Float
    public let compressionRatioThreshold: Double
    public let minSpeechPeakAmplitude: Float
    public let minSpeechRMS: Float
    public let computePreference: WhisperComputePreference
    /// Legacy V1 bundles are disabled by default; opt in explicitly via `SKYDIVE_ALLOW_LEGACY_WHISPER_V1=1`.
    public let allowLegacyV1: Bool
    /// When `false`, skips loading the 3rd CoreML `verify` function (`MLModel`) to save RAM
    /// during standalone Whisper Large-v3 execution (no speculative drafter attached).
    public let loadVerifyModel: Bool

    public init(
        variant: WhisperCoreMLANEVariant = .largeV3Turbo,
        modelDirectory: String,
        language: String = "auto",
        maxTokens: Int = 220,
        maxPromptTokens: Int = 60,
        noSpeechThreshold: Float = 0.60,
        logProbThreshold: Float = -1.0,
        compressionRatioThreshold: Double = 2.2,
        minSpeechPeakAmplitude: Float = 0.008,
        minSpeechRMS: Float = 0.0018,
        computePreference: WhisperComputePreference = .pureANE,
        allowLegacyV1: Bool = false,
        loadVerifyModel: Bool = true
    ) {
        self.variant = variant
        self.modelDirectory = modelDirectory
        self.language = language
        self.maxTokens = max(16, maxTokens)
        self.maxPromptTokens = max(0, min(224, maxPromptTokens))
        self.noSpeechThreshold = noSpeechThreshold
        self.logProbThreshold = logProbThreshold
        self.compressionRatioThreshold = compressionRatioThreshold
        self.minSpeechPeakAmplitude = minSpeechPeakAmplitude
        self.minSpeechRMS = minSpeechRMS
        self.computePreference = computePreference
        self.allowLegacyV1 = allowLegacyV1
        self.loadVerifyModel = loadVerifyModel
    }

    public var melModelURL: URL { URL(fileURLWithPath: modelDirectory).appendingPathComponent("MelSpectrogram.mlmodelc") }
    public var encoderModelURL: URL { URL(fileURLWithPath: modelDirectory).appendingPathComponent("AudioEncoder.mlmodelc") }
    public var decoderModelURL: URL { URL(fileURLWithPath: modelDirectory).appendingPathComponent("TextDecoder.mlmodelc") }
    public var encoderV2ModelURL: URL { URL(fileURLWithPath: modelDirectory).appendingPathComponent("AudioEncoder_v2.mlmodelc") }
    public var crossKVV2ModelURL: URL { URL(fileURLWithPath: modelDirectory).appendingPathComponent("CrossKVProjector_v2.mlmodelc") }
    public var decoderV2ModelURL: URL { URL(fileURLWithPath: modelDirectory).appendingPathComponent("TextDecoder_v2.mlmodelc") }
    public var tokenEmbeddingsURL: URL { URL(fileURLWithPath: modelDirectory).appendingPathComponent("decoder_token_embeddings.bin") }
    public var posEmbeddingsURL: URL { URL(fileURLWithPath: modelDirectory).appendingPathComponent("decoder_pos_embeddings.bin") }
    public var v2ConfigURL: URL { URL(fileURLWithPath: modelDirectory).appendingPathComponent("v2_config.json") }
    public var tokenizerURL: URL { URL(fileURLWithPath: modelDirectory).appendingPathComponent("tokenizer.json") }
    public var generationConfigURL: URL { URL(fileURLWithPath: modelDirectory).appendingPathComponent("generation_config.json") }

    public var hasFastSplitEncoderCrossKV: Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: encoderModelURL.path)
            && fm.fileExists(atPath: crossKVV2ModelURL.path)
    }

    /// Checks that `TextDecoder_v2.mlmodelc/model.mil` wraps `write_state` inside `slice_update`
    /// as required by CoreML's Apple Neural Engine compiler. Returns `true` when `model.mil` is
    /// absent (e.g., synthetic mock directories used in unit tests).
    public var hasANECompatibleDecoderV2StateWrite: Bool {
        let milURL = decoderV2ModelURL.appendingPathComponent("model.mil")
        guard FileManager.default.fileExists(atPath: milURL.path),
              let mil = try? String(contentsOf: milURL, encoding: .utf8)
        else {
            return true
        }
        if mil.contains("write_state(") && !mil.contains("slice_update(") {
            return false
        }
        return true
    }

    public var hasV2ComputeBoundArtifacts: Bool {
        let fm = FileManager.default
        let hasEncoder = fm.fileExists(atPath: encoderV2ModelURL.path) || hasFastSplitEncoderCrossKV
        return fm.fileExists(atPath: melModelURL.path)
            && hasEncoder
            && fm.fileExists(atPath: decoderV2ModelURL.path)
            && hasANECompatibleDecoderV2StateWrite
            && fm.fileExists(atPath: tokenEmbeddingsURL.path)
            && fm.fileExists(atPath: posEmbeddingsURL.path)
            && fm.fileExists(atPath: tokenizerURL.path)
    }

    public var hasLegacyV1Artifacts: Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: melModelURL.path)
            && fm.fileExists(atPath: encoderModelURL.path)
            && fm.fileExists(atPath: decoderModelURL.path)
            && fm.fileExists(atPath: tokenizerURL.path)
    }

    public var hasRequiredArtifacts: Bool {
        if hasV2ComputeBoundArtifacts { return true }
        return allowLegacyV1 && hasLegacyV1Artifacts
    }

    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment,
        defaultComputePreference: WhisperComputePreference = .pureANE,
        memoryPolicy: SkydiveMemoryPolicy = .default
    ) -> WhisperCoreMLANEConfiguration? {
        let rawEngine = env["SKYDIVE_STT_ENGINE"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if rawEngine == "apple" || rawEngine == "speechanalyzer"
            || rawEngine == "qwen3" || rawEngine == "qwen3_ane" || rawEngine == "qwen3_ane_only" || rawEngine == "qwen3_hybrid"
        {
            return nil
        }

        let explicitDir = env["SKYDIVE_WHISPER_ANE_DIR"]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let language = {
            if let raw = env["SKYDIVE_STT_LANGUAGE"]?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty {
                return raw
            }
            return "auto"
        }()
        let computePref = WhisperComputePreference.resolve(
            environment: env,
            defaultPreference: defaultComputePreference
        )
        let allowLegacy = env["SKYDIVE_ALLOW_LEGACY_WHISPER_V1"] == "1"
        _ = memoryPolicy
        let shouldLoadVerifyModel = true

        let requestedSpecPair = rawEngine == "whisper_spec"
            || rawEngine == "whisper_large_v2_spec"
            || rawEngine == "whisper_spec_pair"
            || rawEngine == "large_v2_spec_hangover"
        let requestedLargeV3 = rawEngine == "whisper_large_v3_ane"
            || rawEngine == "whisper_v3_ane"
            || rawEngine == "whisper_large"
            || requestedSpecPair
        let requestedTurbo = rawEngine == "whisper_ane"
            || rawEngine == "whisper_turbo_ane"
            || rawEngine == "whisper_large_v3_turbo_ane"
            || rawEngine == "whisper"

        if !explicitDir.isEmpty {
            let inferredVariant: WhisperCoreMLANEVariant = (requestedLargeV3 || (!requestedTurbo && !explicitDir.lowercased().contains("turbo")))
                ? .largeV3
                : .largeV3Turbo
            let cfg = WhisperCoreMLANEConfiguration(
                variant: inferredVariant,
                modelDirectory: explicitDir,
                language: language,
                computePreference: computePref,
                allowLegacyV1: allowLegacy,
                loadVerifyModel: shouldLoadVerifyModel
            )
            return cfg.hasRequiredArtifacts ? cfg : nil
        }

        let turboResolved = SkydiveArtifactPaths.resolveModelArtifactWithSource(
            modelRelativeSubpath: "whisper-large-v3-turbo-ane",
            legacyRelativePath: WhisperCoreMLANEVariant.largeV3Turbo.defaultRelativeDirectory,
            environment: env
        )
        let largeResolved = SkydiveArtifactPaths.resolveModelArtifactWithSource(
            modelRelativeSubpath: "whisper-large-v3-ane",
            legacyRelativePath: WhisperCoreMLANEVariant.largeV3.defaultRelativeDirectory,
            environment: env
        )

        let turboCfg = WhisperCoreMLANEConfiguration(
            variant: .largeV3Turbo,
            modelDirectory: turboResolved.path,
            language: language,
            computePreference: computePref,
            allowLegacyV1: allowLegacy,
            loadVerifyModel: shouldLoadVerifyModel
        )
        let largeCfg = WhisperCoreMLANEConfiguration(
            variant: .largeV3,
            modelDirectory: largeResolved.path,
            language: language,
            computePreference: computePref,
            allowLegacyV1: allowLegacy,
            loadVerifyModel: shouldLoadVerifyModel
        )

        if requestedLargeV3 || rawEngine.isEmpty {
            if largeResolved.source != .missing && largeCfg.hasRequiredArtifacts { return largeCfg }
            if turboResolved.source != .missing && turboCfg.hasRequiredArtifacts { return turboCfg }
            return nil
        }
        if requestedTurbo {
            if turboResolved.source != .missing && turboCfg.hasRequiredArtifacts { return turboCfg }
            if largeResolved.source != .missing && largeCfg.hasRequiredArtifacts { return largeCfg }
            return nil
        }
        return nil
    }
}

/// Options controlling Whisper CoreML ANE decoding strategy (defaults match context-free greedy decoding).
public struct WhisperDecodingOptions: Codable, Sendable, Equatable {
    public static let `default` = WhisperDecodingOptions()

    public let beamSize: Int
    /// When non-nil and `beamSize > 1`, run fast greedy decoding first and only re-run beam search
    /// (reusing encoder `crossK`/`crossV`) if any non-EOS token had unbiased log-prob below this threshold.
    public let confidenceBeamThreshold: Float?
    public let lengthPenalty: Float
    public let trieBiasTerms: [String]
    public let trieRootBias: Float
    public let trieContinuationBias: Float
    public let trieRootPlausibilityMargin: Float
    public let trieContinuationPlausibilityMargin: Float
    /// Optional `<|startofprev|>` prompt terms (used for A/B comparison against context-free & trie biasing).
    public let promptTerms: [String]
    /// Optional natural-prose `<|startofprev|>` context (takes precedence over `promptTerms` when non-empty).
    public let initialPromptText: String?
    /// When `true` and a `<|startofprev|>` prompt was used, automatically re-decode context-free if the
    /// output echoes the prompt text or term list.
    public let enablePromptEchoGuard: Bool
    /// Optional per-call override for `<|startofprev|>` prompt token budget (clamped `0...224`).
    public let maxPromptTokensOverride: Int?

    public init(
        beamSize: Int = 1,
        confidenceBeamThreshold: Float? = nil,
        lengthPenalty: Float = 0.6,
        trieBiasTerms: [String] = [],
        trieRootBias: Float = 1.2,
        trieContinuationBias: Float = 2.2,
        trieRootPlausibilityMargin: Float = 4.0,
        trieContinuationPlausibilityMargin: Float = 5.0,
        promptTerms: [String] = [],
        initialPromptText: String? = nil,
        enablePromptEchoGuard: Bool = true,
        maxPromptTokensOverride: Int? = nil
    ) {
        self.beamSize = max(1, min(6, beamSize))
        self.confidenceBeamThreshold = confidenceBeamThreshold
        self.lengthPenalty = max(0.0, lengthPenalty)
        self.trieBiasTerms = trieBiasTerms
        self.trieRootBias = max(0.0, min(8.0, trieRootBias))
        self.trieContinuationBias = max(0.0, min(8.0, trieContinuationBias))
        self.trieRootPlausibilityMargin = max(0.0, trieRootPlausibilityMargin)
        self.trieContinuationPlausibilityMargin = max(0.0, trieContinuationPlausibilityMargin)
        self.promptTerms = promptTerms
        self.initialPromptText = initialPromptText
        self.enablePromptEchoGuard = enablePromptEchoGuard
        self.maxPromptTokensOverride = maxPromptTokensOverride.map { max(0, min(224, $0)) }
    }
}

/// Pure, deterministic chunk planner splitting arbitrary Whisper `<|startofprev|>` + `<|sot|>` prefixes
/// across fixed `T=prefillT` CoreML `MLState` prefill passes, right-aligning the final chunk so `<|sot|>`
/// always lands in slot `prefillT - 1`.
public enum WhisperV2PrefillChunkPlanner {
    public struct PrefillChunk: Sendable, Equatable {
        public let startIndex: Int
        public let count: Int
        public let padCount: Int

        public init(startIndex: Int, count: Int, padCount: Int) {
            self.startIndex = startIndex
            self.count = count
            self.padCount = padCount
        }
    }

    public static func planChunks(prefixLength: Int, prefillT: Int) -> [PrefillChunk] {
        guard prefixLength > 0, prefillT > 0 else { return [] }
        var chunks: [PrefillChunk] = []
        var offset = 0
        while offset < prefixLength {
            let remaining = prefixLength - offset
            let count = min(prefillT, remaining)
            let padCount = (offset + count == prefixLength) ? (prefillT - count) : 0
            chunks.append(PrefillChunk(startIndex: offset, count: count, padCount: padCount))
            offset += count
        }
        return chunks
    }
}

/// Pure BPE prefix-tree for shallow, plausibility-gated logit biasing (zero `<|startofprev|>` prompt leak).
public struct WhisperHotwordBiasTrie: Sendable {
    private struct Node: Sendable {
        var children: [Int: Int] = [:]
        var depth: Int = 0
        var isTerminal: Bool = false
    }

    private var nodes: [Node] = [Node()]

    public var isEmpty: Bool {
        nodes.count <= 1
    }

    public init(terms: [String], tokenizer: WhisperBPETokenizer) {
        self.init(terms: terms, encode: { tokenizer.encode($0) })
    }

    public init(terms: [String], encode: (String) -> [Int]) {
        for rawTerm in terms {
            let trimmed = rawTerm.trimmingCharacters(in: .whitespacesAndNewlines)
            guard trimmed.count >= 2 else { continue }

            var variants: [String] = []
            var seen = Set<String>()
            func addVariant(_ v: String) {
                if seen.insert(v).inserted {
                    variants.append(v)
                }
            }
            addVariant(" " + trimmed)
            addVariant(trimmed)
            if let first = trimmed.first, first.isLowercase {
                let cap = first.uppercased() + trimmed.dropFirst()
                addVariant(" " + cap)
                addVariant(cap)
            }

            for variant in variants {
                let tokenIDs = encode(variant)
                guard !tokenIDs.isEmpty else { continue }
                insert(tokenIDs)
            }
        }
    }

    private mutating func insert(_ tokenIDs: [Int]) {
        var nodeIdx = 0
        for (i, tok) in tokenIDs.enumerated() {
            guard tok >= 0 else { return }
            if let existing = nodes[nodeIdx].children[tok] {
                nodeIdx = existing
            } else {
                let newIdx = nodes.count
                nodes.append(Node(children: [:], depth: i + 1, isTerminal: false))
                nodes[nodeIdx].children[tok] = newIdx
                nodeIdx = newIdx
            }
        }
        nodes[nodeIdx].isTerminal = true
    }

    /// Applies plausibility-gated additive logit biases for root and active continuation trie edges.
    /// When a token is reachable from both root and an active continuation node, applies only the
    /// maximum eligible bias (never double-counting). Returns `true` if at least one bias was applied.
    @discardableResult
    public func applyBias(
        to logits: inout [Float],
        activeNodes: [Int],
        rootBias: Float,
        continuationBias: Float,
        rootMargin: Float,
        continuationMargin: Float
    ) -> Bool {
        guard !isEmpty, !logits.isEmpty else { return false }
        var maxLogit: Float = -.greatestFiniteMagnitude
        for v in logits where v.isFinite {
            if v > maxLogit { maxLogit = v }
        }
        guard maxLogit.isFinite else { return false }

        let rootFloor = maxLogit - max(0.0, rootMargin)
        let contFloor = maxLogit - max(0.0, continuationMargin)
        var bestBiasByToken: [Int: Float] = [:]

        if rootBias > 0 {
            for (tok, _) in nodes[0].children {
                guard tok >= 0, tok < logits.count else { continue }
                let v = logits[tok]
                if v.isFinite && v >= rootFloor {
                    if let existing = bestBiasByToken[tok] {
                        if rootBias > existing { bestBiasByToken[tok] = rootBias }
                    } else {
                        bestBiasByToken[tok] = rootBias
                    }
                }
            }
        }

        if continuationBias > 0 {
            for nodeIdx in activeNodes {
                guard nodeIdx > 0, nodeIdx < nodes.count else { continue }
                for (tok, _) in nodes[nodeIdx].children {
                    guard tok >= 0, tok < logits.count else { continue }
                    let v = logits[tok]
                    if v.isFinite && v >= contFloor {
                        if let existing = bestBiasByToken[tok] {
                            if continuationBias > existing { bestBiasByToken[tok] = continuationBias }
                        } else {
                            bestBiasByToken[tok] = continuationBias
                        }
                    }
                }
            }
        }

        guard !bestBiasByToken.isEmpty else { return false }
        for (tok, bias) in bestBiasByToken {
            logits[tok] += bias
        }
        return true
    }

    /// Advances all active trie states (plus root) along `tokenID`, returning deduplicated non-leaf node indices.
    public func advance(activeNodes: [Int], with tokenID: Int) -> [Int] {
        guard !isEmpty else { return [] }
        var next: [Int] = []
        var seen = Set<Int>()

        func tryEdge(from nodeIdx: Int) {
            guard nodeIdx >= 0, nodeIdx < nodes.count else { return }
            guard let child = nodes[nodeIdx].children[tokenID] else { return }
            guard !nodes[child].children.isEmpty else { return }
            if seen.insert(child).inserted {
                next.append(child)
            }
        }

        for nodeIdx in activeNodes where nodeIdx != 0 {
            tryEdge(from: nodeIdx)
        }
        tryEdge(from: 0)
        return next
    }
}

/// Telemetry for lossless speculative verification (e.g. Turbo 4L draft -> Large-v3 32L verify).
public struct WhisperSpeculativeDecodeStats: Codable, Sendable, Equatable {
    public let verifyCalls: Int
    public let totalDraftTokens: Int
    public let acceptedDraftTokens: Int
    public let acceptedPerVerify: Double
    public let acceptanceRate: Double
    public let usedSpeculativeVerify: Bool

    public init(
        verifyCalls: Int,
        totalDraftTokens: Int,
        acceptedDraftTokens: Int,
        acceptedPerVerify: Double,
        acceptanceRate: Double,
        usedSpeculativeVerify: Bool
    ) {
        self.verifyCalls = verifyCalls
        self.totalDraftTokens = totalDraftTokens
        self.acceptedDraftTokens = acceptedDraftTokens
        self.acceptedPerVerify = acceptedPerVerify
        self.acceptanceRate = acceptanceRate
        self.usedSpeculativeVerify = usedSpeculativeVerify
    }
}

/// Pure, deterministic helpers for lossless speculative drafting/verification and VAD hangover pre-encode reuse.
public enum WhisperSpeculativeVerifier {
    /// Selects up to `maxDraftCount` draft tokens aligned after `lastConfirmedToken`.
    /// When the draft and target diverged slightly on the previous batch, performs a short
    /// lookahead search so drafting re-synchronizes instead of collapsing for the rest of the clip.
    public static func nextDraftWindow(
        draftTokens: [Int],
        cursor: Int,
        lastConfirmedToken: Int?,
        maxDraftCount: Int,
        searchLookahead: Int = 6
    ) -> (alignedCursor: Int, draftWindow: [Int]) {
        guard maxDraftCount > 0, cursor >= 0, cursor < draftTokens.count else {
            return (max(0, min(cursor, draftTokens.count)), [])
        }
        var aligned = cursor
        if let lastTok = lastConfirmedToken, searchLookahead > 0 {
            if cursor > 0 && draftTokens[cursor - 1] == lastTok {
                aligned = cursor
            } else {
                let searchEnd = min(draftTokens.count, cursor + searchLookahead)
                if let matchIdx = (cursor..<searchEnd).first(where: { draftTokens[$0] == lastTok }) {
                    aligned = matchIdx + 1
                }
            }
        }
        guard aligned < draftTokens.count else {
            return (aligned, [])
        }
        let end = min(draftTokens.count, aligned + maxDraftCount)
        return (aligned, Array(draftTokens[aligned..<end]))
    }

    /// Evaluates one parallel target-model verification batch against a draft window.
    /// Guarantees 100% lossless exact-greedy token identity with sequential `T=1` decoding.
    public static func evaluateBatch(
        draftWindow: [Int],
        targetPredictions: [Int],
        eosTokenID: Int
    ) -> (acceptedTokens: [Int], matchedDraftCount: Int, hitEOS: Bool) {
        guard !targetPredictions.isEmpty else {
            return ([], 0, false)
        }
        var accepted: [Int] = []
        var matched = 0
        let checkCount = min(draftWindow.count, targetPredictions.count)
        for i in 0..<checkCount {
            let targetTok = targetPredictions[i]
            if targetTok == eosTokenID {
                return (accepted, matched, true)
            }
            accepted.append(targetTok)
            if targetTok == draftWindow[i] {
                matched += 1
            } else {
                return (accepted, matched, false)
            }
        }
        // All draft tokens matched: consume the bonus prediction when available.
        if targetPredictions.count > draftWindow.count {
            let bonus = targetPredictions[draftWindow.count]
            if bonus == eosTokenID {
                return (accepted, matched, true)
            }
            accepted.append(bonus)
        }
        return (accepted, matched, false)
    }

    /// Returns true iff both the whole trailing slice AND every 20 ms sub-frame added after a
    /// speculative VAD hangover pre-encode stay below `maxTrailingRMS`, preventing a short late
    /// word from hiding inside a longer silent tail.
    public static func isTrailingAudioPureSilence(
        fullSamples: [Float],
        preEncodedSampleCount: Int,
        maxTrailingRMS: Float,
        sampleRate: Double = 16_000.0
    ) -> Bool {
        guard preEncodedSampleCount > 0, fullSamples.count >= preEncodedSampleCount else {
            return false
        }
        if fullSamples.count == preEncodedSampleCount {
            return true
        }
        let threshold = Double(max(0.0, maxTrailingRMS))
        let tailStart = preEncodedSampleCount
        let tailEnd = fullSamples.count
        var wholeSumSq: Double = 0
        for i in tailStart..<tailEnd {
            let d = Double(fullSamples[i])
            if d.isFinite { wholeSumSq += d * d }
        }
        let wholeRMS = sqrt(wholeSumSq / Double(tailEnd - tailStart))
        guard wholeRMS <= threshold else { return false }

        let safeRate = (sampleRate.isFinite && sampleRate > 0) ? sampleRate : 16_000.0
        let frameSamples = max(1, Int((safeRate * 0.020).rounded()))
        let minPartialSamples = max(1, frameSamples / 2)
        var offset = tailStart
        while offset < tailEnd {
            let end = min(offset + frameSamples, tailEnd)
            let count = end - offset
            if count < minPartialSamples && offset > tailStart {
                break
            }
            var sumSq: Double = 0
            for i in offset..<end {
                let d = Double(fullSamples[i])
                if d.isFinite { sumSq += d * d }
            }
            if sqrt(sumSq / Double(count)) > threshold {
                return false
            }
            offset = end
        }
        return true
    }
}

extension MLComputeUnits {
    var perfLabel: String {
        switch self {
        case .cpuOnly: return "cpu"
        case .cpuAndGPU: return "cpu_gpu"
        case .cpuAndNeuralEngine: return "cpu_ane"
        case .all: return "all"
        @unknown default: return "unknown"
        }
    }
}

/// Detailed result & telemetry returned by `WhisperCoreMLANEBackend.transcribe(...)`.
public struct WhisperANETranscriptionResult: Codable, Sendable, Equatable {
    public let text: String
    public let variant: WhisperCoreMLANEVariant
    public let detectedLanguage: String
    public let audioDurationSeconds: Double
    public let melMs: Double
    public let encoderMs: Double
    public let decodeMs: Double
    public let totalMs: Double
    public let generatedTokenCount: Int
    public let noSpeechProb: Float
    public let step0EOSProb: Float
    public let languageConfidence: Float
    public let firstTokenLogProb: Float
    public let minTokenLogProb: Float
    public let avgLogProb: Float
    public let compressionRatio: Double
    public let suppressedAsSilenceOrHallucination: Bool
    public let suppressionReason: String?
    public let suppressedText: String?
    public let usedBeamRescore: Bool
    public let generatedTokenIDs: [Int]
    public let speculativeStats: WhisperSpeculativeDecodeStats?
    public let normalizeMs: Double
    public let encoderCoreMs: Double
    public let crossKVMs: Double
    public let sotDetectMs: Double
    public let prefillMs: Double
    public let prefillChunks: Int
    public let promptTokens: Int
    public let decodeLoopMs: Double
    public let echoGuardRedecodeMs: Double
    public let usedPreEncode: Bool
    public let preEncodeMelMs: Double
    public let preEncodeEncoderMs: Double
    public let encoderWeightsMB: Double
    public let decoderWeightsMB: Double
    public let crossKVActivationMB: Double

    public init(
        text: String,
        variant: WhisperCoreMLANEVariant,
        detectedLanguage: String,
        audioDurationSeconds: Double,
        melMs: Double,
        encoderMs: Double,
        decodeMs: Double,
        totalMs: Double,
        generatedTokenCount: Int,
        noSpeechProb: Float,
        step0EOSProb: Float = 0.0,
        languageConfidence: Float = 1.0,
        firstTokenLogProb: Float = 0.0,
        minTokenLogProb: Float = 0.0,
        avgLogProb: Float,
        compressionRatio: Double,
        suppressedAsSilenceOrHallucination: Bool = false,
        suppressionReason: String? = nil,
        suppressedText: String? = nil,
        usedBeamRescore: Bool = false,
        generatedTokenIDs: [Int] = [],
        speculativeStats: WhisperSpeculativeDecodeStats? = nil,
        normalizeMs: Double = 0.0,
        encoderCoreMs: Double = 0.0,
        crossKVMs: Double = 0.0,
        sotDetectMs: Double = 0.0,
        prefillMs: Double = 0.0,
        prefillChunks: Int = 0,
        promptTokens: Int = 0,
        decodeLoopMs: Double = 0.0,
        echoGuardRedecodeMs: Double = 0.0,
        usedPreEncode: Bool = false,
        preEncodeMelMs: Double = 0.0,
        preEncodeEncoderMs: Double = 0.0,
        encoderWeightsMB: Double = 0.0,
        decoderWeightsMB: Double = 0.0,
        crossKVActivationMB: Double = 0.0
    ) {
        self.text = text
        self.variant = variant
        self.detectedLanguage = detectedLanguage
        self.audioDurationSeconds = audioDurationSeconds
        self.melMs = melMs
        self.encoderMs = encoderMs
        self.decodeMs = decodeMs
        self.totalMs = totalMs
        self.generatedTokenCount = generatedTokenCount
        self.noSpeechProb = noSpeechProb
        self.step0EOSProb = step0EOSProb
        self.languageConfidence = languageConfidence
        self.firstTokenLogProb = firstTokenLogProb
        self.minTokenLogProb = minTokenLogProb
        self.avgLogProb = avgLogProb
        self.compressionRatio = compressionRatio
        self.suppressedAsSilenceOrHallucination = suppressedAsSilenceOrHallucination
        self.suppressionReason = suppressionReason
        self.suppressedText = suppressedText
        self.usedBeamRescore = usedBeamRescore
        self.generatedTokenIDs = generatedTokenIDs
        self.speculativeStats = speculativeStats
        self.normalizeMs = normalizeMs
        self.encoderCoreMs = encoderCoreMs
        self.crossKVMs = crossKVMs
        self.sotDetectMs = sotDetectMs
        self.prefillMs = prefillMs
        self.prefillChunks = prefillChunks
        self.promptTokens = promptTokens
        self.decodeLoopMs = decodeLoopMs
        self.echoGuardRedecodeMs = echoGuardRedecodeMs
        self.usedPreEncode = usedPreEncode
        self.preEncodeMelMs = preEncodeMelMs
        self.preEncodeEncoderMs = preEncodeEncoderMs
        self.encoderWeightsMB = encoderWeightsMB
        self.decoderWeightsMB = decoderWeightsMB
        self.crossKVActivationMB = crossKVActivationMB
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.text = try c.decode(String.self, forKey: .text)
        self.variant = try c.decode(WhisperCoreMLANEVariant.self, forKey: .variant)
        self.detectedLanguage = try c.decode(String.self, forKey: .detectedLanguage)
        self.audioDurationSeconds = try c.decode(Double.self, forKey: .audioDurationSeconds)
        self.melMs = try c.decode(Double.self, forKey: .melMs)
        self.encoderMs = try c.decode(Double.self, forKey: .encoderMs)
        self.decodeMs = try c.decode(Double.self, forKey: .decodeMs)
        self.totalMs = try c.decode(Double.self, forKey: .totalMs)
        self.generatedTokenCount = try c.decode(Int.self, forKey: .generatedTokenCount)
        self.noSpeechProb = try c.decode(Float.self, forKey: .noSpeechProb)
        self.step0EOSProb = try c.decodeIfPresent(Float.self, forKey: .step0EOSProb) ?? 0.0
        self.languageConfidence = try c.decode(Float.self, forKey: .languageConfidence)
        self.firstTokenLogProb = try c.decode(Float.self, forKey: .firstTokenLogProb)
        self.minTokenLogProb = try c.decode(Float.self, forKey: .minTokenLogProb)
        self.avgLogProb = try c.decode(Float.self, forKey: .avgLogProb)
        self.compressionRatio = try c.decode(Double.self, forKey: .compressionRatio)
        self.suppressedAsSilenceOrHallucination = try c.decode(Bool.self, forKey: .suppressedAsSilenceOrHallucination)
        self.suppressionReason = try c.decodeIfPresent(String.self, forKey: .suppressionReason)
        self.suppressedText = try c.decodeIfPresent(String.self, forKey: .suppressedText)
        self.usedBeamRescore = try c.decode(Bool.self, forKey: .usedBeamRescore)
        self.generatedTokenIDs = try c.decode([Int].self, forKey: .generatedTokenIDs)
        self.speculativeStats = try c.decodeIfPresent(WhisperSpeculativeDecodeStats.self, forKey: .speculativeStats)
        self.normalizeMs = try c.decodeIfPresent(Double.self, forKey: .normalizeMs) ?? 0.0
        self.encoderCoreMs = try c.decodeIfPresent(Double.self, forKey: .encoderCoreMs) ?? 0.0
        self.crossKVMs = try c.decodeIfPresent(Double.self, forKey: .crossKVMs) ?? 0.0
        self.sotDetectMs = try c.decodeIfPresent(Double.self, forKey: .sotDetectMs) ?? 0.0
        self.prefillMs = try c.decodeIfPresent(Double.self, forKey: .prefillMs) ?? 0.0
        self.prefillChunks = try c.decodeIfPresent(Int.self, forKey: .prefillChunks) ?? 0
        self.promptTokens = try c.decodeIfPresent(Int.self, forKey: .promptTokens) ?? 0
        self.decodeLoopMs = try c.decodeIfPresent(Double.self, forKey: .decodeLoopMs) ?? 0.0
        self.echoGuardRedecodeMs = try c.decodeIfPresent(Double.self, forKey: .echoGuardRedecodeMs) ?? 0.0
        self.usedPreEncode = try c.decodeIfPresent(Bool.self, forKey: .usedPreEncode) ?? false
        self.preEncodeMelMs = try c.decodeIfPresent(Double.self, forKey: .preEncodeMelMs) ?? 0.0
        self.preEncodeEncoderMs = try c.decodeIfPresent(Double.self, forKey: .preEncodeEncoderMs) ?? 0.0
        self.encoderWeightsMB = try c.decodeIfPresent(Double.self, forKey: .encoderWeightsMB) ?? 0.0
        self.decoderWeightsMB = try c.decodeIfPresent(Double.self, forKey: .decoderWeightsMB) ?? 0.0
        self.crossKVActivationMB = try c.decodeIfPresent(Double.self, forKey: .crossKVActivationMB) ?? 0.0
    }
}

public enum WhisperCoreMLANEError: Error, Sendable, LocalizedError {
    case missingArtifacts(String)
    case emptyAudio
    case invalidWAVData
    case tokenizerLoadFailed(String)
    case inferenceFailed(String)

    public var errorDescription: String? {
        switch self {
        case .missingArtifacts(let detail): return "Whisper CoreML ANE artifacts missing: \(detail)"
        case .emptyAudio: return "Audio input is empty"
        case .invalidWAVData: return "Invalid PCM16 WAV input"
        case .tokenizerLoadFailed(let detail): return "Whisper BPE tokenizer failed to load: \(detail)"
        case .inferenceFailed(let detail): return "Whisper CoreML ANE inference failed: \(detail)"
        }
    }
}

// MARK: - Anti-Hallucination & Silence Rejection Guard (Pure, Deterministic, Unit-Testable)

/// Deterministic guard protecting Whisper CoreML ANE decoding against silent-audio hallucinations,
/// low-confidence gibberish, and runaway token repetition loops.
public enum WhisperHallucinationGuard {
    /// Returns true if the PCM clip has sufficient peak & RMS speech energy to justify running ANE inference.
    /// Checks whole-clip RMS first, then falls back to scanning 20 ms windows so short quiet off-axis
    /// utterances padded with pre-roll + hangover silence are not falsely dropped.
    public static func hasSpeechEnergy(
        samples: [Float],
        minPeakAmplitude: Float = 0.008,
        minRMS: Float = 0.0018
    ) -> Bool {
        guard !samples.isEmpty else { return false }
        var peak: Float = 0
        var sumSq: Double = 0
        for s in samples {
            let a = abs(s)
            if a > peak { peak = a }
            sumSq += Double(s) * Double(s)
        }
        guard peak >= minPeakAmplitude else { return false }
        let rms = Float(sqrt(sumSq / Double(samples.count)))
        if rms >= minRMS { return true }

        // Windowed fallback: >= 100 ms (5 x 20 ms windows @ 16 kHz) above minRMS * 1.25.
        let windowSamples = 320
        let windowFloor = minRMS * 1.25
        let requiredActiveWindows = 5
        var activeWindows = 0
        var idx = 0
        while idx < samples.count {
            let end = min(idx + windowSamples, samples.count)
            let count = end - idx
            var winSumSq: Double = 0
            for i in idx..<end {
                let d = Double(samples[i])
                winSumSq += d * d
            }
            if Float(sqrt(winSumSq / Double(count))) >= windowFloor {
                activeWindows += 1
                if activeWindows >= requiredActiveWindows {
                    return true
                }
            }
            idx = end
        }
        return false
    }

    /// Detects runaway token loops during live autoregressive decoding so we abort immediately
    /// instead of burning 200+ ANE steps on a degenerate hallucination.
    public static func isRunawayTokenLoop(_ tokens: [Int]) -> Bool {
        let n = tokens.count
        guard n >= 6 else { return false }
        // 1. Six identical consecutive tokens (e.g. "Area Area Area..." or punctuation spam)
        let last = tokens[n - 1]
        if tokens[(n - 6)..<n].allSatisfy({ $0 == last }) {
            return true
        }
        // 2. Repeating k-gram cycle (period 2..6 repeated 3+ consecutive times at tail)
        for period in 2...6 {
            let span = period * 3
            guard n >= span else { continue }
            var matched = true
            for i in 0..<(period * 2) {
                if tokens[n - span + i] != tokens[n - span + i + period] {
                    matched = false
                    break
                }
            }
            if matched { return true }
        }
        return false
    }

    /// Computes zlib compression ratio (`rawUTF8Bytes / compressedBytes`), matching OpenAI Whisper's
    /// canonical `compression_ratio` hallucination metric.
    public static func compressionRatio(of text: String) -> Double {
        let bytes = Array(text.utf8)
        guard bytes.count >= 24 else { return 1.0 }
        let dstCapacity = max(64, bytes.count + 64)
        var dst = [UInt8](repeating: 0, count: dstCapacity)
        let compressedSize = bytes.withUnsafeBufferPointer { srcPtr in
            dst.withUnsafeMutableBufferPointer { dstPtr in
                compression_encode_buffer(
                    dstPtr.baseAddress!,
                    dstCapacity,
                    srcPtr.baseAddress!,
                    bytes.count,
                    nil,
                    COMPRESSION_ZLIB
                )
            }
        }
        guard compressedSize > 0 else { return 1.0 }
        return Double(bytes.count) / Double(compressedSize)
    }

    private static let nonSpeechPhantomPhrases: Set<String> = [
        "thank you",
        "thank you very much",
        "thank you for watching",
        "thanks",
        "thanks for watching",
        "thanks for listening",
        "you",
        "okay",
        "ok",
        "bye",
        "bye bye",
        "goodbye",
        "subscribe",
        "please subscribe",
        "mbc",
        "subtitles by",
        "amara org",
        "untertitel",
        "vielen dank",
        "danke",
        "danke fürs zuschauen",
        "vielen dank fürs zuschauen",
    ]

    /// Computes Whisper's native language-ID certainty `P(best_lang | language_tokens)` from SOT logits.
    /// On real speech, Whisper Large v3 / v3 Turbo assigns `~0.95–0.999` probability mass to the spoken
    /// language; on non-speech clicks or ambient noise, mass spreads across many languages (`~0.35–0.65`).
    public static func detectLanguageAndConfidence(
        fromSOTLogits logits: [Float]
    ) -> (bestLanguageTokenID: Int, confidence: Float) {
        let first = WhisperBPETokenizer.firstLanguageTokenID
        let last = min(WhisperBPETokenizer.lastLanguageTokenID, logits.count - 1)
        guard first <= last else { return (50259, 0) }

        var bestID = 50259
        var bestVal: Float = -.greatestFiniteMagnitude
        for lid in first...last {
            let v = logits[lid]
            if v.isFinite && v > bestVal {
                bestVal = v
                bestID = lid
            }
        }
        guard bestVal.isFinite else { return (50259, 0) }
        var sumExp: Double = 0
        for lid in first...last {
            let v = logits[lid]
            if v.isFinite {
                sumExp += exp(Double(v - bestVal))
            }
        }
        let confidence = sumExp > 0 ? Float(1.0 / sumExp) : 0
        return (bestID, confidence)
    }

    /// Returns true if the transcript is one of Whisper's well-known silence/click phantom phrases
    /// (or contains zero alphanumeric speech characters).
    public static func isKnownNonSpeechPhantom(_ text: String) -> Bool {
        let normalized = text
            .lowercased()
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { !$0.isEmpty }
            .joined(separator: " ")
        if normalized.isEmpty { return true }
        return nonSpeechPhantomPhrases.contains(normalized)
    }

    private static let echoStopWords: Set<String> = [
        "the", "a", "an", "to", "of", "in", "is", "it", "and", "on", "for", "we", "i",
        "that", "this", "with", "be", "are", "as", "at", "or", "by", "from", "can", "not",
    ]

    /// Detects when Whisper echoes its `<|startofprev|>` prompt (either as a verbatim contiguous
    /// substring copy or high content-word overlap on a short/medium utterance).
    public static func isLikelyPromptEcho(transcript: String, promptText: String) -> Bool {
        let normTranscript = TranscriptConsensusAnalyzer.normalizeForComparison(transcript, mode: .normalizedWords)
        let normPrompt = TranscriptConsensusAnalyzer.normalizeForComparison(promptText, mode: .normalizedWords)
        guard !normTranscript.isEmpty, !normPrompt.isEmpty else { return false }

        let tWords = normTranscript.split(separator: " ").map(String.init)
        let pWords = normPrompt.split(separator: " ").map(String.init)
        guard tWords.count >= 2, !pWords.isEmpty else { return false }

        // Check 1: Verbatim contiguous substring copy of prompt prose/list
        if normTranscript.count >= 18 && (" " + normPrompt + " ").contains(" " + normTranscript + " ") {
            return true
        }

        // Check 2: High content-word overlap on short/medium clips
        if tWords.count <= 14 {
            let promptSet = Set(pWords)
            let contentWords = tWords.filter { !echoStopWords.contains($0) }
            if contentWords.count >= 2 {
                let matchedContent = contentWords.filter { promptSet.contains($0) }.count
                let matchedAll = tWords.filter { promptSet.contains($0) }.count
                let contentRatio = Double(matchedContent) / Double(contentWords.count)
                let allRatio = Double(matchedAll) / Double(tWords.count)
                if contentRatio >= 0.75 && allRatio >= 0.70 {
                    return true
                }
            }
        }

        // Check 3: Leading prefix-fragment continuation echo (e.g. "uses p50. Actual speech...")
        // triggered when a `<|startofprev|>` prompt ends mid-clause or Whisper spills a short fragment.
        if let termIdx = transcript.firstIndex(where: { $0 == "." || $0 == "!" || $0 == "?" }) {
            let afterTerm = transcript[transcript.index(after: termIdx)...]
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !afterTerm.isEmpty {
                let leadingRaw = String(transcript[..<termIdx])
                let leadingNorm = TranscriptConsensusAnalyzer.normalizeForComparison(
                    leadingRaw,
                    mode: .normalizedWords
                )
                let leadWords = leadingNorm.split(separator: " ").map(String.init)
                if leadWords.count >= 2,
                   leadWords.count <= 6,
                   leadWords.contains(where: { !echoStopWords.contains($0) }),
                   (" " + normPrompt + " ").contains(" " + leadingNorm + " ")
                {
                    return true
                }
            }
        }
        return false
    }

    /// Evaluates post-decode silence & hallucination criteria using Whisper's own canonical native signals
    /// (`noSpeechProb`, `step0EOSProb`, `firstTokenLogProb`, `avgLogProb`, `compressionRatio`, and
    /// repetition loop cutoff). Language-ID certainty (`languageConfidence`) is intentionally NOT used
    /// to reject speech because bilingual/accented/technical speech legitimately splits probability mass
    /// across multiple languages.
    public static func suppressionReason(
        text: String,
        noSpeechProb: Float,
        avgLogProb: Float,
        compressionRatio: Double,
        hitLoopCutoff: Bool,
        noSpeechThreshold: Float = 0.60,
        logProbThreshold: Float = -1.0,
        compressionRatioThreshold: Double = 2.2,
        languageConfidence: Float = 1.0,
        firstTokenLogProb: Float = 0.0,
        audioDurationSeconds: Double = 3.0,
        step0EOSProb: Float = 0.0
    ) -> String? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return "empty_output" }
        if hitLoopCutoff { return "repetition_loop_cutoff" }
        if noSpeechProb >= max(noSpeechThreshold, 0.78) {
            return String(format: "high_no_speech_prob(%.2f)", noSpeechProb)
        }
        if noSpeechProb >= noSpeechThreshold && avgLogProb < logProbThreshold {
            return String(format: "no_speech_and_low_logprob(ns=%.2f,lp=%.2f)", noSpeechProb, avgLogProb)
        }
        if avgLogProb < (logProbThreshold - 0.35) {
            return String(format: "very_low_avg_logprob(%.2f)", avgLogProb)
        }
        if trimmed.count >= 32 && compressionRatio > compressionRatioThreshold {
            return String(format: "high_compression_ratio(%.2f)", compressionRatio)
        }
        // Native Whisper step-0 `<|endoftext|>` signal captured BEFORE `beginSuppressTokens` masks 50257.
        // Works structurally across both Large-v3 and distilled v3-Turbo (where `<|nospeech|>` can be near 0).
        if step0EOSProb >= 0.70 || (step0EOSProb >= 0.50 && avgLogProb < -0.50) {
            return String(format: "whisper_step0_eos(eos=%.2f,lp=%.2f)", step0EOSProb, avgLogProb)
        }
        // Known Whisper silence/click phantoms ("Thank you.", "Okay.", "You", etc.) rejected strictly
        // using Whisper's native speech/decoding signals (never language-ID certainty).
        if isKnownNonSpeechPhantom(trimmed) {
            let weakSpeechSignal = noSpeechProb >= 0.40
                || step0EOSProb >= 0.25
                || firstTokenLogProb < -0.70
                || avgLogProb < -0.60
            if weakSpeechSignal {
                return String(
                    format: "whisper_non_speech_phantom(ns=%.2f,eos=%.2f,ft=%.2f,lp=%.2f)",
                    noSpeechProb,
                    step0EOSProb,
                    firstTokenLogProb,
                    avgLogProb
                )
            }
        }
        return nil
    }
}

// MARK: - Pure-Swift Whisper v3 Multilingual GPT-2 Byte-Level BPE Tokenizer

/// Zero-Python Whisper v3 byte-level BPE tokenizer loaded from HuggingFace `tokenizer.json` + `generation_config.json`.
/// Supports encoding `initial_prompt` strings, decoding all 99 languages cleanly (including UTF-8 umlauts),
/// and resolving language tokens (`<|en|>`, `<|de|>`, etc.).
public final class WhisperBPETokenizer: @unchecked Sendable {
    public static let eosTokenID: Int = 50257
    public static let sotTokenID: Int = 50258
    public static let firstLanguageTokenID: Int = 50259
    public static let lastLanguageTokenID: Int = 50358
    public static let translateTokenID: Int = 50359
    public static let transcribeTokenID: Int = 50360
    public static let startOfLMTokenID: Int = 50361
    public static let startOfPrevTokenID: Int = 50362
    public static let noSpeechTokenID: Int = 50363
    public static let noTimestampsTokenID: Int = 50364
    public static let firstTimestampTokenID: Int = 50365
    public static let vocabSize: Int = 51866

    private let idToPiece: [Int: String]
    private let pieceToID: [String: Int]
    private let mergeRanks: [String: Int]
    private let byteEncoder: [UInt8: Character]
    private let byteDecoder: [Character: UInt8]
    public let suppressTokens: Set<Int>
    public let beginSuppressTokens: Set<Int>
    public let languageCodeToID: [String: Int]
    public let idToLanguageCode: [Int: String]

    public init(tokenizerURL: URL, generationConfigURL: URL? = nil) throws {
        guard let rawData = try? Data(contentsOf: tokenizerURL),
              let root = try? JSONSerialization.jsonObject(with: rawData) as? [String: Any],
              let modelObj = root["model"] as? [String: Any],
              let vocabObj = modelObj["vocab"] as? [String: Int]
        else {
            throw WhisperCoreMLANEError.tokenizerLoadFailed("Could not parse vocab from \(tokenizerURL.path)")
        }

        var id2p: [Int: String] = [:]
        id2p.reserveCapacity(vocabObj.count + 2048)
        var p2id = vocabObj
        for (k, v) in vocabObj {
            id2p[v] = k
        }
        if let added = root["added_tokens"] as? [[String: Any]] {
            for item in added {
                if let id = item["id"] as? Int, let content = item["content"] as? String {
                    id2p[id] = content
                    p2id[content] = id
                }
            }
        }
        self.idToPiece = id2p
        self.pieceToID = p2id

        var ranks: [String: Int] = [:]
        if let merges = modelObj["merges"] as? [String] {
            ranks.reserveCapacity(merges.count)
            for (idx, m) in merges.enumerated() {
                ranks[m] = idx
            }
        } else if let merges = modelObj["merges"] as? [[String]] {
            ranks.reserveCapacity(merges.count)
            for (idx, pair) in merges.enumerated() where pair.count == 2 {
                ranks["\(pair[0]) \(pair[1])"] = idx
            }
        }
        self.mergeRanks = ranks

        // GPT-2 reversible byte-to-unicode mapping
        var bs: [Int] = Array(33...126) + Array(161...172) + Array(174...255)
        var cs = bs
        var extra = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
        }
        var enc: [UInt8: Character] = [:]
        var dec: [Character: UInt8] = [:]
        for i in 0..<bs.count {
            if let scalar = UnicodeScalar(cs[i]) {
                let ch = Character(scalar)
                enc[UInt8(bs[i])] = ch
                dec[ch] = UInt8(bs[i])
            }
        }
        self.byteEncoder = enc
        self.byteDecoder = dec

        var supp = Set<Int>([
            1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63,
            90, 91, 92, 93, 359, 503, 522, 542, 873, 893, 902, 918, 922, 931,
            50258, 50359, 50360, 50361, 50362, 50363, 50364,
        ])
        var beginSupp = Set<Int>([220, 50257])
        var langToID: [String: Int] = ["en": 50259, "de": 50261, "fr": 50265, "es": 50262, "zh": 50260]
        var idToLang: [Int: String] = [:]

        if let genURL = generationConfigURL,
           let genData = try? Data(contentsOf: genURL),
           let genObj = try? JSONSerialization.jsonObject(with: genData) as? [String: Any]
        {
            if let list = genObj["suppress_tokens"] as? [Int] {
                supp = Set(list)
            }
            if let list = genObj["begin_suppress_tokens"] as? [Int] {
                beginSupp = Set(list)
            }
            if let map = genObj["lang_to_id"] as? [String: Int] {
                langToID = [:]
                for (rawKey, id) in map {
                    let code = rawKey
                        .replacingOccurrences(of: "<|", with: "")
                        .replacingOccurrences(of: "|>", with: "")
                        .lowercased()
                    langToID[code] = id
                }
            }
        }
        // Also populate language map directly from added_tokens so it works even without generation_config.json.
        for id in Self.firstLanguageTokenID...Self.lastLanguageTokenID {
            if let piece = id2p[id], piece.hasPrefix("<|"), piece.hasSuffix("|>") {
                let code = String(piece.dropFirst(2).dropLast(2)).lowercased()
                langToID[code] = id
            }
        }
        for (code, id) in langToID {
            idToLang[id] = code
        }
        self.suppressTokens = supp
        self.beginSuppressTokens = beginSupp
        self.languageCodeToID = langToID
        self.idToLanguageCode = idToLang
    }

    /// Resolves `"auto"` -> `nil`, or language name/code (`"English"`, `"en"`, `"German"`, `"de"`, etc.) -> Whisper language token ID.
    public func resolveLanguageTokenID(_ language: String) -> Int? {
        let norm = language.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if norm.isEmpty || norm == "auto" || norm == "detect" || norm == "multilingual" {
            return nil
        }
        let aliases: [String: String] = [
            "english": "en", "en-us": "en", "en_us": "en", "en-gb": "en", "en_gb": "en",
            "german": "de", "deutsch": "de", "de-de": "de", "de_de": "de",
            "french": "fr", "français": "fr", "spanish": "es", "español": "es",
            "italian": "it", "portuguese": "pt", "dutch": "nl", "polish": "pl",
            "russian": "ru", "chinese": "zh", "japanese": "ja", "korean": "ko",
        ]
        let code = aliases[norm] ?? norm
        return languageCodeToID[code]
    }

    /// Encodes plain UTF-8 text into Whisper BPE token IDs (used for `<|startofprev|>` glossary prompting).
    public func encode(_ text: String) -> [Int] {
        guard !text.isEmpty else { return [] }
        // Split into GPT-2-style pre-tokens preserving leading spaces attached to words/punctuation.
        let pattern = "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+"
        let chunks: [String]
        if let regex = try? NSRegularExpression(pattern: pattern) {
            let ns = text as NSString
            let matches = regex.matches(in: text, range: NSRange(location: 0, length: ns.length))
            chunks = matches.map { ns.substring(with: $0.range) }
        } else {
            chunks = [text]
        }

        var ids: [Int] = []
        ids.reserveCapacity(chunks.count * 2)
        for chunk in chunks {
            var symbols: [String] = []
            symbols.reserveCapacity(chunk.utf8.count)
            for byte in chunk.utf8 {
                if let ch = byteEncoder[byte] {
                    symbols.append(String(ch))
                }
            }
            let merged = applyBPE(symbols)
            for sym in merged {
                if let id = pieceToID[sym] {
                    ids.append(id)
                }
            }
        }
        return ids
    }

    private func applyBPE(_ initial: [String]) -> [String] {
        guard initial.count > 1 else { return initial }
        var word = initial
        while word.count > 1 {
            var bestRank = Int.max
            var bestPairIdx = -1
            for i in 0..<(word.count - 1) {
                let key = "\(word[i]) \(word[i + 1])"
                if let rank = mergeRanks[key], rank < bestRank {
                    bestRank = rank
                    bestPairIdx = i
                }
            }
            guard bestPairIdx >= 0 else { break }
            let left = word[bestPairIdx]
            let right = word[bestPairIdx + 1]
            var next: [String] = []
            next.reserveCapacity(word.count)
            var i = 0
            while i < word.count {
                if i + 1 < word.count && word[i] == left && word[i + 1] == right {
                    next.append(left + right)
                    i += 2
                } else {
                    next.append(word[i])
                    i += 1
                }
            }
            word = next
        }
        return word
    }

    /// Decodes generated Whisper text token IDs (ignoring special/timestamp tokens `>= 50257`) to UTF-8 text.
    public func decode(_ tokenIDs: [Int]) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(tokenIDs.count * 4)
        for id in tokenIDs {
            guard id >= 0 && id < Self.eosTokenID else { continue }
            guard let piece = idToPiece[id] else { continue }
            for ch in piece {
                if let b = byteDecoder[ch] {
                    bytes.append(b)
                }
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }
}

// MARK: - CoreML ANE Whisper Execution Engine (0% GPU)

public struct PreEncodedWhisperChunk: @unchecked Sendable {
    public let sampleCount: Int
    public let durationSec: Double
    public let melMs: Double
    public let encoderMs: Double
    public let encoderCoreMs: Double
    public let crossKVMs: Double
    internal let crossK: MLMultiArray
    internal let crossV: MLMultiArray

    public init(
        sampleCount: Int,
        durationSec: Double,
        melMs: Double,
        encoderMs: Double,
        encoderCoreMs: Double? = nil,
        crossKVMs: Double = 0.0,
        crossK: MLMultiArray,
        crossV: MLMultiArray
    ) {
        self.sampleCount = sampleCount
        self.durationSec = durationSec
        self.melMs = melMs
        self.encoderMs = encoderMs
        self.encoderCoreMs = encoderCoreMs ?? encoderMs
        self.crossKVMs = crossKVMs
        self.crossK = crossK
        self.crossV = crossV
    }
}

internal protocol WhisperANERunnerProtocol: Sendable {
    func transcribe(
        samples: [Float],
        configuration: WhisperCoreMLANEConfiguration
    ) throws -> WhisperANETranscriptionResult

    func transcribe(
        samples: [Float],
        configuration: WhisperCoreMLANEConfiguration,
        decodingOptions: WhisperDecodingOptions
    ) throws -> WhisperANETranscriptionResult

    func preEncode(samples: [Float]) throws -> PreEncodedWhisperChunk?

    func transcribeWithHints(
        samples: [Float],
        configuration: WhisperCoreMLANEConfiguration,
        decodingOptions: WhisperDecodingOptions,
        preEncoded: PreEncodedWhisperChunk?,
        draftSpeechTokens: [Int]
    ) throws -> WhisperANETranscriptionResult
}

extension WhisperANERunnerProtocol {
    func transcribe(
        samples: [Float],
        configuration: WhisperCoreMLANEConfiguration,
        decodingOptions: WhisperDecodingOptions
    ) throws -> WhisperANETranscriptionResult {
        try transcribe(samples: samples, configuration: configuration)
    }

    func preEncode(samples: [Float]) throws -> PreEncodedWhisperChunk? {
        nil
    }

    func transcribeWithHints(
        samples: [Float],
        configuration: WhisperCoreMLANEConfiguration,
        decodingOptions: WhisperDecodingOptions,
        preEncoded: PreEncodedWhisperChunk?,
        draftSpeechTokens: [Int]
    ) throws -> WhisperANETranscriptionResult {
        try transcribe(samples: samples, configuration: configuration, decodingOptions: decodingOptions)
    }
}

internal enum WhisperBeamScoring {
    @discardableResult
    static func maskLogits(
        _ logits: inout [Float],
        tokenizer: WhisperBPETokenizer,
        isFirstStep: Bool,
        vocabSize: Int
    ) -> Float {
        for sid in tokenizer.suppressTokens where sid < vocabSize {
            logits[sid] = -.greatestFiniteMagnitude
        }
        if WhisperBPETokenizer.firstTimestampTokenID < vocabSize {
            for tid in WhisperBPETokenizer.firstTimestampTokenID..<vocabSize {
                logits[tid] = -.greatestFiniteMagnitude
            }
        }
        var step0EOSProb: Float = 0.0
        if isFirstStep {
            let eosID = WhisperBPETokenizer.eosTokenID
            if eosID < vocabSize, logits[eosID].isFinite {
                let (_, lse) = computeMaxAndLogSumExp(logits)
                step0EOSProb = Float(exp(Double(logits[eosID] - lse)))
            }
            for sid in tokenizer.beginSuppressTokens where sid < vocabSize {
                logits[sid] = -.greatestFiniteMagnitude
            }
        }
        return step0EOSProb
    }

    static func computeMaxAndLogSumExp(_ logits: [Float]) -> (maxVal: Float, logSumExp: Float) {
        var maxVal: Float = -.greatestFiniteMagnitude
        var maxIdx: vDSP_Length = 0
        logits.withUnsafeBufferPointer { buf in
            vDSP_maxvi(buf.baseAddress!, 1, &maxVal, &maxIdx, vDSP_Length(buf.count))
        }
        guard maxVal.isFinite else { return (-.greatestFiniteMagnitude, 0.0) }
        var sumExp: Double = 0
        for v in logits where v > maxVal - 40.0 {
            sumExp += exp(Double(v - maxVal))
        }
        let lse = sumExp > 0 ? maxVal + Float(log(sumExp)) : maxVal
        return (maxVal, lse)
    }

    static func topKCandidates(
        logits: [Float],
        maxVal: Float,
        logSumExp: Float,
        k: Int
    ) -> [(token: Int, logProb: Float)] {
        guard k > 0, maxVal.isFinite else {
            return [(token: WhisperBPETokenizer.eosTokenID, logProb: -10.0)]
        }
        var topTokens: [Int] = []
        var topVals: [Float] = []
        topTokens.reserveCapacity(k)
        topVals.reserveCapacity(k)

        for i in 0..<logits.count {
            let v = logits[i]
            guard v.isFinite else { continue }
            if topVals.count < k {
                var insertPos = topVals.count
                while insertPos > 0 && v > topVals[insertPos - 1] {
                    insertPos -= 1
                }
                topVals.insert(v, at: insertPos)
                topTokens.insert(i, at: insertPos)
            } else if v > topVals[k - 1] {
                var insertPos = k - 1
                while insertPos > 0 && v > topVals[insertPos - 1] {
                    insertPos -= 1
                }
                topVals.insert(v, at: insertPos)
                topTokens.insert(i, at: insertPos)
                topVals.removeLast()
                topTokens.removeLast()
            }
        }

        if topTokens.isEmpty {
            return [(token: WhisperBPETokenizer.eosTokenID, logProb: -10.0)]
        }
        return zip(topTokens, topVals).map { (tok, val) in
            (token: tok, logProb: val - logSumExp)
        }
    }

    private static func finalizePromptText(
        _ raw: String,
        tokenizer: WhisperBPETokenizer,
        maxTokens: Int
    ) -> (text: String, tokenIDs: [Int]) {
        guard maxTokens > 0 else { return ("", []) }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return ("", []) }

        func ensureTerminalPunctuation(_ s: String) -> String {
            var out = s.trimmingCharacters(in: .whitespacesAndNewlines)
            while let last = out.last, ",:;–—-/([" .contains(last) {
                out.removeLast()
                out = out.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            guard !out.isEmpty else { return "" }
            if let last = out.last, last == "." || last == "!" || last == "?" {
                return out
            }
            return out + "."
        }

        let directTerminated = ensureTerminalPunctuation(trimmed)
        let directEncoded = tokenizer.encode(directTerminated)
        if directEncoded.count <= maxTokens {
            return (directTerminated, directEncoded)
        }

        // Reserve 1 token budget for the terminal period so Whisper treats `<|startofprev|>` as finished prose.
        let bodyBudget = max(1, maxTokens - 1)
        let fullEncoded = tokenizer.encode(trimmed)
        let truncatedText = tokenizer.decode(Array(fullEncoded.prefix(bodyBudget)))
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !truncatedText.isEmpty else { return ("", []) }

        let chosenBody: String
        if let lastSent = truncatedText.lastIndex(where: { $0 == "." || $0 == "!" || $0 == "?" }),
           truncatedText.distance(from: truncatedText.startIndex, to: lastSent) + 1 >= Int(Double(truncatedText.count) * 0.40)
        {
            chosenBody = String(truncatedText[...lastSent])
        } else if let lastSpace = truncatedText.lastIndex(where: \.isWhitespace) {
            chosenBody = String(truncatedText[..<lastSpace])
        } else {
            chosenBody = truncatedText
        }

        let finalized = ensureTerminalPunctuation(chosenBody)
        guard !finalized.isEmpty else { return ("", []) }
        let encoded = tokenizer.encode(finalized)
        let capped = encoded.count <= maxTokens ? encoded : Array(encoded.prefix(maxTokens))
        return (finalized, capped)
    }

    static func resolvePromptTextAndIDs(
        options: WhisperDecodingOptions,
        tokenizer: WhisperBPETokenizer,
        maxTokens: Int
    ) -> (text: String, tokenIDs: [Int]) {
        guard maxTokens > 0 else { return ("", []) }
        if let rawProse = options.initialPromptText?.trimmingCharacters(in: .whitespacesAndNewlines),
           !rawProse.isEmpty
        {
            return finalizePromptText(rawProse, tokenizer: tokenizer, maxTokens: maxTokens)
        }
        let cleaned = options.promptTerms
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !cleaned.isEmpty else { return ("", []) }
        return finalizePromptText(cleaned.joined(separator: ", "), tokenizer: tokenizer, maxTokens: maxTokens)
    }

    static func buildPromptTokenIDs(
        terms: [String],
        tokenizer: WhisperBPETokenizer,
        maxTokens: Int
    ) -> [Int] {
        guard maxTokens > 0, !terms.isEmpty else { return [] }
        let cleaned = terms
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !cleaned.isEmpty else { return [] }
        let joined = cleaned.joined(separator: ", ")
        let encoded = tokenizer.encode(joined)
        if encoded.count <= maxTokens {
            return encoded
        }
        return Array(encoded.prefix(maxTokens))
    }

    static func lengthNormalizedScore(score: Float, tokenCount: Int, lengthPenalty: Float) -> Float {
        guard tokenCount > 0, lengthPenalty > 0 else { return score }
        return score / pow(Float(tokenCount), lengthPenalty)
    }

    static func isContiguous(_ array: MLMultiArray) -> Bool {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        guard shape.count == strides.count else { return false }
        var expected = 1
        for i in stride(from: shape.count - 1, through: 0, by: -1) {
            if shape[i] > 1 && strides[i] != expected {
                return false
            }
            expected *= max(1, shape[i])
        }
        return true
    }

    static func copyFloat16Array(from src: MLMultiArray, to dst: MLMultiArray) {
        let shape = src.shape.map(\.intValue)
        guard shape == dst.shape.map(\.intValue) else { return }
        if isContiguous(src) && isContiguous(dst) && src.count == dst.count {
            memcpy(dst.dataPointer, src.dataPointer, src.count * MemoryLayout<Float16>.stride)
            return
        }
        let sPtr = src.dataPointer.assumingMemoryBound(to: Float16.self)
        let dPtr = dst.dataPointer.assumingMemoryBound(to: Float16.self)
        let sStrides = src.strides.map(\.intValue)
        let dStrides = dst.strides.map(\.intValue)
        let rank = shape.count
        if rank == 4 {
            let d0 = shape[0], d1 = shape[1], d2 = shape[2], d3 = shape[3]
            for i0 in 0..<d0 {
                let s0 = i0 * sStrides[0], o0 = i0 * dStrides[0]
                for i1 in 0..<d1 {
                    let s1 = s0 + i1 * sStrides[1], o1 = o0 + i1 * dStrides[1]
                    for i2 in 0..<d2 {
                        let s2 = s1 + i2 * sStrides[2], o2 = o1 + i2 * dStrides[2]
                        if sStrides[3] == 1 && dStrides[3] == 1 {
                            memcpy(dPtr.advanced(by: o2), sPtr.advanced(by: s2), d3 * MemoryLayout<Float16>.stride)
                        } else {
                            for i3 in 0..<d3 {
                                dPtr[o2 + i3 * dStrides[3]] = sPtr[s2 + i3 * sStrides[3]]
                            }
                        }
                    }
                }
            }
        } else {
            var indices = [Int](repeating: 0, count: rank)
            let total = src.count
            for _ in 0..<total {
                var sOff = 0
                var dOff = 0
                for r in 0..<rank {
                    sOff += indices[r] * sStrides[r]
                    dOff += indices[r] * dStrides[r]
                }
                dPtr[dOff] = sPtr[sOff]
                for r in stride(from: rank - 1, through: 0, by: -1) {
                    indices[r] += 1
                    if indices[r] < shape[r] { break }
                    indices[r] = 0
                }
            }
        }
    }
}

/// V2 Compute-Bound Pure-ANE Whisper Engine (`0% GPU`):
/// - `AudioEncoder_v2.mlmodelc`: Single-branch INT8 NCHW `1x1 conv` (zero palettized/outlier dual branches)
///   with fused 4-layer Cross-Attention K/V precomputation at `T=1500` (`AI=3,000 OP/byte >> ANE ridge`).
/// - `TextDecoder_v2.mlmodelc`: iOS 18 Multi-Function `prefill` (`T=64` right-aligned) + `decode` (`T=1`)
///   with zero-copy `MLState` self-attention KV caches and zero cross-KV recomputation.
private final class WhisperCoreMLANEV2Engine: WhisperANERunnerProtocol, @unchecked Sendable {
    private static let chunkSamples: Int = 480_000
    private static let dModel: Int = 1280
    private static let maxDecSeq: Int = 256
    private static let prefillT: Int = 64
    private static let vocabSize: Int = WhisperBPETokenizer.vocabSize

    private let melModel: MLModel
    private let encoderModel: MLModel
    private let crossKVModel: MLModel?
    private let prefillModel: MLModel
    private let decodeModel: MLModel
    private let verifyModel: MLModel?
    private let decLayers: Int
    private let stackedState: Bool
    private let verifyT: Int
    private let encoderWeightsMB: Double
    private let crossKVWeightsMB: Double
    private let decoderWeightsMB: Double
    private let crossKVActivationMB: Double
    private let state: MLState
    private var beamStates: [MLState]
    private let tokenizer: WhisperBPETokenizer
    private let tokEmbData: Data
    private let posEmbData: Data

    private let audioArr: MLMultiArray
    private let preEmbeds: MLMultiArray
    private let preMask: MLMultiArray
    private let preWrite: MLMultiArray
    private let decEmbed: MLMultiArray
    private let decMask: MLMultiArray
    private let decWrite: MLMultiArray
    private let verifyEmbeds: MLMultiArray?
    private let verifyMask: MLMultiArray?
    private let verifyWrite: MLMultiArray?
    private var logitsScratch: [Float]
    private var biasedLogitsScratch: [Float]
    private let lock = NSLock()

    init(configuration: WhisperCoreMLANEConfiguration, wasReload: Bool = false) throws {
        guard configuration.hasV2ComputeBoundArtifacts else {
            throw WhisperCoreMLANEError.missingArtifacts(configuration.modelDirectory)
        }
        let tLoadTotal0 = CFAbsoluteTimeGetCurrent()
        var parsedDecLayers = 4
        var parsedStackedState = false
        var parsedVerifyT = 0
        let v2CfgURL = URL(fileURLWithPath: configuration.modelDirectory).appendingPathComponent("v2_config.json")
        if let cfgData = try? Data(contentsOf: v2CfgURL),
           let obj = try? JSONSerialization.jsonObject(with: cfgData) as? [String: Any]
        {
            if let dl = obj["dec_layers"] as? Int, dl > 0 { parsedDecLayers = dl }
            if let st = obj["stacked_state"] as? Bool { parsedStackedState = st }
            if let vt = obj["verify_t"] as? Int, vt > 1 { parsedVerifyT = vt }
        }
        self.decLayers = parsedDecLayers
        self.stackedState = parsedStackedState
        self.verifyT = parsedVerifyT

        let encUnits = configuration.computePreference.encoderComputeUnits
        let decUnits = configuration.computePreference.decoderComputeUnits
        let isSplitEncoder = configuration.hasFastSplitEncoderCrossKV

        let encWeightURL = isSplitEncoder ? configuration.encoderModelURL : configuration.encoderV2ModelURL
        self.encoderWeightsMB = Double(SkydivePerformanceLogger.coreMLWeightBytes(at: encWeightURL)) / 1_000_000.0
        self.crossKVWeightsMB = isSplitEncoder
            ? Double(SkydivePerformanceLogger.coreMLWeightBytes(at: configuration.crossKVV2ModelURL)) / 1_000_000.0
            : 0.0
        self.decoderWeightsMB = Double(SkydivePerformanceLogger.coreMLWeightBytes(at: configuration.decoderV2ModelURL)) / 1_000_000.0
        self.crossKVActivationMB = Double(parsedDecLayers * 1500 * Self.dModel * 2 * 2) / 1_000_000.0

        let tMelLoad0 = CFAbsoluteTimeGetCurrent()
        let melCfg = MLModelConfiguration()
        melCfg.computeUnits = encUnits
        self.melModel = try MLModel(contentsOf: configuration.melModelURL, configuration: melCfg)
        let melLoadMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tMelLoad0) * 1000.0)

        let tEncLoad0 = CFAbsoluteTimeGetCurrent()
        let encCfg = MLModelConfiguration()
        encCfg.computeUnits = encUnits
        var crossKVLoadMs: Double?
        if isSplitEncoder {
            self.encoderModel = try MLModel(contentsOf: configuration.encoderModelURL, configuration: encCfg)
            let tKVLoad0 = CFAbsoluteTimeGetCurrent()
            self.crossKVModel = try MLModel(contentsOf: configuration.crossKVV2ModelURL, configuration: encCfg)
            crossKVLoadMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tKVLoad0) * 1000.0)
        } else {
            self.encoderModel = try MLModel(contentsOf: configuration.encoderV2ModelURL, configuration: encCfg)
            self.crossKVModel = nil
        }
        let encoderLoadMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tEncLoad0) * 1000.0) - (crossKVLoadMs ?? 0.0)

        let tPreLoad0 = CFAbsoluteTimeGetCurrent()
        let preCfg = MLModelConfiguration()
        preCfg.computeUnits = decUnits
        preCfg.functionName = "prefill"
        self.prefillModel = try MLModel(contentsOf: configuration.decoderV2ModelURL, configuration: preCfg)
        let prefillLoadMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tPreLoad0) * 1000.0)

        let tDecLoad0 = CFAbsoluteTimeGetCurrent()
        let decCfg = MLModelConfiguration()
        decCfg.computeUnits = decUnits
        decCfg.functionName = "decode"
        self.decodeModel = try MLModel(contentsOf: configuration.decoderV2ModelURL, configuration: decCfg)
        self.state = self.decodeModel.makeState()
        self.beamStates = [self.state]
        let decodeLoadMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tDecLoad0) * 1000.0)

        var verifyLoadMs: Double?
        if configuration.loadVerifyModel, parsedVerifyT > 1 {
            let tVerLoad0 = CFAbsoluteTimeGetCurrent()
            let verCfg = MLModelConfiguration()
            verCfg.computeUnits = decUnits
            verCfg.functionName = "verify"
            self.verifyModel = try? MLModel(contentsOf: configuration.decoderV2ModelURL, configuration: verCfg)
            verifyLoadMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tVerLoad0) * 1000.0)
        } else {
            self.verifyModel = nil
        }

        let tTokLoad0 = CFAbsoluteTimeGetCurrent()
        self.tokenizer = try WhisperBPETokenizer(
            tokenizerURL: configuration.tokenizerURL,
            generationConfigURL: FileManager.default.fileExists(atPath: configuration.generationConfigURL.path)
                ? configuration.generationConfigURL
                : nil
        )
        self.tokEmbData = try Data(contentsOf: configuration.tokenEmbeddingsURL, options: .mappedIfSafe)
        self.posEmbData = try Data(contentsOf: configuration.posEmbeddingsURL, options: .mappedIfSafe)
        let tokenizerLoadMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tTokLoad0) * 1000.0)
        let totalLoadMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tLoadTotal0) * 1000.0)

        SkydivePerformanceLogger.shared.recordModelLoad(
            ModelLoadPerfPayload(
                component: "whisper_v2_\(configuration.variant.rawValue)",
                variant: configuration.variant.rawValue,
                computeUnits: "enc=\(encUnits.perfLabel),dec=\(decUnits.perfLabel)",
                isSplitEncoder: isSplitEncoder,
                verifyT: parsedVerifyT,
                loadVerifyModel: configuration.loadVerifyModel,
                melLoadMs: melLoadMs,
                encoderLoadMs: max(0.0, encoderLoadMs),
                crossKVLoadMs: crossKVLoadMs,
                prefillLoadMs: prefillLoadMs,
                decodeLoadMs: decodeLoadMs,
                verifyLoadMs: verifyLoadMs,
                tokenizerLoadMs: tokenizerLoadMs,
                totalMs: totalLoadMs,
                wasReload: wasReload,
                encoderWeightsMB: self.encoderWeightsMB,
                crossKVWeightsMB: self.crossKVWeightsMB,
                decoderWeightsMB: self.decoderWeightsMB,
                crossKVActivationMB: self.crossKVActivationMB,
                totalWeightsMB: self.encoderWeightsMB + self.crossKVWeightsMB + self.decoderWeightsMB
            )
        )

        self.audioArr = try MLMultiArray(shape: [NSNumber(value: Self.chunkSamples)], dataType: .float16)
        self.preEmbeds = try MLMultiArray(shape: [1, NSNumber(value: Self.prefillT), NSNumber(value: Self.dModel)], dataType: .float16)
        self.preMask = try MLMultiArray(shape: [1, 1, NSNumber(value: Self.prefillT), NSNumber(value: Self.maxDecSeq)], dataType: .float16)
        self.preWrite = try MLMultiArray(shape: [1, 1, NSNumber(value: Self.maxDecSeq), NSNumber(value: Self.prefillT)], dataType: .float16)
        self.decEmbed = try MLMultiArray(shape: [1, 1, NSNumber(value: Self.dModel)], dataType: .float16)
        self.decMask = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: Self.maxDecSeq)], dataType: .float16)
        self.decWrite = try MLMultiArray(shape: [1, 1, NSNumber(value: Self.maxDecSeq), 1], dataType: .float16)
        if self.verifyModel != nil, parsedVerifyT > 1 {
            self.verifyEmbeds = try MLMultiArray(shape: [1, NSNumber(value: parsedVerifyT), NSNumber(value: Self.dModel)], dataType: .float16)
            self.verifyMask = try MLMultiArray(shape: [1, 1, NSNumber(value: parsedVerifyT), NSNumber(value: Self.maxDecSeq)], dataType: .float16)
            self.verifyWrite = try MLMultiArray(shape: [1, 1, NSNumber(value: Self.maxDecSeq), NSNumber(value: parsedVerifyT)], dataType: .float16)
        } else {
            self.verifyEmbeds = nil
            self.verifyMask = nil
            self.verifyWrite = nil
        }
        self.logitsScratch = [Float](repeating: 0, count: Self.vocabSize)
        self.biasedLogitsScratch = [Float](repeating: 0, count: Self.vocabSize)
    }

    private func ensureBeamStates(count: Int) {
        while beamStates.count < count {
            beamStates.append(decodeModel.makeState())
        }
    }

    private static func copyMLState(from src: MLState, to dst: MLState, decLayers: Int, stackedState: Bool) {
        if stackedState {
            for name in ["self_k", "self_v"] {
                src.withMultiArray(for: name) { srcArr in
                    dst.withMultiArray(for: name) { dstArr in
                        WhisperBeamScoring.copyFloat16Array(from: srcArr, to: dstArr)
                    }
                }
            }
            return
        }
        for layer in 0..<decLayers {
            for kind in ["k", "v"] {
                let name = "self_\(kind)_\(layer)"
                src.withMultiArray(for: name) { srcArr in
                    dst.withMultiArray(for: name) { dstArr in
                        WhisperBeamScoring.copyFloat16Array(from: srcArr, to: dstArr)
                    }
                }
            }
        }
    }

    private func writeTokenPosEmbed(tokenID: Int, position: Int, into dst: UnsafeMutablePointer<Float16>) {
        let clampedTok = max(0, min(tokenID, Self.vocabSize - 1))
        let clampedPos = max(0, min(position, 447))
        let tokByteOff = clampedTok * Self.dModel * MemoryLayout<Float16>.stride
        let posByteOff = clampedPos * Self.dModel * MemoryLayout<Float16>.stride
        tokEmbData.withUnsafeBytes { tRaw in
            posEmbData.withUnsafeBytes { pRaw in
                let tPtr = tRaw.baseAddress!.advanced(by: tokByteOff).assumingMemoryBound(to: Float16.self)
                let pPtr = pRaw.baseAddress!.advanced(by: posByteOff).assumingMemoryBound(to: Float16.self)
                for d in 0..<Self.dModel {
                    dst[d] = tPtr[d] + pPtr[d]
                }
            }
        }
    }

    func transcribe(
        samples: [Float],
        configuration: WhisperCoreMLANEConfiguration
    ) throws -> WhisperANETranscriptionResult {
        try transcribe(samples: samples, configuration: configuration, decodingOptions: .default)
    }

    func preEncode(samples: [Float]) throws -> PreEncodedWhisperChunk? {
        guard !samples.isEmpty, samples.count <= Self.chunkSamples else { return nil }
        let normalized = AudioSignalProcessor.normalizeSpeechForASR(samples)
        lock.lock()
        defer { lock.unlock() }
        return try encodeSingleChunkLocked(samples: normalized, originalSampleCount: samples.count)
    }

    func transcribe(
        samples: [Float],
        configuration: WhisperCoreMLANEConfiguration,
        decodingOptions: WhisperDecodingOptions
    ) throws -> WhisperANETranscriptionResult {
        try transcribeWithHints(
            samples: samples,
            configuration: configuration,
            decodingOptions: decodingOptions,
            preEncoded: nil,
            draftSpeechTokens: []
        )
    }

    func transcribeWithHints(
        samples: [Float],
        configuration: WhisperCoreMLANEConfiguration,
        decodingOptions: WhisperDecodingOptions,
        preEncoded: PreEncodedWhisperChunk?,
        draftSpeechTokens: [Int]
    ) throws -> WhisperANETranscriptionResult {
        lock.lock()
        defer { lock.unlock() }

        guard !samples.isEmpty else { throw WhisperCoreMLANEError.emptyAudio }
        let tTotal0 = CFAbsoluteTimeGetCurrent()
        let durationSec = Double(samples.count) / 16_000.0

        guard WhisperHallucinationGuard.hasSpeechEnergy(
            samples: samples,
            minPeakAmplitude: configuration.minSpeechPeakAmplitude,
            minRMS: configuration.minSpeechRMS
        ) else {
            return WhisperANETranscriptionResult(
                text: "",
                variant: configuration.variant,
                detectedLanguage: configuration.language,
                audioDurationSeconds: durationSec,
                melMs: 0,
                encoderMs: 0,
                decodeMs: 0,
                totalMs: (CFAbsoluteTimeGetCurrent() - tTotal0) * 1000.0,
                generatedTokenCount: 0,
                noSpeechProb: 1.0,
                firstTokenLogProb: 0,
                minTokenLogProb: 0,
                avgLogProb: 0,
                compressionRatio: 1.0,
                suppressedAsSilenceOrHallucination: true,
                suppressionReason: "pre_encoder_silence_energy_gate",
                usedBeamRescore: false
            )
        }

        let tNorm0 = CFAbsoluteTimeGetCurrent()
        let effectiveSamples = AudioSignalProcessor.normalizeSpeechForASR(samples)
        let normalizeMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tNorm0) * 1000.0)
        let trie = decodingOptions.trieBiasTerms.isEmpty
            ? nil
            : WhisperHotwordBiasTrie(terms: decodingOptions.trieBiasTerms, tokenizer: tokenizer)

        var chunkTexts: [String] = []
        var suppressedChunkTexts: [String] = []
        var totalMelMs = 0.0
        var totalEncMs = 0.0
        var totalEncCoreMs = 0.0
        var totalCrossKVMs = 0.0
        var totalDecMs = 0.0
        var totalSotMs = 0.0
        var totalPrefillMs = 0.0
        var totalPrefillChunks = 0
        var lastPromptTokens = 0
        var totalDecodeLoopMs = 0.0
        var totalEchoGuardMs = 0.0
        var anyUsedPreEncode = false
        var totalPreEncodeMelMs = 0.0
        var totalPreEncodeEncMs = 0.0
        var totalGenTokens = 0
        var allGenTokenIDs: [Int] = []
        var lastSpecStats: WhisperSpeculativeDecodeStats?
        var lastDetectedLang = configuration.language
        var maxNoSpeech: Float = 0
        var maxStep0EOS: Float = 0
        var minLangConf: Float = 1.0
        var minFirstTokLP: Float = 0
        var minTokenLP: Float = 0
        var minAvgLogProb: Float = 0
        var maxCompRatio = 1.0
        var suppressedAll = true
        var anyBeamRescore = false
        var lastSuppression: String?

        var offset = 0
        while offset < effectiveSamples.count {
            let end = min(effectiveSamples.count, offset + Self.chunkSamples)
            let isSingleChunk = (offset == 0 && end == effectiveSamples.count)
            let slice = Array(effectiveSamples[offset..<end])
            let chunkRes = try transcribeSingleChunkLocked(
                samples: slice,
                configuration: configuration,
                decodingOptions: decodingOptions,
                trie: trie,
                preEncoded: isSingleChunk ? preEncoded : nil,
                draftSpeechTokens: isSingleChunk ? draftSpeechTokens : []
            )
            totalMelMs += chunkRes.melMs
            totalEncMs += chunkRes.encoderMs
            totalEncCoreMs += chunkRes.encoderCoreMs
            totalCrossKVMs += chunkRes.crossKVMs
            totalDecMs += chunkRes.decodeMs
            totalSotMs += chunkRes.sotDetectMs
            totalPrefillMs += chunkRes.prefillMs
            totalPrefillChunks += chunkRes.prefillChunks
            lastPromptTokens = chunkRes.promptTokens
            totalDecodeLoopMs += chunkRes.decodeLoopMs
            totalEchoGuardMs += chunkRes.echoGuardRedecodeMs
            anyUsedPreEncode = anyUsedPreEncode || chunkRes.usedPreEncode
            totalPreEncodeMelMs += chunkRes.preEncodeMelMs
            totalPreEncodeEncMs += chunkRes.preEncodeEncoderMs
            totalGenTokens += chunkRes.generatedTokenCount
            allGenTokenIDs.append(contentsOf: chunkRes.generatedTokenIDs)
            if let sp = chunkRes.speculativeStats { lastSpecStats = sp }
            lastDetectedLang = chunkRes.detectedLanguage
            maxNoSpeech = max(maxNoSpeech, chunkRes.noSpeechProb)
            maxStep0EOS = max(maxStep0EOS, chunkRes.step0EOSProb)
            minLangConf = min(minLangConf, chunkRes.languageConfidence)
            if chunkRes.generatedTokenCount > 0 {
                minAvgLogProb = (minAvgLogProb == 0) ? chunkRes.avgLogProb : min(minAvgLogProb, chunkRes.avgLogProb)
                minFirstTokLP = (minFirstTokLP == 0) ? chunkRes.firstTokenLogProb : min(minFirstTokLP, chunkRes.firstTokenLogProb)
                minTokenLP = (minTokenLP == 0) ? chunkRes.minTokenLogProb : min(minTokenLP, chunkRes.minTokenLogProb)
            }
            maxCompRatio = max(maxCompRatio, chunkRes.compressionRatio)
            anyBeamRescore = anyBeamRescore || chunkRes.usedBeamRescore
            if !chunkRes.suppressedAsSilenceOrHallucination && !chunkRes.text.isEmpty {
                chunkTexts.append(chunkRes.text)
                suppressedAll = false
            } else {
                lastSuppression = chunkRes.suppressionReason
                if let dropped = chunkRes.suppressedText, !dropped.isEmpty {
                    suppressedChunkTexts.append(dropped)
                }
            }
            offset = end
        }

        let joined = chunkTexts.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        return WhisperANETranscriptionResult(
            text: joined,
            variant: configuration.variant,
            detectedLanguage: lastDetectedLang,
            audioDurationSeconds: durationSec,
            melMs: totalMelMs,
            encoderMs: totalEncMs,
            decodeMs: totalDecMs,
            totalMs: (CFAbsoluteTimeGetCurrent() - tTotal0) * 1000.0,
            generatedTokenCount: totalGenTokens,
            noSpeechProb: maxNoSpeech,
            step0EOSProb: maxStep0EOS,
            languageConfidence: minLangConf,
            firstTokenLogProb: minFirstTokLP,
            minTokenLogProb: minTokenLP,
            avgLogProb: minAvgLogProb,
            compressionRatio: maxCompRatio,
            suppressedAsSilenceOrHallucination: suppressedAll,
            suppressionReason: suppressedAll ? lastSuppression : nil,
            suppressedText: (suppressedAll && !suppressedChunkTexts.isEmpty) ? suppressedChunkTexts.joined(separator: " ") : nil,
            usedBeamRescore: anyBeamRescore,
            generatedTokenIDs: allGenTokenIDs,
            speculativeStats: lastSpecStats,
            normalizeMs: normalizeMs,
            encoderCoreMs: totalEncCoreMs,
            crossKVMs: totalCrossKVMs,
            sotDetectMs: totalSotMs,
            prefillMs: totalPrefillMs,
            prefillChunks: totalPrefillChunks,
            promptTokens: lastPromptTokens,
            decodeLoopMs: totalDecodeLoopMs,
            echoGuardRedecodeMs: totalEchoGuardMs,
            usedPreEncode: anyUsedPreEncode,
            preEncodeMelMs: totalPreEncodeMelMs,
            preEncodeEncoderMs: totalPreEncodeEncMs,
            encoderWeightsMB: encoderWeightsMB + crossKVWeightsMB,
            decoderWeightsMB: decoderWeightsMB,
            crossKVActivationMB: crossKVActivationMB
        )
    }

    private struct DecodedPassOutput {
        let rawText: String
        let detectedLanguage: String
        let generatedTokenCount: Int
        let generatedTokenIDs: [Int]
        let noSpeechProb: Float
        let step0EOSProb: Float
        let languageConfidence: Float
        let firstTokenLogProb: Float
        let minTokenLogProb: Float
        let avgLogProb: Float
        let compressionRatio: Double
        let hitLoopCutoff: Bool
        let suppressionReason: String?
        let decodeMs: Double
        let sotDetectMs: Double
        let prefillMs: Double
        let prefillChunks: Int
        let promptTokens: Int
        let decodeLoopMs: Double
        let echoGuardRedecodeMs: Double
        let usedBeamRescore: Bool
        let speculativeStats: WhisperSpeculativeDecodeStats?

        init(
            rawText: String,
            detectedLanguage: String,
            generatedTokenCount: Int,
            generatedTokenIDs: [Int],
            noSpeechProb: Float,
            step0EOSProb: Float = 0.0,
            languageConfidence: Float,
            firstTokenLogProb: Float,
            minTokenLogProb: Float,
            avgLogProb: Float,
            compressionRatio: Double,
            hitLoopCutoff: Bool,
            suppressionReason: String?,
            decodeMs: Double,
            sotDetectMs: Double = 0.0,
            prefillMs: Double = 0.0,
            prefillChunks: Int = 0,
            promptTokens: Int = 0,
            decodeLoopMs: Double = 0.0,
            echoGuardRedecodeMs: Double = 0.0,
            usedBeamRescore: Bool,
            speculativeStats: WhisperSpeculativeDecodeStats?
        ) {
            self.rawText = rawText
            self.detectedLanguage = detectedLanguage
            self.generatedTokenCount = generatedTokenCount
            self.generatedTokenIDs = generatedTokenIDs
            self.noSpeechProb = noSpeechProb
            self.step0EOSProb = step0EOSProb
            self.languageConfidence = languageConfidence
            self.firstTokenLogProb = firstTokenLogProb
            self.minTokenLogProb = minTokenLogProb
            self.avgLogProb = avgLogProb
            self.compressionRatio = compressionRatio
            self.hitLoopCutoff = hitLoopCutoff
            self.suppressionReason = suppressionReason
            self.decodeMs = decodeMs
            self.sotDetectMs = sotDetectMs
            self.prefillMs = prefillMs
            self.prefillChunks = prefillChunks
            self.promptTokens = promptTokens
            self.decodeLoopMs = decodeLoopMs
            self.echoGuardRedecodeMs = echoGuardRedecodeMs
            self.usedBeamRescore = usedBeamRescore
            self.speculativeStats = speculativeStats
        }
    }

    private struct V2BeamHypothesis {
        var slot: Int
        var tokens: [Int]
        var activeTrieNodes: [Int]
        var biasedScore: Float
        var rawLogProbSum: Double
        var firstTokenLogProb: Float
        var minTokenLogProb: Float
        var finished: Bool
        var hitLoopCutoff: Bool
        var lastRawLogits: [Float]
    }

    private func encodeSingleChunkLocked(
        samples: [Float],
        originalSampleCount: Int
    ) throws -> PreEncodedWhisperChunk {
        let durationSec = Double(originalSampleCount) / 16_000.0

        // 1. MelSpectrogram on ANE
        let tMel0 = CFAbsoluteTimeGetCurrent()
        let audioPtr = audioArr.dataPointer.assumingMemoryBound(to: Float16.self)
        let copyCount = min(samples.count, Self.chunkSamples)
        for i in 0..<copyCount { audioPtr[i] = Float16(samples[i]) }
        if copyCount < Self.chunkSamples {
            memset(audioPtr.advanced(by: copyCount), 0, (Self.chunkSamples - copyCount) * MemoryLayout<Float16>.stride)
        }
        let melOut = try melModel.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "audio": MLFeatureValue(multiArray: audioArr),
        ]))
        guard let melFeatures = melOut.featureValue(for: "melspectrogram_features")?.multiArrayValue else {
            throw WhisperCoreMLANEError.inferenceFailed("MelSpectrogram.mlmodelc missing melspectrogram_features")
        }
        let melMs = (CFAbsoluteTimeGetCurrent() - tMel0) * 1000.0

        // 2. Compute-Bound AudioEncoder + Fused CrossKV on ANE (ONE pass per utterance!)
        let tEncCore0 = CFAbsoluteTimeGetCurrent()
        let encOut = try encoderModel.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "melspectrogram_features": MLFeatureValue(multiArray: melFeatures),
        ]))
        let encoderCoreMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tEncCore0) * 1000.0)
        var crossKVMs = 0.0
        let crossK: MLMultiArray
        let crossV: MLMultiArray
        if let kvProj = crossKVModel {
            guard let encEmbeds = encOut.featureValue(for: "encoder_output_embeds")?.multiArrayValue else {
                throw WhisperCoreMLANEError.inferenceFailed("AudioEncoder.mlmodelc missing encoder_output_embeds")
            }
            let tKV0 = CFAbsoluteTimeGetCurrent()
            let kvOut = try kvProj.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                "encoder_output_embeds": MLFeatureValue(multiArray: encEmbeds),
            ]))
            crossKVMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tKV0) * 1000.0)
            guard let ck = kvOut.featureValue(for: "cross_k")?.multiArrayValue,
                  let cv = kvOut.featureValue(for: "cross_v")?.multiArrayValue
            else {
                throw WhisperCoreMLANEError.inferenceFailed("CrossKVProjector_v2.mlmodelc missing cross_k/cross_v")
            }
            crossK = ck
            crossV = cv
        } else {
            guard let ck = encOut.featureValue(for: "cross_k")?.multiArrayValue,
                  let cv = encOut.featureValue(for: "cross_v")?.multiArrayValue
            else {
                throw WhisperCoreMLANEError.inferenceFailed("AudioEncoder_v2.mlmodelc missing cross_k/cross_v")
            }
            crossK = ck
            crossV = cv
        }
        let encMs = encoderCoreMs + crossKVMs
        return PreEncodedWhisperChunk(
            sampleCount: originalSampleCount,
            durationSec: durationSec,
            melMs: melMs,
            encoderMs: encMs,
            encoderCoreMs: encoderCoreMs,
            crossKVMs: crossKVMs,
            crossK: crossK,
            crossV: crossV
        )
    }

    private func transcribeSingleChunkLocked(
        samples: [Float],
        configuration: WhisperCoreMLANEConfiguration,
        decodingOptions: WhisperDecodingOptions,
        trie: WhisperHotwordBiasTrie?,
        preEncoded: PreEncodedWhisperChunk?,
        draftSpeechTokens: [Int]
    ) throws -> WhisperANETranscriptionResult {
        let tChunk0 = CFAbsoluteTimeGetCurrent()
        let durationSec = Double(samples.count) / 16_000.0
        let encoded: PreEncodedWhisperChunk
        let melMs: Double
        let encMs: Double
        let usedPreEncode: Bool
        let preEncodeMelMs: Double
        let preEncodeEncoderMs: Double
        if let pre = preEncoded {
            encoded = pre
            melMs = 0.0
            encMs = 0.0
            usedPreEncode = true
            preEncodeMelMs = pre.melMs
            preEncodeEncoderMs = pre.encoderMs
        } else {
            encoded = try encodeSingleChunkLocked(samples: samples, originalSampleCount: samples.count)
            melMs = encoded.melMs
            encMs = encoded.encoderMs
            usedPreEncode = false
            preEncodeMelMs = 0.0
            preEncodeEncoderMs = 0.0
        }
        let crossK = encoded.crossK
        let crossV = encoded.crossV

        func convertLogits(_ arr: MLMultiArray, rowIndex: Int = 0, into dstArray: inout [Float]) {
            let rowStride = (arr.strides.count >= 2 && rowIndex > 0) ? arr.strides[1].intValue : 0
            let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self).advanced(by: rowIndex * rowStride)
            let stride = arr.strides.last?.intValue ?? 1
            if stride == 1 {
                var srcBuf = vImage_Buffer(
                    data: UnsafeMutableRawPointer(mutating: ptr),
                    height: 1,
                    width: vImagePixelCount(Self.vocabSize),
                    rowBytes: Self.vocabSize * MemoryLayout<Float16>.stride
                )
                dstArray.withUnsafeMutableBufferPointer { dst in
                    var dstBuf = vImage_Buffer(
                        data: dst.baseAddress!,
                        height: 1,
                        width: vImagePixelCount(Self.vocabSize),
                        rowBytes: Self.vocabSize * MemoryLayout<Float>.stride
                    )
                    vImageConvert_Planar16FtoPlanarF(&srcBuf, &dstBuf, 0)
                }
            } else {
                for i in 0..<Self.vocabSize { dstArray[i] = Float(ptr[i * stride]) }
            }
        }

        let activeTrie: WhisperHotwordBiasTrie? = (trie?.isEmpty == false) ? trie : nil
        let effectivePromptCap = min(
            decodingOptions.maxPromptTokensOverride ?? configuration.maxPromptTokens,
            max(0, Self.maxDecSeq - 96)
        )
        let resolvedPrompt = WhisperBeamScoring.resolvePromptTextAndIDs(
            options: decodingOptions,
            tokenizer: tokenizer,
            maxTokens: effectivePromptCap
        )

        var cachedAutoLang: (langID: Int, langCode: String, confidence: Float, sotNoSpeechProb: Float)?
        func detectAutoLanguageOnceLocked() throws -> (langID: Int, langCode: String, confidence: Float, sotNoSpeechProb: Float) {
            if let existing = cachedAutoLang {
                return existing
            }
            // Always run bare `[<|sot|>]` at position 0 BEFORE `<|startofprev|>` so prompt prose
            // never suppresses Whisper's native `<|nospeech|>` probability (even when an explicit
            // language is configured) or corrupts auto language detection.
            let zeroVal = Float16(0.0)
            let oneVal = Float16(1.0)
            let negInf = Float16(-10000.0)
            let decMaskPtr = decMask.dataPointer.assumingMemoryBound(to: Float16.self)
            let decWritePtr = decWrite.dataPointer.assumingMemoryBound(to: Float16.self)
            let decEmbPtr = decEmbed.dataPointer.assumingMemoryBound(to: Float16.self)
            writeTokenPosEmbed(tokenID: WhisperBPETokenizer.sotTokenID, position: 0, into: decEmbPtr)
            decMaskPtr[0] = zeroVal
            for k in 1..<Self.maxDecSeq { decMaskPtr[k] = negInf }
            memset(decWrite.dataPointer, 0, decWrite.count * MemoryLayout<Float16>.stride)
            decWritePtr[0] = oneVal

            let sotOut = try decodeModel.prediction(
                from: MLDictionaryFeatureProvider(dictionary: [
                    "input_embeds": MLFeatureValue(multiArray: decEmbed),
                    "cross_k": MLFeatureValue(multiArray: crossK),
                    "cross_v": MLFeatureValue(multiArray: crossV),
                    "attention_mask": MLFeatureValue(multiArray: decMask),
                    "write_mask": MLFeatureValue(multiArray: decWrite),
                ]),
                using: state
            )
            guard let sotLogits = sotOut.featureValue(for: "logits")?.multiArrayValue else {
                throw WhisperCoreMLANEError.inferenceFailed("TextDecoder_v2 bare SOT decode missing logits")
            }
            convertLogits(sotLogits, into: &logitsScratch)
            let sotNoSpeech = WhisperCoreMLANEEngine.softmaxProbability(
                at: WhisperBPETokenizer.noSpeechTokenID,
                logits: logitsScratch
            )
            let (detectedLangID, confidence) = WhisperHallucinationGuard.detectLanguageAndConfidence(
                fromSOTLogits: logitsScratch
            )
            let langID: Int
            let code: String
            if let explicitID = tokenizer.resolveLanguageTokenID(configuration.language) {
                langID = explicitID
                code = tokenizer.idToLanguageCode[explicitID] ?? configuration.language
            } else {
                langID = detectedLangID
                code = tokenizer.idToLanguageCode[detectedLangID] ?? "en"
            }
            let info = (langID: langID, langCode: code, confidence: confidence, sotNoSpeechProb: sotNoSpeech)
            cachedAutoLang = info
            return info
        }

        func runDecoderPass(activeBeamSize: Int, promptTokenIDs: [Int]) throws -> DecodedPassOutput {
            let tDec0 = CFAbsoluteTimeGetCurrent()
            let tSot0 = CFAbsoluteTimeGetCurrent()
            let langInfo = try detectAutoLanguageOnceLocked()
            let sotDetectMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tSot0) * 1000.0)
            let langTokenID = langInfo.langID
            let detectedLangCode = langInfo.langCode
            let langConfidence = langInfo.confidence
            let sotNoSpeechProb = langInfo.sotNoSpeechProb

            if sotNoSpeechProb >= 0.85 {
                return DecodedPassOutput(
                    rawText: "",
                    detectedLanguage: detectedLangCode,
                    generatedTokenCount: 0,
                    generatedTokenIDs: [],
                    noSpeechProb: sotNoSpeechProb,
                    languageConfidence: langConfidence,
                    firstTokenLogProb: 0,
                    minTokenLogProb: 0,
                    avgLogProb: 0,
                    compressionRatio: 1.0,
                    hitLoopCutoff: false,
                    suppressionReason: String(format: "sot_no_speech_fast_exit(%.2f)", sotNoSpeechProb),
                    decodeMs: (CFAbsoluteTimeGetCurrent() - tDec0) * 1000.0,
                    sotDetectMs: sotDetectMs,
                    promptTokens: promptTokenIDs.count,
                    usedBeamRescore: false,
                    speculativeStats: nil
                )
            }

            // Pack `[..., <|sot|>, <|lang|>, <|transcribe|>]` into the single `prefill(T=64)` call!
            let prefixTokens: [Int] = promptTokenIDs.isEmpty
                ? [WhisperBPETokenizer.sotTokenID, langTokenID, WhisperBPETokenizer.transcribeTokenID]
                : ([WhisperBPETokenizer.startOfPrevTokenID] + promptTokenIDs + [WhisperBPETokenizer.sotTokenID, langTokenID, WhisperBPETokenizer.transcribeTokenID])
            let prefixLen = prefixTokens.count
            let chunks = WhisperV2PrefillChunkPlanner.planChunks(prefixLength: prefixLen, prefillT: Self.prefillT)

            let zeroVal = Float16(0.0)
            let oneVal = Float16(1.0)
            let negInf = Float16(-10000.0)

            let preEmbPtr = preEmbeds.dataPointer.assumingMemoryBound(to: Float16.self)
            let preMaskPtr = preMask.dataPointer.assumingMemoryBound(to: Float16.self)
            let preWritePtr = preWrite.dataPointer.assumingMemoryBound(to: Float16.self)
            let sEmbT = preEmbeds.strides[1].intValue
            let sMaskT = preMask.strides[2].intValue
            let sWriteK = preWrite.strides[2].intValue
            let sWriteT = preWrite.strides[3].intValue

            let tPrefill0 = CFAbsoluteTimeGetCurrent()
            var finalLogits: MLMultiArray?
            for chunk in chunks {
                memset(preEmbeds.dataPointer, 0, preEmbeds.count * MemoryLayout<Float16>.stride)
                memset(preWrite.dataPointer, 0, preWrite.count * MemoryLayout<Float16>.stride)

                for i in 0..<Self.prefillT {
                    let rowMask = preMaskPtr.advanced(by: i * sMaskT)
                    if i < chunk.padCount {
                        rowMask[0] = zeroVal
                        for k in 1..<Self.maxDecSeq { rowMask[k] = negInf }
                    } else {
                        let kPos = chunk.startIndex + (i - chunk.padCount)
                        writeTokenPosEmbed(tokenID: prefixTokens[kPos], position: kPos, into: preEmbPtr.advanced(by: i * sEmbT))
                        for k in 0...kPos { rowMask[k] = zeroVal }
                        for k in (kPos + 1)..<Self.maxDecSeq { rowMask[k] = negInf }
                        preWritePtr[kPos * sWriteK + i * sWriteT] = oneVal
                    }
                }

                let preOut = try prefillModel.prediction(
                    from: MLDictionaryFeatureProvider(dictionary: [
                        "input_embeds": MLFeatureValue(multiArray: preEmbeds),
                        "cross_k": MLFeatureValue(multiArray: crossK),
                        "cross_v": MLFeatureValue(multiArray: crossV),
                        "attention_mask": MLFeatureValue(multiArray: preMask),
                        "write_mask": MLFeatureValue(multiArray: preWrite),
                    ]),
                    using: state
                )
                guard let logitsChunk = preOut.featureValue(for: "logits")?.multiArrayValue else {
                    throw WhisperCoreMLANEError.inferenceFailed("TextDecoder_v2 prefill missing logits")
                }
                finalLogits = logitsChunk
            }
            let prefillMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tPrefill0) * 1000.0)
            guard let transcribeLogits = finalLogits else {
                throw WhisperCoreMLANEError.inferenceFailed("TextDecoder_v2 prefill missing logits")
            }

            convertLogits(transcribeLogits, into: &logitsScratch)
            let postTranscribeNoSpeechProb = WhisperCoreMLANEEngine.softmaxProbability(
                at: WhisperBPETokenizer.noSpeechTokenID,
                logits: logitsScratch
            )
            let noSpeechProb = max(sotNoSpeechProb, postTranscribeNoSpeechProb)

            // O(1) MLState decode helper
            let decMaskPtr = decMask.dataPointer.assumingMemoryBound(to: Float16.self)
            let decWritePtr = decWrite.dataPointer.assumingMemoryBound(to: Float16.self)
            let decEmbPtr = decEmbed.dataPointer.assumingMemoryBound(to: Float16.self)
            let sDecWriteK = decWrite.strides[2].intValue

            for k in 0..<prefixLen { decMaskPtr[k] = zeroVal }
            for k in prefixLen..<Self.maxDecSeq { decMaskPtr[k] = negInf }
            memset(decWrite.dataPointer, 0, decWrite.count * MemoryLayout<Float16>.stride)

            var curPos = prefixLen
            var prevWritePos = -1

            func decodeStep(tokenID: Int, position: Int, usingState targetState: MLState) throws -> MLMultiArray {
                guard position < Self.maxDecSeq else {
                    throw WhisperCoreMLANEError.inferenceFailed("V2 MLState KV exceeded \(Self.maxDecSeq)")
                }
                writeTokenPosEmbed(tokenID: tokenID, position: position, into: decEmbPtr)
                decMaskPtr[position] = zeroVal
                if prevWritePos >= 0 { decWritePtr[prevWritePos * sDecWriteK] = zeroVal }
                decWritePtr[position * sDecWriteK] = oneVal
                prevWritePos = position

                let out = try decodeModel.prediction(
                    from: MLDictionaryFeatureProvider(dictionary: [
                        "input_embeds": MLFeatureValue(multiArray: decEmbed),
                        "cross_k": MLFeatureValue(multiArray: crossK),
                        "cross_v": MLFeatureValue(multiArray: crossV),
                        "attention_mask": MLFeatureValue(multiArray: decMask),
                        "write_mask": MLFeatureValue(multiArray: decWrite),
                    ]),
                    using: targetState
                )
                guard let logits = out.featureValue(for: "logits")?.multiArrayValue else {
                    throw WhisperCoreMLANEError.inferenceFailed("TextDecoder_v2 decode missing logits")
                }
                return logits
            }
            if noSpeechProb >= 0.85 {
                return DecodedPassOutput(
                    rawText: "",
                    detectedLanguage: detectedLangCode,
                    generatedTokenCount: 0,
                    generatedTokenIDs: [],
                    noSpeechProb: noSpeechProb,
                    languageConfidence: langConfidence,
                    firstTokenLogProb: 0,
                    minTokenLogProb: 0,
                    avgLogProb: 0,
                    compressionRatio: 1.0,
                    hitLoopCutoff: false,
                    suppressionReason: String(format: "no_speech_fast_exit(%.2f)", noSpeechProb),
                    decodeMs: (CFAbsoluteTimeGetCurrent() - tDec0) * 1000.0,
                    sotDetectMs: sotDetectMs,
                    prefillMs: prefillMs,
                    prefillChunks: chunks.count,
                    promptTokens: promptTokenIDs.count,
                    usedBeamRescore: false,
                    speculativeStats: nil
                )
            }

            let tLoop0 = CFAbsoluteTimeGetCurrent()

            // Lossless parallel speculative verification fast-path (e.g. Turbo 4L draft -> Large-v3 32L verify T=16)
            // Runs identically with or without an active hotword bias trie.
            if activeBeamSize <= 1,
               !draftSpeechTokens.isEmpty,
               let verModel = verifyModel,
               let vEmbeds = verifyEmbeds,
               let vMask = verifyMask,
               let vWrite = verifyWrite,
               verifyT > 1
            {
                let vEmbPtr = vEmbeds.dataPointer.assumingMemoryBound(to: Float16.self)
                let vMaskPtr = vMask.dataPointer.assumingMemoryBound(to: Float16.self)
                let vWritePtr = vWrite.dataPointer.assumingMemoryBound(to: Float16.self)
                let sVEmbT = vEmbeds.strides[1].intValue
                let sVMaskT = vMask.strides[2].intValue
                let sVWriteK = vWrite.strides[2].intValue
                let sVWriteT = vWrite.strides[3].intValue

                var generatedIDs: [Int] = []
                var specTrieNodes: [Int] = []
                var sumLogProb: Double = 0
                var firstTokLP: Float = 0
                var minTokLP: Float = 0
                var step0EOSProb: Float = 0
                var hitLoopCutoff = false

                var verifyCalls = 0
                var totalDraftSent = 0
                var totalDraftAccepted = 0
                var draftCursor = 0
                var curInputTok = WhisperBPETokenizer.noTimestampsTokenID
                var lastConfirmedSpeechTok: Int? = nil
                let maxTokensAllowed = min(configuration.maxTokens, max(1, Self.maxDecSeq - curPos - 2))

                while generatedIDs.count < maxTokensAllowed && curPos < Self.maxDecSeq - 1 {
                    let remainingKV = max(0, Self.maxDecSeq - curPos - 1)
                    let maxDraftNow = min(verifyT - 1, remainingKV, maxTokensAllowed - generatedIDs.count)
                    let (alignedCursor, draftWindow) = WhisperSpeculativeVerifier.nextDraftWindow(
                        draftTokens: draftSpeechTokens,
                        cursor: draftCursor,
                        lastConfirmedToken: lastConfirmedSpeechTok,
                        maxDraftCount: maxDraftNow
                    )
                    draftCursor = alignedCursor

                    let batchLen = 1 + draftWindow.count
                    memset(vEmbeds.dataPointer, 0, vEmbeds.count * MemoryLayout<Float16>.stride)
                    memset(vWrite.dataPointer, 0, vWrite.count * MemoryLayout<Float16>.stride)

                    for i in 0..<verifyT {
                        let rowMask = vMaskPtr.advanced(by: i * sVMaskT)
                        if i < batchLen {
                            let tok = (i == 0) ? curInputTok : draftWindow[i - 1]
                            let kPos = curPos + i
                            writeTokenPosEmbed(tokenID: tok, position: kPos, into: vEmbPtr.advanced(by: i * sVEmbT))
                            for k in 0...kPos { rowMask[k] = zeroVal }
                            for k in (kPos + 1)..<Self.maxDecSeq { rowMask[k] = negInf }
                            vWritePtr[kPos * sVWriteK + i * sVWriteT] = oneVal
                        } else {
                            rowMask[0] = zeroVal
                            for k in 1..<Self.maxDecSeq { rowMask[k] = negInf }
                        }
                    }

                    let vOut = try verModel.prediction(
                        from: MLDictionaryFeatureProvider(dictionary: [
                            "input_embeds": MLFeatureValue(multiArray: vEmbeds),
                            "cross_k": MLFeatureValue(multiArray: crossK),
                            "cross_v": MLFeatureValue(multiArray: crossV),
                            "attention_mask": MLFeatureValue(multiArray: vMask),
                            "write_mask": MLFeatureValue(multiArray: vWrite),
                        ]),
                        using: state
                    )
                    guard let vLogits = vOut.featureValue(for: "logits")?.multiArrayValue else {
                        throw WhisperCoreMLANEError.inferenceFailed("TextDecoder_v2 verify missing logits")
                    }

                    var targetPreds: [Int] = []
                    var targetLogProbs: [Float] = []
                    targetPreds.reserveCapacity(batchLen)
                    targetLogProbs.reserveCapacity(batchLen)
                    let isVeryFirstUtteranceStep = generatedIDs.isEmpty
                    var batchTrieNodes = specTrieNodes
                    for i in 0..<batchLen {
                        convertLogits(vLogits, rowIndex: i, into: &logitsScratch)
                        let isFirst = isVeryFirstUtteranceStep && i == 0
                        let eosProb = WhisperBeamScoring.maskLogits(
                            &logitsScratch,
                            tokenizer: tokenizer,
                            isFirstStep: isFirst,
                            vocabSize: Self.vocabSize
                        )
                        if isFirst {
                            step0EOSProb = eosProb
                        }
                        let (_, rawLSE) = WhisperBeamScoring.computeMaxAndLogSumExp(logitsScratch)
                        let predTok: Int
                        if let trieRef = activeTrie {
                            biasedLogitsScratch = logitsScratch
                            _ = trieRef.applyBias(
                                to: &biasedLogitsScratch,
                                activeNodes: batchTrieNodes,
                                rootBias: decodingOptions.trieRootBias,
                                continuationBias: decodingOptions.trieContinuationBias,
                                rootMargin: decodingOptions.trieRootPlausibilityMargin,
                                continuationMargin: decodingOptions.trieContinuationPlausibilityMargin
                            )
                            (predTok, _) = WhisperCoreMLANEEngine.argmaxWithLogProb(biasedLogitsScratch)
                            batchTrieNodes = trieRef.advance(activeNodes: batchTrieNodes, with: predTok)
                        } else {
                            (predTok, _) = WhisperCoreMLANEEngine.argmaxWithLogProb(logitsScratch)
                        }
                        let lp = predTok < Self.vocabSize && logitsScratch[predTok].isFinite
                            ? (logitsScratch[predTok] - rawLSE)
                            : -10.0
                        targetPreds.append(predTok)
                        targetLogProbs.append(lp)
                    }

                    verifyCalls += 1
                    totalDraftSent += draftWindow.count
                    let eval = WhisperSpeculativeVerifier.evaluateBatch(
                        draftWindow: draftWindow,
                        targetPredictions: targetPreds,
                        eosTokenID: WhisperBPETokenizer.eosTokenID
                    )
                    totalDraftAccepted += eval.matchedDraftCount

                    for (idx, tok) in eval.acceptedTokens.enumerated() {
                        let lp = targetLogProbs[idx]
                        if generatedIDs.isEmpty {
                            firstTokLP = lp
                            minTokLP = lp
                        } else if lp < minTokLP {
                            minTokLP = lp
                        }
                        generatedIDs.append(tok)
                        sumLogProb += Double(lp)
                    }
                    if let trieRef = activeTrie {
                        for tok in eval.acceptedTokens {
                            specTrieNodes = trieRef.advance(activeNodes: specTrieNodes, with: tok)
                        }
                    }

                    curPos += 1 + eval.matchedDraftCount
                    draftCursor += eval.matchedDraftCount
                    if let lastAccepted = eval.acceptedTokens.last {
                        curInputTok = lastAccepted
                        lastConfirmedSpeechTok = lastAccepted
                    }
                    if WhisperHallucinationGuard.isRunawayTokenLoop(generatedIDs) {
                        hitLoopCutoff = true
                        break
                    }
                    if eval.hitEOS { break }
                    if eval.acceptedTokens.isEmpty { break }
                }

                let decLoopMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tLoop0) * 1000.0)
                let decMs = (CFAbsoluteTimeGetCurrent() - tDec0) * 1000.0
                let decodedText = tokenizer.decode(generatedIDs).trimmingCharacters(in: .whitespacesAndNewlines)
                let avgLogProb = generatedIDs.isEmpty ? 0.0 : Float(sumLogProb / Double(generatedIDs.count))
                let compRatio = WhisperHallucinationGuard.compressionRatio(of: decodedText)
                let suppression = WhisperHallucinationGuard.suppressionReason(
                    text: decodedText,
                    noSpeechProb: noSpeechProb,
                    avgLogProb: avgLogProb,
                    compressionRatio: compRatio,
                    hitLoopCutoff: hitLoopCutoff,
                    noSpeechThreshold: configuration.noSpeechThreshold,
                    logProbThreshold: configuration.logProbThreshold,
                    compressionRatioThreshold: configuration.compressionRatioThreshold,
                    languageConfidence: langConfidence,
                    firstTokenLogProb: firstTokLP,
                    audioDurationSeconds: durationSec,
                    step0EOSProb: step0EOSProb
                )
                let specStats = WhisperSpeculativeDecodeStats(
                    verifyCalls: verifyCalls,
                    totalDraftTokens: totalDraftSent,
                    acceptedDraftTokens: totalDraftAccepted,
                    acceptedPerVerify: verifyCalls > 0 ? Double(generatedIDs.count) / Double(verifyCalls) : 0.0,
                    acceptanceRate: totalDraftSent > 0 ? Double(totalDraftAccepted) / Double(totalDraftSent) : 0.0,
                    usedSpeculativeVerify: true
                )
                return DecodedPassOutput(
                    rawText: decodedText,
                    detectedLanguage: detectedLangCode,
                    generatedTokenCount: generatedIDs.count,
                    generatedTokenIDs: generatedIDs,
                    noSpeechProb: noSpeechProb,
                    step0EOSProb: step0EOSProb,
                    languageConfidence: langConfidence,
                    firstTokenLogProb: firstTokLP,
                    minTokenLogProb: minTokLP,
                    avgLogProb: avgLogProb,
                    compressionRatio: compRatio,
                    hitLoopCutoff: hitLoopCutoff,
                    suppressionReason: suppression,
                    decodeMs: decMs,
                    sotDetectMs: sotDetectMs,
                    prefillMs: prefillMs,
                    prefillChunks: chunks.count,
                    promptTokens: promptTokenIDs.count,
                    decodeLoopMs: decLoopMs,
                    usedBeamRescore: false,
                    speculativeStats: specStats
                )
            }

            var stepLogits = try decodeStep(tokenID: WhisperBPETokenizer.noTimestampsTokenID, position: curPos, usingState: state)
            curPos += 1
            let decodeCap = min(configuration.maxTokens, max(1, Self.maxDecSeq - curPos - 1))

            // Fast single-path greedy decode (optional trie logit biasing, unbiased guard stats)
            if activeBeamSize <= 1 {
                var generatedIDs: [Int] = []
                var activeTrieNodes: [Int] = []
                var sumLogProb: Double = 0
                var firstTokLP: Float = 0
                var minTokLP: Float = 0
                var step0EOSProb: Float = 0
                var hitLoopCutoff = false

                for step in 0..<decodeCap {
                    convertLogits(stepLogits, into: &logitsScratch)
                    let eosProb = WhisperBeamScoring.maskLogits(&logitsScratch, tokenizer: tokenizer, isFirstStep: step == 0, vocabSize: Self.vocabSize)
                    if step == 0 { step0EOSProb = eosProb }
                    let (_, rawLSE) = WhisperBeamScoring.computeMaxAndLogSumExp(logitsScratch)

                    let nextTok: Int
                    if let trieRef = activeTrie {
                        biasedLogitsScratch = logitsScratch
                        _ = trieRef.applyBias(
                            to: &biasedLogitsScratch,
                            activeNodes: activeTrieNodes,
                            rootBias: decodingOptions.trieRootBias,
                            continuationBias: decodingOptions.trieContinuationBias,
                            rootMargin: decodingOptions.trieRootPlausibilityMargin,
                            continuationMargin: decodingOptions.trieContinuationPlausibilityMargin
                        )
                        (nextTok, _) = WhisperCoreMLANEEngine.argmaxWithLogProb(biasedLogitsScratch)
                    } else {
                        (nextTok, _) = WhisperCoreMLANEEngine.argmaxWithLogProb(logitsScratch)
                    }
                    let rawLogProb = nextTok < Self.vocabSize && logitsScratch[nextTok].isFinite
                        ? (logitsScratch[nextTok] - rawLSE)
                        : -10.0

                    if nextTok == WhisperBPETokenizer.eosTokenID { break }
                    if step == 0 {
                        firstTokLP = rawLogProb
                        minTokLP = rawLogProb
                    } else if rawLogProb < minTokLP {
                        minTokLP = rawLogProb
                    }
                    generatedIDs.append(nextTok)
                    sumLogProb += Double(rawLogProb)
                    if let trieRef = activeTrie {
                        activeTrieNodes = trieRef.advance(activeNodes: activeTrieNodes, with: nextTok)
                    }
                    if WhisperHallucinationGuard.isRunawayTokenLoop(generatedIDs) {
                        hitLoopCutoff = true
                        break
                    }
                    if curPos >= Self.maxDecSeq { break }
                    stepLogits = try decodeStep(tokenID: nextTok, position: curPos, usingState: state)
                    curPos += 1
                }

                let decLoopMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tLoop0) * 1000.0)
                let decMs = (CFAbsoluteTimeGetCurrent() - tDec0) * 1000.0
                let decodedText = tokenizer.decode(generatedIDs).trimmingCharacters(in: .whitespacesAndNewlines)
                let avgLogProb = generatedIDs.isEmpty ? 0.0 : Float(sumLogProb / Double(generatedIDs.count))
                let compRatio = WhisperHallucinationGuard.compressionRatio(of: decodedText)

                let suppression = WhisperHallucinationGuard.suppressionReason(
                    text: decodedText,
                    noSpeechProb: noSpeechProb,
                    avgLogProb: avgLogProb,
                    compressionRatio: compRatio,
                    hitLoopCutoff: hitLoopCutoff,
                    noSpeechThreshold: configuration.noSpeechThreshold,
                    logProbThreshold: configuration.logProbThreshold,
                    compressionRatioThreshold: configuration.compressionRatioThreshold,
                    languageConfidence: langConfidence,
                    firstTokenLogProb: firstTokLP,
                    audioDurationSeconds: durationSec,
                    step0EOSProb: step0EOSProb
                )

                return DecodedPassOutput(
                    rawText: decodedText,
                    detectedLanguage: detectedLangCode,
                    generatedTokenCount: generatedIDs.count,
                    generatedTokenIDs: generatedIDs,
                    noSpeechProb: noSpeechProb,
                    step0EOSProb: step0EOSProb,
                    languageConfidence: langConfidence,
                    firstTokenLogProb: firstTokLP,
                    minTokenLogProb: minTokLP,
                    avgLogProb: avgLogProb,
                    compressionRatio: compRatio,
                    hitLoopCutoff: hitLoopCutoff,
                    suppressionReason: suppression,
                    decodeMs: decMs,
                    sotDetectMs: sotDetectMs,
                    prefillMs: prefillMs,
                    prefillChunks: chunks.count,
                    promptTokens: promptTokenIDs.count,
                    decodeLoopMs: decLoopMs,
                    usedBeamRescore: false,
                    speculativeStats: nil
                )
            }

            // Beam search decoding using pooled MLState slots with minimal-copy cloning on fork
            ensureBeamStates(count: activeBeamSize)
            var initialRawLogits = [Float](repeating: 0, count: Self.vocabSize)
            convertLogits(stepLogits, into: &initialRawLogits)

            var beamStep0EOSProb: Float = 0
            var beams: [V2BeamHypothesis] = [
                V2BeamHypothesis(
                    slot: 0,
                    tokens: [],
                    activeTrieNodes: [],
                    biasedScore: 0.0,
                    rawLogProbSum: 0.0,
                    firstTokenLogProb: 0.0,
                    minTokenLogProb: 0.0,
                    finished: false,
                    hitLoopCutoff: false,
                    lastRawLogits: initialRawLogits
                ),
            ]

            let expandK = activeBeamSize * 2
            var decodePos = curPos
            for step in 0..<decodeCap {
                var candidates: [V2BeamHypothesis] = []
                candidates.reserveCapacity(beams.count * expandK)

                for beam in beams {
                    if beam.finished {
                        candidates.append(beam)
                        continue
                    }
                    logitsScratch = beam.lastRawLogits
                    let eosProb = WhisperBeamScoring.maskLogits(&logitsScratch, tokenizer: tokenizer, isFirstStep: step == 0, vocabSize: Self.vocabSize)
                    if step == 0 { beamStep0EOSProb = eosProb }
                    let (rawMax, rawLSE) = WhisperBeamScoring.computeMaxAndLogSumExp(logitsScratch)

                    let topCands: [(token: Int, logProb: Float)]
                    if let trieRef = activeTrie {
                        biasedLogitsScratch = logitsScratch
                        _ = trieRef.applyBias(
                            to: &biasedLogitsScratch,
                            activeNodes: beam.activeTrieNodes,
                            rootBias: decodingOptions.trieRootBias,
                            continuationBias: decodingOptions.trieContinuationBias,
                            rootMargin: decodingOptions.trieRootPlausibilityMargin,
                            continuationMargin: decodingOptions.trieContinuationPlausibilityMargin
                        )
                        let (bMax, bLSE) = WhisperBeamScoring.computeMaxAndLogSumExp(biasedLogitsScratch)
                        topCands = WhisperBeamScoring.topKCandidates(logits: biasedLogitsScratch, maxVal: bMax, logSumExp: bLSE, k: expandK)
                    } else {
                        topCands = WhisperBeamScoring.topKCandidates(logits: logitsScratch, maxVal: rawMax, logSumExp: rawLSE, k: expandK)
                    }

                    for cand in topCands {
                        let tok = cand.token
                        let biasedLP = cand.logProb
                        let rawLP = tok < Self.vocabSize && logitsScratch[tok].isFinite
                            ? (logitsScratch[tok] - rawLSE)
                            : -10.0

                        if tok == WhisperBPETokenizer.eosTokenID {
                            candidates.append(V2BeamHypothesis(
                                slot: beam.slot,
                                tokens: beam.tokens,
                                activeTrieNodes: beam.activeTrieNodes,
                                biasedScore: beam.biasedScore + biasedLP,
                                rawLogProbSum: beam.rawLogProbSum,
                                firstTokenLogProb: beam.firstTokenLogProb,
                                minTokenLogProb: beam.minTokenLogProb,
                                finished: true,
                                hitLoopCutoff: beam.hitLoopCutoff,
                                lastRawLogits: []
                            ))
                        } else {
                            var newTokens = beam.tokens
                            newTokens.append(tok)
                            let hitLoop = WhisperHallucinationGuard.isRunawayTokenLoop(newTokens)
                            let newFirst = (step == 0) ? rawLP : beam.firstTokenLogProb
                            let newMin = (step == 0) ? rawLP : min(beam.minTokenLogProb, rawLP)
                            let newNodes = activeTrie?.advance(activeNodes: beam.activeTrieNodes, with: tok) ?? []
                            candidates.append(V2BeamHypothesis(
                                slot: beam.slot,
                                tokens: newTokens,
                                activeTrieNodes: newNodes,
                                biasedScore: beam.biasedScore + biasedLP,
                                rawLogProbSum: beam.rawLogProbSum + Double(rawLP),
                                firstTokenLogProb: newFirst,
                                minTokenLogProb: newMin,
                                finished: hitLoop,
                                hitLoopCutoff: hitLoop,
                                lastRawLogits: []
                            ))
                        }
                    }
                }

                candidates.sort { lhs, rhs in
                    let lScore = WhisperBeamScoring.lengthNormalizedScore(
                        score: lhs.biasedScore,
                        tokenCount: max(1, lhs.tokens.count),
                        lengthPenalty: decodingOptions.lengthPenalty
                    )
                    let rScore = WhisperBeamScoring.lengthNormalizedScore(
                        score: rhs.biasedScore,
                        tokenCount: max(1, rhs.tokens.count),
                        lengthPenalty: decodingOptions.lengthPenalty
                    )
                    return lScore > rScore
                }

                var survivors = Array(candidates.prefix(activeBeamSize))
                if survivors.allSatisfy(\.finished) || decodePos >= Self.maxDecSeq {
                    beams = survivors
                    break
                }

                // Minimal-copy MLState slot assignment
                var slotUsed = [Bool](repeating: false, count: activeBeamSize)
                var reusedParent = [Bool](repeating: false, count: activeBeamSize)
                var pendingCopies: [(src: Int, dst: Int, survivorIndex: Int)] = []

                for i in 0..<survivors.count where !survivors[i].finished {
                    let parentSlot = survivors[i].slot
                    if !reusedParent[parentSlot] {
                        reusedParent[parentSlot] = true
                        slotUsed[parentSlot] = true
                    } else {
                        pendingCopies.append((src: parentSlot, dst: -1, survivorIndex: i))
                    }
                }

                var freeSlots: [Int] = (0..<activeBeamSize).filter { !slotUsed[$0] }
                for copyIdx in 0..<pendingCopies.count {
                    guard let dstSlot = freeSlots.popLast() else { break }
                    let item = pendingCopies[copyIdx]
                    Self.copyMLState(from: beamStates[item.src], to: beamStates[dstSlot], decLayers: decLayers, stackedState: stackedState)
                    survivors[item.survivorIndex].slot = dstSlot
                    slotUsed[dstSlot] = true
                }

                for i in 0..<survivors.count where !survivors[i].finished {
                    let lastTok = survivors[i].tokens[survivors[i].tokens.count - 1]
                    let logitsArr = try decodeStep(tokenID: lastTok, position: decodePos, usingState: beamStates[survivors[i].slot])
                    var snap = [Float](repeating: 0, count: Self.vocabSize)
                    convertLogits(logitsArr, into: &snap)
                    survivors[i].lastRawLogits = snap
                }
                decodePos += 1
                beams = survivors
            }

            let finishedClean = beams.filter { $0.finished && !$0.hitLoopCutoff }
            let pool = finishedClean.isEmpty ? beams : finishedClean
            let winner = pool.max { lhs, rhs in
                WhisperBeamScoring.lengthNormalizedScore(
                    score: lhs.biasedScore,
                    tokenCount: max(1, lhs.tokens.count),
                    lengthPenalty: decodingOptions.lengthPenalty
                ) < WhisperBeamScoring.lengthNormalizedScore(
                    score: rhs.biasedScore,
                    tokenCount: max(1, rhs.tokens.count),
                    lengthPenalty: decodingOptions.lengthPenalty
                )
            } ?? beams[0]

            let decLoopMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tLoop0) * 1000.0)
            let decMs = (CFAbsoluteTimeGetCurrent() - tDec0) * 1000.0
            let decodedText = tokenizer.decode(winner.tokens).trimmingCharacters(in: .whitespacesAndNewlines)
            let avgLogProb = winner.tokens.isEmpty ? 0.0 : Float(winner.rawLogProbSum / Double(winner.tokens.count))
            let compRatio = WhisperHallucinationGuard.compressionRatio(of: decodedText)

            let suppression = WhisperHallucinationGuard.suppressionReason(
                text: decodedText,
                noSpeechProb: noSpeechProb,
                avgLogProb: avgLogProb,
                compressionRatio: compRatio,
                hitLoopCutoff: winner.hitLoopCutoff,
                noSpeechThreshold: configuration.noSpeechThreshold,
                logProbThreshold: configuration.logProbThreshold,
                compressionRatioThreshold: configuration.compressionRatioThreshold,
                languageConfidence: langConfidence,
                firstTokenLogProb: winner.firstTokenLogProb,
                audioDurationSeconds: durationSec,
                step0EOSProb: beamStep0EOSProb
            )

            return DecodedPassOutput(
                rawText: decodedText,
                detectedLanguage: detectedLangCode,
                generatedTokenCount: winner.tokens.count,
                generatedTokenIDs: winner.tokens,
                noSpeechProb: noSpeechProb,
                step0EOSProb: beamStep0EOSProb,
                languageConfidence: langConfidence,
                firstTokenLogProb: winner.firstTokenLogProb,
                minTokenLogProb: winner.minTokenLogProb,
                avgLogProb: avgLogProb,
                compressionRatio: compRatio,
                hitLoopCutoff: winner.hitLoopCutoff,
                suppressionReason: suppression,
                decodeMs: decMs,
                sotDetectMs: sotDetectMs,
                prefillMs: prefillMs,
                prefillChunks: chunks.count,
                promptTokens: promptTokenIDs.count,
                decodeLoopMs: decLoopMs,
                usedBeamRescore: true,
                speculativeStats: nil
            )
        }

        func runPassWithEchoGuard(activeBeamSize: Int) throws -> DecodedPassOutput {
            let firstPass = try runDecoderPass(activeBeamSize: activeBeamSize, promptTokenIDs: resolvedPrompt.tokenIDs)
            if decodingOptions.enablePromptEchoGuard,
               !resolvedPrompt.tokenIDs.isEmpty,
               firstPass.suppressionReason == nil,
               WhisperHallucinationGuard.isLikelyPromptEcho(transcript: firstPass.rawText, promptText: resolvedPrompt.text)
            {
                let retryPass = try runDecoderPass(activeBeamSize: activeBeamSize, promptTokenIDs: [])
                return DecodedPassOutput(
                    rawText: retryPass.rawText,
                    detectedLanguage: retryPass.detectedLanguage,
                    generatedTokenCount: retryPass.generatedTokenCount,
                    generatedTokenIDs: retryPass.generatedTokenIDs,
                    noSpeechProb: retryPass.noSpeechProb,
                    step0EOSProb: retryPass.step0EOSProb,
                    languageConfidence: retryPass.languageConfidence,
                    firstTokenLogProb: retryPass.firstTokenLogProb,
                    minTokenLogProb: retryPass.minTokenLogProb,
                    avgLogProb: retryPass.avgLogProb,
                    compressionRatio: retryPass.compressionRatio,
                    hitLoopCutoff: retryPass.hitLoopCutoff,
                    suppressionReason: retryPass.suppressionReason,
                    decodeMs: firstPass.decodeMs + retryPass.decodeMs,
                    sotDetectMs: firstPass.sotDetectMs + retryPass.sotDetectMs,
                    prefillMs: firstPass.prefillMs + retryPass.prefillMs,
                    prefillChunks: firstPass.prefillChunks + retryPass.prefillChunks,
                    promptTokens: firstPass.promptTokens,
                    decodeLoopMs: firstPass.decodeLoopMs + retryPass.decodeLoopMs,
                    echoGuardRedecodeMs: retryPass.decodeMs,
                    usedBeamRescore: retryPass.usedBeamRescore,
                    speculativeStats: retryPass.speculativeStats
                )
            }
            return firstPass
        }

        let finalPass: DecodedPassOutput
        if decodingOptions.beamSize > 1, let confThreshold = decodingOptions.confidenceBeamThreshold {
            let greedyPass = try runPassWithEchoGuard(activeBeamSize: 1)
            if greedyPass.suppressionReason == nil && greedyPass.generatedTokenCount > 0 && greedyPass.minTokenLogProb < confThreshold {
                let beamPass = try runPassWithEchoGuard(activeBeamSize: decodingOptions.beamSize)
                finalPass = DecodedPassOutput(
                    rawText: beamPass.rawText,
                    detectedLanguage: beamPass.detectedLanguage,
                    generatedTokenCount: beamPass.generatedTokenCount,
                    generatedTokenIDs: beamPass.generatedTokenIDs,
                    noSpeechProb: beamPass.noSpeechProb,
                    step0EOSProb: beamPass.step0EOSProb,
                    languageConfidence: beamPass.languageConfidence,
                    firstTokenLogProb: beamPass.firstTokenLogProb,
                    minTokenLogProb: beamPass.minTokenLogProb,
                    avgLogProb: beamPass.avgLogProb,
                    compressionRatio: beamPass.compressionRatio,
                    hitLoopCutoff: beamPass.hitLoopCutoff,
                    suppressionReason: beamPass.suppressionReason,
                    decodeMs: greedyPass.decodeMs + beamPass.decodeMs,
                    sotDetectMs: greedyPass.sotDetectMs + beamPass.sotDetectMs,
                    prefillMs: greedyPass.prefillMs + beamPass.prefillMs,
                    prefillChunks: greedyPass.prefillChunks + beamPass.prefillChunks,
                    promptTokens: beamPass.promptTokens,
                    decodeLoopMs: greedyPass.decodeLoopMs + beamPass.decodeLoopMs,
                    echoGuardRedecodeMs: greedyPass.echoGuardRedecodeMs + beamPass.echoGuardRedecodeMs,
                    usedBeamRescore: true,
                    speculativeStats: beamPass.speculativeStats
                )
            } else {
                finalPass = greedyPass
            }
        } else {
            finalPass = try runPassWithEchoGuard(activeBeamSize: decodingOptions.beamSize)
        }

        return WhisperANETranscriptionResult(
            text: finalPass.suppressionReason == nil ? finalPass.rawText : "",
            variant: configuration.variant,
            detectedLanguage: finalPass.detectedLanguage,
            audioDurationSeconds: durationSec,
            melMs: melMs,
            encoderMs: encMs,
            decodeMs: finalPass.decodeMs,
            totalMs: (CFAbsoluteTimeGetCurrent() - tChunk0) * 1000.0,
            generatedTokenCount: finalPass.generatedTokenCount,
            noSpeechProb: finalPass.noSpeechProb,
            step0EOSProb: finalPass.step0EOSProb,
            languageConfidence: finalPass.languageConfidence,
            firstTokenLogProb: finalPass.firstTokenLogProb,
            minTokenLogProb: finalPass.minTokenLogProb,
            avgLogProb: finalPass.avgLogProb,
            compressionRatio: finalPass.compressionRatio,
            suppressedAsSilenceOrHallucination: finalPass.suppressionReason != nil,
            suppressionReason: finalPass.suppressionReason,
            suppressedText: (finalPass.suppressionReason != nil && !finalPass.rawText.isEmpty) ? finalPass.rawText : nil,
            usedBeamRescore: finalPass.usedBeamRescore,
            generatedTokenIDs: finalPass.generatedTokenIDs,
            speculativeStats: finalPass.speculativeStats,
            encoderCoreMs: encoded.encoderCoreMs,
            crossKVMs: encoded.crossKVMs,
            sotDetectMs: finalPass.sotDetectMs,
            prefillMs: finalPass.prefillMs,
            prefillChunks: finalPass.prefillChunks,
            promptTokens: finalPass.promptTokens,
            decodeLoopMs: finalPass.decodeLoopMs,
            echoGuardRedecodeMs: finalPass.echoGuardRedecodeMs,
            usedPreEncode: usedPreEncode,
            preEncodeMelMs: preEncodeMelMs,
            preEncodeEncoderMs: preEncodeEncoderMs,
            encoderWeightsMB: encoderWeightsMB + crossKVWeightsMB,
            decoderWeightsMB: decoderWeightsMB,
            crossKVActivationMB: crossKVActivationMB
        )
    }
}

/// Synchronous lock-protected Pure-ANE CoreML runner executing:
/// `MelSpectrogram.mlmodelc` -> `AudioEncoder.mlmodelc` -> KV-cached `TextDecoder.mlmodelc`
/// identically for BOTH 4-layer Whisper Large v3 Turbo and 32-layer Whisper Large v3 Full.
private final class WhisperCoreMLANEEngine: WhisperANERunnerProtocol, @unchecked Sendable {
    private static let chunkSamples: Int = 480_000 // 30s @ 16 kHz

    private let melModel: MLModel
    private let encoderModel: MLModel
    private let decoderModel: MLModel
    private let tokenizer: WhisperBPETokenizer
    private let kvDim: Int
    private let kvMaxLen: Int
    private let vocabSize: Int

    private let audioArr: MLMultiArray
    private let inputIDsArr: MLMultiArray
    private let cacheLenArr: MLMultiArray
    private let keyCacheArr: MLMultiArray
    private let valueCacheArr: MLMultiArray
    private let kvUpdateMaskArr: MLMultiArray
    private let paddingMaskArr: MLMultiArray
    private var logitsScratch: [Float]
    private var biasedLogitsScratch: [Float]
    private let lock = NSLock()

    init(configuration: WhisperCoreMLANEConfiguration) throws {
        guard configuration.hasRequiredArtifacts else {
            throw WhisperCoreMLANEError.missingArtifacts(configuration.modelDirectory)
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine

        self.melModel = try MLModel(contentsOf: configuration.melModelURL, configuration: cfg)
        self.encoderModel = try MLModel(contentsOf: configuration.encoderModelURL, configuration: cfg)
        self.decoderModel = try MLModel(contentsOf: configuration.decoderModelURL, configuration: cfg)
        self.tokenizer = try WhisperBPETokenizer(
            tokenizerURL: configuration.tokenizerURL,
            generationConfigURL: FileManager.default.fileExists(atPath: configuration.generationConfigURL.path)
                ? configuration.generationConfigURL
                : nil
        )

        guard let kcConstraint = decoderModel.modelDescription.inputDescriptionsByName["key_cache"]?.multiArrayConstraint,
              kcConstraint.shape.count == 4
        else {
            throw WhisperCoreMLANEError.inferenceFailed("Unexpected key_cache shape in TextDecoder.mlmodelc")
        }
        let resolvedKVDim = kcConstraint.shape[1].intValue
        let resolvedKVMaxLen = kcConstraint.shape[3].intValue
        let resolvedVocab = decoderModel.modelDescription.outputDescriptionsByName["logits"]?
            .multiArrayConstraint?.shape.last?.intValue ?? WhisperBPETokenizer.vocabSize

        self.kvDim = resolvedKVDim
        self.kvMaxLen = resolvedKVMaxLen
        self.vocabSize = resolvedVocab

        self.audioArr = try MLMultiArray(shape: [NSNumber(value: Self.chunkSamples)], dataType: .float16)
        self.inputIDsArr = try MLMultiArray(shape: [1], dataType: .int32)
        self.cacheLenArr = try MLMultiArray(shape: [1], dataType: .int32)
        self.keyCacheArr = try MLMultiArray(shape: [1, NSNumber(value: resolvedKVDim), 1, NSNumber(value: resolvedKVMaxLen)], dataType: .float16)
        self.valueCacheArr = try MLMultiArray(shape: [1, NSNumber(value: resolvedKVDim), 1, NSNumber(value: resolvedKVMaxLen)], dataType: .float16)
        self.kvUpdateMaskArr = try MLMultiArray(shape: [1, NSNumber(value: resolvedKVMaxLen)], dataType: .float16)
        self.paddingMaskArr = try MLMultiArray(shape: [1, NSNumber(value: resolvedKVMaxLen)], dataType: .float16)
        self.logitsScratch = [Float](repeating: 0, count: resolvedVocab)
        self.biasedLogitsScratch = [Float](repeating: 0, count: resolvedVocab)
    }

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
        defer { lock.unlock() }

        guard !samples.isEmpty else {
            throw WhisperCoreMLANEError.emptyAudio
        }
        let tTotal0 = CFAbsoluteTimeGetCurrent()
        let durationSec = Double(samples.count) / 16_000.0

        // 1. Pre-encoder silence gate (saves 100% ANE compute and prevents silence hallucinations).
        guard WhisperHallucinationGuard.hasSpeechEnergy(
            samples: samples,
            minPeakAmplitude: configuration.minSpeechPeakAmplitude,
            minRMS: configuration.minSpeechRMS
        ) else {
            return WhisperANETranscriptionResult(
                text: "",
                variant: configuration.variant,
                detectedLanguage: configuration.language,
                audioDurationSeconds: durationSec,
                melMs: 0,
                encoderMs: 0,
                decodeMs: 0,
                totalMs: (CFAbsoluteTimeGetCurrent() - tTotal0) * 1000.0,
                generatedTokenCount: 0,
                noSpeechProb: 1.0,
                firstTokenLogProb: 0,
                minTokenLogProb: 0,
                avgLogProb: 0,
                compressionRatio: 1.0,
                suppressedAsSilenceOrHallucination: true,
                suppressionReason: "pre_encoder_silence_energy_gate",
                usedBeamRescore: false
            )
        }

        // Apply speech-aware active-RMS normalization for quiet off-axis microphones without boosting silence.
        let effectiveSamples = AudioSignalProcessor.normalizeSpeechForASR(samples)
        let trie = decodingOptions.trieBiasTerms.isEmpty
            ? nil
            : WhisperHotwordBiasTrie(terms: decodingOptions.trieBiasTerms, tokenizer: tokenizer)

        // Split long utterances (>30s) into 30s chunks cleanly.
        var chunkTexts: [String] = []
        var suppressedChunkTexts: [String] = []
        var totalMelMs = 0.0
        var totalEncMs = 0.0
        var totalDecMs = 0.0
        var totalGenTokens = 0
        var lastDetectedLang = configuration.language
        var maxNoSpeech: Float = 0
        var maxStep0EOS: Float = 0
        var minLangConf: Float = 1.0
        var minFirstTokLP: Float = 0
        var minTokenLP: Float = 0
        var minAvgLogProb: Float = 0
        var maxCompRatio = 1.0
        var suppressedAll = true
        var anyBeamRescore = false
        var lastSuppression: String?

        var offset = 0
        while offset < effectiveSamples.count {
            let end = min(effectiveSamples.count, offset + Self.chunkSamples)
            let slice = Array(effectiveSamples[offset..<end])
            let chunkRes = try transcribeSingleChunkLocked(
                samples: slice,
                configuration: configuration,
                decodingOptions: decodingOptions,
                trie: trie
            )
            totalMelMs += chunkRes.melMs
            totalEncMs += chunkRes.encoderMs
            totalDecMs += chunkRes.decodeMs
            totalGenTokens += chunkRes.generatedTokenCount
            lastDetectedLang = chunkRes.detectedLanguage
            maxNoSpeech = max(maxNoSpeech, chunkRes.noSpeechProb)
            maxStep0EOS = max(maxStep0EOS, chunkRes.step0EOSProb)
            minLangConf = min(minLangConf, chunkRes.languageConfidence)
            if chunkRes.generatedTokenCount > 0 {
                minAvgLogProb = (minAvgLogProb == 0) ? chunkRes.avgLogProb : min(minAvgLogProb, chunkRes.avgLogProb)
                minFirstTokLP = (minFirstTokLP == 0) ? chunkRes.firstTokenLogProb : min(minFirstTokLP, chunkRes.firstTokenLogProb)
                minTokenLP = (minTokenLP == 0) ? chunkRes.minTokenLogProb : min(minTokenLP, chunkRes.minTokenLogProb)
            }
            maxCompRatio = max(maxCompRatio, chunkRes.compressionRatio)
            anyBeamRescore = anyBeamRescore || chunkRes.usedBeamRescore
            if !chunkRes.suppressedAsSilenceOrHallucination && !chunkRes.text.isEmpty {
                chunkTexts.append(chunkRes.text)
                suppressedAll = false
            } else {
                lastSuppression = chunkRes.suppressionReason
                if let dropped = chunkRes.suppressedText, !dropped.isEmpty {
                    suppressedChunkTexts.append(dropped)
                }
            }
            offset = end
        }

        let joined = chunkTexts.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        return WhisperANETranscriptionResult(
            text: joined,
            variant: configuration.variant,
            detectedLanguage: lastDetectedLang,
            audioDurationSeconds: durationSec,
            melMs: totalMelMs,
            encoderMs: totalEncMs,
            decodeMs: totalDecMs,
            totalMs: (CFAbsoluteTimeGetCurrent() - tTotal0) * 1000.0,
            generatedTokenCount: totalGenTokens,
            noSpeechProb: maxNoSpeech,
            step0EOSProb: maxStep0EOS,
            languageConfidence: minLangConf,
            firstTokenLogProb: minFirstTokLP,
            minTokenLogProb: minTokenLP,
            avgLogProb: minAvgLogProb,
            compressionRatio: maxCompRatio,
            suppressedAsSilenceOrHallucination: suppressedAll,
            suppressionReason: suppressedAll ? lastSuppression : nil,
            suppressedText: (suppressedAll && !suppressedChunkTexts.isEmpty) ? suppressedChunkTexts.joined(separator: " ") : nil,
            usedBeamRescore: anyBeamRescore
        )
    }

    private struct DecodedPassOutput {
        let rawText: String
        let detectedLanguage: String
        let generatedTokenCount: Int
        let generatedTokenIDs: [Int]
        let noSpeechProb: Float
        let step0EOSProb: Float
        let languageConfidence: Float
        let firstTokenLogProb: Float
        let minTokenLogProb: Float
        let avgLogProb: Float
        let compressionRatio: Double
        let hitLoopCutoff: Bool
        let suppressionReason: String?
        let decodeMs: Double
        let sotDetectMs: Double
        let prefillMs: Double
        let prefillChunks: Int
        let promptTokens: Int
        let decodeLoopMs: Double
        let echoGuardRedecodeMs: Double
        let usedBeamRescore: Bool
        let speculativeStats: WhisperSpeculativeDecodeStats?

        init(
            rawText: String,
            detectedLanguage: String,
            generatedTokenCount: Int,
            generatedTokenIDs: [Int],
            noSpeechProb: Float,
            step0EOSProb: Float = 0.0,
            languageConfidence: Float,
            firstTokenLogProb: Float,
            minTokenLogProb: Float,
            avgLogProb: Float,
            compressionRatio: Double,
            hitLoopCutoff: Bool,
            suppressionReason: String?,
            decodeMs: Double,
            sotDetectMs: Double = 0.0,
            prefillMs: Double = 0.0,
            prefillChunks: Int = 0,
            promptTokens: Int = 0,
            decodeLoopMs: Double = 0.0,
            echoGuardRedecodeMs: Double = 0.0,
            usedBeamRescore: Bool,
            speculativeStats: WhisperSpeculativeDecodeStats?
        ) {
            self.rawText = rawText
            self.detectedLanguage = detectedLanguage
            self.generatedTokenCount = generatedTokenCount
            self.generatedTokenIDs = generatedTokenIDs
            self.noSpeechProb = noSpeechProb
            self.step0EOSProb = step0EOSProb
            self.languageConfidence = languageConfidence
            self.firstTokenLogProb = firstTokenLogProb
            self.minTokenLogProb = minTokenLogProb
            self.avgLogProb = avgLogProb
            self.compressionRatio = compressionRatio
            self.hitLoopCutoff = hitLoopCutoff
            self.suppressionReason = suppressionReason
            self.decodeMs = decodeMs
            self.sotDetectMs = sotDetectMs
            self.prefillMs = prefillMs
            self.prefillChunks = prefillChunks
            self.promptTokens = promptTokens
            self.decodeLoopMs = decodeLoopMs
            self.echoGuardRedecodeMs = echoGuardRedecodeMs
            self.usedBeamRescore = usedBeamRescore
            self.speculativeStats = speculativeStats
        }
    }

    private struct V1BeamHypothesis {
        var slot: Int
        var tokens: [Int]
        var activeTrieNodes: [Int]
        var biasedScore: Float
        var rawLogProbSum: Double
        var firstTokenLogProb: Float
        var minTokenLogProb: Float
        var finished: Bool
        var hitLoopCutoff: Bool
        var lastRawLogits: [Float]
    }

    private func transcribeSingleChunkLocked(
        samples: [Float],
        configuration: WhisperCoreMLANEConfiguration,
        decodingOptions: WhisperDecodingOptions,
        trie: WhisperHotwordBiasTrie?
    ) throws -> WhisperANETranscriptionResult {
        let tChunk0 = CFAbsoluteTimeGetCurrent()
        let durationSec = Double(samples.count) / 16_000.0

        // 1. Copy 16 kHz PCM into FP16 [480000] buffer (zero-padded to 30s) and run MelSpectrogram on ANE.
        let tMel0 = CFAbsoluteTimeGetCurrent()
        let audioPtr = audioArr.dataPointer.assumingMemoryBound(to: Float16.self)
        let copyCount = min(samples.count, Self.chunkSamples)
        for i in 0..<copyCount {
            audioPtr[i] = Float16(samples[i])
        }
        if copyCount < Self.chunkSamples {
            memset(audioPtr.advanced(by: copyCount), 0, (Self.chunkSamples - copyCount) * MemoryLayout<Float16>.stride)
        }
        let melOut = try melModel.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "audio": MLFeatureValue(multiArray: audioArr),
        ]))
        guard let melFeatures = melOut.featureValue(for: "melspectrogram_features")?.multiArrayValue else {
            throw WhisperCoreMLANEError.inferenceFailed("MelSpectrogram.mlmodelc missing melspectrogram_features")
        }
        let melMs = (CFAbsoluteTimeGetCurrent() - tMel0) * 1000.0

        // 2. Run AudioEncoder on ANE (ONE pass per chunk, reused on any empty-context verification!).
        let tEnc0 = CFAbsoluteTimeGetCurrent()
        let encOut = try encoderModel.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "melspectrogram_features": MLFeatureValue(multiArray: melFeatures),
        ]))
        guard let encoderEmbeds = encOut.featureValue(for: "encoder_output_embeds")?.multiArrayValue else {
            throw WhisperCoreMLANEError.inferenceFailed("AudioEncoder.mlmodelc missing encoder_output_embeds")
        }
        let encMs = (CFAbsoluteTimeGetCurrent() - tEnc0) * 1000.0

        let activeTrie: WhisperHotwordBiasTrie? = (trie?.isEmpty == false) ? trie : nil
        let effectiveV1PromptCap = min(
            decodingOptions.maxPromptTokensOverride ?? configuration.maxPromptTokens,
            max(0, kvMaxLen - 32)
        )
        let resolvedPrompt = WhisperBeamScoring.resolvePromptTextAndIDs(
            options: decodingOptions,
            tokenizer: tokenizer,
            maxTokens: effectiveV1PromptCap
        )

        func runDecoderPass(activeBeamSize: Int, promptTokenIDs: [Int]) throws -> DecodedPassOutput {
            // 3. Reset KV caches & masks.
            let tDec0 = CFAbsoluteTimeGetCurrent()
            memset(keyCacheArr.dataPointer, 0, keyCacheArr.count * MemoryLayout<Float16>.stride)
            memset(valueCacheArr.dataPointer, 0, valueCacheArr.count * MemoryLayout<Float16>.stride)
            memset(kvUpdateMaskArr.dataPointer, 0, kvUpdateMaskArr.count * MemoryLayout<Float16>.stride)

            let padPtr = paddingMaskArr.dataPointer.assumingMemoryBound(to: Float16.self)
            let negInf = Float16(-10000.0)
            for i in 0..<kvMaxLen {
                padPtr[i] = negInf
            }
            let updPtr = kvUpdateMaskArr.dataPointer.assumingMemoryBound(to: Float16.self)
            let kRowStride = keyCacheArr.strides[1].intValue
            let kColStride = keyCacheArr.strides[3].intValue
            let vRowStride = valueCacheArr.strides[1].intValue
            let vColStride = valueCacheArr.strides[3].intValue

            var prevUpdatePos = -1

            func decodeStep(
                tokenID: Int,
                position: Int,
                kCache: MLMultiArray,
                vCache: MLMultiArray
            ) throws -> MLMultiArray {
                guard position < kvMaxLen else {
                    throw WhisperCoreMLANEError.inferenceFailed("KV cache exceeded max length \(kvMaxLen)")
                }
                inputIDsArr.dataPointer.assumingMemoryBound(to: Int32.self)[0] = Int32(tokenID)
                cacheLenArr.dataPointer.assumingMemoryBound(to: Int32.self)[0] = Int32(position)

                if prevUpdatePos >= 0 {
                    updPtr[prevUpdatePos] = Float16(0.0)
                }
                updPtr[position] = Float16(1.0)
                padPtr[position] = Float16(0.0)
                prevUpdatePos = position

                let out = try decoderModel.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                    "input_ids": MLFeatureValue(multiArray: inputIDsArr),
                    "cache_length": MLFeatureValue(multiArray: cacheLenArr),
                    "encoder_output_embeds": MLFeatureValue(multiArray: encoderEmbeds),
                    "key_cache": MLFeatureValue(multiArray: kCache),
                    "value_cache": MLFeatureValue(multiArray: vCache),
                    "kv_cache_update_mask": MLFeatureValue(multiArray: kvUpdateMaskArr),
                    "decoder_key_padding_mask": MLFeatureValue(multiArray: paddingMaskArr),
                ]))

                guard let logitsArr = out.featureValue(for: "logits")?.multiArrayValue,
                      let kUpdArr = out.featureValue(for: "key_cache_updates")?.multiArrayValue,
                      let vUpdArr = out.featureValue(for: "value_cache_updates")?.multiArrayValue
                else {
                    throw WhisperCoreMLANEError.inferenceFailed("TextDecoder.mlmodelc missing logits or KV updates")
                }

                let kCachePtr = kCache.dataPointer.assumingMemoryBound(to: Float16.self)
                let vCachePtr = vCache.dataPointer.assumingMemoryBound(to: Float16.self)
                let kUpdPtr = kUpdArr.dataPointer.assumingMemoryBound(to: Float16.self)
                let vUpdPtr = vUpdArr.dataPointer.assumingMemoryBound(to: Float16.self)
                let kUpdStride = kUpdArr.strides[1].intValue
                let vUpdStride = vUpdArr.strides[1].intValue
                let colOffsetK = position * kColStride
                let colOffsetV = position * vColStride
                for c in 0..<kvDim {
                    kCachePtr[c * kRowStride + colOffsetK] = kUpdPtr[c * kUpdStride]
                    vCachePtr[c * vRowStride + colOffsetV] = vUpdPtr[c * vUpdStride]
                }

                return logitsArr
            }

            func convertLogitsToFloat(_ logitsArr: MLMultiArray, into dstArray: inout [Float]) {
                let srcPtr = logitsArr.dataPointer.assumingMemoryBound(to: Float16.self)
                let stride = logitsArr.strides.last?.intValue ?? 1
                if stride == 1 {
                    var srcBuf = vImage_Buffer(
                        data: UnsafeMutableRawPointer(mutating: srcPtr),
                        height: 1,
                        width: vImagePixelCount(vocabSize),
                        rowBytes: vocabSize * MemoryLayout<Float16>.stride
                    )
                    dstArray.withUnsafeMutableBufferPointer { dst in
                        var dstBuf = vImage_Buffer(
                            data: dst.baseAddress!,
                            height: 1,
                            width: vImagePixelCount(vocabSize),
                            rowBytes: vocabSize * MemoryLayout<Float>.stride
                        )
                        vImageConvert_Planar16FtoPlanarF(&srcBuf, &dstBuf, 0)
                    }
                } else {
                    for i in 0..<vocabSize {
                        dstArray[i] = Float(srcPtr[i * stride])
                    }
                }
            }

            var cachePos = 0
            if !promptTokenIDs.isEmpty {
                _ = try decodeStep(tokenID: WhisperBPETokenizer.startOfPrevTokenID, position: cachePos, kCache: keyCacheArr, vCache: valueCacheArr)
                cachePos += 1
                for pid in promptTokenIDs {
                    _ = try decodeStep(tokenID: pid, position: cachePos, kCache: keyCacheArr, vCache: valueCacheArr)
                    cachePos += 1
                }
            }

            // 4. `<|startoftranscript|>` + language detection + `<|transcribe|>` + `<|notimestamps|>`.
            let sotLogits = try decodeStep(tokenID: WhisperBPETokenizer.sotTokenID, position: cachePos, kCache: keyCacheArr, vCache: valueCacheArr)
            cachePos += 1
            convertLogitsToFloat(sotLogits, into: &logitsScratch)

            let sotNoSpeechProb = Self.softmaxProbability(at: WhisperBPETokenizer.noSpeechTokenID, logits: logitsScratch)
            let (detectedLangID, langConfidence) = WhisperHallucinationGuard.detectLanguageAndConfidence(
                fromSOTLogits: logitsScratch
            )
            let langTokenID: Int
            let detectedLangCode: String
            if let explicitID = tokenizer.resolveLanguageTokenID(configuration.language) {
                langTokenID = explicitID
                detectedLangCode = tokenizer.idToLanguageCode[explicitID] ?? configuration.language
            } else {
                langTokenID = detectedLangID
                detectedLangCode = tokenizer.idToLanguageCode[detectedLangID] ?? "en"
            }

            if sotNoSpeechProb >= 0.85 {
                return DecodedPassOutput(
                    rawText: "",
                    detectedLanguage: detectedLangCode,
                    generatedTokenCount: 0,
                    generatedTokenIDs: [],
                    noSpeechProb: sotNoSpeechProb,
                    languageConfidence: langConfidence,
                    firstTokenLogProb: 0,
                    minTokenLogProb: 0,
                    avgLogProb: 0,
                    compressionRatio: 1.0,
                    hitLoopCutoff: false,
                    suppressionReason: String(format: "sot_no_speech_fast_exit(%.2f)", sotNoSpeechProb),
                    decodeMs: (CFAbsoluteTimeGetCurrent() - tDec0) * 1000.0,
                    usedBeamRescore: false,
                    speculativeStats: nil
                )
            }

            _ = try decodeStep(tokenID: langTokenID, position: cachePos, kCache: keyCacheArr, vCache: valueCacheArr)
            cachePos += 1
            let transcribeLogits = try decodeStep(tokenID: WhisperBPETokenizer.transcribeTokenID, position: cachePos, kCache: keyCacheArr, vCache: valueCacheArr)
            cachePos += 1
            convertLogitsToFloat(transcribeLogits, into: &logitsScratch)
            let postTranscribeNoSpeechProb = Self.softmaxProbability(at: WhisperBPETokenizer.noSpeechTokenID, logits: logitsScratch)
            let noSpeechProb = max(sotNoSpeechProb, postTranscribeNoSpeechProb)

            if noSpeechProb >= 0.85 {
                return DecodedPassOutput(
                    rawText: "",
                    detectedLanguage: detectedLangCode,
                    generatedTokenCount: 0,
                    generatedTokenIDs: [],
                    noSpeechProb: noSpeechProb,
                    languageConfidence: langConfidence,
                    firstTokenLogProb: 0,
                    minTokenLogProb: 0,
                    avgLogProb: 0,
                    compressionRatio: 1.0,
                    hitLoopCutoff: false,
                    suppressionReason: String(format: "no_speech_fast_exit(%.2f)", noSpeechProb),
                    decodeMs: (CFAbsoluteTimeGetCurrent() - tDec0) * 1000.0,
                    usedBeamRescore: false,
                    speculativeStats: nil
                )
            }

            var stepLogits = try decodeStep(tokenID: WhisperBPETokenizer.noTimestampsTokenID, position: cachePos, kCache: keyCacheArr, vCache: valueCacheArr)
            cachePos += 1
            let decodeCap = min(configuration.maxTokens, max(1, kvMaxLen - cachePos - 1))

            if activeBeamSize <= 1 {
                var generatedIDs: [Int] = []
                var activeTrieNodes: [Int] = []
                var sumLogProb: Double = 0
                var firstTokLP: Float = 0
                var minTokLP: Float = 0
                var step0EOSProb: Float = 0
                var hitLoopCutoff = false

                for step in 0..<decodeCap {
                    convertLogitsToFloat(stepLogits, into: &logitsScratch)
                    let eosProb = WhisperBeamScoring.maskLogits(&logitsScratch, tokenizer: tokenizer, isFirstStep: step == 0, vocabSize: vocabSize)
                    if step == 0 { step0EOSProb = eosProb }
                    let (_, rawLSE) = WhisperBeamScoring.computeMaxAndLogSumExp(logitsScratch)

                    let nextTok: Int
                    if let trieRef = activeTrie {
                        biasedLogitsScratch = logitsScratch
                        _ = trieRef.applyBias(
                            to: &biasedLogitsScratch,
                            activeNodes: activeTrieNodes,
                            rootBias: decodingOptions.trieRootBias,
                            continuationBias: decodingOptions.trieContinuationBias,
                            rootMargin: decodingOptions.trieRootPlausibilityMargin,
                            continuationMargin: decodingOptions.trieContinuationPlausibilityMargin
                        )
                        (nextTok, _) = Self.argmaxWithLogProb(biasedLogitsScratch)
                    } else {
                        (nextTok, _) = Self.argmaxWithLogProb(logitsScratch)
                    }
                    let rawLogProb = nextTok < vocabSize && logitsScratch[nextTok].isFinite
                        ? (logitsScratch[nextTok] - rawLSE)
                        : -10.0

                    if nextTok == WhisperBPETokenizer.eosTokenID { break }
                    if step == 0 {
                        firstTokLP = rawLogProb
                        minTokLP = rawLogProb
                    } else if rawLogProb < minTokLP {
                        minTokLP = rawLogProb
                    }
                    generatedIDs.append(nextTok)
                    sumLogProb += Double(rawLogProb)
                    if let trieRef = activeTrie {
                        activeTrieNodes = trieRef.advance(activeNodes: activeTrieNodes, with: nextTok)
                    }
                    if WhisperHallucinationGuard.isRunawayTokenLoop(generatedIDs) {
                        hitLoopCutoff = true
                        break
                    }
                    if cachePos >= kvMaxLen { break }
                    stepLogits = try decodeStep(tokenID: nextTok, position: cachePos, kCache: keyCacheArr, vCache: valueCacheArr)
                    cachePos += 1
                }

                let decMs = (CFAbsoluteTimeGetCurrent() - tDec0) * 1000.0
                let decodedText = tokenizer.decode(generatedIDs).trimmingCharacters(in: .whitespacesAndNewlines)
                let avgLogProb = generatedIDs.isEmpty ? 0.0 : Float(sumLogProb / Double(generatedIDs.count))
                let compRatio = WhisperHallucinationGuard.compressionRatio(of: decodedText)

                let suppression = WhisperHallucinationGuard.suppressionReason(
                    text: decodedText,
                    noSpeechProb: noSpeechProb,
                    avgLogProb: avgLogProb,
                    compressionRatio: compRatio,
                    hitLoopCutoff: hitLoopCutoff,
                    noSpeechThreshold: configuration.noSpeechThreshold,
                    logProbThreshold: configuration.logProbThreshold,
                    compressionRatioThreshold: configuration.compressionRatioThreshold,
                    languageConfidence: langConfidence,
                    firstTokenLogProb: firstTokLP,
                    audioDurationSeconds: durationSec,
                    step0EOSProb: step0EOSProb
                )

                return DecodedPassOutput(
                    rawText: decodedText,
                    detectedLanguage: detectedLangCode,
                    generatedTokenCount: generatedIDs.count,
                    generatedTokenIDs: generatedIDs,
                    noSpeechProb: noSpeechProb,
                    step0EOSProb: step0EOSProb,
                    languageConfidence: langConfidence,
                    firstTokenLogProb: firstTokLP,
                    minTokenLogProb: minTokLP,
                    avgLogProb: avgLogProb,
                    compressionRatio: compRatio,
                    hitLoopCutoff: hitLoopCutoff,
                    suppressionReason: suppression,
                    decodeMs: decMs,
                    usedBeamRescore: false,
                    speculativeStats: nil
                )
            }

            // Beam search with cloned KV cache buffers
            var kPool: [MLMultiArray] = [keyCacheArr]
            var vPool: [MLMultiArray] = [valueCacheArr]
            for _ in 1..<activeBeamSize {
                let kc = try MLMultiArray(shape: [1, NSNumber(value: kvDim), 1, NSNumber(value: kvMaxLen)], dataType: .float16)
                let vc = try MLMultiArray(shape: [1, NSNumber(value: kvDim), 1, NSNumber(value: kvMaxLen)], dataType: .float16)
                kPool.append(kc)
                vPool.append(vc)
            }

            var initialRawLogits = [Float](repeating: 0, count: vocabSize)
            convertLogitsToFloat(stepLogits, into: &initialRawLogits)

            var beamStep0EOSProb: Float = 0
            var beams: [V1BeamHypothesis] = [
                V1BeamHypothesis(
                    slot: 0,
                    tokens: [],
                    activeTrieNodes: [],
                    biasedScore: 0.0,
                    rawLogProbSum: 0.0,
                    firstTokenLogProb: 0.0,
                    minTokenLogProb: 0.0,
                    finished: false,
                    hitLoopCutoff: false,
                    lastRawLogits: initialRawLogits
                ),
            ]
            let expandK = activeBeamSize * 2
            var decodePos = cachePos

            for step in 0..<decodeCap {
                var candidates: [V1BeamHypothesis] = []
                candidates.reserveCapacity(beams.count * expandK)

                for beam in beams {
                    if beam.finished {
                        candidates.append(beam)
                        continue
                    }
                    logitsScratch = beam.lastRawLogits
                    let eosProb = WhisperBeamScoring.maskLogits(&logitsScratch, tokenizer: tokenizer, isFirstStep: step == 0, vocabSize: vocabSize)
                    if step == 0 { beamStep0EOSProb = eosProb }
                    let (rawMax, rawLSE) = WhisperBeamScoring.computeMaxAndLogSumExp(logitsScratch)

                    let topCands: [(token: Int, logProb: Float)]
                    if let trieRef = activeTrie {
                        biasedLogitsScratch = logitsScratch
                        _ = trieRef.applyBias(
                            to: &biasedLogitsScratch,
                            activeNodes: beam.activeTrieNodes,
                            rootBias: decodingOptions.trieRootBias,
                            continuationBias: decodingOptions.trieContinuationBias,
                            rootMargin: decodingOptions.trieRootPlausibilityMargin,
                            continuationMargin: decodingOptions.trieContinuationPlausibilityMargin
                        )
                        let (bMax, bLSE) = WhisperBeamScoring.computeMaxAndLogSumExp(biasedLogitsScratch)
                        topCands = WhisperBeamScoring.topKCandidates(logits: biasedLogitsScratch, maxVal: bMax, logSumExp: bLSE, k: expandK)
                    } else {
                        topCands = WhisperBeamScoring.topKCandidates(logits: logitsScratch, maxVal: rawMax, logSumExp: rawLSE, k: expandK)
                    }

                    for cand in topCands {
                        let tok = cand.token
                        let biasedLP = cand.logProb
                        let rawLP = tok < vocabSize && logitsScratch[tok].isFinite
                            ? (logitsScratch[tok] - rawLSE)
                            : -10.0

                        if tok == WhisperBPETokenizer.eosTokenID {
                            candidates.append(V1BeamHypothesis(
                                slot: beam.slot,
                                tokens: beam.tokens,
                                activeTrieNodes: beam.activeTrieNodes,
                                biasedScore: beam.biasedScore + biasedLP,
                                rawLogProbSum: beam.rawLogProbSum,
                                firstTokenLogProb: beam.firstTokenLogProb,
                                minTokenLogProb: beam.minTokenLogProb,
                                finished: true,
                                hitLoopCutoff: beam.hitLoopCutoff,
                                lastRawLogits: []
                            ))
                        } else {
                            var newTokens = beam.tokens
                            newTokens.append(tok)
                            let hitLoop = WhisperHallucinationGuard.isRunawayTokenLoop(newTokens)
                            let newFirst = (step == 0) ? rawLP : beam.firstTokenLogProb
                            let newMin = (step == 0) ? rawLP : min(beam.minTokenLogProb, rawLP)
                            let newNodes = activeTrie?.advance(activeNodes: beam.activeTrieNodes, with: tok) ?? []
                            candidates.append(V1BeamHypothesis(
                                slot: beam.slot,
                                tokens: newTokens,
                                activeTrieNodes: newNodes,
                                biasedScore: beam.biasedScore + biasedLP,
                                rawLogProbSum: beam.rawLogProbSum + Double(rawLP),
                                firstTokenLogProb: newFirst,
                                minTokenLogProb: newMin,
                                finished: hitLoop,
                                hitLoopCutoff: hitLoop,
                                lastRawLogits: []
                            ))
                        }
                    }
                }

                candidates.sort { lhs, rhs in
                    WhisperBeamScoring.lengthNormalizedScore(
                        score: lhs.biasedScore,
                        tokenCount: max(1, lhs.tokens.count),
                        lengthPenalty: decodingOptions.lengthPenalty
                    ) > WhisperBeamScoring.lengthNormalizedScore(
                        score: rhs.biasedScore,
                        tokenCount: max(1, rhs.tokens.count),
                        lengthPenalty: decodingOptions.lengthPenalty
                    )
                }

                var survivors = Array(candidates.prefix(activeBeamSize))
                if survivors.allSatisfy(\.finished) || decodePos >= kvMaxLen {
                    beams = survivors
                    break
                }

                var slotUsed = [Bool](repeating: false, count: activeBeamSize)
                var reusedParent = [Bool](repeating: false, count: activeBeamSize)
                var pendingCopies: [(src: Int, survivorIndex: Int)] = []

                for i in 0..<survivors.count where !survivors[i].finished {
                    let parentSlot = survivors[i].slot
                    if !reusedParent[parentSlot] {
                        reusedParent[parentSlot] = true
                        slotUsed[parentSlot] = true
                    } else {
                        pendingCopies.append((src: parentSlot, survivorIndex: i))
                    }
                }

                var freeSlots: [Int] = (0..<activeBeamSize).filter { !slotUsed[$0] }
                for item in pendingCopies {
                    guard let dstSlot = freeSlots.popLast() else { break }
                    WhisperBeamScoring.copyFloat16Array(from: kPool[item.src], to: kPool[dstSlot])
                    WhisperBeamScoring.copyFloat16Array(from: vPool[item.src], to: vPool[dstSlot])
                    survivors[item.survivorIndex].slot = dstSlot
                    slotUsed[dstSlot] = true
                }

                for i in 0..<survivors.count where !survivors[i].finished {
                    let lastTok = survivors[i].tokens[survivors[i].tokens.count - 1]
                    let logitsArr = try decodeStep(
                        tokenID: lastTok,
                        position: decodePos,
                        kCache: kPool[survivors[i].slot],
                        vCache: vPool[survivors[i].slot]
                    )
                    var snap = [Float](repeating: 0, count: vocabSize)
                    convertLogitsToFloat(logitsArr, into: &snap)
                    survivors[i].lastRawLogits = snap
                }
                decodePos += 1
                beams = survivors
            }

            let finishedClean = beams.filter { $0.finished && !$0.hitLoopCutoff }
            let pool = finishedClean.isEmpty ? beams : finishedClean
            let winner = pool.max { lhs, rhs in
                WhisperBeamScoring.lengthNormalizedScore(
                    score: lhs.biasedScore,
                    tokenCount: max(1, lhs.tokens.count),
                    lengthPenalty: decodingOptions.lengthPenalty
                ) < WhisperBeamScoring.lengthNormalizedScore(
                    score: rhs.biasedScore,
                    tokenCount: max(1, rhs.tokens.count),
                    lengthPenalty: decodingOptions.lengthPenalty
                )
            } ?? beams[0]

            let decMs = (CFAbsoluteTimeGetCurrent() - tDec0) * 1000.0
            let decodedText = tokenizer.decode(winner.tokens).trimmingCharacters(in: .whitespacesAndNewlines)
            let avgLogProb = winner.tokens.isEmpty ? 0.0 : Float(winner.rawLogProbSum / Double(winner.tokens.count))
            let compRatio = WhisperHallucinationGuard.compressionRatio(of: decodedText)

            let suppression = WhisperHallucinationGuard.suppressionReason(
                text: decodedText,
                noSpeechProb: noSpeechProb,
                avgLogProb: avgLogProb,
                compressionRatio: compRatio,
                hitLoopCutoff: winner.hitLoopCutoff,
                noSpeechThreshold: configuration.noSpeechThreshold,
                logProbThreshold: configuration.logProbThreshold,
                compressionRatioThreshold: configuration.compressionRatioThreshold,
                languageConfidence: langConfidence,
                firstTokenLogProb: winner.firstTokenLogProb,
                audioDurationSeconds: durationSec,
                step0EOSProb: beamStep0EOSProb
            )

            return DecodedPassOutput(
                rawText: decodedText,
                detectedLanguage: detectedLangCode,
                generatedTokenCount: winner.tokens.count,
                generatedTokenIDs: winner.tokens,
                noSpeechProb: noSpeechProb,
                step0EOSProb: beamStep0EOSProb,
                languageConfidence: langConfidence,
                firstTokenLogProb: winner.firstTokenLogProb,
                minTokenLogProb: winner.minTokenLogProb,
                avgLogProb: avgLogProb,
                compressionRatio: compRatio,
                hitLoopCutoff: winner.hitLoopCutoff,
                suppressionReason: suppression,
                decodeMs: decMs,
                usedBeamRescore: true,
                speculativeStats: nil
            )
        }

        func runPassWithEchoGuard(activeBeamSize: Int) throws -> DecodedPassOutput {
            let firstPass = try runDecoderPass(activeBeamSize: activeBeamSize, promptTokenIDs: resolvedPrompt.tokenIDs)
            if decodingOptions.enablePromptEchoGuard,
               !resolvedPrompt.tokenIDs.isEmpty,
               firstPass.suppressionReason == nil,
               WhisperHallucinationGuard.isLikelyPromptEcho(transcript: firstPass.rawText, promptText: resolvedPrompt.text)
            {
                let retryPass = try runDecoderPass(activeBeamSize: activeBeamSize, promptTokenIDs: [])
                return DecodedPassOutput(
                    rawText: retryPass.rawText,
                    detectedLanguage: retryPass.detectedLanguage,
                    generatedTokenCount: retryPass.generatedTokenCount,
                    generatedTokenIDs: retryPass.generatedTokenIDs,
                    noSpeechProb: retryPass.noSpeechProb,
                    step0EOSProb: retryPass.step0EOSProb,
                    languageConfidence: retryPass.languageConfidence,
                    firstTokenLogProb: retryPass.firstTokenLogProb,
                    minTokenLogProb: retryPass.minTokenLogProb,
                    avgLogProb: retryPass.avgLogProb,
                    compressionRatio: retryPass.compressionRatio,
                    hitLoopCutoff: retryPass.hitLoopCutoff,
                    suppressionReason: retryPass.suppressionReason,
                    decodeMs: firstPass.decodeMs + retryPass.decodeMs,
                    sotDetectMs: firstPass.sotDetectMs + retryPass.sotDetectMs,
                    prefillMs: firstPass.prefillMs + retryPass.prefillMs,
                    prefillChunks: firstPass.prefillChunks + retryPass.prefillChunks,
                    promptTokens: firstPass.promptTokens,
                    decodeLoopMs: firstPass.decodeLoopMs + retryPass.decodeLoopMs,
                    echoGuardRedecodeMs: retryPass.decodeMs,
                    usedBeamRescore: retryPass.usedBeamRescore,
                    speculativeStats: retryPass.speculativeStats
                )
            }
            return firstPass
        }

        let finalPass: DecodedPassOutput
        if decodingOptions.beamSize > 1, let confThreshold = decodingOptions.confidenceBeamThreshold {
            let greedyPass = try runPassWithEchoGuard(activeBeamSize: 1)
            if greedyPass.suppressionReason == nil && greedyPass.generatedTokenCount > 0 && greedyPass.minTokenLogProb < confThreshold {
                let beamPass = try runPassWithEchoGuard(activeBeamSize: decodingOptions.beamSize)
                finalPass = DecodedPassOutput(
                    rawText: beamPass.rawText,
                    detectedLanguage: beamPass.detectedLanguage,
                    generatedTokenCount: beamPass.generatedTokenCount,
                    generatedTokenIDs: beamPass.generatedTokenIDs,
                    noSpeechProb: beamPass.noSpeechProb,
                    step0EOSProb: beamPass.step0EOSProb,
                    languageConfidence: beamPass.languageConfidence,
                    firstTokenLogProb: beamPass.firstTokenLogProb,
                    minTokenLogProb: beamPass.minTokenLogProb,
                    avgLogProb: beamPass.avgLogProb,
                    compressionRatio: beamPass.compressionRatio,
                    hitLoopCutoff: beamPass.hitLoopCutoff,
                    suppressionReason: beamPass.suppressionReason,
                    decodeMs: greedyPass.decodeMs + beamPass.decodeMs,
                    sotDetectMs: greedyPass.sotDetectMs + beamPass.sotDetectMs,
                    prefillMs: greedyPass.prefillMs + beamPass.prefillMs,
                    prefillChunks: greedyPass.prefillChunks + beamPass.prefillChunks,
                    promptTokens: beamPass.promptTokens,
                    decodeLoopMs: greedyPass.decodeLoopMs + beamPass.decodeLoopMs,
                    echoGuardRedecodeMs: greedyPass.echoGuardRedecodeMs + beamPass.echoGuardRedecodeMs,
                    usedBeamRescore: true,
                    speculativeStats: beamPass.speculativeStats
                )
            } else {
                finalPass = greedyPass
            }
        } else {
            finalPass = try runPassWithEchoGuard(activeBeamSize: decodingOptions.beamSize)
        }

        return WhisperANETranscriptionResult(
            text: finalPass.suppressionReason == nil ? finalPass.rawText : "",
            variant: configuration.variant,
            detectedLanguage: finalPass.detectedLanguage,
            audioDurationSeconds: durationSec,
            melMs: melMs,
            encoderMs: encMs,
            decodeMs: finalPass.decodeMs,
            totalMs: (CFAbsoluteTimeGetCurrent() - tChunk0) * 1000.0,
            generatedTokenCount: finalPass.generatedTokenCount,
            noSpeechProb: finalPass.noSpeechProb,
            step0EOSProb: finalPass.step0EOSProb,
            languageConfidence: finalPass.languageConfidence,
            firstTokenLogProb: finalPass.firstTokenLogProb,
            minTokenLogProb: finalPass.minTokenLogProb,
            avgLogProb: finalPass.avgLogProb,
            compressionRatio: finalPass.compressionRatio,
            suppressedAsSilenceOrHallucination: finalPass.suppressionReason != nil,
            suppressionReason: finalPass.suppressionReason,
            suppressedText: (finalPass.suppressionReason != nil && !finalPass.rawText.isEmpty) ? finalPass.rawText : nil,
            usedBeamRescore: finalPass.usedBeamRescore,
            generatedTokenIDs: finalPass.generatedTokenIDs,
            speculativeStats: finalPass.speculativeStats
        )
    }

    fileprivate static func softmaxProbability(at index: Int, logits: [Float]) -> Float {
        guard index >= 0 && index < logits.count else { return 0 }
        var maxVal: Float = -.greatestFiniteMagnitude
        var maxIdx: vDSP_Length = 0
        logits.withUnsafeBufferPointer { buf in
            vDSP_maxvi(buf.baseAddress!, 1, &maxVal, &maxIdx, vDSP_Length(buf.count))
        }
        guard maxVal.isFinite else { return 0 }
        var sumExp: Double = 0
        for v in logits where v.isFinite {
            sumExp += exp(Double(v - maxVal))
        }
        guard sumExp > 0 else { return 0 }
        return Float(exp(Double(logits[index] - maxVal)) / sumExp)
    }

    fileprivate static func argmaxWithLogProb(_ logits: [Float]) -> (token: Int, logProb: Float) {
        var maxVal: Float = -.greatestFiniteMagnitude
        var maxIdx: vDSP_Length = 0
        logits.withUnsafeBufferPointer { buf in
            vDSP_maxvi(buf.baseAddress!, 1, &maxVal, &maxIdx, vDSP_Length(buf.count))
        }
        guard maxVal.isFinite else { return (WhisperBPETokenizer.eosTokenID, -10.0) }
        var sumExp: Double = 0
        for v in logits where v > maxVal - 40.0 {
            sumExp += exp(Double(v - maxVal))
        }
        let lp = sumExp > 0 ? Float(-log(sumExp)) : -10.0
        return (Int(maxIdx), lp)
    }
}

// MARK: - Native Swift `SpeechInputBackend` Conformance

private struct PendingWhisperUtterance: Sendable {
    let epoch: UInt64
    let samples: [Float]
    let preEncodeTask: Task<PreEncodedWhisperChunk?, Never>?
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

internal final class WhisperAudioFrameSink: @unchecked Sendable {
    private let lock = NSLock()
    private let captureBuffer: LosslessAudioCaptureRingBuffer
    private var epoch: UInt64 = 0
    private var pendingVADControl: [Float]?
    private var continuation: AsyncStream<(epoch: UInt64, samples: [Float], vadControl: [Float]?)>.Continuation?

    init(captureBuffer: LosslessAudioCaptureRingBuffer) {
        self.captureBuffer = captureBuffer
    }

    func replace(
        epoch newEpoch: UInt64,
        continuation newContinuation: AsyncStream<(epoch: UInt64, samples: [Float], vadControl: [Float]?)>.Continuation?,
        resetCaptureBuffer: Bool
    ) {
        lock.lock()
        let old = continuation
        epoch = newEpoch
        continuation = newContinuation
        pendingVADControl = nil
        if resetCaptureBuffer {
            captureBuffer.reset()
        }
        lock.unlock()
        old?.finish()
    }

    func setPendingVADControl(_ samples: [Float]) {
        lock.lock()
        pendingVADControl = samples
        lock.unlock()
    }

    func appendAndYield(buffer: AVAudioPCMBuffer) {
        let samples = HysteresisVAD.extractMonoFloatSamples(from: buffer)
        lock.lock()
        let activeEpoch = epoch
        let activeCont = continuation
        let ctrl = pendingVADControl
        pendingVADControl = nil
        if activeCont != nil {
            captureBuffer.append(buffer: buffer)
        }
        lock.unlock()
        if let activeCont, !samples.isEmpty {
            let alignedCtrl = (ctrl?.count == samples.count) ? ctrl : nil
            activeCont.yield((epoch: activeEpoch, samples: samples, vadControl: alignedCtrl))
        }
    }
}

/// Canonical native Swift Pure-ANE Whisper Large v3 / Large v3 Turbo `SpeechInputBackend` (`0% GPU`).
/// - Supports 99 languages with automatic language detection (`SKYDIVE_STT_LANGUAGE=auto`) or explicit override.
/// - Biases technical acronyms & custom vocabulary natively via Whisper's `<|startofprev|>` prompt window.
/// - Enforces triple anti-hallucination guard (RMS silence gate + `<|nospeech|>` + `avg_logprob` + loop cutoff).
/// - Shares instant pre-warmed DirectHAL mic capture (~32 ms open) and strict focus-epoch isolation.
public actor WhisperCoreMLANEBackend: OfflineCapableSpeechInputBackend {
    public nonisolated let backendName: String
    public let configuration: WhisperCoreMLANEConfiguration

    public nonisolated var offlineModelID: String { configuration.variant.rawValue }
    public nonisolated var offlineModelFamily: String { "whisper" }
    public nonisolated var offlineDisplayName: String { configuration.variant.displayName(computePreference: configuration.computePreference) }
    public nonisolated var isOfflineTranscriptionAvailable: Bool { configuration.hasRequiredArtifacts }

    private let captureBuffer: LosslessAudioCaptureRingBuffer
    private let frameSink: WhisperAudioFrameSink
    private var voiceCapture: VoiceProcessingAudioCapture?
    private var reusableCapture: VoiceProcessingAudioCapture?
    private var activeCaptureMode: SpeechCaptureMode = .continuousVAD
    private var activeEventHandler: (@Sendable (SpeechInputEvent) -> Void)?
    private var sessionEpoch: UInt64 = 0
    private var vad = HysteresisVAD.makeLiveDictationVAD(maxUtteranceSeconds: 28.0)
    private var manualRecorder = ManualUtteranceRecorder(silencePeakFloor: 0.0015, maxDurationSeconds: 60.0)
    private var manualVADControlSamples: [Float] = []
    private var lastSpeechActive = false
    private var sessionIngestedSamples: Int = 0
    private var sessionPeakRMS: Float = 0
    private var sessionRejectedSegments: Int = 0

    private var loadedEngine: (any WhisperANERunnerProtocol)?
    private var hasEverLoadedEngine: Bool = false
    private var utterancePerfQueue: [STTUtterancePerfSnapshot] = []
    private var activeInitialContextPrompt: String?
    private var activeKeyTerms: [String] = []
    private var speculativePreEncodeTask: Task<PreEncodedWhisperChunk?, Never>?
    private var speculativePreEncodeEpoch: UInt64 = 0
    private var warmUpTask: Task<any WhisperANERunnerProtocol, Error>?
    private var audioConsumerTask: Task<Void, Never>?
    private var transcriptionContinuation: AsyncStream<PendingWhisperUtterance>.Continuation?
    private var transcriptionWorkerTask: Task<Void, Never>?

    public init(
        configuration: WhisperCoreMLANEConfiguration,
        memoryPolicy: SkydiveMemoryPolicy = .default
    ) {
        self.configuration = configuration
        self.backendName = configuration.variant.displayName(computePreference: configuration.computePreference)
        let ring = LosslessAudioCaptureRingBuffer(
            maxDurationSeconds: memoryPolicy.audioRingBufferMaxSeconds,
            maxQueuedUtterances: memoryPolicy.audioRingBufferMaxQueuedUtterances
        )
        self.captureBuffer = ring
        self.frameSink = WhisperAudioFrameSink(captureBuffer: ring)
    }

    internal init(
        configuration: WhisperCoreMLANEConfiguration,
        preloadedEngine: any WhisperANERunnerProtocol
    ) {
        self.configuration = configuration
        self.backendName = configuration.variant.displayName(computePreference: configuration.computePreference)
        let ring = LosslessAudioCaptureRingBuffer(maxDurationSeconds: 60.0, maxQueuedUtterances: 8)
        self.captureBuffer = ring
        self.frameSink = WhisperAudioFrameSink(captureBuffer: ring)
        self.loadedEngine = preloadedEngine
    }

    public static func checkStaticStatus(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        defaultComputePreference: WhisperComputePreference = .pureANE,
        memoryPolicy: SkydiveMemoryPolicy = .default
    ) -> SpeechBackendStatus? {
        guard let cfg = WhisperCoreMLANEConfiguration.fromEnvironment(
            environment,
            defaultComputePreference: defaultComputePreference,
            memoryPolicy: memoryPolicy
        ), cfg.hasRequiredArtifacts
        else {
            return nil
        }
        return SpeechBackendStatus(
            name: cfg.variant.displayName(computePreference: cfg.computePreference),
            isAvailable: true,
            isLocal: true,
            detail: "CoreML V2 MelSpectrogram + AudioEncoder + TextDecoder (\(cfg.computePreference.displayTag), lang=\(cfg.language), anti-hallucination guard)"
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

    @discardableResult
    private func ensureWarmUpTask() -> Task<any WhisperANERunnerProtocol, Error> {
        if let existing = loadedEngine {
            return Task { existing }
        }
        if let inFlight = warmUpTask {
            return inFlight
        }
        let cfg = self.configuration
        let isReload = hasEverLoadedEngine
        let task = Task.detached(priority: .userInitiated) { () throws -> any WhisperANERunnerProtocol in
            if cfg.hasV2ComputeBoundArtifacts {
                return try WhisperCoreMLANEV2Engine(configuration: cfg, wasReload: isReload)
            }
            if cfg.allowLegacyV1 && cfg.hasLegacyV1Artifacts {
                return try WhisperCoreMLANEEngine(configuration: cfg)
            }
            throw WhisperCoreMLANEError.missingArtifacts(cfg.modelDirectory)
        }
        warmUpTask = task
        return task
    }

    private func waitForLoadedEngine() async throws -> any WhisperANERunnerProtocol {
        if let existing = loadedEngine {
            return existing
        }
        let task = ensureWarmUpTask()
        do {
            let engine = try await task.value
            loadedEngine = engine
            hasEverLoadedEngine = true
            warmUpTask = nil
            return engine
        } catch {
            warmUpTask = nil
            throw error
        }
    }

    public func warmUp() async throws {
        _ = try await waitForLoadedEngine()
    }

    public func unloadModels() async {
        warmUpTask?.cancel()
        warmUpTask = nil
        speculativePreEncodeTask?.cancel()
        speculativePreEncodeTask = nil
        loadedEngine = nil
    }

    public func prewarm() async {
        let capture = reusableCapture ?? VoiceProcessingAudioCapture()
        reusableCapture = capture
        async let audioPrime: Void = Task.detached(priority: .utility) {
            capture.prewarm(outputFormat: VoiceProcessingAudioCapture.targetFormat)
        }.value
        async let mlWarm: Void = { _ = try? await self.waitForLoadedEngine() }()
        _ = await (audioPrime, mlWarm)
    }

    public func refreshAudioStandby() async {
        let capture = reusableCapture ?? VoiceProcessingAudioCapture()
        reusableCapture = capture
        await Task.detached(priority: .utility) {
            capture.refreshStandbyCapture(outputFormat: VoiceProcessingAudioCapture.targetFormat)
        }.value
    }

    public func discardBufferedVoice() async {
        sessionEpoch &+= 1
        let newEpoch = sessionEpoch
        utterancePerfQueue.removeAll()
        vad.resetUtterancePreservingNoiseFloor()
        manualRecorder.reset()
        manualVADControlSamples.removeAll(keepingCapacity: true)
        sessionIngestedSamples = 0
        sessionPeakRMS = 0
        sessionRejectedSegments = 0
        utterancePerfQueue.removeAll()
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

    public func resetTranscriptionForFocusChange() async {
        activeInitialContextPrompt = nil
        activeKeyTerms = []
        await discardBufferedVoice()
    }

    public func updateInitialContextPrompt(_ contextPrompt: String?, keyTerms: [String]) async {
        let trimmed = contextPrompt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        activeInitialContextPrompt = trimmed.isEmpty ? nil : trimmed
        activeKeyTerms = keyTerms
    }

    // Internal test hooks for deterministic buffer/epoch verification without hardware mic I/O.
    internal func debugInspectBufferState() -> (
        epoch: UInt64,
        vadSpeaking: Bool,
        manualRecorderEmpty: Bool,
        hasLiveAudioSamples: Bool,
        hasCapturedWAV: Bool
    ) {
        (
            epoch: sessionEpoch,
            vadSpeaking: vad.isCurrentlySpeaking,
            manualRecorderEmpty: manualRecorder.isEmpty,
            hasLiveAudioSamples: captureBuffer.snapshotLiveMonoFloatSamples(clearLiveBuffer: false) != nil,
            hasCapturedWAV: captureBuffer.latestCapturedWAVData() != nil
        )
    }

    internal func debugIngestSyntheticAudio(
        samples: [Float],
        sampleRate: Double = VoiceProcessingAudioCapture.targetSampleRate,
        captureMode: SpeechCaptureMode,
        handler: @escaping @Sendable (SpeechInputEvent) -> Void
    ) {
        activeCaptureMode = captureMode
        activeEventHandler = handler
        captureBuffer.appendFloats(samples, sampleRate: sampleRate)
        ingestAudioSamples(samples, epoch: sessionEpoch, onEvent: handler)
    }

    internal func debugProcessPendingUtterance(
        samples: [Float],
        handler: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async {
        let job = PendingWhisperUtterance(
            epoch: sessionEpoch,
            samples: samples,
            preEncodeTask: nil,
            maxTrailingRMS: 0,
            trailingSafeForPreEncode: false,
            enqueuedAtUptime: CFAbsoluteTimeGetCurrent(),
            hangoverDurationMs: 0,
            completionReason: .flushed,
            vadFrames: 0,
            vadAvgFrameMs: 0,
            vadMaxFrameMs: 0,
            handler: handler
        )
        await processUtterance(job)
    }

    internal func debugNoiseFloorEstimate() -> Float {
        vad.currentNoiseFloorEstimate
    }

    internal func debugUseEnergyVAD() {
        vad = HysteresisVAD.makeContinuousDictationVAD(maxUtteranceSeconds: 28.0)
    }

    internal func debugUsesNeuralVAD() -> Bool {
        vad.usesNeuralVAD
    }

    /// Transcribes raw 16 kHz mono Float32 samples directly on ANE (`0% GPU`).
    public func transcribe(
        samples: [Float],
        decodingOptions: WhisperDecodingOptions = .default
    ) async throws -> WhisperANETranscriptionResult {
        try await transcribeWithHints(
            samples: samples,
            decodingOptions: decodingOptions,
            preEncoded: nil,
            draftSpeechTokens: []
        )
    }

    public func preEncode(samples: [Float]) async throws -> PreEncodedWhisperChunk? {
        guard !samples.isEmpty else { return nil }
        let engine = try await waitForLoadedEngine()
        return try await Task.detached(priority: .userInitiated) {
            try engine.preEncode(samples: samples)
        }.value
    }

    public func transcribeWithHints(
        samples: [Float],
        decodingOptions: WhisperDecodingOptions = .default,
        preEncoded: PreEncodedWhisperChunk? = nil,
        draftSpeechTokens: [Int] = []
    ) async throws -> WhisperANETranscriptionResult {
        guard !samples.isEmpty else {
            throw WhisperCoreMLANEError.emptyAudio
        }
        let engine = try await waitForLoadedEngine()
        let cfg = self.configuration
        return try await Task.detached(priority: .userInitiated) {
            try engine.transcribeWithHints(
                samples: samples,
                configuration: cfg,
                decodingOptions: decodingOptions,
                preEncoded: preEncoded,
                draftSpeechTokens: draftSpeechTokens
            )
        }.value
    }

    /// Transcribes raw 16 kHz mono Float32 samples using speculative draft token IDs (e.g. from Turbo V2)
    /// verified losslessly in parallel by Large-v3 V2 (`verify T=8`).
    public func transcribeWithDraftTokens(
        wavData: Data,
        decodingOptions: WhisperDecodingOptions = .default,
        draftSpeechTokens: [Int],
        preEncodedSamples: [Float]? = nil
    ) async throws -> WhisperANETranscriptionResult {
        guard let samples = WhisperMelSpectrogramExtractor.decodePCM16WAVToMono16k(wavData) else {
            throw WhisperCoreMLANEError.invalidWAVData
        }
        let pre: PreEncodedWhisperChunk?
        if let preSamples = preEncodedSamples {
            pre = try await preEncode(samples: preSamples)
        } else {
            pre = nil
        }
        return try await transcribeWithHints(
            samples: samples,
            decodingOptions: decodingOptions,
            preEncoded: pre,
            draftSpeechTokens: draftSpeechTokens
        )
    }

    /// Transcribes a 16 kHz mono Int16 RIFF/WAVE file or buffer directly on ANE (`0% GPU`).
    public func transcribe(
        wavData: Data,
        decodingOptions: WhisperDecodingOptions = .default
    ) async throws -> WhisperANETranscriptionResult {
        guard let samples = WhisperMelSpectrogramExtractor.decodePCM16WAVToMono16k(wavData) else {
            throw WhisperCoreMLANEError.invalidWAVData
        }
        return try await transcribe(samples: samples, decodingOptions: decodingOptions)
    }

    public func transcribeOfflineWAV(url: URL, contextualVocabulary: [String]) async throws -> String {
        _ = contextualVocabulary
        guard configuration.hasRequiredArtifacts else {
            throw OfflineASRError.modelUnavailable("Whisper CoreML ANE artifacts not found at \(configuration.modelDirectory)")
        }
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw OfflineASRError.missingAudioFile(url.path)
        }
        let wavData = try Data(contentsOf: url)
        let result = try await transcribe(wavData: wavData)
        return result.text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public func startListening(
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        try await startListening(
            captureMode: .continuousVAD,
            requireEchoCancellation: false,
            onEvent: onEvent
        )
    }

    public func startListening(
        captureMode: SpeechCaptureMode,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        try await startListening(
            captureMode: captureMode,
            requireEchoCancellation: false,
            onEvent: onEvent
        )
    }

    public func startListening(
        captureMode: SpeechCaptureMode,
        requireEchoCancellation: Bool,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        guard configuration.hasRequiredArtifacts else {
            throw SpeechInputError.recognizerUnavailable("Whisper CoreML ANE bundle missing at \(configuration.modelDirectory)")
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
        sessionIngestedSamples = 0
        sessionPeakRMS = 0
        sessionRejectedSegments = 0
        utterancePerfQueue.removeAll()

        // Kick off CoreML ANE load off-actor without delaying mic start (~32 ms DirectHAL).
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
                onCaptureError: { errMsg in
                    onEvent(.error(errMsg))
                }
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
            throw error
        }
    }

    public func stopListening() async {
        await stopListening(discardPending: false)
    }

    public func stopListening(discardPending: Bool) async {
        let stopEpoch = sessionEpoch
        if discardPending {
            sessionEpoch &+= 1
        }

        voiceCapture?.stop()
        voiceCapture = nil
        frameSink.replace(epoch: sessionEpoch, continuation: nil, resetCaptureBuffer: discardPending)

        if discardPending {
            if sessionIngestedSamples > 0 {
                SkydiveRuntimeLogger.shared.info(
                    "stt.whisper",
                    String(
                        format: "mic_stats frames=%d dur=%.2fs peakRMS=%.4f onset=%.4f release=%.4f vadActive=%@ rejected=%d",
                        sessionIngestedSamples,
                        Double(sessionIngestedSamples) / VoiceProcessingAudioCapture.targetSampleRate,
                        sessionPeakRMS,
                        vad.currentEffectiveOnsetThreshold,
                        vad.currentEffectiveReleaseThreshold,
                        vad.isCurrentlySpeaking ? "true" : "false",
                        sessionRejectedSegments
                    )
                )
            }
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
            sessionIngestedSamples = 0
            sessionPeakRMS = 0
            sessionRejectedSegments = 0
            activeEventHandler = nil
            return
        }

        // Wait for remaining buffered audio frames to drain into VAD/manualRecorder.
        if let consumer = audioConsumerTask {
            await consumer.value
            audioConsumerTask = nil
        }

        if let handler = activeEventHandler {
            let finalSamples: [Float]?
            switch activeCaptureMode {
            case .manualToggle:
                let flushed = manualRecorder.flush()
                if flushed != nil, !manualVADControlSamples.isEmpty, let scorer = vad.neuralScorer,
                   !DualPathVADGate.hasSustainedSpeech(vadSignal16k: manualVADControlSamples, scorer: scorer)
                {
                    SkydiveRuntimeLogger.shared.info("stt.whisper", "dual-path utterance gate suppressed speaker-only segment")
                    finalSamples = nil
                } else {
                    finalSamples = flushed
                }
                manualVADControlSamples.removeAll(keepingCapacity: true)
            case .continuousVAD:
                finalSamples = vad.flush()
            }
            if let utterance = finalSamples, !utterance.isEmpty {
                let vadStats = vad.consumeNeuralVADTimingStats()
                enqueueTranscription(
                    PendingWhisperUtterance(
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
                    )
                )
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
        sessionIngestedSamples = 0
        sessionPeakRMS = 0
        sessionRejectedSegments = 0
        utterancePerfQueue.removeAll()
        if lastSpeechActive {
            lastSpeechActive = false
            activeEventHandler?(.vadSpeechDetected(false))
        }
        activeEventHandler = nil
    }

    private func startTranscriptionWorker(expectedEpoch: UInt64) {
        transcriptionContinuation?.finish()
        transcriptionWorkerTask?.cancel()
        let (stream, cont) = AsyncStream.makeStream(of: PendingWhisperUtterance.self)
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

    private func enqueueTranscription(_ job: PendingWhisperUtterance) {
        transcriptionContinuation?.yield(job)
    }

    private func ingestAudioSamples(
        _ samples: [Float],
        vadControl: [Float]? = nil,
        epoch: UInt64,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) {
        guard epoch == sessionEpoch, !samples.isEmpty else { return }
        let sampleRate = VoiceProcessingAudioCapture.targetSampleRate
        sessionIngestedSamples += samples.count
        let chunkRMS = HysteresisVAD.computeRMS(samples)
        if chunkRMS > sessionPeakRMS {
            sessionPeakRMS = chunkRMS
        }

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
                    let pendingPreEncode = (speculativePreEncodeEpoch == epoch) ? speculativePreEncodeTask : nil
                    speculativePreEncodeTask = nil
                    let maxTailRMS = vad.lastPreEncodeMaxTrailingRMS
                    let trailingSafe = vad.lastUtteranceTrailingSafeForPreEncode
                    if lastSpeechActive {
                        lastSpeechActive = false
                        onEvent(.vadSpeechDetected(false))
                    }
                    let passesGate: Bool
                    if vad.usesNeuralVAD {
                        passesGate = AudioSignalProcessor.hasAudiblePeak(completed, minPeak: 0.001)
                    } else {
                        let speechGate = vad.sustainedSpeechGateThresholds
                        passesGate = AudioSignalProcessor.hasSustainedSpeech(
                            completed,
                            sampleRate: sampleRate,
                            minActiveSeconds: 0.10,
                            frameRMSFloor: speechGate.frameRMSFloor,
                            minPeak: speechGate.minPeak
                        )
                    }
                    guard passesGate else {
                        pendingPreEncode?.cancel()
                        sessionRejectedSegments += 1
                        let durSec = Double(completed.count) / sampleRate
                        let segRMS = HysteresisVAD.computeRMS(completed)
                        if !vad.usesNeuralVAD {
                            vad.observeNonSpeechSegment(samples: completed, sampleRate: sampleRate)
                        }
                        SkydiveRuntimeLogger.shared.info(
                            "stt.whisper",
                            String(
                                format: "vad_rejected vad=%@ dur=%.2fs rms=%.4f onset=%.4f release=%.4f",
                                vad.usesNeuralVAD ? "silero" : "energy",
                                durSec, segRMS, vad.currentEffectiveOnsetThreshold, vad.currentEffectiveReleaseThreshold
                            )
                        )
                        continue
                    }
                    _ = captureBuffer.snapshotLiveMonoFloatSamples(clearLiveBuffer: true)
                    let vadStats = vad.consumeNeuralVADTimingStats()
                    enqueueTranscription(
                        PendingWhisperUtterance(
                            epoch: epoch,
                            samples: completed,
                            preEncodeTask: pendingPreEncode,
                            maxTrailingRMS: maxTailRMS,
                            trailingSafeForPreEncode: trailingSafe,
                            enqueuedAtUptime: CFAbsoluteTimeGetCurrent(),
                            hangoverDurationMs: vad.lastUtteranceHangoverMs,
                            completionReason: vad.lastCompletionReason,
                            vadFrames: vadStats.frames,
                            vadAvgFrameMs: vadStats.avgMs,
                            vadMaxFrameMs: vadStats.maxMs,
                            handler: onEvent
                        )
                    )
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

    private func processUtterance(_ job: PendingWhisperUtterance) async {
        let workStart = CFAbsoluteTimeGetCurrent()
        let queueWaitMs = max(0.0, (workStart - job.enqueuedAtUptime) * 1000.0)
        do {
            let hasPrompt = !(activeInitialContextPrompt?.isEmpty ?? true)
            let hasTrieTerms = !activeKeyTerms.isEmpty
            let liveOptions: WhisperDecodingOptions
            if hasPrompt || hasTrieTerms {
                liveOptions = WhisperDecodingOptions(
                    trieBiasTerms: activeKeyTerms,
                    initialPromptText: hasPrompt ? activeInitialContextPrompt : nil,
                    enablePromptEchoGuard: true
                )
            } else {
                liveOptions = .default
            }
            var usablePreEncoded: PreEncodedWhisperChunk? = nil
            var hangoverWaitMs = 0.0
            var preEncodeMissReason = "none"
            if let preTask = job.preEncodeTask {
                let waitStart = CFAbsoluteTimeGetCurrent()
                if let candidatePre = await preTask.value {
                    hangoverWaitMs = max(0.0, (CFAbsoluteTimeGetCurrent() - waitStart) * 1000.0)
                    let tailOK: Bool
                    if vad.usesNeuralVAD {
                        tailOK = job.trailingSafeForPreEncode
                    } else {
                        tailOK = job.trailingSafeForPreEncode
                            && WhisperSpeculativeVerifier.isTrailingAudioPureSilence(
                                fullSamples: job.samples,
                                preEncodedSampleCount: candidatePre.sampleCount,
                                maxTrailingRMS: job.maxTrailingRMS
                            )
                    }
                    if tailOK {
                        usablePreEncoded = candidatePre
                    } else {
                        preEncodeMissReason = "tail_not_silent"
                    }
                } else {
                    hangoverWaitMs = max(0.0, (CFAbsoluteTimeGetCurrent() - waitStart) * 1000.0)
                    preEncodeMissReason = "empty_result"
                }
            } else if job.samples.count > 480_000 {
                preEncodeMissReason = "too_long"
            } else {
                preEncodeMissReason = "no_hangover_task"
            }
            let result = try await transcribeWithHints(
                samples: job.samples,
                decodingOptions: liveOptions,
                preEncoded: usablePreEncoded,
                draftSpeechTokens: []
            )
            guard !Task.isCancelled, job.epoch == sessionEpoch else {
                SkydiveRuntimeLogger.shared.info(
                    "stt.whisper",
                    String(format: "dropped stale decode epoch=%llu active=%llu dur=%.2fs", job.epoch, sessionEpoch, result.audioDurationSeconds)
                )
                return
            }
            let nowUptime = CFAbsoluteTimeGetCurrent()
            let sttWallMs = max(0.0, (nowUptime - job.enqueuedAtUptime) * 1000.0)
            let genToks = result.generatedTokenCount
            let msPerToken = genToks > 0 ? (result.decodeLoopMs / Double(genToks)) : 0.0
            let encTotalMs = result.encoderCoreMs + result.crossKVMs
            let effectiveEncTotalMs = encTotalMs > 0 ? encTotalMs : (result.usedPreEncode ? result.preEncodeEncoderMs : result.encoderMs)
            let effectiveDecLoopMs = result.decodeLoopMs > 0 ? result.decodeLoopMs : result.decodeMs
            let encReadMB = result.encoderWeightsMB + result.crossKVActivationMB
            let decReadMB = result.decoderWeightsMB + result.crossKVActivationMB
            let encBWGBs = (effectiveEncTotalMs > 0 && encReadMB > 0) ? (encReadMB / effectiveEncTotalMs) : 0.0
            let decCalls = max(1, genToks)
            let decBWGBs = (effectiveDecLoopMs > 0 && decReadMB > 0) ? ((decReadMB * Double(decCalls)) / effectiveDecLoopMs) : 0.0
            let audioRTFx = (sttWallMs > 0 && result.audioDurationSeconds > 0) ? (result.audioDurationSeconds / (sttWallMs / 1000.0)) : 0.0
            let decTokS = (effectiveDecLoopMs > 0 && genToks > 0) ? (Double(genToks) / (effectiveDecLoopMs / 1000.0)) : 0.0
            let perfSnapshot = STTUtterancePerfSnapshot(
                engine: "whisper_single",
                variant: configuration.variant.rawValue,
                computeMode: configuration.computePreference.rawValue,
                vadMode: vad.usesNeuralVAD ? "silero" : "energy",
                completionReason: job.completionReason.rawValue,
                audioDurationSec: result.audioDurationSeconds,
                hangoverDurationMs: job.hangoverDurationMs,
                queueWaitMs: queueWaitMs,
                preEncodeHit: usablePreEncoded != nil,
                preEncodeMissReason: usablePreEncoded != nil ? "none" : preEncodeMissReason,
                hangoverWaitMs: hangoverWaitMs,
                hangoverPreEncodeMs: usablePreEncoded != nil ? (result.preEncodeMelMs + result.preEncodeEncoderMs) : 0.0,
                normalizeMs: result.normalizeMs,
                melMs: result.usedPreEncode ? result.preEncodeMelMs : result.melMs,
                encoderCoreMs: result.encoderCoreMs,
                crossKVMs: result.crossKVMs,
                encoderTotalMs: effectiveEncTotalMs,
                sotDetectMs: result.sotDetectMs,
                prefillMs: result.prefillMs,
                prefillChunks: result.prefillChunks,
                promptTokens: result.promptTokens,
                decodeLoopMs: effectiveDecLoopMs,
                echoGuardRedecodeMs: result.echoGuardRedecodeMs,
                generatedTokens: genToks,
                usedBeamRescore: result.usedBeamRescore,
                msPerToken: msPerToken,
                sttWallMs: sttWallMs,
                sttPostSpeechEstimateMs: job.hangoverDurationMs + sttWallMs,
                vadFramesScored: job.vadFrames,
                vadAvgFrameMs: job.vadAvgFrameMs,
                vadMaxFrameMs: job.vadMaxFrameMs,
                suppressedReason: result.suppressionReason,
                encoderWeightsMB: result.encoderWeightsMB,
                decoderWeightsMB: result.decoderWeightsMB,
                crossKVActivationMB: result.crossKVActivationMB,
                effectiveEncoderBWGBs: encBWGBs.isFinite ? encBWGBs : 0.0,
                effectiveDecoderBWGBs: decBWGBs.isFinite ? decBWGBs : 0.0,
                audioRTFx: audioRTFx.isFinite ? audioRTFx : 0.0,
                decodeTokensPerSecond: decTokS.isFinite ? decTokS : 0.0,
                emittedAtUptimeSeconds: nowUptime
            )
            SkydivePerformanceLogger.shared.recordSTTUtterance(perfSnapshot)

            let segRMS = HysteresisVAD.computeRMS(job.samples)
            let segPeak = job.samples.reduce(Float(0)) { max($0, abs($1)) }
            let cleaned = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if let reason = result.suppressionReason {
                if !reason.contains("repetition_loop") && !reason.contains("compression_ratio") {
                    vad.observeNonSpeechSegment(
                        samples: job.samples,
                        sampleRate: VoiceProcessingAudioCapture.targetSampleRate
                    )
                }
                SkydiveRuntimeLogger.shared.info(
                    "stt.whisper",
                    String(
                        format: "suppressed reason=%@ vad=%@ dur=%.2fs rms=%.4f peak=%.4f lang=%@(%.2f) ns=%.2f eos=%.2f ft=%.2f lp=%.2f ms=%.0f text=\"%@\"",
                        reason,
                        vad.usesNeuralVAD ? "silero" : "energy",
                        result.audioDurationSeconds,
                        segRMS,
                        segPeak,
                        result.detectedLanguage,
                        result.languageConfidence,
                        result.noSpeechProb,
                        result.step0EOSProb,
                        result.firstTokenLogProb,
                        result.avgLogProb,
                        result.totalMs,
                        result.suppressedText ?? ""
                    )
                )
            } else if !cleaned.isEmpty {
                let diag = (voiceCapture ?? reusableCapture)?.currentCaptureDiagnostics() ?? CapturedAudioDiagnostics()
                captureBuffer.recordUtteranceAudio(
                    samples: job.samples,
                    sampleRate: VoiceProcessingAudioCapture.targetSampleRate,
                    diagnostics: diag,
                    clearLiveBuffer: false
                )
                utterancePerfQueue.append(perfSnapshot)
                if utterancePerfQueue.count > 16 {
                    utterancePerfQueue.removeFirst(utterancePerfQueue.count - 16)
                }
                SkydiveRuntimeLogger.shared.info(
                    "stt.whisper",
                    String(
                        format: "final vad=%@ dur=%.2fs rms=%.4f peak=%.4f lang=%@(%.2f) ns=%.2f ft=%.2f lp=%.2f ms=%.0f text=\"%@\"",
                        vad.usesNeuralVAD ? "silero" : "energy",
                        result.audioDurationSeconds,
                        segRMS,
                        segPeak,
                        result.detectedLanguage,
                        result.languageConfidence,
                        result.noSpeechProb,
                        result.firstTokenLogProb,
                        result.avgLogProb,
                        result.totalMs,
                        cleaned
                    )
                )
                job.handler(.finalTranscript(cleaned))
            } else {
                SkydiveRuntimeLogger.shared.info(
                    "stt.whisper",
                    String(
                        format: "empty dur=%.2fs rms=%.4f peak=%.4f lang=%@(%.2f) ms=%.0f",
                        result.audioDurationSeconds,
                        segRMS,
                        segPeak,
                        result.detectedLanguage,
                        result.languageConfidence,
                        result.totalMs
                    )
                )
            }
        } catch {
            guard !Task.isCancelled, job.epoch == sessionEpoch else { return }
            SkydiveRuntimeLogger.shared.error("stt.whisper", "failed: \(error.localizedDescription)")
            job.handler(.error("Whisper CoreML ANE failed: \(error.localizedDescription)"))
        }
    }
}

/// Offline multi-model curator provider backed by native Swift Pure-ANE Whisper (`0% GPU`).
public final class WhisperCoreMLANEModelProvider: OfflineTranscriptionModelProvider, @unchecked Sendable {
    public let modelID: String
    public let modelFamily = "whisper"
    public let displayName: String
    private let backend: WhisperCoreMLANEBackend?

    public init(backend: WhisperCoreMLANEBackend) {
        self.backend = backend
        self.modelID = backend.offlineModelID
        self.displayName = backend.offlineDisplayName
    }

    public init(
        variant: WhisperCoreMLANEVariant = .largeV3Turbo,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) {
        var env = environment
        env["SKYDIVE_STT_ENGINE"] = variant.rawValue
        if let cfg = WhisperCoreMLANEConfiguration.fromEnvironment(env) {
            self.backend = WhisperCoreMLANEBackend(configuration: cfg)
            self.modelID = cfg.variant.rawValue
            self.displayName = cfg.variant.displayName
        } else {
            self.backend = nil
            self.modelID = variant.rawValue
            self.displayName = variant.displayName
        }
    }

    public var isAvailable: Bool {
        backend?.isOfflineTranscriptionAvailable ?? false
    }

    public func transcribe(wavURL: URL, contextualVocabulary: [String]) async throws -> String {
        guard let backend else {
            throw OfflineASRError.modelUnavailable("Whisper CoreML ANE artifacts not found")
        }
        return try await backend.transcribeOfflineWAV(url: wavURL, contextualVocabulary: contextualVocabulary)
    }
}
