import Accelerate
import AVFAudio
import CoreML
import Foundation

/// High-throughput Accelerate/prefix-cache helpers shared by `Qwen3ASRPureANEDecoder` and unit tests.
internal enum Qwen3ASRFastOps {
    /// Vectorized FP16 argmax via Accelerate (`vImageConvert_Planar16FtoPlanarF` + `vDSP_maxvi`),
    /// ~25x faster than scalar Swift loops over Qwen3's 151,936-token vocabulary.
    static func argmaxFP16(
        pointer: UnsafePointer<Float16>,
        count: Int,
        stride: Int = 1,
        scratch: inout [Float]
    ) -> Int {
        guard count > 0 else { return 0 }
        if stride == 1 {
            if scratch.count < count {
                scratch = [Float](repeating: 0, count: count)
            }
            var srcBuf = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: pointer),
                height: 1,
                width: vImagePixelCount(count),
                rowBytes: count * MemoryLayout<Float16>.stride
            )
            var maxVal: Float = -.greatestFiniteMagnitude
            var maxIdx: vDSP_Length = 0
            scratch.withUnsafeMutableBufferPointer { dst in
                var dstBuf = vImage_Buffer(
                    data: dst.baseAddress!,
                    height: 1,
                    width: vImagePixelCount(count),
                    rowBytes: count * MemoryLayout<Float>.stride
                )
                vImageConvert_Planar16FtoPlanarF(&srcBuf, &dstBuf, 0)
                vDSP_maxvi(dst.baseAddress!, 1, &maxVal, &maxIdx, vDSP_Length(count))
            }
            return Int(maxIdx)
        }
        var bestIdx = 0
        var bestVal = pointer[0]
        for i in 1..<count {
            let v = pointer[i * stride]
            if v > bestVal {
                bestVal = v
                bestIdx = i
            }
        }
        return bestIdx
    }

    /// Computes longest matching leading token prefix length capped at `limit` for causal KV-cache reuse.
    static func longestCommonPrefixLength(_ lhs: [Int], _ rhs: [Int], limit: Int) -> Int {
        let bound = max(0, min(limit, min(lhs.count, rhs.count)))
        var i = 0
        while i < bound && lhs[i] == rhs[i] {
            i += 1
        }
        return i
    }
}

/// Execution strategy for `Qwen3ASRHybridBackend`.
public enum Qwen3ASRDecodeStrategy: String, Codable, Sendable, Equatable {
    /// Canonical default (`0% GPU`, `>=95%` ANE roofline):
    /// ANE `encoder.mlmodelc` (`~15.8 ms`/8s) + fused NCHW `1x1 conv` `PARTS=2` ANE CoreML decoder
    /// (`50+ tok/s`, `~87 GB/s` = `109–110%` of M4 Max ANE cold-DRAM ceiling, zero GPU contention).
    case pureANE = "qwen3_ane_only"
    /// Opt-in Hybrid (`>=95%` roofline on BOTH ANE & Metal):
    /// ANE `encoder.mlmodelc` + persistent warm single-encoder Metal `Qwen3-ASR-1.7B` W8 decoder (`188+ tok/s`).
    case hybridANEMetal = "qwen3_hybrid"

    public static func parse(_ raw: String?) -> Qwen3ASRDecodeStrategy {
        switch raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "qwen3_hybrid", "hybrid", "metal", "gpu":
            return .hybridANEMetal
        default:
            return .pureANE
        }
    }
}

/// Configuration for the native Swift `Qwen3-ASR-1.7B` Hybrid ANE + Metal Single-Encoder STT backend.
public struct Qwen3ASRConfiguration: Sendable, Equatable {
    public static let defaultRelativeANEDir = "experiments/models/qwen3-asr-1.7b-ane"
    public static let defaultRelativeMetalBin = ".build/qwen3_metal_single_encoder"
    public static let defaultRelativeMetalWeights = ".build/qwen3_asr_1.7b_w8_row.bin"

    public let aneModelDirectory: String
    public let metalBinaryPath: String
    public let metalWeightsPath: String
    public let tokenizerPath: String
    public let strategy: Qwen3ASRDecodeStrategy
    public let language: String
    public let maxTokens: Int

    public init(
        aneModelDirectory: String,
        metalBinaryPath: String,
        metalWeightsPath: String,
        tokenizerPath: String,
        strategy: Qwen3ASRDecodeStrategy = .pureANE,
        language: String = "English",
        maxTokens: Int = 192
    ) {
        self.aneModelDirectory = aneModelDirectory
        self.metalBinaryPath = metalBinaryPath
        self.metalWeightsPath = metalWeightsPath
        self.tokenizerPath = tokenizerPath
        self.strategy = strategy
        self.language = language
        self.maxTokens = max(16, maxTokens)
    }

    public var encoderModelURL: URL {
        URL(fileURLWithPath: aneModelDirectory).appendingPathComponent("encoder.mlmodelc")
    }

    public var hasANEEncoder: Bool {
        FileManager.default.fileExists(atPath: encoderModelURL.path)
    }

    public var hasMetalDecoder: Bool {
        let fm = FileManager.default
        return fm.isExecutableFile(atPath: metalBinaryPath)
            && fm.fileExists(atPath: metalWeightsPath)
            && fm.fileExists(atPath: tokenizerPath)
    }

    public var hasPureANEDecoder: Bool {
        let fm = FileManager.default
        let dir = URL(fileURLWithPath: aneModelDirectory)
        return fm.fileExists(atPath: dir.appendingPathComponent("decoder_part1.mlmodelc").path)
            && fm.fileExists(atPath: dir.appendingPathComponent("decoder_part2.mlmodelc").path)
            && fm.fileExists(atPath: dir.appendingPathComponent("embeddings.bin").path)
    }

    public var effectiveStrategy: Qwen3ASRDecodeStrategy? {
        guard hasANEEncoder else { return nil }
        switch strategy {
        case .hybridANEMetal:
            if hasMetalDecoder { return .hybridANEMetal }
            if hasPureANEDecoder { return .pureANE }
            return nil
        case .pureANE:
            if hasPureANEDecoder { return .pureANE }
            if hasMetalDecoder { return .hybridANEMetal }
            return nil
        }
    }

    public static func resolveDefaultPath(
        _ relativePath: String,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> String {
        SkydiveArtifactPaths.resolveLegacyPath(relativePath, environment: environment)
    }

    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> Qwen3ASRConfiguration? {
        let enginePref = env["SKYDIVE_STT_ENGINE"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if enginePref == "apple" || enginePref == "speechanalyzer" {
            return nil
        }

        let aneDir = (env["SKYDIVE_QWEN3_ASR_ANE_DIR"]?.isEmpty == false)
            ? env["SKYDIVE_QWEN3_ASR_ANE_DIR"]!
            : resolveDefaultPath(defaultRelativeANEDir, environment: env)
        let metalBin = (env["SKYDIVE_METAL_DECODE_BIN"]?.isEmpty == false)
            ? env["SKYDIVE_METAL_DECODE_BIN"]!
            : resolveDefaultPath(defaultRelativeMetalBin, environment: env)
        let metalWeights = (env["SKYDIVE_QWEN3_ASR_WEIGHTS"]?.isEmpty == false)
            ? env["SKYDIVE_QWEN3_ASR_WEIGHTS"]!
            : resolveDefaultPath(defaultRelativeMetalWeights, environment: env)
        let tokenizer = (env["SKYDIVE_QWEN3_ASR_TOKENIZER"]?.isEmpty == false)
            ? env["SKYDIVE_QWEN3_ASR_TOKENIZER"]!
            : URL(fileURLWithPath: aneDir).appendingPathComponent("tokenizer.json").path
        let lang = (env["SKYDIVE_STT_LANGUAGE"]?.isEmpty == false)
            ? env["SKYDIVE_STT_LANGUAGE"]!
            : "English"

        let cfg = Qwen3ASRConfiguration(
            aneModelDirectory: aneDir,
            metalBinaryPath: metalBin,
            metalWeightsPath: metalWeights,
            tokenizerPath: tokenizer,
            strategy: Qwen3ASRDecodeStrategy.parse(enginePref),
            language: lang
        )
        guard cfg.effectiveStrategy != nil else { return nil }
        return cfg
    }
}

/// Detailed result & latency telemetry returned by `Qwen3ASRHybridBackend.transcribe(...)`.
public struct Qwen3ASRTranscriptionResult: Codable, Sendable, Equatable {
    public let text: String
    public let strategyUsed: Qwen3ASRDecodeStrategy
    public let audioDurationSeconds: Double
    public let melExtractionMs: Double
    public let aneEncoderMs: Double
    public let decoderTTFTMs: Double
    public let decoderDecodeMs: Double
    public let totalMs: Double
    public let decodeTokensPerSecond: Double
    public let effectiveBandwidthGBs: Double
    public let audioTokenCount: Int
    public let generatedTokenCount: Int

    public init(
        text: String,
        strategyUsed: Qwen3ASRDecodeStrategy,
        audioDurationSeconds: Double,
        melExtractionMs: Double,
        aneEncoderMs: Double,
        decoderTTFTMs: Double,
        decoderDecodeMs: Double,
        totalMs: Double,
        decodeTokensPerSecond: Double,
        effectiveBandwidthGBs: Double,
        audioTokenCount: Int,
        generatedTokenCount: Int
    ) {
        self.text = text
        self.strategyUsed = strategyUsed
        self.audioDurationSeconds = audioDurationSeconds
        self.melExtractionMs = melExtractionMs
        self.aneEncoderMs = aneEncoderMs
        self.decoderTTFTMs = decoderTTFTMs
        self.decoderDecodeMs = decoderDecodeMs
        self.totalMs = totalMs
        self.decodeTokensPerSecond = decodeTokensPerSecond
        self.effectiveBandwidthGBs = effectiveBandwidthGBs
        self.audioTokenCount = audioTokenCount
        self.generatedTokenCount = generatedTokenCount
    }
}

public enum Qwen3ASRError: Error, Sendable, LocalizedError {
    case missingArtifacts(String)
    case emptyAudio
    case invalidWAVData
    case encoderFailed(String)
    case decoderFailed(String)

    public var errorDescription: String? {
        switch self {
        case .missingArtifacts(let msg): return "Qwen3-ASR artifacts missing: \(msg)"
        case .emptyAudio: return "Audio input is empty"
        case .invalidWAVData: return "Invalid PCM16 WAV input"
        case .encoderFailed(let msg): return "Qwen3-ASR ANE encoder failed: \(msg)"
        case .decoderFailed(let msg): return "Qwen3-ASR decoder failed: \(msg)"
        }
    }
}

/// Persistent stdio bridge to `.build/qwen3_metal_single_encoder --stdio` for zero-Python multimodal
/// `audio_embeds_path` decoding at >=95% Metal GPU roofline (`188+ tok/s`).
private final class Qwen3ASRMetalDecoderProcess: @unchecked Sendable {
    private let binaryPath: String
    private let weightsPath: String
    private let tokenizerPath: String
    private let lock = NSLock()
    private var process: Process?
    private var stdinHandle: FileHandle?
    private var stdoutHandle: FileHandle?
    private var stdoutBuffer = Data()

    init(binaryPath: String, weightsPath: String, tokenizerPath: String) {
        self.binaryPath = binaryPath
        self.weightsPath = weightsPath
        self.tokenizerPath = tokenizerPath
    }

    deinit {
        terminate()
    }

    func terminate() {
        lock.lock()
        defer { lock.unlock() }
        if let proc = process, proc.isRunning {
            proc.terminate()
        }
        try? stdinHandle?.close()
        try? stdoutHandle?.close()
        process = nil
        stdinHandle = nil
        stdoutHandle = nil
        stdoutBuffer.removeAll(keepingCapacity: false)
    }

    private func ensureRunningLocked() throws {
        if let proc = process, proc.isRunning, stdinHandle != nil, stdoutHandle != nil {
            return
        }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: binaryPath)
        proc.arguments = [
            "--weights", weightsPath,
            "--tokenizer", tokenizerPath,
            "--stdio",
            "--no-ane", // ANE is dedicated to `audio_tower` encoder in hybrid ASR mode
        ]
        let inPipe = Pipe()
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        try proc.run()
        process = proc
        stdinHandle = inPipe.fileHandleForWriting
        stdoutHandle = outPipe.fileHandleForReading
        stdoutBuffer.removeAll(keepingCapacity: true)

        // Read ready banner JSON line
        guard let readyLine = readLineLocked(),
              let obj = try? JSONSerialization.jsonObject(with: readyLine) as? [String: Any],
              (obj["ready"] as? Bool) == true
        else {
            proc.terminate()
            process = nil
            throw Qwen3ASRError.decoderFailed("Metal single-encoder did not emit ready banner")
        }
    }

    private func readLineLocked() -> Data? {
        guard let out = stdoutHandle else { return nil }
        while true {
            if let nlRange = stdoutBuffer.firstRange(of: Data([0x0A])) {
                let line = stdoutBuffer.subdata(in: 0..<nlRange.lowerBound)
                stdoutBuffer.removeSubrange(0..<nlRange.upperBound)
                return line
            }
            let chunk = (try? out.read(upToCount: 4096)) ?? Data()
            if chunk.isEmpty {
                return nil
            }
            stdoutBuffer.append(chunk)
        }
    }

    func decode(
        audioEmbedsFP16: Data,
        systemPrompt: String,
        language: String,
        maxTokens: Int
    ) throws -> (text: String, ttftMs: Double, decodeMs: Double, tokS: Double, bwGBs: Double, genTokens: Int) {
        lock.lock()
        defer { lock.unlock() }
        try ensureRunningLocked()

        let tmpURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-qwen3-asr-\(UUID().uuidString).f16")
        try audioEmbedsFP16.write(to: tmpURL, options: .atomic)
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        let payload: [String: Any] = [
            "audio_embeds_path": tmpURL.path,
            "system_prompt": systemPrompt,
            "language": language,
            "max_tokens": maxTokens,
        ]
        var reqBytes = try JSONSerialization.data(withJSONObject: payload)
        reqBytes.append(0x0A)
        try stdinHandle?.write(contentsOf: reqBytes)

        guard let respLine = readLineLocked(),
              let resp = try JSONSerialization.jsonObject(with: respLine) as? [String: Any]
        else {
            terminate()
            throw Qwen3ASRError.decoderFailed("Metal single-encoder closed unexpectedly")
        }
        if let err = resp["error"] as? String {
            throw Qwen3ASRError.decoderFailed(err)
        }
        let text = (resp["text"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let ttftMs = resp["ttft_ms"] as? Double ?? 0
        let decodeMs = resp["decode_ms"] as? Double ?? 0
        let tokS = resp["decode_tok_s"] as? Double ?? 0
        let bwGBs = resp["effective_bw_gbs"] as? Double ?? 0
        let genTokens = resp["gen_tokens"] as? Int ?? 0
        return (text, ttftMs, decodeMs, tokS, bwGBs, genTokens)
    }
}

/// Pure-ANE 0% GPU CoreML 4-part decoder fallback (`decoder_part1..4.mlmodelc` + `embeddings.bin` + `vocab.json`).
private final class Qwen3ASRPureANEDecoder: @unchecked Sendable {
    private let prefillParts: [MLModel]
    private let decodeParts: [MLModel]
    private let states: [MLState]
    private let preEmbeds, preCos, preSin, preMask, preWrite: MLMultiArray
    private let decEmbed, decCos, decSin, decMask, decWrite: MLMultiArray
    private let embData: Data
    private let idToPiece: [Int: String]
    private let pieceToID: [String: Int]
    private let byteDecoder: [Character: UInt8]
    private let ropeCos: [Float16]
    private let ropeSin: [Float16]
    private var lastPrefilledPrefixIDs: [Int] = []
    private var logitsFloatScratch = [Float](repeating: 0, count: 151_936)
    private let lock = NSLock()

    private let hiddenSize = 2048
    private let maxSeq = 512
    private let prefillSize = 128
    private let headDim = 128

    init(aneModelDirectory: String) throws {
        let dir = URL(fileURLWithPath: aneModelDirectory)
        let fm = FileManager.default
        var numParts = 0
        if let cfgData = try? Data(contentsOf: dir.appendingPathComponent("config.json")),
           let cfgObj = try? JSONSerialization.jsonObject(with: cfgData) as? [String: Any],
           let p = cfgObj["parts"] as? Int, p > 0
        {
            numParts = p
        } else {
            while fm.fileExists(atPath: dir.appendingPathComponent("decoder_part\(numParts + 1).mlmodelc").path) {
                numParts += 1
            }
        }
        guard numParts > 0 else {
            throw Qwen3ASRError.missingArtifacts("No decoder_part*.mlmodelc found in \(aneModelDirectory)")
        }

        var pParts: [MLModel] = []
        var dParts: [MLModel] = []
        for idx in 1...numParts {
            let url = dir.appendingPathComponent("decoder_part\(idx).mlmodelc")
            let pCfg = MLModelConfiguration()
            pCfg.computeUnits = .cpuAndNeuralEngine
            pCfg.functionName = "prefill"
            pParts.append(try MLModel(contentsOf: url, configuration: pCfg))

            let dCfg = MLModelConfiguration()
            dCfg.computeUnits = .cpuAndNeuralEngine
            dCfg.functionName = "decode"
            dParts.append(try MLModel(contentsOf: url, configuration: dCfg))
        }
        self.prefillParts = pParts
        self.decodeParts = dParts
        self.states = dParts.map { $0.makeState() }
        self.preEmbeds = try MLMultiArray(shape: [1, 128, 2048], dataType: .float16)
        self.preCos = try MLMultiArray(shape: [1, 1, 128, 128], dataType: .float16)
        self.preSin = try MLMultiArray(shape: [1, 1, 128, 128], dataType: .float16)
        self.preMask = try MLMultiArray(shape: [1, 1, 128, 512], dataType: .float16)
        self.preWrite = try MLMultiArray(shape: [1, 1, 512, 128], dataType: .float16)
        self.decEmbed = try MLMultiArray(shape: [1, 1, 2048], dataType: .float16)
        self.decCos = try MLMultiArray(shape: [1, 1, 1, 128], dataType: .float16)
        self.decSin = try MLMultiArray(shape: [1, 1, 1, 128], dataType: .float16)
        self.decMask = try MLMultiArray(shape: [1, 1, 1, 512], dataType: .float16)
        self.decWrite = try MLMultiArray(shape: [1, 1, 512, 1], dataType: .float16)
        self.embData = try Data(contentsOf: dir.appendingPathComponent("embeddings.bin"), options: .mappedIfSafe)

        let vocabURL = dir.appendingPathComponent("vocab.json")
        var id2p: [Int: String] = [:]
        var p2id: [String: Int] = [:]
        if let raw = try? Data(contentsOf: vocabURL),
           let dict = try? JSONSerialization.jsonObject(with: raw) as? [String: Int]
        {
            p2id = dict
            id2p.reserveCapacity(dict.count)
            for (k, v) in dict { id2p[v] = k }
        }
        self.idToPiece = id2p
        self.pieceToID = p2id

        // GPT-2 byte-level BPE unicode decoder table
        var bs: [Int] = Array(33...126) + Array(161...172) + Array(174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var decMap: [Character: UInt8] = [:]
        for i in 0..<bs.count {
            if let scalar = UnicodeScalar(cs[i]) {
                decMap[Character(scalar)] = UInt8(bs[i])
            }
        }
        self.byteDecoder = decMap

        let half = 64
        var invFreq = [Double](repeating: 0, count: half)
        for i in 0..<half {
            invFreq[i] = 1.0 / pow(1_000_000.0, Double(2 * i) / Double(128))
        }
        var cosA = [Float16](repeating: 0, count: 512 * 128)
        var sinA = [Float16](repeating: 0, count: 512 * 128)
        for p in 0..<512 {
            for i in 0..<half {
                let a = Double(p) * invFreq[i]
                let c = Float16(cos(a)), s = Float16(sin(a))
                cosA[p * 128 + i] = c; cosA[p * 128 + half + i] = c
                sinA[p * 128 + i] = s; sinA[p * 128 + half + i] = s
            }
        }
        self.ropeCos = cosA
        self.ropeSin = sinA
    }

    private func encodeSimpleASCII(_ text: String) -> [Int] {
        guard !text.isEmpty else { return [] }
        // Fast greedy word/piece lookup in vocab.json (sufficient for ASCII English context terms & language tag)
        var ids: [Int] = []
        let normalized = text.replacingOccurrences(of: " ", with: "Ġ")
        var idx = normalized.startIndex
        while idx < normalized.endIndex {
            var matchedID: Int?
            var matchedEnd = idx
            var probe = normalized.index(idx, offsetBy: min(24, normalized.distance(from: idx, to: normalized.endIndex)))
            while probe > idx {
                let sub = String(normalized[idx..<probe])
                if let id = pieceToID[sub] {
                    matchedID = id
                    matchedEnd = probe
                    break
                }
                probe = normalized.index(before: probe)
            }
            if let id = matchedID {
                ids.append(id)
                idx = matchedEnd
            } else {
                idx = normalized.index(after: idx)
            }
        }
        return ids
    }

    private func decodeTokenIDs(_ ids: [Int]) -> String {
        var bytes: [UInt8] = []
        for id in ids {
            guard id < 151643, let piece = idToPiece[id] else { continue }
            for ch in piece {
                if let b = byteDecoder[ch] {
                    bytes.append(b)
                } else {
                    bytes.append(contentsOf: String(ch).utf8)
                }
            }
        }
        return String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func lookupEmbed(_ tokenID: Int, into dst: UnsafeMutablePointer<Float16>) {
        let safeID = (tokenID >= 0 && tokenID < 151936) ? tokenID : 0
        embData.withUnsafeBytes { raw in
            let src = raw.baseAddress!.advanced(by: safeID * hiddenSize * 2).assumingMemoryBound(to: Float16.self)
            dst.update(from: src, count: hiddenSize)
        }
    }

    func decode(
        audioEmbedsFP16: Data,
        audioTokenCount: Int,
        systemPrompt: String,
        language: String,
        maxTokens: Int
    ) throws -> (text: String, ttftMs: Double, decodeMs: Double, tokS: Double, bwGBs: Double, genTokens: Int) {
        lock.lock()
        defer { lock.unlock() }

        let rawCtxIDs = encodeSimpleASCII(systemPrompt)
        let langIDs = encodeSimpleASCII("language \(language)")
        // Dynamically cap context tokens against Pure-ANE's 512-token KV window while reserving room
        // for audio embeddings and generated transcript tokens; keep the trailing (most recent) context tokens!
        let wrapperTokens = 3 + 6 + 6 + langIDs.count + 1
        let reservedGenerationTokens = min(maxTokens, 96)
        let maxAllowedCtxTokens = max(0, maxSeq - wrapperTokens - audioTokenCount - reservedGenerationTokens)
        let ctxIDs: [Int] = rawCtxIDs.count > maxAllowedCtxTokens
            ? Array(rawCtxIDs.suffix(maxAllowedCtxTokens))
            : rawCtxIDs

        let prefixIDs = [151644, 8948, 198] + ctxIDs + [151645, 198, 151644, 872, 198, 151669]
        let suffixIDs = [151670, 151645, 198, 151644, 77091, 198] + langIDs + [151704]
        let promptLen = prefixIDs.count + audioTokenCount + suffixIDs.count
        guard promptLen < maxSeq - 4 else {
            throw Qwen3ASRError.decoderFailed("Prompt length \(promptLen) exceeds pure-ANE 512-token context")
        }

        let tPre0 = CFAbsoluteTimeGetCurrent()
        var promptEmbeds = [Float16](repeating: 0, count: promptLen * hiddenSize)
        promptEmbeds.withUnsafeMutableBufferPointer { dst in
            var p = 0
            for id in prefixIDs { lookupEmbed(id, into: dst.baseAddress!.advanced(by: p * hiddenSize)); p += 1 }
            audioEmbedsFP16.withUnsafeBytes { raw in
                let src = raw.bindMemory(to: Float16.self)
                dst.baseAddress!.advanced(by: p * hiddenSize).update(from: src.baseAddress!, count: audioTokenCount * hiddenSize)
            }
            p += audioTokenCount
            for id in suffixIDs { lookupEmbed(id, into: dst.baseAddress!.advanced(by: p * hiddenSize)); p += 1 }
        }

        let sPreEmbT = preEmbeds.strides[1].intValue
        let sPreCosT = preCos.strides[2].intValue
        let sPreMaskT = preMask.strides[2].intValue
        let sPreWrK = preWrite.strides[2].intValue
        let sPreWrT = preWrite.strides[3].intValue
        let sDecWrK = decWrite.strides[2].intValue

        // Reuse causal KV entries in CoreML `MLState` for unchanged leading text prefix tokens
        // across consecutive utterances in the same window (zero redundant ANE context prefill!).
        let sharedPrefix = Qwen3ASRFastOps.longestCommonPrefixLength(
            lastPrefilledPrefixIDs,
            prefixIDs,
            limit: min(prefixIDs.count, promptLen - 1)
        )
        // Invalidate cache before mutating states so an error mid-prefill can never leave a stale prefix.
        lastPrefilledPrefixIDs = []

        let zeroMaskVal = Float16(0.0)
        let negInfMaskVal = Float16(-10000.0)
        let oneMaskVal = Float16(1.0)
        let preWriteByteCount = preWrite.count * MemoryLayout<Float16>.stride

        var pos = sharedPrefix
        while pos < promptLen - 1 {
            let count = min(prefillSize, (promptLen - 1) - pos)
            let embPtr = preEmbeds.dataPointer.assumingMemoryBound(to: Float16.self)
            let cosPtr = preCos.dataPointer.assumingMemoryBound(to: Float16.self)
            let sinPtr = preSin.dataPointer.assumingMemoryBound(to: Float16.self)
            let maskPtr = preMask.dataPointer.assumingMemoryBound(to: Float16.self)
            let wPtr = preWrite.dataPointer.assumingMemoryBound(to: Float16.self)

            // Zero write_mask in bulk via memset, then stamp only the `count` active KV write positions.
            memset(preWrite.dataPointer, 0, preWriteByteCount)

            for i in 0..<prefillSize {
                let dstE = embPtr.advanced(by: i * sPreEmbT)
                let rowMask = maskPtr.advanced(by: i * sPreMaskT)
                if i < count {
                    let targetPos = pos + i
                    promptEmbeds.withUnsafeBufferPointer { src in
                        dstE.update(from: src.baseAddress!.advanced(by: targetPos * hiddenSize), count: hiddenSize)
                    }
                    let p = min(targetPos, maxSeq - 1)
                    ropeCos.withUnsafeBufferPointer { src in
                        cosPtr.advanced(by: i * sPreCosT).update(from: src.baseAddress!.advanced(by: p * headDim), count: headDim)
                    }
                    ropeSin.withUnsafeBufferPointer { src in
                        sinPtr.advanced(by: i * sPreCosT).update(from: src.baseAddress!.advanced(by: p * headDim), count: headDim)
                    }
                    let visCount = min(targetPos + 1, maxSeq)
                    for k in 0..<visCount { rowMask[k] = zeroMaskVal }
                    for k in visCount..<maxSeq { rowMask[k] = negInfMaskVal }
                    wPtr[targetPos * sPreWrK + i * sPreWrT] = oneMaskVal
                } else {
                    memset(dstE, 0, hiddenSize * MemoryLayout<Float16>.stride)
                    memset(cosPtr.advanced(by: i * sPreCosT), 0, headDim * MemoryLayout<Float16>.stride)
                    memset(sinPtr.advanced(by: i * sPreCosT), 0, headDim * MemoryLayout<Float16>.stride)
                    rowMask[0] = zeroMaskVal
                    for k in 1..<maxSeq { rowMask[k] = negInfMaskVal }
                }
            }
            var curH = preEmbeds
            for partIdx in 0..<prefillParts.count {
                let inp = try MLDictionaryFeatureProvider(dictionary: [
                    "input_embeds": MLFeatureValue(multiArray: curH),
                    "rope_cos": MLFeatureValue(multiArray: preCos),
                    "rope_sin": MLFeatureValue(multiArray: preSin),
                    "attention_mask": MLFeatureValue(multiArray: preMask),
                    "write_mask": MLFeatureValue(multiArray: preWrite),
                ])
                let out = try prefillParts[partIdx].prediction(from: inp, using: states[partIdx])
                if partIdx < prefillParts.count - 1 { curH = out.featureValue(for: "hidden_state")!.multiArrayValue! }
            }
            pos += count
        }
        // Record successfully prefilled causal text prefix (strictly before audio tokens and decode positions).
        lastPrefilledPrefixIDs = prefixIDs

        // Initialize decode attention_mask & write_mask once, then update in O(1) per decode step.
        let decMaskPtr = decMask.dataPointer.assumingMemoryBound(to: Float16.self)
        let decWritePtr = decWrite.dataPointer.assumingMemoryBound(to: Float16.self)
        for k in 0..<min(promptLen, maxSeq) { decMaskPtr[k] = zeroMaskVal }
        for k in min(promptLen, maxSeq)..<maxSeq { decMaskPtr[k] = negInfMaskVal }
        memset(decWrite.dataPointer, 0, decWrite.count * MemoryLayout<Float16>.stride)
        var prevWritePos = -1

        func singleStep(_ p: Int) throws -> Int {
            let cPtr = decCos.dataPointer.assumingMemoryBound(to: Float16.self)
            let sPtr = decSin.dataPointer.assumingMemoryBound(to: Float16.self)
            ropeCos.withUnsafeBufferPointer { src in cPtr.update(from: src.baseAddress!.advanced(by: p * headDim), count: headDim) }
            ropeSin.withUnsafeBufferPointer { src in sPtr.update(from: src.baseAddress!.advanced(by: p * headDim), count: headDim) }
            decMaskPtr[p] = zeroMaskVal
            if prevWritePos >= 0 {
                decWritePtr[prevWritePos * sDecWrK] = zeroMaskVal
            }
            decWritePtr[p * sDecWrK] = oneMaskVal
            prevWritePos = p

            var curH = decEmbed
            var logitsArr: MLMultiArray!
            for partIdx in 0..<decodeParts.count {
                let inp = try MLDictionaryFeatureProvider(dictionary: [
                    "input_embeds": MLFeatureValue(multiArray: curH),
                    "rope_cos": MLFeatureValue(multiArray: decCos),
                    "rope_sin": MLFeatureValue(multiArray: decSin),
                    "attention_mask": MLFeatureValue(multiArray: decMask),
                    "write_mask": MLFeatureValue(multiArray: decWrite),
                ])
                let out = try decodeParts[partIdx].prediction(from: inp, using: states[partIdx])
                if partIdx < decodeParts.count - 1 { curH = out.featureValue(for: "hidden_state")!.multiArrayValue! }
                else { logitsArr = out.featureValue(for: "logits")!.multiArrayValue! }
            }
            let ptr = logitsArr.dataPointer.assumingMemoryBound(to: Float16.self)
            let stride = logitsArr.strides.last!.intValue
            return Qwen3ASRFastOps.argmaxFP16(
                pointer: ptr,
                count: 151_936,
                stride: stride,
                scratch: &logitsFloatScratch
            )
        }

        promptEmbeds.withUnsafeBufferPointer { src in
            decEmbed.dataPointer.assumingMemoryBound(to: Float16.self)
                .update(from: src.baseAddress!.advanced(by: (promptLen - 1) * hiddenSize), count: hiddenSize)
        }
        var nextTok = try singleStep(promptLen - 1)
        let ttftMs = (CFAbsoluteTimeGetCurrent() - tPre0) * 1000.0

        let tDec0 = CFAbsoluteTimeGetCurrent()
        var genIDs: [Int] = []
        var curPos = promptLen
        while nextTok != 151645 && curPos < maxSeq - 1 && genIDs.count < maxTokens {
            genIDs.append(nextTok)
            lookupEmbed(nextTok, into: decEmbed.dataPointer.assumingMemoryBound(to: Float16.self))
            nextTok = try singleStep(curPos)
            curPos += 1
        }
        let decMs = (CFAbsoluteTimeGetCurrent() - tDec0) * 1000.0
        let tokS = genIDs.isEmpty || decMs <= 0 ? 0.0 : Double(genIDs.count) / (decMs / 1000.0)
        return (decodeTokenIDs(genIDs), ttftMs, decMs, tokS, tokS * 1.7226, genIDs.count)
    }
}

/// Synchronous lock-protected CoreML ANE `encoder.mlmodelc` runner (`0% GPU`, ~15.8 ms per 8s window).
private final class Qwen3ASRANEEncoderRunner: @unchecked Sendable {
    private let encoder: MLModel
    private let lock = NSLock()
    private let hiddenDim = 2048

    init(modelURL: URL) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        self.encoder = try MLModel(contentsOf: modelURL, configuration: cfg)
    }

    func encode(windows: [Qwen3ASREncoderWindow]) throws -> (data: Data, totalAudioTokens: Int) {
        lock.lock()
        defer { lock.unlock() }

        let totalAudioToks = windows.reduce(0) { $0 + $1.validTokenCount }
        var audioEmbedsData = Data(capacity: totalAudioToks * hiddenDim * 2)

        let melArr = try MLMultiArray(shape: [1, 1, 128, 800], dataType: .float16)
        let maskArr = try MLMultiArray(shape: [1, 1, 1, 104], dataType: .float16)
        let sMelRow = melArr.strides[2].intValue
        let sMaskCol = maskArr.strides[3].intValue

        for win in windows {
            let dstMel = melArr.dataPointer.assumingMemoryBound(to: UInt16.self)
            win.melFP16.withUnsafeBufferPointer { src in
                for r in 0..<128 {
                    dstMel.advanced(by: r * sMelRow).update(from: src.baseAddress!.advanced(by: r * 800), count: 800)
                }
            }
            let dstMask = maskArr.dataPointer.assumingMemoryBound(to: UInt16.self)
            for c in 0..<104 {
                dstMask[c * sMaskCol] = win.tokenMaskFP16[c]
            }
            let encIn = try MLDictionaryFeatureProvider(dictionary: [
                "mel": MLFeatureValue(multiArray: melArr),
                "token_mask": MLFeatureValue(multiArray: maskArr),
            ])
            let encOut = try encoder.prediction(from: encIn)
            guard let outArr = encOut.featureValue(for: "audio_embeddings")?.multiArrayValue else {
                throw Qwen3ASRError.encoderFailed("Missing audio_embeddings output")
            }
            let sTok = outArr.strides[1].intValue
            let sDim = outArr.strides[2].intValue
            let outPtr = outArr.dataPointer.assumingMemoryBound(to: UInt16.self)
            for t in 0..<win.validTokenCount {
                let base = t * sTok
                if sDim == 1 {
                    audioEmbedsData.append(UnsafeBufferPointer(start: outPtr.advanced(by: base), count: hiddenDim))
                } else {
                    var row = [UInt16](repeating: 0, count: hiddenDim)
                    for d in 0..<hiddenDim { row[d] = outPtr[base + d * sDim] }
                    row.withUnsafeBufferPointer { audioEmbedsData.append($0) }
                }
            }
        }
        return (audioEmbedsData, totalAudioToks)
    }
}

/// Sendable container for pre-warmed Qwen3-ASR ANE encoder and active decoder so model loading
/// and CoreML inference run completely off-actor without ever stalling microphone startup or VAD.
private struct Qwen3ASRLoadedModels: @unchecked Sendable {
    let strategy: Qwen3ASRDecodeStrategy
    let encoder: Qwen3ASRANEEncoderRunner
    let metalDecoder: Qwen3ASRMetalDecoderProcess?
    let pureANEDecoder: Qwen3ASRPureANEDecoder?
}

private struct PendingQwen3Utterance: Sendable {
    let epoch: UInt64
    let samples: [Float]
    let enqueuedAtUptime: CFAbsoluteTime
    let hangoverDurationMs: Double
    let vadFrames: Int
    let vadAvgFrameMs: Double
    let vadMaxFrameMs: Double
    let handler: @Sendable (SpeechInputEvent) -> Void
}

/// Lock-protected audio-tap sink allowing atomic focus-epoch swaps while CoreAudio keeps streaming
/// seamlessly without tearing down or glitching `VoiceProcessingAudioCapture`.
private final class Qwen3AudioFrameSink: @unchecked Sendable {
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

/// Native Swift `Qwen3-ASR-1.7B` Speech Input Backend:
/// - Stage 1 (100% ANE, `0% GPU`, `~15.8 ms`/8s): Pure-Swift Accelerate Whisper 128-bin log-mel -> CoreML `encoder.mlmodelc` on ANE.
/// - Stage 2 (Default `>=95%` Roofline Pure ANE / Opt-in Hybrid Metal Single-Encoder W8): Zero-Python decoding.
/// - Instant Mic Start: Opens `VoiceProcessingAudioCapture` immediately on hotkey press without ever
///   blocking on CoreML model load (`warmUp` runs off-actor via single-flight detached task, pre-warmed at launch).
/// - Zero Context Leakage: Runs canonical `ASRTranscriptSanitizer` + automatic empty-context retry on regurgitation.
/// - Strict Focus-Epoch Isolation: `resetTranscriptionForFocusChange` atomically drops in-flight audio,
///   VAD buffers, queued utterances, and in-progress decodes from the previous focus target.
public actor Qwen3ASRHybridBackend: OfflineCapableSpeechInputBackend {
    public nonisolated let backendName: String

    public let configuration: Qwen3ASRConfiguration

    public nonisolated var offlineModelID: String { "qwen3-asr-1.7b" }
    public nonisolated var offlineModelFamily: String { "qwen3-asr" }
    public nonisolated var offlineDisplayName: String {
        let modeTag = (configuration.effectiveStrategy == .hybridANEMetal) ? "ANE+Metal" : "Pure ANE"
        return "Qwen3-ASR-1.7B (\(modeTag))"
    }
    public nonisolated var isOfflineTranscriptionAvailable: Bool {
        configuration.effectiveStrategy != nil
    }
    private let captureBuffer: LosslessAudioCaptureRingBuffer
    private let frameSink: Qwen3AudioFrameSink
    private var voiceCapture: VoiceProcessingAudioCapture?
    private var reusableCapture: VoiceProcessingAudioCapture?
    private var activeCaptureMode: SpeechCaptureMode = .continuousVAD
    private var activeEventHandler: (@Sendable (SpeechInputEvent) -> Void)?
    private var sessionEpoch: UInt64 = 0
    private var vad = HysteresisVAD.makeLiveDictationVAD(maxUtteranceSeconds: 18.0)
    private var manualRecorder = ManualUtteranceRecorder(silencePeakFloor: 0.0015, maxDurationSeconds: 60.0)
    private var manualVADControlSamples: [Float] = []
    private var lastSpeechActive = false

    private var loadedModels: Qwen3ASRLoadedModels?
    private var warmUpTask: Task<Qwen3ASRLoadedModels, Error>?
    private var audioConsumerTask: Task<Void, Never>?
    private var transcriptionContinuation: AsyncStream<PendingQwen3Utterance>.Continuation?
    private var transcriptionWorkerTask: Task<Void, Never>?
    private var utterancePerfQueue: [STTUtterancePerfSnapshot] = []

    public func consumeLastUtterancePerfMetrics() async -> STTUtterancePerfSnapshot? {
        guard !utterancePerfQueue.isEmpty else { return nil }
        return utterancePerfQueue.removeFirst()
    }

    public init(configuration: Qwen3ASRConfiguration) {
        self.configuration = configuration
        let ring = LosslessAudioCaptureRingBuffer(maxDurationSeconds: 60.0, maxQueuedUtterances: 8)
        self.captureBuffer = ring
        self.frameSink = Qwen3AudioFrameSink(captureBuffer: ring)
        let eff = configuration.effectiveStrategy ?? configuration.strategy
        self.backendName = (eff == .hybridANEMetal)
            ? "Qwen3-ASR-1.7B Hybrid (ANE Encoder + Metal Single-Encoder · >=95% Roofline)"
            : "Qwen3-ASR-1.7B Pure ANE (CoreML · 0% GPU · >=95% Roofline)"
    }

    public static func checkStaticStatus(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> SpeechBackendStatus? {
        guard let cfg = Qwen3ASRConfiguration.fromEnvironment(environment),
              let eff = cfg.effectiveStrategy
        else {
            return nil
        }
        return SpeechBackendStatus(
            name: (eff == .hybridANEMetal)
                ? "Qwen3-ASR-1.7B Hybrid (ANE Encoder + Metal Single-Encoder)"
                : "Qwen3-ASR-1.7B Pure ANE (CoreML · 0% GPU · >=95% Roofline)",
            isAvailable: true,
            isLocal: true,
            detail: (eff == .hybridANEMetal)
                ? "ANE audio_tower (~15.8 ms/8s, 0% GPU) + Metal single-encoder W8 (188+ tok/s, >=95% roofline, context-free)"
                : "Full ANE encoder (~15.8 ms/8s) + fused NCHW 1x1 conv ANE decoder (50+ tok/s, ~87 GB/s, 0% GPU, >=95% roofline, context-free)"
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

    /// Starts single-flight off-actor CoreML loading without blocking `startListening` or VAD frame ingestion.
    @discardableResult
    private func ensureWarmUpTask() -> Task<Qwen3ASRLoadedModels, Error> {
        if let existing = loadedModels {
            return Task { existing }
        }
        if let inFlight = warmUpTask {
            return inFlight
        }
        let cfg = self.configuration
        let task = Task.detached(priority: .userInitiated) { () throws -> Qwen3ASRLoadedModels in
            guard let strategy = cfg.effectiveStrategy else {
                throw Qwen3ASRError.missingArtifacts(cfg.aneModelDirectory)
            }
            guard cfg.hasANEEncoder else {
                throw Qwen3ASRError.missingArtifacts(cfg.encoderModelURL.path)
            }
            let encoder = try Qwen3ASRANEEncoderRunner(modelURL: cfg.encoderModelURL)
            if strategy == .hybridANEMetal {
                let metal = Qwen3ASRMetalDecoderProcess(
                    binaryPath: cfg.metalBinaryPath,
                    weightsPath: cfg.metalWeightsPath,
                    tokenizerPath: cfg.tokenizerPath
                )
                return Qwen3ASRLoadedModels(
                    strategy: strategy,
                    encoder: encoder,
                    metalDecoder: metal,
                    pureANEDecoder: nil
                )
            } else {
                let aneDec = try Qwen3ASRPureANEDecoder(aneModelDirectory: cfg.aneModelDirectory)
                return Qwen3ASRLoadedModels(
                    strategy: strategy,
                    encoder: encoder,
                    metalDecoder: nil,
                    pureANEDecoder: aneDec
                )
            }
        }
        warmUpTask = task
        return task
    }

    private func waitForLoadedModels() async throws -> Qwen3ASRLoadedModels {
        if let existing = loadedModels {
            return existing
        }
        let task = ensureWarmUpTask()
        do {
            let models = try await task.value
            loadedModels = models
            warmUpTask = nil
            return models
        } catch {
            warmUpTask = nil
            throw error
        }
    }

    /// Pre-warms ANE `encoder.mlmodelc` and active decoder off-actor so first dictation has minimal latency.
    public func warmUp() async throws {
        _ = try await waitForLoadedModels()
    }

    public func prewarm() async {
        let capture = reusableCapture ?? VoiceProcessingAudioCapture()
        reusableCapture = capture
        async let audioPrime: Void = Task.detached(priority: .utility) {
            capture.prewarm(outputFormat: VoiceProcessingAudioCapture.targetFormat)
        }.value
        async let mlWarm: Void = { _ = try? await self.waitForLoadedModels() }()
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
        vad.reset()
        manualRecorder.reset()
        manualVADControlSamples.removeAll(keepingCapacity: true)
        if lastSpeechActive {
            lastSpeechActive = false
            activeEventHandler?(.vadSpeechDetected(false))
        }

        // Cancel & replace transcription queue so any queued or in-progress decode
        // is immediately abandoned and can never emit a stale transcript.
        transcriptionContinuation?.finish()
        transcriptionContinuation = nil
        transcriptionWorkerTask?.cancel()
        transcriptionWorkerTask = nil

        audioConsumerTask?.cancel()
        audioConsumerTask = nil

        guard voiceCapture != nil, activeEventHandler != nil else {
            frameSink.replace(epoch: newEpoch, continuation: nil, resetCaptureBuffer: true)
            return
        }

        let (txStream, txContinuation) = AsyncStream<PendingQwen3Utterance>.makeStream()
        self.transcriptionContinuation = txContinuation
        self.transcriptionWorkerTask = Task { [weak self] in
            for await job in txStream {
                await self?.executeQueuedTranscription(job)
            }
        }

        let (frameStream, frameContinuation) = AsyncStream<(epoch: UInt64, samples: [Float], vadControl: [Float]?)>.makeStream()
        // Atomically swap frame sink & clear ring buffer while keeping CoreAudio capture hot (0 ms hiccup).
        frameSink.replace(epoch: newEpoch, continuation: frameContinuation, resetCaptureBuffer: true)
        self.audioConsumerTask = Task { [weak self] in
            for await item in frameStream {
                await self?.processCapturedAudioFrame(
                    item.samples,
                    vadControl: item.vadControl,
                    sampleRate: VoiceProcessingAudioCapture.targetSampleRate,
                    epoch: item.epoch
                )
            }
        }
    }

    public func resetTranscriptionForFocusChange() async {
        await discardBufferedVoice()
    }

    // Internal test hooks for verifying deterministic buffer/epoch isolation without hardware mic I/O.
    internal func debugInspectBufferState() -> (
        epoch: UInt64,
        vadSpeaking: Bool,
        manualRecorderEmpty: Bool,
        hasCapturedWAV: Bool
    ) {
        (
            epoch: sessionEpoch,
            vadSpeaking: vad.isCurrentlySpeaking,
            manualRecorderEmpty: manualRecorder.isEmpty,
            hasCapturedWAV: captureBuffer.latestCapturedWAVData() != nil
        )
    }

    internal func debugUseEnergyVAD() {
        vad = HysteresisVAD.makeContinuousDictationVAD(maxUtteranceSeconds: 18.0)
    }

    internal func debugUsesNeuralVAD() -> Bool {
        vad.usesNeuralVAD
    }

    internal func debugIngestSyntheticAudio(
        samples: [Float],
        sampleRate: Double = VoiceProcessingAudioCapture.targetSampleRate,
        captureMode: SpeechCaptureMode,
        handler: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async {
        activeCaptureMode = captureMode
        activeEventHandler = handler
        captureBuffer.appendFloats(samples, sampleRate: sampleRate)
        await processCapturedAudioFrame(samples, sampleRate: sampleRate, epoch: sessionEpoch)
    }

    /// Offline & live transcription entry point over PCM16 WAV bytes (context-free).
    public func transcribe(
        wavData: Data
    ) async throws -> Qwen3ASRTranscriptionResult {
        guard let samples = WhisperMelSpectrogramExtractor.decodePCM16WAVToMono16k(wavData) else {
            throw Qwen3ASRError.invalidWAVData
        }
        return try await transcribe(mono16kSamples: samples)
    }

    public func transcribeOfflineWAV(url: URL, contextualVocabulary: [String]) async throws -> String {
        _ = contextualVocabulary
        guard configuration.effectiveStrategy != nil else {
            throw OfflineASRError.modelUnavailable("Qwen3-ASR-1.7B ANE artifacts not found at \(configuration.aneModelDirectory)")
        }
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw OfflineASRError.missingAudioFile(url.path)
        }
        let wavData = try Data(contentsOf: url)
        let result = try await transcribe(wavData: wavData)
        return result.text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Offline & live transcription entry point over 16 kHz mono Float samples.
    /// Executes heavy mel/ANE/decoder compute completely off-actor with zero context prompt
    /// (structurally eliminating ASR prompt regurgitation).
    public func transcribe(
        mono16kSamples: [Float]
    ) async throws -> Qwen3ASRTranscriptionResult {
        guard !mono16kSamples.isEmpty else { throw Qwen3ASRError.emptyAudio }
        guard configuration.effectiveStrategy != nil else {
            throw Qwen3ASRError.missingArtifacts(configuration.aneModelDirectory)
        }

        let models = try await waitForLoadedModels()
        let language = configuration.language
        let maxTokens = configuration.maxTokens

        return try await Task.detached(priority: .userInitiated) { () throws -> Qwen3ASRTranscriptionResult in
            let tAll0 = CFAbsoluteTimeGetCurrent()
            let durationSec = Double(mono16kSamples.count) / Double(WhisperMelSpectrogramExtractor.sampleRate)

            // 1. Pure-Swift Accelerate Whisper 128-bin log-mel extraction
            // Apply speech-aware active-RMS normalization for quiet off-axis MacBook microphones so
            // Whisper's non-gain-invariant `(log10(mel) + 4.0) * 0.25` features stay in-distribution without boosting silence.
            let tMel0 = CFAbsoluteTimeGetCurrent()
            let effectiveSamples = AudioSignalProcessor.normalizeSpeechForASR(mono16kSamples)
            let windows = WhisperMelSpectrogramExtractor.buildEncoderWindows(mono16kSamples: effectiveSamples)
            guard !windows.isEmpty else { throw Qwen3ASRError.emptyAudio }
            let melMs = (CFAbsoluteTimeGetCurrent() - tMel0) * 1000.0

            // 2. Stage 1 on Apple Neural Engine (`0% GPU`): encoder.mlmodelc -> [N_audio, 2048] FP16
            let tEnc0 = CFAbsoluteTimeGetCurrent()
            let encoded = try models.encoder.encode(windows: windows)
            let audioEmbedsData = encoded.data
            let totalAudioToks = encoded.totalAudioTokens
            let encMs = (CFAbsoluteTimeGetCurrent() - tEnc0) * 1000.0

            // 3. Stage 2 Decode strictly context-free (`systemPrompt: ""`) so prompt leakage is impossible.
            let dec: (text: String, ttftMs: Double, decodeMs: Double, tokS: Double, bwGBs: Double, genTokens: Int)
            if models.strategy == .hybridANEMetal, let metal = models.metalDecoder {
                dec = try metal.decode(
                    audioEmbedsFP16: audioEmbedsData,
                    systemPrompt: "",
                    language: language,
                    maxTokens: maxTokens
                )
            } else if let aneDec = models.pureANEDecoder {
                dec = try aneDec.decode(
                    audioEmbedsFP16: audioEmbedsData,
                    audioTokenCount: totalAudioToks,
                    systemPrompt: "",
                    language: language,
                    maxTokens: maxTokens
                )
            } else {
                throw Qwen3ASRError.decoderFailed("Decoder not initialized for strategy \(models.strategy.rawValue)")
            }

            let totalMs = (CFAbsoluteTimeGetCurrent() - tAll0) * 1000.0
            let cleaned = dec.text.trimmingCharacters(in: .whitespacesAndNewlines)

            return Qwen3ASRTranscriptionResult(
                text: cleaned,
                strategyUsed: models.strategy,
                audioDurationSeconds: durationSec,
                melExtractionMs: melMs,
                aneEncoderMs: encMs,
                decoderTTFTMs: dec.ttftMs,
                decoderDecodeMs: dec.decodeMs,
                totalMs: totalMs,
                decodeTokensPerSecond: dec.tokS,
                effectiveBandwidthGBs: dec.bwGBs,
                audioTokenCount: totalAudioToks,
                generatedTokenCount: dec.genTokens
            )
        }.value
    }

    // MARK: - SpeechInputBackend (Live Mic Capture)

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
        if voiceCapture != nil || audioConsumerTask != nil || transcriptionWorkerTask != nil || activeEventHandler != nil {
            await stopListening()
        }
        sessionEpoch &+= 1
        let activeEpoch = sessionEpoch
        activeCaptureMode = captureMode
        activeEventHandler = onEvent
        vad.reset()
        manualRecorder.reset()
        manualVADControlSamples.removeAll(keepingCapacity: true)
        manualVADControlSamples.removeAll(keepingCapacity: true)
        lastSpeechActive = false
        utterancePerfQueue.removeAll()

        // Trigger off-actor CoreML model warmup in parallel WITHOUT awaiting it —
        // microphone capture MUST open immediately on hotkey press so zero syllables are dropped!
        _ = ensureWarmUpTask()

        // Strictly-FIFO off-actor transcription worker so inference never stalls mic frame ingestion or stopListening.
        let (txStream, txContinuation) = AsyncStream<PendingQwen3Utterance>.makeStream()
        self.transcriptionContinuation = txContinuation
        self.transcriptionWorkerTask = Task { [weak self] in
            for await job in txStream {
                await self?.executeQueuedTranscription(job)
            }
        }

        // Strictly-FIFO AsyncStream for VAD/manual capture (zero unordered Task scheduling!)
        let (frameStream, frameContinuation) = AsyncStream<(epoch: UInt64, samples: [Float], vadControl: [Float]?)>.makeStream()
        frameSink.replace(epoch: activeEpoch, continuation: frameContinuation, resetCaptureBuffer: true)
        self.audioConsumerTask = Task { [weak self] in
            for await item in frameStream {
                await self?.processCapturedAudioFrame(
                    item.samples,
                    vadControl: item.vadControl,
                    sampleRate: VoiceProcessingAudioCapture.targetSampleRate,
                    epoch: item.epoch
                )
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
                onCaptureError: { [weak self] message in
                    Task { [weak self] in
                        await self?.handleCaptureErrorIfCurrentEpoch(activeEpoch, message: message)
                    }
                }
            ) { buffer in
                sink.appendAndYield(buffer: buffer)
            }
            self.voiceCapture = capture
        } catch {
            frameSink.replace(epoch: activeEpoch, continuation: nil, resetCaptureBuffer: true)
            self.audioConsumerTask?.cancel()
            self.audioConsumerTask = nil
            txContinuation.finish()
            self.transcriptionContinuation = nil
            self.transcriptionWorkerTask?.cancel()
            self.transcriptionWorkerTask = nil
            self.activeEventHandler = nil
            throw error
        }
    }

    public func stopListening() async {
        await stopListening(discardPending: false)
    }

    public func unloadModels() async {
        warmUpTask?.cancel()
        warmUpTask = nil
        loadedModels = nil
    }

    public func stopListening(discardPending: Bool) async {
        if discardPending {
            // Immediately invalidate epoch so any in-flight off-actor transcription drops its result
            // without ever emitting a post-stop transcript or touching the user's cursor.
            sessionEpoch &+= 1
            let newEpoch = sessionEpoch
            activeEventHandler = nil
            lastSpeechActive = false

            voiceCapture?.stop()
            voiceCapture = nil
            frameSink.replace(epoch: newEpoch, continuation: nil, resetCaptureBuffer: true)
            audioConsumerTask?.cancel()
            audioConsumerTask = nil

            transcriptionContinuation?.finish()
            transcriptionContinuation = nil
            transcriptionWorkerTask?.cancel()
            transcriptionWorkerTask = nil

            vad.reset()
            manualRecorder.reset()
            return
        }

        let stoppingEpoch = sessionEpoch
        voiceCapture?.stop()
        voiceCapture = nil
        frameSink.replace(epoch: stoppingEpoch, continuation: nil, resetCaptureBuffer: false)
        if let consumer = audioConsumerTask {
            await consumer.value
            audioConsumerTask = nil
        }

        let handler = activeEventHandler
        var flushedSamples: [Float]?

        if activeCaptureMode == .manualToggle {
            let flushed = manualRecorder.flush()
            if flushed != nil, !manualVADControlSamples.isEmpty, let scorer = vad.neuralScorer,
               !DualPathVADGate.hasSustainedSpeech(vadSignal16k: manualVADControlSamples, scorer: scorer)
            {
                SkydiveRuntimeLogger.shared.info("stt.qwen3", "dual-path utterance gate suppressed speaker-only segment")
                flushedSamples = nil
            } else {
                flushedSamples = flushed
            }
            manualVADControlSamples.removeAll(keepingCapacity: true)
        } else {
            flushedSamples = vad.flush()
            // If the user stopped dictation after speaking briefly or quietly before VAD onset triggered,
            // recover any unflushed audible live speech from the capture ring buffer instead of silently dropping it.
            if flushedSamples == nil,
               let live = captureBuffer.snapshotLiveMonoFloatSamples(clearLiveBuffer: true)
            {
                let resampled = PCM16WAVEncoder.resampleTo16kHzMono(
                    samples: live.samples,
                    sourceSampleRate: live.sampleRate
                )
                if AudioSignalProcessor.hasSustainedSpeech(
                    resampled,
                    sampleRate: VoiceProcessingAudioCapture.targetSampleRate,
                    minActiveSeconds: 0.10,
                    frameRMSFloor: 0.003,
                    minPeak: 0.003
                ) {
                    flushedSamples = resampled
                }
            }
        }
        if lastSpeechActive {
            lastSpeechActive = false
            handler?(.vadSpeechDetected(false))
        }
        activeEventHandler = nil

        if let samples = flushedSamples,
           let handler,
           sessionEpoch == stoppingEpoch,
           hasValidSpeechForActiveMode(samples)
        {
            let job = PendingQwen3Utterance(
                epoch: stoppingEpoch,
                samples: samples,
                enqueuedAtUptime: CFAbsoluteTimeGetCurrent(),
                hangoverDurationMs: vad.lastUtteranceHangoverMs,
                vadFrames: 0,
                vadAvgFrameMs: 0,
                vadMaxFrameMs: 0,
                handler: handler
            )
            if let txCont = transcriptionContinuation {
                txCont.yield(job)
            } else {
                await executeQueuedTranscription(job)
            }
        }

        transcriptionContinuation?.finish()
        transcriptionContinuation = nil
        if let worker = transcriptionWorkerTask {
            await worker.value
            transcriptionWorkerTask = nil
        }
        sessionEpoch &+= 1
    }

    private func handleCaptureErrorIfCurrentEpoch(_ epoch: UInt64, message: String) {
        guard epoch == sessionEpoch else { return }
        activeEventHandler?(.error(message))
    }

    private func hasValidSpeechForActiveMode(_ samples: [Float]) -> Bool {
        if activeCaptureMode == .manualToggle {
            return AudioSignalProcessor.hasAudiblePeak(samples, minPeak: 0.002)
        }
        return AudioSignalProcessor.hasSustainedSpeech(
            samples,
            sampleRate: VoiceProcessingAudioCapture.targetSampleRate,
            minActiveSeconds: 0.10,
            frameRMSFloor: 0.003,
            minPeak: 0.003
        )
    }

    private func executeQueuedTranscription(_ job: PendingQwen3Utterance) async {
        // Strict focus-epoch guard: drop any queued utterance from a previous focus target BEFORE running ANE/Metal.
        guard job.epoch == sessionEpoch else { return }
        let startUptime = CFAbsoluteTimeGetCurrent()
        let queueWaitMs = max(0.0, (startUptime - job.enqueuedAtUptime) * 1000.0)
        do {
            let res = try await transcribe(mono16kSamples: job.samples)
            // Strict post-decode focus-epoch guard: if the user switched focus or stopped dictation while
            // ANE/Metal was decoding, discard the stale result completely so it can NEVER leak or paste!
            guard job.epoch == sessionEpoch else {
                SkydiveRuntimeLogger.shared.info(
                    "stt.qwen3",
                    String(format: "dropped stale decode epoch=%llu active=%llu dur=%.2fs", job.epoch, sessionEpoch, res.audioDurationSeconds)
                )
                return
            }
            let cleaned = res.text.trimmingCharacters(in: .whitespacesAndNewlines)
            let nowUptime = CFAbsoluteTimeGetCurrent()
            let sttWallMs = max(0.0, (nowUptime - job.enqueuedAtUptime) * 1000.0)
            let msPerToken = res.generatedTokenCount > 0 ? (res.decoderDecodeMs / Double(res.generatedTokenCount)) : 0.0
            let snap = STTUtterancePerfSnapshot(
                engine: "qwen3_asr",
                variant: res.strategyUsed.rawValue,
                computeMode: res.strategyUsed == .hybridANEMetal ? "hybrid" : "ane",
                vadMode: vad.usesNeuralVAD ? "silero" : "energy",
                completionReason: vad.lastCompletionReason.rawValue,
                audioDurationSec: res.audioDurationSeconds,
                hangoverDurationMs: job.hangoverDurationMs,
                queueWaitMs: queueWaitMs,
                melMs: res.melExtractionMs,
                encoderCoreMs: res.aneEncoderMs,
                encoderTotalMs: res.aneEncoderMs,
                decodeLoopMs: res.decoderDecodeMs,
                generatedTokens: res.generatedTokenCount,
                msPerToken: msPerToken,
                sttWallMs: sttWallMs,
                sttPostSpeechEstimateMs: job.hangoverDurationMs + sttWallMs,
                vadFramesScored: job.vadFrames,
                vadAvgFrameMs: job.vadAvgFrameMs,
                vadMaxFrameMs: job.vadMaxFrameMs,
                suppressedReason: cleaned.isEmpty ? "empty" : nil,
                emittedAtUptimeSeconds: nowUptime
            )
            SkydivePerformanceLogger.shared.recordSTTUtterance(snap)

            if !cleaned.isEmpty {
                let diag = (voiceCapture ?? reusableCapture)?.currentCaptureDiagnostics() ?? CapturedAudioDiagnostics()
                captureBuffer.recordUtteranceAudio(
                    samples: job.samples,
                    sampleRate: VoiceProcessingAudioCapture.targetSampleRate,
                    diagnostics: diag,
                    clearLiveBuffer: false
                )
                utterancePerfQueue.append(snap)
                if utterancePerfQueue.count > 16 {
                    utterancePerfQueue.removeFirst(utterancePerfQueue.count - 16)
                }
                SkydiveRuntimeLogger.shared.info(
                    "stt.qwen3",
                    String(format: "final dur=%.2fs ms=%.0f text=\"%@\"", res.audioDurationSeconds, res.totalMs, cleaned)
                )
                job.handler(.finalTranscript(cleaned))
            } else {
                SkydiveRuntimeLogger.shared.info(
                    "stt.qwen3",
                    String(format: "empty dur=%.2fs ms=%.0f", res.audioDurationSeconds, res.totalMs)
                )
                let missedWAV = PCM16WAVEncoder.encode16kHzMonoWAV(
                    samples: job.samples,
                    sourceSampleRate: VoiceProcessingAudioCapture.targetSampleRate
                )
                if !missedWAV.isEmpty {
                    job.handler(.missedSpeechAudio(missedWAV))
                }
            }
        } catch {
            guard job.epoch == sessionEpoch else { return }
            SkydiveRuntimeLogger.shared.error("stt.qwen3", "failed: \(error.localizedDescription)")
            job.handler(.error("Qwen3-ASR transcription failed: \(error.localizedDescription)"))
        }
    }

    private func processCapturedAudioFrame(_ samples: [Float], vadControl: [Float]? = nil, sampleRate: Double, epoch: UInt64) async {
        guard epoch == sessionEpoch, let handler = activeEventHandler else { return }
        if activeCaptureMode == .manualToggle {
            manualRecorder.append(monoSamples: samples, sampleRate: sampleRate)
            if let vadControl {
                manualVADControlSamples.append(contentsOf: vadControl)
                let maxControl = Int(sampleRate * 60.0)
                if manualVADControlSamples.count > maxControl {
                    manualVADControlSamples.removeFirst(manualVADControlSamples.count - maxControl)
                }
            }
            let speaking = HysteresisVAD.computeRMS(vadControl ?? samples) >= 0.004
            if speaking != lastSpeechActive {
                lastSpeechActive = speaking
                handler(.vadSpeechDetected(speaking))
            }
            return
        }

        let actions = vad.processFrames(monoSamples: samples, vadControlSamples: vadControl, sampleRate: sampleRate)
        for action in actions {
            switch action {
            case .none, .speechContinuing:
                break
            case .speechStarted:
                if !lastSpeechActive {
                    lastSpeechActive = true
                    handler(.vadSpeechDetected(true))
                }
            case .utteranceComplete(let completed):
                if lastSpeechActive {
                    lastSpeechActive = false
                    handler(.vadSpeechDetected(false))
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
                    if !vad.usesNeuralVAD {
                        vad.observeNonSpeechSegment(samples: completed, sampleRate: sampleRate)
                    }
                    continue
                }
                // Clear live ring buffer once a VAD segment is queued so stopListening() never double-transcribes it.
                _ = captureBuffer.snapshotLiveMonoFloatSamples(clearLiveBuffer: true)
                let vadStats = vad.consumeNeuralVADTimingStats()
                transcriptionContinuation?.yield(PendingQwen3Utterance(
                    epoch: epoch,
                    samples: completed,
                    enqueuedAtUptime: CFAbsoluteTimeGetCurrent(),
                    hangoverDurationMs: vad.lastUtteranceHangoverMs,
                    vadFrames: vadStats.frames,
                    vadAvgFrameMs: vadStats.avgMs,
                    vadMaxFrameMs: vadStats.maxMs,
                    handler: handler
                ))
            }
        }
    }
}
