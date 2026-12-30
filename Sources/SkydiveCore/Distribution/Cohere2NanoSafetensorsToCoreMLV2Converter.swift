import Accelerate
import CoreML
import Foundation

/// Encoder static bucket specification for Cohere Transcribe 2 Nano CoreML V2.
public struct CohereEncoderBucketSpec: Codable, Sendable, Equatable {
    public let name: String
    public let tMel: Int
    public let tEnc: Int

    public init(name: String, tMel: Int, tEnc: Int) {
        self.name = name
        self.tMel = tMel
        self.tEnc = tEnc
    }

    enum CodingKeys: String, CodingKey {
        case name
        case tMel = "t_mel"
        case tEnc = "t_enc"
    }
}

/// Architectural layout for Skydive's pure-Swift Cohere Transcribe 2 Nano CoreML V2 converter.
public struct Cohere2NanoV2ModelLayout: Sendable, Equatable {
    public let modelID: String
    public let numMelBins: Int
    public let subChannels: Int
    public let subFactor: Int
    public let encDim: Int
    public let encFF: Int
    public let encHeads: Int
    public let encLayers: Int
    public let encConvKernel: Int
    public let decDim: Int
    public let decFF: Int
    public let decHeads: Int
    public let decKVHeads: Int
    public let decHeadDim: Int
    public let decLayers: Int
    public let vocabSize: Int
    public let maxEncFrames: Int
    public let maxDecSeq: Int
    public let prefillT: Int
    public let ropeTheta: Double
    public let encoderBuckets: [CohereEncoderBucketSpec]
    public let quantizeEncoderInt8: Bool
    public let quantizeDecoderInt8: Bool
    public let quantizeWeightThresholdElements: Int

    public var encHeadDim: Int { encDim / encHeads }

    public init(
        modelID: String = "CohereLabs/cohere-transcribe-2.0-nano",
        numMelBins: Int,
        subChannels: Int,
        subFactor: Int = 8,
        encDim: Int,
        encFF: Int,
        encHeads: Int,
        encLayers: Int,
        encConvKernel: Int = 9,
        decDim: Int,
        decFF: Int,
        decHeads: Int,
        decKVHeads: Int,
        decHeadDim: Int,
        decLayers: Int,
        vocabSize: Int,
        maxEncFrames: Int,
        maxDecSeq: Int,
        prefillT: Int = 6,
        ropeTheta: Double = 10_000.0,
        encoderBuckets: [CohereEncoderBucketSpec],
        quantizeEncoderInt8: Bool = true,
        quantizeDecoderInt8: Bool = false,
        quantizeWeightThresholdElements: Int = 200_000
    ) {
        self.modelID = modelID
        self.numMelBins = numMelBins
        self.subChannels = subChannels
        self.subFactor = subFactor
        self.encDim = encDim
        self.encFF = encFF
        self.encHeads = encHeads
        self.encLayers = encLayers
        self.encConvKernel = encConvKernel
        self.decDim = decDim
        self.decFF = decFF
        self.decHeads = decHeads
        self.decKVHeads = decKVHeads
        self.decHeadDim = decHeadDim
        self.decLayers = decLayers
        self.vocabSize = vocabSize
        self.maxEncFrames = maxEncFrames
        self.maxDecSeq = maxDecSeq
        self.prefillT = prefillT
        self.ropeTheta = ropeTheta
        self.encoderBuckets = encoderBuckets
        self.quantizeEncoderInt8 = quantizeEncoderInt8
        self.quantizeDecoderInt8 = quantizeDecoderInt8
        self.quantizeWeightThresholdElements = quantizeWeightThresholdElements
    }

    public static let cohere2Nano = Cohere2NanoV2ModelLayout(
        modelID: "CohereLabs/cohere-transcribe-2.0-nano",
        numMelBins: 128,
        subChannels: 256,
        subFactor: 8,
        encDim: 768,
        encFF: 2304,
        encHeads: 8,
        encLayers: 24,
        encConvKernel: 9,
        decDim: 1024,
        decFF: 3072,
        decHeads: 8,
        decKVHeads: 4,
        decHeadDim: 128,
        decLayers: 4,
        vocabSize: 16384,
        maxEncFrames: 440,
        maxDecSeq: 192,
        prefillT: 6,
        ropeTheta: 10_000.0,
        encoderBuckets: [
            CohereEncoderBucketSpec(name: "encode_10s", tMel: 1024, tEnc: 128),
            CohereEncoderBucketSpec(name: "encode_20s", tMel: 2048, tEnc: 256),
            CohereEncoderBucketSpec(name: "encode_35s", tMel: 3520, tEnc: 440),
        ],
        quantizeEncoderInt8: true,
        quantizeDecoderInt8: false,
        quantizeWeightThresholdElements: 200_000
    )

    public func validate() throws {
        guard !modelID.isEmpty else {
            throw Cohere2NanoConversionError.invalidLayout("modelID must be non-empty")
        }
        guard numMelBins > 0, subFactor > 0, numMelBins % subFactor == 0, subChannels > 0 else {
            throw Cohere2NanoConversionError.invalidLayout("numMelBins must be divisible by subFactor")
        }
        guard encDim > 0, encFF > 0, encHeads > 0, encDim % encHeads == 0, encHeadDim % 2 == 0 else {
            throw Cohere2NanoConversionError.invalidLayout("Invalid encoder dims")
        }
        guard encLayers > 0, encConvKernel > 0, encConvKernel % 2 == 1 else {
            throw Cohere2NanoConversionError.invalidLayout("encLayers must be positive and encConvKernel odd")
        }
        guard decDim > 0, decFF > 0, decHeads > 0, decKVHeads > 0, decHeads % decKVHeads == 0, decHeadDim > 0, decHeadDim % 2 == 0 else {
            throw Cohere2NanoConversionError.invalidLayout("Invalid decoder GQA dims")
        }
        guard decLayers > 0, vocabSize > 0, maxEncFrames > 0, maxDecSeq > 0, prefillT > 0, prefillT <= maxDecSeq else {
            throw Cohere2NanoConversionError.invalidLayout("Invalid decoder sequence/vocab dims")
        }
        guard !encoderBuckets.isEmpty else {
            throw Cohere2NanoConversionError.invalidLayout("encoderBuckets must be non-empty")
        }
        for bucket in encoderBuckets {
            let t1 = CohereMelSpectrogramExtractor.convOutLen(bucket.tMel)
            let t2 = CohereMelSpectrogramExtractor.convOutLen(t1)
            let t3 = CohereMelSpectrogramExtractor.convOutLen(t2)
            guard t3 == bucket.tEnc, bucket.tEnc <= maxEncFrames else {
                throw Cohere2NanoConversionError.invalidLayout(
                    "Bucket '\(bucket.name)' tMel=\(bucket.tMel) yields tEnc=\(t3), expected \(bucket.tEnc) <= \(maxEncFrames)"
                )
            }
        }
    }
}

/// Typed errors emitted by `Cohere2NanoSafetensorsToCoreMLV2Converter`.
public enum Cohere2NanoConversionError: Error, LocalizedError, Sendable, Equatable {
    case invalidLayout(String)
    case invalidHeader(String)
    case missingTensor(String)
    case unexpectedDType(tensor: String, actual: String)
    case unexpectedShape(tensor: String, expected: [Int], actual: [Int])
    case invalidOffsets(tensor: String)
    case compilationFailed(model: String, detail: String)
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .invalidLayout(let d): return "Invalid Cohere 2 Nano layout: \(d)"
        case .invalidHeader(let d): return "Invalid safetensors header: \(d)"
        case .missingTensor(let n): return "Missing required Cohere tensor: \(n)"
        case .unexpectedDType(let t, let a): return "Unsupported dtype '\(a)' for tensor '\(t)'"
        case .unexpectedShape(let t, let e, let a): return "Unexpected shape for '\(t)': expected \(e), got \(a)"
        case .invalidOffsets(let t): return "Invalid byte offsets for tensor '\(t)'"
        case .compilationFailed(let m, let d): return "Failed to compile \(m) with CoreML: \(d)"
        case .cancelled: return "Cohere 2 Nano CoreML conversion was cancelled"
        }
    }
}

/// Zero-Python, pure-Swift streaming converter turning Hugging Face `CohereLabs/cohere-transcribe-2.0-nano`
/// `model.safetensors` directly into Skydive's Pure-ANE multi-function CoreML V2 bundle:
/// - `CohereEncoder_v2.mlmodelc` (`encode_10s`, `encode_20s`, `encode_35s`) with folded BatchNorm & fused bridge Cross-KV
/// - `CohereDecoder_v2.mlmodelc` (`prefill`, `decode_b1`, `decode_b4`) with explicit KV cache I/O
/// - `decoder_token_embeddings.bin` (FP16 `[vocabSize, decDim]`)
/// - `cohere_ane_config.json`
public enum Cohere2NanoSafetensorsToCoreMLV2Converter {
    private static func mapError(_ error: Error) -> Error {
        guard let e = error as? CoreMLConversionError else { return error }
        switch e {
        case .invalidLayout(let d): return Cohere2NanoConversionError.invalidLayout(d)
        case .invalidHeader(let d): return Cohere2NanoConversionError.invalidHeader(d)
        case .missingTensor(let n): return Cohere2NanoConversionError.missingTensor(n)
        case .unexpectedDType(let t, let a): return Cohere2NanoConversionError.unexpectedDType(tensor: t, actual: a)
        case .unexpectedShape(let t, let exp, let act): return Cohere2NanoConversionError.unexpectedShape(tensor: t, expected: exp, actual: act)
        case .invalidOffsets(let t): return Cohere2NanoConversionError.invalidOffsets(tensor: t)
        case .compilationFailed(let m, let d): return Cohere2NanoConversionError.compilationFailed(model: m, detail: d)
        case .cancelled: return Cohere2NanoConversionError.cancelled
        }
    }

    /// Folds eval `BatchNorm1d` parameters into depthwise `Conv1d` weight & bias identically.
    public static func foldBatchNormIntoDepthwiseConv1D(
        convWeight: [Float],
        convBias: [Float]?,
        bnWeight: [Float],
        bnBias: [Float],
        bnRunningMean: [Float],
        bnRunningVar: [Float],
        channels: Int,
        kernelSize: Int,
        eps: Float = 1e-5
    ) -> (weight: [Float], bias: [Float]) {
        var wOut = [Float](repeating: 0, count: channels * kernelSize)
        var bOut = [Float](repeating: 0, count: channels)
        for c in 0..<channels {
            let v = max(0.0, bnRunningVar[c])
            let scale = bnWeight[c] / sqrt(v + eps)
            let b = convBias?[c] ?? 0.0
            bOut[c] = (b - bnRunningMean[c]) * scale + bnBias[c]
            let off = c * kernelSize
            for k in 0..<kernelSize {
                wOut[off + k] = convWeight[off + k] * scale
            }
        }
        return (wOut, bOut)
    }

    /// Algebraically fuses bias-free `encoder_bridge [decDim, encDim]` into decoder cross-attention
    /// `k_proj [decDim, decDim]` and `v_proj [decDim, decDim]` -> `[decDim, encDim]`.
    public static func foldEncoderBridgeIntoCrossKV(
        bridgeWeight: [Float],
        kWeight: [Float],
        vWeight: [Float],
        decDim: Int,
        encDim: Int
    ) -> (kFused: [Float], vFused: [Float]) {
        var kFused = [Float](repeating: 0, count: decDim * encDim)
        var vFused = [Float](repeating: 0, count: decDim * encDim)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            Int32(decDim), Int32(encDim), Int32(decDim),
            1.0, kWeight, Int32(decDim),
            bridgeWeight, Int32(encDim),
            0.0, &kFused, Int32(encDim)
        )
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            Int32(decDim), Int32(encDim), Int32(decDim),
            1.0, vWeight, Int32(decDim),
            bridgeWeight, Int32(encDim),
            0.0, &vFused, Int32(encDim)
        )
        return (kFused, vFused)
    }

    /// Computes exact RoPE `(cos, sin)` tables flattened `[seqLen, headDim]` in FP32.
    public static func buildRoPETables(
        seqLen: Int,
        headDim: Int,
        theta: Double = 10_000.0
    ) -> (cos: [Float], sin: [Float]) {
        let half = headDim / 2
        var invFreq = [Double](repeating: 0, count: half)
        for i in 0..<half {
            invFreq[i] = 1.0 / pow(theta, Double(2 * i) / Double(headDim))
        }
        var cosOut = [Float](repeating: 0, count: seqLen * headDim)
        var sinOut = [Float](repeating: 0, count: seqLen * headDim)
        for t in 0..<seqLen {
            let td = Double(t)
            let row = t * headDim
            for i in 0..<half {
                let angle = td * invFreq[i]
                let c = Float(cos(angle))
                let s = Float(sin(angle))
                cosOut[row + i] = c
                cosOut[row + half + i] = c
                sinOut[row + i] = s
                sinOut[row + half + i] = s
            }
        }
        return (cosOut, sinOut)
    }

    public static func convert(
        safetensorsURL: URL,
        outputDirectory: URL,
        layout: Cohere2NanoV2ModelLayout = .cohere2Nano,
        onProgress: (@Sendable (Double, String) -> Void)? = nil
    ) throws {
        do {
            try convertInner(
                safetensorsURL: safetensorsURL,
                outputDirectory: outputDirectory,
                layout: layout,
                onProgress: onProgress
            )
        } catch {
            throw mapError(error)
        }
    }

    private static func convertInner(
        safetensorsURL: URL,
        outputDirectory: URL,
        layout: Cohere2NanoV2ModelLayout,
        onProgress: (@Sendable (Double, String) -> Void)?
    ) throws {
        try layout.validate()
        let fm = FileManager.default
        try fm.createDirectory(at: outputDirectory, withIntermediateDirectories: true)

        let reader = try SafetensorsReader(url: safetensorsURL)
        defer { reader.close() }

        let tmpRoot = outputDirectory
            .deletingLastPathComponent()
            .appendingPathComponent(".cohere2-v2-build-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpRoot) }

        // 1. Export FP16 tied token embeddings [vocabSize, decDim].
        onProgress?(0.02, "Exporting Cohere 2 Nano token embeddings...")
        let embMeta = try reader.require(
            ["transf_decoder._decoder.embedding.token_embedding.weight"],
            expectedShape: [layout.vocabSize, layout.decDim]
        )
        try reader.exportAsFP16Binary(
            meta: embMeta,
            to: outputDirectory.appendingPathComponent("decoder_token_embeddings.bin")
        )
        if Task.isCancelled { throw Cohere2NanoConversionError.cancelled }

        // 2. Build & compile CohereDecoder_v2.mlmodelc (prefill, decode_b1, decode_b4).
        onProgress?(0.10, "Building CohereDecoder_v2 CoreML package...")
        let decPkgURL = tmpRoot.appendingPathComponent("CohereDecoder_v2.mlpackage", isDirectory: true)
        try buildDecoderPackage(reader: reader, layout: layout, packageURL: decPkgURL) { frac in
            onProgress?(0.10 + frac * 0.22, "Writing CohereDecoder_v2 weights...")
        }
        if Task.isCancelled { throw Cohere2NanoConversionError.cancelled }
        onProgress?(0.34, "Compiling CohereDecoder_v2 for Apple Neural Engine...")
        try CoreMLPackageInstaller.compileAndInstallMLModel(
            packageURL: decPkgURL,
            modelName: "CohereDecoder_v2",
            destinationDirectory: outputDirectory
        )
        try? fm.removeItem(at: decPkgURL)
        if Task.isCancelled { throw Cohere2NanoConversionError.cancelled }

        // 3. Build & compile CohereEncoder_v2.mlmodelc (encode_10s, encode_20s, encode_35s).
        onProgress?(0.48, "Building CohereEncoder_v2 CoreML package...")
        let encPkgURL = tmpRoot.appendingPathComponent("CohereEncoder_v2.mlpackage", isDirectory: true)
        try buildEncoderPackage(reader: reader, layout: layout, packageURL: encPkgURL) { frac in
            onProgress?(0.48 + frac * 0.30, "Writing CohereEncoder_v2 weights...")
        }
        if Task.isCancelled { throw Cohere2NanoConversionError.cancelled }
        onProgress?(0.80, "Compiling CohereEncoder_v2 for Apple Neural Engine...")
        try CoreMLPackageInstaller.compileAndInstallMLModel(
            packageURL: encPkgURL,
            modelName: "CohereEncoder_v2",
            destinationDirectory: outputDirectory
        )
        try? fm.removeItem(at: encPkgURL)

        // 4. Write cohere_ane_config.json matching Cohere2NanoANEConfiguration schema.
        let cfg: [String: Any] = [
            "schema": 1,
            "model_id": layout.modelID,
            "num_mel_bins": layout.numMelBins,
            "enc_dim": layout.encDim,
            "enc_layers": layout.encLayers,
            "enc_heads": layout.encHeads,
            "enc_head_dim": layout.encHeadDim,
            "dec_dim": layout.decDim,
            "dec_layers": layout.decLayers,
            "dec_heads": layout.decHeads,
            "dec_kv_heads": layout.decKVHeads,
            "dec_head_dim": layout.decHeadDim,
            "vocab_size": layout.vocabSize,
            "max_enc_frames": layout.maxEncFrames,
            "max_dec_seq": layout.maxDecSeq,
            "prefill_t": layout.prefillT,
            "encoder_buckets": layout.encoderBuckets.map {
                ["name": $0.name, "t_mel": $0.tMel, "t_enc": $0.tEnc] as [String: Any]
            },
            "encoder_quant": layout.quantizeEncoderInt8 ? "int8_per_channel" : "fp16",
            "decoder_quant": layout.quantizeDecoderInt8 ? "int8_per_channel" : "fp16",
        ]
        var data = try JSONSerialization.data(withJSONObject: cfg, options: [.prettyPrinted, .sortedKeys])
        data.append(0x0A)
        try data.write(to: outputDirectory.appendingPathComponent("cohere_ane_config.json"), options: .atomic)
        onProgress?(1.0, "Cohere 2 Nano Pure-ANE bundle ready")
    }

    // MARK: - Weight Ref Structs

    private struct EncoderSubsamplingRefs {
        let c0W: CoreMLWeightBlobRef
        let c0B: UInt64
        let c2W: CoreMLWeightBlobRef
        let c2B: UInt64
        let c3W: CoreMLWeightBlobRef
        let c3B: UInt64
        let c5W: CoreMLWeightBlobRef
        let c5B: UInt64
        let c6W: CoreMLWeightBlobRef
        let c6B: UInt64
        let out: CoreMLLinearBlobRefs
    }

    private struct EncoderSwiGLURefs {
        let gate: CoreMLLinearBlobRefs
        let up: CoreMLLinearBlobRefs
        let down: CoreMLLinearBlobRefs
    }

    private struct EncoderBlockRefs {
        let normFF1: UInt64
        let ff1: EncoderSwiGLURefs
        let normAttn: UInt64
        let qkv: CoreMLLinearBlobRefs
        let qNorm: UInt64
        let kNorm: UInt64
        let oProj: CoreMLLinearBlobRefs
        let normConv: UInt64
        let pw1: CoreMLLinearBlobRefs
        let dwW: CoreMLWeightBlobRef
        let dwB: UInt64
        let pw2: CoreMLLinearBlobRefs
        let normFF2: UInt64
        let ff2: EncoderSwiGLURefs
    }

    private struct EncoderWeightRefs {
        let sub: EncoderSubsamplingRefs
        let blocks: [EncoderBlockRefs]
        let finalNorm: UInt64
        let crossKVs: [CoreMLLinearBlobRefs]
        let crossKNorms: [UInt64]
        let bucketRoPE: [String: (cos: UInt64, sin: UInt64)]
    }

    private struct DecoderBlockRefs {
        let selfNorm: UInt64
        let selfQ: CoreMLLinearBlobRefs
        let selfKV: CoreMLLinearBlobRefs
        let selfQNorm: UInt64
        let selfKNorm: UInt64
        let selfO: CoreMLLinearBlobRefs
        let crossNorm: UInt64
        let crossQ: CoreMLLinearBlobRefs
        let crossQNorm: UInt64
        let crossO: CoreMLLinearBlobRefs
        let ffnNorm: UInt64
        let gate: CoreMLLinearBlobRefs
        let up: CoreMLLinearBlobRefs
        let down: CoreMLLinearBlobRefs
    }

    private struct DecoderWeightRefs {
        let blocks: [DecoderBlockRefs]
        let finalNorm: UInt64
        let lmHead: CoreMLWeightBlobRef
    }

    // MARK: - Encoder Package Builder

    private static func buildEncoderPackage(
        reader: SafetensorsReader,
        layout: Cohere2NanoV2ModelLayout,
        packageURL: URL,
        onProgress: (Double) -> Void
    ) throws {
        let (dataDir, weightsURL) = try CoreMLPackageInstaller.createMLPackageSkeleton(at: packageURL)
        let blobWriter = try CoreMLBlobWriter(url: weightsURL)
        var finalized = false
        defer { if !finalized { blobWriter.abort() } }

        let qThresh = layout.quantizeEncoderInt8 ? layout.quantizeWeightThresholdElements : Int.max
        let subC = layout.subChannels
        let subFlatIn = subC * (layout.numMelBins / layout.subFactor)
        let encD = layout.encDim
        let encFF = layout.encFF
        let encHD = layout.encHeadDim
        let decD = layout.decDim
        let decHD = layout.decHeadDim

        func writeFP16Tensor(_ name: String, shape: [Int]) throws -> CoreMLWeightBlobRef {
            let meta = try reader.require([name], expectedShape: shape)
            let vals = try reader.readAllAsFloat(meta: meta)
            let off = try blobWriter.writeFP16Blob(bitPatterns: vals.map { Float16($0).bitPattern })
            return .fp16(offset: off)
        }

        func writeVec(_ name: String, len: Int) throws -> UInt64 {
            try reader.writeVectorAsFP16Blob(
                meta: try reader.require([name], expectedShape: [len]),
                into: blobWriter
            )
        }

        func writeLinear(_ prefix: String, outC: Int, inC: Int, withBias: Bool) throws -> CoreMLLinearBlobRefs {
            let wMeta = try reader.require(["\(prefix).weight"], expectedShape: [outC, inC])
            let bMeta = withBias ? try reader.require(["\(prefix).bias"], expectedShape: [outC]) : nil
            return try CoreMLWeightWriter.writeFusedLinear(
                reader: reader,
                matrices: [(wMeta, bMeta)],
                inC: inC,
                partOutC: outC,
                threshold: qThresh,
                into: blobWriter,
                includeZeroBiasWhenMissing: false
            )
        }

        func writePointwiseConv1d(_ prefix: String, outC: Int, inC: Int) throws -> CoreMLLinearBlobRefs {
            let wName = "\(prefix).weight"
            let meta: SafetensorsTensorMeta
            if let m3 = reader.find(wName), m3.shape == [outC, inC, 1] {
                meta = m3
            } else {
                meta = try reader.require([wName], expectedShape: [outC, inC])
            }
            let bMeta = try reader.require(["\(prefix).bias"], expectedShape: [outC])
            let wRef = try CoreMLWeightWriter.writeMatrixWeight(
                reader: reader,
                meta: meta,
                outC: outC,
                inC: inC,
                threshold: qThresh,
                into: blobWriter
            )
            let bOff = try reader.writeVectorAsFP16Blob(meta: bMeta, into: blobWriter)
            return CoreMLLinearBlobRefs(weight: wRef, biasOffset: bOff, outC: outC, inC: inC)
        }

        let sub = EncoderSubsamplingRefs(
            c0W: try writeFP16Tensor("encoder.pre_encode.conv.0.weight", shape: [subC, 1, 3, 3]),
            c0B: try writeVec("encoder.pre_encode.conv.0.bias", len: subC),
            c2W: try writeFP16Tensor("encoder.pre_encode.conv.2.weight", shape: [subC, 1, 3, 3]),
            c2B: try writeVec("encoder.pre_encode.conv.2.bias", len: subC),
            c3W: try writeFP16Tensor("encoder.pre_encode.conv.3.weight", shape: [subC, subC, 1, 1]),
            c3B: try writeVec("encoder.pre_encode.conv.3.bias", len: subC),
            c5W: try writeFP16Tensor("encoder.pre_encode.conv.5.weight", shape: [subC, 1, 3, 3]),
            c5B: try writeVec("encoder.pre_encode.conv.5.bias", len: subC),
            c6W: try writeFP16Tensor("encoder.pre_encode.conv.6.weight", shape: [subC, subC, 1, 1]),
            c6B: try writeVec("encoder.pre_encode.conv.6.bias", len: subC),
            out: try writeLinear("encoder.pre_encode.out", outC: encD, inC: subFlatIn, withBias: true)
        )

        var blocks: [EncoderBlockRefs] = []
        blocks.reserveCapacity(layout.encLayers)
        let totalWork = Double(layout.encLayers + layout.decLayers)

        for i in 0..<layout.encLayers {
            if Task.isCancelled { throw Cohere2NanoConversionError.cancelled }
            let p = "encoder.layers.\(i)"
            let normFF1 = try writeVec("\(p).norm_feed_forward1.weight", len: encD)
            let ff1 = EncoderSwiGLURefs(
                gate: try writeLinear("\(p).feed_forward1.gate_proj", outC: encFF, inC: encD, withBias: true),
                up: try writeLinear("\(p).feed_forward1.up_proj", outC: encFF, inC: encD, withBias: true),
                down: try writeLinear("\(p).feed_forward1.down_proj", outC: encD, inC: encFF, withBias: true)
            )
            let normAttn = try writeVec("\(p).norm_self_att.weight", len: encD)
            let qkv = try CoreMLWeightWriter.writeFusedLinear(
                reader: reader,
                matrices: [
                    (try reader.require(["\(p).self_attn.linear_q.weight"], expectedShape: [encD, encD]), nil),
                    (try reader.require(["\(p).self_attn.linear_k.weight"], expectedShape: [encD, encD]), nil),
                    (try reader.require(["\(p).self_attn.linear_v.weight"], expectedShape: [encD, encD]), nil),
                ],
                inC: encD,
                partOutC: encD,
                threshold: qThresh,
                into: blobWriter,
                includeZeroBiasWhenMissing: false
            )
            let qNorm = try writeVec("\(p).self_attn.q_norm.weight", len: encHD)
            let kNorm = try writeVec("\(p).self_attn.k_norm.weight", len: encHD)
            let oProj = try writeLinear("\(p).self_attn.linear_out", outC: encD, inC: encD, withBias: true)

            let normConv = try writeVec("\(p).norm_conv.weight", len: encD)
            let pw1 = try writePointwiseConv1d("\(p).conv.pointwise_conv1", outC: 2 * encD, inC: encD)

            let dwWMeta = try reader.require(["\(p).conv.depthwise_conv.weight"], expectedShape: [encD, 1, layout.encConvKernel])
            let dwBMeta = reader.find("\(p).conv.depthwise_conv.bias")
            let folded = foldBatchNormIntoDepthwiseConv1D(
                convWeight: try reader.readAllAsFloat(meta: dwWMeta),
                convBias: try dwBMeta.map { try reader.readAllAsFloat(meta: $0) },
                bnWeight: try reader.readAllAsFloat(meta: try reader.require(["\(p).conv.batch_norm.weight"], expectedShape: [encD])),
                bnBias: try reader.readAllAsFloat(meta: try reader.require(["\(p).conv.batch_norm.bias"], expectedShape: [encD])),
                bnRunningMean: try reader.readAllAsFloat(meta: try reader.require(["\(p).conv.batch_norm.running_mean"], expectedShape: [encD])),
                bnRunningVar: try reader.readAllAsFloat(meta: try reader.require(["\(p).conv.batch_norm.running_var"], expectedShape: [encD])),
                channels: encD,
                kernelSize: layout.encConvKernel,
                eps: 1e-5
            )
            let dwWOff = try blobWriter.writeFP16Blob(bitPatterns: folded.weight.map { Float16($0).bitPattern })
            let dwBOff = try blobWriter.writeFP16Blob(bitPatterns: folded.bias.map { Float16($0).bitPattern })
            let pw2 = try writePointwiseConv1d("\(p).conv.pointwise_conv2", outC: encD, inC: encD)

            let normFF2 = try writeVec("\(p).norm_feed_forward2.weight", len: encD)
            let ff2 = EncoderSwiGLURefs(
                gate: try writeLinear("\(p).feed_forward2.gate_proj", outC: encFF, inC: encD, withBias: true),
                up: try writeLinear("\(p).feed_forward2.up_proj", outC: encFF, inC: encD, withBias: true),
                down: try writeLinear("\(p).feed_forward2.down_proj", outC: encD, inC: encFF, withBias: true)
            )
            blocks.append(EncoderBlockRefs(
                normFF1: normFF1, ff1: ff1,
                normAttn: normAttn, qkv: qkv, qNorm: qNorm, kNorm: kNorm, oProj: oProj,
                normConv: normConv, pw1: pw1, dwW: .fp16(offset: dwWOff), dwB: dwBOff, pw2: pw2,
                normFF2: normFF2, ff2: ff2
            ))
            onProgress(Double(i + 1) / max(1.0, totalWork))
        }

        let finalNorm = try writeVec("encoder.final_norm.weight", len: encD)

        // Fuse bias-free encoder_bridge [decDim, encDim] directly into all decLayers cross K/V projections.
        let bridgeW = try reader.readAllAsFloat(
            meta: try reader.require(["transf_decoder._decoder.encoder_bridge.weight"], expectedShape: [decD, encD])
        )
        var crossKVs: [CoreMLLinearBlobRefs] = []
        var crossKNorms: [UInt64] = []
        for j in 0..<layout.decLayers {
            if Task.isCancelled { throw Cohere2NanoConversionError.cancelled }
            let dp = "transf_decoder._decoder.layers.\(j).cross_attention"
            let kW = try reader.readAllAsFloat(meta: try reader.require(["\(dp).k_proj.weight"], expectedShape: [decD, decD]))
            let vW = try reader.readAllAsFloat(meta: try reader.require(["\(dp).v_proj.weight"], expectedShape: [decD, decD]))
            let (fk, fv) = foldEncoderBridgeIntoCrossKV(bridgeWeight: bridgeW, kWeight: kW, vWeight: vW, decDim: decD, encDim: encD)
            let combined = fk + fv // [2 * decD, encD]
            let shouldQuant = layout.quantizeEncoderInt8 && combined.count > layout.quantizeWeightThresholdElements
            let wRef = try CoreMLWeightWriter.writeFloatMatrixWeight(
                combined,
                outC: 2 * decD,
                inC: encD,
                quantize: shouldQuant,
                into: blobWriter
            )
            crossKVs.append(CoreMLLinearBlobRefs(weight: wRef, biasOffset: nil, outC: 2 * decD, inC: encD))
            crossKNorms.append(try writeVec("\(dp).k_norm.weight", len: decHD))
            onProgress(Double(layout.encLayers + j + 1) / max(1.0, totalWork))
        }

        var bucketRoPE: [String: (cos: UInt64, sin: UInt64)] = [:]
        for bucket in layout.encoderBuckets {
            let (c, s) = buildRoPETables(seqLen: bucket.tEnc, headDim: encHD, theta: layout.ropeTheta)
            let cOff = try blobWriter.writeFP16Blob(bitPatterns: c.map { Float16($0).bitPattern })
            let sOff = try blobWriter.writeFP16Blob(bitPatterns: s.map { Float16($0).bitPattern })
            bucketRoPE[bucket.name] = (cOff, sOff)
        }

        try blobWriter.finalize()
        finalized = true

        let refs = EncoderWeightRefs(
            sub: sub,
            blocks: blocks,
            finalNorm: finalNorm,
            crossKVs: crossKVs,
            crossKNorms: crossKNorms,
            bucketRoPE: bucketRoPE
        )
        let modelBytes = buildEncoderModelProtobuf(layout: layout, refs: refs)
        try modelBytes.write(to: dataDir.appendingPathComponent("model.mlmodel"), options: .atomic)
    }

    private static func buildEncoderModelProtobuf(
        layout: Cohere2NanoV2ModelLayout,
        refs: EncoderWeightRefs
    ) -> Data {
        var model = ProtoEncoder()
        model.writeInt32(field: 1, value: 9) // CoreML8 / iOS 18 / macOS 15 multi-function

        var desc = ProtoEncoder()
        var prog = ProtoEncoder()
        prog.writeInt64(field: 1, value: 1)

        for bucket in layout.encoderBuckets {
            let t1 = CohereMelSpectrogramExtractor.convOutLen(bucket.tMel)
            let t2 = CohereMelSpectrogramExtractor.convOutLen(t1)
            let fnBuilder = buildEncoderFunction(layout: layout, refs: refs, bucket: bucket)
            prog.writeMapEntry(field: 2, key: bucket.name, value: fnBuilder.encodeFunction())

            var fnDesc = ProtoEncoder()
            fnDesc.writeString(field: 1, value: bucket.name)
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "mel_features", shape: [1, 1, bucket.tMel, layout.numMelBins], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "sub_mask_0", shape: [1, 1, bucket.tMel, 1], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "sub_mask_1", shape: [1, 1, t1, 1], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "sub_mask_2", shape: [1, 1, t2, 1], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "enc_valid_mask", shape: [1, 1, 1, bucket.tEnc], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "enc_attn_bias", shape: [1, 1, 1, bucket.tEnc], isState: false))
            fnDesc.writeMessage(field: 3, CoreMLProtoHelpers.encodeFeatureDesc(name: "cross_k", shape: [layout.decLayers, layout.decHeads, layout.decHeadDim, bucket.tEnc], isState: false))
            fnDesc.writeMessage(field: 3, CoreMLProtoHelpers.encodeFeatureDesc(name: "cross_v", shape: [layout.decLayers, layout.decHeads, bucket.tEnc, layout.decHeadDim], isState: false))
            desc.writeMessage(field: 20, fnDesc)
        }

        desc.writeString(field: 21, value: layout.encoderBuckets[0].name)
        desc.writeMessage(field: 100, CoreMLProtoHelpers.encodeMetadata(description: "Skydive Cohere 2 Nano Pure-ANE Encoder"))
        model.writeMessage(field: 2, desc)
        model.writeMessage(field: 502, prog)
        return model.data
    }

    private static func buildEncoderFunction(
        layout: Cohere2NanoV2ModelLayout,
        refs: EncoderWeightRefs,
        bucket: CohereEncoderBucketSpec
    ) -> MILFunctionBuilder {
        let b = MILFunctionBuilder()
        let tMel = bucket.tMel
        let t1 = CohereMelSpectrogramExtractor.convOutLen(tMel)
        let t2 = CohereMelSpectrogramExtractor.convOutLen(t1)
        let tEnc = bucket.tEnc
        let fMel = layout.numMelBins
        let f1 = CohereMelSpectrogramExtractor.convOutLen(fMel)
        let f2 = CohereMelSpectrogramExtractor.convOutLen(f1)
        let f3 = CohereMelSpectrogramExtractor.convOutLen(f2)
        let subC = layout.subChannels
        let encD = layout.encDim
        let encFF = layout.encFF
        let encH = layout.encHeads
        let encHD = layout.encHeadDim
        let decD = layout.decDim
        let decH = layout.decHeads
        let decHD = layout.decHeadDim
        let halfConst = b.addConstFP16Scalar(Float16(0.5))
        let encScaleConst = b.addConstFP16Scalar(Float16(1.0 / sqrt(Double(encHD))))

        b.addInput("mel_features", shape: [1, 1, tMel, fMel], dtype: .float16)
        b.addInput("sub_mask_0", shape: [1, 1, tMel, 1], dtype: .float16)
        b.addInput("sub_mask_1", shape: [1, 1, t1, 1], dtype: .float16)
        b.addInput("sub_mask_2", shape: [1, 1, t2, 1], dtype: .float16)
        b.addInput("enc_valid_mask", shape: [1, 1, 1, tEnc], dtype: .float16)
        b.addInput("enc_attn_bias", shape: [1, 1, 1, tEnc], dtype: .float16)

        // Subsampling Conv2D stack (3x stride-2 => 8x reduction, SiLU activations, masked after each conv).
        var h = b.addBinary("mul", lhs: "mel_features", rhs: "sub_mask_0", shape: [1, 1, tMel, fMel])
        h = b.addConv2D(x: h, weight: refs.sub.c0W, biasOffset: refs.sub.c0B, outC: subC, inCPerGroup: 1, kH: 3, kW: 3, strideH: 2, strideW: 2, padType: "custom", pad: [1, 1, 1, 1], groups: 1, outShape: [1, subC, t1, f1])
        h = b.addBinary("mul", lhs: h, rhs: "sub_mask_1", shape: [1, subC, t1, f1])
        h = b.addSilu(x: h, shape: [1, subC, t1, f1])

        h = b.addConv2D(x: h, weight: refs.sub.c2W, biasOffset: refs.sub.c2B, outC: subC, inCPerGroup: 1, kH: 3, kW: 3, strideH: 2, strideW: 2, padType: "custom", pad: [1, 1, 1, 1], groups: subC, outShape: [1, subC, t2, f2])
        h = b.addBinary("mul", lhs: h, rhs: "sub_mask_2", shape: [1, subC, t2, f2])
        h = b.addConv2D(x: h, weight: refs.sub.c3W, biasOffset: refs.sub.c3B, outC: subC, inCPerGroup: subC, kH: 1, kW: 1, strideH: 1, strideW: 1, padType: "valid", pad: [0, 0, 0, 0], groups: 1, outShape: [1, subC, t2, f2])
        h = b.addBinary("mul", lhs: h, rhs: "sub_mask_2", shape: [1, subC, t2, f2])
        h = b.addSilu(x: h, shape: [1, subC, t2, f2])

        let perm0132 = b.addConstInt32Vec([0, 1, 3, 2])
        let encValidT = b.addTranspose(x: "enc_valid_mask", permConst: perm0132, outShape: [1, 1, tEnc, 1])
        h = b.addConv2D(x: h, weight: refs.sub.c5W, biasOffset: refs.sub.c5B, outC: subC, inCPerGroup: 1, kH: 3, kW: 3, strideH: 2, strideW: 2, padType: "custom", pad: [1, 1, 1, 1], groups: subC, outShape: [1, subC, tEnc, f3])
        h = b.addBinary("mul", lhs: h, rhs: encValidT, shape: [1, subC, tEnc, f3])
        h = b.addConv2D(x: h, weight: refs.sub.c6W, biasOffset: refs.sub.c6B, outC: subC, inCPerGroup: subC, kH: 1, kW: 1, strideH: 1, strideW: 1, padType: "valid", pad: [0, 0, 0, 0], groups: 1, outShape: [1, subC, tEnc, f3])
        h = b.addBinary("mul", lhs: h, rhs: encValidT, shape: [1, subC, tEnc, f3])
        h = b.addSilu(x: h, shape: [1, subC, tEnc, f3])

        // [1, subC, tEnc, f3] -> transpose(0,1,3,2) -> reshape([1, subC*f3, 1, tEnc]) -> sub_out
        let hPerm = b.addTranspose(x: h, permConst: perm0132, outShape: [1, subC, f3, tEnc])
        let hFlat = b.addReshape(x: hPerm, shapeConst: b.addConstInt32Vec([1, subC * f3, 1, tEnc]), outShape: [1, subC * f3, 1, tEnc])
        var x = b.addConv1x1(x: hFlat, linear: refs.sub.out, outShape: [1, encD, 1, tEnc])

        let ropeOffs = refs.bucketRoPE[bucket.name]!
        let cosConst = b.addBlobConst(offset: ropeOffs.cos, shape: [1, 1, tEnc, encHD], dtype: .float16)
        let sinConst = b.addBlobConst(offset: ropeOffs.sin, shape: [1, 1, tEnc, encHD], dtype: .float16)
        let axis0 = b.addConstInt32Scalar(0)
        let axis1 = b.addConstInt32Scalar(1)
        let axisNeg1 = b.addConstInt32Scalar(-1)
        let interleaveFalse = b.addConstBoolScalar(false)
        let splitQKV = b.addConstInt32Vec([encD, encD, encD])
        let splitGLU = b.addConstInt32Vec([encD, encD])
        let splitCrossKV = b.addConstInt32Vec([decD, decD])
        let shape1EncHHdT = b.addConstInt32Vec([1, encH, encHD, tEnc])
        let shape1EncD1T = b.addConstInt32Vec([1, encD, 1, tEnc])
        let shape1DecHHdT = b.addConstInt32Vec([1, decH, decHD, tEnc])
        let dwPad = layout.encConvKernel / 2

        func addSwiGLU(_ inp: String, _ ff: EncoderSwiGLURefs) -> String {
            let g = b.addConv1x1(x: inp, linear: ff.gate, outShape: [1, encFF, 1, tEnc])
            let gAct = b.addSilu(x: g, shape: [1, encFF, 1, tEnc])
            let u = b.addConv1x1(x: inp, linear: ff.up, outShape: [1, encFF, 1, tEnc])
            let prod = b.addBinary("mul", lhs: gAct, rhs: u, shape: [1, encFF, 1, tEnc])
            return b.addConv1x1(x: prod, linear: ff.down, outShape: [1, encD, 1, tEnc])
        }

        for blk in refs.blocks {
            // 1. Macaron FFN 1
            let n1 = b.addRMSNorm(x: x, weightOffset: blk.normFF1, axis: 1, shape: [1, encD, 1, tEnc], reducedShape: [1, 1, 1, tEnc], weightShape: [1, encD, 1, 1])
            let f1Out = b.addBinary("mul", lhs: addSwiGLU(n1, blk.ff1), rhs: halfConst, shape: [1, encD, 1, tEnc])
            x = b.addBinary("add", lhs: x, rhs: f1Out, shape: [1, encD, 1, tEnc])

            // 2. MHSA + QK RMSNorm + RoPE
            let na = b.addRMSNorm(x: x, weightOffset: blk.normAttn, axis: 1, shape: [1, encD, 1, tEnc], reducedShape: [1, 1, 1, tEnc], weightShape: [1, encD, 1, 1])
            let qkv = b.addConv1x1(x: na, linear: blk.qkv, outShape: [1, 3 * encD, 1, tEnc])
            let parts = b.addSplit(x: qkv, axis: axis1, splitSizes: splitQKV, outputShapes: [[1, encD, 1, tEnc], [1, encD, 1, tEnc], [1, encD, 1, tEnc]])
            let qR = b.addTranspose(x: b.addReshape(x: parts[0], shapeConst: shape1EncHHdT, outShape: [1, encH, encHD, tEnc]), permConst: perm0132, outShape: [1, encH, tEnc, encHD])
            let kR = b.addTranspose(x: b.addReshape(x: parts[1], shapeConst: shape1EncHHdT, outShape: [1, encH, encHD, tEnc]), permConst: perm0132, outShape: [1, encH, tEnc, encHD])
            let vT = b.addTranspose(x: b.addReshape(x: parts[2], shapeConst: shape1EncHHdT, outShape: [1, encH, encHD, tEnc]), permConst: perm0132, outShape: [1, encH, tEnc, encHD])

            let qN = b.addRMSNorm(x: qR, weightOffset: blk.qNorm, axis: -1, shape: [1, encH, tEnc, encHD], reducedShape: [1, encH, tEnc, 1], weightShape: [1, 1, 1, encHD])
            let kN = b.addRMSNorm(x: kR, weightOffset: blk.kNorm, axis: -1, shape: [1, encH, tEnc, encHD], reducedShape: [1, encH, tEnc, 1], weightShape: [1, 1, 1, encHD])

            let qRoPE = b.addBinary("add", lhs: b.addBinary("mul", lhs: qN, rhs: cosConst, shape: [1, encH, tEnc, encHD]), rhs: b.addBinary("mul", lhs: b.addRotateHalf(x: qN, shape: [1, encH, tEnc, encHD], axis: -1), rhs: sinConst, shape: [1, encH, tEnc, encHD]), shape: [1, encH, tEnc, encHD])
            let kRoPE = b.addBinary("add", lhs: b.addBinary("mul", lhs: kN, rhs: cosConst, shape: [1, encH, tEnc, encHD]), rhs: b.addBinary("mul", lhs: b.addRotateHalf(x: kN, shape: [1, encH, tEnc, encHD], axis: -1), rhs: sinConst, shape: [1, encH, tEnc, encHD]), shape: [1, encH, tEnc, encHD])

            let scRaw = b.addMatMul(x: qRoPE, y: kRoPE, tx: false, ty: true, outShape: [1, encH, tEnc, tEnc])
            let scScaled = b.addBinary("mul", lhs: scRaw, rhs: encScaleConst, shape: [1, encH, tEnc, tEnc])
            let scMasked = b.addBinary("add", lhs: scScaled, rhs: "enc_attn_bias", shape: [1, encH, tEnc, tEnc])
            let probs = b.addSoftmax(x: scMasked, axisConst: axisNeg1, shape: [1, encH, tEnc, tEnc])
            let attn = b.addMatMul(x: probs, y: vT, tx: false, ty: false, outShape: [1, encH, tEnc, encHD])
            let attnFlat = b.addReshape(x: b.addTranspose(x: attn, permConst: perm0132, outShape: [1, encH, encHD, tEnc]), shapeConst: shape1EncD1T, outShape: [1, encD, 1, tEnc])
            x = b.addBinary("add", lhs: x, rhs: b.addConv1x1(x: attnFlat, linear: blk.oProj, outShape: [1, encD, 1, tEnc]), shape: [1, encD, 1, tEnc])

            // 3. Conformer depthwise conv module (BatchNorm already folded)
            let nc = b.addRMSNorm(x: x, weightOffset: blk.normConv, axis: 1, shape: [1, encD, 1, tEnc], reducedShape: [1, 1, 1, tEnc], weightShape: [1, encD, 1, 1])
            let c1 = b.addConv1x1(x: nc, linear: blk.pw1, outShape: [1, 2 * encD, 1, tEnc])
            let cParts = b.addSplit(x: c1, axis: axis1, splitSizes: splitGLU, outputShapes: [[1, encD, 1, tEnc], [1, encD, 1, tEnc]])
            let glu = b.addBinary("mul", lhs: cParts[0], rhs: b.addSigmoid(x: cParts[1], shape: [1, encD, 1, tEnc]), shape: [1, encD, 1, tEnc])
            let masked = b.addBinary("mul", lhs: glu, rhs: "enc_valid_mask", shape: [1, encD, 1, tEnc])
            let dw = b.addConv2D(x: masked, weight: blk.dwW, biasOffset: blk.dwB, outC: encD, inCPerGroup: 1, kH: 1, kW: layout.encConvKernel, strideH: 1, strideW: 1, padType: "custom", pad: [0, 0, dwPad, dwPad], groups: encD, outShape: [1, encD, 1, tEnc])
            let cAct = b.addSilu(x: dw, shape: [1, encD, 1, tEnc])
            x = b.addBinary("add", lhs: x, rhs: b.addConv1x1(x: cAct, linear: blk.pw2, outShape: [1, encD, 1, tEnc]), shape: [1, encD, 1, tEnc])

            // 4. Macaron FFN 2
            let n2 = b.addRMSNorm(x: x, weightOffset: blk.normFF2, axis: 1, shape: [1, encD, 1, tEnc], reducedShape: [1, 1, 1, tEnc], weightShape: [1, encD, 1, 1])
            let f2Out = b.addBinary("mul", lhs: addSwiGLU(n2, blk.ff2), rhs: halfConst, shape: [1, encD, 1, tEnc])
            x = b.addBinary("add", lhs: x, rhs: f2Out, shape: [1, encD, 1, tEnc])
        }

        let encNorm = b.addRMSNorm(x: x, weightOffset: refs.finalNorm, axis: 1, shape: [1, encD, 1, tEnc], reducedShape: [1, 1, 1, tEnc], weightShape: [1, encD, 1, 1])

        // Fused bridge + Cross-Attention K/V projections + per-head k_norm once per utterance
        var ckList: [String] = []
        var cvList: [String] = []
        for (j, kv) in refs.crossKVs.enumerated() {
            let proj = b.addConv1x1(x: encNorm, linear: kv, outShape: [1, 2 * decD, 1, tEnc])
            let kvParts = b.addSplit(x: proj, axis: axis1, splitSizes: splitCrossKV, outputShapes: [[1, decD, 1, tEnc], [1, decD, 1, tEnc]])
            let kT = b.addTranspose(x: b.addReshape(x: kvParts[0], shapeConst: shape1DecHHdT, outShape: [1, decH, decHD, tEnc]), permConst: perm0132, outShape: [1, decH, tEnc, decHD])
            let kNorm = b.addRMSNorm(x: kT, weightOffset: refs.crossKNorms[j], axis: -1, shape: [1, decH, tEnc, decHD], reducedShape: [1, decH, tEnc, 1], weightShape: [1, 1, 1, decHD])
            ckList.append(b.addTranspose(x: kNorm, permConst: perm0132, outShape: [1, decH, decHD, tEnc]))
            cvList.append(b.addTranspose(x: b.addReshape(x: kvParts[1], shapeConst: shape1DecHHdT, outShape: [1, decH, decHD, tEnc]), permConst: perm0132, outShape: [1, decH, tEnc, decHD]))
        }

        let ckRaw = (layout.decLayers == 1) ? ckList[0] : b.addConcat(values: ckList, axisConst: axis0, interleaveConst: interleaveFalse, outShape: [layout.decLayers, decH, decHD, tEnc])
        let cvRaw = (layout.decLayers == 1) ? cvList[0] : b.addConcat(values: cvList, axisConst: axis0, interleaveConst: interleaveFalse, outShape: [layout.decLayers, decH, tEnc, decHD])
        let crossK = b.addIdentityRename(x: ckRaw, targetName: "cross_k", shape: [layout.decLayers, decH, decHD, tEnc])
        let crossV = b.addIdentityRename(x: cvRaw, targetName: "cross_v", shape: [layout.decLayers, decH, tEnc, decHD])
        b.outputs = [crossK, crossV]
        return b
    }

    // MARK: - Decoder Package Builder

    private static func buildDecoderPackage(
        reader: SafetensorsReader,
        layout: Cohere2NanoV2ModelLayout,
        packageURL: URL,
        onProgress: (Double) -> Void
    ) throws {
        let (dataDir, weightsURL) = try CoreMLPackageInstaller.createMLPackageSkeleton(at: packageURL)
        let blobWriter = try CoreMLBlobWriter(url: weightsURL)
        var finalized = false
        defer { if !finalized { blobWriter.abort() } }

        let qThresh = layout.quantizeDecoderInt8 ? layout.quantizeWeightThresholdElements : Int.max
        let decD = layout.decDim
        let decFF = layout.decFF
        let kvDim = layout.decKVHeads * layout.decHeadDim
        let decHD = layout.decHeadDim

        func writeVec(_ name: String, len: Int) throws -> UInt64 {
            try reader.writeVectorAsFP16Blob(
                meta: try reader.require([name], expectedShape: [len]),
                into: blobWriter
            )
        }

        func writeLinearNoBias(_ name: String, outC: Int, inC: Int) throws -> CoreMLLinearBlobRefs {
            let meta = try reader.require([name], expectedShape: [outC, inC])
            return try CoreMLWeightWriter.writeFusedLinear(
                reader: reader,
                matrices: [(meta, nil)],
                inC: inC,
                partOutC: outC,
                threshold: qThresh,
                into: blobWriter,
                includeZeroBiasWhenMissing: false
            )
        }

        var blocks: [DecoderBlockRefs] = []
        blocks.reserveCapacity(layout.decLayers)
        let totalWork = Double(layout.decLayers + 1)

        for j in 0..<layout.decLayers {
            if Task.isCancelled { throw Cohere2NanoConversionError.cancelled }
            let p = "transf_decoder._decoder.layers.\(j)"
            let selfKV = try CoreMLWeightWriter.writeFusedLinear(
                reader: reader,
                matrices: [
                    (try reader.require(["\(p).self_attention.k_proj.weight"], expectedShape: [kvDim, decD]), nil),
                    (try reader.require(["\(p).self_attention.v_proj.weight"], expectedShape: [kvDim, decD]), nil),
                ],
                inC: decD,
                partOutC: kvDim,
                threshold: qThresh,
                into: blobWriter,
                includeZeroBiasWhenMissing: false
            )
            blocks.append(DecoderBlockRefs(
                selfNorm: try writeVec("\(p).self_norm.weight", len: decD),
                selfQ: try writeLinearNoBias("\(p).self_attention.q_proj.weight", outC: decD, inC: decD),
                selfKV: selfKV,
                selfQNorm: try writeVec("\(p).self_attention.q_norm.weight", len: decHD),
                selfKNorm: try writeVec("\(p).self_attention.k_norm.weight", len: decHD),
                selfO: try writeLinearNoBias("\(p).self_attention.o_proj.weight", outC: decD, inC: decD),
                crossNorm: try writeVec("\(p).cross_norm.weight", len: decD),
                crossQ: try writeLinearNoBias("\(p).cross_attention.q_proj.weight", outC: decD, inC: decD),
                crossQNorm: try writeVec("\(p).cross_attention.q_norm.weight", len: decHD),
                crossO: try writeLinearNoBias("\(p).cross_attention.o_proj.weight", outC: decD, inC: decD),
                ffnNorm: try writeVec("\(p).ffn_norm.weight", len: decD),
                gate: try writeLinearNoBias("\(p).ffn.gate_proj.weight", outC: decFF, inC: decD),
                up: try writeLinearNoBias("\(p).ffn.up_proj.weight", outC: decFF, inC: decD),
                down: try writeLinearNoBias("\(p).ffn.down_proj.weight", outC: decD, inC: decFF)
            ))
            onProgress(Double(j + 1) / totalWork)
        }

        let finalNorm = try writeVec("transf_decoder._decoder.final_norm.weight", len: decD)
        let embMeta = try reader.require(
            ["transf_decoder._decoder.embedding.token_embedding.weight"],
            expectedShape: [layout.vocabSize, decD]
        )
        let lmHead = try CoreMLWeightWriter.writeMatrixWeight(
            reader: reader,
            meta: embMeta,
            outC: layout.vocabSize,
            inC: decD,
            threshold: qThresh,
            into: blobWriter
        )
        onProgress(1.0)

        try blobWriter.finalize()
        finalized = true

        let refs = DecoderWeightRefs(blocks: blocks, finalNorm: finalNorm, lmHead: lmHead)
        let modelBytes = buildDecoderModelProtobuf(layout: layout, refs: refs)
        try modelBytes.write(to: dataDir.appendingPathComponent("model.mlmodel"), options: .atomic)
    }

    private static func buildDecoderModelProtobuf(
        layout: Cohere2NanoV2ModelLayout,
        refs: DecoderWeightRefs
    ) -> Data {
        let specs: [(name: String, batchSize: Int, seqLen: Int)] = [
            ("prefill", 1, layout.prefillT),
            ("decode_b1", 1, 1),
            ("decode_b4", 4, 1),
        ]

        var model = ProtoEncoder()
        model.writeInt32(field: 1, value: 9)

        var desc = ProtoEncoder()
        var prog = ProtoEncoder()
        prog.writeInt64(field: 1, value: 1)

        let L = layout.decLayers
        let H = layout.decHeads
        let KVH = layout.decKVHeads
        let HD = layout.decHeadDim
        let F = layout.maxEncFrames
        let M = layout.maxDecSeq
        let D = layout.decDim
        let V = layout.vocabSize

        for spec in specs {
            let fnBuilder = buildDecoderFunction(layout: layout, refs: refs, batchSize: spec.batchSize, seqLen: spec.seqLen)
            prog.writeMapEntry(field: 2, key: spec.name, value: fnBuilder.encodeFunction())

            var fnDesc = ProtoEncoder()
            fnDesc.writeString(field: 1, value: spec.name)
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "input_embeds", shape: [spec.batchSize, D, 1, spec.seqLen], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "cross_k", shape: [L, H, HD, F], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "cross_v", shape: [L, H, F, HD], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "cross_attn_bias", shape: [1, 1, 1, F], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "past_k", shape: [spec.batchSize, L, KVH, M, HD], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "past_v", shape: [spec.batchSize, L, KVH, M, HD], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "cos", shape: [1, 1, spec.seqLen, HD], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "sin", shape: [1, 1, spec.seqLen, HD], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "self_attn_bias", shape: [1, 1, spec.seqLen, M], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "write_mask", shape: [1, 1, M, spec.seqLen], isState: false))

            fnDesc.writeMessage(field: 3, CoreMLProtoHelpers.encodeFeatureDesc(name: "logits", shape: [spec.batchSize, V], isState: false))
            fnDesc.writeMessage(field: 3, CoreMLProtoHelpers.encodeFeatureDesc(name: "present_k", shape: [spec.batchSize, L, KVH, M, HD], isState: false))
            fnDesc.writeMessage(field: 3, CoreMLProtoHelpers.encodeFeatureDesc(name: "present_v", shape: [spec.batchSize, L, KVH, M, HD], isState: false))
            desc.writeMessage(field: 20, fnDesc)
        }

        desc.writeString(field: 21, value: "decode_b1")
        desc.writeMessage(field: 100, CoreMLProtoHelpers.encodeMetadata(description: "Skydive Cohere 2 Nano Pure-ANE Decoder"))
        model.writeMessage(field: 2, desc)
        model.writeMessage(field: 502, prog)
        return model.data
    }

    private static func buildDecoderFunction(
        layout: Cohere2NanoV2ModelLayout,
        refs: DecoderWeightRefs,
        batchSize B: Int,
        seqLen T: Int
    ) -> MILFunctionBuilder {
        let b = MILFunctionBuilder()
        let L = layout.decLayers
        let H = layout.decHeads
        let KVH = layout.decKVHeads
        let gqaGroups = H / KVH
        let HD = layout.decHeadDim
        let kvDim = KVH * HD
        let F = layout.maxEncFrames
        let M = layout.maxDecSeq
        let D = layout.decDim
        let FF = layout.decFF
        let V = layout.vocabSize
        let scaleConst = b.addConstFP16Scalar(Float16(1.0 / sqrt(Double(HD))))

        b.addInput("input_embeds", shape: [B, D, 1, T], dtype: .float16)
        b.addInput("cross_k", shape: [L, H, HD, F], dtype: .float16)
        b.addInput("cross_v", shape: [L, H, F, HD], dtype: .float16)
        b.addInput("cross_attn_bias", shape: [1, 1, 1, F], dtype: .float16)
        b.addInput("past_k", shape: [B, L, KVH, M, HD], dtype: .float16)
        b.addInput("past_v", shape: [B, L, KVH, M, HD], dtype: .float16)
        b.addInput("cos", shape: [1, 1, T, HD], dtype: .float16)
        b.addInput("sin", shape: [1, 1, T, HD], dtype: .float16)
        b.addInput("self_attn_bias", shape: [1, 1, T, M], dtype: .float16)
        b.addInput("write_mask", shape: [1, 1, M, T], dtype: .float16)

        let axis1 = b.addConstInt32Scalar(1)
        let axisNeg1 = b.addConstInt32Scalar(-1)
        let axes1 = b.addConstInt32Vec([1])
        let axesNeg1 = b.addConstInt32Vec([-1])
        let keepDimsTrue = b.addConstBoolScalar(true)
        let interleaveFalse = b.addConstBoolScalar(false)
        let perm0132 = b.addConstInt32Vec([0, 1, 3, 2])
        let splitKV = b.addConstInt32Vec([kvDim, kvDim])
        let shapeBHHDT = b.addConstInt32Vec([B, H, HD, T])
        let shapeBKVHHDT = b.addConstInt32Vec([B, KVH, HD, T])
        let shapeBD1T = b.addConstInt32Vec([B, D, 1, T])
        let shapeB1KVHMHD = b.addConstInt32Vec([B, 1, KVH, M, HD])
        let beginMaskCross = b.addConstBoolVec([false, true, true, true])
        let endMaskCross = b.addConstBoolVec([false, true, true, true])
        let beginMaskPast = b.addConstBoolVec([true, false, true, true, true])
        let endMaskPast = b.addConstBoolVec([true, false, true, true, true])

        let wmSum = b.addReduceSum(x: "write_mask", axesConst: axesNeg1, keepDimsConst: keepDimsTrue, outShape: [1, 1, M, 1])
        let keep = b.addBinary("sub", lhs: b.addConstFP16Scalar(Float16(1.0)), rhs: wmSum, shape: [1, 1, M, 1])

        var x = "input_embeds"
        var newKs: [String] = []
        var newVs: [String] = []

        for j in 0..<L {
            let blk = refs.blocks[j]

            // 1. Causal GQA Self-Attention with QK RMSNorm + RoPE
            let h = b.addRMSNorm(x: x, weightOffset: blk.selfNorm, axis: 1, shape: [B, D, 1, T], reducedShape: [B, 1, 1, T], weightShape: [1, D, 1, 1])
            let qRaw = b.addTranspose(x: b.addReshape(x: b.addConv1x1(x: h, linear: blk.selfQ, outShape: [B, D, 1, T]), shapeConst: shapeBHHDT, outShape: [B, H, HD, T]), permConst: perm0132, outShape: [B, H, T, HD])
            let qN = b.addRMSNorm(x: qRaw, weightOffset: blk.selfQNorm, axis: -1, shape: [B, H, T, HD], reducedShape: [B, H, T, 1], weightShape: [1, 1, 1, HD])

            let kvProj = b.addConv1x1(x: h, linear: blk.selfKV, outShape: [B, 2 * kvDim, 1, T])
            let kvParts = b.addSplit(x: kvProj, axis: axis1, splitSizes: splitKV, outputShapes: [[B, kvDim, 1, T], [B, kvDim, 1, T]])
            let kRaw = b.addTranspose(x: b.addReshape(x: kvParts[0], shapeConst: shapeBKVHHDT, outShape: [B, KVH, HD, T]), permConst: perm0132, outShape: [B, KVH, T, HD])
            let kN = b.addRMSNorm(x: kRaw, weightOffset: blk.selfKNorm, axis: -1, shape: [B, KVH, T, HD], reducedShape: [B, KVH, T, 1], weightShape: [1, 1, 1, HD])
            let vT = b.addTranspose(x: b.addReshape(x: kvParts[1], shapeConst: shapeBKVHHDT, outShape: [B, KVH, HD, T]), permConst: perm0132, outShape: [B, KVH, T, HD])

            let qRoPE = b.addBinary("add", lhs: b.addBinary("mul", lhs: qN, rhs: "cos", shape: [B, H, T, HD]), rhs: b.addBinary("mul", lhs: b.addRotateHalf(x: qN, shape: [B, H, T, HD], axis: -1), rhs: "sin", shape: [B, H, T, HD]), shape: [B, H, T, HD])
            let kRoPE = b.addBinary("add", lhs: b.addBinary("mul", lhs: kN, rhs: "cos", shape: [B, KVH, T, HD]), rhs: b.addBinary("mul", lhs: b.addRotateHalf(x: kN, shape: [B, KVH, T, HD], axis: -1), rhs: "sin", shape: [B, KVH, T, HD]), shape: [B, KVH, T, HD])

            let pBegin = b.addConstInt32Vec([0, j, 0, 0, 0])
            let pEnd = b.addConstInt32Vec([B, j + 1, KVH, M, HD])
            let pkSlice = b.addSqueeze(x: b.addSliceByIndex(x: "past_k", beginConst: pBegin, endConst: pEnd, beginMaskConst: beginMaskPast, endMaskConst: endMaskPast, outShape: [B, 1, KVH, M, HD]), axesConst: axes1, outShape: [B, KVH, M, HD])
            let pvSlice = b.addSqueeze(x: b.addSliceByIndex(x: "past_v", beginConst: pBegin, endConst: pEnd, beginMaskConst: beginMaskPast, endMaskConst: endMaskPast, outShape: [B, 1, KVH, M, HD]), axesConst: axes1, outShape: [B, KVH, M, HD])

            let kc = b.addBinary("add", lhs: b.addBinary("mul", lhs: pkSlice, rhs: keep, shape: [B, KVH, M, HD]), rhs: b.addMatMul(x: "write_mask", y: kRoPE, tx: false, ty: false, outShape: [B, KVH, M, HD]), shape: [B, KVH, M, HD])
            let vc = b.addBinary("add", lhs: b.addBinary("mul", lhs: pvSlice, rhs: keep, shape: [B, KVH, M, HD]), rhs: b.addMatMul(x: "write_mask", y: vT, tx: false, ty: false, outShape: [B, KVH, M, HD]), shape: [B, KVH, M, HD])

            newKs.append(b.addReshape(x: kc, shapeConst: shapeB1KVHMHD, outShape: [B, 1, KVH, M, HD]))
            newVs.append(b.addReshape(x: vc, shapeConst: shapeB1KVHMHD, outShape: [B, 1, KVH, M, HD]))

            let kRep = (gqaGroups == 1) ? kc : b.addGQAExpand(x: kc, batchSize: B, kvHeads: KVH, groupsPerKV: gqaGroups, seqLen: M, headDim: HD)
            let vRep = (gqaGroups == 1) ? vc : b.addGQAExpand(x: vc, batchSize: B, kvHeads: KVH, groupsPerKV: gqaGroups, seqLen: M, headDim: HD)

            let saRaw = b.addMatMul(x: qRoPE, y: kRep, tx: false, ty: true, outShape: [B, H, T, M])
            let saScaled = b.addBinary("mul", lhs: saRaw, rhs: scaleConst, shape: [B, H, T, M])
            let saBias = b.addBinary("add", lhs: saScaled, rhs: "self_attn_bias", shape: [B, H, T, M])
            let saOut = b.addMatMul(x: b.addSoftmax(x: saBias, axisConst: axisNeg1, shape: [B, H, T, M]), y: vRep, tx: false, ty: false, outShape: [B, H, T, HD])
            let saFlat = b.addReshape(x: b.addTranspose(x: saOut, permConst: perm0132, outShape: [B, H, HD, T]), shapeConst: shapeBD1T, outShape: [B, D, 1, T])
            x = b.addBinary("add", lhs: x, rhs: b.addConv1x1(x: saFlat, linear: blk.selfO, outShape: [B, D, 1, T]), shape: [B, D, 1, T])

            // 2. Cross-Attention reusing pre-fused encoder K/V
            let h2 = b.addRMSNorm(x: x, weightOffset: blk.crossNorm, axis: 1, shape: [B, D, 1, T], reducedShape: [B, 1, 1, T], weightShape: [1, D, 1, 1])
            let cqRaw = b.addTranspose(x: b.addReshape(x: b.addConv1x1(x: h2, linear: blk.crossQ, outShape: [B, D, 1, T]), shapeConst: shapeBHHDT, outShape: [B, H, HD, T]), permConst: perm0132, outShape: [B, H, T, HD])
            let cq = b.addRMSNorm(x: cqRaw, weightOffset: blk.crossQNorm, axis: -1, shape: [B, H, T, HD], reducedShape: [B, H, T, 1], weightShape: [1, 1, 1, HD])

            let cBegin = b.addConstInt32Vec([j, 0, 0, 0])
            let cEndK = b.addConstInt32Vec([j + 1, H, HD, F])
            let cEndV = b.addConstInt32Vec([j + 1, H, F, HD])
            let ck = b.addSliceByIndex(x: "cross_k", beginConst: cBegin, endConst: cEndK, beginMaskConst: beginMaskCross, endMaskConst: endMaskCross, outShape: [1, H, HD, F])
            let cv = b.addSliceByIndex(x: "cross_v", beginConst: cBegin, endConst: cEndV, beginMaskConst: beginMaskCross, endMaskConst: endMaskCross, outShape: [1, H, F, HD])

            let caRaw = b.addMatMul(x: cq, y: ck, tx: false, ty: false, outShape: [B, H, T, F])
            let caScaled = b.addBinary("mul", lhs: caRaw, rhs: scaleConst, shape: [B, H, T, F])
            let caBias = b.addBinary("add", lhs: caScaled, rhs: "cross_attn_bias", shape: [B, H, T, F])
            let caOut = b.addMatMul(x: b.addSoftmax(x: caBias, axisConst: axisNeg1, shape: [B, H, T, F]), y: cv, tx: false, ty: false, outShape: [B, H, T, HD])
            let caFlat = b.addReshape(x: b.addTranspose(x: caOut, permConst: perm0132, outShape: [B, H, HD, T]), shapeConst: shapeBD1T, outShape: [B, D, 1, T])
            x = b.addBinary("add", lhs: x, rhs: b.addConv1x1(x: caFlat, linear: blk.crossO, outShape: [B, D, 1, T]), shape: [B, D, 1, T])

            // 3. Bias-free SwiGLU FFN
            let h3 = b.addRMSNorm(x: x, weightOffset: blk.ffnNorm, axis: 1, shape: [B, D, 1, T], reducedShape: [B, 1, 1, T], weightShape: [1, D, 1, 1])
            let gAct = b.addSilu(x: b.addConv1x1(x: h3, linear: blk.gate, outShape: [B, FF, 1, T]), shape: [B, FF, 1, T])
            let upOut = b.addConv1x1(x: h3, linear: blk.up, outShape: [B, FF, 1, T])
            let ffnOut = b.addConv1x1(x: b.addBinary("mul", lhs: gAct, rhs: upOut, shape: [B, FF, 1, T]), linear: blk.down, outShape: [B, D, 1, T])
            x = b.addBinary("add", lhs: x, rhs: ffnOut, shape: [B, D, 1, T])
        }

        let tailIn: String
        if T > 1 {
            tailIn = b.addSliceByIndex(
                x: x,
                beginConst: b.addConstInt32Vec([0, 0, 0, T - 1]),
                endConst: b.addConstInt32Vec([B, D, 1, T]),
                beginMaskConst: b.addConstBoolVec([true, true, true, false]),
                endMaskConst: b.addConstBoolVec([true, true, true, false]),
                outShape: [B, D, 1, 1]
            )
        } else {
            tailIn = x
        }

        let lnTail = b.addRMSNorm(x: tailIn, weightOffset: refs.finalNorm, axis: 1, shape: [B, D, 1, 1], reducedShape: [B, 1, 1, 1], weightShape: [1, D, 1, 1])
        let lmConv = b.addConv2D(
            x: lnTail,
            weight: refs.lmHead,
            biasOffset: nil,
            outC: V,
            inCPerGroup: D,
            kH: 1,
            kW: 1,
            strideH: 1,
            strideW: 1,
            padType: "valid",
            pad: [0, 0, 0, 0],
            groups: 1,
            outShape: [B, V, 1, 1]
        )
        let logits = b.addReshape(x: lmConv, shapeConst: b.addConstInt32Vec([B, V]), outShape: [B, V])
        let namedLogits = b.addIdentityRename(x: logits, targetName: "logits", shape: [B, V])
        let presentKRaw = (L == 1) ? newKs[0] : b.addConcat(values: newKs, axisConst: axis1, interleaveConst: interleaveFalse, outShape: [B, L, KVH, M, HD])
        let presentVRaw = (L == 1) ? newVs[0] : b.addConcat(values: newVs, axisConst: axis1, interleaveConst: interleaveFalse, outShape: [B, L, KVH, M, HD])
        let presentK = b.addIdentityRename(x: presentKRaw, targetName: "present_k", shape: [B, L, KVH, M, HD])
        let presentV = b.addIdentityRename(x: presentVRaw, targetName: "present_v", shape: [B, L, KVH, M, HD])
        b.outputs = [namedLogits, presentK, presentV]
        return b
    }
}
