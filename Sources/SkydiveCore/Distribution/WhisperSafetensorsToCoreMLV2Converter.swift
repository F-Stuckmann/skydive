import CoreML
import Foundation

/// Architectural layout for Skydive's pure-Swift Whisper V2 CoreML ANE converter.
public struct WhisperV2ModelLayout: Sendable, Equatable {
    public let variantName: String
    public let nMels: Int
    public let dModel: Int
    public let dFF: Int
    public let nHeads: Int
    public let encLayers: Int
    public let decLayers: Int
    public let audioFrames: Int
    public let vocabSize: Int
    public let maxDecSeq: Int
    public let maxSourcePositions: Int
    public let prefillT: Int
    public let verifyT: Int
    public let stackedState: Bool
    /// Tensors with element count `<= quantizeWeightThresholdElements` remain FP16 (e.g. frontend `conv1`).
    public let quantizeWeightThresholdElements: Int

    public var headDim: Int { dModel / nHeads }

    public init(
        variantName: String,
        nMels: Int,
        dModel: Int,
        dFF: Int,
        nHeads: Int,
        encLayers: Int,
        decLayers: Int,
        audioFrames: Int,
        vocabSize: Int,
        maxDecSeq: Int,
        maxSourcePositions: Int,
        prefillT: Int,
        verifyT: Int = 0,
        stackedState: Bool = false,
        quantizeWeightThresholdElements: Int = 600_000
    ) {
        self.variantName = variantName
        self.nMels = nMels
        self.dModel = dModel
        self.dFF = dFF
        self.nHeads = nHeads
        self.encLayers = encLayers
        self.decLayers = decLayers
        self.audioFrames = audioFrames
        self.vocabSize = vocabSize
        self.maxDecSeq = maxDecSeq
        self.maxSourcePositions = maxSourcePositions
        self.prefillT = prefillT
        self.verifyT = verifyT
        self.stackedState = stackedState
        self.quantizeWeightThresholdElements = quantizeWeightThresholdElements
    }

    public static let largeV3Turbo = WhisperV2ModelLayout(
        variantName: "large-v3-turbo",
        nMels: 128,
        dModel: 1280,
        dFF: 5120,
        nHeads: 20,
        encLayers: 32,
        decLayers: 4,
        audioFrames: 1500,
        vocabSize: 51866,
        maxDecSeq: 256,
        maxSourcePositions: 448,
        prefillT: 64,
        verifyT: 0,
        stackedState: false
    )

    public static let largeV3 = WhisperV2ModelLayout(
        variantName: "large-v3",
        nMels: 128,
        dModel: 1280,
        dFF: 5120,
        nHeads: 20,
        encLayers: 32,
        decLayers: 32,
        audioFrames: 1500,
        vocabSize: 51866,
        maxDecSeq: 256,
        maxSourcePositions: 448,
        prefillT: 64,
        verifyT: 16,
        stackedState: true
    )

    public func validate() throws {
        guard !variantName.isEmpty else {
            throw WhisperV2ConversionError.invalidLayout("variantName must be non-empty")
        }
        guard nMels > 0, dModel > 0, dFF > 0, nHeads > 0 else {
            throw WhisperV2ConversionError.invalidLayout("nMels, dModel, dFF, and nHeads must be positive")
        }
        guard dModel % nHeads == 0 else {
            throw WhisperV2ConversionError.invalidLayout("dModel (\(dModel)) must be divisible by nHeads (\(nHeads))")
        }
        guard encLayers > 0, decLayers > 0 else {
            throw WhisperV2ConversionError.invalidLayout("encLayers and decLayers must be positive")
        }
        guard audioFrames > 0, vocabSize > 0, maxDecSeq > 0, maxSourcePositions > 0 else {
            throw WhisperV2ConversionError.invalidLayout("audioFrames, vocabSize, maxDecSeq, and maxSourcePositions must be positive")
        }
        guard prefillT > 0, prefillT <= maxDecSeq else {
            throw WhisperV2ConversionError.invalidLayout("prefillT (\(prefillT)) must be in 1...\(maxDecSeq)")
        }
        guard verifyT == 0 || (verifyT > 1 && verifyT <= maxDecSeq) else {
            throw WhisperV2ConversionError.invalidLayout("verifyT (\(verifyT)) must be 0 or in 2...\(maxDecSeq)")
        }
    }
}

/// Typed errors emitted by `WhisperSafetensorsToCoreMLV2Converter`.
public enum WhisperV2ConversionError: Error, LocalizedError, Sendable, Equatable {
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
        case .invalidLayout(let detail):
            return "Invalid Whisper V2 model layout: \(detail)"
        case .invalidHeader(let detail):
            return "Invalid safetensors header: \(detail)"
        case .missingTensor(let name):
            return "Missing required Whisper tensor: \(name)"
        case .unexpectedDType(let tensor, let actual):
            return "Unsupported dtype '\(actual)' for tensor '\(tensor)' (expected F16, BF16, or F32)"
        case .unexpectedShape(let tensor, let expected, let actual):
            return "Unexpected shape for '\(tensor)': expected \(expected), got \(actual)"
        case .invalidOffsets(let tensor):
            return "Invalid byte offsets for tensor '\(tensor)'"
        case .compilationFailed(let model, let detail):
            return "Failed to compile \(model) with CoreML: \(detail)"
        case .cancelled:
            return "Whisper V2 CoreML conversion was cancelled"
        }
    }
}

/// Zero-Python, low-RAM, low-disk streaming converter that turns standard Hugging Face
/// `openai/whisper-large-v3-turbo` / `openai/whisper-large-v3` (or MLX Whisper) `model.safetensors`
/// directly into Skydive's V2 CoreML ANE bundle (`AudioEncoder_v2.mlmodelc`, `TextDecoder_v2.mlmodelc`,
/// `decoder_token_embeddings.bin`, `decoder_pos_embeddings.bin`, `v2_config.json`).
public enum WhisperSafetensorsToCoreMLV2Converter {
    private static let rowsPerQuantChunk = 512
    private static let copyChunkBytes = 4 * 1024 * 1024

    public static func convert(
        safetensorsURL: URL,
        outputDirectory: URL,
        layout: WhisperV2ModelLayout,
        onProgress: (@Sendable (Double, String) -> Void)? = nil
    ) throws {
        try layout.validate()
        let fm = FileManager.default
        try fm.createDirectory(at: outputDirectory, withIntermediateDirectories: true)

        let reader = try SafetensorsReader(url: safetensorsURL)
        defer { reader.close() }

        let tmpRoot = outputDirectory
            .deletingLastPathComponent()
            .appendingPathComponent(".whisper-v2-build-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpRoot) }

        // 1. Export FP16 decoder token & positional embeddings via streaming copy/convert.
        onProgress?(0.02, "Exporting Whisper decoder embeddings...")
        let tokMeta = try reader.require(
            ["model.decoder.embed_tokens.weight", "decoder.token_embedding.weight"],
            expectedShape: [layout.vocabSize, layout.dModel]
        )
        let posMeta = try reader.require(
            ["model.decoder.embed_positions.weight", "decoder.positional_embedding"],
            expectedShape: [layout.maxSourcePositions, layout.dModel]
        )
        try reader.exportAsFP16Binary(
            meta: tokMeta,
            to: outputDirectory.appendingPathComponent("decoder_token_embeddings.bin")
        )
        try reader.exportAsFP16Binary(
            meta: posMeta,
            to: outputDirectory.appendingPathComponent("decoder_pos_embeddings.bin")
        )
        if Task.isCancelled { throw WhisperV2ConversionError.cancelled }

        // 2. Build & compile TextDecoder_v2.mlpackage -> TextDecoder_v2.mlmodelc, then delete .mlpackage immediately.
        onProgress?(0.12, "Building TextDecoder_v2 CoreML package...")
        let decPkgURL = tmpRoot.appendingPathComponent("TextDecoder_v2.mlpackage", isDirectory: true)
        try buildTextDecoderPackage(
            reader: reader,
            layout: layout,
            packageURL: decPkgURL,
            onProgress: { frac in
                onProgress?(0.12 + frac * 0.23, "Writing TextDecoder_v2 weights...")
            }
        )
        if Task.isCancelled { throw WhisperV2ConversionError.cancelled }
        onProgress?(0.36, "Compiling TextDecoder_v2 for Apple Neural Engine...")
        try compileAndInstall(
            packageURL: decPkgURL,
            modelName: "TextDecoder_v2",
            destinationDirectory: outputDirectory
        )
        try? fm.removeItem(at: decPkgURL)
        if Task.isCancelled { throw WhisperV2ConversionError.cancelled }

        // 3. Build & compile AudioEncoder_v2.mlpackage -> AudioEncoder_v2.mlmodelc, then delete .mlpackage immediately.
        onProgress?(0.55, "Building AudioEncoder_v2 CoreML package...")
        let encPkgURL = tmpRoot.appendingPathComponent("AudioEncoder_v2.mlpackage", isDirectory: true)
        try buildAudioEncoderPackage(
            reader: reader,
            layout: layout,
            packageURL: encPkgURL,
            onProgress: { frac in
                onProgress?(0.55 + frac * 0.25, "Writing AudioEncoder_v2 weights...")
            }
        )
        if Task.isCancelled { throw WhisperV2ConversionError.cancelled }
        onProgress?(0.82, "Compiling AudioEncoder_v2 for Apple Neural Engine...")
        try compileAndInstall(
            packageURL: encPkgURL,
            modelName: "AudioEncoder_v2",
            destinationDirectory: outputDirectory
        )
        try? fm.removeItem(at: encPkgURL)

        // 4. Write v2_config.json matching WhisperCoreMLANEV2Engine schema.
        let v2Config: [String: Any] = [
            "v2_schema": 1,
            "variant": layout.variantName,
            "d_model": layout.dModel,
            "n_heads": layout.nHeads,
            "head_dim": layout.headDim,
            "enc_layers": layout.encLayers,
            "dec_layers": layout.decLayers,
            "stacked_state": layout.stackedState,
            "audio_frames": layout.audioFrames,
            "vocab_size": layout.vocabSize,
            "max_dec_seq": layout.maxDecSeq,
            "prefill_t": layout.prefillT,
            "verify_t": layout.verifyT,
        ]
        let configData = try JSONSerialization.data(withJSONObject: v2Config, options: [.prettyPrinted, .sortedKeys])
        var configWithNewline = configData
        configWithNewline.append(0x0A)
        try configWithNewline.write(
            to: outputDirectory.appendingPathComponent("v2_config.json"),
            options: .atomic
        )
        onProgress?(1.0, "Whisper V2 CoreML bundle ready")
    }

    // MARK: - CoreML Compilation & Install

    private static func compileAndInstall(
        packageURL: URL,
        modelName: String,
        destinationDirectory: URL
    ) throws {
        let compiledTempURL: URL
        do {
            compiledTempURL = try MLModel.compileModel(at: packageURL)
        } catch {
            throw WhisperV2ConversionError.compilationFailed(model: modelName, detail: error.localizedDescription)
        }
        let fm = FileManager.default
        defer { try? fm.removeItem(at: compiledTempURL) }

        let dstURL = destinationDirectory.appendingPathComponent("\(modelName).mlmodelc", isDirectory: true)
        if fm.fileExists(atPath: dstURL.path) {
            try fm.removeItem(at: dstURL)
        }
        try fm.moveItem(at: compiledTempURL, to: dstURL)
    }

    // MARK: - AudioEncoder_v2 Builder

    private struct EncoderWeightRefs {
        let conv1Weight: WeightBlobRef
        let conv1Bias: UInt64
        let conv2Weight: WeightBlobRef
        let conv2Bias: UInt64
        let posEmb: UInt64
        let blocks: [EncoderBlockRefs]
        let lnPostGamma: UInt64
        let lnPostBeta: UInt64
        let crossKVs: [LinearBlobRefs]
    }

    private struct EncoderBlockRefs {
        let ln1Gamma: UInt64
        let ln1Beta: UInt64
        let qkv: LinearBlobRefs
        let outProj: LinearBlobRefs
        let ln2Gamma: UInt64
        let ln2Beta: UInt64
        let fc1: LinearBlobRefs
        let fc2: LinearBlobRefs
    }

    private struct DecoderWeightRefs {
        let blocks: [DecoderBlockRefs]
        let lnGamma: UInt64
        let lnBeta: UInt64
        let lmHead: WeightBlobRef
    }

    private struct DecoderBlockRefs {
        let ln1Gamma: UInt64
        let ln1Beta: UInt64
        let selfQKV: LinearBlobRefs
        let selfOut: LinearBlobRefs
        let ln2Gamma: UInt64
        let ln2Beta: UInt64
        let crossQ: LinearBlobRefs
        let crossOut: LinearBlobRefs
        let ln3Gamma: UInt64
        let ln3Beta: UInt64
        let fc1: LinearBlobRefs
        let fc2: LinearBlobRefs
    }

    private enum WeightBlobRef {
        case fp16(offset: UInt64)
        case int8PerChannel(dataOffset: UInt64, scaleOffset: UInt64)
    }

    private struct LinearBlobRefs {
        let weight: WeightBlobRef
        let biasOffset: UInt64?
        let outC: Int
        let inC: Int
    }

    private static func buildAudioEncoderPackage(
        reader: SafetensorsReader,
        layout: WhisperV2ModelLayout,
        packageURL: URL,
        onProgress: (Double) -> Void
    ) throws {
        let (dataDir, weightsURL) = try createMLPackageSkeleton(at: packageURL)
        let blobWriter = try CoreMLBlobWriter(url: weightsURL)
        var finalized = false
        defer { if !finalized { blobWriter.abort() } }

        // Frontend conv1 & conv2 (supports HF [out, in, k] and MLX [out, k, in])
        let c1W = try reader.requireConv1dWeight(
            ["model.encoder.conv1.weight", "encoder.conv1.weight"],
            outChannels: layout.dModel,
            inChannels: layout.nMels,
            kernelSize: 3
        )
        let c1B = try reader.require(
            ["model.encoder.conv1.bias", "encoder.conv1.bias"],
            expectedShape: [layout.dModel]
        )
        let conv1WeightRef = try writeConv1dWeight(
            reader: reader,
            meta: c1W.meta,
            isMLXLayout: c1W.isMLXLayout,
            outC: layout.dModel,
            inC: layout.nMels,
            kernelSize: 3,
            threshold: layout.quantizeWeightThresholdElements,
            into: blobWriter
        )
        let conv1BiasOff = try reader.writeVectorAsFP16Blob(meta: c1B, into: blobWriter)

        let c2W = try reader.requireConv1dWeight(
            ["model.encoder.conv2.weight", "encoder.conv2.weight"],
            outChannels: layout.dModel,
            inChannels: layout.dModel,
            kernelSize: 3
        )
        let c2B = try reader.require(
            ["model.encoder.conv2.bias", "encoder.conv2.bias"],
            expectedShape: [layout.dModel]
        )
        let conv2WeightRef = try writeConv1dWeight(
            reader: reader,
            meta: c2W.meta,
            isMLXLayout: c2W.isMLXLayout,
            outC: layout.dModel,
            inC: layout.dModel,
            kernelSize: 3,
            threshold: layout.quantizeWeightThresholdElements,
            into: blobWriter
        )
        let conv2BiasOff = try reader.writeVectorAsFP16Blob(meta: c2B, into: blobWriter)

        // Positional embedding [audioFrames, dModel] -> transposed [1, dModel, 1, audioFrames] FP16
        let posEmbOff: UInt64
        if let encPos = reader.find("model.encoder.embed_positions.weight") ?? reader.find("encoder.embed_positions.weight") {
            try encPos.validateShape([layout.audioFrames, layout.dModel])
            let posData = try reader.readAllAsFloat(meta: encPos)
            var transposed = [UInt16](repeating: 0, count: layout.dModel * layout.audioFrames)
            for t in 0..<layout.audioFrames {
                let rowOff = t * layout.dModel
                for c in 0..<layout.dModel {
                    transposed[c * layout.audioFrames + t] = Float16(posData[rowOff + c]).bitPattern
                }
            }
            posEmbOff = try blobWriter.writeFP16Blob(bitPatterns: transposed)
        } else {
            // MLX Whisper omits sinusoidal positional embeddings from the checkpoint.
            let transposed = makeWhisperSinusoidalPosEmbeddingsFP16(
                length: layout.audioFrames,
                channels: layout.dModel
            )
            posEmbOff = try blobWriter.writeFP16Blob(bitPatterns: transposed)
        }

        let totalWork = Double(layout.encLayers + layout.decLayers)
        var blocks: [EncoderBlockRefs] = []
        blocks.reserveCapacity(layout.encLayers)
        for i in 0..<layout.encLayers {
            if Task.isCancelled { throw WhisperV2ConversionError.cancelled }
            let hf = "model.encoder.layers.\(i)"
            let mlx = "encoder.blocks.\(i)"
            let ln1G = try reader.writeVectorAsFP16Blob(
                meta: try reader.require(["\(hf).self_attn_layer_norm.weight", "\(mlx).attn_ln.weight"], expectedShape: [layout.dModel]),
                into: blobWriter
            )
            let ln1B = try reader.writeVectorAsFP16Blob(
                meta: try reader.require(["\(hf).self_attn_layer_norm.bias", "\(mlx).attn_ln.bias"], expectedShape: [layout.dModel]),
                into: blobWriter
            )
            let qkv = try writeFusedLinear(
                reader: reader,
                matrices: [
                    (
                        try reader.require(["\(hf).self_attn.q_proj.weight", "\(mlx).attn.query.weight"], expectedShape: [layout.dModel, layout.dModel]),
                        try reader.require(["\(hf).self_attn.q_proj.bias", "\(mlx).attn.query.bias"], expectedShape: [layout.dModel])
                    ),
                    (
                        try reader.require(["\(hf).self_attn.k_proj.weight", "\(mlx).attn.key.weight"], expectedShape: [layout.dModel, layout.dModel]),
                        reader.find("\(hf).self_attn.k_proj.bias") ?? reader.find("\(mlx).attn.key.bias")
                    ),
                    (
                        try reader.require(["\(hf).self_attn.v_proj.weight", "\(mlx).attn.value.weight"], expectedShape: [layout.dModel, layout.dModel]),
                        try reader.require(["\(hf).self_attn.v_proj.bias", "\(mlx).attn.value.bias"], expectedShape: [layout.dModel])
                    ),
                ],
                inC: layout.dModel,
                partOutC: layout.dModel,
                threshold: layout.quantizeWeightThresholdElements,
                into: blobWriter
            )
            let outProj = try writeFusedLinear(
                reader: reader,
                matrices: [
                    (
                        try reader.require(["\(hf).self_attn.out_proj.weight", "\(mlx).attn.out.weight"], expectedShape: [layout.dModel, layout.dModel]),
                        try reader.require(["\(hf).self_attn.out_proj.bias", "\(mlx).attn.out.bias"], expectedShape: [layout.dModel])
                    ),
                ],
                inC: layout.dModel,
                partOutC: layout.dModel,
                threshold: layout.quantizeWeightThresholdElements,
                into: blobWriter
            )
            let ln2G = try reader.writeVectorAsFP16Blob(
                meta: try reader.require(["\(hf).final_layer_norm.weight", "\(mlx).mlp_ln.weight"], expectedShape: [layout.dModel]),
                into: blobWriter
            )
            let ln2B = try reader.writeVectorAsFP16Blob(
                meta: try reader.require(["\(hf).final_layer_norm.bias", "\(mlx).mlp_ln.bias"], expectedShape: [layout.dModel]),
                into: blobWriter
            )
            let fc1 = try writeFusedLinear(
                reader: reader,
                matrices: [
                    (
                        try reader.require(["\(hf).fc1.weight", "\(mlx).mlp1.weight"], expectedShape: [layout.dFF, layout.dModel]),
                        try reader.require(["\(hf).fc1.bias", "\(mlx).mlp1.bias"], expectedShape: [layout.dFF])
                    ),
                ],
                inC: layout.dModel,
                partOutC: layout.dFF,
                threshold: layout.quantizeWeightThresholdElements,
                into: blobWriter
            )
            let fc2 = try writeFusedLinear(
                reader: reader,
                matrices: [
                    (
                        try reader.require(["\(hf).fc2.weight", "\(mlx).mlp2.weight"], expectedShape: [layout.dModel, layout.dFF]),
                        try reader.require(["\(hf).fc2.bias", "\(mlx).mlp2.bias"], expectedShape: [layout.dModel])
                    ),
                ],
                inC: layout.dFF,
                partOutC: layout.dModel,
                threshold: layout.quantizeWeightThresholdElements,
                into: blobWriter
            )
            blocks.append(EncoderBlockRefs(
                ln1Gamma: ln1G, ln1Beta: ln1B,
                qkv: qkv, outProj: outProj,
                ln2Gamma: ln2G, ln2Beta: ln2B,
                fc1: fc1, fc2: fc2
            ))
            onProgress(Double(i + 1) / max(1.0, totalWork))
        }

        let lnPostG = try reader.writeVectorAsFP16Blob(
            meta: try reader.require(["model.encoder.layer_norm.weight", "encoder.ln_post.weight"], expectedShape: [layout.dModel]),
            into: blobWriter
        )
        let lnPostB = try reader.writeVectorAsFP16Blob(
            meta: try reader.require(["model.encoder.layer_norm.bias", "encoder.ln_post.bias"], expectedShape: [layout.dModel]),
            into: blobWriter
        )

        var crossKVs: [LinearBlobRefs] = []
        crossKVs.reserveCapacity(layout.decLayers)
        for j in 0..<layout.decLayers {
            if Task.isCancelled { throw WhisperV2ConversionError.cancelled }
            let hf = "model.decoder.layers.\(j).encoder_attn"
            let mlx = "decoder.blocks.\(j).cross_attn"
            let kv = try writeFusedLinear(
                reader: reader,
                matrices: [
                    (
                        try reader.require(["\(hf).k_proj.weight", "\(mlx).key.weight"], expectedShape: [layout.dModel, layout.dModel]),
                        reader.find("\(hf).k_proj.bias") ?? reader.find("\(mlx).key.bias")
                    ),
                    (
                        try reader.require(["\(hf).v_proj.weight", "\(mlx).value.weight"], expectedShape: [layout.dModel, layout.dModel]),
                        try reader.require(["\(hf).v_proj.bias", "\(mlx).value.bias"], expectedShape: [layout.dModel])
                    ),
                ],
                inC: layout.dModel,
                partOutC: layout.dModel,
                threshold: layout.quantizeWeightThresholdElements,
                into: blobWriter
            )
            crossKVs.append(kv)
            onProgress(Double(layout.encLayers + j + 1) / max(1.0, totalWork))
        }

        try blobWriter.finalize()
        finalized = true

        let refs = EncoderWeightRefs(
            conv1Weight: conv1WeightRef, conv1Bias: conv1BiasOff,
            conv2Weight: conv2WeightRef, conv2Bias: conv2BiasOff,
            posEmb: posEmbOff,
            blocks: blocks,
            lnPostGamma: lnPostG, lnPostBeta: lnPostB,
            crossKVs: crossKVs
        )
        let modelBytes = buildAudioEncoderModelProtobuf(layout: layout, refs: refs)
        try modelBytes.write(to: dataDir.appendingPathComponent("model.mlmodel"), options: .atomic)
    }

    // MARK: - TextDecoder_v2 Builder

    private static func buildTextDecoderPackage(
        reader: SafetensorsReader,
        layout: WhisperV2ModelLayout,
        packageURL: URL,
        onProgress: (Double) -> Void
    ) throws {
        let (dataDir, weightsURL) = try createMLPackageSkeleton(at: packageURL)
        let blobWriter = try CoreMLBlobWriter(url: weightsURL)
        var finalized = false
        defer { if !finalized { blobWriter.abort() } }

        var blocks: [DecoderBlockRefs] = []
        blocks.reserveCapacity(layout.decLayers)
        let totalWork = Double(layout.decLayers + 1)

        for j in 0..<layout.decLayers {
            if Task.isCancelled { throw WhisperV2ConversionError.cancelled }
            let hf = "model.decoder.layers.\(j)"
            let mlx = "decoder.blocks.\(j)"

            let ln1G = try reader.writeVectorAsFP16Blob(
                meta: try reader.require(["\(hf).self_attn_layer_norm.weight", "\(mlx).attn_ln.weight"], expectedShape: [layout.dModel]),
                into: blobWriter
            )
            let ln1B = try reader.writeVectorAsFP16Blob(
                meta: try reader.require(["\(hf).self_attn_layer_norm.bias", "\(mlx).attn_ln.bias"], expectedShape: [layout.dModel]),
                into: blobWriter
            )
            let selfQKV = try writeFusedLinear(
                reader: reader,
                matrices: [
                    (
                        try reader.require(["\(hf).self_attn.q_proj.weight", "\(mlx).attn.query.weight"], expectedShape: [layout.dModel, layout.dModel]),
                        try reader.require(["\(hf).self_attn.q_proj.bias", "\(mlx).attn.query.bias"], expectedShape: [layout.dModel])
                    ),
                    (
                        try reader.require(["\(hf).self_attn.k_proj.weight", "\(mlx).attn.key.weight"], expectedShape: [layout.dModel, layout.dModel]),
                        reader.find("\(hf).self_attn.k_proj.bias") ?? reader.find("\(mlx).attn.key.bias")
                    ),
                    (
                        try reader.require(["\(hf).self_attn.v_proj.weight", "\(mlx).attn.value.weight"], expectedShape: [layout.dModel, layout.dModel]),
                        try reader.require(["\(hf).self_attn.v_proj.bias", "\(mlx).attn.value.bias"], expectedShape: [layout.dModel])
                    ),
                ],
                inC: layout.dModel,
                partOutC: layout.dModel,
                threshold: layout.quantizeWeightThresholdElements,
                into: blobWriter
            )
            let selfOut = try writeFusedLinear(
                reader: reader,
                matrices: [
                    (
                        try reader.require(["\(hf).self_attn.out_proj.weight", "\(mlx).attn.out.weight"], expectedShape: [layout.dModel, layout.dModel]),
                        try reader.require(["\(hf).self_attn.out_proj.bias", "\(mlx).attn.out.bias"], expectedShape: [layout.dModel])
                    ),
                ],
                inC: layout.dModel,
                partOutC: layout.dModel,
                threshold: layout.quantizeWeightThresholdElements,
                into: blobWriter
            )
            let ln2G = try reader.writeVectorAsFP16Blob(
                meta: try reader.require(["\(hf).encoder_attn_layer_norm.weight", "\(mlx).cross_attn_ln.weight"], expectedShape: [layout.dModel]),
                into: blobWriter
            )
            let ln2B = try reader.writeVectorAsFP16Blob(
                meta: try reader.require(["\(hf).encoder_attn_layer_norm.bias", "\(mlx).cross_attn_ln.bias"], expectedShape: [layout.dModel]),
                into: blobWriter
            )
            let crossQ = try writeFusedLinear(
                reader: reader,
                matrices: [
                    (
                        try reader.require(["\(hf).encoder_attn.q_proj.weight", "\(mlx).cross_attn.query.weight"], expectedShape: [layout.dModel, layout.dModel]),
                        try reader.require(["\(hf).encoder_attn.q_proj.bias", "\(mlx).cross_attn.query.bias"], expectedShape: [layout.dModel])
                    ),
                ],
                inC: layout.dModel,
                partOutC: layout.dModel,
                threshold: layout.quantizeWeightThresholdElements,
                into: blobWriter
            )
            let crossOut = try writeFusedLinear(
                reader: reader,
                matrices: [
                    (
                        try reader.require(["\(hf).encoder_attn.out_proj.weight", "\(mlx).cross_attn.out.weight"], expectedShape: [layout.dModel, layout.dModel]),
                        try reader.require(["\(hf).encoder_attn.out_proj.bias", "\(mlx).cross_attn.out.bias"], expectedShape: [layout.dModel])
                    ),
                ],
                inC: layout.dModel,
                partOutC: layout.dModel,
                threshold: layout.quantizeWeightThresholdElements,
                into: blobWriter
            )
            let ln3G = try reader.writeVectorAsFP16Blob(
                meta: try reader.require(["\(hf).final_layer_norm.weight", "\(mlx).mlp_ln.weight"], expectedShape: [layout.dModel]),
                into: blobWriter
            )
            let ln3B = try reader.writeVectorAsFP16Blob(
                meta: try reader.require(["\(hf).final_layer_norm.bias", "\(mlx).mlp_ln.bias"], expectedShape: [layout.dModel]),
                into: blobWriter
            )
            let fc1 = try writeFusedLinear(
                reader: reader,
                matrices: [
                    (
                        try reader.require(["\(hf).fc1.weight", "\(mlx).mlp1.weight"], expectedShape: [layout.dFF, layout.dModel]),
                        try reader.require(["\(hf).fc1.bias", "\(mlx).mlp1.bias"], expectedShape: [layout.dFF])
                    ),
                ],
                inC: layout.dModel,
                partOutC: layout.dFF,
                threshold: layout.quantizeWeightThresholdElements,
                into: blobWriter
            )
            let fc2 = try writeFusedLinear(
                reader: reader,
                matrices: [
                    (
                        try reader.require(["\(hf).fc2.weight", "\(mlx).mlp2.weight"], expectedShape: [layout.dModel, layout.dFF]),
                        try reader.require(["\(hf).fc2.bias", "\(mlx).mlp2.bias"], expectedShape: [layout.dModel])
                    ),
                ],
                inC: layout.dFF,
                partOutC: layout.dModel,
                threshold: layout.quantizeWeightThresholdElements,
                into: blobWriter
            )
            blocks.append(DecoderBlockRefs(
                ln1Gamma: ln1G, ln1Beta: ln1B,
                selfQKV: selfQKV, selfOut: selfOut,
                ln2Gamma: ln2G, ln2Beta: ln2B,
                crossQ: crossQ, crossOut: crossOut,
                ln3Gamma: ln3G, ln3Beta: ln3B,
                fc1: fc1, fc2: fc2
            ))
            onProgress(Double(j + 1) / totalWork)
        }

        let lnG = try reader.writeVectorAsFP16Blob(
            meta: try reader.require(["model.decoder.layer_norm.weight", "decoder.ln.weight"], expectedShape: [layout.dModel]),
            into: blobWriter
        )
        let lnB = try reader.writeVectorAsFP16Blob(
            meta: try reader.require(["model.decoder.layer_norm.bias", "decoder.ln.bias"], expectedShape: [layout.dModel]),
            into: blobWriter
        )

        // Tied lm_head = token_embedding [vocabSize, dModel], streamed in 512-row chunks (< 4 MB RAM!).
        let tokMeta = try reader.require(
            ["model.decoder.embed_tokens.weight", "decoder.token_embedding.weight"],
            expectedShape: [layout.vocabSize, layout.dModel]
        )
        let lmHeadRef = try writeMatrixWeight(
            reader: reader,
            meta: tokMeta,
            outC: layout.vocabSize,
            inC: layout.dModel,
            threshold: layout.quantizeWeightThresholdElements,
            into: blobWriter
        )
        onProgress(1.0)

        try blobWriter.finalize()
        finalized = true

        let refs = DecoderWeightRefs(blocks: blocks, lnGamma: lnG, lnBeta: lnB, lmHead: lmHeadRef)
        let modelBytes = buildTextDecoderModelProtobuf(layout: layout, refs: refs)
        try modelBytes.write(to: dataDir.appendingPathComponent("model.mlmodel"), options: .atomic)
    }

    // MARK: - Weight Quantization & Streaming Helpers

    private static func writeConv1dWeight(
        reader: SafetensorsReader,
        meta: TensorMeta,
        isMLXLayout: Bool,
        outC: Int,
        inC: Int,
        kernelSize: Int,
        threshold: Int,
        into blobWriter: CoreMLBlobWriter
    ) throws -> WeightBlobRef {
        let totalElements = outC * inC * kernelSize
        let rowWidth = inC * kernelSize
        let shouldQuantize = totalElements > threshold

        if !shouldQuantize {
            let offset = try blobWriter.beginBlob(dataType: .float16, sizeInBytes: UInt64(totalElements * 2))
            var rowBuf = [Float](repeating: 0, count: rowWidth)
            var outBuf = [UInt16](repeating: 0, count: rowWidth)
            for o in 0..<outC {
                try reader.readFloats(meta: meta, elementOffset: o * rowWidth, count: rowWidth, into: &rowBuf)
                if isMLXLayout {
                    for k in 0..<kernelSize {
                        for i in 0..<inC {
                            outBuf[i * kernelSize + k] = Float16(rowBuf[k * inC + i]).bitPattern
                        }
                    }
                } else {
                    for idx in 0..<rowWidth {
                        outBuf[idx] = Float16(rowBuf[idx]).bitPattern
                    }
                }
                try outBuf.withUnsafeBytes { try blobWriter.append($0) }
            }
            try blobWriter.endBlob()
            return .fp16(offset: offset)
        }

        let dataOff = try blobWriter.beginBlob(dataType: .int8, sizeInBytes: UInt64(totalElements))
        var scales = [UInt16](repeating: 0, count: outC)
        var rowBuf = [Float](repeating: 0, count: rowWidth)
        var qBuf = [Int8](repeating: 0, count: rowWidth)
        for o in 0..<outC {
            try reader.readFloats(meta: meta, elementOffset: o * rowWidth, count: rowWidth, into: &rowBuf)
            let (scaleF16, invScale) = computePerChannelScale(rowBuf)
            scales[o] = scaleF16.bitPattern
            if isMLXLayout {
                for k in 0..<kernelSize {
                    for i in 0..<inC {
                        qBuf[i * kernelSize + k] = quantizeInt8(rowBuf[k * inC + i] * invScale)
                    }
                }
            } else {
                for idx in 0..<rowWidth {
                    qBuf[idx] = quantizeInt8(rowBuf[idx] * invScale)
                }
            }
            try qBuf.withUnsafeBytes { try blobWriter.append($0) }
        }
        try blobWriter.endBlob()
        let scaleOff = try blobWriter.writeFP16Blob(bitPatterns: scales)
        return .int8PerChannel(dataOffset: dataOff, scaleOffset: scaleOff)
    }

    private static func writeMatrixWeight(
        reader: SafetensorsReader,
        meta: TensorMeta,
        outC: Int,
        inC: Int,
        threshold: Int,
        into blobWriter: CoreMLBlobWriter
    ) throws -> WeightBlobRef {
        let totalElements = outC * inC
        if totalElements <= threshold {
            let offset = try blobWriter.beginBlob(dataType: .float16, sizeInBytes: UInt64(totalElements * 2))
            try streamFP16Rows(reader: reader, meta: meta, rows: outC, cols: inC, into: blobWriter)
            try blobWriter.endBlob()
            return .fp16(offset: offset)
        }
        let dataOff = try blobWriter.beginBlob(dataType: .int8, sizeInBytes: UInt64(totalElements))
        var scales = [UInt16]()
        scales.reserveCapacity(outC)
        try streamQuantizedInt8Rows(reader: reader, meta: meta, rows: outC, cols: inC, scalesOut: &scales, into: blobWriter)
        try blobWriter.endBlob()
        let scaleOff = try blobWriter.writeFP16Blob(bitPatterns: scales)
        return .int8PerChannel(dataOffset: dataOff, scaleOffset: scaleOff)
    }

    private static func writeFusedLinear(
        reader: SafetensorsReader,
        matrices: [(weight: TensorMeta, bias: TensorMeta?)],
        inC: Int,
        partOutC: Int,
        threshold: Int,
        into blobWriter: CoreMLBlobWriter
    ) throws -> LinearBlobRefs {
        let totalOutC = partOutC * matrices.count
        let totalElements = totalOutC * inC
        let weightRef: WeightBlobRef

        if totalElements <= threshold {
            let wOff = try blobWriter.beginBlob(dataType: .float16, sizeInBytes: UInt64(totalElements * 2))
            for item in matrices {
                try streamFP16Rows(reader: reader, meta: item.weight, rows: partOutC, cols: inC, into: blobWriter)
            }
            try blobWriter.endBlob()
            weightRef = .fp16(offset: wOff)
        } else {
            let dataOff = try blobWriter.beginBlob(dataType: .int8, sizeInBytes: UInt64(totalElements))
            var scales = [UInt16]()
            scales.reserveCapacity(totalOutC)
            for item in matrices {
                try streamQuantizedInt8Rows(reader: reader, meta: item.weight, rows: partOutC, cols: inC, scalesOut: &scales, into: blobWriter)
            }
            try blobWriter.endBlob()
            let scaleOff = try blobWriter.writeFP16Blob(bitPatterns: scales)
            weightRef = .int8PerChannel(dataOffset: dataOff, scaleOffset: scaleOff)
        }

        let bOff = try blobWriter.beginBlob(dataType: .float16, sizeInBytes: UInt64(totalOutC * 2))
        let zeroBias = [UInt16](repeating: 0, count: partOutC)
        for item in matrices {
            if let bMeta = item.bias {
                try bMeta.validateShape([partOutC])
                let vals = try reader.readAllAsFloat(meta: bMeta)
                let fp16 = vals.map { Float16($0).bitPattern }
                try fp16.withUnsafeBytes { try blobWriter.append($0) }
            } else {
                try zeroBias.withUnsafeBytes { try blobWriter.append($0) }
            }
        }
        try blobWriter.endBlob()

        return LinearBlobRefs(weight: weightRef, biasOffset: bOff, outC: totalOutC, inC: inC)
    }

    private static func streamFP16Rows(
        reader: SafetensorsReader,
        meta: TensorMeta,
        rows: Int,
        cols: Int,
        into blobWriter: CoreMLBlobWriter
    ) throws {
        var floatBuf = [Float]()
        var fp16Buf = [UInt16]()
        var rowStart = 0
        while rowStart < rows {
            let chunkRows = min(rowsPerQuantChunk, rows - rowStart)
            let count = chunkRows * cols
            if floatBuf.count != count { floatBuf = [Float](repeating: 0, count: count) }
            if fp16Buf.count != count { fp16Buf = [UInt16](repeating: 0, count: count) }
            try reader.readFloats(meta: meta, elementOffset: rowStart * cols, count: count, into: &floatBuf)
            for i in 0..<count {
                fp16Buf[i] = Float16(floatBuf[i]).bitPattern
            }
            try fp16Buf.withUnsafeBytes { try blobWriter.append($0) }
            rowStart += chunkRows
        }
    }

    private static func streamQuantizedInt8Rows(
        reader: SafetensorsReader,
        meta: TensorMeta,
        rows: Int,
        cols: Int,
        scalesOut: inout [UInt16],
        into blobWriter: CoreMLBlobWriter
    ) throws {
        var floatBuf = [Float]()
        var qBuf = [Int8]()
        var rowStart = 0
        while rowStart < rows {
            let chunkRows = min(rowsPerQuantChunk, rows - rowStart)
            let count = chunkRows * cols
            if floatBuf.count != count { floatBuf = [Float](repeating: 0, count: count) }
            if qBuf.count != count { qBuf = [Int8](repeating: 0, count: count) }
            try reader.readFloats(meta: meta, elementOffset: rowStart * cols, count: count, into: &floatBuf)
            for r in 0..<chunkRows {
                let rowOff = r * cols
                var maxAbs: Float = 0
                for c in 0..<cols {
                    let a = abs(floatBuf[rowOff + c])
                    if a > maxAbs { maxAbs = a }
                }
                let rawScale = max(maxAbs / 127.0, 1e-7)
                var scaleF16 = Float16(rawScale)
                if !scaleF16.isFinite || scaleF16 == 0 {
                    scaleF16 = Float16(1e-5)
                }
                let invScale = 1.0 / Float(scaleF16)
                scalesOut.append(scaleF16.bitPattern)
                for c in 0..<cols {
                    qBuf[rowOff + c] = quantizeInt8(floatBuf[rowOff + c] * invScale)
                }
            }
            try qBuf.withUnsafeBytes { try blobWriter.append($0) }
            rowStart += chunkRows
        }
    }

    @inline(__always)
    private static func computePerChannelScale(_ values: [Float]) -> (Float16, Float) {
        var maxAbs: Float = 0
        for v in values {
            let a = abs(v)
            if a > maxAbs { maxAbs = a }
        }
        var scaleF16 = Float16(max(maxAbs / 127.0, 1e-7))
        if !scaleF16.isFinite || scaleF16 == 0 {
            scaleF16 = Float16(1e-5)
        }
        return (scaleF16, 1.0 / Float(scaleF16))
    }

    @inline(__always)
    private static func quantizeInt8(_ scaled: Float) -> Int8 {
        if !scaled.isFinite { return 0 }
        let rounded = Int(scaled.rounded(.toNearestOrEven))
        return Int8(max(-127, min(127, rounded)))
    }

    /// Generates OpenAI Whisper sinusoidal positional embeddings transposed to `[channels, length]` FP16.
    private static func makeWhisperSinusoidalPosEmbeddingsFP16(length: Int, channels: Int) -> [UInt16] {
        let half = channels / 2
        let logInc = log(10000.0) / Double(max(1, half - 1))
        var invTimescales = [Double](repeating: 0, count: half)
        for j in 0..<half {
            invTimescales[j] = exp(-logInc * Double(j))
        }
        var out = [UInt16](repeating: 0, count: channels * length)
        for t in 0..<length {
            let td = Double(t)
            for j in 0..<half {
                let angle = td * invTimescales[j]
                out[j * length + t] = Float16(Float(sin(angle))).bitPattern
                out[(half + j) * length + t] = Float16(Float(cos(angle))).bitPattern
            }
        }
        return out
    }

    // MARK: - .mlpackage Skeleton

    private static func createMLPackageSkeleton(at packageURL: URL) throws -> (dataDir: URL, weightsURL: URL) {
        let fm = FileManager.default
        if fm.fileExists(atPath: packageURL.path) {
            try fm.removeItem(at: packageURL)
        }
        let dataDir = packageURL.appendingPathComponent("Data/com.apple.CoreML", isDirectory: true)
        let weightsDir = dataDir.appendingPathComponent("weights", isDirectory: true)
        try fm.createDirectory(at: weightsDir, withIntermediateDirectories: true)

        let modelUUID = UUID().uuidString.uppercased()
        let weightsUUID = UUID().uuidString.uppercased()
        let manifest: [String: Any] = [
            "fileFormatVersion": "1.0.0",
            "itemInfoEntries": [
                modelUUID: [
                    "author": "com.apple.CoreML",
                    "description": "CoreML Model Specification",
                    "name": "model.mlmodel",
                    "path": "com.apple.CoreML/model.mlmodel",
                ],
                weightsUUID: [
                    "author": "com.apple.CoreML",
                    "description": "CoreML Model Weights",
                    "name": "weights",
                    "path": "com.apple.CoreML/weights",
                ],
            ],
            "rootModelIdentifier": modelUUID,
        ]
        let manifestData = try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
        try manifestData.write(to: packageURL.appendingPathComponent("Manifest.json"), options: .atomic)
        return (dataDir, weightsDir.appendingPathComponent("weight.bin"))
    }

    // MARK: - MIL Graph Builders

    private static func buildAudioEncoderModelProtobuf(
        layout: WhisperV2ModelLayout,
        refs: EncoderWeightRefs
    ) -> Data {
        let b = MILFunctionBuilder()
        let T = layout.audioFrames
        let melT = 2 * T
        let d = layout.dModel
        let h = layout.nHeads
        let hd = layout.headDim
        let attnScale = Float16(1.0 / sqrt(Double(hd)))

        b.addInput("melspectrogram_features", shape: [1, layout.nMels, 1, melT], dtype: .float16)

        // Frontend conv1 + GELU + conv2 + GELU + pos_emb
        let c1Out = b.addConv(
            x: "melspectrogram_features",
            weight: refs.conv1Weight,
            biasOffset: refs.conv1Bias,
            outC: d, inC: layout.nMels, kH: 1, kW: 3,
            strideW: 1, padType: "custom", pad: [0, 0, 1, 1],
            outShape: [1, d, 1, melT]
        )
        let g1 = b.addGelu(x: c1Out, shape: [1, d, 1, melT])
        let c2Out = b.addConv(
            x: g1,
            weight: refs.conv2Weight,
            biasOffset: refs.conv2Bias,
            outC: d, inC: d, kH: 1, kW: 3,
            strideW: 2, padType: "custom", pad: [0, 0, 1, 1],
            outShape: [1, d, 1, T]
        )
        let g2 = b.addGelu(x: c2Out, shape: [1, d, 1, T])
        let posConst = b.addBlobConst(offset: refs.posEmb, shape: [1, d, 1, T], dtype: .float16)
        var x = b.addBinary("add", lhs: g2, rhs: posConst, shape: [1, d, 1, T])

        let splitQKV = b.addConstInt32Vec([d, d, d])
        let splitKV = b.addConstInt32Vec([d, d])
        let axis1 = b.addConstInt32Scalar(1)
        let axis0 = b.addConstInt32Scalar(0)
        let axisNeg1 = b.addConstInt32Scalar(-1)
        let interleaveFalse = b.addConstBoolScalar(false)
        let perm0132 = b.addConstInt32Vec([0, 1, 3, 2])
        let shape1HHdT = b.addConstInt32Vec([1, h, hd, T])
        let shape1D1T = b.addConstInt32Vec([1, d, 1, T])
        let attnScaleConst = b.addConstFP16Scalar(attnScale)

        for blk in refs.blocks {
            let h1 = b.addLayerNormNCHW(x: x, gammaOffset: blk.ln1Gamma, betaOffset: blk.ln1Beta, dModel: d, seqLen: T)
            let qkv = b.addConv1x1(x: h1, linear: blk.qkv, outShape: [1, 3 * d, 1, T])
            let qkvParts = b.addSplit(x: qkv, axis: axis1, splitSizes: splitQKV, outputShapes: [[1, d, 1, T], [1, d, 1, T], [1, d, 1, T]])
            let qR = b.addReshape(x: qkvParts[0], shapeConst: shape1HHdT, outShape: [1, h, hd, T])
            let qT = b.addTranspose(x: qR, permConst: perm0132, outShape: [1, h, T, hd])
            let qScaled = b.addBinary("mul", lhs: qT, rhs: attnScaleConst, shape: [1, h, T, hd])
            let kT = b.addReshape(x: qkvParts[1], shapeConst: shape1HHdT, outShape: [1, h, hd, T])
            let vR = b.addReshape(x: qkvParts[2], shapeConst: shape1HHdT, outShape: [1, h, hd, T])
            let vT = b.addTranspose(x: vR, permConst: perm0132, outShape: [1, h, T, hd])

            let attnOut: String
            if h > 2 && h % 2 == 0 {
                let groups = h / 2
                let groupSizes = b.addConstInt32Vec([Int](repeating: 2, count: groups))
                let qChunks = b.addSplit(x: qScaled, axis: axis1, splitSizes: groupSizes, outputShapes: Array(repeating: [1, 2, T, hd], count: groups))
                let kChunks = b.addSplit(x: kT, axis: axis1, splitSizes: groupSizes, outputShapes: Array(repeating: [1, 2, hd, T], count: groups))
                let vChunks = b.addSplit(x: vT, axis: axis1, splitSizes: groupSizes, outputShapes: Array(repeating: [1, 2, T, hd], count: groups))
                var parts: [String] = []
                parts.reserveCapacity(groups)
                for g in 0..<groups {
                    let sc = b.addMatMul(x: qChunks[g], y: kChunks[g], tx: false, ty: false, outShape: [1, 2, T, T])
                    let probs = b.addSoftmax(x: sc, axisConst: axisNeg1, shape: [1, 2, T, T])
                    parts.append(b.addMatMul(x: probs, y: vChunks[g], tx: false, ty: false, outShape: [1, 2, T, hd]))
                }
                attnOut = b.addConcat(values: parts, axisConst: axis1, interleaveConst: interleaveFalse, outShape: [1, h, T, hd])
            } else {
                let sc = b.addMatMul(x: qScaled, y: kT, tx: false, ty: false, outShape: [1, h, T, T])
                let probs = b.addSoftmax(x: sc, axisConst: axisNeg1, shape: [1, h, T, T])
                attnOut = b.addMatMul(x: probs, y: vT, tx: false, ty: false, outShape: [1, h, T, hd])
            }

            let attnTrans = b.addTranspose(x: attnOut, permConst: perm0132, outShape: [1, h, hd, T])
            let attnResh = b.addReshape(x: attnTrans, shapeConst: shape1D1T, outShape: [1, d, 1, T])
            let projOut = b.addConv1x1(x: attnResh, linear: blk.outProj, outShape: [1, d, 1, T])
            x = b.addBinary("add", lhs: x, rhs: projOut, shape: [1, d, 1, T])

            let h2 = b.addLayerNormNCHW(x: x, gammaOffset: blk.ln2Gamma, betaOffset: blk.ln2Beta, dModel: d, seqLen: T)
            let ff1 = b.addConv1x1(x: h2, linear: blk.fc1, outShape: [1, layout.dFF, 1, T])
            let ffAct = b.addGelu(x: ff1, shape: [1, layout.dFF, 1, T])
            let ff2 = b.addConv1x1(x: ffAct, linear: blk.fc2, outShape: [1, d, 1, T])
            x = b.addBinary("add", lhs: x, rhs: ff2, shape: [1, d, 1, T])
        }

        let encNorm = b.addLayerNormNCHW(x: x, gammaOffset: refs.lnPostGamma, betaOffset: refs.lnPostBeta, dModel: d, seqLen: T)

        var ckList: [String] = []
        var cvList: [String] = []
        ckList.reserveCapacity(layout.decLayers)
        cvList.reserveCapacity(layout.decLayers)
        for kv in refs.crossKVs {
            let proj = b.addConv1x1(x: encNorm, linear: kv, outShape: [1, 2 * d, 1, T])
            let parts = b.addSplit(x: proj, axis: axis1, splitSizes: splitKV, outputShapes: [[1, d, 1, T], [1, d, 1, T]])
            ckList.append(b.addReshape(x: parts[0], shapeConst: shape1HHdT, outShape: [1, h, hd, T]))
            let vR = b.addReshape(x: parts[1], shapeConst: shape1HHdT, outShape: [1, h, hd, T])
            cvList.append(b.addTranspose(x: vR, permConst: perm0132, outShape: [1, h, T, hd]))
        }

        let crossK: String
        let crossV: String
        if layout.decLayers == 1 {
            crossK = ckList[0]
            crossV = cvList[0]
        } else {
            crossK = b.addConcat(values: ckList, axisConst: axis0, interleaveConst: interleaveFalse, outShape: [layout.decLayers, h, hd, T])
            crossV = b.addConcat(values: cvList, axisConst: axis0, interleaveConst: interleaveFalse, outShape: [layout.decLayers, h, T, hd])
        }

        b.outputs = [crossK, crossV]

        var model = ProtoEncoder()
        model.writeInt32(field: 1, value: 9) // specificationVersion = 9 (iOS 18 / macOS 15)

        var desc = ProtoEncoder()
        desc.writeMessage(field: 1, encodeFeatureDesc(name: "melspectrogram_features", shape: [1, layout.nMels, 1, melT], isState: false))
        let namedCrossK = b.addIdentityRename(x: crossK, targetName: "cross_k", shape: [layout.decLayers, h, hd, T])
        let namedCrossV = b.addIdentityRename(x: crossV, targetName: "cross_v", shape: [layout.decLayers, h, T, hd])
        b.outputs = [namedCrossK, namedCrossV]
        desc.writeMessage(field: 10, encodeFeatureDesc(name: "cross_k", shape: [layout.decLayers, h, hd, T], isState: false))
        desc.writeMessage(field: 10, encodeFeatureDesc(name: "cross_v", shape: [layout.decLayers, h, T, hd], isState: false))
        desc.writeMessage(field: 100, encodeMetadata(description: "Skydive Whisper V2 AudioEncoder (\(layout.variantName))"))
        model.writeMessage(field: 2, desc)

        var prog = ProtoEncoder()
        prog.writeInt64(field: 1, value: 1) // version = 1
        prog.writeMapEntry(field: 2, key: "main", value: b.encodeFunction())
        model.writeMessage(field: 502, prog)
        return model.data
    }

    private static func buildTextDecoderModelProtobuf(
        layout: WhisperV2ModelLayout,
        refs: DecoderWeightRefs
    ) -> Data {
        var specs: [(name: String, seqLen: Int, allLogits: Bool)] = [
            ("decode", 1, false),
            ("prefill", layout.prefillT, false),
        ]
        if layout.verifyT > 1 {
            specs.append(("verify", layout.verifyT, true))
        }

        var model = ProtoEncoder()
        model.writeInt32(field: 1, value: 9) // specificationVersion = 9 (multi-function + state)

        var desc = ProtoEncoder()
        var prog = ProtoEncoder()
        prog.writeInt64(field: 1, value: 1)

        let d = layout.dModel
        let h = layout.nHeads
        let hd = layout.headDim
        let L = layout.decLayers
        let F = layout.audioFrames
        let M = layout.maxDecSeq
        let V = layout.vocabSize

        for spec in specs {
            let fnBuilder = buildDecoderFunction(layout: layout, refs: refs, seqLen: spec.seqLen, allLogits: spec.allLogits)
            prog.writeMapEntry(field: 2, key: spec.name, value: fnBuilder.encodeFunction())

            var fnDesc = ProtoEncoder()
            fnDesc.writeString(field: 1, value: spec.name)
            fnDesc.writeMessage(field: 2, encodeFeatureDesc(name: "input_embeds", shape: [1, spec.seqLen, d], isState: false))
            fnDesc.writeMessage(field: 2, encodeFeatureDesc(name: "cross_k", shape: [L, h, hd, F], isState: false))
            fnDesc.writeMessage(field: 2, encodeFeatureDesc(name: "cross_v", shape: [L, h, F, hd], isState: false))
            fnDesc.writeMessage(field: 2, encodeFeatureDesc(name: "attention_mask", shape: [1, 1, spec.seqLen, M], isState: false))
            fnDesc.writeMessage(field: 2, encodeFeatureDesc(name: "write_mask", shape: [1, 1, M, spec.seqLen], isState: false))
            let outT = spec.allLogits ? spec.seqLen : 1
            fnDesc.writeMessage(field: 3, encodeFeatureDesc(name: "logits", shape: [1, outT, V], isState: false))

            if layout.stackedState {
                fnDesc.writeMessage(field: 6, encodeFeatureDesc(name: "self_k", shape: [L, h, M, hd], isState: true))
                fnDesc.writeMessage(field: 6, encodeFeatureDesc(name: "self_v", shape: [L, h, M, hd], isState: true))
            } else {
                for j in 0..<L {
                    fnDesc.writeMessage(field: 6, encodeFeatureDesc(name: "self_k_\(j)", shape: [1, h, M, hd], isState: true))
                    fnDesc.writeMessage(field: 6, encodeFeatureDesc(name: "self_v_\(j)", shape: [1, h, M, hd], isState: true))
                }
            }
            desc.writeMessage(field: 20, fnDesc)
        }

        desc.writeString(field: 21, value: "decode")
        desc.writeMessage(field: 100, encodeMetadata(description: "Skydive Whisper V2 TextDecoder (\(layout.variantName))"))
        model.writeMessage(field: 2, desc)
        model.writeMessage(field: 502, prog)
        return model.data
    }

    private static func buildDecoderFunction(
        layout: WhisperV2ModelLayout,
        refs: DecoderWeightRefs,
        seqLen T: Int,
        allLogits: Bool
    ) -> MILFunctionBuilder {
        let b = MILFunctionBuilder()
        let d = layout.dModel
        let h = layout.nHeads
        let hd = layout.headDim
        let L = layout.decLayers
        let F = layout.audioFrames
        let M = layout.maxDecSeq
        let V = layout.vocabSize
        let attnScale = Float16(1.0 / sqrt(Double(hd)))

        b.addInput("input_embeds", shape: [1, T, d], dtype: .float16)
        b.addInput("cross_k", shape: [L, h, hd, F], dtype: .float16)
        b.addInput("cross_v", shape: [L, h, F, hd], dtype: .float16)
        b.addInput("attention_mask", shape: [1, 1, T, M], dtype: .float16)
        b.addInput("write_mask", shape: [1, 1, M, T], dtype: .float16)
        if layout.stackedState {
            b.addStateInput("self_k", shape: [L, h, M, hd], dtype: .float16)
            b.addStateInput("self_v", shape: [L, h, M, hd], dtype: .float16)
        } else {
            for j in 0..<L {
                b.addStateInput("self_k_\(j)", shape: [1, h, M, hd], dtype: .float16)
                b.addStateInput("self_v_\(j)", shape: [1, h, M, hd], dtype: .float16)
            }
        }

        let perm021 = b.addConstInt32Vec([0, 2, 1])
        let perm0132 = b.addConstInt32Vec([0, 1, 3, 2])
        let axes2 = b.addConstInt32Vec([2])
        let axesNeg1 = b.addConstInt32Vec([-1])
        let axis0 = b.addConstInt32Scalar(0)
        let axis1 = b.addConstInt32Scalar(1)
        let axisNeg1 = b.addConstInt32Scalar(-1)
        let keepDimsTrue = b.addConstBoolScalar(true)
        let interleaveFalse = b.addConstBoolScalar(false)
        let oneFP16 = b.addConstFP16Scalar(Float16(1.0))
        let attnScaleConst = b.addConstFP16Scalar(attnScale)
        let splitQKV = b.addConstInt32Vec([d, d, d])
        let shape1HHdT = b.addConstInt32Vec([1, h, hd, T])
        let shape1D1T = b.addConstInt32Vec([1, d, 1, T])

        // x: [1, T, d] -> [1, d, T] -> [1, d, 1, T]
        let xT = b.addTranspose(x: "input_embeds", permConst: perm021, outShape: [1, d, T])
        var x = b.addExpandDims(x: xT, axesConst: axes2, outShape: [1, d, 1, T])

        // keep = 1.0 - reduce_sum(write_mask, axes=[-1], keep_dims=true) -> [1, 1, M, 1]
        let wmSum = b.addReduceSum(x: "write_mask", axesConst: axesNeg1, keepDimsConst: keepDimsTrue, outShape: [1, 1, M, 1])
        let keep = b.addBinary("sub", lhs: oneFP16, rhs: wmSum, shape: [1, 1, M, 1])

        let kcAll = layout.stackedState ? b.addReadState(stateName: "self_k", shape: [L, h, M, hd]) : ""
        let vcAll = layout.stackedState ? b.addReadState(stateName: "self_v", shape: [L, h, M, hd]) : ""
        var newKList: [String] = []
        var newVList: [String] = []
        if layout.stackedState {
            newKList.reserveCapacity(L)
            newVList.reserveCapacity(L)
        }

        let endMaskLayer = b.addConstBoolVec([false, true, true, true])
        let beginMaskLayer = b.addConstBoolVec([false, true, true, true])

        for j in 0..<L {
            let blk = refs.blocks[j]

            // 1. Self-attention
            let h1 = b.addLayerNormNCHW(x: x, gammaOffset: blk.ln1Gamma, betaOffset: blk.ln1Beta, dModel: d, seqLen: T)
            let qkv = b.addConv1x1(x: h1, linear: blk.selfQKV, outShape: [1, 3 * d, 1, T])
            let qkvParts = b.addSplit(x: qkv, axis: axis1, splitSizes: splitQKV, outputShapes: [[1, d, 1, T], [1, d, 1, T], [1, d, 1, T]])
            let qR = b.addReshape(x: qkvParts[0], shapeConst: shape1HHdT, outShape: [1, h, hd, T])
            let q = b.addTranspose(x: qR, permConst: perm0132, outShape: [1, h, T, hd])
            let kR = b.addReshape(x: qkvParts[1], shapeConst: shape1HHdT, outShape: [1, h, hd, T])
            let k = b.addTranspose(x: kR, permConst: perm0132, outShape: [1, h, T, hd])
            let vR = b.addReshape(x: qkvParts[2], shapeConst: shape1HHdT, outShape: [1, h, hd, T])
            let v = b.addTranspose(x: vR, permConst: perm0132, outShape: [1, h, T, hd])

            let kc: String
            let vc: String
            let layerBegin = b.addConstInt32Vec([j, 0, 0, 0])
            let layerEndKV = b.addConstInt32Vec([j + 1, h, M, hd])
            if layout.stackedState {
                kc = b.addSliceByIndex(x: kcAll, beginConst: layerBegin, endConst: layerEndKV, beginMaskConst: beginMaskLayer, endMaskConst: endMaskLayer, outShape: [1, h, M, hd])
                vc = b.addSliceByIndex(x: vcAll, beginConst: layerBegin, endConst: layerEndKV, beginMaskConst: beginMaskLayer, endMaskConst: endMaskLayer, outShape: [1, h, M, hd])
            } else {
                kc = b.addReadState(stateName: "self_k_\(j)", shape: [1, h, M, hd])
                vc = b.addReadState(stateName: "self_v_\(j)", shape: [1, h, M, hd])
            }

            let kcKeep = b.addBinary("mul", lhs: kc, rhs: keep, shape: [1, h, M, hd])
            let kcWrite = b.addMatMul(x: "write_mask", y: k, tx: false, ty: false, outShape: [1, h, M, hd])
            let kcNew = b.addBinary("add", lhs: kcKeep, rhs: kcWrite, shape: [1, h, M, hd])

            let vcKeep = b.addBinary("mul", lhs: vc, rhs: keep, shape: [1, h, M, hd])
            let vcWrite = b.addMatMul(x: "write_mask", y: v, tx: false, ty: false, outShape: [1, h, M, hd])
            let vcNew = b.addBinary("add", lhs: vcKeep, rhs: vcWrite, shape: [1, h, M, hd])

            if layout.stackedState {
                newKList.append(kcNew)
                newVList.append(vcNew)
            } else {
                b.addWriteState(stateName: "self_k_\(j)", readState: kc, data: kcNew, shape: [1, h, M, hd])
                b.addWriteState(stateName: "self_v_\(j)", readState: vc, data: vcNew, shape: [1, h, M, hd])
            }

            let qScaled = b.addBinary("mul", lhs: q, rhs: attnScaleConst, shape: [1, h, T, hd])
            let selfScoresRaw = b.addMatMul(x: qScaled, y: kcNew, tx: false, ty: true, outShape: [1, h, T, M])
            let selfScores = b.addBinary("add", lhs: selfScoresRaw, rhs: "attention_mask", shape: [1, h, T, M])
            let selfProbs = b.addSoftmax(x: selfScores, axisConst: axisNeg1, shape: [1, h, T, M])
            let saOut = b.addMatMul(x: selfProbs, y: vcNew, tx: false, ty: false, outShape: [1, h, T, hd])
            let saTrans = b.addTranspose(x: saOut, permConst: perm0132, outShape: [1, h, hd, T])
            let saResh = b.addReshape(x: saTrans, shapeConst: shape1D1T, outShape: [1, d, 1, T])
            let saProj = b.addConv1x1(x: saResh, linear: blk.selfOut, outShape: [1, d, 1, T])
            x = b.addBinary("add", lhs: x, rhs: saProj, shape: [1, d, 1, T])

            // 2. Cross-attention (precomputed cross_k / cross_v)
            let h2 = b.addLayerNormNCHW(x: x, gammaOffset: blk.ln2Gamma, betaOffset: blk.ln2Beta, dModel: d, seqLen: T)
            let cqRaw = b.addConv1x1(x: h2, linear: blk.crossQ, outShape: [1, d, 1, T])
            let cqR = b.addReshape(x: cqRaw, shapeConst: shape1HHdT, outShape: [1, h, hd, T])
            let cq = b.addTranspose(x: cqR, permConst: perm0132, outShape: [1, h, T, hd])
            let cqScaled = b.addBinary("mul", lhs: cq, rhs: attnScaleConst, shape: [1, h, T, hd])

            let endCrossK = b.addConstInt32Vec([j + 1, h, hd, F])
            let endCrossV = b.addConstInt32Vec([j + 1, h, F, hd])
            let ck = b.addSliceByIndex(x: "cross_k", beginConst: layerBegin, endConst: endCrossK, beginMaskConst: beginMaskLayer, endMaskConst: endMaskLayer, outShape: [1, h, hd, F])
            let cv = b.addSliceByIndex(x: "cross_v", beginConst: layerBegin, endConst: endCrossV, beginMaskConst: beginMaskLayer, endMaskConst: endMaskLayer, outShape: [1, h, F, hd])
            let cScores = b.addMatMul(x: cqScaled, y: ck, tx: false, ty: false, outShape: [1, h, T, F])
            let cProbs = b.addSoftmax(x: cScores, axisConst: axisNeg1, shape: [1, h, T, F])
            let caOut = b.addMatMul(x: cProbs, y: cv, tx: false, ty: false, outShape: [1, h, T, hd])
            let caTrans = b.addTranspose(x: caOut, permConst: perm0132, outShape: [1, h, hd, T])
            let caResh = b.addReshape(x: caTrans, shapeConst: shape1D1T, outShape: [1, d, 1, T])
            let caProj = b.addConv1x1(x: caResh, linear: blk.crossOut, outShape: [1, d, 1, T])
            x = b.addBinary("add", lhs: x, rhs: caProj, shape: [1, d, 1, T])

            // 3. Feed-forward
            let h3 = b.addLayerNormNCHW(x: x, gammaOffset: blk.ln3Gamma, betaOffset: blk.ln3Beta, dModel: d, seqLen: T)
            let ff1 = b.addConv1x1(x: h3, linear: blk.fc1, outShape: [1, layout.dFF, 1, T])
            let ffAct = b.addGelu(x: ff1, shape: [1, layout.dFF, 1, T])
            let ff2 = b.addConv1x1(x: ffAct, linear: blk.fc2, outShape: [1, d, 1, T])
            x = b.addBinary("add", lhs: x, rhs: ff2, shape: [1, d, 1, T])
        }

        if layout.stackedState {
            let kCat = (L == 1)
                ? newKList[0]
                : b.addConcat(values: newKList, axisConst: axis0, interleaveConst: interleaveFalse, outShape: [L, h, M, hd])
            let vCat = (L == 1)
                ? newVList[0]
                : b.addConcat(values: newVList, axisConst: axis0, interleaveConst: interleaveFalse, outShape: [L, h, M, hd])
            b.addWriteState(stateName: "self_k", readState: kcAll, data: kCat, shape: [L, h, M, hd])
            b.addWriteState(stateName: "self_v", readState: vcAll, data: vCat, shape: [L, h, M, hd])
        }

        let headIn: String
        let headT: Int
        if allLogits || T == 1 {
            headIn = x
            headT = T
        } else {
            let beginTail = b.addConstInt32Vec([0, 0, 0, T - 1])
            let endTail = b.addConstInt32Vec([1, d, 1, T])
            let maskTail = b.addConstBoolVec([true, true, true, false])
            headIn = b.addSliceByIndex(x: x, beginConst: beginTail, endConst: endTail, beginMaskConst: maskTail, endMaskConst: maskTail, outShape: [1, d, 1, 1])
            headT = 1
        }

        let lnOut = b.addLayerNormNCHW(x: headIn, gammaOffset: refs.lnGamma, betaOffset: refs.lnBeta, dModel: d, seqLen: headT)
        let lmConv = b.addConv(
            x: lnOut,
            weight: refs.lmHead,
            biasOffset: nil,
            outC: V, inC: d, kH: 1, kW: 1,
            strideW: 1, padType: "valid", pad: [0, 0, 0, 0],
            outShape: [1, V, 1, headT]
        )
        let squeezed = b.addSqueeze(x: lmConv, axesConst: axes2, outShape: [1, V, headT])
        let logits = b.addTranspose(x: squeezed, permConst: perm021, outShape: [1, headT, V], outputName: "logits")
        b.outputs = [logits]
        return b
    }

    // MARK: - Safetensors Streaming Reader

    private struct TensorMeta {
        let name: String
        let dtype: String
        let shape: [Int]
        let absStart: UInt64
        let absEnd: UInt64

        var elementCount: Int { shape.reduce(1, *) }

        var elementByteSize: Int {
            switch dtype {
            case "F16", "BF16": return 2
            case "F32": return 4
            default: return 0
            }
        }

        func validateShape(_ expected: [Int]) throws {
            guard shape == expected else {
                throw WhisperV2ConversionError.unexpectedShape(tensor: name, expected: expected, actual: shape)
            }
        }
    }

    private final class SafetensorsReader {
        private let handle: FileHandle
        private let tensors: [String: TensorMeta]

        init(url: URL) throws {
            let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
            let fileSize = (attrs[.size] as? NSNumber)?.uint64Value ?? 0
            guard fileSize >= 8 else {
                throw WhisperV2ConversionError.invalidHeader("File smaller than 8-byte safetensors header length")
            }
            let handle = try FileHandle(forReadingFrom: url)
            do {
                guard let lenData = try handle.read(upToCount: 8), lenData.count == 8 else {
                    throw WhisperV2ConversionError.invalidHeader("Could not read 8-byte header length")
                }
                let headerLen = lenData.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 0, as: UInt64.self).littleEndian }
                let (dataOffset, overflow) = headerLen.addingReportingOverflow(8)
                guard !overflow, headerLen > 0, dataOffset <= fileSize else {
                    throw WhisperV2ConversionError.invalidHeader("Header length \(headerLen) exceeds file size \(fileSize)")
                }
                guard let headerData = try handle.read(upToCount: Int(headerLen)), headerData.count == Int(headerLen) else {
                    throw WhisperV2ConversionError.invalidHeader("Truncated safetensors JSON header")
                }
                guard let jsonObj = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
                    throw WhisperV2ConversionError.invalidHeader("Safetensors header must be a JSON object")
                }

                var map: [String: TensorMeta] = [:]
                for (name, rawVal) in jsonObj where name != "__metadata__" {
                    guard let entry = rawVal as? [String: Any],
                          let dtype = entry["dtype"] as? String,
                          let shape = entry["shape"] as? [Int],
                          let offsets = entry["data_offsets"] as? [NSNumber],
                          offsets.count == 2
                    else {
                        throw WhisperV2ConversionError.invalidHeader("Malformed tensor metadata for '\(name)'")
                    }
                    guard dtype == "F16" || dtype == "BF16" || dtype == "F32" else {
                        throw WhisperV2ConversionError.unexpectedDType(tensor: name, actual: dtype)
                    }
                    let relStart = offsets[0].int64Value
                    let relEnd = offsets[1].int64Value
                    guard relStart >= 0, relEnd >= relStart else {
                        throw WhisperV2ConversionError.invalidOffsets(tensor: name)
                    }
                    let (absStart, ov1) = dataOffset.addingReportingOverflow(UInt64(relStart))
                    let (absEnd, ov2) = dataOffset.addingReportingOverflow(UInt64(relEnd))
                    guard !ov1, !ov2, absEnd <= fileSize else {
                        throw WhisperV2ConversionError.invalidOffsets(tensor: name)
                    }
                    let elemSize: UInt64 = (dtype == "F32") ? 4 : 2
                    let elemCount = shape.reduce(UInt64(1)) { $0 &* UInt64(max(0, $1)) }
                    guard !shape.contains(where: { $0 < 0 }), absEnd - absStart == elemCount * elemSize else {
                        throw WhisperV2ConversionError.invalidOffsets(tensor: name)
                    }
                    map[name] = TensorMeta(name: name, dtype: dtype, shape: shape, absStart: absStart, absEnd: absEnd)
                }
                self.handle = handle
                self.tensors = map
            } catch {
                try? handle.close()
                throw error
            }
        }

        func close() {
            try? handle.close()
        }

        func find(_ name: String) -> TensorMeta? {
            tensors[name]
        }

        func require(_ candidates: [String], expectedShape: [Int]) throws -> TensorMeta {
            for name in candidates {
                if let m = tensors[name] {
                    try m.validateShape(expectedShape)
                    return m
                }
            }
            throw WhisperV2ConversionError.missingTensor(candidates.joined(separator: " | "))
        }

        func requireConv1dWeight(
            _ candidates: [String],
            outChannels: Int,
            inChannels: Int,
            kernelSize: Int
        ) throws -> (meta: TensorMeta, isMLXLayout: Bool) {
            let hfShape = [outChannels, inChannels, kernelSize]
            let mlxShape = [outChannels, kernelSize, inChannels]
            for name in candidates {
                if let m = tensors[name] {
                    if m.shape == hfShape { return (m, false) }
                    if m.shape == mlxShape { return (m, true) }
                    throw WhisperV2ConversionError.unexpectedShape(tensor: name, expected: hfShape, actual: m.shape)
                }
            }
            throw WhisperV2ConversionError.missingTensor(candidates.joined(separator: " | "))
        }

        func readFloats(meta: TensorMeta, elementOffset: Int, count: Int, into dst: inout [Float]) throws {
            let byteSize = meta.elementByteSize
            let start = meta.absStart + UInt64(elementOffset * byteSize)
            let readLen = count * byteSize
            try handle.seek(toOffset: start)
            guard let data = try handle.read(upToCount: readLen), data.count == readLen else {
                throw WhisperV2ConversionError.invalidOffsets(tensor: meta.name)
            }
            data.withUnsafeBytes { raw in
                let base = raw.baseAddress!
                switch meta.dtype {
                case "F16":
                    for i in 0..<count {
                        let bits = base.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self).littleEndian
                        dst[i] = Float(Float16(bitPattern: bits))
                    }
                case "BF16":
                    for i in 0..<count {
                        let bits = UInt32(base.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self).littleEndian) << 16
                        dst[i] = Float(bitPattern: bits)
                    }
                case "F32":
                    for i in 0..<count {
                        let bits = base.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self).littleEndian
                        dst[i] = Float(bitPattern: bits)
                    }
                default:
                    break
                }
            }
        }

        func readAllAsFloat(meta: TensorMeta) throws -> [Float] {
            var buf = [Float](repeating: 0, count: meta.elementCount)
            try readFloats(meta: meta, elementOffset: 0, count: meta.elementCount, into: &buf)
            return buf
        }

        func writeVectorAsFP16Blob(meta: TensorMeta, into blobWriter: CoreMLBlobWriter) throws -> UInt64 {
            let vals = try readAllAsFloat(meta: meta)
            return try blobWriter.writeFP16Blob(bitPatterns: vals.map { Float16($0).bitPattern })
        }

        func exportAsFP16Binary(meta: TensorMeta, to destinationURL: URL) throws {
            let fm = FileManager.default
            if fm.fileExists(atPath: destinationURL.path) {
                try fm.removeItem(at: destinationURL)
            }
            guard fm.createFile(atPath: destinationURL.path, contents: nil) else {
                throw CocoaError(.fileWriteUnknown)
            }
            let outHandle = try FileHandle(forWritingTo: destinationURL)
            defer { try? outHandle.close() }

            if meta.dtype == "F16" {
                try handle.seek(toOffset: meta.absStart)
                var remaining = Int(meta.absEnd - meta.absStart)
                while remaining > 0 {
                    let take = min(copyChunkBytes, remaining)
                    guard let chunk = try handle.read(upToCount: take), chunk.count == take else {
                        throw WhisperV2ConversionError.invalidOffsets(tensor: meta.name)
                    }
                    try outHandle.write(contentsOf: chunk)
                    remaining -= take
                }
            } else {
                let totalElems = meta.elementCount
                let elemsPerChunk = max(1, copyChunkBytes / 4)
                var floatBuf = [Float]()
                var fp16Buf = [UInt16]()
                var offset = 0
                while offset < totalElems {
                    let count = min(elemsPerChunk, totalElems - offset)
                    if floatBuf.count != count { floatBuf = [Float](repeating: 0, count: count) }
                    if fp16Buf.count != count { fp16Buf = [UInt16](repeating: 0, count: count) }
                    try readFloats(meta: meta, elementOffset: offset, count: count, into: &floatBuf)
                    for i in 0..<count {
                        fp16Buf[i] = Float16(floatBuf[i]).bitPattern
                    }
                    try fp16Buf.withUnsafeBytes { try outHandle.write(contentsOf: Data($0)) }
                    offset += count
                }
            }
            try outHandle.synchronize()
        }
    }

    // MARK: - CoreML MILBlob v2 Writer

    private final class CoreMLBlobWriter {
        enum BlobDataType: UInt32 {
            case float16 = 1
            case int8 = 4
        }

        private let handle: FileHandle
        private let fileURL: URL
        private var blobCount: UInt32 = 0
        private var currentOffset: UInt64 = 64
        private var activeBlobRemaining: UInt64 = 0

        init(url: URL) throws {
            self.fileURL = url
            let fm = FileManager.default
            if fm.fileExists(atPath: url.path) {
                try fm.removeItem(at: url)
            }
            guard fm.createFile(atPath: url.path, contents: nil) else {
                throw CocoaError(.fileWriteUnknown)
            }
            let handle = try FileHandle(forWritingTo: url)
            var header = Data(count: 64)
            header.withUnsafeMutableBytes { ptr in
                ptr.storeBytes(of: UInt32(0).littleEndian, toByteOffset: 0, as: UInt32.self)
                ptr.storeBytes(of: UInt32(2).littleEndian, toByteOffset: 4, as: UInt32.self)
            }
            try handle.write(contentsOf: header)
            self.handle = handle
        }

        func beginBlob(dataType: BlobDataType, sizeInBytes: UInt64) throws -> UInt64 {
            let alignPad = (64 - (currentOffset % 64)) % 64
            if alignPad > 0 {
                try handle.write(contentsOf: Data(count: Int(alignPad)))
                currentOffset += alignPad
            }
            let metaOffset = currentOffset
            let dataOffset = metaOffset + 64
            var meta = Data(count: 64)
            meta.withUnsafeMutableBytes { ptr in
                ptr.storeBytes(of: UInt32(0xDEAD_BEEF).littleEndian, toByteOffset: 0, as: UInt32.self)
                ptr.storeBytes(of: dataType.rawValue.littleEndian, toByteOffset: 4, as: UInt32.self)
                ptr.storeBytes(of: sizeInBytes.littleEndian, toByteOffset: 8, as: UInt64.self)
                ptr.storeBytes(of: dataOffset.littleEndian, toByteOffset: 16, as: UInt64.self)
            }
            try handle.write(contentsOf: meta)
            currentOffset += 64
            activeBlobRemaining = sizeInBytes
            blobCount += 1
            return metaOffset
        }

        func append(_ buffer: UnsafeRawBufferPointer) throws {
            let count = UInt64(buffer.count)
            precondition(count <= activeBlobRemaining, "CoreMLBlobWriter overflow")
            try handle.write(contentsOf: Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: buffer.baseAddress!), count: buffer.count, deallocator: .none))
            currentOffset += count
            activeBlobRemaining -= count
        }

        func endBlob() throws {
            precondition(activeBlobRemaining == 0, "CoreMLBlobWriter underrun: \(activeBlobRemaining) bytes missing")
            let alignPad = (64 - (currentOffset % 64)) % 64
            if alignPad > 0 {
                try handle.write(contentsOf: Data(count: Int(alignPad)))
                currentOffset += alignPad
            }
        }

        func writeFP16Blob(bitPatterns: [UInt16]) throws -> UInt64 {
            let off = try beginBlob(dataType: .float16, sizeInBytes: UInt64(bitPatterns.count * 2))
            try bitPatterns.withUnsafeBytes { try append($0) }
            try endBlob()
            return off
        }

        func finalize() throws {
            try handle.seek(toOffset: 0)
            var countLE = blobCount.littleEndian
            try handle.write(contentsOf: withUnsafeBytes(of: &countLE) { Data($0) })
            try handle.synchronize()
            try handle.close()
        }

        func abort() {
            try? handle.close()
            try? FileManager.default.removeItem(at: fileURL)
        }
    }

    // MARK: - Minimal MIL + CoreML Protobuf Builder

    private enum MILDataType: Int32 {
        case bool = 1
        case string = 2
        case float16 = 10
        case float32 = 11
        case int8 = 21
        case int32 = 23
    }

    private struct MILInputSpec {
        let name: String
        let shape: [Int]
        let dtype: MILDataType
        let isState: Bool
    }

    private final class MILFunctionBuilder {
        private var inputs: [MILInputSpec] = []
        private var ops: [Data] = []
        var outputs: [String] = []
        private var nextID: Int = 0

        private func fresh(_ prefix: String) -> String {
            nextID += 1
            return "\(prefix)_\(nextID)"
        }

        func addInput(_ name: String, shape: [Int], dtype: MILDataType) {
            inputs.append(MILInputSpec(name: name, shape: shape, dtype: dtype, isState: false))
        }

        func addStateInput(_ name: String, shape: [Int], dtype: MILDataType) {
            inputs.append(MILInputSpec(name: name, shape: shape, dtype: dtype, isState: true))
        }

        // MARK: Op Helpers

        private func appendOp(
            type: String,
            inputs: [(String, MILArgument)] = [],
            outputs: [(String, [Int], MILDataType)],
            attributes: [(String, Data)] = [],
            explicitName: String? = nil
        ) {
            var op = ProtoEncoder()
            op.writeString(field: 1, value: type)
            for (k, arg) in inputs {
                op.writeMapEntry(field: 2, key: k, value: arg.encode())
            }
            for (outName, outShape, outDType) in outputs {
                op.writeMessage(field: 3, encodeNamedValueType(name: outName, shape: outShape, dtype: outDType, isState: false))
            }
            let attrName = explicitName ?? outputs.first?.0 ?? fresh("op")
            op.writeMapEntry(field: 5, key: "name", value: encodeStringValue(attrName))
            for (k, v) in attributes {
                op.writeMapEntry(field: 5, key: k, value: v)
            }
            ops.append(op.data)
        }

        private enum MILArgument {
            case name(String)
            case value(Data)
            case names([String])

            func encode() -> Data {
                var a = ProtoEncoder()
                switch self {
                case .name(let n):
                    var b = ProtoEncoder()
                    b.writeString(field: 1, value: n)
                    a.writeMessage(field: 1, b)
                case .value(let v):
                    var b = ProtoEncoder()
                    b.writeMessage(field: 2, v)
                    a.writeMessage(field: 1, b)
                case .names(let ns):
                    for n in ns {
                        var b = ProtoEncoder()
                        b.writeString(field: 1, value: n)
                        a.writeMessage(field: 1, b)
                    }
                }
                return a.data
            }
        }

        func addConstInt32Scalar(_ value: Int) -> String {
            let name = fresh("ci")
            var ri = ProtoEncoder()
            ri.writePackedInt32(field: 1, values: [Int32(value)])
            var tv = ProtoEncoder()
            tv.writeMessage(field: 2, ri)
            let val = encodeTensorValue(shape: [], dtype: .int32, tensorValue: tv.data)
            appendOp(type: "const", outputs: [(name, [], .int32)], attributes: [("val", val)])
            return name
        }

        func addConstInt32Vec(_ values: [Int]) -> String {
            let name = fresh("civ")
            var ri = ProtoEncoder()
            ri.writePackedInt32(field: 1, values: values.map { Int32($0) })
            var tv = ProtoEncoder()
            tv.writeMessage(field: 2, ri)
            let val = encodeTensorValue(shape: [values.count], dtype: .int32, tensorValue: tv.data)
            appendOp(type: "const", outputs: [(name, [values.count], .int32)], attributes: [("val", val)])
            return name
        }

        func addConstBoolScalar(_ value: Bool) -> String {
            let name = fresh("cb")
            var rb = ProtoEncoder()
            rb.writePackedBools(field: 1, values: [value])
            var tv = ProtoEncoder()
            tv.writeMessage(field: 3, rb)
            let val = encodeTensorValue(shape: [], dtype: .bool, tensorValue: tv.data)
            appendOp(type: "const", outputs: [(name, [], .bool)], attributes: [("val", val)])
            return name
        }

        func addConstBoolVec(_ values: [Bool]) -> String {
            let name = fresh("cbv")
            var rb = ProtoEncoder()
            rb.writePackedBools(field: 1, values: values)
            var tv = ProtoEncoder()
            tv.writeMessage(field: 3, rb)
            let val = encodeTensorValue(shape: [values.count], dtype: .bool, tensorValue: tv.data)
            appendOp(type: "const", outputs: [(name, [values.count], .bool)], attributes: [("val", val)])
            return name
        }

        func addConstFP16Scalar(_ value: Float16) -> String {
            let name = fresh("cf16")
            var bitsLE = value.bitPattern.littleEndian
            let bytes = withUnsafeBytes(of: &bitsLE) { Data($0) }
            var tv = ProtoEncoder()
            var rb = ProtoEncoder()
            rb.writeBytes(field: 1, value: bytes)
            tv.writeMessage(field: 7, rb)
            let val = encodeTensorValue(shape: [], dtype: .float16, tensorValue: tv.data)
            appendOp(type: "const", outputs: [(name, [], .float16)], attributes: [("val", val)])
            return name
        }

        func addConstFP32Scalar(_ value: Float) -> String {
            let name = fresh("cf32")
            var rf = ProtoEncoder()
            rf.writePackedFloats(field: 1, values: [value])
            var tv = ProtoEncoder()
            tv.writeMessage(field: 1, rf)
            let val = encodeTensorValue(shape: [], dtype: .float32, tensorValue: tv.data)
            appendOp(type: "const", outputs: [(name, [], .float32)], attributes: [("val", val)])
            return name
        }

        func addConstStringScalar(_ value: String) -> String {
            let name = fresh("cs")
            let val = encodeStringValue(value)
            appendOp(type: "const", outputs: [(name, [], .string)], attributes: [("val", val)])
            return name
        }

        func addBlobConst(offset: UInt64, shape: [Int], dtype: MILDataType) -> String {
            let name = fresh("w")
            let val = encodeBlobValue(offset: offset, shape: shape, dtype: dtype)
            appendOp(type: "const", outputs: [(name, shape, dtype)], attributes: [("val", val)])
            return name
        }

        func addDequantizedWeight(dataOffset: UInt64, scaleOffset: UInt64, shape: [Int]) -> String {
            let name = fresh("wq")
            let dataVal = encodeBlobValue(offset: dataOffset, shape: shape, dtype: .int8)
            let scaleVal = encodeBlobValue(offset: scaleOffset, shape: [shape[0], 1, 1, 1], dtype: .float16)
            appendOp(
                type: "constexpr_blockwise_shift_scale",
                inputs: [("data", .value(dataVal)), ("scale", .value(scaleVal))],
                outputs: [(name, shape, .float16)]
            )
            return name
        }

        func addConv(
            x: String,
            weight: WeightBlobRef,
            biasOffset: UInt64?,
            outC: Int,
            inC: Int,
            kH: Int,
            kW: Int,
            strideW: Int,
            padType: String,
            pad: [Int],
            outShape: [Int]
        ) -> String {
            let wShape = [outC, inC, kH, kW]
            let wName: String
            switch weight {
            case .fp16(let off):
                wName = addBlobConst(offset: off, shape: wShape, dtype: .float16)
            case .int8PerChannel(let dOff, let sOff):
                wName = addDequantizedWeight(dataOffset: dOff, scaleOffset: sOff, shape: wShape)
            }
            var args: [(String, MILArgument)] = [
                ("x", .name(x)),
                ("weight", .name(wName)),
                ("strides", .name(addConstInt32Vec([1, strideW]))),
                ("pad_type", .name(addConstStringScalar(padType))),
                ("pad", .name(addConstInt32Vec(pad))),
                ("dilations", .name(addConstInt32Vec([1, 1]))),
                ("groups", .name(addConstInt32Scalar(1))),
            ]
            if let biasOffset {
                let bName = addBlobConst(offset: biasOffset, shape: [outC], dtype: .float16)
                args.append(("bias", .name(bName)))
            }
            let outName = fresh("conv")
            appendOp(type: "conv", inputs: args, outputs: [(outName, outShape, .float16)])
            return outName
        }

        func addConv1x1(x: String, linear: LinearBlobRefs, outShape: [Int]) -> String {
            addConv(
                x: x,
                weight: linear.weight,
                biasOffset: linear.biasOffset,
                outC: linear.outC,
                inC: linear.inC,
                kH: 1,
                kW: 1,
                strideW: 1,
                padType: "valid",
                pad: [0, 0, 0, 0],
                outShape: outShape
            )
        }

        func addBinary(_ opType: String, lhs: String, rhs: String, shape: [Int]) -> String {
            let out = fresh(opType)
            appendOp(type: opType, inputs: [("x", .name(lhs)), ("y", .name(rhs))], outputs: [(out, shape, .float16)])
            return out
        }

        func addGelu(x: String, shape: [Int]) -> String {
            let mode = addConstStringScalar("EXACT")
            let out = fresh("gelu")
            appendOp(type: "gelu", inputs: [("x", .name(x)), ("mode", .name(mode))], outputs: [(out, shape, .float16)])
            return out
        }

        func addLayerNormNCHW(x: String, gammaOffset: UInt64, betaOffset: UInt64, dModel: Int, seqLen: Int) -> String {
            let xShape = [1, dModel, 1, seqLen]
            let rShape = [1, 1, 1, seqLen]
            let axes = addConstInt32Vec([1])
            let keepDims = addConstBoolScalar(true)
            let scaleDown = addConstFP16Scalar(Float16(0.125))
            let epsScaled = addConstFP16Scalar(Float16(1e-5 * 0.015625))
            let rsqrtEps = addConstFP32Scalar(1e-12)

            let mean = fresh("ln_mean")
            appendOp(type: "reduce_mean", inputs: [("x", .name(x)), ("axes", .name(axes)), ("keep_dims", .name(keepDims))], outputs: [(mean, rShape, .float16)])
            let diff = addBinary("sub", lhs: x, rhs: mean, shape: xShape)
            let scaled = addBinary("mul", lhs: diff, rhs: scaleDown, shape: xShape)
            let sq = addBinary("mul", lhs: scaled, rhs: scaled, shape: xShape)
            let variance = fresh("ln_var")
            appendOp(type: "reduce_mean", inputs: [("x", .name(sq)), ("axes", .name(axes)), ("keep_dims", .name(keepDims))], outputs: [(variance, rShape, .float16)])
            let varEps = addBinary("add", lhs: variance, rhs: epsScaled, shape: rShape)
            let rstd = fresh("ln_rstd")
            appendOp(type: "rsqrt", inputs: [("x", .name(varEps)), ("epsilon", .name(rsqrtEps))], outputs: [(rstd, rShape, .float16)])
            let invStd = addBinary("mul", lhs: rstd, rhs: scaleDown, shape: rShape)
            let norm = addBinary("mul", lhs: diff, rhs: invStd, shape: xShape)
            let gConst = addBlobConst(offset: gammaOffset, shape: [1, dModel, 1, 1], dtype: .float16)
            let bConst = addBlobConst(offset: betaOffset, shape: [1, dModel, 1, 1], dtype: .float16)
            let gMul = addBinary("mul", lhs: norm, rhs: gConst, shape: xShape)
            return addBinary("add", lhs: gMul, rhs: bConst, shape: xShape)
        }

        func addSplit(x: String, axis: String, splitSizes: String, outputShapes: [[Int]]) -> [String] {
            var outs: [(String, [Int], MILDataType)] = []
            var names: [String] = []
            for s in outputShapes {
                let n = fresh("sp")
                outs.append((n, s, .float16))
                names.append(n)
            }
            appendOp(type: "split", inputs: [("x", .name(x)), ("axis", .name(axis)), ("split_sizes", .name(splitSizes))], outputs: outs)
            return names
        }

        func addConcat(values: [String], axisConst: String, interleaveConst: String, outShape: [Int]) -> String {
            let out = fresh("cat")
            appendOp(
                type: "concat",
                inputs: [("values", .names(values)), ("axis", .name(axisConst)), ("interleave", .name(interleaveConst))],
                outputs: [(out, outShape, .float16)]
            )
            return out
        }

        func addReshape(x: String, shapeConst: String, outShape: [Int]) -> String {
            let out = fresh("rsh")
            appendOp(type: "reshape", inputs: [("x", .name(x)), ("shape", .name(shapeConst))], outputs: [(out, outShape, .float16)])
            return out
        }

        func addTranspose(x: String, permConst: String, outShape: [Int], outputName: String? = nil) -> String {
            let out = outputName ?? fresh("tr")
            appendOp(type: "transpose", inputs: [("x", .name(x)), ("perm", .name(permConst))], outputs: [(out, outShape, .float16)])
            return out
        }

        func addExpandDims(x: String, axesConst: String, outShape: [Int]) -> String {
            let out = fresh("exp")
            appendOp(type: "expand_dims", inputs: [("x", .name(x)), ("axes", .name(axesConst))], outputs: [(out, outShape, .float16)])
            return out
        }

        func addSqueeze(x: String, axesConst: String, outShape: [Int]) -> String {
            let out = fresh("sqz")
            appendOp(type: "squeeze", inputs: [("x", .name(x)), ("axes", .name(axesConst))], outputs: [(out, outShape, .float16)])
            return out
        }

        func addReduceSum(x: String, axesConst: String, keepDimsConst: String, outShape: [Int]) -> String {
            let out = fresh("rsum")
            appendOp(type: "reduce_sum", inputs: [("x", .name(x)), ("axes", .name(axesConst)), ("keep_dims", .name(keepDimsConst))], outputs: [(out, outShape, .float16)])
            return out
        }

        func addMatMul(x: String, y: String, tx: Bool, ty: Bool, outShape: [Int]) -> String {
            let out = fresh("mm")
            appendOp(
                type: "matmul",
                inputs: [
                    ("x", .name(x)),
                    ("y", .name(y)),
                    ("transpose_x", .name(addConstBoolScalar(tx))),
                    ("transpose_y", .name(addConstBoolScalar(ty))),
                ],
                outputs: [(out, outShape, .float16)]
            )
            return out
        }

        func addSoftmax(x: String, axisConst: String, shape: [Int]) -> String {
            let out = fresh("sm")
            appendOp(type: "softmax", inputs: [("x", .name(x)), ("axis", .name(axisConst))], outputs: [(out, shape, .float16)])
            return out
        }

        func addSliceByIndex(
            x: String,
            beginConst: String,
            endConst: String,
            beginMaskConst: String,
            endMaskConst: String,
            outShape: [Int]
        ) -> String {
            let out = fresh("sl")
            appendOp(
                type: "slice_by_index",
                inputs: [
                    ("x", .name(x)),
                    ("begin", .name(beginConst)),
                    ("end", .name(endConst)),
                    ("begin_mask", .name(beginMaskConst)),
                    ("end_mask", .name(endMaskConst)),
                ],
                outputs: [(out, outShape, .float16)]
            )
            return out
        }

        func addReadState(stateName: String, shape: [Int]) -> String {
            let out = fresh("rs")
            appendOp(type: "read_state", inputs: [("input", .name(stateName))], outputs: [(out, shape, .float16)])
            return out
        }

        private var cachedSliceUpdateZero4: String?
        private var cachedSliceUpdateStride4: String?
        private var cachedSliceUpdateBeginMask4: String?
        private var cachedSliceUpdateEndMask4: String?
        private var cachedSliceUpdateSqueezeMask4: String?

        func addWriteState(stateName: String, readState: String, data: String, shape: [Int]) {
            // CoreML's ANE compiler requires `write_state`'s `data` to flow through `slice_update`
            // over the prior `read_state` tensor; direct `write_state(data = add_...)` fails ANE
            // compilation and falls back to the legacy NeuralNetwork loader (`.functionName` error).
            let zero4 = cachedSliceUpdateZero4 ?? {
                let c = addConstInt32Vec([0, 0, 0, 0])
                cachedSliceUpdateZero4 = c
                return c
            }()
            let stride4 = cachedSliceUpdateStride4 ?? {
                let c = addConstInt32Vec([1, 1, 1, 1])
                cachedSliceUpdateStride4 = c
                return c
            }()
            let beginMask4 = cachedSliceUpdateBeginMask4 ?? {
                let c = addConstBoolVec([false, false, false, false])
                cachedSliceUpdateBeginMask4 = c
                return c
            }()
            let endMask4 = cachedSliceUpdateEndMask4 ?? {
                let c = addConstBoolVec([true, true, true, true])
                cachedSliceUpdateEndMask4 = c
                return c
            }()
            let squeezeMask4 = cachedSliceUpdateSqueezeMask4 ?? {
                let c = addConstBoolVec([false, false, false, false])
                cachedSliceUpdateSqueezeMask4 = c
                return c
            }()
            let updated = fresh("su")
            appendOp(
                type: "slice_update",
                inputs: [
                    ("x", .name(readState)),
                    ("update", .name(data)),
                    ("begin", .name(zero4)),
                    ("end", .name(zero4)),
                    ("stride", .name(stride4)),
                    ("begin_mask", .name(beginMask4)),
                    ("end_mask", .name(endMask4)),
                    ("squeeze_mask", .name(squeezeMask4)),
                ],
                outputs: [(updated, shape, .float16)]
            )
            appendOp(
                type: "write_state",
                inputs: [("input", .name(stateName)), ("data", .name(updated))],
                outputs: [],
                explicitName: fresh("coreml_update_state_write")
            )
        }

        func addIdentityRename(x: String, targetName: String, shape: [Int]) -> String {
            appendOp(type: "identity", inputs: [("x", .name(x))], outputs: [(targetName, shape, .float16)])
            return targetName
        }

        func encodeFunction() -> Data {
            var block = ProtoEncoder()
            for outName in outputs {
                block.writeString(field: 2, value: outName)
            }
            for opData in ops {
                block.writeMessageData(field: 3, opData)
            }

            var fn = ProtoEncoder()
            for inp in inputs {
                fn.writeMessage(field: 1, encodeNamedValueType(name: inp.name, shape: inp.shape, dtype: inp.dtype, isState: inp.isState))
            }
            fn.writeString(field: 2, value: "CoreML8")
            fn.writeMapEntry(field: 3, key: "CoreML8", value: block.data)
            return fn.data
        }
    }

    // MARK: - Protobuf Helpers

    private static func encodeMetadata(description: String) -> Data {
        var meta = ProtoEncoder()
        meta.writeString(field: 1, value: description)
        meta.writeString(field: 2, value: "2.0")
        meta.writeString(field: 3, value: "Skydive")
        return meta.data
    }

    private static func encodeFeatureDesc(name: String, shape: [Int], isState: Bool) -> Data {
        var arr = ProtoEncoder()
        arr.writePackedInt64(field: 1, values: shape.map { Int64($0) })
        arr.writeInt32(field: 2, value: 65552) // ArrayFeatureType.FLOAT16

        var ft = ProtoEncoder()
        if isState {
            var st = ProtoEncoder()
            st.writeMessage(field: 1, arr)
            ft.writeMessage(field: 8, st)
        } else {
            ft.writeMessage(field: 5, arr)
        }

        var fd = ProtoEncoder()
        fd.writeString(field: 1, value: name)
        fd.writeMessage(field: 3, ft)
        return fd.data
    }

    private static func encodeNamedValueType(name: String, shape: [Int], dtype: MILDataType, isState: Bool) -> Data {
        var nvt = ProtoEncoder()
        nvt.writeString(field: 1, value: name)
        nvt.writeMessageData(field: 2, encodeValueType(shape: shape, dtype: dtype, isState: isState))
        return nvt.data
    }

    private static func encodeValueType(shape: [Int], dtype: MILDataType, isState: Bool) -> Data {
        var tt = ProtoEncoder()
        tt.writeInt32(field: 1, value: dtype.rawValue)
        tt.writeInt64(field: 2, value: Int64(shape.count))
        for dim in shape {
            var cd = ProtoEncoder()
            cd.writeUInt64(field: 1, value: UInt64(dim))
            var d = ProtoEncoder()
            d.writeMessage(field: 1, cd)
            tt.writeMessage(field: 3, d)
        }
        var vt = ProtoEncoder()
        if isState {
            var inner = ProtoEncoder()
            inner.writeMessage(field: 1, tt)
            var st = ProtoEncoder()
            st.writeMessage(field: 1, inner)
            vt.writeMessage(field: 5, st)
        } else {
            vt.writeMessage(field: 1, tt)
        }
        return vt.data
    }

    private static func encodeTensorValue(shape: [Int], dtype: MILDataType, tensorValue: Data) -> Data {
        var imm = ProtoEncoder()
        imm.writeMessageData(field: 1, tensorValue)
        var v = ProtoEncoder()
        v.writeMessageData(field: 2, encodeValueType(shape: shape, dtype: dtype, isState: false))
        v.writeMessage(field: 3, imm)
        return v.data
    }

    private static func encodeStringValue(_ str: String) -> Data {
        var rs = ProtoEncoder()
        rs.writeString(field: 1, value: str)
        var tv = ProtoEncoder()
        tv.writeMessage(field: 4, rs)
        return encodeTensorValue(shape: [], dtype: .string, tensorValue: tv.data)
    }

    private static func encodeBlobValue(offset: UInt64, shape: [Int], dtype: MILDataType) -> Data {
        var bf = ProtoEncoder()
        bf.writeString(field: 1, value: "@model_path/weights/weight.bin")
        bf.writeUInt64(field: 2, value: offset)
        var v = ProtoEncoder()
        v.writeMessageData(field: 2, encodeValueType(shape: shape, dtype: dtype, isState: false))
        v.writeMessage(field: 5, bf)
        return v.data
    }

    /// Tiny zero-dependency proto3 wire encoder.
    private struct ProtoEncoder {
        var data = Data()

        mutating func writeVarint(_ value: UInt64) {
            var v = value
            while v >= 0x80 {
                data.append(UInt8((v & 0x7F) | 0x80))
                v >>= 7
            }
            data.append(UInt8(v))
        }

        mutating func writeTag(field: Int, wireType: UInt64) {
            writeVarint((UInt64(field) << 3) | wireType)
        }

        mutating func writeInt32(field: Int, value: Int32) {
            guard value != 0 else { return }
            writeTag(field: field, wireType: 0)
            writeVarint(UInt64(bitPattern: Int64(value)))
        }

        mutating func writeInt64(field: Int, value: Int64) {
            guard value != 0 else { return }
            writeTag(field: field, wireType: 0)
            writeVarint(UInt64(bitPattern: value))
        }

        mutating func writeUInt64(field: Int, value: UInt64) {
            guard value != 0 else { return }
            writeTag(field: field, wireType: 0)
            writeVarint(value)
        }

        mutating func writeBytes(field: Int, value: Data) {
            guard !value.isEmpty else { return }
            writeTag(field: field, wireType: 2)
            writeVarint(UInt64(value.count))
            data.append(value)
        }

        mutating func writeString(field: Int, value: String) {
            guard !value.isEmpty else { return }
            writeBytes(field: field, value: Data(value.utf8))
        }

        mutating func writeMessage(field: Int, _ sub: ProtoEncoder) {
            writeTag(field: field, wireType: 2)
            writeVarint(UInt64(sub.data.count))
            data.append(sub.data)
        }

        mutating func writeMessage(field: Int, _ bytes: Data) {
            writeMessageData(field: field, bytes)
        }

        mutating func writeMessageData(field: Int, _ bytes: Data) {
            writeTag(field: field, wireType: 2)
            writeVarint(UInt64(bytes.count))
            data.append(bytes)
        }

        mutating func writeMapEntry(field: Int, key: String, value: Data) {
            var entry = ProtoEncoder()
            entry.writeString(field: 1, value: key)
            entry.writeMessageData(field: 2, value)
            writeMessage(field: field, entry)
        }

        mutating func writePackedInt32(field: Int, values: [Int32]) {
            guard !values.isEmpty else { return }
            var body = ProtoEncoder()
            for v in values { body.writeVarint(UInt64(bitPattern: Int64(v))) }
            writeMessageData(field: field, body.data)
        }

        mutating func writePackedInt64(field: Int, values: [Int64]) {
            guard !values.isEmpty else { return }
            var body = ProtoEncoder()
            for v in values { body.writeVarint(UInt64(bitPattern: v)) }
            writeMessageData(field: field, body.data)
        }

        mutating func writePackedBools(field: Int, values: [Bool]) {
            guard !values.isEmpty else { return }
            var body = ProtoEncoder()
            for v in values { body.writeVarint(v ? 1 : 0) }
            writeMessageData(field: field, body.data)
        }

        mutating func writePackedFloats(field: Int, values: [Float]) {
            guard !values.isEmpty else { return }
            var body = Data(capacity: values.count * 4)
            for v in values {
                var bits = v.bitPattern.littleEndian
                withUnsafeBytes(of: &bits) { body.append(contentsOf: $0) }
            }
            writeMessageData(field: field, body)
        }
    }
}
