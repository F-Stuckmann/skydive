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
    private static func mapError(_ error: Error) -> Error {
        guard let e = error as? CoreMLConversionError else { return error }
        switch e {
        case .invalidLayout(let d): return WhisperV2ConversionError.invalidLayout(d)
        case .invalidHeader(let d): return WhisperV2ConversionError.invalidHeader(d)
        case .missingTensor(let n): return WhisperV2ConversionError.missingTensor(n)
        case .unexpectedDType(let t, let a): return WhisperV2ConversionError.unexpectedDType(tensor: t, actual: a)
        case .unexpectedShape(let t, let exp, let act): return WhisperV2ConversionError.unexpectedShape(tensor: t, expected: exp, actual: act)
        case .invalidOffsets(let t): return WhisperV2ConversionError.invalidOffsets(tensor: t)
        case .compilationFailed(let m, let d): return WhisperV2ConversionError.compilationFailed(model: m, detail: d)
        case .cancelled: return WhisperV2ConversionError.cancelled
        }
    }

    public static func convert(
        safetensorsURL: URL,
        outputDirectory: URL,
        layout: WhisperV2ModelLayout,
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
        try CoreMLPackageInstaller.compileAndInstallMLModel(
            packageURL: packageURL,
            modelName: modelName,
            destinationDirectory: destinationDirectory
        )
    }

    // MARK: - AudioEncoder_v2 Builder

    private struct EncoderWeightRefs {
        let conv1Weight: CoreMLWeightBlobRef
        let conv1Bias: UInt64
        let conv2Weight: CoreMLWeightBlobRef
        let conv2Bias: UInt64
        let posEmb: UInt64
        let blocks: [EncoderBlockRefs]
        let lnPostGamma: UInt64
        let lnPostBeta: UInt64
        let crossKVs: [CoreMLLinearBlobRefs]
    }

    private struct EncoderBlockRefs {
        let ln1Gamma: UInt64
        let ln1Beta: UInt64
        let qkv: CoreMLLinearBlobRefs
        let outProj: CoreMLLinearBlobRefs
        let ln2Gamma: UInt64
        let ln2Beta: UInt64
        let fc1: CoreMLLinearBlobRefs
        let fc2: CoreMLLinearBlobRefs
    }

    private struct DecoderWeightRefs {
        let blocks: [DecoderBlockRefs]
        let lnGamma: UInt64
        let lnBeta: UInt64
        let lmHead: CoreMLWeightBlobRef
    }

    private struct DecoderBlockRefs {
        let ln1Gamma: UInt64
        let ln1Beta: UInt64
        let selfQKV: CoreMLLinearBlobRefs
        let selfOut: CoreMLLinearBlobRefs
        let ln2Gamma: UInt64
        let ln2Beta: UInt64
        let crossQ: CoreMLLinearBlobRefs
        let crossOut: CoreMLLinearBlobRefs
        let ln3Gamma: UInt64
        let ln3Beta: UInt64
        let fc1: CoreMLLinearBlobRefs
        let fc2: CoreMLLinearBlobRefs
    }

    private static func buildAudioEncoderPackage(
        reader: SafetensorsReader,
        layout: WhisperV2ModelLayout,
        packageURL: URL,
        onProgress: (Double) -> Void
    ) throws {
        let (dataDir, weightsURL) = try CoreMLPackageInstaller.createMLPackageSkeleton(at: packageURL)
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
        let conv1WeightRef = try CoreMLWeightWriter.writeConv1dWeight(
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
        let conv2WeightRef = try CoreMLWeightWriter.writeConv1dWeight(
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
            let qkv = try CoreMLWeightWriter.writeFusedLinear(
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
            let outProj = try CoreMLWeightWriter.writeFusedLinear(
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
            let fc1 = try CoreMLWeightWriter.writeFusedLinear(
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
            let fc2 = try CoreMLWeightWriter.writeFusedLinear(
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

        var crossKVs: [CoreMLLinearBlobRefs] = []
        crossKVs.reserveCapacity(layout.decLayers)
        for j in 0..<layout.decLayers {
            if Task.isCancelled { throw WhisperV2ConversionError.cancelled }
            let hf = "model.decoder.layers.\(j).encoder_attn"
            let mlx = "decoder.blocks.\(j).cross_attn"
            let kv = try CoreMLWeightWriter.writeFusedLinear(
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
        let (dataDir, weightsURL) = try CoreMLPackageInstaller.createMLPackageSkeleton(at: packageURL)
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
            let selfQKV = try CoreMLWeightWriter.writeFusedLinear(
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
            let selfOut = try CoreMLWeightWriter.writeFusedLinear(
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
            let crossQ = try CoreMLWeightWriter.writeFusedLinear(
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
            let crossOut = try CoreMLWeightWriter.writeFusedLinear(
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
            let fc1 = try CoreMLWeightWriter.writeFusedLinear(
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
            let fc2 = try CoreMLWeightWriter.writeFusedLinear(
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
        let lmHeadRef = try CoreMLWeightWriter.writeMatrixWeight(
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
        desc.writeMessage(field: 1, CoreMLProtoHelpers.encodeFeatureDesc(name: "melspectrogram_features", shape: [1, layout.nMels, 1, melT], isState: false))
        let namedCrossK = b.addIdentityRename(x: crossK, targetName: "cross_k", shape: [layout.decLayers, h, hd, T])
        let namedCrossV = b.addIdentityRename(x: crossV, targetName: "cross_v", shape: [layout.decLayers, h, T, hd])
        b.outputs = [namedCrossK, namedCrossV]
        desc.writeMessage(field: 10, CoreMLProtoHelpers.encodeFeatureDesc(name: "cross_k", shape: [layout.decLayers, h, hd, T], isState: false))
        desc.writeMessage(field: 10, CoreMLProtoHelpers.encodeFeatureDesc(name: "cross_v", shape: [layout.decLayers, h, T, hd], isState: false))
        desc.writeMessage(field: 100, CoreMLProtoHelpers.encodeMetadata(description: "Skydive Whisper V2 AudioEncoder (\(layout.variantName))"))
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
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "input_embeds", shape: [1, spec.seqLen, d], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "cross_k", shape: [L, h, hd, F], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "cross_v", shape: [L, h, F, hd], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "attention_mask", shape: [1, 1, spec.seqLen, M], isState: false))
            fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: "write_mask", shape: [1, 1, M, spec.seqLen], isState: false))
            let outT = spec.allLogits ? spec.seqLen : 1
            fnDesc.writeMessage(field: 3, CoreMLProtoHelpers.encodeFeatureDesc(name: "logits", shape: [1, outT, V], isState: false))

            if layout.stackedState {
                fnDesc.writeMessage(field: 6, CoreMLProtoHelpers.encodeFeatureDesc(name: "self_k", shape: [L, h, M, hd], isState: true))
                fnDesc.writeMessage(field: 6, CoreMLProtoHelpers.encodeFeatureDesc(name: "self_v", shape: [L, h, M, hd], isState: true))
            } else {
                for j in 0..<L {
                    fnDesc.writeMessage(field: 6, CoreMLProtoHelpers.encodeFeatureDesc(name: "self_k_\(j)", shape: [1, h, M, hd], isState: true))
                    fnDesc.writeMessage(field: 6, CoreMLProtoHelpers.encodeFeatureDesc(name: "self_v_\(j)", shape: [1, h, M, hd], isState: true))
                }
            }
            desc.writeMessage(field: 20, fnDesc)
        }

        desc.writeString(field: 21, value: "decode")
        desc.writeMessage(field: 100, CoreMLProtoHelpers.encodeMetadata(description: "Skydive Whisper V2 TextDecoder (\(layout.variantName))"))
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

}
