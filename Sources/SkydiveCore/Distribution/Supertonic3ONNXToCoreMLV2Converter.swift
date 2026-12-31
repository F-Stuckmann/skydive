import Accelerate
import CoreML
import Foundation

// MARK: - Typed Errors

/// Typed errors emitted by `Supertonic3ONNXToCoreMLV2Converter` and `ONNXInitializerReader`.
public enum Supertonic3ConversionError: Error, LocalizedError, Sendable, Equatable {
    case invalidProtobuf(String)
    case missingFile(String)
    case missingTensor(String)
    case unexpectedDType(tensor: String, actual: Int32)
    case unexpectedShape(tensor: String, expected: [Int], actual: [Int])
    case invalidTensorData(tensor: String, detail: String)
    case compilationFailed(model: String, detail: String)
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .invalidProtobuf(let detail):
            return "Invalid ONNX protobuf: \(detail)"
        case .missingFile(let path):
            return "Missing required ONNX file: \(path)"
        case .missingTensor(let name):
            return "Missing required ONNX tensor: \(name)"
        case .unexpectedDType(let tensor, let actual):
            return "Unsupported ONNX data_type \(actual) for tensor '\(tensor)' (expected FLOAT32=1 or FLOAT16=10)"
        case .unexpectedShape(let tensor, let expected, let actual):
            return "Unexpected shape for ONNX tensor '\(tensor)': expected \(expected), got \(actual)"
        case .invalidTensorData(let tensor, let detail):
            return "Invalid data for ONNX tensor '\(tensor)': \(detail)"
        case .compilationFailed(let model, let detail):
            return "Failed to compile \(model) with CoreML: \(detail)"
        case .cancelled:
            return "Supertonic 3 CoreML conversion was cancelled"
        }
    }
}

// MARK: - Minimal Zero-Dependency ONNX Initializer Reader

/// Metadata for a single `TensorProto` initializer extracted from an ONNX graph.
public struct ONNXTensorMeta: Sendable, Equatable {
    public let name: String
    public let dataType: Int32
    public let dims: [Int]
    let rawDataRange: Range<Int>?
    let floatData: [Float]?

    public var elementCount: Int {
        dims.reduce(1, *)
    }
}

/// Zero-dependency pure-Swift protobuf reader extracting `graph.initializer` tensors from ONNX files.
public final class ONNXInitializerReader: @unchecked Sendable {
    public static let tensorProtoFloat32: Int32 = 1
    public static let tensorProtoFloat16: Int32 = 10

    private let data: Data
    public let tensors: [String: ONNXTensorMeta]

    public convenience init(url: URL) throws {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw Supertonic3ConversionError.missingFile(url.path)
        }
        let fileData = try Data(contentsOf: url, options: .mappedIfSafe)
        try self.init(data: fileData)
    }

    public init(data: Data) throws {
        guard !data.isEmpty else {
            throw Supertonic3ConversionError.invalidProtobuf("ONNX payload is empty")
        }
        self.data = data
        var parsed: [String: ONNXTensorMeta] = [:]

        try data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                throw Supertonic3ConversionError.invalidProtobuf("Unable to access buffer bytes")
            }
            let total = raw.count
            var cursor = 0
            var foundGraph = false

            while cursor < total {
                let (field, wireType) = try Self.readTag(base: base, count: total, cursor: &cursor)
                if field == 7 && wireType == 2 {
                    // ModelProto.graph
                    foundGraph = true
                    let range = try Self.readLengthDelimitedRange(base: base, count: total, cursor: &cursor)
                    try Self.parseGraph(base: base, range: range, into: &parsed)
                } else {
                    try Self.skipField(base: base, count: total, wireType: wireType, cursor: &cursor)
                }
            }

            if !foundGraph {
                throw Supertonic3ConversionError.invalidProtobuf("ONNX ModelProto missing graph field (7)")
            }
        }

        self.tensors = parsed
    }

    public func meta(for name: String) -> ONNXTensorMeta? {
        tensors[name]
    }

    public func requireFloat(_ name: String, expectedShape: [Int]? = nil) throws -> [Float] {
        guard let meta = tensors[name] else {
            throw Supertonic3ConversionError.missingTensor(name)
        }
        if let expectedShape, meta.dims != expectedShape {
            throw Supertonic3ConversionError.unexpectedShape(tensor: name, expected: expectedShape, actual: meta.dims)
        }
        let count = meta.elementCount
        guard count >= 0 else {
            throw Supertonic3ConversionError.invalidTensorData(tensor: name, detail: "Negative element count")
        }

        switch meta.dataType {
        case Self.tensorProtoFloat32:
            if let range = meta.rawDataRange {
                let expectedBytes = count * 4
                guard range.count == expectedBytes else {
                    throw Supertonic3ConversionError.invalidTensorData(
                        tensor: name,
                        detail: "Expected \(expectedBytes) bytes for FLOAT32 raw_data, got \(range.count)"
                    )
                }
                return data.withUnsafeBytes { raw in
                    let src = raw.baseAddress!
                    var out = [Float](repeating: 0, count: count)
                    for i in 0..<count {
                        let bits = src.loadUnaligned(fromByteOffset: range.lowerBound + i * 4, as: UInt32.self).littleEndian
                        out[i] = Float(bitPattern: bits)
                    }
                    return out
                }
            }
            if let fData = meta.floatData {
                guard fData.count == count else {
                    throw Supertonic3ConversionError.invalidTensorData(
                        tensor: name,
                        detail: "Expected \(count) entries in float_data, got \(fData.count)"
                    )
                }
                return fData
            }
            throw Supertonic3ConversionError.invalidTensorData(tensor: name, detail: "FLOAT32 tensor has neither raw_data nor float_data")

        case Self.tensorProtoFloat16:
            guard let range = meta.rawDataRange else {
                throw Supertonic3ConversionError.invalidTensorData(tensor: name, detail: "FLOAT16 tensor missing raw_data")
            }
            let expectedBytes = count * 2
            guard range.count == expectedBytes else {
                throw Supertonic3ConversionError.invalidTensorData(
                    tensor: name,
                    detail: "Expected \(expectedBytes) bytes for FLOAT16 raw_data, got \(range.count)"
                )
            }
            return data.withUnsafeBytes { raw in
                let src = raw.baseAddress!
                var out = [Float](repeating: 0, count: count)
                for i in 0..<count {
                    let bits = src.loadUnaligned(fromByteOffset: range.lowerBound + i * 2, as: UInt16.self).littleEndian
                    out[i] = Float(Float16(bitPattern: bits))
                }
                return out
            }

        default:
            throw Supertonic3ConversionError.unexpectedDType(tensor: name, actual: meta.dataType)
        }
    }

    // MARK: Protobuf Parsing Primitives

    private static func parseGraph(
        base: UnsafePointer<UInt8>,
        range: Range<Int>,
        into map: inout [String: ONNXTensorMeta]
    ) throws {
        var cursor = range.lowerBound
        while cursor < range.upperBound {
            let (field, wireType) = try readTag(base: base, count: range.upperBound, cursor: &cursor)
            if field == 5 && wireType == 2 {
                // GraphProto.initializer (TensorProto)
                let tRange = try readLengthDelimitedRange(base: base, count: range.upperBound, cursor: &cursor)
                if let meta = try parseTensorProto(base: base, range: tRange) {
                    map[meta.name] = meta
                }
            } else {
                try skipField(base: base, count: range.upperBound, wireType: wireType, cursor: &cursor)
            }
        }
    }

    private static func parseTensorProto(
        base: UnsafePointer<UInt8>,
        range: Range<Int>
    ) throws -> ONNXTensorMeta? {
        var cursor = range.lowerBound
        var dims: [Int] = []
        var dataType: Int32 = 0
        var name = ""
        var rawDataRange: Range<Int>?
        var floatData: [Float] = []
        var hasFloatData = false

        while cursor < range.upperBound {
            let (field, wireType) = try readTag(base: base, count: range.upperBound, cursor: &cursor)
            switch (field, wireType) {
            case (1, 0):
                let v = try readVarint(base: base, count: range.upperBound, cursor: &cursor)
                let dim = Int(Int64(bitPattern: v))
                guard dim >= 0 else {
                    throw Supertonic3ConversionError.invalidProtobuf("Negative tensor dimension \(dim)")
                }
                dims.append(dim)

            case (1, 2):
                let packed = try readLengthDelimitedRange(base: base, count: range.upperBound, cursor: &cursor)
                var p = packed.lowerBound
                while p < packed.upperBound {
                    let v = try readVarint(base: base, count: packed.upperBound, cursor: &p)
                    let dim = Int(Int64(bitPattern: v))
                    guard dim >= 0 else {
                        throw Supertonic3ConversionError.invalidProtobuf("Negative packed tensor dimension \(dim)")
                    }
                    dims.append(dim)
                }

            case (2, 0):
                let v = try readVarint(base: base, count: range.upperBound, cursor: &cursor)
                dataType = Int32(truncatingIfNeeded: v)

            case (4, 5):
                guard cursor + 4 <= range.upperBound else {
                    throw Supertonic3ConversionError.invalidProtobuf("Truncated fixed32 float_data")
                }
                let bits = UnsafeRawPointer(base.advanced(by: cursor)).loadUnaligned(as: UInt32.self).littleEndian
                floatData.append(Float(bitPattern: bits))
                hasFloatData = true
                cursor += 4

            case (4, 2):
                let packed = try readLengthDelimitedRange(base: base, count: range.upperBound, cursor: &cursor)
                guard packed.count % 4 == 0 else {
                    throw Supertonic3ConversionError.invalidProtobuf("Packed float_data length \(packed.count) not divisible by 4")
                }
                hasFloatData = true
                var p = packed.lowerBound
                while p < packed.upperBound {
                    let bits = UnsafeRawPointer(base.advanced(by: p)).loadUnaligned(as: UInt32.self).littleEndian
                    floatData.append(Float(bitPattern: bits))
                    p += 4
                }

            case (8, 2):
                let strRange = try readLengthDelimitedRange(base: base, count: range.upperBound, cursor: &cursor)
                let slice = UnsafeBufferPointer(start: base.advanced(by: strRange.lowerBound), count: strRange.count)
                guard let decoded = String(bytes: slice, encoding: .utf8) else {
                    throw Supertonic3ConversionError.invalidProtobuf("Tensor name is not valid UTF-8")
                }
                name = decoded

            case (9, 2):
                rawDataRange = try readLengthDelimitedRange(base: base, count: range.upperBound, cursor: &cursor)

            default:
                try skipField(base: base, count: range.upperBound, wireType: wireType, cursor: &cursor)
            }
        }

        guard !name.isEmpty else { return nil }
        return ONNXTensorMeta(
            name: name,
            dataType: dataType,
            dims: dims,
            rawDataRange: rawDataRange,
            floatData: hasFloatData ? floatData : nil
        )
    }

    private static func readVarint(
        base: UnsafePointer<UInt8>,
        count: Int,
        cursor: inout Int
    ) throws -> UInt64 {
        var result: UInt64 = 0
        var shift: UInt64 = 0
        while cursor < count {
            let byte = base[cursor]
            cursor += 1
            if shift == 63 && byte > 1 {
                throw Supertonic3ConversionError.invalidProtobuf("Varint overflow")
            }
            result |= UInt64(byte & 0x7F) << shift
            if (byte & 0x80) == 0 {
                return result
            }
            shift += 7
            if shift >= 64 {
                throw Supertonic3ConversionError.invalidProtobuf("Varint exceeds 64 bits")
            }
        }
        throw Supertonic3ConversionError.invalidProtobuf("Truncated varint")
    }

    private static func readTag(
        base: UnsafePointer<UInt8>,
        count: Int,
        cursor: inout Int
    ) throws -> (field: Int, wireType: Int) {
        let raw = try readVarint(base: base, count: count, cursor: &cursor)
        let field = Int(raw >> 3)
        let wireType = Int(raw & 0x7)
        guard field > 0 else {
            throw Supertonic3ConversionError.invalidProtobuf("Invalid field number 0")
        }
        return (field, wireType)
    }

    private static func readLengthDelimitedRange(
        base: UnsafePointer<UInt8>,
        count: Int,
        cursor: inout Int
    ) throws -> Range<Int> {
        let lenU64 = try readVarint(base: base, count: count, cursor: &cursor)
        guard lenU64 <= UInt64(count - cursor) else {
            throw Supertonic3ConversionError.invalidProtobuf("Length-delimited field exceeds buffer bounds")
        }
        let len = Int(lenU64)
        let start = cursor
        cursor += len
        return start..<(start + len)
    }

    private static func skipField(
        base: UnsafePointer<UInt8>,
        count: Int,
        wireType: Int,
        cursor: inout Int
    ) throws {
        switch wireType {
        case 0:
            _ = try readVarint(base: base, count: count, cursor: &cursor)
        case 1:
            guard cursor + 8 <= count else {
                throw Supertonic3ConversionError.invalidProtobuf("Truncated 64-bit field")
            }
            cursor += 8
        case 2:
            _ = try readLengthDelimitedRange(base: base, count: count, cursor: &cursor)
        case 5:
            guard cursor + 4 <= count else {
                throw Supertonic3ConversionError.invalidProtobuf("Truncated 32-bit field")
            }
            cursor += 4
        default:
            throw Supertonic3ConversionError.invalidProtobuf("Unsupported protobuf wire type \(wireType)")
        }
    }
}

// MARK: - Pure-Swift Supertonic 3 ONNX -> CoreML V2 Converter (Path B+2)

/// Zero-Python, pure-Swift converter turning official `Supertone/supertonic-3` ONNX weights
/// directly into Skydive's winning Pure-ANE CoreML V2 bundle (Path B+2, 0% GPU, ~207x RTFx):
/// - `DurationPredictor_v2.mlmodelc` (`t64`, `t128`, `t256`)
/// - `TextEncoder_v2.mlmodelc` (`t64`, `t128`, `t256`)
/// - `CondPrecompute_v2.mlmodelc` (`t64`, `t128`, `t256`)
/// - `ve_unroll8_fp16.mlmodelc` (`t64_l64`, `t128_l128`, `t256_l128`)
/// - `Vocoder_v2.mlmodelc` (`l64`, `l128`, `l256`)
/// - `dp_char_embed.bin`, `te_char_embed.bin`, `rope_theta.bin`
public enum Supertonic3ONNXToCoreMLV2Converter {
    private static let textBuckets: [Int] = [64, 128, 256]
    private static let latBuckets: [Int] = [64, 128, 256]
    private static let veBuckets: [(name: String, tb: Int, lb: Int)] = [
        ("t64_l64", 64, 64),
        ("t128_l128", 128, 128),
        ("t256_l128", 256, 128),
    ]
    private static let cfgCondScale = Float16(4.0)
    private static let cfgUncondScale = Float16(3.0)
    private static let totalODESteps = 8
    private static let odeDT = Float16(0.125)
    private static let negMaskBias = Float16(-1e4)
    private static let styleLen = 50
    private static let vocabExpected = 8322

    private struct VEStageMapEntry {
        let base: Int
        let timeW: String
        let tqW: String
        let tkW: String
        let tvW: String
        let toW: String
        let sqW: String
        let skW: String
        let svW: String
        let soW: String
    }

    private static let veStageMap: [VEStageMapEntry] = [
        VEStageMapEntry(base: 0, timeW: "onnx::MatMul_3384", tqW: "onnx::MatMul_3390", tkW: "onnx::MatMul_3391", tvW: "onnx::MatMul_3392", toW: "onnx::MatMul_3399", sqW: "onnx::MatMul_3405", skW: "onnx::MatMul_3406", svW: "onnx::MatMul_3407", soW: "onnx::MatMul_3408"),
        VEStageMapEntry(base: 6, timeW: "onnx::MatMul_3429", tqW: "onnx::MatMul_3435", tkW: "onnx::MatMul_3436", tvW: "onnx::MatMul_3437", toW: "onnx::MatMul_3444", sqW: "onnx::MatMul_3450", skW: "onnx::MatMul_3451", svW: "onnx::MatMul_3452", soW: "onnx::MatMul_3453"),
        VEStageMapEntry(base: 12, timeW: "onnx::MatMul_3474", tqW: "onnx::MatMul_3480", tkW: "onnx::MatMul_3481", tvW: "onnx::MatMul_3482", toW: "onnx::MatMul_3489", sqW: "onnx::MatMul_3495", skW: "onnx::MatMul_3496", svW: "onnx::MatMul_3497", soW: "onnx::MatMul_3498"),
        VEStageMapEntry(base: 18, timeW: "onnx::MatMul_3519", tqW: "onnx::MatMul_3525", tkW: "onnx::MatMul_3526", tvW: "onnx::MatMul_3527", toW: "onnx::MatMul_3534", sqW: "onnx::MatMul_3540", skW: "onnx::MatMul_3541", svW: "onnx::MatMul_3542", soW: "onnx::MatMul_3543"),
    ]

    // MARK: Public Algebraic Helpers

    /// Exact algebraic fold of eval `BatchNorm1d -> replicate_pad -> Conv1d` matching
    /// `fold_batchnorm_into_conv1d` in `scripts/build_supertonic3_ane.py`.
    public static func foldBatchNormIntoConv1D(
        bnWeight: [Float],
        bnBias: [Float],
        bnRunningMean: [Float],
        bnRunningVar: [Float],
        convWeight: [Float],
        convBias: [Float],
        outChannels: Int,
        inChannels: Int,
        kernelSize: Int,
        eps: Double = 1e-5
    ) -> (weight: [Float], bias: [Float]) {
        precondition(bnWeight.count == inChannels && bnBias.count == inChannels)
        precondition(bnRunningMean.count == inChannels && bnRunningVar.count == inChannels)
        precondition(convWeight.count == outChannels * inChannels * kernelSize)
        precondition(convBias.count == outChannels)

        var scale = [Double](repeating: 0, count: inChannels)
        var shift = [Double](repeating: 0, count: inChannels)
        for i in 0..<inChannels {
            let invStd = 1.0 / sqrt(max(Double(bnRunningVar[i]), 0.0) + eps)
            let s = Double(bnWeight[i]) * invStd
            scale[i] = s
            shift[i] = Double(bnBias[i]) - Double(bnRunningMean[i]) * s
        }

        var wOut = [Float](repeating: 0, count: convWeight.count)
        var bOut = [Float](repeating: 0, count: outChannels)
        for o in 0..<outChannels {
            var bSum = Double(convBias[o])
            let oBase = o * inChannels * kernelSize
            for i in 0..<inChannels {
                let s = scale[i]
                let sh = shift[i]
                let iBase = oBase + i * kernelSize
                for k in 0..<kernelSize {
                    let w = Double(convWeight[iBase + k])
                    wOut[iBase + k] = Float(w * s)
                    bSum += w * sh
                }
            }
            bOut[o] = Float(bSum)
        }
        return (wOut, bOut)
    }

    /// Transposes a row-major 2D matrix `[rows, cols]` -> `[cols, rows]`.
    public static func transposeMatrix2D(_ values: [Float], rows: Int, cols: Int) -> [Float] {
        precondition(values.count == rows * cols)
        var out = [Float](repeating: 0, count: rows * cols)
        for r in 0..<rows {
            let rowBase = r * cols
            for c in 0..<cols {
                out[c * rows + r] = values[rowBase + c]
            }
        }
        return out
    }

    /// Computes dense linear projection `y = W * x + b` (`W` is `[outC, inC]`).
    public static func applyLinear(
        _ x: [Float],
        weightOutIn: [Float],
        bias: [Float]?,
        outC: Int,
        inC: Int
    ) -> [Float] {
        precondition(x.count == inC)
        precondition(weightOutIn.count == outC * inC)
        var out = [Float](repeating: 0, count: outC)
        cblas_sgemv(
            CblasRowMajor, CblasNoTrans,
            Int32(outC), Int32(inC),
            1.0, weightOutIn, Int32(inC),
            x, 1,
            0.0, &out, 1
        )
        if let bias {
            precondition(bias.count == outC)
            for o in 0..<outC {
                out[o] += bias[o]
            }
        }
        return out
    }

    /// Computes the sinusoidal + Mish MLP time embedding `[64]` for flow step `step / totalSteps`.
    public static func encodeTimeEmbedding(
        step: Int,
        totalSteps: Int,
        timeFreqs: [Float],
        fc0W: [Float],
        fc0B: [Float],
        fc1W: [Float],
        fc1B: [Float]
    ) -> [Float] {
        precondition(timeFreqs.count == 32)
        let t = Double(step) / Double(max(1, totalSteps))
        var emb = [Float](repeating: 0, count: 64)
        for i in 0..<32 {
            let ang = t * 1000.0 * Double(timeFreqs[i])
            emb[i] = Float(sin(ang))
            emb[32 + i] = Float(cos(ang))
        }
        var h0 = applyLinear(emb, weightOutIn: fc0W, bias: fc0B, outC: 256, inC: 64)
        for i in 0..<256 {
            let v = Double(h0[i])
            let softplus = v > 20.0 ? v : log1p(exp(v))
            h0[i] = Float(v * tanh(softplus))
        }
        return applyLinear(h0, weightOutIn: fc1W, bias: fc1B, outC: 64, inC: 256)
    }

    // MARK: Entry Point

    public static func convert(
        onnxDirectory: URL,
        outputDirectory: URL,
        onProgress: (@Sendable (Double, String) -> Void)? = nil
    ) throws {
        do {
            try convertInner(onnxDirectory: onnxDirectory, outputDirectory: outputDirectory, onProgress: onProgress)
        } catch let err as CoreMLConversionError {
            switch err {
            case .compilationFailed(let m, let d):
                throw Supertonic3ConversionError.compilationFailed(model: m, detail: d)
            case .cancelled:
                throw Supertonic3ConversionError.cancelled
            default:
                throw Supertonic3ConversionError.compilationFailed(model: "Supertonic3", detail: err.localizedDescription)
            }
        }
    }

    private static func convertInner(
        onnxDirectory: URL,
        outputDirectory: URL,
        onProgress: (@Sendable (Double, String) -> Void)?
    ) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: outputDirectory, withIntermediateDirectories: true)

        let dpURL = onnxDirectory.appendingPathComponent("duration_predictor.onnx")
        let teURL = onnxDirectory.appendingPathComponent("text_encoder.onnx")
        let veURL = onnxDirectory.appendingPathComponent("vector_estimator.onnx")
        let voURL = onnxDirectory.appendingPathComponent("vocoder.onnx")

        let tmpRoot = outputDirectory
            .deletingLastPathComponent()
            .appendingPathComponent(".supertonic3-v2-build-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpRoot) }

        // 1. DurationPredictor_v2 + dp_char_embed.bin
        onProgress?(0.04, "Converting DurationPredictor_v2 for ANE...")
        let dpReader = try ONNXInitializerReader(url: dpURL)
        try exportFP16Binary(
            try dpReader.requireFloat("tts.dp.sentence_encoder.text_embedder.char_embedder.weight", expectedShape: [vocabExpected, 64]),
            to: outputDirectory.appendingPathComponent("dp_char_embed.bin")
        )
        let dpPkg = tmpRoot.appendingPathComponent("DurationPredictor_v2.mlpackage", isDirectory: true)
        try buildDurationPredictorPackage(reader: dpReader, packageURL: dpPkg)
        if Task.isCancelled { throw Supertonic3ConversionError.cancelled }
        onProgress?(0.12, "Compiling DurationPredictor_v2...")
        try CoreMLPackageInstaller.compileAndInstallMLModel(packageURL: dpPkg, modelName: "DurationPredictor_v2", destinationDirectory: outputDirectory)
        try? fm.removeItem(at: dpPkg)

        // 2. TextEncoder_v2 + te_char_embed.bin
        onProgress?(0.20, "Converting TextEncoder_v2 for ANE...")
        let teReader = try ONNXInitializerReader(url: teURL)
        try exportFP16Binary(
            try teReader.requireFloat("tts.ttl.text_encoder.text_embedder.char_embedder.weight", expectedShape: [vocabExpected, 256]),
            to: outputDirectory.appendingPathComponent("te_char_embed.bin")
        )
        let tePkg = tmpRoot.appendingPathComponent("TextEncoder_v2.mlpackage", isDirectory: true)
        try buildTextEncoderPackage(reader: teReader, packageURL: tePkg)
        if Task.isCancelled { throw Supertonic3ConversionError.cancelled }
        onProgress?(0.32, "Compiling TextEncoder_v2...")
        try CoreMLPackageInstaller.compileAndInstallMLModel(packageURL: tePkg, modelName: "TextEncoder_v2", destinationDirectory: outputDirectory)
        try? fm.removeItem(at: tePkg)

        // 3. CondPrecompute_v2 + ve_unroll8_fp16 + rope_theta.bin
        onProgress?(0.42, "Converting CondPrecompute_v2 for ANE...")
        let veReader = try ONNXInitializerReader(url: veURL)
        let theta = try veReader.requireFloat("vector_estimator.tts.ttl.vector_field.main_blocks.3.attn.theta", expectedShape: [1, 1, 32])
        try exportFP32Binary(theta, to: outputDirectory.appendingPathComponent("rope_theta.bin"))

        let condPkg = tmpRoot.appendingPathComponent("CondPrecompute_v2.mlpackage", isDirectory: true)
        try buildCondPrecomputePackage(reader: veReader, packageURL: condPkg)
        if Task.isCancelled { throw Supertonic3ConversionError.cancelled }
        onProgress?(0.52, "Compiling CondPrecompute_v2...")
        try CoreMLPackageInstaller.compileAndInstallMLModel(packageURL: condPkg, modelName: "CondPrecompute_v2", destinationDirectory: outputDirectory)
        try? fm.removeItem(at: condPkg)

        onProgress?(0.60, "Converting VectorEstimator (ve_unroll8_fp16) for ANE...")
        let vePkg = tmpRoot.appendingPathComponent("ve_unroll8_fp16.mlpackage", isDirectory: true)
        try buildVEUnroll8Package(reader: veReader, packageURL: vePkg)
        if Task.isCancelled { throw Supertonic3ConversionError.cancelled }
        onProgress?(0.74, "Compiling ve_unroll8_fp16...")
        try CoreMLPackageInstaller.compileAndInstallMLModel(packageURL: vePkg, modelName: "ve_unroll8_fp16", destinationDirectory: outputDirectory)
        try? fm.removeItem(at: vePkg)

        // 4. Vocoder_v2 (folded BatchNorm, causal ConvNeXt)
        onProgress?(0.84, "Converting Vocoder_v2 for ANE...")
        let voReader = try ONNXInitializerReader(url: voURL)
        let voPkg = tmpRoot.appendingPathComponent("Vocoder_v2.mlpackage", isDirectory: true)
        try buildVocoderPackage(reader: voReader, packageURL: voPkg)
        if Task.isCancelled { throw Supertonic3ConversionError.cancelled }
        onProgress?(0.94, "Compiling Vocoder_v2...")
        try CoreMLPackageInstaller.compileAndInstallMLModel(packageURL: voPkg, modelName: "Vocoder_v2", destinationDirectory: outputDirectory)
        try? fm.removeItem(at: voPkg)

        onProgress?(1.0, "Supertonic 3 Pure-ANE bundle ready")
    }

    // MARK: Binary Table Export

    private static func exportFP16Binary(_ values: [Float], to url: URL) throws {
        var bits = [UInt16](repeating: 0, count: values.count)
        for i in 0..<values.count {
            bits[i] = Float16(values[i]).bitPattern.littleEndian
        }
        try bits.withUnsafeBytes { try Data($0).write(to: url, options: .atomic) }
    }

    private static func exportFP32Binary(_ values: [Float], to url: URL) throws {
        var bits = [UInt32](repeating: 0, count: values.count)
        for i in 0..<values.count {
            bits[i] = values[i].bitPattern.littleEndian
        }
        try bits.withUnsafeBytes { try Data($0).write(to: url, options: .atomic) }
    }

    // MARK: Reusable Weight Ref Structs & Graph Helpers

    private struct LinearRefs {
        let w: UInt64
        let b: UInt64?
        let outC: Int
        let inC: Int

        func asCoreML() -> CoreMLLinearBlobRefs {
            CoreMLLinearBlobRefs(weight: .fp16(offset: w), biasOffset: b, outC: outC, inC: inC)
        }
    }

    private struct ConvNeXtRefs {
        let dwW: UInt64
        let dwB: UInt64
        let normW: UInt64
        let normB: UInt64
        let pw1: LinearRefs
        let pw2: LinearRefs
        let gamma: UInt64
        let dim: Int
        let hiddenDim: Int
        let kernelSize: Int
        let dilation: Int
        let causal: Bool
    }

    private struct RelPosAttnLayerRefs {
        let q: LinearRefs
        let k: LinearRefs
        let v: LinearRefs
        let o: LinearRefs
        let embRelKT: UInt64
        let embRelV: UInt64
        let n1W: UInt64
        let n1B: UInt64
        let ff1: LinearRefs
        let ff2: LinearRefs
        let n2W: UInt64
        let n2B: UInt64
        let dim: Int
        let ffDim: Int
        let nHeads: Int
        let headDim: Int
    }

    private static func writeLinear(
        _ wOutIn: [Float],
        bias: [Float]?,
        outC: Int,
        inC: Int,
        into bw: CoreMLBlobWriter
    ) throws -> LinearRefs {
        let wOff = try bw.writeFP32AsFP16Blob(wOutIn)
        let bOff = try bias.map { try bw.writeFP32AsFP16Blob($0) }
        return LinearRefs(w: wOff, b: bOff, outC: outC, inC: inC)
    }

    private static func writeConvNeXt(
        reader: ONNXInitializerReader,
        prefix: String,
        dim: Int,
        hiddenDim: Int,
        kernelSize: Int,
        dilation: Int,
        dwSuffix: String = ".dwconv",
        causal: Bool = false,
        into bw: CoreMLBlobWriter
    ) throws -> ConvNeXtRefs {
        let dwW = try reader.requireFloat("\(prefix)\(dwSuffix).weight", expectedShape: [dim, 1, kernelSize])
        let dwB = try reader.requireFloat("\(prefix)\(dwSuffix).bias", expectedShape: [dim])
        let normW = try reader.requireFloat("\(prefix).norm.norm.weight", expectedShape: [dim])
        let normB = try reader.requireFloat("\(prefix).norm.norm.bias", expectedShape: [dim])
        let pw1W = try reader.requireFloat("\(prefix).pwconv1.weight", expectedShape: [hiddenDim, dim, 1])
        let pw1B = try reader.requireFloat("\(prefix).pwconv1.bias", expectedShape: [hiddenDim])
        let pw2W = try reader.requireFloat("\(prefix).pwconv2.weight", expectedShape: [dim, hiddenDim, 1])
        let pw2B = try reader.requireFloat("\(prefix).pwconv2.bias", expectedShape: [dim])
        let gamma = try reader.requireFloat("\(prefix).gamma", expectedShape: [1, dim, 1])

        return ConvNeXtRefs(
            dwW: try bw.writeFP32AsFP16Blob(dwW),
            dwB: try bw.writeFP32AsFP16Blob(dwB),
            normW: try bw.writeFP32AsFP16Blob(normW),
            normB: try bw.writeFP32AsFP16Blob(normB),
            pw1: try writeLinear(pw1W, bias: pw1B, outC: hiddenDim, inC: dim, into: bw),
            pw2: try writeLinear(pw2W, bias: pw2B, outC: dim, inC: hiddenDim, into: bw),
            gamma: try bw.writeFP32AsFP16Blob(gamma),
            dim: dim,
            hiddenDim: hiddenDim,
            kernelSize: kernelSize,
            dilation: dilation,
            causal: causal
        )
    }

    private static func writeAttnEncoder(
        reader: ONNXInitializerReader,
        prefix: String,
        nLayers: Int,
        nHeads: Int,
        dim: Int,
        ffDim: Int,
        into bw: CoreMLBlobWriter
    ) throws -> [RelPosAttnLayerRefs] {
        let headDim = dim / nHeads
        var layers: [RelPosAttnLayerRefs] = []
        for i in 0..<nLayers {
            let ap = "\(prefix).attn_layers.\(i)"
            let q = try writeLinear(
                try reader.requireFloat("\(ap).conv_q.weight", expectedShape: [dim, dim, 1]),
                bias: try reader.requireFloat("\(ap).conv_q.bias", expectedShape: [dim]),
                outC: dim, inC: dim, into: bw
            )
            let k = try writeLinear(
                try reader.requireFloat("\(ap).conv_k.weight", expectedShape: [dim, dim, 1]),
                bias: try reader.requireFloat("\(ap).conv_k.bias", expectedShape: [dim]),
                outC: dim, inC: dim, into: bw
            )
            let v = try writeLinear(
                try reader.requireFloat("\(ap).conv_v.weight", expectedShape: [dim, dim, 1]),
                bias: try reader.requireFloat("\(ap).conv_v.bias", expectedShape: [dim]),
                outC: dim, inC: dim, into: bw
            )
            let o = try writeLinear(
                try reader.requireFloat("\(ap).conv_o.weight", expectedShape: [dim, dim, 1]),
                bias: try reader.requireFloat("\(ap).conv_o.bias", expectedShape: [dim]),
                outC: dim, inC: dim, into: bw
            )
            let embK = try reader.requireFloat("\(ap).emb_rel_k", expectedShape: [1, 9, headDim])
            let embKT = transposeMatrix2D(embK, rows: 9, cols: headDim) // [headDim, 9]
            let embV = try reader.requireFloat("\(ap).emb_rel_v", expectedShape: [1, 9, headDim])

            let n1W = try bw.writeFP32AsFP16Blob(try reader.requireFloat("\(prefix).norm_layers_1.\(i).norm.weight", expectedShape: [dim]))
            let n1B = try bw.writeFP32AsFP16Blob(try reader.requireFloat("\(prefix).norm_layers_1.\(i).norm.bias", expectedShape: [dim]))
            let ff1 = try writeLinear(
                try reader.requireFloat("\(prefix).ffn_layers.\(i).conv_1.weight", expectedShape: [ffDim, dim, 1]),
                bias: try reader.requireFloat("\(prefix).ffn_layers.\(i).conv_1.bias", expectedShape: [ffDim]),
                outC: ffDim, inC: dim, into: bw
            )
            let ff2 = try writeLinear(
                try reader.requireFloat("\(prefix).ffn_layers.\(i).conv_2.weight", expectedShape: [dim, ffDim, 1]),
                bias: try reader.requireFloat("\(prefix).ffn_layers.\(i).conv_2.bias", expectedShape: [dim]),
                outC: dim, inC: ffDim, into: bw
            )
            let n2W = try bw.writeFP32AsFP16Blob(try reader.requireFloat("\(prefix).norm_layers_2.\(i).norm.weight", expectedShape: [dim]))
            let n2B = try bw.writeFP32AsFP16Blob(try reader.requireFloat("\(prefix).norm_layers_2.\(i).norm.bias", expectedShape: [dim]))

            layers.append(RelPosAttnLayerRefs(
                q: q, k: k, v: v, o: o,
                embRelKT: try bw.writeFP32AsFP16Blob(embKT),
                embRelV: try bw.writeFP32AsFP16Blob(embV),
                n1W: n1W, n1B: n1B,
                ff1: ff1, ff2: ff2,
                n2W: n2W, n2B: n2B,
                dim: dim, ffDim: ffDim, nHeads: nHeads, headDim: headDim
            ))
        }
        return layers
    }

    /// Pure-CPU reference helper mirroring `addValidEdgeMasks` for unit testing boundary cases.
    internal static func computeValidEdgeMasksCPU(_ mask: [Float]) -> (lastOneHot: [Float], invMask: [Float]) {
        let w = mask.count
        var lastOneHot = [Float](repeating: 0, count: w)
        var invMask = [Float](repeating: 0, count: w)
        for i in 0..<w {
            let next = (i + 1 < w) ? mask[i + 1] : 0.0
            lastOneHot[i] = mask[i] - next
            invMask[i] = 1.0 - mask[i]
        }
        return (lastOneHot, invMask)
    }

    /// Derives `[1, 1, 1, W]` right-edge one-hot and inverse-mask tensors purely from binary `mask`
    /// (`1.0` for `0..<L`, `0.0` for `L..<W`), with zero new model inputs and zero dynamic shapes.
    private static func addValidEdgeMasks(
        _ b: MILFunctionBuilder,
        mask: String,
        seqLen: Int
    ) -> (lastOneHot: String, invMask: String) {
        let zero1 = b.addReshape(
            x: b.addConstFP16Scalar(Float16(0.0)),
            shapeConst: b.addConstInt32Vec([1, 1, 1, 1]),
            outShape: [1, 1, 1, 1]
        )
        let maskNext: String
        if seqLen > 1 {
            let keep3 = b.addConstBoolVec([true, true, true, false])
            let tail = b.addSliceByIndex(
                x: mask,
                beginConst: b.addConstInt32Vec([0, 0, 0, 1]),
                endConst: b.addConstInt32Vec([1, 1, 1, seqLen]),
                beginMaskConst: keep3,
                endMaskConst: keep3,
                outShape: [1, 1, 1, seqLen - 1]
            )
            maskNext = b.addConcat(
                values: [tail, zero1],
                axisConst: b.addConstInt32Scalar(3),
                interleaveConst: b.addConstBoolScalar(false),
                outShape: [1, 1, 1, seqLen]
            )
        } else {
            maskNext = zero1
        }
        let shape = [1, 1, 1, max(1, seqLen)]
        let lastOneHot = b.addBinary("sub", lhs: mask, rhs: maskNext, shape: shape)
        let invMask = b.addBinary("sub", lhs: b.addConstFP16Scalar(Float16(1.0)), rhs: mask, shape: shape)
        return (lastOneHot, invMask)
    }

    private static func addConvNeXtBlock(
        _ b: MILFunctionBuilder,
        x: String,
        mask: String?,
        lastOneHot: String? = nil,
        invMask: String? = nil,
        refs: ConvNeXtRefs,
        batchSize: Int,
        seqLen: Int
    ) -> String {
        let shape = [batchSize, refs.dim, 1, seqLen]
        let totalPad = (refs.kernelSize - 1) * refs.dilation
        let padLeft = refs.causal ? totalPad : (totalPad / 2)
        let padRight = refs.causal ? 0 : (totalPad - padLeft)

        var h = mask.map { b.addBinary("mul", lhs: x, rhs: $0, shape: shape) } ?? x
        if !refs.causal, let lastOneHot, let invMask {
            // Replicate x[..., L-1] across padded tail L..<W so non-causal dilated ConvNeXt
            // matches unpadded replicate padding exactly.
            let prod = b.addBinary("mul", lhs: h, rhs: lastOneHot, shape: shape)
            let lastVal = b.addReduceSum(
                x: prod,
                axesConst: b.addConstInt32Vec([3]),
                keepDimsConst: b.addConstBoolScalar(true),
                outShape: [batchSize, refs.dim, 1, 1]
            )
            let padFill = b.addBinary("mul", lhs: lastVal, rhs: invMask, shape: shape)
            h = b.addBinary("add", lhs: h, rhs: padFill, shape: shape)
        }
        h = b.addReplicatePadW(x: h, shape: shape, padLeft: padLeft, padRight: padRight)
        h = b.addConv2D(
            x: h,
            weight: .fp16(offset: refs.dwW),
            biasOffset: refs.dwB,
            outC: refs.dim,
            inCPerGroup: 1,
            kH: 1,
            kW: refs.kernelSize,
            strideH: 1,
            strideW: 1,
            padType: "valid",
            pad: [0, 0, 0, 0],
            groups: refs.dim,
            outShape: shape,
            dilationH: 1,
            dilationW: refs.dilation
        )
        if let mask {
            h = b.addBinary("mul", lhs: h, rhs: mask, shape: shape)
        }
        h = b.addLayerNormNCHWFP16Safe(
            x: h,
            weightOffset: refs.normW,
            biasOffset: refs.normB,
            batchSize: batchSize,
            channels: refs.dim,
            seqLen: seqLen
        )
        h = b.addConv1x1(x: h, linear: refs.pw1.asCoreML(), outShape: [batchSize, refs.hiddenDim, 1, seqLen])
        h = b.addGelu(x: h, shape: [batchSize, refs.hiddenDim, 1, seqLen])
        h = b.addConv1x1(x: h, linear: refs.pw2.asCoreML(), outShape: shape)
        let gamma = b.addBlobConst(offset: refs.gamma, shape: [1, refs.dim, 1, 1], dtype: .float16)
        let out = b.addBinary("add", lhs: x, rhs: b.addBinary("mul", lhs: gamma, rhs: h, shape: shape), shape: shape)
        return mask.map { b.addBinary("mul", lhs: out, rhs: $0, shape: shape) } ?? out
    }

    private static func addRelPosSelfAttn(
        _ b: MILFunctionBuilder,
        x: String,
        attnBias: String,
        mask: String,
        layer: RelPosAttnLayerRefs,
        seqLen: Int
    ) -> String {
        let h = layer.nHeads
        let d = layer.headDim
        let c = layer.dim
        let w = 4
        let shapeC = [1, c, 1, seqLen]
        let perm0132 = b.addConstInt32Vec([0, 1, 3, 2])
        let shapeHDT = b.addConstInt32Vec([1, h, d, seqLen])
        let xm = b.addBinary("mul", lhs: x, rhs: mask, shape: shapeC)

        let qRaw = b.addTranspose(
            x: b.addReshape(x: b.addConv1x1(x: xm, linear: layer.q.asCoreML(), outShape: shapeC), shapeConst: shapeHDT, outShape: [1, h, d, seqLen]),
            permConst: perm0132,
            outShape: [1, h, seqLen, d]
        )
        let q = b.addBinary("mul", lhs: qRaw, rhs: b.addConstFP16Scalar(Float16(1.0 / sqrt(Double(d)))), shape: [1, h, seqLen, d])
        let k = b.addReshape(x: b.addConv1x1(x: xm, linear: layer.k.asCoreML(), outShape: shapeC), shapeConst: shapeHDT, outShape: [1, h, d, seqLen])
        let v = b.addTranspose(
            x: b.addReshape(x: b.addConv1x1(x: xm, linear: layer.v.asCoreML(), outShape: shapeC), shapeConst: shapeHDT, outShape: [1, h, d, seqLen]),
            permConst: perm0132,
            outShape: [1, h, seqLen, d]
        )

        var scores = b.addMatMul(x: q, y: k, tx: false, ty: false, outShape: [1, h, seqLen, seqLen])

        // Relative key term (VITS skew, window_size=4, seqLen > 4)
        let embKT = b.addBlobConst(offset: layer.embRelKT, shape: [1, 1, d, 2 * w + 1], dtype: .float16)
        let qRel = b.addMatMul(x: q, y: embKT, tx: false, ty: false, outShape: [1, h, seqLen, 2 * w + 1])
        let padEach = seqLen - 1 - w
        let xRelPadded = b.addPadConstantZero(x: qRel, pad: [0, 0, 0, 0, 0, 0, padEach, padEach + 1], outShape: [1, h, seqLen, 2 * seqLen])
        let xRelFlat = b.addReshape(x: xRelPadded, shapeConst: b.addConstInt32Vec([1, h, seqLen * 2 * seqLen]), outShape: [1, h, seqLen * 2 * seqLen])
        let xRelFlatPad = b.addPadConstantZero(x: xRelFlat, pad: [0, 0, 0, 0, 0, seqLen - 1], outShape: [1, h, (seqLen + 1) * (2 * seqLen - 1)])
        let xRelGrid = b.addReshape(x: xRelFlatPad, shapeConst: b.addConstInt32Vec([1, h, seqLen + 1, 2 * seqLen - 1]), outShape: [1, h, seqLen + 1, 2 * seqLen - 1])
        let xRelAbs = b.addSliceByIndex(
            x: xRelGrid,
            beginConst: b.addConstInt32Vec([0, 0, 0, seqLen - 1]),
            endConst: b.addConstInt32Vec([1, h, seqLen, 2 * seqLen - 1]),
            beginMaskConst: b.addConstBoolVec([true, true, false, false]),
            endMaskConst: b.addConstBoolVec([true, true, false, false]),
            outShape: [1, h, seqLen, seqLen]
        )

        scores = b.addBinary("add", lhs: scores, rhs: xRelAbs, shape: [1, h, seqLen, seqLen])
        scores = b.addBinary("add", lhs: scores, rhs: attnBias, shape: [1, h, seqLen, seqLen])
        let p = b.addSoftmax(x: scores, axisConst: b.addConstInt32Scalar(-1), shape: [1, h, seqLen, seqLen])

        var out = b.addMatMul(x: p, y: v, tx: false, ty: false, outShape: [1, h, seqLen, d])

        // Relative value term (VITS inverse skew)
        let pPad = b.addPadConstantZero(x: p, pad: [0, 0, 0, 0, 0, 0, 0, seqLen - 1], outShape: [1, h, seqLen, 2 * seqLen - 1])
        let pFlat = b.addReshape(x: pPad, shapeConst: b.addConstInt32Vec([1, h, seqLen * (2 * seqLen - 1)]), outShape: [1, h, seqLen * (2 * seqLen - 1)])
        let pFlatPad = b.addPadConstantZero(x: pFlat, pad: [0, 0, 0, 0, seqLen, 0], outShape: [1, h, seqLen * 2 * seqLen])
        let pGrid = b.addReshape(x: pFlatPad, shapeConst: b.addConstInt32Vec([1, h, seqLen, 2 * seqLen]), outShape: [1, h, seqLen, 2 * seqLen])
        let pRel = b.addSliceByIndex(
            x: pGrid,
            beginConst: b.addConstInt32Vec([0, 0, 0, seqLen - w]),
            endConst: b.addConstInt32Vec([1, h, seqLen, seqLen + w + 1]),
            beginMaskConst: b.addConstBoolVec([true, true, true, false]),
            endMaskConst: b.addConstBoolVec([true, true, true, false]),
            outShape: [1, h, seqLen, 2 * w + 1]
        )
        let embV = b.addBlobConst(offset: layer.embRelV, shape: [1, 1, 2 * w + 1, d], dtype: .float16)
        out = b.addBinary("add", lhs: out, rhs: b.addMatMul(x: pRel, y: embV, tx: false, ty: false, outShape: [1, h, seqLen, d]), shape: [1, h, seqLen, d])

        let outFlat = b.addReshape(
            x: b.addTranspose(x: out, permConst: perm0132, outShape: [1, h, d, seqLen]),
            shapeConst: b.addConstInt32Vec([1, c, 1, seqLen]),
            outShape: shapeC
        )
        return b.addBinary("mul", lhs: b.addConv1x1(x: outFlat, linear: layer.o.asCoreML(), outShape: shapeC), rhs: mask, shape: shapeC)
    }

    private static func addAttnEncoder(
        _ b: MILFunctionBuilder,
        x input: String,
        attnBias: String,
        mask: String,
        layers: [RelPosAttnLayerRefs],
        seqLen: Int
    ) -> String {
        var x = input
        for lyr in layers {
            let shapeC = [1, lyr.dim, 1, seqLen]
            let y = addRelPosSelfAttn(b, x: x, attnBias: attnBias, mask: mask, layer: lyr, seqLen: seqLen)
            x = b.addLayerNormNCHWFP16Safe(x: b.addBinary("add", lhs: x, rhs: y, shape: shapeC), weightOffset: lyr.n1W, biasOffset: lyr.n1B, batchSize: 1, channels: lyr.dim, seqLen: seqLen)
            x = b.addBinary("mul", lhs: x, rhs: mask, shape: shapeC)

            let f1 = b.addRelu(x: b.addConv1x1(x: b.addBinary("mul", lhs: x, rhs: mask, shape: shapeC), linear: lyr.ff1.asCoreML(), outShape: [1, lyr.ffDim, 1, seqLen]), shape: [1, lyr.ffDim, 1, seqLen])
            let f2 = b.addBinary("mul", lhs: b.addConv1x1(x: f1, linear: lyr.ff2.asCoreML(), outShape: shapeC), rhs: mask, shape: shapeC)
            x = b.addLayerNormNCHWFP16Safe(x: b.addBinary("add", lhs: x, rhs: f2, shape: shapeC), weightOffset: lyr.n2W, biasOffset: lyr.n2B, batchSize: 1, channels: lyr.dim, seqLen: seqLen)
            x = b.addBinary("mul", lhs: x, rhs: mask, shape: shapeC)
        }
        return x
    }

    /// Length-normalized RoPE with half-dim `cos/sin [1, 1, T, 32]` matching Supertonic 3 VE.
    private static func addSupertonicRoPE(
        _ b: MILFunctionBuilder,
        x: String,
        cos: String,
        sin: String,
        batchSize: Int,
        seqLen: Int
    ) -> String {
        let halfShape = [batchSize, 8, seqLen, 32]
        let fullShape = [batchSize, 8, seqLen, 64]
        let parts = b.addSplit(
            x: x,
            axis: b.addConstInt32Scalar(-1),
            splitSizes: b.addConstInt32Vec([32, 32]),
            outputShapes: [halfShape, halfShape]
        )
        let r1 = b.addBinary("sub", lhs: b.addBinary("mul", lhs: parts[0], rhs: cos, shape: halfShape), rhs: b.addBinary("mul", lhs: parts[1], rhs: sin, shape: halfShape), shape: halfShape)
        let r2 = b.addBinary("add", lhs: b.addBinary("mul", lhs: parts[0], rhs: sin, shape: halfShape), rhs: b.addBinary("mul", lhs: parts[1], rhs: cos, shape: halfShape), shape: halfShape)
        return b.addConcat(values: [r1, r2], axisConst: b.addConstInt32Scalar(-1), interleaveConst: b.addConstBoolScalar(false), outShape: fullShape)
    }

    /// Precomputes `tanh(W_k * k_in + b_k) / 16.0` layout `[1, 2, 128, 50]` in FP32 on CPU.
    private static func computeStyleKTanhT(
        kInChannelMajor: [Float], // [256, 50]
        wkOutIn: [Float],         // [256, 256]
        bk: [Float]               // [256]
    ) -> [Float] {
        var out = [Float](repeating: 0, count: 2 * 128 * styleLen)
        let invScale: Double = 1.0 / 16.0
        for s in 0..<styleLen {
            var xVec = [Float](repeating: 0, count: 256)
            for c in 0..<256 {
                xVec[c] = kInChannelMajor[c * styleLen + s]
            }
            let kVec = applyLinear(xVec, weightOutIn: wkOutIn, bias: bk, outC: 256, inC: 256)
            for h in 0..<2 {
                for d in 0..<128 {
                    let v = tanh(Double(kVec[h * 128 + d])) * invScale
                    out[(h * 128 + d) * styleLen + s] = Float(v)
                }
            }
        }
        return out
    }

    /// Converts `[1, 50, 256]` (ONNX sequence-major) to `[256, 50]` (NCHW channel-major).
    private static func styleSeqMajorToChannelMajor(_ seqMajor: [Float]) -> [Float] {
        transposeMatrix2D(seqMajor, rows: styleLen, cols: 256)
    }

    private static func addStyleCrossAttnWithKV(
        _ b: MILFunctionBuilder,
        x: String,
        kTanhT: String,
        v: String,
        qMask: String,
        wq: LinearRefs,
        wo: LinearRefs,
        batchSize: Int,
        seqLen: Int
    ) -> String {
        let perm0132 = b.addConstInt32Vec([0, 1, 3, 2])
        let q = b.addTranspose(
            x: b.addReshape(
                x: b.addConv1x1(x: x, linear: wq.asCoreML(), outShape: [batchSize, 256, 1, seqLen]),
                shapeConst: b.addConstInt32Vec([batchSize, 2, 128, seqLen]),
                outShape: [batchSize, 2, 128, seqLen]
            ),
            permConst: perm0132,
            outShape: [batchSize, 2, seqLen, 128]
        )
        let scores = b.addMatMul(x: q, y: kTanhT, tx: false, ty: false, outShape: [batchSize, 2, seqLen, styleLen])
        let sm = b.addSoftmax(x: scores, axisConst: b.addConstInt32Scalar(-1), shape: [batchSize, 2, seqLen, styleLen])
        let qMaskR = b.addReshape(x: qMask, shapeConst: b.addConstInt32Vec([batchSize, 1, seqLen, 1]), outShape: [batchSize, 1, seqLen, 1])
        let p = b.addBinary("mul", lhs: sm, rhs: qMaskR, shape: [batchSize, 2, seqLen, styleLen])
        let out = b.addMatMul(x: p, y: v, tx: false, ty: false, outShape: [batchSize, 2, seqLen, 128])
        let outFlat = b.addReshape(
            x: b.addTranspose(x: out, permConst: perm0132, outShape: [batchSize, 2, 128, seqLen]),
            shapeConst: b.addConstInt32Vec([batchSize, 256, 1, seqLen]),
            outShape: [batchSize, 256, 1, seqLen]
        )
        return b.addBinary("mul", lhs: b.addConv1x1(x: outFlat, linear: wo.asCoreML(), outShape: [batchSize, wo.outC, 1, seqLen]), rhs: qMask, shape: [batchSize, wo.outC, 1, seqLen])
    }

    // MARK: Submodel 1 — DurationPredictor_v2

    private static func buildDurationPredictorPackage(reader: ONNXInitializerReader, packageURL: URL) throws {
        let (dataDir, weightsURL) = try CoreMLPackageInstaller.createMLPackageSkeleton(at: packageURL)
        let bw = try CoreMLBlobWriter(url: weightsURL)
        var finalized = false
        defer { if !finalized { bw.abort() } }

        let sentenceTok = try bw.writeFP32AsFP16Blob(try reader.requireFloat("tts.dp.sentence_encoder.sentence_token", expectedShape: [1, 64, 1]))
        let convnext = try (0..<6).map { i in
            try writeConvNeXt(reader: reader, prefix: "tts.dp.sentence_encoder.convnext.convnext.\(i)", dim: 64, hiddenDim: 256, kernelSize: 5, dilation: 1, into: bw)
        }
        let attnLayers = try writeAttnEncoder(reader: reader, prefix: "tts.dp.sentence_encoder.attn_encoder", nLayers: 2, nHeads: 2, dim: 64, ffDim: 256, into: bw)
        let projOut = try writeLinear(
            try reader.requireFloat("tts.dp.sentence_encoder.proj_out.net.weight", expectedShape: [64, 64, 1]),
            bias: nil, outC: 64, inC: 64, into: bw
        )
        let fc0 = try writeLinear(
            try reader.requireFloat("tts.dp.predictor.layers.0.weight", expectedShape: [128, 192]),
            bias: try reader.requireFloat("tts.dp.predictor.layers.0.bias", expectedShape: [128]),
            outC: 128, inC: 192, into: bw
        )
        let preluSlope = try reader.requireFloat("tts.dp.predictor.activation.weight", expectedShape: [1])[0]
        let fc1 = try writeLinear(
            try reader.requireFloat("tts.dp.predictor.layers.1.weight", expectedShape: [1, 128]),
            bias: try reader.requireFloat("tts.dp.predictor.layers.1.bias", expectedShape: [1]),
            outC: 1, inC: 128, into: bw
        )

        try bw.finalize()
        finalized = true

        let specs = textBuckets.map { tb -> CoreMLMultiFunctionPackageWriter.FunctionSpec in
            let b = MILFunctionBuilder()
            let tp1 = tb + 1
            b.addInput("char_embeds", shape: [1, 64, 1, tb], dtype: .float16)
            b.addInput("style_dp_flat", shape: [1, 128, 1, 1], dtype: .float16)
            b.addInput("text_mask", shape: [1, 1, 1, tb], dtype: .float16)
            b.addInput("attn_bias", shape: [1, 1, tp1, tp1], dtype: .float16)

            let one = b.addBlobConst(offset: sentenceTok, shape: [1, 64, 1, 1], dtype: .float16)
            let oneMask = b.addReshape(x: b.addConstFP16Scalar(Float16(1.0)), shapeConst: b.addConstInt32Vec([1, 1, 1, 1]), outShape: [1, 1, 1, 1])
            let m = b.addConcat(values: [oneMask, "text_mask"], axisConst: b.addConstInt32Scalar(3), interleaveConst: b.addConstBoolScalar(false), outShape: [1, 1, 1, tp1])
            let (dpLast, dpInv) = addValidEdgeMasks(b, mask: m, seqLen: tp1)
            var x = b.addBinary("mul", lhs: b.addConcat(values: [one, "char_embeds"], axisConst: b.addConstInt32Scalar(3), interleaveConst: b.addConstBoolScalar(false), outShape: [1, 64, 1, tp1]), rhs: m, shape: [1, 64, 1, tp1])
            for blk in convnext {
                x = addConvNeXtBlock(b, x: x, mask: m, lastOneHot: dpLast, invMask: dpInv, refs: blk, batchSize: 1, seqLen: tp1)
            }
            x = b.addBinary("add", lhs: x, rhs: addAttnEncoder(b, x: x, attnBias: "attn_bias", mask: m, layers: attnLayers, seqLen: tp1), shape: [1, 64, 1, tp1])
            let s0 = b.addSliceByIndex(
                x: x,
                beginConst: b.addConstInt32Vec([0, 0, 0, 0]),
                endConst: b.addConstInt32Vec([1, 64, 1, 1]),
                beginMaskConst: b.addConstBoolVec([true, true, true, false]),
                endMaskConst: b.addConstBoolVec([true, true, true, false]),
                outShape: [1, 64, 1, 1]
            )
            let s = b.addConv1x1(x: s0, linear: projOut.asCoreML(), outShape: [1, 64, 1, 1])
            let h0 = b.addConcat(values: [s, "style_dp_flat"], axisConst: b.addConstInt32Scalar(1), interleaveConst: b.addConstBoolScalar(false), outShape: [1, 192, 1, 1])
            let h1 = b.addLeakyRelu(x: b.addConv1x1(x: h0, linear: fc0.asCoreML(), outShape: [1, 128, 1, 1]), alpha: preluSlope, shape: [1, 128, 1, 1])
            let dur = b.addReshape(x: b.addExp(x: b.addConv1x1(x: h1, linear: fc1.asCoreML(), outShape: [1, 1, 1, 1]), shape: [1, 1, 1, 1]), shapeConst: b.addConstInt32Vec([1]), outShape: [1])
            let out = b.addIdentityRename(x: dur, targetName: "duration", shape: [1])
            b.outputs = [out]

            return CoreMLMultiFunctionPackageWriter.FunctionSpec(
                name: "t\(tb)",
                inputs: [("char_embeds", [1, 64, 1, tb]), ("style_dp_flat", [1, 128, 1, 1]), ("text_mask", [1, 1, 1, tb]), ("attn_bias", [1, 1, tp1, tp1])],
                outputs: [("duration", [1])],
                builder: b
            )
        }

        let modelData = CoreMLMultiFunctionPackageWriter.encodeModel(
            description: "Skydive Supertonic 3 DurationPredictor_v2 (Pure ANE)",
            defaultFunctionName: "t128",
            functions: specs
        )
        try modelData.write(to: dataDir.appendingPathComponent("model.mlmodel"), options: .atomic)
    }

    // MARK: Submodel 2 — TextEncoder_v2

    private static func buildTextEncoderPackage(reader: ONNXInitializerReader, packageURL: URL) throws {
        let (dataDir, weightsURL) = try CoreMLPackageInstaller.createMLPackageSkeleton(at: packageURL)
        let bw = try CoreMLBlobWriter(url: weightsURL)
        var finalized = false
        defer { if !finalized { bw.abort() } }

        let dils = [1, 1, 2, 2, 4, 4]
        let convnext = try (0..<6).map { i in
            try writeConvNeXt(reader: reader, prefix: "tts.ttl.text_encoder.convnext.convnext.\(i)", dim: 256, hiddenDim: 1024, kernelSize: 5, dilation: dils[i], into: bw)
        }
        let attnLayers = try writeAttnEncoder(reader: reader, prefix: "tts.ttl.text_encoder.attn_encoder", nLayers: 4, nHeads: 4, dim: 256, ffDim: 1024, into: bw)

        let protoSeq = try reader.requireFloat("tts.ttl.style_encoder.style_token_layer.style_key", expectedShape: [1, styleLen, 256])
        let protoCh = styleSeqMajorToChannelMajor(protoSeq)
        let pfx = "tts.ttl.speech_prompted_text_encoder"

        func loadSP(_ name: String, qW: String, kW: String, vW: String, oW: String) throws -> (wq: LinearRefs, wo: LinearRefs, wv: LinearRefs, kTanhT: UInt64) {
            let wq = try writeLinear(
                transposeMatrix2D(try reader.requireFloat(qW, expectedShape: [256, 256]), rows: 256, cols: 256),
                bias: try reader.requireFloat("\(pfx).\(name).W_query.linear.bias", expectedShape: [256]),
                outC: 256, inC: 256, into: bw
            )
            let wk = transposeMatrix2D(try reader.requireFloat(kW, expectedShape: [256, 256]), rows: 256, cols: 256)
            let bk = try reader.requireFloat("\(pfx).\(name).W_key.linear.bias", expectedShape: [256])
            let wv = try writeLinear(
                transposeMatrix2D(try reader.requireFloat(vW, expectedShape: [256, 256]), rows: 256, cols: 256),
                bias: try reader.requireFloat("\(pfx).\(name).W_value.linear.bias", expectedShape: [256]),
                outC: 256, inC: 256, into: bw
            )
            let wo = try writeLinear(
                transposeMatrix2D(try reader.requireFloat(oW, expectedShape: [256, 256]), rows: 256, cols: 256),
                bias: try reader.requireFloat("\(pfx).\(name).out_fc.linear.bias", expectedShape: [256]),
                outC: 256, inC: 256, into: bw
            )
            let kTanhT = try bw.writeFP32AsFP16Blob(computeStyleKTanhT(kInChannelMajor: protoCh, wkOutIn: wk, bk: bk))
            return (wq, wo, wv, kTanhT)
        }

        let sp0 = try loadSP("attention1", qW: "onnx::MatMul_3680", kW: "onnx::MatMul_3681", vW: "onnx::MatMul_3682", oW: "onnx::MatMul_3683")
        let sp1 = try loadSP("attention2", qW: "onnx::MatMul_3684", kW: "onnx::MatMul_3685", vW: "onnx::MatMul_3686", oW: "onnx::MatMul_3687")
        let spNormW = try bw.writeFP32AsFP16Blob(try reader.requireFloat("\(pfx).norm.norm.weight", expectedShape: [256]))
        let spNormB = try bw.writeFP32AsFP16Blob(try reader.requireFloat("\(pfx).norm.norm.bias", expectedShape: [256]))

        try bw.finalize()
        finalized = true

        let specs = textBuckets.map { tb -> CoreMLMultiFunctionPackageWriter.FunctionSpec in
            let b = MILFunctionBuilder()
            let shape = [1, 256, 1, tb]
            b.addInput("char_embeds", shape: shape, dtype: .float16)
            b.addInput("style_ttl", shape: [1, 256, 1, styleLen], dtype: .float16)
            b.addInput("text_mask", shape: [1, 1, 1, tb], dtype: .float16)
            b.addInput("attn_bias", shape: [1, 1, tb, tb], dtype: .float16)

            var x = b.addBinary("mul", lhs: "char_embeds", rhs: "text_mask", shape: shape)
            let (teLast, teInv) = addValidEdgeMasks(b, mask: "text_mask", seqLen: tb)
            for blk in convnext {
                x = addConvNeXtBlock(b, x: x, mask: "text_mask", lastOneHot: teLast, invMask: teInv, refs: blk, batchSize: 1, seqLen: tb)
            }
            x = b.addBinary("add", lhs: x, rhs: addAttnEncoder(b, x: x, attnBias: "attn_bias", mask: "text_mask", layers: attnLayers, seqLen: tb), shape: shape)

            let perm0132 = b.addConstInt32Vec([0, 1, 3, 2])
            let v0 = b.addTranspose(x: b.addReshape(x: b.addConv1x1(x: "style_ttl", linear: sp0.wv.asCoreML(), outShape: [1, 256, 1, styleLen]), shapeConst: b.addConstInt32Vec([1, 2, 128, styleLen]), outShape: [1, 2, 128, styleLen]), permConst: perm0132, outShape: [1, 2, styleLen, 128])
            let k0 = b.addBlobConst(offset: sp0.kTanhT, shape: [1, 2, 128, styleLen], dtype: .float16)
            let a1 = b.addBinary("add", lhs: x, rhs: addStyleCrossAttnWithKV(b, x: x, kTanhT: k0, v: v0, qMask: "text_mask", wq: sp0.wq, wo: sp0.wo, batchSize: 1, seqLen: tb), shape: shape)

            let v1 = b.addTranspose(x: b.addReshape(x: b.addConv1x1(x: "style_ttl", linear: sp1.wv.asCoreML(), outShape: [1, 256, 1, styleLen]), shapeConst: b.addConstInt32Vec([1, 2, 128, styleLen]), outShape: [1, 2, 128, styleLen]), permConst: perm0132, outShape: [1, 2, styleLen, 128])
            let k1 = b.addBlobConst(offset: sp1.kTanhT, shape: [1, 2, 128, styleLen], dtype: .float16)
            // Exact match to TextEncoderNCHW: residual a2 adds `x` (NOT `a1`)!
            let a2 = b.addBinary("add", lhs: x, rhs: addStyleCrossAttnWithKV(b, x: a1, kTanhT: k1, v: v1, qMask: "text_mask", wq: sp1.wq, wo: sp1.wo, batchSize: 1, seqLen: tb), shape: shape)

            let normed = b.addLayerNormNCHWFP16Safe(x: a2, weightOffset: spNormW, biasOffset: spNormB, batchSize: 1, channels: 256, seqLen: tb)
            let out = b.addIdentityRename(x: b.addBinary("mul", lhs: normed, rhs: "text_mask", shape: shape), targetName: "text_emb", shape: shape)
            b.outputs = [out]

            return CoreMLMultiFunctionPackageWriter.FunctionSpec(
                name: "t\(tb)",
                inputs: [("char_embeds", shape), ("style_ttl", [1, 256, 1, styleLen]), ("text_mask", [1, 1, 1, tb]), ("attn_bias", [1, 1, tb, tb])],
                outputs: [("text_emb", shape)],
                builder: b
            )
        }

        let modelData = CoreMLMultiFunctionPackageWriter.encodeModel(
            description: "Skydive Supertonic 3 TextEncoder_v2 (Pure ANE)",
            defaultFunctionName: "t128",
            functions: specs
        )
        try modelData.write(to: dataDir.appendingPathComponent("model.mlmodel"), options: .atomic)
    }

    // MARK: Submodel 3 — CondPrecompute_v2

    private static func buildCondPrecomputePackage(reader: ONNXInitializerReader, packageURL: URL) throws {
        let (dataDir, weightsURL) = try CoreMLPackageInstaller.createMLPackageSkeleton(at: packageURL)
        let bw = try CoreMLBlobWriter(url: weightsURL)
        var finalized = false
        defer { if !finalized { bw.abort() } }

        let pVF = "vector_estimator.tts.ttl.vector_field"
        let condStyleK = styleSeqMajorToChannelMajor(try reader.requireFloat("/vector_estimator/Expand_output_0", expectedShape: [1, styleLen, 256]))

        let condStyleKBlob = try bw.writeFP32AsFP16Blob(condStyleK)
        var tWks: [LinearRefs] = []
        var tWvs: [LinearRefs] = []
        var sWks: [LinearRefs] = []
        var sWvs: [LinearRefs] = []

        for entry in veStageMap {
            let mb = "\(pVF).main_blocks"
            tWks.append(try writeLinear(
                transposeMatrix2D(try reader.requireFloat(entry.tkW, expectedShape: [256, 512]), rows: 256, cols: 512),
                bias: try reader.requireFloat("\(mb).\(entry.base + 3).attn.W_key.linear.bias", expectedShape: [512]),
                outC: 512, inC: 256, into: bw
            ))
            tWvs.append(try writeLinear(
                transposeMatrix2D(try reader.requireFloat(entry.tvW, expectedShape: [256, 512]), rows: 256, cols: 512),
                bias: try reader.requireFloat("\(mb).\(entry.base + 3).attn.W_value.linear.bias", expectedShape: [512]),
                outC: 512, inC: 256, into: bw
            ))
            sWks.append(try writeLinear(
                transposeMatrix2D(try reader.requireFloat(entry.skW, expectedShape: [256, 256]), rows: 256, cols: 256),
                bias: try reader.requireFloat("\(mb).\(entry.base + 5).attention.W_key.linear.bias", expectedShape: [256]),
                outC: 256, inC: 256, into: bw
            ))
            sWvs.append(try writeLinear(
                transposeMatrix2D(try reader.requireFloat(entry.svW, expectedShape: [256, 256]), rows: 256, cols: 256),
                bias: try reader.requireFloat("\(mb).\(entry.base + 5).attention.W_value.linear.bias", expectedShape: [256]),
                outC: 256, inC: 256, into: bw
            ))
        }

        try bw.finalize()
        finalized = true

        let specs = textBuckets.map { tb -> CoreMLMultiFunctionPackageWriter.FunctionSpec in
            let b = MILFunctionBuilder()
            b.addInput("text_emb", shape: [1, 256, 1, tb], dtype: .float16)
            b.addInput("style_ttl", shape: [1, 256, 1, styleLen], dtype: .float16)
            b.addInput("cos_k", shape: [1, 1, tb, 32], dtype: .float16)
            b.addInput("sin_k", shape: [1, 1, tb, 32], dtype: .float16)

            let perm0132 = b.addConstInt32Vec([0, 1, 3, 2])
            let shape8T = b.addConstInt32Vec([1, 8, 64, tb])
            let shape2S = b.addConstInt32Vec([1, 2, 128, styleLen])
            let axis0 = b.addConstInt32Scalar(0)
            let noInterleave = b.addConstBoolScalar(false)
            let inv16 = b.addConstFP16Scalar(Float16(1.0 / 16.0))
            let condStyleKC = b.addBlobConst(offset: condStyleKBlob, shape: [1, 256, 1, styleLen], dtype: .float16)

            var tks: [String] = []
            var tvs: [String] = []
            var sks: [String] = []
            var svs: [String] = []
            for i in 0..<4 {
                let kProj = b.addTranspose(x: b.addReshape(x: b.addConv1x1(x: "text_emb", linear: tWks[i].asCoreML(), outShape: [1, 512, 1, tb]), shapeConst: shape8T, outShape: [1, 8, 64, tb]), permConst: perm0132, outShape: [1, 8, tb, 64])
                let kRoPE = addSupertonicRoPE(b, x: kProj, cos: "cos_k", sin: "sin_k", batchSize: 1, seqLen: tb)
                tks.append(b.addTranspose(x: kRoPE, permConst: perm0132, outShape: [1, 8, 64, tb]))
                tvs.append(b.addTranspose(x: b.addReshape(x: b.addConv1x1(x: "text_emb", linear: tWvs[i].asCoreML(), outShape: [1, 512, 1, tb]), shapeConst: shape8T, outShape: [1, 8, 64, tb]), permConst: perm0132, outShape: [1, 8, tb, 64]))
                let skProj = b.addReshape(x: b.addConv1x1(x: condStyleKC, linear: sWks[i].asCoreML(), outShape: [1, 256, 1, styleLen]), shapeConst: shape2S, outShape: [1, 2, 128, styleLen])
                sks.append(b.addBinary("mul", lhs: b.addTanh(x: skProj, shape: [1, 2, 128, styleLen]), rhs: inv16, shape: [1, 2, 128, styleLen]))
                svs.append(b.addTranspose(x: b.addReshape(x: b.addConv1x1(x: "style_ttl", linear: sWvs[i].asCoreML(), outShape: [1, 256, 1, styleLen]), shapeConst: shape2S, outShape: [1, 2, 128, styleLen]), permConst: perm0132, outShape: [1, 2, styleLen, 128]))
            }

            let outTK = b.addIdentityRename(x: b.addConcat(values: tks, axisConst: axis0, interleaveConst: noInterleave, outShape: [4, 8, 64, tb]), targetName: "text_k_all", shape: [4, 8, 64, tb])
            let outTV = b.addIdentityRename(x: b.addConcat(values: tvs, axisConst: axis0, interleaveConst: noInterleave, outShape: [4, 8, tb, 64]), targetName: "text_v_all", shape: [4, 8, tb, 64])
            let outSK = b.addIdentityRename(x: b.addConcat(values: sks, axisConst: axis0, interleaveConst: noInterleave, outShape: [4, 2, 128, styleLen]), targetName: "style_k_all", shape: [4, 2, 128, styleLen])
            let outSV = b.addIdentityRename(x: b.addConcat(values: svs, axisConst: axis0, interleaveConst: noInterleave, outShape: [4, 2, styleLen, 128]), targetName: "style_v_all", shape: [4, 2, styleLen, 128])
            b.outputs = [outTK, outTV, outSK, outSV]

            return CoreMLMultiFunctionPackageWriter.FunctionSpec(
                name: "t\(tb)",
                inputs: [("text_emb", [1, 256, 1, tb]), ("style_ttl", [1, 256, 1, styleLen]), ("cos_k", [1, 1, tb, 32]), ("sin_k", [1, 1, tb, 32])],
                outputs: [("text_k_all", [4, 8, 64, tb]), ("text_v_all", [4, 8, tb, 64]), ("style_k_all", [4, 2, 128, styleLen]), ("style_v_all", [4, 2, styleLen, 128])],
                builder: b
            )
        }

        let modelData = CoreMLMultiFunctionPackageWriter.encodeModel(
            description: "Skydive Supertonic 3 CondPrecompute_v2 (Pure ANE)",
            defaultFunctionName: "t128",
            functions: specs
        )
        try modelData.write(to: dataDir.appendingPathComponent("model.mlmodel"), options: .atomic)
    }

    // MARK: Submodel 4 — ve_unroll8_fp16 (Path B+2: hoisted + 8-step in-graph unrolled ODE)

    private struct VEStageRefs {
        let c0: [ConvNeXtRefs]
        let c1: ConvNeXtRefs
        let tNormW: UInt64
        let tNormB: UInt64
        let tWQ: LinearRefs
        let tWO: LinearRefs
        let c2: ConvNeXtRefs
        let sNormW: UInt64
        let sNormB: UInt64
        let sWQ: LinearRefs
        let sWO: LinearRefs
        let uncondUKRaw: UInt64 // [1, 8, 1, 64]
        let uncondUV: UInt64    // [1, 8, 1, 64]
        let uncondUSK: UInt64   // [1, 2, 128, 50]
        let uncondUSV: UInt64   // [1, 2, 50, 128]
    }

    private static func buildVEUnroll8Package(reader: ONNXInitializerReader, packageURL: URL) throws {
        let (dataDir, weightsURL) = try CoreMLPackageInstaller.createMLPackageSkeleton(at: packageURL)
        let bw = try CoreMLBlobWriter(url: weightsURL)
        var finalized = false
        defer { if !finalized { bw.abort() } }

        let pVF = "vector_estimator.tts.ttl.vector_field"
        let mb = "\(pVF).main_blocks"
        let projIn = try writeLinear(try reader.requireFloat("\(pVF).proj_in.net.weight", expectedShape: [512, 144, 1]), bias: nil, outC: 512, inC: 144, into: bw)
        let projOut = try writeLinear(try reader.requireFloat("\(pVF).proj_out.net.weight", expectedShape: [144, 512, 1]), bias: nil, outC: 144, inC: 512, into: bw)

        let timeFreqs = try reader.requireFloat("/vector_estimator/vector_field/time_encoder/sinusoidal/Constant_3_output_0", expectedShape: [1, 32])
        let timeFC0W = try reader.requireFloat("\(pVF).time_encoder.mlp.0.linear.weight", expectedShape: [256, 64])
        let timeFC0B = try reader.requireFloat("\(pVF).time_encoder.mlp.0.linear.bias", expectedShape: [256])
        let timeFC1W = try reader.requireFloat("\(pVF).time_encoder.mlp.2.linear.weight", expectedShape: [64, 256])
        let timeFC1B = try reader.requireFloat("\(pVF).time_encoder.mlp.2.linear.bias", expectedShape: [64])
        let timeEmbeddings = (0..<totalODESteps).map { step in
            encodeTimeEmbedding(step: step, totalSteps: totalODESteps, timeFreqs: timeFreqs, fc0W: timeFC0W, fc0B: timeFC0B, fc1W: timeFC1W, fc1B: timeFC1B)
        }

        let uncondText = try reader.requireFloat("vector_estimator.tts.ttl.uncond_masker.text_special_token", expectedShape: [1, 256, 1])
        let uncondStyleKCh = styleSeqMajorToChannelMajor(try reader.requireFloat("vector_estimator.tts.ttl.uncond_masker.style_key_special_token", expectedShape: [1, styleLen, 256]))
        let uncondStyleVCh = styleSeqMajorToChannelMajor(try reader.requireFloat("vector_estimator.tts.ttl.uncond_masker.style_value_special_token", expectedShape: [1, styleLen, 256]))

        var stages: [VEStageRefs] = []
        var timeBiases = [[UInt64]](repeating: [UInt64](repeating: 0, count: 4), count: totalODESteps)

        for (stageIdx, entry) in veStageMap.enumerated() {
            let c0Dils = [1, 2, 4, 8]
            let c0 = try (0..<4).map { j in
                try writeConvNeXt(reader: reader, prefix: "\(mb).\(entry.base).convnext.\(j)", dim: 512, hiddenDim: 2048, kernelSize: 5, dilation: c0Dils[j], into: bw)
            }

            let timeLinW = transposeMatrix2D(try reader.requireFloat(entry.timeW, expectedShape: [64, 512]), rows: 64, cols: 512)
            let timeLinB = try reader.requireFloat("\(mb).\(entry.base + 1).linear.linear.bias", expectedShape: [512])
            for step in 0..<totalODESteps {
                let tbVec = applyLinear(timeEmbeddings[step], weightOutIn: timeLinW, bias: timeLinB, outC: 512, inC: 64)
                timeBiases[step][stageIdx] = try bw.writeFP32AsFP16Blob(tbVec)
            }

            let c1 = try writeConvNeXt(reader: reader, prefix: "\(mb).\(entry.base + 2).convnext.0", dim: 512, hiddenDim: 2048, kernelSize: 5, dilation: 1, into: bw)
            let tNormW = try bw.writeFP32AsFP16Blob(try reader.requireFloat("\(mb).\(entry.base + 3).norm.norm.weight", expectedShape: [512]))
            let tNormB = try bw.writeFP32AsFP16Blob(try reader.requireFloat("\(mb).\(entry.base + 3).norm.norm.bias", expectedShape: [512]))
            let tWQ = try writeLinear(
                transposeMatrix2D(try reader.requireFloat(entry.tqW, expectedShape: [512, 512]), rows: 512, cols: 512),
                bias: try reader.requireFloat("\(mb).\(entry.base + 3).attn.W_query.linear.bias", expectedShape: [512]),
                outC: 512, inC: 512, into: bw
            )
            let tWK = transposeMatrix2D(try reader.requireFloat(entry.tkW, expectedShape: [256, 512]), rows: 256, cols: 512)
            let tBK = try reader.requireFloat("\(mb).\(entry.base + 3).attn.W_key.linear.bias", expectedShape: [512])
            let tWV = transposeMatrix2D(try reader.requireFloat(entry.tvW, expectedShape: [256, 512]), rows: 256, cols: 512)
            let tBV = try reader.requireFloat("\(mb).\(entry.base + 3).attn.W_value.linear.bias", expectedShape: [512])
            let tWO = try writeLinear(
                transposeMatrix2D(try reader.requireFloat(entry.toW, expectedShape: [512, 512]), rows: 512, cols: 512),
                bias: try reader.requireFloat("\(mb).\(entry.base + 3).attn.out_fc.linear.bias", expectedShape: [512]),
                outC: 512, inC: 512, into: bw
            )

            let c2 = try writeConvNeXt(reader: reader, prefix: "\(mb).\(entry.base + 4).convnext.0", dim: 512, hiddenDim: 2048, kernelSize: 5, dilation: 1, into: bw)
            let sNormW = try bw.writeFP32AsFP16Blob(try reader.requireFloat("\(mb).\(entry.base + 5).norm.norm.weight", expectedShape: [512]))
            let sNormB = try bw.writeFP32AsFP16Blob(try reader.requireFloat("\(mb).\(entry.base + 5).norm.norm.bias", expectedShape: [512]))
            let sWQ = try writeLinear(
                transposeMatrix2D(try reader.requireFloat(entry.sqW, expectedShape: [512, 256]), rows: 512, cols: 256),
                bias: try reader.requireFloat("\(mb).\(entry.base + 5).attention.W_query.linear.bias", expectedShape: [256]),
                outC: 256, inC: 512, into: bw
            )
            let sWK = transposeMatrix2D(try reader.requireFloat(entry.skW, expectedShape: [256, 256]), rows: 256, cols: 256)
            let sBK = try reader.requireFloat("\(mb).\(entry.base + 5).attention.W_key.linear.bias", expectedShape: [256])
            let sWV = transposeMatrix2D(try reader.requireFloat(entry.svW, expectedShape: [256, 256]), rows: 256, cols: 256)
            let sBV = try reader.requireFloat("\(mb).\(entry.base + 5).attention.W_value.linear.bias", expectedShape: [256])
            let sWO = try writeLinear(
                transposeMatrix2D(try reader.requireFloat(entry.soW, expectedShape: [256, 512]), rows: 256, cols: 512),
                bias: try reader.requireFloat("\(mb).\(entry.base + 5).attention.out_fc.linear.bias", expectedShape: [512]),
                outC: 512, inC: 256, into: bw
            )

            // Precompute unconditional text/style K/V constants in FP32
            let ukRaw = applyLinear(uncondText, weightOutIn: tWK, bias: tBK, outC: 512, inC: 256)
            let uvRaw = applyLinear(uncondText, weightOutIn: tWV, bias: tBV, outC: 512, inC: 256)
            let usk = computeStyleKTanhT(kInChannelMajor: uncondStyleKCh, wkOutIn: sWK, bk: sBK)
            var usv = [Float](repeating: 0, count: 2 * styleLen * 128)
            for s in 0..<styleLen {
                var xVec = [Float](repeating: 0, count: 256)
                for c in 0..<256 { xVec[c] = uncondStyleVCh[c * styleLen + s] }
                let vVec = applyLinear(xVec, weightOutIn: sWV, bias: sBV, outC: 256, inC: 256)
                for h in 0..<2 {
                    for d in 0..<128 {
                        usv[(h * styleLen + s) * 128 + d] = vVec[h * 128 + d]
                    }
                }
            }

            stages.append(VEStageRefs(
                c0: c0, c1: c1,
                tNormW: tNormW, tNormB: tNormB, tWQ: tWQ, tWO: tWO,
                c2: c2,
                sNormW: sNormW, sNormB: sNormB, sWQ: sWQ, sWO: sWO,
                uncondUKRaw: try bw.writeFP32AsFP16Blob(ukRaw),
                uncondUV: try bw.writeFP32AsFP16Blob(uvRaw),
                uncondUSK: try bw.writeFP32AsFP16Blob(usk),
                uncondUSV: try bw.writeFP32AsFP16Blob(usv)
            ))
        }

        let lastConvNeXt = try (0..<4).map { j in
            try writeConvNeXt(reader: reader, prefix: "\(pVF).last_convnext.convnext.\(j)", dim: 512, hiddenDim: 2048, kernelSize: 5, dilation: 1, into: bw)
        }

        try bw.finalize()
        finalized = true

        let specs = veBuckets.map { bucket -> CoreMLMultiFunctionPackageWriter.FunctionSpec in
            let tb = bucket.tb
            let lb = bucket.lb
            let b = MILFunctionBuilder()
            b.addInput("noisy_latent", shape: [1, 144, 1, lb], dtype: .float16)
            b.addInput("text_k_all", shape: [4, 8, 64, tb], dtype: .float16)
            b.addInput("text_v_all", shape: [4, 8, tb, 64], dtype: .float16)
            b.addInput("style_k_all", shape: [4, 2, 128, styleLen], dtype: .float16)
            b.addInput("style_v_all", shape: [4, 2, styleLen, 128], dtype: .float16)
            b.addInput("latent_mask", shape: [1, 1, 1, lb], dtype: .float16)
            b.addInput("k_bias", shape: [1, 1, 1, tb], dtype: .float16)
            b.addInput("cos_q", shape: [1, 1, lb, 32], dtype: .float16)
            b.addInput("sin_q", shape: [1, 1, lb, 32], dtype: .float16)
            b.addInput("cos_k", shape: [1, 1, tb, 32], dtype: .float16)
            b.addInput("sin_k", shape: [1, 1, tb, 32], dtype: .float16)

            let axis0 = b.addConstInt32Scalar(0)
            let noInterleave = b.addConstBoolScalar(false)
            let perm0132 = b.addConstInt32Vec([0, 1, 3, 2])
            let inv16 = b.addConstFP16Scalar(Float16(1.0 / 16.0))
            let condScale = b.addConstFP16Scalar(cfgCondScale)
            let uncondScale = b.addConstFP16Scalar(cfgUncondScale)
            let dtConst = b.addConstFP16Scalar(odeDT)
            let maskKeep3 = b.addConstBoolVec([false, true, true, true])
            let lm = b.addConcat(values: ["latent_mask", "latent_mask"], axisConst: axis0, interleaveConst: noInterleave, outShape: [2, 1, 1, lb])
            let (lLast, lInv) = addValidEdgeMasks(b, mask: "latent_mask", seqLen: lb)
            let lmLast = b.addConcat(values: [lLast, lLast], axisConst: axis0, interleaveConst: noInterleave, outShape: [2, 1, 1, lb])
            let lmInv = b.addConcat(values: [lInv, lInv], axisConst: axis0, interleaveConst: noInterleave, outShape: [2, 1, 1, lb])
            let lmQ = b.addReshape(x: lm, shapeConst: b.addConstInt32Vec([2, 1, lb, 1]), outShape: [2, 1, lb, 1])

            // Hoist cond + rotated uncond K/V OUTSIDE all 8 ODE steps!
            var k2PerStage: [String] = []
            var v2PerStage: [String] = []
            var sk2PerStage: [String] = []
            var sv2PerStage: [String] = []
            for (i, st) in stages.enumerated() {
                let tkS = b.addSliceByIndex(x: "text_k_all", beginConst: b.addConstInt32Vec([i, 0, 0, 0]), endConst: b.addConstInt32Vec([i + 1, 8, 64, tb]), beginMaskConst: maskKeep3, endMaskConst: maskKeep3, outShape: [1, 8, 64, tb])
                let tvS = b.addSliceByIndex(x: "text_v_all", beginConst: b.addConstInt32Vec([i, 0, 0, 0]), endConst: b.addConstInt32Vec([i + 1, 8, tb, 64]), beginMaskConst: maskKeep3, endMaskConst: maskKeep3, outShape: [1, 8, tb, 64])
                let skS = b.addSliceByIndex(x: "style_k_all", beginConst: b.addConstInt32Vec([i, 0, 0, 0]), endConst: b.addConstInt32Vec([i + 1, 2, 128, styleLen]), beginMaskConst: maskKeep3, endMaskConst: maskKeep3, outShape: [1, 2, 128, styleLen])
                let svS = b.addSliceByIndex(x: "style_v_all", beginConst: b.addConstInt32Vec([i, 0, 0, 0]), endConst: b.addConstInt32Vec([i + 1, 2, styleLen, 128]), beginMaskConst: maskKeep3, endMaskConst: maskKeep3, outShape: [1, 2, styleLen, 128])

                let ukBase = b.addTile(x: b.addBlobConst(offset: st.uncondUKRaw, shape: [1, 8, 1, 64], dtype: .float16), reps: [1, 1, tb, 1], outShape: [1, 8, tb, 64])
                let ukRot = b.addTranspose(x: addSupertonicRoPE(b, x: ukBase, cos: "cos_k", sin: "sin_k", batchSize: 1, seqLen: tb), permConst: perm0132, outShape: [1, 8, 64, tb])
                let uvTile = b.addTile(x: b.addBlobConst(offset: st.uncondUV, shape: [1, 8, 1, 64], dtype: .float16), reps: [1, 1, tb, 1], outShape: [1, 8, tb, 64])
                let uskC = b.addBlobConst(offset: st.uncondUSK, shape: [1, 2, 128, styleLen], dtype: .float16)
                let usvC = b.addBlobConst(offset: st.uncondUSV, shape: [1, 2, styleLen, 128], dtype: .float16)

                k2PerStage.append(b.addConcat(values: [tkS, ukRot], axisConst: axis0, interleaveConst: noInterleave, outShape: [2, 8, 64, tb]))
                v2PerStage.append(b.addConcat(values: [tvS, uvTile], axisConst: axis0, interleaveConst: noInterleave, outShape: [2, 8, tb, 64]))
                sk2PerStage.append(b.addConcat(values: [skS, uskC], axisConst: axis0, interleaveConst: noInterleave, outShape: [2, 2, 128, styleLen]))
                sv2PerStage.append(b.addConcat(values: [svS, usvC], axisConst: axis0, interleaveConst: noInterleave, outShape: [2, 2, styleLen, 128]))
            }

            let shape2H512 = [2, 512, 1, lb]
            let shape2Lat = [2, 144, 1, lb]
            let shape1Lat = [1, 144, 1, lb]
            let splitBatch = b.addConstInt32Vec([1, 1])

            var xt = "noisy_latent"
            for step in 0..<totalODESteps {
                let x2 = b.addConcat(values: [xt, xt], axisConst: axis0, interleaveConst: noInterleave, outShape: shape2Lat)
                var h = b.addBinary("mul", lhs: b.addConv1x1(x: x2, linear: projIn.asCoreML(), outShape: shape2H512), rhs: lm, shape: shape2H512)

                for (i, st) in stages.enumerated() {
                    for blk in st.c0 {
                        h = addConvNeXtBlock(b, x: h, mask: lm, lastOneHot: lmLast, invMask: lmInv, refs: blk, batchSize: 2, seqLen: lb)
                    }
                    let tBias = b.addBlobConst(offset: timeBiases[step][i], shape: [1, 512, 1, 1], dtype: .float16)
                    h = b.addBinary("mul", lhs: b.addBinary("add", lhs: h, rhs: tBias, shape: shape2H512), rhs: lm, shape: shape2H512)
                    h = addConvNeXtBlock(b, x: h, mask: lm, lastOneHot: lmLast, invMask: lmInv, refs: st.c1, batchSize: 2, seqLen: lb)

                    // RoPE text cross-attention
                    let qProj = b.addTranspose(x: b.addReshape(x: b.addConv1x1(x: h, linear: st.tWQ.asCoreML(), outShape: shape2H512), shapeConst: b.addConstInt32Vec([2, 8, 64, lb]), outShape: [2, 8, 64, lb]), permConst: perm0132, outShape: [2, 8, lb, 64])
                    let qRoPE = b.addBinary("mul", lhs: addSupertonicRoPE(b, x: qProj, cos: "cos_q", sin: "sin_q", batchSize: 2, seqLen: lb), rhs: inv16, shape: [2, 8, lb, 64])
                    let scores = b.addBinary("add", lhs: b.addMatMul(x: qRoPE, y: k2PerStage[i], tx: false, ty: false, outShape: [2, 8, lb, tb]), rhs: "k_bias", shape: [2, 8, lb, tb])
                    let p = b.addBinary("mul", lhs: b.addSoftmax(x: scores, axisConst: b.addConstInt32Scalar(-1), shape: [2, 8, lb, tb]), rhs: lmQ, shape: [2, 8, lb, tb])
                    let attn = b.addMatMul(x: p, y: v2PerStage[i], tx: false, ty: false, outShape: [2, 8, lb, 64])
                    let attnFlat = b.addReshape(x: b.addTranspose(x: attn, permConst: perm0132, outShape: [2, 8, 64, lb]), shapeConst: b.addConstInt32Vec([2, 512, 1, lb]), outShape: shape2H512)
                    let tOut = b.addBinary("mul", lhs: b.addConv1x1(x: attnFlat, linear: st.tWO.asCoreML(), outShape: shape2H512), rhs: lm, shape: shape2H512)
                    h = b.addBinary("mul", lhs: b.addLayerNormNCHWFP16Safe(x: b.addBinary("add", lhs: h, rhs: tOut, shape: shape2H512), weightOffset: st.tNormW, biasOffset: st.tNormB, batchSize: 2, channels: 512, seqLen: lb), rhs: lm, shape: shape2H512)

                    h = addConvNeXtBlock(b, x: h, mask: lm, lastOneHot: lmLast, invMask: lmInv, refs: st.c2, batchSize: 2, seqLen: lb)

                    // Style cross-attention
                    let sOut = addStyleCrossAttnWithKV(b, x: h, kTanhT: sk2PerStage[i], v: sv2PerStage[i], qMask: lm, wq: st.sWQ, wo: st.sWO, batchSize: 2, seqLen: lb)
                    h = b.addBinary("mul", lhs: b.addLayerNormNCHWFP16Safe(x: b.addBinary("add", lhs: h, rhs: sOut, shape: shape2H512), weightOffset: st.sNormW, biasOffset: st.sNormB, batchSize: 2, channels: 512, seqLen: lb), rhs: lm, shape: shape2H512)
                }

                for blk in lastConvNeXt {
                    h = addConvNeXtBlock(b, x: h, mask: lm, lastOneHot: lmLast, invMask: lmInv, refs: blk, batchSize: 2, seqLen: lb)
                }
                let out2 = b.addBinary("mul", lhs: b.addConv1x1(x: h, linear: projOut.asCoreML(), outShape: shape2Lat), rhs: lm, shape: shape2Lat)
                let parts = b.addSplit(x: out2, axis: axis0, splitSizes: splitBatch, outputShapes: [shape1Lat, shape1Lat])
                let vCFG = b.addBinary("sub", lhs: b.addBinary("mul", lhs: parts[0], rhs: condScale, shape: shape1Lat), rhs: b.addBinary("mul", lhs: parts[1], rhs: uncondScale, shape: shape1Lat), shape: shape1Lat)
                xt = b.addBinary("mul", lhs: b.addBinary("add", lhs: xt, rhs: b.addBinary("mul", lhs: vCFG, rhs: dtConst, shape: shape1Lat), shape: shape1Lat), rhs: "latent_mask", shape: shape1Lat)
            }

            let outName = b.addIdentityRename(x: xt, targetName: "denoised_latent", shape: shape1Lat)
            b.outputs = [outName]

            return CoreMLMultiFunctionPackageWriter.FunctionSpec(
                name: bucket.name,
                inputs: [
                    ("noisy_latent", shape1Lat),
                    ("text_k_all", [4, 8, 64, tb]),
                    ("text_v_all", [4, 8, tb, 64]),
                    ("style_k_all", [4, 2, 128, styleLen]),
                    ("style_v_all", [4, 2, styleLen, 128]),
                    ("latent_mask", [1, 1, 1, lb]),
                    ("k_bias", [1, 1, 1, tb]),
                    ("cos_q", [1, 1, lb, 32]),
                    ("sin_q", [1, 1, lb, 32]),
                    ("cos_k", [1, 1, tb, 32]),
                    ("sin_k", [1, 1, tb, 32]),
                ],
                outputs: [("denoised_latent", shape1Lat)],
                builder: b
            )
        }

        let modelData = CoreMLMultiFunctionPackageWriter.encodeModel(
            description: "Skydive Supertonic 3 VectorEstimator ve_unroll8_fp16 (Pure ANE)",
            defaultFunctionName: "t128_l128",
            functions: specs
        )
        try modelData.write(to: dataDir.appendingPathComponent("model.mlmodel"), options: .atomic)
    }

    // MARK: Submodel 5 — Vocoder_v2 (folded BatchNorm, causal ConvNeXt)

    private static func buildVocoderPackage(reader: ONNXInitializerReader, packageURL: URL) throws {
        let (dataDir, weightsURL) = try CoreMLPackageInstaller.createMLPackageSkeleton(at: packageURL)
        let bw = try CoreMLBlobWriter(url: weightsURL)
        var finalized = false
        defer { if !finalized { bw.abort() } }

        let normScaleVal = try reader.requireFloat("tts.ttl.normalizer.scale", expectedShape: [])[0]
        let invNormScale = Float16(1.0 / Double(normScaleVal))
        let latentMeanOff = try bw.writeFP32AsFP16Blob(try reader.requireFloat("tts.ae.latent_mean", expectedShape: [1, 24, 1]))
        let latentStdOff = try bw.writeFP32AsFP16Blob(try reader.requireFloat("tts.ae.latent_std", expectedShape: [1, 24, 1]))

        let embedW = try bw.writeFP32AsFP16Blob(try reader.requireFloat("onnx::Conv_1441", expectedShape: [512, 24, 7]))
        let embedB = try bw.writeFP32AsFP16Blob(try reader.requireFloat("onnx::Conv_1442", expectedShape: [512]))

        let dils = [1, 2, 4, 1, 2, 4, 1, 1, 1, 1]
        let convnext = try (0..<10).map { i in
            try writeConvNeXt(
                reader: reader,
                prefix: "tts.ae.decoder.convnext.\(i)",
                dim: 512, hiddenDim: 2048, kernelSize: 7, dilation: dils[i],
                dwSuffix: ".dwconv.net", causal: true, into: bw
            )
        }

        let (h1FoldW, h1FoldB) = foldBatchNormIntoConv1D(
            bnWeight: try reader.requireFloat("tts.ae.decoder.final_norm.norm.weight", expectedShape: [512]),
            bnBias: try reader.requireFloat("tts.ae.decoder.final_norm.norm.bias", expectedShape: [512]),
            bnRunningMean: try reader.requireFloat("tts.ae.decoder.final_norm.norm.running_mean", expectedShape: [512]),
            bnRunningVar: try reader.requireFloat("tts.ae.decoder.final_norm.norm.running_var", expectedShape: [512]),
            convWeight: try reader.requireFloat("tts.ae.decoder.head.layer1.net.weight", expectedShape: [2048, 512, 3]),
            convBias: try reader.requireFloat("tts.ae.decoder.head.layer1.net.bias", expectedShape: [2048]),
            outChannels: 2048, inChannels: 512, kernelSize: 3, eps: 1e-5
        )
        let head1W = try bw.writeFP32AsFP16Blob(h1FoldW)
        let head1B = try bw.writeFP32AsFP16Blob(h1FoldB)
        let preluSlope = try reader.requireFloat("onnx::PRelu_1506", expectedShape: [1, 1])[0]
        let head2 = try writeLinear(
            try reader.requireFloat("tts.ae.decoder.head.layer2.weight", expectedShape: [512, 2048, 1]),
            bias: nil, outC: 512, inC: 2048, into: bw
        )

        try bw.finalize()
        finalized = true

        let specs = latBuckets.map { lb -> CoreMLMultiFunctionPackageWriter.FunctionSpec in
            let l6 = lb * 6
            let wavLen = l6 * 512
            let b = MILFunctionBuilder()
            b.addInput("latent", shape: [1, 144, 1, lb], dtype: .float16)

            let scaled = b.addBinary("mul", lhs: "latent", rhs: b.addConstFP16Scalar(invNormScale), shape: [1, 144, 1, lb])
            let unpacked = b.addReshape(x: scaled, shapeConst: b.addConstInt32Vec([1, 24, 6, lb]), outShape: [1, 24, 6, lb])
            let perm = b.addTranspose(x: unpacked, permConst: b.addConstInt32Vec([0, 1, 3, 2]), outShape: [1, 24, lb, 6])
            var x = b.addReshape(x: perm, shapeConst: b.addConstInt32Vec([1, 24, 1, l6]), outShape: [1, 24, 1, l6])
            let lStd = b.addBlobConst(offset: latentStdOff, shape: [1, 24, 1, 1], dtype: .float16)
            let lMean = b.addBlobConst(offset: latentMeanOff, shape: [1, 24, 1, 1], dtype: .float16)
            x = b.addBinary("add", lhs: b.addBinary("mul", lhs: x, rhs: lStd, shape: [1, 24, 1, l6]), rhs: lMean, shape: [1, 24, 1, l6])

            x = b.addReplicatePadW(x: x, shape: [1, 24, 1, l6], padLeft: 6, padRight: 0)
            x = b.addConv2D(
                x: x, weight: .fp16(offset: embedW), biasOffset: embedB,
                outC: 512, inCPerGroup: 24, kH: 1, kW: 7,
                strideH: 1, strideW: 1, padType: "valid", pad: [0, 0, 0, 0],
                groups: 1, outShape: [1, 512, 1, l6]
            )

            for blk in convnext {
                x = addConvNeXtBlock(b, x: x, mask: nil, refs: blk, batchSize: 1, seqLen: l6)
            }

            x = b.addReplicatePadW(x: x, shape: [1, 512, 1, l6], padLeft: 2, padRight: 0)
            x = b.addConv2D(
                x: x, weight: .fp16(offset: head1W), biasOffset: head1B,
                outC: 2048, inCPerGroup: 512, kH: 1, kW: 3,
                strideH: 1, strideW: 1, padType: "valid", pad: [0, 0, 0, 0],
                groups: 1, outShape: [1, 2048, 1, l6]
            )
            x = b.addLeakyRelu(x: x, alpha: preluSlope, shape: [1, 2048, 1, l6])
            x = b.addConv1x1(x: x, linear: head2.asCoreML(), outShape: [1, 512, 1, l6])
            let sqz = b.addSqueeze(x: x, axesConst: b.addConstInt32Vec([2]), outShape: [1, 512, l6])
            let tr = b.addTranspose(x: sqz, permConst: b.addConstInt32Vec([0, 2, 1]), outShape: [1, l6, 512])
            let wav = b.addReshape(x: tr, shapeConst: b.addConstInt32Vec([1, wavLen]), outShape: [1, wavLen])
            let outName = b.addIdentityRename(x: wav, targetName: "wav", shape: [1, wavLen])
            b.outputs = [outName]

            return CoreMLMultiFunctionPackageWriter.FunctionSpec(
                name: "l\(lb)",
                inputs: [("latent", [1, 144, 1, lb])],
                outputs: [("wav", [1, wavLen])],
                builder: b
            )
        }

        let modelData = CoreMLMultiFunctionPackageWriter.encodeModel(
            description: "Skydive Supertonic 3 Vocoder_v2 (Pure ANE)",
            defaultFunctionName: "l128",
            functions: specs
        )
        try modelData.write(to: dataDir.appendingPathComponent("model.mlmodel"), options: .atomic)
    }
}
