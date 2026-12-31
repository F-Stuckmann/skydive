import CoreML
import Foundation

// MARK: - Shared CoreML V2 Weight & MIL Graph Writer Infrastructure
//
// Canonical zero-Python, low-RAM streaming safetensors -> CoreML MLProgram (.mlpackage -> .mlmodelc)
// builder shared by `WhisperSafetensorsToCoreMLV2Converter` and `Cohere2NanoSafetensorsToCoreMLV2Converter`.

internal enum CoreMLWeightBlobRef {
    case fp16(offset: UInt64)
    case int8PerChannel(dataOffset: UInt64, scaleOffset: UInt64)
}

internal struct CoreMLLinearBlobRefs {
    let weight: CoreMLWeightBlobRef
    let biasOffset: UInt64?
    let outC: Int
    let inC: Int
}

internal enum CoreMLConversionError: Error, LocalizedError, Sendable, Equatable {
    case invalidLayout(String)
    case invalidHeader(String)
    case missingTensor(String)
    case unexpectedDType(tensor: String, actual: String)
    case unexpectedShape(tensor: String, expected: [Int], actual: [Int])
    case invalidOffsets(tensor: String)
    case compilationFailed(model: String, detail: String)
    case cancelled

    var errorDescription: String? {
        switch self {
        case .invalidLayout(let detail):
            return "Invalid model layout: \(detail)"
        case .invalidHeader(let detail):
            return "Invalid safetensors header: \(detail)"
        case .missingTensor(let name):
            return "Missing required tensor: \(name)"
        case .unexpectedDType(let tensor, let actual):
            return "Unsupported dtype '\(actual)' for tensor '\(tensor)' (expected F16, BF16, or F32)"
        case .unexpectedShape(let tensor, let expected, let actual):
            return "Unexpected shape for '\(tensor)': expected \(expected), got \(actual)"
        case .invalidOffsets(let tensor):
            return "Invalid byte offsets for tensor '\(tensor)'"
        case .compilationFailed(let model, let detail):
            return "Failed to compile \(model) with CoreML: \(detail)"
        case .cancelled:
            return "CoreML conversion was cancelled"
        }
    }
}

// MARK: - Package Skeleton & Compilation

internal enum CoreMLPackageInstaller {
    static func createMLPackageSkeleton(at packageURL: URL) throws -> (dataDir: URL, weightsURL: URL) {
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

    static func compileAndInstallMLModel(
        packageURL: URL,
        modelName: String,
        destinationDirectory: URL
    ) throws {
        let compiledTempURL: URL
        do {
            compiledTempURL = try MLModel.compileModel(at: packageURL)
        } catch {
            throw CoreMLConversionError.compilationFailed(model: modelName, detail: error.localizedDescription)
        }
        let fm = FileManager.default
        defer { try? fm.removeItem(at: compiledTempURL) }

        let dstURL = destinationDirectory.appendingPathComponent("\(modelName).mlmodelc", isDirectory: true)
        if fm.fileExists(atPath: dstURL.path) {
            try fm.removeItem(at: dstURL)
        }
        try fm.moveItem(at: compiledTempURL, to: dstURL)
    }
}

// MARK: - Weight Quantization & Streaming Helpers

internal enum CoreMLWeightWriter {
    static let rowsPerQuantChunk = 512

    static func writeConv1dWeight(
        reader: SafetensorsReader,
        meta: SafetensorsTensorMeta,
        isMLXLayout: Bool,
        outC: Int,
        inC: Int,
        kernelSize: Int,
        threshold: Int,
        into blobWriter: CoreMLBlobWriter
    ) throws -> CoreMLWeightBlobRef {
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

    static func writeFloatMatrixWeight(
        _ matrix: [Float],
        outC: Int,
        inC: Int,
        quantize: Bool,
        into blobWriter: CoreMLBlobWriter
    ) throws -> CoreMLWeightBlobRef {
        precondition(matrix.count == outC * inC)
        if !quantize {
            let fp16 = matrix.map { Float16($0).bitPattern }
            let off = try blobWriter.writeFP16Blob(bitPatterns: fp16)
            return .fp16(offset: off)
        }
        let dataOff = try blobWriter.beginBlob(dataType: .int8, sizeInBytes: UInt64(outC * inC))
        var scales = [UInt16]()
        scales.reserveCapacity(outC)
        var qBuf = [Int8](repeating: 0, count: inC)
        for r in 0..<outC {
            let rowStart = r * inC
            var maxAbs: Float = 0
            for c in 0..<inC {
                let a = abs(matrix[rowStart + c])
                if a > maxAbs { maxAbs = a }
            }
            var scaleF16 = Float16(max(maxAbs / 127.0, 1e-7))
            if !scaleF16.isFinite || scaleF16 == 0 {
                scaleF16 = Float16(1e-5)
            }
            let invScale = 1.0 / Float(scaleF16)
            scales.append(scaleF16.bitPattern)
            for c in 0..<inC {
                qBuf[c] = quantizeInt8(matrix[rowStart + c] * invScale)
            }
            try qBuf.withUnsafeBytes { try blobWriter.append($0) }
        }
        try blobWriter.endBlob()
        let scaleOff = try blobWriter.writeFP16Blob(bitPatterns: scales)
        return .int8PerChannel(dataOffset: dataOff, scaleOffset: scaleOff)
    }

    static func writeMatrixWeight(
        reader: SafetensorsReader,
        meta: SafetensorsTensorMeta,
        outC: Int,
        inC: Int,
        threshold: Int,
        into blobWriter: CoreMLBlobWriter
    ) throws -> CoreMLWeightBlobRef {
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

    static func writeFusedLinear(
        reader: SafetensorsReader,
        matrices: [(weight: SafetensorsTensorMeta, bias: SafetensorsTensorMeta?)],
        inC: Int,
        partOutC: Int,
        threshold: Int,
        into blobWriter: CoreMLBlobWriter,
        includeZeroBiasWhenMissing: Bool = true
    ) throws -> CoreMLLinearBlobRefs {
        let totalOutC = partOutC * matrices.count
        let totalElements = totalOutC * inC
        let weightRef: CoreMLWeightBlobRef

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

        let hasAnyBias = matrices.contains(where: { $0.bias != nil })
        var biasOffset: UInt64? = nil
        if hasAnyBias || includeZeroBiasWhenMissing {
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
            biasOffset = bOff
        }

        return CoreMLLinearBlobRefs(weight: weightRef, biasOffset: biasOffset, outC: totalOutC, inC: inC)
    }

    static func streamFP16Rows(
        reader: SafetensorsReader,
        meta: SafetensorsTensorMeta,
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

    static func streamQuantizedInt8Rows(
        reader: SafetensorsReader,
        meta: SafetensorsTensorMeta,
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
    static func computePerChannelScale(_ values: [Float]) -> (Float16, Float) {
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
    static func quantizeInt8(_ scaled: Float) -> Int8 {
        if !scaled.isFinite { return 0 }
        let rounded = Int(scaled.rounded(.toNearestOrEven))
        return Int8(max(-127, min(127, rounded)))
    }
}

// MARK: - Safetensors Streaming Reader

internal struct SafetensorsTensorMeta {
    let name: String
    let dtype: String
    let shape: [Int]
    let absStart: UInt64
    let absEnd: UInt64

    var elementCount: Int { shape.reduce(1, *) }

    var elementByteSize: Int {
        switch dtype {
        case "F16", "BF16", "I16", "U16": return 2
        case "F32", "I32", "U32": return 4
        case "F64", "I64", "U64": return 8
        case "I8", "U8", "BOOL": return 1
        default: return 0
        }
    }

    var isSupportedFloatDType: Bool {
        dtype == "F16" || dtype == "BF16" || dtype == "F32"
    }

    func validateShape(_ expected: [Int]) throws {
        guard shape == expected else {
            throw CoreMLConversionError.unexpectedShape(tensor: name, expected: expected, actual: shape)
        }
    }
}

internal final class SafetensorsReader {
    private static let copyChunkBytes = 4 * 1024 * 1024

    private let handle: FileHandle
    private let tensors: [String: SafetensorsTensorMeta]

    init(url: URL) throws {
        let resolvedURL = url.resolvingSymlinksInPath()
        let attrs = try FileManager.default.attributesOfItem(atPath: resolvedURL.path)
        let fileSize = (attrs[.size] as? NSNumber)?.uint64Value ?? 0
        guard fileSize >= 8 else {
            throw CoreMLConversionError.invalidHeader("File smaller than 8-byte safetensors header length")
        }
        let handle = try FileHandle(forReadingFrom: resolvedURL)
        do {
            guard let lenData = try handle.read(upToCount: 8), lenData.count == 8 else {
                throw CoreMLConversionError.invalidHeader("Could not read 8-byte header length")
            }
            let headerLen = lenData.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 0, as: UInt64.self).littleEndian }
            let (dataOffset, overflow) = headerLen.addingReportingOverflow(8)
            guard !overflow, headerLen > 0, dataOffset <= fileSize else {
                throw CoreMLConversionError.invalidHeader("Header length \(headerLen) exceeds file size \(fileSize)")
            }
            guard let headerData = try handle.read(upToCount: Int(headerLen)), headerData.count == Int(headerLen) else {
                throw CoreMLConversionError.invalidHeader("Truncated safetensors JSON header")
            }
            guard let jsonObj = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
                throw CoreMLConversionError.invalidHeader("Safetensors header must be a JSON object")
            }

            var map: [String: SafetensorsTensorMeta] = [:]
            for (name, rawVal) in jsonObj where name != "__metadata__" {
                guard let entry = rawVal as? [String: Any],
                      let dtype = entry["dtype"] as? String,
                      let shape = entry["shape"] as? [Int],
                      let offsets = entry["data_offsets"] as? [NSNumber],
                      offsets.count == 2
                else {
                    throw CoreMLConversionError.invalidHeader("Malformed tensor metadata for '\(name)'")
                }
                let isFloat = (dtype == "F16" || dtype == "BF16" || dtype == "F32")
                let elemSize: UInt64
                switch dtype {
                case "F16", "BF16", "I16", "U16": elemSize = 2
                case "F32", "I32", "U32": elemSize = 4
                case "F64", "I64", "U64": elemSize = 8
                case "I8", "U8", "BOOL": elemSize = 1
                default:
                    throw CoreMLConversionError.unexpectedDType(tensor: name, actual: dtype)
                }
                let relStart = offsets[0].int64Value
                let relEnd = offsets[1].int64Value
                guard relStart >= 0, relEnd >= relStart else {
                    throw CoreMLConversionError.invalidOffsets(tensor: name)
                }
                let (absStart, ov1) = dataOffset.addingReportingOverflow(UInt64(relStart))
                let (absEnd, ov2) = dataOffset.addingReportingOverflow(UInt64(relEnd))
                guard !ov1, !ov2, absEnd <= fileSize else {
                    throw CoreMLConversionError.invalidOffsets(tensor: name)
                }
                let elemCount = shape.reduce(UInt64(1)) { $0 &* UInt64(max(0, $1)) }
                guard !shape.contains(where: { $0 < 0 }), absEnd - absStart == elemCount * elemSize else {
                    throw CoreMLConversionError.invalidOffsets(tensor: name)
                }
                if isFloat {
                    map[name] = SafetensorsTensorMeta(name: name, dtype: dtype, shape: shape, absStart: absStart, absEnd: absEnd)
                }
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

    func find(_ name: String) -> SafetensorsTensorMeta? {
        tensors[name]
    }

    func require(_ candidates: [String], expectedShape: [Int]) throws -> SafetensorsTensorMeta {
        for name in candidates {
            if let m = tensors[name] {
                try m.validateShape(expectedShape)
                return m
            }
        }
        throw CoreMLConversionError.missingTensor(candidates.joined(separator: " | "))
    }

    func requireConv1dWeight(
        _ candidates: [String],
        outChannels: Int,
        inChannels: Int,
        kernelSize: Int
    ) throws -> (meta: SafetensorsTensorMeta, isMLXLayout: Bool) {
        let hfShape = [outChannels, inChannels, kernelSize]
        let mlxShape = [outChannels, kernelSize, inChannels]
        for name in candidates {
            if let m = tensors[name] {
                if m.shape == hfShape { return (m, false) }
                if m.shape == mlxShape { return (m, true) }
                throw CoreMLConversionError.unexpectedShape(tensor: name, expected: hfShape, actual: m.shape)
            }
        }
        throw CoreMLConversionError.missingTensor(candidates.joined(separator: " | "))
    }

    func readFloats(meta: SafetensorsTensorMeta, elementOffset: Int, count: Int, into dst: inout [Float]) throws {
        let byteSize = meta.elementByteSize
        let start = meta.absStart + UInt64(elementOffset * byteSize)
        let readLen = count * byteSize
        try handle.seek(toOffset: start)
        guard let data = try handle.read(upToCount: readLen), data.count == readLen else {
            throw CoreMLConversionError.invalidOffsets(tensor: meta.name)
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

    func readAllAsFloat(meta: SafetensorsTensorMeta) throws -> [Float] {
        var buf = [Float](repeating: 0, count: meta.elementCount)
        try readFloats(meta: meta, elementOffset: 0, count: meta.elementCount, into: &buf)
        return buf
    }

    func writeVectorAsFP16Blob(meta: SafetensorsTensorMeta, into blobWriter: CoreMLBlobWriter) throws -> UInt64 {
        let vals = try readAllAsFloat(meta: meta)
        return try blobWriter.writeFP16Blob(bitPatterns: vals.map { Float16($0).bitPattern })
    }

    func exportAsFP16Binary(meta: SafetensorsTensorMeta, to destinationURL: URL) throws {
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
                let take = min(Self.copyChunkBytes, remaining)
                guard let chunk = try handle.read(upToCount: take), chunk.count == take else {
                    throw CoreMLConversionError.invalidOffsets(tensor: meta.name)
                }
                try outHandle.write(contentsOf: chunk)
                remaining -= take
            }
        } else {
            let totalElems = meta.elementCount
            let elemsPerChunk = max(1, Self.copyChunkBytes / 4)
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

internal final class CoreMLBlobWriter {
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

    func writeFP32AsFP16Blob(_ values: [Float]) throws -> UInt64 {
        let fp16 = values.map { Float16($0).bitPattern }
        return try writeFP16Blob(bitPatterns: fp16)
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

internal enum MILDataType: Int32 {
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

internal final class MILFunctionBuilder {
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
            op.writeMessage(field: 3, CoreMLProtoHelpers.encodeNamedValueType(name: outName, shape: outShape, dtype: outDType, isState: false))
        }
        let attrName = explicitName ?? outputs.first?.0 ?? fresh("op")
        op.writeMapEntry(field: 5, key: "name", value: CoreMLProtoHelpers.encodeStringValue(attrName))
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
        let val = CoreMLProtoHelpers.encodeTensorValue(shape: [], dtype: .int32, tensorValue: tv.data)
        appendOp(type: "const", outputs: [(name, [], .int32)], attributes: [("val", val)])
        return name
    }

    func addConstInt32Vec(_ values: [Int]) -> String {
        let name = fresh("civ")
        var ri = ProtoEncoder()
        ri.writePackedInt32(field: 1, values: values.map { Int32($0) })
        var tv = ProtoEncoder()
        tv.writeMessage(field: 2, ri)
        let val = CoreMLProtoHelpers.encodeTensorValue(shape: [values.count], dtype: .int32, tensorValue: tv.data)
        appendOp(type: "const", outputs: [(name, [values.count], .int32)], attributes: [("val", val)])
        return name
    }

    func addConstBoolScalar(_ value: Bool) -> String {
        let name = fresh("cb")
        var rb = ProtoEncoder()
        rb.writePackedBools(field: 1, values: [value])
        var tv = ProtoEncoder()
        tv.writeMessage(field: 3, rb)
        let val = CoreMLProtoHelpers.encodeTensorValue(shape: [], dtype: .bool, tensorValue: tv.data)
        appendOp(type: "const", outputs: [(name, [], .bool)], attributes: [("val", val)])
        return name
    }

    func addConstBoolVec(_ values: [Bool]) -> String {
        let name = fresh("cbv")
        var rb = ProtoEncoder()
        rb.writePackedBools(field: 1, values: values)
        var tv = ProtoEncoder()
        tv.writeMessage(field: 3, rb)
        let val = CoreMLProtoHelpers.encodeTensorValue(shape: [values.count], dtype: .bool, tensorValue: tv.data)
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
        let val = CoreMLProtoHelpers.encodeTensorValue(shape: [], dtype: .float16, tensorValue: tv.data)
        appendOp(type: "const", outputs: [(name, [], .float16)], attributes: [("val", val)])
        return name
    }

    func addConstFP32Scalar(_ value: Float) -> String {
        let name = fresh("cf32")
        var rf = ProtoEncoder()
        rf.writePackedFloats(field: 1, values: [value])
        var tv = ProtoEncoder()
        tv.writeMessage(field: 1, rf)
        let val = CoreMLProtoHelpers.encodeTensorValue(shape: [], dtype: .float32, tensorValue: tv.data)
        appendOp(type: "const", outputs: [(name, [], .float32)], attributes: [("val", val)])
        return name
    }

    func addConstStringScalar(_ value: String) -> String {
        let name = fresh("cs")
        let val = CoreMLProtoHelpers.encodeStringValue(value)
        appendOp(type: "const", outputs: [(name, [], .string)], attributes: [("val", val)])
        return name
    }

    func addBlobConst(offset: UInt64, shape: [Int], dtype: MILDataType) -> String {
        let name = fresh("w")
        let val = CoreMLProtoHelpers.encodeBlobValue(offset: offset, shape: shape, dtype: dtype)
        appendOp(type: "const", outputs: [(name, shape, dtype)], attributes: [("val", val)])
        return name
    }

    func addDequantizedWeight(dataOffset: UInt64, scaleOffset: UInt64, shape: [Int]) -> String {
        let name = fresh("wq")
        let dataVal = CoreMLProtoHelpers.encodeBlobValue(offset: dataOffset, shape: shape, dtype: .int8)
        let scaleVal = CoreMLProtoHelpers.encodeBlobValue(offset: scaleOffset, shape: [shape[0], 1, 1, 1], dtype: .float16)
        appendOp(
            type: "constexpr_blockwise_shift_scale",
            inputs: [("data", .value(dataVal)), ("scale", .value(scaleVal))],
            outputs: [(name, shape, .float16)]
        )
        return name
    }

    func addConv(
        x: String,
        weight: CoreMLWeightBlobRef,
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
        addConv2D(
            x: x,
            weight: weight,
            biasOffset: biasOffset,
            outC: outC,
            inCPerGroup: inC,
            kH: kH,
            kW: kW,
            strideH: 1,
            strideW: strideW,
            padType: padType,
            pad: pad,
            groups: 1,
            outShape: outShape
        )
    }

    func addConv2D(
        x: String,
        weight: CoreMLWeightBlobRef,
        biasOffset: UInt64?,
        outC: Int,
        inCPerGroup: Int,
        kH: Int,
        kW: Int,
        strideH: Int,
        strideW: Int,
        padType: String,
        pad: [Int],
        groups: Int,
        outShape: [Int],
        dilationH: Int = 1,
        dilationW: Int = 1
    ) -> String {
        let wShape = [outC, inCPerGroup, kH, kW]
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
            ("strides", .name(addConstInt32Vec([strideH, strideW]))),
            ("pad_type", .name(addConstStringScalar(padType))),
            ("pad", .name(addConstInt32Vec(pad))),
            ("dilations", .name(addConstInt32Vec([dilationH, dilationW]))),
            ("groups", .name(addConstInt32Scalar(groups))),
        ]
        if let biasOffset {
            let bName = addBlobConst(offset: biasOffset, shape: [outC], dtype: .float16)
            args.append(("bias", .name(bName)))
        }
        let outName = fresh("conv")
        appendOp(type: "conv", inputs: args, outputs: [(outName, outShape, .float16)])
        return outName
    }

    func addConv1x1(x: String, linear: CoreMLLinearBlobRefs, outShape: [Int]) -> String {
        addConv2D(
            x: x,
            weight: linear.weight,
            biasOffset: linear.biasOffset,
            outC: linear.outC,
            inCPerGroup: linear.inC,
            kH: 1,
            kW: 1,
            strideH: 1,
            strideW: 1,
            padType: "valid",
            pad: [0, 0, 0, 0],
            groups: 1,
            outShape: outShape
        )
    }

    func addBinary(_ opType: String, lhs: String, rhs: String, shape: [Int]) -> String {
        let out = fresh(opType)
        appendOp(type: opType, inputs: [("x", .name(lhs)), ("y", .name(rhs))], outputs: [(out, shape, .float16)])
        return out
    }

    func addMaximum(lhs: String, rhs: String, shape: [Int]) -> String {
        addBinary("maximum", lhs: lhs, rhs: rhs, shape: shape)
    }

    func addRealDiv(lhs: String, rhs: String, shape: [Int]) -> String {
        addBinary("real_div", lhs: lhs, rhs: rhs, shape: shape)
    }

    func addUnary(_ opType: String, x: String, shape: [Int]) -> String {
        let out = fresh(opType)
        appendOp(type: opType, inputs: [("x", .name(x))], outputs: [(out, shape, .float16)])
        return out
    }

    func addSilu(x: String, shape: [Int]) -> String {
        addUnary("silu", x: x, shape: shape)
    }

    func addSigmoid(x: String, shape: [Int]) -> String {
        addUnary("sigmoid", x: x, shape: shape)
    }

    func addAbs(x: String, shape: [Int]) -> String {
        addUnary("abs", x: x, shape: shape)
    }

    func addRelu(x: String, shape: [Int]) -> String {
        addUnary("relu", x: x, shape: shape)
    }

    func addTanh(x: String, shape: [Int]) -> String {
        addUnary("tanh", x: x, shape: shape)
    }

    func addExp(x: String, shape: [Int]) -> String {
        addUnary("exp", x: x, shape: shape)
    }

    func addLeakyRelu(x: String, alpha: Float, shape: [Int]) -> String {
        let out = fresh("lrelu")
        appendOp(
            type: "leaky_relu",
            inputs: [
                ("x", .name(x)),
                ("alpha", .name(addConstFP32Scalar(alpha))),
            ],
            outputs: [(out, shape, .float16)]
        )
        return out
    }

    func addPadConstantZero(x: String, pad: [Int], outShape: [Int]) -> String {
        let out = fresh("pad")
        appendOp(
            type: "pad",
            inputs: [
                ("x", .name(x)),
                ("pad", .name(addConstInt32Vec(pad))),
                ("mode", .name(addConstStringScalar("constant"))),
                ("constant_val", .name(addConstFP16Scalar(Float16(0.0)))),
            ],
            outputs: [(out, outShape, .float16)]
        )
        return out
    }

    func addTile(x: String, reps: [Int], outShape: [Int]) -> String {
        let out = fresh("tile")
        appendOp(
            type: "tile",
            inputs: [
                ("x", .name(x)),
                ("reps", .name(addConstInt32Vec(reps))),
            ],
            outputs: [(out, outShape, .float16)]
        )
        return out
    }

    /// ANE-native replicate padding along W (axis 3) of 4D NCHW `[B, C, H, W]` using slice/tile/concat.
    func addReplicatePadW(x: String, shape: [Int], padLeft: Int, padRight: Int) -> String {
        if padLeft <= 0 && padRight <= 0 {
            return x
        }
        let b = shape[0]
        let c = shape[1]
        let h = shape[2]
        let w = shape[3]
        var parts: [String] = []
        let maskKeepAll = addConstBoolVec([true, true, true, false])

        if padLeft > 0 {
            let leftEl = addSliceByIndex(
                x: x,
                beginConst: addConstInt32Vec([0, 0, 0, 0]),
                endConst: addConstInt32Vec([b, c, h, 1]),
                beginMaskConst: maskKeepAll,
                endMaskConst: maskKeepAll,
                outShape: [b, c, h, 1]
            )
            if padLeft <= 4 {
                parts.append(contentsOf: Array(repeating: leftEl, count: padLeft))
            } else {
                parts.append(addTile(x: leftEl, reps: [1, 1, 1, padLeft], outShape: [b, c, h, padLeft]))
            }
        }

        parts.append(x)

        if padRight > 0 {
            let rightEl = addSliceByIndex(
                x: x,
                beginConst: addConstInt32Vec([0, 0, 0, w - 1]),
                endConst: addConstInt32Vec([b, c, h, w]),
                beginMaskConst: maskKeepAll,
                endMaskConst: maskKeepAll,
                outShape: [b, c, h, 1]
            )
            if padRight <= 4 {
                parts.append(contentsOf: Array(repeating: rightEl, count: padRight))
            } else {
                parts.append(addTile(x: rightEl, reps: [1, 1, 1, padRight], outShape: [b, c, h, padRight]))
            }
        }

        return addConcat(
            values: parts,
            axisConst: addConstInt32Scalar(3),
            interleaveConst: addConstBoolScalar(false),
            outShape: [b, c, h, w + padLeft + padRight]
        )
    }

    /// Scale-invariant amax FP16-safe LayerNorm over channel axis 1 of `[B, C, 1, T]`,
    /// matching `LayerNormNCHW(fp16_safe=True)` in `scripts/build_supertonic3_ane.py`.
    func addLayerNormNCHWFP16Safe(
        x: String,
        weightOffset: UInt64,
        biasOffset: UInt64,
        batchSize: Int,
        channels: Int,
        seqLen: Int,
        eps: Float16 = Float16(1e-6),
        minAmax: Float16 = Float16(1e-4)
    ) -> String {
        let shape = [batchSize, channels, 1, seqLen]
        let reducedShape = [batchSize, 1, 1, seqLen]
        let axes = addConstInt32Vec([1])
        let keepDims = addConstBoolScalar(true)
        let mean = addReduceMean(x: x, axesConst: axes, keepDimsConst: keepDims, outShape: reducedShape)
        let d = addBinary("sub", lhs: x, rhs: mean, shape: shape)
        let maxAbs = addReduceMax(x: addAbs(x: d, shape: shape), axesConst: axes, keepDimsConst: keepDims, outShape: reducedShape)
        let amax = addMaximum(lhs: maxAbs, rhs: addConstFP16Scalar(minAmax), shape: reducedShape)
        let ds = addRealDiv(lhs: d, rhs: amax, shape: shape)
        let sq = addBinary("mul", lhs: ds, rhs: ds, shape: shape)
        let varS = addReduceMean(x: sq, axesConst: axes, keepDimsConst: keepDims, outShape: reducedShape)
        let varEps = addBinary("add", lhs: varS, rhs: addConstFP16Scalar(eps), shape: reducedShape)
        let rstd = fresh("ln_rstd")
        appendOp(
            type: "rsqrt",
            inputs: [("x", .name(varEps)), ("epsilon", .name(addConstFP32Scalar(1e-12)))],
            outputs: [(rstd, reducedShape, .float16)]
        )
        let norm = addBinary("mul", lhs: ds, rhs: rstd, shape: shape)
        let w = addBlobConst(offset: weightOffset, shape: [1, channels, 1, 1], dtype: .float16)
        let b = addBlobConst(offset: biasOffset, shape: [1, channels, 1, 1], dtype: .float16)
        let scaled = addBinary("mul", lhs: norm, rhs: w, shape: shape)
        return addBinary("add", lhs: scaled, rhs: b, shape: shape)
    }

    func addGelu(x: String, shape: [Int]) -> String {
        let mode = addConstStringScalar("EXACT")
        let out = fresh("gelu")
        appendOp(type: "gelu", inputs: [("x", .name(x)), ("mode", .name(mode))], outputs: [(out, shape, .float16)])
        return out
    }

    func addReduceMax(x: String, axesConst: String, keepDimsConst: String, outShape: [Int]) -> String {
        let out = fresh("rmax")
        appendOp(type: "reduce_max", inputs: [("x", .name(x)), ("axes", .name(axesConst)), ("keep_dims", .name(keepDimsConst))], outputs: [(out, outShape, .float16)])
        return out
    }

    func addReduceMean(x: String, axesConst: String, keepDimsConst: String, outShape: [Int]) -> String {
        let out = fresh("rmean")
        appendOp(type: "reduce_mean", inputs: [("x", .name(x)), ("axes", .name(axesConst)), ("keep_dims", .name(keepDimsConst))], outputs: [(out, outShape, .float16)])
        return out
    }

    func addClip(x: String, alpha: Float16, beta: Float16, shape: [Int]) -> String {
        let out = fresh("clip")
        appendOp(
            type: "clip",
            inputs: [
                ("x", .name(x)),
                ("alpha", .name(addConstFP16Scalar(alpha))),
                ("beta", .name(addConstFP16Scalar(beta))),
            ],
            outputs: [(out, shape, .float16)]
        )
        return out
    }

    /// Scale-invariant FP16-safe RMSNorm matching `build_cohere2_nano_ane.py` identically.
    /// Prevents both FP16 overflow (encoder activations ~800+) and underflow (`eps=2.44e-10`).
    func addRMSNorm(
        x: String,
        weightOffset: UInt64,
        axis: Int,
        shape: [Int],
        reducedShape: [Int],
        weightShape: [Int],
        eps: Float16 = Float16(1e-6),
        minAmax: Float16 = Float16(1e-4)
    ) -> String {
        let axes = addConstInt32Vec([axis])
        let keepDims = addConstBoolScalar(true)
        let absX = addAbs(x: x, shape: shape)
        let maxAbs = addReduceMax(x: absX, axesConst: axes, keepDimsConst: keepDims, outShape: reducedShape)
        let amax = addClip(x: maxAbs, alpha: minAmax, beta: Float16.infinity, shape: reducedShape)
        let xs = addRealDiv(lhs: x, rhs: amax, shape: shape)
        let sq = addBinary("mul", lhs: xs, rhs: xs, shape: shape)
        let meanSq = addReduceMean(x: sq, axesConst: axes, keepDimsConst: keepDims, outShape: reducedShape)
        let varEps = addBinary("add", lhs: meanSq, rhs: addConstFP16Scalar(eps), shape: reducedShape)
        let invStd = fresh("rms_rstd")
        appendOp(type: "rsqrt", inputs: [("x", .name(varEps)), ("epsilon", .name(addConstFP32Scalar(1e-12)))], outputs: [(invStd, reducedShape, .float16)])
        let norm = addBinary("mul", lhs: xs, rhs: invStd, shape: shape)
        let wConst = addBlobConst(offset: weightOffset, shape: weightShape, dtype: .float16)
        return addBinary("mul", lhs: norm, rhs: wConst, shape: shape)
    }

    func addRotateHalf(x: String, shape: [Int], axis: Int) -> String {
        let resolvedAxis = axis < 0 ? (shape.count + axis) : axis
        let half = shape[resolvedAxis] / 2
        var halfShape = shape
        halfShape[resolvedAxis] = half
        let parts = addSplit(
            x: x,
            axis: addConstInt32Scalar(axis),
            splitSizes: addConstInt32Vec([half, half]),
            outputShapes: [halfShape, halfShape]
        )
        let negSecond = addBinary("mul", lhs: parts[1], rhs: addConstFP16Scalar(Float16(-1.0)), shape: halfShape)
        return addConcat(
            values: [negSecond, parts[0]],
            axisConst: addConstInt32Scalar(axis),
            interleaveConst: addConstBoolScalar(false),
            outShape: shape
        )
    }

    func addGQAExpand(
        x: String,
        batchSize: Int,
        kvHeads: Int,
        groupsPerKV: Int,
        seqLen: Int,
        headDim: Int
    ) -> String {
        let expanded = addExpandDims(
            x: x,
            axesConst: addConstInt32Vec([2]),
            outShape: [batchSize, kvHeads, 1, seqLen, headDim]
        )
        let repeated = addConcat(
            values: Array(repeating: expanded, count: groupsPerKV),
            axisConst: addConstInt32Scalar(2),
            interleaveConst: addConstBoolScalar(false),
            outShape: [batchSize, kvHeads, groupsPerKV, seqLen, headDim]
        )
        return addReshape(
            x: repeated,
            shapeConst: addConstInt32Vec([batchSize, kvHeads * groupsPerKV, seqLen, headDim]),
            outShape: [batchSize, kvHeads * groupsPerKV, seqLen, headDim]
        )
    }

    func addLayerNormNCHW(x: String, gammaOffset: UInt64, betaOffset: UInt64, dModel: Int, seqLen: Int) -> String {
        let xShape = [1, dModel, 1, seqLen]
        let rShape = [1, 1, 1, seqLen]
        let axes = addConstInt32Vec([1])
        let keepDims = addConstBoolScalar(true)
        let scaleDown = addConstFP16Scalar(Float16(0.125))
        let epsScaled = addConstFP16Scalar(Float16(1e-5 * 0.015625))
        let rsqrtEps = addConstFP32Scalar(1e-12)

        let mean = addReduceMean(x: x, axesConst: axes, keepDimsConst: keepDims, outShape: rShape)
        let diff = addBinary("sub", lhs: x, rhs: mean, shape: xShape)
        let scaled = addBinary("mul", lhs: diff, rhs: scaleDown, shape: xShape)
        let sq = addBinary("mul", lhs: scaled, rhs: scaled, shape: xShape)
        let variance = addReduceMean(x: sq, axesConst: axes, keepDimsConst: keepDims, outShape: rShape)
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
            fn.writeMessage(field: 1, CoreMLProtoHelpers.encodeNamedValueType(name: inp.name, shape: inp.shape, dtype: inp.dtype, isState: inp.isState))
        }
        fn.writeString(field: 2, value: "CoreML8")
        fn.writeMapEntry(field: 3, key: "CoreML8", value: block.data)
        return fn.data
    }
}

// MARK: - Protobuf Helpers

internal enum CoreMLProtoHelpers {
    static func encodeMetadata(description: String) -> Data {
        var meta = ProtoEncoder()
        meta.writeString(field: 1, value: description)
        meta.writeString(field: 2, value: "2.0")
        meta.writeString(field: 3, value: "Skydive")
        return meta.data
    }

    static func encodeFeatureDesc(name: String, shape: [Int], isState: Bool) -> Data {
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

    static func encodeNamedValueType(name: String, shape: [Int], dtype: MILDataType, isState: Bool) -> Data {
        var nvt = ProtoEncoder()
        nvt.writeString(field: 1, value: name)
        nvt.writeMessageData(field: 2, encodeValueType(shape: shape, dtype: dtype, isState: isState))
        return nvt.data
    }

    static func encodeValueType(shape: [Int], dtype: MILDataType, isState: Bool) -> Data {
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

    static func encodeTensorValue(shape: [Int], dtype: MILDataType, tensorValue: Data) -> Data {
        var imm = ProtoEncoder()
        imm.writeMessageData(field: 1, tensorValue)
        var v = ProtoEncoder()
        v.writeMessageData(field: 2, encodeValueType(shape: shape, dtype: dtype, isState: false))
        v.writeMessage(field: 3, imm)
        return v.data
    }

    static func encodeStringValue(_ str: String) -> Data {
        var rs = ProtoEncoder()
        rs.writeString(field: 1, value: str)
        var tv = ProtoEncoder()
        tv.writeMessage(field: 4, rs)
        return encodeTensorValue(shape: [], dtype: .string, tensorValue: tv.data)
    }

    static func encodeBlobValue(offset: UInt64, shape: [Int], dtype: MILDataType) -> Data {
        var bf = ProtoEncoder()
        bf.writeString(field: 1, value: "@model_path/weights/weight.bin")
        bf.writeUInt64(field: 2, value: offset)
        var v = ProtoEncoder()
        v.writeMessageData(field: 2, encodeValueType(shape: shape, dtype: dtype, isState: false))
        v.writeMessage(field: 5, bf)
        return v.data
    }
}

internal enum CoreMLMultiFunctionPackageWriter {
    struct FunctionSpec {
        let name: String
        let inputs: [(String, [Int])]
        let outputs: [(String, [Int])]
        let builder: MILFunctionBuilder
    }

    static func encodeModel(
        description: String,
        defaultFunctionName: String,
        functions: [FunctionSpec]
    ) -> Data {
        var model = ProtoEncoder()
        model.writeInt32(field: 1, value: 9) // CoreML8 / iOS 18 / macOS 15 multi-function

        var desc = ProtoEncoder()
        var prog = ProtoEncoder()
        prog.writeInt64(field: 1, value: 1)

        for fn in functions {
            prog.writeMapEntry(field: 2, key: fn.name, value: fn.builder.encodeFunction())

            var fnDesc = ProtoEncoder()
            fnDesc.writeString(field: 1, value: fn.name)
            for (inName, inShape) in fn.inputs {
                fnDesc.writeMessage(field: 2, CoreMLProtoHelpers.encodeFeatureDesc(name: inName, shape: inShape, isState: false))
            }
            for (outName, outShape) in fn.outputs {
                fnDesc.writeMessage(field: 3, CoreMLProtoHelpers.encodeFeatureDesc(name: outName, shape: outShape, isState: false))
            }
            desc.writeMessage(field: 20, fnDesc)
        }

        desc.writeString(field: 21, value: defaultFunctionName)
        desc.writeMessage(field: 100, CoreMLProtoHelpers.encodeMetadata(description: description))
        model.writeMessage(field: 2, desc)
        model.writeMessage(field: 502, prog)
        return model.data
    }
}

/// Tiny zero-dependency proto3 wire encoder.
internal struct ProtoEncoder {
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
