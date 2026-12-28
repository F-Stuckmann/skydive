import Foundation

/// Dimensional layout for Qwen3 MLX 4-bit safetensors -> Metal `Q3Q4` packing.
public struct Qwen3Q4ModelLayout: Sendable, Equatable {
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let numLayers: Int
    public let vocabSize: Int
    public let groupSize: Int

    public init(
        hiddenSize: Int,
        intermediateSize: Int,
        numLayers: Int,
        vocabSize: Int,
        groupSize: Int = 64
    ) {
        self.hiddenSize = hiddenSize
        self.intermediateSize = intermediateSize
        self.numLayers = numLayers
        self.vocabSize = vocabSize
        self.groupSize = groupSize
    }

    public static let qwen3_1_7B = Qwen3Q4ModelLayout(
        hiddenSize: 2048,
        intermediateSize: 6144,
        numLayers: 28,
        vocabSize: 151936,
        groupSize: 64
    )
}

/// Typed errors emitted by `Qwen3SafetensorsToQ4Packer`.
public enum Qwen3Q4PackError: Error, LocalizedError, Sendable, Equatable {
    case invalidHeader(String)
    case missingTensor(String)
    case unexpectedDType(tensor: String, expected: String, actual: String)
    case unexpectedShape(tensor: String, expected: [Int], actual: [Int])
    case invalidOffsets(tensor: String)
    case nonDivisibleGroupSize(k: Int, groupSize: Int)
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .invalidHeader(let detail):
            return "Invalid safetensors header: \(detail)"
        case .missingTensor(let name):
            return "Missing required tensor in safetensors: \(name)"
        case .unexpectedDType(let tensor, let expected, let actual):
            return "Unexpected dtype for \(tensor): expected \(expected), got \(actual)"
        case .unexpectedShape(let tensor, let expected, let actual):
            return "Unexpected shape for \(tensor): expected \(expected), got \(actual)"
        case .invalidOffsets(let tensor):
            return "Invalid data offsets for tensor: \(tensor)"
        case .nonDivisibleGroupSize(let k, let groupSize):
            return "Tensor inner dimension K=\(k) must be divisible by groupSize=\(groupSize)"
        case .cancelled:
            return "Qwen3 Q4 packing was cancelled"
        }
    }
}

/// Pure-Swift zero-Python streaming converter matching `scripts/pack_qwen3_instruct_q4.py` byte-for-byte.
/// Converts MLX 4-bit `group_size=64` `model.safetensors` into Metal's `Q3Q4` binary format.
public enum Qwen3SafetensorsToQ4Packer {
    public static let magicQ4: UInt32 = 0x3451_3351 // "Q3Q4"
    public static let formatVersion: UInt32 = 1

    private struct TensorMeta {
        let name: String
        let dtype: String
        let shape: [Int]
        let startOffset: UInt64
        let endOffset: UInt64
    }

    /// Packs `sourceURL` (MLX 4-bit safetensors) into `destinationURL` (`Q3Q4` binary) atomically via `<dest>.tmp`.
    public static func pack(
        sourceURL: URL,
        destinationURL: URL,
        layout: Qwen3Q4ModelLayout = .qwen3_1_7B,
        onProgress: (@Sendable (Double) -> Void)? = nil
    ) throws {
        guard layout.hiddenSize > 0, layout.intermediateSize > 0, layout.numLayers >= 0,
              layout.vocabSize > 0, layout.groupSize > 0
        else {
            throw Qwen3Q4PackError.invalidHeader("Model layout dimensions must be positive")
        }
        guard layout.groupSize % 32 == 0 else {
            throw Qwen3Q4PackError.nonDivisibleGroupSize(k: layout.groupSize, groupSize: 32)
        }
        guard layout.hiddenSize % layout.groupSize == 0 else {
            throw Qwen3Q4PackError.nonDivisibleGroupSize(k: layout.hiddenSize, groupSize: layout.groupSize)
        }
        guard layout.intermediateSize % layout.groupSize == 0 else {
            throw Qwen3Q4PackError.nonDivisibleGroupSize(k: layout.intermediateSize, groupSize: layout.groupSize)
        }

        let fm = FileManager.default
        let attrs = try fm.attributesOfItem(atPath: sourceURL.path)
        let fileSize = (attrs[.size] as? NSNumber)?.uint64Value ?? 0
        guard fileSize >= 8 else {
            throw Qwen3Q4PackError.invalidHeader("File is smaller than 8-byte header length prefix")
        }

        let srcHandle = try FileHandle(forReadingFrom: sourceURL)
        defer { try? srcHandle.close() }

        let (tensors, dataOffset) = try parseHeader(handle: srcHandle, fileSize: fileSize)

        let parentDir = destinationURL.deletingLastPathComponent()
        try fm.createDirectory(at: parentDir, withIntermediateDirectories: true)
        let tmpURL = destinationURL.appendingPathExtension("tmp")
        if fm.fileExists(atPath: tmpURL.path) {
            try fm.removeItem(at: tmpURL)
        }
        guard fm.createFile(atPath: tmpURL.path, contents: nil) else {
            throw CocoaError(.fileWriteUnknown)
        }

        var succeeded = false
        defer {
            if !succeeded {
                try? fm.removeItem(at: tmpURL)
            }
        }

        let dstHandle = try FileHandle(forWritingTo: tmpURL)
        defer { try? dstHandle.close() }

        let totalSteps = Double(layout.numLayers + 2)
        var completedSteps = 0.0
        func advanceProgress() {
            completedSteps += 1.0
            onProgress?(min(1.0, completedSteps / totalSteps))
        }

        // 0. 32-byte Q3Q4 header
        var headerData = Data(capacity: 32)
        appendUInt32LE(magicQ4, to: &headerData)
        appendUInt32LE(formatVersion, to: &headerData)
        appendUInt32LE(UInt32(layout.hiddenSize), to: &headerData)
        appendUInt32LE(UInt32(layout.intermediateSize), to: &headerData)
        appendUInt32LE(UInt32(layout.numLayers), to: &headerData)
        appendUInt32LE(UInt32(layout.vocabSize), to: &headerData)
        appendUInt32LE(UInt32(layout.groupSize), to: &headerData)
        appendUInt32LE(0, to: &headerData)
        try dstHandle.write(contentsOf: headerData)

        // 1. Embeddings (dequantized to FP16 [vocabSize, hiddenSize])
        try checkCancellation()
        try writeDequantizedEmbeddingFP16(
            prefix: "model.embed_tokens",
            expectedRows: layout.vocabSize,
            expectedK: layout.hiddenSize,
            groupSize: layout.groupSize,
            tensors: tensors,
            dataOffset: dataOffset,
            fileSize: fileSize,
            from: srcHandle,
            to: dstHandle
        )
        advanceProgress()

        // 2. Final LayerNorm (FP32)
        try writeBF16AsFP32(
            name: "model.norm.weight",
            tensors: tensors,
            dataOffset: dataOffset,
            fileSize: fileSize,
            from: srcHandle,
            to: dstHandle
        )

        // 3. Transformer layers
        for layerIdx in 0..<layout.numLayers {
            try checkCancellation()
            let p = "model.layers.\(layerIdx)"

            for lnName in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
            ] {
                try writeBF16AsFP32(
                    name: "\(p).\(lnName)",
                    tensors: tensors,
                    dataOffset: dataOffset,
                    fileSize: fileSize,
                    from: srcHandle,
                    to: dstHandle
                )
            }

            // Fused QKV: Python concatenates Q, K, V along axis 0, then writes all wb bytes then all sb bytes.
            let qPacked = try repackQ4Matrix(
                prefix: "\(p).self_attn.q_proj",
                groupSize: layout.groupSize,
                tensors: tensors,
                dataOffset: dataOffset,
                fileSize: fileSize,
                from: srcHandle
            )
            let kPacked = try repackQ4Matrix(
                prefix: "\(p).self_attn.k_proj",
                groupSize: layout.groupSize,
                tensors: tensors,
                dataOffset: dataOffset,
                fileSize: fileSize,
                from: srcHandle
            )
            let vPacked = try repackQ4Matrix(
                prefix: "\(p).self_attn.v_proj",
                groupSize: layout.groupSize,
                tensors: tensors,
                dataOffset: dataOffset,
                fileSize: fileSize,
                from: srcHandle
            )
            try dstHandle.write(contentsOf: qPacked.weights)
            try dstHandle.write(contentsOf: kPacked.weights)
            try dstHandle.write(contentsOf: vPacked.weights)
            try dstHandle.write(contentsOf: qPacked.scalesBiases)
            try dstHandle.write(contentsOf: kPacked.scalesBiases)
            try dstHandle.write(contentsOf: vPacked.scalesBiases)

            for projName in [
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                let packed = try repackQ4Matrix(
                    prefix: "\(p).\(projName)",
                    groupSize: layout.groupSize,
                    tensors: tensors,
                    dataOffset: dataOffset,
                    fileSize: fileSize,
                    from: srcHandle
                )
                try dstHandle.write(contentsOf: packed.weights)
                try dstHandle.write(contentsOf: packed.scalesBiases)
            }

            advanceProgress()
        }

        // 4. LM head (tied to embed_tokens when absent)
        try checkCancellation()
        let lmPrefix = tensors["lm_head.weight"] != nil ? "lm_head" : "model.embed_tokens"
        try writeRepackedQ4MatrixStreaming(
            prefix: lmPrefix,
            groupSize: layout.groupSize,
            tensors: tensors,
            dataOffset: dataOffset,
            fileSize: fileSize,
            from: srcHandle,
            to: dstHandle
        )
        try dstHandle.synchronize()
        try dstHandle.close()

        // Atomic replace
        if fm.fileExists(atPath: destinationURL.path) {
            _ = try fm.replaceItemAt(destinationURL, withItemAt: tmpURL)
        } else {
            try fm.moveItem(at: tmpURL, to: destinationURL)
        }
        succeeded = true
        advanceProgress()
    }

    // MARK: - Internal Numeric Helpers

    @inline(__always)
    static func bf16ToFloat32(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    @inline(__always)
    static func float32ToFP16Bits(_ value: Float) -> UInt16 {
        Float16(value).bitPattern
    }

    /// Repacks one row of MLX little-endian `U32[K/8]` nibbles into Metal's 32-element half-byte interleaved layout.
    static func repackRowQ4(
        u32Bytes: UnsafeRawBufferPointer,
        byteOffset: Int,
        k: Int,
        into output: inout [UInt8],
        outOffset: Int
    ) {
        let blocks32 = k / 32
        let srcBase = u32Bytes.baseAddress!.advanced(by: byteOffset)
        for b in 0..<blocks32 {
            // 4 UInt32 words = 32 nibbles: words 0..1 hold nibbles 0..15, words 2..3 hold nibbles 16..31.
            let w0 = srcBase.loadUnaligned(fromByteOffset: b * 16 + 0, as: UInt32.self).littleEndian
            let w1 = srcBase.loadUnaligned(fromByteOffset: b * 16 + 4, as: UInt32.self).littleEndian
            let w2 = srcBase.loadUnaligned(fromByteOffset: b * 16 + 8, as: UInt32.self).littleEndian
            let w3 = srcBase.loadUnaligned(fromByteOffset: b * 16 + 12, as: UInt32.self).littleEndian
            let dst = outOffset + b * 16
            for i in 0..<8 {
                let shift = UInt32(i * 4)
                let lo0 = UInt8((w0 >> shift) & 0xF)
                let hi0 = UInt8((w2 >> shift) & 0xF)
                output[dst + i] = lo0 | (hi0 << 4)

                let lo1 = UInt8((w1 >> shift) & 0xF)
                let hi1 = UInt8((w3 >> shift) & 0xF)
                output[dst + 8 + i] = lo1 | (hi1 << 4)
            }
        }
    }

    // MARK: - Safetensors Parsing & Tensor Reads

    private static func checkCancellation() throws {
        if Task.isCancelled {
            throw Qwen3Q4PackError.cancelled
        }
    }

    private static func parseHeader(handle: FileHandle, fileSize: UInt64) throws -> ([String: TensorMeta], UInt64) {
        let lenData = try handle.read(upToCount: 8) ?? Data()
        guard lenData.count == 8 else {
            throw Qwen3Q4PackError.invalidHeader("Could not read 8-byte header length")
        }
        let headerLen = lenData.withUnsafeBytes { ptr in
            ptr.loadUnaligned(as: UInt64.self).littleEndian
        }
        guard headerLen > 0, headerLen <= 128 * 1024 * 1024, headerLen <= fileSize - 8 else {
            throw Qwen3Q4PackError.invalidHeader("Header length \(headerLen) out of bounds for file size \(fileSize)")
        }

        let headerBytes = try handle.read(upToCount: Int(headerLen)) ?? Data()
        guard headerBytes.count == Int(headerLen) else {
            throw Qwen3Q4PackError.invalidHeader("Truncated JSON header")
        }

        let obj: Any
        do {
            obj = try JSONSerialization.jsonObject(with: headerBytes, options: [])
        } catch {
            throw Qwen3Q4PackError.invalidHeader("Malformed JSON: \(error.localizedDescription)")
        }
        guard let dict = obj as? [String: Any] else {
            throw Qwen3Q4PackError.invalidHeader("Root JSON value must be an object")
        }

        var tensors: [String: TensorMeta] = [:]
        tensors.reserveCapacity(dict.count)
        let dataOffset = 8 + headerLen
        let dataSectionSize = fileSize - dataOffset

        for (key, value) in dict {
            if key == "__metadata__" { continue }
            guard let metaDict = value as? [String: Any],
                  let dtype = metaDict["dtype"] as? String,
                  let shapeRaw = metaDict["shape"] as? [Any],
                  let offsetsRaw = metaDict["data_offsets"] as? [Any],
                  offsetsRaw.count == 2
            else {
                throw Qwen3Q4PackError.invalidHeader("Invalid metadata entry for tensor '\(key)'")
            }
            let shape = try shapeRaw.map { elem -> Int in
                guard let num = elem as? NSNumber, num.intValue >= 0 else {
                    throw Qwen3Q4PackError.invalidHeader("Invalid shape dimension for tensor '\(key)'")
                }
                return num.intValue
            }
            guard let s0Num = offsetsRaw[0] as? NSNumber,
                  let s1Num = offsetsRaw[1] as? NSNumber,
                  s0Num.int64Value >= 0,
                  s1Num.int64Value >= s0Num.int64Value
            else {
                throw Qwen3Q4PackError.invalidOffsets(tensor: key)
            }
            let s0 = s0Num.uint64Value
            let s1 = s1Num.uint64Value
            guard s1 <= dataSectionSize else {
                throw Qwen3Q4PackError.invalidOffsets(tensor: key)
            }
            tensors[key] = TensorMeta(
                name: key,
                dtype: dtype,
                shape: shape,
                startOffset: s0,
                endOffset: s1
            )
        }
        return (tensors, dataOffset)
    }

    private static func readTensorData(
        name: String,
        expectedDType: String,
        tensors: [String: TensorMeta],
        dataOffset: UInt64,
        fileSize: UInt64,
        from handle: FileHandle
    ) throws -> (TensorMeta, Data) {
        guard let meta = tensors[name] else {
            throw Qwen3Q4PackError.missingTensor(name)
        }
        guard meta.dtype == expectedDType else {
            throw Qwen3Q4PackError.unexpectedDType(tensor: name, expected: expectedDType, actual: meta.dtype)
        }
        let byteLen = Int(meta.endOffset - meta.startOffset)
        guard dataOffset + meta.endOffset <= fileSize else {
            throw Qwen3Q4PackError.invalidOffsets(tensor: name)
        }
        try handle.seek(toOffset: dataOffset + meta.startOffset)
        let data = try handle.read(upToCount: byteLen) ?? Data()
        guard data.count == byteLen else {
            throw Qwen3Q4PackError.invalidOffsets(tensor: name)
        }
        return (meta, data)
    }

    private static func writeBF16AsFP32(
        name: String,
        tensors: [String: TensorMeta],
        dataOffset: UInt64,
        fileSize: UInt64,
        from src: FileHandle,
        to dst: FileHandle
    ) throws {
        let (_, bf16Data) = try readTensorData(
            name: name,
            expectedDType: "BF16",
            tensors: tensors,
            dataOffset: dataOffset,
            fileSize: fileSize,
            from: src
        )
        let count = bf16Data.count / 2
        var out = Data(count: count * 4)
        bf16Data.withUnsafeBytes { srcRaw in
            out.withUnsafeMutableBytes { dstRaw in
                for i in 0..<count {
                    let bf = srcRaw.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self).littleEndian
                    let f32Bits = UInt32(bf) << 16
                    dstRaw.storeBytes(of: f32Bits.littleEndian, toByteOffset: i * 4, as: UInt32.self)
                }
            }
        }
        try dst.write(contentsOf: out)
    }

    private static func writeDequantizedEmbeddingFP16(
        prefix: String,
        expectedRows: Int,
        expectedK: Int,
        groupSize: Int,
        tensors: [String: TensorMeta],
        dataOffset: UInt64,
        fileSize: UInt64,
        from src: FileHandle,
        to dst: FileHandle
    ) throws {
        let wName = "\(prefix).weight"
        let sName = "\(prefix).scales"
        let bName = "\(prefix).biases"
        guard let wMeta = tensors[wName] else { throw Qwen3Q4PackError.missingTensor(wName) }
        guard let sMeta = tensors[sName] else { throw Qwen3Q4PackError.missingTensor(sName) }
        guard let bMeta = tensors[bName] else { throw Qwen3Q4PackError.missingTensor(bName) }

        guard wMeta.dtype == "U32" else {
            throw Qwen3Q4PackError.unexpectedDType(tensor: wName, expected: "U32", actual: wMeta.dtype)
        }
        guard sMeta.dtype == "BF16" else {
            throw Qwen3Q4PackError.unexpectedDType(tensor: sName, expected: "BF16", actual: sMeta.dtype)
        }
        guard bMeta.dtype == "BF16" else {
            throw Qwen3Q4PackError.unexpectedDType(tensor: bName, expected: "BF16", actual: bMeta.dtype)
        }
        guard wMeta.shape == [expectedRows, expectedK / 8] else {
            throw Qwen3Q4PackError.unexpectedShape(tensor: wName, expected: [expectedRows, expectedK / 8], actual: wMeta.shape)
        }
        let groupsPerRow = expectedK / groupSize
        guard sMeta.shape == [expectedRows, groupsPerRow] else {
            throw Qwen3Q4PackError.unexpectedShape(tensor: sName, expected: [expectedRows, groupsPerRow], actual: sMeta.shape)
        }
        guard bMeta.shape == [expectedRows, groupsPerRow] else {
            throw Qwen3Q4PackError.unexpectedShape(tensor: bName, expected: [expectedRows, groupsPerRow], actual: bMeta.shape)
        }

        // Stream in row chunks to bound peak RAM well under ~16 MB even for 151,936 x 2048 embeddings.
        let chunkRows = 2048
        let wRowBytes = (expectedK / 8) * 4
        let sbRowBytes = groupsPerRow * 2
        let outRowBytes = expectedK * 2
        var outChunk = Data(capacity: min(chunkRows, expectedRows) * outRowBytes)

        var row = 0
        while row < expectedRows {
            try checkCancellation()
            let count = min(chunkRows, expectedRows - row)

            try src.seek(toOffset: dataOffset + wMeta.startOffset + UInt64(row * wRowBytes))
            let wChunk = try src.read(upToCount: count * wRowBytes) ?? Data()
            try src.seek(toOffset: dataOffset + sMeta.startOffset + UInt64(row * sbRowBytes))
            let sChunk = try src.read(upToCount: count * sbRowBytes) ?? Data()
            try src.seek(toOffset: dataOffset + bMeta.startOffset + UInt64(row * sbRowBytes))
            let bChunk = try src.read(upToCount: count * sbRowBytes) ?? Data()

            guard wChunk.count == count * wRowBytes,
                  sChunk.count == count * sbRowBytes,
                  bChunk.count == count * sbRowBytes
            else {
                throw Qwen3Q4PackError.invalidOffsets(tensor: wName)
            }

            outChunk.count = count * outRowBytes
            let wordsPerGroup = groupSize / 8

            wChunk.withUnsafeBytes { wRaw in
                sChunk.withUnsafeBytes { sRaw in
                    bChunk.withUnsafeBytes { bRaw in
                        outChunk.withUnsafeMutableBytes { outRaw in
                            for r in 0..<count {
                                for g in 0..<groupsPerRow {
                                    let sbIdx = (r * groupsPerRow + g) * 2
                                    let scale = bf16ToFloat32(sRaw.loadUnaligned(fromByteOffset: sbIdx, as: UInt16.self).littleEndian)
                                    let bias = bf16ToFloat32(bRaw.loadUnaligned(fromByteOffset: sbIdx, as: UInt16.self).littleEndian)
                                    let baseW = r * wRowBytes + g * wordsPerGroup * 4
                                    let baseOut = r * outRowBytes + g * groupSize * 2
                                    for w in 0..<wordsPerGroup {
                                        let packed = wRaw.loadUnaligned(fromByteOffset: baseW + w * 4, as: UInt32.self).littleEndian
                                        for nib in 0..<8 {
                                            let q = Float((packed >> UInt32(nib * 4)) & 0xF)
                                            let fp16 = float32ToFP16Bits(q * scale + bias)
                                            outRaw.storeBytes(
                                                of: fp16.littleEndian,
                                                toByteOffset: baseOut + (w * 8 + nib) * 2,
                                                as: UInt16.self
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            try dst.write(contentsOf: outChunk)
            row += count
        }
    }

    private static func repackQ4Matrix(
        prefix: String,
        groupSize: Int,
        tensors: [String: TensorMeta],
        dataOffset: UInt64,
        fileSize: UInt64,
        from src: FileHandle
    ) throws -> (weights: Data, scalesBiases: Data) {
        let (wMeta, wData) = try readTensorData(
            name: "\(prefix).weight",
            expectedDType: "U32",
            tensors: tensors,
            dataOffset: dataOffset,
            fileSize: fileSize,
            from: src
        )
        let (sMeta, sData) = try readTensorData(
            name: "\(prefix).scales",
            expectedDType: "BF16",
            tensors: tensors,
            dataOffset: dataOffset,
            fileSize: fileSize,
            from: src
        )
        let (bMeta, bData) = try readTensorData(
            name: "\(prefix).biases",
            expectedDType: "BF16",
            tensors: tensors,
            dataOffset: dataOffset,
            fileSize: fileSize,
            from: src
        )

        guard wMeta.shape.count == 2 else {
            throw Qwen3Q4PackError.unexpectedShape(tensor: wMeta.name, expected: [0, 0], actual: wMeta.shape)
        }
        let n = wMeta.shape[0]
        let k = wMeta.shape[1] * 8
        guard k % groupSize == 0 else {
            throw Qwen3Q4PackError.nonDivisibleGroupSize(k: k, groupSize: groupSize)
        }
        let groupsPerRow = k / groupSize
        guard sMeta.shape == [n, groupsPerRow] else {
            throw Qwen3Q4PackError.unexpectedShape(tensor: sMeta.name, expected: [n, groupsPerRow], actual: sMeta.shape)
        }
        guard bMeta.shape == [n, groupsPerRow] else {
            throw Qwen3Q4PackError.unexpectedShape(tensor: bMeta.name, expected: [n, groupsPerRow], actual: bMeta.shape)
        }

        let wRowSrcBytes = wMeta.shape[1] * 4
        let wRowDstBytes = k / 2
        var packedWeights = [UInt8](repeating: 0, count: n * wRowDstBytes)
        wData.withUnsafeBytes { raw in
            for r in 0..<n {
                repackRowQ4(
                    u32Bytes: raw,
                    byteOffset: r * wRowSrcBytes,
                    k: k,
                    into: &packedWeights,
                    outOffset: r * wRowDstBytes
                )
            }
        }

        let sbCount = n * groupsPerRow
        var sbData = Data(count: sbCount * 4)
        sData.withUnsafeBytes { sRaw in
            bData.withUnsafeBytes { bRaw in
                sbData.withUnsafeMutableBytes { outRaw in
                    for i in 0..<sbCount {
                        let sF32 = bf16ToFloat32(sRaw.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self).littleEndian)
                        let bF32 = bf16ToFloat32(bRaw.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self).littleEndian)
                        let s16 = float32ToFP16Bits(sF32)
                        let b16 = float32ToFP16Bits(bF32)
                        outRaw.storeBytes(of: s16.littleEndian, toByteOffset: i * 4, as: UInt16.self)
                        outRaw.storeBytes(of: b16.littleEndian, toByteOffset: i * 4 + 2, as: UInt16.self)
                    }
                }
            }
        }

        return (Data(packedWeights), sbData)
    }

    /// Streaming variant for large `lm_head` matrices so we never hold two full copies in RAM.
    private static func writeRepackedQ4MatrixStreaming(
        prefix: String,
        groupSize: Int,
        tensors: [String: TensorMeta],
        dataOffset: UInt64,
        fileSize: UInt64,
        from src: FileHandle,
        to dst: FileHandle
    ) throws {
        let wName = "\(prefix).weight"
        let sName = "\(prefix).scales"
        let bName = "\(prefix).biases"
        guard let wMeta = tensors[wName] else { throw Qwen3Q4PackError.missingTensor(wName) }
        guard let sMeta = tensors[sName] else { throw Qwen3Q4PackError.missingTensor(sName) }
        guard let bMeta = tensors[bName] else { throw Qwen3Q4PackError.missingTensor(bName) }

        guard wMeta.dtype == "U32" else {
            throw Qwen3Q4PackError.unexpectedDType(tensor: wName, expected: "U32", actual: wMeta.dtype)
        }
        guard sMeta.dtype == "BF16" else {
            throw Qwen3Q4PackError.unexpectedDType(tensor: sName, expected: "BF16", actual: sMeta.dtype)
        }
        guard bMeta.dtype == "BF16" else {
            throw Qwen3Q4PackError.unexpectedDType(tensor: bName, expected: "BF16", actual: bMeta.dtype)
        }
        guard wMeta.shape.count == 2 else {
            throw Qwen3Q4PackError.unexpectedShape(tensor: wName, expected: [0, 0], actual: wMeta.shape)
        }
        let n = wMeta.shape[0]
        let k = wMeta.shape[1] * 8
        guard k % groupSize == 0 else {
            throw Qwen3Q4PackError.nonDivisibleGroupSize(k: k, groupSize: groupSize)
        }
        let groupsPerRow = k / groupSize
        guard sMeta.shape == [n, groupsPerRow] else {
            throw Qwen3Q4PackError.unexpectedShape(tensor: sName, expected: [n, groupsPerRow], actual: sMeta.shape)
        }
        guard bMeta.shape == [n, groupsPerRow] else {
            throw Qwen3Q4PackError.unexpectedShape(tensor: bName, expected: [n, groupsPerRow], actual: bMeta.shape)
        }

        let chunkRows = 4096
        let wRowSrcBytes = wMeta.shape[1] * 4
        let wRowDstBytes = k / 2
        var packedChunk = [UInt8](repeating: 0, count: min(chunkRows, n) * wRowDstBytes)

        var row = 0
        while row < n {
            try checkCancellation()
            let count = min(chunkRows, n - row)
            try src.seek(toOffset: dataOffset + wMeta.startOffset + UInt64(row * wRowSrcBytes))
            let wChunk = try src.read(upToCount: count * wRowSrcBytes) ?? Data()
            guard wChunk.count == count * wRowSrcBytes else {
                throw Qwen3Q4PackError.invalidOffsets(tensor: wName)
            }
            let chunkBytes = count * wRowDstBytes
            if packedChunk.count != chunkBytes {
                packedChunk = [UInt8](repeating: 0, count: chunkBytes)
            }
            wChunk.withUnsafeBytes { raw in
                for r in 0..<count {
                    repackRowQ4(
                        u32Bytes: raw,
                        byteOffset: r * wRowSrcBytes,
                        k: k,
                        into: &packedChunk,
                        outOffset: r * wRowDstBytes
                    )
                }
            }
            try dst.write(contentsOf: Data(packedChunk))
            row += count
        }

        // Write scales/biases immediately after all weight bytes
        let sbRowSrcBytes = groupsPerRow * 2
        var sbChunk = Data()
        row = 0
        while row < n {
            try checkCancellation()
            let count = min(chunkRows, n - row)
            try src.seek(toOffset: dataOffset + sMeta.startOffset + UInt64(row * sbRowSrcBytes))
            let sChunk = try src.read(upToCount: count * sbRowSrcBytes) ?? Data()
            try src.seek(toOffset: dataOffset + bMeta.startOffset + UInt64(row * sbRowSrcBytes))
            let bChunk = try src.read(upToCount: count * sbRowSrcBytes) ?? Data()
            guard sChunk.count == count * sbRowSrcBytes, bChunk.count == count * sbRowSrcBytes else {
                throw Qwen3Q4PackError.invalidOffsets(tensor: sName)
            }
            let sbCount = count * groupsPerRow
            sbChunk.count = sbCount * 4
            sChunk.withUnsafeBytes { sRaw in
                bChunk.withUnsafeBytes { bRaw in
                    sbChunk.withUnsafeMutableBytes { outRaw in
                        for i in 0..<sbCount {
                            let sF32 = bf16ToFloat32(sRaw.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self).littleEndian)
                            let bF32 = bf16ToFloat32(bRaw.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self).littleEndian)
                            let s16 = float32ToFP16Bits(sF32)
                            let b16 = float32ToFP16Bits(bF32)
                            outRaw.storeBytes(of: s16.littleEndian, toByteOffset: i * 4, as: UInt16.self)
                            outRaw.storeBytes(of: b16.littleEndian, toByteOffset: i * 4 + 2, as: UInt16.self)
                        }
                    }
                }
            }
            try dst.write(contentsOf: sbChunk)
            row += count
        }
    }

    @inline(__always)
    private static func appendUInt32LE(_ value: UInt32, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }
}
