import Foundation
import XCTest
@testable import SkydiveCore

final class Supertonic3ONNXToCoreMLV2ConverterTests: XCTestCase {
    // MARK: - Protobuf Helpers for Synthetic ONNX Fixtures

    private func encodeVarint(_ value: UInt64) -> Data {
        var v = value
        var out = Data()
        while v >= 0x80 {
            out.append(UInt8((v & 0x7F) | 0x80))
            v >>= 7
        }
        out.append(UInt8(v))
        return out
    }

    private func encodeField(field: Int, wireType: UInt64, payload: Data) -> Data {
        var out = encodeVarint((UInt64(field) << 3) | wireType)
        if wireType == 2 {
            out.append(encodeVarint(UInt64(payload.count)))
        }
        out.append(payload)
        return out
    }

    private func makeONNXModel(initializers: [Data]) -> Data {
        var graph = Data()
        for t in initializers {
            graph.append(encodeField(field: 5, wireType: 2, payload: t))
        }
        return encodeField(field: 7, wireType: 2, payload: graph)
    }

    private func makeTensorProto(
        name: String,
        dataType: Int32,
        dims: [Int],
        packedDims: Bool = false,
        rawData: Data? = nil,
        floatData: [Float]? = nil,
        packedFloatData: Bool = false
    ) -> Data {
        var t = Data()
        if packedDims && !dims.isEmpty {
            var packed = Data()
            for d in dims { packed.append(encodeVarint(UInt64(d))) }
            t.append(encodeField(field: 1, wireType: 2, payload: packed))
        } else {
            for d in dims {
                t.append(encodeField(field: 1, wireType: 0, payload: encodeVarint(UInt64(d))))
            }
        }
        t.append(encodeField(field: 2, wireType: 0, payload: encodeVarint(UInt64(bitPattern: Int64(dataType)))))
        if let floatData {
            if packedFloatData {
                var body = Data()
                for f in floatData {
                    var bits = f.bitPattern.littleEndian
                    withUnsafeBytes(of: &bits) { body.append(contentsOf: $0) }
                }
                t.append(encodeField(field: 4, wireType: 2, payload: body))
            } else {
                for f in floatData {
                    var bits = f.bitPattern.littleEndian
                    let bytes = withUnsafeBytes(of: &bits) { Data($0) }
                    t.append(encodeField(field: 4, wireType: 5, payload: bytes))
                }
            }
        }
        t.append(encodeField(field: 8, wireType: 2, payload: Data(name.utf8)))
        if let rawData {
            t.append(encodeField(field: 9, wireType: 2, payload: rawData))
        }
        return t
    }

    // MARK: - 1. ONNXInitializerReader Edge Cases

    func testONNXInitializerReaderDecodesValidEncodingsAndRejectsMalformedInputs() throws {
        // Empty payload
        XCTAssertThrowsError(try ONNXInitializerReader(data: Data())) { err in
            guard case Supertonic3ConversionError.invalidProtobuf = err else {
                return XCTFail("Expected invalidProtobuf, got \(err)")
            }
        }

        // Truncated varint
        XCTAssertThrowsError(try ONNXInitializerReader(data: Data([0x80]))) { err in
            guard case Supertonic3ConversionError.invalidProtobuf = err else {
                return XCTFail("Expected invalidProtobuf, got \(err)")
            }
        }

        // Invalid wire type (3)
        XCTAssertThrowsError(try ONNXInitializerReader(data: Data([0x0B]))) { err in
            guard case Supertonic3ConversionError.invalidProtobuf = err else {
                return XCTFail("Expected invalidProtobuf, got \(err)")
            }
        }

        // Missing graph field
        let noGraph = encodeField(field: 1, wireType: 0, payload: encodeVarint(9))
        XCTAssertThrowsError(try ONNXInitializerReader(data: noGraph)) { err in
            guard case Supertonic3ConversionError.invalidProtobuf = err else {
                return XCTFail("Expected invalidProtobuf, got \(err)")
            }
        }

        // Missing file path
        XCTAssertThrowsError(try ONNXInitializerReader(url: URL(fileURLWithPath: "/nonexistent/missing.onnx"))) { err in
            guard case Supertonic3ConversionError.missingFile = err else {
                return XCTFail("Expected missingFile, got \(err)")
            }
        }

        // Valid tensors: F32 raw_data, F32 scalar, F32 float_data (unpacked & packed), F16 raw_data, INT64 unsupported dtype
        let f32Vals: [Float] = [1.5, -2.25, 0.0, 4.75]
        var f32Raw = Data()
        for v in f32Vals {
            var bits = v.bitPattern.littleEndian
            withUnsafeBytes(of: &bits) { f32Raw.append(contentsOf: $0) }
        }
        var scalarRaw = Data()
        var scalarBits = Float(0.625).bitPattern.littleEndian
        withUnsafeBytes(of: &scalarBits) { scalarRaw.append(contentsOf: $0) }

        let f16Vals: [Float] = [0.5, -3.0]
        var f16Raw = Data()
        for v in f16Vals {
            var bits = Float16(v).bitPattern.littleEndian
            withUnsafeBytes(of: &bits) { f16Raw.append(contentsOf: $0) }
        }

        let modelBytes = makeONNXModel(initializers: [
            makeTensorProto(name: "w_raw_f32", dataType: 1, dims: [2, 2], packedDims: true, rawData: f32Raw),
            makeTensorProto(name: "scalar_f32", dataType: 1, dims: [], rawData: scalarRaw),
            makeTensorProto(name: "w_flt_unpacked", dataType: 1, dims: [2], floatData: [3.0, -1.0], packedFloatData: false),
            makeTensorProto(name: "w_flt_packed", dataType: 1, dims: [2], floatData: [5.5, 6.5], packedFloatData: true),
            makeTensorProto(name: "w_raw_f16", dataType: 10, dims: [2], rawData: f16Raw),
            makeTensorProto(name: "w_int64", dataType: 7, dims: [1], rawData: Data(count: 8)),
            makeTensorProto(name: "w_bad_size", dataType: 1, dims: [3], rawData: Data(count: 8)),
        ])

        let reader = try ONNXInitializerReader(data: modelBytes)
        XCTAssertEqual(try reader.requireFloat("w_raw_f32", expectedShape: [2, 2]), f32Vals)
        XCTAssertEqual(try reader.requireFloat("scalar_f32", expectedShape: []), [0.625])
        XCTAssertEqual(try reader.requireFloat("w_flt_unpacked", expectedShape: [2]), [3.0, -1.0])
        XCTAssertEqual(try reader.requireFloat("w_flt_packed", expectedShape: [2]), [5.5, 6.5])
        XCTAssertEqual(try reader.requireFloat("w_raw_f16", expectedShape: [2]), f16Vals)

        XCTAssertThrowsError(try reader.requireFloat("does_not_exist")) { err in
            guard case Supertonic3ConversionError.missingTensor = err else {
                return XCTFail("Expected missingTensor, got \(err)")
            }
        }
        XCTAssertThrowsError(try reader.requireFloat("w_raw_f32", expectedShape: [4])) { err in
            guard case Supertonic3ConversionError.unexpectedShape = err else {
                return XCTFail("Expected unexpectedShape, got \(err)")
            }
        }
        XCTAssertThrowsError(try reader.requireFloat("w_int64")) { err in
            guard case Supertonic3ConversionError.unexpectedDType = err else {
                return XCTFail("Expected unexpectedDType, got \(err)")
            }
        }
        XCTAssertThrowsError(try reader.requireFloat("w_bad_size")) { err in
            guard case Supertonic3ConversionError.invalidTensorData = err else {
                return XCTFail("Expected invalidTensorData, got \(err)")
            }
        }
    }

    // MARK: - 2. Algebraic Helpers Parity

    func testFoldBatchNormTransposeAndTimeEmbeddingHelpers() {
        // Explicit BN -> Conv1D(k=3, inC=2, outC=2) vs folded Conv1D
        let inC = 2, outC = 2, k = 3, seqLen = 5
        let bnW: [Float] = [1.2, -0.7]
        let bnB: [Float] = [0.3, -0.4]
        let bnMean: [Float] = [0.1, -0.2]
        let bnVar: [Float] = [0.9, 1.5]
        let convW: [Float] = [
            0.1, -0.2, 0.3,   0.4, 0.5, -0.6,
            -0.3, 0.2, 0.1,   -0.1, 0.7, 0.2,
        ]
        let convB: [Float] = [0.05, -0.15]
        let eps = 1e-5

        let (fw, fb) = Supertonic3ONNXToCoreMLV2Converter.foldBatchNormIntoConv1D(
            bnWeight: bnW, bnBias: bnB, bnRunningMean: bnMean, bnRunningVar: bnVar,
            convWeight: convW, convBias: convB,
            outChannels: outC, inChannels: inC, kernelSize: k, eps: eps
        )

        // Input tensor [inC, seqLen]
        let x: [[Float]] = [
            [0.4, -0.8, 1.1, 0.2, -0.5],
            [-0.3, 0.9, -0.2, 0.6, 0.7],
        ]
        var bnOut = Array(repeating: [Float](repeating: 0, count: seqLen), count: inC)
        for i in 0..<inC {
            let inv = 1.0 / sqrt(Double(bnVar[i]) + eps)
            for t in 0..<seqLen {
                bnOut[i][t] = Float((Double(x[i][t]) - Double(bnMean[i])) * inv * Double(bnW[i]) + Double(bnB[i]))
            }
        }
        for o in 0..<outC {
            for t in 0...(seqLen - k) {
                var ref = Double(convB[o])
                var got = Double(fb[o])
                for i in 0..<inC {
                    for kk in 0..<k {
                        let wIdx = (o * inC + i) * k + kk
                        ref += Double(convW[wIdx]) * Double(bnOut[i][t + kk])
                        got += Double(fw[wIdx]) * Double(x[i][t + kk])
                    }
                }
                XCTAssertEqual(got, ref, accuracy: 1e-5)
            }
        }

        // Transpose rectangular & square
        let rect: [Float] = [1, 2, 3, 4, 5, 6] // [2, 3]
        XCTAssertEqual(
            Supertonic3ONNXToCoreMLV2Converter.transposeMatrix2D(rect, rows: 2, cols: 3),
            [1, 4, 2, 5, 3, 6]
        )
        let sq: [Float] = [1, 2, 3, 4]
        XCTAssertEqual(
            Supertonic3ONNXToCoreMLV2Converter.transposeMatrix2D(sq, rows: 2, cols: 2),
            [1, 3, 2, 4]
        )

        // Time embedding: finite and distinct across ODE steps 0..<8
        let freqs = (0..<32).map { Float(pow(10000.0, -Double($0) / 31.0)) }
        let fc0W = (0..<(256 * 64)).map { Float(($0 % 17) - 8) * 0.01 }
        let fc0B = [Float](repeating: 0.02, count: 256)
        let fc1W = (0..<(64 * 256)).map { Float(($0 % 13) - 6) * 0.01 }
        let fc1B = [Float](repeating: -0.01, count: 64)
        let embeds = (0..<8).map { step in
            Supertonic3ONNXToCoreMLV2Converter.encodeTimeEmbedding(
                step: step, totalSteps: 8, timeFreqs: freqs,
                fc0W: fc0W, fc0B: fc0B, fc1W: fc1W, fc1B: fc1B
            )
        }
        for emb in embeds {
            XCTAssertEqual(emb.count, 64)
            XCTAssertTrue(emb.allSatisfy(\.isFinite))
        }
        XCTAssertNotEqual(embeds[0], embeds[1])
        XCTAssertNotEqual(embeds[0], embeds[7])
    }

    func testValidEdgeMasksBoundaryCases() {
        // Empty
        let empty = Supertonic3ONNXToCoreMLV2Converter.computeValidEdgeMasksCPU([])
        XCTAssertTrue(empty.lastOneHot.isEmpty)
        XCTAssertTrue(empty.invMask.isEmpty)

        // W=1, L=0 and L=1
        let w1l0 = Supertonic3ONNXToCoreMLV2Converter.computeValidEdgeMasksCPU([0])
        XCTAssertEqual(w1l0.lastOneHot, [0])
        XCTAssertEqual(w1l0.invMask, [1])

        let w1l1 = Supertonic3ONNXToCoreMLV2Converter.computeValidEdgeMasksCPU([1])
        XCTAssertEqual(w1l1.lastOneHot, [1])
        XCTAssertEqual(w1l1.invMask, [0])

        // W=6, L=0, L=1, L=4, L=6
        for validLen in [0, 1, 4, 6] {
            let mask = (0..<6).map { $0 < validLen ? Float(1) : Float(0) }
            let expectedOH = (0..<6).map { (validLen > 0 && $0 == validLen - 1) ? Float(1) : Float(0) }
            let expectedInv = mask.map { Float(1) - $0 }
            let got = Supertonic3ONNXToCoreMLV2Converter.computeValidEdgeMasksCPU(mask)
            XCTAssertEqual(got.lastOneHot, expectedOH, "validLen=\(validLen)")
            XCTAssertEqual(got.invMask, expectedInv, "validLen=\(validLen)")
        }
    }

    // MARK: - 3. Real ONNX -> CoreML V2 Pure-Swift Conversion & ANE Synthesis Parity

    func testPureSwiftONNXConversionAndLiveANESynthesisParity() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let onnxRefRoot = repoRoot.appendingPathComponent("experiments/models/supertonic3-bench/onnx_ref", isDirectory: true)
        let onnxDir = onnxRefRoot.appendingPathComponent("onnx", isDirectory: true)
        guard FileManager.default.fileExists(atPath: onnxDir.appendingPathComponent("vector_estimator.onnx").path) else {
            throw XCTSkip("Official Supertonic 3 ONNX reference not present at \(onnxDir.path)")
        }

        let fm = FileManager.default
        let tmpOut = fm.temporaryDirectory.appendingPathComponent("skydive-st3-swift-conv-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpOut, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpOut) }

        let progressBox = ProgressCollector()
        try Supertonic3ONNXToCoreMLV2Converter.convert(onnxDirectory: onnxDir, outputDirectory: tmpOut) { frac, _ in
            progressBox.record(frac)
        }
        XCTAssertEqual(progressBox.last, 1.0)

        // Stage tokenizer + voice style to match complete bundle layout
        try fm.copyItem(at: onnxDir.appendingPathComponent("unicode_indexer.json"), to: tmpOut.appendingPathComponent("unicode_indexer.json"))
        let stylesDir = tmpOut.appendingPathComponent("voice_styles", isDirectory: true)
        try fm.createDirectory(at: stylesDir, withIntermediateDirectories: true)
        try fm.copyItem(
            at: onnxRefRoot.appendingPathComponent("voice_styles/F4.json"),
            to: stylesDir.appendingPathComponent("F4.json")
        )

        for rel in Supertonic3ANEConfiguration.requiredRelativeFiles {
            XCTAssertTrue(fm.fileExists(atPath: tmpOut.appendingPathComponent(rel).path), "Missing converted artifact: \(rel)")
        }

        let convertedCfg = Supertonic3ANEConfiguration(modelDirectory: tmpOut.path, voice: "F4", defaultLanguage: "en", speed: 1.05)
        XCTAssertTrue(convertedCfg.hasRequiredArtifacts)
        let engine = try Supertonic3CoreMLANEEngine(configuration: convertedCfg)
        let result = try engine.synthesize(text: "Hello from Skydive.", language: "en", voice: "F4", speed: 1.05, seed: 42)
        defer { engine.unloadModels() }

        XCTAssertEqual(result.sampleRate, 44100)
        XCTAssertFalse(result.samples.isEmpty)
        XCTAssertTrue(result.samples.allSatisfy(\.isFinite))
        // Explicit regression guard: old Python LayerNorm overflowed FP16 and hit the 0.5/1.05 = 0.476s NaN fallback.
        XCTAssertGreaterThan(result.durationSeconds, 1.0, "Duration hit or approached the 0.476s NaN fallback: \(result.durationSeconds)s")
        XCTAssertLessThan(result.durationSeconds, 2.5, "Duration unexpectedly long: \(result.durationSeconds)s")
        let rms = sqrt(result.samples.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(result.samples.count))
        XCTAssertGreaterThan(rms, 0.02, "Converted audio should not be silent (rms=\(rms))")

        // Deterministic repeatability with fixed seed
        let repeatResult = try engine.synthesize(text: "Hello from Skydive.", language: "en", voice: "F4", speed: 1.05, seed: 42)
        XCTAssertEqual(result.samples.count, repeatResult.samples.count)
        var dot = 0.0, normA = 0.0, normB = 0.0, maxDiff = 0.0
        for i in 0..<result.samples.count {
            let a = Double(result.samples[i])
            let b = Double(repeatResult.samples[i])
            dot += a * b
            normA += a * a
            normB += b * b
            maxDiff = max(maxDiff, abs(a - b))
        }
        let repeatCosine = dot / max(1e-12, sqrt(normA) * sqrt(normB))
        XCTAssertLessThan(maxDiff, 1e-3, "Fixed-seed synthesis drifted: maxDiff=\(maxDiff)")
        XCTAssertGreaterThan(repeatCosine, 0.999, "Fixed-seed cosine too low: \(repeatCosine)")

        // Speed scaling: faster speed must yield strictly shorter duration
        let slowResult = try engine.synthesize(text: "Hello from Skydive.", language: "en", voice: "F4", speed: 0.8, seed: 42)
        let fastResult = try engine.synthesize(text: "Hello from Skydive.", language: "en", voice: "F4", speed: 1.3, seed: 42)
        XCTAssertLessThan(fastResult.durationSeconds, slowResult.durationSeconds)

        // Longer sentence duration scaling check (proves DurationPredictor_v2 tracks text length accurately)
        let longResult = try engine.synthesize(
            text: "Hello, Supertonic three is running natively on the Apple Neural Engine.",
            language: "en",
            voice: "F4",
            speed: 1.0,
            seed: 42
        )
        XCTAssertTrue(longResult.samples.allSatisfy(\.isFinite))
        XCTAssertGreaterThan(longResult.durationSeconds, 2.5, "Long sentence duration too short: \(longResult.durationSeconds)s")
        XCTAssertLessThan(longResult.durationSeconds, 8.0, "Long sentence duration too long: \(longResult.durationSeconds)s")
    }
}

private final class ProgressCollector: @unchecked Sendable {
    private let lock = NSLock()
    private var values: [Double] = []

    var last: Double? {
        lock.lock()
        defer { lock.unlock() }
        return values.last
    }

    func record(_ v: Double) {
        lock.lock()
        values.append(v)
        lock.unlock()
    }
}
