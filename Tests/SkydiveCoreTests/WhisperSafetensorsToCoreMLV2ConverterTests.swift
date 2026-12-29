import CoreML
import Foundation
import XCTest
@testable import SkydiveCore

final class WhisperSafetensorsToCoreMLV2ConverterTests: XCTestCase {
    // MARK: - 1. HF F16 Non-Stacked (Turbo-like) End-to-End Compile & Inference + State Persistence

    func testConvertHuggingFaceF16NonStackedCompilesAndPersistsState() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let layout = WhisperV2ModelLayout(
            variantName: "tiny-turbo-test",
            nMels: 4,
            dModel: 8,
            dFF: 16,
            nHeads: 2,
            encLayers: 1,
            decLayers: 2,
            audioFrames: 6,
            vocabSize: 10,
            maxDecSeq: 8,
            maxSourcePositions: 10,
            prefillT: 4,
            verifyT: 0,
            stackedState: false,
            quantizeWeightThresholdElements: 32 // keep small conv1 FP16, quantize 8x8+ linears INT8
        )

        let sfURL = dir.appendingPathComponent("model.safetensors")
        try Self.writeSyntheticWhisperSafetensors(to: sfURL, layout: layout, style: .huggingFaceF16)

        let outDir = dir.appendingPathComponent("out-turbo", isDirectory: true)
        final class LockedProgress: @unchecked Sendable {
            private let lock = NSLock()
            private var values: [Double] = []
            var last: Double? { lock.withLock { values.last } }
            func append(_ v: Double) { lock.withLock { values.append(v) } }
        }
        let progressValues = LockedProgress()
        try WhisperSafetensorsToCoreMLV2Converter.convert(
            safetensorsURL: sfURL,
            outputDirectory: outDir,
            layout: layout,
            onProgress: { frac, _ in progressValues.append(frac) }
        )

        XCTAssertEqual(progressValues.last, 1.0)
        XCTAssertTrue(FileManager.default.fileExists(atPath: outDir.appendingPathComponent("AudioEncoder_v2.mlmodelc").path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: outDir.appendingPathComponent("TextDecoder_v2.mlmodelc").path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: outDir.appendingPathComponent("decoder_token_embeddings.bin").path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: outDir.appendingPathComponent("decoder_pos_embeddings.bin").path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: outDir.appendingPathComponent("v2_config.json").path))

        // No temporary .mlpackage directories or build folders left behind.
        let outContents = try FileManager.default.contentsOfDirectory(atPath: outDir.path)
        XCTAssertFalse(outContents.contains { $0.hasSuffix(".mlpackage") })
        let parentContents = try FileManager.default.contentsOfDirectory(atPath: dir.path)
        XCTAssertFalse(parentContents.contains { $0.hasPrefix(".whisper-v2-build-") })

        // Verify v2_config.json schema
        let cfgObj = try JSONSerialization.jsonObject(
            with: Data(contentsOf: outDir.appendingPathComponent("v2_config.json"))
        ) as? [String: Any]
        XCTAssertEqual(cfgObj?["variant"] as? String, "tiny-turbo-test")
        XCTAssertEqual(cfgObj?["dec_layers"] as? Int, 2)
        XCTAssertEqual(cfgObj?["stacked_state"] as? Bool, false)
        XCTAssertEqual(cfgObj?["prefill_t"] as? Int, 4)
        XCTAssertEqual(cfgObj?["verify_t"] as? Int, 0)

        // Verify embedding binary byte sizes
        let tokSize = (try FileManager.default.attributesOfItem(atPath: outDir.appendingPathComponent("decoder_token_embeddings.bin").path)[.size] as? Int)
        let posSize = (try FileManager.default.attributesOfItem(atPath: outDir.appendingPathComponent("decoder_pos_embeddings.bin").path)[.size] as? Int)
        XCTAssertEqual(tokSize, layout.vocabSize * layout.dModel * 2)
        XCTAssertEqual(posSize, layout.maxSourcePositions * layout.dModel * 2)

        // Load & run AudioEncoder_v2
        let encCfg = MLModelConfiguration()
        encCfg.computeUnits = .cpuOnly
        let encModel = try MLModel(contentsOf: outDir.appendingPathComponent("AudioEncoder_v2.mlmodelc"), configuration: encCfg)
        let mel = try makeMultiArray(shape: [1, layout.nMels, 1, 2 * layout.audioFrames], fill: { i in Float16(sin(Double(i) * 0.13) * 0.25) })
        let encOut = try encModel.prediction(from: MLDictionaryFeatureProvider(dictionary: ["melspectrogram_features": mel]))
        let crossK = try XCTUnwrap(encOut.featureValue(for: "cross_k")?.multiArrayValue)
        let crossV = try XCTUnwrap(encOut.featureValue(for: "cross_v")?.multiArrayValue)
        XCTAssertEqual(crossK.shape.map(\.intValue), [layout.decLayers, layout.nHeads, layout.headDim, layout.audioFrames])
        XCTAssertEqual(crossV.shape.map(\.intValue), [layout.decLayers, layout.nHeads, layout.audioFrames, layout.headDim])
        assertAllFinite(crossK)
        assertAllFinite(crossV)

        // Load & run TextDecoder_v2 decode + prefill with MLState persistence check
        let preCfg = MLModelConfiguration()
        preCfg.computeUnits = .cpuOnly
        preCfg.functionName = "prefill"
        let preModel = try MLModel(contentsOf: outDir.appendingPathComponent("TextDecoder_v2.mlmodelc"), configuration: preCfg)

        let decCfg = MLModelConfiguration()
        decCfg.computeUnits = .cpuOnly
        decCfg.functionName = "decode"
        let decModel = try MLModel(contentsOf: outDir.appendingPathComponent("TextDecoder_v2.mlmodelc"), configuration: decCfg)

        let preEmbeds = try makeMultiArray(shape: [1, layout.prefillT, layout.dModel], fill: { i in Float16(cos(Double(i) * 0.2) * 0.2) })
        let preMask = try makeMultiArray(shape: [1, 1, layout.prefillT, layout.maxDecSeq], fill: { _ in Float16(0) })
        let preWrite = try makeMultiArray(shape: [1, 1, layout.maxDecSeq, layout.prefillT], fill: { _ in Float16(0) })
        for t in 0..<layout.prefillT {
            preWrite[[0, 0, NSNumber(value: t), NSNumber(value: t)]] = NSNumber(value: Float(1.0))
        }
        let stateA = decModel.makeState()
        let preOut = try preModel.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "input_embeds": preEmbeds,
                "cross_k": crossK,
                "cross_v": crossV,
                "attention_mask": preMask,
                "write_mask": preWrite,
            ]),
            using: stateA
        )
        let preLogits = try XCTUnwrap(preOut.featureValue(for: "logits")?.multiArrayValue)
        XCTAssertEqual(preLogits.shape.map(\.intValue), [1, 1, layout.vocabSize])
        assertAllFinite(preLogits)

        // Compare decode at pos=1 WITH prior write at pos=0 (stateA) vs FRESH zero state (stateB)
        let step0Emb = try makeMultiArray(shape: [1, 1, layout.dModel], fill: { i in Float16(0.5 * sin(Double(i) * 0.7)) })
        let step1Emb = try makeMultiArray(shape: [1, 1, layout.dModel], fill: { i in Float16(0.4 * cos(Double(i) * 0.5)) })
        let maskPos0 = try makeMultiArray(shape: [1, 1, 1, layout.maxDecSeq], fill: { _ in Float16(-10000) })
        maskPos0[[0, 0, 0, 0]] = 0
        let writePos0 = try makeMultiArray(shape: [1, 1, layout.maxDecSeq, 1], fill: { _ in Float16(0) })
        writePos0[[0, 0, 0, 0]] = 1

        let maskPos01 = try makeMultiArray(shape: [1, 1, 1, layout.maxDecSeq], fill: { _ in Float16(-10000) })
        maskPos01[[0, 0, 0, 0]] = 0
        maskPos01[[0, 0, 0, 1]] = 0
        let writePos1 = try makeMultiArray(shape: [1, 1, layout.maxDecSeq, 1], fill: { _ in Float16(0) })
        writePos1[[0, 0, 0, 1]] = 1

        let stateFilled = decModel.makeState()
        _ = try decModel.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "input_embeds": step0Emb, "cross_k": crossK, "cross_v": crossV,
                "attention_mask": maskPos0, "write_mask": writePos0,
            ]),
            using: stateFilled
        )
        let logitsWithHistory = try XCTUnwrap(
            decModel.prediction(
                from: MLDictionaryFeatureProvider(dictionary: [
                    "input_embeds": step1Emb, "cross_k": crossK, "cross_v": crossV,
                    "attention_mask": maskPos01, "write_mask": writePos1,
                ]),
                using: stateFilled
            ).featureValue(for: "logits")?.multiArrayValue
        )
        assertAllFinite(logitsWithHistory)

        let stateEmpty = decModel.makeState()
        let logitsWithoutHistory = try XCTUnwrap(
            decModel.prediction(
                from: MLDictionaryFeatureProvider(dictionary: [
                    "input_embeds": step1Emb, "cross_k": crossK, "cross_v": crossV,
                    "attention_mask": maskPos01, "write_mask": writePos1,
                ]),
                using: stateEmpty
            ).featureValue(for: "logits")?.multiArrayValue
        )
        assertAllFinite(logitsWithoutHistory)

        var maxDiff: Float = 0
        for i in 0..<layout.vocabSize {
            maxDiff = max(maxDiff, abs(Float(logitsWithHistory[i].doubleValue - logitsWithoutHistory[i].doubleValue)))
        }
        XCTAssertGreaterThan(maxDiff, 1e-4, "MLState KV cache must persist from decode step 0 into step 1")

        // Verify ANE compatibility gate & actual .cpuAndNeuralEngine loading + MLState persistence
        let turboCfg = WhisperCoreMLANEConfiguration(
            variant: .largeV3Turbo,
            modelDirectory: outDir.path,
            allowLegacyV1: false
        )
        XCTAssertTrue(turboCfg.hasANECompatibleDecoderV2StateWrite)

        let anePreCfg = MLModelConfiguration()
        anePreCfg.computeUnits = .cpuAndNeuralEngine
        anePreCfg.functionName = "prefill"
        let anePreModel = try MLModel(contentsOf: outDir.appendingPathComponent("TextDecoder_v2.mlmodelc"), configuration: anePreCfg)

        let aneDecCfg = MLModelConfiguration()
        aneDecCfg.computeUnits = .cpuAndNeuralEngine
        aneDecCfg.functionName = "decode"
        let aneDecModel = try MLModel(contentsOf: outDir.appendingPathComponent("TextDecoder_v2.mlmodelc"), configuration: aneDecCfg)

        let aneState = aneDecModel.makeState()
        let anePreOut = try anePreModel.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "input_embeds": preEmbeds, "cross_k": crossK, "cross_v": crossV,
                "attention_mask": preMask, "write_mask": preWrite,
            ]),
            using: aneState
        )
        assertAllFinite(try XCTUnwrap(anePreOut.featureValue(for: "logits")?.multiArrayValue))
        let aneDecOut = try aneDecModel.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "input_embeds": step1Emb, "cross_k": crossK, "cross_v": crossV,
                "attention_mask": maskPos01, "write_mask": writePos1,
            ]),
            using: aneState
        )
        assertAllFinite(try XCTUnwrap(aneDecOut.featureValue(for: "logits")?.multiArrayValue))
    }

    // MARK: - 2. MLX BF16/F32 Stacked-State + Verify (Large-v3-like)

    func testConvertMLXMixedDTypeStackedStateWithVerifyAndSinusoidalPos() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let layout = WhisperV2ModelLayout(
            variantName: "tiny-large-v3-test",
            nMels: 4,
            dModel: 8,
            dFF: 16,
            nHeads: 2,
            encLayers: 1,
            decLayers: 2,
            audioFrames: 6,
            vocabSize: 10,
            maxDecSeq: 8,
            maxSourcePositions: 10,
            prefillT: 4,
            verifyT: 3,
            stackedState: true,
            quantizeWeightThresholdElements: 32
        )

        let sfURL = dir.appendingPathComponent("weights.safetensors")
        try Self.writeSyntheticWhisperSafetensors(to: sfURL, layout: layout, style: .mlxMixedDType)

        let outDir = dir.appendingPathComponent("out-large", isDirectory: true)
        try WhisperSafetensorsToCoreMLV2Converter.convert(
            safetensorsURL: sfURL,
            outputDirectory: outDir,
            layout: layout
        )

        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuOnly
        let encModel = try MLModel(contentsOf: outDir.appendingPathComponent("AudioEncoder_v2.mlmodelc"), configuration: cfg)
        let mel = try makeMultiArray(shape: [1, layout.nMels, 1, 2 * layout.audioFrames], fill: { i in Float16(sin(Double(i) * 0.21) * 0.2) })
        let encOut = try encModel.prediction(from: MLDictionaryFeatureProvider(dictionary: ["melspectrogram_features": mel]))
        let crossK = try XCTUnwrap(encOut.featureValue(for: "cross_k")?.multiArrayValue)
        let crossV = try XCTUnwrap(encOut.featureValue(for: "cross_v")?.multiArrayValue)
        assertAllFinite(crossK)
        assertAllFinite(crossV)

        // Verify function returns logits for ALL verifyT positions
        let verCfg = MLModelConfiguration()
        verCfg.computeUnits = .cpuOnly
        verCfg.functionName = "verify"
        let verModel = try MLModel(contentsOf: outDir.appendingPathComponent("TextDecoder_v2.mlmodelc"), configuration: verCfg)
        let state = verModel.makeState()

        let vEmb = try makeMultiArray(shape: [1, layout.verifyT, layout.dModel], fill: { i in Float16(cos(Double(i) * 0.3) * 0.25) })
        let vMask = try makeMultiArray(shape: [1, 1, layout.verifyT, layout.maxDecSeq], fill: { _ in Float16(-10000) })
        let vWrite = try makeMultiArray(shape: [1, 1, layout.maxDecSeq, layout.verifyT], fill: { _ in Float16(0) })
        for i in 0..<layout.verifyT {
            for k in 0...i {
                vMask[[0, 0, NSNumber(value: i), NSNumber(value: k)]] = 0
            }
            vWrite[[0, 0, NSNumber(value: i), NSNumber(value: i)]] = 1
        }
        let verOut = try verModel.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "input_embeds": vEmb, "cross_k": crossK, "cross_v": crossV,
                "attention_mask": vMask, "write_mask": vWrite,
            ]),
            using: state
        )
        let vLogits = try XCTUnwrap(verOut.featureValue(for: "logits")?.multiArrayValue)
        XCTAssertEqual(vLogits.shape.map(\.intValue), [1, layout.verifyT, layout.vocabSize])
        assertAllFinite(vLogits)

        // Confirm stacked state `self_k` was actually populated at positions 0..<verifyT
        var nonZeroStateCount = 0
        state.withMultiArray(for: "self_k") { arr in
            for idx in 0..<arr.count where abs(arr[idx].doubleValue) > 1e-6 {
                nonZeroStateCount += 1
            }
        }
        XCTAssertGreaterThan(nonZeroStateCount, 0, "Stacked MLState self_k must be written by verify()")

        // Verify ANE compatibility gate & actual .cpuAndNeuralEngine loading for prefill, decode, and verify
        let largeCfg = WhisperCoreMLANEConfiguration(
            variant: .largeV3,
            modelDirectory: outDir.path,
            allowLegacyV1: false
        )
        XCTAssertTrue(largeCfg.hasANECompatibleDecoderV2StateWrite)

        let anePreCfg = MLModelConfiguration()
        anePreCfg.computeUnits = .cpuAndNeuralEngine
        anePreCfg.functionName = "prefill"
        _ = try MLModel(contentsOf: outDir.appendingPathComponent("TextDecoder_v2.mlmodelc"), configuration: anePreCfg)

        let aneDecCfg = MLModelConfiguration()
        aneDecCfg.computeUnits = .cpuAndNeuralEngine
        aneDecCfg.functionName = "decode"
        _ = try MLModel(contentsOf: outDir.appendingPathComponent("TextDecoder_v2.mlmodelc"), configuration: aneDecCfg)

        let aneVerCfg = MLModelConfiguration()
        aneVerCfg.computeUnits = .cpuAndNeuralEngine
        aneVerCfg.functionName = "verify"
        let aneVerModel = try MLModel(contentsOf: outDir.appendingPathComponent("TextDecoder_v2.mlmodelc"), configuration: aneVerCfg)
        let aneState = aneVerModel.makeState()
        let aneVerOut = try aneVerModel.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "input_embeds": vEmb, "cross_k": crossK, "cross_v": crossV,
                "attention_mask": vMask, "write_mask": vWrite,
            ]),
            using: aneState
        )
        assertAllFinite(try XCTUnwrap(aneVerOut.featureValue(for: "logits")?.multiArrayValue))
        var aneNonZeroStateCount = 0
        aneState.withMultiArray(for: "self_k") { arr in
            for idx in 0..<arr.count where abs(arr[idx].doubleValue) > 1e-6 {
                aneNonZeroStateCount += 1
            }
        }
        XCTAssertGreaterThan(aneNonZeroStateCount, 0, "Stacked MLState self_k must be written by ANE verify()")
    }

    func testANEStateWriteCompatibilityGateDetectsBrokenDecoderAndAllowsValidOrMockBundles() throws {
        let fm = FileManager.default
        let root = try makeTempDir()
        defer { try? fm.removeItem(at: root) }

        let modelsDir = root.appendingPathComponent("models", isDirectory: true)
        let turboDir = modelsDir.appendingPathComponent(DefaultModelID.whisperLargeV3TurboANE.rawValue, isDirectory: true)
        let decDir = turboDir.appendingPathComponent("TextDecoder_v2.mlmodelc", isDirectory: true)
        try fm.createDirectory(at: turboDir.appendingPathComponent("MelSpectrogram.mlmodelc"), withIntermediateDirectories: true)
        try fm.createDirectory(at: turboDir.appendingPathComponent("AudioEncoder_v2.mlmodelc"), withIntermediateDirectories: true)
        try fm.createDirectory(at: decDir, withIntermediateDirectories: true)
        try Data([1]).write(to: turboDir.appendingPathComponent("decoder_token_embeddings.bin"))
        try Data([1]).write(to: turboDir.appendingPathComponent("decoder_pos_embeddings.bin"))
        try Data("{}".utf8).write(to: turboDir.appendingPathComponent("v2_config.json"))
        try Data("{}".utf8).write(to: turboDir.appendingPathComponent("tokenizer.json"))

        let cfg = WhisperCoreMLANEConfiguration(variant: .largeV3Turbo, modelDirectory: turboDir.path, allowLegacyV1: false)
        let manager = SkydiveModelManager(environment: [
            "SKYDIVE_MODELS_DIR": modelsDir.path,
            "SKYDIVE_REPO_ROOT": root.path,
        ])

        // 1. Mock directory without model.mil remains valid (backward compatible with unit tests)
        XCTAssertTrue(cfg.hasANECompatibleDecoderV2StateWrite)
        XCTAssertTrue(manager.status(for: .whisperLargeV3TurboANE).isInstalled)

        // 2. Broken direct write_state without slice_update is rejected
        let brokenMIL = "program(1.3) { func decode() { write_state(data = add_1, input = self_k_0); } }"
        try brokenMIL.write(to: decDir.appendingPathComponent("model.mil"), atomically: true, encoding: .utf8)
        XCTAssertFalse(cfg.hasANECompatibleDecoderV2StateWrite)
        XCTAssertFalse(cfg.hasV2ComputeBoundArtifacts)
        let brokenStatus = manager.status(for: .whisperLargeV3TurboANE)
        XCTAssertFalse(brokenStatus.isInstalled)
        XCTAssertTrue(brokenStatus.missingFiles.contains { $0.contains("incompatible ANE state op") })

        // 3. Valid slice_update + write_state is accepted
        let validMIL = "program(1.3) { func decode() { su = slice_update(x = rs, update = add_1); write_state(data = su, input = self_k_0); } }"
        try validMIL.write(to: decDir.appendingPathComponent("model.mil"), atomically: true, encoding: .utf8)
        XCTAssertTrue(cfg.hasANECompatibleDecoderV2StateWrite)
        XCTAssertTrue(cfg.hasV2ComputeBoundArtifacts)
        XCTAssertTrue(manager.status(for: .whisperLargeV3TurboANE).isInstalled)
    }

    // MARK: - 3. Error & Validation Edge Cases

    func testConverterValidationAndCleanupEdgeCases() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let dummySF = dir.appendingPathComponent("empty.safetensors")
        try Data([1, 2, 3]).write(to: dummySF)
        let outDir = dir.appendingPathComponent("out-err", isDirectory: true)

        // Invalid layouts
        let badHeads = WhisperV2ModelLayout(
            variantName: "bad", nMels: 4, dModel: 10, dFF: 16, nHeads: 4,
            encLayers: 1, decLayers: 1, audioFrames: 4, vocabSize: 8, maxDecSeq: 8, maxSourcePositions: 8, prefillT: 4
        )
        XCTAssertThrowsError(try WhisperSafetensorsToCoreMLV2Converter.convert(safetensorsURL: dummySF, outputDirectory: outDir, layout: badHeads))

        let badVerify = WhisperV2ModelLayout(
            variantName: "bad", nMels: 4, dModel: 8, dFF: 16, nHeads: 2,
            encLayers: 1, decLayers: 1, audioFrames: 4, vocabSize: 8, maxDecSeq: 8, maxSourcePositions: 8, prefillT: 4, verifyT: 1
        )
        XCTAssertThrowsError(try WhisperSafetensorsToCoreMLV2Converter.convert(safetensorsURL: dummySF, outputDirectory: outDir, layout: badVerify))

        let badPrefill = WhisperV2ModelLayout(
            variantName: "bad", nMels: 4, dModel: 8, dFF: 16, nHeads: 2,
            encLayers: 1, decLayers: 1, audioFrames: 4, vocabSize: 8, maxDecSeq: 4, maxSourcePositions: 8, prefillT: 5
        )
        XCTAssertThrowsError(try WhisperSafetensorsToCoreMLV2Converter.convert(safetensorsURL: dummySF, outputDirectory: outDir, layout: badPrefill))

        // Truncated safetensors
        let validTiny = WhisperV2ModelLayout(
            variantName: "tiny", nMels: 4, dModel: 8, dFF: 16, nHeads: 2,
            encLayers: 1, decLayers: 1, audioFrames: 4, vocabSize: 8, maxDecSeq: 8, maxSourcePositions: 8, prefillT: 4
        )
        XCTAssertThrowsError(try WhisperSafetensorsToCoreMLV2Converter.convert(safetensorsURL: dummySF, outputDirectory: outDir, layout: validTiny))

        // Corrupt JSON header
        let badJSON = dir.appendingPathComponent("badjson.safetensors")
        var raw = Data()
        var lenLE = UInt64(5).littleEndian
        withUnsafeBytes(of: &lenLE) { raw.append(contentsOf: $0) }
        raw.append(Data("{bad}".utf8))
        try raw.write(to: badJSON)
        XCTAssertThrowsError(try WhisperSafetensorsToCoreMLV2Converter.convert(safetensorsURL: badJSON, outputDirectory: outDir, layout: validTiny))

        // Missing required tensor
        let missingSF = dir.appendingPathComponent("missing.safetensors")
        let hdr = try JSONSerialization.data(withJSONObject: ["__metadata__": ["format": "pt"]])
        var missingData = Data()
        var hlen = UInt64(hdr.count).littleEndian
        withUnsafeBytes(of: &hlen) { missingData.append(contentsOf: $0) }
        missingData.append(hdr)
        try missingData.write(to: missingSF)
        XCTAssertThrowsError(try WhisperSafetensorsToCoreMLV2Converter.convert(safetensorsURL: missingSF, outputDirectory: outDir, layout: validTiny))

        // Confirm no leftover build directories
        let leftovers = try FileManager.default.contentsOfDirectory(atPath: dir.path).filter { $0.hasPrefix(".whisper-v2-build-") }
        XCTAssertTrue(leftovers.isEmpty, "Temp build dir leaked: \(leftovers)")
    }

    // MARK: - Helpers

    enum SyntheticStyle {
        case huggingFaceF16
        case mlxMixedDType
    }

    static func writeSyntheticWhisperSafetensors(
        to url: URL,
        layout: WhisperV2ModelLayout,
        style: SyntheticStyle
    ) throws {
        var header: [String: Any] = [:]
        var blob = Data()
        var rng: UInt64 = 0x1234_5678_9ABC_DEF0

        func nextFloat(scale: Float) -> Float {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            let u = Float(Double((rng >> 33) & 0x7FFF_FFFF) / Double(0x7FFF_FFFF))
            return (u * 2.0 - 1.0) * scale
        }

        func appendTensor(name: String, shape: [Int], dtype: String, values: [Float]) {
            let start = blob.count
            switch dtype {
            case "F16":
                for v in values {
                    var bits = Float16(v).bitPattern.littleEndian
                    withUnsafeBytes(of: &bits) { blob.append(contentsOf: $0) }
                }
            case "BF16":
                for v in values {
                    var bits = UInt16((v.bitPattern >> 16) & 0xFFFF).littleEndian
                    withUnsafeBytes(of: &bits) { blob.append(contentsOf: $0) }
                }
            default:
                for v in values {
                    var bits = v.bitPattern.littleEndian
                    withUnsafeBytes(of: &bits) { blob.append(contentsOf: $0) }
                }
            }
            let end = blob.count
            header[name] = ["dtype": dtype, "shape": shape, "data_offsets": [start, end]]
        }

        let isHF = (style == .huggingFaceF16)
        let wDType = isHF ? "F16" : "BF16"
        let bDType = isHF ? "F16" : "F32"

        func addRand(name: String, shape: [Int], scale: Float = 0.2, dtype: String? = nil) {
            let count = shape.reduce(1, *)
            let vals = (0..<count).map { _ in nextFloat(scale: scale) }
            appendTensor(name: name, shape: shape, dtype: dtype ?? wDType, values: vals)
        }
        func addOnes(name: String, shape: [Int]) {
            let count = shape.reduce(1, *)
            appendTensor(name: name, shape: shape, dtype: bDType, values: [Float](repeating: 1.0, count: count))
        }
        func addZeros(name: String, shape: [Int]) {
            let count = shape.reduce(1, *)
            appendTensor(name: name, shape: shape, dtype: bDType, values: [Float](repeating: 0.0, count: count))
        }

        let d = layout.dModel
        let ff = layout.dFF
        if isHF {
            addRand(name: "model.encoder.conv1.weight", shape: [d, layout.nMels, 3])
            addZeros(name: "model.encoder.conv1.bias", shape: [d])
            addRand(name: "model.encoder.conv2.weight", shape: [d, d, 3])
            addZeros(name: "model.encoder.conv2.bias", shape: [d])
            addRand(name: "model.encoder.embed_positions.weight", shape: [layout.audioFrames, d], scale: 0.1)
            for i in 0..<layout.encLayers {
                let p = "model.encoder.layers.\(i)"
                addOnes(name: "\(p).self_attn_layer_norm.weight", shape: [d])
                addZeros(name: "\(p).self_attn_layer_norm.bias", shape: [d])
                addRand(name: "\(p).self_attn.q_proj.weight", shape: [d, d])
                addZeros(name: "\(p).self_attn.q_proj.bias", shape: [d])
                addRand(name: "\(p).self_attn.k_proj.weight", shape: [d, d])
                addRand(name: "\(p).self_attn.v_proj.weight", shape: [d, d])
                addZeros(name: "\(p).self_attn.v_proj.bias", shape: [d])
                addRand(name: "\(p).self_attn.out_proj.weight", shape: [d, d])
                addZeros(name: "\(p).self_attn.out_proj.bias", shape: [d])
                addOnes(name: "\(p).final_layer_norm.weight", shape: [d])
                addZeros(name: "\(p).final_layer_norm.bias", shape: [d])
                addRand(name: "\(p).fc1.weight", shape: [ff, d])
                addZeros(name: "\(p).fc1.bias", shape: [ff])
                addRand(name: "\(p).fc2.weight", shape: [d, ff])
                addZeros(name: "\(p).fc2.bias", shape: [d])
            }
            addOnes(name: "model.encoder.layer_norm.weight", shape: [d])
            addZeros(name: "model.encoder.layer_norm.bias", shape: [d])

            addRand(name: "model.decoder.embed_tokens.weight", shape: [layout.vocabSize, d])
            addRand(name: "model.decoder.embed_positions.weight", shape: [layout.maxSourcePositions, d])
            for j in 0..<layout.decLayers {
                let p = "model.decoder.layers.\(j)"
                addOnes(name: "\(p).self_attn_layer_norm.weight", shape: [d])
                addZeros(name: "\(p).self_attn_layer_norm.bias", shape: [d])
                addRand(name: "\(p).self_attn.q_proj.weight", shape: [d, d])
                addZeros(name: "\(p).self_attn.q_proj.bias", shape: [d])
                addRand(name: "\(p).self_attn.k_proj.weight", shape: [d, d])
                addRand(name: "\(p).self_attn.v_proj.weight", shape: [d, d])
                addZeros(name: "\(p).self_attn.v_proj.bias", shape: [d])
                addRand(name: "\(p).self_attn.out_proj.weight", shape: [d, d])
                addZeros(name: "\(p).self_attn.out_proj.bias", shape: [d])
                addOnes(name: "\(p).encoder_attn_layer_norm.weight", shape: [d])
                addZeros(name: "\(p).encoder_attn_layer_norm.bias", shape: [d])
                addRand(name: "\(p).encoder_attn.q_proj.weight", shape: [d, d])
                addZeros(name: "\(p).encoder_attn.q_proj.bias", shape: [d])
                addRand(name: "\(p).encoder_attn.k_proj.weight", shape: [d, d])
                addRand(name: "\(p).encoder_attn.v_proj.weight", shape: [d, d])
                addZeros(name: "\(p).encoder_attn.v_proj.bias", shape: [d])
                addRand(name: "\(p).encoder_attn.out_proj.weight", shape: [d, d])
                addZeros(name: "\(p).encoder_attn.out_proj.bias", shape: [d])
                addOnes(name: "\(p).final_layer_norm.weight", shape: [d])
                addZeros(name: "\(p).final_layer_norm.bias", shape: [d])
                addRand(name: "\(p).fc1.weight", shape: [ff, d])
                addZeros(name: "\(p).fc1.bias", shape: [ff])
                addRand(name: "\(p).fc2.weight", shape: [d, ff])
                addZeros(name: "\(p).fc2.bias", shape: [d])
            }
            addOnes(name: "model.decoder.layer_norm.weight", shape: [d])
            addZeros(name: "model.decoder.layer_norm.bias", shape: [d])
        } else {
            // MLX layout: Conv1d is (out_c, k, in_c) and encoder.embed_positions is omitted.
            addRand(name: "encoder.conv1.weight", shape: [d, 3, layout.nMels])
            addZeros(name: "encoder.conv1.bias", shape: [d])
            addRand(name: "encoder.conv2.weight", shape: [d, 3, d])
            addZeros(name: "encoder.conv2.bias", shape: [d])
            for i in 0..<layout.encLayers {
                let p = "encoder.blocks.\(i)"
                addOnes(name: "\(p).attn_ln.weight", shape: [d])
                addZeros(name: "\(p).attn_ln.bias", shape: [d])
                addRand(name: "\(p).attn.query.weight", shape: [d, d])
                addZeros(name: "\(p).attn.query.bias", shape: [d])
                addRand(name: "\(p).attn.key.weight", shape: [d, d])
                addRand(name: "\(p).attn.value.weight", shape: [d, d])
                addZeros(name: "\(p).attn.value.bias", shape: [d])
                addRand(name: "\(p).attn.out.weight", shape: [d, d])
                addZeros(name: "\(p).attn.out.bias", shape: [d])
                addOnes(name: "\(p).mlp_ln.weight", shape: [d])
                addZeros(name: "\(p).mlp_ln.bias", shape: [d])
                addRand(name: "\(p).mlp1.weight", shape: [ff, d])
                addZeros(name: "\(p).mlp1.bias", shape: [ff])
                addRand(name: "\(p).mlp2.weight", shape: [d, ff])
                addZeros(name: "\(p).mlp2.bias", shape: [d])
            }
            addOnes(name: "encoder.ln_post.weight", shape: [d])
            addZeros(name: "encoder.ln_post.bias", shape: [d])

            addRand(name: "decoder.token_embedding.weight", shape: [layout.vocabSize, d])
            addRand(name: "decoder.positional_embedding", shape: [layout.maxSourcePositions, d])
            for j in 0..<layout.decLayers {
                let p = "decoder.blocks.\(j)"
                addOnes(name: "\(p).attn_ln.weight", shape: [d])
                addZeros(name: "\(p).attn_ln.bias", shape: [d])
                addRand(name: "\(p).attn.query.weight", shape: [d, d])
                addZeros(name: "\(p).attn.query.bias", shape: [d])
                addRand(name: "\(p).attn.key.weight", shape: [d, d])
                addRand(name: "\(p).attn.value.weight", shape: [d, d])
                addZeros(name: "\(p).attn.value.bias", shape: [d])
                addRand(name: "\(p).attn.out.weight", shape: [d, d])
                addZeros(name: "\(p).attn.out.bias", shape: [d])
                addOnes(name: "\(p).cross_attn_ln.weight", shape: [d])
                addZeros(name: "\(p).cross_attn_ln.bias", shape: [d])
                addRand(name: "\(p).cross_attn.query.weight", shape: [d, d])
                addZeros(name: "\(p).cross_attn.query.bias", shape: [d])
                addRand(name: "\(p).cross_attn.key.weight", shape: [d, d])
                addRand(name: "\(p).cross_attn.value.weight", shape: [d, d])
                addZeros(name: "\(p).cross_attn.value.bias", shape: [d])
                addRand(name: "\(p).cross_attn.out.weight", shape: [d, d])
                addZeros(name: "\(p).cross_attn.out.bias", shape: [d])
                addOnes(name: "\(p).mlp_ln.weight", shape: [d])
                addZeros(name: "\(p).mlp_ln.bias", shape: [d])
                addRand(name: "\(p).mlp1.weight", shape: [ff, d])
                addZeros(name: "\(p).mlp1.bias", shape: [ff])
                addRand(name: "\(p).mlp2.weight", shape: [d, ff])
                addZeros(name: "\(p).mlp2.bias", shape: [d])
            }
            addOnes(name: "decoder.ln.weight", shape: [d])
            addZeros(name: "decoder.ln.bias", shape: [d])
        }

        let headerJSON = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var fileData = Data()
        var headerLenLE = UInt64(headerJSON.count).littleEndian
        withUnsafeBytes(of: &headerLenLE) { fileData.append(contentsOf: $0) }
        fileData.append(headerJSON)
        fileData.append(blob)
        try fileData.write(to: url)
    }

    private func makeMultiArray(shape: [Int], fill: (Int) -> Float16) throws -> MLMultiArray {
        let arr = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for i in 0..<arr.count {
            ptr[i] = fill(i)
        }
        return arr
    }

    private func assertAllFinite(_ arr: MLMultiArray, file: StaticString = #filePath, line: UInt = #line) {
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for i in 0..<arr.count {
            XCTAssertTrue(ptr[i].isFinite, "Non-finite element at index \(i): \(ptr[i])", file: file, line: line)
        }
    }

    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-whisper-conv-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }
}
