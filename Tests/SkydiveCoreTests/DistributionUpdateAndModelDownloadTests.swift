import CryptoKit
import Foundation
import XCTest
@testable import SkydiveCore

final class DistributionUpdateAndModelDownloadTests: XCTestCase {
    // MARK: - 1. SemanticVersion

    func testSemanticVersionParsingAndPrecedence() {
        XCTAssertEqual(SemanticVersion.parse("v0.2.0")?.description, "0.2.0")
        XCTAssertEqual(SemanticVersion.parse("0.2.0")?.major, 0)
        XCTAssertEqual(SemanticVersion.parse("1.10.2")?.minor, 10)
        XCTAssertEqual(SemanticVersion.parse("V2.0.0")?.major, 2)

        let alpha = SemanticVersion.parse("1.0.0-alpha.1")!
        let beta = SemanticVersion.parse("1.0.0-beta.1")!
        let beta2 = SemanticVersion.parse("1.0.0-beta.2")!
        let beta10 = SemanticVersion.parse("1.0.0-beta.10")!
        let stable = SemanticVersion.parse("1.0.0")!
        let stableWithBuild = SemanticVersion.parse("1.0.0+build.55")!
        let patch = SemanticVersion.parse("1.0.1")!

        XCTAssertLessThan(alpha, beta)
        XCTAssertLessThan(beta, beta2)
        XCTAssertLessThan(beta2, beta10)
        XCTAssertLessThan(beta10, stable)
        XCTAssertEqual(stable, stableWithBuild)
        XCTAssertFalse(stable < stableWithBuild)
        XCTAssertLessThan(stable, patch)
        XCTAssertLessThan(SemanticVersion.parse("0.9.9")!, SemanticVersion.parse("0.10.0")!)

        // Invalid inputs
        for bad in ["", "   ", "v", "abc", "1.2", "1.2.3.4", "-1.0.0", "1.-2.3", "1.2.x", "1.2.3-", "1.2.3+"] {
            XCTAssertNil(SemanticVersion.parse(bad), "Expected nil for invalid SemVer '\(bad)'")
        }
    }

    // MARK: - 2. SHA256ChecksumVerifier

    func testSHA256VerifierAndSumsParsing() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let emptyURL = dir.appendingPathComponent("empty.bin")
        try Data().write(to: emptyURL)
        XCTAssertEqual(
            try SHA256ChecksumVerifier.sha256Hex(fileURL: emptyURL),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        )

        let abcURL = dir.appendingPathComponent("abc.bin")
        try Data("abc".utf8).write(to: abcURL)
        XCTAssertEqual(
            try SHA256ChecksumVerifier.sha256Hex(fileURL: abcURL),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        )

        // Multi-chunk (> 1 MB) deterministic file hash check against in-memory CryptoKit
        let largeData = Data(repeating: 0x5A, count: 1_500_000)
        let largeURL = dir.appendingPathComponent("large.bin")
        try largeData.write(to: largeURL)
        let expectedLarge = SHA256.hash(data: largeData).map { String(format: "%02x", $0) }.joined()
        XCTAssertEqual(try SHA256ChecksumVerifier.sha256Hex(fileURL: largeURL), expectedLarge)

        // Missing file throws
        XCTAssertThrowsError(try SHA256ChecksumVerifier.sha256Hex(fileURL: dir.appendingPathComponent("missing.bin")))

        // SHA256SUMS.txt parsing edge cases
        let sumsText = """
        # Release checksums
        
        ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  Skydive-v0.2.0-macos-arm64.zip
        e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 *install.sh
        BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD  ./Skydive-v0.2.0-macos-arm64.dmg
        notahash  ignored.bin
        """
        let parsed = SHA256ChecksumVerifier.parseSHA256Sums(sumsText)
        XCTAssertEqual(parsed["Skydive-v0.2.0-macos-arm64.zip"], "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        XCTAssertEqual(parsed["install.sh"], "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        XCTAssertEqual(parsed["Skydive-v0.2.0-macos-arm64.dmg"], "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        XCTAssertNil(parsed["ignored.bin"])
    }

    // MARK: - 3. SkydiveArtifactPaths & Backend Resolution

    func testArtifactPathsOverrideAndFallback() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let modelsDir = dir.appendingPathComponent("models", isDirectory: true)
        let whisperDir = modelsDir.appendingPathComponent("whisper-large-v3-turbo-ane", isDirectory: true)
        let llmDir = modelsDir.appendingPathComponent("qwen3-1.7b-4bit", isDirectory: true)
        try FileManager.default.createDirectory(at: whisperDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: llmDir, withIntermediateDirectories: true)

        for rel in ["MelSpectrogram.mlmodelc", "TextDecoder_v2.mlmodelc", "decoder_token_embeddings.bin", "decoder_pos_embeddings.bin", "v2_config.json", "tokenizer.json", "AudioEncoder.mlmodelc", "CrossKVProjector_v2.mlmodelc"] {
            let itemURL = whisperDir.appendingPathComponent(rel)
            if rel.hasSuffix(".mlmodelc") {
                try FileManager.default.createDirectory(at: itemURL, withIntermediateDirectories: true)
            } else {
                try Data("{}".utf8).write(to: itemURL)
            }
        }
        let llmWeights = llmDir.appendingPathComponent("qwen3_base_instruct_q4_g64.bin")
        let llmTok = llmDir.appendingPathComponent("tokenizer.json")
        try Data([1, 2, 3, 4]).write(to: llmWeights)
        try Data("{}".utf8).write(to: llmTok)

        let env = ["SKYDIVE_MODELS_DIR": modelsDir.path]
        let resolvedWhisper = SkydiveArtifactPaths.resolveLegacyPath(
            "experiments/models/whisper-large-v3-turbo-ane",
            environment: env
        )
        XCTAssertEqual(resolvedWhisper, whisperDir.path)

        let resolvedWeights = SkydiveArtifactPaths.resolveLegacyPath(
            ".build/qwen3_base_instruct_q4_g64.bin",
            environment: env
        )
        XCTAssertEqual(resolvedWeights, llmWeights.path)

        let resolvedTok = SkydiveArtifactPaths.resolveLegacyPath(
            "experiments/models/qwen3-1.7b-4bit/tokenizer.json",
            environment: env
        )
        XCTAssertEqual(resolvedTok, llmTok.path)

        let whisperCfg = WhisperCoreMLANEConfiguration.fromEnvironment(
            ["SKYDIVE_MODELS_DIR": modelsDir.path, "SKYDIVE_STT_ENGINE": "whisper_turbo_ane"]
        )
        XCTAssertEqual(whisperCfg?.modelDirectory, whisperDir.path)

        // Bundled helper resolution inside a synthetic .app
        let fakeApp = dir.appendingPathComponent("Skydive.app", isDirectory: true)
        let helpersDir = fakeApp.appendingPathComponent("Contents/Helpers", isDirectory: true)
        let macosDir = fakeApp.appendingPathComponent("Contents/MacOS", isDirectory: true)
        try FileManager.default.createDirectory(at: helpersDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: macosDir, withIntermediateDirectories: true)
        let plist = """
        <?xml version="1.0" encoding="UTF-8"?>
        <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
        <plist version="1.0"><dict><key>CFBundleIdentifier</key><string>com.test.skydive</string></dict></plist>
        """
        try plist.write(to: fakeApp.appendingPathComponent("Contents/Info.plist"), atomically: true, encoding: .utf8)
        let helperBin = helpersDir.appendingPathComponent("qwen3_metal_single_encoder")
        try Data("#!/bin/sh\n".utf8).write(to: helperBin)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: helperBin.path)

        if let fakeBundle = Bundle(url: fakeApp) {
            let resolved = SkydiveArtifactPaths.resolveBinaryWithSource(
                named: "qwen3_metal_single_encoder",
                legacyRelativePath: ".build/qwen3_metal_single_encoder",
                environment: env,
                bundle: fakeBundle
            )
            XCTAssertEqual(resolved.path, helperBin.path)
            XCTAssertEqual(resolved.source, .appBundle)
        }
    }

    // MARK: - 4. Qwen3SafetensorsToQ4Packer

    func testQwen3SafetensorsPackerRoundTripAndErrorEdgeCases() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let layout = Qwen3Q4ModelLayout(
            hiddenSize: 64,
            intermediateSize: 64,
            numLayers: 1,
            vocabSize: 4,
            groupSize: 64
        )

        // Synthetic safetensors with tied lm_head
        let tiedSrc = dir.appendingPathComponent("tied.safetensors")
        try writeSyntheticQwen3Safetensors(to: tiedSrc, layout: layout, includeExplicitLMHead: false)
        let tiedDst = dir.appendingPathComponent("tied.bin")
        let packerProgress = ProgressRecorder()
        try Qwen3SafetensorsToQ4Packer.pack(sourceURL: tiedSrc, destinationURL: tiedDst, layout: layout) { p in
            packerProgress.record(p)
        }

        let packed = try Data(contentsOf: tiedDst)
        XCTAssertEqual(packed.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 0, as: UInt32.self).littleEndian }, Qwen3SafetensorsToQ4Packer.magicQ4)
        XCTAssertEqual(packed.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 4, as: UInt32.self).littleEndian }, 1)
        XCTAssertEqual(packed.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self).littleEndian }, 64)
        XCTAssertEqual(packed.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 12, as: UInt32.self).littleEndian }, 64)
        XCTAssertEqual(packed.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 16, as: UInt32.self).littleEndian }, 1)
        XCTAssertEqual(packed.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 20, as: UInt32.self).littleEndian }, 4)
        XCTAssertEqual(packed.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 24, as: UInt32.self).littleEndian }, 64)
        XCTAssertEqual(packerProgress.last, 1.0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: tiedDst.appendingPathExtension("tmp").path))

        // Verify first embedding row dequantization (scale=1.0, bias=0.0, nibbles 0..15 repeating)
        let embFirstFP16 = packed.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 32, as: UInt16.self).littleEndian }
        let embSecondFP16 = packed.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 34, as: UInt16.self).littleEndian }
        XCTAssertEqual(Float16(bitPattern: embFirstFP16), Float16(0.0))
        XCTAssertEqual(Float16(bitPattern: embSecondFP16), Float16(1.0))

        // Verify exact half-byte interleaved Q4 nibble packing on synthetic 32-element sequence 0..15, 0..15
        var u32Words: [UInt32] = [0, 0, 0, 0]
        for i in 0..<32 {
            let wordIdx = i / 8
            let nibIdx = i % 8
            let val = UInt32(i % 16)
            u32Words[wordIdx] |= (val << UInt32(nibIdx * 4))
        }
        var u32Data = Data()
        for w in u32Words {
            var le = w.littleEndian
            withUnsafeBytes(of: &le) { u32Data.append(contentsOf: $0) }
        }
        var outNib = [UInt8](repeating: 0, count: 16)
        u32Data.withUnsafeBytes { raw in
            Qwen3SafetensorsToQ4Packer.repackRowQ4(u32Bytes: raw, byteOffset: 0, k: 32, into: &outNib, outOffset: 0)
        }
        for j in 0..<16 {
            let expected = UInt8(j) | (UInt8(j) << 4)
            XCTAssertEqual(outNib[j], expected, "Mismatch at interleaved byte \(j)")
        }

        // Explicit lm_head produces identical size
        let explicitSrc = dir.appendingPathComponent("explicit.safetensors")
        try writeSyntheticQwen3Safetensors(to: explicitSrc, layout: layout, includeExplicitLMHead: true)
        let explicitDst = dir.appendingPathComponent("explicit.bin")
        try Qwen3SafetensorsToQ4Packer.pack(sourceURL: explicitSrc, destinationURL: explicitDst, layout: layout)
        XCTAssertEqual(try Data(contentsOf: explicitDst).count, packed.count)

        // Error edge cases
        let truncated = dir.appendingPathComponent("truncated.safetensors")
        try Data([1, 2, 3]).write(to: truncated)
        XCTAssertThrowsError(try Qwen3SafetensorsToQ4Packer.pack(sourceURL: truncated, destinationURL: dir.appendingPathComponent("out1.bin"), layout: layout))

        let badJSON = dir.appendingPathComponent("badjson.safetensors")
        var badJSONData = Data()
        let len: UInt64 = 5
        var lenLE = len.littleEndian
        withUnsafeBytes(of: &lenLE) { badJSONData.append(contentsOf: $0) }
        badJSONData.append(Data("{bad}".utf8))
        try badJSONData.write(to: badJSON)
        XCTAssertThrowsError(try Qwen3SafetensorsToQ4Packer.pack(sourceURL: badJSON, destinationURL: dir.appendingPathComponent("out2.bin"), layout: layout))

        let badGroup = Qwen3Q4ModelLayout(hiddenSize: 64, intermediateSize: 64, numLayers: 1, vocabSize: 4, groupSize: 48)
        XCTAssertThrowsError(try Qwen3SafetensorsToQ4Packer.pack(sourceURL: tiedSrc, destinationURL: dir.appendingPathComponent("out3.bin"), layout: badGroup))
    }

    // MARK: - 5. SkydiveModelManager

    func testModelManagerDownloadVerifyPackAndFailureCleanup() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let modelsDir = dir.appendingPathComponent("models", isDirectory: true)
        let fakeRepoRoot = dir.appendingPathComponent("no-repo", isDirectory: true)

        let layout = Qwen3Q4ModelLayout(hiddenSize: 64, intermediateSize: 64, numLayers: 1, vocabSize: 4, groupSize: 64)
        let sfURL = dir.appendingPathComponent("fixture.safetensors")
        try writeSyntheticQwen3Safetensors(to: sfURL, layout: layout, includeExplicitLMHead: false)
        let sfData = try Data(contentsOf: sfURL)
        let sfHash = SHA256.hash(data: sfData).map { String(format: "%02x", $0) }.joined()

        let fileA = Data("enc".utf8)
        let fileAHash = SHA256.hash(data: fileA).map { String(format: "%02x", $0) }.joined()
        let cohereTreeJSON = """
        [
          {"type":"file","path":"cohere-transcribe-2.0-nano-ane/CohereEncoder_v2.mlmodelc/model.mil","size":3,"lfs":{"oid":"\(fileAHash)"}},
          {"type":"file","path":"cohere-transcribe-2.0-nano-ane/CohereDecoder_v2.mlmodelc/model.mil","size":3},
          {"type":"file","path":"cohere-transcribe-2.0-nano-ane/decoder_token_embeddings.bin","size":4},
          {"type":"file","path":"cohere-transcribe-2.0-nano-ane/cohere_ane_config.json","size":2},
          {"type":"file","path":"cohere-transcribe-2.0-nano-ane/tokenizer.json","size":2}
        ]
        """
        let qwenTreeJSON = """
        [
          {"type":"file","path":"model.safetensors","size":\(sfData.count),"lfs":{"oid":"\(sfHash)"}}
        ]
        """

        let envWithHF = [
            "SKYDIVE_MODELS_DIR": modelsDir.path,
            "SKYDIVE_REPO_ROOT": fakeRepoRoot.path,
            "SKYDIVE_COHERE2_NANO_V2_HF_REPO": "example/skydive-cohere-v2",
        ]

        let transport = MockModelDownloadTransport(
            jsonResponses: [
                "skydive-cohere-v2/tree/main/cohere-transcribe-2.0-nano-ane": (Data(cohereTreeJSON.utf8), 200),
                "Qwen3-1.7B-4bit/tree": (Data(qwenTreeJSON.utf8), 200),
            ],
            fileResponses: [
                "CohereEncoder_v2.mlmodelc/model.mil": fileA,
                "CohereDecoder_v2.mlmodelc/model.mil": Data("dec".utf8),
                "decoder_token_embeddings.bin": Data([1, 2, 3, 4]),
                "cohere_ane_config.json": Data("{}".utf8),
                "cohere-transcribe-2.0-nano-ane/tokenizer.json": Data("{}".utf8),
                "Qwen3-1.7B-4bit/resolve/main/tokenizer.json": Data("{}".utf8),
                "Qwen3-1.7B-4bit/resolve/main/model.safetensors": sfData,
                "Qwen3-1.7B-4bit/resolve/main/config.json": Data("{}".utf8),
            ]
        )

        let manager = SkydiveModelManager(transport: transport, environment: envWithHF, llmLayout: layout)
        let cohereProgress = ProgressRecorder()
        let cohereStatus = try await manager.downloadModel(.cohere2NanoANE, force: true) { p in
            cohereProgress.record(p.fractionCompleted)
        }
        XCTAssertTrue(cohereStatus.isInstalled)
        XCTAssertEqual(cohereStatus.resolvedSource, .userModelsStore)
        XCTAssertEqual(cohereProgress.last, 1.0)

        let llmStatus = try await manager.downloadModel(.qwen3Instruct1_7BQ4, force: true)
        XCTAssertTrue(llmStatus.isInstalled)
        XCTAssertEqual(llmStatus.resolvedSource, .userModelsStore)
        let installedLLMDir = modelsDir.appendingPathComponent("qwen3-1.7b-4bit")
        XCTAssertTrue(FileManager.default.fileExists(atPath: installedLLMDir.appendingPathComponent("qwen3_base_instruct_q4_g64.bin").path))
        // Raw safetensors must be removed after packing
        XCTAssertFalse(FileManager.default.fileExists(atPath: installedLLMDir.appendingPathComponent("model.safetensors").path))

        // Already installed skip when force == false
        let callsBefore = transport.downloadCallCount
        _ = try await manager.downloadModel(.cohere2NanoANE, force: false)
        XCTAssertEqual(transport.downloadCallCount, callsBefore)

        // Path traversal rejected
        XCTAssertThrowsError(try SkydiveModelManager.validateRelativePath("../escape"))
        XCTAssertThrowsError(try SkydiveModelManager.validateRelativePath("/abs/path"))

        // Checksum mismatch aborts & leaves no staging dirs behind
        let badTransport = MockModelDownloadTransport(
            jsonResponses: [
                "skydive-cohere-v2/tree/main/cohere-transcribe-2.0-nano-ane": (Data("""
                [{"type":"file","path":"cohere-transcribe-2.0-nano-ane/CohereEncoder_v2.mlmodelc/model.mil","size":3,"lfs":{"oid":"0000000000000000000000000000000000000000000000000000000000000000"}}]
                """.utf8), 200),
            ],
            fileResponses: [
                "CohereEncoder_v2.mlmodelc/model.mil": Data("abc".utf8),
            ]
        )
        let badManager = SkydiveModelManager(transport: badTransport, environment: envWithHF, llmLayout: layout)
        do {
            _ = try await badManager.downloadModel(.cohere2NanoANE, force: true)
            XCTFail("Expected checksum mismatch")
        } catch let err as ModelDownloadError {
            if case .checksumMismatch = err {} else { XCTFail("Wrong error: \(err)") }
        }
        let leftoverStaging = (try? FileManager.default.contentsOfDirectory(atPath: modelsDir.path))?
            .filter { $0.hasPrefix(".staging-") } ?? []
        XCTAssertTrue(leftoverStaging.isEmpty, "Staging directory leaked: \(leftoverStaging)")
    }

    func testStartupModelPromptPolicyAndSelectiveDownloadEdgeCases() async throws {
        let missingCohere = ModelArtifactStatus(
            descriptor: .cohere2NanoANE,
            isInstalled: false,
            installedDirectoryPath: nil,
            resolvedSource: .missing,
            missingFiles: ["tokenizer.json"]
        )
        let installedCohere = ModelArtifactStatus(
            descriptor: .cohere2NanoANE,
            isInstalled: true,
            installedDirectoryPath: "/models/cohere",
            resolvedSource: .userModelsStore,
            missingFiles: []
        )
        let missingLLM = ModelArtifactStatus(
            descriptor: .qwen3Instruct1_7BQ4,
            isInstalled: false,
            installedDirectoryPath: nil,
            resolvedSource: .missing,
            missingFiles: ["qwen3_base_instruct_q4_g64.bin"]
        )
        let installedLLM = ModelArtifactStatus(
            descriptor: .qwen3Instruct1_7BQ4,
            isInstalled: true,
            installedDirectoryPath: "/models/qwen",
            resolvedSource: .userModelsStore,
            missingFiles: []
        )

        let missingTTS = ModelArtifactStatus(
            descriptor: .supertonic3ANE,
            isInstalled: false,
            installedDirectoryPath: nil,
            resolvedSource: .missing,
            missingFiles: ["ve_unroll8_fp16.mlmodelc"]
        )
        let installedTTS = ModelArtifactStatus(
            descriptor: .supertonic3ANE,
            isInstalled: true,
            installedDirectoryPath: "/models/supertonic-3-ane",
            resolvedSource: .userModelsStore,
            missingFiles: []
        )

        let missingVAD = ModelArtifactStatus(
            descriptor: .sileroVAD,
            isInstalled: false,
            installedDirectoryPath: nil,
            resolvedSource: .missing,
            missingFiles: ["silero_vad.mlmodelc/model.mil"]
        )
        let installedVAD = ModelArtifactStatus(
            descriptor: .sileroVAD,
            isInstalled: true,
            installedDirectoryPath: "/models/silero-vad-coreml",
            resolvedSource: .userModelsStore,
            missingFiles: []
        )

        // All missing, not suppressed
        XCTAssertTrue(StartupModelPromptPolicy.shouldPresentPrompt(statuses: [missingCohere, missingLLM, missingTTS, missingVAD], userSuppressed: false))
        XCTAssertEqual(
            StartupModelPromptPolicy.defaultSelectedModelIDs(from: [missingCohere, missingLLM, missingTTS, missingVAD]),
            [.cohere2NanoANE, .qwen3Instruct1_7BQ4, .supertonic3ANE, .sileroVAD]
        )
        XCTAssertEqual(
            StartupModelPromptPolicy.estimatedDownloadMB(for: [.cohere2NanoANE, .qwen3Instruct1_7BQ4, .supertonic3ANE, .sileroVAD, .cohere2NanoANE]),
            870 + 950 + 400 + 1
        )

        // Partially missing
        XCTAssertTrue(StartupModelPromptPolicy.shouldPresentPrompt(statuses: [installedCohere, missingLLM, installedTTS, installedVAD], userSuppressed: false))
        XCTAssertEqual(
            StartupModelPromptPolicy.defaultSelectedModelIDs(from: [installedCohere, missingLLM, installedTTS, installedVAD]),
            [.qwen3Instruct1_7BQ4]
        )

        // All installed
        XCTAssertFalse(StartupModelPromptPolicy.shouldPresentPrompt(statuses: [installedCohere, installedLLM, installedTTS, installedVAD], userSuppressed: false))
        XCTAssertEqual(StartupModelPromptPolicy.defaultSelectedModelIDs(from: [installedCohere, installedLLM, installedTTS, installedVAD]), [])

        // Suppressed or empty
        XCTAssertFalse(StartupModelPromptPolicy.shouldPresentPrompt(statuses: [missingCohere, missingLLM], userSuppressed: true))
        XCTAssertFalse(StartupModelPromptPolicy.shouldPresentPrompt(statuses: [], userSuppressed: false))
        XCTAssertEqual(StartupModelPromptPolicy.estimatedDownloadMB(for: []), 0)

        // Selective downloadModels: empty makes 0 calls; duplicate IDs download once & leave unselected untouched
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let modelsDir = dir.appendingPathComponent("models", isDirectory: true)
        let env = [
            "SKYDIVE_MODELS_DIR": modelsDir.path,
            "SKYDIVE_REPO_ROOT": dir.appendingPathComponent("no-repo").path,
            "SKYDIVE_COHERE2_NANO_V2_HF_REPO": "example/skydive-cohere-v2",
        ]
        let cohereTreeJSON = """
        [
          {"type":"file","path":"cohere-transcribe-2.0-nano-ane/CohereEncoder_v2.mlmodelc/model.mil","size":3},
          {"type":"file","path":"cohere-transcribe-2.0-nano-ane/CohereDecoder_v2.mlmodelc/model.mil","size":3},
          {"type":"file","path":"cohere-transcribe-2.0-nano-ane/decoder_token_embeddings.bin","size":4},
          {"type":"file","path":"cohere-transcribe-2.0-nano-ane/cohere_ane_config.json","size":2},
          {"type":"file","path":"cohere-transcribe-2.0-nano-ane/tokenizer.json","size":2}
        ]
        """
        let transport = MockModelDownloadTransport(
            jsonResponses: ["skydive-cohere-v2/tree/main/cohere-transcribe-2.0-nano-ane": (Data(cohereTreeJSON.utf8), 200)],
            fileResponses: [
                "CohereEncoder_v2.mlmodelc/model.mil": Data("enc".utf8),
                "CohereDecoder_v2.mlmodelc/model.mil": Data("dec".utf8),
                "decoder_token_embeddings.bin": Data([1, 2, 3, 4]),
                "cohere_ane_config.json": Data("{}".utf8),
                "cohere-transcribe-2.0-nano-ane/tokenizer.json": Data("{}".utf8),
            ]
        )
        let manager = SkydiveModelManager(transport: transport, environment: env)

        _ = try await manager.downloadModels([], force: true)
        XCTAssertEqual(transport.downloadCallCount, 0)

        let statuses = try await manager.downloadModels([.cohere2NanoANE, .cohere2NanoANE], force: true)
        XCTAssertEqual(transport.downloadCallCount, 5)
        XCTAssertEqual(statuses.first(where: { $0.id == .cohere2NanoANE })?.resolvedSource, .userModelsStore)
        XCTAssertTrue(statuses.first(where: { $0.id == .cohere2NanoANE })?.isInstalled == true)
        XCTAssertFalse(FileManager.default.fileExists(atPath: modelsDir.appendingPathComponent("qwen3-1.7b-4bit").path))
    }

    func testDefaultCohereDownloadUsesOfficialHuggingFaceRepoAndDeletesSafetensors() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let modelsDir = dir.appendingPathComponent("models", isDirectory: true)
        let tinyLayout = Cohere2NanoANEBackendTests.makeTinyCohereLayout()
        let sfURL = dir.appendingPathComponent("cohere.safetensors")
        try Cohere2NanoANEBackendTests.writeSyntheticCohereSafetensors(to: sfURL, layout: tinyLayout)
        let sfData = try Data(contentsOf: sfURL)
        let sfHash = SHA256.hash(data: sfData).map { String(format: "%02x", $0) }.joined()

        let treeJSON = """
        [
          {"type":"file","path":"model.safetensors","size":\(sfData.count),"lfs":{"oid":"\(sfHash)"}}
        ]
        """
        let transport = MockModelDownloadTransport(
            jsonResponses: [
                "CohereLabs/cohere-transcribe-2.0-nano/tree/main": (Data(treeJSON.utf8), 200),
            ],
            fileResponses: [
                "CohereLabs/cohere-transcribe-2.0-nano/resolve/main/tokenizer.json": Data("{}".utf8),
                "CohereLabs/cohere-transcribe-2.0-nano/resolve/main/config.json": Data("{}".utf8),
                "CohereLabs/cohere-transcribe-2.0-nano/resolve/main/generation_config.json": Data("{}".utf8),
                "CohereLabs/cohere-transcribe-2.0-nano/resolve/main/preprocessor_config.json": Data("{}".utf8),
                "CohereLabs/cohere-transcribe-2.0-nano/resolve/main/model.safetensors": sfData,
            ]
        )

        let env = [
            "SKYDIVE_MODELS_DIR": modelsDir.path,
            "SKYDIVE_REPO_ROOT": dir.appendingPathComponent("no-repo").path,
        ]
        let manager = SkydiveModelManager(
            transport: transport,
            environment: env,
            cohere2NanoLayout: tinyLayout
        )

        let status = try await manager.downloadModel(.cohere2NanoANE, force: true)
        XCTAssertTrue(status.isInstalled, "Missing: \(status.missingFiles)")
        XCTAssertEqual(status.resolvedSource, .userModelsStore)
        XCTAssertFalse(FileManager.default.fileExists(atPath: modelsDir.appendingPathComponent("cohere-transcribe-2.0-nano-ane/model.safetensors").path))
        XCTAssertTrue(transport.requestedURLs.contains { $0.contains("huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/main/model.safetensors") })

        // SHA-256 mismatch aborts cleanly and leaves zero .staging-* dirs
        let badTree = """
        [
          {"type":"file","path":"model.safetensors","size":\(sfData.count),"lfs":{"oid":"0000000000000000000000000000000000000000000000000000000000000000"}}
        ]
        """
        let badTransport = MockModelDownloadTransport(
            jsonResponses: [
                "CohereLabs/cohere-transcribe-2.0-nano/tree/main": (Data(badTree.utf8), 200),
            ],
            fileResponses: [
                "CohereLabs/cohere-transcribe-2.0-nano/resolve/main/tokenizer.json": Data("{}".utf8),
                "CohereLabs/cohere-transcribe-2.0-nano/resolve/main/model.safetensors": sfData,
            ]
        )
        let badManager = SkydiveModelManager(transport: badTransport, environment: env, cohere2NanoLayout: tinyLayout)
        do {
            _ = try await badManager.downloadModel(.cohere2NanoANE, force: true)
            XCTFail("Expected checksum mismatch")
        } catch let err as ModelDownloadError {
            if case .checksumMismatch = err {} else { XCTFail("Wrong error: \(err)") }
        }
        let leftoverStaging = (try? FileManager.default.contentsOfDirectory(atPath: modelsDir.path))?
            .filter { $0.hasPrefix(".staging-") } ?? []
        XCTAssertTrue(leftoverStaging.isEmpty, "Staging directory leaked: \(leftoverStaging)")
    }

    func testBuildAppBundleScriptUsesSeparateSwiftBuildProductInvocations() throws {
        let testFileURL = URL(fileURLWithPath: #filePath)
        let repoRoot = testFileURL.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let scriptURL = repoRoot.appendingPathComponent("scripts/build_app_bundle.sh")
        let contents = try String(contentsOf: scriptURL, encoding: .utf8)
        let swiftBuildLines = contents
            .components(separatedBy: .newlines)
            .filter { $0.contains("swift build") }
        XCTAssertFalse(swiftBuildLines.isEmpty)
        for line in swiftBuildLines {
            let productFlagCount = line.components(separatedBy: "--product").count - 1
            XCTAssertLessThanOrEqual(productFlagCount, 1, "Multiple --product flags on one swift build line: \(line)")
        }
        XCTAssertTrue(swiftBuildLines.contains { $0.contains("--product skydive-app") })
        XCTAssertTrue(swiftBuildLines.contains { $0.contains("--product skydive") && !$0.contains("--product skydive-app") })
    }

    func testLocalDevBuildAheadOfGitHubHeadNeverAutoDowngrades() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let localSHA = "581315e296f22ca75102bba29011a3fe745e1116"
        let olderRemoteSHA = "830e17227592f12dbea30a80a427b887d71c8ea6"
        let olderHead = GitCommitInfo(sha: olderRemoteSHA, message: "Older GitHub master", date: "2026-12-30T20:00:00Z")
        let olderManifest = NightlyReleaseManifest(
            tag: "nightly",
            version: "0.4.0",
            commit: "830e172",
            fullCommit: olderRemoteSHA,
            publishedAt: "2026-12-30T20:05:00Z",
            assetName: "Skydive-nightly-macos-arm64.zip",
            sha256: String(repeating: "b", count: 64)
        )

        // 1. Local dev ahead via git merge-base --is-ancestor (exitCode 0) -> .upToDate, never downgrades.
        let aheadUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.5.1", buildNumber: "2", gitCommit: localSHA, repoRootPath: dir.path),
            transport: MockGitHubTransport(
                latestRelease: nil,
                nightlyManifest: olderManifest,
                headCommit: olderHead,
                fileData: [:],
                dataByURL: [:]
            ),
            shell: MockShellRunner(
                outputs: ["merge-base --is-ancestor": ShellCommandResult(exitCode: 0, stdout: "")],
                swiftToolchainAvailable: true
            )
        )
        let aheadPlan = try await aheadUpdater.checkForUpdates(channel: .head)
        XCTAssertFalse(aheadPlan.hasUpdate)
        if case .upToDate(_, _, _, let detail) = aheadPlan.strategy {
            XCTAssertTrue(detail.contains("ahead of GitHub Head"), "Unexpected detail: \(detail)")
        } else {
            XCTFail("Expected .upToDate when local dev is ahead, got \(aheadPlan.strategy)")
        }

        // 2. Remote genuinely newer (same version, merge-base exitCode 1) -> .sourceTarballBuild triggers update.
        let behindUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.4.0", buildNumber: "2", gitCommit: localSHA, repoRootPath: dir.path),
            transport: MockGitHubTransport(
                latestRelease: nil,
                nightlyManifest: nil,
                headCommit: olderHead,
                fileData: [:],
                dataByURL: [:]
            ),
            shell: MockShellRunner(
                outputs: ["merge-base --is-ancestor": ShellCommandResult(exitCode: 1, stdout: "")],
                swiftToolchainAvailable: true
            )
        )
        let behindPlan = try await behindUpdater.checkForUpdates(channel: .head)
        XCTAssertTrue(behindPlan.hasUpdate)

        // 3. forceReinstall: true overrides ahead guard.
        let forcedPlan = try await aheadUpdater.checkForUpdates(channel: .head, forceReinstall: true)
        XCTAssertTrue(forcedPlan.hasUpdate)

        // 4. Higher local SemanticVersion (0.5.1 > 0.4.0) blocks downgrade even with no repoRootPath.
        let newerSemVerUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.5.1", buildNumber: "2", gitCommit: localSHA, repoRootPath: nil),
            transport: MockGitHubTransport(
                latestRelease: nil,
                nightlyManifest: olderManifest,
                headCommit: olderHead,
                fileData: [:],
                dataByURL: [:]
            ),
            shell: MockShellRunner(swiftToolchainAvailable: false)
        )
        let newerSemVerPlan = try await newerSemVerUpdater.checkForUpdates(channel: .head)
        XCTAssertFalse(newerSemVerPlan.hasUpdate)
    }

    func testLocalDevAndInstallScriptsEnforceSingleCanonicalAppBundleRule() throws {
        let testFileURL = URL(fileURLWithPath: #filePath)
        let repoRoot = testFileURL.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()

        let buildScript = try String(contentsOf: repoRoot.appendingPathComponent("scripts/build_app_bundle.sh"), encoding: .utf8)
        XCTAssertTrue(buildScript.contains("if [[ -w \"/Applications\" ]]; then"))
        XCTAssertTrue(buildScript.contains("INSTALL_DIR=\"/Applications\""))
        XCTAssertTrue(buildScript.contains("launchctl bootout"))
        XCTAssertTrue(buildScript.contains("rm -rf \"${OTHER_APP}\""))
        XCTAssertTrue(buildScript.contains("pkill -f 'skydive-update-'"))

        let installScript = try String(contentsOf: repoRoot.appendingPathComponent("scripts/install.sh"), encoding: .utf8)
        XCTAssertTrue(installScript.contains("--local-dev"))
        XCTAssertTrue(installScript.contains("if [[ -w \"/Applications\" ]]; then"))
        XCTAssertTrue(installScript.contains("rm -rf \"${OTHER_APP}\""))
        XCTAssertTrue(installScript.contains("exec \"${BUILD_DEV_SCRIPT}\""))
    }

    // MARK: - 6. UpdateChannel, GitCommitMatcher, GitHubPublicParsers, SkydiveUpdateManager & DetachedAppSwapScriptBuilder

    func testUpdateChannelPersistenceAndParsing() {
        XCTAssertEqual(UpdateChannel.parse("releases"), .releases)
        XCTAssertEqual(UpdateChannel.parse("RELEASE"), .releases)
        XCTAssertEqual(UpdateChannel.parse("stable"), .releases)
        XCTAssertEqual(UpdateChannel.parse("head"), .head)
        XCTAssertEqual(UpdateChannel.parse("Nightly"), .head)
        XCTAssertEqual(UpdateChannel.parse("git"), .head)
        XCTAssertEqual(UpdateChannel.parse("main"), .head)
        XCTAssertEqual(UpdateChannel.parse("master"), .head)
        XCTAssertNil(UpdateChannel.parse(""))
        XCTAssertNil(UpdateChannel.parse("beta"))
        XCTAssertNil(UpdateChannel.parse("auto"))

        let suiteName = "com.skydive.test.updatechannel.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        XCTAssertEqual(UpdateChannel.loadPersisted(defaults: defaults, buildInfo: SkydiveBuildInfo(version: "0.3.2", buildNumber: "2", updateChannel: .releases)), .releases)
        // When unset in UserDefaults, falls back to the running bundle's built-in updateChannel.
        XCTAssertEqual(
            UpdateChannel.loadPersisted(
                defaults: defaults,
                buildInfo: SkydiveBuildInfo(version: "0.3.2", buildNumber: "2", updateChannel: .head)
            ),
            .head
        )
        UpdateChannel.persist(.releases, defaults: defaults)
        XCTAssertEqual(
            UpdateChannel.loadPersisted(
                defaults: defaults,
                buildInfo: SkydiveBuildInfo(version: "0.3.2", buildNumber: "2", updateChannel: .head)
            ),
            .releases
        )
        UpdateChannel.persist(.head, defaults: defaults)
        XCTAssertEqual(UpdateChannel.loadPersisted(defaults: defaults), .head)
        // Env override takes precedence over persisted setting.
        XCTAssertEqual(
            UpdateChannel.resolveCurrent(environment: [UpdateChannel.envKey: "releases"], defaults: defaults),
            .releases
        )
        // Invalid env override falls back to persisted value.
        XCTAssertEqual(
            UpdateChannel.resolveCurrent(environment: [UpdateChannel.envKey: "invalid"], defaults: defaults),
            .head
        )
    }

    func testGitCommitMatcherEdgeCases() {
        XCTAssertTrue(GitCommitMatcher.matches("818ded8", "818ded8abcdef0123456789abcdef0123456789a"))
        XCTAssertTrue(GitCommitMatcher.matches("818DED8ABCDEF0", "818ded8"))
        XCTAssertFalse(GitCommitMatcher.matches("818ded8", "9999999"))
        XCTAssertFalse(GitCommitMatcher.matches(nil, "818ded8"))
        XCTAssertFalse(GitCommitMatcher.matches("unknown", "818ded8"))
        XCTAssertFalse(GitCommitMatcher.matches("", "818ded8"))
        XCTAssertFalse(GitCommitMatcher.matches("818de", "818ded8")) // < 7 chars
        XCTAssertFalse(GitCommitMatcher.matches("818dedz", "818dedz")) // non-hex
        XCTAssertNil(GitCommitMatcher.normalize(String(repeating: "a", count: 41)))
        XCTAssertEqual(GitCommitMatcher.normalize("  AbCdEf1  "), "abcdef1")
    }

    func testGitHubPublicParsersEdgeCases() {
        XCTAssertNoThrow(try GitHubPublicParsers.validateRepositorySlug("F-Stuckmann/skydive"))
        XCTAssertNoThrow(try GitHubPublicParsers.validateRepositorySlug("my_org.1/my-repo.2"))
        for bad in ["", "onlyrepo", "a/b/c", "../evil/repo", "owner/..", "bad slug/repo", "owner/repo?x=1"] {
            XCTAssertThrowsError(try GitHubPublicParsers.validateRepositorySlug(bad), "Expected throw for '\(bad)'")
        }

        XCTAssertEqual(
            GitHubPublicParsers.parseReleaseTag(fromRedirectURL: URL(string: "https://github.com/F-Stuckmann/skydive/releases/tag/v0.3.1")!),
            "v0.3.1"
        )
        XCTAssertEqual(
            GitHubPublicParsers.parseReleaseTag(fromRedirectURL: URL(string: "https://github.com/F-Stuckmann/skydive/releases/tag/v1.0.0%2Bbuild.1")!),
            "v1.0.0+build.1"
        )
        XCTAssertNil(
            GitHubPublicParsers.parseReleaseTag(fromRedirectURL: URL(string: "https://github.com/F-Stuckmann/skydive/releases")!)
        )
        XCTAssertNil(
            GitHubPublicParsers.parseReleaseTag(fromRedirectURL: URL(string: "https://github.com/F-Stuckmann/skydive")!)
        )

        let atomXML = """
        <?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <id>tag:github.com,2008:Grit::Commit/818ded8abcdef0123456789abcdef0123456789a</id>
            <updated>2026-12-29T10:00:00Z</updated>
            <title>Bump version &amp; fix updater</title>
          </entry>
          <entry>
            <id>tag:github.com,2008:Grit::Commit/1111111abcdef0123456789abcdef0123456789a</id>
            <updated>2026-12-28T10:00:00Z</updated>
            <title>Older commit</title>
          </entry>
        </feed>
        """
        let parsedCommit = GitHubPublicParsers.parseLatestCommit(fromAtomFeed: atomXML)
        XCTAssertEqual(parsedCommit?.sha, "818ded8abcdef0123456789abcdef0123456789a")
        XCTAssertEqual(parsedCommit?.shortSHA, "818ded8")
        XCTAssertEqual(parsedCommit?.message, "Bump version & fix updater")
        XCTAssertEqual(parsedCommit?.date, "2026-12-29T10:00:00Z")

        let commitURLAtom = """
        <feed><entry><link href="https://github.com/o/r/commit/abcdef1234567890"/></entry></feed>
        """
        XCTAssertEqual(GitHubPublicParsers.parseLatestCommit(fromAtomFeed: commitURLAtom)?.shortSHA, "abcdef1")
        XCTAssertNil(GitHubPublicParsers.parseLatestCommit(fromAtomFeed: ""))
        XCTAssertNil(GitHubPublicParsers.parseLatestCommit(fromAtomFeed: "<feed></feed>"))

        // Release-body "commit <sha>" extraction
        XCTAssertEqual(
            GitHubPublicParsers.extractCommitSHA(fromText: "Automated Head (Nightly) build for commit a1b2c3d4e5f67890a1b2c3d4e5f67890a1b2c3d4."),
            "a1b2c3d4e5f67890a1b2c3d4e5f67890a1b2c3d4"
        )
        XCTAssertEqual(
            GitHubPublicParsers.extractCommitSHA(fromText: "Commit   ABCDEF1"),
            "abcdef1"
        )
        XCTAssertNil(GitHubPublicParsers.extractCommitSHA(fromText: "commit 12345"))
        XCTAssertNil(GitHubPublicParsers.extractCommitSHA(fromText: "commit not-a-sha"))

        XCTAssertEqual(
            GitHubPublicParsers.selectPreferredMacOSZipName(from: [
                "Skydive-v0.3.1-macos-arm64.dmg",
                "Skydive-v0.3.1-linux-x64.zip",
                "Skydive-v0.3.1-macos-universal.zip",
                "Skydive-v0.3.1-macos-arm64.zip",
            ]),
            "Skydive-v0.3.1-macos-arm64.zip"
        )
        XCTAssertEqual(
            GitHubPublicParsers.selectPreferredMacOSZipName(from: [
                "Skydive-v0.3.1-macos-x86_64.zip",
                "Skydive-v0.3.1-macos-universal.zip",
            ]),
            "Skydive-v0.3.1-macos-universal.zip"
        )
        XCTAssertNil(GitHubPublicParsers.selectPreferredMacOSZipName(from: ["Skydive-v0.3.1-macos-arm64.dmg"]))
    }

    func testBuildInfoParsesUpdateChannelAndFormatsCommit() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let fakeApp = dir.appendingPathComponent("Skydive.app", isDirectory: true)
        try FileManager.default.createDirectory(at: fakeApp.appendingPathComponent("Contents"), withIntermediateDirectories: true)
        let plist = """
        <?xml version="1.0" encoding="UTF-8"?>
        <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
        <plist version="1.0"><dict>
          <key>CFBundleIdentifier</key><string>com.skydive.macos</string>
          <key>CFBundleShortVersionString</key><string>0.3.1</string>
          <key>CFBundleVersion</key><string>5</string>
          <key>SkydiveGitCommit</key><string>818ded8</string>
          <key>SkydiveUpdateChannel</key><string>head</string>
        </dict></plist>
        """
        try plist.write(to: fakeApp.appendingPathComponent("Contents/Info.plist"), atomically: true, encoding: .utf8)

        let bundle = try XCTUnwrap(Bundle(url: fakeApp))
        let info = SkydiveBuildInfo.current(bundle: bundle, environment: [:])
        XCTAssertEqual(info.updateChannel, .head)
        XCTAssertEqual(info.displayVersionWithCommit, "v0.3.1 · 818ded8")

        let unknownCommit = SkydiveBuildInfo(version: "0.3.1", buildNumber: "5", gitCommit: "unknown")
        XCTAssertEqual(unknownCommit.displayVersionWithCommit, "v0.3.1")
    }

    func testUpdateManagerReleasesChannelAndErrorPropagation() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let zipAsset = GitHubReleaseAsset(
            name: "Skydive-v0.3.0-macos-arm64.zip",
            browserDownloadURL: URL(string: "https://example.com/Skydive-v0.3.0-macos-arm64.zip")!,
            size: 100,
            contentType: "application/zip"
        )
        let sumsAsset = GitHubReleaseAsset(
            name: "SHA256SUMS.txt",
            browserDownloadURL: URL(string: "https://example.com/SHA256SUMS.txt")!,
            size: 100,
            contentType: "text/plain"
        )
        let releaseV3 = GitHubReleaseInfo(
            tagName: "v0.3.0",
            name: "Skydive v0.3.0",
            body: "Release notes",
            htmlURL: URL(string: "https://github.com/F-Stuckmann/skydive/releases/tag/v0.3.0")!,
            publishedAt: "2026-12-28T00:00:00Z",
            isDraft: false,
            isPrerelease: false,
            assets: [zipAsset, sumsAsset]
        )

        // 1. Newer GitHub Release selects .releaseArchive
        let ghTransport = MockGitHubTransport(latestRelease: releaseV3, fileData: [:], dataByURL: [:])
        let updater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.2.0", buildNumber: "2", repoRootPath: nil),
            transport: ghTransport,
            shell: MockShellRunner()
        )
        let checkNewer = try await updater.checkForUpdates(channel: .releases)
        if case .releaseArchive(let channel, let tag, _, let asset, let sums, _) = checkNewer.strategy {
            XCTAssertEqual(channel, .releases)
            XCTAssertEqual(tag, "v0.3.0")
            XCTAssertEqual(asset.name, zipAsset.name)
            XCTAssertEqual(sums?.name, sumsAsset.name)
        } else {
            XCTFail("Expected .releaseArchive, got \(checkNewer.strategy)")
        }

        // 2. Same or newer installed version -> .upToDate (never auto-reinstalls)
        let sameUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.3.0", buildNumber: "2"),
            transport: ghTransport,
            shell: MockShellRunner()
        )
        let checkSame = try await sameUpdater.checkForUpdates(channel: .releases)
        XCTAssertFalse(checkSame.hasUpdate)

        let aheadUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.4.0", buildNumber: "2", updateChannel: .releases),
            transport: ghTransport,
            shell: MockShellRunner()
        )
        let checkAhead = try await aheadUpdater.checkForUpdates(channel: .releases)
        XCTAssertFalse(checkAhead.hasUpdate)

        // Switching from a Head (Nightly) build back to Releases installs the latest Release
        // even when Head's VERSION equals or exceeds the Release tag.
        let headEqualSwitchUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.3.0", buildNumber: "2", updateChannel: .head),
            transport: ghTransport,
            shell: MockShellRunner()
        )
        let checkHeadEqualSwitch = try await headEqualSwitchUpdater.checkForUpdates(channel: .releases)
        if case .releaseArchive(let ch, let tag, _, _, _, _) = checkHeadEqualSwitch.strategy {
            XCTAssertEqual(ch, .releases)
            XCTAssertEqual(tag, "v0.3.0")
        } else {
            XCTFail("Expected .releaseArchive when switching from .head (equal version) to .releases")
        }

        let headAheadSwitchUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.4.0", buildNumber: "2", updateChannel: .head),
            transport: ghTransport,
            shell: MockShellRunner()
        )
        let checkHeadAheadSwitch = try await headAheadSwitchUpdater.checkForUpdates(channel: .releases)
        if case .releaseArchive(let ch, let tag, _, _, _, _) = checkHeadAheadSwitch.strategy {
            XCTAssertEqual(ch, .releases)
            XCTAssertEqual(tag, "v0.3.0")
        } else {
            XCTFail("Expected .releaseArchive when switching from .head (ahead version) to .releases")
        }

        let releasesSameUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.3.0", buildNumber: "2", updateChannel: .releases),
            transport: ghTransport,
            shell: MockShellRunner()
        )
        let checkReleasesSame = try await releasesSameUpdater.checkForUpdates(channel: .releases)
        XCTAssertFalse(checkReleasesSame.hasUpdate)

        // 3. Prerelease version upgrades to stable release of same core version
        let preUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.3.0-nightly.1", buildNumber: "2"),
            transport: ghTransport,
            shell: MockShellRunner()
        )
        let checkPre = try await preUpdater.checkForUpdates(channel: .releases)
        XCTAssertTrue(checkPre.hasUpdate)

        // 4. No releases published -> .upToDate
        let noReleaseUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.3.0", buildNumber: "2"),
            transport: MockGitHubTransport(latestRelease: nil, fileData: [:], dataByURL: [:]),
            shell: MockShellRunner()
        )
        let checkEmpty = try await noReleaseUpdater.checkForUpdates(channel: .releases)
        XCTAssertFalse(checkEmpty.hasUpdate)

        // 5. Network/HTTP error MUST throw (never swallowed into .upToDate)
        let failingUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.3.0", buildNumber: "2"),
            transport: MockGitHubTransport(
                latestRelease: nil,
                releaseError: SkydiveUpdateError.httpError(statusCode: 503, url: "https://github.com/F-Stuckmann/skydive/releases/latest"),
                fileData: [:],
                dataByURL: [:]
            ),
            shell: MockShellRunner()
        )
        do {
            _ = try await failingUpdater.checkForUpdates(channel: .releases)
            XCTFail("Expected HTTP error to propagate")
        } catch let err as SkydiveUpdateError {
            if case .httpError(let code, _) = err {
                XCTAssertEqual(code, 503)
            } else {
                XCTFail("Unexpected error: \(err)")
            }
        }

        // 6. Release download rejects SHA-256 mismatch and cleans up temp workDir
        let beforeTemp = Set((try? FileManager.default.contentsOfDirectory(atPath: FileManager.default.temporaryDirectory.path)) ?? [])
        let badSums = "0000000000000000000000000000000000000000000000000000000000000000  Skydive-v0.3.0-macos-arm64.zip\n"
        let mismatchUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.2.0", buildNumber: "2"),
            transport: MockGitHubTransport(
                latestRelease: releaseV3,
                fileData: [zipAsset.browserDownloadURL: Data("fake-zip".utf8)],
                dataByURL: [sumsAsset.browserDownloadURL: (Data(badSums.utf8), 200)]
            ),
            shell: MockShellRunner()
        )
        do {
            _ = try await mismatchUpdater.performUpdate(
                plan: checkNewer,
                targetAppURL: dir.appendingPathComponent("Skydive.app"),
                launchDetachedSwap: false
            )
            XCTFail("Expected checksum mismatch")
        } catch let err as SkydiveUpdateError {
            if case .checksumMismatch = err {} else { XCTFail("Wrong error: \(err)") }
        }
        let afterTemp = Set((try? FileManager.default.contentsOfDirectory(atPath: FileManager.default.temporaryDirectory.path)) ?? [])
        let leaked = afterTemp.subtracting(beforeTemp).filter { $0.hasPrefix("skydive-update-") }
        XCTAssertTrue(leaked.isEmpty, "Updater temp dirs leaked: \(leaked)")
    }

    func testUpdateManagerHeadNightlyChannelAndSourceTarballBuild() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let headSHA = "a1b2c3d4e5f67890a1b2c3d4e5f67890a1b2c3d4"
        let oldSHA = "1111111222222222333333334444444455555555"
        let headCommit = GitCommitInfo(sha: headSHA, message: "Latest commit", date: "2026-12-29T12:00:00Z")
        let nightlyManifest = NightlyReleaseManifest(
            tag: "nightly",
            version: "0.3.1",
            commit: "a1b2c3d",
            fullCommit: headSHA,
            publishedAt: "2026-12-29T12:05:00Z",
            assetName: "Skydive-nightly-macos-arm64.zip",
            sha256: String(repeating: "a", count: 64)
        )

        // 1. Prebuilt nightly matches HEAD -> .releaseArchive (works with NO Swift toolchain)
        let nightlyUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.3.1", buildNumber: "2", gitCommit: "1111111"),
            transport: MockGitHubTransport(
                latestRelease: nil,
                nightlyManifest: nightlyManifest,
                headCommit: headCommit,
                fileData: [:],
                dataByURL: [:]
            ),
            shell: MockShellRunner(swiftToolchainAvailable: false)
        )
        let nightlyPlan = try await nightlyUpdater.checkForUpdates(channel: .head)
        if case .releaseArchive(let channel, let tag, _, let asset, _, let sha) = nightlyPlan.strategy {
            XCTAssertEqual(channel, .head)
            XCTAssertEqual(tag, "Head (a1b2c3d)")
            XCTAssertEqual(asset.name, "Skydive-nightly-macos-arm64.zip")
            XCTAssertEqual(sha, String(repeating: "a", count: 64))
        } else {
            XCTFail("Expected nightly .releaseArchive, got \(nightlyPlan.strategy)")
        }

        // 2. Installed commit matches nightly -> .upToDate
        let currentNightlyUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.3.1", buildNumber: "2", gitCommit: "a1b2c3d"),
            transport: MockGitHubTransport(
                latestRelease: nil,
                nightlyManifest: nightlyManifest,
                headCommit: headCommit,
                fileData: [:],
                dataByURL: [:]
            ),
            shell: MockShellRunner(swiftToolchainAvailable: false)
        )
        let currentNightlyPlan = try await currentNightlyUpdater.checkForUpdates(channel: .head)
        XCTAssertFalse(currentNightlyPlan.hasUpdate)

        // 3. Unknown or nil gitCommit triggers update instead of falsely reporting up to date
        let unknownCommitUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.3.1", buildNumber: "2", gitCommit: "unknown"),
            transport: MockGitHubTransport(
                latestRelease: nil,
                nightlyManifest: nightlyManifest,
                headCommit: headCommit,
                fileData: [:],
                dataByURL: [:]
            ),
            shell: MockShellRunner(swiftToolchainAvailable: false)
        )
        let unknownCommitPlan = try await unknownCommitUpdater.checkForUpdates(channel: .head)
        XCTAssertTrue(unknownCommitPlan.hasUpdate)

        // 4. HEAD ahead of nightly + Swift toolchain -> .sourceTarballBuild & staged build invocation
        let staleNightly = NightlyReleaseManifest(
            tag: "nightly",
            version: "0.3.1",
            commit: "1111111",
            fullCommit: oldSHA,
            assetName: "Skydive-nightly-macos-arm64.zip"
        )
        let tarballURL = URL(string: "https://github.com/F-Stuckmann/skydive/archive/\(headSHA).tar.gz")!
        let recordedShell = RecordingShellRunner(swiftToolchainAvailable: true) { executable, arguments, _ in
            if executable == "/usr/bin/tar", let idx = arguments.firstIndex(of: "-C"), idx + 1 < arguments.count {
                let srcRoot = URL(fileURLWithPath: arguments[idx + 1]).appendingPathComponent("skydive-\(headSHA)")
                try FileManager.default.createDirectory(at: srcRoot.appendingPathComponent("scripts"), withIntermediateDirectories: true)
                try Data("#!/bin/sh\n".utf8).write(to: srcRoot.appendingPathComponent("scripts/build_app_bundle.sh"))
            }
            if executable == "/bin/bash", let idx = arguments.firstIndex(of: "--install-dir"), idx + 1 < arguments.count {
                let stagedApp = URL(fileURLWithPath: arguments[idx + 1]).appendingPathComponent("Skydive.app/Contents/MacOS")
                try FileManager.default.createDirectory(at: stagedApp, withIntermediateDirectories: true)
                let bin = stagedApp.appendingPathComponent("skydive-app")
                try Data("#!/bin/sh\n".utf8).write(to: bin)
                try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: bin.path)
            }
            return ShellCommandResult(exitCode: 0, stdout: "")
        }
        let sourceUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.3.1", buildNumber: "2", gitCommit: "1111111"),
            transport: MockGitHubTransport(
                latestRelease: nil,
                nightlyManifest: staleNightly,
                headCommit: headCommit,
                fileData: [tarballURL: Data("fake-tarball".utf8)],
                dataByURL: [:]
            ),
            shell: recordedShell
        )
        let srcPlan = try await sourceUpdater.checkForUpdates(channel: .head)
        if case .sourceTarballBuild(let commit, let url, _) = srcPlan.strategy {
            XCTAssertEqual(commit.shortSHA, "a1b2c3d")
            XCTAssertEqual(url, tarballURL)
        } else {
            XCTFail("Expected .sourceTarballBuild, got \(srcPlan.strategy)")
        }

        let targetApp = dir.appendingPathComponent("Skydive.app")
        let outcome = try await sourceUpdater.performUpdate(
            plan: srcPlan,
            targetAppURL: targetApp,
            launchDetachedSwap: false
        )
        XCTAssertEqual(outcome, .relaunchScheduled(targetAppPath: targetApp.path))
        let buildCall = try XCTUnwrap(recordedShell.calls.first(where: { $0.executable == "/bin/bash" }))
        XCTAssertTrue(buildCall.arguments.contains("--release-bundle"))
        if let signIdx = buildCall.arguments.firstIndex(of: "--sign-identity"), signIdx + 1 < buildCall.arguments.count {
            XCTAssertEqual(buildCall.arguments[signIdx + 1], "local")
        } else {
            XCTFail("Missing --sign-identity local argument")
        }
        XCTAssertTrue(buildCall.arguments.contains("--no-launch-agent"))
        XCTAssertTrue(buildCall.arguments.contains("--commit"))
        XCTAssertTrue(buildCall.arguments.contains("a1b2c3d"))
        XCTAssertTrue(buildCall.arguments.contains("--channel"))
        XCTAssertTrue(buildCall.arguments.contains("head"))
        XCTAssertTrue(buildCall.arguments.contains("--scratch-path"))
        XCTAssertEqual(buildCall.environment?["CI"], "1")
        // Verify install-dir was a staging directory, NOT the live targetApp parent dir.
        if let instIdx = buildCall.arguments.firstIndex(of: "--install-dir"), instIdx + 1 < buildCall.arguments.count {
            XCTAssertNotEqual(buildCall.arguments[instIdx + 1], targetApp.deletingLastPathComponent().path)
        } else {
            XCTFail("Missing --install-dir argument")
        }

        // 5. Stale nightly behind HEAD + no Swift toolchain -> MUST throw (never serve stale nightly)
        let staleNoToolchainUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.3.1", buildNumber: "2", gitCommit: "1111111"),
            transport: MockGitHubTransport(
                latestRelease: nil,
                nightlyManifest: staleNightly,
                headCommit: headCommit,
                fileData: [:],
                dataByURL: [:]
            ),
            shell: MockShellRunner(swiftToolchainAvailable: false)
        )
        do {
            _ = try await staleNoToolchainUpdater.checkForUpdates(channel: .head)
            XCTFail("Expected noUpdateSourceAvailable when nightly is behind HEAD and no Swift toolchain is installed")
        } catch let err as SkydiveUpdateError {
            if case .noUpdateSourceAvailable(let detail) = err {
                XCTAssertTrue(detail.contains("1111111"), "Expected stale nightly commit in message: \(detail)")
                XCTAssertTrue(detail.contains("a1b2c3d"), "Expected HEAD commit in message: \(detail)")
            } else {
                XCTFail("Wrong error: \(err)")
            }
        }

        // 6. Stale nightly behind HEAD + no Swift toolchain, but installed commit already matches HEAD -> .upToDate
        let alreadyHeadStaleNightlyUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.3.1", buildNumber: "2", gitCommit: "a1b2c3d"),
            transport: MockGitHubTransport(
                latestRelease: nil,
                nightlyManifest: staleNightly,
                headCommit: headCommit,
                fileData: [:],
                dataByURL: [:]
            ),
            shell: MockShellRunner(swiftToolchainAvailable: false)
        )
        let alreadyHeadPlan = try await alreadyHeadStaleNightlyUpdater.checkForUpdates(channel: .head)
        XCTAssertFalse(alreadyHeadPlan.hasUpdate)

        // 7. No nightly release + no Swift toolchain -> throws clear .noUpdateSourceAvailable
        let noSourceUpdater = SkydiveUpdateManager(
            buildInfo: SkydiveBuildInfo(version: "0.3.1", buildNumber: "2", gitCommit: "1111111"),
            transport: MockGitHubTransport(
                latestRelease: nil,
                nightlyManifest: nil,
                headCommit: headCommit,
                fileData: [:],
                dataByURL: [:]
            ),
            shell: MockShellRunner(swiftToolchainAvailable: false)
        )
        do {
            _ = try await noSourceUpdater.checkForUpdates(channel: .head)
            XCTFail("Expected noUpdateSourceAvailable error")
        } catch let err as SkydiveUpdateError {
            if case .noUpdateSourceAvailable = err {} else { XCTFail("Wrong error: \(err)") }
        }
    }

    func testNightlyWorkflowAndInstallScriptHeadContract() throws {
        let testFileURL = URL(fileURLWithPath: #filePath)
        let repoRoot = testFileURL.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()

        let workflow = try String(contentsOf: repoRoot.appendingPathComponent(".github/workflows/nightly.yml"), encoding: .utf8)
        XCTAssertTrue(workflow.contains("concurrency:"))
        XCTAssertTrue(workflow.contains("cancel-in-progress: true"))
        XCTAssertTrue(workflow.contains("git tag -f nightly"))
        XCTAssertTrue(workflow.contains("git push -f origin refs/tags/nightly"))
        XCTAssertTrue(workflow.contains("target_commitish:"))
        XCTAssertTrue(workflow.contains("dist/release/nightly/install.sh"))
        XCTAssertTrue(workflow.contains("dist/release/nightly/nightly.json"))

        let installScript = try String(contentsOf: repoRoot.appendingPathComponent("scripts/install.sh"), encoding: .utf8)
        XCTAssertTrue(installScript.contains("--channel"))
        XCTAssertTrue(installScript.contains("TAG=\"nightly\""))
        XCTAssertTrue(installScript.contains("releases/download/nightly/nightly.json"))
        XCTAssertTrue(installScript.contains("com.skydive.macos.updateChannel"))

        let releaseScript = try String(contentsOf: repoRoot.appendingPathComponent("scripts/build_release_bundle.sh"), encoding: .utf8)
        XCTAssertTrue(releaseScript.contains("--commit \"${SHORT_COMMIT}\""))

        let releaseWorkflow = try String(contentsOf: repoRoot.appendingPathComponent(".github/workflows/release.yml"), encoding: .utf8)
        XCTAssertTrue(releaseWorkflow.contains("fetch-depth: 0"))
        XCTAssertTrue(releaseWorkflow.contains("make_latest:"))
        XCTAssertTrue(releaseWorkflow.contains("Skydive ${{ steps.ver.outputs.tag }}"))

        XCTAssertTrue(installScript.contains("/releases/latest"))
        XCTAssertTrue(installScript.contains("releases.atom"))
        XCTAssertTrue(installScript.contains("SHA256SUMS.txt"))
    }

    func testParseReleaseTagsAndSelectLatestStableSemVer() {
        let atomXML = """
        <?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <link rel="alternate" type="text/html" href="https://github.com/F-Stuckmann/skydive/releases/tag/nightly"/>
            <title>Skydive Head (Nightly)</title>
          </entry>
          <entry>
            <link rel="alternate" type="text/html" href="https://github.com/F-Stuckmann/skydive/releases/tag/v0.4.0-rc.1"/>
            <title>v0.4.0-rc.1</title>
          </entry>
          <entry>
            <link rel="alternate" type="text/html" href="https://github.com/F-Stuckmann/skydive/releases/tag/v0.3.2"/>
            <title>Skydive v0.3.2</title>
          </entry>
          <entry>
            <link rel="alternate" type="text/html" href="https://github.com/F-Stuckmann/skydive/releases/tag/v0.3.4"/>
            <title>Skydive v0.3.4</title>
          </entry>
          <entry>
            <link rel="alternate" type="text/html" href="https://github.com/F-Stuckmann/skydive/releases/tag/v0.3.4"/>
            <title>Duplicate v0.3.4</title>
          </entry>
          <entry>
            <link rel="alternate" type="text/html" href="https://github.com/F-Stuckmann/skydive/releases/tag/v1.0.0%2Bbuild.1"/>
            <title>Build meta</title>
          </entry>
          <entry>
            <title>0.3.3</title>
          </entry>
          <entry>
            <title>Not A Tag</title>
          </entry>
        </feed>
        """
        let parsed = GitHubPublicParsers.parseReleaseTags(fromAtomFeed: atomXML)
        XCTAssertEqual(parsed, ["nightly", "v0.4.0-rc.1", "v0.3.2", "v0.3.4", "v1.0.0+build.1", "0.3.3"])

        let stable = GitHubPublicParsers.selectLatestStableSemVerTags(from: parsed + ["0.3.4", "v0.3.10"])
        XCTAssertEqual(stable, ["v1.0.0+build.1", "v0.3.10", "v0.3.4", "0.3.3", "v0.3.2"])

        XCTAssertEqual(GitHubPublicParsers.parseReleaseTags(fromAtomFeed: ""), [])
        XCTAssertEqual(GitHubPublicParsers.parseReleaseTags(fromAtomFeed: "<feed></feed>"), [])
        XCTAssertEqual(GitHubPublicParsers.selectLatestStableSemVerTags(from: ["nightly", "v0.4.0-beta.1", "bad"]), [])
    }

    func testMajorMinorGitHubReleasePolicyAndWorkflowEnforcement() throws {
        // SemanticVersion.isMajorMinorRelease edge cases
        for valid in ["0.4.0", "0.5.0", "0.6.0", "0.7.0", "1.0.0", "v2.12.0"] {
            let parsed = try XCTUnwrap(SemanticVersion.parse(valid), "Expected valid SemVer: \(valid)")
            XCTAssertTrue(parsed.isMajorMinorRelease, "Expected major.minor release: \(valid)")
        }
        for invalid in ["0.5.1", "0.5.5", "0.7.1", "1.0.1", "0.7.0-beta.1", "0.7.0-nightly.1", "0.7.0+build.2"] {
            let parsed = try XCTUnwrap(SemanticVersion.parse(invalid), "Expected valid SemVer: \(invalid)")
            XCTAssertFalse(parsed.isMajorMinorRelease, "Expected non-major.minor release: \(invalid)")
        }

        // GitHubPublicParsers.isTrackedMajorMinorReleaseTag edge cases
        for validTag in ["v0.4.0", "v0.5.0", "v0.6.0", "v0.7.0", "v1.0.0"] {
            XCTAssertTrue(GitHubPublicParsers.isTrackedMajorMinorReleaseTag(validTag), "Expected tracked tag: \(validTag)")
        }
        for invalidTag in ["", "   ", "nightly", "0.7.0", "V0.7.0", "v0.5.1", "v0.5.5", "v0.7.0-rc.1", "v0.7.0+1", "v0.7", "v00.7.0", "v0.07.0", "v0.7.00"] {
            XCTAssertFalse(GitHubPublicParsers.isTrackedMajorMinorReleaseTag(invalidTag), "Expected rejected tag: \(invalidTag)")
        }

        // Workflow, release script, and README enforcement
        let testFileURL = URL(fileURLWithPath: #filePath)
        let repoRoot = testFileURL.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()

        let releaseWorkflow = try String(contentsOf: repoRoot.appendingPathComponent(".github/workflows/release.yml"), encoding: .utf8)
        XCTAssertTrue(releaseWorkflow.contains("- 'v*.*.0'"))
        XCTAssertFalse(releaseWorkflow.contains("- 'v*'"))
        XCTAssertTrue(releaseWorkflow.contains(#"r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.0""#))
        XCTAssertTrue(releaseWorkflow.contains("endsWith(github.ref, '.0')"))

        let releaseScript = try String(contentsOf: repoRoot.appendingPathComponent("scripts/build_release_bundle.sh"), encoding: .utf8)
        XCTAssertTrue(releaseScript.contains("^(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.0$"))

        let readme = try String(contentsOf: repoRoot.appendingPathComponent("README.md"), encoding: .utf8)
        XCTAssertTrue(readme.contains("## Download & Install (`v0.8.0`)"))
        XCTAssertTrue(readme.contains("### Direct Downloads (`v0.8.0`)"))
        XCTAssertTrue(readme.contains("/releases/tag/v0.8.0"))
        for hiddenVersion in ["v0.5.0", "v0.5.1", "v0.5.2", "v0.5.3", "v0.5.4", "v0.5.5", "v0.6.0", "v0.7.0"] {
            XCTAssertFalse(readme.contains("/releases/tag/\(hiddenVersion)"), "README should not advertise \(hiddenVersion)")
            XCTAssertFalse(readme.contains("/releases/download/\(hiddenVersion)"), "README should not link \(hiddenVersion)")
        }
    }

    func testLiveGitHubReleaseTransportMultiSourceDiscovery() async throws {
        let repo = "F-Stuckmann/skydive"
        let sha34 = String(repeating: "a", count: 64)
        let sha32 = String(repeating: "b", count: 64)
        let sha35 = String(repeating: "c", count: 64)
        let sums34 = "\(sha34)  Skydive-v0.3.4-macos-arm64.zip\n"
        let sums32 = "\(sha32)  Skydive-v0.3.2-macos-arm64.zip\n"
        let sums35 = "\(sha35)  Skydive-v0.3.5-macos-arm64.zip\n"

        // 1. Normal /releases/latest + SHA256SUMS.txt populates asset.sha256
        let normalTransport = LiveGitHubReleaseTransport(
            downloader: MockModelDownloadTransport(
                jsonResponses: [
                    "/releases.atom": (Data("<feed><entry><link href=\"https://github.com/\(repo)/releases/tag/v0.3.4\"/></entry></feed>".utf8), 200),
                    "/releases/download/v0.3.4/SHA256SUMS.txt": (Data(sums34.utf8), 200),
                ],
                fileResponses: [:]
            ),
            noRedirectFetcher: { url, _, _ in
                if url.path.hasSuffix("/releases/latest") {
                    return (302, "https://github.com/\(repo)/releases/tag/v0.3.4")
                }
                return (404, nil)
            }
        )
        let rel1 = try await normalTransport.fetchLatestRelease(repository: repo, headers: [:])
        XCTAssertEqual(rel1?.tagName, "v0.3.4")
        XCTAssertEqual(rel1?.preferredMacOSZipAsset?.name, "Skydive-v0.3.4-macos-arm64.zip")
        XCTAssertEqual(rel1?.preferredMacOSZipAsset?.sha256, sha34)

        // 2. Stale /releases/latest (v0.3.2) overridden by higher complete stable release (v0.3.4) in releases.atom
        let staleRedirectTransport = LiveGitHubReleaseTransport(
            downloader: MockModelDownloadTransport(
                jsonResponses: [
                    "/releases.atom": (Data("<feed><entry><link href=\"https://github.com/\(repo)/releases/tag/v0.3.4\"/></entry><entry><link href=\"https://github.com/\(repo)/releases/tag/v0.3.2\"/></entry></feed>".utf8), 200),
                    "/releases/download/v0.3.4/SHA256SUMS.txt": (Data(sums34.utf8), 200),
                    "/releases/download/v0.3.2/SHA256SUMS.txt": (Data(sums32.utf8), 200),
                ],
                fileResponses: [:]
            ),
            noRedirectFetcher: { url, _, _ in
                if url.path.hasSuffix("/releases/latest") {
                    return (302, "https://github.com/\(repo)/releases/tag/v0.3.2")
                }
                return (404, nil)
            }
        )
        let rel2 = try await staleRedirectTransport.fetchLatestRelease(repository: repo, headers: [:])
        XCTAssertEqual(rel2?.tagName, "v0.3.4")
        XCTAssertEqual(rel2?.preferredMacOSZipAsset?.sha256, sha34)

        // 3. Tag-only / mid-upload v0.3.5 in releases.atom (404 assets) skipped cleanly for complete v0.3.4
        let midUploadTransport = LiveGitHubReleaseTransport(
            downloader: MockModelDownloadTransport(
                jsonResponses: [
                    "/releases.atom": (Data("<feed><entry><link href=\"https://github.com/\(repo)/releases/tag/v0.3.5\"/></entry><entry><link href=\"https://github.com/\(repo)/releases/tag/v0.3.4\"/></entry></feed>".utf8), 200),
                    "/releases/download/v0.3.4/SHA256SUMS.txt": (Data(sums34.utf8), 200),
                ],
                fileResponses: [:]
            ),
            noRedirectFetcher: { url, _, _ in
                if url.path.hasSuffix("/releases/latest") {
                    return (302, "https://github.com/\(repo)/releases/tag/v0.3.4")
                }
                return (404, nil)
            }
        )
        let rel3 = try await midUploadTransport.fetchLatestRelease(repository: repo, headers: [:])
        XCTAssertEqual(rel3?.tagName, "v0.3.4")

        // 4. /releases/latest redirecting to /releases still resolves published v0.3.4 from releases.atom
        let noLatestRedirectTransport = LiveGitHubReleaseTransport(
            downloader: MockModelDownloadTransport(
                jsonResponses: [
                    "/releases.atom": (Data("<feed><entry><link href=\"https://github.com/\(repo)/releases/tag/v0.3.4\"/></entry></feed>".utf8), 200),
                    "/releases/download/v0.3.4/SHA256SUMS.txt": (Data(sums34.utf8), 200),
                ],
                fileResponses: [:]
            ),
            noRedirectFetcher: { url, _, _ in
                if url.path.hasSuffix("/releases/latest") {
                    return (302, "https://github.com/\(repo)/releases")
                }
                return (404, nil)
            }
        )
        let rel4 = try await noLatestRedirectTransport.fetchLatestRelease(repository: repo, headers: [:])
        XCTAssertEqual(rel4?.tagName, "v0.3.4")

        // 5. Prerelease (tag v0.4.0-beta.1 AND API prerelease:true for v0.3.5) never promoted over stable v0.3.4
        let pre35JSON = """
        {"tag_name":"v0.3.5","name":"Skydive v0.3.5","body":"","html_url":"https://github.com/\(repo)/releases/tag/v0.3.5","published_at":null,"draft":false,"prerelease":true,"assets":[{"name":"Skydive-v0.3.5-macos-arm64.zip","browser_download_url":"https://github.com/\(repo)/releases/download/v0.3.5/Skydive-v0.3.5-macos-arm64.zip","size":100,"content_type":"application/zip"}]}
        """
        let prereleaseGuardTransport = LiveGitHubReleaseTransport(
            downloader: MockModelDownloadTransport(
                jsonResponses: [
                    "/releases.atom": (Data("<feed><entry><link href=\"https://github.com/\(repo)/releases/tag/v0.4.0-beta.1\"/></entry><entry><link href=\"https://github.com/\(repo)/releases/tag/v0.3.5\"/></entry><entry><link href=\"https://github.com/\(repo)/releases/tag/v0.3.4\"/></entry></feed>".utf8), 200),
                    "/releases/tags/v0.3.5": (Data(pre35JSON.utf8), 200),
                    "/releases/download/v0.3.5/SHA256SUMS.txt": (Data(sums35.utf8), 200),
                    "/releases/download/v0.3.4/SHA256SUMS.txt": (Data(sums34.utf8), 200),
                ],
                fileResponses: [:]
            ),
            noRedirectFetcher: { url, _, _ in
                if url.path.hasSuffix("/releases/latest") {
                    return (302, "https://github.com/\(repo)/releases/tag/v0.3.4")
                }
                return (404, nil)
            }
        )
        let rel5 = try await prereleaseGuardTransport.fetchLatestRelease(repository: repo, headers: [:])
        XCTAssertEqual(rel5?.tagName, "v0.3.4")

        // 6. API fallback (/repos/<repo>/releases) picks highest non-draft non-prerelease release with macOS zip
        let apiListJSON = """
        [
          {"tag_name":"v0.3.6","name":"Draft","body":"","html_url":"https://github.com/\(repo)/releases/tag/v0.3.6","published_at":null,"draft":true,"prerelease":false,"assets":[{"name":"Skydive-v0.3.6-macos-arm64.zip","browser_download_url":"https://example.com/v0.3.6.zip","size":10,"content_type":"application/zip"}]},
          {"tag_name":"v0.3.5","name":"Pre","body":"","html_url":"https://github.com/\(repo)/releases/tag/v0.3.5","published_at":null,"draft":false,"prerelease":true,"assets":[{"name":"Skydive-v0.3.5-macos-arm64.zip","browser_download_url":"https://example.com/v0.3.5.zip","size":10,"content_type":"application/zip"}]},
          {"tag_name":"v0.3.2","name":"Old","body":"","html_url":"https://github.com/\(repo)/releases/tag/v0.3.2","published_at":null,"draft":false,"prerelease":false,"assets":[{"name":"Skydive-v0.3.2-macos-arm64.zip","browser_download_url":"https://example.com/v0.3.2.zip","size":10,"content_type":"application/zip"}]},
          {"tag_name":"v0.3.4","name":"Stable","body":"","html_url":"https://github.com/\(repo)/releases/tag/v0.3.4","published_at":null,"draft":false,"prerelease":false,"assets":[{"name":"Skydive-v0.3.4-macos-arm64.zip","browser_download_url":"https://example.com/v0.3.4.zip","size":10,"content_type":"application/zip"}]}
        ]
        """
        let apiFallbackTransport = LiveGitHubReleaseTransport(
            downloader: MockModelDownloadTransport(
                jsonResponses: [
                    "/releases?per_page=20": (Data(apiListJSON.utf8), 200),
                ],
                fileResponses: [:]
            ),
            noRedirectFetcher: { _, _, _ in
                throw SkydiveUpdateError.httpError(statusCode: 503, url: "https://github.com/\(repo)/releases/latest")
            }
        )
        let rel6 = try await apiFallbackTransport.fetchLatestRelease(repository: repo, headers: [:])
        XCTAssertEqual(rel6?.tagName, "v0.3.4")

        // 7. GitHubReleaseAsset JSON decoding stays compatible when sha256 field is absent
        let rawAssetJSON = Data(#"{"name":"Skydive-v0.3.4-macos-arm64.zip","browser_download_url":"https://example.com/a.zip","size":42,"content_type":"application/zip"}"#.utf8)
        let decodedAsset = try JSONDecoder().decode(GitHubReleaseAsset.self, from: rawAssetJSON)
        XCTAssertNil(decodedAsset.sha256)

        // 8. UpdateProgressSnapshot.idle must never falsely report "Up to date"
        XCTAssertEqual(UpdateProgressSnapshot.idle.phase, .idle)
        XCTAssertNotEqual(UpdateProgressSnapshot.idle.message.lowercased(), "up to date")
    }

    func testSwapScriptBuilderSafetyAndLiveShellPipeDeadlockResistance() async throws {
        // 1. Unsafe targetAppPath rejected
        XCTAssertThrowsError(try DetachedAppSwapScriptBuilder.buildSwapAndRelaunchScript(stagedAppPath: "/tmp/s/Skydive.app", targetAppPath: "/", parentPID: 123))
        XCTAssertThrowsError(try DetachedAppSwapScriptBuilder.buildSwapAndRelaunchScript(stagedAppPath: "/tmp/s/Skydive.app", targetAppPath: "/Applications", parentPID: 123))
        XCTAssertThrowsError(try DetachedAppSwapScriptBuilder.buildSwapAndRelaunchScript(stagedAppPath: "/tmp/s/Skydive.app", targetAppPath: "/tmp/notanapp", parentPID: 123))
        XCTAssertThrowsError(try DetachedAppSwapScriptBuilder.buildSwapAndRelaunchScript(stagedAppPath: "/tmp/s/Skydive.app", targetAppPath: "relative/Skydive.app", parentPID: 123))

        let script = try DetachedAppSwapScriptBuilder.buildSwapAndRelaunchScript(
            stagedAppPath: "/tmp/it's staged/Skydive.app",
            targetAppPath: "/Users/me/My Apps/Skydive.app",
            parentPID: 4242,
            cleanupWorkDirPath: "/tmp/skydive-update-abc123",
            updaterLaunchAgentLabel: "com.skydive.macos.updater.test",
            updaterPlistPath: "/tmp/com.skydive.macos.updater.test.plist"
        )
        XCTAssertTrue(script.contains("'/Users/me/My Apps/Skydive.app'"))
        XCTAssertTrue(script.contains("'/tmp/it'\\''s staged/Skydive.app'"))
        XCTAssertTrue(script.contains("PARENT_PID=4242"))
        XCTAssertTrue(script.contains("updater.log"))
        XCTAssertTrue(script.contains("grep -Eq 'Signature=adhoc|TeamIdentifier=not set'"))
        XCTAssertTrue(script.contains("OLD_DESIGNATED_REQ="))
        XCTAssertTrue(script.contains("NEW_DESIGNATED_REQ="))
        XCTAssertTrue(script.contains("codesign --verify --deep --strict \"$STAGED_APP\""))
        XCTAssertTrue(script.contains("\"$OLD_DESIGNATED_REQ\" != \"$NEW_DESIGNATED_REQ\""))
        XCTAssertTrue(script.contains("/usr/bin/tccutil reset Accessibility \"$BUNDLE_ID\""))
        XCTAssertTrue(script.contains("BACKUP_APP="))
        XCTAssertTrue(script.contains("CLEANUP_DIR='/tmp/skydive-update-abc123'"))
        XCTAssertTrue(script.contains("TARGET_BIN="))
        XCTAssertTrue(script.contains("kill -TERM"))
        XCTAssertTrue(script.contains("MANAGED_BY_LAUNCHD"))
        XCTAssertTrue(script.contains("launchctl kickstart"))
        XCTAssertTrue(script.contains("launchctl bootout"))

        // 2. Concurrent stdout + stderr (>128 KB each) completes with full output and zero pipe deadlock
        let runner = LiveUpdateShellCommandRunner()
        let cmd = "python3 -c 'import sys; sys.stdout.write(\"O\" * 200000); sys.stdout.flush(); sys.stderr.write(\"E\" * 200000); sys.stderr.flush()'"
        let res = try await runner.run(executable: "/bin/bash", arguments: ["-c", cmd], currentDirectory: nil)
        XCTAssertEqual(res.exitCode, 0)
        XCTAssertEqual(res.stdout.count, 200_000)
        XCTAssertEqual(res.stderr.count, 200_000)
    }

    // MARK: - Helpers & Mocks

    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-dist-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func writeSyntheticQwen3Safetensors(
        to url: URL,
        layout: Qwen3Q4ModelLayout,
        includeExplicitLMHead: Bool
    ) throws {
        var headerDict: [String: Any] = [:]
        var dataBlob = Data()

        func appendTensor(name: String, dtype: String, shape: [Int], bytes: Data) {
            let start = dataBlob.count
            dataBlob.append(bytes)
            let end = dataBlob.count
            headerDict[name] = ["dtype": dtype, "shape": shape, "data_offsets": [start, end]]
        }

        func makeQ4Tensors(prefix: String, rows: Int, k: Int) {
            let wordsPerRow = k / 8
            var wData = Data(capacity: rows * wordsPerRow * 4)
            for _ in 0..<rows {
                for w in 0..<wordsPerRow {
                    var word: UInt32 = 0
                    for nib in 0..<8 {
                        let val = UInt32((w * 8 + nib) % 16)
                        word |= (val << UInt32(nib * 4))
                    }
                    var le = word.littleEndian
                    withUnsafeBytes(of: &le) { wData.append(contentsOf: $0) }
                }
            }
            let groups = k / layout.groupSize
            let bf16One: UInt16 = 0x3F80
            let bf16Zero: UInt16 = 0x0000
            var sData = Data(capacity: rows * groups * 2)
            var bData = Data(capacity: rows * groups * 2)
            for _ in 0..<(rows * groups) {
                var sLE = bf16One.littleEndian
                var bLE = bf16Zero.littleEndian
                withUnsafeBytes(of: &sLE) { sData.append(contentsOf: $0) }
                withUnsafeBytes(of: &bLE) { bData.append(contentsOf: $0) }
            }
            appendTensor(name: "\(prefix).weight", dtype: "U32", shape: [rows, wordsPerRow], bytes: wData)
            appendTensor(name: "\(prefix).scales", dtype: "BF16", shape: [rows, groups], bytes: sData)
            appendTensor(name: "\(prefix).biases", dtype: "BF16", shape: [rows, groups], bytes: bData)
        }

        func makeNorm(name: String, size: Int) {
            let bf16One: UInt16 = 0x3F80
            var d = Data(capacity: size * 2)
            for _ in 0..<size {
                var le = bf16One.littleEndian
                withUnsafeBytes(of: &le) { d.append(contentsOf: $0) }
            }
            appendTensor(name: name, dtype: "BF16", shape: [size], bytes: d)
        }

        makeQ4Tensors(prefix: "model.embed_tokens", rows: layout.vocabSize, k: layout.hiddenSize)
        makeNorm(name: "model.norm.weight", size: layout.hiddenSize)

        for i in 0..<layout.numLayers {
            let p = "model.layers.\(i)"
            makeNorm(name: "\(p).input_layernorm.weight", size: layout.hiddenSize)
            makeNorm(name: "\(p).post_attention_layernorm.weight", size: layout.hiddenSize)
            makeNorm(name: "\(p).self_attn.q_norm.weight", size: layout.hiddenSize)
            makeNorm(name: "\(p).self_attn.k_norm.weight", size: layout.hiddenSize)
            makeQ4Tensors(prefix: "\(p).self_attn.q_proj", rows: layout.hiddenSize, k: layout.hiddenSize)
            makeQ4Tensors(prefix: "\(p).self_attn.k_proj", rows: layout.hiddenSize, k: layout.hiddenSize)
            makeQ4Tensors(prefix: "\(p).self_attn.v_proj", rows: layout.hiddenSize, k: layout.hiddenSize)
            makeQ4Tensors(prefix: "\(p).self_attn.o_proj", rows: layout.hiddenSize, k: layout.hiddenSize)
            makeQ4Tensors(prefix: "\(p).mlp.gate_proj", rows: layout.intermediateSize, k: layout.hiddenSize)
            makeQ4Tensors(prefix: "\(p).mlp.up_proj", rows: layout.intermediateSize, k: layout.hiddenSize)
            makeQ4Tensors(prefix: "\(p).mlp.down_proj", rows: layout.hiddenSize, k: layout.intermediateSize)
        }

        if includeExplicitLMHead {
            makeQ4Tensors(prefix: "lm_head", rows: layout.vocabSize, k: layout.hiddenSize)
        }

        let headerJSON = try JSONSerialization.data(withJSONObject: headerDict, options: [.sortedKeys])
        var fileData = Data()
        var headerLenLE = UInt64(headerJSON.count).littleEndian
        withUnsafeBytes(of: &headerLenLE) { fileData.append(contentsOf: $0) }
        fileData.append(headerJSON)
        fileData.append(dataBlob)
        try fileData.write(to: url)
    }

    func testSileroVADDownloadVerifiesSHA256RejectsTraversalAndSkipsWhenInstalled() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let modelsDir = dir.appendingPathComponent("models", isDirectory: true)
        let env = [
            "SKYDIVE_MODELS_DIR": modelsDir.path,
            "SKYDIVE_REPO_ROOT": dir.appendingPathComponent("no-repo").path,
            "SKYDIVE_SILERO_VAD_HF_REPO": "example/silero-vad-coreml",
        ]

        let milData = Data("mil-content".utf8)
        let weightsData = Data([0x01, 0x02, 0x03, 0x04])
        let coremlData = Data("coreml".utf8)
        let metaData = Data("{}".utf8)
        let weightsSHA = SHA256.hash(data: weightsData).map { String(format: "%02x", $0) }.joined()

        let treeJSON = """
        [
          {"type":"file","path":"silero_vad.mlmodelc/model.mil","size":\(milData.count)},
          {"type":"file","path":"silero_vad.mlmodelc/weights/weight.bin","size":\(weightsData.count),"lfs":{"oid":"\(weightsSHA)"}},
          {"type":"file","path":"silero_vad.mlmodelc/coremldata.bin","size":\(coremlData.count)},
          {"type":"file","path":"silero_vad.mlmodelc/metadata.json","size":\(metaData.count)}
        ]
        """
        let transport = MockModelDownloadTransport(
            jsonResponses: ["silero-vad-coreml/tree/main/silero_vad.mlmodelc": (Data(treeJSON.utf8), 200)],
            fileResponses: [
                "silero_vad.mlmodelc/model.mil": milData,
                "silero_vad.mlmodelc/weights/weight.bin": weightsData,
                "silero_vad.mlmodelc/coremldata.bin": coremlData,
                "silero_vad.mlmodelc/metadata.json": metaData,
                "resolve/main/config.json": Data("{}".utf8),
            ]
        )
        let manager = SkydiveModelManager(transport: transport, environment: env)

        // 1. Fresh download installs cleanly and sets userModelsStore source
        let installed = try await manager.downloadModel(.sileroVAD, force: false)
        XCTAssertTrue(installed.isInstalled)
        XCTAssertEqual(installed.resolvedSource, .userModelsStore)
        XCTAssertTrue(installed.missingFiles.isEmpty)
        let countAfterFirst = transport.downloadCallCount
        XCTAssertEqual(countAfterFirst, 5) // 4 bundle files + config.json

        // 2. Idempotent skip when already installed and force=false
        let skipped = try await manager.downloadModel(.sileroVAD, force: false)
        XCTAssertTrue(skipped.isInstalled)
        XCTAssertEqual(transport.downloadCallCount, countAfterFirst)

        // 3. SHA-256 mismatch aborts cleanly without replacing existing install or leaking staging dirs
        let badModelsDir = dir.appendingPathComponent("bad-models", isDirectory: true)
        let badEnv = [
            "SKYDIVE_MODELS_DIR": badModelsDir.path,
            "SKYDIVE_REPO_ROOT": dir.appendingPathComponent("no-repo").path,
            "SKYDIVE_SILERO_VAD_HF_REPO": "example/silero-vad-coreml",
        ]
        let badTreeJSON = """
        [
          {"type":"file","path":"silero_vad.mlmodelc/weights/weight.bin","size":4,"lfs":{"oid":"\(String(repeating: "0", count: 64))"}}
        ]
        """
        let badManager = SkydiveModelManager(
            transport: MockModelDownloadTransport(
                jsonResponses: ["silero-vad-coreml/tree/main/silero_vad.mlmodelc": (Data(badTreeJSON.utf8), 200)],
                fileResponses: ["silero_vad.mlmodelc/weights/weight.bin": weightsData]
            ),
            environment: badEnv
        )
        do {
            _ = try await badManager.downloadModel(.sileroVAD, force: true)
            XCTFail("Expected checksumMismatch error")
        } catch let err as ModelDownloadError {
            guard case .checksumMismatch = err else {
                return XCTFail("Expected checksumMismatch, got \(err)")
            }
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: badModelsDir.appendingPathComponent("silero-vad-coreml").path))
        let badLeftovers = (try? FileManager.default.contentsOfDirectory(atPath: badModelsDir.path)) ?? []
        XCTAssertTrue(badLeftovers.filter { $0.hasPrefix(".staging-") }.isEmpty)

        // 4. Path traversal inside manifest is rejected
        let traversalTreeJSON = """
        [
          {"type":"file","path":"silero_vad.mlmodelc/../../evil.bin","size":4}
        ]
        """
        let traversalManager = SkydiveModelManager(
            transport: MockModelDownloadTransport(
                jsonResponses: ["silero-vad-coreml/tree/main/silero_vad.mlmodelc": (Data(traversalTreeJSON.utf8), 200)],
                fileResponses: [:]
            ),
            environment: badEnv
        )
        do {
            _ = try await traversalManager.downloadModel(.sileroVAD, force: true)
            XCTFail("Expected unsafeRelativePath error")
        } catch let err as ModelDownloadError {
            guard case .unsafeRelativePath = err else {
                return XCTFail("Expected unsafeRelativePath, got \(err)")
            }
        }
    }

    // MARK: - Retired Model Pruning

    func testPruneRetiredModelsDisjointFromActiveDefaults() {
        let retired = Set(SkydiveModelManager.retiredModelDirectoryNames)
        let active = Set(DefaultModelID.allCases.map(\.rawValue))
        XCTAssertTrue(retired.isDisjoint(with: active))
    }

    func testPruneRetiredModelsMissingAndEmptyDirectories() throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let missingModelsDir = root.appendingPathComponent("does-not-exist", isDirectory: true)
        let missingManager = SkydiveModelManager(
            transport: MockModelDownloadTransport(jsonResponses: [:], fileResponses: [:]),
            environment: ["SKYDIVE_MODELS_DIR": missingModelsDir.path]
        )
        XCTAssertTrue(missingManager.retiredModelDirectoriesPresent().isEmpty)
        XCTAssertEqual(
            missingManager.pruneRetiredModels(),
            RetiredModelPruneResult(removedDirectories: [], reclaimedBytes: 0, failedDirectories: [])
        )

        let emptyModelsDir = root.appendingPathComponent("empty-models", isDirectory: true)
        try FileManager.default.createDirectory(at: emptyModelsDir, withIntermediateDirectories: true)
        let emptyManager = SkydiveModelManager(
            transport: MockModelDownloadTransport(jsonResponses: [:], fileResponses: [:]),
            environment: ["SKYDIVE_MODELS_DIR": emptyModelsDir.path]
        )
        XCTAssertTrue(emptyManager.retiredModelDirectoriesPresent().isEmpty)
        XCTAssertEqual(
            emptyManager.pruneRetiredModels(),
            RetiredModelPruneResult(removedDirectories: [], reclaimedBytes: 0, failedDirectories: [])
        )
    }

    func testPruneRetiredModelsRemovesOnlyRetiredAndReportsExactBytes() throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let modelsDir = root.appendingPathComponent("models", isDirectory: true)
        let fm = FileManager.default
        try fm.createDirectory(at: modelsDir, withIntermediateDirectories: true)

        // Active default directories + unknown user model directory (must be preserved).
        let activeNames = DefaultModelID.allCases.map(\.rawValue) + ["custom-user-model"]
        for name in activeNames {
            let dir = modelsDir.appendingPathComponent(name, isDirectory: true)
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            try Data(repeating: 0x11, count: 16).write(to: dir.appendingPathComponent("keep.bin"))
        }

        // Retired Whisper directories with known byte counts (including nested subdirectory + symlink).
        let retired1 = modelsDir.appendingPathComponent("whisper-large-v3-ane", isDirectory: true)
        let retired1Sub = retired1.appendingPathComponent("Encoder.mlmodelc", isDirectory: true)
        try fm.createDirectory(at: retired1Sub, withIntermediateDirectories: true)
        try Data(repeating: 0xAA, count: 100).write(to: retired1.appendingPathComponent("weights.bin"))
        try Data(repeating: 0xBB, count: 250).write(to: retired1Sub.appendingPathComponent("model.bin"))

        // Symlink inside retired1 pointing to an active file must NOT inflate reclaimedBytes or delete target.
        let activeKeepFile = modelsDir.appendingPathComponent("custom-user-model/keep.bin")
        try fm.createSymbolicLink(
            at: retired1.appendingPathComponent("link-to-keep.bin"),
            withDestinationURL: activeKeepFile
        )

        let retired2 = modelsDir.appendingPathComponent("whisper-large-v3-turbo-ane", isDirectory: true)
        try fm.createDirectory(at: retired2, withIntermediateDirectories: true)
        try Data(repeating: 0xCC, count: 75).write(to: retired2.appendingPathComponent("turbo.bin"))

        let retired3 = modelsDir.appendingPathComponent("whisper-large-v3", isDirectory: true)
        try fm.createDirectory(at: retired3, withIntermediateDirectories: true)
        try Data(repeating: 0xDD, count: 50).write(to: retired3.appendingPathComponent("legacy.bin"))

        let manager = SkydiveModelManager(
            transport: MockModelDownloadTransport(jsonResponses: [:], fileResponses: [:]),
            environment: ["SKYDIVE_MODELS_DIR": modelsDir.path]
        )

        let foundNames = Set(manager.retiredModelDirectoriesPresent().map(\.lastPathComponent))
        XCTAssertEqual(foundNames, ["whisper-large-v3-ane", "whisper-large-v3-turbo-ane", "whisper-large-v3"])

        let result = manager.pruneRetiredModels()
        let removedNames = Set(result.removedDirectories.map { URL(fileURLWithPath: $0).lastPathComponent })
        XCTAssertEqual(removedNames, ["whisper-large-v3-ane", "whisper-large-v3-turbo-ane", "whisper-large-v3"])
        XCTAssertEqual(result.reclaimedBytes, 100 + 250 + 75 + 50)
        XCTAssertTrue(result.failedDirectories.isEmpty)

        // All active defaults and custom directory remain intact (including symlink target).
        for name in activeNames {
            XCTAssertTrue(fm.fileExists(atPath: modelsDir.appendingPathComponent(name).path), "\(name) should survive prune")
        }
        XCTAssertTrue(fm.fileExists(atPath: activeKeepFile.path))
    }

    func testDownloadDefaultModelsAutoPrunesOnlyWhenCohereInstalled() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let modelsDir = root.appendingPathComponent("models", isDirectory: true)
        let fm = FileManager.default
        try fm.createDirectory(at: modelsDir, withIntermediateDirectories: true)

        // Case 1: Cohere download fails (HTTP 500) -> retired whisper-large-v3-ane must be preserved.
        let retiredDir = modelsDir.appendingPathComponent("whisper-large-v3-ane", isDirectory: true)
        try fm.createDirectory(at: retiredDir, withIntermediateDirectories: true)
        try Data(repeating: 0x42, count: 64).write(to: retiredDir.appendingPathComponent("keep.bin"))

        let failingTransport = MockModelDownloadTransport(
            jsonResponses: ["api/models": (Data("{}".utf8), 500)],
            fileResponses: [:]
        )
        let failingManager = SkydiveModelManager(
            transport: failingTransport,
            environment: ["SKYDIVE_MODELS_DIR": modelsDir.path]
        )
        do {
            _ = try await failingManager.downloadDefaultModels(force: false)
            XCTFail("Expected downloadDefaultModels to throw when Cohere fails")
        } catch {
            // expected
        }
        XCTAssertTrue(fm.fileExists(atPath: retiredDir.path), "Retired Whisper model must be preserved if Cohere fails")

        // Case 2: All 4 active defaults already installed -> downloadDefaultModels auto-prunes retired Whisper dir.
        let cohereDir = modelsDir.appendingPathComponent(DefaultModelID.cohere2NanoANE.rawValue, isDirectory: true)
        for rel in DefaultModelDescriptor.cohere2NanoANE.requiredRelativeFiles {
            let dst = cohereDir.appendingPathComponent(rel)
            if rel.hasSuffix(".mlmodelc") {
                try fm.createDirectory(at: dst, withIntermediateDirectories: true)
            } else {
                try fm.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
                try Data("ok".utf8).write(to: dst)
            }
        }
        let llmDir = modelsDir.appendingPathComponent(DefaultModelID.qwen3Instruct1_7BQ4.rawValue, isDirectory: true)
        try fm.createDirectory(at: llmDir, withIntermediateDirectories: true)
        for rel in DefaultModelDescriptor.qwen3Instruct1_7BQ4.requiredRelativeFiles {
            try Data("ok".utf8).write(to: llmDir.appendingPathComponent(rel))
        }
        let ttsDir = modelsDir.appendingPathComponent(DefaultModelID.supertonic3ANE.rawValue, isDirectory: true)
        for rel in DefaultModelDescriptor.supertonic3ANE.requiredRelativeFiles {
            let dst = ttsDir.appendingPathComponent(rel)
            if rel.hasSuffix(".mlmodelc") {
                try fm.createDirectory(at: dst, withIntermediateDirectories: true)
            } else {
                try fm.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
                try Data("ok".utf8).write(to: dst)
            }
        }
        let vadDir = modelsDir.appendingPathComponent(DefaultModelID.sileroVAD.rawValue, isDirectory: true)
        for rel in DefaultModelDescriptor.sileroVAD.requiredRelativeFiles {
            let dst = vadDir.appendingPathComponent(rel)
            try fm.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data("ok".utf8).write(to: dst)
        }

        let noopTransport = MockModelDownloadTransport(jsonResponses: [:], fileResponses: [:])
        let installedManager = SkydiveModelManager(
            transport: noopTransport,
            environment: ["SKYDIVE_MODELS_DIR": modelsDir.path]
        )
        _ = try await installedManager.downloadDefaultModels(force: false)
        XCTAssertFalse(fm.fileExists(atPath: retiredDir.path), "Retired Whisper model should be auto-pruned once Cohere is installed")
        XCTAssertEqual(noopTransport.downloadCallCount, 0)
        XCTAssertTrue(fm.fileExists(atPath: cohereDir.path))
        XCTAssertTrue(fm.fileExists(atPath: llmDir.path))
        XCTAssertTrue(fm.fileExists(atPath: ttsDir.path))
        XCTAssertTrue(fm.fileExists(atPath: vadDir.path))
    }

    // MARK: - Canonical NativeModelRegistry Interface & Supertonic 3 Clean Install

    func testNativeModelRegistryInterfaceAndCleanInstallContract() async throws {
        let reg = NativeModelRegistry.defaultRegistry
        XCTAssertEqual(reg.handlers.map(\.id), DefaultModelID.allCases)
        XCTAssertEqual(Set(reg.handlers.map(\.id)).count, DefaultModelID.allCases.count)
        for handler in reg.handlers {
            XCTAssertFalse(handler.cliAliases.isEmpty, "Handler \(handler.id.rawValue) must declare CLI aliases")
        }

        // CLI alias resolution (case/whitespace insensitive + unknown/empty)
        XCTAssertEqual(reg.resolveCLIAlias("cohere"), .cohere2NanoANE)
        XCTAssertEqual(reg.resolveCLIAlias("  STT "), .cohere2NanoANE)
        XCTAssertEqual(reg.resolveCLIAlias("llm"), .qwen3Instruct1_7BQ4)
        XCTAssertEqual(reg.resolveCLIAlias("supertonic"), .supertonic3ANE)
        XCTAssertEqual(reg.resolveCLIAlias("TTS"), .supertonic3ANE)
        XCTAssertEqual(reg.resolveCLIAlias("voice"), .supertonic3ANE)
        XCTAssertEqual(reg.resolveCLIAlias("supertonic-3-ane"), .supertonic3ANE)
        XCTAssertEqual(reg.resolveCLIAlias("silero-vad"), .sileroVAD)
        XCTAssertNil(reg.resolveCLIAlias(""))
        XCTAssertNil(reg.resolveCLIAlias("   "))
        XCTAssertNil(reg.resolveCLIAlias("unknown-model"))

        // Post-stage completeness gate refuses atomic swap on incomplete staging without clobbering existing install
        struct IncompleteHandler: NativeModelHandler {
            let id: DefaultModelID = .supertonic3ANE
            let descriptor: DefaultModelDescriptor = .supertonic3ANE
            let cliAliases: [String] = ["supertonic"]
            let modelRelativeSubpath: String = Supertonic3ANEConfiguration.defaultModelSubpath
            let legacyRelativePath: String = Supertonic3ANEConfiguration.defaultRelativeDirectory

            func stageCleanInstall(
                into stagingDir: URL,
                context: NativeModelInstallContext,
                onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void
            ) async throws {
                try Data("partial".utf8).write(to: stagingDir.appendingPathComponent("unicode_indexer.json"))
            }
        }

        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let modelsDir = dir.appendingPathComponent("models", isDirectory: true)
        let targetDir = modelsDir.appendingPathComponent("supertonic-3-ane", isDirectory: true)
        try FileManager.default.createDirectory(at: targetDir, withIntermediateDirectories: true)
        let sentinelURL = targetDir.appendingPathComponent("sentinel.txt")
        try Data("keep-me".utf8).write(to: sentinelURL)

        let manager = SkydiveModelManager(
            transport: MockModelDownloadTransport(jsonResponses: [:], fileResponses: [:]),
            environment: [
                "SKYDIVE_MODELS_DIR": modelsDir.path,
                "SKYDIVE_REPO_ROOT": dir.appendingPathComponent("no-repo").path,
            ],
            registry: NativeModelRegistry(handlers: [IncompleteHandler()])
        )
        do {
            _ = try await manager.downloadModel(.supertonic3ANE, force: true)
            XCTFail("Expected incompleteInstall error")
        } catch let err as ModelDownloadError {
            guard case .incompleteInstall(_, let missing) = err else {
                return XCTFail("Expected incompleteInstall, got \(err)")
            }
            XCTAssertTrue(missing.contains("ve_unroll8_fp16.mlmodelc"))
            XCTAssertFalse(missing.contains("unicode_indexer.json"))
        }
        // Existing install untouched & zero leftover .staging-* directories
        XCTAssertEqual(try Data(contentsOf: sentinelURL), Data("keep-me".utf8))
        let leftovers = (try? FileManager.default.contentsOfDirectory(atPath: modelsDir.path)) ?? []
        XCTAssertTrue(leftovers.filter { $0.hasPrefix(".staging-") }.isEmpty)
    }

    func testSupertonic3ANEModelManagerCleanInstallDownloadAndEdgeCases() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let modelsDir = dir.appendingPathComponent("models", isDirectory: true)
        let noRepo = dir.appendingPathComponent("no-repo").path
        let env = [
            "SKYDIVE_MODELS_DIR": modelsDir.path,
            "SKYDIVE_REPO_ROOT": noRepo,
        ]

        // 1. Missing status lists all 10 required artifacts
        let emptyMgr = SkydiveModelManager(
            transport: MockModelDownloadTransport(jsonResponses: [:], fileResponses: [:]),
            environment: env
        )
        let missing = emptyMgr.status(for: .supertonic3ANE)
        XCTAssertFalse(missing.isInstalled)
        XCTAssertEqual(missing.missingFiles, Supertonic3ANEConfiguration.requiredRelativeFiles)

        // 2. Default clean install via Supertone/supertonic-3 with injected pure-Swift converter
        let indexerData = Data("[0,1,2]".utf8)
        let styleData = Data("{\"style_ttl\":{},\"style_dp\":{}}".utf8)
        let onnxData = Data("fake-onnx".utf8)
        let indexerSHA = SHA256.hash(data: indexerData).map { String(format: "%02x", $0) }.joined()
        let styleSHA = SHA256.hash(data: styleData).map { String(format: "%02x", $0) }.joined()
        let onnxSHA = SHA256.hash(data: onnxData).map { String(format: "%02x", $0) }.joined()

        let onnxTreeJSON = """
        [
          {"type":"file","path":"onnx/unicode_indexer.json","size":\(indexerData.count),"lfs":{"oid":"\(indexerSHA)"}},
          {"type":"file","path":"onnx/duration_predictor.onnx","size":\(onnxData.count),"lfs":{"oid":"\(onnxSHA)"}},
          {"type":"file","path":"onnx/text_encoder.onnx","size":\(onnxData.count),"lfs":{"oid":"\(onnxSHA)"}},
          {"type":"file","path":"onnx/vector_estimator.onnx","size":\(onnxData.count),"lfs":{"oid":"\(onnxSHA)"}},
          {"type":"file","path":"onnx/vocoder.onnx","size":\(onnxData.count),"lfs":{"oid":"\(onnxSHA)"}}
        ]
        """
        let stylesTreeJSON = """
        [
          {"type":"file","path":"voice_styles/F4.json","size":\(styleData.count),"lfs":{"oid":"\(styleSHA)"}}
        ]
        """

        let transport = MockModelDownloadTransport(
            jsonResponses: [
                "Supertone/supertonic-3/tree/main/onnx": (Data(onnxTreeJSON.utf8), 200),
                "Supertone/supertonic-3/tree/main/voice_styles": (Data(stylesTreeJSON.utf8), 200),
            ],
            fileResponses: [
                "resolve/main/onnx/unicode_indexer.json": indexerData,
                "resolve/main/voice_styles/F4.json": styleData,
                "resolve/main/onnx/duration_predictor.onnx": onnxData,
                "resolve/main/onnx/text_encoder.onnx": onnxData,
                "resolve/main/onnx/vector_estimator.onnx": onnxData,
                "resolve/main/onnx/vocoder.onnx": onnxData,
            ]
        )

        let fakeHandler = Supertonic3ANEModelHandler { onnxDir, outDir, onProgress in
            let fm = FileManager.default
            for fn in Supertonic3ANEModelHandler.onnxFiles {
                XCTAssertTrue(fm.fileExists(atPath: onnxDir.appendingPathComponent(fn).path))
            }
            for rel in ["DurationPredictor_v2.mlmodelc", "TextEncoder_v2.mlmodelc", "CondPrecompute_v2.mlmodelc", "ve_unroll8_fp16.mlmodelc", "Vocoder_v2.mlmodelc"] {
                try fm.createDirectory(at: outDir.appendingPathComponent(rel), withIntermediateDirectories: true)
            }
            for bin in ["dp_char_embed.bin", "te_char_embed.bin", "rope_theta.bin"] {
                try Data([1, 2, 3, 4]).write(to: outDir.appendingPathComponent(bin))
            }
            onProgress?(1.0, "ok")
        }

        let mgr = SkydiveModelManager(
            transport: transport,
            environment: env,
            registry: NativeModelRegistry(handlers: [fakeHandler])
        )
        let installed = try await mgr.downloadModel(.supertonic3ANE, force: false)
        XCTAssertTrue(installed.isInstalled, "Missing: \(installed.missingFiles)")
        XCTAssertEqual(installed.resolvedSource, .userModelsStore)
        let installedDir = modelsDir.appendingPathComponent("supertonic-3-ane", isDirectory: true)
        XCTAssertFalse(FileManager.default.fileExists(atPath: installedDir.appendingPathComponent(".onnx-staging").path))

        // Idempotent skip when force == false
        let callsAfterFirst = transport.downloadCallCount
        let skipped = try await mgr.downloadModel(.supertonic3ANE, force: false)
        XCTAssertTrue(skipped.isInstalled)
        XCTAssertEqual(transport.downloadCallCount, callsAfterFirst)

        // 3. Checksum mismatch aborts cleanly without replacing target or leaking .staging-*
        let badModelsDir = dir.appendingPathComponent("bad-st3", isDirectory: true)
        let badOnnxTree = """
        [{"type":"file","path":"onnx/duration_predictor.onnx","size":\(onnxData.count),"lfs":{"oid":"\(String(repeating: "0", count: 64))"}}]
        """
        let badTransport = MockModelDownloadTransport(
            jsonResponses: [
                "Supertone/supertonic-3/tree/main/onnx": (Data(badOnnxTree.utf8), 200),
                "Supertone/supertonic-3/tree/main/voice_styles": (Data(stylesTreeJSON.utf8), 200),
            ],
            fileResponses: [
                "resolve/main/onnx/unicode_indexer.json": indexerData,
                "resolve/main/voice_styles/F4.json": styleData,
                "resolve/main/onnx/duration_predictor.onnx": onnxData,
            ]
        )
        let badMgr = SkydiveModelManager(
            transport: badTransport,
            environment: ["SKYDIVE_MODELS_DIR": badModelsDir.path, "SKYDIVE_REPO_ROOT": noRepo],
            registry: NativeModelRegistry(handlers: [fakeHandler])
        )
        do {
            _ = try await badMgr.downloadModel(.supertonic3ANE, force: true)
            XCTFail("Expected checksumMismatch")
        } catch let err as ModelDownloadError {
            guard case .checksumMismatch = err else {
                return XCTFail("Expected checksumMismatch, got \(err)")
            }
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: badModelsDir.appendingPathComponent("supertonic-3-ane").path))
        let badLeftovers = (try? FileManager.default.contentsOfDirectory(atPath: badModelsDir.path)) ?? []
        XCTAssertTrue(badLeftovers.filter { $0.hasPrefix(".staging-") }.isEmpty)

        // 4. Precompiled HF repo override (SKYDIVE_SUPERTONIC3_V2_HF_REPO)
        let hfModelsDir = dir.appendingPathComponent("hf-st3", isDirectory: true)
        let hfEntries = Supertonic3ANEConfiguration.requiredRelativeFiles.map { rel in
            let filePath = rel.hasSuffix(".mlmodelc") ? "supertonic-3-ane/\(rel)/model.mil" : "supertonic-3-ane/\(rel)"
            return "{\"type\":\"file\",\"path\":\"\(filePath)\",\"size\":2}"
        }.joined(separator: ",")
        var hfFiles: [String: Data] = [:]
        for rel in Supertonic3ANEConfiguration.requiredRelativeFiles {
            let key = rel.hasSuffix(".mlmodelc") ? "supertonic-3-ane/\(rel)/model.mil" : "supertonic-3-ane/\(rel)"
            hfFiles[key] = Data("ok".utf8)
        }
        let hfTransport = MockModelDownloadTransport(
            jsonResponses: ["example/st3-v2/tree/main/supertonic-3-ane": (Data("[\(hfEntries)]".utf8), 200)],
            fileResponses: hfFiles
        )
        let hfMgr = SkydiveModelManager(
            transport: hfTransport,
            environment: [
                "SKYDIVE_MODELS_DIR": hfModelsDir.path,
                "SKYDIVE_REPO_ROOT": noRepo,
                "SKYDIVE_SUPERTONIC3_V2_HF_REPO": "example/st3-v2",
            ]
        )
        let hfInstalled = try await hfMgr.downloadModel(.supertonic3ANE, force: true)
        XCTAssertTrue(hfInstalled.isInstalled, "Missing: \(hfInstalled.missingFiles)")

        // 5. Missing required F4.json fails cleanly without installing
        let noF4Dir = dir.appendingPathComponent("nof4-st3", isDirectory: true)
        let noF4Transport = MockModelDownloadTransport(
            jsonResponses: [:],
            fileResponses: ["resolve/main/onnx/unicode_indexer.json": indexerData]
        )
        let noF4Mgr = SkydiveModelManager(
            transport: noF4Transport,
            environment: ["SKYDIVE_MODELS_DIR": noF4Dir.path, "SKYDIVE_REPO_ROOT": noRepo],
            registry: NativeModelRegistry(handlers: [fakeHandler])
        )
        do {
            _ = try await noF4Mgr.downloadModel(.supertonic3ANE, force: true)
            XCTFail("Expected HTTP error when F4.json is missing")
        } catch {
            // expected
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: noF4Dir.appendingPathComponent("supertonic-3-ane").path))
    }
}

private final class ProgressRecorder: @unchecked Sendable {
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

private final class MockModelDownloadTransport: ModelDownloadTransport, @unchecked Sendable {
    let jsonResponses: [String: (Data, Int)]
    let fileResponses: [String: Data]
    private let lock = NSLock()
    private var _downloadCallCount = 0
    private var _requestedURLs: [String] = []

    var downloadCallCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return _downloadCallCount
    }

    var requestedURLs: [String] {
        lock.lock()
        defer { lock.unlock() }
        return _requestedURLs
    }

    init(jsonResponses: [String: (Data, Int)], fileResponses: [String: Data]) {
        self.jsonResponses = jsonResponses
        self.fileResponses = fileResponses
    }

    func fetchData(from url: URL, headers: [String: String]) async throws -> (Data, Int) {
        lock.withLock { _requestedURLs.append(url.absoluteString) }
        for (key, value) in jsonResponses where url.absoluteString.contains(key) {
            return value
        }
        return (Data(), 404)
    }

    func downloadFile(
        from url: URL,
        to destination: URL,
        headers: [String: String],
        onProgress: @escaping @Sendable (Int64, Int64?) -> Void
    ) async throws {
        lock.withLock {
            _downloadCallCount += 1
            _requestedURLs.append(url.absoluteString)
        }
        guard let (_, data) = fileResponses.first(where: { url.absoluteString.contains($0.key) }) else {
            throw ModelDownloadError.httpError(statusCode: 404, url: url.absoluteString)
        }
        try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: destination)
        onProgress(Int64(data.count), Int64(data.count))
    }
}

private struct MockGitHubTransport: GitHubReleaseTransport {
    let latestRelease: GitHubReleaseInfo?
    var releaseError: Error? = nil
    var nightlyManifest: NightlyReleaseManifest? = nil
    var headCommit: GitCommitInfo? = nil
    let fileData: [URL: Data]
    let dataByURL: [URL: (Data, Int)]

    func fetchLatestRelease(repository: String, headers: [String: String]) async throws -> GitHubReleaseInfo? {
        if let releaseError { throw releaseError }
        return latestRelease
    }

    func fetchNightlyManifest(repository: String, headers: [String: String]) async throws -> NightlyReleaseManifest? {
        nightlyManifest
    }

    func fetchLatestHeadCommit(repository: String, headers: [String: String]) async throws -> GitCommitInfo? {
        headCommit
    }

    func fetchData(from url: URL, headers: [String: String]) async throws -> (Data, Int) {
        dataByURL[url] ?? (Data(), 404)
    }

    func downloadFile(
        from url: URL,
        to destination: URL,
        headers: [String: String],
        onProgress: @escaping @Sendable (Int64, Int64?) -> Void
    ) async throws {
        guard let data = fileData[url] else {
            throw SkydiveUpdateError.httpError(statusCode: 404, url: url.absoluteString)
        }
        try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: destination)
        onProgress(Int64(data.count), Int64(data.count))
    }
}

private struct MockShellRunner: UpdateShellCommandRunning {
    var outputs: [String: ShellCommandResult] = [:]
    var swiftToolchainAvailable: Bool = false

    func run(
        executable: String,
        arguments: [String],
        currentDirectory: URL?,
        environment: [String: String]?
    ) async throws -> ShellCommandResult {
        let joined = arguments.joined(separator: " ")
        for (key, res) in outputs.sorted(by: { $0.key.count > $1.key.count }) {
            if joined.contains(key) {
                return res
            }
        }
        return ShellCommandResult(exitCode: 0, stdout: "")
    }

    func isSwiftToolchainAvailable() async -> Bool {
        swiftToolchainAvailable
    }

    func spawnDetachedUpdaterScript(scriptPath: URL, updaterLabel: String, updaterPlistPath: URL?) throws {}
}

private final class RecordingShellRunner: UpdateShellCommandRunning, @unchecked Sendable {
    struct Call: Sendable {
        let executable: String
        let arguments: [String]
        let environment: [String: String]?
    }

    private let lock = NSLock()
    private let toolchainAvailable: Bool
    private let handler: @Sendable (String, [String], [String: String]?) throws -> ShellCommandResult
    private var recordedCalls: [Call] = []

    var calls: [Call] {
        lock.withLock { recordedCalls }
    }

    init(
        swiftToolchainAvailable: Bool,
        handler: @escaping @Sendable (String, [String], [String: String]?) throws -> ShellCommandResult
    ) {
        self.toolchainAvailable = swiftToolchainAvailable
        self.handler = handler
    }

    func run(
        executable: String,
        arguments: [String],
        currentDirectory: URL?,
        environment: [String: String]?
    ) async throws -> ShellCommandResult {
        lock.withLock {
            recordedCalls.append(Call(executable: executable, arguments: arguments, environment: environment))
        }
        return try handler(executable, arguments, environment)
    }

    func isSwiftToolchainAvailable() async -> Bool {
        toolchainAvailable
    }

    func spawnDetachedUpdaterScript(scriptPath: URL, updaterLabel: String, updaterPlistPath: URL?) throws {}
}
