import Foundation

// MARK: - Canonical Native Model Handling Interface & Registry

/// Read-only environment context passed to `NativeModelHandler.status(in:)`.
public struct NativeModelStatusContext: Sendable {
    public let environment: [String: String]
    public let bundle: Bundle

    public init(environment: [String: String], bundle: Bundle = .main) {
        self.environment = environment
        self.bundle = bundle
    }
}

/// Shared clean-install context providing verified download, manifest, and archive helpers
/// so every native model handler follows the exact same staging, checksum, and safety contract.
public struct NativeModelInstallContext: Sendable {
    public let modelsDirectory: URL
    public let environment: [String: String]
    public let bundle: Bundle
    public let transport: any ModelDownloadTransport
    public let headers: [String: String]

    public init(
        modelsDirectory: URL,
        environment: [String: String],
        bundle: Bundle = .main,
        transport: any ModelDownloadTransport,
        headers: [String: String]
    ) {
        self.modelsDirectory = modelsDirectory
        self.environment = environment
        self.bundle = bundle
        self.transport = transport
        self.headers = headers
    }

    public func envValue(_ key: String) -> String? {
        guard let raw = environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines),
              !raw.isEmpty
        else {
            return nil
        }
        return raw
    }

    public func verifyNonEmptyAndChecksum(
        fileURL: URL,
        relativePath: String,
        expectedSHA256: String?,
        modelID: DefaultModelID,
        fraction: Double,
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void
    ) throws {
        let attrs = try FileManager.default.attributesOfItem(atPath: fileURL.path)
        let size = (attrs[.size] as? NSNumber)?.int64Value ?? 0
        guard size > 0 else {
            throw ModelDownloadError.emptyDownload(relativePath)
        }
        if let expected = expectedSHA256?.lowercased(), !expected.isEmpty {
            onProgress(ModelDownloadProgress(
                modelID: modelID,
                phase: .verifying,
                fractionCompleted: fraction,
                message: "Verifying \(URL(fileURLWithPath: relativePath).lastPathComponent)..."
            ))
            let actual = try SHA256ChecksumVerifier.sha256Hex(fileURL: fileURL)
            guard actual == expected else {
                throw ModelDownloadError.checksumMismatch(file: relativePath, expected: expected, actual: actual)
            }
        }
    }

    public func downloadAndVerifyFile(
        from url: URL,
        to destination: URL,
        relativePath: String,
        expectedSHA256: String?,
        expectedSize: Int64? = nil,
        modelID: DefaultModelID,
        progressStart: Double,
        progressEnd: Double,
        label: String,
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void
    ) async throws {
        let span = max(0.0, progressEnd - progressStart)
        let fallbackTotal = expectedSize
        try await transport.downloadFile(from: url, to: destination, headers: headers) { done, total in
            let denom = max(1, total ?? fallbackTotal ?? 1)
            let ratio = min(1.0, Double(done) / Double(denom))
            onProgress(ModelDownloadProgress(
                modelID: modelID,
                phase: .downloading,
                fractionCompleted: progressStart + ratio * span,
                bytesDownloaded: done,
                totalBytes: total ?? fallbackTotal,
                message: label
            ))
        }
        try verifyNonEmptyAndChecksum(
            fileURL: destination,
            relativePath: relativePath,
            expectedSHA256: expectedSHA256,
            modelID: modelID,
            fraction: progressEnd,
            onProgress: onProgress
        )
    }

    public func fetchHuggingFaceTree(
        repo: String,
        subpath: String? = nil,
        recursive: Bool = false
    ) async throws -> [HuggingFaceTreeEntry] {
        var urlString = "https://huggingface.co/api/models/\(repo)/tree/main"
        if let subpath, !subpath.isEmpty {
            urlString += "/\(SkydiveModelManager.encodeURLPath(subpath))"
        }
        if recursive {
            urlString += "?recursive=true"
        }
        guard let treeURL = URL(string: urlString) else {
            throw ModelDownloadError.invalidManifest("Invalid Hugging Face tree URL: \(urlString)")
        }
        let (treeData, treeStatus) = try await transport.fetchData(from: treeURL, headers: headers)
        guard (200...299).contains(treeStatus) else {
            throw ModelDownloadError.httpError(statusCode: treeStatus, url: treeURL.absoluteString)
        }
        return try SkydiveModelManager.parseHuggingFaceTree(data: treeData)
    }

    public func downloadHuggingFaceSubdirectory(
        repo: String,
        subdir: String,
        into destinationDir: URL,
        modelID: DefaultModelID,
        displayName: String,
        progressStart: Double = 0.04,
        progressEnd: Double = 0.94,
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void
    ) async throws {
        onProgress(ModelDownloadProgress(
            modelID: modelID,
            phase: .listing,
            fractionCompleted: max(0.02, progressStart * 0.5),
            message: "Listing \(displayName) files..."
        ))
        let entries = try await fetchHuggingFaceTree(repo: repo, subpath: subdir, recursive: true)
        guard !entries.isEmpty else {
            throw ModelDownloadError.invalidManifest("No files found in \(repo)/\(subdir)")
        }
        let prefix = subdir + "/"
        let scopedEntries = entries.filter { $0.path.hasPrefix(prefix) }
        guard !scopedEntries.isEmpty else {
            throw ModelDownloadError.invalidManifest("No files under \(prefix) in \(repo)")
        }

        let totalExpectedBytes = max(1, scopedEntries.reduce(Int64(0)) { $0 + max(0, $1.size) })
        let span = max(0.01, progressEnd - progressStart)
        var completedBytes: Int64 = 0

        for entry in scopedEntries {
            if Task.isCancelled { throw ModelDownloadError.cancelled }
            let relativePath = String(entry.path.dropFirst(prefix.count))
            try SkydiveModelManager.validateRelativePath(relativePath)
            let dstURL = destinationDir.appendingPathComponent(relativePath)
            guard let fileURL = URL(string: "https://huggingface.co/\(repo)/resolve/main/\(SkydiveModelManager.encodeURLPath(entry.path))") else {
                throw ModelDownloadError.invalidManifest("Invalid Hugging Face file URL for \(entry.path)")
            }
            let baseCompleted = completedBytes
            try await transport.downloadFile(from: fileURL, to: dstURL, headers: headers) { fileBytes, _ in
                let overall = min(progressEnd, progressStart + Double(baseCompleted + fileBytes) / Double(totalExpectedBytes) * span)
                onProgress(ModelDownloadProgress(
                    modelID: modelID,
                    phase: .downloading,
                    fractionCompleted: overall,
                    bytesDownloaded: baseCompleted + fileBytes,
                    totalBytes: totalExpectedBytes,
                    message: "Downloading \(URL(fileURLWithPath: relativePath).lastPathComponent)..."
                ))
            }
            try verifyNonEmptyAndChecksum(
                fileURL: dstURL,
                relativePath: entry.path,
                expectedSHA256: entry.lfsSHA256,
                modelID: modelID,
                fraction: min(progressEnd + 0.01, progressStart + Double(baseCompleted + max(0, entry.size)) / Double(totalExpectedBytes) * span),
                onProgress: onProgress
            )
            completedBytes += max(0, entry.size)
        }
    }

    public func downloadAndExtractArchive(
        from rawURL: String,
        into stagingDir: URL,
        modelID: DefaultModelID,
        displayName: String,
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void
    ) async throws {
        guard let archiveURL = URL(string: rawURL) else {
            throw ModelDownloadError.invalidManifest("Invalid archive URL for \(displayName): \(rawURL)")
        }
        let tmpArchive = modelsDirectory.appendingPathComponent(".archive-\(UUID().uuidString)-\(archiveURL.lastPathComponent)")
        defer { try? FileManager.default.removeItem(at: tmpArchive) }

        try await downloadAndVerifyFile(
            from: archiveURL,
            to: tmpArchive,
            relativePath: archiveURL.lastPathComponent,
            expectedSHA256: nil,
            modelID: modelID,
            progressStart: 0.04,
            progressEnd: 0.86,
            label: "Downloading \(displayName)...",
            onProgress: onProgress
        )
        onProgress(ModelDownloadProgress(
            modelID: modelID,
            phase: .packing,
            fractionCompleted: 0.88,
            message: "Extracting \(displayName)..."
        ))
        try SkydiveModelManager.extractArchiveSafely(archiveURL: tmpArchive, into: stagingDir)
    }
}

/// Canonical abstraction implemented by every native Skydive default model.
/// All model registration, status resolution, CLI alias routing, clean-install staging,
/// completeness validation, and atomic installation flow through this interface.
public protocol NativeModelHandler: Sendable {
    var id: DefaultModelID { get }
    var descriptor: DefaultModelDescriptor { get }
    var cliAliases: [String] { get }
    var modelRelativeSubpath: String { get }
    var legacyRelativePath: String { get }

    func isRequired(for memoryMode: SkydiveMemoryBudgetMode, allocation: LowMemoryAllocationPlan?) -> Bool
    func status(in context: NativeModelStatusContext) -> ModelArtifactStatus
    func stageCleanInstall(
        into stagingDir: URL,
        context: NativeModelInstallContext,
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void
    ) async throws
}

extension NativeModelHandler {
    public func isRequired(
        for memoryMode: SkydiveMemoryBudgetMode,
        allocation: LowMemoryAllocationPlan?
    ) -> Bool {
        true
    }

    public func status(in context: NativeModelStatusContext) -> ModelArtifactStatus {
        let resolved = SkydiveArtifactPaths.resolveModelArtifactWithSource(
            modelRelativeSubpath: modelRelativeSubpath,
            legacyRelativePath: legacyRelativePath,
            environment: context.environment,
            bundle: context.bundle
        )
        let dirURL = URL(fileURLWithPath: resolved.path)
        let fm = FileManager.default
        let missing = descriptor.requiredRelativeFiles.filter { rel in
            !fm.fileExists(atPath: dirURL.appendingPathComponent(rel).path)
        }
        let installed = resolved.source != .missing && missing.isEmpty
        return ModelArtifactStatus(
            descriptor: descriptor,
            isInstalled: installed,
            installedDirectoryPath: resolved.source == .missing ? nil : resolved.path,
            resolvedSource: installed ? resolved.source : .missing,
            missingFiles: missing
        )
    }
}

// MARK: - Canonical Registry

/// Central registry owning all native Skydive default models in canonical display/install order.
public struct NativeModelRegistry: Sendable {
    public let handlers: [any NativeModelHandler]

    public static let defaultRegistry = makeDefault()

    public static func makeDefault(
        llmLayout: Qwen3Q4ModelLayout = .qwen3_1_7B,
        cohere2NanoLayout: Cohere2NanoV2ModelLayout = .cohere2Nano
    ) -> NativeModelRegistry {
        NativeModelRegistry(handlers: [
            Cohere2NanoModelHandler(layout: cohere2NanoLayout),
            Qwen3InstructQ4ModelHandler(layout: llmLayout),
            Supertonic3ANEModelHandler(),
            SileroVADModelHandler(),
        ])
    }

    public init(handlers: [any NativeModelHandler]) {
        self.handlers = handlers
    }

    public var descriptors: [DefaultModelDescriptor] {
        handlers.map(\.descriptor)
    }

    public func descriptors(
        for memoryMode: SkydiveMemoryBudgetMode,
        allocation: LowMemoryAllocationPlan? = nil
    ) -> [DefaultModelDescriptor] {
        handlers
            .filter { $0.isRequired(for: memoryMode, allocation: allocation) }
            .map(\.descriptor)
    }

    public func handler(for id: DefaultModelID) -> (any NativeModelHandler)? {
        handlers.first { $0.id == id }
    }

    public func resolveCLIAlias(_ raw: String) -> DefaultModelID? {
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !normalized.isEmpty else { return nil }
        for handler in handlers {
            if handler.id.rawValue.lowercased() == normalized {
                return handler.id
            }
            if handler.cliAliases.contains(where: { $0.lowercased() == normalized }) {
                return handler.id
            }
        }
        return nil
    }

    public var cliModelAliasSummary: String {
        handlers.map { $0.cliAliases.first ?? $0.id.rawValue }.joined(separator: " | ")
    }
}

// MARK: - Concrete Native Model Handlers

/// Cohere Transcribe 2 Nano (Pure ANE · 0% GPU) STT handler.
public struct Cohere2NanoModelHandler: NativeModelHandler {
    public static let defaultHFRepo = "CohereLabs/cohere-transcribe-2.0-nano"

    public let id: DefaultModelID = .cohere2NanoANE
    public let descriptor: DefaultModelDescriptor = .cohere2NanoANE
    public let cliAliases: [String] = ["cohere", "cohere2", "cohere-nano", "stt", "cohere-transcribe-2.0-nano-ane"]
    public let modelRelativeSubpath: String = "cohere-transcribe-2.0-nano-ane"
    public let legacyRelativePath: String = "experiments/models/cohere-transcribe-2.0-nano-ane"
    public let layout: Cohere2NanoV2ModelLayout

    public init(layout: Cohere2NanoV2ModelLayout = .cohere2Nano) {
        self.layout = layout
    }

    public func stageCleanInstall(
        into stagingDir: URL,
        context: NativeModelInstallContext,
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void
    ) async throws {
        // 1. Optional direct Hugging Face precompiled bundle override.
        if let hfRepo = context.envValue("SKYDIVE_COHERE2_NANO_V2_HF_REPO") {
            try await context.downloadHuggingFaceSubdirectory(
                repo: hfRepo,
                subdir: modelRelativeSubpath,
                into: stagingDir,
                modelID: id,
                displayName: descriptor.displayName,
                progressStart: 0.04,
                progressEnd: 0.94,
                onProgress: onProgress
            )
            return
        }

        // 2. Optional direct archive URL override.
        if let rawOverride = context.envValue("SKYDIVE_COHERE2_NANO_V2_URL") {
            try await context.downloadAndExtractArchive(
                from: rawOverride,
                into: stagingDir,
                modelID: id,
                displayName: descriptor.displayName,
                onProgress: onProgress
            )
            return
        }

        // 3. Default clean install: official Hugging Face weights + pure-Swift CoreML V2 conversion.
        let sourceRepo = context.envValue("SKYDIVE_COHERE2_NANO_HF_REPO") ?? Self.defaultHFRepo
        onProgress(ModelDownloadProgress(
            modelID: id,
            phase: .listing,
            fractionCompleted: 0.02,
            message: "Checking \(sourceRepo) manifest..."
        ))

        let tokDst = stagingDir.appendingPathComponent("tokenizer.json")
        let tokURL = URL(string: "https://huggingface.co/\(sourceRepo)/resolve/main/tokenizer.json")!
        try await context.downloadAndVerifyFile(
            from: tokURL,
            to: tokDst,
            relativePath: "tokenizer.json",
            expectedSHA256: nil,
            modelID: id,
            progressStart: 0.02,
            progressEnd: 0.04,
            label: "Downloading tokenizer.json...",
            onProgress: onProgress
        )

        for metaFile in ["config.json", "generation_config.json", "preprocessor_config.json"] {
            if let metaURL = URL(string: "https://huggingface.co/\(sourceRepo)/resolve/main/\(metaFile)") {
                let dst = stagingDir.appendingPathComponent(metaFile)
                try? await context.transport.downloadFile(from: metaURL, to: dst, headers: context.headers) { _, _ in }
            }
        }

        let entries = try? await context.fetchHuggingFaceTree(repo: sourceRepo)
        let modelSF = entries?.first(where: { $0.path == "model.safetensors" })
        let safetensorsDst = stagingDir.appendingPathComponent("model.safetensors")
        let safetensorsURL = URL(string: "https://huggingface.co/\(sourceRepo)/resolve/main/model.safetensors")!
        try await context.downloadAndVerifyFile(
            from: safetensorsURL,
            to: safetensorsDst,
            relativePath: "model.safetensors",
            expectedSHA256: modelSF?.lfsSHA256,
            expectedSize: modelSF.flatMap { $0.size > 0 ? $0.size : nil },
            modelID: id,
            progressStart: 0.06,
            progressEnd: 0.70,
            label: "Downloading \(descriptor.displayName)...",
            onProgress: onProgress
        )

        onProgress(ModelDownloadProgress(
            modelID: id,
            phase: .packing,
            fractionCompleted: 0.72,
            message: "Converting \(descriptor.displayName) for Apple Neural Engine..."
        ))
        try Cohere2NanoSafetensorsToCoreMLV2Converter.convert(
            safetensorsURL: safetensorsDst,
            outputDirectory: stagingDir,
            layout: layout
        ) { frac, msg in
            onProgress(ModelDownloadProgress(
                modelID: .cohere2NanoANE,
                phase: .packing,
                fractionCompleted: 0.72 + frac * 0.24,
                message: msg
            ))
        }
        try? FileManager.default.removeItem(at: safetensorsDst)
    }
}

/// Qwen3-1.7B-4bit (Metal + ANE) local LLM handler.
public struct Qwen3InstructQ4ModelHandler: NativeModelHandler {
    public static let defaultHFRepo = "mlx-community/Qwen3-1.7B-4bit"

    public let id: DefaultModelID = .qwen3Instruct1_7BQ4
    public let descriptor: DefaultModelDescriptor = .qwen3Instruct1_7BQ4
    public let cliAliases: [String] = ["llm", "qwen", "qwen3", "qwen3-1.7b-4bit"]
    public let modelRelativeSubpath: String = "qwen3-1.7b-4bit"
    public let legacyRelativePath: String = "experiments/models/qwen3-1.7b-4bit"
    public let layout: Qwen3Q4ModelLayout

    public init(layout: Qwen3Q4ModelLayout = .qwen3_1_7B) {
        self.layout = layout
    }

    public func isRequired(
        for memoryMode: SkydiveMemoryBudgetMode,
        allocation: LowMemoryAllocationPlan?
    ) -> Bool {
        switch memoryMode {
        case .fullPerformance:
            return true
        case .lowMemory4GB:
            guard let allocation else { return true }
            return allocation.features.requiresAnyLLM
        }
    }

    public func status(in context: NativeModelStatusContext) -> ModelArtifactStatus {
        let weightsResolved = SkydiveArtifactPaths.resolveModelArtifactWithSource(
            modelRelativeSubpath: "qwen3-1.7b-4bit/qwen3_base_instruct_q4_g64.bin",
            legacyRelativePath: ".build/qwen3_base_instruct_q4_g64.bin",
            environment: context.environment,
            bundle: context.bundle
        )
        let tokResolved = SkydiveArtifactPaths.resolveModelArtifactWithSource(
            modelRelativeSubpath: "qwen3-1.7b-4bit/tokenizer.json",
            legacyRelativePath: "experiments/models/qwen3-1.7b-4bit/tokenizer.json",
            environment: context.environment,
            bundle: context.bundle
        )
        var missing: [String] = []
        if weightsResolved.source == .missing {
            missing.append("qwen3_base_instruct_q4_g64.bin")
        }
        if tokResolved.source == .missing {
            missing.append("tokenizer.json")
        }
        let installed = missing.isEmpty
        let installedDir = weightsResolved.source != .missing
            ? URL(fileURLWithPath: weightsResolved.path).deletingLastPathComponent().path
            : (tokResolved.source != .missing ? URL(fileURLWithPath: tokResolved.path).deletingLastPathComponent().path : nil)
        return ModelArtifactStatus(
            descriptor: descriptor,
            isInstalled: installed,
            installedDirectoryPath: installedDir,
            resolvedSource: installed ? weightsResolved.source : .missing,
            missingFiles: missing
        )
    }

    public func stageCleanInstall(
        into stagingDir: URL,
        context: NativeModelInstallContext,
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void
    ) async throws {
        let tokURL = URL(string: "https://huggingface.co/\(Self.defaultHFRepo)/resolve/main/tokenizer.json")!
        let tokDst = stagingDir.appendingPathComponent("tokenizer.json")
        try await context.downloadAndVerifyFile(
            from: tokURL,
            to: tokDst,
            relativePath: "tokenizer.json",
            expectedSHA256: nil,
            modelID: id,
            progressStart: 0.03,
            progressEnd: 0.05,
            label: "Downloading Qwen3-1.7B tokenizer.json...",
            onProgress: onProgress
        )

        let packedDst = stagingDir.appendingPathComponent("qwen3_base_instruct_q4_g64.bin")
        if let rawOverride = context.envValue("SKYDIVE_LLM_WEIGHTS_URL"),
           let overrideURL = URL(string: rawOverride)
        {
            try await context.downloadAndVerifyFile(
                from: overrideURL,
                to: packedDst,
                relativePath: "qwen3_base_instruct_q4_g64.bin",
                expectedSHA256: nil,
                modelID: id,
                progressStart: 0.10,
                progressEnd: 0.96,
                label: "Downloading prepacked Qwen3-1.7B Q3Q4 weights...",
                onProgress: onProgress
            )
        } else {
            let entries = try? await context.fetchHuggingFaceTree(repo: Self.defaultHFRepo)
            let sfEntry = entries?.first(where: { $0.path == "model.safetensors" })
            let safetensorsDst = stagingDir.appendingPathComponent("model.safetensors")
            let safetensorsURL = URL(string: "https://huggingface.co/\(Self.defaultHFRepo)/resolve/main/model.safetensors")!
            try await context.downloadAndVerifyFile(
                from: safetensorsURL,
                to: safetensorsDst,
                relativePath: "model.safetensors",
                expectedSHA256: sfEntry?.lfsSHA256,
                expectedSize: sfEntry.flatMap { $0.size > 0 ? $0.size : nil },
                modelID: id,
                progressStart: 0.08,
                progressEnd: 0.82,
                label: "Downloading Qwen3-1.7B-4bit weights...",
                onProgress: onProgress
            )

            onProgress(ModelDownloadProgress(
                modelID: id,
                phase: .packing,
                fractionCompleted: 0.84,
                message: "Packing Qwen3-1.7B-4bit for Metal + ANE..."
            ))
            try Qwen3SafetensorsToQ4Packer.pack(
                sourceURL: safetensorsDst,
                destinationURL: packedDst,
                layout: layout
            ) { packFrac in
                onProgress(ModelDownloadProgress(
                    modelID: .qwen3Instruct1_7BQ4,
                    phase: .packing,
                    fractionCompleted: 0.84 + packFrac * 0.13,
                    message: "Packing Qwen3-1.7B-4bit for Metal + ANE..."
                ))
            }
            try? FileManager.default.removeItem(at: safetensorsDst)
        }

        if let cfgURL = URL(string: "https://huggingface.co/\(Self.defaultHFRepo)/resolve/main/config.json") {
            let cfgDst = stagingDir.appendingPathComponent("config.json")
            try? await context.transport.downloadFile(from: cfgURL, to: cfgDst, headers: context.headers) { _, _ in }
        }
    }
}

/// Supertonic 3 Native TTS (Pure ANE · 0% GPU) handler with zero-Python pure-Swift ONNX -> CoreML V2 conversion.
public struct Supertonic3ANEModelHandler: NativeModelHandler {
    public static let defaultHFRepo = "Supertone/supertonic-3"
    public static let onnxFiles = [
        "duration_predictor.onnx",
        "text_encoder.onnx",
        "vector_estimator.onnx",
        "vocoder.onnx",
    ]
    public static let voiceStyleFiles = [
        "F1.json", "F2.json", "F3.json", "F4.json", "F5.json",
        "M1.json", "M2.json", "M3.json", "M4.json", "M5.json",
    ]

    public let id: DefaultModelID = .supertonic3ANE
    public let descriptor: DefaultModelDescriptor = .supertonic3ANE
    public let cliAliases: [String] = ["supertonic", "supertonic3", "supertonic-3", "tts", "voice", "supertonic-3-ane"]
    public let modelRelativeSubpath: String = Supertonic3ANEConfiguration.defaultModelSubpath
    public let legacyRelativePath: String = Supertonic3ANEConfiguration.defaultRelativeDirectory
    public let onnxConverter: @Sendable (URL, URL, (@Sendable (Double, String) -> Void)?) throws -> Void

    public init(
        onnxConverter: @escaping @Sendable (URL, URL, (@Sendable (Double, String) -> Void)?) throws -> Void = { onnxDir, outDir, onProgress in
            try Supertonic3ONNXToCoreMLV2Converter.convert(onnxDirectory: onnxDir, outputDirectory: outDir, onProgress: onProgress)
        }
    ) {
        self.onnxConverter = onnxConverter
    }

    public func stageCleanInstall(
        into stagingDir: URL,
        context: NativeModelInstallContext,
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void
    ) async throws {
        // 1. Optional direct Hugging Face precompiled bundle override.
        if let hfRepo = context.envValue("SKYDIVE_SUPERTONIC3_V2_HF_REPO") {
            try await context.downloadHuggingFaceSubdirectory(
                repo: hfRepo,
                subdir: modelRelativeSubpath,
                into: stagingDir,
                modelID: id,
                displayName: descriptor.displayName,
                progressStart: 0.04,
                progressEnd: 0.94,
                onProgress: onProgress
            )
            return
        }

        // 2. Optional direct archive URL override.
        if let rawOverride = context.envValue("SKYDIVE_SUPERTONIC3_V2_URL") {
            try await context.downloadAndExtractArchive(
                from: rawOverride,
                into: stagingDir,
                modelID: id,
                displayName: descriptor.displayName,
                onProgress: onProgress
            )
            return
        }

        // 3. Default clean install: official `Supertone/supertonic-3` + pure-Swift ONNX -> CoreML V2 conversion.
        let sourceRepo = context.envValue("SKYDIVE_SUPERTONIC3_HF_REPO") ?? Self.defaultHFRepo
        onProgress(ModelDownloadProgress(
            modelID: id,
            phase: .listing,
            fractionCompleted: 0.02,
            message: "Checking \(sourceRepo) manifest..."
        ))

        let onnxEntries = (try? await context.fetchHuggingFaceTree(repo: sourceRepo, subpath: "onnx")) ?? []
        let styleEntries = (try? await context.fetchHuggingFaceTree(repo: sourceRepo, subpath: "voice_styles")) ?? []
        let onnxMap = Dictionary(uniqueKeysWithValues: onnxEntries.map { ($0.path, $0) })
        let styleMap = Dictionary(uniqueKeysWithValues: styleEntries.map { ($0.path, $0) })

        // Download unicode_indexer.json
        let indexerRel = "onnx/unicode_indexer.json"
        let indexerDst = stagingDir.appendingPathComponent("unicode_indexer.json")
        guard let indexerURL = URL(string: "https://huggingface.co/\(sourceRepo)/resolve/main/\(indexerRel)") else {
            throw ModelDownloadError.invalidManifest("Invalid URL for \(indexerRel)")
        }
        try await context.downloadAndVerifyFile(
            from: indexerURL,
            to: indexerDst,
            relativePath: indexerRel,
            expectedSHA256: onnxMap[indexerRel]?.lfsSHA256,
            expectedSize: onnxMap[indexerRel].flatMap { $0.size > 0 ? $0.size : nil },
            modelID: id,
            progressStart: 0.03,
            progressEnd: 0.05,
            label: "Downloading unicode_indexer.json...",
            onProgress: onProgress
        )

        // Download voice_styles/*.json (F4.json is strictly required; others are best-effort)
        let stylesDir = stagingDir.appendingPathComponent("voice_styles", isDirectory: true)
        try FileManager.default.createDirectory(at: stylesDir, withIntermediateDirectories: true)
        for (idx, fileName) in Self.voiceStyleFiles.enumerated() {
            if Task.isCancelled { throw ModelDownloadError.cancelled }
            let rel = "voice_styles/\(fileName)"
            let dst = stylesDir.appendingPathComponent(fileName)
            guard let url = URL(string: "https://huggingface.co/\(sourceRepo)/resolve/main/\(rel)") else { continue }
            let p0 = 0.05 + Double(idx) / Double(Self.voiceStyleFiles.count) * 0.04
            let p1 = 0.05 + Double(idx + 1) / Double(Self.voiceStyleFiles.count) * 0.04
            if fileName == "\(Supertonic3ANEConfiguration.defaultVoice).json" {
                try await context.downloadAndVerifyFile(
                    from: url,
                    to: dst,
                    relativePath: rel,
                    expectedSHA256: styleMap[rel]?.lfsSHA256,
                    expectedSize: styleMap[rel].flatMap { $0.size > 0 ? $0.size : nil },
                    modelID: id,
                    progressStart: p0,
                    progressEnd: p1,
                    label: "Downloading voice style \(fileName)...",
                    onProgress: onProgress
                )
            } else {
                do {
                    try await context.downloadAndVerifyFile(
                        from: url,
                        to: dst,
                        relativePath: rel,
                        expectedSHA256: styleMap[rel]?.lfsSHA256,
                        expectedSize: styleMap[rel].flatMap { $0.size > 0 ? $0.size : nil },
                        modelID: id,
                        progressStart: p0,
                        progressEnd: p1,
                        label: "Downloading voice style \(fileName)...",
                        onProgress: onProgress
                    )
                } catch let err as ModelDownloadError {
                    if case .checksumMismatch = err {
                        throw err
                    }
                    try? FileManager.default.removeItem(at: dst)
                } catch {
                    try? FileManager.default.removeItem(at: dst)
                }
            }
        }

        // Download all 4 official ONNX graphs into temporary `.onnx-staging/`
        let onnxStagingDir = stagingDir.appendingPathComponent(".onnx-staging", isDirectory: true)
        try FileManager.default.createDirectory(at: onnxStagingDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: onnxStagingDir) }

        let totalONNXBytes = max(1, Self.onnxFiles.reduce(Int64(0)) { acc, name in
            acc + max(0, onnxMap["onnx/\(name)"]?.size ?? 0)
        })
        let downloadSpan = 0.64 - 0.09
        var completedONNXBytes: Int64 = 0
        for (idx, fileName) in Self.onnxFiles.enumerated() {
            if Task.isCancelled { throw ModelDownloadError.cancelled }
            let rel = "onnx/\(fileName)"
            let meta = onnxMap[rel]
            let dst = onnxStagingDir.appendingPathComponent(fileName)
            guard let url = URL(string: "https://huggingface.co/\(sourceRepo)/resolve/main/\(rel)") else {
                throw ModelDownloadError.invalidManifest("Invalid URL for \(rel)")
            }
            let fileWeight: Double
            let startFrac: Double
            if totalONNXBytes > 1 {
                startFrac = 0.09 + Double(completedONNXBytes) / Double(totalONNXBytes) * downloadSpan
                fileWeight = max(0.02, Double(max(0, meta?.size ?? 0)) / Double(totalONNXBytes) * downloadSpan)
            } else {
                fileWeight = downloadSpan / Double(Self.onnxFiles.count)
                startFrac = 0.09 + Double(idx) * fileWeight
            }
            let endFrac = min(0.64, startFrac + fileWeight)
            try await context.downloadAndVerifyFile(
                from: url,
                to: dst,
                relativePath: rel,
                expectedSHA256: meta?.lfsSHA256,
                expectedSize: meta.flatMap { $0.size > 0 ? $0.size : nil },
                modelID: id,
                progressStart: startFrac,
                progressEnd: endFrac,
                label: "Downloading \(fileName)...",
                onProgress: onProgress
            )
            completedONNXBytes += max(0, meta?.size ?? 0)
        }

        // Convert ONNX -> Pure-ANE CoreML V2 natively in Swift (zero Python dependency)
        onProgress(ModelDownloadProgress(
            modelID: id,
            phase: .packing,
            fractionCompleted: 0.66,
            message: "Converting \(descriptor.displayName) for Apple Neural Engine..."
        ))
        try onnxConverter(onnxStagingDir, stagingDir) { frac, msg in
            onProgress(ModelDownloadProgress(
                modelID: .supertonic3ANE,
                phase: .packing,
                fractionCompleted: 0.66 + frac * 0.29,
                message: msg
            ))
        }
    }
}

/// Silero VAD v6.2 (CPU-only CoreML) handler.
public struct SileroVADModelHandler: NativeModelHandler {
    public static let defaultHFRepo = "aufklarer/Silero-VAD-v6.2.1-CoreML"
    public static let subdir = "silero_vad.mlmodelc"

    public let id: DefaultModelID = .sileroVAD
    public let descriptor: DefaultModelDescriptor = .sileroVAD
    public let cliAliases: [String] = ["vad", "silero", "silero-vad", "silero-vad-coreml"]
    public let modelRelativeSubpath: String = "silero-vad-coreml"
    public let legacyRelativePath: String = "experiments/models/silero-vad-coreml"

    public init() {}

    public func stageCleanInstall(
        into stagingDir: URL,
        context: NativeModelInstallContext,
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void
    ) async throws {
        let repo = context.envValue("SKYDIVE_SILERO_VAD_HF_REPO") ?? Self.defaultHFRepo
        let modelDstDir = stagingDir.appendingPathComponent(Self.subdir, isDirectory: true)
        try await context.downloadHuggingFaceSubdirectory(
            repo: repo,
            subdir: Self.subdir,
            into: modelDstDir,
            modelID: id,
            displayName: descriptor.displayName,
            progressStart: 0.08,
            progressEnd: 0.94,
            onProgress: onProgress
        )
        if let cfgURL = URL(string: "https://huggingface.co/\(repo)/resolve/main/config.json") {
            let cfgDst = stagingDir.appendingPathComponent("config.json")
            try? await context.transport.downloadFile(from: cfgURL, to: cfgDst, headers: context.headers) { _, _ in }
        }
    }
}
