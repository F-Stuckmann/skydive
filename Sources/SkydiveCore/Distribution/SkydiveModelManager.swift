import CryptoKit
import Foundation

/// Streaming SHA-256 checksum verifier and `SHA256SUMS.txt` parser.
public enum SHA256ChecksumVerifier {
    public static func sha256Hex(fileURL: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }
        var hasher = SHA256()
        let chunkSize = 1024 * 1024
        while true {
            let chunk = try handle.read(upToCount: chunkSize) ?? Data()
            if chunk.isEmpty { break }
            hasher.update(data: chunk)
        }
        let digest = hasher.finalize()
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    /// Parses standard `shasum -a 256` output (`<hex>  <filename>` or `<hex> *<filename>`).
    /// Returns a map from normalized filename to lowercase 64-char hex digest.
    public static func parseSHA256Sums(_ text: String) -> [String: String] {
        var result: [String: String] = [:]
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty || line.hasPrefix("#") { continue }
            guard let firstSpace = line.firstIndex(where: { $0 == " " || $0 == "\t" }) else { continue }
            let hash = String(line[..<firstSpace]).lowercased()
            guard hash.count == 64, hash.allSatisfy({ $0.isHexDigit }) else { continue }
            var remainder = line[firstSpace...].trimmingCharacters(in: .whitespacesAndNewlines)
            if remainder.hasPrefix("*") {
                remainder.removeFirst()
            }
            let fileName = URL(fileURLWithPath: remainder).lastPathComponent
            if !fileName.isEmpty && !remainder.isEmpty {
                result[remainder] = hash
                if remainder != fileName {
                    result[fileName] = hash
                }
            }
        }
        return result
    }
}

/// Canonical identifiers for Skydive's default downloadable local models.
public enum DefaultModelID: String, Codable, Sendable, CaseIterable, Identifiable {
    case cohere2NanoANE = "cohere-transcribe-2.0-nano-ane"
    case qwen3Instruct1_7BQ4 = "qwen3-1.7b-4bit"
    case supertonic3ANE = "supertonic-3-ane"
    case sileroVAD = "silero-vad-coreml"

    public var id: String { rawValue }
}

/// Static descriptor for a default Skydive local model bundle.
public struct DefaultModelDescriptor: Codable, Sendable, Equatable, Identifiable {
    public let id: DefaultModelID
    public let displayName: String
    public let roleSummary: String
    public let approximateDownloadMB: Int
    public let requiredRelativeFiles: [String]
    public let isDefault: Bool

    public init(
        id: DefaultModelID,
        displayName: String,
        roleSummary: String,
        approximateDownloadMB: Int,
        requiredRelativeFiles: [String],
        isDefault: Bool = true
    ) {
        self.id = id
        self.displayName = displayName
        self.roleSummary = roleSummary
        self.approximateDownloadMB = approximateDownloadMB
        self.requiredRelativeFiles = requiredRelativeFiles
        self.isDefault = isDefault
    }

    public static let cohere2NanoANE = DefaultModelDescriptor(
        id: .cohere2NanoANE,
        displayName: "Cohere Transcribe 2 Nano (Pure ANE · 0% GPU)",
        roleSummary: "Default multilingual STT (EN+DE+12) · B=4 AC context biasing · ~530 MB disk",
        approximateDownloadMB: 870,
        requiredRelativeFiles: [
            "CohereEncoder_v2.mlmodelc",
            "CohereDecoder_v2.mlmodelc",
            "decoder_token_embeddings.bin",
            "cohere_ane_config.json",
            "tokenizer.json",
        ]
    )

    public static let qwen3Instruct1_7BQ4 = DefaultModelDescriptor(
        id: .qwen3Instruct1_7BQ4,
        displayName: "Qwen3-1.7B-4bit (Metal + ANE)",
        roleSummary: "Default local LLM · speech cleanup & context",
        approximateDownloadMB: 950,
        requiredRelativeFiles: [
            "qwen3_base_instruct_q4_g64.bin",
            "tokenizer.json",
        ]
    )

    public static let supertonic3ANE = DefaultModelDescriptor(
        id: .supertonic3ANE,
        displayName: "Supertonic 3 TTS (Pure ANE · 0% GPU)",
        roleSummary: "Default native neural speech & selected-text reader · 207x RTFx · ~197 MB disk",
        approximateDownloadMB: 400,
        requiredRelativeFiles: Supertonic3ANEConfiguration.requiredRelativeFiles
    )

    public static let sileroVAD = DefaultModelDescriptor(
        id: .sileroVAD,
        displayName: "Silero VAD v6.2 (Neural Speech · CPU)",
        roleSummary: "Neural voice activity detector · prevents cutoffs & false triggers · 0% ANE/GPU",
        approximateDownloadMB: 1,
        requiredRelativeFiles: [
            "silero_vad.mlmodelc/model.mil",
            "silero_vad.mlmodelc/weights/weight.bin",
            "silero_vad.mlmodelc/coremldata.bin",
            "silero_vad.mlmodelc/metadata.json",
        ]
    )

    public static var allDefaults: [DefaultModelDescriptor] {
        NativeModelRegistry.defaultRegistry.descriptors
    }

    public static func defaults(
        for memoryMode: SkydiveMemoryBudgetMode,
        allocation: LowMemoryAllocationPlan? = nil
    ) -> [DefaultModelDescriptor] {
        NativeModelRegistry.defaultRegistry.descriptors(for: memoryMode, allocation: allocation)
    }
}

/// Canonical policy determining when Skydive presents the startup default-model download prompt
/// and which models are pre-selected for one-click download.
public enum StartupModelPromptPolicy {
    public static let suppressPromptDefaultsKey = "com.skydive.macos.suppressStartupModelPrompt"

    public static func shouldPresentPrompt(
        statuses: [ModelArtifactStatus],
        userSuppressed: Bool,
        memoryMode: SkydiveMemoryBudgetMode = .fullPerformance
    ) -> Bool {
        guard !userSuppressed else { return false }
        let requiredIDs = Set(DefaultModelDescriptor.defaults(for: memoryMode).map(\.id))
        return statuses.contains { requiredIDs.contains($0.id) && !$0.isInstalled }
    }

    public static func defaultSelectedModelIDs(
        from statuses: [ModelArtifactStatus],
        memoryMode: SkydiveMemoryBudgetMode = .fullPerformance
    ) -> [DefaultModelID] {
        let requiredIDs = Set(DefaultModelDescriptor.defaults(for: memoryMode).map(\.id))
        return statuses
            .filter { requiredIDs.contains($0.id) && !$0.isInstalled }
            .map(\.id)
    }

    public static func estimatedDownloadMB(for ids: [DefaultModelID]) -> Int {
        let unique = Set(ids)
        return DefaultModelDescriptor.allDefaults
            .filter { unique.contains($0.id) }
            .reduce(0) { $0 + $1.approximateDownloadMB }
    }
}

/// Live installation status for a default Skydive model.
public struct ModelArtifactStatus: Codable, Sendable, Equatable, Identifiable {
    public var id: DefaultModelID { descriptor.id }
    public let descriptor: DefaultModelDescriptor
    public let isInstalled: Bool
    public let installedDirectoryPath: String?
    public let resolvedSource: ArtifactResolutionSource
    public let missingFiles: [String]

    public init(
        descriptor: DefaultModelDescriptor,
        isInstalled: Bool,
        installedDirectoryPath: String?,
        resolvedSource: ArtifactResolutionSource,
        missingFiles: [String]
    ) {
        self.descriptor = descriptor
        self.isInstalled = isInstalled
        self.installedDirectoryPath = installedDirectoryPath
        self.resolvedSource = resolvedSource
        self.missingFiles = missingFiles
    }
}

/// Progress snapshot emitted during default model download/verify/pack/install.
public struct ModelDownloadProgress: Sendable, Equatable {
    public enum Phase: String, Codable, Sendable, Equatable {
        case listing
        case downloading
        case verifying
        case packing
        case installing
        case completed
        case failed
    }

    public let modelID: DefaultModelID
    public let phase: Phase
    public let fractionCompleted: Double
    public let bytesDownloaded: Int64
    public let totalBytes: Int64?
    public let message: String

    public init(
        modelID: DefaultModelID,
        phase: Phase,
        fractionCompleted: Double,
        bytesDownloaded: Int64 = 0,
        totalBytes: Int64? = nil,
        message: String
    ) {
        self.modelID = modelID
        self.phase = phase
        self.fractionCompleted = max(0.0, min(1.0, fractionCompleted))
        self.bytesDownloaded = bytesDownloaded
        self.totalBytes = totalBytes
        self.message = message
    }
}

/// Typed errors emitted by `SkydiveModelManager`.
public enum ModelDownloadError: Error, LocalizedError, Sendable, Equatable {
    case httpError(statusCode: Int, url: String)
    case invalidManifest(String)
    case unsafeRelativePath(String)
    case emptyDownload(String)
    case checksumMismatch(file: String, expected: String, actual: String)
    case incompleteInstall(model: String, missingFiles: [String])
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .httpError(let code, let url):
            return "Download failed with HTTP \(code) for \(url)"
        case .invalidManifest(let detail):
            return "Invalid Hugging Face file manifest: \(detail)"
        case .unsafeRelativePath(let path):
            return "Refusing unsafe archive/manifest path: \(path)"
        case .emptyDownload(let file):
            return "Downloaded file is empty: \(file)"
        case .checksumMismatch(let file, let expected, let actual):
            return "SHA-256 mismatch for \(file) (expected \(expected.prefix(12))..., got \(actual.prefix(12))...)"
        case .incompleteInstall(let model, let missingFiles):
            return "Incomplete install for \(model); missing required files: \(missingFiles.joined(separator: ", "))"
        case .cancelled:
            return "Model download was cancelled"
        }
    }
}

/// Injectable network transport for `SkydiveModelManager` so unit tests run 100% offline.
public protocol ModelDownloadTransport: Sendable {
    func fetchData(from url: URL, headers: [String: String]) async throws -> (Data, Int)
    func downloadFile(
        from url: URL,
        to destination: URL,
        headers: [String: String],
        onProgress: @escaping @Sendable (Int64, Int64?) -> Void
    ) async throws
}

/// Production streaming HTTP downloader backed by `URLSession.bytes`.
public struct URLSessionModelDownloadTransport: ModelDownloadTransport {
    private let timeoutSeconds: TimeInterval

    public init(timeoutSeconds: TimeInterval = 300) {
        self.timeoutSeconds = timeoutSeconds
    }

    public func fetchData(from url: URL, headers: [String: String]) async throws -> (Data, Int) {
        var req = URLRequest(url: url)
        req.timeoutInterval = min(60, timeoutSeconds)
        req.cachePolicy = .reloadIgnoringLocalCacheData
        var hasCacheControl = false
        for (k, v) in headers {
            if k.caseInsensitiveCompare("Cache-Control") == .orderedSame {
                hasCacheControl = true
            }
            req.setValue(v, forHTTPHeaderField: k)
        }
        if !hasCacheControl {
            req.setValue("no-cache", forHTTPHeaderField: "Cache-Control")
        }
        let (data, response) = try await URLSession.shared.data(for: req)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 200
        return (data, status)
    }

    public func downloadFile(
        from url: URL,
        to destination: URL,
        headers: [String: String],
        onProgress: @escaping @Sendable (Int64, Int64?) -> Void
    ) async throws {
        var req = URLRequest(url: url)
        req.timeoutInterval = timeoutSeconds
        for (k, v) in headers { req.setValue(v, forHTTPHeaderField: k) }

        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = timeoutSeconds
        config.timeoutIntervalForResource = max(timeoutSeconds, 1800)
        let session = URLSession(configuration: config)
        defer { session.invalidateAndCancel() }

        let (asyncBytes, response) = try await session.bytes(for: req)
        guard let http = response as? HTTPURLResponse else {
            throw ModelDownloadError.httpError(statusCode: 0, url: url.absoluteString)
        }
        guard (200...299).contains(http.statusCode) else {
            throw ModelDownloadError.httpError(statusCode: http.statusCode, url: url.absoluteString)
        }

        let expectedLength: Int64? = http.expectedContentLength > 0 ? http.expectedContentLength : nil
        let fm = FileManager.default
        try fm.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        if fm.fileExists(atPath: destination.path) {
            try fm.removeItem(at: destination)
        }
        guard fm.createFile(atPath: destination.path, contents: nil) else {
            throw CocoaError(.fileWriteUnknown)
        }

        let handle = try FileHandle(forWritingTo: destination)
        defer { try? handle.close() }

        var buffer = Data()
        buffer.reserveCapacity(256 * 1024)
        var downloaded: Int64 = 0
        var lastReportBytes: Int64 = 0

        for try await byte in asyncBytes {
            if Task.isCancelled {
                throw ModelDownloadError.cancelled
            }
            buffer.append(byte)
            if buffer.count >= 256 * 1024 {
                try handle.write(contentsOf: buffer)
                downloaded += Int64(buffer.count)
                buffer.removeAll(keepingCapacity: true)
                if downloaded - lastReportBytes >= 512 * 1024 {
                    lastReportBytes = downloaded
                    onProgress(downloaded, expectedLength)
                }
            }
        }
        if !buffer.isEmpty {
            try handle.write(contentsOf: buffer)
            downloaded += Int64(buffer.count)
        }
        try handle.synchronize()
        onProgress(downloaded, expectedLength ?? downloaded)
    }
}

/// Entry parsed from Hugging Face `/api/models/<repo>/tree/main/...`.
public struct HuggingFaceTreeEntry: Sendable, Equatable {
    public let path: String
    public let size: Int64
    public let lfsSHA256: String?

    public init(path: String, size: Int64, lfsSHA256: String? = nil) {
        self.path = path
        self.size = size
        self.lfsSHA256 = lfsSHA256
    }
}

/// Canonical manager for inspecting, downloading, verifying, and packing Skydive's default local models.
public struct RetiredModelPruneResult: Codable, Sendable, Equatable {
    public let removedDirectories: [String]
    public let reclaimedBytes: Int64
    public let failedDirectories: [String]

    public init(
        removedDirectories: [String],
        reclaimedBytes: Int64,
        failedDirectories: [String]
    ) {
        self.removedDirectories = removedDirectories
        self.reclaimedBytes = reclaimedBytes
        self.failedDirectories = failedDirectories
    }
}

public struct SkydiveModelManager: Sendable {
    public static let retiredModelDirectoryNames: [String] = [
        "whisper-large-v3-ane",
        "whisper-large-v3-turbo-ane",
        "whisper-large-v3-turbo",
        "whisper-large-v3",
    ]

    public static let cohere2NanoHFRepo = Cohere2NanoModelHandler.defaultHFRepo
    public static let qwen3InstructRepo = Qwen3InstructQ4ModelHandler.defaultHFRepo
    public static let supertonic3HFRepo = Supertonic3ANEModelHandler.defaultHFRepo
    public static let sileroVADHFRepo = SileroVADModelHandler.defaultHFRepo
    public static let sileroVADSubdir = SileroVADModelHandler.subdir

    private let transport: any ModelDownloadTransport
    private let environment: [String: String]
    private let bundle: Bundle
    public let registry: NativeModelRegistry

    public init(
        transport: any ModelDownloadTransport = URLSessionModelDownloadTransport(),
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundle: Bundle = .main,
        llmLayout: Qwen3Q4ModelLayout = .qwen3_1_7B,
        cohere2NanoLayout: Cohere2NanoV2ModelLayout = .cohere2Nano
    ) {
        self.transport = transport
        self.environment = environment
        self.bundle = bundle
        self.registry = NativeModelRegistry.makeDefault(
            llmLayout: llmLayout,
            cohere2NanoLayout: cohere2NanoLayout
        )
    }

    public init(
        transport: any ModelDownloadTransport = URLSessionModelDownloadTransport(),
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundle: Bundle = .main,
        registry: NativeModelRegistry
    ) {
        self.transport = transport
        self.environment = environment
        self.bundle = bundle
        self.registry = registry
    }

    public var modelsDirectory: URL {
        SkydiveArtifactPaths.modelsDirectory(environment: environment)
    }

    /// Returns installation status for every registered default Skydive model.
    public func statusSnapshot() -> [ModelArtifactStatus] {
        let ctx = NativeModelStatusContext(environment: environment, bundle: bundle)
        return registry.handlers.map { $0.status(in: ctx) }
    }

    /// Returns installation status for the default models required by `memoryMode`.
    public func statusSnapshot(
        for memoryMode: SkydiveMemoryBudgetMode,
        allocation: LowMemoryAllocationPlan? = nil
    ) -> [ModelArtifactStatus] {
        let ctx = NativeModelStatusContext(environment: environment, bundle: bundle)
        return registry.handlers
            .filter { $0.isRequired(for: memoryMode, allocation: allocation) }
            .map { $0.status(in: ctx) }
    }

    public func areAllDefaultModelsInstalled() -> Bool {
        statusSnapshot().allSatisfy(\.isInstalled)
    }

    public func areAllDefaultModelsInstalled(
        for memoryMode: SkydiveMemoryBudgetMode,
        allocation: LowMemoryAllocationPlan? = nil
    ) -> Bool {
        statusSnapshot(for: memoryMode, allocation: allocation).allSatisfy(\.isInstalled)
    }

    public func status(for descriptor: DefaultModelDescriptor) -> ModelArtifactStatus {
        let ctx = NativeModelStatusContext(environment: environment, bundle: bundle)
        if let handler = registry.handler(for: descriptor.id) {
            return handler.status(in: ctx)
        }
        return ModelArtifactStatus(
            descriptor: descriptor,
            isInstalled: false,
            installedDirectoryPath: nil,
            resolvedSource: .missing,
            missingFiles: descriptor.requiredRelativeFiles
        )
    }

    public func downloadDefaultModels(
        force: Bool = false,
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void = { _ in }
    ) async throws -> [ModelArtifactStatus] {
        let statuses = try await downloadModels(registry.handlers.map(\.id), force: force, onProgress: onProgress)
        if status(for: .cohere2NanoANE).isInstalled {
            _ = pruneRetiredModels()
        }
        return statuses
    }

    public func downloadDefaultModels(
        for memoryMode: SkydiveMemoryBudgetMode,
        allocation: LowMemoryAllocationPlan? = nil,
        force: Bool = false,
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void = { _ in }
    ) async throws -> [ModelArtifactStatus] {
        let ids = registry.descriptors(for: memoryMode, allocation: allocation).map(\.id)
        let allStatuses = try await downloadModels(ids, force: force, onProgress: onProgress)
        if status(for: .cohere2NanoANE).isInstalled {
            _ = pruneRetiredModels()
        }
        let requiredIDs = Set(ids)
        return allStatuses.filter { requiredIDs.contains($0.id) }
    }

    /// Returns existing retired model directories (e.g. legacy Whisper models) across active search roots.
    public func retiredModelDirectoriesPresent() -> [URL] {
        let fm = FileManager.default
        let activeNames = Set(DefaultModelID.allCases.map(\.rawValue))
        var candidates: [URL] = []
        var seenPaths = Set<String>()

        for root in retiredModelSearchRoots() {
            for name in Self.retiredModelDirectoryNames where !activeNames.contains(name) {
                let candidate = root.appendingPathComponent(name, isDirectory: true)
                let stdPath = candidate.standardizedFileURL.path
                guard seenPaths.insert(stdPath).inserted else { continue }
                let exists = fm.fileExists(atPath: stdPath)
                    || (try? fm.attributesOfItem(atPath: stdPath)) != nil
                if exists {
                    candidates.append(candidate)
                }
            }
        }
        return candidates
    }

    /// Removes retired model directories across active search roots without ever touching active default models.
    @discardableResult
    public func pruneRetiredModels() -> RetiredModelPruneResult {
        let fm = FileManager.default
        var removed: [String] = []
        var failed: [String] = []
        var reclaimed: Int64 = 0

        for url in retiredModelDirectoriesPresent() {
            let path = url.standardizedFileURL.path
            let bytes = Self.directoryRegularFileBytes(at: url)
            do {
                try fm.removeItem(at: url)
                removed.append(path)
                reclaimed += bytes
            } catch {
                failed.append(path)
            }
        }

        return RetiredModelPruneResult(
            removedDirectories: removed,
            reclaimedBytes: reclaimed,
            failedDirectories: failed
        )
    }

    private func retiredModelSearchRoots() -> [URL] {
        var roots: [URL] = []
        var seen = Set<String>()

        let appendUnique: (URL) -> Void = { url in
            let std = url.standardizedFileURL
            if seen.insert(std.path).inserted {
                roots.append(std)
            }
        }

        appendUnique(modelsDirectory)
        let hasOverride = !(environment["SKYDIVE_MODELS_DIR"]?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        if !hasOverride {
            appendUnique(SkydiveArtifactPaths.legacyModelsDirectory())
        }
        return roots
    }

    private static func directoryRegularFileBytes(at root: URL) -> Int64 {
        let fm = FileManager.default
        let rootPath = root.standardizedFileURL.path
        if let attrs = try? fm.attributesOfItem(atPath: rootPath),
           let type = attrs[.type] as? FileAttributeType
        {
            if type == .typeSymbolicLink {
                return 0
            }
            if type == .typeRegular {
                return (attrs[.size] as? NSNumber)?.int64Value ?? 0
            }
        }

        guard let enumerator = fm.enumerator(
            at: root,
            includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey],
            options: []
        ) else {
            return 0
        }

        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            guard let values = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey]) else {
                continue
            }
            if values.isSymbolicLink == true {
                continue
            }
            if values.isRegularFile == true, let size = values.fileSize {
                total += Int64(size)
            }
        }
        return total
    }

    public func downloadModels(
        _ ids: [DefaultModelID],
        force: Bool = false,
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void = { _ in }
    ) async throws -> [ModelArtifactStatus] {
        var uniqueIDs: [DefaultModelID] = []
        var seen = Set<DefaultModelID>()
        for id in ids where seen.insert(id).inserted {
            uniqueIDs.append(id)
        }
        guard !uniqueIDs.isEmpty else {
            return statusSnapshot()
        }
        for id in uniqueIDs {
            if Task.isCancelled { throw ModelDownloadError.cancelled }
            _ = try await downloadModel(id, force: force, onProgress: onProgress)
        }
        return statusSnapshot()
    }

    public func downloadModel(
        _ id: DefaultModelID,
        force: Bool = false,
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void = { _ in }
    ) async throws -> ModelArtifactStatus {
        guard let handler = registry.handler(for: id) else {
            throw ModelDownloadError.invalidManifest("No native model handler registered for '\(id.rawValue)'")
        }
        let descriptor = handler.descriptor
        let statusCtx = NativeModelStatusContext(environment: environment, bundle: bundle)
        let current = handler.status(in: statusCtx)
        if !force && current.isInstalled {
            onProgress(ModelDownloadProgress(
                modelID: id,
                phase: .completed,
                fractionCompleted: 1.0,
                message: "\(descriptor.displayName) already installed"
            ))
            return current
        }

        let fm = FileManager.default
        try fm.createDirectory(at: modelsDirectory, withIntermediateDirectories: true)
        let stagingDir = modelsDirectory.appendingPathComponent(".staging-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: stagingDir, withIntermediateDirectories: true)
        defer {
            try? fm.removeItem(at: stagingDir)
        }

        let targetDir = modelsDirectory.appendingPathComponent(handler.modelRelativeSubpath, isDirectory: true)
        let installCtx = NativeModelInstallContext(
            modelsDirectory: modelsDirectory,
            environment: environment,
            bundle: bundle,
            transport: transport,
            headers: huggingFaceHeaders()
        )

        do {
            try await handler.stageCleanInstall(into: stagingDir, context: installCtx, onProgress: onProgress)

            // Canonical post-stage completeness gate: refuse atomic swap if any required artifact is missing.
            let missing = descriptor.requiredRelativeFiles.filter { rel in
                !fm.fileExists(atPath: stagingDir.appendingPathComponent(rel).path)
            }
            guard missing.isEmpty else {
                throw ModelDownloadError.incompleteInstall(model: descriptor.displayName, missingFiles: missing)
            }

            onProgress(ModelDownloadProgress(
                modelID: id,
                phase: .installing,
                fractionCompleted: 0.98,
                message: "Installing \(descriptor.displayName)..."
            ))
            try Self.atomicReplaceDirectory(stagingDir: stagingDir, targetDir: targetDir)
        } catch {
            let msg = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
            onProgress(ModelDownloadProgress(
                modelID: id,
                phase: .failed,
                fractionCompleted: 0.0,
                message: msg
            ))
            throw error
        }

        let updated = handler.status(in: statusCtx)
        onProgress(ModelDownloadProgress(
            modelID: id,
            phase: .completed,
            fractionCompleted: 1.0,
            message: "\(descriptor.displayName) installed"
        ))
        return updated
    }

    public static func extractArchiveSafely(archiveURL: URL, into destinationDir: URL) throws {
        let lower = archiveURL.lastPathComponent.lowercased()
        let isTar = lower.hasSuffix(".tar.gz") || lower.hasSuffix(".tgz") || lower.hasSuffix(".tar")
        let toolPath = isTar ? "/usr/bin/tar" : "/usr/bin/unzip"

        // List entries first and validate against path traversal.
        let listProc = Process()
        listProc.executableURL = URL(fileURLWithPath: toolPath)
        listProc.arguments = isTar ? ["-tf", archiveURL.path] : ["-Z1", archiveURL.path]
        let listPipe = Pipe()
        listProc.standardOutput = listPipe
        listProc.standardError = Pipe()
        try listProc.run()
        let listData = listPipe.fileHandleForReading.readDataToEndOfFile()
        listProc.waitUntilExit()
        guard listProc.terminationStatus == 0 else {
            throw ModelDownloadError.invalidManifest("Unable to inspect archive \(archiveURL.lastPathComponent)")
        }
        let listing = String(decoding: listData, as: UTF8.self)
        for rawEntry in listing.split(whereSeparator: \.isNewline) {
            let trimmed = rawEntry.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty || trimmed == "." || trimmed == "./" { continue }
            var normalized = trimmed
            if normalized.hasPrefix("./") { normalized.removeFirst(2) }
            while normalized.hasSuffix("/") { normalized.removeLast() }
            if normalized.isEmpty { continue }
            try validateRelativePath(normalized)
        }

        let extractProc = Process()
        extractProc.executableURL = URL(fileURLWithPath: toolPath)
        extractProc.arguments = isTar
            ? ["-xf", archiveURL.path, "-C", destinationDir.path]
            : ["-oq", archiveURL.path, "-d", destinationDir.path]
        let errPipe = Pipe()
        extractProc.standardError = errPipe
        try extractProc.run()
        extractProc.waitUntilExit()
        guard extractProc.terminationStatus == 0 else {
            let msg = String(decoding: errPipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            throw ModelDownloadError.invalidManifest("Failed to extract \(archiveURL.lastPathComponent): \(msg)")
        }
    }

    // MARK: - Helpers

    private func huggingFaceHeaders() -> [String: String] {
        var headers = ["User-Agent": "Skydive/\(SkydiveBuildInfo.current(bundle: bundle, environment: environment).version)"]
        let token = environment["HF_TOKEN"]?.trimmingCharacters(in: .whitespacesAndNewlines)
            ?? environment["HUGGING_FACE_HUB_TOKEN"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        if let token, !token.isEmpty {
            headers["Authorization"] = "Bearer \(token)"
        }
        return headers
    }


    /// Parses Hugging Face `/api/models/.../tree/...` JSON array returning file entries only.
    public static func parseHuggingFaceTree(data: Data) throws -> [HuggingFaceTreeEntry] {
        let obj: Any
        do {
            obj = try JSONSerialization.jsonObject(with: data, options: [])
        } catch {
            throw ModelDownloadError.invalidManifest("Malformed JSON: \(error.localizedDescription)")
        }
        guard let array = obj as? [[String: Any]] else {
            throw ModelDownloadError.invalidManifest("Expected JSON array from Hugging Face tree API")
        }
        var entries: [HuggingFaceTreeEntry] = []
        for item in array {
            let type = item["type"] as? String ?? ""
            guard type == "file" else { continue }
            guard let path = item["path"] as? String, !path.isEmpty else { continue }
            let size = (item["size"] as? NSNumber)?.int64Value ?? 0
            let lfs = item["lfs"] as? [String: Any]
            let sha = (lfs?["oid"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
            entries.append(HuggingFaceTreeEntry(path: path, size: size, lfsSHA256: sha))
        }
        return entries
    }

    /// Rejects absolute paths, empty paths, and `..` path traversal components.
    public static func validateRelativePath(_ relativePath: String) throws {
        guard !relativePath.isEmpty,
              !relativePath.hasPrefix("/"),
              !relativePath.hasPrefix("\\")
        else {
            throw ModelDownloadError.unsafeRelativePath(relativePath)
        }
        let parts = relativePath.split(separator: "/", omittingEmptySubsequences: false)
        for part in parts {
            if part == ".." || part == "." || part.isEmpty {
                throw ModelDownloadError.unsafeRelativePath(relativePath)
            }
        }
    }

    static func encodeURLPath(_ path: String) -> String {
        path.split(separator: "/", omittingEmptySubsequences: true)
            .map { seg in
                String(seg).addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? String(seg)
            }
            .joined(separator: "/")
    }

    private static func atomicReplaceDirectory(stagingDir: URL, targetDir: URL) throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: targetDir.path) {
            let backupDir = targetDir.deletingLastPathComponent()
                .appendingPathComponent(".backup-\(targetDir.lastPathComponent)-\(UUID().uuidString)", isDirectory: true)
            try fm.moveItem(at: targetDir, to: backupDir)
            do {
                try fm.moveItem(at: stagingDir, to: targetDir)
                try? fm.removeItem(at: backupDir)
            } catch {
                try? fm.moveItem(at: backupDir, to: targetDir)
                throw error
            }
        } else {
            try fm.moveItem(at: stagingDir, to: targetDir)
        }
    }
}
