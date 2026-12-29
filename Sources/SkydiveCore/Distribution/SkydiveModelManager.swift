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
    case whisperLargeV3TurboANE = "whisper-large-v3-turbo-ane"
    case whisperLargeV3ANE = "whisper-large-v3-ane"
    case qwen3Instruct1_7BQ4 = "qwen3-1.7b-4bit"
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

    public static let whisperLargeV3TurboANE = DefaultModelDescriptor(
        id: .whisperLargeV3TurboANE,
        displayName: "Whisper Large v3 Turbo V2 (Draft · ANE)",
        roleSummary: "Default fast draft encoder/decoder · speculative pair · 0% GPU",
        approximateDownloadMB: 1550,
        requiredRelativeFiles: [
            "MelSpectrogram.mlmodelc",
            "TextDecoder_v2.mlmodelc",
            "decoder_token_embeddings.bin",
            "decoder_pos_embeddings.bin",
            "v2_config.json",
            "tokenizer.json",
        ]
    )

    public static let whisperLargeV3ANE = DefaultModelDescriptor(
        id: .whisperLargeV3ANE,
        displayName: "Whisper Large v3 Full V2 (Verifier · ANE)",
        roleSummary: "Default lossless 32L verifier · 99 languages · 0% GPU",
        approximateDownloadMB: 2950,
        requiredRelativeFiles: [
            "MelSpectrogram.mlmodelc",
            "AudioEncoder_v2.mlmodelc",
            "TextDecoder_v2.mlmodelc",
            "decoder_token_embeddings.bin",
            "decoder_pos_embeddings.bin",
            "v2_config.json",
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

    public static let allDefaults: [DefaultModelDescriptor] = [
        .whisperLargeV3TurboANE,
        .whisperLargeV3ANE,
        .qwen3Instruct1_7BQ4,
        .sileroVAD,
    ]

    public static func defaults(
        for memoryMode: SkydiveMemoryBudgetMode,
        allocation: LowMemoryAllocationPlan? = nil
    ) -> [DefaultModelDescriptor] {
        switch memoryMode {
        case .fullPerformance:
            return allDefaults
        case .lowMemory4GB:
            guard let allocation else {
                // Default low-memory download includes all 4 so the best model
                // (Speculative Pair + Large-v3 Full + Silero VAD) is always available.
                return allDefaults
            }
            switch allocation.sttSelection {
            case .speculativePair:
                return allocation.features.requiresAnyLLM
                    ? allDefaults
                    : [.whisperLargeV3ANE, .whisperLargeV3TurboANE, .sileroVAD]
            case .standaloneLargeV3:
                return [.whisperLargeV3ANE, .qwen3Instruct1_7BQ4, .sileroVAD]
            }
        }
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
public struct SkydiveModelManager: Sendable {
    public static let whisperV2ReleaseTag = "models-v2"
    public static let whisperTurboV2ArchiveName = "whisper-large-v3-turbo-ane-v2.tar.gz"
    public static let whisperLargeV3V2ArchiveName = "whisper-large-v3-ane-v2.tar.gz"
    public static let whisperTurboHFRepo = "openai/whisper-large-v3-turbo"
    public static let whisperLargeV3HFRepo = "openai/whisper-large-v3"
    public static let whisperMelCoreMLRepo = "argmaxinc/whisperkit-coreml"
    public static let whisperMelCoreMLSubdir = "openai_whisper-large-v3-v20240930_turbo_632MB/MelSpectrogram.mlmodelc"
    public static let whisperTokenizerRepo = "openai/whisper-large-v3-turbo"
    public static let qwen3InstructRepo = "mlx-community/Qwen3-1.7B-4bit"
    public static let sileroVADHFRepo = "aufklarer/Silero-VAD-v6.2.1-CoreML"
    public static let sileroVADSubdir = "silero_vad.mlmodelc"

    private let transport: any ModelDownloadTransport
    private let environment: [String: String]
    private let bundle: Bundle
    private let llmLayout: Qwen3Q4ModelLayout
    private let whisperTurboLayout: WhisperV2ModelLayout
    private let whisperLargeV3Layout: WhisperV2ModelLayout

    public init(
        transport: any ModelDownloadTransport = URLSessionModelDownloadTransport(),
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundle: Bundle = .main,
        llmLayout: Qwen3Q4ModelLayout = .qwen3_1_7B,
        whisperTurboLayout: WhisperV2ModelLayout = .largeV3Turbo,
        whisperLargeV3Layout: WhisperV2ModelLayout = .largeV3
    ) {
        self.transport = transport
        self.environment = environment
        self.bundle = bundle
        self.llmLayout = llmLayout
        self.whisperTurboLayout = whisperTurboLayout
        self.whisperLargeV3Layout = whisperLargeV3Layout
    }

    public var modelsDirectory: URL {
        SkydiveArtifactPaths.modelsDirectory(environment: environment)
    }

    /// Returns installation status for every default Skydive model.
    public func statusSnapshot() -> [ModelArtifactStatus] {
        DefaultModelDescriptor.allDefaults.map { status(for: $0) }
    }

    /// Returns installation status for the default models required by `memoryMode`.
    public func statusSnapshot(
        for memoryMode: SkydiveMemoryBudgetMode,
        allocation: LowMemoryAllocationPlan? = nil
    ) -> [ModelArtifactStatus] {
        DefaultModelDescriptor.defaults(for: memoryMode, allocation: allocation).map { status(for: $0) }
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
        switch descriptor.id {
        case .whisperLargeV3TurboANE:
            return whisperV2Status(
                descriptor: descriptor,
                variant: .largeV3Turbo,
                modelRelativeSubpath: "whisper-large-v3-turbo-ane",
                legacyRelativePath: "experiments/models/whisper-large-v3-turbo-ane"
            )

        case .whisperLargeV3ANE:
            return whisperV2Status(
                descriptor: descriptor,
                variant: .largeV3,
                modelRelativeSubpath: "whisper-large-v3-ane",
                legacyRelativePath: "experiments/models/whisper-large-v3-ane"
            )

        case .qwen3Instruct1_7BQ4:
            let weightsResolved = SkydiveArtifactPaths.resolveModelArtifactWithSource(
                modelRelativeSubpath: "qwen3-1.7b-4bit/qwen3_base_instruct_q4_g64.bin",
                legacyRelativePath: ".build/qwen3_base_instruct_q4_g64.bin",
                environment: environment,
                bundle: bundle
            )
            let tokResolved = SkydiveArtifactPaths.resolveModelArtifactWithSource(
                modelRelativeSubpath: "qwen3-1.7b-4bit/tokenizer.json",
                legacyRelativePath: "experiments/models/qwen3-1.7b-4bit/tokenizer.json",
                environment: environment,
                bundle: bundle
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
            let source: ArtifactResolutionSource = installed ? weightsResolved.source : .missing
            return ModelArtifactStatus(
                descriptor: descriptor,
                isInstalled: installed,
                installedDirectoryPath: installedDir,
                resolvedSource: source,
                missingFiles: missing
            )

        case .sileroVAD:
            let resolved = SkydiveArtifactPaths.resolveModelArtifactWithSource(
                modelRelativeSubpath: "silero-vad-coreml",
                legacyRelativePath: "experiments/models/silero-vad-coreml",
                environment: environment,
                bundle: bundle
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

    public func downloadDefaultModels(
        force: Bool = false,
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void = { _ in }
    ) async throws -> [ModelArtifactStatus] {
        try await downloadModels(DefaultModelID.allCases, force: force, onProgress: onProgress)
    }

    public func downloadDefaultModels(
        for memoryMode: SkydiveMemoryBudgetMode,
        allocation: LowMemoryAllocationPlan? = nil,
        force: Bool = false,
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void = { _ in }
    ) async throws -> [ModelArtifactStatus] {
        let ids = DefaultModelDescriptor.defaults(for: memoryMode, allocation: allocation).map(\.id)
        let allStatuses = try await downloadModels(ids, force: force, onProgress: onProgress)
        let requiredIDs = Set(ids)
        return allStatuses.filter { requiredIDs.contains($0.id) }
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
        let descriptor = DefaultModelDescriptor.allDefaults.first { $0.id == id }!
        let current = status(for: descriptor)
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

        let headers = huggingFaceHeaders()

        do {
            switch id {
            case .whisperLargeV3TurboANE:
                try await downloadWhisperV2Bundle(
                    modelID: .whisperLargeV3TurboANE,
                    displayName: descriptor.displayName,
                    envOverrideKey: "SKYDIVE_WHISPER_TURBO_V2_URL",
                    hfSourceOverrideKey: "SKYDIVE_WHISPER_TURBO_HF_REPO",
                    defaultHFSourceRepo: Self.whisperTurboHFRepo,
                    hfSubdir: "whisper-large-v3-turbo-ane",
                    defaultArchiveName: Self.whisperTurboV2ArchiveName,
                    layout: whisperTurboLayout,
                    stagingDir: stagingDir,
                    targetDir: modelsDirectory.appendingPathComponent(id.rawValue, isDirectory: true),
                    headers: headers,
                    onProgress: onProgress
                )
            case .whisperLargeV3ANE:
                try await downloadWhisperV2Bundle(
                    modelID: .whisperLargeV3ANE,
                    displayName: descriptor.displayName,
                    envOverrideKey: "SKYDIVE_WHISPER_LARGE_V3_V2_URL",
                    hfSourceOverrideKey: "SKYDIVE_WHISPER_LARGE_V3_HF_REPO",
                    defaultHFSourceRepo: Self.whisperLargeV3HFRepo,
                    hfSubdir: "whisper-large-v3-ane",
                    defaultArchiveName: Self.whisperLargeV3V2ArchiveName,
                    layout: whisperLargeV3Layout,
                    stagingDir: stagingDir,
                    targetDir: modelsDirectory.appendingPathComponent(id.rawValue, isDirectory: true),
                    headers: headers,
                    onProgress: onProgress
                )
            case .qwen3Instruct1_7BQ4:
                try await downloadQwen3InstructQ4(
                    stagingDir: stagingDir,
                    targetDir: modelsDirectory.appendingPathComponent(id.rawValue, isDirectory: true),
                    headers: headers,
                    onProgress: onProgress
                )
            case .sileroVAD:
                try await downloadSileroVAD(
                    stagingDir: stagingDir,
                    targetDir: modelsDirectory.appendingPathComponent(id.rawValue, isDirectory: true),
                    headers: headers,
                    onProgress: onProgress
                )
            }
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

        let updated = status(for: descriptor)
        onProgress(ModelDownloadProgress(
            modelID: id,
            phase: .completed,
            fractionCompleted: 1.0,
            message: "\(descriptor.displayName) installed"
        ))
        return updated
    }

    // MARK: - Whisper CoreML V2 Bundles (Turbo Draft + Large-v3 Verifier)

    private func whisperV2Status(
        descriptor: DefaultModelDescriptor,
        variant: WhisperCoreMLANEVariant,
        modelRelativeSubpath: String,
        legacyRelativePath: String
    ) -> ModelArtifactStatus {
        let resolved = SkydiveArtifactPaths.resolveModelArtifactWithSource(
            modelRelativeSubpath: modelRelativeSubpath,
            legacyRelativePath: legacyRelativePath,
            environment: environment,
            bundle: bundle
        )
        let dirURL = URL(fileURLWithPath: resolved.path)
        let fm = FileManager.default
        var missing = descriptor.requiredRelativeFiles.filter { rel in
            !fm.fileExists(atPath: dirURL.appendingPathComponent(rel).path)
        }
        let cfg = WhisperCoreMLANEConfiguration(
            variant: variant,
            modelDirectory: resolved.path,
            allowLegacyV1: false
        )
        if !cfg.hasV2ComputeBoundArtifacts {
            let hasFusedEnc = fm.fileExists(atPath: cfg.encoderV2ModelURL.path)
            if !hasFusedEnc && !cfg.hasFastSplitEncoderCrossKV {
                if !missing.contains("AudioEncoder_v2.mlmodelc") {
                    missing.append("AudioEncoder_v2.mlmodelc")
                }
            }
            if fm.fileExists(atPath: cfg.decoderV2ModelURL.path) && !cfg.hasANECompatibleDecoderV2StateWrite {
                let reason = "TextDecoder_v2.mlmodelc (incompatible ANE state op — re-download required)"
                if !missing.contains(reason) {
                    missing.append(reason)
                }
            }
        }
        let installed = resolved.source != .missing && cfg.hasV2ComputeBoundArtifacts && missing.isEmpty
        return ModelArtifactStatus(
            descriptor: descriptor,
            isInstalled: installed,
            installedDirectoryPath: resolved.source == .missing ? nil : resolved.path,
            resolvedSource: installed ? resolved.source : .missing,
            missingFiles: missing
        )
    }

    private func downloadWhisperV2Bundle(
        modelID: DefaultModelID,
        displayName: String,
        envOverrideKey: String,
        hfSourceOverrideKey: String,
        defaultHFSourceRepo: String,
        hfSubdir: String,
        defaultArchiveName: String,
        layout: WhisperV2ModelLayout,
        stagingDir: URL,
        targetDir: URL,
        headers: [String: String],
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void
    ) async throws {
        // 1. Optional direct Hugging Face precompiled V2 repo override (`SKYDIVE_WHISPER_V2_HF_REPO`).
        if let hfRepo = environment["SKYDIVE_WHISPER_V2_HF_REPO"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !hfRepo.isEmpty
        {
            onProgress(ModelDownloadProgress(
                modelID: modelID,
                phase: .listing,
                fractionCompleted: 0.02,
                message: "Listing \(displayName) files..."
            ))
            let treeURL = URL(string: "https://huggingface.co/api/models/\(hfRepo)/tree/main/\(hfSubdir)?recursive=true")!
            let (treeData, treeStatus) = try await transport.fetchData(from: treeURL, headers: headers)
            guard (200...299).contains(treeStatus) else {
                throw ModelDownloadError.httpError(statusCode: treeStatus, url: treeURL.absoluteString)
            }
            let entries = try Self.parseHuggingFaceTree(data: treeData)
            guard !entries.isEmpty else {
                throw ModelDownloadError.invalidManifest("No files found in \(hfRepo)/\(hfSubdir)")
            }

            let prefix = hfSubdir + "/"
            let totalExpectedBytes = max(1, entries.reduce(Int64(0)) { $0 + max(0, $1.size) })
            var completedBytes: Int64 = 0

            for entry in entries {
                if Task.isCancelled { throw ModelDownloadError.cancelled }
                guard entry.path.hasPrefix(prefix) else { continue }
                let relativePath = String(entry.path.dropFirst(prefix.count))
                try Self.validateRelativePath(relativePath)

                let dstURL = stagingDir.appendingPathComponent(relativePath)
                let encodedPath = Self.encodeURLPath(entry.path)
                let fileURL = URL(string: "https://huggingface.co/\(hfRepo)/resolve/main/\(encodedPath)")!

                let baseCompleted = completedBytes
                try await transport.downloadFile(from: fileURL, to: dstURL, headers: headers) { fileBytes, _ in
                    let overall = min(0.92, Double(baseCompleted + fileBytes) / Double(totalExpectedBytes) * 0.90)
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
                    relativePath: relativePath,
                    expectedSHA256: entry.lfsSHA256,
                    modelID: modelID,
                    fraction: min(0.92, Double(baseCompleted + max(0, entry.size)) / Double(totalExpectedBytes) * 0.90),
                    onProgress: onProgress
                )
                completedBytes += max(0, entry.size)
            }

            let tokDst = stagingDir.appendingPathComponent("tokenizer.json")
            if !FileManager.default.fileExists(atPath: tokDst.path) {
                let tokURL = URL(string: "https://huggingface.co/\(Self.whisperTokenizerRepo)/resolve/main/tokenizer.json")!
                try await transport.downloadFile(from: tokURL, to: tokDst, headers: headers) { _, _ in
                    onProgress(ModelDownloadProgress(
                        modelID: modelID,
                        phase: .downloading,
                        fractionCompleted: 0.95,
                        message: "Downloading Whisper tokenizer.json..."
                    ))
                }
                try verifyNonEmptyAndChecksum(
                    fileURL: tokDst,
                    relativePath: "tokenizer.json",
                    expectedSHA256: nil,
                    modelID: modelID,
                    fraction: 0.96,
                    onProgress: onProgress
                )
            }

            onProgress(ModelDownloadProgress(
                modelID: modelID,
                phase: .installing,
                fractionCompleted: 0.98,
                message: "Installing \(displayName)..."
            ))
            try Self.atomicReplaceDirectory(stagingDir: stagingDir, targetDir: targetDir)
            return
        }

        // 2. Optional direct archive URL override (`SKYDIVE_WHISPER_*_V2_URL`).
        if let rawOverride = environment[envOverrideKey]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !rawOverride.isEmpty
        {
            guard let archiveURL = URL(string: rawOverride) else {
                throw ModelDownloadError.invalidManifest("Invalid Whisper V2 archive URL: \(rawOverride)")
            }

            let tmpArchive = modelsDirectory.appendingPathComponent(".archive-\(UUID().uuidString)-\(archiveURL.lastPathComponent)")
            defer { try? FileManager.default.removeItem(at: tmpArchive) }

            onProgress(ModelDownloadProgress(
                modelID: modelID,
                phase: .downloading,
                fractionCompleted: 0.04,
                message: "Downloading \(displayName)..."
            ))
            try await transport.downloadFile(from: archiveURL, to: tmpArchive, headers: headers) { done, total in
                let ratio = total.map { $0 > 0 ? min(1.0, Double(done) / Double($0)) : 0 } ?? 0
                onProgress(ModelDownloadProgress(
                    modelID: modelID,
                    phase: .downloading,
                    fractionCompleted: 0.04 + ratio * 0.80,
                    bytesDownloaded: done,
                    totalBytes: total,
                    message: "Downloading \(displayName)..."
                ))
            }
            try verifyNonEmptyAndChecksum(
                fileURL: tmpArchive,
                relativePath: archiveURL.lastPathComponent,
                expectedSHA256: nil,
                modelID: modelID,
                fraction: 0.86,
                onProgress: onProgress
            )

            onProgress(ModelDownloadProgress(
                modelID: modelID,
                phase: .packing,
                fractionCompleted: 0.88,
                message: "Extracting \(displayName)..."
            ))
            try Self.extractArchiveSafely(archiveURL: tmpArchive, into: stagingDir)

            onProgress(ModelDownloadProgress(
                modelID: modelID,
                phase: .installing,
                fractionCompleted: 0.98,
                message: "Installing \(displayName)..."
            ))
            try Self.atomicReplaceDirectory(stagingDir: stagingDir, targetDir: targetDir)
            return
        }

        // 3. Default: official Hugging Face Whisper repo + pure-Swift CoreML V2 conversion (low RAM & low disk).
        let sourceRepo: String
        if let rawSource = environment[hfSourceOverrideKey]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !rawSource.isEmpty
        {
            sourceRepo = rawSource
        } else {
            sourceRepo = defaultHFSourceRepo
        }

        onProgress(ModelDownloadProgress(
            modelID: modelID,
            phase: .listing,
            fractionCompleted: 0.02,
            message: "Checking \(sourceRepo) manifest..."
        ))

        // 3a. Tokenizer + best-effort config files
        let tokDst = stagingDir.appendingPathComponent("tokenizer.json")
        let primaryTokURL = URL(string: "https://huggingface.co/\(sourceRepo)/resolve/main/tokenizer.json")!
        do {
            try await transport.downloadFile(from: primaryTokURL, to: tokDst, headers: headers) { _, _ in }
        } catch {
            let fallbackTokURL = URL(string: "https://huggingface.co/\(Self.whisperTokenizerRepo)/resolve/main/tokenizer.json")!
            try await transport.downloadFile(from: fallbackTokURL, to: tokDst, headers: headers) { _, _ in }
        }
        try verifyNonEmptyAndChecksum(
            fileURL: tokDst,
            relativePath: "tokenizer.json",
            expectedSHA256: nil,
            modelID: modelID,
            fraction: 0.03,
            onProgress: onProgress
        )

        for metaFile in ["config.json", "generation_config.json"] {
            if let metaURL = URL(string: "https://huggingface.co/\(sourceRepo)/resolve/main/\(metaFile)") {
                let dst = stagingDir.appendingPathComponent(metaFile)
                try? await transport.downloadFile(from: metaURL, to: dst, headers: headers) { _, _ in }
            }
        }

        // 3b. Lightweight CoreML MelSpectrogram.mlmodelc (~386 KB) from argmaxinc/whisperkit-coreml
        let melTreeURL = URL(string: "https://huggingface.co/api/models/\(Self.whisperMelCoreMLRepo)/tree/main/\(Self.whisperMelCoreMLSubdir)?recursive=true")!
        let (melTreeData, melTreeStatus) = try await transport.fetchData(from: melTreeURL, headers: headers)
        guard (200...299).contains(melTreeStatus) else {
            throw ModelDownloadError.httpError(statusCode: melTreeStatus, url: melTreeURL.absoluteString)
        }
        let melEntries = try Self.parseHuggingFaceTree(data: melTreeData)
        guard !melEntries.isEmpty else {
            throw ModelDownloadError.invalidManifest("No files found in \(Self.whisperMelCoreMLRepo)/\(Self.whisperMelCoreMLSubdir)")
        }
        let melPrefix = Self.whisperMelCoreMLSubdir + "/"
        let melDstDir = stagingDir.appendingPathComponent("MelSpectrogram.mlmodelc", isDirectory: true)
        for entry in melEntries {
            if Task.isCancelled { throw ModelDownloadError.cancelled }
            guard entry.path.hasPrefix(melPrefix) else { continue }
            let rel = String(entry.path.dropFirst(melPrefix.count))
            try Self.validateRelativePath(rel)
            let fileURL = URL(string: "https://huggingface.co/\(Self.whisperMelCoreMLRepo)/resolve/main/\(Self.encodeURLPath(entry.path))")!
            let dst = melDstDir.appendingPathComponent(rel)
            try await transport.downloadFile(from: fileURL, to: dst, headers: headers) { _, _ in }
            try verifyNonEmptyAndChecksum(
                fileURL: dst,
                relativePath: "MelSpectrogram.mlmodelc/\(rel)",
                expectedSHA256: entry.lfsSHA256,
                modelID: modelID,
                fraction: 0.05,
                onProgress: onProgress
            )
        }

        // 3c. Upstream Whisper safetensors (supports model.safetensors or weights.safetensors for MLX repos)
        let repoTreeURL = URL(string: "https://huggingface.co/api/models/\(sourceRepo)/tree/main")!
        let (repoTreeData, repoTreeStatus) = try await transport.fetchData(from: repoTreeURL, headers: headers)
        var safetensorsFileName = "model.safetensors"
        var safetensorsSHA256: String?
        var safetensorsSize: Int64?
        if (200...299).contains(repoTreeStatus),
           let entries = try? Self.parseHuggingFaceTree(data: repoTreeData)
        {
            if let modelSF = entries.first(where: { $0.path == "model.safetensors" }) {
                safetensorsFileName = modelSF.path
                safetensorsSHA256 = modelSF.lfsSHA256
                safetensorsSize = modelSF.size > 0 ? modelSF.size : nil
            } else if let weightsSF = entries.first(where: { $0.path == "weights.safetensors" }) {
                safetensorsFileName = weightsSF.path
                safetensorsSHA256 = weightsSF.lfsSHA256
                safetensorsSize = weightsSF.size > 0 ? weightsSF.size : nil
            }
        }

        let safetensorsDst = stagingDir.appendingPathComponent("model.safetensors")
        let safetensorsURL = URL(string: "https://huggingface.co/\(sourceRepo)/resolve/main/\(Self.encodeURLPath(safetensorsFileName))")!
        let expectedSize = safetensorsSize
        onProgress(ModelDownloadProgress(
            modelID: modelID,
            phase: .downloading,
            fractionCompleted: 0.06,
            totalBytes: expectedSize,
            message: "Downloading \(sourceRepo)/\(safetensorsFileName)..."
        ))
        try await transport.downloadFile(from: safetensorsURL, to: safetensorsDst, headers: headers) { done, total in
            let denom = max(1, total ?? expectedSize ?? 1)
            let ratio = min(1.0, Double(done) / Double(denom))
            onProgress(ModelDownloadProgress(
                modelID: modelID,
                phase: .downloading,
                fractionCompleted: 0.06 + ratio * 0.66,
                bytesDownloaded: done,
                totalBytes: total ?? expectedSize,
                message: "Downloading \(displayName)..."
            ))
        }
        try verifyNonEmptyAndChecksum(
            fileURL: safetensorsDst,
            relativePath: safetensorsFileName,
            expectedSHA256: safetensorsSHA256,
            modelID: modelID,
            fraction: 0.73,
            onProgress: onProgress
        )

        // 3d. Convert safetensors -> V2 CoreML ANE bundle in pure Swift (low RAM) and delete raw safetensors immediately.
        onProgress(ModelDownloadProgress(
            modelID: modelID,
            phase: .packing,
            fractionCompleted: 0.74,
            message: "Converting \(displayName) for Apple Neural Engine..."
        ))
        try WhisperSafetensorsToCoreMLV2Converter.convert(
            safetensorsURL: safetensorsDst,
            outputDirectory: stagingDir,
            layout: layout
        ) { frac, msg in
            onProgress(ModelDownloadProgress(
                modelID: modelID,
                phase: .packing,
                fractionCompleted: 0.74 + frac * 0.22,
                message: msg
            ))
        }
        try? FileManager.default.removeItem(at: safetensorsDst)

        onProgress(ModelDownloadProgress(
            modelID: modelID,
            phase: .installing,
            fractionCompleted: 0.98,
            message: "Installing \(displayName)..."
        ))
        try Self.atomicReplaceDirectory(stagingDir: stagingDir, targetDir: targetDir)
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

    // MARK: - Qwen3-1.7B-4bit Metal+ANE

    private func downloadQwen3InstructQ4(
        stagingDir: URL,
        targetDir: URL,
        headers: [String: String],
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void
    ) async throws {
        // Always download tokenizer.json (and config.json when available).
        let tokURL = URL(string: "https://huggingface.co/\(Self.qwen3InstructRepo)/resolve/main/tokenizer.json")!
        let tokDst = stagingDir.appendingPathComponent("tokenizer.json")
        onProgress(ModelDownloadProgress(
            modelID: .qwen3Instruct1_7BQ4,
            phase: .downloading,
            fractionCompleted: 0.03,
            message: "Downloading Qwen3-1.7B tokenizer.json..."
        ))
        try await transport.downloadFile(from: tokURL, to: tokDst, headers: headers) { _, _ in }
        try verifyNonEmptyAndChecksum(
            fileURL: tokDst,
            relativePath: "tokenizer.json",
            expectedSHA256: nil,
            modelID: .qwen3Instruct1_7BQ4,
            fraction: 0.05,
            onProgress: onProgress
        )

        let packedDst = stagingDir.appendingPathComponent("qwen3_base_instruct_q4_g64.bin")

        // Support optional direct prepacked Q3Q4 download URL override.
        if let rawOverride = environment["SKYDIVE_LLM_WEIGHTS_URL"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !rawOverride.isEmpty,
           let overrideURL = URL(string: rawOverride)
        {
            onProgress(ModelDownloadProgress(
                modelID: .qwen3Instruct1_7BQ4,
                phase: .downloading,
                fractionCompleted: 0.10,
                message: "Downloading prepacked Qwen3-1.7B Q3Q4 weights..."
            ))
            try await transport.downloadFile(from: overrideURL, to: packedDst, headers: headers) { done, total in
                let ratio = (total.map { $0 > 0 ? Double(done) / Double($0) : 0 } ?? 0)
                onProgress(ModelDownloadProgress(
                    modelID: .qwen3Instruct1_7BQ4,
                    phase: .downloading,
                    fractionCompleted: 0.10 + ratio * 0.85,
                    bytesDownloaded: done,
                    totalBytes: total,
                    message: "Downloading Qwen3-1.7B Q3Q4 weights..."
                ))
            }
            try verifyNonEmptyAndChecksum(
                fileURL: packedDst,
                relativePath: "qwen3_base_instruct_q4_g64.bin",
                expectedSHA256: nil,
                modelID: .qwen3Instruct1_7BQ4,
                fraction: 0.96,
                onProgress: onProgress
            )
        } else {
            // Fetch repo tree for optional LFS SHA-256 verification.
            let treeURL = URL(string: "https://huggingface.co/api/models/\(Self.qwen3InstructRepo)/tree/main")!
            let (treeData, treeStatus) = try await transport.fetchData(from: treeURL, headers: headers)
            var safetensorsSHA256: String?
            var safetensorsSize: Int64?
            if (200...299).contains(treeStatus),
               let entries = try? Self.parseHuggingFaceTree(data: treeData),
               let sfEntry = entries.first(where: { $0.path == "model.safetensors" })
            {
                safetensorsSHA256 = sfEntry.lfsSHA256
                safetensorsSize = sfEntry.size > 0 ? sfEntry.size : nil
            }

            let expectedSafetensorsSize = safetensorsSize
            let safetensorsDst = stagingDir.appendingPathComponent("model.safetensors")
            let safetensorsURL = URL(string: "https://huggingface.co/\(Self.qwen3InstructRepo)/resolve/main/model.safetensors")!
            onProgress(ModelDownloadProgress(
                modelID: .qwen3Instruct1_7BQ4,
                phase: .downloading,
                fractionCompleted: 0.08,
                totalBytes: expectedSafetensorsSize,
                message: "Downloading Qwen3-1.7B-4bit weights..."
            ))
            try await transport.downloadFile(from: safetensorsURL, to: safetensorsDst, headers: headers) { done, total in
                let denom = max(1, total ?? expectedSafetensorsSize ?? 1)
                let ratio = min(1.0, Double(done) / Double(denom))
                onProgress(ModelDownloadProgress(
                    modelID: .qwen3Instruct1_7BQ4,
                    phase: .downloading,
                    fractionCompleted: 0.08 + ratio * 0.72,
                    bytesDownloaded: done,
                    totalBytes: total ?? expectedSafetensorsSize,
                    message: "Downloading Qwen3-1.7B-4bit weights..."
                ))
            }

            try verifyNonEmptyAndChecksum(
                fileURL: safetensorsDst,
                relativePath: "model.safetensors",
                expectedSHA256: safetensorsSHA256,
                modelID: .qwen3Instruct1_7BQ4,
                fraction: 0.82,
                onProgress: onProgress
            )

            onProgress(ModelDownloadProgress(
                modelID: .qwen3Instruct1_7BQ4,
                phase: .packing,
                fractionCompleted: 0.84,
                message: "Packing Qwen3-1.7B-4bit for Metal + ANE..."
            ))
            try Qwen3SafetensorsToQ4Packer.pack(
                sourceURL: safetensorsDst,
                destinationURL: packedDst,
                layout: llmLayout
            ) { packFrac in
                onProgress(ModelDownloadProgress(
                    modelID: .qwen3Instruct1_7BQ4,
                    phase: .packing,
                    fractionCompleted: 0.84 + packFrac * 0.13,
                    message: "Packing Qwen3-1.7B-4bit for Metal + ANE..."
                ))
            }

            // Remove raw safetensors staging file to save ~934 MB of disk space.
            try? FileManager.default.removeItem(at: safetensorsDst)
        }

        // Best-effort config.json download (non-fatal if absent)
        if let cfgURL = URL(string: "https://huggingface.co/\(Self.qwen3InstructRepo)/resolve/main/config.json") {
            let cfgDst = stagingDir.appendingPathComponent("config.json")
            try? await transport.downloadFile(from: cfgURL, to: cfgDst, headers: headers) { _, _ in }
        }

        onProgress(ModelDownloadProgress(
            modelID: .qwen3Instruct1_7BQ4,
            phase: .installing,
            fractionCompleted: 0.98,
            message: "Installing Qwen3-1.7B-4bit..."
        ))
        try Self.atomicReplaceDirectory(stagingDir: stagingDir, targetDir: targetDir)
    }

    // MARK: - Silero VAD v6.2 CoreML (CPU-only, ~640 KB)

    private func downloadSileroVAD(
        stagingDir: URL,
        targetDir: URL,
        headers: [String: String],
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void
    ) async throws {
        let repo: String
        if let rawOverride = environment["SKYDIVE_SILERO_VAD_HF_REPO"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !rawOverride.isEmpty
        {
            repo = rawOverride
        } else {
            repo = Self.sileroVADHFRepo
        }

        onProgress(ModelDownloadProgress(
            modelID: .sileroVAD,
            phase: .listing,
            fractionCompleted: 0.05,
            message: "Listing Silero VAD files from \(repo)..."
        ))

        let treeURL = URL(string: "https://huggingface.co/api/models/\(repo)/tree/main/\(Self.sileroVADSubdir)?recursive=true")!
        let (treeData, treeStatus) = try await transport.fetchData(from: treeURL, headers: headers)
        guard (200...299).contains(treeStatus) else {
            throw ModelDownloadError.httpError(statusCode: treeStatus, url: treeURL.absoluteString)
        }
        let entries = try Self.parseHuggingFaceTree(data: treeData)
        guard !entries.isEmpty else {
            throw ModelDownloadError.invalidManifest("No files found in \(repo)/\(Self.sileroVADSubdir)")
        }

        let prefix = Self.sileroVADSubdir + "/"
        let modelEntries = entries.filter { $0.path.hasPrefix(prefix) }
        guard !modelEntries.isEmpty else {
            throw ModelDownloadError.invalidManifest("No files under \(prefix) in \(repo)")
        }

        let modelDstDir = stagingDir.appendingPathComponent(Self.sileroVADSubdir, isDirectory: true)
        let totalExpectedBytes = max(1, modelEntries.reduce(Int64(0)) { $0 + max(0, $1.size) })
        var completedBytes: Int64 = 0

        for entry in modelEntries {
            if Task.isCancelled { throw ModelDownloadError.cancelled }
            let relativePath = String(entry.path.dropFirst(prefix.count))
            try Self.validateRelativePath(relativePath)

            let dstURL = modelDstDir.appendingPathComponent(relativePath)
            let encodedPath = Self.encodeURLPath(entry.path)
            let fileURL = URL(string: "https://huggingface.co/\(repo)/resolve/main/\(encodedPath)")!

            let baseCompleted = completedBytes
            try await transport.downloadFile(from: fileURL, to: dstURL, headers: headers) { fileBytes, _ in
                let overall = min(0.92, 0.08 + Double(baseCompleted + fileBytes) / Double(totalExpectedBytes) * 0.82)
                onProgress(ModelDownloadProgress(
                    modelID: .sileroVAD,
                    phase: .downloading,
                    fractionCompleted: overall,
                    bytesDownloaded: baseCompleted + fileBytes,
                    totalBytes: totalExpectedBytes,
                    message: "Downloading \(URL(fileURLWithPath: relativePath).lastPathComponent)..."
                ))
            }

            try verifyNonEmptyAndChecksum(
                fileURL: dstURL,
                relativePath: "\(Self.sileroVADSubdir)/\(relativePath)",
                expectedSHA256: entry.lfsSHA256,
                modelID: .sileroVAD,
                fraction: min(0.94, 0.08 + Double(baseCompleted + max(0, entry.size)) / Double(totalExpectedBytes) * 0.84),
                onProgress: onProgress
            )
            completedBytes += max(0, entry.size)
        }

        // Best-effort config.json metadata (non-fatal if absent).
        if let cfgURL = URL(string: "https://huggingface.co/\(repo)/resolve/main/config.json") {
            let cfgDst = stagingDir.appendingPathComponent("config.json")
            try? await transport.downloadFile(from: cfgURL, to: cfgDst, headers: headers) { _, _ in }
        }

        onProgress(ModelDownloadProgress(
            modelID: .sileroVAD,
            phase: .installing,
            fractionCompleted: 0.98,
            message: "Installing Silero VAD v6.2..."
        ))
        try Self.atomicReplaceDirectory(stagingDir: stagingDir, targetDir: targetDir)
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

    private func verifyNonEmptyAndChecksum(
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

    private static func encodeURLPath(_ path: String) -> String {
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
