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
    case qwen3Instruct1_7BQ4 = "qwen3-1.7b-4bit"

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
        displayName: "Whisper Large v3 Turbo (Pure ANE)",
        roleSummary: "Default speech-to-text · 99 languages · 0% GPU",
        approximateDownloadMB: 650,
        requiredRelativeFiles: [
            "MelSpectrogram.mlmodelc",
            "AudioEncoder.mlmodelc",
            "TextDecoder.mlmodelc",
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

    public static let allDefaults: [DefaultModelDescriptor] = [
        .whisperLargeV3TurboANE,
        .qwen3Instruct1_7BQ4,
    ]
}

/// Canonical policy determining when Skydive presents the startup default-model download prompt
/// and which models are pre-selected for one-click download.
public enum StartupModelPromptPolicy {
    public static let suppressPromptDefaultsKey = "com.skydive.macos.suppressStartupModelPrompt"

    public static func shouldPresentPrompt(
        statuses: [ModelArtifactStatus],
        userSuppressed: Bool
    ) -> Bool {
        guard !userSuppressed else { return false }
        return statuses.contains { !$0.isInstalled }
    }

    public static func defaultSelectedModelIDs(
        from statuses: [ModelArtifactStatus]
    ) -> [DefaultModelID] {
        statuses.filter { !$0.isInstalled }.map(\.id)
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
        for (k, v) in headers { req.setValue(v, forHTTPHeaderField: k) }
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
    public static let whisperCoreMLRepo = "argmaxinc/whisperkit-coreml"
    public static let whisperCoreMLSubdir = "openai_whisper-large-v3-v20240930_turbo_632MB"
    public static let whisperTokenizerRepo = "openai/whisper-large-v3-turbo"
    public static let qwen3InstructRepo = "mlx-community/Qwen3-1.7B-4bit"

    private let transport: any ModelDownloadTransport
    private let environment: [String: String]
    private let bundle: Bundle
    private let llmLayout: Qwen3Q4ModelLayout

    public init(
        transport: any ModelDownloadTransport = URLSessionModelDownloadTransport(),
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundle: Bundle = .main,
        llmLayout: Qwen3Q4ModelLayout = .qwen3_1_7B
    ) {
        self.transport = transport
        self.environment = environment
        self.bundle = bundle
        self.llmLayout = llmLayout
    }

    public var modelsDirectory: URL {
        SkydiveArtifactPaths.modelsDirectory(environment: environment)
    }

    /// Returns installation status for every default Skydive model.
    public func statusSnapshot() -> [ModelArtifactStatus] {
        DefaultModelDescriptor.allDefaults.map { status(for: $0) }
    }

    public func areAllDefaultModelsInstalled() -> Bool {
        statusSnapshot().allSatisfy(\.isInstalled)
    }

    public func status(for descriptor: DefaultModelDescriptor) -> ModelArtifactStatus {
        switch descriptor.id {
        case .whisperLargeV3TurboANE:
            let resolved = SkydiveArtifactPaths.resolveModelArtifactWithSource(
                modelRelativeSubpath: "whisper-large-v3-turbo-ane",
                legacyRelativePath: "experiments/models/whisper-large-v3-turbo-ane",
                environment: environment,
                bundle: bundle
            )
            let dirURL = URL(fileURLWithPath: resolved.path)
            let missing = descriptor.requiredRelativeFiles.filter { rel in
                !FileManager.default.fileExists(atPath: dirURL.appendingPathComponent(rel).path)
            }
            let installed = resolved.source != .missing && missing.isEmpty
            return ModelArtifactStatus(
                descriptor: descriptor,
                isInstalled: installed,
                installedDirectoryPath: resolved.source == .missing ? nil : resolved.path,
                resolvedSource: installed ? resolved.source : .missing,
                missingFiles: missing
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
        }
    }

    public func downloadDefaultModels(
        force: Bool = false,
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void = { _ in }
    ) async throws -> [ModelArtifactStatus] {
        try await downloadModels(DefaultModelID.allCases, force: force, onProgress: onProgress)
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
                try await downloadWhisperLargeV3TurboANE(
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

    // MARK: - Whisper Large v3 Turbo CoreML ANE

    private func downloadWhisperLargeV3TurboANE(
        stagingDir: URL,
        targetDir: URL,
        headers: [String: String],
        onProgress: @escaping @Sendable (ModelDownloadProgress) -> Void
    ) async throws {
        onProgress(ModelDownloadProgress(
            modelID: .whisperLargeV3TurboANE,
            phase: .listing,
            fractionCompleted: 0.02,
            message: "Listing Whisper Large v3 Turbo ANE files..."
        ))

        let treeURL = URL(string: "https://huggingface.co/api/models/\(Self.whisperCoreMLRepo)/tree/main/\(Self.whisperCoreMLSubdir)?recursive=true")!
        let (treeData, treeStatus) = try await transport.fetchData(from: treeURL, headers: headers)
        guard (200...299).contains(treeStatus) else {
            throw ModelDownloadError.httpError(statusCode: treeStatus, url: treeURL.absoluteString)
        }
        let entries = try Self.parseHuggingFaceTree(data: treeData)
        guard !entries.isEmpty else {
            throw ModelDownloadError.invalidManifest("No files found in \(Self.whisperCoreMLRepo)/\(Self.whisperCoreMLSubdir)")
        }

        let prefix = Self.whisperCoreMLSubdir + "/"
        let totalExpectedBytes = max(1, entries.reduce(Int64(0)) { $0 + max(0, $1.size) })
        var completedBytes: Int64 = 0

        for entry in entries {
            if Task.isCancelled { throw ModelDownloadError.cancelled }
            guard entry.path.hasPrefix(prefix) else { continue }
            let relativePath = String(entry.path.dropFirst(prefix.count))
            try Self.validateRelativePath(relativePath)

            let dstURL = stagingDir.appendingPathComponent(relativePath)
            let encodedPath = Self.encodeURLPath(entry.path)
            let fileURL = URL(string: "https://huggingface.co/\(Self.whisperCoreMLRepo)/resolve/main/\(encodedPath)")!

            let baseCompleted = completedBytes
            try await transport.downloadFile(from: fileURL, to: dstURL, headers: headers) { fileBytes, _ in
                let overall = min(0.92, Double(baseCompleted + fileBytes) / Double(totalExpectedBytes) * 0.90)
                onProgress(ModelDownloadProgress(
                    modelID: .whisperLargeV3TurboANE,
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
                modelID: .whisperLargeV3TurboANE,
                fraction: min(0.92, Double(baseCompleted + max(0, entry.size)) / Double(totalExpectedBytes) * 0.90),
                onProgress: onProgress
            )
            completedBytes += max(0, entry.size)
        }

        // Download multilingual tokenizer.json
        let tokDst = stagingDir.appendingPathComponent("tokenizer.json")
        if !FileManager.default.fileExists(atPath: tokDst.path) {
            let tokURL = URL(string: "https://huggingface.co/\(Self.whisperTokenizerRepo)/resolve/main/tokenizer.json")!
            try await transport.downloadFile(from: tokURL, to: tokDst, headers: headers) { _, _ in
                onProgress(ModelDownloadProgress(
                    modelID: .whisperLargeV3TurboANE,
                    phase: .downloading,
                    fractionCompleted: 0.95,
                    message: "Downloading Whisper tokenizer.json..."
                ))
            }
            try verifyNonEmptyAndChecksum(
                fileURL: tokDst,
                relativePath: "tokenizer.json",
                expectedSHA256: nil,
                modelID: .whisperLargeV3TurboANE,
                fraction: 0.96,
                onProgress: onProgress
            )
        }

        onProgress(ModelDownloadProgress(
            modelID: .whisperLargeV3TurboANE,
            phase: .installing,
            fractionCompleted: 0.98,
            message: "Installing Whisper Large v3 Turbo ANE..."
        ))
        try Self.atomicReplaceDirectory(stagingDir: stagingDir, targetDir: targetDir)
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
