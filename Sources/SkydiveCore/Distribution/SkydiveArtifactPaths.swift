import Foundation

/// Build and repository metadata read from the running app bundle's `Info.plist`
/// (with sensible defaults for CLI / SwiftPM test execution).
public struct SkydiveBuildInfo: Codable, Sendable, Equatable {
    public static let defaultVersion = "0.8.0"
    public static let defaultGitHubRepository = "F-Stuckmann/skydive"
    public static let defaultBundleIdentifier = "com.skydive.macos"

    public let version: String
    public let buildNumber: String
    public let gitCommit: String?
    public let gitHubRepository: String
    public let repoRootPath: String?
    public let runningAppBundlePath: String?
    public let updateChannel: UpdateChannel?

    public init(
        version: String,
        buildNumber: String,
        gitCommit: String? = nil,
        gitHubRepository: String = SkydiveBuildInfo.defaultGitHubRepository,
        repoRootPath: String? = nil,
        runningAppBundlePath: String? = nil,
        updateChannel: UpdateChannel? = nil
    ) {
        self.version = version
        self.buildNumber = buildNumber
        self.gitCommit = gitCommit
        self.gitHubRepository = gitHubRepository
        self.repoRootPath = repoRootPath
        self.runningAppBundlePath = runningAppBundlePath
        self.updateChannel = updateChannel
    }

    public var runningAppBundleURL: URL? {
        runningAppBundlePath.map { URL(fileURLWithPath: $0) }
    }

    public var displayVersion: String {
        let trimmed = version.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.hasPrefix("v") ? trimmed : "v\(trimmed)"
    }

    public var displayVersionWithCommit: String {
        if let short = GitCommitMatcher.normalize(gitCommit).map({ String($0.prefix(7)) }) {
            return "\(displayVersion) · \(short)"
        }
        return displayVersion
    }

    public static func current(
        bundle: Bundle = .main,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> SkydiveBuildInfo {
        let effectiveBundle = SkydiveArtifactPaths.effectiveAppBundle(for: bundle) ?? bundle
        let info = effectiveBundle.infoDictionary ?? [:]

        let rawVersion = (info["CFBundleShortVersionString"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let version = (rawVersion?.isEmpty == false) ? rawVersion! : defaultVersion

        let rawBuild = (info["CFBundleVersion"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let buildNumber = (rawBuild?.isEmpty == false) ? rawBuild! : "1"

        let rawCommit = (info["SkydiveGitCommit"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let gitCommit = (rawCommit?.isEmpty == false) ? rawCommit : nil

        let envRepo = environment["SKYDIVE_GITHUB_REPO"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let plistRepo = (info["SkydiveGitHubRepo"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let gitHubRepository: String
        if let envRepo, !envRepo.isEmpty {
            gitHubRepository = envRepo
        } else if let plistRepo, !plistRepo.isEmpty {
            gitHubRepository = plistRepo
        } else {
            gitHubRepository = defaultGitHubRepository
        }

        let plistRepoRoot = (info["SkydiveRepoRoot"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let envRepoRoot = environment["SKYDIVE_REPO_ROOT"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let repoRootPath: String?
        if let envRepoRoot, !envRepoRoot.isEmpty {
            repoRootPath = envRepoRoot
        } else if let plistRepoRoot, !plistRepoRoot.isEmpty {
            repoRootPath = plistRepoRoot
        } else {
            repoRootPath = nil
        }

        let rawChannel = (info["SkydiveUpdateChannel"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let updateChannel = rawChannel.flatMap { UpdateChannel.parse($0) }

        let runningAppBundlePath: String? = effectiveBundle.bundleURL.pathExtension == "app"
            ? effectiveBundle.bundleURL.standardizedFileURL.path
            : nil

        return SkydiveBuildInfo(
            version: version,
            buildNumber: buildNumber,
            gitCommit: gitCommit,
            gitHubRepository: gitHubRepository,
            repoRootPath: repoRootPath,
            runningAppBundlePath: runningAppBundlePath,
            updateChannel: updateChannel
        )
    }
}

/// Source tier from which a local binary or model artifact was resolved.
public enum ArtifactResolutionSource: String, Codable, Sendable, Equatable {
    case userModelsStore = "user_models_store"
    case appBundle = "app_bundle"
    case repoCheckout = "repo_checkout"
    case missing = "missing"
}

/// Canonical artifact path resolver shared by `SkydiveApp`, `SkydiveCLI`, speech backends,
/// LLM decode backends, and the model downloader.
public enum SkydiveArtifactPaths {
    /// Compile-time checkout root when built from source (`Sources/SkydiveCore/Distribution/...`).
    private static let compileTimeRepoRoot: URL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent() // Distribution
        .deletingLastPathComponent() // SkydiveCore
        .deletingLastPathComponent() // Sources
        .deletingLastPathComponent() // repo root

    /// Canonical user-writable models directory:
    /// `SKYDIVE_MODELS_DIR` override -> `~/Library/Application Support/Skydive/models`.
    public static func modelsDirectory(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        if let override = environment["SKYDIVE_MODELS_DIR"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !override.isEmpty
        {
            return URL(fileURLWithPath: (override as NSString).expandingTildeInPath, isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/Skydive/models", isDirectory: true)
    }

    /// Legacy fallback models directory (`~/.skydive/models`).
    public static func legacyModelsDirectory() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".skydive/models", isDirectory: true)
    }

    /// User-writable helper binary directory (`~/Library/Application Support/Skydive/bin`).
    public static func userBinDirectory() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/Skydive/bin", isDirectory: true)
    }

    /// Canonical search order for bundled/local helper executables:
    /// 1. `<app>/Contents/Helpers/<name>`
    /// 2. `<app>/Contents/MacOS/<name>`
    /// 3. `~/Library/Application Support/Skydive/bin/<name>`
    /// 4. `Info.plist` `SkydiveRepoRoot` + `legacyRelativePath`
    /// 5. CWD + `legacyRelativePath`
    /// 6. Compile-time repo root + `legacyRelativePath`
    /// 7. Fallback: `legacyRelativePath`
    public static func resolveBinary(
        named name: String,
        legacyRelativePath: String,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundle: Bundle = .main
    ) -> String {
        resolveBinaryWithSource(
            named: name,
            legacyRelativePath: legacyRelativePath,
            environment: environment,
            bundle: bundle
        ).path
    }

    static func effectiveAppBundle(for bundle: Bundle) -> Bundle? {
        if bundle.bundleURL.pathExtension == "app" {
            return bundle
        }
        if bundle === Bundle.main,
           let execURL = bundle.executableURL?.resolvingSymlinksInPath()
        {
            var cur = execURL.deletingLastPathComponent()
            for _ in 0..<4 {
                if cur.pathExtension == "app" {
                    return Bundle(url: cur)
                }
                let parent = cur.deletingLastPathComponent()
                if parent.path == cur.path { break }
                cur = parent
            }
        }
        return nil
    }

    public static func resolveBinaryWithSource(
        named name: String,
        legacyRelativePath: String,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundle: Bundle = .main
    ) -> (path: String, source: ArtifactResolutionSource) {
        let fm = FileManager.default

        if let appBundle = effectiveAppBundle(for: bundle) {
            let helper = appBundle.bundleURL.appendingPathComponent("Contents/Helpers/\(name)").path
            if fm.isExecutableFile(atPath: helper) {
                return (helper, .appBundle)
            }
            let macos = appBundle.bundleURL.appendingPathComponent("Contents/MacOS/\(name)").path
            if fm.isExecutableFile(atPath: macos) {
                return (macos, .appBundle)
            }
        }

        let userBin = userBinDirectory().appendingPathComponent(name).path
        if fm.isExecutableFile(atPath: userBin) {
            return (userBin, .userModelsStore)
        }

        for root in repoCandidateRoots(environment: environment, bundle: bundle) {
            let candidate = root.appendingPathComponent(legacyRelativePath).path
            if fm.isExecutableFile(atPath: candidate) {
                return (candidate, .repoCheckout)
            }
        }

        return (legacyRelativePath, .missing)
    }

    /// Canonical search order for bundled/local C-ABI helper dynamic libraries (e.g. `libskydive_aec3.dylib`):
    /// 1. `<app>/Contents/Helpers/<name>`
    /// 2. `~/Library/Application Support/Skydive/bin/<name>`
    /// 3. Repo roots + `legacyRelativePath` (e.g. `.build/libskydive_aec3.dylib`)
    /// 4. Repo roots + `Helpers/skydive-aec3/target/release/<name>`
    public static func resolveHelperLibrary(
        named name: String,
        legacyRelativePath: String,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundle: Bundle = .main
    ) -> (path: String, source: ArtifactResolutionSource) {
        let fm = FileManager.default

        if let appBundle = effectiveAppBundle(for: bundle) {
            let helper = appBundle.bundleURL.appendingPathComponent("Contents/Helpers/\(name)").path
            if fm.fileExists(atPath: helper) {
                return (helper, .appBundle)
            }
        }

        let userBin = userBinDirectory().appendingPathComponent(name).path
        if fm.fileExists(atPath: userBin) {
            return (userBin, .userModelsStore)
        }

        for root in repoCandidateRoots(environment: environment, bundle: bundle) {
            let legacy = root.appendingPathComponent(legacyRelativePath).path
            if fm.fileExists(atPath: legacy) {
                return (legacy, .repoCheckout)
            }
            let cargoRelease = root.appendingPathComponent("Helpers/skydive-aec3/target/release/\(name)").path
            if fm.fileExists(atPath: cargoRelease) {
                return (cargoRelease, .repoCheckout)
            }
        }

        return (legacyRelativePath, .missing)
    }

    /// Canonical search order for model directories and packed weight/tokenizer files:
    /// 1. `modelsDirectory(environment:)` + `modelRelativeSubpath`
    /// 2. `~/.skydive/models/` + `modelRelativeSubpath`
    /// 3. `Info.plist` `SkydiveRepoRoot` + `legacyRelativePath`
    /// 4. CWD + `legacyRelativePath`
    /// 5. Compile-time repo root + `legacyRelativePath`
    /// 6. Fallback: `legacyRelativePath`
    public static func resolveModelArtifact(
        modelRelativeSubpath: String,
        legacyRelativePath: String,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundle: Bundle = .main
    ) -> String {
        resolveModelArtifactWithSource(
            modelRelativeSubpath: modelRelativeSubpath,
            legacyRelativePath: legacyRelativePath,
            environment: environment,
            bundle: bundle
        ).path
    }

    public static func resolveModelArtifactWithSource(
        modelRelativeSubpath: String,
        legacyRelativePath: String,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundle: Bundle = .main
    ) -> (path: String, source: ArtifactResolutionSource) {
        let fm = FileManager.default

        let primary = modelsDirectory(environment: environment)
            .appendingPathComponent(modelRelativeSubpath).path
        if fm.fileExists(atPath: primary) {
            return (primary, .userModelsStore)
        }

        let legacy = legacyModelsDirectory()
            .appendingPathComponent(modelRelativeSubpath).path
        if fm.fileExists(atPath: legacy) {
            return (legacy, .userModelsStore)
        }

        // Direct explicit SKYDIVE_MODELS_DIR tests should still inspect repo fallback if requested,
        // matching canonical search order.
        for root in repoCandidateRoots(environment: environment, bundle: bundle) {
            let candidate = root.appendingPathComponent(legacyRelativePath).path
            if fm.fileExists(atPath: candidate) {
                return (candidate, .repoCheckout)
            }
        }

        return (legacyRelativePath, .missing)
    }

    /// Maps legacy repo-relative artifact paths used across existing backends onto canonical lookup rules.
    public static func resolveLegacyPath(
        _ relativePath: String,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundle: Bundle = .main
    ) -> String {
        switch relativePath {
        case ".build/qwen3_metal_single_encoder":
            return resolveBinary(
                named: "qwen3_metal_single_encoder",
                legacyRelativePath: relativePath,
                environment: environment,
                bundle: bundle
            )
        case ".build/qwen3_skydive_q4_g64.bin":
            return resolveModelArtifact(
                modelRelativeSubpath: "qwen3-1.7b-skydive/qwen3_skydive_q4_g64.bin",
                legacyRelativePath: relativePath,
                environment: environment,
                bundle: bundle
            )
        case ".build/qwen3_base_instruct_q4_g64.bin":
            return resolveModelArtifact(
                modelRelativeSubpath: "qwen3-1.7b-4bit/qwen3_base_instruct_q4_g64.bin",
                legacyRelativePath: relativePath,
                environment: environment,
                bundle: bundle
            )
        case ".build/qwen3_skydive_w8_row.bin":
            return resolveModelArtifact(
                modelRelativeSubpath: "qwen3-1.7b-skydive/qwen3_skydive_w8_row.bin",
                legacyRelativePath: relativePath,
                environment: environment,
                bundle: bundle
            )
        case ".build/qwen3_asr_1.7b_w8_row.bin":
            return resolveModelArtifact(
                modelRelativeSubpath: "qwen3-asr-1.7b-ane/qwen3_asr_1.7b_w8_row.bin",
                legacyRelativePath: relativePath,
                environment: environment,
                bundle: bundle
            )
        case "experiments/models/qwen3-1.7b-4bit/tokenizer.json":
            return resolveModelArtifact(
                modelRelativeSubpath: "qwen3-1.7b-4bit/tokenizer.json",
                legacyRelativePath: relativePath,
                environment: environment,
                bundle: bundle
            )
        case "experiments/models/qwen3-1.7b-skydive-fused-bf16/tokenizer.json":
            return resolveModelArtifact(
                modelRelativeSubpath: "qwen3-1.7b-skydive/tokenizer.json",
                legacyRelativePath: relativePath,
                environment: environment,
                bundle: bundle
            )
        case "experiments/models/cohere-transcribe-2.0-nano-ane":
            return resolveModelArtifact(
                modelRelativeSubpath: "cohere-transcribe-2.0-nano-ane",
                legacyRelativePath: relativePath,
                environment: environment,
                bundle: bundle
            )
        case "experiments/models/whisper-large-v3-turbo-ane":
            return resolveModelArtifact(
                modelRelativeSubpath: "whisper-large-v3-turbo-ane",
                legacyRelativePath: relativePath,
                environment: environment,
                bundle: bundle
            )
        case "experiments/models/whisper-large-v3-ane":
            return resolveModelArtifact(
                modelRelativeSubpath: "whisper-large-v3-ane",
                legacyRelativePath: relativePath,
                environment: environment,
                bundle: bundle
            )
        case "experiments/models/qwen3-asr-1.7b-ane":
            return resolveModelArtifact(
                modelRelativeSubpath: "qwen3-asr-1.7b-ane",
                legacyRelativePath: relativePath,
                environment: environment,
                bundle: bundle
            )
        case "experiments/models/silero-vad-coreml":
            return resolveModelArtifact(
                modelRelativeSubpath: "silero-vad-coreml",
                legacyRelativePath: relativePath,
                environment: environment,
                bundle: bundle
            )
        case "experiments/models/supertonic-3-ane":
            return resolveModelArtifact(
                modelRelativeSubpath: "supertonic-3-ane",
                legacyRelativePath: relativePath,
                environment: environment,
                bundle: bundle
            )
        default:
            let fm = FileManager.default
            if fm.fileExists(atPath: relativePath) {
                return relativePath
            }
            for root in repoCandidateRoots(environment: environment, bundle: bundle) {
                let candidate = root.appendingPathComponent(relativePath).path
                if fm.fileExists(atPath: candidate) {
                    return candidate
                }
            }
            return relativePath
        }
    }

    private static func repoCandidateRoots(
        environment: [String: String],
        bundle: Bundle
    ) -> [URL] {
        // When SKYDIVE_REPO_ROOT is explicitly set (e.g. isolated test or custom install),
        // honor it exclusively instead of leaking into the compile-time developer checkout.
        if let envRoot = environment["SKYDIVE_REPO_ROOT"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !envRoot.isEmpty
        {
            return [URL(fileURLWithPath: envRoot, isDirectory: true)]
        }
        var roots: [URL] = []
        if let appBundle = effectiveAppBundle(for: bundle),
           let plistRoot = (appBundle.object(forInfoDictionaryKey: "SkydiveRepoRoot") as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !plistRoot.isEmpty
        {
            roots.append(URL(fileURLWithPath: plistRoot, isDirectory: true))
        }
        roots.append(URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true))
        roots.append(compileTimeRepoRoot)
        return roots
    }
}
