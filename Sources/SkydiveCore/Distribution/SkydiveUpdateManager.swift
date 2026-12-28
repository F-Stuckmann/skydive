import Foundation

/// Strict SemVer 2.0.0 representation supporting optional leading `v`, prerelease tags, and build metadata.
public struct SemanticVersion: Comparable, Codable, Sendable, Equatable, CustomStringConvertible {
    public let major: Int
    public let minor: Int
    public let patch: Int
    public let prerelease: [String]
    public let buildMetadata: String?

    public init(
        major: Int,
        minor: Int,
        patch: Int,
        prerelease: [String] = [],
        buildMetadata: String? = nil
    ) {
        self.major = major
        self.minor = minor
        self.patch = patch
        self.prerelease = prerelease
        self.buildMetadata = buildMetadata
    }

    public var description: String {
        var base = "\(major).\(minor).\(patch)"
        if !prerelease.isEmpty {
            base += "-\(prerelease.joined(separator: "."))"
        }
        if let buildMetadata, !buildMetadata.isEmpty {
            base += "+\(buildMetadata)"
        }
        return base
    }

    /// Parses `"v0.2.0"`, `"0.3.1"`, `"1.2.3-beta.1"`, `"v1.2.3+build.5"`. Returns `nil` for invalid strings.
    public static func parse(_ raw: String) -> SemanticVersion? {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !s.isEmpty else { return nil }
        if s.hasPrefix("v") || s.hasPrefix("V") {
            s.removeFirst()
        }
        guard !s.isEmpty else { return nil }

        // Split build metadata (`+...`)
        var build: String?
        if let plusIdx = s.firstIndex(of: "+") {
            let meta = String(s[s.index(after: plusIdx)...])
            guard !meta.isEmpty, meta.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == ".") }) else {
                return nil
            }
            build = meta
            s = String(s[..<plusIdx])
        }

        // Split prerelease (`-...`)
        var prerelease: [String] = []
        if let dashIdx = s.firstIndex(of: "-") {
            let preStr = String(s[s.index(after: dashIdx)...])
            guard !preStr.isEmpty else { return nil }
            let parts = preStr.split(separator: ".", omittingEmptySubsequences: false).map(String.init)
            for p in parts {
                guard !p.isEmpty, p.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-") }) else {
                    return nil
                }
            }
            prerelease = parts
            s = String(s[..<dashIdx])
        }

        let core = s.split(separator: ".", omittingEmptySubsequences: false).map(String.init)
        guard core.count == 3 else { return nil }
        var nums: [Int] = []
        for part in core {
            guard !part.isEmpty, part.allSatisfy({ $0.isASCII && $0.isNumber }), let val = Int(part), val >= 0 else {
                return nil
            }
            nums.append(val)
        }
        return SemanticVersion(
            major: nums[0],
            minor: nums[1],
            patch: nums[2],
            prerelease: prerelease,
            buildMetadata: build
        )
    }

    public static func == (lhs: SemanticVersion, rhs: SemanticVersion) -> Bool {
        // SemVer precedence ignores build metadata.
        lhs.major == rhs.major
            && lhs.minor == rhs.minor
            && lhs.patch == rhs.patch
            && lhs.prerelease == rhs.prerelease
    }

    public static func < (lhs: SemanticVersion, rhs: SemanticVersion) -> Bool {
        if lhs.major != rhs.major { return lhs.major < rhs.major }
        if lhs.minor != rhs.minor { return lhs.minor < rhs.minor }
        if lhs.patch != rhs.patch { return lhs.patch < rhs.patch }

        // Stable > prerelease for identical major.minor.patch
        if lhs.prerelease.isEmpty && rhs.prerelease.isEmpty { return false }
        if lhs.prerelease.isEmpty { return false }
        if rhs.prerelease.isEmpty { return true }

        let count = min(lhs.prerelease.count, rhs.prerelease.count)
        for i in 0..<count {
            let a = lhs.prerelease[i]
            let b = rhs.prerelease[i]
            if a == b { continue }
            let aNum = Int(a)
            let bNum = Int(b)
            switch (aNum, bNum) {
            case (let x?, let y?):
                return x < y
            case (_?, nil):
                return true
            case (nil, _?):
                return false
            case (nil, nil):
                return a < b
            }
        }
        return lhs.prerelease.count < rhs.prerelease.count
    }
}

public struct GitHubReleaseAsset: Codable, Sendable, Equatable {
    public let name: String
    public let browserDownloadURL: URL
    public let size: Int64
    public let contentType: String

    enum CodingKeys: String, CodingKey {
        case name
        case browserDownloadURL = "browser_download_url"
        case size
        case contentType = "content_type"
    }

    public init(name: String, browserDownloadURL: URL, size: Int64, contentType: String) {
        self.name = name
        self.browserDownloadURL = browserDownloadURL
        self.size = size
        self.contentType = contentType
    }
}

public struct GitHubReleaseInfo: Codable, Sendable, Equatable {
    public let tagName: String
    public let name: String
    public let body: String
    public let htmlURL: URL
    public let publishedAt: String?
    public let isDraft: Bool
    public let isPrerelease: Bool
    public let assets: [GitHubReleaseAsset]

    enum CodingKeys: String, CodingKey {
        case tagName = "tag_name"
        case name
        case body
        case htmlURL = "html_url"
        case publishedAt = "published_at"
        case isDraft = "draft"
        case isPrerelease = "prerelease"
        case assets
    }

    public init(
        tagName: String,
        name: String,
        body: String,
        htmlURL: URL,
        publishedAt: String?,
        isDraft: Bool,
        isPrerelease: Bool,
        assets: [GitHubReleaseAsset]
    ) {
        self.tagName = tagName
        self.name = name
        self.body = body
        self.htmlURL = htmlURL
        self.publishedAt = publishedAt
        self.isDraft = isDraft
        self.isPrerelease = isPrerelease
        self.assets = assets
    }

    public var parsedVersion: SemanticVersion? {
        SemanticVersion.parse(tagName)
    }

    /// Selects the preferred macOS Apple Silicon (or universal) `.zip` release bundle asset.
    public var preferredMacOSZipAsset: GitHubReleaseAsset? {
        let zips = assets.filter { asset in
            let lower = asset.name.lowercased()
            return lower.hasSuffix(".zip") && lower.contains("skydive") && lower.contains("macos")
        }
        if let arm = zips.first(where: { $0.name.lowercased().contains("arm64") }) {
            return arm
        }
        if let universal = zips.first(where: { $0.name.lowercased().contains("universal") }) {
            return universal
        }
        return zips.first
    }

    public var checksumAsset: GitHubReleaseAsset? {
        assets.first { $0.name.caseInsensitiveCompare("SHA256SUMS.txt") == .orderedSame }
    }
}

public enum UpdateSourcePreference: String, Codable, Sendable, Equatable {
    case auto
    case release
    case git
}

public enum AppUpdateStrategy: Sendable, Equatable {
    case githubReleaseArchive(release: GitHubReleaseInfo, asset: GitHubReleaseAsset, checksumAsset: GitHubReleaseAsset?)
    case gitPullAndRebuild(repoRoot: String, branch: String, behindCount: Int, latestCommit: String)
    case upToDate(currentVersion: String, latestVersion: String?, detail: String)
}

public struct UpdateCheckResult: Sendable, Equatable {
    public let currentVersion: String
    public let currentCommit: String?
    public let strategy: AppUpdateStrategy
    public let latestRelease: GitHubReleaseInfo?
    public let warningMessage: String?

    public init(
        currentVersion: String,
        currentCommit: String?,
        strategy: AppUpdateStrategy,
        latestRelease: GitHubReleaseInfo?,
        warningMessage: String? = nil
    ) {
        self.currentVersion = currentVersion
        self.currentCommit = currentCommit
        self.strategy = strategy
        self.latestRelease = latestRelease
        self.warningMessage = warningMessage
    }

    public var hasUpdate: Bool {
        switch strategy {
        case .githubReleaseArchive, .gitPullAndRebuild: return true
        case .upToDate: return false
        }
    }
}

public struct UpdateProgressSnapshot: Sendable, Equatable {
    public enum Phase: String, Codable, Sendable, Equatable {
        case idle
        case checking
        case updateAvailable
        case upToDate
        case downloading
        case verifying
        case extracting
        case building
        case installing
        case readyToRelaunch
        case failed
    }

    public let phase: Phase
    public let fractionCompleted: Double
    public let message: String
    public let detail: String?

    public init(
        phase: Phase,
        fractionCompleted: Double,
        message: String,
        detail: String? = nil
    ) {
        self.phase = phase
        self.fractionCompleted = max(0.0, min(1.0, fractionCompleted))
        self.message = message
        self.detail = detail
    }

    public static let idle = UpdateProgressSnapshot(phase: .idle, fractionCompleted: 0, message: "Up to date")
}

public enum UpdateInstallOutcome: Sendable, Equatable {
    case relaunchScheduled(targetAppPath: String)
    case alreadyUpToDate(String)
}

public enum SkydiveUpdateError: Error, LocalizedError, Sendable, Equatable {
    case invalidRepositorySlug(String)
    case invalidTargetAppPath(String)
    case dirtyWorkingTree(String)
    case gitCommandFailed(String)
    case buildFailed(String)
    case releaseAssetMissing(String)
    case extractedAppNotFound
    case checksumMismatch(file: String, expected: String, actual: String)
    case httpError(statusCode: Int, url: String)
    case noUpdateSourceAvailable(String)

    public var errorDescription: String? {
        switch self {
        case .invalidRepositorySlug(let slug):
            return "Invalid GitHub repository slug: '\(slug)'"
        case .invalidTargetAppPath(let path):
            return "Refusing unsafe target app path: '\(path)'"
        case .dirtyWorkingTree(let repo):
            return "Local git repository at \(repo) has uncommitted changes. Commit or stash them before updating."
        case .gitCommandFailed(let detail):
            return "Git update failed: \(detail)"
        case .buildFailed(let detail):
            return "Rebuild failed: \(detail)"
        case .releaseAssetMissing(let tag):
            return "Release \(tag) has no macOS .zip bundle attached."
        case .extractedAppNotFound:
            return "Downloaded archive did not contain a valid Skydive.app bundle."
        case .checksumMismatch(let file, let expected, let actual):
            return "SHA-256 verification failed for \(file) (expected \(expected.prefix(12))..., got \(actual.prefix(12))...)"
        case .httpError(let code, let url):
            return "GitHub request failed with HTTP \(code): \(url)"
        case .noUpdateSourceAvailable(let detail):
            return "No update source available: \(detail)"
        }
    }
}

/// Shell command result returned by `UpdateShellCommandRunning`.
public struct ShellCommandResult: Sendable, Equatable {
    public let exitCode: Int32
    public let stdout: String
    public let stderr: String

    public init(exitCode: Int32, stdout: String, stderr: String = "") {
        self.exitCode = exitCode
        self.stdout = stdout
        self.stderr = stderr
    }
}

public protocol GitHubReleaseTransport: Sendable {
    func fetchLatestRelease(repository: String, headers: [String: String]) async throws -> GitHubReleaseInfo?
    func fetchData(from url: URL, headers: [String: String]) async throws -> (Data, Int)
    func downloadFile(
        from url: URL,
        to destination: URL,
        headers: [String: String],
        onProgress: @escaping @Sendable (Int64, Int64?) -> Void
    ) async throws
}

public protocol UpdateShellCommandRunning: Sendable {
    func run(executable: String, arguments: [String], currentDirectory: URL?) async throws -> ShellCommandResult
    func spawnDetachedBashScript(scriptPath: URL) throws
}

public struct LiveGitHubReleaseTransport: GitHubReleaseTransport {
    private let downloader: any ModelDownloadTransport

    public init(downloader: any ModelDownloadTransport = URLSessionModelDownloadTransport(timeoutSeconds: 180)) {
        self.downloader = downloader
    }

    public func fetchLatestRelease(repository: String, headers: [String: String]) async throws -> GitHubReleaseInfo? {
        guard let url = URL(string: "https://api.github.com/repos/\(repository)/releases/latest") else {
            throw SkydiveUpdateError.invalidRepositorySlug(repository)
        }
        let (data, status) = try await downloader.fetchData(from: url, headers: headers)
        if status == 404 {
            return nil
        }
        guard (200...299).contains(status) else {
            throw SkydiveUpdateError.httpError(statusCode: status, url: url.absoluteString)
        }
        return try JSONDecoder().decode(GitHubReleaseInfo.self, from: data)
    }

    public func fetchData(from url: URL, headers: [String: String]) async throws -> (Data, Int) {
        try await downloader.fetchData(from: url, headers: headers)
    }

    public func downloadFile(
        from url: URL,
        to destination: URL,
        headers: [String: String],
        onProgress: @escaping @Sendable (Int64, Int64?) -> Void
    ) async throws {
        try await downloader.downloadFile(from: url, to: destination, headers: headers, onProgress: onProgress)
    }
}

public struct LiveUpdateShellCommandRunner: UpdateShellCommandRunning {
    public init() {}

    public func run(executable: String, arguments: [String], currentDirectory: URL?) async throws -> ShellCommandResult {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                let process = Process()
                process.executableURL = URL(fileURLWithPath: executable)
                process.arguments = arguments
                process.currentDirectoryURL = currentDirectory
                let outPipe = Pipe()
                let errPipe = Pipe()
                process.standardOutput = outPipe
                process.standardError = errPipe
                do {
                    try process.run()
                    let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
                    let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
                    process.waitUntilExit()
                    continuation.resume(returning: ShellCommandResult(
                        exitCode: process.terminationStatus,
                        stdout: String(data: outData, encoding: .utf8) ?? "",
                        stderr: String(data: errData, encoding: .utf8) ?? ""
                    ))
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    public func spawnDetachedBashScript(scriptPath: URL) throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/nohup")
        process.arguments = ["/bin/bash", scriptPath.path]
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try process.run()
    }
}

/// Pure generator for the detached atomic `Skydive.app` swap & relaunch script.
public enum DetachedAppSwapScriptBuilder {
    public static func shellSingleQuote(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    public static func validateTargetAppPath(_ path: String) throws {
        let trimmed = path.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.hasPrefix("/") else {
            throw SkydiveUpdateError.invalidTargetAppPath(path)
        }
        let standardized = URL(fileURLWithPath: trimmed).standardizedFileURL.path
        let forbidden: Set<String> = ["/", "/Applications", "/System", "/usr", "/Users", "/Library"]
        guard !forbidden.contains(standardized),
              standardized.hasSuffix(".app"),
              standardized.count > 5
        else {
            throw SkydiveUpdateError.invalidTargetAppPath(path)
        }
    }

    /// Generates a safe bash script that waits for `parentPID`, atomically swaps `stagedAppPath` into
    /// `targetAppPath` with rollback on failure, removes quarantine, applies persistent local code signing
    /// if ad-hoc signed, refreshes `~/.local/bin/skydive` when already linked, and relaunches the app.
    public static func buildSwapAndRelaunchScript(
        stagedAppPath: String?,
        targetAppPath: String,
        parentPID: Int32,
        repoEnsureIdentityScript: String? = nil,
        launchAgentLabel: String = SkydiveBuildInfo.defaultBundleIdentifier
    ) throws -> String {
        try validateTargetAppPath(targetAppPath)
        let qTarget = shellSingleQuote(targetAppPath)
        let qLabel = shellSingleQuote(launchAgentLabel)
        let qRepoEnsure = repoEnsureIdentityScript.map(shellSingleQuote) ?? "''"

        var lines: [String] = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "TARGET_APP=\(qTarget)",
            "PARENT_PID=\(parentPID)",
            "LAUNCH_LABEL=\(qLabel)",
            "REPO_ENSURE_SCRIPT=\(qRepoEnsure)",
            "for _ in $(seq 1 60); do",
            "  if ! kill -0 \"$PARENT_PID\" 2>/dev/null; then break; fi",
            "  sleep 0.25",
            "done",
        ]

        if let stagedAppPath {
            let qStaged = shellSingleQuote(stagedAppPath)
            lines.append(contentsOf: [
                "STAGED_APP=\(qStaged)",
                "if [[ ! -x \"$STAGED_APP/Contents/MacOS/skydive-app\" ]]; then",
                "  echo \"Staged app binary missing: $STAGED_APP\" >&2",
                "  exit 1",
                "fi",
                "BACKUP_APP=\"${TARGET_APP}.bak.$$\"",
                "mkdir -p \"$(dirname \"$TARGET_APP\")\"",
                "if [[ -e \"$TARGET_APP\" ]]; then",
                "  mv \"$TARGET_APP\" \"$BACKUP_APP\"",
                "fi",
                "if ! mv \"$STAGED_APP\" \"$TARGET_APP\"; then",
                "  if [[ -e \"$BACKUP_APP\" ]]; then mv \"$BACKUP_APP\" \"$TARGET_APP\"; fi",
                "  exit 1",
                "fi",
                "rm -rf \"$BACKUP_APP\"",
                "xattr -dr com.apple.quarantine \"$TARGET_APP\" 2>/dev/null || true",
                "CODESIGN_INFO=\"$(codesign -dvvv \"$TARGET_APP\" 2>&1 || true)\"",
                "if echo \"$CODESIGN_INFO\" | grep -q 'Signature=adhoc\\|TeamIdentifier=not set'; then",
                "  ENSURE_SCRIPT=\"$TARGET_APP/Contents/Resources/ensure_codesign_identity.sh\"",
                "  if [[ ! -x \"$ENSURE_SCRIPT\" && -n \"$REPO_ENSURE_SCRIPT\" && -x \"$REPO_ENSURE_SCRIPT\" ]]; then",
                "    ENSURE_SCRIPT=\"$REPO_ENSURE_SCRIPT\"",
                "  fi",
                "  if [[ -x \"$ENSURE_SCRIPT\" ]]; then",
                "    CERT_SHA1=\"$(\"$ENSURE_SCRIPT\" || true)\"",
                "    if [[ -n \"$CERT_SHA1\" ]]; then",
                "      DESIGNATED_REQ=\"designated => identifier \\\"com.skydive.macos\\\" and certificate leaf = H\\\"${CERT_SHA1}\\\"\"",
                "      if [[ -x \"$TARGET_APP/Contents/Helpers/qwen3_metal_single_encoder\" ]]; then",
                "        codesign --force --sign \"$CERT_SHA1\" \"$TARGET_APP/Contents/Helpers/qwen3_metal_single_encoder\" 2>/dev/null || true",
                "      fi",
                "      if [[ -x \"$TARGET_APP/Contents/MacOS/skydive\" ]]; then",
                "        codesign --force --sign \"$CERT_SHA1\" \"$TARGET_APP/Contents/MacOS/skydive\" 2>/dev/null || true",
                "      fi",
                "      codesign --force --deep --sign \"$CERT_SHA1\" --identifier \"com.skydive.macos\" --requirements \"=${DESIGNATED_REQ}\" \"$TARGET_APP\"",
                "    fi",
                "  fi",
                "fi",
                "CLI_LINK=\"${HOME}/.local/bin/skydive\"",
                "if [[ -L \"$CLI_LINK\" && -x \"$TARGET_APP/Contents/MacOS/skydive\" ]]; then",
                "  CUR_DEST=\"$(readlink \"$CLI_LINK\" || true)\"",
                "  if echo \"$CUR_DEST\" | grep -q 'Skydive.app/'; then",
                "    ln -sf \"$TARGET_APP/Contents/MacOS/skydive\" \"$CLI_LINK\"",
                "  fi",
                "fi",
                "rm -rf \"$(dirname \"$STAGED_APP\")\" 2>/dev/null || true",
            ])
        }

        lines.append(contentsOf: [
            "UID_NUM=\"$(id -u)\"",
            "LA_PLIST=\"${HOME}/Library/LaunchAgents/${LAUNCH_LABEL}.plist\"",
            "if [[ -f \"$LA_PLIST\" ]] && grep -q \"$TARGET_APP\" \"$LA_PLIST\" 2>/dev/null && launchctl print \"gui/${UID_NUM}/${LAUNCH_LABEL}\" >/dev/null 2>&1; then",
            "  launchctl kickstart -k \"gui/${UID_NUM}/${LAUNCH_LABEL}\" || open -n \"$TARGET_APP\"",
            "else",
            "  open -n \"$TARGET_APP\"",
            "fi",
            "rm -f \"$0\" 2>/dev/null || true",
        ])

        return lines.joined(separator: "\n") + "\n"
    }
}

/// Canonical GitHub self-updater supporting both GitHub Release `.zip` bundles and local git pull + rebuild.
public struct SkydiveUpdateManager: Sendable {
    public let buildInfo: SkydiveBuildInfo
    private let transport: any GitHubReleaseTransport
    private let shell: any UpdateShellCommandRunning

    public init(
        buildInfo: SkydiveBuildInfo = .current(),
        transport: any GitHubReleaseTransport = LiveGitHubReleaseTransport(),
        shell: any UpdateShellCommandRunning = LiveUpdateShellCommandRunner()
    ) {
        self.buildInfo = buildInfo
        self.transport = transport
        self.shell = shell
    }

    public func checkForUpdates(
        source: UpdateSourcePreference = .auto,
        forceReinstall: Bool = false
    ) async throws -> UpdateCheckResult {
        var latestRelease: GitHubReleaseInfo?
        var warning: String?
        let headers = gitHubHeaders()

        if source != .git {
            do {
                let rel = try await transport.fetchLatestRelease(
                    repository: buildInfo.gitHubRepository,
                    headers: headers
                )
                if let rel, !rel.isDraft {
                    latestRelease = rel
                }
            } catch {
                warning = "GitHub release check failed: \(error.localizedDescription)"
            }
        }

        let currentSemVer = SemanticVersion.parse(buildInfo.version)

        // 1. Prefer newer GitHub Release .zip archive when available.
        if source != .git, let rel = latestRelease, let asset = rel.preferredMacOSZipAsset {
            let releaseIsNewer: Bool = {
                if forceReinstall { return true }
                guard let relVer = rel.parsedVersion else { return false }
                guard let curVer = currentSemVer else { return true }
                return relVer > curVer
            }()
            if releaseIsNewer {
                return UpdateCheckResult(
                    currentVersion: buildInfo.version,
                    currentCommit: buildInfo.gitCommit,
                    strategy: .githubReleaseArchive(
                        release: rel,
                        asset: asset,
                        checksumAsset: rel.checksumAsset
                    ),
                    latestRelease: rel,
                    warningMessage: warning
                )
            }
        }

        // 2. Check local git checkout (if running from repo-backed build or source == .git).
        if source != .release, let repoRoot = validGitRepoRoot() {
            let repoURL = URL(fileURLWithPath: repoRoot, isDirectory: true)
            let fetchRes = try? await shell.run(
                executable: "/usr/bin/git",
                arguments: ["fetch", "--quiet", "origin"],
                currentDirectory: repoURL
            )
            if let fetchRes, fetchRes.exitCode != 0 {
                let msg = fetchRes.stderr.trimmingCharacters(in: .whitespacesAndNewlines)
                warning = msg.isEmpty ? "git fetch failed" : "git fetch failed: \(msg)"
            }

            let statusRes = try await shell.run(
                executable: "/usr/bin/git",
                arguments: ["status", "--porcelain"],
                currentDirectory: repoURL
            )
            let isDirty = !statusRes.stdout.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty

            let branchRes = try await shell.run(
                executable: "/usr/bin/git",
                arguments: ["rev-parse", "--abbrev-ref", "HEAD"],
                currentDirectory: repoURL
            )
            let branch = branchRes.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
            let resolvedBranch = branch.isEmpty ? "master" : branch

            let revListRes = try await shell.run(
                executable: "/usr/bin/git",
                arguments: ["rev-list", "--left-right", "--count", "HEAD...@{u}"],
                currentDirectory: repoURL
            )
            var behindCount = 0
            if revListRes.exitCode == 0 {
                let tokens = revListRes.stdout
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                    .split(whereSeparator: { $0.isWhitespace })
                if tokens.count == 2, let behind = Int(tokens[1]) {
                    behindCount = max(0, behind)
                }
            }

            let remoteHeadRes = try await shell.run(
                executable: "/usr/bin/git",
                arguments: ["rev-parse", "--short", "@{u}"],
                currentDirectory: repoURL
            )
            let latestCommit = remoteHeadRes.exitCode == 0
                ? remoteHeadRes.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
                : ""

            if behindCount > 0 || forceReinstall {
                if isDirty {
                    warning = "Local repository has uncommitted changes; commit or stash them before pulling."
                    return UpdateCheckResult(
                        currentVersion: buildInfo.version,
                        currentCommit: buildInfo.gitCommit,
                        strategy: .upToDate(
                            currentVersion: buildInfo.version,
                            latestVersion: latestRelease?.tagName,
                            detail: warning!
                        ),
                        latestRelease: latestRelease,
                        warningMessage: warning
                    )
                }
                return UpdateCheckResult(
                    currentVersion: buildInfo.version,
                    currentCommit: buildInfo.gitCommit,
                    strategy: .gitPullAndRebuild(
                        repoRoot: repoRoot,
                        branch: resolvedBranch,
                        behindCount: behindCount,
                        latestCommit: latestCommit
                    ),
                    latestRelease: latestRelease,
                    warningMessage: warning
                )
            }

            return UpdateCheckResult(
                currentVersion: buildInfo.version,
                currentCommit: buildInfo.gitCommit,
                strategy: .upToDate(
                    currentVersion: buildInfo.version,
                    latestVersion: latestRelease?.tagName,
                    detail: "Up to date (\(buildInfo.displayVersion) on \(resolvedBranch))"
                ),
                latestRelease: latestRelease,
                warningMessage: warning
            )
        }

        let detail: String
        if let rel = latestRelease {
            detail = "Up to date (\(buildInfo.displayVersion); latest release is \(rel.tagName))"
        } else {
            detail = warning ?? "Up to date (\(buildInfo.displayVersion))"
        }
        return UpdateCheckResult(
            currentVersion: buildInfo.version,
            currentCommit: buildInfo.gitCommit,
            strategy: .upToDate(
                currentVersion: buildInfo.version,
                latestVersion: latestRelease?.tagName,
                detail: detail
            ),
            latestRelease: latestRelease,
            warningMessage: warning
        )
    }

    public func performUpdate(
        plan: UpdateCheckResult,
        targetAppURL: URL? = nil,
        currentPID: Int32 = ProcessInfo.processInfo.processIdentifier,
        launchDetachedSwap: Bool = true,
        onProgress: @escaping @Sendable (UpdateProgressSnapshot) -> Void = { _ in }
    ) async throws -> UpdateInstallOutcome {
        let resolvedTargetApp = targetAppURL
            ?? buildInfo.runningAppBundleURL
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Applications/Skydive.app")

        switch plan.strategy {
        case .upToDate(_, _, let detail):
            onProgress(UpdateProgressSnapshot(phase: .upToDate, fractionCompleted: 1.0, message: detail))
            return .alreadyUpToDate(detail)

        case .githubReleaseArchive(let release, let asset, let checksumAsset):
            try DetachedAppSwapScriptBuilder.validateTargetAppPath(resolvedTargetApp.path)
            let fm = FileManager.default
            let workDir = fm.temporaryDirectory.appendingPathComponent("skydive-update-\(UUID().uuidString)", isDirectory: true)
            try fm.createDirectory(at: workDir, withIntermediateDirectories: true)

            do {
                let headers = gitHubHeaders()
                let zipURL = workDir.appendingPathComponent(asset.name)
                onProgress(UpdateProgressSnapshot(
                    phase: .downloading,
                    fractionCompleted: 0.05,
                    message: "Downloading \(release.tagName)..."
                ))
                try await transport.downloadFile(from: asset.browserDownloadURL, to: zipURL, headers: headers) { done, total in
                    let denom = max(1, total ?? (asset.size > 0 ? asset.size : 1))
                    let ratio = min(1.0, Double(done) / Double(denom))
                    onProgress(UpdateProgressSnapshot(
                        phase: .downloading,
                        fractionCompleted: 0.05 + ratio * 0.65,
                        message: "Downloading \(release.tagName)..."
                    ))
                }

                // Verify SHA-256 when SHA256SUMS.txt is attached to the release.
                if let checksumAsset {
                    onProgress(UpdateProgressSnapshot(
                        phase: .verifying,
                        fractionCompleted: 0.72,
                        message: "Verifying checksum..."
                    ))
                    let (sumData, sumStatus) = try await transport.fetchData(from: checksumAsset.browserDownloadURL, headers: headers)
                    if (200...299).contains(sumStatus), let sumText = String(data: sumData, encoding: .utf8) {
                        let sums = SHA256ChecksumVerifier.parseSHA256Sums(sumText)
                        if let expected = sums[asset.name] {
                            let actual = try SHA256ChecksumVerifier.sha256Hex(fileURL: zipURL)
                            guard actual == expected else {
                                throw SkydiveUpdateError.checksumMismatch(file: asset.name, expected: expected, actual: actual)
                            }
                        }
                    }
                }

                onProgress(UpdateProgressSnapshot(
                    phase: .extracting,
                    fractionCompleted: 0.82,
                    message: "Extracting update..."
                ))
                let extractDir = workDir.appendingPathComponent("extracted", isDirectory: true)
                try fm.createDirectory(at: extractDir, withIntermediateDirectories: true)
                let dittoRes = try await shell.run(
                    executable: "/usr/bin/ditto",
                    arguments: ["-x", "-k", zipURL.path, extractDir.path],
                    currentDirectory: nil
                )
                guard dittoRes.exitCode == 0 else {
                    throw SkydiveUpdateError.buildFailed("ditto extract failed: \(dittoRes.stderr)")
                }

                guard let stagedApp = findAppBundle(in: extractDir) else {
                    throw SkydiveUpdateError.extractedAppNotFound
                }

                onProgress(UpdateProgressSnapshot(
                    phase: .installing,
                    fractionCompleted: 0.94,
                    message: "Scheduling atomic reinstall..."
                ))
                let repoEnsure = buildInfo.repoRootPath.map { "\($0)/scripts/ensure_codesign_identity.sh" }
                let scriptContent = try DetachedAppSwapScriptBuilder.buildSwapAndRelaunchScript(
                    stagedAppPath: stagedApp.path,
                    targetAppPath: resolvedTargetApp.path,
                    parentPID: currentPID,
                    repoEnsureIdentityScript: repoEnsure
                )
                let scriptURL = fm.temporaryDirectory.appendingPathComponent("skydive-swap-\(UUID().uuidString).sh")
                try scriptContent.write(to: scriptURL, atomically: true, encoding: .utf8)
                try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: scriptURL.path)

                if launchDetachedSwap {
                    try shell.spawnDetachedBashScript(scriptPath: scriptURL)
                }

                onProgress(UpdateProgressSnapshot(
                    phase: .readyToRelaunch,
                    fractionCompleted: 1.0,
                    message: "Restarting into \(release.tagName)..."
                ))
                return .relaunchScheduled(targetAppPath: resolvedTargetApp.path)
            } catch {
                try? fm.removeItem(at: workDir)
                onProgress(UpdateProgressSnapshot(
                    phase: .failed,
                    fractionCompleted: 0,
                    message: error.localizedDescription
                ))
                throw error
            }

        case .gitPullAndRebuild(let repoRoot, let branch, _, let latestCommit):
            try DetachedAppSwapScriptBuilder.validateTargetAppPath(resolvedTargetApp.path)
            let repoURL = URL(fileURLWithPath: repoRoot, isDirectory: true)

            do {
                let statusRes = try await shell.run(
                    executable: "/usr/bin/git",
                    arguments: ["status", "--porcelain"],
                    currentDirectory: repoURL
                )
                if !statusRes.stdout.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    throw SkydiveUpdateError.dirtyWorkingTree(repoRoot)
                }

                onProgress(UpdateProgressSnapshot(
                    phase: .downloading,
                    fractionCompleted: 0.15,
                    message: "Pulling latest \(branch)\(latestCommit.isEmpty ? "" : " (\(latestCommit))")..."
                ))
                let pullRes = try await shell.run(
                    executable: "/usr/bin/git",
                    arguments: ["pull", "--ff-only"],
                    currentDirectory: repoURL
                )
                guard pullRes.exitCode == 0 else {
                    throw SkydiveUpdateError.gitCommandFailed(
                        pullRes.stderr.trimmingCharacters(in: .whitespacesAndNewlines)
                    )
                }

                onProgress(UpdateProgressSnapshot(
                    phase: .building,
                    fractionCompleted: 0.45,
                    message: "Rebuilding & signing Skydive.app..."
                ))
                let installDir = resolvedTargetApp.deletingLastPathComponent().path
                let buildRes = try await shell.run(
                    executable: "/bin/bash",
                    arguments: [
                        repoURL.appendingPathComponent("scripts/build_app_bundle.sh").path,
                        "--install-dir", installDir,
                        "--no-launch-agent",
                    ],
                    currentDirectory: repoURL
                )
                guard buildRes.exitCode == 0 else {
                    let detail = buildRes.stderr.trimmingCharacters(in: .whitespacesAndNewlines)
                    throw SkydiveUpdateError.buildFailed(detail.isEmpty ? buildRes.stdout : detail)
                }

                onProgress(UpdateProgressSnapshot(
                    phase: .installing,
                    fractionCompleted: 0.92,
                    message: "Scheduling relaunch..."
                ))
                let scriptContent = try DetachedAppSwapScriptBuilder.buildSwapAndRelaunchScript(
                    stagedAppPath: nil,
                    targetAppPath: resolvedTargetApp.path,
                    parentPID: currentPID
                )
                let scriptURL = FileManager.default.temporaryDirectory
                    .appendingPathComponent("skydive-relaunch-\(UUID().uuidString).sh")
                try scriptContent.write(to: scriptURL, atomically: true, encoding: .utf8)
                try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: scriptURL.path)

                if launchDetachedSwap {
                    try shell.spawnDetachedBashScript(scriptPath: scriptURL)
                }

                onProgress(UpdateProgressSnapshot(
                    phase: .readyToRelaunch,
                    fractionCompleted: 1.0,
                    message: "Restarting Skydive..."
                ))
                return .relaunchScheduled(targetAppPath: resolvedTargetApp.path)
            } catch {
                onProgress(UpdateProgressSnapshot(
                    phase: .failed,
                    fractionCompleted: 0,
                    message: error.localizedDescription
                ))
                throw error
            }
        }
    }

    private func gitHubHeaders() -> [String: String] {
        var headers = [
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "Skydive/\(buildInfo.version)",
        ]
        let env = ProcessInfo.processInfo.environment
        let token = env["SKYDIVE_GITHUB_TOKEN"]?.trimmingCharacters(in: .whitespacesAndNewlines)
            ?? env["GITHUB_TOKEN"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        if let token, !token.isEmpty {
            headers["Authorization"] = "Bearer \(token)"
        }
        return headers
    }

    private func validGitRepoRoot() -> String? {
        guard let root = buildInfo.repoRootPath, !root.isEmpty else { return nil }
        let gitPath = URL(fileURLWithPath: root).appendingPathComponent(".git").path
        return FileManager.default.fileExists(atPath: gitPath) ? root : nil
    }

    private func findAppBundle(in directory: URL) -> URL? {
        let fm = FileManager.default
        let direct = directory.appendingPathComponent("Skydive.app")
        if fm.fileExists(atPath: direct.appendingPathComponent("Contents/MacOS/skydive-app").path) {
            return direct
        }
        guard let items = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) else {
            return nil
        }
        for item in items where item.pathExtension == "app" {
            if fm.fileExists(atPath: item.appendingPathComponent("Contents/MacOS/skydive-app").path) {
                return item
            }
        }
        return nil
    }
}
