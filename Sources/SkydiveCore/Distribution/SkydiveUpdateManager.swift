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

    /// Returns `true` when this version is a stable major/minor release (`X.Y.0`)
    /// with zero patch version, no prerelease identifiers, and no build metadata.
    public var isMajorMinorRelease: Bool {
        patch == 0 && prerelease.isEmpty && buildMetadata == nil
    }
}

/// Update channel selectable from the Menu Bar, CLI, or `SKYDIVE_UPDATE_CHANNEL`.
public enum UpdateChannel: String, Codable, Sendable, Equatable, CaseIterable, Identifiable {
    case releases
    case head

    public static let defaultsKey = "com.skydive.macos.updateChannel"
    public static let envKey = "SKYDIVE_UPDATE_CHANNEL"

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .releases: return "Releases"
        case .head: return "Head (Nightly)"
        }
    }

    public static func parse(_ raw: String) -> UpdateChannel? {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "releases", "release", "stable":
            return .releases
        case "head", "nightly", "git", "main", "master":
            return .head
        default:
            return nil
        }
    }

    public static func loadPersisted(
        defaults: UserDefaults = SkydivePreferences.sharedStore(),
        buildInfo: SkydiveBuildInfo = .current()
    ) -> UpdateChannel {
        if let raw = defaults.string(forKey: defaultsKey),
           let parsed = parse(raw)
        {
            return parsed
        }
        return buildInfo.updateChannel ?? .releases
    }

    public static func persist(
        _ channel: UpdateChannel,
        defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) {
        defaults.set(channel.rawValue, forKey: defaultsKey)
    }

    public static func resolveCurrent(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        defaults: UserDefaults = SkydivePreferences.sharedStore(),
        buildInfo: SkydiveBuildInfo = .current()
    ) -> UpdateChannel {
        if let envRaw = environment[envKey], let parsed = parse(envRaw) {
            return parsed
        }
        return loadPersisted(defaults: defaults, buildInfo: buildInfo)
    }
}

/// Backwards-compatible CLI alias mapping onto `UpdateChannel`.
public enum UpdateSourcePreference: String, Codable, Sendable, Equatable {
    case auto
    case release
    case git

    public func resolvedChannel(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        defaults: UserDefaults = SkydivePreferences.sharedStore(),
        buildInfo: SkydiveBuildInfo = .current()
    ) -> UpdateChannel {
        switch self {
        case .auto: return UpdateChannel.resolveCurrent(environment: environment, defaults: defaults, buildInfo: buildInfo)
        case .release: return .releases
        case .git: return .head
        }
    }
}

/// Commit metadata resolved from GitHub's public Atom feed or API fallback.
public struct GitCommitInfo: Codable, Sendable, Equatable {
    public let sha: String
    public let shortSHA: String
    public let message: String?
    public let date: String?

    public init(sha: String, shortSHA: String? = nil, message: String? = nil, date: String? = nil) {
        let trimmed = sha.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        self.sha = trimmed
        if let shortSHA, !shortSHA.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            self.shortSHA = shortSHA.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        } else {
            self.shortSHA = String(trimmed.prefix(7))
        }
        self.message = message
        self.date = date
    }
}

/// Manifest published alongside the `nightly` GitHub prerelease asset (`nightly.json`).
public struct NightlyReleaseManifest: Codable, Sendable, Equatable {
    public let tag: String
    public let version: String
    public let commit: String
    public let fullCommit: String?
    public let publishedAt: String?
    public let assetName: String
    public let sha256: String?

    public init(
        tag: String,
        version: String,
        commit: String,
        fullCommit: String? = nil,
        publishedAt: String? = nil,
        assetName: String,
        sha256: String? = nil
    ) {
        self.tag = tag
        self.version = version
        self.commit = commit
        self.fullCommit = fullCommit
        self.publishedAt = publishedAt
        self.assetName = assetName
        self.sha256 = sha256
    }
}

/// Safe commit SHA normalization and prefix comparison helper.
public enum GitCommitMatcher {
    public static func normalize(_ commit: String?) -> String? {
        guard let raw = commit?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !raw.isEmpty,
              raw != "unknown",
              raw.count >= 7,
              raw.count <= 40,
              raw.allSatisfy({ $0.isASCII && $0.isHexDigit })
        else {
            return nil
        }
        return raw
    }

    public static func matches(_ lhs: String?, _ rhs: String?) -> Bool {
        guard let a = normalize(lhs), let b = normalize(rhs) else { return false }
        return a.hasPrefix(b) || b.hasPrefix(a)
    }
}

/// Pure, zero-auth parsers for public GitHub HTTPS endpoints.
public enum GitHubPublicParsers {
    public static func validateRepositorySlug(_ slug: String) throws {
        let trimmed = slug.trimmingCharacters(in: .whitespacesAndNewlines)
        let parts = trimmed.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2 else {
            throw SkydiveUpdateError.invalidRepositorySlug(slug)
        }
        let validSegment: (Substring) -> Bool = { seg in
            guard !seg.isEmpty, seg != ".", seg != "..", !seg.contains("..") else { return false }
            return seg.allSatisfy { ch in
                ch.isASCII && (ch.isLetter || ch.isNumber || ch == "_" || ch == "." || ch == "-")
            }
        }
        guard validSegment(parts[0]), validSegment(parts[1]) else {
            throw SkydiveUpdateError.invalidRepositorySlug(slug)
        }
    }

    /// Extracts percent-decoded `<tag>` from a redirect URL pointing to `/releases/tag/<tag>`.
    /// Returns `nil` when redirected to `/releases` (no published releases yet) or an unrecognized path.
    public static func parseReleaseTag(fromRedirectURL url: URL) -> String? {
        let path = url.path
        let marker = "/releases/tag/"
        guard let range = path.range(of: marker) else { return nil }
        var remainder = String(path[range.upperBound...])
        if let slashIdx = remainder.firstIndex(of: "/") {
            remainder = String(remainder[..<slashIdx])
        }
        let decoded = remainder.removingPercentEncoding ?? remainder
        let trimmed = decoded.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    /// Parses the most recent commit from GitHub's public `commits.atom` feed.
    public static func parseLatestCommit(fromAtomFeed xml: String) -> GitCommitInfo? {
        guard let entryStart = xml.range(of: "<entry"),
              let entryTagClose = xml.range(of: ">", range: entryStart.upperBound..<xml.endIndex),
              let entryEnd = xml.range(of: "</entry>", range: entryTagClose.upperBound..<xml.endIndex)
        else {
            return nil
        }
        let entry = String(xml[entryTagClose.upperBound..<entryEnd.lowerBound])

        let sha = extractCommitSHA(fromAtomEntry: entry)
        guard let validSHA = sha else { return nil }

        let title = extractXMLTag("title", in: entry).map(unescapeXMLEntities)
        let updated = extractXMLTag("updated", in: entry)
        return GitCommitInfo(sha: validSHA, shortSHA: String(validSHA.prefix(7)), message: title, date: updated)
    }

    /// Parses release tags from GitHub's public `releases.atom` feed, preserving feed order and deduplicating.
    public static func parseReleaseTags(fromAtomFeed xml: String) -> [String] {
        var tags: [String] = []
        var seen: Set<String> = []
        var searchRange = xml.startIndex..<xml.endIndex

        while let entryStart = xml.range(of: "<entry", range: searchRange),
              let entryTagClose = xml.range(of: ">", range: entryStart.upperBound..<xml.endIndex),
              let entryEnd = xml.range(of: "</entry>", range: entryTagClose.upperBound..<xml.endIndex)
        {
            let entry = String(xml[entryTagClose.upperBound..<entryEnd.lowerBound])
            searchRange = entryEnd.upperBound..<xml.endIndex

            var extracted: String?
            // Prefer href=".../releases/tag/<tag>" inside <link> tags.
            var linkRange = entry.startIndex..<entry.endIndex
            while let markerRange = entry.range(of: "/releases/tag/", range: linkRange) {
                let tail = entry[markerRange.upperBound...]
                let rawTag = String(tail.prefix(while: { $0 != "\"" && $0 != "'" && $0 != "<" && $0 != "/" && $0 != "?" && $0 != "#" && !$0.isWhitespace }))
                if let url = URL(string: "https://github.com/o/r/releases/tag/\(rawTag)"),
                   let tag = parseReleaseTag(fromRedirectURL: url)
                {
                    extracted = tag
                    break
                }
                linkRange = markerRange.upperBound..<entry.endIndex
            }

            // Fallback: accept <title> only when it parses cleanly as a standalone SemVer string.
            if extracted == nil,
               let title = extractXMLTag("title", in: entry).map(unescapeXMLEntities),
               SemanticVersion.parse(title) != nil
            {
                extracted = title.trimmingCharacters(in: .whitespacesAndNewlines)
            }

            if let tag = extracted, !tag.isEmpty, seen.insert(tag).inserted {
                tags.append(tag)
            }
        }
        return tags
    }

    /// Filters tags to valid stable SemVer (`prerelease.isEmpty`), deduplicates by normalized version,
    /// and sorts descending by `SemanticVersion`.
    public static func selectLatestStableSemVerTags(from tags: [String]) -> [String] {
        var seen: Set<String> = []
        var items: [(tag: String, version: SemanticVersion)] = []
        for raw in tags {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty,
                  let version = SemanticVersion.parse(trimmed),
                  version.prerelease.isEmpty
            else {
                continue
            }
            let normalizedKey = "\(version.major).\(version.minor).\(version.patch)"
            if seen.insert(normalizedKey).inserted {
                items.append((tag: trimmed, version: version))
            }
        }
        items.sort { $0.version > $1.version }
        return items.map(\.tag)
    }

    /// Returns `true` when a git tag is a tracked public major/minor GitHub release tag (`vMAJOR.MINOR.0`).
    public static func isTrackedMajorMinorReleaseTag(_ raw: String) -> Bool {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("v"),
              let version = SemanticVersion.parse(trimmed),
              version.isMajorMinorRelease
        else {
            return false
        }
        return trimmed == "v\(version.major).\(version.minor).0"
    }

    /// Selects the preferred macOS Apple Silicon (or universal) `.zip` release bundle filename.
    public static func selectPreferredMacOSZipName(from filenames: [String]) -> String? {
        let zips = filenames.filter { name in
            let lower = name.lowercased()
            return lower.hasSuffix(".zip") && lower.contains("skydive") && lower.contains("macos")
        }
        if let arm = zips.first(where: { $0.lowercased().contains("arm64") }) {
            return arm
        }
        if let universal = zips.first(where: { $0.lowercased().contains("universal") }) {
            return universal
        }
        return zips.first
    }

    public static func extractCommitSHA(fromText text: String) -> String? {
        // Look for 7..40 hex chars after explicit markers or standalone tokens in release metadata.
        for marker in ["Grit::Commit/", "/commit/"] {
            if let range = text.range(of: marker) {
                let tail = text[range.upperBound...]
                let candidate = String(tail.prefix(while: { $0.isASCII && $0.isHexDigit }))
                if let normalized = GitCommitMatcher.normalize(candidate) {
                    return normalized
                }
            }
        }
        // Match case-insensitive "commit <7..40 hex>" (e.g. release bodies like "...for commit <sha>.").
        var searchRange = text.startIndex..<text.endIndex
        while let range = text.range(of: "commit", options: [.caseInsensitive], range: searchRange) {
            searchRange = range.upperBound..<text.endIndex
            let tail = text[range.upperBound...]
            guard let first = tail.first, first.isWhitespace else { continue }
            let trimmedTail = tail.drop(while: { $0.isWhitespace })
            let candidate = String(trimmedTail.prefix(while: { $0.isASCII && $0.isHexDigit }))
            if let normalized = GitCommitMatcher.normalize(candidate) {
                return normalized
            }
        }
        return nil
    }

    private static func extractCommitSHA(fromAtomEntry entry: String) -> String? {
        if let sha = extractCommitSHA(fromText: entry) {
            return sha
        }
        // Fallback: check <id>...</id> tail after '/'
        if let idText = extractXMLTag("id", in: entry),
           let lastSlash = idText.lastIndex(of: "/")
        {
            let tail = String(idText[idText.index(after: lastSlash)...])
            if let normalized = GitCommitMatcher.normalize(tail) {
                return normalized
            }
        }
        return nil
    }

    private static func extractXMLTag(_ tag: String, in text: String) -> String? {
        guard let openStart = text.range(of: "<\(tag)"),
              let openEnd = text.range(of: ">", range: openStart.upperBound..<text.endIndex),
              let closeStart = text.range(of: "</\(tag)>", range: openEnd.upperBound..<text.endIndex)
        else {
            return nil
        }
        let raw = text[openEnd.upperBound..<closeStart.lowerBound]
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw.isEmpty ? nil : raw
    }

    private static func unescapeXMLEntities(_ text: String) -> String {
        text
            .replacingOccurrences(of: "&amp;", with: "&")
            .replacingOccurrences(of: "&lt;", with: "<")
            .replacingOccurrences(of: "&gt;", with: ">")
            .replacingOccurrences(of: "&quot;", with: "\"")
            .replacingOccurrences(of: "&#39;", with: "'")
            .replacingOccurrences(of: "&apos;", with: "'")
    }
}

public struct GitHubReleaseAsset: Codable, Sendable, Equatable {
    public let name: String
    public let browserDownloadURL: URL
    public let size: Int64
    public let contentType: String
    public let sha256: String?

    enum CodingKeys: String, CodingKey {
        case name
        case browserDownloadURL = "browser_download_url"
        case size
        case contentType = "content_type"
        case sha256
    }

    public init(
        name: String,
        browserDownloadURL: URL,
        size: Int64,
        contentType: String,
        sha256: String? = nil
    ) {
        self.name = name
        self.browserDownloadURL = browserDownloadURL
        self.size = size
        self.contentType = contentType
        self.sha256 = sha256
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
    public let targetCommitish: String?
    public let assets: [GitHubReleaseAsset]

    enum CodingKeys: String, CodingKey {
        case tagName = "tag_name"
        case name
        case body
        case htmlURL = "html_url"
        case publishedAt = "published_at"
        case isDraft = "draft"
        case isPrerelease = "prerelease"
        case targetCommitish = "target_commitish"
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
        targetCommitish: String? = nil,
        assets: [GitHubReleaseAsset]
    ) {
        self.tagName = tagName
        self.name = name
        self.body = body
        self.htmlURL = htmlURL
        self.publishedAt = publishedAt
        self.isDraft = isDraft
        self.isPrerelease = isPrerelease
        self.targetCommitish = targetCommitish
        self.assets = assets
    }

    public var parsedVersion: SemanticVersion? {
        SemanticVersion.parse(tagName)
    }

    /// Selects the preferred macOS Apple Silicon (or universal) `.zip` release bundle asset.
    public var preferredMacOSZipAsset: GitHubReleaseAsset? {
        guard let preferredName = GitHubPublicParsers.selectPreferredMacOSZipName(from: assets.map(\.name)) else {
            return nil
        }
        return assets.first { $0.name == preferredName }
    }

    public var checksumAsset: GitHubReleaseAsset? {
        assets.first { $0.name.caseInsensitiveCompare("SHA256SUMS.txt") == .orderedSame }
    }
}

public enum AppUpdateStrategy: Sendable, Equatable {
    case releaseArchive(
        channel: UpdateChannel,
        displayTag: String,
        commit: String?,
        asset: GitHubReleaseAsset,
        checksumAsset: GitHubReleaseAsset?,
        expectedSHA256: String?
    )
    case sourceTarballBuild(
        commit: GitCommitInfo,
        tarballURL: URL,
        versionHint: String?
    )
    case upToDate(
        channel: UpdateChannel,
        currentVersion: String,
        latestVersion: String?,
        detail: String
    )
}

public struct UpdateCheckResult: Sendable, Equatable {
    public let channel: UpdateChannel
    public let currentVersion: String
    public let currentCommit: String?
    public let strategy: AppUpdateStrategy
    public let latestRelease: GitHubReleaseInfo?
    public let warningMessage: String?

    public init(
        channel: UpdateChannel,
        currentVersion: String,
        currentCommit: String?,
        strategy: AppUpdateStrategy,
        latestRelease: GitHubReleaseInfo? = nil,
        warningMessage: String? = nil
    ) {
        self.channel = channel
        self.currentVersion = currentVersion
        self.currentCommit = currentCommit
        self.strategy = strategy
        self.latestRelease = latestRelease
        self.warningMessage = warningMessage
    }

    public var hasUpdate: Bool {
        switch strategy {
        case .releaseArchive, .sourceTarballBuild: return true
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

    public static let idle = UpdateProgressSnapshot(phase: .idle, fractionCompleted: 0, message: "Ready to check")
}

public enum UpdateInstallOutcome: Sendable, Equatable {
    case relaunchScheduled(targetAppPath: String)
    case alreadyUpToDate(String)
}

public enum SkydiveUpdateError: Error, LocalizedError, Sendable, Equatable {
    case invalidRepositorySlug(String)
    case invalidTargetAppPath(String)
    case targetNotWritable(String)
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
        case .targetNotWritable(let path):
            return "Install directory is not writable: '\(path)'"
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
    func fetchNightlyManifest(repository: String, headers: [String: String]) async throws -> NightlyReleaseManifest?
    func fetchLatestHeadCommit(repository: String, headers: [String: String]) async throws -> GitCommitInfo?
    func fetchData(from url: URL, headers: [String: String]) async throws -> (Data, Int)
    func downloadFile(
        from url: URL,
        to destination: URL,
        headers: [String: String],
        onProgress: @escaping @Sendable (Int64, Int64?) -> Void
    ) async throws
}

public protocol UpdateShellCommandRunning: Sendable {
    func run(
        executable: String,
        arguments: [String],
        currentDirectory: URL?,
        environment: [String: String]?
    ) async throws -> ShellCommandResult
    func isSwiftToolchainAvailable() async -> Bool
    func spawnDetachedUpdaterScript(
        scriptPath: URL,
        updaterLabel: String,
        updaterPlistPath: URL?
    ) throws
}

public extension UpdateShellCommandRunning {
    func run(
        executable: String,
        arguments: [String],
        currentDirectory: URL?
    ) async throws -> ShellCommandResult {
        try await run(
            executable: executable,
            arguments: arguments,
            currentDirectory: currentDirectory,
            environment: nil
        )
    }
}

/// URLSession delegate that suppresses automatic redirects so `Location` headers can be inspected directly.
private final class NoRedirectDelegate: NSObject, URLSessionTaskDelegate, Sendable {
    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        completionHandler(nil)
    }
}

/// Zero-auth, rate-limit-resilient GitHub transport that checks public HTTPS web/CDN endpoints first
/// and falls back to `api.github.com` only when needed.
public struct LiveGitHubReleaseTransport: GitHubReleaseTransport {
    public typealias NoRedirectFetcher = @Sendable (URL, String, [String: String]) async throws -> (Int, String?)

    private let downloader: any ModelDownloadTransport
    private let noRedirectFetcher: NoRedirectFetcher

    public init(
        downloader: any ModelDownloadTransport = URLSessionModelDownloadTransport(timeoutSeconds: 180),
        noRedirectFetcher: NoRedirectFetcher? = nil
    ) {
        self.downloader = downloader
        self.noRedirectFetcher = noRedirectFetcher ?? Self.liveFetchNoRedirect
    }

    public func fetchLatestRelease(repository: String, headers: [String: String]) async throws -> GitHubReleaseInfo? {
        try GitHubPublicParsers.validateRepositorySlug(repository)
        let webHeaders = Self.publicWebHeaders(from: headers)

        var webError: Error?
        var latestRedirectTag: String?
        var redirectSucceeded = false
        if let latestWebURL = URL(string: "https://github.com/\(repository)/releases/latest") {
            do {
                let (status, location) = try await noRedirectFetcher(latestWebURL, "GET", webHeaders)
                if status == 404 {
                    return nil
                }
                if (300...399).contains(status), let location,
                   let redirectURL = URL(string: location, relativeTo: latestWebURL)?.absoluteURL
                {
                    redirectSucceeded = true
                    latestRedirectTag = GitHubPublicParsers.parseReleaseTag(fromRedirectURL: redirectURL)
                } else if !(200...299).contains(status) {
                    webError = SkydiveUpdateError.httpError(statusCode: status, url: latestWebURL.absoluteString)
                }
            } catch {
                webError = error
            }
        }

        // Cross-check GitHub's zero-auth releases.atom feed so stale `/releases/latest` pointers,
        // `/releases` redirects, or mid-upload releases never hide a newer complete stable SemVer release.
        var atomTags: [String] = []
        var atomSucceeded = false
        if let atomURL = URL(string: "https://github.com/\(repository)/releases.atom") {
            do {
                let (data, status) = try await downloader.fetchData(from: atomURL, headers: webHeaders)
                if (200...299).contains(status), let xml = String(data: data, encoding: .utf8) {
                    atomTags = GitHubPublicParsers.parseReleaseTags(fromAtomFeed: xml)
                    atomSucceeded = true
                } else if status != 404 && latestRedirectTag == nil && webError == nil {
                    webError = SkydiveUpdateError.httpError(statusCode: status, url: atomURL.absoluteString)
                }
            } catch {
                if webError == nil {
                    webError = error
                }
            }
        }

        let combinedTags = ([latestRedirectTag].compactMap { $0 }) + atomTags
        var candidates = GitHubPublicParsers.selectLatestStableSemVerTags(from: combinedTags)
        if let redirectTag = latestRedirectTag, !candidates.contains(redirectTag) {
            if let ver = SemanticVersion.parse(redirectTag), ver.prerelease.isEmpty {
                // Already represented under equivalent normalized version string.
            } else {
                candidates.append(redirectTag)
            }
        }

        for tag in candidates.prefix(5) {
            let isHigherThanRedirect: Bool = {
                guard let candidateVer = SemanticVersion.parse(tag) else { return false }
                guard let latestRedirectTag, let redirectVer = SemanticVersion.parse(latestRedirectTag) else {
                    return true
                }
                return candidateVer > redirectVer
            }()

            // When a candidate from releases.atom outranks `/releases/latest` (or redirect was absent),
            // verify via API (if available) that it is neither a draft nor a prerelease.
            if isHigherThanRedirect {
                let encodedTag = tag.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? tag
                if let tagAPIURL = URL(string: "https://api.github.com/repos/\(repository)/releases/tags/\(encodedTag)"),
                   let (data, status) = try? await downloader.fetchData(from: tagAPIURL, headers: headers),
                   (200...299).contains(status),
                   let decoded = try? JSONDecoder().decode(GitHubReleaseInfo.self, from: data)
                {
                    if decoded.isDraft || decoded.isPrerelease {
                        continue
                    }
                    if decoded.preferredMacOSZipAsset != nil {
                        return decoded
                    }
                    continue
                }
            }

            do {
                let resolved = try await resolveRelease(
                    repository: repository,
                    tag: tag,
                    apiHeaders: headers,
                    webHeaders: webHeaders
                )
                if resolved.preferredMacOSZipAsset != nil {
                    return resolved
                }
            } catch SkydiveUpdateError.releaseAssetMissing {
                continue
            } catch {
                if webError == nil {
                    webError = error
                }
            }
        }

        // Fallback to REST API list (`/releases?per_page=20`) selecting highest complete stable SemVer release.
        if let listAPIURL = URL(string: "https://api.github.com/repos/\(repository)/releases?per_page=20") {
            do {
                let (data, status) = try await downloader.fetchData(from: listAPIURL, headers: headers)
                if status == 404 {
                    return nil
                }
                if (200...299).contains(status),
                   let releases = try? JSONDecoder().decode([GitHubReleaseInfo].self, from: data)
                {
                    let eligible = releases.filter { !$0.isDraft && !$0.isPrerelease && $0.preferredMacOSZipAsset != nil }
                    if let best = eligible.max(by: { lhs, rhs in
                        switch (lhs.parsedVersion, rhs.parsedVersion) {
                        case (let l?, let r?): return l < r
                        case (nil, _?): return true
                        case (_?, nil): return false
                        case (nil, nil): return false
                        }
                    }) {
                        return best
                    }
                    return nil
                }
            } catch {
                if webError == nil {
                    webError = error
                }
            }
        }

        // Final fallback to REST API `/releases/latest`.
        guard let apiURL = URL(string: "https://api.github.com/repos/\(repository)/releases/latest") else {
            throw SkydiveUpdateError.invalidRepositorySlug(repository)
        }
        do {
            let (data, status) = try await downloader.fetchData(from: apiURL, headers: headers)
            if status == 404 {
                return nil
            }
            guard (200...299).contains(status) else {
                throw SkydiveUpdateError.httpError(statusCode: status, url: apiURL.absoluteString)
            }
            return try JSONDecoder().decode(GitHubReleaseInfo.self, from: data)
        } catch {
            // If both web endpoints succeeded and confirmed zero published stable releases, return nil.
            if redirectSucceeded && latestRedirectTag == nil && atomSucceeded && candidates.isEmpty {
                return nil
            }
            if let webError {
                throw webError
            }
            throw error
        }
    }

    public func fetchNightlyManifest(repository: String, headers: [String: String]) async throws -> NightlyReleaseManifest? {
        try GitHubPublicParsers.validateRepositorySlug(repository)
        let webHeaders = Self.publicWebHeaders(from: headers)

        if let manifestURL = URL(string: "https://github.com/\(repository)/releases/download/nightly/nightly.json") {
            let (data, status) = try await downloader.fetchData(from: manifestURL, headers: webHeaders)
            if (200...299).contains(status),
               let manifest = try? JSONDecoder().decode(NightlyReleaseManifest.self, from: data)
            {
                return manifest
            }
            if status != 404 && !(200...299).contains(status) {
                // Non-404 on CDN: fall through to API fallback.
            }
        }

        // Optional fallback to GitHub API for `nightly` prerelease metadata; tolerate 404/403 so HEAD Atom can proceed.
        guard let apiURL = URL(string: "https://api.github.com/repos/\(repository)/releases/tags/nightly") else {
            return nil
        }
        guard let (data, status) = try? await downloader.fetchData(from: apiURL, headers: headers),
              (200...299).contains(status),
              let rel = try? JSONDecoder().decode(GitHubReleaseInfo.self, from: data),
              let asset = rel.preferredMacOSZipAsset
        else {
            return nil
        }
        let extractedCommit = GitCommitMatcher.normalize(rel.targetCommitish)
            ?? GitHubPublicParsers.extractCommitSHA(fromText: rel.body)
            ?? GitHubPublicParsers.extractCommitSHA(fromText: rel.name)
            ?? ""
        guard let shortCommit = GitCommitMatcher.normalize(extractedCommit).map({ String($0.prefix(7)) }) else {
            return nil
        }
        return NightlyReleaseManifest(
            tag: rel.tagName,
            version: SemanticVersion.parse(rel.name)?.description ?? SkydiveBuildInfo.defaultVersion,
            commit: shortCommit,
            fullCommit: GitCommitMatcher.normalize(extractedCommit),
            publishedAt: rel.publishedAt,
            assetName: asset.name,
            sha256: nil
        )
    }

    public func fetchLatestHeadCommit(repository: String, headers: [String: String]) async throws -> GitCommitInfo? {
        try GitHubPublicParsers.validateRepositorySlug(repository)
        let webHeaders = Self.publicWebHeaders(from: headers)

        var atomError: Error?
        if let atomURL = URL(string: "https://github.com/\(repository)/commits.atom") {
            do {
                let (data, status) = try await downloader.fetchData(from: atomURL, headers: webHeaders)
                if status == 404 {
                    return nil
                }
                if (200...299).contains(status),
                   let xml = String(data: data, encoding: .utf8),
                   let info = GitHubPublicParsers.parseLatestCommit(fromAtomFeed: xml)
                {
                    return info
                }
                atomError = SkydiveUpdateError.httpError(statusCode: status, url: atomURL.absoluteString)
            } catch {
                atomError = error
            }
        }

        // Fallback to REST API.
        guard let apiURL = URL(string: "https://api.github.com/repos/\(repository)/commits/HEAD") else {
            throw SkydiveUpdateError.invalidRepositorySlug(repository)
        }
        do {
            let (data, status) = try await downloader.fetchData(from: apiURL, headers: headers)
            if status == 404 {
                return nil
            }
            guard (200...299).contains(status) else {
                throw SkydiveUpdateError.httpError(statusCode: status, url: apiURL.absoluteString)
            }
            struct APICommit: Decodable {
                struct Inner: Decodable {
                    struct Author: Decodable { let date: String? }
                    let message: String?
                    let committer: Author?
                }
                let sha: String
                let commit: Inner?
            }
            let decoded = try JSONDecoder().decode(APICommit.self, from: data)
            let headline = decoded.commit?.message?.split(whereSeparator: \.isNewline).first.map(String.init)
            return GitCommitInfo(sha: decoded.sha, message: headline, date: decoded.commit?.committer?.date)
        } catch {
            if let atomError {
                throw atomError
            }
            throw error
        }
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

    private func resolveRelease(
        repository: String,
        tag: String,
        apiHeaders: [String: String],
        webHeaders: [String: String]
    ) async throws -> GitHubReleaseInfo {
        let encodedTag = tag.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? tag
        let baseDownload = "https://github.com/\(repository)/releases/download/\(encodedTag)"
        let htmlURL = URL(string: "https://github.com/\(repository)/releases/tag/\(encodedTag)")!

        // Primary (zero rate limit): read SHA256SUMS.txt from the public release CDN.
        if let sumsURL = URL(string: "\(baseDownload)/SHA256SUMS.txt"),
           let (sumData, sumStatus) = try? await downloader.fetchData(from: sumsURL, headers: webHeaders),
           (200...299).contains(sumStatus),
           let sumText = String(data: sumData, encoding: .utf8)
        {
            let parsed = SHA256ChecksumVerifier.parseSHA256Sums(sumText)
            if let zipName = GitHubPublicParsers.selectPreferredMacOSZipName(from: Array(parsed.keys)),
               let zipURL = URL(string: "\(baseDownload)/\(zipName.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? zipName)")
            {
                let zipAsset = GitHubReleaseAsset(
                    name: zipName,
                    browserDownloadURL: zipURL,
                    size: 0,
                    contentType: "application/zip",
                    sha256: parsed[zipName]
                )
                let sumsAsset = GitHubReleaseAsset(
                    name: "SHA256SUMS.txt",
                    browserDownloadURL: sumsURL,
                    size: Int64(sumData.count),
                    contentType: "text/plain"
                )
                return GitHubReleaseInfo(
                    tagName: tag,
                    name: "Skydive \(tag)",
                    body: "",
                    htmlURL: htmlURL,
                    publishedAt: nil,
                    isDraft: false,
                    isPrerelease: false,
                    assets: [zipAsset, sumsAsset]
                )
            }
        }

        // Secondary: REST API for this specific tag (handles releases without SHA256SUMS.txt).
        if let tagAPIURL = URL(string: "https://api.github.com/repos/\(repository)/releases/tags/\(encodedTag)"),
           let (data, status) = try? await downloader.fetchData(from: tagAPIURL, headers: apiHeaders),
           (200...299).contains(status),
           let decoded = try? JSONDecoder().decode(GitHubReleaseInfo.self, from: data)
        {
            return decoded
        }

        // Tertiary (handles API 403 rate limit when SHA256SUMS.txt is absent): verify canonical zip exists via HEAD.
        let canonicalZipName = "Skydive-\(tag)-macos-arm64.zip"
        let encodedZip = canonicalZipName.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? canonicalZipName
        if let zipURL = URL(string: "\(baseDownload)/\(encodedZip)"),
           let (status, _) = try? await noRedirectFetcher(zipURL, "HEAD", webHeaders),
           (200...399).contains(status)
        {
            return GitHubReleaseInfo(
                tagName: tag,
                name: "Skydive \(tag)",
                body: "",
                htmlURL: htmlURL,
                publishedAt: nil,
                isDraft: false,
                isPrerelease: false,
                assets: [
                    GitHubReleaseAsset(
                        name: canonicalZipName,
                        browserDownloadURL: zipURL,
                        size: 0,
                        contentType: "application/zip"
                    ),
                ]
            )
        }

        throw SkydiveUpdateError.releaseAssetMissing(tag)
    }

    private static func liveFetchNoRedirect(url: URL, method: String, headers: [String: String]) async throws -> (Int, String?) {
        var req = URLRequest(url: url)
        req.httpMethod = method
        req.timeoutInterval = 30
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

        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 30
        config.timeoutIntervalForResource = 60
        let delegate = NoRedirectDelegate()
        let session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
        defer { session.invalidateAndCancel() }

        let (_, response) = try await session.data(for: req)
        guard let http = response as? HTTPURLResponse else {
            throw SkydiveUpdateError.httpError(statusCode: 0, url: url.absoluteString)
        }
        return (http.statusCode, http.value(forHTTPHeaderField: "Location"))
    }

    private static func publicWebHeaders(from headers: [String: String]) -> [String: String] {
        var out: [String: String] = [:]
        if let ua = headers["User-Agent"], !ua.isEmpty {
            out["User-Agent"] = ua
        } else {
            out["User-Agent"] = "Skydive"
        }
        return out
    }
}

private final class DataBox: @unchecked Sendable {
    var data = Data()
}

public struct LiveUpdateShellCommandRunner: UpdateShellCommandRunning {
    public init() {}

    public func run(
        executable: String,
        arguments: [String],
        currentDirectory: URL?,
        environment: [String: String]? = nil
    ) async throws -> ShellCommandResult {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                let process = Process()
                process.executableURL = URL(fileURLWithPath: executable)
                process.arguments = arguments
                process.currentDirectoryURL = currentDirectory

                var mergedEnv = ProcessInfo.processInfo.environment
                let defaultPrefix = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
                if let existingPath = mergedEnv["PATH"], !existingPath.isEmpty {
                    mergedEnv["PATH"] = "\(defaultPrefix):\(existingPath)"
                } else {
                    mergedEnv["PATH"] = defaultPrefix
                }
                if let environment {
                    for (k, v) in environment {
                        mergedEnv[k] = v
                    }
                }
                process.environment = mergedEnv

                let outPipe = Pipe()
                let errPipe = Pipe()
                process.standardOutput = outPipe
                process.standardError = errPipe

                do {
                    try process.run()
                } catch {
                    continuation.resume(throwing: error)
                    return
                }

                // Drain stdout and stderr concurrently to avoid pipe buffer deadlocks (>64 KB).
                let outBox = DataBox()
                let errBox = DataBox()
                let group = DispatchGroup()

                group.enter()
                DispatchQueue.global(qos: .userInitiated).async {
                    outBox.data = outPipe.fileHandleForReading.readDataToEndOfFile()
                    group.leave()
                }

                group.enter()
                DispatchQueue.global(qos: .userInitiated).async {
                    errBox.data = errPipe.fileHandleForReading.readDataToEndOfFile()
                    group.leave()
                }

                group.wait()
                process.waitUntilExit()

                continuation.resume(returning: ShellCommandResult(
                    exitCode: process.terminationStatus,
                    stdout: String(data: outBox.data, encoding: .utf8) ?? "",
                    stderr: String(data: errBox.data, encoding: .utf8) ?? ""
                ))
            }
        }
    }

    public func isSwiftToolchainAvailable() async -> Bool {
        // Use `xcode-select -p` instead of invoking `swift`/`git` directly so macOS
        // never triggers the modal "Install Command Line Developer Tools" GUI dialog.
        guard let res = try? await run(
            executable: "/usr/bin/xcode-select",
            arguments: ["-p"],
            currentDirectory: nil,
            environment: nil
        ), res.exitCode == 0 else {
            return false
        }
        let devDir = res.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !devDir.isEmpty else { return false }
        let fm = FileManager.default
        let devSwift = URL(fileURLWithPath: devDir).appendingPathComponent("usr/bin/swift").path
        return fm.isExecutableFile(atPath: devSwift) || fm.isExecutableFile(atPath: "/usr/bin/swift")
    }

    public func spawnDetachedUpdaterScript(
        scriptPath: URL,
        updaterLabel: String,
        updaterPlistPath: URL?
    ) throws {
        let fm = FileManager.default
        let logDir = fm.homeDirectoryForCurrentUser.appendingPathComponent(".skydive/logs", isDirectory: true)
        try? fm.createDirectory(at: logDir, withIntermediateDirectories: true)
        let logFile = logDir.appendingPathComponent("updater.log")

        // Primary: spawn via a transient launchd agent with AbandonProcessGroup=true so it
        // survives NSApplication.shared.terminate(nil) even when Skydive.app is managed by launchd.
        if let updaterPlistPath {
            let plistDict: [String: Any] = [
                "Label": updaterLabel,
                "ProgramArguments": ["/bin/bash", scriptPath.path],
                "RunAtLoad": true,
                "AbandonProcessGroup": true,
                "StandardOutPath": logFile.path,
                "StandardErrorPath": logFile.path,
            ]
            if let plistData = try? PropertyListSerialization.data(fromPropertyList: plistDict, format: .xml, options: 0),
               (try? plistData.write(to: updaterPlistPath, options: .atomic)) != nil
            {
                let launchctl = Process()
                launchctl.executableURL = URL(fileURLWithPath: "/bin/launchctl")
                launchctl.arguments = ["bootstrap", "gui/\(getuid())", updaterPlistPath.path]
                launchctl.standardInput = FileHandle.nullDevice
                launchctl.standardOutput = FileHandle.nullDevice
                launchctl.standardError = FileHandle.nullDevice
                do {
                    try launchctl.run()
                    launchctl.waitUntilExit()
                    if launchctl.terminationStatus == 0 {
                        return
                    }
                } catch {
                    // Fall through to setsid fallback.
                }
            }
        }

        // Fallback for non-Aqua / headless sessions.
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/perl")
        process.arguments = ["-MPOSIX", "-e", "POSIX::setsid(); exec @ARGV", "--", "/bin/bash", scriptPath.path]
        process.standardInput = FileHandle.nullDevice
        if fm.fileExists(atPath: logFile.path) || fm.createFile(atPath: logFile.path, contents: nil),
           let logHandle = try? FileHandle(forWritingTo: logFile)
        {
            _ = try? logHandle.seekToEnd()
            process.standardOutput = logHandle
            process.standardError = logHandle
        } else {
            process.standardOutput = FileHandle.nullDevice
            process.standardError = FileHandle.nullDevice
        }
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

    private static func isSafeCleanupWorkDir(_ path: String) -> Bool {
        let standardized = URL(fileURLWithPath: path).standardizedFileURL.path
        let tempStd = FileManager.default.temporaryDirectory.standardizedFileURL.path
        let homeStd = FileManager.default.homeDirectoryForCurrentUser.standardizedFileURL.path
        let forbidden: Set<String> = ["/", "/tmp", "/private/tmp", "/Applications", "/System", "/usr", "/Users", "/Library", homeStd]
        guard !forbidden.contains(standardized), standardized.hasPrefix("/") else {
            return false
        }
        return standardized.hasPrefix(tempStd) || standardized.contains("skydive-update-")
    }

    /// Generates a safe bash script that waits for `parentPID`, signs `stagedAppPath` persistently
    /// before swapping when ad-hoc signed, atomically swaps `stagedAppPath` into `targetAppPath`
    /// with rollback on failure, resets stale Accessibility TCC only when the designated requirement
    /// changed, refreshes `~/.local/bin/skydive` when already linked, cleans up temp artifacts,
    /// relaunches the app, and removes its own transient LaunchAgent.
    public static func buildSwapAndRelaunchScript(
        stagedAppPath: String,
        targetAppPath: String,
        parentPID: Int32,
        bundleIdentifier: String = SkydiveBuildInfo.defaultBundleIdentifier,
        cleanupWorkDirPath: String? = nil,
        repoEnsureIdentityScript: String? = nil,
        launchAgentLabel: String = SkydiveBuildInfo.defaultBundleIdentifier,
        updaterLaunchAgentLabel: String? = nil,
        updaterPlistPath: String? = nil
    ) throws -> String {
        try validateTargetAppPath(targetAppPath)
        let qStaged = shellSingleQuote(stagedAppPath)
        let qTarget = shellSingleQuote(targetAppPath)
        let qBundleID = shellSingleQuote(bundleIdentifier)
        let qLabel = shellSingleQuote(launchAgentLabel)
        let qRepoEnsure = repoEnsureIdentityScript.map(shellSingleQuote) ?? "''"
        let safeCleanup = cleanupWorkDirPath.flatMap { isSafeCleanupWorkDir($0) ? $0 : nil }
        let qCleanup = safeCleanup.map(shellSingleQuote) ?? "''"
        let qUpdaterLabel = updaterLaunchAgentLabel.map(shellSingleQuote) ?? "''"
        let qUpdaterPlist = updaterPlistPath.map(shellSingleQuote) ?? "''"

        let lines: [String] = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "LOG_DIR=\"${HOME}/.skydive/logs\"",
            "mkdir -p \"$LOG_DIR\"",
            "exec >> \"${LOG_DIR}/updater.log\" 2>&1",
            "echo \"=== [$(date -u +%FT%TZ)] Skydive updater starting ===\"",
            "TARGET_APP=\(qTarget)",
            "STAGED_APP=\(qStaged)",
            "BUNDLE_ID=\(qBundleID)",
            "CLEANUP_DIR=\(qCleanup)",
            "PARENT_PID=\(parentPID)",
            "LAUNCH_LABEL=\(qLabel)",
            "REPO_ENSURE_SCRIPT=\(qRepoEnsure)",
            "UPDATER_LABEL=\(qUpdaterLabel)",
            "UPDATER_PLIST=\(qUpdaterPlist)",
            "cleanup_self() {",
            "  if [[ -n \"$CLEANUP_DIR\" && -d \"$CLEANUP_DIR\" ]]; then",
            "    rm -rf \"$CLEANUP_DIR\" 2>/dev/null || true",
            "  fi",
            "  if [[ -n \"$UPDATER_PLIST\" ]]; then",
            "    rm -f \"$UPDATER_PLIST\" 2>/dev/null || true",
            "  fi",
            "  rm -f \"$0\" 2>/dev/null || true",
            "  if [[ -n \"$UPDATER_LABEL\" ]]; then",
            "    launchctl bootout \"gui/$(id -u)/${UPDATER_LABEL}\" 2>/dev/null || true",
            "  fi",
            "}",
            "trap cleanup_self EXIT",
            "for _ in $(seq 1 60); do",
            "  if ! kill -0 \"$PARENT_PID\" 2>/dev/null; then break; fi",
            "  sleep 0.25",
            "done",
            "if [[ ! -x \"$STAGED_APP/Contents/MacOS/skydive-app\" ]]; then",
            "  echo \"Staged app binary missing: $STAGED_APP\" >&2",
            "  exit 1",
            "fi",
            "UID_NUM=\"$(id -u)\"",
            "LA_PLIST=\"${HOME}/Library/LaunchAgents/${LAUNCH_LABEL}.plist\"",
            "MANAGED_BY_LAUNCHD=0",
            "if [[ -f \"$LA_PLIST\" ]] && grep -q \"$TARGET_APP\" \"$LA_PLIST\" 2>/dev/null && launchctl print \"gui/${UID_NUM}/${LAUNCH_LABEL}\" >/dev/null 2>&1; then",
            "  MANAGED_BY_LAUNCHD=1",
            "fi",
            "if [[ \"$MANAGED_BY_LAUNCHD\" == \"0\" ]]; then",
            "  TARGET_BIN=\"${TARGET_APP}/Contents/MacOS/skydive-app\"",
            "  for _ in $(seq 1 20); do",
            "    STALE_PIDS=\"$(ps -ax -o pid=,args= 2>/dev/null | awk -v bin=\"$TARGET_BIN\" '{ pid=$1; sub(/^[[:space:]]*[0-9]+[[:space:]]+/, \"\"); if ($0 == bin || index($0, bin \" \") == 1) print pid }' || true)\"",
            "    if [[ -z \"$STALE_PIDS\" ]]; then break; fi",
            "    for spid in $STALE_PIDS; do",
            "      if [[ \"$spid\" != \"$$\" ]]; then kill -TERM \"$spid\" 2>/dev/null || true; fi",
            "    done",
            "    sleep 0.25",
            "  done",
            "fi",
            "OLD_DESIGNATED_REQ=\"\"",
            "if [[ -d \"$TARGET_APP\" ]]; then",
            "  OLD_DESIGNATED_REQ=\"$(codesign -dr - \"$TARGET_APP\" 2>&1 | sed -n 's/^.*designated => //p' | head -n 1 || true)\"",
            "fi",
            "xattr -dr com.apple.quarantine \"$STAGED_APP\" 2>/dev/null || true",
            "CODESIGN_INFO=\"$(codesign -dvvv \"$STAGED_APP\" 2>&1 || true)\"",
            "if echo \"$CODESIGN_INFO\" | grep -Eq 'Signature=adhoc|TeamIdentifier=not set'; then",
            "  ENSURE_SCRIPT=\"$STAGED_APP/Contents/Resources/ensure_codesign_identity.sh\"",
            "  if [[ ! -x \"$ENSURE_SCRIPT\" && -n \"$REPO_ENSURE_SCRIPT\" && -x \"$REPO_ENSURE_SCRIPT\" ]]; then",
            "    ENSURE_SCRIPT=\"$REPO_ENSURE_SCRIPT\"",
            "  fi",
            "  if [[ -x \"$ENSURE_SCRIPT\" ]]; then",
            "    CERT_SHA1=\"$(\"$ENSURE_SCRIPT\" || true)\"",
            "    if [[ -n \"$CERT_SHA1\" ]]; then",
            "      DESIGNATED_REQ=\"designated => identifier \\\"${BUNDLE_ID}\\\" and certificate leaf = H\\\"${CERT_SHA1}\\\"\"",
            "      if [[ -x \"$STAGED_APP/Contents/Helpers/qwen3_metal_single_encoder\" ]]; then",
            "        codesign --force --sign \"$CERT_SHA1\" \"$STAGED_APP/Contents/Helpers/qwen3_metal_single_encoder\" 2>/dev/null || true",
            "      fi",
            "      if [[ -x \"$STAGED_APP/Contents/MacOS/skydive\" ]]; then",
            "        codesign --force --sign \"$CERT_SHA1\" \"$STAGED_APP/Contents/MacOS/skydive\" 2>/dev/null || true",
            "      fi",
            "      if codesign --force --deep --sign \"$CERT_SHA1\" --identifier \"$BUNDLE_ID\" --requirements \"=${DESIGNATED_REQ}\" \"$STAGED_APP\"; then",
            "        if codesign --verify --deep --strict \"$STAGED_APP\"; then",
            "          echo \"Applied persistent local code signing identity (${CERT_SHA1}) to staged app\"",
            "        else",
            "          echo \"Warning: codesign verification failed after persistent signing; continuing with relaunch\" >&2",
            "        fi",
            "      else",
            "        echo \"Warning: persistent local signing failed; continuing with staged signature\" >&2",
            "      fi",
            "    fi",
            "  fi",
            "fi",
            "BACKUP_APP=\"${TARGET_APP}.bak.$$\"",
            "mkdir -p \"$(dirname \"$TARGET_APP\")\"",
            "if [[ -e \"$TARGET_APP\" ]]; then",
            "  mv \"$TARGET_APP\" \"$BACKUP_APP\"",
            "fi",
            "if ! mv \"$STAGED_APP\" \"$TARGET_APP\"; then",
            "  echo \"Failed to move staged app into place; rolling back\" >&2",
            "  if [[ -e \"$BACKUP_APP\" ]]; then mv \"$BACKUP_APP\" \"$TARGET_APP\"; fi",
            "  exit 1",
            "fi",
            "rm -rf \"$BACKUP_APP\"",
            "NEW_DESIGNATED_REQ=\"$(codesign -dr - \"$TARGET_APP\" 2>&1 | sed -n 's/^.*designated => //p' | head -n 1 || true)\"",
            "if [[ -n \"$OLD_DESIGNATED_REQ\" && -n \"$NEW_DESIGNATED_REQ\" && \"$OLD_DESIGNATED_REQ\" != \"$NEW_DESIGNATED_REQ\" ]]; then",
            "  echo \"Code signing designated requirement changed; resetting stale Accessibility TCC entry for ${BUNDLE_ID}\"",
            "  /usr/bin/tccutil reset Accessibility \"$BUNDLE_ID\" || true",
            "fi",
            "CLI_LINK=\"${HOME}/.local/bin/skydive\"",
            "if [[ -L \"$CLI_LINK\" && -x \"$TARGET_APP/Contents/MacOS/skydive\" ]]; then",
            "  CUR_DEST=\"$(readlink \"$CLI_LINK\" || true)\"",
            "  if echo \"$CUR_DEST\" | grep -q 'Skydive.app/'; then",
            "    ln -sf \"$TARGET_APP/Contents/MacOS/skydive\" \"$CLI_LINK\"",
            "  fi",
            "fi",
            "if [[ \"$MANAGED_BY_LAUNCHD\" == \"1\" ]]; then",
            "  launchctl kickstart -k \"gui/${UID_NUM}/${LAUNCH_LABEL}\" || open \"$TARGET_APP\"",
            "else",
            "  open \"$TARGET_APP\"",
            "fi",
            "echo \"=== [$(date -u +%FT%TZ)] Skydive updater finished ===\"",
        ]

        return lines.joined(separator: "\n") + "\n"
    }

    /// Generates a safe detached bash script that waits for `parentPID`, clones `targetAppPath` to a
    /// sibling directory (fresh Mach-O inode to avoid kernel vnode `OS_REASON_CODESIGNING` cache hits),
    /// applies the persistent local signing identity, verifies the signature, atomically swaps it
    /// into place with rollback on failure, optionally resets stale Accessibility TCC, and relaunches.
    public static func buildInPlaceResignAndResetScript(
        targetAppPath: String,
        parentPID: Int32,
        bundleIdentifier: String = SkydiveBuildInfo.defaultBundleIdentifier,
        resetTCC: Bool = true,
        repoEnsureIdentityScript: String? = nil,
        launchAgentLabel: String = SkydiveBuildInfo.defaultBundleIdentifier,
        updaterLaunchAgentLabel: String? = nil,
        updaterPlistPath: String? = nil
    ) throws -> String {
        try validateTargetAppPath(targetAppPath)
        let qTarget = shellSingleQuote(targetAppPath)
        let qBundleID = shellSingleQuote(bundleIdentifier)
        let qLabel = shellSingleQuote(launchAgentLabel)
        let qRepoEnsure = repoEnsureIdentityScript.map(shellSingleQuote) ?? "''"
        let qUpdaterLabel = updaterLaunchAgentLabel.map(shellSingleQuote) ?? "''"
        let qUpdaterPlist = updaterPlistPath.map(shellSingleQuote) ?? "''"

        let lines: [String] = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "LOG_DIR=\"${HOME}/.skydive/logs\"",
            "mkdir -p \"$LOG_DIR\"",
            "exec >> \"${LOG_DIR}/updater.log\" 2>&1",
            "echo \"=== [$(date -u +%FT%TZ)] Skydive permission repair starting ===\"",
            "TARGET_APP=\(qTarget)",
            "BUNDLE_ID=\(qBundleID)",
            "PARENT_PID=\(parentPID)",
            "RESET_TCC=\(resetTCC ? "1" : "0")",
            "LAUNCH_LABEL=\(qLabel)",
            "REPO_ENSURE_SCRIPT=\(qRepoEnsure)",
            "UPDATER_LABEL=\(qUpdaterLabel)",
            "UPDATER_PLIST=\(qUpdaterPlist)",
            "RESIGN_STAGE=\"${TARGET_APP}.resign.$$\"",
            "cleanup_self() {",
            "  if [[ -d \"$RESIGN_STAGE\" ]]; then",
            "    rm -rf \"$RESIGN_STAGE\" 2>/dev/null || true",
            "  fi",
            "  if [[ -n \"$UPDATER_PLIST\" ]]; then",
            "    rm -f \"$UPDATER_PLIST\" 2>/dev/null || true",
            "  fi",
            "  rm -f \"$0\" 2>/dev/null || true",
            "  if [[ -n \"$UPDATER_LABEL\" ]]; then",
            "    launchctl bootout \"gui/$(id -u)/${UPDATER_LABEL}\" 2>/dev/null || true",
            "  fi",
            "}",
            "trap cleanup_self EXIT",
            "for _ in $(seq 1 60); do",
            "  if ! kill -0 \"$PARENT_PID\" 2>/dev/null; then break; fi",
            "  sleep 0.25",
            "done",
            "if [[ ! -x \"$TARGET_APP/Contents/MacOS/skydive-app\" ]]; then",
            "  echo \"Target app binary missing: $TARGET_APP\" >&2",
            "  exit 1",
            "fi",
            "ENSURE_SCRIPT=\"$TARGET_APP/Contents/Resources/ensure_codesign_identity.sh\"",
            "if [[ ! -x \"$ENSURE_SCRIPT\" && -n \"$REPO_ENSURE_SCRIPT\" && -x \"$REPO_ENSURE_SCRIPT\" ]]; then",
            "  ENSURE_SCRIPT=\"$REPO_ENSURE_SCRIPT\"",
            "fi",
            "RESIGNED=0",
            "if [[ -x \"$ENSURE_SCRIPT\" ]]; then",
            "  CERT_SHA1=\"$(\"$ENSURE_SCRIPT\" || true)\"",
            "  if [[ -n \"$CERT_SHA1\" ]]; then",
            "    rm -rf \"$RESIGN_STAGE\"",
            "    ditto \"$TARGET_APP\" \"$RESIGN_STAGE\"",
            "    xattr -dr com.apple.quarantine \"$RESIGN_STAGE\" 2>/dev/null || true",
            "    DESIGNATED_REQ=\"designated => identifier \\\"${BUNDLE_ID}\\\" and certificate leaf = H\\\"${CERT_SHA1}\\\"\"",
            "    if [[ -x \"$RESIGN_STAGE/Contents/Helpers/qwen3_metal_single_encoder\" ]]; then",
            "      codesign --force --sign \"$CERT_SHA1\" \"$RESIGN_STAGE/Contents/Helpers/qwen3_metal_single_encoder\" 2>/dev/null || true",
            "    fi",
            "    if [[ -x \"$RESIGN_STAGE/Contents/MacOS/skydive\" ]]; then",
            "      codesign --force --sign \"$CERT_SHA1\" \"$RESIGN_STAGE/Contents/MacOS/skydive\" 2>/dev/null || true",
            "    fi",
            "    if codesign --force --deep --sign \"$CERT_SHA1\" --identifier \"$BUNDLE_ID\" --requirements \"=${DESIGNATED_REQ}\" \"$RESIGN_STAGE\" && codesign --verify --deep --strict \"$RESIGN_STAGE\"; then",
            "      BACKUP_APP=\"${TARGET_APP}.bak.$$\"",
            "      mv \"$TARGET_APP\" \"$BACKUP_APP\"",
            "      if mv \"$RESIGN_STAGE\" \"$TARGET_APP\"; then",
            "        rm -rf \"$BACKUP_APP\"",
            "        RESIGNED=1",
            "        echo \"Re-signed app persistently (${CERT_SHA1}) via sibling swap\"",
            "      else",
            "        echo \"Failed to swap re-signed app into place; rolling back\" >&2",
            "        mv \"$BACKUP_APP\" \"$TARGET_APP\" || true",
            "      fi",
            "    else",
            "      echo \"Persistent signing or verification failed; leaving existing app untouched\" >&2",
            "      rm -rf \"$RESIGN_STAGE\"",
            "    fi",
            "  else",
            "    echo \"Could not obtain persistent signing identity SHA-1\" >&2",
            "  fi",
            "else",
            "  echo \"ensure_codesign_identity.sh not found\" >&2",
            "fi",
            "if [[ \"$RESET_TCC\" == \"1\" ]]; then",
            "  echo \"Resetting Accessibility TCC entry for ${BUNDLE_ID} (resigned=${RESIGNED})\"",
            "  /usr/bin/tccutil reset Accessibility \"$BUNDLE_ID\" || true",
            "fi",
            "if [[ \"$MANAGED_BY_LAUNCHD\" == \"1\" ]]; then",
            "  launchctl kickstart -k \"gui/${UID_NUM}/${LAUNCH_LABEL}\" || open \"$TARGET_APP\"",
            "else",
            "  open \"$TARGET_APP\"",
            "fi",
            "echo \"=== [$(date -u +%FT%TZ)] Skydive permission repair finished ===\"",
        ]

        return lines.joined(separator: "\n") + "\n"
    }
}

/// Canonical zero-auth GitHub self-updater supporting `Releases` and `Head (Nightly)` channels.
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
        channel: UpdateChannel = UpdateChannel.resolveCurrent(),
        forceReinstall: Bool = false
    ) async throws -> UpdateCheckResult {
        try GitHubPublicParsers.validateRepositorySlug(buildInfo.gitHubRepository)
        let apiHeaders = gitHubAPIHeaders()

        switch channel {
        case .releases:
            let rel = try await transport.fetchLatestRelease(
                repository: buildInfo.gitHubRepository,
                headers: apiHeaders
            )
            guard let rel, !rel.isDraft else {
                return UpdateCheckResult(
                    channel: .releases,
                    currentVersion: buildInfo.version,
                    currentCommit: buildInfo.gitCommit,
                    strategy: .upToDate(
                        channel: .releases,
                        currentVersion: buildInfo.version,
                        latestVersion: nil,
                        detail: "No published releases found on GitHub."
                    )
                )
            }
            guard let asset = rel.preferredMacOSZipAsset else {
                throw SkydiveUpdateError.releaseAssetMissing(rel.tagName)
            }
            let currentSemVer = SemanticVersion.parse(buildInfo.version)
            let isSwitchingFromHead = buildInfo.updateChannel == .head
            let shouldInstallRelease: Bool = {
                if forceReinstall || isSwitchingFromHead { return true }
                guard let relVer = rel.parsedVersion else { return false }
                guard let curVer = currentSemVer else { return true }
                return relVer > curVer
            }()
            if shouldInstallRelease {
                return UpdateCheckResult(
                    channel: .releases,
                    currentVersion: buildInfo.version,
                    currentCommit: buildInfo.gitCommit,
                    strategy: .releaseArchive(
                        channel: .releases,
                        displayTag: rel.tagName,
                        commit: nil,
                        asset: asset,
                        checksumAsset: rel.checksumAsset,
                        expectedSHA256: asset.sha256
                    ),
                    latestRelease: rel
                )
            }
            return UpdateCheckResult(
                channel: .releases,
                currentVersion: buildInfo.version,
                currentCommit: buildInfo.gitCommit,
                strategy: .upToDate(
                    channel: .releases,
                    currentVersion: buildInfo.version,
                    latestVersion: rel.tagName,
                    detail: "Up to date (\(buildInfo.displayVersion))"
                ),
                latestRelease: rel
            )

        case .head:
            var nightlyManifest: NightlyReleaseManifest?
            var headCommit: GitCommitInfo?
            var nightlyError: Error?
            var headError: Error?

            do {
                nightlyManifest = try await transport.fetchNightlyManifest(
                    repository: buildInfo.gitHubRepository,
                    headers: apiHeaders
                )
            } catch {
                nightlyError = error
            }

            do {
                headCommit = try await transport.fetchLatestHeadCommit(
                    repository: buildInfo.gitHubRepository,
                    headers: apiHeaders
                )
            } catch {
                headError = error
            }

            if nightlyManifest == nil && headCommit == nil {
                if let headError { throw headError }
                if let nightlyError { throw nightlyError }
                throw SkydiveUpdateError.noUpdateSourceAvailable("Could not resolve Head (Nightly) from GitHub.")
            }

            let nightlyMatchesHead = nightlyManifest.map { manifest in
                guard let headCommit else { return true }
                return GitCommitMatcher.matches(manifest.fullCommit ?? manifest.commit, headCommit.sha)
            } ?? false

            if let manifest = nightlyManifest, nightlyMatchesHead {
                if !forceReinstall && GitCommitMatcher.matches(buildInfo.gitCommit, manifest.fullCommit ?? manifest.commit) {
                    return UpdateCheckResult(
                        channel: .head,
                        currentVersion: buildInfo.version,
                        currentCommit: buildInfo.gitCommit,
                        strategy: .upToDate(
                            channel: .head,
                            currentVersion: buildInfo.version,
                            latestVersion: manifest.commit,
                            detail: "Up to date (Head \(manifest.commit))"
                        )
                    )
                }
                if !forceReinstall {
                    let isAhead = await isLocalBuildAheadOfRemoteHead(
                        remoteSHA: manifest.fullCommit ?? manifest.commit,
                        remoteVersionHint: manifest.version
                    )
                    if isAhead {
                        return UpdateCheckResult(
                            channel: .head,
                            currentVersion: buildInfo.version,
                            currentCommit: buildInfo.gitCommit,
                            strategy: .upToDate(
                                channel: .head,
                                currentVersion: buildInfo.version,
                                latestVersion: manifest.commit,
                                detail: "Local dev build (\(buildInfo.displayVersionWithCommit)) is ahead of GitHub Head (\(manifest.commit))"
                            )
                        )
                    }
                }
                return makeNightlyArchiveResult(manifest: manifest)
            }

            if let headCommit {
                if !forceReinstall && GitCommitMatcher.matches(buildInfo.gitCommit, headCommit.sha) {
                    return UpdateCheckResult(
                        channel: .head,
                        currentVersion: buildInfo.version,
                        currentCommit: buildInfo.gitCommit,
                        strategy: .upToDate(
                            channel: .head,
                            currentVersion: buildInfo.version,
                            latestVersion: headCommit.shortSHA,
                            detail: "Up to date (Head \(headCommit.shortSHA))"
                        )
                    )
                }
                if !forceReinstall {
                    let isAhead = await isLocalBuildAheadOfRemoteHead(
                        remoteSHA: headCommit.sha,
                        remoteVersionHint: nightlyManifest?.version
                    )
                    if isAhead {
                        return UpdateCheckResult(
                            channel: .head,
                            currentVersion: buildInfo.version,
                            currentCommit: buildInfo.gitCommit,
                            strategy: .upToDate(
                                channel: .head,
                                currentVersion: buildInfo.version,
                                latestVersion: headCommit.shortSHA,
                                detail: "Local dev build (\(buildInfo.displayVersionWithCommit)) is ahead of GitHub Head (\(headCommit.shortSHA))"
                            )
                        )
                    }
                }

                if await shell.isSwiftToolchainAvailable(),
                   let tarballURL = URL(string: "https://github.com/\(buildInfo.gitHubRepository)/archive/\(headCommit.sha).tar.gz")
                {
                    return UpdateCheckResult(
                        channel: .head,
                        currentVersion: buildInfo.version,
                        currentCommit: buildInfo.gitCommit,
                        strategy: .sourceTarballBuild(
                            commit: headCommit,
                            tarballURL: tarballURL,
                            versionHint: nightlyManifest?.version
                        )
                    )
                }

                if let manifest = nightlyManifest {
                    throw SkydiveUpdateError.noUpdateSourceAvailable(
                        "Prebuilt Nightly (\(manifest.commit)) is behind repo Head (\(headCommit.shortSHA)). Wait for CI to finish publishing Head, or install Xcode Command Line Tools to build Head from source."
                    )
                }

                throw SkydiveUpdateError.noUpdateSourceAvailable(
                    "No prebuilt Nightly release for Head (\(headCommit.shortSHA)) is published yet and Xcode Command Line Tools are not installed to build Head from source."
                )
            }

            throw SkydiveUpdateError.noUpdateSourceAvailable("Could not resolve Head (Nightly) from GitHub.")
        }
    }

    public func isLocalBuildAheadOfRemoteHead(
        remoteSHA: String,
        remoteVersionHint: String?
    ) async -> Bool {
        if let remoteHint = remoteVersionHint,
           let remoteSemVer = SemanticVersion.parse(remoteHint),
           let currentSemVer = SemanticVersion.parse(buildInfo.version),
           currentSemVer > remoteSemVer
        {
            return true
        }
        if let repoRoot = buildInfo.repoRootPath?.trimmingCharacters(in: .whitespacesAndNewlines),
           !repoRoot.isEmpty,
           FileManager.default.fileExists(atPath: repoRoot),
           let localSHA = GitCommitMatcher.normalize(buildInfo.gitCommit),
           let remoteNorm = GitCommitMatcher.normalize(remoteSHA)
        {
            if let res = try? await shell.run(
                executable: "/usr/bin/git",
                arguments: ["-C", repoRoot, "merge-base", "--is-ancestor", remoteNorm, localSHA],
                currentDirectory: nil,
                environment: nil
            ), res.exitCode == 0 {
                return true
            }
        }
        return false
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
        case .upToDate(_, _, _, let detail):
            onProgress(UpdateProgressSnapshot(phase: .upToDate, fractionCompleted: 1.0, message: detail))
            return .alreadyUpToDate(detail)

        case .releaseArchive(_, let displayTag, _, let asset, let checksumAsset, let expectedSHA256):
            try DetachedAppSwapScriptBuilder.validateTargetAppPath(resolvedTargetApp.path)
            try validateTargetParentWritable(resolvedTargetApp)

            let fm = FileManager.default
            let workDir = fm.temporaryDirectory.appendingPathComponent("skydive-update-\(UUID().uuidString)", isDirectory: true)
            try fm.createDirectory(at: workDir, withIntermediateDirectories: true)

            do {
                let webHeaders = publicWebHeaders()
                let zipURL = workDir.appendingPathComponent(asset.name)
                onProgress(UpdateProgressSnapshot(
                    phase: .downloading,
                    fractionCompleted: 0.05,
                    message: "Downloading \(displayTag)..."
                ))
                try await transport.downloadFile(from: asset.browserDownloadURL, to: zipURL, headers: webHeaders) { done, total in
                    let denom = max(1, total ?? (asset.size > 0 ? asset.size : 1))
                    let ratio = min(1.0, Double(done) / Double(denom))
                    onProgress(UpdateProgressSnapshot(
                        phase: .downloading,
                        fractionCompleted: 0.05 + ratio * 0.65,
                        message: "Downloading \(displayTag)..."
                    ))
                }

                // Verify SHA-256 against inline manifest digest or SHA256SUMS.txt asset.
                if let expected = expectedSHA256?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
                   expected.count == 64
                {
                    onProgress(UpdateProgressSnapshot(
                        phase: .verifying,
                        fractionCompleted: 0.72,
                        message: "Verifying checksum..."
                    ))
                    let actual = try SHA256ChecksumVerifier.sha256Hex(fileURL: zipURL)
                    guard actual == expected else {
                        throw SkydiveUpdateError.checksumMismatch(file: asset.name, expected: expected, actual: actual)
                    }
                } else if let checksumAsset {
                    onProgress(UpdateProgressSnapshot(
                        phase: .verifying,
                        fractionCompleted: 0.72,
                        message: "Verifying checksum..."
                    ))
                    let (sumData, sumStatus) = try await transport.fetchData(from: checksumAsset.browserDownloadURL, headers: webHeaders)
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

                try scheduleAtomicSwap(
                    stagedApp: stagedApp,
                    targetApp: resolvedTargetApp,
                    workDir: workDir,
                    currentPID: currentPID,
                    displayTag: displayTag,
                    launchDetachedSwap: launchDetachedSwap,
                    onProgress: onProgress
                )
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

        case .sourceTarballBuild(let commit, let tarballURL, _):
            try DetachedAppSwapScriptBuilder.validateTargetAppPath(resolvedTargetApp.path)
            try validateTargetParentWritable(resolvedTargetApp)

            let fm = FileManager.default
            let workDir = fm.temporaryDirectory.appendingPathComponent("skydive-update-\(UUID().uuidString)", isDirectory: true)
            try fm.createDirectory(at: workDir, withIntermediateDirectories: true)

            do {
                let webHeaders = publicWebHeaders()
                let tarballPath = workDir.appendingPathComponent("head-\(commit.shortSHA).tar.gz")
                onProgress(UpdateProgressSnapshot(
                    phase: .downloading,
                    fractionCompleted: 0.05,
                    message: "Downloading Head (\(commit.shortSHA))..."
                ))
                try await transport.downloadFile(from: tarballURL, to: tarballPath, headers: webHeaders) { done, total in
                    let denom = max(1, total ?? (20 * 1024 * 1024))
                    let ratio = min(1.0, Double(done) / Double(denom))
                    onProgress(UpdateProgressSnapshot(
                        phase: .downloading,
                        fractionCompleted: 0.05 + ratio * 0.25,
                        message: "Downloading Head (\(commit.shortSHA))..."
                    ))
                }

                onProgress(UpdateProgressSnapshot(
                    phase: .extracting,
                    fractionCompleted: 0.32,
                    message: "Extracting source..."
                ))
                let srcExtractDir = workDir.appendingPathComponent("src", isDirectory: true)
                try fm.createDirectory(at: srcExtractDir, withIntermediateDirectories: true)
                let tarRes = try await shell.run(
                    executable: "/usr/bin/tar",
                    arguments: ["-xzf", tarballPath.path, "-C", srcExtractDir.path],
                    currentDirectory: nil
                )
                guard tarRes.exitCode == 0 else {
                    throw SkydiveUpdateError.buildFailed("tar extract failed: \(tarRes.stderr)")
                }

                guard let sourceRoot = findSourceRoot(in: srcExtractDir) else {
                    throw SkydiveUpdateError.buildFailed("Downloaded source archive did not contain scripts/build_app_bundle.sh")
                }

                let stagedDir = workDir.appendingPathComponent("staged", isDirectory: true)
                try fm.createDirectory(at: stagedDir, withIntermediateDirectories: true)
                let scratchDir = fm.homeDirectoryForCurrentUser
                    .appendingPathComponent("Library/Caches/Skydive/updater-swiftpm-build", isDirectory: true)
                try? fm.createDirectory(at: scratchDir, withIntermediateDirectories: true)

                onProgress(UpdateProgressSnapshot(
                    phase: .building,
                    fractionCompleted: 0.40,
                    message: "Building Head (\(commit.shortSHA))..."
                ))
                let buildRes = try await shell.run(
                    executable: "/bin/bash",
                    arguments: [
                        sourceRoot.appendingPathComponent("scripts/build_app_bundle.sh").path,
                        "--release-bundle",
                        "--sign-identity", "local",
                        "--install-dir", stagedDir.path,
                        "--no-launch-agent",
                        "--commit", commit.shortSHA,
                        "--channel", UpdateChannel.head.rawValue,
                        "--scratch-path", scratchDir.path,
                    ],
                    currentDirectory: sourceRoot,
                    environment: ["CI": "1"]
                )
                guard buildRes.exitCode == 0 else {
                    let detail = buildRes.stderr.trimmingCharacters(in: .whitespacesAndNewlines)
                    throw SkydiveUpdateError.buildFailed(detail.isEmpty ? buildRes.stdout : detail)
                }

                guard let stagedApp = findAppBundle(in: stagedDir) else {
                    throw SkydiveUpdateError.extractedAppNotFound
                }

                try scheduleAtomicSwap(
                    stagedApp: stagedApp,
                    targetApp: resolvedTargetApp,
                    workDir: workDir,
                    currentPID: currentPID,
                    displayTag: "Head (\(commit.shortSHA))",
                    launchDetachedSwap: launchDetachedSwap,
                    onProgress: onProgress
                )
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
        }
    }

    private func makeNightlyArchiveResult(manifest: NightlyReleaseManifest) -> UpdateCheckResult {
        let encodedTag = manifest.tag.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? manifest.tag
        let encodedAsset = manifest.assetName.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? manifest.assetName
        let baseDownload = "https://github.com/\(buildInfo.gitHubRepository)/releases/download/\(encodedTag)"
        let assetURL = URL(string: "\(baseDownload)/\(encodedAsset)")!
        let sumsURL = URL(string: "\(baseDownload)/SHA256SUMS.txt")!

        let asset = GitHubReleaseAsset(
            name: manifest.assetName,
            browserDownloadURL: assetURL,
            size: 0,
            contentType: "application/zip"
        )
        let checksumAsset = GitHubReleaseAsset(
            name: "SHA256SUMS.txt",
            browserDownloadURL: sumsURL,
            size: 0,
            contentType: "text/plain"
        )
        return UpdateCheckResult(
            channel: .head,
            currentVersion: buildInfo.version,
            currentCommit: buildInfo.gitCommit,
            strategy: .releaseArchive(
                channel: .head,
                displayTag: "Head (\(manifest.commit))",
                commit: manifest.fullCommit ?? manifest.commit,
                asset: asset,
                checksumAsset: checksumAsset,
                expectedSHA256: manifest.sha256
            )
        )
    }

    private func scheduleAtomicSwap(
        stagedApp: URL,
        targetApp: URL,
        workDir: URL,
        currentPID: Int32,
        displayTag: String,
        launchDetachedSwap: Bool,
        onProgress: @escaping @Sendable (UpdateProgressSnapshot) -> Void
    ) throws {
        let fm = FileManager.default
        onProgress(UpdateProgressSnapshot(
            phase: .installing,
            fractionCompleted: 0.94,
            message: "Scheduling atomic reinstall..."
        ))
        let updaterID = UUID().uuidString.lowercased()
        let updaterLabel = "\(SkydiveBuildInfo.defaultBundleIdentifier).updater.\(updaterID)"
        let updaterPlistURL = fm.temporaryDirectory.appendingPathComponent("\(updaterLabel).plist")
        let repoEnsure = buildInfo.repoRootPath.map { "\($0)/scripts/ensure_codesign_identity.sh" }

        let scriptContent = try DetachedAppSwapScriptBuilder.buildSwapAndRelaunchScript(
            stagedAppPath: stagedApp.path,
            targetAppPath: targetApp.path,
            parentPID: currentPID,
            cleanupWorkDirPath: workDir.path,
            repoEnsureIdentityScript: repoEnsure,
            updaterLaunchAgentLabel: updaterLabel,
            updaterPlistPath: updaterPlistURL.path
        )
        let scriptURL = fm.temporaryDirectory.appendingPathComponent("skydive-swap-\(updaterID).sh")
        try scriptContent.write(to: scriptURL, atomically: true, encoding: .utf8)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: scriptURL.path)

        if launchDetachedSwap {
            try shell.spawnDetachedUpdaterScript(
                scriptPath: scriptURL,
                updaterLabel: updaterLabel,
                updaterPlistPath: updaterPlistURL
            )
        }

        onProgress(UpdateProgressSnapshot(
            phase: .readyToRelaunch,
            fractionCompleted: 1.0,
            message: "Restarting into \(displayTag)..."
        ))
    }

    private func validateTargetParentWritable(_ targetApp: URL) throws {
        let fm = FileManager.default
        let parent = targetApp.deletingLastPathComponent()
        if fm.fileExists(atPath: parent.path) {
            guard fm.isWritableFile(atPath: parent.path) else {
                throw SkydiveUpdateError.targetNotWritable(parent.path)
            }
        } else {
            do {
                try fm.createDirectory(at: parent, withIntermediateDirectories: true)
            } catch {
                throw SkydiveUpdateError.targetNotWritable(parent.path)
            }
        }
    }

    private func publicWebHeaders() -> [String: String] {
        ["User-Agent": "Skydive/\(buildInfo.version)"]
    }

    private func gitHubAPIHeaders() -> [String: String] {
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

    private func findSourceRoot(in directory: URL) -> URL? {
        let fm = FileManager.default
        let direct = directory.appendingPathComponent("scripts/build_app_bundle.sh")
        if fm.fileExists(atPath: direct.path) {
            return directory
        }
        guard let items = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) else {
            return nil
        }
        for item in items {
            let candidate = item.appendingPathComponent("scripts/build_app_bundle.sh")
            if fm.fileExists(atPath: candidate.path) {
                return item
            }
        }
        return nil
    }
}
