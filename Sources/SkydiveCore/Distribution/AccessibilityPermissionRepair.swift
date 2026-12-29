import Foundation

/// Classification of how stably a macOS app bundle's code signature binds TCC permissions across updates.
public enum AppCodeSignatureStability: Sendable, Equatable {
    case developerID(teamID: String)
    case persistentLocalCertificate(leafSHA1: String)
    case adHoc(cdHash: String?)
    case unsignedOrUnknown

    public var isStableAcrossUpdates: Bool {
        switch self {
        case .developerID, .persistentLocalCertificate:
            return true
        case .adHoc, .unsignedOrUnknown:
            return false
        }
    }

    public var displayName: String {
        switch self {
        case .developerID(let teamID):
            return "Developer ID (Team \(teamID))"
        case .persistentLocalCertificate(let leafSHA1):
            return "Persistent Local Certificate (\(String(leafSHA1.prefix(8)))...)"
        case .adHoc(let cdHash):
            if let cdHash, !cdHash.isEmpty {
                return "Ad-hoc (cdhash \(String(cdHash.prefix(8)))...)"
            }
            return "Ad-hoc"
        case .unsignedOrUnknown:
            return "Unsigned or unknown"
        }
    }
}

/// Parsed metadata from `codesign -dvvv` and `codesign -dr -` for a macOS `.app` bundle.
public struct AppCodeSignatureInfo: Sendable, Equatable {
    public let isAdHocSigned: Bool
    public let teamIdentifier: String?
    public let authorities: [String]
    public let cdHash: String?
    public let designatedRequirement: String?
    public let stability: AppCodeSignatureStability

    public init(
        isAdHocSigned: Bool,
        teamIdentifier: String?,
        authorities: [String],
        cdHash: String?,
        designatedRequirement: String?,
        stability: AppCodeSignatureStability
    ) {
        self.isAdHocSigned = isAdHocSigned
        self.teamIdentifier = teamIdentifier
        self.authorities = authorities
        self.cdHash = cdHash
        self.designatedRequirement = designatedRequirement
        self.stability = stability
    }

    /// Parses combined output of `codesign -dvvv` and `codesign -dr -`.
    public static func parse(
        codesignVerboseOutput: String,
        designatedRequirementOutput: String
    ) -> AppCodeSignatureInfo {
        var isAdHoc = false
        var teamID: String?
        var authorities: [String] = []
        var cdHash: String?

        for rawLine in codesignVerboseOutput.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.hasPrefix("Signature=") {
                let value = String(line.dropFirst("Signature=".count))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                    .lowercased()
                if value == "adhoc" {
                    isAdHoc = true
                }
            } else if line.hasPrefix("TeamIdentifier=") {
                let value = String(line.dropFirst("TeamIdentifier=".count))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !value.isEmpty && value.lowercased() != "not set" {
                    teamID = value
                }
            } else if line.hasPrefix("Authority=") {
                let value = String(line.dropFirst("Authority=".count))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !value.isEmpty {
                    authorities.append(value)
                }
            } else if line.hasPrefix("CDHash=") {
                let value = String(line.dropFirst("CDHash=".count))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !value.isEmpty {
                    cdHash = value
                }
            }
        }

        let designatedReq = extractDesignatedRequirement(from: designatedRequirementOutput)
        let stability = classifyStability(
            isAdHoc: isAdHoc,
            teamID: teamID,
            cdHash: cdHash,
            designatedRequirement: designatedReq
        )

        return AppCodeSignatureInfo(
            isAdHocSigned: isAdHoc,
            teamIdentifier: teamID,
            authorities: authorities,
            cdHash: cdHash,
            designatedRequirement: designatedReq,
            stability: stability
        )
    }

    /// Returns `true` iff both bundles have non-empty, whitespace-normalized identical designated requirements.
    public static func preservesTCCTrust(from old: AppCodeSignatureInfo, to new: AppCodeSignatureInfo) -> Bool {
        guard let oldReq = normalizeRequirement(old.designatedRequirement),
              let newReq = normalizeRequirement(new.designatedRequirement)
        else {
            return false
        }
        return oldReq == newReq
    }

    public static func normalizeRequirement(_ requirement: String?) -> String? {
        guard let raw = requirement else { return nil }
        let collapsed = raw
            .components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }
            .joined(separator: " ")
        return collapsed.isEmpty ? nil : collapsed
    }

    private static func extractDesignatedRequirement(from output: String) -> String? {
        let marker = "designated => "
        let lines = output.split(whereSeparator: \.isNewline).map(String.init)
        var collecting = false
        var collected: [String] = []

        for rawLine in lines {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if !collecting {
                if let range = trimmed.range(of: marker) {
                    let firstPart = String(trimmed[range.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
                    if !firstPart.isEmpty {
                        collected.append(firstPart)
                    }
                    collecting = true
                }
            } else {
                // Stop if another header/diagnostic line starts after the requirement.
                if trimmed.isEmpty
                    || trimmed.hasPrefix("Executable=")
                    || trimmed.hasPrefix("#")
                    || trimmed.hasSuffix(": invalid signature")
                    || trimmed.hasSuffix(": code object is not signed at all")
                {
                    break
                }
                collected.append(trimmed)
            }
        }

        let joined = collected.joined(separator: " ")
        return normalizeRequirement(joined)
    }

    private static func extractCertificateLeafSHA1(from requirement: String?) -> String? {
        guard let req = requirement else { return nil }
        let pattern = #"certificate\s+leaf\s*=\s*H"([0-9A-Fa-f]+)""#
        guard let regex = try? NSRegularExpression(pattern: pattern),
              let match = regex.firstMatch(in: req, range: NSRange(req.startIndex..., in: req)),
              match.numberOfRanges >= 2,
              let range = Range(match.range(at: 1), in: req)
        else {
            return nil
        }
        return String(req[range]).lowercased()
    }

    private static func classifyStability(
        isAdHoc: Bool,
        teamID: String?,
        cdHash: String?,
        designatedRequirement: String?
    ) -> AppCodeSignatureStability {
        if !isAdHoc, let teamID {
            return .developerID(teamID: teamID)
        }
        if !isAdHoc, let leafSHA1 = extractCertificateLeafSHA1(from: designatedRequirement) {
            return .persistentLocalCertificate(leafSHA1: leafSHA1)
        }
        let lowerReq = designatedRequirement?.lowercased() ?? ""
        if isAdHoc || lowerReq.hasPrefix("cdhash ") {
            return .adHoc(cdHash: cdHash)
        }
        return .unsignedOrUnknown
    }
}

/// Recommended user/app action to restore macOS Accessibility permission.
public enum RecommendedAccessibilityRepairAction: Sendable, Equatable {
    case noneNeeded
    case moveToApplications(reason: String)
    case resignAndResetTCC
    case resetStaleTCC
    case standardGrant
}

/// Diagnostic snapshot explaining why Accessibility trust may be denied even when toggled ON in System Settings.
public struct AccessibilityPermissionDiagnostics: Sendable, Equatable {
    public let isAccessibilityTrusted: Bool
    public let bundleIdentifier: String
    public let runningAppBundlePath: String?
    public let signature: AppCodeSignatureInfo?
    public let isRunningFromReadOnlyVolume: Bool
    public let isAppTranslocated: Bool
    public let isBundleWritable: Bool
    public let hasEnsureCodesignScript: Bool
    public let duplicateAppBundlePaths: [String]
    public let lastTrustedDesignatedRequirement: String?
    public let signatureChangedSinceLastTrust: Bool
    public let recommendedAction: RecommendedAccessibilityRepairAction

    public init(
        isAccessibilityTrusted: Bool,
        bundleIdentifier: String,
        runningAppBundlePath: String?,
        signature: AppCodeSignatureInfo?,
        isRunningFromReadOnlyVolume: Bool,
        isAppTranslocated: Bool,
        isBundleWritable: Bool,
        hasEnsureCodesignScript: Bool,
        duplicateAppBundlePaths: [String],
        lastTrustedDesignatedRequirement: String?,
        signatureChangedSinceLastTrust: Bool,
        recommendedAction: RecommendedAccessibilityRepairAction
    ) {
        self.isAccessibilityTrusted = isAccessibilityTrusted
        self.bundleIdentifier = bundleIdentifier
        self.runningAppBundlePath = runningAppBundlePath
        self.signature = signature
        self.isRunningFromReadOnlyVolume = isRunningFromReadOnlyVolume
        self.isAppTranslocated = isAppTranslocated
        self.isBundleWritable = isBundleWritable
        self.hasEnsureCodesignScript = hasEnsureCodesignScript
        self.duplicateAppBundlePaths = duplicateAppBundlePaths
        self.lastTrustedDesignatedRequirement = lastTrustedDesignatedRequirement
        self.signatureChangedSinceLastTrust = signatureChangedSinceLastTrust
        self.recommendedAction = recommendedAction
    }

    public var isAdHocSigned: Bool {
        guard let signature else { return false }
        if case .adHoc = signature.stability {
            return true
        }
        return signature.isAdHocSigned
    }

    public var needsPersistentSignature: Bool {
        guard let signature else { return false }
        return !signature.stability.isStableAcrossUpdates
    }

    public var summaryHint: String {
        switch recommendedAction {
        case .noneNeeded:
            return "Accessibility permission is granted."
        case .moveToApplications(let reason):
            return reason
        case .resignAndResetTCC:
            return "This release bundle is ad-hoc signed, so macOS rejects older Accessibility grants after upgrading. Apply a persistent local signature and reset the stale entry."
        case .resetStaleTCC:
            if signatureChangedSinceLastTrust {
                return "Skydive's code signature changed since Accessibility was last granted. Reset the stale entry and toggle Skydive ON again in System Settings."
            }
            return "If Skydive is already toggled ON in System Settings, macOS is holding a stale permission entry from an older version. Reset it and re-grant."
        case .standardGrant:
            return "Grant Accessibility access in System Settings > Privacy & Security > Accessibility. If Skydive is already ON, use Reset & Re-grant to clear a stale upgrade entry."
        }
    }
}

/// Result of attempting to repair macOS Accessibility trust.
public enum AccessibilityPermissionRepairOutcome: Sendable, Equatable {
    case alreadyTrusted
    case relaunchScheduledForResignAndReset(targetAppPath: String)
    case tccResetCompletedPromptReady(bundleIdentifier: String)
    case blockedRequiresMoveToApplications(detail: String)
    case failed(detail: String, manualRecoveryCommand: String)
}

/// Canonical manager for diagnosing and repairing stale macOS Accessibility TCC entries and ad-hoc release signatures.
public struct AccessibilityPermissionRepairManager: Sendable {
    public static let lastTrustedDesignatedRequirementKey = "com.skydive.macos.lastTrustedDesignatedRequirement"
    public static let promptAccessibilityAfterRepairKey = "com.skydive.macos.promptAccessibilityAfterRepair"

    public let bundleIdentifier: String
    private let shell: any UpdateShellCommandRunning

    public init(
        shell: any UpdateShellCommandRunning = LiveUpdateShellCommandRunner(),
        bundleIdentifier: String = SkydiveBuildInfo.defaultBundleIdentifier
    ) {
        self.shell = shell
        self.bundleIdentifier = bundleIdentifier
    }

    public func inspectSignature(appBundlePath: String) async -> AppCodeSignatureInfo? {
        let trimmed = appBundlePath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        guard let verboseRes = try? await shell.run(
            executable: "/usr/bin/codesign",
            arguments: ["-dvvv", trimmed],
            currentDirectory: nil,
            environment: nil
        ) else {
            return nil
        }
        guard let reqRes = try? await shell.run(
            executable: "/usr/bin/codesign",
            arguments: ["-dr", "-", trimmed],
            currentDirectory: nil,
            environment: nil
        ) else {
            return nil
        }

        let verboseOutput = [verboseRes.stdout, verboseRes.stderr]
            .filter { !$0.isEmpty }
            .joined(separator: "\n")
        let reqOutput = [reqRes.stdout, reqRes.stderr]
            .filter { !$0.isEmpty }
            .joined(separator: "\n")

        if verboseOutput.isEmpty && reqOutput.isEmpty {
            return nil
        }
        return AppCodeSignatureInfo.parse(
            codesignVerboseOutput: verboseOutput,
            designatedRequirementOutput: reqOutput
        )
    }

    public func recordTrustedSignatureIfNeeded(
        appBundlePath: String?,
        defaults: UserDefaults = .standard
    ) async {
        guard let appBundlePath,
              let info = await inspectSignature(appBundlePath: appBundlePath),
              let normalizedReq = AppCodeSignatureInfo.normalizeRequirement(info.designatedRequirement)
        else {
            return
        }
        defaults.set(normalizedReq, forKey: Self.lastTrustedDesignatedRequirementKey)
    }

    public func consumePendingPostRepairPromptFlag(defaults: UserDefaults = .standard) -> Bool {
        let flag = defaults.bool(forKey: Self.promptAccessibilityAfterRepairKey)
        if flag {
            defaults.removeObject(forKey: Self.promptAccessibilityAfterRepairKey)
        }
        return flag
    }

    public func detectDuplicateAppBundles(
        runningAppBundlePath: String?,
        searchDirectories: [String] = ["/Applications", NSHomeDirectory() + "/Applications"]
    ) -> [String] {
        let fm = FileManager.default
        let runningCanonical = runningAppBundlePath.map {
            URL(fileURLWithPath: $0).resolvingSymlinksInPath().standardizedFileURL.path
        }

        var seen: Set<String> = []
        var duplicates: [String] = []
        for dir in searchDirectories {
            let candidate = URL(fileURLWithPath: dir)
                .appendingPathComponent("Skydive.app")
                .path
            guard fm.fileExists(atPath: candidate) else { continue }
            let canonical = URL(fileURLWithPath: candidate)
                .resolvingSymlinksInPath()
                .standardizedFileURL
                .path
            if let runningCanonical, canonical == runningCanonical {
                continue
            }
            if seen.insert(canonical).inserted {
                duplicates.append(canonical)
            }
        }
        return duplicates.sorted()
    }

    public func diagnose(
        isTrusted: Bool,
        runningAppBundlePath: String?,
        repoRootPath: String? = nil,
        searchDirectories: [String]? = nil,
        defaults: UserDefaults = .standard
    ) async -> AccessibilityPermissionDiagnostics {
        let fm = FileManager.default
        let standardizedPath = runningAppBundlePath.map {
            URL(fileURLWithPath: $0).standardizedFileURL.path
        }

        let isAppTranslocated = standardizedPath?.contains("/AppTranslocation/") ?? false
        let isRunningFromReadOnlyVolume = standardizedPath?.hasPrefix("/Volumes/") ?? false
        let isBundleWritable: Bool = {
            guard let standardizedPath else { return false }
            let parent = URL(fileURLWithPath: standardizedPath).deletingLastPathComponent().path
            return fm.isWritableFile(atPath: standardizedPath) && fm.isWritableFile(atPath: parent)
        }()

        let hasEnsureCodesignScript: Bool = {
            if let standardizedPath {
                let bundled = URL(fileURLWithPath: standardizedPath)
                    .appendingPathComponent("Contents/Resources/ensure_codesign_identity.sh")
                    .path
                if fm.isExecutableFile(atPath: bundled) {
                    return true
                }
            }
            if let repoRootPath, !repoRootPath.isEmpty {
                let repoScript = URL(fileURLWithPath: repoRootPath)
                    .appendingPathComponent("scripts/ensure_codesign_identity.sh")
                    .path
                if fm.isExecutableFile(atPath: repoScript) {
                    return true
                }
            }
            return false
        }()

        let signature: AppCodeSignatureInfo?
        if let standardizedPath {
            signature = await inspectSignature(appBundlePath: standardizedPath)
        } else {
            signature = nil
        }

        let duplicates = detectDuplicateAppBundles(
            runningAppBundlePath: standardizedPath,
            searchDirectories: searchDirectories ?? ["/Applications", NSHomeDirectory() + "/Applications"]
        )

        let lastTrustedReq = AppCodeSignatureInfo.normalizeRequirement(
            defaults.string(forKey: Self.lastTrustedDesignatedRequirementKey)
        )
        let currentReq = AppCodeSignatureInfo.normalizeRequirement(signature?.designatedRequirement)
        let signatureChangedSinceLastTrust: Bool = {
            guard let lastTrustedReq, let currentReq else { return false }
            return lastTrustedReq != currentReq
        }()

        let recommendedAction: RecommendedAccessibilityRepairAction
        if isTrusted {
            recommendedAction = .noneNeeded
        } else if isAppTranslocated {
            recommendedAction = .moveToApplications(
                reason: "Skydive is running from a macOS App Translocation sandbox. Move Skydive.app to /Applications and reopen it."
            )
        } else if isRunningFromReadOnlyVolume {
            recommendedAction = .moveToApplications(
                reason: "Skydive is running from a read-only disk image. Drag Skydive.app into /Applications and reopen it from there."
            )
        } else if signature?.isAdHocSigned == true, isBundleWritable, hasEnsureCodesignScript {
            recommendedAction = .resignAndResetTCC
        } else if signatureChangedSinceLastTrust || signature?.isAdHocSigned == true {
            recommendedAction = .resetStaleTCC
        } else {
            recommendedAction = .standardGrant
        }

        return AccessibilityPermissionDiagnostics(
            isAccessibilityTrusted: isTrusted,
            bundleIdentifier: bundleIdentifier,
            runningAppBundlePath: standardizedPath,
            signature: signature,
            isRunningFromReadOnlyVolume: isRunningFromReadOnlyVolume,
            isAppTranslocated: isAppTranslocated,
            isBundleWritable: isBundleWritable,
            hasEnsureCodesignScript: hasEnsureCodesignScript,
            duplicateAppBundlePaths: duplicates,
            lastTrustedDesignatedRequirement: lastTrustedReq,
            signatureChangedSinceLastTrust: signatureChangedSinceLastTrust,
            recommendedAction: recommendedAction
        )
    }

    public func repairAccessibilityPermission(
        diagnostics: AccessibilityPermissionDiagnostics,
        resetTCC: Bool = true,
        currentPID: Int32 = ProcessInfo.processInfo.processIdentifier,
        repoRootPath: String? = nil,
        launchDetachedScript: Bool = true,
        defaults: UserDefaults = .standard
    ) async throws -> AccessibilityPermissionRepairOutcome {
        if diagnostics.isAccessibilityTrusted {
            return .alreadyTrusted
        }

        if case .moveToApplications(let reason) = diagnostics.recommendedAction {
            return .blockedRequiresMoveToApplications(detail: reason)
        }

        if diagnostics.recommendedAction == .resignAndResetTCC,
           let targetPath = diagnostics.runningAppBundlePath
        {
            let fm = FileManager.default
            let repairID = UUID().uuidString.lowercased()
            let helperLabel = "\(bundleIdentifier).repair.\(repairID)"
            let helperPlistURL = fm.temporaryDirectory.appendingPathComponent("\(helperLabel).plist")
            let repoEnsure = repoRootPath.map { "\($0)/scripts/ensure_codesign_identity.sh" }

            let scriptContent = try DetachedAppSwapScriptBuilder.buildInPlaceResignAndResetScript(
                targetAppPath: targetPath,
                parentPID: currentPID,
                bundleIdentifier: bundleIdentifier,
                resetTCC: resetTCC,
                repoEnsureIdentityScript: repoEnsure,
                launchAgentLabel: bundleIdentifier,
                updaterLaunchAgentLabel: helperLabel,
                updaterPlistPath: helperPlistURL.path
            )
            let scriptURL = fm.temporaryDirectory.appendingPathComponent("skydive-repair-\(repairID).sh")
            try scriptContent.write(to: scriptURL, atomically: true, encoding: .utf8)
            try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: scriptURL.path)

            defaults.set(true, forKey: Self.promptAccessibilityAfterRepairKey)

            if launchDetachedScript {
                do {
                    try shell.spawnDetachedUpdaterScript(
                        scriptPath: scriptURL,
                        updaterLabel: helperLabel,
                        updaterPlistPath: helperPlistURL
                    )
                } catch {
                    defaults.removeObject(forKey: Self.promptAccessibilityAfterRepairKey)
                    try? fm.removeItem(at: scriptURL)
                    throw error
                }
            }
            return .relaunchScheduledForResignAndReset(targetAppPath: targetPath)
        }

        let res = try await shell.run(
            executable: "/usr/bin/tccutil",
            arguments: ["reset", "Accessibility", bundleIdentifier],
            currentDirectory: nil,
            environment: nil
        )
        if res.exitCode == 0 {
            return .tccResetCompletedPromptReady(bundleIdentifier: bundleIdentifier)
        }

        let combined = [res.stderr, res.stdout]
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .joined(separator: " ")
        let detail = combined.isEmpty ? "tccutil exited with code \(res.exitCode)" : combined
        return .failed(
            detail: detail,
            manualRecoveryCommand: "tccutil reset Accessibility \(bundleIdentifier)"
        )
    }
}
