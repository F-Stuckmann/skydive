import Foundation
import XCTest
@testable import SkydiveCore

final class AccessibilityPermissionRepairTests: XCTestCase {
    // MARK: - AppCodeSignatureInfo.parse

    func testParseAdHocSignature() {
        let verbose = """
        Executable=/Applications/Skydive.app/Contents/MacOS/skydive-app
        Identifier=com.skydive.macos
        Format=app bundle with Mach-O thin (arm64)
        CDHash=0010627f045afab0e46e421d0e25b5c4e3b9af93
        Signature=adhoc
        TeamIdentifier=not set
        """
        let req = """
        Executable=/Applications/Skydive.app/Contents/MacOS/skydive-app
        # designated => cdhash H"0010627f045afab0e46e421d0e25b5c4e3b9af93"
        """

        let info = AppCodeSignatureInfo.parse(
            codesignVerboseOutput: verbose,
            designatedRequirementOutput: req
        )

        XCTAssertTrue(info.isAdHocSigned)
        XCTAssertNil(info.teamIdentifier)
        XCTAssertTrue(info.authorities.isEmpty)
        XCTAssertEqual(info.cdHash, "0010627f045afab0e46e421d0e25b5c4e3b9af93")
        XCTAssertEqual(info.designatedRequirement, #"cdhash H"0010627f045afab0e46e421d0e25b5c4e3b9af93""#)
        XCTAssertEqual(info.stability, .adHoc(cdHash: "0010627f045afab0e46e421d0e25b5c4e3b9af93"))
        XCTAssertFalse(info.stability.isStableAcrossUpdates)
    }

    func testParsePersistentLocalCertificateSignature() {
        let verbose = """
        Executable=/Applications/Skydive.app/Contents/MacOS/skydive-app
        Identifier=com.skydive.macos
        Authority=Skydive Local Code Signing
        CDHash=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        TeamIdentifier=not set
        """
        let req = """
        Executable=/Applications/Skydive.app/Contents/MacOS/skydive-app
        designated => identifier "com.skydive.macos" and certificate leaf = H"0123456789ABCDEF0123456789ABCDEF01234567"
        """

        let info = AppCodeSignatureInfo.parse(
            codesignVerboseOutput: verbose,
            designatedRequirementOutput: req
        )

        XCTAssertFalse(info.isAdHocSigned)
        XCTAssertNil(info.teamIdentifier)
        XCTAssertEqual(info.authorities, ["Skydive Local Code Signing"])
        XCTAssertEqual(
            info.stability,
            .persistentLocalCertificate(leafSHA1: "0123456789abcdef0123456789abcdef01234567")
        )
        XCTAssertTrue(info.stability.isStableAcrossUpdates)
    }

    func testParseDeveloperIDSignatureWithMultilineRequirement() {
        let verbose = """
        Executable=/Applications/Skydive.app/Contents/MacOS/skydive-app
        Authority=Developer ID Application: Example Inc (TEAM123456)
        Authority=Developer ID Certification Authority
        Authority=Apple Root CA
        TeamIdentifier=TEAM123456
        CDHash=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
        """
        let req = """
        Executable=/Applications/Skydive.app/Contents/MacOS/skydive-app
        designated => anchor apple generic and identifier "com.skydive.macos"
            and certificate leaf[subject.OU] = "TEAM123456"
        """

        let info = AppCodeSignatureInfo.parse(
            codesignVerboseOutput: verbose,
            designatedRequirementOutput: req
        )

        XCTAssertFalse(info.isAdHocSigned)
        XCTAssertEqual(info.teamIdentifier, "TEAM123456")
        XCTAssertEqual(info.authorities.count, 3)
        XCTAssertEqual(
            info.designatedRequirement,
            #"anchor apple generic and identifier "com.skydive.macos" and certificate leaf[subject.OU] = "TEAM123456""#
        )
        XCTAssertEqual(info.stability, .developerID(teamID: "TEAM123456"))
        XCTAssertTrue(info.stability.isStableAcrossUpdates)
    }

    func testParseEmptyAndMalformedOutputs() {
        let empty = AppCodeSignatureInfo.parse(codesignVerboseOutput: "", designatedRequirementOutput: "")
        XCTAssertFalse(empty.isAdHocSigned)
        XCTAssertNil(empty.teamIdentifier)
        XCTAssertNil(empty.cdHash)
        XCTAssertNil(empty.designatedRequirement)
        XCTAssertEqual(empty.stability, .unsignedOrUnknown)
        XCTAssertFalse(empty.stability.isStableAcrossUpdates)

        let unsigned = AppCodeSignatureInfo.parse(
            codesignVerboseOutput: "/tmp/Skydive.app: code object is not signed at all",
            designatedRequirementOutput: "/tmp/Skydive.app: code object is not signed at all"
        )
        XCTAssertEqual(unsigned.stability, .unsignedOrUnknown)

        let cdHashOnlyReq = AppCodeSignatureInfo.parse(
            codesignVerboseOutput: "",
            designatedRequirementOutput: #"designated => cdhash H"deadbeef""#
        )
        XCTAssertEqual(cdHashOnlyReq.stability, .adHoc(cdHash: nil))
    }

    // MARK: - AppCodeSignatureInfo.preservesTCCTrust

    func testPreservesTCCTrustMatrix() {
        let adHocA = AppCodeSignatureInfo(
            isAdHocSigned: true, teamIdentifier: nil, authorities: [], cdHash: "aaa",
            designatedRequirement: #"cdhash H"aaa""#, stability: .adHoc(cdHash: "aaa")
        )
        let adHocASpaced = AppCodeSignatureInfo(
            isAdHocSigned: true, teamIdentifier: nil, authorities: [], cdHash: "aaa",
            designatedRequirement: "  cdhash   H\"aaa\" \n", stability: .adHoc(cdHash: "aaa")
        )
        let adHocB = AppCodeSignatureInfo(
            isAdHocSigned: true, teamIdentifier: nil, authorities: [], cdHash: "bbb",
            designatedRequirement: #"cdhash H"bbb""#, stability: .adHoc(cdHash: "bbb")
        )
        let localA = AppCodeSignatureInfo(
            isAdHocSigned: false, teamIdentifier: nil, authorities: ["Skydive Local Code Signing"], cdHash: "111",
            designatedRequirement: #"identifier "com.skydive.macos" and certificate leaf = H"1111""#,
            stability: .persistentLocalCertificate(leafSHA1: "1111")
        )
        let localB = AppCodeSignatureInfo(
            isAdHocSigned: false, teamIdentifier: nil, authorities: ["Skydive Local Code Signing"], cdHash: "222",
            designatedRequirement: #"identifier "com.skydive.macos" and certificate leaf = H"2222""#,
            stability: .persistentLocalCertificate(leafSHA1: "2222")
        )
        let devA = AppCodeSignatureInfo(
            isAdHocSigned: false, teamIdentifier: "TEAM1", authorities: ["Dev ID"], cdHash: "333",
            designatedRequirement: #"anchor apple generic and identifier "com.skydive.macos" and certificate leaf[subject.OU] = "TEAM1""#,
            stability: .developerID(teamID: "TEAM1")
        )
        let devB = AppCodeSignatureInfo(
            isAdHocSigned: false, teamIdentifier: "TEAM2", authorities: ["Dev ID"], cdHash: "444",
            designatedRequirement: #"anchor apple generic and identifier "com.skydive.macos" and certificate leaf[subject.OU] = "TEAM2""#,
            stability: .developerID(teamID: "TEAM2")
        )
        let nilReq = AppCodeSignatureInfo(
            isAdHocSigned: false, teamIdentifier: nil, authorities: [], cdHash: nil,
            designatedRequirement: nil, stability: .unsignedOrUnknown
        )
        let emptyReq = AppCodeSignatureInfo(
            isAdHocSigned: false, teamIdentifier: nil, authorities: [], cdHash: nil,
            designatedRequirement: "   \n  ", stability: .unsignedOrUnknown
        )

        XCTAssertTrue(AppCodeSignatureInfo.preservesTCCTrust(from: adHocA, to: adHocASpaced))
        XCTAssertFalse(AppCodeSignatureInfo.preservesTCCTrust(from: adHocA, to: adHocB))
        XCTAssertFalse(AppCodeSignatureInfo.preservesTCCTrust(from: adHocA, to: localA))
        XCTAssertFalse(AppCodeSignatureInfo.preservesTCCTrust(from: localA, to: adHocA))
        XCTAssertTrue(AppCodeSignatureInfo.preservesTCCTrust(from: localA, to: localA))
        XCTAssertFalse(AppCodeSignatureInfo.preservesTCCTrust(from: localA, to: localB))
        XCTAssertTrue(AppCodeSignatureInfo.preservesTCCTrust(from: devA, to: devA))
        XCTAssertFalse(AppCodeSignatureInfo.preservesTCCTrust(from: devA, to: devB))
        XCTAssertFalse(AppCodeSignatureInfo.preservesTCCTrust(from: nilReq, to: nilReq))
        XCTAssertFalse(AppCodeSignatureInfo.preservesTCCTrust(from: emptyReq, to: emptyReq))
        XCTAssertFalse(AppCodeSignatureInfo.preservesTCCTrust(from: localA, to: nilReq))
    }

    // MARK: - Diagnose & Duplicate Detection

    func testDiagnoseAllPathsAndEdgeCases() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let defaultsSuite = "com.skydive.tests.perm.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: defaultsSuite))
        defer { defaults.removePersistentDomain(forName: defaultsSuite) }

        let adHocShell = MockRepairShellRunner(
            outputs: [
                "-dvvv": ShellCommandResult(exitCode: 0, stdout: "", stderr: "Signature=adhoc\nCDHash=abc123\nTeamIdentifier=not set\n"),
                "-dr": ShellCommandResult(exitCode: 0, stdout: #"designated => cdhash H"abc123""#, stderr: ""),
            ]
        )
        let localShell = MockRepairShellRunner(
            outputs: [
                "-dvvv": ShellCommandResult(exitCode: 0, stdout: "", stderr: "Authority=Skydive Local Code Signing\nTeamIdentifier=not set\n"),
                "-dr": ShellCommandResult(exitCode: 0, stdout: #"designated => identifier "com.skydive.macos" and certificate leaf = H"deadbeef""#, stderr: ""),
            ]
        )

        // 1. Trusted
        let manager = AccessibilityPermissionRepairManager(shell: adHocShell)
        let trustedDiag = await manager.diagnose(isTrusted: true, runningAppBundlePath: nil, searchDirectories: [], defaults: defaults)
        XCTAssertEqual(trustedDiag.recommendedAction, .noneNeeded)

        // 2. DMG volume path
        let dmgDiag = await manager.diagnose(
            isTrusted: false,
            runningAppBundlePath: "/Volumes/Skydive v0.3.2/Skydive.app",
            searchDirectories: [],
            defaults: defaults
        )
        XCTAssertTrue(dmgDiag.isRunningFromReadOnlyVolume)
        if case .moveToApplications(let reason) = dmgDiag.recommendedAction {
            XCTAssertTrue(reason.contains("disk image"))
        } else {
            XCTFail("Expected moveToApplications for /Volumes path, got \(dmgDiag.recommendedAction)")
        }

        // 3. App Translocation path
        let transDiag = await manager.diagnose(
            isTrusted: false,
            runningAppBundlePath: "/private/var/folders/xx/T/AppTranslocation/1234/d/Skydive.app",
            searchDirectories: [],
            defaults: defaults
        )
        XCTAssertTrue(transDiag.isAppTranslocated)
        if case .moveToApplications(let reason) = transDiag.recommendedAction {
            XCTAssertTrue(reason.contains("App Translocation"))
        } else {
            XCTFail("Expected moveToApplications for AppTranslocation path, got \(transDiag.recommendedAction)")
        }

        // 4. Writable ad-hoc bundle WITH executable ensure_codesign_identity.sh -> .resignAndResetTCC
        let appWithScript = dir.appendingPathComponent("WritableWithScript/Skydive.app", isDirectory: true)
        let resources = appWithScript.appendingPathComponent("Contents/Resources", isDirectory: true)
        try FileManager.default.createDirectory(at: resources, withIntermediateDirectories: true)
        let scriptURL = resources.appendingPathComponent("ensure_codesign_identity.sh")
        try Data("#!/bin/sh\n".utf8).write(to: scriptURL)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: scriptURL.path)

        let resignDiag = await manager.diagnose(
            isTrusted: false,
            runningAppBundlePath: appWithScript.path,
            searchDirectories: [],
            defaults: defaults
        )
        XCTAssertTrue(resignDiag.isAdHocSigned)
        XCTAssertTrue(resignDiag.isBundleWritable)
        XCTAssertTrue(resignDiag.hasEnsureCodesignScript)
        XCTAssertEqual(resignDiag.recommendedAction, .resignAndResetTCC)

        // 5. Ad-hoc bundle WITHOUT ensure script -> .resetStaleTCC
        let appNoScript = dir.appendingPathComponent("NoScript/Skydive.app", isDirectory: true)
        try FileManager.default.createDirectory(at: appNoScript, withIntermediateDirectories: true)
        let noScriptDiag = await manager.diagnose(
            isTrusted: false,
            runningAppBundlePath: appNoScript.path,
            searchDirectories: [],
            defaults: defaults
        )
        XCTAssertFalse(noScriptDiag.hasEnsureCodesignScript)
        XCTAssertEqual(noScriptDiag.recommendedAction, .resetStaleTCC)

        // 6. Local cert matching last trusted requirement -> .standardGrant
        let localManager = AccessibilityPermissionRepairManager(shell: localShell)
        defaults.set(#"identifier "com.skydive.macos" and certificate leaf = H"deadbeef""#, forKey: AccessibilityPermissionRepairManager.lastTrustedDesignatedRequirementKey)
        let unchangedDiag = await localManager.diagnose(
            isTrusted: false,
            runningAppBundlePath: appNoScript.path,
            searchDirectories: [],
            defaults: defaults
        )
        XCTAssertFalse(unchangedDiag.signatureChangedSinceLastTrust)
        XCTAssertEqual(unchangedDiag.recommendedAction, .standardGrant)

        // 7. Local cert changed since last trusted requirement -> .resetStaleTCC
        defaults.set(#"cdhash H"oldhash""#, forKey: AccessibilityPermissionRepairManager.lastTrustedDesignatedRequirementKey)
        let changedDiag = await localManager.diagnose(
            isTrusted: false,
            runningAppBundlePath: appNoScript.path,
            searchDirectories: [],
            defaults: defaults
        )
        XCTAssertTrue(changedDiag.signatureChangedSinceLastTrust)
        XCTAssertEqual(changedDiag.recommendedAction, .resetStaleTCC)

        // 8. Duplicate Skydive.app detection
        let dirA = dir.appendingPathComponent("AppsA", isDirectory: true)
        let dirB = dir.appendingPathComponent("AppsB", isDirectory: true)
        let dupA = dirA.appendingPathComponent("Skydive.app", isDirectory: true)
        let dupB = dirB.appendingPathComponent("Skydive.app", isDirectory: true)
        try FileManager.default.createDirectory(at: dupA, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: dupB, withIntermediateDirectories: true)

        let dupes = manager.detectDuplicateAppBundles(
            runningAppBundlePath: dupA.path,
            searchDirectories: [dirA.path, dirB.path]
        )
        XCTAssertEqual(dupes, [dupB.resolvingSymlinksInPath().standardizedFileURL.path])
    }

    // MARK: - Repair Outcomes

    func testRepairOutcomesAndPostRepairPromptFlag() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let defaultsSuite = "com.skydive.tests.repair.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: defaultsSuite))
        defer { defaults.removePersistentDomain(forName: defaultsSuite) }

        let okShell = MockRepairShellRunner(
            outputs: [
                "tccutil": ShellCommandResult(exitCode: 0, stdout: "Successfully reset Accessibility approval status for com.skydive.macos\n")
            ]
        )
        let manager = AccessibilityPermissionRepairManager(shell: okShell)

        // 1. Already trusted
        let trustedDiag = AccessibilityPermissionDiagnostics(
            isAccessibilityTrusted: true,
            bundleIdentifier: "com.skydive.macos",
            runningAppBundlePath: "/Applications/Skydive.app",
            signature: nil,
            isRunningFromReadOnlyVolume: false,
            isAppTranslocated: false,
            isBundleWritable: true,
            hasEnsureCodesignScript: true,
            duplicateAppBundlePaths: [],
            lastTrustedDesignatedRequirement: nil,
            signatureChangedSinceLastTrust: false,
            recommendedAction: .noneNeeded
        )
        let already = try await manager.repairAccessibilityPermission(diagnostics: trustedDiag, defaults: defaults)
        XCTAssertEqual(already, .alreadyTrusted)
        XCTAssertFalse(okShell.commands.contains { $0.contains("tccutil") })

        // 2. Blocked (move to Applications)
        let blockedDiag = AccessibilityPermissionDiagnostics(
            isAccessibilityTrusted: false,
            bundleIdentifier: "com.skydive.macos",
            runningAppBundlePath: "/Volumes/Skydive/Skydive.app",
            signature: nil,
            isRunningFromReadOnlyVolume: true,
            isAppTranslocated: false,
            isBundleWritable: false,
            hasEnsureCodesignScript: false,
            duplicateAppBundlePaths: [],
            lastTrustedDesignatedRequirement: nil,
            signatureChangedSinceLastTrust: false,
            recommendedAction: .moveToApplications(reason: "Drag to /Applications")
        )
        let blocked = try await manager.repairAccessibilityPermission(diagnostics: blockedDiag, defaults: defaults)
        XCTAssertEqual(blocked, .blockedRequiresMoveToApplications(detail: "Drag to /Applications"))

        // 3. Resign & reset schedules detached script and sets single-consumption prompt flag
        let appPath = dir.appendingPathComponent("Skydive.app").path
        let resignDiag = AccessibilityPermissionDiagnostics(
            isAccessibilityTrusted: false,
            bundleIdentifier: "com.skydive.macos",
            runningAppBundlePath: appPath,
            signature: nil,
            isRunningFromReadOnlyVolume: false,
            isAppTranslocated: false,
            isBundleWritable: true,
            hasEnsureCodesignScript: true,
            duplicateAppBundlePaths: [],
            lastTrustedDesignatedRequirement: nil,
            signatureChangedSinceLastTrust: false,
            recommendedAction: .resignAndResetTCC
        )
        let resignOutcome = try await manager.repairAccessibilityPermission(
            diagnostics: resignDiag,
            launchDetachedScript: false,
            defaults: defaults
        )
        XCTAssertEqual(resignOutcome, .relaunchScheduledForResignAndReset(targetAppPath: appPath))
        XCTAssertTrue(manager.consumePendingPostRepairPromptFlag(defaults: defaults))
        XCTAssertFalse(manager.consumePendingPostRepairPromptFlag(defaults: defaults))

        // 4. Successful tccutil reset
        let resetDiag = AccessibilityPermissionDiagnostics(
            isAccessibilityTrusted: false,
            bundleIdentifier: "com.skydive.macos",
            runningAppBundlePath: appPath,
            signature: nil,
            isRunningFromReadOnlyVolume: false,
            isAppTranslocated: false,
            isBundleWritable: false,
            hasEnsureCodesignScript: false,
            duplicateAppBundlePaths: [],
            lastTrustedDesignatedRequirement: nil,
            signatureChangedSinceLastTrust: true,
            recommendedAction: .resetStaleTCC
        )
        let resetOutcome = try await manager.repairAccessibilityPermission(diagnostics: resetDiag, defaults: defaults)
        XCTAssertEqual(resetOutcome, .tccResetCompletedPromptReady(bundleIdentifier: "com.skydive.macos"))
        XCTAssertTrue(okShell.commands.contains { $0 == "/usr/bin/tccutil reset Accessibility com.skydive.macos" })

        // 5. Failing tccutil returns manual recovery command
        let failShell = MockRepairShellRunner(
            outputs: [
                "tccutil": ShellCommandResult(exitCode: 1, stdout: "", stderr: "tccutil: Failed to reset Accessibility approval status")
            ]
        )
        let failManager = AccessibilityPermissionRepairManager(shell: failShell)
        let failOutcome = try await failManager.repairAccessibilityPermission(diagnostics: resetDiag, defaults: defaults)
        if case .failed(let detail, let manualCmd) = failOutcome {
            XCTAssertTrue(detail.contains("Failed to reset"))
            XCTAssertEqual(manualCmd, "tccutil reset Accessibility com.skydive.macos")
        } else {
            XCTFail("Expected .failed outcome, got \(failOutcome)")
        }
    }

    // MARK: - DetachedAppSwapScriptBuilder.buildInPlaceResignAndResetScript

    func testBuildInPlaceResignAndResetScriptValidationAndContents() throws {
        XCTAssertThrowsError(try DetachedAppSwapScriptBuilder.buildInPlaceResignAndResetScript(targetAppPath: "/", parentPID: 10))
        XCTAssertThrowsError(try DetachedAppSwapScriptBuilder.buildInPlaceResignAndResetScript(targetAppPath: "/Applications", parentPID: 10))
        XCTAssertThrowsError(try DetachedAppSwapScriptBuilder.buildInPlaceResignAndResetScript(targetAppPath: "/tmp/Skydive", parentPID: 10))
        XCTAssertThrowsError(try DetachedAppSwapScriptBuilder.buildInPlaceResignAndResetScript(targetAppPath: "relative/Skydive.app", parentPID: 10))

        let resetScript = try DetachedAppSwapScriptBuilder.buildInPlaceResignAndResetScript(
            targetAppPath: "/Users/me/My Apps/It's Skydive.app",
            parentPID: 777,
            bundleIdentifier: "com.skydive.macos",
            resetTCC: true,
            updaterLaunchAgentLabel: "com.skydive.macos.repair.test",
            updaterPlistPath: "/tmp/repair.plist"
        )
        XCTAssertTrue(resetScript.contains("'/Users/me/My Apps/It'\\''s Skydive.app'"))
        XCTAssertTrue(resetScript.contains("PARENT_PID=777"))
        XCTAssertTrue(resetScript.contains("RESET_TCC=1"))
        XCTAssertTrue(resetScript.contains("ditto \"$TARGET_APP\" \"$RESIGN_STAGE\""))
        XCTAssertTrue(resetScript.contains("codesign --verify --deep --strict \"$RESIGN_STAGE\""))
        XCTAssertTrue(resetScript.contains("/usr/bin/tccutil reset Accessibility \"$BUNDLE_ID\""))
        XCTAssertTrue(resetScript.contains("launchctl bootout"))

        let noResetScript = try DetachedAppSwapScriptBuilder.buildInPlaceResignAndResetScript(
            targetAppPath: "/Applications/Skydive.app",
            parentPID: 778,
            resetTCC: false
        )
        XCTAssertTrue(noResetScript.contains("RESET_TCC=0"))
    }

    // MARK: - Helpers

    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-perm-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }
}

private final class MockRepairShellRunner: UpdateShellCommandRunning, @unchecked Sendable {
    private let lock = NSLock()
    private let outputs: [String: ShellCommandResult]
    private var recordedCommands: [String] = []

    var commands: [String] {
        lock.withLock { recordedCommands }
    }

    init(outputs: [String: ShellCommandResult]) {
        self.outputs = outputs
    }

    func run(
        executable: String,
        arguments: [String],
        currentDirectory: URL?,
        environment: [String: String]?
    ) async throws -> ShellCommandResult {
        let cmd = ([executable] + arguments).joined(separator: " ")
        lock.withLock { recordedCommands.append(cmd) }
        for (key, res) in outputs.sorted(by: { $0.key.count > $1.key.count }) {
            if cmd.contains(key) {
                return res
            }
        }
        return ShellCommandResult(exitCode: 0, stdout: "")
    }

    func isSwiftToolchainAvailable() async -> Bool { false }

    func spawnDetachedUpdaterScript(scriptPath: URL, updaterLabel: String, updaterPlistPath: URL?) throws {}
}
