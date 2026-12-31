import AVFAudio
import Foundation
@preconcurrency import Speech
import XCTest
@testable import SkydiveCore

private struct StubAudioHardwareProbe: AudioHardwareProbing, Sendable {
    let snapshot: AudioHardwareSnapshot
    func probeHardwareSnapshot() -> AudioHardwareSnapshot { snapshot }
    func warmBluetoothVendorCache() {}
}

private final class RecordingSystemAudioTap: SystemAudioCapturing, @unchecked Sendable {
    private let lock = NSLock()
    private var _startCalls: Int = 0
    private var _stopCalls: Int = 0
    let shouldFail: Bool

    init(shouldFail: Bool = false) {
        self.shouldFail = shouldFail
    }

    var startCalls: Int {
        lock.lock()
        defer { lock.unlock() }
        return _startCalls
    }

    var stopCalls: Int {
        lock.lock()
        defer { lock.unlock() }
        return _stopCalls
    }

    func start(onMono16kChunk: @escaping @Sendable ([Float], UInt64) -> Void) throws {
        lock.lock()
        _startCalls += 1
        lock.unlock()
        if shouldFail {
            throw SpeechInputError.audioEngineFailed("Permission denied stub")
        }
    }

    func stop() {
        lock.lock()
        _stopCalls += 1
        lock.unlock()
    }
}

final class MacOSPermissionRegistryTests: XCTestCase {
    private func makeIsolatedDefaults() -> (defaults: UserDefaults, suiteName: String) {
        let suiteName = "test.skydive.permissions.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        return (defaults, suiteName)
    }

    // MARK: - Kind Metadata & URLs

    func testAllPermissionKindsHaveUniqueIDsAndValidSettingsURLs() {
        let kinds = SkydivePermissionKind.allCases
        XCTAssertEqual(kinds.count, 7)
        XCTAssertEqual(Set(kinds.map(\.id)).count, kinds.count)

        for kind in kinds {
            XCTAssertFalse(kind.title.isEmpty, "title empty for \(kind)")
            XCTAssertFalse(kind.shortReason.isEmpty, "shortReason empty for \(kind)")
            XCTAssertFalse(kind.privacyAnchor.isEmpty, "privacyAnchor empty for \(kind)")
            XCTAssertFalse(kind.symbolName.isEmpty, "symbolName empty for \(kind)")
            XCTAssertTrue(kind.settingsURLString.hasPrefix("x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?Privacy_"))
            XCTAssertTrue(kind.legacySettingsURLString.hasPrefix("x-apple.systempreferences:com.apple.preference.security?Privacy_"))
            XCTAssertTrue(kind.settingsURLString.hasSuffix(kind.privacyAnchor))
            XCTAssertTrue(kind.legacySettingsURLString.hasSuffix(kind.privacyAnchor))
            XCTAssertNotNil(URL(string: kind.settingsURLString))
            XCTAssertNotNil(URL(string: kind.legacySettingsURLString))
        }
    }

    // MARK: - Snapshot Resolution Matrix & Edge Cases

    func testAllGrantedSnapshotIsHealthy() {
        let snapshot = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(),
            policy: SkydivePermissionPolicyContext()
        )
        XCTAssertTrue(snapshot.missingForMenuBar.isEmpty)
        XCTAssertTrue(snapshot.missingCoreEntries.isEmpty)
        XCTAssertTrue(snapshot.missingOptionalEntries.isEmpty)
        XCTAssertFalse(snapshot.hasAnyMissingForMenuBar)
        XCTAssertFalse(snapshot.hasMissingCorePermissions)
        XCTAssertFalse(snapshot.hasAnyMissingInDiagnostics)
    }

    func testAccessibilityTrustedButTapInactiveIsDeniedAndCoreMissing() {
        let snapshot = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(accessibilityTrusted: true),
            policy: SkydivePermissionPolicyContext(hotkeyTapActive: false)
        )
        let entry = snapshot.entry(for: .accessibility)
        XCTAssertEqual(entry.status, .denied)
        XCTAssertTrue(entry.isRequiredForCoreUsage)
        XCTAssertTrue(entry.shouldSurfaceInMenuBar)
        XCTAssertFalse(entry.canDismissFromMenuBar)
        XCTAssertEqual(entry.primaryActionLabel, "Settings…")
        XCTAssertTrue(snapshot.hasMissingCorePermissions)
    }

    func testAccessibilityUntrustedIsNotDeterminedAndCannotBeDismissed() {
        let snapshot = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(accessibilityTrusted: false),
            policy: SkydivePermissionPolicyContext(
                hotkeyTapActive: false,
                dismissedOptionalPermissions: [.accessibility, .microphone, .speechRecognition]
            )
        )
        XCTAssertEqual(snapshot.status(for: .accessibility), .notDetermined)
        XCTAssertTrue(snapshot.entry(for: .accessibility).shouldSurfaceInMenuBar)
        XCTAssertFalse(snapshot.entry(for: .accessibility).canDismissFromMenuBar)
        XCTAssertEqual(snapshot.entry(for: .accessibility).primaryActionLabel, "Grant")
    }

    func testInputMonitoringFollowsPerKeyboardOverridesToggle() {
        let disabled = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(inputMonitoringStatus: .notDetermined),
            policy: SkydivePermissionPolicyContext(perKeyboardOverridesEnabled: false)
        )
        XCTAssertEqual(disabled.status(for: .inputMonitoring), .notRequired)
        XCTAssertFalse(disabled.hasAnyMissingForMenuBar)

        let enabledMissing = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(inputMonitoringStatus: .notDetermined),
            policy: SkydivePermissionPolicyContext(perKeyboardOverridesEnabled: true)
        )
        XCTAssertEqual(enabledMissing.status(for: .inputMonitoring), .notDetermined)
        XCTAssertTrue(enabledMissing.entry(for: .inputMonitoring).shouldSurfaceInMenuBar)
        XCTAssertTrue(enabledMissing.entry(for: .inputMonitoring).canDismissFromMenuBar)
        XCTAssertEqual(enabledMissing.entry(for: .inputMonitoring).primaryActionLabel, "Grant")

        let enabledDenied = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(inputMonitoringStatus: .denied),
            policy: SkydivePermissionPolicyContext(perKeyboardOverridesEnabled: true)
        )
        XCTAssertEqual(enabledDenied.status(for: .inputMonitoring), .denied)
        XCTAssertEqual(enabledDenied.entry(for: .inputMonitoring).primaryActionLabel, "Settings…")
    }

    func testSystemAudioNotRequiredOnlyWhenBothAECAndFlaggingAreDisabled() {
        let bothOff = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(systemAudioRecordedState: .notRequested),
            policy: SkydivePermissionPolicyContext(
                musicEchoCancellationEnabled: false,
                captureSystemAudioForFlagging: false
            )
        )
        XCTAssertEqual(bothOff.status(for: .systemAudioRecording), .notRequired)
        XCTAssertFalse(bothOff.hasAnyMissingInDiagnostics)

        let aecOnly = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(systemAudioRecordedState: .notRequested),
            policy: SkydivePermissionPolicyContext(
                musicEchoCancellationEnabled: true,
                captureSystemAudioForFlagging: false
            )
        )
        XCTAssertEqual(aecOnly.status(for: .systemAudioRecording), .notDetermined)
        XCTAssertTrue(aecOnly.entry(for: .systemAudioRecording).shouldSurfaceInMenuBar)

        let flaggingOnly = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(systemAudioRecordedState: .denied),
            policy: SkydivePermissionPolicyContext(
                musicEchoCancellationEnabled: false,
                captureSystemAudioForFlagging: true
            )
        )
        XCTAssertEqual(flaggingOnly.status(for: .systemAudioRecording), .denied)
        XCTAssertEqual(flaggingOnly.entry(for: .systemAudioRecording).primaryActionLabel, "Settings…")
        XCTAssertTrue(flaggingOnly.entry(for: .systemAudioRecording).canDismissFromMenuBar)
    }

    func testScreenRecordingTransitionsNotDeterminedToDeniedAfterPrompt() {
        let beforePrompt = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(screenRecordingGranted: false, hasPromptedScreenRecording: false),
            policy: SkydivePermissionPolicyContext()
        )
        XCTAssertEqual(beforePrompt.status(for: .screenRecording), .notDetermined)
        XCTAssertEqual(beforePrompt.entry(for: .screenRecording).primaryActionLabel, "Grant")

        let afterPromptDenied = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(screenRecordingGranted: false, hasPromptedScreenRecording: true),
            policy: SkydivePermissionPolicyContext()
        )
        XCTAssertEqual(afterPromptDenied.status(for: .screenRecording), .denied)
        XCTAssertEqual(afterPromptDenied.entry(for: .screenRecording).primaryActionLabel, "Settings…")

        let granted = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(screenRecordingGranted: true, hasPromptedScreenRecording: true),
            policy: SkydivePermissionPolicyContext()
        )
        XCTAssertEqual(granted.status(for: .screenRecording), .granted)
        XCTAssertFalse(granted.hasAnyMissingInDiagnostics)
    }

    func testTerminalAutomationRespectsRunningStateAndCachedGrant() {
        let notRunningNeverGranted = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(terminalAutomationStatus: nil, lastKnownTerminalAutomationGranted: false),
            policy: SkydivePermissionPolicyContext(isTerminalRunning: false)
        )
        XCTAssertEqual(notRunningNeverGranted.status(for: .terminalAutomation), .notRequired)
        XCTAssertFalse(notRunningNeverGranted.hasAnyMissingForMenuBar)

        let notRunningPreviouslyGranted = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(terminalAutomationStatus: nil, lastKnownTerminalAutomationGranted: true),
            policy: SkydivePermissionPolicyContext(isTerminalRunning: false)
        )
        XCTAssertEqual(notRunningPreviouslyGranted.status(for: .terminalAutomation), .granted)

        let runningNilFallsBackToNotDetermined = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(terminalAutomationStatus: nil, lastKnownTerminalAutomationGranted: false),
            policy: SkydivePermissionPolicyContext(isTerminalRunning: true)
        )
        XCTAssertEqual(runningNilFallsBackToNotDetermined.status(for: .terminalAutomation), .notDetermined)
        XCTAssertEqual(runningNilFallsBackToNotDetermined.entry(for: .terminalAutomation).primaryActionLabel, "Request")

        let runningDenied = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(terminalAutomationStatus: .denied, lastKnownTerminalAutomationGranted: false),
            policy: SkydivePermissionPolicyContext(isTerminalRunning: true)
        )
        XCTAssertEqual(runningDenied.status(for: .terminalAutomation), .denied)
        XCTAssertTrue(runningDenied.entry(for: .terminalAutomation).shouldSurfaceInMenuBar)
    }

    func testSpeechRecognitionRequiredOnlyWhenAppleSpeechFallbackActive() {
        let aneActive = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(speechRecognitionStatus: .denied),
            policy: SkydivePermissionPolicyContext(appleSpeechFallbackActive: false)
        )
        XCTAssertEqual(aneActive.status(for: .speechRecognition), .notRequired)
        XCTAssertFalse(aneActive.hasAnyMissingInDiagnostics)
        XCTAssertFalse(aneActive.hasMissingCorePermissions)

        let fallbackActive = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(speechRecognitionStatus: .notDetermined),
            policy: SkydivePermissionPolicyContext(
                appleSpeechFallbackActive: true,
                dismissedOptionalPermissions: [.speechRecognition]
            )
        )
        let entry = fallbackActive.entry(for: .speechRecognition)
        XCTAssertEqual(entry.status, .notDetermined)
        XCTAssertTrue(entry.isRequiredForCoreUsage)
        XCTAssertTrue(entry.shouldSurfaceInMenuBar)
        XCTAssertFalse(entry.canDismissFromMenuBar)
        XCTAssertTrue(fallbackActive.hasMissingCorePermissions)
    }

    func testDismissingOptionalPermissionHidesFromMenuBarOnly() {
        let snapshot = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(
                inputMonitoringStatus: .notDetermined,
                systemAudioRecordedState: .notRequested,
                screenRecordingGranted: false
            ),
            policy: SkydivePermissionPolicyContext(
                dismissedOptionalPermissions: [.inputMonitoring, .screenRecording]
            )
        )
        XCTAssertEqual(snapshot.missingForMenuBar.map(\.kind), [.systemAudioRecording])
        XCTAssertTrue(snapshot.hasAnyMissingForMenuBar)
        XCTAssertFalse(snapshot.hasMissingCorePermissions)
        XCTAssertTrue(snapshot.hasAnyMissingInDiagnostics)
        XCTAssertEqual(snapshot.missingOptionalEntries.count, 3)
        XCTAssertTrue(snapshot.entry(for: .inputMonitoring).isDismissedFromMenuBar)
        XCTAssertTrue(snapshot.entry(for: .screenRecording).isDismissedFromMenuBar)
    }

    // MARK: - Persisted Preferences & Signature Invalidation

    func testPreferencesRoundTripAndRejectCoreDismissals() {
        let (defaults, suite) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        XCTAssertEqual(SkydivePermissionPreferences.systemAudioState(from: defaults), .notRequested)
        XCTAssertFalse(SkydivePermissionPreferences.isSystemAudioCaptureAllowed(from: defaults))

        SkydivePermissionPreferences.recordSystemAudioState(.granted, to: defaults)
        XCTAssertTrue(SkydivePermissionPreferences.isSystemAudioCaptureAllowed(from: defaults))

        SkydivePermissionPreferences.recordSystemAudioState(.denied, to: defaults)
        XCTAssertFalse(SkydivePermissionPreferences.isSystemAudioCaptureAllowed(from: defaults))

        SkydivePermissionPreferences.setHasPromptedScreenRecording(true, to: defaults)
        XCTAssertTrue(SkydivePermissionPreferences.hasPromptedScreenRecording(from: defaults))

        SkydivePermissionPreferences.setLastKnownTerminalAutomationGranted(true, to: defaults)
        XCTAssertTrue(SkydivePermissionPreferences.lastKnownTerminalAutomationGranted(from: defaults))

        // Core permissions cannot be persisted as dismissed.
        SkydivePermissionPreferences.setOptionalPermission(.accessibility, dismissed: true, to: defaults)
        SkydivePermissionPreferences.setOptionalPermission(.microphone, dismissed: true, to: defaults)
        SkydivePermissionPreferences.setOptionalPermission(.speechRecognition, dismissed: true, to: defaults)
        XCTAssertTrue(SkydivePermissionPreferences.dismissedOptionalPermissions(from: defaults).isEmpty)

        // Optional permissions persist and clear cleanly.
        SkydivePermissionPreferences.setOptionalPermission(.screenRecording, dismissed: true, to: defaults)
        SkydivePermissionPreferences.setOptionalPermission(.systemAudioRecording, dismissed: true, to: defaults)
        XCTAssertEqual(
            SkydivePermissionPreferences.dismissedOptionalPermissions(from: defaults),
            [.screenRecording, .systemAudioRecording]
        )
        SkydivePermissionPreferences.setOptionalPermission(.screenRecording, dismissed: false, to: defaults)
        XCTAssertEqual(
            SkydivePermissionPreferences.dismissedOptionalPermissions(from: defaults),
            [.systemAudioRecording]
        )
    }

    func testInvalidateSignatureBoundPermissionsResetsOnlyOnChangedRequirement() {
        let (defaults, suite) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        SkydivePermissionPreferences.recordSystemAudioState(.granted, to: defaults)
        SkydivePermissionPreferences.setHasPromptedScreenRecording(true, to: defaults)
        SkydivePermissionPreferences.setLastKnownTerminalAutomationGranted(true, to: defaults)

        // Nil or blank requirement is a safe no-op.
        XCTAssertFalse(
            SkydivePermissionPreferences.invalidateSignatureBoundPermissionsIfNeeded(
                currentDesignatedRequirement: nil,
                defaults: defaults
            )
        )
        XCTAssertFalse(
            SkydivePermissionPreferences.invalidateSignatureBoundPermissionsIfNeeded(
                currentDesignatedRequirement: "   ",
                defaults: defaults
            )
        )

        // First recorded requirement stores baseline without wiping cached grants.
        XCTAssertFalse(
            SkydivePermissionPreferences.invalidateSignatureBoundPermissionsIfNeeded(
                currentDesignatedRequirement: "identifier \"com.skydive.macos\" and certificate leaf = H\"aaa\"",
                defaults: defaults
            )
        )
        XCTAssertTrue(SkydivePermissionPreferences.isSystemAudioCaptureAllowed(from: defaults))

        // Whitespace-equivalent requirement does not invalidate.
        XCTAssertFalse(
            SkydivePermissionPreferences.invalidateSignatureBoundPermissionsIfNeeded(
                currentDesignatedRequirement: "  identifier \"com.skydive.macos\"   and certificate leaf = H\"aaa\"\n",
                defaults: defaults
            )
        )
        XCTAssertTrue(SkydivePermissionPreferences.isSystemAudioCaptureAllowed(from: defaults))

        // Changed requirement resets all signature-bound permission caches.
        XCTAssertTrue(
            SkydivePermissionPreferences.invalidateSignatureBoundPermissionsIfNeeded(
                currentDesignatedRequirement: "identifier \"com.skydive.macos\" and certificate leaf = H\"bbb\"",
                defaults: defaults
            )
        )
        XCTAssertEqual(SkydivePermissionPreferences.systemAudioState(from: defaults), .notRequested)
        XCTAssertFalse(SkydivePermissionPreferences.hasPromptedScreenRecording(from: defaults))
        XCTAssertFalse(SkydivePermissionPreferences.lastKnownTerminalAutomationGranted(from: defaults))
    }

    // MARK: - Runtime Usage Guards (Zero Mid-Usage Prompts)

    func testVoiceCaptureThrowsPermissionDeniedWhenMicrophoneUnauthorized() {
        let router = AudioInputRouter(
            probe: StubAudioHardwareProbe(
                snapshot: AudioHardwareSnapshot(
                    devices: [],
                    defaultInputDeviceID: nil,
                    defaultOutputDeviceID: nil,
                    isClamshellClosed: false
                )
            )
        )
        let tap = RecordingSystemAudioTap()
        let capture = VoiceProcessingAudioCapture(
            router: router,
            canPreinitializeHardwareMic: { false },
            isMicrophoneAuthorized: { false },
            isSystemAudioTapAuthorized: { true },
            onSystemAudioTapPermissionFailure: nil,
            systemAudioTapFactory: { tap }
        )

        XCTAssertThrowsError(
            try capture.startBuffers { _ in }
        ) { error in
            guard case SpeechInputError.permissionDenied = error else {
                XCTFail("Expected SpeechInputError.permissionDenied, got \(error)")
                return
            }
        }
        XCTAssertEqual(tap.startCalls, 0)
    }

    func testVoiceCaptureSkipsSystemAudioTapWhenUnauthorized() {
        let builtInMic = AudioDeviceDescriptor(
            deviceID: 42,
            name: "MacBook Pro Microphone",
            uid: "BuiltInMic",
            transport: .builtIn,
            inputChannelCount: 1,
            outputChannelCount: 0
        )
        let speakers = AudioDeviceDescriptor(
            deviceID: 43,
            name: "MacBook Pro Speakers",
            uid: "BuiltInSpk",
            transport: .builtIn,
            inputChannelCount: 0,
            outputChannelCount: 2
        )
        let router = AudioInputRouter(
            probe: StubAudioHardwareProbe(
                snapshot: AudioHardwareSnapshot(
                    devices: [builtInMic, speakers],
                    defaultInputDeviceID: builtInMic.deviceID,
                    defaultOutputDeviceID: speakers.deviceID,
                    isClamshellClosed: false
                )
            )
        )
        let tap = RecordingSystemAudioTap()
        let capture = VoiceProcessingAudioCapture(
            router: router,
            canPreinitializeHardwareMic: { false },
            isMicrophoneAuthorized: { true },
            isSystemAudioTapAuthorized: { false },
            onSystemAudioTapPermissionFailure: nil,
            systemAudioTapFactory: { tap }
        )

        // Even if hardware start fails in a headless test runner, the tap must never be started.
        try? capture.startBuffers(
            captureSystemAudioForFlagging: true,
            musicEchoCancellationEnabled: true,
            onSystemOutputSamples: { _, _ in },
            onBuffer: { _ in }
        )
        capture.stop()
        XCTAssertEqual(tap.startCalls, 0)
    }

    func testScreenCaptureProviderReturnsNilImmediatelyWithoutPermission() async {
        let provider = ScreenCaptureKitProvider(hasScreenCapturePermission: { false })
        let byID = await provider.captureWindowPNG(windowID: 12345)
        let front = await provider.captureFrontmostWindowPNG()
        XCTAssertNil(byID)
        XCTAssertNil(front)
    }

    func testTerminalSurfaceProviderGuardsAutomationWithoutPermission() async {
        let provider = MacOSTerminalSurfaceProvider(hasTerminalAutomationPermission: { false })
        let tabs = await provider.listTerminalTabs()
        XCTAssertTrue(tabs.allSatisfy { $0.appBundleID != "com.apple.Terminal" })

        do {
            try await provider.openCommandInNewTerminalTab(command: "echo test")
            XCTFail("Expected TerminalSurfaceError.permissionRequired")
        } catch let error as TerminalSurfaceError {
            guard case .permissionRequired = error else {
                XCTFail("Expected permissionRequired, got \(error)")
                return
            }
        } catch {
            XCTFail("Unexpected error type: \(error)")
        }
    }

    func testAppleSpeechBackendThrowsPermissionDeniedWithoutPrompting() async {
        for status: SFSpeechRecognizerAuthorizationStatus in [.notDetermined, .denied, .restricted] {
            let backend = AppleSpeechAnalyzerBackend(speechAuthorizationStatus: { status })
            do {
                try await backend.startListening(
                    captureMode: .continuousVAD,
                    requireEchoCancellation: false,
                    onEvent: { _ in }
                )
                XCTFail("Expected permissionDenied for status \(status)")
            } catch let error as SpeechInputError {
                guard case .permissionDenied = error else {
                    XCTFail("Expected permissionDenied for status \(status), got \(error)")
                    return
                }
            } catch {
                XCTFail("Unexpected error for status \(status): \(error)")
            }
        }
    }

    func testAudioDuckingSurfacesSystemAudioRecordingPermission() {
        let signals = MacOSRawPermissionSignals(systemAudioRecordedState: .notRequested)

        // When AEC3, flagging, AND ducking are all off -> not required
        let allOff = SkydivePermissionSnapshot.resolve(
            signals: signals,
            policy: SkydivePermissionPolicyContext(
                musicEchoCancellationEnabled: false,
                captureSystemAudioForFlagging: false,
                audioDuckingEnabled: false
            )
        )
        XCTAssertEqual(allOff.status(for: .systemAudioRecording), .notRequired)

        // When ONLY audioDuckingEnabled is true -> surfaced in menu bar as notDetermined
        let duckOnly = SkydivePermissionSnapshot.resolve(
            signals: signals,
            policy: SkydivePermissionPolicyContext(
                musicEchoCancellationEnabled: false,
                captureSystemAudioForFlagging: false,
                audioDuckingEnabled: true
            )
        )
        let entry = duckOnly.entry(for: .systemAudioRecording)
        XCTAssertEqual(entry.status, .notDetermined)
        XCTAssertTrue(entry.shouldSurfaceInMenuBar)
        XCTAssertTrue(entry.detail.localizedCaseInsensitiveContains("ducking"))
    }
}
