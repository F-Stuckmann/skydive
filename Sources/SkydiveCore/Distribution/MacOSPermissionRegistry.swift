import AppKit
import ApplicationServices
import AVFoundation
import CoreGraphics
import CoreServices
import Foundation
import IOKit.hidsystem
@preconcurrency import Speech

/// Every macOS TCC permission that Skydive depends on or uses for optional features.
/// Ordered by display priority in the Menu Bar checklist and Settings Diagnostics pane.
public enum SkydivePermissionKind: String, CaseIterable, Identifiable, Codable, Sendable {
    case accessibility
    case microphone
    case inputMonitoring
    case systemAudioRecording
    case screenRecording
    case terminalAutomation
    case speechRecognition

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .accessibility: return "Accessibility"
        case .microphone: return "Microphone"
        case .inputMonitoring: return "Input Monitoring"
        case .systemAudioRecording: return "System Audio"
        case .screenRecording: return "Screen Recording"
        case .terminalAutomation: return "Terminal Automation"
        case .speechRecognition: return "Speech Recognition"
        }
    }

    public var shortReason: String {
        switch self {
        case .accessibility: return "Hotkeys, cursor & text insert"
        case .microphone: return "Voice dictation"
        case .inputMonitoring: return "Per-keyboard hotkeys"
        case .systemAudioRecording: return "Music echo cancellation"
        case .screenRecording: return "Flagged screenshots & OCR"
        case .terminalAutomation: return "Terminal tab context"
        case .speechRecognition: return "Apple Speech fallback"
        }
    }

    public var privacyAnchor: String {
        switch self {
        case .accessibility: return "Privacy_Accessibility"
        case .microphone: return "Privacy_Microphone"
        case .inputMonitoring: return "Privacy_ListenEvent"
        case .systemAudioRecording: return "Privacy_ScreenCapture"
        case .screenRecording: return "Privacy_ScreenCapture"
        case .terminalAutomation: return "Privacy_Automation"
        case .speechRecognition: return "Privacy_SpeechRecognition"
        }
    }

    /// True when the permission backs an optional enhancement and can be skipped from the Menu Bar.
    public var isOptionalFeature: Bool {
        switch self {
        case .accessibility, .microphone, .speechRecognition:
            return false
        case .inputMonitoring, .systemAudioRecording, .screenRecording, .terminalAutomation:
            return true
        }
    }

    /// Modern macOS System Settings deep link (macOS 13+).
    public var settingsURLString: String {
        "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?\(privacyAnchor)"
    }

    /// Legacy macOS System Preferences deep link fallback.
    public var legacySettingsURLString: String {
        "x-apple.systempreferences:com.apple.preference.security?\(privacyAnchor)"
    }

    public var symbolName: String {
        switch self {
        case .accessibility: return "accessibility"
        case .microphone: return "mic.fill"
        case .inputMonitoring: return "keyboard"
        case .systemAudioRecording: return "speaker.wave.2.fill"
        case .screenRecording: return "rectangle.dashed.badge.record"
        case .terminalAutomation: return "terminal.fill"
        case .speechRecognition: return "waveform.badge.mic"
        }
    }
}

/// Effective runtime authorization state for a permission entry.
public enum SkydivePermissionStatus: String, Codable, Sendable, Equatable {
    case granted
    case notDetermined
    case denied
    case notRequired

    public var isMissing: Bool {
        self == .notDetermined || self == .denied
    }
}

/// Persisted result of the last explicit user-initiated CoreAudio Process Tap probe,
/// since macOS does not expose a public non-prompting preflight API for `NSAudioCaptureUsageDescription`.
public enum SystemAudioPermissionRecordedState: String, Codable, Sendable, Equatable {
    case notRequested
    case granted
    case denied
}

/// Resolved UI-ready status entry for a single macOS permission.
public struct SkydivePermissionEntry: Sendable, Equatable, Identifiable {
    public let kind: SkydivePermissionKind
    public let status: SkydivePermissionStatus
    public let isRequiredForCoreUsage: Bool
    public let isDismissedFromMenuBar: Bool
    public let detail: String

    public init(
        kind: SkydivePermissionKind,
        status: SkydivePermissionStatus,
        isRequiredForCoreUsage: Bool,
        isDismissedFromMenuBar: Bool = false,
        detail: String = ""
    ) {
        self.kind = kind
        self.status = status
        self.isRequiredForCoreUsage = isRequiredForCoreUsage
        self.isDismissedFromMenuBar = isDismissedFromMenuBar
        self.detail = detail
    }

    public var id: String { kind.id }

    public var shouldSurfaceInMenuBar: Bool {
        status.isMissing && (isRequiredForCoreUsage || !isDismissedFromMenuBar)
    }

    public var canDismissFromMenuBar: Bool {
        !isRequiredForCoreUsage && status.isMissing
    }

    public var primaryActionLabel: String {
        switch status {
        case .denied:
            return "Settings…"
        case .notDetermined:
            switch kind {
            case .microphone, .terminalAutomation, .speechRecognition:
                return "Request"
            case .accessibility, .inputMonitoring, .systemAudioRecording, .screenRecording:
                return "Grant"
            }
        case .granted, .notRequired:
            return "Settings…"
        }
    }
}

/// Feature/runtime configuration context determining which permissions are currently active or required.
public struct SkydivePermissionPolicyContext: Sendable, Equatable {
    public var hotkeyTapActive: Bool
    public var perKeyboardOverridesEnabled: Bool
    public var musicEchoCancellationEnabled: Bool
    public var captureSystemAudioForFlagging: Bool
    public var audioDuckingEnabled: Bool
    public var appleSpeechFallbackActive: Bool
    public var isTerminalRunning: Bool
    public var dismissedOptionalPermissions: Set<SkydivePermissionKind>

    public init(
        hotkeyTapActive: Bool = true,
        perKeyboardOverridesEnabled: Bool = true,
        musicEchoCancellationEnabled: Bool = true,
        captureSystemAudioForFlagging: Bool = true,
        audioDuckingEnabled: Bool = false,
        appleSpeechFallbackActive: Bool = false,
        isTerminalRunning: Bool = false,
        dismissedOptionalPermissions: Set<SkydivePermissionKind> = []
    ) {
        self.hotkeyTapActive = hotkeyTapActive
        self.perKeyboardOverridesEnabled = perKeyboardOverridesEnabled
        self.musicEchoCancellationEnabled = musicEchoCancellationEnabled
        self.captureSystemAudioForFlagging = captureSystemAudioForFlagging
        self.audioDuckingEnabled = audioDuckingEnabled
        self.appleSpeechFallbackActive = appleSpeechFallbackActive
        self.isTerminalRunning = isTerminalRunning
        self.dismissedOptionalPermissions = dismissedOptionalPermissions
    }
}

/// Raw non-prompting OS permission signals fed into `SkydivePermissionSnapshot.resolve`.
public struct MacOSRawPermissionSignals: Sendable, Equatable {
    public var accessibilityTrusted: Bool
    public var microphoneStatus: SkydivePermissionStatus
    public var inputMonitoringStatus: SkydivePermissionStatus
    public var systemAudioRecordedState: SystemAudioPermissionRecordedState
    public var screenRecordingGranted: Bool
    public var hasPromptedScreenRecording: Bool
    public var terminalAutomationStatus: SkydivePermissionStatus?
    public var lastKnownTerminalAutomationGranted: Bool
    public var speechRecognitionStatus: SkydivePermissionStatus

    public init(
        accessibilityTrusted: Bool = true,
        microphoneStatus: SkydivePermissionStatus = .granted,
        inputMonitoringStatus: SkydivePermissionStatus = .granted,
        systemAudioRecordedState: SystemAudioPermissionRecordedState = .granted,
        screenRecordingGranted: Bool = true,
        hasPromptedScreenRecording: Bool = false,
        terminalAutomationStatus: SkydivePermissionStatus? = .granted,
        lastKnownTerminalAutomationGranted: Bool = true,
        speechRecognitionStatus: SkydivePermissionStatus = .granted
    ) {
        self.accessibilityTrusted = accessibilityTrusted
        self.microphoneStatus = microphoneStatus
        self.inputMonitoringStatus = inputMonitoringStatus
        self.systemAudioRecordedState = systemAudioRecordedState
        self.screenRecordingGranted = screenRecordingGranted
        self.hasPromptedScreenRecording = hasPromptedScreenRecording
        self.terminalAutomationStatus = terminalAutomationStatus
        self.lastKnownTerminalAutomationGranted = lastKnownTerminalAutomationGranted
        self.speechRecognitionStatus = speechRecognitionStatus
    }
}

/// Unified, ordered snapshot of every macOS permission Skydive cares about.
public struct SkydivePermissionSnapshot: Sendable, Equatable {
    public let entries: [SkydivePermissionEntry]

    public init(entries: [SkydivePermissionEntry]) {
        self.entries = entries
    }

    public static let allGranted = SkydivePermissionSnapshot(
        entries: SkydivePermissionKind.allCases.map { kind in
            SkydivePermissionEntry(
                kind: kind,
                status: .granted,
                isRequiredForCoreUsage: !kind.isOptionalFeature,
                isDismissedFromMenuBar: false,
                detail: ""
            )
        }
    )

    public func entry(for kind: SkydivePermissionKind) -> SkydivePermissionEntry {
        if let found = entries.first(where: { $0.kind == kind }) {
            return found
        }
        return SkydivePermissionEntry(
            kind: kind,
            status: .notRequired,
            isRequiredForCoreUsage: !kind.isOptionalFeature,
            isDismissedFromMenuBar: false,
            detail: ""
        )
    }

    public func status(for kind: SkydivePermissionKind) -> SkydivePermissionStatus {
        entry(for: kind).status
    }

    public var missingForMenuBar: [SkydivePermissionEntry] {
        entries.filter(\.shouldSurfaceInMenuBar)
    }

    public var missingCoreEntries: [SkydivePermissionEntry] {
        entries.filter { $0.isRequiredForCoreUsage && $0.status.isMissing }
    }

    public var missingOptionalEntries: [SkydivePermissionEntry] {
        entries.filter { !$0.isRequiredForCoreUsage && $0.status.isMissing }
    }

    public var hasAnyMissingForMenuBar: Bool {
        entries.contains(where: \.shouldSurfaceInMenuBar)
    }

    public var hasMissingCorePermissions: Bool {
        entries.contains { $0.isRequiredForCoreUsage && $0.status.isMissing }
    }

    public var hasAnyMissingInDiagnostics: Bool {
        entries.contains { $0.status.isMissing }
    }

    public static func resolve(
        signals: MacOSRawPermissionSignals,
        policy: SkydivePermissionPolicyContext
    ) -> SkydivePermissionSnapshot {
        let entries: [SkydivePermissionEntry] = SkydivePermissionKind.allCases.map { kind in
            switch kind {
            case .accessibility:
                if signals.accessibilityTrusted && policy.hotkeyTapActive {
                    return SkydivePermissionEntry(
                        kind: kind,
                        status: .granted,
                        isRequiredForCoreUsage: true,
                        isDismissedFromMenuBar: false,
                        detail: "Global hotkeys & text insertion active"
                    )
                }
                if !signals.accessibilityTrusted {
                    return SkydivePermissionEntry(
                        kind: kind,
                        status: .notDetermined,
                        isRequiredForCoreUsage: true,
                        isDismissedFromMenuBar: false,
                        detail: "Required for global hotkeys & text insertion"
                    )
                }
                return SkydivePermissionEntry(
                    kind: kind,
                    status: .denied,
                    isRequiredForCoreUsage: true,
                    isDismissedFromMenuBar: false,
                    detail: "Event tap inactive — re-grant or repair"
                )

            case .microphone:
                let detail: String
                switch signals.microphoneStatus {
                case .granted:
                    detail = "Microphone capture authorized"
                case .denied:
                    detail = "Denied — enable in System Settings"
                case .notDetermined, .notRequired:
                    detail = "Required for local voice dictation"
                }
                return SkydivePermissionEntry(
                    kind: kind,
                    status: signals.microphoneStatus == .notRequired ? .notDetermined : signals.microphoneStatus,
                    isRequiredForCoreUsage: true,
                    isDismissedFromMenuBar: false,
                    detail: detail
                )

            case .inputMonitoring:
                let dismissed = policy.dismissedOptionalPermissions.contains(kind)
                guard policy.perKeyboardOverridesEnabled else {
                    return SkydivePermissionEntry(
                        kind: kind,
                        status: .notRequired,
                        isRequiredForCoreUsage: false,
                        isDismissedFromMenuBar: false,
                        detail: "Off while per-keyboard overrides are disabled"
                    )
                }
                let detail: String
                switch signals.inputMonitoringStatus {
                case .granted:
                    detail = "Physical keyboard auto-detection enabled"
                case .denied:
                    detail = "Denied — enable in System Settings for per-keyboard detection"
                case .notDetermined, .notRequired:
                    detail = "Used to identify which physical keyboard pressed your hotkey"
                }
                return SkydivePermissionEntry(
                    kind: kind,
                    status: signals.inputMonitoringStatus == .notRequired ? .notDetermined : signals.inputMonitoringStatus,
                    isRequiredForCoreUsage: false,
                    isDismissedFromMenuBar: dismissed,
                    detail: detail
                )

            case .systemAudioRecording:
                let dismissed = policy.dismissedOptionalPermissions.contains(kind)
                guard policy.musicEchoCancellationEnabled || policy.captureSystemAudioForFlagging || policy.audioDuckingEnabled else {
                    return SkydivePermissionEntry(
                        kind: kind,
                        status: .notRequired,
                        isRequiredForCoreUsage: false,
                        isDismissedFromMenuBar: false,
                        detail: "Off while Music AEC3, audio ducking & speaker flagging are disabled"
                    )
                }
                let status: SkydivePermissionStatus
                let detail: String
                switch signals.systemAudioRecordedState {
                case .granted:
                    status = .granted
                    detail = "System audio tap authorized (AEC3 & background ducking)"
                case .denied:
                    status = .denied
                    detail = "Denied or unavailable — check Screen & System Audio Recording"
                case .notRequested:
                    status = .notDetermined
                    detail = "Needed for Music Echo Cancellation, background ducking & flagged capture"
                }
                return SkydivePermissionEntry(
                    kind: kind,
                    status: status,
                    isRequiredForCoreUsage: false,
                    isDismissedFromMenuBar: dismissed,
                    detail: detail
                )

            case .screenRecording:
                let dismissed = policy.dismissedOptionalPermissions.contains(kind)
                if signals.screenRecordingGranted {
                    return SkydivePermissionEntry(
                        kind: kind,
                        status: .granted,
                        isRequiredForCoreUsage: false,
                        isDismissedFromMenuBar: false,
                        detail: "Window screenshots & sparse-window OCR enabled"
                    )
                }
                if signals.hasPromptedScreenRecording {
                    return SkydivePermissionEntry(
                        kind: kind,
                        status: .denied,
                        isRequiredForCoreUsage: false,
                        isDismissedFromMenuBar: dismissed,
                        detail: "Denied — enable in System Settings > Screen Recording"
                    )
                }
                return SkydivePermissionEntry(
                    kind: kind,
                    status: .notDetermined,
                    isRequiredForCoreUsage: false,
                    isDismissedFromMenuBar: dismissed,
                    detail: "Used for flagged clip screenshots, visual grounding & OCR"
                )

            case .terminalAutomation:
                let dismissed = policy.dismissedOptionalPermissions.contains(kind)
                if policy.isTerminalRunning {
                    let status = signals.terminalAutomationStatus ?? .notDetermined
                    let detail: String
                    switch status {
                    case .granted:
                        detail = "Terminal.app tab inspection authorized"
                    case .denied:
                        detail = "Denied — enable Terminal under Automation in System Settings"
                    case .notDetermined, .notRequired:
                        detail = "Inspect Terminal.app tabs for context priming"
                    }
                    return SkydivePermissionEntry(
                        kind: kind,
                        status: status == .notRequired ? .notDetermined : status,
                        isRequiredForCoreUsage: false,
                        isDismissedFromMenuBar: dismissed,
                        detail: detail
                    )
                }
                if signals.lastKnownTerminalAutomationGranted {
                    return SkydivePermissionEntry(
                        kind: kind,
                        status: .granted,
                        isRequiredForCoreUsage: false,
                        isDismissedFromMenuBar: false,
                        detail: "Previously authorized for Terminal.app"
                    )
                }
                return SkydivePermissionEntry(
                    kind: kind,
                    status: .notRequired,
                    isRequiredForCoreUsage: false,
                    isDismissedFromMenuBar: false,
                    detail: "Verified automatically when Terminal runs"
                )

            case .speechRecognition:
                guard policy.appleSpeechFallbackActive else {
                    return SkydivePermissionEntry(
                        kind: kind,
                        status: .notRequired,
                        isRequiredForCoreUsage: false,
                        isDismissedFromMenuBar: false,
                        detail: "Not needed while local ANE STT is active"
                    )
                }
                let detail: String
                switch signals.speechRecognitionStatus {
                case .granted:
                    detail = "Apple Speech fallback authorized"
                case .denied:
                    detail = "Denied — enable Speech Recognition in System Settings"
                case .notDetermined, .notRequired:
                    detail = "Required while Apple Speech fallback is active"
                }
                return SkydivePermissionEntry(
                    kind: kind,
                    status: signals.speechRecognitionStatus == .notRequired ? .notDetermined : signals.speechRecognitionStatus,
                    isRequiredForCoreUsage: true,
                    isDismissedFromMenuBar: false,
                    detail: detail
                )
            }
        }
        return SkydivePermissionSnapshot(entries: entries)
    }
}

/// Persistent preferences backing permissions that macOS cannot preflight without prompting
/// (`NSAudioCaptureUsageDescription`, first-prompt Screen Recording tracking, Terminal cache,
/// and user-dismissed optional Menu Bar checklist rows).
public enum SkydivePermissionPreferences {
    public static let systemAudioStateKey = "skydive.permissions.systemAudioState"
    public static let hasPromptedScreenRecordingKey = "skydive.permissions.hasPromptedScreenRecording"
    public static let lastKnownTerminalAutomationGrantedKey = "skydive.permissions.lastKnownTerminalAutomationGranted"
    public static let dismissedOptionalKindsKey = "skydive.permissions.dismissedOptionalKinds"
    public static let lastSignatureDesignatedRequirementKey = "skydive.permissions.lastSignatureDesignatedRequirement"

    public static func systemAudioState(
        from defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) -> SystemAudioPermissionRecordedState {
        guard let raw = defaults.string(forKey: systemAudioStateKey),
              let state = SystemAudioPermissionRecordedState(rawValue: raw)
        else {
            return .notRequested
        }
        return state
    }

    public static func recordSystemAudioState(
        _ state: SystemAudioPermissionRecordedState,
        to defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) {
        defaults.set(state.rawValue, forKey: systemAudioStateKey)
    }

    public static func isSystemAudioCaptureAllowed(
        from defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) -> Bool {
        systemAudioState(from: defaults) == .granted
    }

    public static func hasPromptedScreenRecording(
        from defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) -> Bool {
        defaults.bool(forKey: hasPromptedScreenRecordingKey)
    }

    public static func setHasPromptedScreenRecording(
        _ prompted: Bool,
        to defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) {
        defaults.set(prompted, forKey: hasPromptedScreenRecordingKey)
    }

    public static func lastKnownTerminalAutomationGranted(
        from defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) -> Bool {
        defaults.bool(forKey: lastKnownTerminalAutomationGrantedKey)
    }

    public static func setLastKnownTerminalAutomationGranted(
        _ granted: Bool,
        to defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) {
        defaults.set(granted, forKey: lastKnownTerminalAutomationGrantedKey)
    }

    public static func dismissedOptionalPermissions(
        from defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) -> Set<SkydivePermissionKind> {
        let rawList = defaults.stringArray(forKey: dismissedOptionalKindsKey) ?? []
        var result: Set<SkydivePermissionKind> = []
        for raw in rawList {
            if let kind = SkydivePermissionKind(rawValue: raw), kind.isOptionalFeature {
                result.insert(kind)
            }
        }
        return result
    }

    public static func setOptionalPermission(
        _ kind: SkydivePermissionKind,
        dismissed: Bool,
        to defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) {
        guard kind.isOptionalFeature else { return }
        var current = dismissedOptionalPermissions(from: defaults)
        if dismissed {
            current.insert(kind)
        } else {
            current.remove(kind)
        }
        defaults.set(current.map(\.rawValue).sorted(), forKey: dismissedOptionalKindsKey)
    }

    /// Resets cached signature-bound permission records whenever the app bundle's designated
    /// requirement changes across rebuilds/re-signs. Returns `true` if records were invalidated.
    @discardableResult
    public static func invalidateSignatureBoundPermissionsIfNeeded(
        currentDesignatedRequirement: String?,
        defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) -> Bool {
        guard let normalized = AppCodeSignatureInfo.normalizeRequirement(currentDesignatedRequirement) else {
            return false
        }
        let previous = AppCodeSignatureInfo.normalizeRequirement(
            defaults.string(forKey: lastSignatureDesignatedRequirementKey)
        )
        defaults.set(normalized, forKey: lastSignatureDesignatedRequirementKey)
        guard let previous, previous != normalized else {
            return false
        }
        defaults.set(SystemAudioPermissionRecordedState.notRequested.rawValue, forKey: systemAudioStateKey)
        defaults.set(false, forKey: hasPromptedScreenRecordingKey)
        defaults.set(false, forKey: lastKnownTerminalAutomationGrantedKey)
        return true
    }
}

/// Non-prompting preflight and background-thread consent prompt helpers for `com.apple.Terminal` Automation.
public enum MacOSTerminalAutomationPermission {
    public static let terminalBundleIdentifier = "com.apple.Terminal"

    public static func isTerminalRunning() -> Bool {
        NSRunningApplication.runningApplications(withBundleIdentifier: terminalBundleIdentifier)
            .contains { !$0.isTerminated }
    }

    /// Queries macOS Automation TCC status for `Terminal.app` without ever prompting the user.
    /// Returns `nil` if Terminal is not running (`procNotFound`) or cannot be queried.
    public static func preflightStatusWithoutPrompt() -> SkydivePermissionStatus? {
        guard isTerminalRunning() else { return nil }
        return determinePermission(askUserIfNeeded: false)
    }

    public static func isGrantedWithoutPrompt() -> Bool {
        preflightStatusWithoutPrompt() == .granted
    }

    /// Explicitly prompts the user for Terminal.app Automation permission on a background queue
    /// (Apple documents `AEDeterminePermissionToAutomateTarget(..., askUserIfNeeded: true)` must
    /// never run on the main thread).
    public static func requestPermissionAsync() async -> SkydivePermissionStatus? {
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                let status = determinePermission(askUserIfNeeded: true)
                continuation.resume(returning: status)
            }
        }
    }

    private static func determinePermission(askUserIfNeeded: Bool) -> SkydivePermissionStatus? {
        let targetDesc = NSAppleEventDescriptor(bundleIdentifier: terminalBundleIdentifier)
        guard let aeDesc = targetDesc.aeDesc else { return nil }
        let osStatus = AEDeterminePermissionToAutomateTarget(
            aeDesc,
            OSType(typeWildCard),
            OSType(typeWildCard),
            askUserIfNeeded
        )
        switch osStatus {
        case noErr:
            return .granted
        case OSStatus(errAEEventNotPermitted):
            return .denied
        case OSStatus(errAEEventWouldRequireUserConsent):
            return .notDetermined
        case OSStatus(procNotFound):
            return nil
        default:
            return nil
        }
    }
}

/// Protocol for non-prompting macOS TCC signal collection.
public protocol MacOSPermissionProbing: Sendable {
    func probeSignals(defaults: UserDefaults) -> MacOSRawPermissionSignals
}

public extension MacOSPermissionProbing {
    func probeSignals() -> MacOSRawPermissionSignals {
        probeSignals(defaults: SkydivePreferences.sharedStore())
    }
}

/// Live, strictly non-prompting macOS permission prober safe to execute off the main thread.
public struct LiveMacOSPermissionProber: MacOSPermissionProbing, Sendable {
    public init() {}

    public func probeSignals(defaults: UserDefaults = SkydivePreferences.sharedStore()) -> MacOSRawPermissionSignals {
        let axTrusted = AXIsProcessTrusted()

        let micStatus: SkydivePermissionStatus = {
            switch AVCaptureDevice.authorizationStatus(for: .audio) {
            case .authorized: return .granted
            case .denied, .restricted: return .denied
            case .notDetermined: return .notDetermined
            @unknown default: return .notDetermined
            }
        }()

        let inputMonitoringStatus: SkydivePermissionStatus = {
            switch IOHIDCheckAccess(kIOHIDRequestTypeListenEvent) {
            case kIOHIDAccessTypeGranted: return .granted
            case kIOHIDAccessTypeDenied: return .denied
            default: return .notDetermined
            }
        }()

        let systemAudioState = SkydivePermissionPreferences.systemAudioState(from: defaults)
        let screenGranted = CGPreflightScreenCaptureAccess()
        let hasPromptedScreen = SkydivePermissionPreferences.hasPromptedScreenRecording(from: defaults)

        var lastKnownTerminalGranted = SkydivePermissionPreferences.lastKnownTerminalAutomationGranted(from: defaults)
        let terminalStatus: SkydivePermissionStatus?
        if MacOSTerminalAutomationPermission.isTerminalRunning() {
            let live = MacOSTerminalAutomationPermission.preflightStatusWithoutPrompt()
            terminalStatus = live
            if let live {
                let isGranted = (live == .granted)
                if isGranted != lastKnownTerminalGranted {
                    SkydivePermissionPreferences.setLastKnownTerminalAutomationGranted(isGranted, to: defaults)
                    lastKnownTerminalGranted = isGranted
                }
            }
        } else {
            terminalStatus = nil
        }

        let speechStatus: SkydivePermissionStatus = {
            switch SFSpeechRecognizer.authorizationStatus() {
            case .authorized: return .granted
            case .denied, .restricted: return .denied
            case .notDetermined: return .notDetermined
            @unknown default: return .notDetermined
            }
        }()

        return MacOSRawPermissionSignals(
            accessibilityTrusted: axTrusted,
            microphoneStatus: micStatus,
            inputMonitoringStatus: inputMonitoringStatus,
            systemAudioRecordedState: systemAudioState,
            screenRecordingGranted: screenGranted,
            hasPromptedScreenRecording: hasPromptedScreen,
            terminalAutomationStatus: terminalStatus,
            lastKnownTerminalAutomationGranted: lastKnownTerminalGranted,
            speechRecognitionStatus: speechStatus
        )
    }
}
