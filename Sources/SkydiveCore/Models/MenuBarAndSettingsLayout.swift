import Foundation

/// Tabs displayed inside the dedicated native `Skydive Settings` window.
public enum SkydiveSettingsTab: String, CaseIterable, Identifiable, Sendable {
    case dictation
    case voiceAndVocabulary
    case hotkeys
    case modelsAndUpdates
    case diagnostics

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .dictation: return "Dictation & Audio"
        case .voiceAndVocabulary: return "Voice & Vocabulary"
        case .hotkeys: return "Hotkeys"
        case .modelsAndUpdates: return "Models & Updates"
        case .diagnostics: return "Diagnostics & Permissions"
        }
    }

    public var shortTitle: String {
        switch self {
        case .dictation: return "Dictation"
        case .voiceAndVocabulary: return "Voice & Vocab"
        case .hotkeys: return "Hotkeys"
        case .modelsAndUpdates: return "Models & Updates"
        case .diagnostics: return "Diagnostics"
        }
    }

    public var symbolName: String {
        switch self {
        case .dictation: return "waveform"
        case .voiceAndVocabulary: return "speaker.wave.2"
        case .hotkeys: return "keyboard"
        case .modelsAndUpdates: return "arrow.down.circle"
        case .diagnostics: return "stethoscope"
        }
    }
}

/// Visual severity for the Settings badge dot in the menu bar header and Settings tab bar.
public enum SettingsIndicatorSeverity: Equatable, Sendable {
    case none
    case info
    case warning
}

/// Single highest-priority conditional banner surfaced in the ultra-minimal Proposal A menu bar.
public enum MenuBarAttentionBanner: Equatable, Sendable {
    case permissionsMissing([SkydivePermissionEntry])
    case updateInProgress(message: String, fraction: Double)
    case modelDownloadInProgress(message: String, fraction: Double)
    case missingDefaultModels(count: Int)
    case updateAvailable(label: String)

    public var targetTab: SkydiveSettingsTab {
        switch self {
        case .permissionsMissing:
            return .diagnostics
        case .updateInProgress, .modelDownloadInProgress, .missingDefaultModels, .updateAvailable:
            return .modelsAndUpdates
        }
    }

    public var severity: SettingsIndicatorSeverity {
        switch self {
        case .permissionsMissing, .missingDefaultModels:
            return .warning
        case .updateInProgress, .modelDownloadInProgress, .updateAvailable:
            return .info
        }
    }
}

/// Input snapshot evaluated by `MenuBarAttentionResolver` to decide which banner (if any) to show.
public struct MenuBarAttentionState: Equatable, Sendable {
    public var permissionSnapshot: SkydivePermissionSnapshot
    public var isCheckingOrUpdating: Bool
    public var updateMessage: String
    public var updateFraction: Double
    public var isDownloadingModels: Bool
    public var modelDownloadMessage: String
    public var modelDownloadFraction: Double
    public var missingDefaultModelCount: Int
    public var hasAvailableUpdate: Bool
    public var availableUpdateLabel: String

    public init(
        permissionSnapshot: SkydivePermissionSnapshot = .allGranted,
        isCheckingOrUpdating: Bool = false,
        updateMessage: String = "",
        updateFraction: Double = 0,
        isDownloadingModels: Bool = false,
        modelDownloadMessage: String = "",
        modelDownloadFraction: Double = 0,
        missingDefaultModelCount: Int = 0,
        hasAvailableUpdate: Bool = false,
        availableUpdateLabel: String = ""
    ) {
        self.permissionSnapshot = permissionSnapshot
        self.isCheckingOrUpdating = isCheckingOrUpdating
        self.updateMessage = updateMessage
        self.updateFraction = updateFraction
        self.isDownloadingModels = isDownloadingModels
        self.modelDownloadMessage = modelDownloadMessage
        self.modelDownloadFraction = modelDownloadFraction
        self.missingDefaultModelCount = missingDefaultModelCount
        self.hasAvailableUpdate = hasAvailableUpdate
        self.availableUpdateLabel = availableUpdateLabel
    }
}

/// Resolves the highest-priority actionable banner and Settings indicator severity for the menu bar.
public enum MenuBarAttentionResolver {
    public static func resolve(_ state: MenuBarAttentionState) -> MenuBarAttentionBanner? {
        let missingPermissions = state.permissionSnapshot.missingForMenuBar
        if !missingPermissions.isEmpty {
            return .permissionsMissing(missingPermissions)
        }
        if state.isCheckingOrUpdating {
            let trimmed = state.updateMessage.trimmingCharacters(in: .whitespacesAndNewlines)
            return .updateInProgress(
                message: trimmed.isEmpty ? "Updating Skydive…" : trimmed,
                fraction: clampedFraction(state.updateFraction)
            )
        }
        if state.isDownloadingModels {
            let trimmed = state.modelDownloadMessage.trimmingCharacters(in: .whitespacesAndNewlines)
            return .modelDownloadInProgress(
                message: trimmed.isEmpty ? "Downloading models…" : trimmed,
                fraction: clampedFraction(state.modelDownloadFraction)
            )
        }
        if state.missingDefaultModelCount > 0 {
            return .missingDefaultModels(count: state.missingDefaultModelCount)
        }
        if state.hasAvailableUpdate {
            let trimmed = state.availableUpdateLabel.trimmingCharacters(in: .whitespacesAndNewlines)
            return .updateAvailable(label: trimmed.isEmpty ? "Update available" : trimmed)
        }
        return nil
    }

    public static func indicatorSeverity(for state: MenuBarAttentionState) -> SettingsIndicatorSeverity {
        resolve(state)?.severity ?? .none
    }

    public static func defaultTab(for state: MenuBarAttentionState) -> SkydiveSettingsTab {
        resolve(state)?.targetTab ?? .dictation
    }

    private static func clampedFraction(_ value: Double) -> Double {
        guard value.isFinite else { return 0 }
        return min(1, max(0, value))
    }
}

/// Clamped initial and minimum dimensions for the native `Skydive Settings` window.
public struct SettingsWindowDimensions: Equatable, Sendable {
    public var width: Double
    public var height: Double
    public var minWidth: Double
    public var minHeight: Double

    public init(width: Double, height: Double, minWidth: Double, minHeight: Double) {
        self.width = width
        self.height = height
        self.minWidth = minWidth
        self.minHeight = minHeight
    }
}

/// Resolved content dimensions for the `Skydive Settings` window.
public struct SettingsWindowSize: Equatable, Sendable {
    public var width: Double
    public var height: Double

    public init(width: Double, height: Double) {
        self.width = width
        self.height = height
    }
}

/// Screen-aware sizing policy keeping the Menu Bar popover and Settings window fully readable
/// on small laptops and heavily zoomed macOS displays.
public enum MenuBarPopoverSizingPolicy {
    public static let popoverWidth: Double = 340
    public static let pinnedChromeReserveHeight: Double = 104
    public static let screenVerticalMargin: Double = 64
    public static let maxPopoverHeightCap: Double = 560
    public static let minScrollBodyHeight: Double = 140
    public static let defaultScrollBodyFallbackHeight: Double = 260

    public static let idealSettingsWidth: Double = 720
    public static let idealSettingsHeight: Double = 580
    public static let idealSettingsMinWidth: Double = 560
    public static let idealSettingsMinHeight: Double = 400
    public static let settingsHorizontalMargin: Double = 40
    public static let settingsVerticalMargin: Double = 60

    public static func maxScrollBodyHeight(screenVisibleHeight: Double?) -> Double {
        guard let screenVisibleHeight, screenVisibleHeight.isFinite, screenVisibleHeight > 0 else {
            return maxPopoverHeightCap - pinnedChromeReserveHeight
        }
        let availableForPopover = max(180.0, screenVisibleHeight - screenVerticalMargin)
        let cappedTotal = min(maxPopoverHeightCap, availableForPopover)
        return max(80.0, cappedTotal - pinnedChromeReserveHeight)
    }

    public static func resolveScrollContainerHeight(
        measuredContentHeight: Double,
        screenVisibleHeight: Double?
    ) -> Double {
        let maxBody = maxScrollBodyHeight(screenVisibleHeight: screenVisibleHeight)
        guard measuredContentHeight.isFinite, measuredContentHeight > 0 else {
            return min(defaultScrollBodyFallbackHeight, maxBody)
        }
        return min(measuredContentHeight, maxBody)
    }

    public static func settingsWindowDimensions(
        screenVisibleWidth: Double?,
        screenVisibleHeight: Double?
    ) -> SettingsWindowDimensions {
        let validWidth = screenVisibleWidth.flatMap { ($0.isFinite && $0 > 0) ? $0 : nil }
        let validHeight = screenVisibleHeight.flatMap { ($0.isFinite && $0 > 0) ? $0 : nil }

        let width: Double
        if let validWidth {
            width = min(idealSettingsWidth, max(360, validWidth - settingsHorizontalMargin))
        } else {
            width = idealSettingsWidth
        }

        let height: Double
        if let validHeight {
            height = min(idealSettingsHeight, max(300, validHeight - settingsVerticalMargin))
        } else {
            height = idealSettingsHeight
        }

        return SettingsWindowDimensions(
            width: width,
            height: height,
            minWidth: min(idealSettingsMinWidth, width),
            minHeight: min(idealSettingsMinHeight, height)
        )
    }

    public static func resolvedSettingsContentSize(
        currentWidth: Double,
        currentHeight: Double,
        screenVisibleWidth: Double?,
        screenVisibleHeight: Double?
    ) -> SettingsWindowSize {
        let dims = settingsWindowDimensions(
            screenVisibleWidth: screenVisibleWidth,
            screenVisibleHeight: screenVisibleHeight
        )
        let validScreenWidth = screenVisibleWidth.flatMap { ($0.isFinite && $0 > 0) ? $0 : nil }
        let validScreenHeight = screenVisibleHeight.flatMap { ($0.isFinite && $0 > 0) ? $0 : nil }

        let maxUsableWidth = validScreenWidth.map { max(dims.minWidth, $0 - settingsHorizontalMargin) } ?? .greatestFiniteMagnitude
        let maxUsableHeight = validScreenHeight.map { max(dims.minHeight, $0 - settingsVerticalMargin) } ?? .greatestFiniteMagnitude

        let resolvedWidth: Double
        if !currentWidth.isFinite || currentWidth < dims.minWidth {
            resolvedWidth = dims.width
        } else {
            resolvedWidth = min(currentWidth, maxUsableWidth)
        }

        let resolvedHeight: Double
        if !currentHeight.isFinite || currentHeight < dims.minHeight {
            resolvedHeight = dims.height
        } else {
            resolvedHeight = min(currentHeight, maxUsableHeight)
        }

        return SettingsWindowSize(width: resolvedWidth, height: resolvedHeight)
    }
}

/// Formats the unflagged transcription retention countdown shown in diagnostics.
public enum RetentionCountdownFormatter {
    public static func format(remainingSeconds: Int) -> String {
        if remainingSeconds <= 0 {
            return "Expiring…"
        }
        let minutes = remainingSeconds / 60
        let seconds = remainingSeconds % 60
        if minutes > 0 {
            return String(format: "Auto-deletes in %dm %02ds", minutes, seconds)
        }
        return "Auto-deletes in \(seconds)s"
    }
}
