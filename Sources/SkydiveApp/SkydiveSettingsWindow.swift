import AppKit
import AVFoundation
import Combine
import SkydiveCore
import SwiftUI

/// Returns the screen containing the mouse cursor, falling back to `NSScreen.main` or the first screen.
@MainActor
func activeScreenForCursor() -> NSScreen? {
    let mouse = NSEvent.mouseLocation
    return NSScreen.screens.first(where: { $0.frame.contains(mouse) })
        ?? NSScreen.main
        ?? NSScreen.screens.first
}

/// Switches back to `.accessory` (menu-bar-only) only when no other standard titled window remains visible.
@MainActor
func restoreAccessoryPolicyIfNoStandardWindowsVisible(excluding closingWindow: NSWindow?) {
    let hasOtherVisibleStandardWindow = NSApp.windows.contains { other in
        other !== closingWindow
            && other.isVisible
            && other.styleMask.contains(.titled)
            && !(other is NSPanel)
    }
    if !hasOtherVisibleStandardWindow {
        NSApp.setActivationPolicy(.accessory)
    }
}

/// Action callbacks consumed by the dedicated `Skydive Settings` window.
public struct SkydiveSettingsActions {
    public let onOpenCuratorWindow: (String?) -> Void
    public let onRequestPermission: (SkydivePermissionKind) -> Void
    public let onOpenPermissionSettings: (SkydivePermissionKind) -> Void
    public let onVerifySystemAudioPermission: () -> Void
    public let onDismissOptionalPermission: (SkydivePermissionKind) -> Void
    public let onRestoreOptionalPermission: (SkydivePermissionKind) -> Void
    public let onRefreshPermissions: () -> Void
    public let onRepairAccessibility: () -> Void
    public let onStartHotkeyRecording: (HotkeyRecordingTarget) -> Void
    public let onCancelHotkeyRecording: () -> Void
    public let onResetActionHotkey: (SkydiveHotkeyTrigger) -> Void
    public let onAssignPendingCapture: (AttachedKeyboardInfo) -> Void
    public let onRemoveKeyboardOverride: (KeyboardDeviceIdentifier) -> Void
    public let onUpdateHotkeyOptions: (Bool?, Bool?) -> Void
    public let onResetAllHotkeys: () -> Void
    public let onRefreshKeyboards: () -> Void
    public let onSelectUpdateChannel: (UpdateChannel) -> Void
    public let onCheckAndUpdate: () -> Void
    public let onCancelUpdate: () -> Void
    public let onDownloadDefaultModels: (Bool) -> Void
    public let onCancelModelDownload: () -> Void
    public let onOpenModelsFolder: () -> Void
    public let onCopyPerfReport: () -> Void
    public let onExportPerfReport: () -> Void

    public init(
        onOpenCuratorWindow: @escaping (String?) -> Void,
        onRequestPermission: @escaping (SkydivePermissionKind) -> Void,
        onOpenPermissionSettings: @escaping (SkydivePermissionKind) -> Void,
        onVerifySystemAudioPermission: @escaping () -> Void,
        onDismissOptionalPermission: @escaping (SkydivePermissionKind) -> Void,
        onRestoreOptionalPermission: @escaping (SkydivePermissionKind) -> Void,
        onRefreshPermissions: @escaping () -> Void,
        onRepairAccessibility: @escaping () -> Void,
        onStartHotkeyRecording: @escaping (HotkeyRecordingTarget) -> Void,
        onCancelHotkeyRecording: @escaping () -> Void,
        onResetActionHotkey: @escaping (SkydiveHotkeyTrigger) -> Void,
        onAssignPendingCapture: @escaping (AttachedKeyboardInfo) -> Void,
        onRemoveKeyboardOverride: @escaping (KeyboardDeviceIdentifier) -> Void,
        onUpdateHotkeyOptions: @escaping (Bool?, Bool?) -> Void,
        onResetAllHotkeys: @escaping () -> Void,
        onRefreshKeyboards: @escaping () -> Void,
        onSelectUpdateChannel: @escaping (UpdateChannel) -> Void,
        onCheckAndUpdate: @escaping () -> Void,
        onCancelUpdate: @escaping () -> Void,
        onDownloadDefaultModels: @escaping (Bool) -> Void,
        onCancelModelDownload: @escaping () -> Void,
        onOpenModelsFolder: @escaping () -> Void,
        onCopyPerfReport: @escaping () -> Void,
        onExportPerfReport: @escaping () -> Void
    ) {
        self.onOpenCuratorWindow = onOpenCuratorWindow
        self.onRequestPermission = onRequestPermission
        self.onOpenPermissionSettings = onOpenPermissionSettings
        self.onVerifySystemAudioPermission = onVerifySystemAudioPermission
        self.onDismissOptionalPermission = onDismissOptionalPermission
        self.onRestoreOptionalPermission = onRestoreOptionalPermission
        self.onRefreshPermissions = onRefreshPermissions
        self.onRepairAccessibility = onRepairAccessibility
        self.onStartHotkeyRecording = onStartHotkeyRecording
        self.onCancelHotkeyRecording = onCancelHotkeyRecording
        self.onResetActionHotkey = onResetActionHotkey
        self.onAssignPendingCapture = onAssignPendingCapture
        self.onRemoveKeyboardOverride = onRemoveKeyboardOverride
        self.onUpdateHotkeyOptions = onUpdateHotkeyOptions
        self.onResetAllHotkeys = onResetAllHotkeys
        self.onRefreshKeyboards = onRefreshKeyboards
        self.onSelectUpdateChannel = onSelectUpdateChannel
        self.onCheckAndUpdate = onCheckAndUpdate
        self.onCancelUpdate = onCancelUpdate
        self.onDownloadDefaultModels = onDownloadDefaultModels
        self.onCancelModelDownload = onCancelModelDownload
        self.onOpenModelsFolder = onOpenModelsFolder
        self.onCopyPerfReport = onCopyPerfReport
        self.onExportPerfReport = onExportPerfReport
    }
}

/// Shared tab-selection state for the `Skydive Settings` window so deep links can jump directly to any tab.
@MainActor
public final class SkydiveSettingsState: ObservableObject {
    @Published public var selectedTab: SkydiveSettingsTab = .dictation

    public init(selectedTab: SkydiveSettingsTab = .dictation) {
        self.selectedTab = selectedTab
    }
}

/// Dedicated native macOS window housing all low-level Skydive configuration, hotkeys, voice/vocabulary,
/// updates/models, diagnostics, permissions repair, recent transcriptions, and performance telemetry.
@MainActor
public final class SkydiveSettingsWindowController: NSWindowController, NSWindowDelegate {
    public let settingsState: SkydiveSettingsState
    private let viewModel: SkydiveViewModel
    private let onCancelHotkeyRecording: () -> Void

    public init(
        viewModel: SkydiveViewModel,
        actions: SkydiveSettingsActions,
        initialTab: SkydiveSettingsTab = .dictation
    ) {
        let state = SkydiveSettingsState(selectedTab: initialTab)
        self.settingsState = state
        self.viewModel = viewModel
        self.onCancelHotkeyRecording = actions.onCancelHotkeyRecording

        let visible = activeScreenForCursor()?.visibleFrame
        let dims = MenuBarPopoverSizingPolicy.settingsWindowDimensions(
            screenVisibleWidth: visible.map { Double($0.width) },
            screenVisibleHeight: visible.map { Double($0.height) }
        )

        let rootView = SkydiveSettingsView(
            viewModel: viewModel,
            settingsState: state,
            actions: actions
        )
        let hostingController = NSHostingController(rootView: rootView)
        hostingController.sizingOptions = []
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: dims.width, height: dims.height),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "Skydive Settings"
        window.contentViewController = hostingController
        window.contentMinSize = NSSize(width: dims.minWidth, height: dims.minHeight)
        window.setContentSize(NSSize(width: dims.width, height: dims.height))
        window.isReleasedWhenClosed = false
        window.center()

        super.init(window: window)
        window.delegate = self
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    public func show(tab: SkydiveSettingsTab? = nil) {
        if let tab {
            settingsState.selectedTab = tab
        }
        clampWindowToActiveScreen()
        NSApp.setActivationPolicy(.regular)
        showWindow(nil)
        window?.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func clampWindowToActiveScreen() {
        guard let window, let visible = activeScreenForCursor()?.visibleFrame else { return }
        let dims = MenuBarPopoverSizingPolicy.settingsWindowDimensions(
            screenVisibleWidth: Double(visible.width),
            screenVisibleHeight: Double(visible.height)
        )
        let currentContentSize = window.contentView?.frame.size ?? window.contentLayoutRect.size
        let resolved = MenuBarPopoverSizingPolicy.resolvedSettingsContentSize(
            currentWidth: Double(currentContentSize.width),
            currentHeight: Double(currentContentSize.height),
            screenVisibleWidth: Double(visible.width),
            screenVisibleHeight: Double(visible.height)
        )
        window.contentMinSize = NSSize(width: dims.minWidth, height: dims.minHeight)
        if abs(Double(currentContentSize.width) - resolved.width) > 1
            || abs(Double(currentContentSize.height) - resolved.height) > 1
        {
            window.setContentSize(NSSize(width: resolved.width, height: resolved.height))
        }
        var frame = window.frame
        let fitsHorizontally = frame.width <= visible.width
        let fitsVertically = frame.height <= visible.height
        let isOffscreen = !visible.intersects(frame)
        if isOffscreen {
            window.center()
            frame = window.frame
        }
        if fitsHorizontally {
            frame.origin.x = min(max(frame.origin.x, visible.minX), visible.maxX - frame.width)
        } else {
            frame.origin.x = visible.minX
        }
        if fitsVertically {
            frame.origin.y = min(max(frame.origin.y, visible.minY), visible.maxY - frame.height)
        } else {
            frame.origin.y = visible.minY
        }
        window.setFrameOrigin(frame.origin)
    }

    public func windowWillClose(_ notification: Notification) {
        if viewModel.isRecordingHotkey {
            onCancelHotkeyRecording()
        }
        restoreAccessoryPolicyIfNoStandardWindowsVisible(excluding: window)
    }
}

/// Tabbed SwiftUI content view for the `Skydive Settings` window.
public struct SkydiveSettingsView: View {
    @ObservedObject var viewModel: SkydiveViewModel
    @ObservedObject var settingsState: SkydiveSettingsState
    let actions: SkydiveSettingsActions

    @State private var newVocabularyDraft: String = ""
    @State private var vocabularyFeedback: String?
    @State private var speechSpeedDraft: Double = Double(SpeechOutputPreferences.defaultSpeed)
    @State private var isEditingSpeedSlider: Bool = false
    @State private var speechVolumeDraft: Double = Double(SpeechOutputPreferences.defaultVolume)
    @State private var isEditingVolumeSlider: Bool = false
    @State private var audioDuckLevelDraft: Double = Double(SystemAudioDuckingPreferences.defaultDuckLevel)
    @State private var isEditingDuckLevelSlider: Bool = false
    @State private var contextSizeDraft: Double = Double(WindowContextBudget.defaultMaxCharacters)
    @State private var isEditingContextSlider: Bool = false

    public init(
        viewModel: SkydiveViewModel,
        settingsState: SkydiveSettingsState,
        actions: SkydiveSettingsActions
    ) {
        self.viewModel = viewModel
        self.settingsState = settingsState
        self.actions = actions
    }

    public var body: some View {
        HStack(spacing: 0) {
            sidebar
            Divider()
            VStack(spacing: 0) {
                detailHeader
                Divider()
                ScrollView(.vertical, showsIndicators: true) {
                    VStack(alignment: .leading, spacing: 14) {
                        switch settingsState.selectedTab {
                        case .dictation:
                            dictationTabContent
                        case .voiceAndVocabulary:
                            voiceAndVocabularyTabContent
                        case .hotkeys:
                            hotkeysTabContent
                        case .modelsAndUpdates:
                            modelsAndUpdatesTabContent
                        case .diagnostics:
                            diagnosticsTabContent
                        }
                    }
                    .padding(16)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(nsColor: .windowBackgroundColor))
        .onAppear {
            contextSizeDraft = Double(viewModel.state.windowContextMaxCharacters)
            speechSpeedDraft = Double(viewModel.state.speechSpeed)
            speechVolumeDraft = Double(viewModel.state.speechVolume)
            audioDuckLevelDraft = Double(viewModel.state.audioDuckLevel)
            actions.onRefreshKeyboards()
            actions.onRefreshPermissions()
            Task {
                _ = await viewModel.orchestrator.purgeExpiredUnflaggedTranscriptionsIfNeeded()
                _ = await viewModel.orchestrator.reloadCustomVocabulary()
            }
        }
        .onChange(of: settingsState.selectedTab) { oldTab, newTab in
            if oldTab == .hotkeys && newTab != .hotkeys && viewModel.isRecordingHotkey {
                actions.onCancelHotkeyRecording()
            }
            switch newTab {
            case .voiceAndVocabulary:
                Task { _ = await viewModel.orchestrator.reloadCustomVocabulary() }
            case .hotkeys:
                actions.onRefreshKeyboards()
            case .diagnostics:
                actions.onRefreshPermissions()
                Task { _ = await viewModel.orchestrator.refreshRecentTranscriptions() }
            case .dictation, .modelsAndUpdates:
                break
            }
        }
        .onChange(of: viewModel.state.windowContextMaxCharacters) { _, newValue in
            if !isEditingContextSlider {
                contextSizeDraft = Double(newValue)
            }
        }
        .onChange(of: viewModel.state.speechSpeed) { _, newValue in
            if !isEditingSpeedSlider {
                speechSpeedDraft = Double(newValue)
            }
        }
        .onChange(of: viewModel.state.speechVolume) { _, newValue in
            if !isEditingVolumeSlider {
                speechVolumeDraft = Double(newValue)
            }
        }
        .onChange(of: viewModel.state.audioDuckLevel) { _, newValue in
            if !isEditingDuckLevelSlider {
                audioDuckLevelDraft = Double(newValue)
            }
        }
        .onDisappear {
            if viewModel.isRecordingHotkey {
                actions.onCancelHotkeyRecording()
            }
        }
    }

    // MARK: - Sidebar Navigation

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Image(systemName: "waveform.circle.fill")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(Color.accentColor)
                Text("Skydive")
                    .font(.system(size: 13.5, weight: .bold))
                Spacer(minLength: 4)
                Text(viewModel.appVersionString)
                    .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1.5)
                    .background(Color.primary.opacity(0.08), in: Capsule())
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 10)
            .padding(.top, 14)
            .padding(.bottom, 10)

            ForEach(SkydiveSettingsTab.allCases) { tab in
                sidebarButton(tab)
            }

            Spacer(minLength: 0)
        }
        .padding(.horizontal, 8)
        .frame(width: 192)
        .frame(maxHeight: .infinity, alignment: .top)
        .background(Color(nsColor: .controlBackgroundColor).opacity(0.55))
    }

    private func sidebarButton(_ tab: SkydiveSettingsTab) -> some View {
        let isSelected = settingsState.selectedTab == tab
        let badgeColor = tabBadgeColor(tab)

        return Button {
            settingsState.selectedTab = tab
        } label: {
            HStack(spacing: 8) {
                Image(systemName: tab.symbolName)
                    .font(.system(size: 12, weight: isSelected ? .semibold : .medium))
                    .frame(width: 16)
                Text(tab.shortTitle)
                    .font(.system(size: 12, weight: isSelected ? .semibold : .regular))
                    .lineLimit(1)
                Spacer(minLength: 4)
                if let badgeColor {
                    Circle()
                        .fill(badgeColor)
                        .frame(width: 6, height: 6)
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 7)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                isSelected ? Color.accentColor.opacity(0.16) : Color.clear,
                in: RoundedRectangle(cornerRadius: 7, style: .continuous)
            )
            .foregroundStyle(isSelected ? Color.accentColor : Color.primary)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(tab.title)
    }

    private var detailHeader: some View {
        HStack(spacing: 8) {
            Image(systemName: settingsState.selectedTab.symbolName)
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(Color.accentColor)
            Text(settingsState.selectedTab.title)
                .font(.system(size: 15, weight: .semibold))
            Spacer()
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private func tabBadgeColor(_ tab: SkydiveSettingsTab) -> Color? {
        switch tab {
        case .modelsAndUpdates:
            if viewModel.hasMissingDefaultModels { return .orange }
            if viewModel.hasAvailableUpdate || viewModel.isCheckingOrUpdating || viewModel.isDownloadingModels {
                return .accentColor
            }
            return nil
        case .diagnostics:
            if viewModel.permissionSnapshot.hasAnyMissingInDiagnostics || !viewModel.hotkeyTapActive {
                return .orange
            }
            return nil
        case .dictation, .voiceAndVocabulary, .hotkeys:
            return nil
        }
    }

    // MARK: - Section Card Helper

    private func settingsCard<Content: View>(
        title: String,
        symbol: String,
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 6) {
                Image(systemName: symbol)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(Color.accentColor)
                Text(title)
                    .font(.system(size: 12.5, weight: .semibold))
            }
            content()
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.primary.opacity(0.035), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .stroke(Color.primary.opacity(0.08), lineWidth: 1)
        )
    }

    // MARK: - Tab 1: Dictation & Audio

    private var dictationTabContent: some View {
        VStack(alignment: .leading, spacing: 14) {
            settingsCard(title: "Dictation Mode", symbol: "mic.fill") {
                Picker(
                    "Delivery Mode",
                    selection: Binding(
                        get: { viewModel.state.deliveryMode },
                        set: { newMode in
                            viewModel.orchestrator.setDeliveryMode(newMode)
                        }
                    )
                ) {
                    Text("Direct Dictation").tag(DictationDeliveryMode.directCursorDictation)
                    Text("Agent + Dictation").tag(DictationDeliveryMode.agentAndDictation)
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                if viewModel.state.deliveryMode == .directCursorDictation {
                    Toggle(
                        "LLM Cleanup (Qwen3-1.7B filler/stutter polish)",
                        isOn: Binding(
                            get: { viewModel.state.speechRefinementEnabled },
                            set: { enabled in
                                viewModel.orchestrator.setSpeechRefinementEnabled(enabled)
                                Task { _ = await viewModel.orchestrator.probeStackHealth() }
                            }
                        )
                    )
                    .toggleStyle(.switch)
                    .controlSize(.small)
                    .font(.system(size: 11.5))
                } else {
                    Picker(
                        "Interaction Mode",
                        selection: Binding(
                            get: { viewModel.state.mode },
                            set: { newMode in
                                Task { await viewModel.orchestrator.setMode(newMode) }
                            }
                        )
                    ) {
                        Text("Guided · Hotkey").tag(InteractionMode.guidedHotkey)
                        Text("Live · Hands-Free").tag(InteractionMode.liveHandsFree)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                }
            }

            settingsCard(title: "Context Priming & Speech Engine", symbol: "cpu") {
                Toggle(
                    isOn: Binding(
                        get: { viewModel.state.windowContextLLMEnabled },
                        set: { enabled in
                            viewModel.orchestrator.setWindowContextLLMEnabled(enabled)
                            viewModel.refreshModelStatuses()
                        }
                    )
                ) {
                    HStack(spacing: 6) {
                        Text("Window Context LLM (priming)")
                            .font(.system(size: 11.5))
                        Text(viewModel.state.windowContextLLMEnabled ? "ON" : "0 MB")
                            .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(
                                (viewModel.state.windowContextLLMEnabled ? Color.accentColor : Color.green).opacity(0.16),
                                in: Capsule()
                            )
                            .foregroundStyle(viewModel.state.windowContextLLMEnabled ? Color.accentColor : Color.green)
                    }
                }
                .toggleStyle(.switch)
                .controlSize(.small)

                if viewModel.state.windowContextLLMEnabled {
                    windowContextSizeControl
                }

                Divider().opacity(0.5)

                whisperGPUAccelerationControl
            }

            settingsCard(title: "Audio & Echo Cancellation", symbol: "waveform.path") {
                systemAudioFlaggingControl

                Divider().opacity(0.5)

                statusRow(
                    label: "Mic Input",
                    value: viewModel.audioInputRouteSummary,
                    ok: viewModel.microphoneStatus == .authorized
                )
            }

            backgroundAudioDuckingCard
        }
    }

    private var backgroundAudioDuckingCard: some View {
        let anyDuckEnabled = viewModel.state.duckDuringDictation || viewModel.state.duckDuringReading
        let displayedLevel = SystemAudioDuckingPreferences.clampLevel(Float(audioDuckLevelDraft))
        let levelPct = Int((displayedLevel * 100.0).rounded())
        let isDefaultLevel = abs(displayedLevel - SystemAudioDuckingPreferences.defaultDuckLevel) <= 0.005

        return settingsCard(title: "Background Audio Ducking", symbol: "speaker.wave.1.fill") {
            Toggle(
                "Duck background audio while dictating",
                isOn: Binding(
                    get: { viewModel.state.duckDuringDictation },
                    set: { enabled in
                        viewModel.orchestrator.setDuckDuringDictation(enabled)
                        actions.onRefreshPermissions()
                    }
                )
            )
            .toggleStyle(.switch)
            .controlSize(.small)
            .font(.system(size: 11.5))

            Toggle(
                "Duck background audio while reading",
                isOn: Binding(
                    get: { viewModel.state.duckDuringReading },
                    set: { enabled in
                        viewModel.orchestrator.setDuckDuringReading(enabled)
                        actions.onRefreshPermissions()
                    }
                )
            )
            .toggleStyle(.switch)
            .controlSize(.small)
            .font(.system(size: 11.5))

            Divider().opacity(0.5)

            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Text("Background volume when ducked")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text(levelPct == 0 ? "Mute" : "\(levelPct)%")
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundStyle(.secondary)
                    if !isDefaultLevel {
                        Button("Reset") {
                            let def = SystemAudioDuckingPreferences.defaultDuckLevel
                            audioDuckLevelDraft = Double(def)
                            viewModel.orchestrator.setAudioDuckLevel(def)
                        }
                        .buttonStyle(.borderless)
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(Color.accentColor)
                    }
                }

                Slider(
                    value: Binding(
                        get: { audioDuckLevelDraft },
                        set: { newValue in
                            audioDuckLevelDraft = newValue
                            let committed = SystemAudioDuckingPreferences.clampLevel(Float(newValue))
                            viewModel.orchestrator.setAudioDuckLevel(committed)
                        }
                    ),
                    in: Double(SystemAudioDuckingPreferences.minDuckLevel)...Double(SystemAudioDuckingPreferences.maxDuckLevel),
                    step: Double(SystemAudioDuckingPreferences.duckLevelStep),
                    onEditingChanged: { editing in
                        isEditingDuckLevelSlider = editing
                    }
                )
                .controlSize(.small)
                .disabled(!anyDuckEnabled)

                HStack(spacing: 5) {
                    ForEach(SystemAudioDuckingPreferences.duckLevelPresets, id: \.self) { preset in
                        let isSelected = abs(displayedLevel - preset) <= 0.015
                        let label = preset == 0 ? "Mute" : "\(Int((preset * 100.0).rounded()))%"
                        Button {
                            audioDuckLevelDraft = Double(preset)
                            viewModel.orchestrator.setAudioDuckLevel(preset)
                        } label: {
                            Text(label)
                                .font(.system(size: 10, weight: isSelected ? .bold : .medium, design: .monospaced))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 4)
                                .background(
                                    isSelected ? Color.accentColor.opacity(0.20) : Color.primary.opacity(0.05),
                                    in: RoundedRectangle(cornerRadius: 5)
                                )
                                .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)
                        }
                        .buttonStyle(.plain)
                        .disabled(!anyDuckEnabled)
                    }
                }
            }
            .opacity(anyDuckEnabled ? 1.0 : 0.5)

            Text("Lowers other apps universally on MacBook speakers and Bluetooth A2DP (no HFP quality drop) while keeping Skydive's reading voice at full volume.")
                .font(.system(size: 10))
                .foregroundStyle(.tertiary)
        }
    }

    private var windowContextSizeControl: some View {
        let displayedChars = WindowContextBudget.clamp(Int(contextSizeDraft.rounded()))
        let estTokens = WindowContextBudget.estimatedTokens(forCharacters: displayedChars)
        return VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Text("Window Context Size")
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                Text("\(displayedChars) chars (~\(estTokens) tok)")
                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(.secondary)
                if displayedChars != WindowContextBudget.defaultMaxCharacters {
                    Button("Reset") {
                        let def = WindowContextBudget.defaultMaxCharacters
                        contextSizeDraft = Double(def)
                        viewModel.orchestrator.setWindowContextMaxCharacters(def)
                    }
                    .buttonStyle(.borderless)
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(Color.accentColor)
                    .help("Reset window context size to default (\(WindowContextBudget.defaultMaxCharacters) chars)")
                }
            }

            Slider(
                value: $contextSizeDraft,
                in: Double(WindowContextBudget.minCharacters)...Double(WindowContextBudget.maxCharacters),
                step: Double(WindowContextBudget.stepCharacters),
                onEditingChanged: { editing in
                    isEditingContextSlider = editing
                    if !editing {
                        let committed = WindowContextBudget.clamp(Int(contextSizeDraft.rounded()))
                        contextSizeDraft = Double(committed)
                        viewModel.orchestrator.setWindowContextMaxCharacters(committed)
                    }
                }
            )
            .controlSize(.small)

            Text("Raw window text summarized for ASR priming (default: \(WindowContextBudget.defaultMaxCharacters) chars).")
                .font(.system(size: 10))
                .foregroundStyle(.tertiary)
        }
        .padding(.top, 2)
    }

    private var whisperGPUAccelerationControl: some View {
        let enabled = viewModel.state.whisperGPUAccelerationEnabled
        return VStack(alignment: .leading, spacing: 3) {
            Toggle(
                isOn: Binding(
                    get: { viewModel.state.whisperGPUAccelerationEnabled },
                    set: { newValue in
                        viewModel.orchestrator.setWhisperGPUAccelerationEnabled(newValue)
                    }
                )
            ) {
                HStack(spacing: 6) {
                    Text("GPU Acceleration (Speech Encoder)")
                        .font(.system(size: 11.5))
                    Text(enabled ? "GPU+ANE" : "0% GPU")
                        .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(
                            (enabled ? Color.orange : Color.green).opacity(0.16),
                            in: Capsule()
                        )
                        .foregroundStyle(enabled ? Color.orange : Color.green)
                }
            }
            .toggleStyle(.switch)
            .controlSize(.small)

            Text(
                enabled
                    ? "Hybrid GPU encoder + ANE decoder for lowest latency (~160–200 ms faster)."
                    : "Pure ANE (0% GPU) encoder + decoder. Turn on for lowest latency."
            )
            .font(.system(size: 10))
            .foregroundStyle(.tertiary)
        }
    }

    private var systemAudioFlaggingControl: some View {
        let aecEnabled = viewModel.state.musicEchoCancellationEnabled
        let aecAvailable = viewModel.state.musicEchoCancellationAvailable
        let badgeText = !aecAvailable ? "Unavailable" : (aecEnabled ? "Active" : "Off")
        let badgeColor: Color = !aecAvailable ? .orange : (aecEnabled ? .green : .secondary)

        return VStack(alignment: .leading, spacing: 5) {
            Toggle(
                isOn: Binding(
                    get: { viewModel.state.musicEchoCancellationEnabled },
                    set: { enabled in
                        viewModel.orchestrator.setMusicEchoCancellationEnabled(enabled)
                        actions.onRefreshPermissions()
                    }
                )
            ) {
                HStack(spacing: 6) {
                    Text("Music Echo Cancellation (AEC3)")
                        .font(.system(size: 11.5))
                    Text(badgeText)
                        .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(badgeColor.opacity(0.16), in: Capsule())
                        .foregroundStyle(badgeColor)
                }
            }
            .toggleStyle(.switch)
            .controlSize(.small)

            Text("Cancels Mac speaker music via linear AEC3 + utterance VAD gate. Auto-bypassed on Bluetooth.")
                .font(.system(size: 10))
                .foregroundStyle(.tertiary)

            Toggle(
                isOn: Binding(
                    get: { viewModel.state.captureSystemAudioForFlagging },
                    set: { enabled in
                        viewModel.orchestrator.setCaptureSystemAudioForFlagging(enabled)
                        actions.onRefreshPermissions()
                    }
                )
            ) {
                Text("Capture speaker audio on flag (for AEC eval)")
                    .font(.system(size: 11.5))
            }
            .toggleStyle(.switch)
            .controlSize(.small)
            .padding(.top, 2)

            Text("Saves aligned playback audio only on flagged turns; auto-purged if unflagged.")
                .font(.system(size: 10))
                .foregroundStyle(.tertiary)
        }
    }

    // MARK: - Tab 2: Voice & Vocabulary

    private var readingVolumeControl: some View {
        let displayedVolume = SpeechOutputPreferences.clampVolume(Float(speechVolumeDraft))
        let volumePct = Int((displayedVolume * 100.0).rounded())
        let isDefaultVolume = abs(displayedVolume - SpeechOutputPreferences.defaultVolume) <= 0.005

        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: volumePct == 0 ? "speaker.slash.fill" : "speaker.wave.2.fill")
                    .font(.system(size: 10.5))
                    .foregroundStyle(.secondary)
                Text("Reading Volume")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                Text("\(volumePct)%")
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundStyle(.secondary)
                if !isDefaultVolume {
                    Button("Reset") {
                        let def = SpeechOutputPreferences.defaultVolume
                        speechVolumeDraft = Double(def)
                        viewModel.orchestrator.setSpeechVolume(def)
                    }
                    .buttonStyle(.borderless)
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(Color.accentColor)
                }
            }

            Slider(
                value: Binding(
                    get: { speechVolumeDraft },
                    set: { newValue in
                        speechVolumeDraft = newValue
                        let committed = SpeechOutputPreferences.clampVolume(Float(newValue))
                        viewModel.orchestrator.setSpeechVolume(committed)
                    }
                ),
                in: Double(SpeechOutputPreferences.minVolume)...Double(SpeechOutputPreferences.maxVolume),
                step: Double(SpeechOutputPreferences.volumeStep),
                onEditingChanged: { editing in
                    isEditingVolumeSlider = editing
                }
            )
            .controlSize(.small)

            HStack(spacing: 5) {
                ForEach(SpeechOutputPreferences.volumePresets, id: \.self) { preset in
                    let isSelected = abs(displayedVolume - preset) <= 0.015
                    Button {
                        speechVolumeDraft = Double(preset)
                        viewModel.orchestrator.setSpeechVolume(preset)
                    } label: {
                        Text("\(Int((preset * 100.0).rounded()))%")
                            .font(.system(size: 10, weight: isSelected ? .bold : .medium, design: .monospaced))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 4)
                            .background(
                                isSelected ? Color.accentColor.opacity(0.20) : Color.primary.opacity(0.05),
                                in: RoundedRectangle(cornerRadius: 5)
                            )
                            .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)
                    }
                    .buttonStyle(.plain)
                }
            }
        }
    }

    private var voiceAndVocabularyTabContent: some View {
        let displayedSpeed = Double(SpeechOutputPreferences.clampSpeed(Float(speechSpeedDraft)))
        let speedLabel = String(format: "%.2fx", displayedSpeed)
        let voices = viewModel.state.availableSpeechVoices
        let femaleVoices = voices.filter { $0.group == "Female" }
        let maleVoices = voices.filter { $0.group == "Male" }
        let customVoices = voices.filter { $0.group != "Female" && $0.group != "Male" }
        let isDefaultSpeed = abs(displayedSpeed - Double(SpeechOutputPreferences.defaultSpeed)) <= 0.005
        let terms = viewModel.state.customVocabularyTerms

        return VStack(alignment: .leading, spacing: 14) {
            settingsCard(title: "Voice & Reading Speed", symbol: "speaker.wave.2.fill") {
                HStack(spacing: 6) {
                    Text("\(viewModel.state.speechVoice) · \(speedLabel)")
                        .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button {
                        Task { await viewModel.orchestrator.previewSpeechVoice() }
                    } label: {
                        Label(
                            viewModel.state.isSpeaking ? "Stop" : "Test Voice",
                            systemImage: viewModel.state.isSpeaking ? "stop.fill" : "play.fill"
                        )
                        .font(.system(size: 10.5, weight: .semibold))
                    }
                    .buttonStyle(.bordered)
                    .tint(viewModel.state.isSpeaking ? .orange : .accentColor)
                    .controlSize(.small)
                }

                if !femaleVoices.isEmpty {
                    voiceRow(title: "Female", options: femaleVoices)
                }
                if !maleVoices.isEmpty {
                    voiceRow(title: "Male", options: maleVoices)
                }
                if !customVoices.isEmpty {
                    Picker(
                        "Custom Voice",
                        selection: Binding(
                            get: { viewModel.state.speechVoice },
                            set: { viewModel.orchestrator.setSpeechVoice($0) }
                        )
                    ) {
                        ForEach(customVoices) { opt in
                            Text(opt.label).tag(opt.id)
                        }
                    }
                    .pickerStyle(.menu)
                    .controlSize(.small)
                }

                Divider().opacity(0.5)

                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 6) {
                        Text("Speed")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text(speedLabel)
                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                            .foregroundStyle(.secondary)
                        if !isDefaultSpeed {
                            Button("Reset") {
                                let def = SpeechOutputPreferences.defaultSpeed
                                speechSpeedDraft = Double(def)
                                viewModel.orchestrator.setSpeechSpeed(def)
                            }
                            .buttonStyle(.borderless)
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(Color.accentColor)
                        }
                    }

                    Slider(
                        value: $speechSpeedDraft,
                        in: Double(SpeechOutputPreferences.minSpeed)...Double(SpeechOutputPreferences.maxSpeed),
                        step: Double(SpeechOutputPreferences.speedStep),
                        onEditingChanged: { editing in
                            isEditingSpeedSlider = editing
                            if !editing {
                                let committed = SpeechOutputPreferences.clampSpeed(Float(speechSpeedDraft))
                                speechSpeedDraft = Double(committed)
                                viewModel.orchestrator.setSpeechSpeed(committed)
                            }
                        }
                    )
                    .controlSize(.small)

                    HStack(spacing: 5) {
                        ForEach(SpeechOutputPreferences.speedPresets, id: \.self) { preset in
                            let isSelected = abs(displayedSpeed - Double(preset)) <= 0.015
                            Button {
                                speechSpeedDraft = Double(preset)
                                viewModel.orchestrator.setSpeechSpeed(preset)
                            } label: {
                                Text(String(format: "%.2fx", preset))
                                    .font(.system(size: 10, weight: isSelected ? .bold : .medium, design: .monospaced))
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 4)
                                    .background(
                                        isSelected ? Color.accentColor.opacity(0.20) : Color.primary.opacity(0.05),
                                        in: RoundedRectangle(cornerRadius: 5)
                                    )
                                    .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }

                Divider().opacity(0.5)

                readingVolumeControl

                Text("Active backend: \(viewModel.state.activeSpeechOutputBackendName)")
                    .font(.system(size: 10))
                    .foregroundStyle(.tertiary)
                    .lineLimit(1)
            }

            settingsCard(title: "Custom Vocabulary", symbol: "text.book.closed.fill") {
                HStack {
                    Text("Prioritized in ASR biasing & LLM Cleanup (~/.skydive/vocabulary.txt).")
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text(terms.isEmpty ? "Empty" : "\(terms.count) \(terms.count == 1 ? "term" : "terms")")
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(.secondary)
                }

                HStack(spacing: 6) {
                    TextField("Add term(s), e.g. LLM, LLMs, macq", text: $newVocabularyDraft)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 11.5))
                        .onSubmit {
                            addCustomVocabularyFromDraft()
                        }

                    Button {
                        addCustomVocabularyFromDraft()
                    } label: {
                        Image(systemName: "plus")
                            .font(.system(size: 11, weight: .bold))
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(newVocabularyDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    .help("Add term(s) to custom vocabulary")
                }

                if !terms.isEmpty {
                    VocabularyChipFlowLayout(spacing: 6) {
                        ForEach(terms, id: \.self) { term in
                            HStack(spacing: 4) {
                                Text(term)
                                    .font(.system(size: 10.5, weight: .medium))
                                    .lineLimit(1)
                                Button {
                                    removeCustomVocabularyTerm(term)
                                } label: {
                                    Image(systemName: "xmark")
                                        .font(.system(size: 8.5, weight: .bold))
                                        .foregroundStyle(.secondary)
                                }
                                .buttonStyle(.plain)
                                .help("Remove \"\(term)\"")
                            }
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3.5)
                            .background(Color.accentColor.opacity(0.12), in: Capsule())
                            .overlay(
                                Capsule()
                                    .stroke(Color.accentColor.opacity(0.25), lineWidth: 0.75)
                            )
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.vertical, 2)
                } else {
                    Text("No custom terms yet. Add acronyms, product names, or domain jargon above.")
                        .font(.system(size: 10.5))
                        .foregroundStyle(.tertiary)
                }

                if let feedback = vocabularyFeedback {
                    Text(feedback)
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                }

                HStack(spacing: 8) {
                    Button {
                        do {
                            let url = try viewModel.orchestrator.ensureCustomVocabularyFileExists()
                            NSWorkspace.shared.open(url)
                            vocabularyFeedback = "Opened \(url.lastPathComponent)."
                        } catch {
                            vocabularyFeedback = "Could not open file: \(error.localizedDescription)"
                        }
                    } label: {
                        Label("Edit File…", systemImage: "doc.text")
                            .font(.system(size: 10.5, weight: .medium))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button {
                        Task {
                            let count = await viewModel.orchestrator.reloadCustomVocabulary().count
                            vocabularyFeedback = "Reloaded \(count) \(count == 1 ? "term" : "terms")."
                        }
                    } label: {
                        Label("Reload", systemImage: "arrow.clockwise")
                            .font(.system(size: 10.5, weight: .medium))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Spacer()
                }
            }
        }
    }

    private func voiceRow(title: String, options: [SpeechVoiceOption]) -> some View {
        HStack(spacing: 5) {
            Text(title)
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(.tertiary)
                .frame(width: 46, alignment: .leading)
            ForEach(options) { option in
                let isSelected = viewModel.state.speechVoice.caseInsensitiveCompare(option.id) == .orderedSame
                Button {
                    viewModel.orchestrator.setSpeechVoice(option.id)
                } label: {
                    Text(option.id)
                        .font(.system(size: 10.5, weight: isSelected ? .bold : .medium, design: .monospaced))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 4)
                        .background(
                            isSelected ? Color.accentColor : Color.primary.opacity(0.06),
                            in: RoundedRectangle(cornerRadius: 5)
                        )
                        .foregroundStyle(isSelected ? Color.white : Color.primary)
                }
                .buttonStyle(.plain)
                .help(option.label)
            }
        }
    }

    private func addCustomVocabularyFromDraft() {
        let draft = newVocabularyDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !draft.isEmpty else { return }
        newVocabularyDraft = ""
        Task {
            do {
                let added = try await viewModel.orchestrator.addCustomVocabularyTerms(from: draft)
                if added.isEmpty {
                    vocabularyFeedback = "Already in custom vocabulary."
                } else {
                    vocabularyFeedback = "Added \(added.joined(separator: ", "))."
                }
            } catch {
                vocabularyFeedback = "Failed to save: \(error.localizedDescription)"
            }
        }
    }

    private func removeCustomVocabularyTerm(_ term: String) {
        Task {
            do {
                _ = try await viewModel.orchestrator.removeCustomVocabularyTerm(term)
                vocabularyFeedback = "Removed \"\(term)\"."
            } catch {
                vocabularyFeedback = "Failed to remove: \(error.localizedDescription)"
            }
        }
    }

    // MARK: - Tab 3: Hotkeys

    private var hotkeysTabContent: some View {
        VStack(alignment: .leading, spacing: 14) {
            if !viewModel.hotkeyTapActive {
                HStack(spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                    Text("Grant Accessibility permission to enable and record global hotkeys.")
                        .font(.system(size: 11))
                    Spacer()
                    Button("Open Diagnostics") {
                        settingsState.selectedTab = .diagnostics
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
                .padding(10)
                .background(Color.orange.opacity(0.10), in: RoundedRectangle(cornerRadius: 8))
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(Color.orange.opacity(0.28), lineWidth: 1)
                )
            }

            settingsCard(title: "Action Hotkeys (Click & Press to Change)", symbol: "keyboard") {
                VStack(alignment: .leading, spacing: 5) {
                    ForEach(SkydiveHotkeyTrigger.configurableActions, id: \.rawValue) { action in
                        actionHotkeyRow(action)
                    }
                }

                if let feedback = viewModel.hotkeyStatusFeedback, !feedback.isEmpty {
                    Text(feedback)
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(viewModel.pendingManualKeyboardCapture != nil ? .orange : .secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            settingsCard(title: "Per-Keyboard Dictation Overrides", symbol: "laptopcomputer") {
                Button {
                    if viewModel.isRecordingHotkey && viewModel.recordingTarget == .autoDetectPrimaryKeyboard {
                        actions.onCancelHotkeyRecording()
                    } else {
                        actions.onStartHotkeyRecording(.autoDetectPrimaryKeyboard)
                    }
                } label: {
                    HStack(spacing: 6) {
                        let isRecAuto = viewModel.isRecordingHotkey && viewModel.recordingTarget == .autoDetectPrimaryKeyboard
                        Image(systemName: isRecAuto ? "record.circle.fill" : "plus.circle.fill")
                            .font(.system(size: 11))
                        Text(
                            isRecAuto
                                ? "Press dictation shortcut on keyboard… (Esc cancels)"
                                : "Add Per-Keyboard Dictation Override"
                        )
                        .lineLimit(1)
                        Spacer()
                    }
                    .font(.system(size: 11, weight: .semibold))
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 2)
                }
                .buttonStyle(.borderedProminent)
                .tint((viewModel.isRecordingHotkey && viewModel.recordingTarget == .autoDetectPrimaryKeyboard) ? .red : .accentColor)
                .controlSize(.small)
                .disabled(!viewModel.hotkeyTapActive)

                if viewModel.pendingManualKeyboardCapture != nil {
                    HStack(spacing: 6) {
                        ForEach(viewModel.attachedKeyboards) { kb in
                            Button(kb.productName) {
                                actions.onAssignPendingCapture(kb)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        }
                        Button("Cancel") {
                            actions.onCancelHotkeyRecording()
                        }
                        .buttonStyle(.borderless)
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                    }
                }

                VStack(alignment: .leading, spacing: 5) {
                    HStack {
                        Text("Attached Keyboards")
                            .font(.system(size: 10.5, weight: .semibold))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button {
                            actions.onRefreshKeyboards()
                        } label: {
                            Label("Refresh", systemImage: "arrow.clockwise")
                                .font(.system(size: 10, weight: .medium))
                        }
                        .buttonStyle(.borderless)
                    }

                    if viewModel.attachedKeyboards.isEmpty {
                        Text("No physical keyboards detected.")
                            .font(.system(size: 10.5))
                            .foregroundStyle(.tertiary)
                    } else {
                        ForEach(viewModel.attachedKeyboards) { kb in
                            attachedKeyboardRow(kb)
                        }
                    }

                    let attachedIDs = Set(viewModel.attachedKeyboards.map(\.id))
                    let offlineOverrides = viewModel.hotkeyConfig.keyboardOverrides.filter { !attachedIDs.contains($0.id) }
                    if !offlineOverrides.isEmpty {
                        Text("Saved Offline Keyboards")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(.tertiary)
                            .padding(.top, 4)
                        ForEach(offlineOverrides) { ov in
                            HStack(spacing: 6) {
                                Text(ov.deviceName)
                                    .font(.system(size: 10.5))
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                                Spacer()
                                Text(ov.displayShortcut)
                                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                                    .foregroundStyle(.secondary)
                                Button {
                                    actions.onRemoveKeyboardOverride(ov.device)
                                } label: {
                                    Image(systemName: "xmark.circle")
                                        .font(.system(size: 11))
                                        .foregroundStyle(.secondary)
                                }
                                .buttonStyle(.borderless)
                                .help("Remove saved override")
                            }
                            .padding(.horizontal, 8)
                            .padding(.vertical, 5)
                            .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 6))
                        }
                    }
                }

                Divider().opacity(0.5)

                VStack(alignment: .leading, spacing: 6) {
                    Toggle(
                        "Enable per-keyboard hotkey overrides",
                        isOn: Binding(
                            get: { viewModel.hotkeyConfig.enablePerKeyboardOverrides },
                            set: { enabled in
                                actions.onUpdateHotkeyOptions(enabled, nil)
                                actions.onRefreshPermissions()
                            }
                        )
                    )
                    .toggleStyle(.switch)
                    .controlSize(.small)
                    .font(.system(size: 11))

                    if viewModel.karabinerConfigDetected {
                        Toggle(
                            "Sync per-keyboard overrides to Karabiner-Elements",
                            isOn: Binding(
                                get: { viewModel.hotkeyConfig.syncWithKarabiner },
                                set: { enabled in
                                    actions.onUpdateHotkeyOptions(nil, enabled)
                                }
                            )
                        )
                        .toggleStyle(.switch)
                        .controlSize(.small)
                        .font(.system(size: 11))
                    }

                    HStack {
                        Text("Default: \(viewModel.hotkeyConfig.defaultPrimaryChord.displayName)")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.tertiary)
                        Spacer()
                        Button("Reset Defaults") {
                            actions.onResetAllHotkeys()
                        }
                        .buttonStyle(.borderless)
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(.secondary)
                    }
                }
            }
        }
    }

    private func actionHotkeyRow(_ action: SkydiveHotkeyTrigger) -> some View {
        let isRecordingThis = viewModel.isRecordingHotkey && viewModel.recordingTarget == .action(action)
        let isCustom = viewModel.hotkeyConfig.isCustomized(action: action)
        let shortcutLabel = viewModel.hotkeyConfig.displayShortcut(for: action)

        return HStack(spacing: 8) {
            Image(systemName: action.symbolName)
                .font(.system(size: 11))
                .foregroundStyle(isRecordingThis ? Color.red : Color.accentColor)
                .frame(width: 16)
            VStack(alignment: .leading, spacing: 1) {
                Text(action.displayName)
                    .font(.system(size: 11, weight: .medium))
                    .lineLimit(1)
                Text(action.subtitle)
                    .font(.system(size: 9.5))
                    .foregroundStyle(.tertiary)
                    .lineLimit(1)
            }
            Spacer(minLength: 6)
            Text(isRecordingThis ? "Press keys…" : shortcutLabel)
                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                .padding(.horizontal, 6)
                .padding(.vertical, 2.5)
                .background(
                    isRecordingThis
                        ? Color.red.opacity(0.16)
                        : (isCustom ? Color.accentColor.opacity(0.16) : Color.primary.opacity(0.06)),
                    in: RoundedRectangle(cornerRadius: 4)
                )
                .foregroundStyle(isRecordingThis ? Color.red : (isCustom ? Color.accentColor : Color.secondary))

            Button {
                if isRecordingThis {
                    actions.onCancelHotkeyRecording()
                } else {
                    actions.onStartHotkeyRecording(.action(action))
                }
            } label: {
                Text(isRecordingThis ? "Esc" : "Set")
                    .font(.system(size: 10, weight: .semibold))
            }
            .buttonStyle(.bordered)
            .tint(isRecordingThis ? .red : nil)
            .controlSize(.small)
            .disabled(!viewModel.hotkeyTapActive)
            .help("Click, then press the new shortcut for \(action.displayName)")

            if isCustom {
                Button {
                    actions.onResetActionHotkey(action)
                } label: {
                    Image(systemName: "arrow.uturn.backward")
                        .font(.system(size: 10, weight: .semibold))
                }
                .buttonStyle(.borderless)
                .help("Revert \(action.displayName) to default (\(action.defaultChord.displayName))")
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 6))
    }

    private func attachedKeyboardRow(_ kb: AttachedKeyboardInfo) -> some View {
        let activeOverride = viewModel.hotkeyConfig.override(for: kb.device)
        let isRecordingThis = viewModel.isRecordingHotkey && viewModel.recordingTarget == .keyboardOverride(kb)
        let shortcutLabel = activeOverride?.displayShortcut ?? viewModel.hotkeyConfig.defaultPrimaryChord.displayName

        return HStack(spacing: 8) {
            Image(systemName: kb.isBuiltIn ? "laptopcomputer" : "keyboard")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(kb.productName)
                    .font(.system(size: 11, weight: .medium))
                    .lineLimit(1)
                Text(kb.isBuiltIn ? "Built-in" : "\(kb.transport) · \(kb.device.vendorID):\(kb.device.productID)")
                    .font(.system(size: 9.5))
                    .foregroundStyle(.tertiary)
            }
            Spacer(minLength: 6)
            Text(shortcutLabel)
                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                .padding(.horizontal, 6)
                .padding(.vertical, 2.5)
                .background(
                    (activeOverride != nil ? Color.accentColor.opacity(0.16) : Color.primary.opacity(0.06)),
                    in: RoundedRectangle(cornerRadius: 4)
                )
                .foregroundStyle(activeOverride != nil ? Color.accentColor : Color.secondary)

            Button {
                if isRecordingThis {
                    actions.onCancelHotkeyRecording()
                } else {
                    actions.onStartHotkeyRecording(.keyboardOverride(kb))
                }
            } label: {
                Text(isRecordingThis ? "Stop" : "Set")
                    .font(.system(size: 10, weight: .semibold))
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(!viewModel.hotkeyTapActive)
            .help("Record a new dictation shortcut specifically for \(kb.productName)")

            if activeOverride != nil {
                Button {
                    actions.onRemoveKeyboardOverride(kb.device)
                } label: {
                    Image(systemName: "arrow.uturn.backward")
                        .font(.system(size: 10, weight: .semibold))
                }
                .buttonStyle(.borderless)
                .help("Revert \(kb.productName) to default (\(viewModel.hotkeyConfig.defaultPrimaryChord.displayName))")
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 6))
    }

    // MARK: - Tab 4: Models & Updates

    private var modelsAndUpdatesTabContent: some View {
        let missingCount = viewModel.modelStatuses.filter { !$0.isInstalled }.count

        return VStack(alignment: .leading, spacing: 14) {
            settingsCard(
                title: "App Update",
                symbol: viewModel.hasAvailableUpdate ? "arrow.down.circle.fill" : "arrow.triangle.2.circlepath.circle"
            ) {
                HStack(spacing: 6) {
                    Text("Installed version:")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                    Text(viewModel.appVersionDetailString)
                        .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(.primary)
                    Spacer()
                    if viewModel.hasAvailableUpdate {
                        Text("Update Ready")
                            .font(.system(size: 9.5, weight: .semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.accentColor.opacity(0.16), in: Capsule())
                            .foregroundStyle(Color.accentColor)
                    }
                }

                Picker(
                    "Update Channel",
                    selection: Binding(
                        get: { viewModel.updateChannel },
                        set: { newChannel in
                            guard newChannel != viewModel.updateChannel else { return }
                            actions.onSelectUpdateChannel(newChannel)
                        }
                    )
                ) {
                    Text("Releases").tag(UpdateChannel.releases)
                    Text("Head (Nightly)").tag(UpdateChannel.head)
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .controlSize(.small)
                .disabled(viewModel.isCheckingOrUpdating)

                if viewModel.isCheckingOrUpdating {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 8) {
                            ProgressView(value: max(0.05, viewModel.updateProgress.fractionCompleted))
                                .controlSize(.small)
                            Button("Cancel") {
                                actions.onCancelUpdate()
                            }
                            .buttonStyle(.borderless)
                            .font(.system(size: 10.5))
                            .foregroundStyle(.secondary)
                        }
                        Text(viewModel.updateProgress.message)
                            .font(.system(size: 10.5))
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                    }
                } else {
                    HStack(spacing: 8) {
                        Text(viewModel.updateProgress.message)
                            .font(.system(size: 10.5))
                            .foregroundStyle(viewModel.updateProgress.phase == .failed ? Color.red : Color.secondary)
                            .lineLimit(2)
                        Spacer(minLength: 6)
                        Button {
                            actions.onCheckAndUpdate()
                        } label: {
                            Label(
                                viewModel.hasAvailableUpdate ? "Install Update" : "Check & Update",
                                systemImage: "arrow.down.circle"
                            )
                            .font(.system(size: 10.5, weight: .semibold))
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                        .tint(viewModel.hasAvailableUpdate ? .accentColor : .secondary)
                    }
                }
            }

            settingsCard(title: "Default Local Models", symbol: "shippingbox") {
                HStack {
                    if missingCount > 0 {
                        Text("\(missingCount) missing")
                            .font(.system(size: 10, weight: .semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.orange.opacity(0.16), in: Capsule())
                            .foregroundStyle(Color.orange)
                    } else {
                        Text("All default models installed")
                            .font(.system(size: 10.5, weight: .medium))
                            .foregroundStyle(.green)
                    }
                    Spacer()
                    Button("Open Folder") {
                        actions.onOpenModelsFolder()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }

                VStack(spacing: 6) {
                    ForEach(viewModel.modelStatuses) { item in
                        HStack(spacing: 8) {
                            Circle()
                                .fill(item.isInstalled ? Color.green : Color.orange)
                                .frame(width: 7, height: 7)
                            VStack(alignment: .leading, spacing: 1) {
                                Text(item.descriptor.displayName)
                                    .font(.system(size: 11, weight: .medium))
                                    .lineLimit(1)
                                Text(item.descriptor.roleSummary)
                                    .font(.system(size: 9.5))
                                    .foregroundStyle(.secondary)
                                    .lineLimit(2)
                            }
                            Spacer()
                            if item.isInstalled {
                                Text("Ready")
                                    .font(.system(size: 10, weight: .semibold))
                                    .foregroundStyle(.secondary)
                            } else {
                                Text("~\(item.descriptor.approximateDownloadMB) MB")
                                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                                    .foregroundStyle(.orange)
                            }
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 6)
                        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 6))
                    }
                }

                if viewModel.isDownloadingModels, let prog = viewModel.activeModelDownload {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 8) {
                            ProgressView(value: prog.fractionCompleted)
                                .controlSize(.small)
                            Button("Cancel") {
                                actions.onCancelModelDownload()
                            }
                            .buttonStyle(.borderless)
                            .font(.system(size: 10.5))
                            .foregroundStyle(.secondary)
                        }
                        Text("\(prog.message) (\(Int(prog.fractionCompleted * 100))%)")
                            .font(.system(size: 10.5))
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                    }
                } else {
                    if let err = viewModel.modelDownloadError, !err.isEmpty {
                        Text(err)
                            .font(.system(size: 10.5))
                            .foregroundStyle(.red)
                            .lineLimit(3)
                    }
                    HStack {
                        Spacer()
                        if missingCount > 0 {
                            let missingIDs = viewModel.modelStatuses.filter { !$0.isInstalled }.map(\.id)
                            let estMB = StartupModelPromptPolicy.estimatedDownloadMB(for: missingIDs)
                            let estSizeLabel = estMB < 100
                                ? "\(estMB) MB"
                                : String(format: "%.1f GB", Double(estMB) / 1000.0)
                            Button {
                                actions.onDownloadDefaultModels(false)
                            } label: {
                                Label("Download Default Models (~\(estSizeLabel))", systemImage: "arrow.down.to.line")
                                    .font(.system(size: 11, weight: .semibold))
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                        } else {
                            Button {
                                actions.onDownloadDefaultModels(true)
                            } label: {
                                Label("Re-download Defaults", systemImage: "arrow.down.to.line")
                                    .font(.system(size: 11, weight: .semibold))
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        }
                    }
                }
            }
        }
    }

    // MARK: - Tab 5: Diagnostics & Permissions

    private var diagnosticsTabContent: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("Live system status, permissions, telemetry, and recent transcriptions.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                Spacer()
                Button {
                    viewModel.refresh()
                    actions.onRefreshPermissions()
                    actions.onRefreshKeyboards()
                } label: {
                    Label("Refresh", systemImage: "arrow.clockwise")
                        .font(.system(size: 10.5, weight: .medium))
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }

            settingsCard(title: "Permissions", symbol: "lock.shield") {
                statusRow(
                    label: "Hotkey (\(viewModel.activeHotkeySummary))",
                    value: viewModel.hotkeyTapActive ? "Armed" : "Needs Accessibility",
                    ok: viewModel.hotkeyTapActive
                )

                ForEach(viewModel.permissionSnapshot.entries) { entry in
                    permissionRow(entry)
                    if entry.kind == .accessibility && !viewModel.accessibilityTrusted {
                        accessibilityRepairBox
                    }
                }
            }

            settingsCard(title: "Pipeline & Telemetry", symbol: "speedometer") {
                if viewModel.microphoneStatus == .authorized {
                    statusRow(
                        label: "Mic Input",
                        value: viewModel.audioInputRouteSummary,
                        ok: true
                    )
                }

                statusRow(
                    label: "STT Engine",
                    value: viewModel.state.activeSpeechBackendName,
                    ok: !viewModel.state.activeSpeechBackendName.localizedCaseInsensitiveContains("no stt")
                )

                statusRow(
                    label: "TTS Voice",
                    value: viewModel.state.activeSpeechOutputBackendName,
                    ok: true
                )

                statusRow(
                    label: "Refiner",
                    value: viewModel.state.activeBackendName,
                    ok: true
                )

                if let usage = viewModel.state.memoryUsage {
                    let isNormal = usage.pressureLevel == .normal
                    let labelSuffix = isNormal ? "Auto" : usage.pressureLevel.displayName
                    statusRow(
                        label: "Memory",
                        value: "\(usage.formattedSummary) · \(labelSuffix)",
                        ok: isNormal && usage.isWithinBudget
                    )
                }

                if let perfSummary = viewModel.state.lastTurnPerfSummary {
                    statusRow(
                        label: "Last Turn",
                        value: perfSummary,
                        ok: true
                    )
                }

                Divider().opacity(0.5)

                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 8) {
                        Circle()
                            .fill(Color.accentColor.opacity(0.7))
                            .frame(width: 7, height: 7)
                        Text("Perf Log")
                            .font(.system(size: 11.5))
                        Spacer(minLength: 6)
                        Button("Copy Report") {
                            actions.onCopyPerfReport()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        Button("Export…") {
                            actions.onExportPerfReport()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                    if let feedback = viewModel.perfReportFeedback, !feedback.isEmpty {
                        Text(feedback)
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                }
            }

            settingsCard(title: "Recent Transcriptions & Flagged Dataset", symbol: "tray.full.fill") {
                recentTranscriptionsSection
                Divider().opacity(0.5)
                flaggedDatasetCuratorBox
            }
        }
    }

    private var accessibilityRepairBox: some View {
        let diagnostics = viewModel.accessibilityDiagnostics
        let buttonTitle: String = {
            if diagnostics?.recommendedAction == .resignAndResetTCC {
                return "Sign & Reset Access"
            }
            return "Reset & Re-grant"
        }()

        return VStack(alignment: .leading, spacing: 6) {
            Text(
                diagnostics?.summaryHint
                    ?? "If Skydive is already toggled ON in System Settings, macOS may hold a stale permission from an older version."
            )
            .font(.system(size: 10.5))
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)

            if let duplicates = diagnostics?.duplicateAppBundlePaths, !duplicates.isEmpty {
                Text("Duplicate app found: \(duplicates.joined(separator: ", "))")
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            }

            if let feedback = viewModel.accessibilityRepairFeedback, !feedback.isEmpty {
                Text(feedback)
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(.primary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            HStack(spacing: 8) {
                Button {
                    actions.onRepairAccessibility()
                } label: {
                    HStack(spacing: 5) {
                        if viewModel.isRepairingAccessibility {
                            ProgressView()
                                .controlSize(.mini)
                        } else {
                            Image(systemName: "arrow.triangle.2.circlepath")
                                .font(.system(size: 10, weight: .semibold))
                        }
                        Text(viewModel.isRepairingAccessibility ? "Repairing..." : buttonTitle)
                            .font(.system(size: 10.5, weight: .semibold))
                    }
                }
                .buttonStyle(.borderedProminent)
                .tint(.orange)
                .controlSize(.small)
                .disabled(viewModel.isRepairingAccessibility)

                if let sig = diagnostics?.signature {
                    Spacer()
                    Text(sig.stability.displayName)
                        .font(.system(size: 9.5))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
        }
        .padding(10)
        .background(Color.orange.opacity(0.10), in: RoundedRectangle(cornerRadius: 8))
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(Color.orange.opacity(0.28), lineWidth: 1)
        )
    }

    private var recentTranscriptionsSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Recent Transcriptions")
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                if viewModel.state.isListening {
                    Text("Kept while dictating")
                        .font(.system(size: 9.5))
                        .foregroundStyle(.tertiary)
                } else if let expiresAt = viewModel.state.unflaggedRetentionExpiresAt {
                    TimelineView(.periodic(from: .now, by: 1.0)) { timeline in
                        let remaining = max(0, Int(ceil(expiresAt.timeIntervalSince(timeline.date))))
                        Text(RetentionCountdownFormatter.format(remainingSeconds: remaining))
                            .font(.system(size: 9.5, design: .monospaced))
                            .foregroundStyle(.tertiary)
                    }
                } else {
                    Text("Click flag to add to eval dataset")
                        .font(.system(size: 9.5))
                        .foregroundStyle(.tertiary)
                }
            }

            if viewModel.state.recentTranscriptions.isEmpty {
                Text("No recent transcriptions in the retention window.")
                    .font(.system(size: 10.5))
                    .foregroundStyle(.tertiary)
            } else {
                VStack(spacing: 4) {
                    ForEach(viewModel.state.recentTranscriptions.prefix(6)) { item in
                        HStack(spacing: 6) {
                            Text(item.displayText)
                                .font(.system(size: 11))
                                .foregroundStyle(item.isFlagged ? .primary : .secondary)
                                .lineLimit(2)
                                .truncationMode(.tail)

                            Spacer(minLength: 4)

                            if item.hasAudio {
                                Image(systemName: "waveform")
                                    .font(.system(size: 9.5))
                                    .foregroundStyle(.tertiary)
                                    .help("Audio WAV captured")
                            }

                            Button {
                                Task {
                                    _ = await viewModel.orchestrator.flagTranscription(
                                        interactionID: item.id,
                                        source: .menuBarButton
                                    )
                                }
                            } label: {
                                Image(systemName: item.isFlagged ? "flag.fill" : "flag")
                                    .font(.system(size: 11, weight: .medium))
                                    .foregroundStyle(item.isFlagged ? Color.orange : Color.secondary)
                            }
                            .buttonStyle(.borderless)
                            .help(
                                item.addedToEvalDataset
                                    ? "Already added to transcription_eval.jsonl (click to edit expected text)"
                                    : "Flag bad transcription & auto-add to transcription_eval.jsonl"
                            )
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 5)
                        .background(
                            item.isFlagged ? Color.orange.opacity(0.08) : Color.primary.opacity(0.03),
                            in: RoundedRectangle(cornerRadius: 6)
                        )
                    }
                }
            }
        }
    }

    private var flaggedDatasetCuratorBox: some View {
        let summary = viewModel.state.flaggedDatasetSummary
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Text("Flagged Dataset & Fine-Tuning")
                    .font(.system(size: 11, weight: .semibold))
                Spacer()
                Text("\(summary.totalFlagged) flagged")
                    .font(.system(size: 10, weight: .medium, design: .rounded))
                    .foregroundStyle(.secondary)
            }

            if summary.totalFlagged > 0 {
                HStack(spacing: 6) {
                    if summary.needsManualReviewCount > 0 {
                        curatorCountChip("\(summary.needsManualReviewCount) review", color: .orange)
                    }
                    if summary.pendingPreprocessCount > 0 {
                        curatorCountChip("\(summary.pendingPreprocessCount) pending", color: .gray)
                    }
                    if summary.preliminaryApprovedCount > 0 {
                        curatorCountChip("\(summary.preliminaryApprovedCount) prelim", color: .mint)
                    }
                    if summary.approvedCount > 0 {
                        curatorCountChip("\(summary.approvedCount) approved", color: .green)
                    }
                    Spacer()
                }
            } else {
                let modelCount = viewModel.orchestrator.datasetCurator.availableModelNames.count
                Text("Pre-process with \(modelCount) local ASR model\(modelCount == 1 ? "" : "s") (current + runner-up), listen, edit, approve, or delete flagged clips.")
                    .font(.system(size: 10.5))
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }

            Button {
                actions.onOpenCuratorWindow(nil)
            } label: {
                HStack {
                    Image(systemName: "macwindow")
                    Text("Open Dataset Curator Window…")
                        .font(.system(size: 11, weight: .semibold))
                    Spacer()
                    Image(systemName: "arrow.up.forward.app")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity)
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
        }
    }

    private func curatorCountChip(_ label: String, color: Color) -> some View {
        Text(label)
            .font(.system(size: 9.5, weight: .semibold))
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(color.opacity(0.15), in: Capsule())
            .foregroundStyle(color)
    }

    private func permissionRow(_ entry: SkydivePermissionEntry) -> some View {
        let dotColor: Color = {
            switch entry.status {
            case .granted: return .green
            case .notDetermined, .denied: return .orange
            case .notRequired: return Color.secondary.opacity(0.45)
            }
        }()
        let isBusy = viewModel.activePermissionRequestKind == entry.kind

        return HStack(spacing: 6) {
            Circle()
                .fill(dotColor)
                .frame(width: 7, height: 7)

            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: 5) {
                    Text(entry.kind.title)
                        .font(.system(size: 11.5))
                    if entry.kind.isOptionalFeature {
                        Text("Optional")
                            .font(.system(size: 8.5, weight: .semibold))
                            .padding(.horizontal, 4.5)
                            .padding(.vertical, 0.5)
                            .background(Color.primary.opacity(0.07), in: Capsule())
                            .foregroundStyle(.secondary)
                    }
                }
                Text(entry.detail.isEmpty ? entry.kind.shortReason : entry.detail)
                    .font(.system(size: 9.5))
                    .foregroundStyle(.tertiary)
                    .lineLimit(1)
            }

            Spacer(minLength: 6)

            switch entry.status {
            case .granted:
                Text("Granted")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.secondary)
                if entry.kind == .systemAudioRecording {
                    Button("Settings…") {
                        actions.onOpenPermissionSettings(entry.kind)
                    }
                    .buttonStyle(.borderless)
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                }

            case .notRequired:
                Text("Not Needed")
                    .font(.system(size: 10.5))
                    .foregroundStyle(.tertiary)
                    .help(entry.detail)

            case .notDetermined, .denied:
                if entry.isDismissedFromMenuBar {
                    Button("Show in Menu Bar") {
                        actions.onRestoreOptionalPermission(entry.kind)
                    }
                    .buttonStyle(.borderless)
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                }
                if entry.kind == .systemAudioRecording && entry.status == .denied {
                    Button("Retry") {
                        actions.onVerifySystemAudioPermission()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(isBusy)
                }
                Button {
                    actions.onRequestPermission(entry.kind)
                } label: {
                    if isBusy {
                        ProgressView()
                            .controlSize(.mini)
                    } else {
                        Text(entry.primaryActionLabel)
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(isBusy)
            }
        }
    }

    private func statusRow(label: String, value: String, ok: Bool) -> some View {
        HStack(spacing: 6) {
            Circle()
                .fill(ok ? Color.green : Color.orange)
                .frame(width: 7, height: 7)
            Text(label)
                .font(.system(size: 11.5))
            Spacer(minLength: 8)
            Text(value)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
        }
    }
}

/// Compact wrapping flow layout for vocabulary term chips in Settings and Curator views.
struct VocabularyChipFlowLayout: Layout {
    var spacing: CGFloat = 6

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? .infinity
        var currentX: CGFloat = 0
        var currentY: CGFloat = 0
        var lineHeight: CGFloat = 0
        var measuredWidth: CGFloat = 0

        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if currentX > 0 && currentX + size.width > maxWidth {
                currentX = 0
                currentY += lineHeight + spacing
                lineHeight = 0
            }
            measuredWidth = max(measuredWidth, currentX + size.width)
            currentX += size.width + spacing
            lineHeight = max(lineHeight, size.height)
        }
        return CGSize(width: measuredWidth, height: currentY + lineHeight)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var currentX = bounds.minX
        var currentY = bounds.minY
        var lineHeight: CGFloat = 0

        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if currentX > bounds.minX && currentX + size.width > bounds.maxX {
                currentX = bounds.minX
                currentY += lineHeight + spacing
                lineHeight = 0
            }
            subview.place(
                at: CGPoint(x: currentX, y: currentY),
                proposal: ProposedViewSize(width: size.width, height: size.height)
            )
            currentX += size.width + spacing
            lineHeight = max(lineHeight, size.height)
        }
    }
}
