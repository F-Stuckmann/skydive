import AVFoundation
import Combine
import SkydiveCore
import SwiftUI

/// Target currently being interactively rebound via click-and-press shortcut capture.
public enum HotkeyRecordingTarget: Sendable, Equatable, Identifiable {
    case action(SkydiveHotkeyTrigger)
    case keyboardOverride(AttachedKeyboardInfo)
    case autoDetectPrimaryKeyboard

    public var id: String {
        switch self {
        case .action(let trigger): return "action:\(trigger.rawValue)"
        case .keyboardOverride(let kb): return "kb:\(kb.id)"
        case .autoDetectPrimaryKeyboard: return "auto_primary"
        }
    }
}

/// Observable bridge connecting `SkydiveOrchestrator` to SwiftUI Menu Bar and floating HUD views.
@MainActor
public final class SkydiveViewModel: ObservableObject {
    @Published public var state: SkydiveStateSnapshot
    @Published public var showSessionsPanel: Bool = true
    @Published public var accessibilityTrusted: Bool = false
    @Published public var accessibilityDiagnostics: AccessibilityPermissionDiagnostics? = nil
    @Published public var isRepairingAccessibility: Bool = false
    @Published public var accessibilityRepairFeedback: String? = nil
    @Published public var hasPromptedAccessibilityInSession: Bool = false
    @Published public var microphoneStatus: AVAuthorizationStatus = .notDetermined
    @Published public var permissionSnapshot: SkydivePermissionSnapshot = .allGranted
    @Published public var activePermissionRequestKind: SkydivePermissionKind? = nil
    @Published public var audioInputRouteSummary: String = "System Default"
    @Published public var hotkeyTapActive: Bool = false
    @Published public var isHUDVisible: Bool = false
    @Published public var hotkeyConfig: SkydiveHotkeyConfiguration = .default
    @Published public var attachedKeyboards: [AttachedKeyboardInfo] = []
    @Published public var isRecordingHotkey: Bool = false
    @Published public var recordingTarget: HotkeyRecordingTarget? = nil
    @Published public var recordingTargetKeyboard: AttachedKeyboardInfo? = nil
    @Published public var pendingManualKeyboardCapture: RecordedHotkeyCapture? = nil
    @Published public var hotkeyStatusFeedback: String? = nil
    @Published public var karabinerConfigDetected: Bool = false
    @Published public var appVersionString: String = SkydiveBuildInfo.current().displayVersion
    @Published public var appVersionDetailString: String = SkydiveBuildInfo.current().displayVersionWithCommit
    @Published public var updateChannel: UpdateChannel = UpdateChannel.resolveCurrent()
    @Published public var updateProgress: UpdateProgressSnapshot = .idle
    @Published public var availableUpdate: UpdateCheckResult? = nil
    @Published public var isCheckingOrUpdating: Bool = false
    @Published public var modelStatuses: [ModelArtifactStatus] = []
    @Published public var activeModelDownload: ModelDownloadProgress? = nil
    @Published public var isDownloadingModels: Bool = false
    @Published public var modelDownloadError: String? = nil
    @Published public var perfReportFeedback: String? = nil

    public var hasMissingDefaultModels: Bool {
        modelStatuses.contains { !$0.isInstalled }
    }

    public var hasAvailableUpdate: Bool {
        availableUpdate?.hasUpdate == true
    }

    public var activeHotkeySummary: String {
        hotkeyConfig.summaryLabel(attachedKeyboards: attachedKeyboards)
    }

    public var readSelectedTextHotkeySummary: String {
        hotkeyConfig.displayShortcut(for: .readSelectedText)
    }

    public let orchestrator: SkydiveOrchestrator
    private let highlightOverlay: WindowHighlightOverlayController

    public init(
        orchestrator: SkydiveOrchestrator,
        highlightOverlay: WindowHighlightOverlayController
    ) {
        self.orchestrator = orchestrator
        self.highlightOverlay = highlightOverlay
        self.state = orchestrator.state
        self.accessibilityTrusted = AXCursorInspector().isAccessibilityTrusted()
        self.microphoneStatus = AVCaptureDevice.authorizationStatus(for: .audio)
        Task.detached(priority: .utility) { [weak self] in
            let summary = AudioInputRouter.shared.resolveRoutingDecision().menuBarSummary
            await MainActor.run {
                self?.audioInputRouteSummary = summary
            }
        }

        orchestrator.onStateChange = { [weak self] newState in
            self?.state = newState
        }
        orchestrator.onWindowHighlight = { [weak self] rect, label in
            self?.highlightOverlay.flash(rect: rect, label: label)
        }
    }

    public func refreshModelStatuses() {
        modelStatuses = SkydiveModelManager().statusSnapshot()
    }

    public func refresh() {
        accessibilityTrusted = AXCursorInspector().isAccessibilityTrusted()
        microphoneStatus = AVCaptureDevice.authorizationStatus(for: .audio)
        refreshModelStatuses()
        Task.detached(priority: .utility) { [weak self] in
            let summary = AudioInputRouter.shared.resolveRoutingDecision().menuBarSummary
            await MainActor.run {
                self?.audioInputRouteSummary = summary
            }
        }
        Task {
            _ = await orchestrator.probeStackHealth()
            _ = await orchestrator.refreshWorkspaceSnapshot()
            _ = await orchestrator.refreshRecentTranscriptions()
        }
    }
}

/// Floating glass Skydive HUD view supporting Mode 1 / Mode 2 switching, live refined dictation preview,
/// universal cursor target display, Antigravity session quick-switcher, and instant TTS barge-in controls.
public struct SkydiveHUDView: View {
    @ObservedObject var viewModel: SkydiveViewModel
    let onOpenCuratorWindow: (() -> Void)?

    public init(
        viewModel: SkydiveViewModel,
        onOpenCuratorWindow: (() -> Void)? = nil
    ) {
        self.viewModel = viewModel
        self.onOpenCuratorWindow = onOpenCuratorWindow
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            headerBar
            modePicker
            cursorTargetBadge
            transcriptCard
            actionButtonsRow

            if viewModel.showSessionsPanel {
                Divider().overlay(Color.white.opacity(0.15))
                workspaceQuickList
            }
        }
        .padding(14)
        .frame(minWidth: 380, idealWidth: 420, maxWidth: 520)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .stroke(
                    viewModel.state.isListening ? Color.cyan.opacity(0.8) : Color.white.opacity(0.18),
                    lineWidth: viewModel.state.isListening ? 1.8 : 1
                )
        )
        .preferredColorScheme(.dark)
    }

    private var headerBar: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(statusColor)
                .frame(width: 9, height: 9)
                .shadow(color: statusColor.opacity(0.8), radius: 4)

            Text("Skydive")
                .font(.system(size: 14, weight: .bold, design: .rounded))

            Text(viewModel.state.lastOverlayMessage)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.secondary)
                .lineLimit(1)

            Spacer()

            Button {
                viewModel.refresh()
            } label: {
                Image(systemName: "arrow.clockwise")
                    .font(.system(size: 11, weight: .semibold))
            }
            .buttonStyle(.plain)
            .help("Refresh Terminal windows & Antigravity sessions")
        }
    }

    private var modePicker: some View {
        Picker(
            "Mode",
            selection: Binding(
                get: { viewModel.state.mode },
                set: { newMode in
                    Task { await viewModel.orchestrator.setMode(newMode) }
                }
            )
        ) {
            Text("Mode 1: Guided · Hotkey").tag(InteractionMode.guidedHotkey)
            Text("Mode 2: Live · Hands-Free").tag(InteractionMode.liveHandsFree)
        }
        .pickerStyle(.segmented)
        .labelsHidden()
    }

    private var cursorTargetBadge: some View {
        let cursor = viewModel.state.workspace.cursor
        return HStack(spacing: 6) {
            Image(systemName: cursor.isTerminalOrAgentPrompt ? "terminal.fill" : "cursorarrow.rays")
                .font(.system(size: 11))
                .foregroundStyle(cursor.isTerminalOrAgentPrompt ? Color.green : Color.cyan)

            Text("Cursor: \(cursor.appName)")
                .font(.system(size: 11, weight: .semibold))

            if !cursor.windowTitle.isEmpty {
                Text("· \(cursor.windowTitle)")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            Spacer()

            if !viewModel.accessibilityTrusted {
                Text("Grant Accessibility")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.orange)
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 5)
        .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 8))
    }

    private var transcriptCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            if !viewModel.state.livePartialTranscript.isEmpty {
                Text("Listening: \(viewModel.state.livePartialTranscript)")
                    .font(.system(size: 12))
                    .foregroundStyle(Color.cyan)
                    .lineLimit(3)
            } else if !viewModel.state.lastRefinedText.isEmpty {
                Text("Refined:")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.secondary)
                Text(viewModel.state.lastRefinedText)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(.primary)
                    .lineLimit(3)
            } else {
                Text("Fn+Space dictate · Esc abort · ⌥⇧Space mode · ⌥⇧F flag bug")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            }

            if let err = viewModel.state.lastError, !err.isEmpty {
                Text(err)
                    .font(.system(size: 10))
                    .foregroundStyle(.red)
                    .lineLimit(2)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(8)
        .background(Color.black.opacity(0.25), in: RoundedRectangle(cornerRadius: 8))
    }

    private var actionButtonsRow: some View {
        HStack(spacing: 8) {
            Button {
                Task { await viewModel.orchestrator.handlePrimaryHotkey() }
            } label: {
                Label(
                    viewModel.state.isListening ? "Stop Mic" : "Speak",
                    systemImage: viewModel.state.isListening ? "stop.circle.fill" : "mic.fill"
                )
                .font(.system(size: 12, weight: .semibold))
                .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .tint(viewModel.state.isListening ? .red : .cyan)

            Button {
                Task {
                    if viewModel.state.isSpeaking {
                        await viewModel.orchestrator.stopReadingImmediately()
                    } else {
                        let source: ReadingSourceKind = viewModel.state.workspace.cursor.selectedText.isEmpty
                            ? .allSessionsOverview
                            : .selectedText
                        _ = await viewModel.orchestrator.readSourceAloud(source: source)
                    }
                }
            } label: {
                Label(
                    viewModel.state.isSpeaking ? "Stop" : "Read",
                    systemImage: viewModel.state.isSpeaking ? "speaker.slash.fill" : "speaker.wave.2.fill"
                )
                .font(.system(size: 12, weight: .semibold))
            }
            .buttonStyle(.bordered)

            Button {
                Task {
                    _ = await viewModel.orchestrator.flagLastInteraction(source: .hudButton)
                }
            } label: {
                Label("Flag", systemImage: "flag.fill")
                    .font(.system(size: 12, weight: .semibold))
            }
            .buttonStyle(.bordered)
            .tint(.orange)
            .disabled(!viewModel.state.hasFlaggableRecentTranscription)
            .help(
                viewModel.state.hasFlaggableRecentTranscription
                    ? "Flag last interaction for agent triage & fine-tuning (⌥⇧F)"
                    : "No recent transcription in the 2-minute retention grace window"
            )

            if let onOpenCuratorWindow {
                Button {
                    onOpenCuratorWindow()
                } label: {
                    Image(systemName: "tray.full.fill")
                        .font(.system(size: 11, weight: .semibold))
                }
                .buttonStyle(.bordered)
                .help("Open Flagged Dataset Curator window")
            }

            Button {
                viewModel.showSessionsPanel.toggle()
            } label: {
                Image(systemName: viewModel.showSessionsPanel ? "chevron.up" : "chevron.down")
                    .font(.system(size: 11, weight: .semibold))
            }
            .buttonStyle(.bordered)
            .help("Toggle Terminals & Antigravity Sessions")
        }
    }

    private var workspaceQuickList: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 6) {
                if !viewModel.state.workspace.terminalTabs.isEmpty {
                    Text("Terminal Windows")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(.secondary)
                    let activeTabID = viewModel.state.workspace.activeTerminalTab?.id
                    ForEach(viewModel.state.workspace.terminalTabs.prefix(5)) { tab in
                        HStack(spacing: 6) {
                            Circle()
                                .fill(tab.id == activeTabID ? Color.green : Color.gray.opacity(0.6))
                                .frame(width: 6, height: 6)
                            Text(tab.displayTitle)
                                .font(.system(size: 11))
                                .lineLimit(1)
                            Spacer()
                            Button("Focus") {
                                Task { await viewModel.orchestrator.focusTerminalTab(tab) }
                            }
                            .buttonStyle(.borderless)
                            .font(.system(size: 10, weight: .semibold))
                            Button("Read") {
                                Task {
                                    _ = await viewModel.orchestrator.readSourceAloud(
                                        source: .activeTerminal,
                                        windowID: tab.windowID
                                    )
                                }
                            }
                            .buttonStyle(.borderless)
                            .font(.system(size: 10, weight: .semibold))
                        }
                        .padding(.vertical, 2)
                    }
                }

                if !viewModel.state.workspace.antigravitySessions.isEmpty {
                    Text("Antigravity Sessions")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(.secondary)
                        .padding(.top, 4)
                    ForEach(viewModel.state.workspace.antigravitySessions.prefix(5)) { session in
                        HStack(spacing: 6) {
                            Circle()
                                .fill(session.isRunning ? Color.orange : Color.cyan)
                                .frame(width: 6, height: 6)
                            Text(session.displayName)
                                .font(.system(size: 11))
                                .lineLimit(1)
                            Spacer()
                            Button("Open") {
                                Task { await viewModel.orchestrator.openAntigravitySessionInTerminal(session) }
                            }
                            .buttonStyle(.borderless)
                            .font(.system(size: 10, weight: .semibold))
                            Button("Read") {
                                Task {
                                    _ = await viewModel.orchestrator.readSourceAloud(
                                        source: .matchedSession,
                                        conversationID: session.id
                                    )
                                }
                            }
                            .buttonStyle(.borderless)
                            .font(.system(size: 10, weight: .semibold))
                        }
                        .padding(.vertical, 2)
                    }
                }
            }
        }
        .frame(maxHeight: 150)
    }

    private var statusColor: Color {
        if viewModel.state.isListening { return .cyan }
        if viewModel.state.isSpeaking { return .purple }
        if viewModel.state.isProcessing { return .orange }
        return .green
    }
}
