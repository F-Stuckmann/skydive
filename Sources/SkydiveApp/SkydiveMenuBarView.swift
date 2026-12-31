import AppKit
import AVFoundation
import SkydiveCore
import SwiftUI

/// Ultra-minimal `macq`-style macOS Menu Bar popover showing only live status, immediate dictation/read
/// triggers, current/last transcript (with inline Flag & Copy), actionable alerts, and a Settings button
/// that opens the dedicated native `Skydive Settings` window.
public struct SkydiveMenuBarView: View {
    @ObservedObject var viewModel: SkydiveViewModel
    let onOpenSettings: (SkydiveSettingsTab?) -> Void
    let onToggleHUD: () -> Void
    let onOpenCuratorWindow: (String?) -> Void
    let onReadSelectedText: () -> Void
    let onRequestPermission: (SkydivePermissionKind) -> Void
    let onDismissOptionalPermission: (SkydivePermissionKind) -> Void
    let onRefreshPermissions: () -> Void

    @State private var expectedTranscriptDraft: String = ""
    @State private var dismissedFlagBannerID: String?
    @State private var speechVolumeDraft: Double = Double(SpeechOutputPreferences.defaultVolume)
    @State private var isEditingVolumeSlider: Bool = false
    @State private var screenVisibleHeight: Double?
    @State private var measuredBodyHeight: CGFloat = 0

    public init(
        viewModel: SkydiveViewModel,
        onOpenSettings: @escaping (SkydiveSettingsTab?) -> Void,
        onToggleHUD: @escaping () -> Void,
        onOpenCuratorWindow: @escaping (String?) -> Void,
        onReadSelectedText: @escaping () -> Void,
        onRequestPermission: @escaping (SkydivePermissionKind) -> Void,
        onDismissOptionalPermission: @escaping (SkydivePermissionKind) -> Void,
        onRefreshPermissions: @escaping () -> Void
    ) {
        self.viewModel = viewModel
        self.onOpenSettings = onOpenSettings
        self.onToggleHUD = onToggleHUD
        self.onOpenCuratorWindow = onOpenCuratorWindow
        self.onReadSelectedText = onReadSelectedText
        self.onRequestPermission = onRequestPermission
        self.onDismissOptionalPermission = onDismissOptionalPermission
        self.onRefreshPermissions = onRefreshPermissions
    }

    private var attentionState: MenuBarAttentionState {
        let missingCount = viewModel.modelStatuses.filter { !$0.isInstalled }.count
        let updateLabel: String = {
            if let update = viewModel.availableUpdate, update.hasUpdate {
                switch update.strategy {
                case .releaseArchive(_, let displayTag, _, _, _, _):
                    return "Update available: \(displayTag)"
                case .sourceTarballBuild(let commit, _, _):
                    return "Update available: Head (\(commit.shortSHA))"
                case .upToDate:
                    return "Update available"
                }
            }
            return viewModel.updateProgress.message
        }()

        return MenuBarAttentionState(
            permissionSnapshot: viewModel.permissionSnapshot,
            isCheckingOrUpdating: viewModel.isCheckingOrUpdating,
            updateMessage: viewModel.updateProgress.message,
            updateFraction: viewModel.updateProgress.fractionCompleted,
            isDownloadingModels: viewModel.isDownloadingModels,
            modelDownloadMessage: viewModel.activeModelDownload?.message ?? "",
            modelDownloadFraction: viewModel.activeModelDownload?.fractionCompleted ?? 0,
            missingDefaultModelCount: missingCount,
            hasAvailableUpdate: viewModel.hasAvailableUpdate,
            availableUpdateLabel: updateLabel
        )
    }

    private var activeAttentionBanner: MenuBarAttentionBanner? {
        MenuBarAttentionResolver.resolve(attentionState)
    }

    private var settingsIndicatorSeverity: SettingsIndicatorSeverity {
        MenuBarAttentionResolver.indicatorSeverity(for: attentionState)
    }

    private var activeFlaggedBannerBundle: FlaggedInteractionBundle? {
        guard let bundle = viewModel.state.lastFlaggedBundle,
              bundle.interactionID != dismissedFlagBannerID
        else {
            return nil
        }
        return bundle
    }

    private var isLatestTranscriptionFlagged: Bool {
        guard let latestID = viewModel.state.lastInteractionID else { return false }
        if viewModel.state.lastFlaggedBundle?.interactionID == latestID { return true }
        return viewModel.state.recentTranscriptions.first(where: { $0.id == latestID })?.isFlagged == true
    }

    private var scrollHeight: CGFloat {
        CGFloat(
            MenuBarPopoverSizingPolicy.resolveScrollContainerHeight(
                measuredContentHeight: Double(measuredBodyHeight),
                screenVisibleHeight: screenVisibleHeight
            )
        )
    }

    public var body: some View {
        VStack(spacing: 0) {
            statusHeader
                .padding(.horizontal, 14)
                .padding(.vertical, 10)

            Divider()

            ScrollView(.vertical, showsIndicators: true) {
                VStack(alignment: .leading, spacing: 10) {
                    if let banner = activeAttentionBanner {
                        attentionStrip(banner)
                    }
                    primaryToggleButton
                    readerQuickButton
                    if viewModel.state.isSpeaking || viewModel.state.isAutoReadSelectionEnabled {
                        compactReadingVolumeRow
                    }
                    transcriptSection
                    if let bundle = activeFlaggedBannerBundle {
                        flaggedEvalDatasetBanner(bundle: bundle)
                    }
                }
                .padding(14)
                .frame(maxWidth: .infinity, alignment: .leading)
                .onGeometryChange(for: CGFloat.self) { proxy in
                    proxy.size.height
                } action: { newHeight in
                    if abs(newHeight - measuredBodyHeight) > 0.5 {
                        measuredBodyHeight = newHeight
                    }
                }
            }
            .scrollBounceBehavior(.basedOnSize)
            .frame(height: scrollHeight)

            Divider()

            footerActions
                .padding(.horizontal, 14)
                .padding(.vertical, 9)
        }
        .frame(width: CGFloat(MenuBarPopoverSizingPolicy.popoverWidth))
        .onAppear {
            screenVisibleHeight = activeScreenForCursor().map { Double($0.visibleFrame.height) }
            speechVolumeDraft = Double(viewModel.state.speechVolume)
            onRefreshPermissions()
            Task {
                _ = await viewModel.orchestrator.purgeExpiredUnflaggedTranscriptionsIfNeeded()
            }
        }
        .onChange(of: viewModel.state.speechVolume) { _, newValue in
            if !isEditingVolumeSlider {
                speechVolumeDraft = Double(newValue)
            }
        }
        .onChange(of: viewModel.state.lastFlaggedBundle?.interactionID) { _, newID in
            if newID != nil {
                dismissedFlagBannerID = nil
                expectedTranscriptDraft = viewModel.state.lastFlaggedBundle?.expectedTranscript ?? ""
            }
        }
    }

    // MARK: - Pinned Header

    private var statusHeader: some View {
        HStack(spacing: 9) {
            ZStack {
                Circle()
                    .fill(statusColor.opacity(0.18))
                    .frame(width: 24, height: 24)
                Circle()
                    .fill(statusColor)
                    .frame(width: 9, height: 9)
            }

            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: 6) {
                    Text("Skydive")
                        .font(.system(size: 13.5, weight: .bold))
                    Text(statusBadgeText)
                        .font(.system(size: 9.5, weight: .semibold))
                        .padding(.horizontal, 5.5)
                        .padding(.vertical, 1.5)
                        .background(statusColor.opacity(0.16), in: Capsule())
                        .foregroundStyle(statusColor)
                }
                Text(viewModel.state.lastOverlayMessage)
                    .font(.system(size: 10.5))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            Spacer(minLength: 6)

            Button {
                onOpenSettings(nil)
            } label: {
                ZStack(alignment: .topTrailing) {
                    Image(systemName: "gearshape")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(.secondary)
                        .frame(width: 24, height: 24)
                    if settingsIndicatorSeverity != .none {
                        Circle()
                            .fill(settingsIndicatorSeverity == .warning ? Color.orange : Color.accentColor)
                            .frame(width: 6, height: 6)
                            .offset(x: -1, y: 2)
                    }
                }
            }
            .buttonStyle(.borderless)
            .keyboardShortcut(",", modifiers: .command)
            .help("Settings… (⌘,)")
        }
    }

    // MARK: - Conditional Attention Strip

    @ViewBuilder
    private func attentionStrip(_ banner: MenuBarAttentionBanner) -> some View {
        switch banner {
        case .permissionsMissing(let missingEntries):
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .font(.system(size: 11))
                        .foregroundStyle(.orange)
                    Text("Permissions Needed (\(missingEntries.count))")
                        .font(.system(size: 10.5, weight: .semibold))
                        .lineLimit(1)
                    Spacer(minLength: 4)
                    Button("All…") {
                        onOpenSettings(.diagnostics)
                    }
                    .buttonStyle(.borderless)
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(.secondary)
                    .help("Open Diagnostics & Permissions in Settings")
                }

                ForEach(missingEntries) { entry in
                    let isBusy = viewModel.activePermissionRequestKind == entry.kind
                    HStack(spacing: 6) {
                        VStack(alignment: .leading, spacing: 0.5) {
                            Text(entry.kind.title)
                                .font(.system(size: 10.5, weight: .semibold))
                                .lineLimit(1)
                            Text(entry.kind.shortReason)
                                .font(.system(size: 9.5))
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                        }
                        Spacer(minLength: 4)
                        Button {
                            onRequestPermission(entry.kind)
                        } label: {
                            if isBusy {
                                ProgressView()
                                    .controlSize(.mini)
                            } else {
                                Text(entry.primaryActionLabel)
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.orange)
                        .controlSize(.mini)
                        .disabled(isBusy)

                        if entry.kind == .accessibility {
                            Button("Fix…") {
                                onOpenSettings(.diagnostics)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        } else if entry.canDismissFromMenuBar {
                            Button {
                                onDismissOptionalPermission(entry.kind)
                            } label: {
                                Image(systemName: "xmark")
                                    .font(.system(size: 9, weight: .semibold))
                                    .foregroundStyle(.secondary)
                            }
                            .buttonStyle(.borderless)
                            .help("Skip for now — feature stays disabled without prompting; grant anytime in Settings > Diagnostics")
                        }
                    }
                }
            }
            .padding(8)
            .background(Color.orange.opacity(0.10), in: RoundedRectangle(cornerRadius: 8))
            .overlay(
                RoundedRectangle(cornerRadius: 8)
                    .stroke(Color.orange.opacity(0.28), lineWidth: 1)
            )

        case .updateInProgress(let message, let fraction),
             .modelDownloadInProgress(let message, let fraction):
            Button {
                onOpenSettings(.modelsAndUpdates)
            } label: {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 6) {
                        Text(message)
                            .font(.system(size: 10.5, weight: .medium))
                            .foregroundStyle(.primary)
                            .lineLimit(1)
                        Spacer()
                        Text("\(Int((fraction * 100).rounded()))%")
                            .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    ProgressView(value: max(0.04, fraction))
                        .controlSize(.small)
                }
                .padding(8)
                .background(Color.accentColor.opacity(0.08), in: RoundedRectangle(cornerRadius: 8))
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(Color.accentColor.opacity(0.24), lineWidth: 1)
                )
            }
            .buttonStyle(.plain)
            .help("Open Models & Updates in Settings")

        case .missingDefaultModels(let count):
            HStack(spacing: 6) {
                Image(systemName: "shippingbox.fill")
                    .font(.system(size: 11))
                    .foregroundStyle(.orange)
                Text("\(count) default model\(count == 1 ? "" : "s") missing")
                    .font(.system(size: 10.5, weight: .medium))
                    .lineLimit(1)
                Spacer(minLength: 4)
                Button("Set Up…") {
                    onOpenSettings(.modelsAndUpdates)
                }
                .buttonStyle(.borderedProminent)
                .tint(.orange)
                .controlSize(.mini)
            }
            .padding(8)
            .background(Color.orange.opacity(0.10), in: RoundedRectangle(cornerRadius: 8))
            .overlay(
                RoundedRectangle(cornerRadius: 8)
                    .stroke(Color.orange.opacity(0.28), lineWidth: 1)
            )

        case .updateAvailable(let label):
            HStack(spacing: 6) {
                Image(systemName: "arrow.down.circle.fill")
                    .font(.system(size: 11))
                    .foregroundStyle(Color.accentColor)
                Text(label)
                    .font(.system(size: 10.5, weight: .medium))
                    .lineLimit(1)
                Spacer(minLength: 4)
                Button("Update…") {
                    onOpenSettings(.modelsAndUpdates)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.mini)
            }
            .padding(8)
            .background(Color.accentColor.opacity(0.09), in: RoundedRectangle(cornerRadius: 8))
            .overlay(
                RoundedRectangle(cornerRadius: 8)
                    .stroke(Color.accentColor.opacity(0.25), lineWidth: 1)
            )
        }
    }

    // MARK: - Primary Controls

    private var primaryToggleButton: some View {
        Button {
            Task { await viewModel.orchestrator.handlePrimaryHotkey() }
        } label: {
            HStack {
                Image(systemName: viewModel.state.isListening ? "stop.circle.fill" : "mic.fill")
                Text(viewModel.state.isListening ? "Disable Dictation" : "Enable Live Dictation")
                    .fontWeight(.semibold)
                Spacer()
                Text(viewModel.activeHotkeySummary)
                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                    .lineLimit(1)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.white.opacity(0.18), in: RoundedRectangle(cornerRadius: 4))
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 3)
        }
        .buttonStyle(.borderedProminent)
        .tint(viewModel.state.isListening ? .red : .accentColor)
    }

    private var readerQuickButton: some View {
        let isReaderActive = viewModel.state.isSpeaking || viewModel.state.isAutoReadSelectionEnabled
        let title: String = {
            if viewModel.state.isSpeaking { return "Stop Reading" }
            if viewModel.state.isAutoReadSelectionEnabled { return "Auto-Read ON · Stop" }
            return "Read Selected Text"
        }()

        return Button {
            onReadSelectedText()
        } label: {
            HStack(spacing: 6) {
                Image(systemName: isReaderActive ? "stop.fill" : "speaker.wave.2.fill")
                    .font(.system(size: 11, weight: .semibold))
                Text(title)
                    .font(.system(size: 11, weight: .semibold))
                Spacer()
                Text(viewModel.readSelectedTextHotkeySummary)
                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                    .foregroundStyle(isReaderActive ? Color.white.opacity(0.9) : Color.secondary)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(
                        (isReaderActive ? Color.white.opacity(0.18) : Color.primary.opacity(0.06)),
                        in: RoundedRectangle(cornerRadius: 4)
                    )
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 2)
        }
        .buttonStyle(.bordered)
        .tint(isReaderActive ? .orange : .secondary)
        .controlSize(.small)
    }

    private var compactReadingVolumeRow: some View {
        let clamped = SpeechOutputPreferences.clampVolume(Float(speechVolumeDraft))
        let pct = Int((clamped * 100.0).rounded())
        return HStack(spacing: 7) {
            Image(systemName: pct == 0 ? "speaker.slash.fill" : "speaker.wave.1.fill")
                .font(.system(size: 10.5))
                .foregroundStyle(.secondary)
                .frame(width: 14)
            Slider(
                value: Binding(
                    get: { speechVolumeDraft },
                    set: { newValue in
                        speechVolumeDraft = newValue
                        viewModel.orchestrator.setSpeechVolume(
                            SpeechOutputPreferences.clampVolume(Float(newValue))
                        )
                    }
                ),
                in: Double(SpeechOutputPreferences.minVolume)...Double(SpeechOutputPreferences.maxVolume),
                step: Double(SpeechOutputPreferences.volumeStep),
                onEditingChanged: { editing in
                    isEditingVolumeSlider = editing
                }
            )
            .controlSize(.mini)
            Text("\(pct)%")
                .font(.system(size: 10, weight: .medium, design: .monospaced))
                .foregroundStyle(.secondary)
                .frame(width: 32, alignment: .trailing)
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 2)
    }

    // MARK: - Live / Last Transcript Card

    private var transcriptSection: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 5) {
                Image(systemName: "cursorarrow.rays")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                Text("Cursor: \(viewModel.state.workspace.cursor.appName)")
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(.secondary)
                if !viewModel.state.workspace.cursor.windowTitle.isEmpty {
                    Text("· \(viewModel.state.workspace.cursor.windowTitle)")
                        .font(.system(size: 10.5))
                        .foregroundStyle(.tertiary)
                        .lineLimit(1)
                }
            }

            VStack(alignment: .leading, spacing: 4) {
                if viewModel.state.isListening {
                    if !viewModel.state.livePartialTranscript.isEmpty {
                        Text(viewModel.state.livePartialTranscript)
                            .font(.system(size: 12))
                            .foregroundStyle(.primary)
                            .lineLimit(4)
                    } else {
                        Text("Streaming live — speak naturally. Press Esc to abort, or \(viewModel.activeHotkeySummary) to stop.")
                            .font(.system(size: 11))
                            .foregroundStyle(.secondary)
                    }
                } else if viewModel.state.isProcessing {
                    HStack(spacing: 6) {
                        ProgressView()
                            .controlSize(.small)
                        Text(viewModel.state.lastOverlayMessage)
                            .font(.system(size: 11))
                            .foregroundStyle(.secondary)
                    }
                } else if !viewModel.state.lastRefinedText.isEmpty {
                    HStack(alignment: .top) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Last inserted")
                                .font(.system(size: 9.5, weight: .semibold))
                                .foregroundStyle(.secondary)
                            Text(viewModel.state.lastRefinedText)
                                .font(.system(size: 11.5))
                                .lineLimit(4)
                        }
                        Spacer(minLength: 6)
                        HStack(spacing: 6) {
                            Button {
                                Task {
                                    _ = await viewModel.orchestrator.flagLastInteraction(source: .menuBarButton)
                                }
                            } label: {
                                Image(systemName: isLatestTranscriptionFlagged ? "flag.fill" : "flag")
                                    .font(.system(size: 11))
                                    .foregroundStyle(isLatestTranscriptionFlagged ? Color.orange : Color.secondary)
                            }
                            .buttonStyle(.borderless)
                            .help("Flag bad transcription & auto-add to eval dataset")

                            Button {
                                NSPasteboard.general.clearContents()
                                NSPasteboard.general.setString(viewModel.state.lastRefinedText, forType: .string)
                            } label: {
                                Image(systemName: "doc.on.doc")
                                    .font(.system(size: 11))
                            }
                            .buttonStyle(.borderless)
                            .help("Copy last dictated text")
                        }
                    }
                } else {
                    Text("Press \(viewModel.activeHotkeySummary) anywhere to dictate; press again to stop.")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                }

                if let err = viewModel.state.lastError, !err.isEmpty {
                    Text(err)
                        .font(.system(size: 10, weight: .medium))
                        .foregroundStyle(.red)
                        .lineLimit(3)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(8)
            .background(Color.primary.opacity(0.05), in: RoundedRectangle(cornerRadius: 8))
        }
    }

    // MARK: - Conditional Post-Flag Banner

    private func flaggedEvalDatasetBanner(bundle: FlaggedInteractionBundle) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "flag.fill")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.orange)
                Text(bundle.addedToEvalDataset ? "Added to Eval Dataset" : "Flagged Transcription")
                    .font(.system(size: 10.5, weight: .semibold))
                if let total = bundle.evalDatasetTotalCases {
                    Text("· \(total)")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button {
                    dismissedFlagBannerID = bundle.interactionID
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 9, weight: .semibold))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.borderless)
                .help("Dismiss banner")
            }

            if !bundle.rawTranscript.isEmpty {
                Text("Heard: \"\(bundle.rawTranscript)\"")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }

            if let saved = bundle.expectedTranscript, !saved.isEmpty {
                HStack(spacing: 4) {
                    Image(systemName: "checkmark.circle.fill")
                        .font(.system(size: 10))
                        .foregroundStyle(.green)
                    Text("Expected: \(saved)")
                        .font(.system(size: 10, weight: .medium))
                        .lineLimit(2)
                }
            }

            HStack(spacing: 5) {
                TextField("Expected transcript…", text: $expectedTranscriptDraft)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 10.5))
                    .onSubmit {
                        saveDraftExpectedTranscript(for: bundle.interactionID)
                    }
                Button("Save") {
                    saveDraftExpectedTranscript(for: bundle.interactionID)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(expectedTranscriptDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                Button {
                    onOpenCuratorWindow(bundle.interactionID)
                } label: {
                    Image(systemName: "macwindow.badge.plus")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("Open in Flagged Dataset Curator window")
            }
        }
        .padding(8)
        .background(Color.orange.opacity(0.09), in: RoundedRectangle(cornerRadius: 8))
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(Color.orange.opacity(0.28), lineWidth: 1)
        )
    }

    private func saveDraftExpectedTranscript(for interactionID: String) {
        let trimmed = expectedTranscriptDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        Task {
            _ = await viewModel.orchestrator.saveExpectedTranscript(
                interactionID: interactionID,
                expectedTranscript: trimmed
            )
        }
    }

    // MARK: - Pinned Footer

    private var footerActions: some View {
        let flaggedCount = viewModel.state.flaggedDatasetSummary.totalFlagged
        return HStack(spacing: 8) {
            Button {
                onOpenSettings(nil)
            } label: {
                Label("Settings…", systemImage: "gearshape")
                    .font(.system(size: 11, weight: .medium))
            }
            .buttonStyle(.bordered)
            .controlSize(.small)

            Button {
                onOpenCuratorWindow(nil)
            } label: {
                HStack(spacing: 4) {
                    Text("Curator")
                        .font(.system(size: 11, weight: .medium))
                    if flaggedCount > 0 {
                        Text("\(flaggedCount)")
                            .font(.system(size: 9, weight: .bold, design: .rounded))
                            .padding(.horizontal, 4.5)
                            .padding(.vertical, 0.5)
                            .background(Color.accentColor.opacity(0.18), in: Capsule())
                            .foregroundStyle(Color.accentColor)
                    }
                }
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .help("Open Flagged Dataset Curator window")

            Button(viewModel.isHUDVisible ? "Hide HUD" : "HUD") {
                onToggleHUD()
            }
            .buttonStyle(.bordered)
            .controlSize(.small)

            Spacer(minLength: 4)

            Button("Quit") {
                NSApplication.shared.terminate(nil)
            }
            .buttonStyle(.borderless)
            .font(.system(size: 11, weight: .medium))
            .foregroundStyle(.secondary)
        }
    }

    private var statusBadgeText: String {
        if viewModel.state.isListening { return "LISTENING" }
        if viewModel.state.isProcessing { return "PROCESSING" }
        if viewModel.state.isSpeaking { return "SPEAKING" }
        if viewModel.state.isAutoReadSelectionEnabled { return "AUTO-READ" }
        if viewModel.permissionSnapshot.hasMissingCorePermissions { return "SETUP NEEDED" }
        if viewModel.permissionSnapshot.hasAnyMissingForMenuBar { return "PERMISSIONS" }
        if viewModel.state.lastError != nil { return "ERROR" }
        return "READY"
    }

    private var statusColor: Color {
        if viewModel.state.isListening { return .red }
        if viewModel.state.isProcessing { return .orange }
        if viewModel.state.isSpeaking || viewModel.state.isAutoReadSelectionEnabled { return .purple }
        if viewModel.permissionSnapshot.hasAnyMissingForMenuBar { return .orange }
        if viewModel.state.lastError != nil { return .red }
        return .green
    }
}
