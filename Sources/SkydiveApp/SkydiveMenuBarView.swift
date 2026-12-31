import AppKit
import AVFoundation
import SkydiveCore
import SwiftUI

/// Rich macOS Menu Bar status popover showing live dictation status, `Fn + Space` hotkey health,
/// Accessibility/Microphone permissions, active STT/LLM stack, cursor target, and recent output.
public struct SkydiveMenuBarView: View {
    @ObservedObject var viewModel: SkydiveViewModel
    let onToggleHUD: () -> Void
    let onOpenCuratorWindow: (String?) -> Void
    let onPromptAccessibility: () -> Void
    let onOpenAccessibilitySettings: () -> Void
    let onRepairAccessibility: () -> Void
    let onRefreshAccessibilityDiagnostics: () -> Void
    let onRequestMicrophone: () -> Void
    let onOpenMicrophoneSettings: () -> Void
    let onStartHotkeyRecording: (HotkeyRecordingTarget) -> Void
    let onCancelHotkeyRecording: () -> Void
    let onResetActionHotkey: (SkydiveHotkeyTrigger) -> Void
    let onReadSelectedText: () -> Void
    let onAssignPendingCapture: (AttachedKeyboardInfo) -> Void
    let onRemoveKeyboardOverride: (KeyboardDeviceIdentifier) -> Void
    let onUpdateHotkeyOptions: (Bool?, Bool?) -> Void
    let onResetAllHotkeys: () -> Void
    let onRefreshKeyboards: () -> Void
    let onSelectUpdateChannel: (UpdateChannel) -> Void
    let onCheckAndUpdate: () -> Void
    let onCancelUpdate: () -> Void
    let onDownloadDefaultModels: (Bool) -> Void
    let onCancelModelDownload: () -> Void
    let onOpenModelsFolder: () -> Void
    var onCopyPerfReport: () -> Void = {}
    var onExportPerfReport: () -> Void = {}

    @State private var expectedTranscriptDraft: String = ""
    @State private var dismissedFlagBannerID: String?
    @State private var showCustomVocabulary: Bool = false
    @State private var newVocabularyDraft: String = ""
    @State private var vocabularyFeedback: String?
    @State private var showHotkeySettings: Bool = false
    @State private var showUpdatesAndModels: Bool = false
    @State private var showVoiceControls: Bool = false
    @State private var speechSpeedDraft: Double = Double(SpeechOutputPreferences.defaultSpeed)
    @State private var isEditingSpeedSlider: Bool = false
    @State private var contextSizeDraft: Double = Double(WindowContextBudget.defaultMaxCharacters)
    @State private var isEditingContextSlider: Bool = false

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            statusHeader
            primaryToggleButton
            readerQuickButton
            transcriptSection
            if let bundle = activeFlaggedBannerBundle {
                flaggedEvalDatasetBanner(bundle: bundle)
            }
            if !viewModel.state.recentTranscriptions.isEmpty {
                recentTranscriptionsSection
            }
            flaggedDatasetCuratorBox
            Divider()
            modeSection
            Divider()
            voiceAndSpeedSection
            Divider()
            customVocabularySection
            Divider()
            hotkeySettingsSection
            Divider()
            updatesAndModelsSection
            Divider()
            healthAndPermissionsSection
            Divider()
            footerActions
        }
        .padding(14)
        .frame(width: 360)
        .onAppear {
            contextSizeDraft = Double(viewModel.state.windowContextMaxCharacters)
            speechSpeedDraft = Double(viewModel.state.speechSpeed)
            onRefreshKeyboards()
            onRefreshAccessibilityDiagnostics()
            Task {
                _ = await viewModel.orchestrator.purgeExpiredUnflaggedTranscriptionsIfNeeded()
                _ = await viewModel.orchestrator.reloadCustomVocabulary()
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
        .onDisappear {
            if viewModel.isRecordingHotkey {
                onCancelHotkeyRecording()
            }
        }
        .onChange(of: viewModel.state.lastFlaggedBundle?.interactionID) { _, newID in
            if newID != nil {
                dismissedFlagBannerID = nil
                expectedTranscriptDraft = viewModel.state.lastFlaggedBundle?.expectedTranscript ?? ""
            }
        }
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

    private var statusHeader: some View {
        HStack(spacing: 10) {
            ZStack {
                Circle()
                    .fill(statusColor.opacity(0.18))
                    .frame(width: 28, height: 28)
                Circle()
                    .fill(statusColor)
                    .frame(width: 10, height: 10)
            }

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text("Skydive")
                        .font(.system(size: 14, weight: .bold))
                    Text(viewModel.appVersionString)
                        .font(.system(size: 9, weight: .medium, design: .monospaced))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(Color.primary.opacity(0.08), in: Capsule())
                        .foregroundStyle(.secondary)
                    if viewModel.hasAvailableUpdate {
                        Circle()
                            .fill(Color.accentColor)
                            .frame(width: 6, height: 6)
                            .help("Update available on GitHub")
                    }
                    Text(statusBadgeText)
                        .font(.system(size: 10, weight: .semibold))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(statusColor.opacity(0.16), in: Capsule())
                        .foregroundStyle(statusColor)
                }
                Text(viewModel.state.lastOverlayMessage)
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            Spacer()

            Button {
                viewModel.refresh()
            } label: {
                Image(systemName: "arrow.clockwise")
                    .font(.system(size: 12, weight: .medium))
            }
            .buttonStyle(.borderless)
            .help("Refresh permissions, STT/LLM status, and cursor")
        }
    }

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
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .lineLimit(1)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.white.opacity(0.18), in: RoundedRectangle(cornerRadius: 4))
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 4)
        }
        .buttonStyle(.borderedProminent)
        .tint(viewModel.state.isListening ? .red : .accentColor)
    }

    private var readerQuickButton: some View {
        Button {
            onReadSelectedText()
        } label: {
            HStack(spacing: 6) {
                Image(systemName: viewModel.state.isSpeaking ? "stop.fill" : "speaker.wave.2.fill")
                    .font(.system(size: 11, weight: .semibold))
                Text(viewModel.state.isSpeaking ? "Stop Reading" : "Read Selected Text")
                    .font(.system(size: 11, weight: .semibold))
                Spacer()
                Text(viewModel.readSelectedTextHotkeySummary)
                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                    .foregroundStyle(viewModel.state.isSpeaking ? Color.white.opacity(0.9) : Color.secondary)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(
                        (viewModel.state.isSpeaking ? Color.white.opacity(0.18) : Color.primary.opacity(0.06)),
                        in: RoundedRectangle(cornerRadius: 4)
                    )
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 2)
        }
        .buttonStyle(.bordered)
        .tint(viewModel.state.isSpeaking ? .orange : .secondary)
        .controlSize(.small)
    }

    private var transcriptSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 5) {
                Image(systemName: "cursorarrow.rays")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                Text("Cursor: \(viewModel.state.workspace.cursor.appName)")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.secondary)
                if !viewModel.state.workspace.cursor.windowTitle.isEmpty {
                    Text("· \(viewModel.state.workspace.cursor.windowTitle)")
                        .font(.system(size: 11))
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
                            .lineLimit(3)
                    } else {
                        Text("Streaming live — speak naturally and text inserts as you pause. Press Esc to abort current voice, or \(viewModel.activeHotkeySummary) to disable.")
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
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundStyle(.secondary)
                            Text(viewModel.state.lastRefinedText)
                                .font(.system(size: 12))
                                .lineLimit(3)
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
                    Text("Press \(viewModel.activeHotkeySummary) anywhere to start dictating; press again to stop.")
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

    private func flaggedEvalDatasetBanner(bundle: FlaggedInteractionBundle) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "flag.fill")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.orange)
                Text(bundle.addedToEvalDataset ? "Added to Eval Dataset" : "Flagged Bad Transcription")
                    .font(.system(size: 11, weight: .semibold))
                if let total = bundle.evalDatasetTotalCases {
                    Text("· \(total) cases")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                }
                if let dur = bundle.audioDurationSeconds, dur > 0 {
                    Text(String(format: "· %.1fs WAV", dur))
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

            if let datasetPath = bundle.evalDatasetPath {
                Text(URL(fileURLWithPath: datasetPath).lastPathComponent)
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundStyle(.tertiary)
                    .lineLimit(1)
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

            HStack(spacing: 6) {
                TextField("Expected transcript (optional)...", text: $expectedTranscriptDraft)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 11))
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

    private var recentTranscriptionsSection: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text("Recent Transcriptions")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                if viewModel.state.isListening {
                    Text("Kept while dictating")
                        .font(.system(size: 9))
                        .foregroundStyle(.tertiary)
                } else if let expiresAt = viewModel.state.unflaggedRetentionExpiresAt {
                    TimelineView(.periodic(from: .now, by: 1.0)) { timeline in
                        let remaining = max(0, Int(ceil(expiresAt.timeIntervalSince(timeline.date))))
                        Text(Self.formatRetentionCountdown(remainingSeconds: remaining))
                            .font(.system(size: 9, design: .monospaced))
                            .foregroundStyle(.tertiary)
                    }
                } else {
                    Text("Click flag to add to eval dataset")
                        .font(.system(size: 9))
                        .foregroundStyle(.tertiary)
                }
            }

            VStack(spacing: 4) {
                ForEach(viewModel.state.recentTranscriptions.prefix(4)) { item in
                    HStack(spacing: 6) {
                        Text(item.displayText)
                            .font(.system(size: 11))
                            .foregroundStyle(item.isFlagged ? .primary : .secondary)
                            .lineLimit(1)
                            .truncationMode(.tail)

                        Spacer(minLength: 4)

                        if item.hasAudio {
                            Image(systemName: "waveform")
                                .font(.system(size: 9))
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
                                .font(.system(size: 10, weight: .medium))
                                .foregroundStyle(item.isFlagged ? Color.orange : Color.secondary)
                        }
                        .buttonStyle(.borderless)
                        .help(
                            item.addedToEvalDataset
                                ? "Already added to transcription_eval.jsonl (click to edit expected text)"
                                : "Flag bad transcription & auto-add to transcription_eval.jsonl"
                        )
                    }
                    .padding(.horizontal, 7)
                    .padding(.vertical, 4)
                    .background(
                        item.isFlagged ? Color.orange.opacity(0.08) : Color.primary.opacity(0.03),
                        in: RoundedRectangle(cornerRadius: 6)
                    )
                }
            }
        }
    }

    private var flaggedDatasetCuratorBox: some View {
        let summary = viewModel.state.flaggedDatasetSummary
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "tray.full.fill")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(Color.accentColor)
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
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }

            Button {
                onOpenCuratorWindow(nil)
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
        .padding(9)
        .background(Color.accentColor.opacity(0.07), in: RoundedRectangle(cornerRadius: 8))
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(Color.accentColor.opacity(0.22), lineWidth: 1)
        )
    }

    private func curatorCountChip(_ label: String, color: Color) -> some View {
        Text(label)
            .font(.system(size: 9, weight: .semibold))
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(color.opacity(0.15), in: Capsule())
            .foregroundStyle(color)
    }

    private var modeSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Dictation Mode")
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(.secondary)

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
                .font(.system(size: 11))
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

            Toggle(
                isOn: Binding(
                    get: { viewModel.state.windowContextLLMEnabled },
                    set: { enabled in
                        viewModel.orchestrator.setWindowContextLLMEnabled(enabled)
                        viewModel.refreshModelStatuses()
                    }
                )
            ) {
                HStack(spacing: 5) {
                    Text("Window Context LLM (priming)")
                        .font(.system(size: 11))
                    Text(viewModel.state.windowContextLLMEnabled ? "ON" : "0 MB")
                        .font(.system(size: 9, weight: .semibold, design: .monospaced))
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
            whisperGPUAccelerationControl
            systemAudioFlaggingControl
            lowMemoryModeControl
        }
    }

    private var lowMemoryModeControl: some View {
        let enabled = viewModel.state.lowMemoryModeEnabled
        let planLabel = viewModel.state.lowMemoryAllocationPlan?.summaryLabel
            ?? "Cohere 2 Nano Pure-ANE + Silero VAD (≤ 2.3 GB total)."
        return VStack(alignment: .leading, spacing: 2) {
            Toggle(
                isOn: Binding(
                    get: { viewModel.state.lowMemoryModeEnabled },
                    set: { newValue in
                        viewModel.orchestrator.setLowMemoryModeEnabled(newValue)
                        viewModel.refreshModelStatuses()
                    }
                )
            ) {
                HStack(spacing: 5) {
                    Text("Low Memory Mode (≤ 4 GB RAM)")
                        .font(.system(size: 11))
                    Text(enabled ? "≤4 GB" : "Full")
                        .font(.system(size: 9, weight: .semibold, design: .monospaced))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(
                            (enabled ? Color.green : Color.secondary).opacity(0.16),
                            in: Capsule()
                        )
                        .foregroundStyle(enabled ? Color.green : Color.secondary)
                }
            }
            .toggleStyle(.switch)
            .controlSize(.small)

            Text(
                enabled
                    ? planLabel
                    : "Full performance: Cohere 2 Nano Pure-ANE (B=4 AC Ctx) + warm LLMs (~2.3 GB RAM)."
            )
            .font(.system(size: 9.5))
            .foregroundStyle(.tertiary)
        }
        .padding(.top, 2)
    }

    private var whisperGPUAccelerationControl: some View {
        let enabled = viewModel.state.whisperGPUAccelerationEnabled
        return VStack(alignment: .leading, spacing: 2) {
            Toggle(
                isOn: Binding(
                    get: { viewModel.state.whisperGPUAccelerationEnabled },
                    set: { newValue in
                        viewModel.orchestrator.setWhisperGPUAccelerationEnabled(newValue)
                    }
                )
            ) {
                HStack(spacing: 5) {
                    Text("GPU Acceleration (Speech Encoder)")
                        .font(.system(size: 11))
                    Text(enabled ? "GPU+ANE" : "0% GPU")
                        .font(.system(size: 9, weight: .semibold, design: .monospaced))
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
                    : "Pure ANE (0% GPU) encoder + decoder. Tick on for lowest latency."
            )
            .font(.system(size: 9.5))
            .foregroundStyle(.tertiary)
        }
        .padding(.top, 2)
    }

    private var systemAudioFlaggingControl: some View {
        VStack(alignment: .leading, spacing: 2) {
            Toggle(
                isOn: Binding(
                    get: { viewModel.state.captureSystemAudioForFlagging },
                    set: { enabled in
                        viewModel.orchestrator.setCaptureSystemAudioForFlagging(enabled)
                    }
                )
            ) {
                Text("Capture speaker audio on flag (for AEC eval)")
                    .font(.system(size: 10.5))
            }
            .toggleStyle(.switch)
            .controlSize(.small)

            Text("Saves aligned playback audio only on flagged turns; auto-purged if unflagged.")
                .font(.system(size: 9.5))
                .foregroundStyle(.tertiary)
        }
        .padding(.top, 2)
    }

    private var windowContextSizeControl: some View {
        let displayedChars = WindowContextBudget.clamp(Int(contextSizeDraft.rounded()))
        let estTokens = WindowContextBudget.estimatedTokens(forCharacters: displayedChars)
        return VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 6) {
                Text("Window Context Size")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                Text("\(displayedChars) chars (~\(estTokens) tok)")
                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                    .foregroundStyle(.secondary)
                if displayedChars != WindowContextBudget.defaultMaxCharacters {
                    Button("Reset") {
                        let def = WindowContextBudget.defaultMaxCharacters
                        contextSizeDraft = Double(def)
                        viewModel.orchestrator.setWindowContextMaxCharacters(def)
                    }
                    .buttonStyle(.borderless)
                    .font(.system(size: 9.5, weight: .semibold))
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

            Text("Raw window text summarized for Whisper priming (default: \(WindowContextBudget.defaultMaxCharacters) chars).")
                .font(.system(size: 9.5))
                .foregroundStyle(.tertiary)
        }
        .padding(.top, 2)
    }

    private var voiceAndSpeedSection: some View {
        let displayedSpeed = Double(SpeechOutputPreferences.clampSpeed(Float(speechSpeedDraft)))
        let speedLabel = String(format: "%.2fx", displayedSpeed)
        let voices = viewModel.state.availableSpeechVoices
        let femaleVoices = voices.filter { $0.group == "Female" }
        let maleVoices = voices.filter { $0.group == "Male" }
        let customVoices = voices.filter { $0.group != "Female" && $0.group != "Male" }
        let isDefaultSpeed = abs(displayedSpeed - Double(SpeechOutputPreferences.defaultSpeed)) <= 0.005

        return VStack(alignment: .leading, spacing: 8) {
            Button {
                withAnimation(.easeInOut(duration: 0.15)) {
                    showVoiceControls.toggle()
                }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "speaker.wave.2")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(Color.accentColor)
                    Text("Voice & Speed")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.primary)
                    Spacer()
                    Text("\(viewModel.state.speechVoice) · \(speedLabel)")
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Image(systemName: showVoiceControls ? "chevron.up" : "chevron.down")
                        .font(.system(size: 9, weight: .semibold))
                        .foregroundStyle(.secondary)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if showVoiceControls {
                VStack(alignment: .leading, spacing: 8) {
                    // Voice selector header + live preview/stop button
                    HStack(spacing: 6) {
                        Text("Voice")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button {
                            Task { await viewModel.orchestrator.previewSpeechVoice() }
                        } label: {
                            Label(
                                viewModel.state.isSpeaking ? "Stop" : "Test",
                                systemImage: viewModel.state.isSpeaking ? "stop.fill" : "play.fill"
                            )
                            .font(.system(size: 9.5, weight: .semibold))
                        }
                        .buttonStyle(.bordered)
                        .tint(viewModel.state.isSpeaking ? .orange : .accentColor)
                        .controlSize(.mini)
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

                    Divider().opacity(0.45)

                    // Speed slider + reset + quick presets
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 6) {
                            Text("Speed")
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundStyle(.secondary)
                            Spacer()
                            Text(speedLabel)
                                .font(.system(size: 10, weight: .medium, design: .monospaced))
                                .foregroundStyle(.secondary)
                            if !isDefaultSpeed {
                                Button("Reset") {
                                    let def = SpeechOutputPreferences.defaultSpeed
                                    speechSpeedDraft = Double(def)
                                    viewModel.orchestrator.setSpeechSpeed(def)
                                }
                                .buttonStyle(.borderless)
                                .font(.system(size: 9.5, weight: .semibold))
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

                        HStack(spacing: 4) {
                            ForEach(SpeechOutputPreferences.speedPresets, id: \.self) { preset in
                                let isSelected = abs(displayedSpeed - Double(preset)) <= 0.015
                                Button {
                                    speechSpeedDraft = Double(preset)
                                    viewModel.orchestrator.setSpeechSpeed(preset)
                                } label: {
                                    Text(String(format: "%.2fx", preset))
                                        .font(.system(size: 9, weight: isSelected ? .bold : .medium, design: .monospaced))
                                        .frame(maxWidth: .infinity)
                                        .padding(.vertical, 3)
                                        .background(
                                            isSelected ? Color.accentColor.opacity(0.20) : Color.primary.opacity(0.05),
                                            in: RoundedRectangle(cornerRadius: 4)
                                        )
                                        .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }

                    Text(viewModel.state.activeSpeechOutputBackendName)
                        .font(.system(size: 9.5))
                        .foregroundStyle(.tertiary)
                        .lineLimit(1)
                }
                .padding(8)
                .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 8))
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(Color.primary.opacity(0.08), lineWidth: 1)
                )
            }
        }
    }

    private func voiceRow(title: String, options: [SpeechVoiceOption]) -> some View {
        HStack(spacing: 4) {
            Text(title)
                .font(.system(size: 9, weight: .medium))
                .foregroundStyle(.tertiary)
                .frame(width: 40, alignment: .leading)
            ForEach(options) { option in
                let isSelected = viewModel.state.speechVoice.caseInsensitiveCompare(option.id) == .orderedSame
                Button {
                    viewModel.orchestrator.setSpeechVoice(option.id)
                } label: {
                    Text(option.id)
                        .font(.system(size: 10, weight: isSelected ? .bold : .medium, design: .monospaced))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 3)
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

    private var customVocabularySection: some View {
        let terms = viewModel.state.customVocabularyTerms
        return VStack(alignment: .leading, spacing: 8) {
            Button {
                withAnimation(.easeInOut(duration: 0.15)) {
                    showCustomVocabulary.toggle()
                }
                if showCustomVocabulary {
                    Task { _ = await viewModel.orchestrator.reloadCustomVocabulary() }
                }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "text.book.closed")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(Color.accentColor)
                    Text("Custom Vocabulary")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.primary)
                    Spacer()
                    Text(terms.isEmpty ? "Empty" : "\(terms.count) \(terms.count == 1 ? "term" : "terms")")
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Image(systemName: showCustomVocabulary ? "chevron.up" : "chevron.down")
                        .font(.system(size: 9, weight: .semibold))
                        .foregroundStyle(.secondary)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if showCustomVocabulary {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Prioritized in ASR biasing & LLM Cleanup (~/.skydive/vocabulary.txt).")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)

                    HStack(spacing: 6) {
                        TextField("Add term(s), e.g. LLM, LLMs, macq", text: $newVocabularyDraft)
                            .textFieldStyle(.roundedBorder)
                            .font(.system(size: 11))
                            .onSubmit {
                                addCustomVocabularyFromDraft()
                            }

                        Button {
                            addCustomVocabularyFromDraft()
                        } label: {
                            Image(systemName: "plus")
                                .font(.system(size: 10, weight: .bold))
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                        .disabled(newVocabularyDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        .help("Add term(s) to custom vocabulary")
                    }

                    if !terms.isEmpty {
                        ScrollView {
                            VocabularyChipFlowLayout(spacing: 5) {
                                ForEach(terms, id: \.self) { term in
                                    HStack(spacing: 4) {
                                        Text(term)
                                            .font(.system(size: 10, weight: .medium))
                                            .lineLimit(1)
                                        Button {
                                            removeCustomVocabularyTerm(term)
                                        } label: {
                                            Image(systemName: "xmark")
                                                .font(.system(size: 8, weight: .bold))
                                                .foregroundStyle(.secondary)
                                        }
                                        .buttonStyle(.plain)
                                        .help("Remove \"\(term)\"")
                                    }
                                    .padding(.horizontal, 7)
                                    .padding(.vertical, 3)
                                    .background(Color.accentColor.opacity(0.12), in: Capsule())
                                    .overlay(
                                        Capsule()
                                            .stroke(Color.accentColor.opacity(0.25), lineWidth: 0.75)
                                    )
                                }
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.vertical, 2)
                        }
                        .frame(maxHeight: 96)
                    } else {
                        Text("No custom terms yet. Add acronyms, product names, or domain jargon above.")
                            .font(.system(size: 10))
                            .foregroundStyle(.tertiary)
                    }

                    if let feedback = vocabularyFeedback {
                        Text(feedback)
                            .font(.system(size: 10))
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
                                .font(.system(size: 10, weight: .medium))
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)

                        Button {
                            Task {
                                let count = await viewModel.orchestrator.reloadCustomVocabulary().count
                                vocabularyFeedback = "Reloaded \(count) \(count == 1 ? "term" : "terms")."
                            }
                        } label: {
                            Label("Reload", systemImage: "arrow.clockwise")
                                .font(.system(size: 10, weight: .medium))
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)

                        Spacer()
                    }
                }
                .padding(8)
                .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 8))
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(Color.primary.opacity(0.08), lineWidth: 1)
                )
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

    private var hotkeySettingsSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Button {
                withAnimation(.easeInOut(duration: 0.15)) {
                    showHotkeySettings.toggle()
                }
                if showHotkeySettings {
                    onRefreshKeyboards()
                } else if viewModel.isRecordingHotkey {
                    onCancelHotkeyRecording()
                }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "keyboard")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(Color.accentColor)
                    Text("Hotkey Settings")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.primary)
                    Spacer()
                    Text(viewModel.activeHotkeySummary)
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                    Image(systemName: showHotkeySettings ? "chevron.up" : "chevron.down")
                        .font(.system(size: 9, weight: .semibold))
                        .foregroundStyle(.secondary)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if showHotkeySettings {
                VStack(alignment: .leading, spacing: 8) {
                    // All-action interactive shortcut recorder (click & press any hotkey to rebind)
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Action Hotkeys (Click & Press to Change)")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(.secondary)
                        ForEach(SkydiveHotkeyTrigger.configurableActions, id: \.rawValue) { action in
                            actionHotkeyRow(action)
                        }
                    }

                    if let feedback = viewModel.hotkeyStatusFeedback, !feedback.isEmpty {
                        Text(feedback)
                            .font(.system(size: 10, weight: .medium))
                            .foregroundStyle(viewModel.pendingManualKeyboardCapture != nil ? .orange : .secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }

                    Divider().opacity(0.5)

                    // Click-to-record per-keyboard override button (auto-detects physical keyboard)
                    Button {
                        if viewModel.isRecordingHotkey && viewModel.recordingTarget == .autoDetectPrimaryKeyboard {
                            onCancelHotkeyRecording()
                        } else {
                            onStartHotkeyRecording(.autoDetectPrimaryKeyboard)
                        }
                    } label: {
                        HStack(spacing: 6) {
                            let isRecAuto = viewModel.isRecordingHotkey && viewModel.recordingTarget == .autoDetectPrimaryKeyboard
                            Image(systemName: isRecAuto ? "record.circle.fill" : "plus.circle.fill")
                                .font(.system(size: 11))
                            if isRecAuto {
                                Text("Press dictation shortcut on keyboard… (Esc cancels)")
                                    .lineLimit(1)
                            } else {
                                Text("Add Per-Keyboard Dictation Override")
                            }
                            Spacer()
                        }
                        .font(.system(size: 10.5, weight: .semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 2)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint((viewModel.isRecordingHotkey && viewModel.recordingTarget == .autoDetectPrimaryKeyboard) ? .red : .accentColor)
                    .controlSize(.small)
                    .disabled(!viewModel.hotkeyTapActive)

                    // If Karabiner masked the physical keyboard while multiple keyboards are attached,
                    // let the user assign the captured chord in 1 click.
                    if viewModel.pendingManualKeyboardCapture != nil {
                        VStack(alignment: .leading, spacing: 4) {
                            HStack(spacing: 6) {
                                ForEach(viewModel.attachedKeyboards) { kb in
                                    Button(kb.productName) {
                                        onAssignPendingCapture(kb)
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.mini)
                                }
                                Button("Cancel") {
                                    onCancelHotkeyRecording()
                                }
                                .buttonStyle(.borderless)
                                .font(.system(size: 10))
                                .foregroundStyle(.secondary)
                            }
                        }
                    }

                    // Attached keyboards & per-keyboard overrides
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("Attached Keyboards")
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundStyle(.secondary)
                            Spacer()
                            Button {
                                onRefreshKeyboards()
                            } label: {
                                Image(systemName: "arrow.clockwise")
                                    .font(.system(size: 9, weight: .medium))
                            }
                            .buttonStyle(.borderless)
                            .help("Refresh attached keyboards")
                        }

                        if viewModel.attachedKeyboards.isEmpty {
                            Text("No physical keyboards detected.")
                                .font(.system(size: 10))
                                .foregroundStyle(.tertiary)
                        } else {
                            ForEach(viewModel.attachedKeyboards) { kb in
                                attachedKeyboardRow(kb)
                            }
                        }

                        // Offline saved overrides (configured keyboards not currently plugged in)
                        let attachedIDs = Set(viewModel.attachedKeyboards.map(\.id))
                        let offlineOverrides = viewModel.hotkeyConfig.keyboardOverrides.filter { !attachedIDs.contains($0.id) }
                        if !offlineOverrides.isEmpty {
                            Text("Saved Offline Keyboards")
                                .font(.system(size: 9, weight: .semibold))
                                .foregroundStyle(.tertiary)
                                .padding(.top, 2)
                            ForEach(offlineOverrides) { ov in
                                HStack(spacing: 6) {
                                    Text(ov.deviceName)
                                        .font(.system(size: 10))
                                        .foregroundStyle(.secondary)
                                        .lineLimit(1)
                                    Spacer()
                                    Text(ov.displayShortcut)
                                        .font(.system(size: 9, weight: .medium, design: .monospaced))
                                        .foregroundStyle(.secondary)
                                    Button {
                                        onRemoveKeyboardOverride(ov.device)
                                    } label: {
                                        Image(systemName: "xmark.circle")
                                            .font(.system(size: 10))
                                            .foregroundStyle(.secondary)
                                    }
                                    .buttonStyle(.borderless)
                                    .help("Remove saved override")
                                }
                                .padding(.horizontal, 6)
                                .padding(.vertical, 3)
                                .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 5))
                            }
                        }
                    }

                    // Hotkey configuration options
                    VStack(alignment: .leading, spacing: 5) {
                        Toggle(
                            "Enable per-keyboard hotkey overrides",
                            isOn: Binding(
                                get: { viewModel.hotkeyConfig.enablePerKeyboardOverrides },
                                set: { enabled in
                                    onUpdateHotkeyOptions(enabled, nil)
                                }
                            )
                        )
                        .toggleStyle(.switch)
                        .controlSize(.mini)
                        .font(.system(size: 10))

                        if viewModel.karabinerConfigDetected {
                            Toggle(
                                "Sync per-keyboard overrides to Karabiner-Elements",
                                isOn: Binding(
                                    get: { viewModel.hotkeyConfig.syncWithKarabiner },
                                    set: { enabled in
                                        onUpdateHotkeyOptions(nil, enabled)
                                    }
                                )
                            )
                            .toggleStyle(.switch)
                            .controlSize(.mini)
                            .font(.system(size: 10))
                        }

                        HStack {
                            Text("Default: \(viewModel.hotkeyConfig.defaultPrimaryChord.displayName)")
                                .font(.system(size: 9, design: .monospaced))
                                .foregroundStyle(.tertiary)
                            Spacer()
                            Button("Reset Defaults") {
                                onResetAllHotkeys()
                            }
                            .buttonStyle(.borderless)
                            .font(.system(size: 10, weight: .medium))
                            .foregroundStyle(.secondary)
                        }
                    }
                }
                .padding(8)
                .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 8))
            }
        }
    }

    private func actionHotkeyRow(_ action: SkydiveHotkeyTrigger) -> some View {
        let isRecordingThis = viewModel.isRecordingHotkey && viewModel.recordingTarget == .action(action)
        let isCustom = viewModel.hotkeyConfig.isCustomized(action: action)
        let shortcutLabel = viewModel.hotkeyConfig.displayShortcut(for: action)

        return HStack(spacing: 6) {
            Image(systemName: action.symbolName)
                .font(.system(size: 10))
                .foregroundStyle(isRecordingThis ? Color.red : Color.accentColor)
                .frame(width: 14)
            VStack(alignment: .leading, spacing: 1) {
                Text(action.displayName)
                    .font(.system(size: 10, weight: .medium))
                    .lineLimit(1)
                Text(action.subtitle)
                    .font(.system(size: 8.5))
                    .foregroundStyle(.tertiary)
                    .lineLimit(1)
            }
            Spacer(minLength: 4)
            Text(isRecordingThis ? "Press keys…" : shortcutLabel)
                .font(.system(size: 9, weight: .semibold, design: .monospaced))
                .padding(.horizontal, 5)
                .padding(.vertical, 2)
                .background(
                    isRecordingThis
                        ? Color.red.opacity(0.16)
                        : (isCustom ? Color.accentColor.opacity(0.16) : Color.primary.opacity(0.06)),
                    in: RoundedRectangle(cornerRadius: 4)
                )
                .foregroundStyle(isRecordingThis ? Color.red : (isCustom ? Color.accentColor : Color.secondary))

            Button {
                if isRecordingThis {
                    onCancelHotkeyRecording()
                } else {
                    onStartHotkeyRecording(.action(action))
                }
            } label: {
                Text(isRecordingThis ? "Esc" : "Set")
                    .font(.system(size: 9, weight: .semibold))
            }
            .buttonStyle(.bordered)
            .tint(isRecordingThis ? .red : nil)
            .controlSize(.mini)
            .disabled(!viewModel.hotkeyTapActive)
            .help("Click, then press the new shortcut for \(action.displayName)")

            if isCustom {
                Button {
                    onResetActionHotkey(action)
                } label: {
                    Image(systemName: "arrow.uturn.backward")
                        .font(.system(size: 9, weight: .semibold))
                }
                .buttonStyle(.borderless)
                .help("Revert \(action.displayName) to default (\(action.defaultChord.displayName))")
            }
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 4)
        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 6))
    }

    private func attachedKeyboardRow(_ kb: AttachedKeyboardInfo) -> some View {
        let activeOverride = viewModel.hotkeyConfig.override(for: kb.device)
        let isRecordingThis = viewModel.isRecordingHotkey && viewModel.recordingTarget == .keyboardOverride(kb)
        let shortcutLabel = activeOverride?.displayShortcut ?? viewModel.hotkeyConfig.defaultPrimaryChord.displayName

        return HStack(spacing: 6) {
            Image(systemName: kb.isBuiltIn ? "laptopcomputer" : "keyboard")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(kb.productName)
                    .font(.system(size: 10, weight: .medium))
                    .lineLimit(1)
                Text(kb.isBuiltIn ? "Built-in" : "\(kb.transport) · \(kb.device.vendorID):\(kb.device.productID)")
                    .font(.system(size: 9))
                    .foregroundStyle(.tertiary)
            }
            Spacer(minLength: 4)
            Text(shortcutLabel)
                .font(.system(size: 9, weight: .semibold, design: .monospaced))
                .padding(.horizontal, 5)
                .padding(.vertical, 2)
                .background(
                    (activeOverride != nil ? Color.accentColor.opacity(0.16) : Color.primary.opacity(0.06)),
                    in: RoundedRectangle(cornerRadius: 4)
                )
                .foregroundStyle(activeOverride != nil ? Color.accentColor : Color.secondary)

            Button {
                if isRecordingThis {
                    onCancelHotkeyRecording()
                } else {
                    onStartHotkeyRecording(.keyboardOverride(kb))
                }
            } label: {
                Text(isRecordingThis ? "Stop" : "Set")
                    .font(.system(size: 9, weight: .semibold))
            }
            .buttonStyle(.bordered)
            .controlSize(.mini)
            .disabled(!viewModel.hotkeyTapActive)
            .help("Record a new dictation shortcut specifically for \(kb.productName)")

            if activeOverride != nil {
                Button {
                    onRemoveKeyboardOverride(kb.device)
                } label: {
                    Image(systemName: "arrow.uturn.backward")
                        .font(.system(size: 9, weight: .semibold))
                }
                .buttonStyle(.borderless)
                .help("Revert \(kb.productName) to default (\(viewModel.hotkeyConfig.defaultPrimaryChord.displayName))")
            }
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 4)
        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 6))
    }

    private var updatesAndModelsSection: some View {
        let shouldExpandModels = showUpdatesAndModels
            || viewModel.hasMissingDefaultModels
            || viewModel.isDownloadingModels
        let missingCount = viewModel.modelStatuses.filter { !$0.isInstalled }.count

        return VStack(alignment: .leading, spacing: 8) {
            // Always-visible App Update block with Releases / Head (Nightly) toggle
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Image(systemName: viewModel.hasAvailableUpdate ? "arrow.down.circle.fill" : "arrow.triangle.2.circlepath.circle")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(viewModel.hasAvailableUpdate ? Color.accentColor : Color.secondary)
                    Text("App Update")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.primary)
                    Spacer()
                    if viewModel.hasAvailableUpdate {
                        Text("Update Ready")
                            .font(.system(size: 9, weight: .semibold))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(Color.accentColor.opacity(0.16), in: Capsule())
                            .foregroundStyle(Color.accentColor)
                    } else {
                        Text(viewModel.appVersionDetailString)
                            .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                            .foregroundStyle(.tertiary)
                    }
                }

                Picker(
                    "Update Channel",
                    selection: Binding(
                        get: { viewModel.updateChannel },
                        set: { newChannel in
                            guard newChannel != viewModel.updateChannel else { return }
                            onSelectUpdateChannel(newChannel)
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
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 6) {
                            ProgressView(value: max(0.05, viewModel.updateProgress.fractionCompleted))
                                .controlSize(.small)
                            Button("Cancel") {
                                onCancelUpdate()
                            }
                            .buttonStyle(.borderless)
                            .font(.system(size: 9))
                            .foregroundStyle(.secondary)
                        }
                        Text(viewModel.updateProgress.message)
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                    }
                } else {
                    HStack(spacing: 6) {
                        Text(viewModel.updateProgress.message)
                            .font(.system(size: 10))
                            .foregroundStyle(viewModel.updateProgress.phase == .failed ? Color.red : Color.secondary)
                            .lineLimit(2)
                        Spacer(minLength: 4)
                        Button {
                            onCheckAndUpdate()
                        } label: {
                            Label(
                                viewModel.hasAvailableUpdate ? "Install Update" : "Check & Update",
                                systemImage: "arrow.down.circle"
                            )
                            .font(.system(size: 10, weight: .semibold))
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.mini)
                        .tint(viewModel.hasAvailableUpdate ? .accentColor : .secondary)
                    }
                }
            }
            .padding(8)
            .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 8))

            // Collapsible Default Local Models section
            Button {
                withAnimation(.easeInOut(duration: 0.15)) {
                    showUpdatesAndModels.toggle()
                }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "shippingbox")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(missingCount > 0 ? Color.orange : Color.secondary)
                    Text("Default Local Models")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.primary)
                    Spacer()
                    if missingCount > 0 {
                        Text("\(missingCount) missing")
                            .font(.system(size: 9, weight: .semibold))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(Color.orange.opacity(0.16), in: Capsule())
                            .foregroundStyle(Color.orange)
                    } else {
                        Text("Ready")
                            .font(.system(size: 10, weight: .medium))
                            .foregroundStyle(.secondary)
                    }
                    Image(systemName: shouldExpandModels ? "chevron.up" : "chevron.down")
                        .font(.system(size: 9, weight: .semibold))
                        .foregroundStyle(.secondary)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if shouldExpandModels {
                VStack(alignment: .leading, spacing: 5) {
                    HStack {
                        Spacer()
                        Button("Open Folder") {
                            onOpenModelsFolder()
                        }
                        .buttonStyle(.borderless)
                        .font(.system(size: 10, weight: .medium))
                    }

                    ForEach(viewModel.modelStatuses) { item in
                        HStack(spacing: 6) {
                            Circle()
                                .fill(item.isInstalled ? Color.green : Color.orange)
                                .frame(width: 6, height: 6)
                            VStack(alignment: .leading, spacing: 1) {
                                Text(item.descriptor.displayName)
                                    .font(.system(size: 10, weight: .medium))
                                    .lineLimit(1)
                                Text(item.isInstalled ? "Installed" : "Missing · ~\(item.descriptor.approximateDownloadMB) MB")
                                    .font(.system(size: 9))
                                    .foregroundStyle(.tertiary)
                            }
                            Spacer()
                            if item.isInstalled {
                                Text("Ready")
                                    .font(.system(size: 9, weight: .semibold))
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }

                    if viewModel.isDownloadingModels, let prog = viewModel.activeModelDownload {
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 6) {
                                ProgressView(value: prog.fractionCompleted)
                                    .controlSize(.small)
                                Button("Cancel") {
                                    onCancelModelDownload()
                                }
                                .buttonStyle(.borderless)
                                .font(.system(size: 9))
                                .foregroundStyle(.secondary)
                            }
                            Text("\(prog.message) (\(Int(prog.fractionCompleted * 100))%)")
                                .font(.system(size: 9))
                                .foregroundStyle(.secondary)
                                .lineLimit(2)
                        }
                    } else {
                        if let err = viewModel.modelDownloadError, !err.isEmpty {
                            Text(err)
                                .font(.system(size: 9))
                                .foregroundStyle(.red)
                                .lineLimit(2)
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
                                    onDownloadDefaultModels(false)
                                } label: {
                                    Label("Download Default Models (~\(estSizeLabel))", systemImage: "arrow.down.to.line")
                                        .font(.system(size: 10, weight: .semibold))
                                }
                                .buttonStyle(.borderedProminent)
                                .controlSize(.mini)
                            } else {
                                Button {
                                    onDownloadDefaultModels(true)
                                } label: {
                                    Label("Re-download Defaults", systemImage: "arrow.down.to.line")
                                        .font(.system(size: 10, weight: .semibold))
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.mini)
                            }
                        }
                    }
                }
                .padding(8)
                .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 8))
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
            .font(.system(size: 10))
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)

            if let duplicates = diagnostics?.duplicateAppBundlePaths, !duplicates.isEmpty {
                Text("Duplicate app found: \(duplicates.joined(separator: ", "))")
                    .font(.system(size: 9.5, weight: .medium))
                    .foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            }

            if let feedback = viewModel.accessibilityRepairFeedback, !feedback.isEmpty {
                Text(feedback)
                    .font(.system(size: 9.5, weight: .medium))
                    .foregroundStyle(.primary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            HStack(spacing: 6) {
                Button {
                    onRepairAccessibility()
                } label: {
                    HStack(spacing: 4) {
                        if viewModel.isRepairingAccessibility {
                            ProgressView()
                                .controlSize(.mini)
                        } else {
                            Image(systemName: "arrow.triangle.2.circlepath")
                                .font(.system(size: 9.5, weight: .semibold))
                        }
                        Text(viewModel.isRepairingAccessibility ? "Repairing..." : buttonTitle)
                            .font(.system(size: 10, weight: .semibold))
                    }
                }
                .buttonStyle(.borderedProminent)
                .tint(.orange)
                .controlSize(.mini)
                .disabled(viewModel.isRepairingAccessibility)

                if let sig = diagnostics?.signature {
                    Spacer()
                    Text(sig.stability.displayName)
                        .font(.system(size: 9))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
        }
        .padding(8)
        .background(Color.orange.opacity(0.10), in: RoundedRectangle(cornerRadius: 8))
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(Color.orange.opacity(0.28), lineWidth: 1)
        )
    }

    private var healthAndPermissionsSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Status & Permissions")
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(.secondary)

            statusRow(
                label: "Hotkey (\(viewModel.activeHotkeySummary))",
                value: viewModel.hotkeyTapActive ? "Armed" : "Needs Accessibility",
                ok: viewModel.hotkeyTapActive
            )

            HStack(spacing: 6) {
                Circle()
                    .fill(viewModel.accessibilityTrusted ? Color.green : Color.orange)
                    .frame(width: 7, height: 7)
                Text("Accessibility")
                    .font(.system(size: 11))
                Spacer()
                if viewModel.accessibilityTrusted {
                    Text("Granted")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(.secondary)
                } else {
                    Button("Grant...") {
                        onPromptAccessibility()
                        onOpenAccessibilitySettings()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                }
            }

            if !viewModel.accessibilityTrusted {
                accessibilityRepairBox
            }

            HStack(spacing: 6) {
                Circle()
                    .fill(viewModel.microphoneStatus == .authorized ? Color.green : Color.orange)
                    .frame(width: 7, height: 7)
                Text("Microphone")
                    .font(.system(size: 11))
                Spacer()
                switch viewModel.microphoneStatus {
                case .authorized:
                    Text("Granted")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(.secondary)
                case .notDetermined:
                    Button("Request") {
                        onRequestMicrophone()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                default:
                    Button("Settings...") {
                        onOpenMicrophoneSettings()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                }
            }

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
                let modeLabel = usage.budgetMode.isLowMemory ? "Low Memory" : "Full"
                statusRow(
                    label: "Memory",
                    value: "\(usage.formattedSummary) · \(modeLabel)",
                    ok: usage.isWithinBudget
                )
            }

            if let perfSummary = viewModel.state.lastTurnPerfSummary {
                statusRow(
                    label: "Last Turn",
                    value: perfSummary,
                    ok: true
                )
            }

            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Circle()
                        .fill(Color.accentColor.opacity(0.7))
                        .frame(width: 7, height: 7)
                    Text("Perf Log")
                        .font(.system(size: 11))
                    Spacer(minLength: 6)
                    Button("Copy Report") {
                        onCopyPerfReport()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                    Button("Export…") {
                        onExportPerfReport()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                }
                if let feedback = viewModel.perfReportFeedback, !feedback.isEmpty {
                    Text(feedback)
                        .font(.system(size: 9.5))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
        }
    }

    private static func formatRetentionCountdown(remainingSeconds: Int) -> String {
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

    private var footerActions: some View {
        let canFlag = viewModel.state.hasFlaggableRecentTranscription
        return HStack(spacing: 8) {
            Button(viewModel.isHUDVisible ? "Hide HUD" : "Show HUD") {
                onToggleHUD()
            }
            .buttonStyle(.bordered)
            .controlSize(.small)

            Button {
                Task {
                    _ = await viewModel.orchestrator.flagLastInteraction(source: .menuBarButton)
                }
            } label: {
                Label(
                    isLatestTranscriptionFlagged ? "Flagged" : "Flag Bad",
                    systemImage: isLatestTranscriptionFlagged ? "flag.fill" : "flag"
                )
            }
            .buttonStyle(.bordered)
            .tint(isLatestTranscriptionFlagged ? .orange : nil)
            .controlSize(.small)
            .disabled(!canFlag)
            .help(
                canFlag
                    ? "Flag last bad transcription & automatically add to eval dataset (⌥⇧F)"
                    : "No recent transcription in the 2-minute retention grace window"
            )

            Spacer()

            Button("Quit") {
                NSApplication.shared.terminate(nil)
            }
            .buttonStyle(.borderless)
            .font(.system(size: 11, weight: .medium))
            .foregroundStyle(.secondary)
        }
    }

    private func statusRow(label: String, value: String, ok: Bool) -> some View {
        HStack(spacing: 6) {
            Circle()
                .fill(ok ? Color.green : Color.orange)
                .frame(width: 7, height: 7)
            Text(label)
                .font(.system(size: 11))
            Spacer(minLength: 8)
            Text(value)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
        }
    }

    private var statusBadgeText: String {
        if viewModel.state.isListening { return "LISTENING" }
        if viewModel.state.isProcessing { return "PROCESSING" }
        if viewModel.state.isSpeaking { return "SPEAKING" }
        if !viewModel.accessibilityTrusted || !viewModel.hotkeyTapActive { return "SETUP NEEDED" }
        if viewModel.state.lastError != nil { return "ERROR" }
        return "READY"
    }

    private var statusColor: Color {
        if viewModel.state.isListening { return .red }
        if viewModel.state.isProcessing { return .orange }
        if viewModel.state.isSpeaking { return .purple }
        if !viewModel.accessibilityTrusted || !viewModel.hotkeyTapActive { return .orange }
        if viewModel.state.lastError != nil { return .red }
        return .green
    }
}

/// Compact wrapping flow layout for vocabulary term chips in Menu Bar and Curator views.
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
