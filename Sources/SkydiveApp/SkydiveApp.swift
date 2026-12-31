import AppKit
import ApplicationServices
import AVFoundation
import CoreGraphics
import IOKit.hidsystem
import SkydiveCore
@preconcurrency import Speech
import SwiftUI
import UniformTypeIdentifiers

@main
struct SkydiveMacApp: App {
    @NSApplicationDelegateAdaptor(SkydiveAppDelegate.self) var appDelegate

    var body: some Scene {
        MenuBarExtra {
            SkydiveMenuBarView(
                viewModel: appDelegate.viewModel,
                onOpenSettings: { tab in appDelegate.openSettingsWindow(tab: tab) },
                onToggleHUD: { appDelegate.toggleHUD() },
                onOpenCuratorWindow: { interactionID in
                    appDelegate.openCuratorWindow(selectingInteractionID: interactionID)
                },
                onReadSelectedText: {
                    appDelegate.triggerReadSelectedText()
                },
                onRequestPermission: { kind in appDelegate.requestPermission(kind) },
                onDismissOptionalPermission: { kind in appDelegate.dismissOptionalPermission(kind) },
                onRefreshPermissions: {
                    appDelegate.syncPermissionAndTapState()
                    appDelegate.refreshAccessibilityDiagnostics()
                }
            )
        } label: {
            SkydiveMenuBarLabel(viewModel: appDelegate.viewModel)
        }
        .menuBarExtraStyle(.window)
        .commands {
            CommandGroup(replacing: .appSettings) {
                Button("Settings…") {
                    appDelegate.openSettingsWindow()
                }
                .keyboardShortcut(",", modifiers: .command)
            }
        }
    }
}

/// Live macOS Menu Bar status indicator reflecting idle, recording, transcribing, and setup states.
private struct SkydiveMenuBarLabel: View {
    @ObservedObject var viewModel: SkydiveViewModel

    var body: some View {
        HStack(spacing: 4) {
            Image(systemName: iconName)
                .symbolRenderingMode(.hierarchical)
            if let badge = shortBadge {
                Text(badge)
                    .font(.system(size: 11, weight: .semibold, design: .rounded))
            }
        }
        .help(tooltipText)
    }

    private var iconName: String {
        if viewModel.state.isListening { return "record.circle.fill" }
        if viewModel.state.isProcessing { return "ellipsis.circle.fill" }
        if viewModel.state.isSpeaking || viewModel.state.isAutoReadSelectionEnabled { return "speaker.wave.2.fill" }
        if viewModel.permissionSnapshot.hasAnyMissingForMenuBar {
            return "exclamationmark.triangle.fill"
        }
        return "waveform.circle"
    }

    private var shortBadge: String? {
        if viewModel.state.isListening { return "REC" }
        if viewModel.state.isProcessing { return "..." }
        if viewModel.state.isAutoReadSelectionEnabled { return "READ" }
        return nil
    }

    private var tooltipText: String {
        let shortcut = viewModel.activeHotkeySummary
        if viewModel.state.isListening { return "Skydive: Listening (press \(shortcut) to stop)" }
        if viewModel.state.isProcessing { return "Skydive: \(viewModel.state.lastOverlayMessage)" }
        if viewModel.state.isSpeaking { return "Skydive: Reading aloud (press \(viewModel.readSelectedTextHotkeySummary) to stop)" }
        if viewModel.state.isAutoReadSelectionEnabled {
            return "Skydive: Auto-Read ON — highlight text to read (press \(viewModel.readSelectedTextHotkeySummary) to stop)"
        }
        let missing = viewModel.permissionSnapshot.missingForMenuBar
        if !missing.isEmpty {
            let names = missing.map(\.kind.title).joined(separator: ", ")
            return "Skydive: Grant \(names) permissions"
        }
        return "Skydive: Ready (\(shortcut) to dictate · \(viewModel.readSelectedTextHotkeySummary) to read)"
    }
}

@MainActor
final class SkydiveAppDelegate: NSObject, NSApplicationDelegate {
    let highlightOverlay = WindowHighlightOverlayController()
    let hotkeyManager = GlobalHotkeyManager()
    let hotkeyConfigStore = HotkeyConfigurationStore()
    lazy var viewModel: SkydiveViewModel = {
        SkydiveViewModel(
            orchestrator: SkydiveOrchestrator.makeDefault(
                initialDeliveryMode: .directCursorDictation,
                initialSpeechRefinementEnabled: false
            ),
            highlightOverlay: highlightOverlay
        )
    }()

    private var hudPanel: NonActivatingHUDPanel?
    private var settingsWindowController: SkydiveSettingsWindowController?
    private var curatorWindowController: FlaggedDatasetCuratorWindowController?
    private var modelsSetupWindowController: DefaultModelsSetupWindowController?
    private var permissionPollTimer: Timer?
    private var periodicUpdateTimer: Timer?
    private var lastBackgroundUpdateCheckAt: Date?
    private var wakeObserver: NSObjectProtocol?
    private var isSyncingPermissionAndTapState = false
    private var pendingPermissionAndTapSync = false
    private let updateManager = SkydiveUpdateManager()
    private let modelManager = SkydiveModelManager()
    private let accessibilityRepairManager = AccessibilityPermissionRepairManager()
    private let permissionProber = LiveMacOSPermissionProber()
    private var activeUpdateTask: Task<Void, Never>?
    private var activeModelDownloadTask: Task<Void, Never>?

    func applicationDidFinishLaunching(_ notification: Notification) {
        let bundleID = Bundle.main.bundleIdentifier ?? SkydiveBuildInfo.defaultBundleIdentifier
        let currentPID = ProcessInfo.processInfo.processIdentifier
        let hasOtherRunningInstance = NSRunningApplication.runningApplications(withBundleIdentifier: bundleID)
            .contains { $0.processIdentifier != currentPID && !$0.isTerminated }
        if hasOtherRunningInstance {
            SkydiveRuntimeLogger.shared.info(
                "app",
                "duplicate Skydive instance detected; terminating duplicate pid=\(currentPID)"
            )
            NSApplication.shared.terminate(nil)
            return
        }

        NSApp.setActivationPolicy(.accessory)
        SkydiveRuntimeLogger.shared.configure(mirrorToStderr: true, enabled: true)
        SkydivePerformanceLogger.shared.configure(enabled: true, mirrorSummaryToRuntimeLog: true)
        viewModel.orchestrator.logSessionPerformanceHeader(reason: "launch")
        SkydiveRuntimeLogger.shared.info(
            "app",
            "launched logFile=\"\(SkydiveRuntimeLogger.shared.currentLogFileURL.path)\" perfLog=\"\(SkydivePerformanceLogger.shared.currentLogFileURL.path)\" stt=\"\(viewModel.state.activeSpeechBackendName)\" tts=\"\(viewModel.state.activeSpeechOutputBackendName)\" llm=\"\(viewModel.state.activeBackendName)\""
        )

        let panel = NonActivatingHUDPanel(
            rootView: SkydiveHUDView(
                viewModel: viewModel,
                onOpenCuratorWindow: { [weak self] in
                    self?.openCuratorWindow(selectingInteractionID: nil)
                }
            )
        )
        self.hudPanel = panel
        viewModel.isHUDVisible = false

        let loadedHotkeyConfig = hotkeyConfigStore.load()
        viewModel.hotkeyConfig = loadedHotkeyConfig
        viewModel.karabinerConfigDetected = KarabinerHotkeySync.isKarabinerConfigPresent()

        hotkeyManager.onTapStatusChange = { [weak self] active in
            self?.viewModel.hotkeyTapActive = active
        }
        hotkeyManager.onAttachedKeyboardsChange = { [weak self] keyboards in
            self?.viewModel.attachedKeyboards = keyboards
        }
        hotkeyManager.shouldInterceptEscapeAbort = { [weak self] in
            self?.viewModel.orchestrator.hasAbortableVoiceOrInsertion ?? false
        }

        hotkeyManager.registerDefaults(configuration: loadedHotkeyConfig) { [weak self] action in
            guard let self else { return }
            switch action {
            case .primaryVoiceToggle:
                Task(priority: .high) { await self.viewModel.orchestrator.handlePrimaryHotkey() }
            case .abortCurrentInsertion:
                // Synchronously invalidate epochs and cancel any in-flight insertion BEFORE
                // returning from CGEventTap so zero queued transcripts or Cmd+V pastes slip through.
                if let abortToken = self.viewModel.orchestrator.beginImmediateAbort() {
                    Task(priority: .high) {
                        await self.viewModel.orchestrator.finishImmediateAbort(token: abortToken)
                    }
                }
            case .toggleInteractionMode:
                self.hudPanel?.showWithoutActivating()
                self.viewModel.isHUDVisible = true
                Task { await self.viewModel.orchestrator.toggleMode() }
            case .flagLastInteraction:
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    if await self.viewModel.orchestrator.flagLastInteraction(source: .globalHotkey) != nil {
                        self.hudPanel?.showWithoutActivating()
                        self.viewModel.isHUDVisible = true
                    }
                }
            case .readSelectedText:
                if let stopToken = self.viewModel.orchestrator.beginImmediateStopReadingIfActive() {
                    Task(priority: .high) {
                        await self.viewModel.orchestrator.finishImmediateStopReading(token: stopToken)
                    }
                } else {
                    Task(priority: .userInitiated) { @MainActor [weak self] in
                        guard let self else { return }
                        _ = await self.viewModel.orchestrator.handleReadSelectedTextHotkey()
                    }
                }
            }
        }
        viewModel.hotkeyTapActive = hotkeyManager.isFnSpaceTapActive
        viewModel.attachedKeyboards = hotkeyManager.attachedKeyboards

        if viewModel.karabinerConfigDetected {
            _ = KarabinerHotkeySync.sync(configuration: loadedHotkeyConfig)
        }

        // Periodically refresh Accessibility/Microphone trust so granting permission in System Settings
        // immediately updates the Menu Bar status and arms the Fn+Space tap without restarting.
        permissionPollTimer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.syncPermissionAndTapState()
            }
        }

        // Pre-warm Qwen3-ASR ANE encoder/decoder (or Apple SpeechAnalyzer) off the main thread
        // at app launch so the very first Fn+Space hotkey press opens the microphone instantaneously.
        viewModel.orchestrator.prewarmSpeechBackend()
        // Automatically follow active app/window/terminal-tab switches so workspace & ASR context
        // stay synchronized wherever the user currently is.
        viewModel.orchestrator.startFocusMonitoring()
        // Automatically evict idle LLM/TTS/STT weights under macOS memory pressure.
        viewModel.orchestrator.startMemoryPressureMonitoring()
        // Purge any expired unflagged audio/transcripts left over from before launch or across sleep/wake.
        Task {
            _ = await viewModel.orchestrator.purgeExpiredUnflaggedTranscriptionsIfNeeded()
        }
        wakeObserver = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didWakeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.viewModel.orchestrator.refreshAudioStandby()
                self.hotkeyManager.resetHIDObserverBackoff()
                self.syncPermissionAndTapState()
                _ = await self.viewModel.orchestrator.purgeExpiredUnflaggedTranscriptionsIfNeeded()
                let isStale = self.lastBackgroundUpdateCheckAt.map { Date().timeIntervalSince($0) >= 1800 } ?? true
                if isStale {
                    let autoInstall = self.updateManager.buildInfo.runningAppBundlePath != nil
                    self.checkAndUpdate(silent: true, autoInstall: autoInstall)
                }
            }
        }
        viewModel.refresh()
        syncPermissionAndTapState()
        refreshAccessibilityDiagnostics()
        if viewModel.accessibilityTrusted {
            let bundlePath = updateManager.buildInfo.runningAppBundlePath
            Task { [weak self] in
                await self?.accessibilityRepairManager.recordTrustedSignatureIfNeeded(appBundlePath: bundlePath)
            }
        } else if accessibilityRepairManager.consumePendingPostRepairPromptFlag() {
            promptAccessibilityPermission()
            openPrivacySettings(anchor: "Privacy_Accessibility")
            viewModel.accessibilityRepairFeedback =
                "Signature repaired & stale entry cleared — toggle Skydive ON in System Settings."
        }
        viewModel.modelStatuses = modelManager.statusSnapshot()
        let missingRequired = viewModel.modelStatuses.filter { !$0.isInstalled }
        let suppressModelPrompt = UserDefaults.standard.bool(
            forKey: StartupModelPromptPolicy.suppressPromptDefaultsKey
        )
        if missingRequired.count == 1, missingRequired[0].id == .sileroVAD {
            // Silently fetch the lightweight (~640 KB) Silero VAD upgrade in the background
            // for existing users who already have Whisper / Qwen3 installed.
            downloadModels([.sileroVAD], force: false)
        } else if StartupModelPromptPolicy.shouldPresentPrompt(
            statuses: viewModel.modelStatuses,
            userSuppressed: suppressModelPrompt
        ) {
            showDefaultModelsSetupWindow()
        }
        let autoInstallOnLaunch = updateManager.buildInfo.runningAppBundlePath != nil
        checkAndUpdate(silent: true, autoInstall: autoInstallOnLaunch)
        periodicUpdateTimer = Timer.scheduledTimer(withTimeInterval: 3600, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                let autoInstall = self.updateManager.buildInfo.runningAppBundlePath != nil
                self.checkAndUpdate(silent: true, autoInstall: autoInstall)
            }
        }
    }

    func showDefaultModelsSetupWindow() {
        if modelsSetupWindowController == nil {
            modelsSetupWindowController = DefaultModelsSetupWindowController(
                viewModel: viewModel,
                onDownloadSelected: { [weak self] ids in
                    self?.downloadModels(ids, force: false)
                },
                onCancelDownload: { [weak self] in
                    self?.cancelModelDownload()
                }
            )
        }
        modelsSetupWindowController?.show()
    }

    // MARK: - GitHub Self-Update & Default Model Downloads

    func selectUpdateChannel(_ channel: UpdateChannel) {
        UpdateChannel.persist(channel)
        viewModel.updateChannel = channel
        viewModel.availableUpdate = nil
        cancelActiveUpdate()
        checkAndUpdate(silent: false, autoInstall: true)
    }

    func checkAndUpdate(silent: Bool, autoInstall: Bool) {
        guard !viewModel.isCheckingOrUpdating else { return }
        lastBackgroundUpdateCheckAt = Date()
        if !silent {
            viewModel.isCheckingOrUpdating = true
            viewModel.updateProgress = UpdateProgressSnapshot(
                phase: .checking,
                fractionCompleted: 0.08,
                message: "Checking \(viewModel.updateChannel.displayName)..."
            )
        }
        let channel = viewModel.updateChannel
        SkydiveRuntimeLogger.shared.info(
            "updater",
            "checking channel=\(channel.rawValue) silent=\(silent) autoInstall=\(autoInstall) current=\(updateManager.buildInfo.displayVersionWithCommit)"
        )
        activeUpdateTask?.cancel()
        activeUpdateTask = Task { [weak self] in
            guard let self else { return }
            do {
                let result = try await self.updateManager.checkForUpdates(channel: channel)
                await MainActor.run {
                    self.viewModel.availableUpdate = result
                }

                switch result.strategy {
                case .upToDate(_, _, _, let detail):
                    SkydiveRuntimeLogger.shared.info("updater", "result=up_to_date channel=\(channel.rawValue) detail=\"\(detail)\"")
                    await MainActor.run {
                        self.viewModel.isCheckingOrUpdating = false
                        self.viewModel.updateProgress = UpdateProgressSnapshot(
                            phase: .upToDate,
                            fractionCompleted: 1.0,
                            message: detail
                        )
                    }

                case .releaseArchive(_, let displayTag, _, let asset, _, _):
                    SkydiveRuntimeLogger.shared.info("updater", "result=update_available channel=\(channel.rawValue) target=\"\(displayTag)\" asset=\"\(asset.name)\" autoInstall=\(autoInstall)")
                    if !autoInstall {
                        await MainActor.run {
                            self.viewModel.isCheckingOrUpdating = false
                            self.viewModel.updateProgress = UpdateProgressSnapshot(
                                phase: .updateAvailable,
                                fractionCompleted: 0,
                                message: "Update available: \(displayTag)"
                            )
                        }
                        return
                    }
                    await self.performAutoInstall(plan: result)

                case .sourceTarballBuild(let commit, _, _):
                    SkydiveRuntimeLogger.shared.info("updater", "result=update_available_source channel=\(channel.rawValue) commit=\(commit.shortSHA) autoInstall=\(autoInstall)")
                    if !autoInstall {
                        await MainActor.run {
                            self.viewModel.isCheckingOrUpdating = false
                            self.viewModel.updateProgress = UpdateProgressSnapshot(
                                phase: .updateAvailable,
                                fractionCompleted: 0,
                                message: "Update available: Head (\(commit.shortSHA))"
                            )
                        }
                        return
                    }
                    await self.performAutoInstall(plan: result)
                }
            } catch is CancellationError {
                SkydiveRuntimeLogger.shared.info("updater", "check cancelled channel=\(channel.rawValue)")
                await MainActor.run {
                    self.viewModel.isCheckingOrUpdating = false
                    self.viewModel.updateProgress = .idle
                }
            } catch {
                SkydiveRuntimeLogger.shared.error("updater", "check failed channel=\(channel.rawValue) silent=\(silent) error=\"\(error.localizedDescription)\"")
                await MainActor.run {
                    self.viewModel.isCheckingOrUpdating = false
                    if !silent {
                        self.viewModel.updateProgress = UpdateProgressSnapshot(
                            phase: .failed,
                            fractionCompleted: 0,
                            message: error.localizedDescription
                        )
                    } else if self.viewModel.updateProgress.phase != .upToDate {
                        self.viewModel.updateProgress = .idle
                    }
                }
            }
        }
    }

    private func performAutoInstall(plan: UpdateCheckResult) async {
        await MainActor.run {
            self.viewModel.isCheckingOrUpdating = true
        }
        do {
            let outcome = try await self.updateManager.performUpdate(plan: plan) { [weak self] snapshot in
                Task { @MainActor [weak self] in
                    self?.viewModel.updateProgress = snapshot
                }
            }
            switch outcome {
            case .relaunchScheduled:
                // If actively dictating or processing, wait briefly until idle (max 15s) before terminating.
                for _ in 0..<60 {
                    let isBusy = await MainActor.run {
                        self.viewModel.state.isListening || self.viewModel.state.isProcessing
                    }
                    if !isBusy { break }
                    try? await Task.sleep(nanoseconds: 250_000_000)
                }
                await MainActor.run {
                    SkydiveRuntimeLogger.shared.info("updater", "update staged; terminating for relaunch")
                    NSApplication.shared.terminate(nil)
                }
            case .alreadyUpToDate(let detail):
                await MainActor.run {
                    self.viewModel.isCheckingOrUpdating = false
                    self.viewModel.updateProgress = UpdateProgressSnapshot(
                        phase: .upToDate,
                        fractionCompleted: 1.0,
                        message: detail
                    )
                }
            }
        } catch is CancellationError {
            await MainActor.run {
                self.viewModel.isCheckingOrUpdating = false
                self.viewModel.updateProgress = .idle
            }
        } catch {
            await MainActor.run {
                self.viewModel.isCheckingOrUpdating = false
                self.viewModel.updateProgress = UpdateProgressSnapshot(
                    phase: .failed,
                    fractionCompleted: 0,
                    message: error.localizedDescription
                )
            }
        }
    }

    func cancelActiveUpdate() {
        activeUpdateTask?.cancel()
        activeUpdateTask = nil
        viewModel.isCheckingOrUpdating = false
        viewModel.updateProgress = .idle
    }

    func downloadDefaultModels(force: Bool = false) {
        downloadModels(DefaultModelDescriptor.allDefaults.map(\.id), force: force)
    }

    func downloadModels(_ ids: [DefaultModelID], force: Bool = false) {
        guard !viewModel.isDownloadingModels, !ids.isEmpty else { return }
        viewModel.isDownloadingModels = true
        viewModel.modelDownloadError = nil
        activeModelDownloadTask?.cancel()
        activeModelDownloadTask = Task { [weak self] in
            guard let self else { return }
            do {
                _ = try await self.modelManager.downloadModels(ids, force: force) { [weak self] progress in
                    Task { @MainActor [weak self] in
                        self?.viewModel.activeModelDownload = progress
                    }
                }
                if self.modelManager.status(for: .cohere2NanoANE).isInstalled {
                    _ = self.modelManager.pruneRetiredModels()
                }
                await MainActor.run {
                    self.viewModel.modelStatuses = self.modelManager.statusSnapshot()
                    self.viewModel.isDownloadingModels = false
                    self.viewModel.activeModelDownload = nil
                }
                _ = await self.viewModel.orchestrator.reloadDefaultBackends()
            } catch is CancellationError {
                await MainActor.run {
                    self.viewModel.isDownloadingModels = false
                    self.viewModel.activeModelDownload = nil
                    self.viewModel.modelStatuses = self.modelManager.statusSnapshot()
                }
            } catch {
                await MainActor.run {
                    self.viewModel.isDownloadingModels = false
                    self.viewModel.activeModelDownload = nil
                    self.viewModel.modelDownloadError = error.localizedDescription
                    self.viewModel.modelStatuses = self.modelManager.statusSnapshot()
                }
            }
        }
    }

    func cancelModelDownload() {
        activeModelDownloadTask?.cancel()
        activeModelDownloadTask = nil
        viewModel.isDownloadingModels = false
        viewModel.activeModelDownload = nil
        viewModel.modelStatuses = modelManager.statusSnapshot()
    }

    func openModelsFolder() {
        let dir = modelManager.modelsDirectory
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        NSWorkspace.shared.open(dir)
    }

    func copyPerfReport() {
        let md = viewModel.orchestrator.generatePerformanceReportMarkdown()
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(md, forType: .string)
        viewModel.perfReportFeedback = "Perf report copied to clipboard."
    }

    func exportPerfReport() {
        let panel = NSSavePanel()
        let fmt = DateFormatter()
        fmt.locale = Locale(identifier: "en_US_POSIX")
        fmt.dateFormat = "yyyyMMdd-HHmmss"
        let chipSlug = SkydiveHardwareProfile.current().sanitizedChipSlug
        panel.nameFieldStringValue = "skydive-perf-report-\(chipSlug)-\(fmt.string(from: Date())).md"
        panel.allowedContentTypes = [.text]
        panel.canCreateDirectories = true
        panel.directoryURL = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Desktop")
        guard panel.runModal() == .OK, let destinationURL = panel.url else {
            return
        }
        do {
            let url = try viewModel.orchestrator.exportPerformanceReport(to: destinationURL)
            NSWorkspace.shared.activateFileViewerSelecting([url])
            viewModel.perfReportFeedback = "Saved \(url.lastPathComponent)"
        } catch {
            viewModel.perfReportFeedback = "Export failed: \(error.localizedDescription)"
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        viewModel.orchestrator.stopFocusMonitoring()
        viewModel.orchestrator.stopSelectionMonitoring()
        viewModel.orchestrator.cancelRetentionTimer()
        viewModel.orchestrator.shutdownBackendsImmediately()
        if let wakeObserver {
            NSWorkspace.shared.notificationCenter.removeObserver(wakeObserver)
            self.wakeObserver = nil
        }
        permissionPollTimer?.invalidate()
        permissionPollTimer = nil
        periodicUpdateTimer?.invalidate()
        periodicUpdateTimer = nil
        hotkeyManager.unregisterAll()
    }

    func toggleHUD() {
        guard let hudPanel else { return }
        if hudPanel.isVisible {
            hudPanel.orderOut(nil)
            viewModel.isHUDVisible = false
        } else {
            hudPanel.showWithoutActivating()
            viewModel.isHUDVisible = true
        }
    }

    func openSettingsWindow(tab: SkydiveSettingsTab? = nil) {
        if settingsWindowController == nil {
            let actions = SkydiveSettingsActions(
                onOpenCuratorWindow: { [weak self] interactionID in
                    self?.openCuratorWindow(selectingInteractionID: interactionID)
                },
                onRequestPermission: { [weak self] kind in
                    self?.requestPermission(kind)
                },
                onOpenPermissionSettings: { [weak self] kind in
                    self?.openPrivacySettings(anchor: kind.privacyAnchor)
                },
                onVerifySystemAudioPermission: { [weak self] in
                    self?.verifySystemAudioPermission()
                },
                onDismissOptionalPermission: { [weak self] kind in
                    self?.dismissOptionalPermission(kind)
                },
                onRestoreOptionalPermission: { [weak self] kind in
                    self?.restoreOptionalPermission(kind)
                },
                onRefreshPermissions: { [weak self] in
                    self?.syncPermissionAndTapState()
                    self?.refreshAccessibilityDiagnostics()
                },
                onRepairAccessibility: { [weak self] in
                    self?.repairAccessibilityPermission()
                },
                onStartHotkeyRecording: { [weak self] target in
                    self?.startHotkeyRecording(for: target)
                },
                onCancelHotkeyRecording: { [weak self] in
                    self?.cancelHotkeyRecording()
                },
                onResetActionHotkey: { [weak self] action in
                    self?.resetActionHotkey(action)
                },
                onAssignPendingCapture: { [weak self] keyboard in
                    self?.assignPendingCapture(to: keyboard)
                },
                onRemoveKeyboardOverride: { [weak self] device in
                    self?.removeKeyboardOverride(for: device)
                },
                onUpdateHotkeyOptions: { [weak self] enablePerKeyboard, syncKarabiner in
                    self?.updateHotkeyOptions(
                        enablePerKeyboard: enablePerKeyboard,
                        syncKarabiner: syncKarabiner
                    )
                },
                onResetAllHotkeys: { [weak self] in
                    self?.resetAllHotkeysToDefaults()
                },
                onRefreshKeyboards: { [weak self] in
                    self?.refreshAttachedKeyboards()
                },
                onSelectUpdateChannel: { [weak self] channel in
                    self?.selectUpdateChannel(channel)
                },
                onCheckAndUpdate: { [weak self] in
                    self?.checkAndUpdate(silent: false, autoInstall: true)
                },
                onCancelUpdate: { [weak self] in
                    self?.cancelActiveUpdate()
                },
                onDownloadDefaultModels: { [weak self] force in
                    self?.downloadDefaultModels(force: force)
                },
                onCancelModelDownload: { [weak self] in
                    self?.cancelModelDownload()
                },
                onOpenModelsFolder: { [weak self] in
                    self?.openModelsFolder()
                },
                onCopyPerfReport: { [weak self] in
                    self?.copyPerfReport()
                },
                onExportPerfReport: { [weak self] in
                    self?.exportPerfReport()
                }
            )
            let initialTab = tab ?? .dictation
            settingsWindowController = SkydiveSettingsWindowController(
                viewModel: viewModel,
                actions: actions,
                initialTab: initialTab
            )
        }
        settingsWindowController?.show(tab: tab)
    }

    func openCuratorWindow(selectingInteractionID interactionID: String? = nil) {
        if curatorWindowController == nil {
            curatorWindowController = FlaggedDatasetCuratorWindowController(
                orchestrator: viewModel.orchestrator
            ) { [weak self] in
                Task { @MainActor [weak self] in
                    _ = await self?.viewModel.orchestrator.refreshFlaggedDatasetSummary()
                }
            }
        }
        curatorWindowController?.show(selectingInteractionID: interactionID)
    }

    func promptAccessibilityPermission() {
        viewModel.hasPromptedAccessibilityInSession = true
        let options = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
        _ = AXIsProcessTrustedWithOptions(options)
        syncPermissionAndTapState()
    }

    func refreshAccessibilityDiagnostics() {
        let trusted = AXCursorInspector().isAccessibilityTrusted()
        let bundlePath = updateManager.buildInfo.runningAppBundlePath
        let repoRoot = updateManager.buildInfo.repoRootPath
        Task { [weak self] in
            guard let self else { return }
            let diagnostics = await self.accessibilityRepairManager.diagnose(
                isTrusted: trusted,
                runningAppBundlePath: bundlePath,
                repoRootPath: repoRoot
            )
            let invalidated = SkydivePermissionPreferences.invalidateSignatureBoundPermissionsIfNeeded(
                currentDesignatedRequirement: diagnostics.signature?.designatedRequirement
            )
            await MainActor.run {
                self.viewModel.accessibilityDiagnostics = diagnostics
                if invalidated {
                    self.syncPermissionAndTapState()
                }
            }
        }
    }

    func repairAccessibilityPermission() {
        guard !viewModel.isRepairingAccessibility else { return }
        viewModel.isRepairingAccessibility = true
        viewModel.accessibilityRepairFeedback = nil

        let trusted = AXCursorInspector().isAccessibilityTrusted()
        let bundlePath = updateManager.buildInfo.runningAppBundlePath
        let repoRoot = updateManager.buildInfo.repoRootPath
        let currentPID = ProcessInfo.processInfo.processIdentifier

        Task { [weak self] in
            guard let self else { return }
            let diagnostics = await self.accessibilityRepairManager.diagnose(
                isTrusted: trusted,
                runningAppBundlePath: bundlePath,
                repoRootPath: repoRoot
            )
            let invalidated = SkydivePermissionPreferences.invalidateSignatureBoundPermissionsIfNeeded(
                currentDesignatedRequirement: diagnostics.signature?.designatedRequirement
            )
            await MainActor.run {
                self.viewModel.accessibilityDiagnostics = diagnostics
                if invalidated {
                    self.syncPermissionAndTapState()
                }
            }

            do {
                let outcome = try await self.accessibilityRepairManager.repairAccessibilityPermission(
                    diagnostics: diagnostics,
                    resetTCC: true,
                    currentPID: currentPID,
                    repoRootPath: repoRoot,
                    launchDetachedScript: true
                )
                switch outcome {
                case .alreadyTrusted:
                    await MainActor.run {
                        self.viewModel.isRepairingAccessibility = false
                        self.viewModel.accessibilityRepairFeedback = nil
                        self.syncPermissionAndTapState()
                    }
                case .relaunchScheduledForResignAndReset:
                    await MainActor.run {
                        self.viewModel.accessibilityRepairFeedback =
                            "Applying persistent signature & resetting Accessibility — restarting Skydive..."
                        SkydiveRuntimeLogger.shared.info(
                            "permissions",
                            "resign and TCC reset scheduled; terminating for relaunch"
                        )
                        NSApplication.shared.terminate(nil)
                    }
                case .tccResetCompletedPromptReady:
                    try? await Task.sleep(nanoseconds: 300_000_000)
                    await MainActor.run {
                        self.viewModel.isRepairingAccessibility = false
                        self.viewModel.accessibilityRepairFeedback =
                            "Cleared stale Accessibility entry — toggle Skydive ON in System Settings."
                        self.promptAccessibilityPermission()
                        self.openPrivacySettings(anchor: "Privacy_Accessibility")
                        self.refreshAccessibilityDiagnostics()
                    }
                case .blockedRequiresMoveToApplications(let detail):
                    await MainActor.run {
                        self.viewModel.isRepairingAccessibility = false
                        self.viewModel.accessibilityRepairFeedback = detail
                    }
                case .failed(let detail, let manualCmd):
                    await MainActor.run {
                        self.viewModel.isRepairingAccessibility = false
                        self.viewModel.accessibilityRepairFeedback =
                            "\(detail) — remove Skydive with '−' in System Settings or run: \(manualCmd)"
                    }
                }
            } catch {
                await MainActor.run {
                    self.viewModel.isRepairingAccessibility = false
                    self.viewModel.accessibilityRepairFeedback =
                        "\(error.localizedDescription) — remove Skydive with '−' in System Settings or run: tccutil reset Accessibility \(self.accessibilityRepairManager.bundleIdentifier)"
                }
            }
        }
    }

    func requestMicrophonePermission() {
        AVCaptureDevice.requestAccess(for: .audio) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.syncPermissionAndTapState()
            }
        }
    }

    func requestPermission(_ kind: SkydivePermissionKind) {
        let currentStatus = viewModel.permissionSnapshot.status(for: kind)
        switch kind {
        case .accessibility:
            promptAccessibilityPermission()
            openPrivacySettings(anchor: kind.privacyAnchor)

        case .microphone:
            if currentStatus == .notDetermined {
                requestMicrophonePermission()
            } else {
                openPrivacySettings(anchor: kind.privacyAnchor)
            }

        case .inputMonitoring:
            if currentStatus == .notDetermined {
                _ = IOHIDRequestAccess(kIOHIDRequestTypeListenEvent)
                openPrivacySettings(anchor: kind.privacyAnchor)
                syncPermissionAndTapState()
            } else {
                openPrivacySettings(anchor: kind.privacyAnchor)
            }

        case .systemAudioRecording:
            if currentStatus == .denied {
                openPrivacySettings(anchor: kind.privacyAnchor)
            } else {
                verifySystemAudioPermission()
            }

        case .screenRecording:
            if currentStatus == .notDetermined {
                SkydivePermissionPreferences.setHasPromptedScreenRecording(true)
                let granted = CGRequestScreenCaptureAccess()
                if !granted {
                    openPrivacySettings(anchor: kind.privacyAnchor)
                }
                syncPermissionAndTapState()
            } else {
                openPrivacySettings(anchor: kind.privacyAnchor)
            }

        case .terminalAutomation:
            if currentStatus == .notDetermined && MacOSTerminalAutomationPermission.isTerminalRunning() {
                guard viewModel.activePermissionRequestKind == nil else { return }
                viewModel.activePermissionRequestKind = .terminalAutomation
                Task { [weak self] in
                    let result = await MacOSTerminalAutomationPermission.requestPermissionAsync()
                    await MainActor.run { [weak self] in
                        guard let self else { return }
                        if self.viewModel.activePermissionRequestKind == .terminalAutomation {
                            self.viewModel.activePermissionRequestKind = nil
                        }
                        if result == .granted {
                            SkydivePermissionPreferences.setLastKnownTerminalAutomationGranted(true)
                        } else if result == .denied {
                            SkydivePermissionPreferences.setLastKnownTerminalAutomationGranted(false)
                            self.openPrivacySettings(anchor: kind.privacyAnchor)
                        }
                        self.syncPermissionAndTapState()
                    }
                }
            } else {
                openPrivacySettings(anchor: kind.privacyAnchor)
            }

        case .speechRecognition:
            if currentStatus == .notDetermined {
                SFSpeechRecognizer.requestAuthorization { [weak self] _ in
                    Task { @MainActor [weak self] in
                        self?.syncPermissionAndTapState()
                    }
                }
            } else {
                openPrivacySettings(anchor: kind.privacyAnchor)
            }
        }
    }

    func verifySystemAudioPermission() {
        guard viewModel.activePermissionRequestKind == nil else { return }
        viewModel.activePermissionRequestKind = .systemAudioRecording
        Task { [weak self] in
            let outcome = await CoreAudioSystemAudioTap.requestPermissionProbe()
            await MainActor.run { [weak self] in
                guard let self else { return }
                if self.viewModel.activePermissionRequestKind == .systemAudioRecording {
                    self.viewModel.activePermissionRequestKind = nil
                }
                switch outcome {
                case .success:
                    SkydivePermissionPreferences.recordSystemAudioState(.granted)
                case .failure(let error):
                    SkydiveRuntimeLogger.shared.warn(
                        "permissions",
                        "system audio permission probe failed: \(error.localizedDescription)"
                    )
                    SkydivePermissionPreferences.recordSystemAudioState(.denied)
                    self.openPrivacySettings(anchor: SkydivePermissionKind.systemAudioRecording.privacyAnchor)
                }
                self.syncPermissionAndTapState()
            }
        }
    }

    func dismissOptionalPermission(_ kind: SkydivePermissionKind) {
        SkydivePermissionPreferences.setOptionalPermission(kind, dismissed: true)
        syncPermissionAndTapState()
    }

    func restoreOptionalPermission(_ kind: SkydivePermissionKind) {
        SkydivePermissionPreferences.setOptionalPermission(kind, dismissed: false)
        syncPermissionAndTapState()
    }

    func openPrivacySettings(anchor: String) {
        let modernString = "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?\(anchor)"
        let legacyString = "x-apple.systempreferences:com.apple.preference.security?\(anchor)"
        if let modernURL = URL(string: modernString), NSWorkspace.shared.open(modernURL) {
            return
        }
        if let legacyURL = URL(string: legacyString) {
            NSWorkspace.shared.open(legacyURL)
        }
    }

    // MARK: - Interactive Per-Keyboard Hotkey Configuration

    func refreshAttachedKeyboards() {
        viewModel.attachedKeyboards = hotkeyManager.refreshAttachedKeyboards()
        viewModel.karabinerConfigDetected = KarabinerHotkeySync.isKarabinerConfigPresent()
    }

    func triggerReadSelectedText() {
        if let stopToken = viewModel.orchestrator.beginImmediateStopReadingIfActive() {
            Task(priority: .high) { [weak self] in
                guard let self else { return }
                await self.viewModel.orchestrator.finishImmediateStopReading(token: stopToken)
            }
            return
        }
        Task(priority: .userInitiated) { @MainActor [weak self] in
            guard let self else { return }
            _ = await self.viewModel.orchestrator.handleReadSelectedTextHotkey()
        }
    }

    func startHotkeyRecording(for target: HotkeyRecordingTarget) {
        guard hotkeyManager.isFnSpaceTapActive else {
            viewModel.hotkeyStatusFeedback = "Grant Accessibility permission to record hotkeys."
            return
        }
        refreshAttachedKeyboards()
        viewModel.recordingTarget = target
        if case .keyboardOverride(let kb) = target {
            viewModel.recordingTargetKeyboard = kb
        } else {
            viewModel.recordingTargetKeyboard = nil
        }
        viewModel.pendingManualKeyboardCapture = nil
        viewModel.hotkeyStatusFeedback = nil
        viewModel.isRecordingHotkey = true

        hotkeyManager.beginRecording { [weak self] event in
            self?.handleHotkeyRecordingEvent(event)
        }
    }

    func cancelHotkeyRecording() {
        hotkeyManager.cancelRecording(notify: false)
        viewModel.isRecordingHotkey = false
        viewModel.recordingTarget = nil
        viewModel.recordingTargetKeyboard = nil
        viewModel.pendingManualKeyboardCapture = nil
    }

    func resetActionHotkey(_ action: SkydiveHotkeyTrigger) {
        var updated = viewModel.hotkeyConfig
        updated.resetChord(for: action)
        applyAndPersistHotkeyConfig(updated, feedback: "Reset \(action.displayName) to \(updated.displayShortcut(for: action)).")
    }

    func assignPendingCapture(to keyboard: AttachedKeyboardInfo) {
        guard let capture = viewModel.pendingManualKeyboardCapture else { return }
        viewModel.pendingManualKeyboardCapture = nil
        saveKeyboardOverride(capture: capture, device: keyboard.device, deviceName: keyboard.productName)
    }

    func removeKeyboardOverride(for device: KeyboardDeviceIdentifier) {
        var updated = viewModel.hotkeyConfig
        updated.removeOverride(for: device)
        applyAndPersistHotkeyConfig(updated, feedback: "Reverted keyboard to default (\(updated.defaultPrimaryChord.displayName)).")
    }

    func updateHotkeyOptions(enablePerKeyboard: Bool? = nil, syncKarabiner: Bool? = nil) {
        var updated = viewModel.hotkeyConfig
        if let enablePerKeyboard {
            updated.enablePerKeyboardOverrides = enablePerKeyboard
        }
        if let syncKarabiner {
            updated.syncWithKarabiner = syncKarabiner
        }
        applyAndPersistHotkeyConfig(updated, feedback: nil)
    }

    func resetAllHotkeysToDefaults() {
        cancelHotkeyRecording()
        applyAndPersistHotkeyConfig(.default, feedback: "Reset hotkeys to defaults.")
    }

    private func handleHotkeyRecordingEvent(_ event: HotkeyRecordingEvent) {
        switch event {
        case .cancelled:
            viewModel.isRecordingHotkey = false
            viewModel.recordingTarget = nil
            viewModel.recordingTargetKeyboard = nil
            viewModel.hotkeyStatusFeedback = "Recording cancelled."

        case .rejectedInvalidKey(let message):
            viewModel.hotkeyStatusFeedback = message

        case .captured(let capture):
            viewModel.isRecordingHotkey = false
            let activeTarget = viewModel.recordingTarget ?? .autoDetectPrimaryKeyboard
            viewModel.recordingTarget = nil
            viewModel.recordingTargetKeyboard = nil

            switch activeTarget {
            case .action(let trigger):
                let optSide = SkydiveHotkeyConfiguration.normalizedOptionSide(
                    for: capture.chord.modifiers,
                    rawSide: capture.optionSide
                )
                var updated = viewModel.hotkeyConfig
                if let conflict = updated.conflictingAction(for: capture.chord, optionSide: optSide, excluding: trigger) {
                    viewModel.hotkeyStatusFeedback =
                        "Shortcut \(capture.chord.displayName) is already assigned to \(conflict.displayName)."
                    return
                }
                updated.setChord(capture.chord, optionSide: optSide, for: trigger)
                applyAndPersistHotkeyConfig(
                    updated,
                    feedback: "Saved \(trigger.displayName) → \(updated.displayShortcut(for: trigger))"
                )

            case .keyboardOverride(let target):
                saveKeyboardOverride(capture: capture, device: target.device, deviceName: target.productName)

            case .autoDetectPrimaryKeyboard:
                if let detected = capture.detectedDevice {
                    let name = capture.detectedDeviceName
                        ?? viewModel.attachedKeyboards.first(where: { $0.device == detected })?.productName
                        ?? (detected.isBuiltIn ? "Apple Internal Keyboard" : "Keyboard (\(detected.vendorID):\(detected.productID))")
                    saveKeyboardOverride(capture: capture, device: detected, deviceName: name, autoDetected: true)
                } else if viewModel.attachedKeyboards.count == 1, let single = viewModel.attachedKeyboards.first {
                    saveKeyboardOverride(capture: capture, device: single.device, deviceName: single.productName, autoDetected: true)
                } else if !viewModel.attachedKeyboards.isEmpty {
                    // Karabiner virtualized the HID stream while multiple keyboards are attached;
                    // let the user confirm which physical keyboard with 1 click.
                    viewModel.pendingManualKeyboardCapture = capture
                    viewModel.hotkeyStatusFeedback =
                        "Recorded \(capture.chord.displayName) — Karabiner masked source keyboard. Pick keyboard:"
                } else {
                    var updated = viewModel.hotkeyConfig
                    updated.setChord(capture.chord, optionSide: capture.optionSide, for: .primaryVoiceToggle)
                    applyAndPersistHotkeyConfig(updated, feedback: "Updated default hotkey to \(updated.displayShortcut(for: .primaryVoiceToggle)).")
                }
            }
        }
    }

    private func saveKeyboardOverride(
        capture: RecordedHotkeyCapture,
        device: KeyboardDeviceIdentifier,
        deviceName: String,
        autoDetected: Bool = false
    ) {
        var updated = viewModel.hotkeyConfig
        updated.enablePerKeyboardOverrides = true
        updated.setOverride(
            for: device,
            deviceName: deviceName,
            chord: capture.chord,
            optionSide: capture.optionSide
        )
        let prefix = autoDetected ? "Auto-detected" : "Saved"
        applyAndPersistHotkeyConfig(updated, feedback: "\(prefix) \(deviceName) → \(capture.chord.displayName)")
    }

    private func applyAndPersistHotkeyConfig(_ config: SkydiveHotkeyConfiguration, feedback: String?) {
        viewModel.hotkeyConfig = config
        _ = hotkeyConfigStore.save(config)
        hotkeyManager.applyConfiguration(config)
        viewModel.karabinerConfigDetected = KarabinerHotkeySync.isKarabinerConfigPresent()
        if viewModel.karabinerConfigDetected {
            let syncResult = KarabinerHotkeySync.sync(configuration: config)
            if case .failed(let err) = syncResult {
                viewModel.hotkeyStatusFeedback = "Saved locally; Karabiner sync failed: \(err)"
                return
            }
        }
        viewModel.hotkeyStatusFeedback = feedback
    }

    func syncPermissionAndTapState() {
        if isSyncingPermissionAndTapState {
            pendingPermissionAndTapSync = true
            return
        }
        isSyncingPermissionAndTapState = true

        let prober = permissionProber
        let perKeyboardEnabled = viewModel.hotkeyConfig.enablePerKeyboardOverrides
        let musicAECEnabled = viewModel.state.musicEchoCancellationEnabled
        let captureSysAudio = viewModel.state.captureSystemAudioForFlagging
        let audioDuckingEnabled = viewModel.state.duckDuringDictation || viewModel.state.duckDuringReading
        let appleSpeechActive = viewModel.state.activeSpeechBackendName
            .localizedCaseInsensitiveContains("apple speech")

        Task.detached(priority: .utility) { [weak self] in
            let defaults = SkydivePreferences.sharedStore()
            let signals = prober.probeSignals(defaults: defaults)
            let isTerminalRunning = MacOSTerminalAutomationPermission.isTerminalRunning()
            let dismissed = SkydivePermissionPreferences.dismissedOptionalPermissions(from: defaults)
            let routeSummary = AudioInputRouter.shared.resolveFastRoutingDecision().menuBarSummary

            await MainActor.run { [weak self] in
                guard let self else { return }
                defer {
                    self.isSyncingPermissionAndTapState = false
                    if self.pendingPermissionAndTapSync {
                        self.pendingPermissionAndTapSync = false
                        self.syncPermissionAndTapState()
                    }
                }
                let trusted = signals.accessibilityTrusted
                let trustChanged = (self.viewModel.accessibilityTrusted != trusted)
                if trustChanged {
                    self.viewModel.accessibilityTrusted = trusted
                    if trusted {
                        self.viewModel.accessibilityRepairFeedback = nil
                        self.viewModel.hasPromptedAccessibilityInSession = false
                        let bundlePath = self.updateManager.buildInfo.runningAppBundlePath
                        Task { [weak self] in
                            await self?.accessibilityRepairManager.recordTrustedSignatureIfNeeded(appBundlePath: bundlePath)
                        }
                    }
                    self.refreshAccessibilityDiagnostics()
                }

                let micStatus = AVCaptureDevice.authorizationStatus(for: .audio)
                let micJustAuthorized = (self.viewModel.microphoneStatus != .authorized && micStatus == .authorized)
                if self.viewModel.microphoneStatus != micStatus {
                    self.viewModel.microphoneStatus = micStatus
                }
                if micJustAuthorized {
                    self.viewModel.orchestrator.refreshAudioStandby()
                }

                if self.viewModel.audioInputRouteSummary != routeSummary {
                    self.viewModel.audioInputRouteSummary = routeSummary
                }

                if trusted && !self.hotkeyManager.isFnSpaceTapActive {
                    _ = self.hotkeyManager.ensureEventTapInstalled()
                }
                self.hotkeyManager.syncHIDKeyboardObserver(
                    isInputMonitoringGranted: signals.inputMonitoringStatus == .granted
                )
                let tapActive = self.hotkeyManager.isFnSpaceTapActive
                if self.viewModel.hotkeyTapActive != tapActive {
                    self.viewModel.hotkeyTapActive = tapActive
                }

                let policy = SkydivePermissionPolicyContext(
                    hotkeyTapActive: tapActive,
                    perKeyboardOverridesEnabled: perKeyboardEnabled,
                    musicEchoCancellationEnabled: musicAECEnabled,
                    captureSystemAudioForFlagging: captureSysAudio,
                    audioDuckingEnabled: audioDuckingEnabled,
                    appleSpeechFallbackActive: appleSpeechActive,
                    isTerminalRunning: isTerminalRunning,
                    dismissedOptionalPermissions: dismissed
                )
                let snapshot = SkydivePermissionSnapshot.resolve(signals: signals, policy: policy)
                if self.viewModel.permissionSnapshot != snapshot {
                    self.viewModel.permissionSnapshot = snapshot
                }
            }
        }
    }
}
