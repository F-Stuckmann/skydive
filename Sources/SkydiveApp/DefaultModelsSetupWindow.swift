import AppKit
import SkydiveCore
import SwiftUI

/// Native macOS first-run / missing-models setup sheet prompting the user to download
/// Skydive's default on-device models (pre-selected by default) in one click.
public struct DefaultModelsSetupView: View {
    @ObservedObject var viewModel: SkydiveViewModel
    let onDownloadSelected: ([DefaultModelID]) -> Void
    let onCancelDownload: () -> Void
    let onClose: () -> Void

    @State private var selectedIDs: Set<DefaultModelID> = []
    @State private var didInitializeSelection: Bool = false
    @State private var suppressFuturePrompts: Bool = UserDefaults.standard.bool(
        forKey: StartupModelPromptPolicy.suppressPromptDefaultsKey
    )

    public init(
        viewModel: SkydiveViewModel,
        onDownloadSelected: @escaping ([DefaultModelID]) -> Void,
        onCancelDownload: @escaping () -> Void,
        onClose: @escaping () -> Void
    ) {
        self.viewModel = viewModel
        self.onDownloadSelected = onDownloadSelected
        self.onCancelDownload = onCancelDownload
        self.onClose = onClose
    }

    private var activeMemoryMode: SkydiveMemoryBudgetMode {
        viewModel.state.lowMemoryModeEnabled ? .lowMemory4GB : .fullPerformance
    }

    private var missingStatuses: [ModelArtifactStatus] {
        viewModel.modelStatuses.filter { !$0.isInstalled }
    }

    private var orderedSelectedMissingIDs: [DefaultModelID] {
        DefaultModelDescriptor.defaults(for: activeMemoryMode).map(\.id).filter { id in
            selectedIDs.contains(id) && viewModel.modelStatuses.contains { $0.id == id && !$0.isInstalled }
        }
    }

    private var estimatedMB: Int {
        StartupModelPromptPolicy.estimatedDownloadMB(for: orderedSelectedMissingIDs)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                Image(systemName: "arrow.down.circle.fill")
                    .font(.system(size: 28))
                    .foregroundStyle(Color.accentColor)

                VStack(alignment: .leading, spacing: 2) {
                    Text("Set Up Skydive Default Models")
                        .font(.system(size: 16, weight: .bold))
                    Text("Download once to run 100% locally on Apple Neural Engine + Metal.")
                        .font(.system(size: 12))
                        .foregroundStyle(.secondary)
                }
            }

            Text("Apple Speech and FoundationModels remain available immediately as built-in fallbacks if you skip for now.")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)

            Toggle(
                "Low Memory Mode (≤ 4 GB RAM · dynamic budget, always best Whisper)",
                isOn: Binding(
                    get: { viewModel.state.lowMemoryModeEnabled },
                    set: { newValue in
                        viewModel.orchestrator.setLowMemoryModeEnabled(newValue)
                        viewModel.refreshModelStatuses()
                        let nextMode: SkydiveMemoryBudgetMode = newValue ? .lowMemory4GB : .fullPerformance
                        selectedIDs = Set(
                            StartupModelPromptPolicy.defaultSelectedModelIDs(
                                from: viewModel.modelStatuses,
                                memoryMode: nextMode
                            )
                        )
                    }
                )
            )
            .toggleStyle(.checkbox)
            .font(.system(size: 11, weight: .medium))
            .disabled(viewModel.isDownloadingModels)

            VStack(spacing: 8) {
                ForEach(viewModel.modelStatuses) { item in
                    modelRow(item)
                }
            }

            if viewModel.isDownloadingModels, let prog = viewModel.activeModelDownload {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        ProgressView(value: prog.fractionCompleted)
                        Text("\(Int(prog.fractionCompleted * 100))%")
                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    HStack {
                        Text(prog.message)
                            .font(.system(size: 11))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                        Spacer()
                        Button("Cancel Download") {
                            onCancelDownload()
                        }
                        .buttonStyle(.borderless)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(.secondary)
                    }
                }
                .padding(10)
                .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 8))
            } else if let err = viewModel.modelDownloadError, !err.isEmpty {
                Text(err)
                    .font(.system(size: 11))
                    .foregroundStyle(.red)
                    .lineLimit(3)
            }

            Spacer(minLength: 4)

            Divider()

            HStack(spacing: 10) {
                Toggle("Don't ask again on startup", isOn: $suppressFuturePrompts)
                    .toggleStyle(.checkbox)
                    .font(.system(size: 11))
                    .onChange(of: suppressFuturePrompts) { _, newValue in
                        UserDefaults.standard.set(newValue, forKey: StartupModelPromptPolicy.suppressPromptDefaultsKey)
                    }

                Spacer()

                if missingStatuses.isEmpty {
                    Button("Done") {
                        onClose()
                    }
                    .buttonStyle(.borderedProminent)
                    .keyboardShortcut(.defaultAction)
                } else {
                    Button("Not Now") {
                        onClose()
                    }
                    .buttonStyle(.bordered)
                    .keyboardShortcut(.cancelAction)

                    Button {
                        onDownloadSelected(orderedSelectedMissingIDs)
                    } label: {
                        Text(orderedSelectedMissingIDs.isEmpty
                             ? "Download Selected"
                             : "Download Selected (~\(estimatedMB) MB)")
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(orderedSelectedMissingIDs.isEmpty || viewModel.isDownloadingModels)
                    .keyboardShortcut(.defaultAction)
                }
            }
        }
        .padding(18)
        .frame(width: 490, height: 452)
        .onAppear {
            initializeDefaultSelectionIfNeeded()
        }
        .onChange(of: viewModel.modelStatuses) { _, _ in
            // Drop any models that have finished installing from the selection set.
            let missingSet = Set(
                StartupModelPromptPolicy.defaultSelectedModelIDs(
                    from: viewModel.modelStatuses,
                    memoryMode: activeMemoryMode
                )
            )
            selectedIDs = selectedIDs.intersection(missingSet)
            if !didInitializeSelection && !missingSet.isEmpty {
                selectedIDs = missingSet
                didInitializeSelection = true
            }
        }
    }

    private func initializeDefaultSelectionIfNeeded() {
        guard !didInitializeSelection else { return }
        selectedIDs = Set(
            StartupModelPromptPolicy.defaultSelectedModelIDs(
                from: viewModel.modelStatuses,
                memoryMode: activeMemoryMode
            )
        )
        didInitializeSelection = true
    }

    private func modelRow(_ item: ModelArtifactStatus) -> some View {
        let isSelected = item.isInstalled || selectedIDs.contains(item.id)
        return HStack(spacing: 10) {
            if item.isInstalled {
                Image(systemName: "checkmark.circle.fill")
                    .font(.system(size: 16))
                    .foregroundStyle(.green)
                    .frame(width: 20)
            } else {
                Toggle(
                    "",
                    isOn: Binding(
                        get: { isSelected },
                        set: { checked in
                            if checked {
                                selectedIDs.insert(item.id)
                            } else {
                                selectedIDs.remove(item.id)
                            }
                        }
                    )
                )
                .labelsHidden()
                .toggleStyle(.checkbox)
                .disabled(viewModel.isDownloadingModels)
                .frame(width: 20)
            }

            VStack(alignment: .leading, spacing: 2) {
                Text(item.descriptor.displayName)
                    .font(.system(size: 12, weight: .semibold))
                Text(item.descriptor.roleSummary)
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }

            Spacer()

            if item.isInstalled {
                Text("Installed")
                    .font(.system(size: 10, weight: .semibold))
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2)
                    .background(Color.green.opacity(0.14), in: Capsule())
                    .foregroundStyle(.green)
            } else {
                Text("~\(item.descriptor.approximateDownloadMB) MB")
                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
        }
        .padding(10)
        .background(
            (item.isInstalled ? Color.green.opacity(0.06) : Color.primary.opacity(0.04)),
            in: RoundedRectangle(cornerRadius: 8)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(
                    item.isInstalled ? Color.green.opacity(0.22) : Color.primary.opacity(0.08),
                    lineWidth: 1
                )
        )
    }
}

/// Window controller mirroring `FlaggedDatasetCuratorWindowController` for presenting the
/// default model download prompt cleanly above the Menu Bar accessory app.
@MainActor
public final class DefaultModelsSetupWindowController: NSWindowController, NSWindowDelegate {
    public init(
        viewModel: SkydiveViewModel,
        onDownloadSelected: @escaping ([DefaultModelID]) -> Void,
        onCancelDownload: @escaping () -> Void
    ) {
        var controllerRef: DefaultModelsSetupWindowController?
        let rootView = DefaultModelsSetupView(
            viewModel: viewModel,
            onDownloadSelected: onDownloadSelected,
            onCancelDownload: onCancelDownload,
            onClose: {
                controllerRef?.close()
            }
        )
        let hostingController = NSHostingController(rootView: rootView)
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 490, height: 452),
            styleMask: [.titled, .closable],
            backing: .buffered,
            defer: false
        )
        window.title = "Skydive — Default Models Setup"
        window.contentViewController = hostingController
        window.isReleasedWhenClosed = false
        window.center()

        super.init(window: window)
        controllerRef = self
        window.delegate = self
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    public func show() {
        NSApp.setActivationPolicy(.regular)
        showWindow(nil)
        window?.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    public func windowWillClose(_ notification: Notification) {
        let hasOtherVisibleStandardWindow = NSApp.windows.contains { other in
            other !== self.window
                && other.isVisible
                && other.styleMask.contains(.titled)
        }
        if !hasOtherVisibleStandardWindow {
            NSApp.setActivationPolicy(.accessory)
        }
    }
}
