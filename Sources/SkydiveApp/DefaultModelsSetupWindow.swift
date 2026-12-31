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

    private var missingStatuses: [ModelArtifactStatus] {
        viewModel.modelStatuses.filter { !$0.isInstalled }
    }

    private var orderedSelectedMissingIDs: [DefaultModelID] {
        DefaultModelDescriptor.allDefaults.map(\.id).filter { id in
            selectedIDs.contains(id) && viewModel.modelStatuses.contains { $0.id == id && !$0.isInstalled }
        }
    }

    private var estimatedMB: Int {
        StartupModelPromptPolicy.estimatedDownloadMB(for: orderedSelectedMissingIDs)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ScrollView(.vertical, showsIndicators: true) {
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

                    Text("Apple Speech, FoundationModels, and AVSpeech remain available immediately as built-in fallbacks if you skip for now.")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)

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
                }
                .padding(18)
                .frame(maxWidth: .infinity, alignment: .leading)
            }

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
            .padding(.horizontal, 18)
            .padding(.vertical, 12)
        }
        .onAppear {
            initializeDefaultSelectionIfNeeded()
        }
        .onChange(of: viewModel.modelStatuses) { _, _ in
            // Drop any models that have finished installing from the selection set.
            let missingSet = Set(
                StartupModelPromptPolicy.defaultSelectedModelIDs(
                    from: viewModel.modelStatuses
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
                from: viewModel.modelStatuses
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
        hostingController.sizingOptions = []
        let visible = activeScreenForCursor()?.visibleFrame
        let maxW = visible.map { max(360, $0.width - 40) } ?? 490
        let maxH = visible.map { max(300, $0.height - 60) } ?? 590
        let initialW = min(490, maxW)
        let initialH = min(590, maxH)
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: initialW, height: initialH),
            styleMask: [.titled, .closable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "Skydive — Default Models Setup"
        window.contentViewController = hostingController
        window.contentMinSize = NSSize(width: min(420, initialW), height: min(320, initialH))
        window.setContentSize(NSSize(width: initialW, height: initialH))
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
        if let window, let visible = activeScreenForCursor()?.visibleFrame {
            let maxW = max(360, visible.width - 40)
            let maxH = max(300, visible.height - 60)
            let minW = min(420, maxW)
            let minH = min(320, maxH)
            let currentSize = window.contentView?.frame.size ?? window.contentLayoutRect.size
            let targetW: CGFloat = currentSize.width < minW ? min(490, maxW) : min(currentSize.width, maxW)
            let targetH: CGFloat = currentSize.height < minH ? min(590, maxH) : min(currentSize.height, maxH)
            window.contentMinSize = NSSize(width: minW, height: minH)
            if abs(currentSize.width - targetW) > 1 || abs(currentSize.height - targetH) > 1 {
                window.setContentSize(NSSize(width: targetW, height: targetH))
            }
            var frame = window.frame
            if frame.width <= visible.width {
                frame.origin.x = min(max(frame.origin.x, visible.minX), visible.maxX - frame.width)
            }
            if frame.height <= visible.height {
                frame.origin.y = min(max(frame.origin.y, visible.minY), visible.maxY - frame.height)
            }
            window.setFrameOrigin(frame.origin)
        }
        NSApp.setActivationPolicy(.regular)
        showWindow(nil)
        window?.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    public func windowWillClose(_ notification: Notification) {
        restoreAccessoryPolicyIfNoStandardWindowsVisible(excluding: window)
    }
}
