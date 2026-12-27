import AppKit
import SkydiveCore
import SwiftUI

/// Click-through animated overlay border flashed around the target Terminal or app window
/// whenever Skydive navigates or acts on a window (OpenAI Skydive–style on-screen annotation).
@MainActor
public final class WindowHighlightOverlayController {
    private var overlayWindow: NSWindow?
    private var dismissTask: Task<Void, Never>?

    public init() {}

    public func flash(rect: CodableRect, label: String, durationSeconds: Double = 1.8) {
        dismissTask?.cancel()

        guard let mainScreen = NSScreen.screens.first, !rect.isEmpty else { return }
        // Convert top-left macOS global window coordinates (CGWindowList / Terminal.app) to Cocoa bottom-left.
        let primaryHeight = mainScreen.frame.height
        let cocoaY = primaryHeight - rect.y - rect.height
        let paddedFrame = NSRect(
            x: rect.x - 4,
            y: cocoaY - 4,
            width: rect.width + 8,
            height: rect.height + 8
        )

        let window: NSWindow
        if let existing = overlayWindow {
            window = existing
        } else {
            let newWindow = NSWindow(
                contentRect: paddedFrame,
                styleMask: [.borderless],
                backing: .buffered,
                defer: false
            )
            newWindow.isOpaque = false
            newWindow.backgroundColor = .clear
            newWindow.level = .screenSaver
            newWindow.ignoresMouseEvents = true
            newWindow.hasShadow = false
            newWindow.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
            overlayWindow = newWindow
            window = newWindow
        }

        window.setFrame(paddedFrame, display: true)
        window.contentView = NSHostingView(rootView: WindowHighlightBorderView(label: label))
        window.alphaValue = 1.0
        window.orderFrontRegardless()

        dismissTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(durationSeconds * 1_000_000_000))
            guard !Task.isCancelled else { return }
            self?.overlayWindow?.orderOut(nil)
        }
    }
}

private struct WindowHighlightBorderView: View {
    let label: String

    var body: some View {
        ZStack(alignment: .topLeading) {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(
                    LinearGradient(
                        colors: [Color.cyan, Color.blue, Color.purple],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    ),
                    lineWidth: 3.5
                )
                .shadow(color: Color.cyan.opacity(0.65), radius: 10)

            if !label.isEmpty {
                HStack(spacing: 6) {
                    Image(systemName: "waveform.circle.fill")
                        .foregroundStyle(Color.cyan)
                    Text(label)
                        .font(.system(size: 12, weight: .semibold, design: .rounded))
                        .foregroundStyle(Color.white)
                        .lineLimit(1)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(.ultraThinMaterial, in: Capsule())
                .overlay(Capsule().stroke(Color.cyan.opacity(0.7), lineWidth: 1))
                .padding(12)
            }
        }
        .padding(2)
    }
}
