import AppKit
import SwiftUI

/// Floating glass Skydive HUD panel configured with `.nonactivatingPanel` so interacting with
/// mode switches, mic toggle, or session buttons NEVER steals cursor focus from the active macOS app.
@MainActor
public final class NonActivatingHUDPanel: NSPanel {
    public init<Content: View>(rootView: Content) {
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: 420, height: 340),
            styleMask: [.nonactivatingPanel, .titled, .fullSizeContentView, .closable, .resizable],
            backing: .buffered,
            defer: false
        )

        self.isFloatingPanel = true
        self.level = .floating
        self.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .transient]
        self.titleVisibility = .hidden
        self.titlebarAppearsTransparent = true
        self.isMovableByWindowBackground = true
        self.hidesOnDeactivate = false
        self.becomesKeyOnlyIfNeeded = true
        self.backgroundColor = .clear
        self.isOpaque = false
        self.hasShadow = true

        let hostingView = NSHostingView(rootView: rootView)
        hostingView.translatesAutoresizingMaskIntoConstraints = false
        self.contentView = hostingView

        positionNearTopRight()
    }

    public override var canBecomeKey: Bool { false }
    public override var canBecomeMain: Bool { false }

    public func positionNearTopRight() {
        guard let screen = NSScreen.main else { return }
        let visible = screen.visibleFrame
        let x = visible.maxX - frame.width - 20
        let y = visible.maxY - frame.height - 20
        setFrameOrigin(NSPoint(x: x, y: y))
    }

    public func showWithoutActivating() {
        orderFrontRegardless()
    }
}
