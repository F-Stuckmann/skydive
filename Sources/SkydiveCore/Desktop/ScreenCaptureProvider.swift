import AppKit
import CoreGraphics
import Foundation
import ScreenCaptureKit

/// Canonical abstraction for capturing a window frame as PNG for compact VLM grounding
/// and flagged interaction visual bug dossiers.
public protocol ScreenCaptureProvider: Sendable {
    func captureWindowPNG(windowID: Int) async -> ImageAttachmentPayload?
    func captureFrontmostWindowPNG() async -> ImageAttachmentPayload?
}

/// Live ScreenCaptureKit window screenshot provider (`SCScreenshotManager`) with
/// `MemoryFootprintProfile`-aware resolution capping (960x600 in `.compact` mode).
public struct ScreenCaptureKitProvider: ScreenCaptureProvider, Sendable {
    public let memoryProfile: MemoryFootprintProfile
    private let hasScreenCapturePermission: @Sendable () -> Bool

    public init(
        memoryProfile: MemoryFootprintProfile = .fromEnvironment(),
        hasScreenCapturePermission: @escaping @Sendable () -> Bool = { CGPreflightScreenCaptureAccess() }
    ) {
        self.memoryProfile = memoryProfile
        self.hasScreenCapturePermission = hasScreenCapturePermission
    }

    public func captureWindowPNG(windowID: Int) async -> ImageAttachmentPayload? {
        guard windowID > 0, hasScreenCapturePermission() else { return nil }
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            guard let targetWindow = content.windows.first(where: { Int($0.windowID) == windowID }) else {
                return nil
            }
            return try await capture(scWindow: targetWindow, label: "window_\(windowID)")
        } catch {
            return nil
        }
    }

    public func captureFrontmostWindowPNG() async -> ImageAttachmentPayload? {
        guard hasScreenCapturePermission() else { return nil }
        let frontPID = await MainActor.run {
            NSWorkspace.shared.frontmostApplication?.processIdentifier
        }
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            let target = content.windows.first(where: { win in
                win.windowLayer == 0
                    && win.frame.width > 100
                    && win.frame.height > 100
                    && (frontPID == nil || win.owningApplication?.processID == frontPID)
            }) ?? content.windows.first(where: { $0.windowLayer == 0 && $0.frame.width > 100 })
            guard let target else { return nil }
            return try await capture(scWindow: target, label: "frontmost_\(target.windowID)")
        } catch {
            return nil
        }
    }

    private func capture(scWindow: SCWindow, label: String) async throws -> ImageAttachmentPayload? {
        let filter = SCContentFilter(desktopIndependentWindow: scWindow)
        let config = SCStreamConfiguration()
        config.width = min(max(Int(scWindow.frame.width), 320), memoryProfile.maxScreenshotWidth)
        config.height = min(max(Int(scWindow.frame.height), 240), memoryProfile.maxScreenshotHeight)
        config.showsCursor = false

        let cgImage = try await SCScreenshotManager.captureImage(
            contentFilter: filter,
            configuration: config
        )
        let rep = NSBitmapImageRep(cgImage: cgImage)
        guard let pngData = rep.representation(using: .png, properties: [:]) else {
            return nil
        }
        return ImageAttachmentPayload(pngData: pngData, mimeType: "image/png", label: label)
    }
}
