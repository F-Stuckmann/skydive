import AppKit
import ApplicationServices
import Foundation

/// Mechanism used to capture currently highlighted text in the frontmost macOS application.
public enum SelectedTextCaptureSource: String, Codable, Sendable, Equatable {
    case accessibilityDirect = "ax_direct"
    case accessibilityParameterizedRange = "ax_parameterized_range"
    case accessibilityWebMarkerRange = "ax_web_marker_range"
    case pasteboardCopyFallback = "pasteboard_copy_fallback"
    case none = "none"
}

/// Result returned by `SelectedTextCaptureProvider.captureSelectedText()`.
public struct SelectedTextCaptureResult: Codable, Sendable, Equatable {
    public let text: String
    public let source: SelectedTextCaptureSource
    public let appName: String
    public let restoredPasteboard: Bool

    public var isEmpty: Bool {
        text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    public init(
        text: String,
        source: SelectedTextCaptureSource,
        appName: String = "",
        restoredPasteboard: Bool = false
    ) {
        self.text = text
        self.source = source
        self.appName = appName
        self.restoredPasteboard = restoredPasteboard
    }

    public static func empty(appName: String = "", restoredPasteboard: Bool = false) -> SelectedTextCaptureResult {
        SelectedTextCaptureResult(
            text: "",
            source: .none,
            appName: appName,
            restoredPasteboard: restoredPasteboard
        )
    }
}

/// Canonical abstraction for capturing currently selected text in any macOS app for Reader Mode.
public protocol SelectedTextCaptureProvider: Sendable {
    func captureSelectedText() async -> SelectedTextCaptureResult
}

/// Apple-native multi-tier selected text reader:
/// 1. `kAXSelectedTextAttribute` (instant, zero clipboard touch)
/// 2. `kAXSelectedTextRangeAttribute` -> `kAXStringForRangeParameterizedAttribute` / `kAXValueAttribute` slice
/// 3. `AXSelectedTextMarkerRange` -> `AXStringForTextMarkerRange` (Safari / WebKit / PDFs)
/// 4. Non-destructive `Cmd+C` clipboard fallback (only if AX Tiers 1–3 return empty; restores full multi-UTI clipboard)
public struct AppleNativeSelectedTextCaptureProvider: SelectedTextCaptureProvider, Sendable {
    private let axReader: @Sendable () async -> (text: String, source: SelectedTextCaptureSource, appName: String)
    private let pasteboard: any PasteboardDriver
    private let copyKeystroke: @Sendable () async throws -> Void
    private let allowPasteboardFallback: Bool
    private let pollIntervalNanoseconds: UInt64
    private let maxPollAttempts: Int

    public init(
        axReader: (@Sendable () async -> (text: String, source: SelectedTextCaptureSource, appName: String))? = nil,
        pasteboard: any PasteboardDriver = MacOSPasteboardDriver(),
        copyKeystroke: (@Sendable () async throws -> Void)? = nil,
        allowPasteboardFallback: Bool = true,
        pollIntervalNanoseconds: UInt64 = 5_000_000,
        maxPollAttempts: Int = 30
    ) {
        self.axReader = axReader ?? {
            await MainActor.run {
                Self.readSelectedTextViaAccessibility()
            }
        }
        self.pasteboard = pasteboard
        self.copyKeystroke = copyKeystroke ?? {
            try await CGEventKeystrokeSynthesizer().postCommandC()
        }
        self.allowPasteboardFallback = allowPasteboardFallback
        self.pollIntervalNanoseconds = max(1_000_000, pollIntervalNanoseconds)
        self.maxPollAttempts = max(1, maxPollAttempts)
    }

    public func captureSelectedText() async -> SelectedTextCaptureResult {
        let axResult = await axReader()
        let trimmedAX = axResult.text.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedAX.isEmpty && axResult.source != .none {
            return SelectedTextCaptureResult(
                text: trimmedAX,
                source: axResult.source,
                appName: axResult.appName,
                restoredPasteboard: false
            )
        }

        guard allowPasteboardFallback else {
            return .empty(appName: axResult.appName)
        }

        let snapshot = await pasteboard.snapshotItems()
        let initialCount = await pasteboard.currentChangeCount()

        do {
            try await copyKeystroke()
        } catch {
            return .empty(appName: axResult.appName)
        }

        var updatedCount = initialCount
        for _ in 0..<maxPollAttempts {
            let current = await pasteboard.currentChangeCount()
            if current != initialCount {
                updatedCount = current
                break
            }
            try? await Task.sleep(nanoseconds: pollIntervalNanoseconds)
            let afterSleep = await pasteboard.currentChangeCount()
            if afterSleep != initialCount {
                updatedCount = afterSleep
                break
            }
        }

        guard updatedCount != initialCount else {
            return .empty(appName: axResult.appName, restoredPasteboard: false)
        }

        let copied = (await pasteboard.readString())?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        await pasteboard.restoreItems(snapshot)

        guard !copied.isEmpty else {
            return .empty(appName: axResult.appName, restoredPasteboard: true)
        }
        return SelectedTextCaptureResult(
            text: copied,
            source: .pasteboardCopyFallback,
            appName: axResult.appName,
            restoredPasteboard: true
        )
    }

    @MainActor
    private static func readSelectedTextViaAccessibility() -> (text: String, source: SelectedTextCaptureSource, appName: String) {
        let frontApp = NSWorkspace.shared.frontmostApplication
        let appName = frontApp?.localizedName ?? ""
        guard AXIsProcessTrusted() else {
            return ("", .none, appName)
        }

        let systemWide = AXUIElementCreateSystemWide()
        var focusedElement: AXUIElement?
        var rawFocused: CFTypeRef?
        if AXUIElementCopyAttributeValue(systemWide, kAXFocusedUIElementAttribute as CFString, &rawFocused) == .success,
           let element = rawFocused,
           CFGetTypeID(element) == AXUIElementGetTypeID()
        {
            focusedElement = (element as! AXUIElement)
        } else if let pid = frontApp?.processIdentifier {
            let appElement = AXUIElementCreateApplication(pid)
            var appFocused: CFTypeRef?
            if AXUIElementCopyAttributeValue(appElement, kAXFocusedUIElementAttribute as CFString, &appFocused) == .success,
               let element = appFocused,
               CFGetTypeID(element) == AXUIElementGetTypeID()
            {
                focusedElement = (element as! AXUIElement)
            }
        }

        guard let element = focusedElement else {
            return ("", .none, appName)
        }

        // Tier 1: Direct kAXSelectedTextAttribute (works in native text views, terminals, editors, most browsers).
        if let direct = copyStringAttribute(element, kAXSelectedTextAttribute as CFString),
           !direct.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            return (direct, .accessibilityDirect, appName)
        }

        // Tier 2: kAXSelectedTextRangeAttribute -> kAXStringForRangeParameterizedAttribute or kAXValueAttribute slice.
        var rangeRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(element, kAXSelectedTextRangeAttribute as CFString, &rangeRef) == .success,
           let axVal = rangeRef,
           CFGetTypeID(axVal) == AXValueGetTypeID()
        {
            var cfRange = CFRange(location: 0, length: 0)
            if AXValueGetValue(axVal as! AXValue, .cfRange, &cfRange), cfRange.length > 0 {
                var paramRef: CFTypeRef?
                if AXUIElementCopyParameterizedAttributeValue(
                    element,
                    kAXStringForRangeParameterizedAttribute as CFString,
                    axVal,
                    &paramRef
                ) == .success,
                   let paramText = paramRef as? String,
                   !paramText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                {
                    return (paramText, .accessibilityParameterizedRange, appName)
                }

                if let fullValue = copyStringAttribute(element, kAXValueAttribute as CFString),
                   !fullValue.isEmpty
                {
                    let utf16 = fullValue.utf16
                    let startOffset = max(0, min(cfRange.location, utf16.count))
                    let endOffset = max(startOffset, min(startOffset + cfRange.length, utf16.count))
                    if endOffset > startOffset,
                       let uStart = utf16.index(utf16.startIndex, offsetBy: startOffset, limitedBy: utf16.endIndex),
                       let uEnd = utf16.index(utf16.startIndex, offsetBy: endOffset, limitedBy: utf16.endIndex),
                       let sStart = String.Index(uStart, within: fullValue),
                       let sEnd = String.Index(uEnd, within: fullValue)
                    {
                        let slice = String(fullValue[sStart..<sEnd])
                        if !slice.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                            return (slice, .accessibilityParameterizedRange, appName)
                        }
                    }
                }
            }
        }

        // Tier 3: WebKit / Safari / PDF AXSelectedTextMarkerRange -> AXStringForTextMarkerRange.
        var markerRangeRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(element, "AXSelectedTextMarkerRange" as CFString, &markerRangeRef) == .success,
           let markerRange = markerRangeRef
        {
            var markerTextRef: CFTypeRef?
            if AXUIElementCopyParameterizedAttributeValue(
                element,
                "AXStringForTextMarkerRange" as CFString,
                markerRange,
                &markerTextRef
            ) == .success,
               let markerText = markerTextRef as? String,
               !markerText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            {
                return (markerText, .accessibilityWebMarkerRange, appName)
            }
        }

        return ("", .none, appName)
    }

    private static func copyStringAttribute(_ element: AXUIElement, _ attribute: CFString) -> String? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute, &value) == .success else { return nil }
        return value as? String
    }
}
