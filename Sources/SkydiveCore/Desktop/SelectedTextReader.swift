import AppKit
import ApplicationServices
import Foundation

/// Mechanism used to capture currently highlighted text in the frontmost macOS application.
public enum SelectedTextCaptureSource: String, Codable, Sendable, Equatable {
    case accessibilityDirect = "ax_direct"
    case accessibilityParameterizedRange = "ax_parameterized_range"
    case accessibilityWebMarkerRange = "ax_web_marker_range"
    case accessibilityMenuCopyFallback = "ax_menu_copy_fallback"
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

/// Canonical normalized identity of a highlighted text selection used for Auto-Read
/// deduplication and aborted-reading suppression across AX and clipboard capture tiers.
public struct ReadSelectionSignature: Sendable, Equatable {
    public let appName: String
    public let normalizedText: String

    public init?(appName: String, text: String) {
        let normalized = Self.normalizeText(text)
        guard !normalized.isEmpty else { return nil }
        self.appName = appName.trimmingCharacters(in: .whitespacesAndNewlines)
        self.normalizedText = normalized
    }

    public init?(result: SelectedTextCaptureResult) {
        self.init(appName: result.appName, text: result.text)
    }

    public func matches(_ other: ReadSelectionSignature) -> Bool {
        normalizedText == other.normalizedText
            && (appName == other.appName || appName.isEmpty || other.appName.isEmpty)
    }

    public static func normalizeText(_ raw: String) -> String {
        guard !raw.isEmpty else { return "" }
        let unified = raw
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
            .replacingOccurrences(of: "\u{00A0}", with: " ")
            .replacingOccurrences(of: "\u{202F}", with: " ")
            .replacingOccurrences(of: "\u{2007}", with: " ")
        return unified
            .split(whereSeparator: { $0.isWhitespace || $0.isNewline })
            .joined(separator: " ")
    }
}

/// Canonical abstraction for capturing currently selected text in any macOS app for Reader Mode.
public protocol SelectedTextCaptureProvider: Sendable {
    func captureSelectedText() async -> SelectedTextCaptureResult
    func captureSelectedText(allowPasteboardFallback: Bool) async -> SelectedTextCaptureResult
}

extension SelectedTextCaptureProvider {
    public func captureSelectedText(allowPasteboardFallback: Bool) async -> SelectedTextCaptureResult {
        await captureSelectedText()
    }
}

/// Apple-native multi-tier selected text reader:
/// 1. `kAXSelectedTextAttribute` (instant, zero clipboard touch)
/// 2. `kAXSelectedTextRangeAttribute` -> `kAXStringForRangeParameterizedAttribute` / `kAXValueAttribute` slice
/// 3. `AXSelectedTextMarkerRange` -> `AXStringForTextMarkerRange` / `AXAttributedStringForTextMarkerRange`
///    (across focused element, `kAXParentAttribute` ancestors, and bounded `AXWebArea` window BFS)
/// 4A. Non-destructive `AXMenuBar` Edit → Copy (`⌘C` menu item `AXPress`, immune to held hotkey modifiers)
/// 4B. Non-destructive `Cmd+C` clipboard fallback after waiting for hotkey modifiers to release
public struct AppleNativeSelectedTextCaptureProvider: SelectedTextCaptureProvider, Sendable {
    private static let hotkeyModifierMask: CGEventFlags = [
        .maskAlternate,
        .maskShift,
        .maskControl,
        .maskSecondaryFn,
    ]
    private static let candidateWindowRoles: Set<String> = [
        "AXWebArea",
        "AXTextArea",
        "AXTextField",
        "AXScrollArea",
        "AXDocument",
        "AXPDFView",
        "AXGroup",
        "AXStaticText",
    ]
    private static let skippedChromeRoles: Set<String> = [
        "AXMenuBar",
        "AXMenu",
        "AXMenuItem",
        "AXToolbar",
        "AXScrollBar",
    ]
    private static let terminalContainerRoles: Set<String> = [
        "AXWebArea",
        "AXTable",
        "AXOutline",
    ]

    private let axReader: @Sendable () async -> (text: String, source: SelectedTextCaptureSource, appName: String)
    private let pasteboard: any PasteboardDriver
    private let axMenuCopyAction: @Sendable () async -> Bool
    private let waitForModifiersRelease: @Sendable () async -> Void
    private let copyKeystroke: @Sendable () async throws -> Void
    private let allowPasteboardFallback: Bool
    private let pollIntervalNanoseconds: UInt64
    private let maxPollAttempts: Int

    public init(
        axReader: (@Sendable () async -> (text: String, source: SelectedTextCaptureSource, appName: String))? = nil,
        pasteboard: any PasteboardDriver = MacOSPasteboardDriver(),
        axMenuCopyAction: (@Sendable () async -> Bool)? = nil,
        waitForModifiersRelease: (@Sendable () async -> Void)? = nil,
        copyKeystroke: (@Sendable () async throws -> Void)? = nil,
        allowPasteboardFallback: Bool = true,
        pollIntervalNanoseconds: UInt64 = 5_000_000,
        maxPollAttempts: Int = 30
    ) {
        let usesLiveAX = (axReader == nil)
        let usesLiveCopy = (copyKeystroke == nil)
        self.axReader = axReader ?? {
            await MainActor.run {
                Self.readSelectedTextViaAccessibility()
            }
        }
        self.pasteboard = pasteboard
        self.axMenuCopyAction = axMenuCopyAction ?? {
            if usesLiveAX && usesLiveCopy {
                return await MainActor.run {
                    Self.triggerAccessibilityCopyMenuItem()
                }
            }
            return false
        }
        self.waitForModifiersRelease = waitForModifiersRelease ?? {
            if usesLiveCopy {
                await Self.waitUntilHotkeyModifiersReleased()
            }
        }
        self.copyKeystroke = copyKeystroke ?? {
            try await CGEventKeystrokeSynthesizer().postCommandC()
        }
        self.allowPasteboardFallback = allowPasteboardFallback
        self.pollIntervalNanoseconds = max(1_000_000, pollIntervalNanoseconds)
        self.maxPollAttempts = max(1, maxPollAttempts)
    }

    public func captureSelectedText() async -> SelectedTextCaptureResult {
        await captureSelectedText(allowPasteboardFallback: allowPasteboardFallback)
    }

    public func captureSelectedText(allowPasteboardFallback overrideAllowFallback: Bool) async -> SelectedTextCaptureResult {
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

        guard self.allowPasteboardFallback && overrideAllowFallback, !Task.isCancelled else {
            return .empty(appName: axResult.appName)
        }

        let snapshot = await pasteboard.snapshotItems()
        let initialCount = await pasteboard.currentChangeCount()

        // Tier 4A: Apple-native AXMenuBar Edit -> Copy (immune to held hotkey modifiers).
        if await axMenuCopyAction() {
            let menuChanged = await pollForPasteboardChange(
                from: initialCount,
                attempts: min(maxPollAttempts, 24)
            )
            if menuChanged {
                return await readAndRestorePasteboard(
                    snapshot: snapshot,
                    source: .accessibilityMenuCopyFallback,
                    appName: axResult.appName
                )
            }
        }

        guard !Task.isCancelled else {
            return .empty(appName: axResult.appName)
        }

        // Tier 4B: Wait for hotkey modifiers to release before posting clean Cmd+C.
        await waitForModifiersRelease()

        guard !Task.isCancelled else {
            return .empty(appName: axResult.appName)
        }

        do {
            try await copyKeystroke()
        } catch {
            return .empty(appName: axResult.appName)
        }

        let copyChanged = await pollForPasteboardChange(
            from: initialCount,
            attempts: maxPollAttempts
        )
        guard copyChanged else {
            return .empty(appName: axResult.appName, restoredPasteboard: false)
        }

        return await readAndRestorePasteboard(
            snapshot: snapshot,
            source: .pasteboardCopyFallback,
            appName: axResult.appName
        )
    }

    private func pollForPasteboardChange(from initialCount: Int, attempts: Int) async -> Bool {
        for _ in 0..<attempts {
            if await pasteboard.currentChangeCount() != initialCount {
                return true
            }
            guard !Task.isCancelled else {
                return false
            }
            try? await Task.sleep(nanoseconds: pollIntervalNanoseconds)
            if await pasteboard.currentChangeCount() != initialCount {
                return true
            }
            guard !Task.isCancelled else {
                return false
            }
        }
        return false
    }

    private func readAndRestorePasteboard(
        snapshot: [PasteboardItemSnapshot],
        source: SelectedTextCaptureSource,
        appName: String
    ) async -> SelectedTextCaptureResult {
        let copied = (await pasteboard.readString())?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        await pasteboard.restoreItems(snapshot)

        guard !copied.isEmpty else {
            return .empty(appName: appName, restoredPasteboard: true)
        }
        return SelectedTextCaptureResult(
            text: copied,
            source: source,
            appName: appName,
            restoredPasteboard: true
        )
    }

    private static func waitUntilHotkeyModifiersReleased(
        maxWaitNanoseconds: UInt64 = 350_000_000,
        pollNanoseconds: UInt64 = 10_000_000
    ) async {
        let startNs = DispatchTime.now().uptimeNanoseconds
        while !Task.isCancelled {
            let hidFlags = CGEventSource.flagsState(.hidSystemState)
            let sessionFlags = CGEventSource.flagsState(.combinedSessionState)
            let activeModifiers = hidFlags.union(sessionFlags).intersection(hotkeyModifierMask)
            if activeModifiers.isEmpty {
                return
            }
            if DispatchTime.now().uptimeNanoseconds - startNs >= maxWaitNanoseconds {
                return
            }
            try? await Task.sleep(nanoseconds: pollNanoseconds)
        }
    }

    @MainActor
    private static func triggerAccessibilityCopyMenuItem() -> Bool {
        guard AXIsProcessTrusted(),
              let frontApp = NSWorkspace.shared.frontmostApplication
        else {
            return false
        }
        let selfPID = ProcessInfo.processInfo.processIdentifier
        let frontPID = frontApp.processIdentifier
        guard frontPID != selfPID else {
            return false
        }

        let appElement = AXUIElementCreateApplication(frontPID)
        var menuBarRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(appElement, kAXMenuBarAttribute as CFString, &menuBarRef) == .success,
              let rawMenuBar = menuBarRef,
              CFGetTypeID(rawMenuBar) == AXUIElementGetTypeID()
        else {
            return false
        }
        let menuBar = rawMenuBar as! AXUIElement

        var topItemsRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(menuBar, kAXChildrenAttribute as CFString, &topItemsRef) == .success,
              let topItems = topItemsRef as? [AXUIElement],
              topItems.count > 1
        else {
            return false
        }

        // Skip index 0 (the Apple menu).
        for topItem in topItems.dropFirst() {
            var menuChildrenRef: CFTypeRef?
            guard AXUIElementCopyAttributeValue(topItem, kAXChildrenAttribute as CFString, &menuChildrenRef) == .success,
                  let menuChildren = menuChildrenRef as? [AXUIElement]
            else {
                continue
            }
            for submenu in menuChildren {
                guard copyStringAttribute(submenu, kAXRoleAttribute as CFString) == "AXMenu" else {
                    continue
                }
                var itemsRef: CFTypeRef?
                guard AXUIElementCopyAttributeValue(submenu, kAXChildrenAttribute as CFString, &itemsRef) == .success,
                      let items = itemsRef as? [AXUIElement]
                else {
                    continue
                }
                for item in items {
                    if let enabled = copyBoolAttribute(item, kAXEnabledAttribute as CFString), !enabled {
                        continue
                    }
                    guard let cmdChar = copyStringAttribute(item, "AXMenuItemCmdChar" as CFString),
                          cmdChar.uppercased() == "C"
                    else {
                        continue
                    }
                    if let cmdModifiers = copyIntAttribute(item, "AXMenuItemCmdModifiers" as CFString),
                       cmdModifiers != 0
                    {
                        continue
                    }
                    if let virtualKey = copyIntAttribute(item, "AXMenuItemCmdVirtualKey" as CFString),
                       virtualKey != 8 // kVK_ANSI_C
                    {
                        continue
                    }
                    if AXUIElementPerformAction(item, kAXPressAction as CFString) == .success {
                        return true
                    }
                }
            }
        }

        return false
    }

    @MainActor
    private static func readSelectedTextViaAccessibility() -> (text: String, source: SelectedTextCaptureSource, appName: String) {
        let frontApp = NSWorkspace.shared.frontmostApplication
        let appName = frontApp?.localizedName ?? ""
        guard AXIsProcessTrusted() else {
            return ("", .none, appName)
        }

        let selfPID = ProcessInfo.processInfo.processIdentifier
        let frontPID = frontApp?.processIdentifier
        let appElement = (frontPID != nil && frontPID != selfPID) ? AXUIElementCreateApplication(frontPID!) : nil

        var focusedElements: [AXUIElement] = []
        let systemWide = AXUIElementCreateSystemWide()
        var rawFocused: CFTypeRef?
        if AXUIElementCopyAttributeValue(systemWide, kAXFocusedUIElementAttribute as CFString, &rawFocused) == .success,
           let elementRef = rawFocused,
           CFGetTypeID(elementRef) == AXUIElementGetTypeID()
        {
            let el = elementRef as! AXUIElement
            var elPID: pid_t = 0
            if AXUIElementGetPid(el, &elPID) == .success, elPID != selfPID {
                focusedElements.append(el)
            }
        }

        if let appElement {
            var appFocused: CFTypeRef?
            if AXUIElementCopyAttributeValue(appElement, kAXFocusedUIElementAttribute as CFString, &appFocused) == .success,
               let elementRef = appFocused,
               CFGetTypeID(elementRef) == AXUIElementGetTypeID()
            {
                let el = elementRef as! AXUIElement
                if !focusedElements.contains(where: { CFEqual($0, el) }) {
                    focusedElements.append(el)
                }
            }
        }

        // 1. Check focused element(s) directly.
        for element in focusedElements {
            if let hit = extractSelectedText(from: element) {
                return (hit.text, hit.source, appName)
            }
        }

        // 2. Walk up kAXParentAttribute from focused element(s) (catches WebKit/SPA child nodes whose
        //    ancestor AXWebArea holds AXSelectedTextMarkerRange).
        for element in focusedElements {
            var current: AXUIElement = element
            for _ in 0..<16 {
                var parentRef: CFTypeRef?
                guard AXUIElementCopyAttributeValue(current, kAXParentAttribute as CFString, &parentRef) == .success,
                      let rawParent = parentRef,
                      CFGetTypeID(rawParent) == AXUIElementGetTypeID()
                else {
                    break
                }
                let parent = rawParent as! AXUIElement
                if CFEqual(parent, current) {
                    break
                }
                if let hit = extractSelectedText(from: parent) {
                    return (hit.text, hit.source, appName)
                }
                current = parent
            }
        }

        // 3. Bounded BFS over focused window (fallback main window) to find AXWebArea / text containers.
        if let appElement {
            let rootWindow = copyElementAttribute(appElement, kAXFocusedWindowAttribute as CFString)
                ?? copyElementAttribute(appElement, kAXMainWindowAttribute as CFString)
            if let rootWindow {
                let maxDepth = 10
                let maxVisited = 180
                var queue: [(element: AXUIElement, depth: Int)] = [(rootWindow, 0)]
                var head = 0
                var visited = 0

                while head < queue.count && visited < maxVisited {
                    let (node, depth) = queue[head]
                    head += 1
                    visited += 1

                    let role = copyStringAttribute(node, kAXRoleAttribute as CFString) ?? ""
                    if skippedChromeRoles.contains(role) {
                        continue
                    }

                    if candidateWindowRoles.contains(role), let hit = extractSelectedText(from: node) {
                        return (hit.text, hit.source, appName)
                    }

                    if terminalContainerRoles.contains(role) {
                        // Do not descend into huge DOM/table/outline subtrees; the container itself
                        // exposes AXSelectedTextMarkerRange / selection attributes.
                        continue
                    }

                    guard depth < maxDepth else { continue }
                    var childrenRef: CFTypeRef?
                    if AXUIElementCopyAttributeValue(node, kAXChildrenAttribute as CFString, &childrenRef) == .success,
                       let children = childrenRef as? [AXUIElement]
                    {
                        for child in children.prefix(48) {
                            queue.append((child, depth + 1))
                        }
                    }
                }
            }
        }

        return ("", .none, appName)
    }

    private static func extractSelectedText(from element: AXUIElement) -> (text: String, source: SelectedTextCaptureSource)? {
        // Tier 1: Direct kAXSelectedTextAttribute (works in native text views, terminals, editors, most browsers).
        if let direct = copyStringAttribute(element, kAXSelectedTextAttribute as CFString),
           !direct.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            return (direct, .accessibilityDirect)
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
                    return (paramText, .accessibilityParameterizedRange)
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
                            return (slice, .accessibilityParameterizedRange)
                        }
                    }
                }
            }
        }

        // Tier 3: WebKit / Safari / PDF AXSelectedTextMarkerRange -> AXStringForTextMarkerRange
        // (with AXAttributedStringForTextMarkerRange fallback).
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
                return (markerText, .accessibilityWebMarkerRange)
            }

            var attrTextRef: CFTypeRef?
            if AXUIElementCopyParameterizedAttributeValue(
                element,
                "AXAttributedStringForTextMarkerRange" as CFString,
                markerRange,
                &attrTextRef
            ) == .success,
               let attrText = attrTextRef as? NSAttributedString,
               !attrText.string.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            {
                return (attrText.string, .accessibilityWebMarkerRange)
            }
        }

        return nil
    }

    private static func copyStringAttribute(_ element: AXUIElement, _ attribute: CFString) -> String? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute, &value) == .success else { return nil }
        return value as? String
    }

    private static func copyBoolAttribute(_ element: AXUIElement, _ attribute: CFString) -> Bool? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute, &value) == .success else { return nil }
        return (value as? NSNumber)?.boolValue
    }

    private static func copyIntAttribute(_ element: AXUIElement, _ attribute: CFString) -> Int? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute, &value) == .success else { return nil }
        return (value as? NSNumber)?.intValue
    }

    private static func copyElementAttribute(_ element: AXUIElement, _ attribute: CFString) -> AXUIElement? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute, &value) == .success,
              let raw = value,
              CFGetTypeID(raw) == AXUIElementGetTypeID()
        else {
            return nil
        }
        return (raw as! AXUIElement)
    }
}
