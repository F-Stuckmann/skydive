import AppKit
import ApplicationServices
import Foundation

/// Canonical interface for inspecting whichever application and cursor element currently has focus across macOS.
public protocol CursorInspector: Sendable {
    func inspectFocusedCursor() async -> CursorContext
    func isAccessibilityTrusted() -> Bool
}

/// System-wide macOS Accessibility (`AXUIElement`) cursor inspector that works in any app
/// (Terminal.app, Cursor, VS Code, Safari, Chrome, Notes, Slack, Xcode, Mail, etc.).
public struct AXCursorInspector: CursorInspector, Sendable {
    public init() {}

    public func isAccessibilityTrusted() -> Bool {
        AXIsProcessTrusted()
    }

    public func inspectFocusedCursor() async -> CursorContext {
        await MainActor.run {
            Self.inspectOnMainActor()
        }
    }

    @MainActor
    private static func inspectOnMainActor() -> CursorContext {
        let frontApp = NSWorkspace.shared.frontmostApplication
        let appName = frontApp?.localizedName ?? "Unknown"
        let bundleID = frontApp?.bundleIdentifier ?? ""

        guard AXIsProcessTrusted() else {
            return CursorContext(
                appName: appName,
                bundleIdentifier: bundleID,
                windowTitle: "",
                elementRole: "",
                isEditable: false,
                isTerminalOrAgentPrompt: CursorContext.inferIsTerminalOrAgentPrompt(
                    bundleIdentifier: bundleID,
                    windowTitle: "",
                    elementRole: "",
                    placeholder: ""
                )
            )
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

        var windowTitle = ""
        var windowBounds: CodableRect?
        var resolvedAXWindow: AXUIElement?
        var windowID: Int?
        var selectedTabIndex: Int?
        var tabCount: Int?
        if let pid = frontApp?.processIdentifier {
            let appElement = AXUIElementCreateApplication(pid)
            var winRef: CFTypeRef?
            if AXUIElementCopyAttributeValue(appElement, kAXFocusedWindowAttribute as CFString, &winRef) == .success,
               let win = winRef,
               CFGetTypeID(win) == AXUIElementGetTypeID()
            {
                let axWin = win as! AXUIElement
                resolvedAXWindow = axWin
                windowTitle = copyStringAttribute(axWin, kAXTitleAttribute as CFString) ?? ""
                windowBounds = copyBounds(from: axWin)
            }
            if windowTitle.isEmpty || windowBounds == nil {
                var mainWinRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(appElement, kAXMainWindowAttribute as CFString, &mainWinRef) == .success,
                   let win = mainWinRef,
                   CFGetTypeID(win) == AXUIElementGetTypeID()
                {
                    let axWin = win as! AXUIElement
                    if resolvedAXWindow == nil {
                        resolvedAXWindow = axWin
                    }
                    if windowTitle.isEmpty {
                        windowTitle = copyStringAttribute(axWin, kAXTitleAttribute as CFString) ?? ""
                    }
                    if windowBounds == nil {
                        windowBounds = copyBounds(from: axWin)
                    }
                }
            }
            windowID = Self.resolveWindowID(
                forPID: pid,
                windowBounds: windowBounds,
                windowTitle: windowTitle
            )
            if let axWin = resolvedAXWindow {
                let tabInfo = Self.inspectTabSelection(
                    for: axWin,
                    bundleIdentifier: bundleID
                )
                selectedTabIndex = tabInfo.selectedTabIndex
                tabCount = tabInfo.tabCount
            }
        }

        guard let element = focusedElement else {
            let surroundingText: String
            if let axWin = resolvedAXWindow {
                surroundingText = Self.cachedOrExtractSurroundingWindowText(
                    from: axWin,
                    focusedElement: nil,
                    pid: frontApp?.processIdentifier ?? 0,
                    windowID: windowID,
                    windowTitle: windowTitle,
                    cursorBounds: nil,
                    windowBounds: windowBounds
                )
            } else {
                surroundingText = ""
            }
            let interfaceKind = CursorContext.inferInterfaceKind(
                bundleIdentifier: bundleID,
                windowTitle: windowTitle,
                elementRole: "",
                elementSubrole: "",
                placeholder: "",
                hasSurroundingContext: !surroundingText.isEmpty
            )
            return CursorContext(
                appName: appName,
                bundleIdentifier: bundleID,
                windowTitle: windowTitle,
                elementRole: "",
                isEditable: false,
                isTerminalOrAgentPrompt: CursorContext.inferIsTerminalOrAgentPrompt(
                    bundleIdentifier: bundleID,
                    windowTitle: windowTitle,
                    elementRole: "",
                    placeholder: ""
                ),
                windowBounds: windowBounds,
                windowID: windowID,
                selectedTabIndex: selectedTabIndex,
                tabCount: tabCount,
                surroundingText: surroundingText,
                interfaceKind: interfaceKind
            )
        }

        let role = copyStringAttribute(element, kAXRoleAttribute as CFString) ?? ""
        let subrole = copyStringAttribute(element, kAXSubroleAttribute as CFString) ?? ""
        let placeholder = copyStringAttribute(element, kAXPlaceholderValueAttribute as CFString)
            ?? copyStringAttribute(element, kAXDescriptionAttribute as CFString)
            ?? ""
        let selectedText = copyStringAttribute(element, kAXSelectedTextAttribute as CFString) ?? ""
        let precedingText = extractPrecedingText(from: element)
        let bounds = copyBounds(from: element)

        var selectedSettable: DarwinBoolean = false
        let canSetSelected = AXUIElementIsAttributeSettable(
            element,
            kAXSelectedTextAttribute as CFString,
            &selectedSettable
        ) == .success && selectedSettable.boolValue

        let editableRoles: Set<String> = ["AXTextField", "AXTextArea", "AXComboBox", "AXSearchField", "AXWebArea"]
        let isEditable = canSetSelected
            || editableRoles.contains(role)
            || CursorContext.terminalBundleIDs.contains(bundleID)

        let isTerminalOrAgent = CursorContext.inferIsTerminalOrAgentPrompt(
            bundleIdentifier: bundleID,
            windowTitle: windowTitle,
            elementRole: role,
            placeholder: placeholder
        )

        var surroundingText = ""
        if let axWin = resolvedAXWindow, precedingText.count < 400 {
            surroundingText = Self.cachedOrExtractSurroundingWindowText(
                from: axWin,
                focusedElement: element,
                pid: frontApp?.processIdentifier ?? 0,
                windowID: windowID,
                windowTitle: windowTitle,
                cursorBounds: bounds,
                windowBounds: windowBounds
            )
        }

        let interfaceKind = CursorContext.inferInterfaceKind(
            bundleIdentifier: bundleID,
            windowTitle: windowTitle,
            elementRole: role,
            elementSubrole: subrole,
            placeholder: placeholder,
            hasSurroundingContext: !surroundingText.isEmpty
        )

        return CursorContext(
            appName: appName,
            bundleIdentifier: bundleID,
            windowTitle: windowTitle,
            elementRole: role,
            elementSubrole: subrole,
            placeholder: placeholder,
            selectedText: selectedText,
            precedingText: precedingText,
            isEditable: isEditable,
            isTerminalOrAgentPrompt: isTerminalOrAgent,
            elementBounds: bounds,
            windowBounds: windowBounds,
            windowID: windowID,
            selectedTabIndex: selectedTabIndex,
            tabCount: tabCount,
            surroundingText: surroundingText,
            interfaceKind: interfaceKind
        )
    }

    /// Resolves the immutable macOS CoreGraphics window number (`CGWindowID`) for the focused window
    /// of `pid` using public `CGWindowListCopyWindowInfo` (ordered front-to-back by WindowServer).
    internal static func resolveWindowID(
        forPID pid: pid_t,
        windowBounds: CodableRect?,
        windowTitle: String
    ) -> Int? {
        guard let infoList = CGWindowListCopyWindowInfo(
            [.optionOnScreenOnly, .excludeDesktopElements],
            kCGNullWindowID
        ) as? [[String: Any]] else {
            return nil
        }

        var candidates: [(id: Int, bounds: CGRect?, title: String)] = []
        for info in infoList {
            guard let ownerPID = info[kCGWindowOwnerPID as String] as? pid_t,
                  ownerPID == pid,
                  let layer = info[kCGWindowLayer as String] as? Int, layer == 0,
                  let windowNum = info[kCGWindowNumber as String] as? Int
            else {
                continue
            }
            let title = (info[kCGWindowName as String] as? String) ?? ""
            var rect: CGRect?
            if let bDict = info[kCGWindowBounds as String] as? [String: Any] {
                rect = CGRect(dictionaryRepresentation: bDict as CFDictionary)
            }
            candidates.append((id: windowNum, bounds: rect, title: title))
        }
        guard !candidates.isEmpty else { return nil }

        if let wb = windowBounds {
            let boundsMatches = candidates.filter { c in
                guard let r = c.bounds else { return false }
                return abs(Double(r.origin.x) - wb.x) <= 4.0
                    && abs(Double(r.origin.y) - wb.y) <= 4.0
                    && abs(Double(r.size.width) - wb.width) <= 4.0
                    && abs(Double(r.size.height) - wb.height) <= 4.0
            }
            if !windowTitle.isEmpty,
               let exact = boundsMatches.first(where: { $0.title == windowTitle })
            {
                return exact.id
            }
            // Front-to-back WindowServer z-order: first bounds match is the focused frontmost window,
            // remaining rock-solid even if the window title mutates mid-inspection.
            if let firstBounds = boundsMatches.first {
                return firstBounds.id
            }
        }

        if !windowTitle.isEmpty,
           let exactTitle = candidates.first(where: { $0.title == windowTitle })
        {
            return exactTitle.id
        }

        return candidates.first?.id
    }

    /// Inspects the active tab slot (`selectedTabIndex` 1-based and `tabCount`) for `axWin` via public
    /// Accessibility `AXTabGroup` attributes so in-place title/subprocess changes inside the same tab
    /// never masquerade as a tab switch, while real tab switches and `Cmd+T` new tabs are detected immediately.
    internal static func inspectTabSelection(
        for axWin: AXUIElement,
        bundleIdentifier: String
    ) -> (selectedTabIndex: Int?, tabCount: Int?) {
        if let tabGroup = findTabGroup(in: axWin, maxDepth: 3) {
            let tabs = extractTabs(from: tabGroup)
            if !tabs.isEmpty {
                for (idx, tab) in tabs.enumerated() {
                    if isTabElementSelected(tab) {
                        return (selectedTabIndex: idx + 1, tabCount: tabs.count)
                    }
                }
                return (selectedTabIndex: nil, tabCount: tabs.count)
            }
        }

        // Native macOS Terminal.app omits AXTabGroup when a window has a single tab (tab bar hidden)
        // and creates AXTabGroup with >= 2 tabs as soon as a second tab is opened.
        if bundleIdentifier == "com.apple.Terminal" {
            return (selectedTabIndex: 1, tabCount: 1)
        }
        return (selectedTabIndex: nil, tabCount: nil)
    }

    private static func findTabGroup(in element: AXUIElement, maxDepth: Int) -> AXUIElement? {
        guard maxDepth > 0 else { return nil }
        var childrenRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXChildrenAttribute as CFString, &childrenRef) == .success,
              let children = childrenRef as? [AXUIElement]
        else {
            return nil
        }

        let skipDescendRoles: Set<String> = ["AXScrollArea", "AXTextArea", "AXWebArea", "AXTable", "AXOutline"]
        for child in children {
            let role = copyStringAttribute(child, kAXRoleAttribute as CFString) ?? ""
            if role == (kAXTabGroupRole as String) {
                return child
            }
        }
        guard maxDepth > 1 else { return nil }
        for child in children {
            let role = copyStringAttribute(child, kAXRoleAttribute as CFString) ?? ""
            if skipDescendRoles.contains(role) { continue }
            if let found = findTabGroup(in: child, maxDepth: maxDepth - 1) {
                return found
            }
        }
        return nil
    }

    private static func extractTabs(from tabGroup: AXUIElement) -> [AXUIElement] {
        var tabsRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(tabGroup, kAXTabsAttribute as CFString, &tabsRef) == .success,
           let tabs = tabsRef as? [AXUIElement],
           !tabs.isEmpty
        {
            return tabs
        }
        var childrenRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(tabGroup, kAXChildrenAttribute as CFString, &childrenRef) == .success,
           let children = childrenRef as? [AXUIElement]
        {
            return children.filter { child in
                let role = copyStringAttribute(child, kAXRoleAttribute as CFString) ?? ""
                return role == (kAXRadioButtonRole as String) || role == "AXTab"
            }
        }
        return []
    }

    private static func isTabElementSelected(_ tab: AXUIElement) -> Bool {
        var valRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(tab, kAXValueAttribute as CFString, &valRef) == .success {
            if let num = valRef as? NSNumber, num.boolValue {
                return true
            }
            if let boolVal = valRef as? Bool, boolVal {
                return true
            }
        }
        var selRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(tab, kAXSelectedAttribute as CFString, &selRef) == .success {
            if let num = selRef as? NSNumber, num.boolValue {
                return true
            }
            if let boolVal = selRef as? Bool, boolVal {
                return true
            }
        }
        return false
    }

    private static func copyStringAttribute(_ element: AXUIElement, _ attribute: CFString) -> String? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute, &value) == .success else { return nil }
        return value as? String
    }

    private static func extractPrecedingText(from element: AXUIElement) -> String {
        // Pull up to ~1,600 characters (~200-250 words) before the cursor from the focused app/terminal
        // so ASR contextual biasing gets rich live prose without reading giant full-document buffers.
        let maxWindowChars = 1_600
        guard let fullValue = copyStringAttribute(element, kAXValueAttribute as CFString), !fullValue.isEmpty else {
            return ""
        }
        var rangeRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(element, kAXSelectedTextRangeAttribute as CFString, &rangeRef) == .success,
           let axVal = rangeRef,
           CFGetTypeID(axVal) == AXValueGetTypeID()
        {
            var cfRange = CFRange(location: 0, length: 0)
            if AXValueGetValue(axVal as! AXValue, .cfRange, &cfRange), cfRange.location >= 0 {
                let utf16 = fullValue.utf16
                let endOffset = min(cfRange.location, utf16.count)
                let startOffset = max(0, endOffset - maxWindowChars)
                if let startIdx = utf16.index(utf16.startIndex, offsetBy: startOffset, limitedBy: utf16.endIndex),
                   let endIdx = utf16.index(utf16.startIndex, offsetBy: endOffset, limitedBy: utf16.endIndex),
                   let strStart = String.Index(startIdx, within: fullValue),
                   let strEnd = String.Index(endIdx, within: fullValue)
                {
                    return String(fullValue[strStart..<strEnd])
                }
            }
        }
        return String(fullValue.suffix(maxWindowChars))
    }

    private static func copyBounds(from element: AXUIElement) -> CodableRect? {
        var posRef: CFTypeRef?
        var sizeRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXPositionAttribute as CFString, &posRef) == .success,
              AXUIElementCopyAttributeValue(element, kAXSizeAttribute as CFString, &sizeRef) == .success,
              let posVal = posRef, CFGetTypeID(posVal) == AXValueGetTypeID(),
              let sizeVal = sizeRef, CFGetTypeID(sizeVal) == AXValueGetTypeID()
        else {
            return nil
        }
        var point = CGPoint.zero
        var size = CGSize.zero
        guard AXValueGetValue(posVal as! AXValue, .cgPoint, &point),
              AXValueGetValue(sizeVal as! AXValue, .cgSize, &size)
        else {
            return nil
        }
        return CodableRect(x: point.x, y: point.y, width: size.width, height: size.height)
    }

    @MainActor
    private static var lastSurroundingCache: (key: String, text: String, capturedAt: CFAbsoluteTime)?

    @MainActor
    private static func cachedOrExtractSurroundingWindowText(
        from axWindow: AXUIElement,
        focusedElement: AXUIElement?,
        pid: pid_t,
        windowID: Int?,
        windowTitle: String,
        cursorBounds: CodableRect?,
        windowBounds: CodableRect?
    ) -> String {
        let key = "\(pid)|\(windowID.map(String.init) ?? "-")|\(windowTitle)"
        let now = CFAbsoluteTimeGetCurrent()
        if let cached = lastSurroundingCache, cached.key == key, (now - cached.capturedAt) < 3.0 {
            return cached.text
        }
        let extracted = extractSurroundingWindowText(
            from: axWindow,
            focusedElement: focusedElement,
            cursorBounds: cursorBounds,
            windowBounds: windowBounds
        )
        lastSurroundingCache = (key: key, text: extracted, capturedAt: now)
        return extracted
    }

    /// Bounded breadth-first Accessibility walk extracting visible surrounding prose from the
    /// focused window in any macOS app (chats, browsers, IDEs, Mail, Notes, Electron) without
    /// per-app scripts or stalling the main actor.
    public static func extractSurroundingWindowText(
        from axWindow: AXUIElement,
        focusedElement: AXUIElement?,
        cursorBounds: CodableRect?,
        windowBounds: CodableRect?,
        maxNodes: Int = 80,
        maxCharacters: Int = 900,
        maxElapsedSeconds: TimeInterval = 0.015
    ) -> String {
        let nodeLimit = max(1, maxNodes)
        let deadline = CFAbsoluteTimeGetCurrent() + max(0.001, maxElapsedSeconds)
        let skipRoles: Set<String> = [
            "AXMenuBar", "AXMenu", "AXMenuItem", "AXToolbar", "AXScrollBar",
            "AXTabGroup", "AXBusyIndicator", "AXImage", "AXSplitter", "AXGrowArea",
        ]
        let textRoles: Set<String> = [
            "AXStaticText", "AXTextArea", "AXHeading", "AXLink", "AXCell",
        ]

        var queue: [(element: AXUIElement, depth: Int)] = [(axWindow, 0)]
        var head = 0
        var visited = 0
        var snippets: [SurroundingTextSnippet] = []

        while head < queue.count, visited < nodeLimit, CFAbsoluteTimeGetCurrent() < deadline {
            let (elem, depth) = queue[head]
            head += 1
            visited += 1

            if let focused = focusedElement, CFEqual(elem, focused) {
                continue
            }

            let role = copyStringAttribute(elem, kAXRoleAttribute as CFString) ?? ""
            if skipRoles.contains(role) {
                continue
            }

            if textRoles.contains(role) {
                let rawText = copyStringAttribute(elem, kAXValueAttribute as CFString)
                    ?? copyStringAttribute(elem, kAXTitleAttribute as CFString)
                    ?? copyStringAttribute(elem, kAXDescriptionAttribute as CFString)
                    ?? ""
                let trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.count >= 2 {
                    snippets.append(
                        SurroundingTextSnippet(
                            text: trimmed,
                            role: role,
                            bounds: copyBounds(from: elem)
                        )
                    )
                }
            } else if role == "AXGroup" {
                let direct = copyStringAttribute(elem, kAXValueAttribute as CFString)
                    ?? copyStringAttribute(elem, kAXDescriptionAttribute as CFString)
                    ?? ""
                let trimmed = direct.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.count >= 12 {
                    snippets.append(
                        SurroundingTextSnippet(
                            text: trimmed,
                            role: role,
                            bounds: copyBounds(from: elem)
                        )
                    )
                }
            }

            if depth < 12,
               visited + (queue.count - head) < nodeLimit * 2
            {
                var childrenRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(elem, kAXChildrenAttribute as CFString, &childrenRef) == .success,
                   let children = childrenRef as? [AXUIElement]
                {
                    for child in children.prefix(40) {
                        queue.append((child, depth + 1))
                    }
                }
            }
        }

        return SurroundingWindowContextRanker.assemble(
            snippets: snippets,
            cursorBounds: cursorBounds,
            windowBounds: windowBounds,
            maxCharacters: maxCharacters
        )
    }
}
