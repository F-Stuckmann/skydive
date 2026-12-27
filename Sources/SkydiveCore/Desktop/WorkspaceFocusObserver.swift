import AppKit
import ApplicationServices
import Foundation

/// Reason why macOS desktop focus / active context changed.
public enum FocusChangeTrigger: String, Codable, Sendable, Equatable {
    case appActivated = "app_activated"
    case activeSpaceChanged = "active_space_changed"
    case focusedWindowChanged = "focused_window_changed"
    case windowTitleChanged = "window_title_changed"
    case focusedElementChanged = "focused_element_changed"
    case periodicSync = "periodic_sync"
    case manualRefresh = "manual_refresh"
}

/// Event emitted whenever the user switches apps, windows, terminal tabs, panes, or Spaces.
public struct FocusChangeEvent: Sendable, Equatable {
    public let trigger: FocusChangeTrigger
    public let processIdentifier: pid_t?
    public let bundleIdentifier: String?
    public let appName: String?
    public let timestamp: Date

    public init(
        trigger: FocusChangeTrigger,
        processIdentifier: pid_t? = nil,
        bundleIdentifier: String? = nil,
        appName: String? = nil,
        timestamp: Date = Date()
    ) {
        self.trigger = trigger
        self.processIdentifier = processIdentifier
        self.bundleIdentifier = bundleIdentifier
        self.appName = appName
        self.timestamp = timestamp
    }
}

/// Canonical abstraction for observing live macOS application, window, and tab focus transitions.
@MainActor
public protocol WorkspaceFocusObserver: AnyObject {
    func startObserving(onFocusChange: @escaping @MainActor (FocusChangeEvent) -> Void)
    func stopObserving()
}

/// Live macOS focus observer combining:
/// 1. `NSWorkspace.didActivateApplicationNotification` (instant app switch detection)
/// 2. `NSWorkspace.activeSpaceDidChangeNotification` (macOS Spaces / full-screen terminal switches)
/// 3. Per-PID `AXObserver` (`kAXFocusedWindowChangedNotification`, `kAXMainWindowChangedNotification`,
///    `kAXTitleChangedNotification` on both app & focused window, `kAXFocusedUIElementChangedNotification`)
///    for instant same-app window switches, Terminal/IDE tab switches, and `cd` title updates
/// 4. Lightweight (<0.3 ms) periodic fallback check so GPU/Metal terminals that omit AX title notifications
///    (e.g. Ghostty/WezTerm/Alacritty/Warp) and newly-granted Accessibility trust still sync automatically.
///
/// Automatically ignores Skydive's own bundle identifier so opening the Menu Bar or HUD never clobbers
/// the user's active terminal/editor context.
@MainActor
public final class MacOSWorkspaceFocusObserver: WorkspaceFocusObserver {
    private let ignoredBundleIdentifiers: Set<String>
    private let fallbackPollInterval: TimeInterval

    private var onFocusChange: (@MainActor (FocusChangeEvent) -> Void)?
    private var appActivationToken: NSObjectProtocol?
    private var spaceChangeToken: NSObjectProtocol?
    private var fallbackTimer: Timer?

    private var axObserver: AXObserver?
    private var observedPID: pid_t?
    private var observedWindowElement: AXUIElement?
    private var lastObservedSignature: String?

    public init(
        ignoredBundleIdentifiers: Set<String> = MacOSWorkspaceFocusObserver.defaultIgnoredBundleIDs(),
        fallbackPollInterval: TimeInterval = 0.75
    ) {
        self.ignoredBundleIdentifiers = ignoredBundleIdentifiers
        self.fallbackPollInterval = max(0.25, fallbackPollInterval)
    }

    public static func defaultIgnoredBundleIDs() -> Set<String> {
        var ids: Set<String> = ["com.skydive.macos", "com.skydive.app", "com.skydive.mac"]
        if let mainID = Bundle.main.bundleIdentifier, !mainID.isEmpty {
            ids.insert(mainID)
        }
        return ids
    }

    public func startObserving(onFocusChange: @escaping @MainActor (FocusChangeEvent) -> Void) {
        stopObserving()
        self.onFocusChange = onFocusChange

        let center = NSWorkspace.shared.notificationCenter
        appActivationToken = center.addObserver(
            forName: NSWorkspace.didActivateApplicationNotification,
            object: nil,
            queue: .main
        ) { [weak self] notification in
            let app = notification.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication
            let pid = app?.processIdentifier
            let bundleID = app?.bundleIdentifier
            let appName = app?.localizedName
            Task { @MainActor [weak self] in
                self?.handleAppActivated(pid: pid, bundleID: bundleID, appName: appName)
            }
        }

        spaceChangeToken = center.addObserver(
            forName: NSWorkspace.activeSpaceDidChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.handleSpaceChanged()
            }
        }

        // Attach immediately to whichever non-self app is currently frontmost.
        if let frontApp = NSWorkspace.shared.frontmostApplication,
           !shouldIgnore(bundleID: frontApp.bundleIdentifier)
        {
            attachAXObserverIfTrusted(for: frontApp.processIdentifier)
            lastObservedSignature = captureLightweightSignature(for: frontApp)
        }

        fallbackTimer = Timer.scheduledTimer(withTimeInterval: fallbackPollInterval, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.performLightweightSyncCheck()
            }
        }
    }

    public func stopObserving() {
        fallbackTimer?.invalidate()
        fallbackTimer = nil

        let center = NSWorkspace.shared.notificationCenter
        if let token = appActivationToken {
            center.removeObserver(token)
            appActivationToken = nil
        }
        if let token = spaceChangeToken {
            center.removeObserver(token)
            spaceChangeToken = nil
        }

        detachAXObserver()
        lastObservedSignature = nil
        onFocusChange = nil
    }

    deinit {
        // Timer and NSWorkspace observers are torn down in stopObserving(); AXObserver is CF-managed.
    }

    private func shouldIgnore(bundleID: String?) -> Bool {
        guard let bundleID, !bundleID.isEmpty else { return false }
        return ignoredBundleIdentifiers.contains(bundleID)
    }

    private func handleAppActivated(pid: pid_t?, bundleID: String?, appName: String?) {
        guard !shouldIgnore(bundleID: bundleID) else { return }
        if let pid {
            attachAXObserverIfTrusted(for: pid)
        }
        if let frontApp = NSWorkspace.shared.frontmostApplication,
           !shouldIgnore(bundleID: frontApp.bundleIdentifier)
        {
            lastObservedSignature = captureLightweightSignature(for: frontApp)
        }
        onFocusChange?(
            FocusChangeEvent(
                trigger: .appActivated,
                processIdentifier: pid,
                bundleIdentifier: bundleID,
                appName: appName
            )
        )
    }

    private func handleSpaceChanged() {
        let frontApp = NSWorkspace.shared.frontmostApplication
        guard !shouldIgnore(bundleID: frontApp?.bundleIdentifier) else { return }
        if let pid = frontApp?.processIdentifier {
            attachAXObserverIfTrusted(for: pid)
        }
        if let frontApp {
            lastObservedSignature = captureLightweightSignature(for: frontApp)
        }
        onFocusChange?(
            FocusChangeEvent(
                trigger: .activeSpaceChanged,
                processIdentifier: frontApp?.processIdentifier,
                bundleIdentifier: frontApp?.bundleIdentifier,
                appName: frontApp?.localizedName
            )
        )
    }

    private func performLightweightSyncCheck() {
        guard let frontApp = NSWorkspace.shared.frontmostApplication,
              !shouldIgnore(bundleID: frontApp.bundleIdentifier)
        else {
            return
        }

        // If Accessibility permission was just granted or observer detached, re-attach automatically.
        if observedPID != frontApp.processIdentifier || (axObserver == nil && AXIsProcessTrusted()) {
            attachAXObserverIfTrusted(for: frontApp.processIdentifier)
        }

        let currentSig = captureLightweightSignature(for: frontApp)
        if currentSig != lastObservedSignature {
            lastObservedSignature = currentSig
            reattachFocusedWindowTitleNotification(for: frontApp.processIdentifier)
            onFocusChange?(
                FocusChangeEvent(
                    trigger: .periodicSync,
                    processIdentifier: frontApp.processIdentifier,
                    bundleIdentifier: frontApp.bundleIdentifier,
                    appName: frontApp.localizedName
                )
            )
        }
    }

    private func captureLightweightSignature(for app: NSRunningApplication) -> String {
        let pid = app.processIdentifier
        let bundle = app.bundleIdentifier ?? ""
        guard AXIsProcessTrusted() else {
            return "\(pid)|\(bundle)||"
        }
        let appElement = AXUIElementCreateApplication(pid)
        guard let axWin = focusedWindowElement(for: appElement) else {
            return "\(pid)|\(bundle)||"
        }
        var titleRef: CFTypeRef?
        let rawTitle = (AXUIElementCopyAttributeValue(axWin, kAXTitleAttribute as CFString, &titleRef) == .success)
            ? (titleRef as? String ?? "") : ""
        let isTerminal = CursorContext.inferIsTerminalOrAgentPrompt(
            bundleIdentifier: bundle,
            windowTitle: rawTitle,
            elementRole: "",
            placeholder: ""
        )
        let normalizedTitle = FocusTargetIdentity.normalizeWindowTitle(rawTitle, isTerminal: isTerminal)
        let bounds = windowBoundsRect(for: axWin)
        let windowID = AXCursorInspector.resolveWindowID(
            forPID: pid,
            windowBounds: bounds,
            windowTitle: rawTitle
        )
        let tabInfo = AXCursorInspector.inspectTabSelection(
            for: axWin,
            bundleIdentifier: bundle
        )
        if let windowID, let tabIdx = tabInfo.selectedTabIndex, let tabCount = tabInfo.tabCount {
            // Canonical OS window + tab slot + normalized title: ignores volatile Terminal subprocess
            // chains ("— agy ▸ Python"), CLI spinners, and window resize/drag jitter.
            return "\(pid)|\(bundle)|win:\(windowID)|tab:\(tabIdx)/\(tabCount)|\(normalizedTitle)"
        }
        if let windowID {
            return "\(pid)|\(bundle)|win:\(windowID)|\(normalizedTitle)"
        }
        let boundsSig = bounds.map {
            "\(Int($0.x.rounded())),\(Int($0.y.rounded())),\(Int($0.width.rounded()))x\(Int($0.height.rounded()))"
        } ?? ""
        return "\(pid)|\(bundle)|\(normalizedTitle)|\(boundsSig)"
    }

    private func windowBoundsRect(for axWin: AXUIElement) -> CodableRect? {
        var posRef: CFTypeRef?
        var sizeRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(axWin, kAXPositionAttribute as CFString, &posRef) == .success,
              AXUIElementCopyAttributeValue(axWin, kAXSizeAttribute as CFString, &sizeRef) == .success,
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

    private func focusedWindowElement(for appElement: AXUIElement) -> AXUIElement? {
        var winRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(appElement, kAXFocusedWindowAttribute as CFString, &winRef) == .success,
           let win = winRef,
           CFGetTypeID(win) == AXUIElementGetTypeID()
        {
            return (win as! AXUIElement)
        }
        if AXUIElementCopyAttributeValue(appElement, kAXMainWindowAttribute as CFString, &winRef) == .success,
           let win = winRef,
           CFGetTypeID(win) == AXUIElementGetTypeID()
        {
            return (win as! AXUIElement)
        }
        return nil
    }

    private func focusedWindowTitle(for appElement: AXUIElement) -> String? {
        guard let axWin = focusedWindowElement(for: appElement) else { return nil }
        var titleRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(axWin, kAXTitleAttribute as CFString, &titleRef) == .success else {
            return nil
        }
        return titleRef as? String
    }

    // MARK: - AXObserver Management

    private func attachAXObserverIfTrusted(for pid: pid_t) {
        guard AXIsProcessTrusted() else {
            detachAXObserver()
            return
        }
        if observedPID == pid, axObserver != nil {
            reattachFocusedWindowTitleNotification(for: pid)
            return
        }

        detachAXObserver()

        var createdObserver: AXObserver?
        let refcon = Unmanaged.passUnretained(self).toOpaque()
        let callback: AXObserverCallback = { _, _, notification, refcon in
            guard let refcon else { return }
            let observer = Unmanaged<MacOSWorkspaceFocusObserver>.fromOpaque(refcon).takeUnretainedValue()
            let notifName = notification as String
            Task { @MainActor [weak observer] in
                observer?.handleAXNotification(notifName)
            }
        }

        guard AXObserverCreate(pid, callback, &createdObserver) == .success,
              let observer = createdObserver
        else {
            return
        }

        let appElement = AXUIElementCreateApplication(pid)
        let appNotifications: [String] = [
            kAXFocusedWindowChangedNotification,
            kAXMainWindowChangedNotification,
            kAXTitleChangedNotification,
            kAXFocusedUIElementChangedNotification,
        ]
        for notif in appNotifications {
            AXObserverAddNotification(observer, appElement, notif as CFString, refcon)
        }

        CFRunLoopAddSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(observer), .defaultMode)
        self.axObserver = observer
        self.observedPID = pid
        reattachFocusedWindowTitleNotification(for: pid)
    }

    private func reattachFocusedWindowTitleNotification(for pid: pid_t) {
        guard let observer = axObserver else { return }
        if let oldWin = observedWindowElement {
            AXObserverRemoveNotification(observer, oldWin, kAXTitleChangedNotification as CFString)
            observedWindowElement = nil
        }
        let appElement = AXUIElementCreateApplication(pid)
        guard let newWin = focusedWindowElement(for: appElement) else { return }
        let refcon = Unmanaged.passUnretained(self).toOpaque()
        AXObserverAddNotification(observer, newWin, kAXTitleChangedNotification as CFString, refcon)
        observedWindowElement = newWin
    }

    private func detachAXObserver() {
        if let observer = axObserver {
            if let oldWin = observedWindowElement {
                AXObserverRemoveNotification(observer, oldWin, kAXTitleChangedNotification as CFString)
                observedWindowElement = nil
            }
            CFRunLoopRemoveSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(observer), .defaultMode)
            axObserver = nil
        }
        observedPID = nil
    }

    private func handleAXNotification(_ notificationName: String) {
        let frontApp = NSWorkspace.shared.frontmostApplication
        guard !shouldIgnore(bundleID: frontApp?.bundleIdentifier) else { return }

        if let pid = frontApp?.processIdentifier,
           notificationName == kAXFocusedWindowChangedNotification
            || notificationName == kAXMainWindowChangedNotification
        {
            reattachFocusedWindowTitleNotification(for: pid)
        }

        let previousSig = lastObservedSignature
        let currentSig = frontApp.map { captureLightweightSignature(for: $0) }
        lastObservedSignature = currentSig

        // Suppress pure volatile title churn (e.g. Terminal.app subprocess suffixes "— agy ▸ Python",
        // CLI spinners, or grid geometry changes) when window, tab, and normalized title are unchanged.
        if notificationName == kAXTitleChangedNotification,
           let previousSig,
           let currentSig,
           previousSig == currentSig
        {
            return
        }

        let trigger: FocusChangeTrigger
        switch notificationName {
        case kAXFocusedWindowChangedNotification, kAXMainWindowChangedNotification:
            trigger = .focusedWindowChanged
        case kAXTitleChangedNotification:
            trigger = .windowTitleChanged
        case kAXFocusedUIElementChangedNotification:
            trigger = .focusedElementChanged
        default:
            trigger = .focusedWindowChanged
        }

        onFocusChange?(
            FocusChangeEvent(
                trigger: trigger,
                processIdentifier: frontApp?.processIdentifier,
                bundleIdentifier: frontApp?.bundleIdentifier,
                appName: frontApp?.localizedName
            )
        )
    }
}
