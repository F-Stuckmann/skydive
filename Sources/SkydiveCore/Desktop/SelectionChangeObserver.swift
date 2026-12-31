import AppKit
import ApplicationServices
import CoreGraphics
import Foundation

/// Reason why a live text-selection change event was emitted during Auto-Read Selection Mode.
public enum SelectionChangeTrigger: String, Codable, Sendable, Equatable {
    case mouseDrag = "mouse_drag"
    case mouseMultiClick = "mouse_multi_click"
    case accessibilitySelectionChanged = "ax_selection_changed"
}

/// Event emitted whenever the user highlights text while Auto-Read Selection Mode is armed.
public struct SelectionChangeEvent: Sendable, Equatable {
    public let trigger: SelectionChangeTrigger
    /// True for explicit mouse selection gestures (drag / double-click / triple-click).
    /// False for `kAXSelectedTextChangedNotification` so caret moves or typing never touch the clipboard.
    public let allowPasteboardFallback: Bool
    public let timestamp: Date

    public init(
        trigger: SelectionChangeTrigger,
        allowPasteboardFallback: Bool,
        timestamp: Date = Date()
    ) {
        self.trigger = trigger
        self.allowPasteboardFallback = allowPasteboardFallback
        self.timestamp = timestamp
    }
}

/// Pure, deterministic classifier distinguishing intentional text-selection gestures
/// (drag ≥ `minimumDragDistance` or multi-click) from plain single clicks and micro-jitter.
public struct SelectionGestureClassifier: Sendable {
    public let minimumDragDistance: Double
    public private(set) var isMouseDown: Bool = false

    private var mouseDownPoint: CGPoint?
    private var didExceedDragThreshold: Bool = false

    public init(minimumDragDistance: Double = 6.0) {
        self.minimumDragDistance = max(0.0, minimumDragDistance)
    }

    public mutating func handleMouseDown(at point: CGPoint) {
        isMouseDown = true
        mouseDownPoint = point
        didExceedDragThreshold = false
    }

    public mutating func handleMouseDragged(to point: CGPoint) {
        guard isMouseDown, let start = mouseDownPoint else { return }
        if hypot(Double(point.x - start.x), Double(point.y - start.y)) >= minimumDragDistance {
            didExceedDragThreshold = true
        }
    }

    public mutating func handleMouseUp(at point: CGPoint, clickCount: Int) -> SelectionChangeTrigger? {
        var dragged = didExceedDragThreshold
        if let start = mouseDownPoint,
           hypot(Double(point.x - start.x), Double(point.y - start.y)) >= minimumDragDistance
        {
            dragged = true
        }
        isMouseDown = false
        mouseDownPoint = nil
        didExceedDragThreshold = false

        if dragged {
            return .mouseDrag
        }
        if clickCount >= 2 {
            return .mouseMultiClick
        }
        return nil
    }

    public mutating func reset() {
        isMouseDown = false
        mouseDownPoint = nil
        didExceedDragThreshold = false
    }
}

/// Canonical abstraction for observing live text-selection gestures while Auto-Read Selection Mode is active.
@MainActor
public protocol SelectionChangeObserver: AnyObject {
    func startObserving(onSelectionChange: @escaping @MainActor (SelectionChangeEvent) -> Void)
    func stopObserving()
}

private final class LockedObserverGeneration: @unchecked Sendable {
    private let lock = NSLock()
    private var value: UInt64 = 0

    func get() -> UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return value
    }

    func increment() -> UInt64 {
        lock.lock()
        value &+= 1
        let next = value
        lock.unlock()
        return next
    }
}

/// Live macOS selection observer combining:
/// 1. Global mouse gesture monitoring (`leftMouseDown` -> `leftMouseDragged` -> `leftMouseUp`)
///    for drag-selects and double/triple-clicks (allowing non-destructive clipboard fallback).
/// 2. Per-PID `AXObserver` (`kAXSelectedTextChangedNotification`) for keyboard selections
///    (`Shift+Arrow`, `Cmd+A`) strictly restricted to AX tiers (never touching the clipboard).
///
/// Automatically ignores Skydive's own bundle ID and stops all monitors when Auto-Read Mode turns off.
@MainActor
public final class MacOSSelectionChangeObserver: SelectionChangeObserver {
    private let ignoredBundleIdentifiers: Set<String>
    private let mouseDragDebounceNanoseconds: UInt64
    private let mouseMultiClickDebounceNanoseconds: UInt64
    private let axSelectionDebounceNanoseconds: UInt64

    private var onSelectionChange: (@MainActor (SelectionChangeEvent) -> Void)?
    private var classifier = SelectionGestureClassifier()
    private var mouseMonitor: Any?
    private var appActivationToken: NSObjectProtocol?
    private var axObserver: AXObserver?
    private var observedPID: pid_t?
    private var debounceTask: Task<Void, Never>?
    private var pendingDebounceIsMouse: Bool = false
    private let observationGeneration = LockedObserverGeneration()

    public init(
        ignoredBundleIdentifiers: Set<String> = MacOSWorkspaceFocusObserver.defaultIgnoredBundleIDs(),
        mouseDragDebounceNanoseconds: UInt64 = 120_000_000,
        mouseMultiClickDebounceNanoseconds: UInt64 = 280_000_000,
        axSelectionDebounceNanoseconds: UInt64 = 320_000_000
    ) {
        self.ignoredBundleIdentifiers = ignoredBundleIdentifiers
        self.mouseDragDebounceNanoseconds = mouseDragDebounceNanoseconds
        self.mouseMultiClickDebounceNanoseconds = mouseMultiClickDebounceNanoseconds
        self.axSelectionDebounceNanoseconds = axSelectionDebounceNanoseconds
    }

    public func startObserving(onSelectionChange: @escaping @MainActor (SelectionChangeEvent) -> Void) {
        stopObserving()
        let gen = observationGeneration.increment()
        self.onSelectionChange = onSelectionChange

        mouseMonitor = NSEvent.addGlobalMonitorForEvents(
            matching: [.leftMouseDown, .leftMouseDragged, .leftMouseUp]
        ) { [weak self] event in
            let type = event.type
            let point = event.locationInWindow
            let clickCount = event.clickCount
            Task { @MainActor [weak self] in
                guard let self, self.observationGeneration.get() == gen else { return }
                self.handleMouseEvent(type: type, point: point, clickCount: clickCount)
            }
        }

        let center = NSWorkspace.shared.notificationCenter
        appActivationToken = center.addObserver(
            forName: NSWorkspace.didActivateApplicationNotification,
            object: nil,
            queue: .main
        ) { [weak self] notification in
            let app = notification.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication
            let pid = app?.processIdentifier
            let bundleID = app?.bundleIdentifier
            Task { @MainActor [weak self] in
                guard let self, self.observationGeneration.get() == gen else { return }
                self.handleAppActivated(pid: pid, bundleID: bundleID)
            }
        }

        if let frontApp = NSWorkspace.shared.frontmostApplication,
           !shouldIgnore(bundleID: frontApp.bundleIdentifier)
        {
            attachAXObserverIfTrusted(for: frontApp.processIdentifier)
        }
    }

    public func stopObserving() {
        _ = observationGeneration.increment()
        cancelPendingDebounce()

        if let monitor = mouseMonitor {
            NSEvent.removeMonitor(monitor)
            mouseMonitor = nil
        }

        if let token = appActivationToken {
            NSWorkspace.shared.notificationCenter.removeObserver(token)
            appActivationToken = nil
        }

        detachAXObserver()
        classifier.reset()
        onSelectionChange = nil
    }

    private func shouldIgnore(bundleID: String?) -> Bool {
        guard let bundleID, !bundleID.isEmpty else { return false }
        return ignoredBundleIdentifiers.contains(bundleID)
    }

    private func cancelPendingDebounce() {
        debounceTask?.cancel()
        debounceTask = nil
        pendingDebounceIsMouse = false
    }

    private func scheduleEvent(
        trigger: SelectionChangeTrigger,
        allowPasteboardFallback: Bool,
        debounceNanoseconds: UInt64,
        isMouse: Bool
    ) {
        cancelPendingDebounce()
        pendingDebounceIsMouse = isMouse
        debounceTask = Task { @MainActor [weak self] in
            if debounceNanoseconds > 0 {
                do {
                    try await Task.sleep(nanoseconds: debounceNanoseconds)
                } catch {
                    return
                }
            }
            guard !Task.isCancelled, let self else { return }
            self.debounceTask = nil
            self.pendingDebounceIsMouse = false
            self.onSelectionChange?(
                SelectionChangeEvent(
                    trigger: trigger,
                    allowPasteboardFallback: allowPasteboardFallback
                )
            )
        }
    }

    private func handleMouseEvent(type: NSEvent.EventType, point: CGPoint, clickCount: Int) {
        guard onSelectionChange != nil else { return }
        let frontBundle = NSWorkspace.shared.frontmostApplication?.bundleIdentifier
        guard !shouldIgnore(bundleID: frontBundle) else {
            classifier.reset()
            return
        }

        switch type {
        case .leftMouseDown:
            cancelPendingDebounce()
            classifier.handleMouseDown(at: point)
        case .leftMouseDragged:
            classifier.handleMouseDragged(to: point)
        case .leftMouseUp:
            guard let trigger = classifier.handleMouseUp(at: point, clickCount: clickCount) else {
                return
            }
            let delay = (trigger == .mouseMultiClick)
                ? mouseMultiClickDebounceNanoseconds
                : mouseDragDebounceNanoseconds
            scheduleEvent(
                trigger: trigger,
                allowPasteboardFallback: true,
                debounceNanoseconds: delay,
                isMouse: true
            )
        default:
            break
        }
    }

    private func handleAppActivated(pid: pid_t?, bundleID: String?) {
        guard onSelectionChange != nil else { return }
        guard !shouldIgnore(bundleID: bundleID), let pid else {
            return
        }
        attachAXObserverIfTrusted(for: pid)
    }

    private func attachAXObserverIfTrusted(for pid: pid_t) {
        guard AXIsProcessTrusted() else {
            detachAXObserver()
            return
        }
        if observedPID == pid, axObserver != nil {
            return
        }

        detachAXObserver()

        var createdObserver: AXObserver?
        let refcon = Unmanaged.passUnretained(self).toOpaque()
        let callback: AXObserverCallback = { _, _, _, refcon in
            guard let refcon else { return }
            let observer = Unmanaged<MacOSSelectionChangeObserver>.fromOpaque(refcon).takeUnretainedValue()
            let gen = observer.observationGeneration.get()
            Task { @MainActor [weak observer] in
                guard let observer, observer.observationGeneration.get() == gen else { return }
                observer.handleAXSelectionChanged()
            }
        }

        guard AXObserverCreate(pid, callback, &createdObserver) == .success,
              let observer = createdObserver
        else {
            return
        }

        let appElement = AXUIElementCreateApplication(pid)
        AXObserverAddNotification(
            observer,
            appElement,
            kAXSelectedTextChangedNotification as CFString,
            refcon
        )
        CFRunLoopAddSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(observer), .defaultMode)
        self.axObserver = observer
        self.observedPID = pid
    }

    private func detachAXObserver() {
        if let observer = axObserver {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(observer), .defaultMode)
            axObserver = nil
        }
        observedPID = nil
    }

    private func handleAXSelectionChanged() {
        guard onSelectionChange != nil else { return }
        let frontBundle = NSWorkspace.shared.frontmostApplication?.bundleIdentifier
        guard !shouldIgnore(bundleID: frontBundle) else { return }
        // Ignore intermediate AX selection updates while a drag is in progress or a mouse-up
        // debounce is already scheduled to fire with full gesture context.
        if classifier.isMouseDown || pendingDebounceIsMouse {
            return
        }
        scheduleEvent(
            trigger: .accessibilitySelectionChanged,
            allowPasteboardFallback: false,
            debounceNanoseconds: axSelectionDebounceNanoseconds,
            isMouse: false
        )
    }
}
