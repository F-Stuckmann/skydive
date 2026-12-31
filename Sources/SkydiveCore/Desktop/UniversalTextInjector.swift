import AppKit
import ApplicationServices
import Carbon.HIToolbox
import Foundation

/// Represents a lossless snapshot of a single pasteboard item across all UTI types.
public struct PasteboardItemSnapshot: Sendable, Equatable {
    public let payloads: [String: Data]

    public init(payloads: [String: Data]) {
        self.payloads = payloads
    }
}

/// Strategy used to deliver text into the currently focused cursor.
public enum TextInjectionMethod: String, Codable, Sendable, Equatable {
    case noOp = "no_op"
    case accessibilityDirect = "accessibility_direct"
    case pasteboardCmdV = "pasteboard_cmd_v"
    case submitReturnOnly = "submit_return_only"
}

/// Result returned by `UniversalTextInjector`.
public struct TextInjectionResult: Codable, Sendable, Equatable {
    public let method: TextInjectionMethod
    public let submittedReturn: Bool
    public let restoredPasteboard: Bool

    public init(
        method: TextInjectionMethod,
        submittedReturn: Bool = false,
        restoredPasteboard: Bool = false
    ) {
        self.method = method
        self.submittedReturn = submittedReturn
        self.restoredPasteboard = restoredPasteboard
    }
}

/// Testable driver protocol abstracting `NSPasteboard.general`.
public protocol PasteboardDriver: Sendable {
    func currentChangeCount() async -> Int
    func snapshotItems() async -> [PasteboardItemSnapshot]
    func writeString(_ text: String) async -> Int
    func readString() async -> String?
    func verifyWrittenString(_ expectedText: String, expectedChangeCount: Int) async -> Bool
    func restoreItems(_ items: [PasteboardItemSnapshot]) async
}

public extension PasteboardDriver {
    func readString() async -> String? {
        nil
    }

    func verifyWrittenString(_ expectedText: String, expectedChangeCount: Int) async -> Bool {
        true
    }
}

/// Testable driver protocol abstracting `CGEvent` synthetic keystrokes.
public protocol KeystrokeSynthesizer: Sendable {
    func postCommandV() async throws
    func postCommandC() async throws
    func postReturnKey() async throws
}

public extension KeystrokeSynthesizer {
    func postCommandC() async throws {}
}

/// Testable driver protocol abstracting direct writable `AXSelectedText` insertion.
public protocol AXTextSetter: Sendable {
    func tryInsertDirectlyAtFocusedCursor(_ text: String) async -> Bool
}

/// Canonical abstraction for injecting polished text wherever the cursor currently lives across macOS.
public protocol TextInjector: Sendable {
    func inject(text: String, submit: Bool, cursor: CursorContext) async throws -> TextInjectionResult
    func submitCurrentInput() async throws -> TextInjectionResult
}

/// Serializes concurrent pastes and deferred clipboard restoration across rapid back-to-back pastes so:
/// 1. `inject()` returns immediately after `Cmd+V` (zero hot-path sleep),
/// 2. Concurrent `inject()` calls can never interleave `writeString` / `Cmd+V` / `restoreItems`, and
/// 3. Rapid consecutive chunks preserve the user's *original* pre-dictation clipboard instead of
///    snapshotting an earlier dictated chunk as the "original" clipboard.
private actor PasteboardRestoreCoordinator {
    private var savedUserSnapshot: [PasteboardItemSnapshot]?
    private var expectedChangeCount: Int?
    private var restoreTask: Task<Void, Never>?
    private var isPasteLocked = false
    private var lockWaiters: [CheckedContinuation<Void, Never>] = []

    func acquirePasteLock() async {
        if !isPasteLocked {
            isPasteLocked = true
            return
        }
        await withCheckedContinuation { continuation in
            lockWaiters.append(continuation)
        }
    }

    func releasePasteLock() {
        if !lockWaiters.isEmpty {
            let next = lockWaiters.removeFirst()
            next.resume()
        } else {
            isPasteLocked = false
        }
    }

    func beginPaste(pasteboard: any PasteboardDriver) async -> [PasteboardItemSnapshot] {
        restoreTask?.cancel()
        restoreTask = nil

        if let saved = savedUserSnapshot,
           let expected = expectedChangeCount,
           await pasteboard.currentChangeCount() == expected
        {
            // Previous paste's restore had not fired yet and user did not touch clipboard -> keep original snapshot.
            return saved
        }

        let fresh = await pasteboard.snapshotItems()
        savedUserSnapshot = fresh
        expectedChangeCount = nil
        return fresh
    }

    func cancelUnwrittenBeginPaste() {
        restoreTask?.cancel()
        restoreTask = nil
        if expectedChangeCount == nil {
            savedUserSnapshot = nil
        }
    }

    func restoreImmediatelyIfUnchanged(
        pasteboard: any PasteboardDriver,
        expectedCount: Int,
        snapshot: [PasteboardItemSnapshot]
    ) async -> Bool {
        restoreTask?.cancel()
        restoreTask = nil
        savedUserSnapshot = nil
        expectedChangeCount = nil

        let currentCount = await pasteboard.currentChangeCount()
        guard currentCount == expectedCount else { return false }
        await pasteboard.restoreItems(snapshot)
        return true
    }

    func scheduleDeferredRestore(
        pasteboard: any PasteboardDriver,
        expectedCount: Int,
        snapshot: [PasteboardItemSnapshot],
        delayNanoseconds: UInt64
    ) {
        restoreTask?.cancel()
        savedUserSnapshot = snapshot
        expectedChangeCount = expectedCount
        restoreTask = Task { [weak self] in
            do {
                try await Task.sleep(nanoseconds: delayNanoseconds)
            } catch {
                return
            }
            await self?.executeDeferredRestore(pasteboard: pasteboard, expectedCount: expectedCount)
        }
    }

    private func executeDeferredRestore(pasteboard: any PasteboardDriver, expectedCount: Int) async {
        guard let expected = expectedChangeCount, expected == expectedCount,
              let snapshot = savedUserSnapshot
        else {
            return
        }
        let currentCount = await pasteboard.currentChangeCount()
        savedUserSnapshot = nil
        expectedChangeCount = nil
        restoreTask = nil
        if currentCount == expectedCount {
            await pasteboard.restoreItems(snapshot)
        }
    }

    func waitForPendingRestore() async {
        if let task = restoreTask {
            await task.value
        }
    }
}

/// Universal cursor text injector using snapshot-preserving `NSPasteboard` + `Cmd+V` (+ optional `Return`)
/// as the canonical delivery path across all macOS apps (native Cocoa, Electron/Chromium, browsers,
/// terminals, IDEs, and rich-text editors) so webview/Electron `AXTextArea` elements can never silently
/// swallow AX writes. Includes race-safe `changeCount` verification and non-blocking deferred clipboard
/// restoration via `PasteboardRestoreCoordinator`.
///
/// Direct writable `kAXSelectedTextAttribute` insertion is opt-in only (`preferDirectAXFastPath: true`).
public struct UniversalTextInjector: TextInjector, Sendable {
    private let pasteboard: any PasteboardDriver
    private let keystrokes: any KeystrokeSynthesizer
    private let axSetter: any AXTextSetter
    private let submitDelayNanoseconds: UInt64
    private let restoreDelayNanoseconds: UInt64
    private let preferDirectAXFastPath: Bool
    private let restoreCoordinator = PasteboardRestoreCoordinator()

    public init(
        pasteboard: any PasteboardDriver = MacOSPasteboardDriver(),
        keystrokes: any KeystrokeSynthesizer = CGEventKeystrokeSynthesizer(),
        axSetter: any AXTextSetter = MacOSAXTextSetter(),
        submitDelayNanoseconds: UInt64 = 40_000_000,
        restoreDelayNanoseconds: UInt64 = 600_000_000,
        preferDirectAXFastPath: Bool = false
    ) {
        self.pasteboard = pasteboard
        self.keystrokes = keystrokes
        self.axSetter = axSetter
        self.submitDelayNanoseconds = submitDelayNanoseconds
        self.restoreDelayNanoseconds = restoreDelayNanoseconds
        self.preferDirectAXFastPath = preferDirectAXFastPath
    }

    /// Awaits any scheduled background clipboard restore (used by deterministic unit tests).
    internal func waitForPendingClipboardRestore() async {
        await restoreCoordinator.waitForPendingRestore()
    }

    public func inject(text: String, submit: Bool, cursor: CursorContext) async throws -> TextInjectionResult {
        guard !text.isEmpty else {
            return TextInjectionResult(method: .noOp, submittedReturn: false, restoredPasteboard: false)
        }
        try Task.checkCancellation()

        // Opt-in fast path only: native non-terminal editable Cocoa fields without submit can use
        // AXSelectedText directly when explicitly enabled. Disabled by default because Electron/Chromium
        // webviews also report AXTextArea + kAXErrorSuccess while silently dropping the mutation.
        if preferDirectAXFastPath && !submit && !cursor.isTerminalOrAgentPrompt {
            if await axSetter.tryInsertDirectlyAtFocusedCursor(text) {
                return TextInjectionResult(method: .accessibilityDirect, submittedReturn: false, restoredPasteboard: false)
            }
        }
        try Task.checkCancellation()

        // Universal reliable path: serialize paste critical section -> snapshot pasteboard ->
        // write & verify UTF-8 -> Cmd+V -> optional Return -> deferred restore if unchanged.
        await restoreCoordinator.acquirePasteLock()
        do {
            try Task.checkCancellation()

            let priorSnapshot = await restoreCoordinator.beginPaste(pasteboard: pasteboard)
            if Task.isCancelled {
                await restoreCoordinator.cancelUnwrittenBeginPaste()
                throw CancellationError()
            }
            let expectedChangeCount = await pasteboard.writeString(text)
            let writeVerified = await pasteboard.verifyWrittenString(text, expectedChangeCount: expectedChangeCount)
            guard writeVerified else {
                _ = await restoreCoordinator.restoreImmediatelyIfUnchanged(
                    pasteboard: pasteboard,
                    expectedCount: expectedChangeCount,
                    snapshot: priorSnapshot
                )
                throw KeystrokeSynthesisError.pasteboardWriteFailed
            }
            var didPostCommandV = false

            do {
                try Task.checkCancellation()
                try await keystrokes.postCommandV()
                didPostCommandV = true

                if submit {
                    if submitDelayNanoseconds > 0 {
                        try await Task.sleep(nanoseconds: submitDelayNanoseconds)
                    }
                    try Task.checkCancellation()
                    try await keystrokes.postReturnKey()
                }
            } catch {
                // Preserve the user's prior clipboard if cancelled or if synthetic keystroke posting failed.
                // If Cmd+V already fired (e.g. cancelled during submitDelay before Return), defer clipboard
                // restoration so the target app can still read the pasted text cleanly.
                if didPostCommandV && restoreDelayNanoseconds > 0 {
                    await restoreCoordinator.scheduleDeferredRestore(
                        pasteboard: pasteboard,
                        expectedCount: expectedChangeCount,
                        snapshot: priorSnapshot,
                        delayNanoseconds: restoreDelayNanoseconds
                    )
                } else {
                    _ = await restoreCoordinator.restoreImmediatelyIfUnchanged(
                        pasteboard: pasteboard,
                        expectedCount: expectedChangeCount,
                        snapshot: priorSnapshot
                    )
                }
                throw error
            }

            if restoreDelayNanoseconds > 0 {
                await restoreCoordinator.scheduleDeferredRestore(
                    pasteboard: pasteboard,
                    expectedCount: expectedChangeCount,
                    snapshot: priorSnapshot,
                    delayNanoseconds: restoreDelayNanoseconds
                )
                await restoreCoordinator.releasePasteLock()
                return TextInjectionResult(
                    method: .pasteboardCmdV,
                    submittedReturn: submit,
                    restoredPasteboard: true
                )
            }

            // Synchronous path when restoreDelayNanoseconds == 0 (deterministic unit tests).
            let restored = await restoreCoordinator.restoreImmediatelyIfUnchanged(
                pasteboard: pasteboard,
                expectedCount: expectedChangeCount,
                snapshot: priorSnapshot
            )
            await restoreCoordinator.releasePasteLock()
            return TextInjectionResult(
                method: .pasteboardCmdV,
                submittedReturn: submit,
                restoredPasteboard: restored
            )
        } catch {
            await restoreCoordinator.releasePasteLock()
            throw error
        }
    }

    public func submitCurrentInput() async throws -> TextInjectionResult {
        try Task.checkCancellation()
        try await keystrokes.postReturnKey()
        return TextInjectionResult(
            method: .submitReturnOnly,
            submittedReturn: true,
            restoredPasteboard: false
        )
    }
}

// MARK: - Live macOS Drivers

public struct MacOSPasteboardDriver: PasteboardDriver, Sendable {
    public init() {}

    public func currentChangeCount() async -> Int {
        await MainActor.run {
            NSPasteboard.general.changeCount
        }
    }

    public func snapshotItems() async -> [PasteboardItemSnapshot] {
        await MainActor.run {
            guard let items = NSPasteboard.general.pasteboardItems else { return [] }
            return items.compactMap { item in
                var payloads: [String: Data] = [:]
                for type in item.types {
                    if let data = item.data(forType: type) {
                        payloads[type.rawValue] = data
                    }
                }
                return payloads.isEmpty ? nil : PasteboardItemSnapshot(payloads: payloads)
            }
        }
    }

    public func writeString(_ text: String) async -> Int {
        await MainActor.run {
            let pb = NSPasteboard.general
            pb.clearContents()
            if !pb.setString(text, forType: .string) {
                pb.clearContents()
                _ = pb.setString(text, forType: .string)
            }
            return pb.changeCount
        }
    }

    public func readString() async -> String? {
        await MainActor.run {
            NSPasteboard.general.string(forType: .string)
        }
    }

    public func verifyWrittenString(_ expectedText: String, expectedChangeCount: Int) async -> Bool {
        await MainActor.run {
            let pb = NSPasteboard.general
            guard pb.changeCount == expectedChangeCount else { return false }
            return pb.string(forType: .string) == expectedText
        }
    }

    public func restoreItems(_ items: [PasteboardItemSnapshot]) async {
        await MainActor.run {
            let pb = NSPasteboard.general
            pb.clearContents()
            guard !items.isEmpty else { return }
            let restoredObjects: [NSPasteboardItem] = items.map { snapshot in
                let pbItem = NSPasteboardItem()
                for (rawType, data) in snapshot.payloads {
                    pbItem.setData(data, forType: NSPasteboard.PasteboardType(rawType))
                }
                return pbItem
            }
            pb.writeObjects(restoredObjects)
        }
    }
}

public enum KeystrokeSynthesisError: Error, Sendable, LocalizedError {
    case accessibilityPermissionRequired
    case eventSourceCreationFailed
    case eventCreationFailed
    case pasteboardWriteFailed

    public var errorDescription: String? {
        switch self {
        case .accessibilityPermissionRequired:
            return "Accessibility permission required to insert text at cursor (System Settings > Privacy & Security > Accessibility)."
        case .eventSourceCreationFailed:
            return "Unable to create CGEventSource (check Accessibility permissions)."
        case .eventCreationFailed:
            return "Unable to create synthetic CGEvent keystroke."
        case .pasteboardWriteFailed:
            return "Unable to verify clipboard write before paste; aborted Cmd+V to avoid pasting stale clipboard contents."
        }
    }
}

public struct CGEventKeystrokeSynthesizer: KeystrokeSynthesizer, Sendable {
    public init() {}

    public func postCommandV() async throws {
        try await MainActor.run {
            try Self.postKey(virtualKey: CGKeyCode(kVK_ANSI_V), flags: .maskCommand)
        }
    }

    public func postCommandC() async throws {
        try await Self.postAsyncKey(
            virtualKey: CGKeyCode(kVK_ANSI_C),
            flags: .maskCommand,
            tap: .cgSessionEventTap,
            holdNanoseconds: 8_000_000
        )
    }

    public func postReturnKey() async throws {
        try await MainActor.run {
            try Self.postKey(virtualKey: CGKeyCode(kVK_Return), flags: [])
        }
    }

    @MainActor
    private static func postAsyncKey(
        virtualKey: CGKeyCode,
        flags: CGEventFlags,
        tap: CGEventTapLocation,
        holdNanoseconds: UInt64
    ) async throws {
        guard AXIsProcessTrusted() else {
            throw KeystrokeSynthesisError.accessibilityPermissionRequired
        }
        guard let source = CGEventSource(stateID: .privateState)
            ?? CGEventSource(stateID: .combinedSessionState)
        else {
            throw KeystrokeSynthesisError.eventSourceCreationFailed
        }
        source.localEventsSuppressionInterval = 0.0
        guard let keyDown = CGEvent(keyboardEventSource: source, virtualKey: virtualKey, keyDown: true),
              let keyUp = CGEvent(keyboardEventSource: source, virtualKey: virtualKey, keyDown: false)
        else {
            throw KeystrokeSynthesisError.eventCreationFailed
        }
        keyDown.flags = flags
        keyUp.flags = flags
        keyDown.post(tap: tap)

        do {
            try await Task.sleep(nanoseconds: holdNanoseconds)
        } catch {
            keyUp.post(tap: tap)
            throw error
        }

        keyUp.post(tap: tap)
    }

    @MainActor
    private static func postKey(virtualKey: CGKeyCode, flags: CGEventFlags) throws {
        guard AXIsProcessTrusted() else {
            throw KeystrokeSynthesisError.accessibilityPermissionRequired
        }
        // Use an isolated private event source so physically held or remapped modifier keys
        // (Shift/Option/Control/Fn) cannot mutate synthetic Cmd+V or Return keystrokes.
        guard let source = CGEventSource(stateID: .privateState)
            ?? CGEventSource(stateID: .combinedSessionState)
        else {
            throw KeystrokeSynthesisError.eventSourceCreationFailed
        }
        guard let keyDown = CGEvent(keyboardEventSource: source, virtualKey: virtualKey, keyDown: true),
              let keyUp = CGEvent(keyboardEventSource: source, virtualKey: virtualKey, keyDown: false)
        else {
            throw KeystrokeSynthesisError.eventCreationFailed
        }
        keyDown.flags = flags
        keyUp.flags = flags
        keyDown.post(tap: .cghidEventTap)
        keyUp.post(tap: .cghidEventTap)
    }
}

public struct MacOSAXTextSetter: AXTextSetter, Sendable {
    public init() {}

    public func tryInsertDirectlyAtFocusedCursor(_ text: String) async -> Bool {
        await MainActor.run {
            guard AXIsProcessTrusted() else { return false }
            let systemWide = AXUIElementCreateSystemWide()
            var rawFocused: CFTypeRef?
            guard AXUIElementCopyAttributeValue(systemWide, kAXFocusedUIElementAttribute as CFString, &rawFocused) == .success,
                  let focused = rawFocused,
                  CFGetTypeID(focused) == AXUIElementGetTypeID()
            else {
                return false
            }
            let element = focused as! AXUIElement

            // Only use direct AX insertion on standard Cocoa text fields/areas (skip webviews/Electron/Terminal).
            var roleRef: CFTypeRef?
            guard AXUIElementCopyAttributeValue(element, kAXRoleAttribute as CFString, &roleRef) == .success,
                  let role = roleRef as? String,
                  role == "AXTextField" || role == "AXTextArea" || role == "AXSearchField"
            else {
                return false
            }

            var settable: DarwinBoolean = false
            guard AXUIElementIsAttributeSettable(element, kAXSelectedTextAttribute as CFString, &settable) == .success,
                  settable.boolValue
            else {
                return false
            }

            return AXUIElementSetAttributeValue(element, kAXSelectedTextAttribute as CFString, text as CFTypeRef) == .success
        }
    }
}
