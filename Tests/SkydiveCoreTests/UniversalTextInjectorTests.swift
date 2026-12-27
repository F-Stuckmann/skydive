import Foundation
import XCTest
@testable import SkydiveCore

final class UniversalTextInjectorTests: XCTestCase {
    func testEmptyTextIsStrictNoOp() async throws {
        let pb = MockPasteboardDriver(initialItems: [PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data("keep me".utf8)])])
        let keys = MockKeystrokeSynthesizer()
        let ax = MockAXTextSetter(shouldSucceed: true)

        let injector = UniversalTextInjector(
            pasteboard: pb,
            keystrokes: keys,
            axSetter: ax,
            submitDelayNanoseconds: 0,
            restoreDelayNanoseconds: 0
        )

        let result = try await injector.inject(text: "", submit: true, cursor: CursorContext())
        XCTAssertEqual(result.method, .noOp)
        XCTAssertFalse(result.submittedReturn)
        let writes = await pb.writeCount
        let cmdVs = await keys.commandVCount
        let returns = await keys.returnCount
        XCTAssertEqual(writes, 0)
        XCTAssertEqual(cmdVs, 0)
        XCTAssertEqual(returns, 0)
    }

    func testDirectAXFastPathUsedOnlyWhenExplicitlyOptedIn() async throws {
        let pb = MockPasteboardDriver(initialItems: [PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data("original".utf8)])])
        let keys = MockKeystrokeSynthesizer()
        let ax = MockAXTextSetter(shouldSucceed: true)

        let injector = UniversalTextInjector(
            pasteboard: pb,
            keystrokes: keys,
            axSetter: ax,
            submitDelayNanoseconds: 0,
            restoreDelayNanoseconds: 0,
            preferDirectAXFastPath: true
        )

        let notesCursor = CursorContext(
            appName: "Notes",
            bundleIdentifier: "com.apple.Notes",
            elementRole: "AXTextArea",
            isEditable: true,
            isTerminalOrAgentPrompt: false
        )

        let result = try await injector.inject(text: "Clean prose at cursor.", submit: false, cursor: notesCursor)
        XCTAssertEqual(result.method, .accessibilityDirect)
        XCTAssertFalse(result.submittedReturn)
        let axTexts = await ax.insertedTexts
        let pbWrites = await pb.writeCount
        XCTAssertEqual(axTexts, ["Clean prose at cursor."])
        XCTAssertEqual(pbWrites, 0)
    }

    func testDefaultUniversalModeAlwaysUsesPasteboardCmdVEvenWhenAXSetterWouldSucceed() async throws {
        let originalItems = [
            PasteboardItemSnapshot(payloads: [
                "public.utf8-plain-text": Data("clipboard-sentinel".utf8),
                "public.png": Data([0x89, 0x50, 0x4E, 0x47]),
            ]),
        ]
        let pb = MockPasteboardDriver(initialItems: originalItems)
        let keys = MockKeystrokeSynthesizer()
        let ax = MockAXTextSetter(shouldSucceed: true)

        let injector = UniversalTextInjector(
            pasteboard: pb,
            keystrokes: keys,
            axSetter: ax,
            submitDelayNanoseconds: 0,
            restoreDelayNanoseconds: 0
        )

        let cursors: [CursorContext] = [
            CursorContext(
                appName: "Antigravity",
                bundleIdentifier: "com.google.antigravity",
                windowTitle: "Problem Definition and Gr...",
                elementRole: "AXTextArea",
                placeholder: "",
                isEditable: true,
                isTerminalOrAgentPrompt: false
            ),
            CursorContext(
                appName: "Notes",
                bundleIdentifier: "com.apple.Notes",
                windowTitle: "Daily Note",
                elementRole: "AXTextArea",
                isEditable: true,
                isTerminalOrAgentPrompt: false
            ),
            CursorContext(
                appName: "Chrome",
                bundleIdentifier: "com.google.Chrome",
                windowTitle: "Docs",
                elementRole: "AXWebArea",
                isEditable: true,
                isTerminalOrAgentPrompt: false
            ),
            CursorContext(),
        ]

        for cursor in cursors {
            let result = try await injector.inject(text: "Hello 🌍\nline 2", submit: false, cursor: cursor)
            XCTAssertEqual(result.method, .pasteboardCmdV, "Expected universal Cmd+V for \(cursor.appName)")
            XCTAssertTrue(result.restoredPasteboard)
            let finalItems = await pb.currentItems
            XCTAssertEqual(finalItems, originalItems, "Clipboard must be preserved for \(cursor.appName)")
        }

        let axTexts = await ax.insertedTexts
        let cmdVs = await keys.commandVCount
        XCTAssertTrue(axTexts.isEmpty, "Default universal injector must never call unverified AXSelectedText fast path")
        XCTAssertEqual(cmdVs, cursors.count)
    }

    func testOptInDirectAXSkipsSubmitAndTerminalAndFallsBackOnFailure() async throws {
        let originalItems = [PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data("orig".utf8)])]
        let pb = MockPasteboardDriver(initialItems: originalItems)
        let keys = MockKeystrokeSynthesizer()
        let axFail = MockAXTextSetter(shouldSucceed: false)
        let injectorFallback = UniversalTextInjector(
            pasteboard: pb,
            keystrokes: keys,
            axSetter: axFail,
            submitDelayNanoseconds: 0,
            restoreDelayNanoseconds: 0,
            preferDirectAXFastPath: true
        )
        let notesCursor = CursorContext(
            appName: "Notes",
            bundleIdentifier: "com.apple.Notes",
            elementRole: "AXTextArea",
            isEditable: true,
            isTerminalOrAgentPrompt: false
        )
        let rFallback = try await injectorFallback.inject(text: "   unicode ✓", submit: false, cursor: notesCursor)
        XCTAssertEqual(rFallback.method, .pasteboardCmdV)
        XCTAssertTrue(rFallback.restoredPasteboard)
        let restored = await pb.currentItems
        XCTAssertEqual(restored, originalItems)

        // When submit == true, even opt-in AX fast path must be skipped.
        let axOk = MockAXTextSetter(shouldSucceed: true)
        let injectorSubmit = UniversalTextInjector(
            pasteboard: pb,
            keystrokes: keys,
            axSetter: axOk,
            submitDelayNanoseconds: 0,
            restoreDelayNanoseconds: 0,
            preferDirectAXFastPath: true
        )
        let rSubmit = try await injectorSubmit.inject(text: "send it", submit: true, cursor: notesCursor)
        XCTAssertEqual(rSubmit.method, .pasteboardCmdV)
        XCTAssertTrue(rSubmit.submittedReturn)
        let axInserted = await axOk.insertedTexts
        XCTAssertTrue(axInserted.isEmpty)
    }

    func testKeystrokeFailureOnNonTerminalCursorUsesPasteboardAndRestoresClipboard() async {
        let originalItems = [PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data("keep-me".utf8)])]
        let pb = MockPasteboardDriver(initialItems: originalItems)
        let keys = ThrowingKeystrokeSynthesizer()
        let ax = MockAXTextSetter(shouldSucceed: true)
        let injector = UniversalTextInjector(
            pasteboard: pb,
            keystrokes: keys,
            axSetter: ax,
            submitDelayNanoseconds: 0,
            restoreDelayNanoseconds: 0
        )
        let antigravityCursor = CursorContext(
            appName: "Antigravity",
            bundleIdentifier: "com.google.antigravity",
            windowTitle: "Problem Definition and Gr...",
            elementRole: "AXTextArea",
            isEditable: true,
            isTerminalOrAgentPrompt: false
        )

        do {
            _ = try await injector.inject(text: "dictated", submit: false, cursor: antigravityCursor)
            XCTFail("Expected accessibilityPermissionRequired")
        } catch let err as KeystrokeSynthesisError {
            XCTAssertEqual(err, .accessibilityPermissionRequired)
        } catch {
            XCTFail("Unexpected error: \(error)")
        }

        let finalItems = await pb.currentItems
        XCTAssertEqual(finalItems, originalItems)
        let axInserted = await ax.insertedTexts
        XCTAssertTrue(axInserted.isEmpty)
    }

    func testPasteboardMultiItemBinarySnapshotIsRestoredAfterTerminalCmdVAndReturn() async throws {
        let binaryPNG = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
        let initialItems = [
            PasteboardItemSnapshot(payloads: [
                "public.utf8-plain-text": Data("existing clipboard text".utf8),
                "public.png": binaryPNG,
            ]),
        ]
        let pb = MockPasteboardDriver(initialItems: initialItems)
        let keys = MockKeystrokeSynthesizer()
        let ax = MockAXTextSetter(shouldSucceed: true) // Must be skipped for Terminal cursor!

        let injector = UniversalTextInjector(
            pasteboard: pb,
            keystrokes: keys,
            axSetter: ax,
            submitDelayNanoseconds: 0,
            restoreDelayNanoseconds: 0
        )

        let terminalCursor = CursorContext(
            appName: "Terminal",
            bundleIdentifier: "com.apple.Terminal",
            isEditable: true,
            isTerminalOrAgentPrompt: true
        )

        let result = try await injector.inject(text: "swift test", submit: true, cursor: terminalCursor)
        XCTAssertEqual(result.method, .pasteboardCmdV)
        XCTAssertTrue(result.submittedReturn)
        XCTAssertTrue(result.restoredPasteboard)

        let finalItems = await pb.currentItems
        let cmdVs = await keys.commandVCount
        let returns = await keys.returnCount
        XCTAssertEqual(finalItems, initialItems, "Original multi-UTI binary clipboard must be losslessly restored")
        XCTAssertEqual(cmdVs, 1)
        XCTAssertEqual(returns, 1)
    }

    func testExternalClipboardMutationRacePreventsOverwritingNewUserCopy() async throws {
        let initialItems = [PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data("old".utf8)])]
        let pb = MockPasteboardDriver(initialItems: initialItems)
        let keys = MockKeystrokeSynthesizer(onCommandV: {
            // Simulate the user copying new text externally right after Cmd+V fired.
            await pb.simulateExternalUserCopy("user freshly copied secret")
        })
        let ax = MockAXTextSetter(shouldSucceed: false)

        let injector = UniversalTextInjector(
            pasteboard: pb,
            keystrokes: keys,
            axSetter: ax,
            submitDelayNanoseconds: 0,
            restoreDelayNanoseconds: 0
        )

        let result = try await injector.inject(text: "dictated text", submit: false, cursor: CursorContext())
        XCTAssertEqual(result.method, .pasteboardCmdV)
        XCTAssertFalse(result.restoredPasteboard, "Must NOT clobber clipboard when changeCount advanced externally")

        let currentItems = await pb.currentItems
        let currentString = currentItems.first?.payloads["public.utf8-plain-text"].flatMap { String(data: $0, encoding: .utf8) }
        XCTAssertEqual(currentString, "user freshly copied secret")
    }

    func testDeferredNonBlockingClipboardRestorePreservesOriginalAcrossRapidBackToBackPastesAndRespectsExternalCopy() async throws {
        let originalItems = [
            PasteboardItemSnapshot(payloads: [
                "public.utf8-plain-text": Data("original user clipboard".utf8),
                "public.png": Data([0x89, 0x50, 0x4E, 0x47]),
            ]),
        ]
        let pb = MockPasteboardDriver(initialItems: originalItems)
        let keys = MockKeystrokeSynthesizer()
        let ax = MockAXTextSetter(shouldSucceed: false)

        let injector = UniversalTextInjector(
            pasteboard: pb,
            keystrokes: keys,
            axSetter: ax,
            submitDelayNanoseconds: 0,
            restoreDelayNanoseconds: 80_000_000 // 80 ms deferred restore
        )

        let terminalCursor = CursorContext(
            appName: "Terminal",
            bundleIdentifier: "com.apple.Terminal",
            isEditable: true,
            isTerminalOrAgentPrompt: true
        )

        // 1. Rapid back-to-back pastes return immediately without sleeping 80 ms each
        let t0 = ContinuousClock().now
        let r1 = try await injector.inject(text: "chunk one", submit: false, cursor: terminalCursor)
        let r2 = try await injector.inject(text: " chunk two", submit: false, cursor: terminalCursor)
        let elapsed = t0.duration(to: ContinuousClock().now)
        let elapsedMs = Double(elapsed.components.seconds) * 1000.0 + Double(elapsed.components.attoseconds) / 1e15

        XCTAssertEqual(r1.method, .pasteboardCmdV)
        XCTAssertEqual(r2.method, .pasteboardCmdV)
        XCTAssertLessThan(elapsedMs, 60.0, "Deferred clipboard restore must NOT block inject() hot path (got \(elapsedMs) ms)")

        // 2. Once deferred restore completes, original pre-dictation clipboard (NOT "chunk one") is restored!
        await injector.waitForPendingClipboardRestore()
        let restoredAfterBurst = await pb.currentItems
        XCTAssertEqual(restoredAfterBurst, originalItems)

        // 3. External user copy during deferred window must NOT be overwritten when timer fires
        _ = try await injector.inject(text: "chunk three", submit: false, cursor: terminalCursor)
        await pb.simulateExternalUserCopy("fresh user copy during delay")
        await injector.waitForPendingClipboardRestore()
        let afterExternalCopy = await pb.currentItems
        let finalStr = afterExternalCopy.first?.payloads["public.utf8-plain-text"].flatMap { String(data: $0, encoding: .utf8) }
        XCTAssertEqual(finalStr, "fresh user copy during delay")
    }

    func testCancelledInjectionBeforeCommandVSkipsPasteAndRestoresClipboardImmediately() async {
        let originalItems = [
            PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data("preserve-on-cancel".utf8)]),
        ]
        let taskBox = TaskCancelBox()
        let pb = MockPasteboardDriver(
            initialItems: originalItems,
            onWriteString: {
                // Deterministically cancel right after writeString and BEFORE postCommandV().
                taskBox.cancel()
            }
        )
        let keys = MockKeystrokeSynthesizer()
        let ax = MockAXTextSetter(shouldSucceed: false)

        let injector = UniversalTextInjector(
            pasteboard: pb,
            keystrokes: keys,
            axSetter: ax,
            submitDelayNanoseconds: 0,
            restoreDelayNanoseconds: 100_000_000
        )

        let terminalCursor = CursorContext(
            appName: "Terminal",
            bundleIdentifier: "com.apple.Terminal",
            isEditable: true,
            isTerminalOrAgentPrompt: true
        )

        let injectTask = Task {
            try await injector.inject(text: "must not paste", submit: false, cursor: terminalCursor)
        }
        taskBox.set { injectTask.cancel() }

        do {
            _ = try await injectTask.value
            XCTFail("Expected CancellationError when cancelled prior to Cmd+V")
        } catch is CancellationError {
            // Expected
        } catch {
            XCTFail("Unexpected error: \(error)")
        }

        let cmdVs = await keys.commandVCount
        XCTAssertEqual(cmdVs, 0, "Cancelled injection before Cmd+V must never post Cmd+V")
        let finalItems = await pb.currentItems
        XCTAssertEqual(finalItems, originalItems, "Clipboard must be restored immediately when cancelled before Cmd+V")
    }

    func testCancelledInjectionDuringSubmitDelaySkipsReturnKeyAndPreservesDeferredRestore() async {
        let originalItems = [
            PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data("orig-submit-cancel".utf8)]),
        ]
        let pb = MockPasteboardDriver(initialItems: originalItems)
        let taskBox = TaskCancelBox()
        let keys = MockKeystrokeSynthesizer(onCommandV: {
            // Deterministically cancel right after Cmd+V fires and BEFORE submitDelay / Return key.
            taskBox.cancel()
        })
        let ax = MockAXTextSetter(shouldSucceed: false)

        let injector = UniversalTextInjector(
            pasteboard: pb,
            keystrokes: keys,
            axSetter: ax,
            submitDelayNanoseconds: 500_000_000,
            restoreDelayNanoseconds: 40_000_000
        )

        let terminalCursor = CursorContext(
            appName: "Terminal",
            bundleIdentifier: "com.apple.Terminal",
            isEditable: true,
            isTerminalOrAgentPrompt: true
        )

        let injectTask = Task {
            try await injector.inject(text: "cmd before return", submit: true, cursor: terminalCursor)
        }
        taskBox.set { injectTask.cancel() }

        do {
            _ = try await injectTask.value
            XCTFail("Expected CancellationError during submit delay")
        } catch is CancellationError {
            // Expected
        } catch {
            XCTFail("Unexpected error: \(error)")
        }

        let cmdVs = await keys.commandVCount
        let returns = await keys.returnCount
        XCTAssertEqual(cmdVs, 1)
        XCTAssertEqual(returns, 0, "Cancelling during submit delay must skip Return key")
        await injector.waitForPendingClipboardRestore()
        let finalItems = await pb.currentItems
        XCTAssertEqual(finalItems, originalItems, "Deferred restore must still restore original clipboard")
    }

    func testPasteboardWriteVerificationFailureAbortsCommandVAndRestoresOriginalClipboard() async {
        let originalClipboard = "Why does the image upload to staging\n    servers fail sometimse?"
        let originalItems = [
            PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data(originalClipboard.utf8)]),
        ]
        let pb = MockPasteboardDriver(initialItems: originalItems, failVerification: true)
        let keys = MockKeystrokeSynthesizer()
        let ax = MockAXTextSetter(shouldSucceed: false)

        let injector = UniversalTextInjector(
            pasteboard: pb,
            keystrokes: keys,
            axSetter: ax,
            submitDelayNanoseconds: 0,
            restoreDelayNanoseconds: 200_000_000
        )

        let terminalCursor = CursorContext(
            appName: "Terminal",
            bundleIdentifier: "com.apple.Terminal",
            isEditable: true,
            isTerminalOrAgentPrompt: true
        )

        do {
            _ = try await injector.inject(text: "fresh dictated text", submit: false, cursor: terminalCursor)
            XCTFail("Expected pasteboardWriteFailed when clipboard verification fails")
        } catch let err as KeystrokeSynthesisError {
            XCTAssertEqual(err, .pasteboardWriteFailed)
        } catch {
            XCTFail("Unexpected error: \(error)")
        }

        let cmdVs = await keys.commandVCount
        XCTAssertEqual(cmdVs, 0, "Must NEVER fire Cmd+V when clipboard write verification fails")
        let finalItems = await pb.currentItems
        XCTAssertEqual(finalItems, originalItems, "Original clipboard must be immediately restored on write verification failure")
    }

    func testConcurrentBackToBackInjectionsSerializeCleanlyAndNeverPasteStaleUserClipboard() async throws {
        let staleClipboard = "Why does the image upload to staging\n    servers fail sometimse?"
        let originalItems = [
            PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data(staleClipboard.utf8)]),
        ]
        let pb = MockPasteboardDriver(initialItems: originalItems)
        let pastedSnapshots = PasteCaptureBox()
        let keys = MockKeystrokeSynthesizer(onCommandV: {
            let current = await pb.currentStringValue()
            pastedSnapshots.append(current ?? "<nil>")
            try? await Task.sleep(nanoseconds: 10_000_000)
        })
        let ax = MockAXTextSetter(shouldSucceed: false)

        let injector = UniversalTextInjector(
            pasteboard: pb,
            keystrokes: keys,
            axSetter: ax,
            submitDelayNanoseconds: 0,
            restoreDelayNanoseconds: 80_000_000
        )
        let terminalCursor = CursorContext(
            appName: "Terminal",
            bundleIdentifier: "com.apple.Terminal",
            isEditable: true,
            isTerminalOrAgentPrompt: true
        )

        async let t1 = injector.inject(text: "first chunk", submit: false, cursor: terminalCursor)
        async let t2 = injector.inject(text: " second chunk", submit: false, cursor: terminalCursor)
        async let t3 = injector.inject(text: " third chunk", submit: false, cursor: terminalCursor)
        _ = try await (t1, t2, t3)

        let seen = pastedSnapshots.values
        XCTAssertEqual(seen.count, 3)
        XCTAssertEqual(Set(seen), Set(["first chunk", " second chunk", " third chunk"]))
        XCTAssertFalse(seen.contains(staleClipboard), "Cmd+V must never paste stale prior user clipboard")

        await injector.waitForPendingClipboardRestore()
        let finalItems = await pb.currentItems
        XCTAssertEqual(finalItems, originalItems, "Original clipboard must be restored once all concurrent pastes complete")
    }
}

private final class PasteCaptureBox: @unchecked Sendable {
    private let lock = NSLock()
    private var items: [String] = []
    func append(_ s: String) { lock.withLock { items.append(s) } }
    var values: [String] { lock.withLock { items } }
}

// MARK: - Test Drivers

private final class TaskCancelBox: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelAction: (() -> Void)?
    private var cancelRequested = false

    func set(_ action: @escaping () -> Void) {
        lock.lock()
        cancelAction = action
        let shouldCancelNow = cancelRequested
        lock.unlock()
        if shouldCancelNow {
            action()
        }
    }

    func cancel() {
        lock.lock()
        cancelRequested = true
        let action = cancelAction
        lock.unlock()
        action?()
    }
}

actor MockPasteboardDriver: PasteboardDriver {
    private(set) var currentItems: [PasteboardItemSnapshot]
    private var changeCount: Int = 10
    private(set) var writeCount: Int = 0
    private let onWriteString: (@Sendable () async -> Void)?
    private let failVerification: Bool

    init(
        initialItems: [PasteboardItemSnapshot] = [],
        onWriteString: (@Sendable () async -> Void)? = nil,
        failVerification: Bool = false
    ) {
        self.currentItems = initialItems
        self.onWriteString = onWriteString
        self.failVerification = failVerification
    }

    func currentChangeCount() async -> Int { changeCount }
    func currentStringValue() async -> String? {
        currentItems.first?.payloads["public.utf8-plain-text"].flatMap { String(data: $0, encoding: .utf8) }
    }
    func snapshotItems() async -> [PasteboardItemSnapshot] { currentItems }

    func writeString(_ text: String) async -> Int {
        writeCount += 1
        changeCount += 1
        currentItems = [PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data(text.utf8)])]
        await onWriteString?()
        return changeCount
    }

    func verifyWrittenString(_ expectedText: String, expectedChangeCount: Int) async -> Bool {
        if failVerification { return false }
        guard changeCount == expectedChangeCount else { return false }
        return await currentStringValue() == expectedText
    }

    func restoreItems(_ items: [PasteboardItemSnapshot]) async {
        changeCount += 1
        currentItems = items
    }

    func simulateExternalUserCopy(_ text: String) {
        changeCount += 1
        currentItems = [PasteboardItemSnapshot(payloads: ["public.utf8-plain-text": Data(text.utf8)])]
    }
}

actor MockKeystrokeSynthesizer: KeystrokeSynthesizer {
    private(set) var commandVCount: Int = 0
    private(set) var returnCount: Int = 0
    private let onCommandV: (@Sendable () async -> Void)?

    init(onCommandV: (@Sendable () async -> Void)? = nil) {
        self.onCommandV = onCommandV
    }

    func postCommandV() async throws {
        commandVCount += 1
        await onCommandV?()
    }

    func postReturnKey() async throws {
        returnCount += 1
    }
}

actor MockAXTextSetter: AXTextSetter {
    let shouldSucceed: Bool
    private(set) var insertedTexts: [String] = []

    init(shouldSucceed: Bool) {
        self.shouldSucceed = shouldSucceed
    }

    func tryInsertDirectlyAtFocusedCursor(_ text: String) async -> Bool {
        if shouldSucceed {
            insertedTexts.append(text)
            return true
        }
        return false
    }
}

private struct ThrowingKeystrokeSynthesizer: KeystrokeSynthesizer {
    func postCommandV() async throws {
        throw KeystrokeSynthesisError.accessibilityPermissionRequired
    }

    func postReturnKey() async throws {
        throw KeystrokeSynthesisError.accessibilityPermissionRequired
    }
}
