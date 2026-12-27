import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import SkydiveCore

final class UniversalContextGenerationTests: XCTestCase {
    private func makeTestPNGData(width: Int = 64, height: Int = 32) throws -> Data {
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ),
              let cgImage = ctx.makeImage()
        else {
            throw NSError(domain: "UniversalContextGenerationTests", code: 1)
        }
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else {
            throw NSError(domain: "UniversalContextGenerationTests", code: 2)
        }
        CGImageDestinationAddImage(dest, cgImage, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
        return data as Data
    }

    func testCursorInterfaceKindInferenceEdgeCases() {
        XCTAssertEqual(
            CursorContext.inferInterfaceKind(
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "skydive — zsh",
                elementRole: "AXTextArea"
            ),
            .shellTerminal
        )
        XCTAssertEqual(
            CursorContext.inferInterfaceKind(
                bundleIdentifier: "com.googlecode.iterm2",
                windowTitle: "Default",
                elementRole: "AXTextArea"
            ),
            .shellTerminal
        )
        XCTAssertEqual(
            CursorContext.inferInterfaceKind(
                bundleIdentifier: "com.microsoft.VSCode",
                windowTitle: "Terminal — zsh",
                elementRole: "AXTextArea"
            ),
            .shellTerminal
        )
        XCTAssertEqual(
            CursorContext.inferInterfaceKind(
                bundleIdentifier: "com.microsoft.VSCode",
                windowTitle: "UniversalTextInjector.swift",
                elementRole: "AXTextArea"
            ),
            .codeEditor
        )
        XCTAssertEqual(
            CursorContext.inferInterfaceKind(
                bundleIdentifier: "com.google.antigravity",
                windowTitle: "Problem Definition and Gr...",
                elementRole: "AXTextArea"
            ),
            .chatComposer
        )
        XCTAssertEqual(
            CursorContext.inferInterfaceKind(
                bundleIdentifier: "com.tinyspeck.slackmacgap",
                windowTitle: "#engineering",
                elementRole: "AXTextArea"
            ),
            .chatComposer
        )
        XCTAssertEqual(
            CursorContext.inferInterfaceKind(
                bundleIdentifier: "com.example.CustomApp",
                windowTitle: "Thread",
                elementRole: "AXTextArea",
                hasSurroundingContext: true
            ),
            .chatComposer
        )
        XCTAssertEqual(
            CursorContext.inferInterfaceKind(
                bundleIdentifier: "com.apple.Safari",
                windowTitle: "Docs",
                elementRole: "AXTextField",
                elementSubrole: "AXSearchField"
            ),
            .searchOrAddressBar
        )
        XCTAssertEqual(
            CursorContext.inferInterfaceKind(
                bundleIdentifier: "com.apple.Safari",
                windowTitle: "Docs",
                elementRole: "AXComboBox",
                placeholder: "Search or enter website name"
            ),
            .searchOrAddressBar
        )
        XCTAssertEqual(
            CursorContext.inferInterfaceKind(
                bundleIdentifier: "com.apple.Notes",
                windowTitle: "Daily Note",
                elementRole: "AXTextArea"
            ),
            .proseDocument
        )
        XCTAssertEqual(
            CursorContext.inferInterfaceKind(
                bundleIdentifier: "",
                windowTitle: "",
                elementRole: ""
            ),
            .generic
        )
    }

    func testCursorContextDecodesLegacyJSONWithoutSurroundingTextOrInterfaceKind() throws {
        let legacyJSON = """
        {
          "appName": "Antigravity",
          "bundleIdentifier": "com.google.antigravity",
          "windowTitle": "Model Architecture Notes",
          "elementRole": "AXTextArea",
          "elementSubrole": "",
          "placeholder": "",
          "selectedText": "",
          "precedingText": "prior",
          "isEditable": true,
          "isTerminalOrAgentPrompt": false
        }
        """
        let decoded = try JSONDecoder().decode(CursorContext.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(decoded.surroundingText, "")
        XCTAssertEqual(decoded.interfaceKind, .chatComposer)
        XCTAssertEqual(decoded.precedingText, "prior")
    }

    func testSurroundingWindowContextRankerFiltersNoisePrioritizesAboveCursorAndClamps() {
        XCTAssertEqual(SurroundingWindowContextRanker.assemble(snippets: []), "")
        XCTAssertEqual(
            SurroundingWindowContextRanker.assemble(snippets: [
                SurroundingTextSnippet(text: "   \n\t  "),
                SurroundingTextSnippet(text: "x"),
                SurroundingTextSnippet(text: "Unified RAM 22.3 / 36.0 GiB"),
                SurroundingTextSnippet(text: "ANE / AIE 0.0 W"),
            ]),
            ""
        )

        let cursorBounds = CodableRect(x: 100, y: 500, width: 400, height: 60)
        let snippets = [
            SurroundingTextSnippet(
                text: "Older message about DAGFormer attention heads",
                bounds: CodableRect(x: 100, y: 100, width: 400, height: 40)
            ),
            SurroundingTextSnippet(
                text: "Most recent message about Qwen3-ASR hybrid routing",
                bounds: CodableRect(x: 100, y: 380, width: 400, height: 40)
            ),
            SurroundingTextSnippet(
                text: "Most recent message about Qwen3-ASR hybrid routing",
                bounds: CodableRect(x: 100, y: 380, width: 400, height: 40)
            ),
            SurroundingTextSnippet(
                text: "Footer button below cursor should be omitted",
                bounds: CodableRect(x: 100, y: 650, width: 200, height: 30)
            ),
        ]
        let ranked = SurroundingWindowContextRanker.assemble(
            snippets: snippets,
            cursorBounds: cursorBounds,
            maxCharacters: 900
        )
        XCTAssertTrue(ranked.contains("DAGFormer attention heads"))
        XCTAssertTrue(ranked.contains("Qwen3-ASR hybrid routing"))
        XCTAssertFalse(ranked.contains("Footer button below cursor"))
        XCTAssertLessThan(
            ranked.range(of: "DAGFormer")!.lowerBound,
            ranked.range(of: "Qwen3-ASR")!.lowerBound
        )
        // Duplicate collapsed
        XCTAssertEqual(ranked.components(separatedBy: "Qwen3-ASR").count, 2)

        // Clamping keeps trailing text closest above cursor when over budget.
        let clamped = SurroundingWindowContextRanker.assemble(
            snippets: snippets,
            cursorBounds: cursorBounds,
            maxCharacters: 52
        )
        XCTAssertLessThanOrEqual(clamped.count, 52)
        XCTAssertTrue(clamped.contains("Qwen3-ASR"))
    }

    func testSurroundingWindowContextRankerFallbacksWhenNoCursorBoundsOrNoneAbove() {
        let snippets = [
            SurroundingTextSnippet(text: "First paragraph", bounds: CodableRect(x: 10, y: 300, width: 200, height: 20)),
            SurroundingTextSnippet(text: "Second paragraph", bounds: CodableRect(x: 10, y: 500, width: 200, height: 20)),
        ]
        let noCursor = SurroundingWindowContextRanker.assemble(snippets: snippets, cursorBounds: nil)
        XCTAssertEqual(noCursor, "First paragraph Second paragraph")

        let cursorAboveAll = CodableRect(x: 10, y: 50, width: 200, height: 20)
        let nearest = SurroundingWindowContextRanker.assemble(snippets: snippets, cursorBounds: cursorAboveAll)
        XCTAssertEqual(nearest, "First paragraph Second paragraph")
    }

    func testRollingDictationContinuityBufferEdgeCases() {
        var buffer = RollingDictationContinuityBuffer(maxChunks: 3, maxCharacters: 40)
        XCTAssertEqual(buffer.recentText(for: "win:1"), "")

        buffer.recordInjected("ignored", focusSessionKey: "")
        buffer.recordInjected("   ", focusSessionKey: "win:1")
        XCTAssertEqual(buffer.recentText(for: "win:1"), "")

        buffer.recordInjected("first phrase", focusSessionKey: "win:1")
        buffer.recordInjected("second phrase", focusSessionKey: "win:1")
        XCTAssertEqual(buffer.recentText(for: "win:1"), "first phrase second phrase")
        XCTAssertEqual(buffer.recentText(for: "win:2"), "")

        // Exceeding maxChunks drops oldest
        buffer.recordInjected("third", focusSessionKey: "win:1")
        buffer.recordInjected("fourth", focusSessionKey: "win:1")
        XCTAssertFalse(buffer.recentText(for: "win:1").contains("first phrase"))
        XCTAssertTrue(buffer.recentText(for: "win:1").contains("fourth"))

        // Switching focus session key resets buffer automatically
        buffer.recordInjected("fresh start", focusSessionKey: "win:2")
        XCTAssertEqual(buffer.recentText(for: "win:1"), "")
        XCTAssertEqual(buffer.recentText(for: "win:2"), "fresh start")

        buffer.clear()
        XCTAssertEqual(buffer.recentText(for: "win:2"), "")
    }

    func testCachedWindowOCRContextProviderRespectsThresholdCacheAndErrorPaths() async throws {
        let png = try makeTestPNGData()
        let captureSpy = ContextSpyScreenCapture(pngData: png)
        let ocrStub = ContextStubOCR(elements: [
            GUIElementSnapshot(
                id: "o1",
                role: "OCRText",
                label: "Deploying CoreML Whisper Large v3 Turbo",
                bounds: CodableRect(x: 10, y: 80, width: 300, height: 24),
                source: .visionFrameworkOCR
            ),
        ])
        let clockBox = DateBox(Date(timeIntervalSince1970: 1_000))
        let provider = CachedWindowOCRContextProvider(
            screenCapture: captureSpy,
            ocrEngine: ocrStub,
            cacheTTLSeconds: 12.0,
            minExistingWordsThreshold: 20,
            nowProvider: { clockBox.now }
        )

        // 1. Sufficient existing text (>= 20 words) skips capture completely.
        let richText = (0..<22).map { "word\($0)" }.joined(separator: " ")
        let skipped = await provider.resolveOCRContextIfNeeded(
            windowID: 42,
            windowBounds: CodableRect(x: 0, y: 0, width: 800, height: 600),
            cursorBounds: nil,
            focusSessionKey: "app|win:42",
            existingContextText: richText
        )
        XCTAssertEqual(skipped, "")
        XCTAssertEqual(captureSpy.count, 0)

        // 2. Nil windowID skips capture.
        let nilWin = await provider.resolveOCRContextIfNeeded(
            windowID: nil,
            windowBounds: nil,
            cursorBounds: nil,
            focusSessionKey: "app|nil",
            existingContextText: ""
        )
        XCTAssertEqual(nilWin, "")
        XCTAssertEqual(captureSpy.count, 0)

        // 3. Sparse context triggers OCR once and caches within TTL.
        let first = await provider.resolveOCRContextIfNeeded(
            windowID: 42,
            windowBounds: CodableRect(x: 0, y: 0, width: 800, height: 600),
            cursorBounds: CodableRect(x: 10, y: 400, width: 300, height: 40),
            focusSessionKey: "app|win:42",
            existingContextText: "short"
        )
        XCTAssertTrue(first.contains("Whisper Large v3 Turbo"))
        XCTAssertEqual(captureSpy.count, 1)

        let second = await provider.resolveOCRContextIfNeeded(
            windowID: 42,
            windowBounds: CodableRect(x: 0, y: 0, width: 800, height: 600),
            cursorBounds: CodableRect(x: 10, y: 400, width: 300, height: 40),
            focusSessionKey: "app|win:42",
            existingContextText: "short"
        )
        XCTAssertEqual(second, first)
        XCTAssertEqual(captureSpy.count, 1, "Cached OCR context must not re-capture within TTL")

        // 4. Advancing past TTL or changing focus key triggers a fresh capture.
        clockBox.now = Date(timeIntervalSince1970: 1_020)
        _ = await provider.resolveOCRContextIfNeeded(
            windowID: 42,
            windowBounds: CodableRect(x: 0, y: 0, width: 800, height: 600),
            cursorBounds: nil,
            focusSessionKey: "app|win:42",
            existingContextText: "short"
        )
        XCTAssertEqual(captureSpy.count, 2)

        // 5. OCR errors are caught cleanly and cached as empty string.
        let failingProvider = CachedWindowOCRContextProvider(
            screenCapture: ContextSpyScreenCapture(pngData: png),
            ocrEngine: ContextThrowingOCR(),
            cacheTTLSeconds: 12.0,
            minExistingWordsThreshold: 20
        )
        let failedRes = await failingProvider.resolveOCRContextIfNeeded(
            windowID: 99,
            windowBounds: nil,
            cursorBounds: nil,
            focusSessionKey: "app|win:99",
            existingContextText: ""
        )
        XCTAssertEqual(failedRes, "")
    }

    @MainActor
    func testOrchestratorHydratesRollingContinuityAndOCROnlyWhenRefinementEnabled() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-universal-ctx-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let png = try makeTestPNGData()
        let captureSpy = ContextSpyScreenCapture(pngData: png)
        let ocrProvider = CachedWindowOCRContextProvider(
            screenCapture: captureSpy,
            ocrEngine: ContextStubOCR(elements: [
                GUIElementSnapshot(
                    id: "o1",
                    role: "OCRText",
                    label: "Comparing Qwen3 LoRA adapter checkpoints on Apple Silicon",
                    bounds: CodableRect(x: 20, y: 120, width: 420, height: 28),
                    source: .visionFrameworkOCR
                ),
            ]),
            cacheTTLSeconds: 30.0,
            minExistingWordsThreshold: 20
        )
        let cursorSpy = MutableCursorInspector(
            cursor: CursorContext(
                appName: "Antigravity",
                bundleIdentifier: "com.google.antigravity",
                windowTitle: "Problem Definition and Gr...",
                elementRole: "AXTextArea",
                precedingText: "",
                isEditable: true,
                isTerminalOrAgentPrompt: false,
                elementBounds: CodableRect(x: 20, y: 500, width: 500, height: 40),
                windowBounds: CodableRect(x: 0, y: 0, width: 900, height: 640),
                windowID: 777
            )
        )
        let harnessSpy = ContextSpyHarness()
        let orch = SkydiveOrchestrator(
            backend: ContextDummyBackend(),
            speechInput: ContextDummySpeechInput(),
            speechOutput: ContextDummySpeechOutput(),
            executionHarness: harnessSpy,
            cursorInspector: cursorSpy,
            textInjector: ContextDummyInjector(),
            terminalProvider: ContextDummyTerminalProvider(),
            antigravityClient: ContextDummyAntigravityClient(),
            screenCapture: captureSpy,
            windowOCRContextProvider: ocrProvider,
            flightRecorder: InteractionFlightRecorder(rootDirectory: dir),
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false
        )

        // 1. With LLM cleanup OFF, OCR must never run.
        _ = await orch.dispatch(.finalTranscript("First spoken chunk."))
        XCTAssertEqual(captureSpy.count, 0, "OCR fallback must NOT run when speechRefinementEnabled == false")

        // 2. Turn LLM cleanup ON: rolling continuity from chunk 1 + OCR fallback hydrate the refiner!
        orch.setSpeechRefinementEnabled(true)
        _ = await orch.dispatch(.finalTranscript("And compare LoRA loss."))
        XCTAssertEqual(captureSpy.count, 1)
        let call2 = harnessSpy.lastRefineCall
        XCTAssertEqual(call2?.cursor.interfaceKind, .chatComposer)
        XCTAssertTrue(call2?.cursor.precedingText.contains("First spoken chunk.") == true)
        XCTAssertTrue(call2?.focusedWindowContext.contains("Qwen3 LoRA adapter") == true)

        // 3. Focus switch clears rolling continuity so old window speech never leaks into the new window.
        cursorSpy.cursor = CursorContext(
            appName: "Notes",
            bundleIdentifier: "com.apple.Notes",
            windowTitle: "Grocery List",
            elementRole: "AXTextArea",
            precedingText: "",
            isEditable: true,
            isTerminalOrAgentPrompt: false,
            windowBounds: CodableRect(x: 100, y: 100, width: 600, height: 500),
            windowID: 888
        )
        await orch.handleFocusChange(FocusChangeEvent(trigger: .focusedWindowChanged, bundleIdentifier: "com.apple.Notes", appName: "Notes"))
        _ = await orch.dispatch(.finalTranscript("Buy milk."))
        let call3 = harnessSpy.lastRefineCall
        XCTAssertFalse(call3?.cursor.precedingText.contains("First spoken chunk.") == true)
        XCTAssertEqual(call3?.cursor.interfaceKind, .proseDocument)
    }
}

private final class DateBox: @unchecked Sendable {
    var now: Date
    init(_ now: Date) { self.now = now }
}

private final class ContextSpyScreenCapture: ScreenCaptureProvider, @unchecked Sendable {
    private let lock = NSLock()
    private let pngData: Data?
    private var _count = 0
    init(pngData: Data?) { self.pngData = pngData }
    var count: Int { lock.withLock { _count } }
    func captureWindowPNG(windowID: Int) async -> ImageAttachmentPayload? {
        lock.withLock { _count += 1 }
        return pngData.map { ImageAttachmentPayload(pngData: $0, label: "win-\(windowID)") }
    }
    func captureFrontmostWindowPNG() async -> ImageAttachmentPayload? {
        lock.withLock { _count += 1 }
        return pngData.map { ImageAttachmentPayload(pngData: $0, label: "front") }
    }
}

private struct ContextStubOCR: VisionOCRRecognizing {
    let elements: [GUIElementSnapshot]
    func recognizeTextElements(in cgImage: CGImage, windowBounds: CodableRect, minimumConfidence: Float) throws -> [GUIElementSnapshot] {
        elements
    }
}

private struct ContextThrowingOCR: VisionOCRRecognizing {
    func recognizeTextElements(in cgImage: CGImage, windowBounds: CodableRect, minimumConfidence: Float) throws -> [GUIElementSnapshot] {
        throw NSError(domain: "ContextThrowingOCR", code: 99)
    }
}

private final class MutableCursorInspector: CursorInspector, @unchecked Sendable {
    private let lock = NSLock()
    private var _cursor: CursorContext
    init(cursor: CursorContext) { self._cursor = cursor }
    var cursor: CursorContext {
        get { lock.withLock { _cursor } }
        set { lock.withLock { _cursor = newValue } }
    }
    func isAccessibilityTrusted() -> Bool { true }
    func inspectFocusedCursor() async -> CursorContext { cursor }
}

private final class ContextSpyHarness: ExecutionHarnessProtocol, @unchecked Sendable {
    struct RefineCall: Sendable {
        let cursor: CursorContext
        let vocabulary: [String]
        let focusedWindowContext: String
    }
    private let lock = NSLock()
    private var _lastRefineCall: RefineCall?
    var lastRefineCall: RefineCall? { lock.withLock { _lastRefineCall } }

    func refineSpeech(
        rawTranscript: String,
        cursor: CursorContext,
        vocabulary: [String]
    ) async -> (result: RefinedSpeechResult, span: HarnessStepSpan) {
        await refineSpeech(
            rawTranscript: rawTranscript,
            cursor: cursor,
            vocabulary: vocabulary,
            focusedWindowContext: ""
        )
    }

    func refineSpeech(
        rawTranscript: String,
        cursor: CursorContext,
        vocabulary: [String],
        focusedWindowContext: String
    ) async -> (result: RefinedSpeechResult, span: HarnessStepSpan) {
        lock.withLock {
            _lastRefineCall = RefineCall(
                cursor: cursor,
                vocabulary: vocabulary,
                focusedWindowContext: focusedWindowContext
            )
        }
        let result = RefinedSpeechResult(
            rawText: rawTranscript,
            cleanedText: rawTranscript,
            isMeaningfulSpeech: true,
            removedFillersCount: 0,
            detectedSelfCorrection: false,
            usedOfflineFallback: false
        )
        let span = HarnessStepSpan(
            stage: "speech_refinement",
            contractID: "speech_refinement",
            contractHash: "test",
            backendName: "ContextSpyHarness",
            attemptCount: 1,
            repairTriggered: false,
            validationIssues: [],
            latencyMs: 0.1,
            usedFallback: false,
            circuitTrippedBackends: []
        )
        return (result, span)
    }

    func routeIntent(
        rawTranscript: String,
        refinedSpeech: RefinedSpeechResult,
        workspace: WorkspaceSnapshot,
        screenAttachment: ImageAttachmentPayload?
    ) async -> (routed: RoutedSkydiveAction, span: HarnessStepSpan) {
        let action = RoutedSkydiveAction(
            decision: SkydiveIntentDecision(action: .dictate, dictationText: refinedSpeech.cleanedText),
            safety: CommandSafetyVerdict(effectiveSubmit: false)
        )
        let span = HarnessStepSpan(
            stage: "control_decision",
            contractID: "control_decision",
            contractHash: "test",
            backendName: "ContextSpyHarness",
            attemptCount: 1,
            repairTriggered: false,
            validationIssues: [],
            latencyMs: 0.1,
            usedFallback: false,
            circuitTrippedBackends: []
        )
        return (action, span)
    }
}

private struct ContextDummyBackend: StochasticModelBackend {
    let backendName = "ContextDummy"
    func checkHealth() async -> StochasticBackendStatus {
        StochasticBackendStatus(backendName: backendName, isAvailable: true, detail: "ok")
    }
    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        throw StochasticBackendError.invalidResponse("unused")
    }
}

private struct ContextDummySpeechInput: SpeechInputBackend {
    let backendName = "ContextSTT"
    func startListening(onEvent: @escaping @Sendable (SpeechInputEvent) -> Void) async throws {}
    func stopListening() async {}
}

private struct ContextDummySpeechOutput: SpeechOutputBackend {
    let backendName = "ContextTTS"
    var isSpeaking: Bool { false }
    func speak(_ text: String, rate: Float?) async {}
    func stopImmediately() async {}
}

private struct ContextDummyInjector: TextInjector {
    func inject(text: String, submit: Bool, cursor: CursorContext) async throws -> TextInjectionResult {
        TextInjectionResult(method: .pasteboardCmdV, submittedReturn: submit, restoredPasteboard: true)
    }
    func submitCurrentInput() async throws -> TextInjectionResult {
        TextInjectionResult(method: .submitReturnOnly, submittedReturn: true, restoredPasteboard: false)
    }
}

private struct ContextDummyTerminalProvider: TerminalSurfaceProvider {
    func listTerminalTabs() async -> [TerminalTabSnapshot] { [] }
    func focusWindow(windowID: Int, tabIndex: Int?, appBundleID: String?) async -> CodableRect? { nil }
    func openCommandInNewTerminalTab(command: String) async throws {}
}

private struct ContextDummyAntigravityClient: AntigravitySessionClient {
    func listSessions(limit: Int, includeArchived: Bool) async -> [AntigravitySessionSnapshot] { [] }
    func getSession(conversationID: String) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: conversationID, title: "Stub")
    }
    func createSession(title: String?, prompt: String?, tags: [String]) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: "conv-new", title: title ?? "New")
    }
    func updateSession(conversationID: String, title: String?, pinned: Bool?, starred: Bool?, archived: Bool?) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: conversationID, title: title ?? "Updated")
    }
    func buildResumeCommand(conversationID: String?) -> String { "agy" }
}
