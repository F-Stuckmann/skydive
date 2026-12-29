import Foundation
import XCTest
@testable import SkydiveCore

final class WindowContextSummarizerTests: XCTestCase {
    // MARK: - 1. Change Detector Edge Cases

    func testWindowContextChangeDetectorIgnoresVolatileTelemetryAndDetectsTopicShift() {
        // Empty and identical strings report zero meaningful change
        XCTAssertFalse(WindowContextChangeDetector.hasMeaningfulChange(previousNormalized: "", newNormalized: ""))
        XCTAssertTrue(WindowContextChangeDetector.hasMeaningfulChange(previousNormalized: "", newNormalized: "socratic dag"))
        XCTAssertTrue(WindowContextChangeDetector.hasMeaningfulChange(previousNormalized: "socratic dag", newNormalized: ""))

        let base = "in socratic-dag the bank node tracks live register count with sum aggregation over readers"
        let withJitter = "in socratic-dag 13:18:42 the bank node 68.4% tracks live register count 24.5 GiB 0.2W with sum aggregation over readers 145ms"
        let normBase = WindowContextChangeDetector.normalizeForDiff(base)
        let normJitter = WindowContextChangeDetector.normalizeForDiff(withJitter)
        XCTAssertEqual(normBase, normJitter, "Volatile timestamps, percentages, memory and power readouts must normalize identically")
        XCTAssertFalse(WindowContextChangeDetector.hasMeaningfulChange(previousNormalized: normBase, newNormalized: normJitter))

        // Small single-token addition remains above 0.85 Jaccard similarity
        let tinyEdit = "in socratic-dag the bank node tracks live register count with sum aggregation over readers now"
        XCTAssertFalse(WindowContextChangeDetector.hasMeaningfulChange(
            previousNormalized: normBase,
            newNormalized: WindowContextChangeDetector.normalizeForDiff(tinyEdit),
            similarityThreshold: 0.85
        ))

        // Genuine topic shift triggers meaningful change
        let topicShift = "switch to google colab syncing logs and restart the remote kaktus worker"
        XCTAssertTrue(WindowContextChangeDetector.hasMeaningfulChange(
            previousNormalized: normBase,
            newNormalized: WindowContextChangeDetector.normalizeForDiff(topicShift),
            similarityThreshold: 0.85
        ))

        // Jaccard boundary cases
        XCTAssertEqual(WindowContextChangeDetector.tokenJaccardSimilarity("", ""), 1.0, accuracy: 1e-9)
        XCTAssertEqual(WindowContextChangeDetector.tokenJaccardSimilarity("alpha beta", ""), 0.0, accuracy: 1e-9)
        XCTAssertEqual(WindowContextChangeDetector.tokenJaccardSimilarity("alpha beta", "alpha gamma"), 1.0 / 3.0, accuracy: 1e-9)
    }

    // MARK: - 2. Caching, LRU, TTL, Glossary Invalidation, Resilience & Sanitization Edge Cases

    func testWindowContextSummarizerCachingLRUAndInvalidation() async {
        final class ClockBox: @unchecked Sendable {
            private let lock = NSLock()
            var now: Date
            init(_ start: Date) { self.now = start }
            func current() -> Date { lock.withLock { now } }
            func advance(by seconds: TimeInterval) { lock.withLock { now = now.addingTimeInterval(seconds) } }
        }
        final class Counter: @unchecked Sendable {
            private let lock = NSLock()
            var value = 0
            var capturedMaxTokens: [Int] = []
            @discardableResult func next(maxTokens: Int) -> Int {
                lock.withLock {
                    value += 1
                    capturedMaxTokens.append(maxTokens)
                    return value
                }
            }
            var current: Int { lock.withLock { value } }
            var maxTokensHistory: [Int] { lock.withLock { capturedMaxTokens } }
        }

        let clock = ClockBox(Date(timeIntervalSince1970: 1_000))
        let callCounter = Counter()
        let backend = MockStochasticBackend(behavior: .handler { _, req in
            let n = callCounter.next(maxTokens: req.maxTokens)
            let topic = req.userPrompt.contains("Colab") ? "Colab" : "DAG"
            return #"{"asrInitialContext":"Working on \#(topic) pass \#(n) with exact terms.","keyTerms":["\#(topic)","V1","V4"],"topicSummary":"\#(topic) summary"}"#
        })

        let summarizer = WindowContextSummarizer(
            backend: backend,
            similarityThreshold: 0.85,
            cacheTTLSeconds: 60.0,
            maxCachedWindows: 2,
            llmTimeoutSeconds: 2.0,
            nowProvider: { clock.current() }
        )

        // Empty input short-circuits without calling LLM
        let emptyRes = await summarizer.summarizeRawInput(
            WindowContextRawInput(appName: "Finder", windowTitle: "", rawWindowText: ""),
            focusSessionKey: "empty"
        )
        XCTAssertEqual(emptyRes.source, .emptyInput)
        XCTAssertEqual(callCounter.current, 0)

        // First call on Window A hits LLM
        let winA = WindowContextRawInput(appName: "Antigravity", windowTitle: "socratic-DAG", rawWindowText: "Nodes V1 and V4 communicate through bank node using sum aggregation.")
        let resA1 = await summarizer.summarizeRawInput(winA, focusSessionKey: "win-A")
        XCTAssertEqual(resA1.source, .llmGenerated)
        XCTAssertEqual(callCounter.current, 1)

        // Jitter-only change hits cache (0 extra LLM calls)
        let winAJitter = WindowContextRawInput(appName: "Antigravity", windowTitle: "socratic-DAG", rawWindowText: "13:19:05 | 71% | Nodes V1 and V4 communicate through bank node using sum aggregation. 0.5W")
        let resA2 = await summarizer.summarizeRawInput(winAJitter, focusSessionKey: "win-A")
        XCTAssertEqual(resA2.source, .cacheHit)
        XCTAssertEqual(resA2.summary, resA1.summary)
        XCTAssertEqual(callCounter.current, 1)

        // Glossary change invalidates cache
        let winAGlossary = WindowContextRawInput(appName: "Antigravity", windowTitle: "socratic-DAG", rawWindowText: winA.rawWindowText, userGlossary: ["sLSE"])
        let resA3 = await summarizer.summarizeRawInput(winAGlossary, focusSessionKey: "win-A")
        XCTAssertEqual(resA3.source, .llmGenerated)
        XCTAssertEqual(callCounter.current, 2)

        // Multi-window LRU: Window B added (cache: A, B), revisit A hits cache (LRU moves A newest),
        // add Window C evicts B (cache: A, C)
        let winB = WindowContextRawInput(appName: "Terminal", windowTitle: "Colab", rawWindowText: "Google Colab T4 instance syncing training checkpoints.")
        let resB = await summarizer.summarizeRawInput(winB, focusSessionKey: "win-B")
        XCTAssertEqual(resB.source, .llmGenerated)
        XCTAssertEqual(callCounter.current, 3)

        clock.advance(by: 5.0)
        let resARevisit = await summarizer.summarizeRawInput(winAGlossary, focusSessionKey: "win-A")
        XCTAssertEqual(resARevisit.source, .cacheHit)
        XCTAssertEqual(callCounter.current, 3)

        clock.advance(by: 5.0)
        let winC = WindowContextRawInput(appName: "Notes", windowTitle: "Draft", rawWindowText: "Writing documentation for Whisper ANE roofline metrics.")
        _ = await summarizer.summarizeRawInput(winC, focusSessionKey: "win-C")
        XCTAssertEqual(callCounter.current, 4)

        let m = await summarizer.metrics()
        XCTAssertEqual(m.cachedWindowCount, 2)
        let cachedB = await summarizer.cachedSummary(for: "win-B")
        XCTAssertNil(cachedB, "LRU must evict oldest window B after A was revisited")

        // TTL expiry refreshes A
        clock.advance(by: 120.0)
        let resAExpired = await summarizer.summarizeRawInput(winAGlossary, focusSessionKey: "win-A")
        XCTAssertEqual(resAExpired.source, .llmGenerated)
        XCTAssertEqual(callCounter.current, 5)
        XCTAssertTrue(callCounter.maxTokensHistory.allSatisfy { $0 >= 256 }, "Summarizer must allocate >= 256 tokens to avoid truncating dense keyTerms JSON")
    }

    func testWindowContextSummarizerFallbackOnFailureAndSanitization() async {
        final class FailSwitch: @unchecked Sendable {
            private let lock = NSLock()
            var shouldFail = true
            func get() -> Bool { lock.withLock { shouldFail } }
            func set(_ v: Bool) { lock.withLock { shouldFail = v } }
        }
        let failSwitch = FailSwitch()
        let backend = MockStochasticBackend(behavior: .handler { _, _ in
            if failSwitch.get() {
                return "not valid json at all"
            }
            let longProse = String(repeating: "`sum aggregation` **V1** ", count: 25)
            let manyTerms = (0..<25).map { "\"Term\($0)\"" }.joined(separator: ",")
            return "{\"asrInitialContext\":\"\(longProse)\",\"keyTerms\":[\(manyTerms),\"Term0\",\"a\"],\"topicSummary\":\"  Topic   Line  \"}"
        })

        let summarizer = WindowContextSummarizer(backend: backend, llmTimeoutSeconds: 1.0)
        let input1 = WindowContextRawInput(appName: "App", windowTitle: "T", rawWindowText: "First content about socratic-DAG")

        // No cache + LLM failure -> .llmFailed with empty summary (never throws)
        let failedCold = await summarizer.summarizeRawInput(input1, focusSessionKey: "w1")
        XCTAssertEqual(failedCold.source, .llmFailed)
        XCTAssertEqual(failedCold.summary, .empty)

        // Succeed -> sanitized and clamped
        failSwitch.set(false)
        let ok = await summarizer.summarizeRawInput(input1, focusSessionKey: "w1")
        XCTAssertEqual(ok.source, .llmGenerated)
        XCTAssertLessThanOrEqual(ok.summary.asrInitialContext.count, 320)
        XCTAssertFalse(ok.summary.asrInitialContext.contains("`"))
        XCTAssertFalse(ok.summary.asrInitialContext.contains("*"))
        XCTAssertEqual(ok.summary.keyTerms.count, 16)
        XCTAssertEqual(ok.summary.topicSummary, "Topic Line")

        // Meaningful change + LLM failure -> returns prior cached summary cleanly (.fallbackCached)
        failSwitch.set(true)
        let input2 = WindowContextRawInput(appName: "App", windowTitle: "T", rawWindowText: "Completely new topic about Google Colab GPU workers")
        let fallback = await summarizer.summarizeRawInput(input2, focusSessionKey: "w1")
        XCTAssertEqual(fallback.source, .fallbackCached)
        XCTAssertEqual(fallback.summary, ok.summary)
    }

    // MARK: - 3. Prompt-Echo Guard Edge Cases

    func testWhisperPromptEchoGuardCatchesLeaksWithoutFalsePositives() {
        let promptList = "Parakeet, Canary, Skydive, Antigravity, Google Colab"
        let promptProse = "In socratic-DAG, virtual register nodes V1 and V4 communicate through the shared bank node using sum aggregation."

        // Empty / single-word edge cases
        XCTAssertFalse(WhisperHallucinationGuard.isLikelyPromptEcho(transcript: "", promptText: promptList))
        XCTAssertFalse(WhisperHallucinationGuard.isLikelyPromptEcho(transcript: "Skydive", promptText: promptList))
        XCTAssertFalse(WhisperHallucinationGuard.isLikelyPromptEcho(transcript: "Parakeet, Canary", promptText: ""))

        // Verbatim leaked prompt list & substring prose MUST be caught
        XCTAssertTrue(WhisperHallucinationGuard.isLikelyPromptEcho(
            transcript: "Parakeet, Canary, Skydive, Antigravity,",
            promptText: promptList
        ))
        XCTAssertTrue(WhisperHallucinationGuard.isLikelyPromptEcho(
            transcript: "nodes V1 and V4 communicate through the shared bank node",
            promptText: promptProse
        ))

        // Genuine speech sharing domain terms MUST NOT false-positive
        XCTAssertFalse(WhisperHallucinationGuard.isLikelyPromptEcho(
            transcript: "It can do so with a sum aggregation without any normalization afterwards to get the current live register count.",
            promptText: promptProse
        ))
        XCTAssertFalse(WhisperHallucinationGuard.isLikelyPromptEcho(
            transcript: "How is Google Colab doing right now?",
            promptText: promptList
        ))
    }

    // MARK: - 4. Orchestrator Integration (Pushes Summary, Clears on Focus Switch)

    func testOrchestratorPushesLLMWindowContextSummaryAndClearsOnFocusSwitch() async {
        final class ContextRecordingSpeechMock: SpeechInputBackend, @unchecked Sendable {
            let backendName = "ContextRecordingSpeechMock"
            private let lock = NSLock()
            var pushedPrompts: [(prompt: String?, terms: [String])] = []

            func startListening(onEvent: @escaping @Sendable (SpeechInputEvent) -> Void) async throws {}
            func stopListening() async {}
            func updateInitialContextPrompt(_ contextPrompt: String?, keyTerms: [String]) async {
                lock.withLock {
                    pushedPrompts.append((contextPrompt, keyTerms))
                }
            }
            func snapshot() -> [(prompt: String?, terms: [String])] {
                lock.withLock { pushedPrompts }
            }
        }

        final class CursorBoxMock: CursorInspector, @unchecked Sendable {
            private let lock = NSLock()
            var cursor: CursorContext
            init(_ initial: CursorContext) { self.cursor = initial }
            func set(_ next: CursorContext) { lock.withLock { cursor = next } }
            func inspectFocusedCursor() async -> CursorContext { lock.withLock { cursor } }
            func isAccessibilityTrusted() -> Bool { true }
        }

        let cursorMock = CursorBoxMock(CursorContext(
            appName: "Antigravity",
            bundleIdentifier: "com.google.antigravity",
            windowTitle: "socratic-DAG",
            elementRole: "AXTextArea",
            precedingText: "Nodes V1 and V4 communicate through bank node using sum aggregation.",
            isEditable: true,
            isTerminalOrAgentPrompt: true,
            windowID: 101
        ))
        let speechMock = ContextRecordingSpeechMock()
        let llmMock = MockStochasticBackend(behavior: .handler { _, req in
            if req.userPrompt.contains("socratic-DAG") {
                return #"{"asrInitialContext":"Discussing V1 and V4 bank node sum aggregation in socratic-DAG.","keyTerms":["V1","V4","sum aggregation"],"topicSummary":"socratic-DAG"}"#
            }
            return #"{"asrInitialContext":"Checking Google Colab worker status via macq.","keyTerms":["Google Colab","macq"],"topicSummary":"Colab"}"#
        })
        let summarizer = WindowContextSummarizer(backend: llmMock)

        let orchestrator = await MainActor.run {
            SkydiveOrchestrator(
                backend: llmMock,
                speechInput: speechMock,
                speechOutput: SilentSpeechOutputMock(),
                cursorInspector: cursorMock,
                textInjector: SpyTextInjectorMock(),
                terminalProvider: EmptyTerminalProviderMock(),
                antigravityClient: EmptyAntigravityClientMock(),
                screenCapture: nil,
                windowContextSummarizer: summarizer,
                flightRecorder: InteractionFlightRecorder(
                    rootDirectory: FileManager.default.temporaryDirectory
                        .appendingPathComponent("skydive-wcs-orch-\(UUID().uuidString)")
                ),
                initialDeliveryMode: .directCursorDictation,
                initialSpeechRefinementEnabled: false
            )
        }

        // First focus triggers summarizer and pushes prose to speechInput
        await orchestrator.handleFocusChange()
        try? await Task.sleep(nanoseconds: 120_000_000)

        let summary1 = await MainActor.run { orchestrator.state.activeWindowContextSummary }
        XCTAssertTrue(summary1.contains("sum aggregation"))
        let pushed1 = speechMock.snapshot()
        XCTAssertEqual(pushed1.last?.prompt, "Discussing V1 and V4 bank node sum aggregation in socratic-DAG.")

        // Switching to a second window refreshes context cleanly
        cursorMock.set(CursorContext(
            appName: "Terminal",
            bundleIdentifier: "com.apple.Terminal",
            windowTitle: "mac-work-scheduler",
            elementRole: "AXTextArea",
            precedingText: "Checking Google Colab worker status via macq.",
            isEditable: true,
            isTerminalOrAgentPrompt: true,
            windowID: 202
        ))
        await orchestrator.handleFocusChange()
        try? await Task.sleep(nanoseconds: 120_000_000)

        let summary2 = await MainActor.run { orchestrator.state.activeWindowContextSummary }
        XCTAssertTrue(summary2.contains("Google Colab"))
        let pushed2 = speechMock.snapshot()
        XCTAssertEqual(pushed2.last?.prompt, "Checking Google Colab worker status via macq.")
    }

    func testMetalDecodeBackendConfigurationForContextSummarizerEdgeCases() throws {
        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("skydive-ctx-cfg-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpDir) }

        let fakeBin = tmpDir.appendingPathComponent("qwen3_metal_single_encoder")
        try Data("#!/bin/sh\n".utf8).write(to: fakeBin)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: fakeBin.path)

        let fakeTok = tmpDir.appendingPathComponent("tokenizer.json")
        try Data("{}".utf8).write(to: fakeTok)

        // Explicit nonexistent override returns nil cleanly
        let missing = MetalDecodeBackendConfiguration.forContextSummarizer(environment: [
            "SKYDIVE_METAL_DECODE_BIN": fakeBin.path,
            "SKYDIVE_CONTEXT_LLM_TOKENIZER": fakeTok.path,
            "SKYDIVE_CONTEXT_LLM_WEIGHTS": "/nonexistent/context-weights.bin",
        ])
        XCTAssertNil(missing)

        // Explicit existing override resolves cleanly without depending on local developer artifacts
        let tmpFile = tmpDir.appendingPathComponent("context-weights.bin")
        try Data([0x01]).write(to: tmpFile)

        let resolved = MetalDecodeBackendConfiguration.forContextSummarizer(environment: [
            "SKYDIVE_METAL_DECODE_BIN": fakeBin.path,
            "SKYDIVE_CONTEXT_LLM_TOKENIZER": fakeTok.path,
            "SKYDIVE_CONTEXT_LLM_WEIGHTS": tmpFile.path,
        ])
        XCTAssertEqual(resolved?.weightsPath, tmpFile.path)
        XCTAssertEqual(resolved?.binaryPath, fakeBin.path)
        XCTAssertEqual(resolved?.tokenizerPath, fakeTok.path)
    }

    func testWindowContextBudgetClampingPersistenceAndDynamicSizingEdgeCases() async {
        // 1. Clamping edge cases
        XCTAssertEqual(WindowContextBudget.clamp(-100), WindowContextBudget.minCharacters)
        XCTAssertEqual(WindowContextBudget.clamp(0), WindowContextBudget.minCharacters)
        XCTAssertEqual(WindowContextBudget.clamp(WindowContextBudget.minCharacters - 1), WindowContextBudget.minCharacters)
        XCTAssertEqual(WindowContextBudget.clamp(WindowContextBudget.minCharacters), WindowContextBudget.minCharacters)
        XCTAssertEqual(WindowContextBudget.clamp(WindowContextBudget.defaultMaxCharacters), WindowContextBudget.defaultMaxCharacters)
        XCTAssertEqual(WindowContextBudget.clamp(WindowContextBudget.maxCharacters), WindowContextBudget.maxCharacters)
        XCTAssertEqual(WindowContextBudget.clamp(WindowContextBudget.maxCharacters + 5_000), WindowContextBudget.maxCharacters)
        XCTAssertGreaterThan(WindowContextBudget.estimatedTokens(forCharacters: 2_400), 0)

        // 2. Isolated UserDefaults persistence edge cases
        let suiteName = "skydive.window-context-budget.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        XCTAssertEqual(WindowContextBudget.loadPersistedMaxCharacters(from: defaults), WindowContextBudget.defaultMaxCharacters)
        defaults.set(0, forKey: WindowContextBudget.userDefaultsKey)
        XCTAssertEqual(WindowContextBudget.loadPersistedMaxCharacters(from: defaults), WindowContextBudget.defaultMaxCharacters)
        defaults.set(-50, forKey: WindowContextBudget.userDefaultsKey)
        XCTAssertEqual(WindowContextBudget.loadPersistedMaxCharacters(from: defaults), WindowContextBudget.defaultMaxCharacters)
        defaults.set(99_999, forKey: WindowContextBudget.userDefaultsKey)
        XCTAssertEqual(WindowContextBudget.loadPersistedMaxCharacters(from: defaults), WindowContextBudget.maxCharacters)

        WindowContextBudget.persistMaxCharacters(3_200, to: defaults)
        XCTAssertEqual(WindowContextBudget.loadPersistedMaxCharacters(from: defaults), 3_200)
        WindowContextBudget.persistMaxCharacters(10, to: defaults)
        XCTAssertEqual(WindowContextBudget.loadPersistedMaxCharacters(from: defaults), WindowContextBudget.minCharacters)

        // 3. Dynamic resizing updates summarizer, invalidates cache, and respects >2,400 chars
        final class PromptRecorder: @unchecked Sendable {
            private let lock = NSLock()
            var prompts: [String] = []
            func append(_ p: String) { lock.withLock { prompts.append(p) } }
            func snapshot() -> [String] { lock.withLock { prompts } }
        }
        let recorder = PromptRecorder()
        let backend = MockStochasticBackend(behavior: .handler { _, req in
            recorder.append(req.userPrompt)
            return #"{"asrInitialContext":"Working on metal shader prefill.","keyTerms":["Q4_G64"],"topicSummary":"Metal"}"#
        })
        let summarizer = WindowContextSummarizer(backend: backend)
        let initialCap = await summarizer.currentMaxRawCharacters()
        XCTAssertEqual(initialCap, WindowContextBudget.defaultMaxCharacters)

        let longText = "START_MARKER " + String(repeating: "A", count: 3_400) + " END_MARKER"
        let input = WindowContextRawInput(appName: "Xcode", windowTitle: "kernel.mm", rawWindowText: longText)

        let r1 = await summarizer.summarizeRawInput(input, focusSessionKey: "win-size")
        XCTAssertEqual(r1.source, .llmGenerated)
        XCTAssertFalse(recorder.snapshot().last?.contains("START_MARKER") ?? true, "2,400 char cap must clip START_MARKER")

        // Increasing to 3,600 clears cache and allows full >2,400 char text through without premature clamping
        await summarizer.setMaxRawCharacters(3_600)
        let updatedCap = await summarizer.currentMaxRawCharacters()
        XCTAssertEqual(updatedCap, 3_600)
        let cachedAfterResize = await summarizer.cachedSummary(for: "win-size")
        XCTAssertNil(cachedAfterResize, "Resizing context budget must invalidate cached summaries")

        let r2 = await summarizer.summarizeRawInput(input, focusSessionKey: "win-size")
        XCTAssertEqual(r2.source, .llmGenerated)
        XCTAssertTrue(recorder.snapshot().last?.contains("START_MARKER") ?? false, "3,600 char budget must retain START_MARKER")
        XCTAssertTrue(recorder.snapshot().last?.contains("END_MARKER") ?? false)

        // 4. Orchestrator propagates clamped size to state & summarizer without touching standard defaults
        let orchestrator = await MainActor.run {
            SkydiveOrchestrator(
                backend: backend,
                speechInput: DummyNoopSpeechInputMock(),
                speechOutput: SilentSpeechOutputMock(),
                textInjector: SpyTextInjectorMock(),
                terminalProvider: EmptyTerminalProviderMock(),
                antigravityClient: EmptyAntigravityClientMock(),
                screenCapture: nil,
                windowContextSummarizer: summarizer,
                flightRecorder: InteractionFlightRecorder(
                    rootDirectory: FileManager.default.temporaryDirectory
                        .appendingPathComponent("skydive-wcs-budget-\(UUID().uuidString)")
                ),
                initialDeliveryMode: .directCursorDictation,
                initialSpeechRefinementEnabled: false
            )
        }
        await MainActor.run {
            orchestrator.setWindowContextMaxCharacters(99_999, persistTo: nil)
        }
        let orchStateChars = await MainActor.run { orchestrator.state.windowContextMaxCharacters }
        XCTAssertEqual(orchStateChars, WindowContextBudget.maxCharacters)
        try? await Task.sleep(nanoseconds: 80_000_000)
        let summarizerCapAfterOrch = await summarizer.currentMaxRawCharacters()
        XCTAssertEqual(summarizerCapAfterOrch, WindowContextBudget.maxCharacters)
    }
}

private final class DummyNoopSpeechInputMock: SpeechInputBackend, @unchecked Sendable {
    let backendName = "DummyNoopSpeechInputMock"
    func startListening(onEvent: @escaping @Sendable (SpeechInputEvent) -> Void) async throws {}
    func stopListening() async {}
}

private final class SilentSpeechOutputMock: SpeechOutputBackend, @unchecked Sendable {
    let backendName = "SilentMock"
    var isSpeaking: Bool { get async { false } }
    func speak(_ text: String, rate: Float?) async {}
    func stopImmediately() async {}
}

private final class SpyTextInjectorMock: TextInjector, @unchecked Sendable {
    func inject(text: String, submit: Bool, cursor: CursorContext) async throws -> TextInjectionResult {
        TextInjectionResult(method: .pasteboardCmdV, submittedReturn: submit, restoredPasteboard: true)
    }
    func submitCurrentInput() async throws -> TextInjectionResult {
        TextInjectionResult(method: .submitReturnOnly, submittedReturn: true, restoredPasteboard: true)
    }
}

private struct EmptyTerminalProviderMock: TerminalSurfaceProvider {
    func listTerminalTabs() async -> [TerminalTabSnapshot] { [] }
    func focusWindow(windowID: Int, tabIndex: Int?, appBundleID: String?) async -> CodableRect? { nil }
    func openCommandInNewTerminalTab(command: String) async throws {}
}

private struct EmptyAntigravityClientMock: AntigravitySessionClient {
    func listSessions(limit: Int, includeArchived: Bool) async -> [AntigravitySessionSnapshot] { [] }
    func getSession(conversationID: String) async throws -> AntigravitySessionSnapshot { throw AntigravityClientError.notConfigured }
    func createSession(title: String?, prompt: String?, tags: [String]) async throws -> AntigravitySessionSnapshot { throw AntigravityClientError.notConfigured }
    func updateSession(conversationID: String, title: String?, pinned: Bool?, starred: Bool?, archived: Bool?) async throws -> AntigravitySessionSnapshot { throw AntigravityClientError.notConfigured }
    func buildResumeCommand(conversationID: String?) -> String { "agy" }
}
