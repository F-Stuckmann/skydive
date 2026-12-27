import Foundation
import XCTest
@testable import SkydiveCore

final class CustomVocabularyAndLLMCleanupTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-vocab-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    // MARK: - 1. CustomVocabularyStore Edge Cases

    func testCustomVocabularyStorePersistenceDeduplicationCasingAndCommentPreservation() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fileURL = dir.appendingPathComponent("nested/vocabulary.txt")
        let store = CustomVocabularyStore(fileURL: fileURL)

        // Missing file loads empty without crashing
        XCTAssertTrue(store.loadTerms().isEmpty)

        // ensureFileExists creates parent directories + header comments
        let createdURL = try store.ensureFileExists()
        XCTAssertEqual(createdURL, fileURL)
        XCTAssertTrue(FileManager.default.fileExists(atPath: fileURL.path))
        XCTAssertTrue(store.loadTerms().isEmpty)

        // Empty / whitespace / comment-only input adds nothing
        let emptyAdd = try store.addTerms(from: "   \n , ; # comment only  ")
        XCTAssertTrue(emptyAdd.added.isEmpty)
        XCTAssertTrue(emptyAdd.terms.isEmpty)

        // Batch add with commas, semicolons, newlines, multi-word phrases, and duplicates
        let batch = try store.addTerms(from: "llm, LLMs; Qwen3-ASR\nGoogle Colab,  macq , LLM")
        XCTAssertEqual(batch.terms, ["llm", "LLMs", "Qwen3-ASR", "Google Colab", "macq"])
        XCTAssertEqual(batch.added, ["llm", "LLMs", "Qwen3-ASR", "Google Colab", "macq"])

        // Re-adding with updated casing updates stored casing in place without duplicating
        let recased = try store.addTerm("LLM")
        XCTAssertTrue(recased.added)
        XCTAssertEqual(recased.terms, ["LLM", "LLMs", "Qwen3-ASR", "Google Colab", "macq"])

        // Exact duplicate returns added == false
        let dup = try store.addTerm("LLM")
        XCTAssertFalse(dup.added)
        XCTAssertEqual(dup.terms.count, 5)

        // Leading header comments remain intact on disk
        let rawOnDisk = try String(contentsOf: fileURL, encoding: .utf8)
        XCTAssertTrue(rawOnDisk.contains("# Skydive Custom Vocabulary"))

        // Case-insensitive removal & removing missing term
        let removed = try store.removeTerm("google colab")
        XCTAssertTrue(removed.removed)
        XCTAssertEqual(removed.terms, ["LLM", "LLMs", "Qwen3-ASR", "macq"])

        let removeMissing = try store.removeTerm("NonExistentTerm")
        XCTAssertFalse(removeMissing.removed)
        XCTAssertEqual(removeMissing.terms.count, 4)

        // Overly long junk strings (>80 chars) are rejected safely
        let tooLong = String(repeating: "a", count: 85)
        let longRes = try store.addTerm(tooLong)
        XCTAssertFalse(longRes.added)
        XCTAssertEqual(longRes.terms.count, 4)
    }

    // MARK: - 2. Curator Vocabulary Suggestions Edge Cases

    func testCustomVocabularySuggestionsHandleAcronymsCasingPunctuationAndExistingTerms() {
        // Empty or identical transcripts yield no suggestions
        XCTAssertTrue(CustomVocabularyStore.suggestNewTerms(fromHypothesis: "", corrected: "").isEmpty)
        XCTAssertTrue(CustomVocabularyStore.suggestNewTerms(fromHypothesis: "hello world", corrected: "hello world").isEmpty)

        // Mis-transcribed acronym + common words filtered
        let acronymSuggestions = CustomVocabularyStore.suggestNewTerms(
            fromHypothesis: "For example, LMs often get mis spelled.",
            corrected: "For example, LLMs often get mis-spelled with (Qwen3-ASR)!"
        )
        XCTAssertTrue(acronymSuggestions.contains("LLMs"), "Expected LLMs in \(acronymSuggestions)")
        XCTAssertTrue(acronymSuggestions.contains("Qwen3-ASR"), "Expected Qwen3-ASR in \(acronymSuggestions)")
        XCTAssertFalse(acronymSuggestions.contains("For"))
        XCTAssertFalse(acronymSuggestions.contains("sometimes"))

        // Casing-only acronym upgrade ("llm" -> "LLM") should be suggested
        let casingSuggestions = CustomVocabularyStore.suggestNewTerms(
            fromHypothesis: "the llm runs on ane",
            corrected: "the LLM runs on ANE"
        )
        XCTAssertEqual(casingSuggestions, ["LLM", "ANE"])

        // Existing saved terms are excluded case-insensitively and maxSuggestions is capped
        let filtered = CustomVocabularyStore.suggestNewTerms(
            fromHypothesis: "use lms on mac queue with sky dive",
            corrected: "use LLMs on macq with Skydive and Antigravity",
            existingTerms: ["llms", "macq"],
            maxSuggestions: 1
        )
        XCTAssertEqual(filtered, ["Skydive"])
    }

    // MARK: - 3. Verbatim Glossary Preservation in ContextualVocabularyBuilder

    func testContextualVocabularyBuilderPreservesMultiWordGlossaryAndShortAcronymsVerbatim() {
        let workspace = WorkspaceSnapshot(
            cursor: CursorContext(
                appName: "Terminal",
                bundleIdentifier: "com.apple.Terminal",
                windowTitle: "skydive — swift test"
            )
        )
        let glossary = ["LLM", "LLMs", "Command Code", "SwiftUI MenuBarExtra"]
        let extracted = ContextualVocabularyBuilder.extract(
            from: workspace,
            userGlossary: glossary,
            maxTerms: 12
        )

        XCTAssertEqual(Array(extracted.prefix(4)), glossary)

        let windowPrompt = ContextualVocabularyBuilder.buildFocusedWindowContextPrompt(
            from: workspace,
            userGlossary: glossary
        )
        XCTAssertTrue(windowPrompt.contains("LLM"))
        XCTAssertTrue(windowPrompt.contains("Command Code"))
    }

    // MARK: - 4. LLM Cleanup Context & Vocabulary Prompt Contract

    func testSpeechRefinementPromptIncludesFocusedWindowContextSelectedTextAndVocabRepairRule() {
        let registry = CanonicalPromptContractRegistry.shared
        let instructions = registry.speechRefinementContract.systemInstructions

        XCTAssertTrue(
            instructions.localizedCaseInsensitiveContains("Workspace Vocabulary Hints")
                && instructions.localizedCaseInsensitiveContains("Focused Window Context"),
            "Speech refinement contract must instruct using both vocabulary hints and focused window context"
        )

        let cursor = CursorContext(
            appName: "Terminal",
            bundleIdentifier: "com.apple.Terminal",
            windowTitle: "skydive — agy",
            selectedText: "StochasticSpeechRefiner",
            precedingText: "Testing custom vocabulary for ",
            isEditable: true,
            isTerminalOrAgentPrompt: true
        )
        let focusedContext = "skydive — agy\nLLM, LLMs, macq\nComparing Qwen3-1.7B LLM cleanup against raw ASR output."
        let prompt = registry.formatSpeechUserPrompt(
            rawTranscript: "LMs often get mis spelled",
            cursor: cursor,
            vocabulary: ["LLM", "LLMs", "macq"],
            focusedWindowContext: focusedContext
        )

        XCTAssertTrue(prompt.contains("Workspace Vocabulary Hints: LLM, LLMs, macq"))
        XCTAssertTrue(prompt.contains("Selected Text: StochasticSpeechRefiner"))
        XCTAssertTrue(prompt.contains("Focused Window Context:\n\(focusedContext)"))

        // Oversized focusedWindowContext must be safely clamped to budget
        let hugeContext = String(repeating: "contextword ", count: 300)
        let clampedPrompt = registry.formatSpeechUserPrompt(
            rawTranscript: "test",
            cursor: cursor,
            vocabulary: ["LLM"],
            focusedWindowContext: hugeContext
        )
        XCTAssertLessThanOrEqual(clampedPrompt.count, registry.budgetPolicy.maxPromptCharacters)
        XCTAssertTrue(clampedPrompt.contains("Focused Window Context:"))
    }

    // MARK: - 5. Orchestrator Live Vocabulary Sync + LLM Cleanup Context vs Raw Bypass

    @MainActor
    func testOrchestratorPushesCustomVocabularyLiveAndPassesContextToLLMCleanupWithoutDeterministicRawRewrite() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let vocabStore = CustomVocabularyStore(fileURL: dir.appendingPathComponent("vocabulary.txt"))
        let flightRecorder = InteractionFlightRecorder(rootDirectory: dir.appendingPathComponent("logs"))

        let speechInput = VocabTestSpeechInputMock()
        let llmBackend = CapturingSpeechRefineBackendMock(cleanedOutput: "LLMs often get mis-spelled.")
        let injector = VocabTestInjectorMock()
        let terminalTab = TerminalTabSnapshot(
            windowID: 42,
            tabIndex: 1,
            windowTitle: "skydive — vocabulary",
            isSelected: true,
            isFrontmost: true,
            visibleContents: "Reviewing LLM cleanup context flow for Qwen3-ASR and macq.",
            appBundleID: "com.apple.Terminal",
            appName: "Terminal"
        )
        let cursor = CursorContext(
            appName: "Terminal",
            bundleIdentifier: "com.apple.Terminal",
            windowTitle: "skydive — vocabulary",
            isEditable: true,
            isTerminalOrAgentPrompt: true
        )

        let orchestrator = SkydiveOrchestrator(
            backend: llmBackend,
            speechInput: speechInput,
            speechOutput: VocabTestSilentOutputMock(),
            cursorInspector: VocabTestCursorInspectorMock(cursor: cursor),
            textInjector: injector,
            terminalProvider: VocabTestTerminalProviderMock(tabs: [terminalTab]),
            antigravityClient: VocabTestEmptyAntigravityClient(),
            screenCapture: nil,
            flightRecorder: flightRecorder,
            benchmarksDirectory: dir.appendingPathComponent("benchmarks"),
            vocabularyStore: vocabStore,
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: true
        )

        _ = await orchestrator.refreshWorkspaceSnapshot()
        await orchestrator.handlePrimaryHotkey()
        XCTAssertTrue(orchestrator.state.isListening)

        // Adding custom vocabulary while listening immediately persists & updates orchestrator state for LLM cleanup
        let added = try await orchestrator.addCustomVocabularyTerms(from: "LLM, LLMs, Command Code")
        XCTAssertEqual(added, ["LLM", "LLMs", "Command Code"])
        XCTAssertEqual(orchestrator.state.customVocabularyTerms, ["LLM", "LLMs", "Command Code"])

        // With LLM Cleanup enabled, refineSpeech receives BOTH custom vocabulary hints AND focused window context
        _ = await orchestrator.processUtterance("LMs often get mis spelled")
        let capturedRequest = await llmBackend.lastRequest
        XCTAssertNotNil(capturedRequest)
        XCTAssertTrue(capturedRequest?.userPrompt.contains("Workspace Vocabulary Hints: LLM, LLMs, Command Code") == true)
        XCTAssertTrue(capturedRequest?.userPrompt.contains("Focused Window Context:") == true)
        XCTAssertTrue(capturedRequest?.userPrompt.contains("Reviewing LLM cleanup context flow") == true)

        // With LLM Cleanup disabled, raw text passes straight through with NO deterministic vocabulary rewrite
        orchestrator.setSpeechRefinementEnabled(false)
        let beforeCount = await llmBackend.callCount
        _ = await orchestrator.processUtterance("LMs raw untouched")
        let afterCount = await llmBackend.callCount
        XCTAssertEqual(beforeCount, afterCount, "LLM must not be invoked when speechRefinementEnabled is false")
        let lastInjected = await injector.injectedTexts.last
        XCTAssertEqual(lastInjected?.trimmingCharacters(in: .whitespacesAndNewlines), "LMs raw untouched")

        // Removing a term updates state & removes it from subsequent LLM cleanup prompts
        let removed = try await orchestrator.removeCustomVocabularyTerm("Command Code")
        XCTAssertTrue(removed)
        XCTAssertEqual(orchestrator.state.customVocabularyTerms, ["LLM", "LLMs"])

        await orchestrator.handlePrimaryHotkey()
    }

    // MARK: - 6. Expanded Domain Glossary (GraphFormer, Transformer, LLVM) Capacity & Boundary Edge Cases

    func testLargeDomainGlossaryGraphFormerTransformerLLVMReachesPromptWithDynamicHeadroomAndRecasing() throws {
        // 1. Realistic 92-term domain glossary (synthetic, public technical terms)
        let domainGlossary = [
            "LLM", "Whisper", "ANE", "Qwen3-ASR", "LLMs", "Canary", "MLX", "Parakeet", "Qwen3",
            "Google Colab", "Skydive", "buildbox", "agy", "Claude Code", "Antigravity", "macq",
            "PyTorch", "Codex", "LoRA", "Command Code", "safetensors", "CoreML",
            "DAG", "DAGs", "GraphFormer", "SparseGraphFormer", "PairwiseSparseGraphFormer",
            "ResidualGraphNet", "Graphormer", "GNN", "GNNs", "MPNN", "PyG", "PyTorch Geometric",
            "FiLM", "HL-Gauss", "PPO", "GRPO", "DPO", "CISPO", "GSPO", "RLVR",
            "Transformer", "Transformers", "self-attention", "cross-attention",
            "multi-head attention", "FlashAttention", "QKV", "KV cache", "RoPE", "SwiGLU",
            "RMSNorm", "LayerNorm", "BatchNorm", "FFN", "MLP", "softmax", "logits",
            "autoregressive", "bfloat16", "FP16", "INT8", "GGUF",
            "LLVM", "LLVM IR", "MLIR", "AIE", "llvm-aie", "mlir-aie", "Clang", "TableGen",
            "SelectionDAG", "GlobalISel", "ScheduleDAG", "MachineInstr", "MachineBasicBlock",
            "MIR", "MCInst", "SUnit", "SDep", "LiveInterval", "PassManager", "SSA", "CFG",
            "VLIW", "ILP", "RISC-V", "software pipelining", "modulo scheduling",
            "register pressure", "llc",
        ]
        XCTAssertEqual(domainGlossary.count, 92)

        let terminalTab = TerminalTabSnapshot(
            windowID: 99,
            tabIndex: 1,
            windowTitle: "demo-ml-pipeline — pytest",
            isSelected: true,
            isFrontmost: true,
            visibleContents: "Evaluating DynamicWindowTokenAlpha and DynamicWindowTokenBeta in scheduling loop",
            appBundleID: "com.apple.Terminal",
            appName: "Terminal"
        )
        let cursor = CursorContext(
            appName: "Terminal",
            bundleIdentifier: "com.apple.Terminal",
            windowTitle: "demo-ml-pipeline — pytest",
            isEditable: true,
            isTerminalOrAgentPrompt: true
        )
        let workspace = WorkspaceSnapshot(cursor: cursor, terminalTabs: [terminalTab])

        let extracted = ContextualVocabularyBuilder.extract(from: workspace, userGlossary: domainGlossary)
        XCTAssertLessThanOrEqual(extracted.count, 160)
        for term in domainGlossary {
            XCTAssertTrue(extracted.contains(term), "Missing domain glossary term '\(term)' from extracted vocabulary")
        }
        XCTAssertTrue(
            extracted.contains("DynamicWindowTokenAlpha") && extracted.contains("DynamicWindowTokenBeta"),
            "Dynamic focused-window tokens must still be preserved alongside 92 glossary terms: \(extracted)"
        )

        let registry = CanonicalPromptContractRegistry.shared
        let prompt = registry.formatSpeechUserPrompt(
            rawTranscript: "check the graph former and llvm ir schedule",
            cursor: cursor,
            vocabulary: extracted
        )
        XCTAssertLessThanOrEqual(prompt.count, registry.budgetPolicy.maxPromptCharacters)
        guard let hintsLine = prompt.components(separatedBy: .newlines).first(where: { $0.hasPrefix("Workspace Vocabulary Hints: ") }) else {
            return XCTFail("Expected Workspace Vocabulary Hints line in prompt")
        }
        for expected in ["LLM", "GraphFormer", "PairwiseSparseGraphFormer", "ResidualGraphNet", "Transformer", "FlashAttention", "RoPE", "LLVM", "LLVM IR", "MLIR", "SelectionDAG", "MachineBasicBlock", "TableGen", "ScheduleDAG", "software pipelining"] {
            XCTAssertTrue(hintsLine.contains(expected), "Expected '\(expected)' in Workspace Vocabulary Hints line")
        }

        // 2. Oversized glossary (>160 terms) caps cleanly at 160 and reserves dynamic headroom
        let oversizedGlossary = (1...200).map { "GlossaryTerm\($0)" }
        let cappedExtracted = ContextualVocabularyBuilder.extract(from: workspace, userGlossary: oversizedGlossary)
        XCTAssertEqual(cappedExtracted.count, 160)
        XCTAssertTrue(cappedExtracted.contains("GlossaryTerm1"))
        XCTAssertTrue(
            cappedExtracted.contains("DynamicWindowTokenAlpha") && cappedExtracted.contains("DynamicWindowTokenBeta"),
            "Oversized glossary (>160) must still reserve dynamic focused-window headroom"
        )
        let cappedPrompt = registry.formatSpeechUserPrompt(
            rawTranscript: "test",
            cursor: cursor,
            vocabulary: oversizedGlossary
        )
        guard let cappedHintsLine = cappedPrompt.components(separatedBy: .newlines).first(where: { $0.hasPrefix("Workspace Vocabulary Hints: ") }) else {
            return XCTFail("Expected Workspace Vocabulary Hints line in capped prompt")
        }
        let hintItems = cappedHintsLine
            .replacingOccurrences(of: "Workspace Vocabulary Hints: ", with: "")
            .components(separatedBy: ", ")
        XCTAssertEqual(hintItems.count, registry.budgetPolicy.maxVocabularyHints)
        XCTAssertEqual(registry.budgetPolicy.maxVocabularyHints, 160)

        // 3. Case-insensitive deduplication & in-place recasing for GraphFormer / LLVM / MLIR / LLVM IR
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = CustomVocabularyStore(fileURL: dir.appendingPathComponent("vocabulary.txt"))
        let initial = try store.addTerms(from: "graphformer, llvm, mlir, llvm ir")
        XCTAssertEqual(initial.terms, ["graphformer", "llvm", "mlir", "llvm ir"])
        let recased = try store.addTerms(from: "GraphFormer, LLVM, MLIR, LLVM IR")
        XCTAssertEqual(recased.terms, ["GraphFormer", "LLVM", "MLIR", "LLVM IR"])
        XCTAssertEqual(recased.added, ["GraphFormer", "LLVM", "MLIR", "LLVM IR"])
        XCTAssertEqual(store.loadTerms().count, 4)

        // 4. ContextBudgetPolicy JSON decoding falls back to 160 when maxVocabularyHints is omitted
        let decodedPolicy = try JSONDecoder().decode(ContextBudgetPolicy.self, from: Data("{}".utf8))
        XCTAssertEqual(decodedPolicy.maxVocabularyHints, 160)
    }
}

// MARK: - Test Doubles

private actor VocabTestSpeechInputMock: SpeechInputBackend {
    nonisolated let backendName = "VocabTestSpeechInput"

    func startListening(
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {}

    func stopListening() async {}
}

private actor CapturingSpeechRefineBackendMock: StochasticModelBackend {
    nonisolated let backendName = "CapturingSpeechRefineMock"
    let cleanedOutput: String
    private(set) var lastRequest: StochasticGenerationRequest?
    private(set) var callCount: Int = 0

    init(cleanedOutput: String) {
        self.cleanedOutput = cleanedOutput
    }

    func checkHealth() async -> StochasticBackendStatus {
        StochasticBackendStatus(backendName: backendName, isAvailable: true, detail: "ok", activeModel: "mock")
    }

    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        callCount += 1
        lastRequest = request
        if T.self == SpeechRefinementOutput.self {
            return SpeechRefinementOutput(
                isMeaningfulSpeech: true,
                cleanedText: cleanedOutput,
                removedFillersCount: 0,
                detectedSelfCorrection: false
            ) as! T
        }
        throw StochasticBackendError.backendUnavailable("Unexpected schema \(T.schemaName)")
    }
}

private actor VocabTestInjectorMock: TextInjector {
    private(set) var injectedTexts: [String] = []

    func inject(text: String, submit: Bool, cursor: CursorContext) async throws -> TextInjectionResult {
        injectedTexts.append(text)
        return TextInjectionResult(method: .pasteboardCmdV, submittedReturn: submit, restoredPasteboard: true)
    }

    func submitCurrentInput() async throws -> TextInjectionResult {
        TextInjectionResult(method: .submitReturnOnly, submittedReturn: true)
    }
}

private struct VocabTestCursorInspectorMock: CursorInspector {
    let cursor: CursorContext
    func isAccessibilityTrusted() -> Bool { true }
    func inspectFocusedCursor() async -> CursorContext { cursor }
}

private struct VocabTestTerminalProviderMock: TerminalSurfaceProvider {
    let tabs: [TerminalTabSnapshot]
    func listTerminalTabs() async -> [TerminalTabSnapshot] { tabs }
    func focusWindow(windowID: Int, tabIndex: Int?, appBundleID: String?) async -> CodableRect? { nil }
    func openCommandInNewTerminalTab(command: String) async throws {}
}

private actor VocabTestSilentOutputMock: SpeechOutputBackend {
    nonisolated let backendName = "VocabTestSilentOutput"
    var isSpeaking: Bool { false }
    func speak(_ text: String, rate: Float?) async {}
    func stopImmediately() async {}
}

private struct VocabTestEmptyAntigravityClient: AntigravitySessionClient {
    func listSessions(limit: Int, includeArchived: Bool) async -> [AntigravitySessionSnapshot] { [] }
    func getSession(conversationID: String) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: conversationID, title: "")
    }
    func createSession(title: String?, prompt: String?, tags: [String]) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: "mock", title: title ?? "")
    }
    func updateSession(conversationID: String, title: String?, pinned: Bool?, starred: Bool?, archived: Bool?) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: conversationID, title: title ?? "")
    }
    func buildResumeCommand(conversationID: String?) -> String { "agy" }
}
