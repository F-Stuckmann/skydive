import Foundation
import XCTest
@testable import SkydiveCore

final class LowMemoryModeTests: XCTestCase {
    // MARK: - 1. Policy Persistence & Environment Resolution

    func testMemoryBudgetModePersistenceAndEnvironmentResolution() {
        let suiteName = "com.skydive.tests.lowmem.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        XCTAssertEqual(SkydiveMemoryBudgetMode.loadPersisted(from: defaults), .fullPerformance)
        XCTAssertFalse(SkydiveMemoryBudgetMode.fullPerformance.isLowMemory)
        XCTAssertEqual(SkydiveMemoryBudgetMode.fullPerformance.maxSystemRAMBudgetMB, 8192)

        SkydiveMemoryBudgetMode.persist(.lowMemory4GB, to: defaults)
        XCTAssertEqual(SkydiveMemoryBudgetMode.loadPersisted(from: defaults), .lowMemory4GB)
        XCTAssertTrue(SkydiveMemoryBudgetMode.lowMemory4GB.isLowMemory)
        XCTAssertEqual(SkydiveMemoryBudgetMode.lowMemory4GB.maxSystemRAMBudgetMB, 4096)

        SkydiveMemoryBudgetMode.persist(.fullPerformance, to: defaults)
        XCTAssertEqual(SkydiveMemoryBudgetMode.loadPersisted(from: defaults), .fullPerformance)

        for raw in ["1", "true", "YES", "on", "low", "low_memory", "low_memory_4gb", "4gb", " 4GB "] {
            XCTAssertEqual(
                SkydiveMemoryBudgetMode.resolve(environment: ["SKYDIVE_LOW_MEMORY": raw], defaultMode: .fullPerformance),
                .lowMemory4GB,
                "Expected lowMemory4GB for SKYDIVE_LOW_MEMORY=\(raw)"
            )
        }
        for raw in ["0", "false", "NO", "off", "full", "standard"] {
            XCTAssertEqual(
                SkydiveMemoryBudgetMode.resolve(environment: ["SKYDIVE_LOW_MEMORY": raw], defaultMode: .lowMemory4GB),
                .fullPerformance,
                "Expected fullPerformance for SKYDIVE_LOW_MEMORY=\(raw)"
            )
        }
        XCTAssertEqual(
            SkydiveMemoryBudgetMode.resolve(environment: ["SKYDIVE_LOW_MEMORY": "bogus"], defaultMode: .lowMemory4GB),
            .lowMemory4GB
        )
        XCTAssertEqual(
            SkydiveMemoryBudgetMode.resolve(environment: ["SKYDIVE_LOW_MEMORY": ""], defaultMode: .fullPerformance),
            .fullPerformance
        )
        for raw in ["low", "low_memory", "low_memory_4gb", "4gb"] {
            XCTAssertEqual(
                SkydiveMemoryBudgetMode.resolve(environment: ["SKYDIVE_MEMORY_PROFILE": raw], defaultMode: .fullPerformance),
                .lowMemory4GB
            )
        }
        XCTAssertEqual(
            SkydiveMemoryBudgetMode.resolve(environment: ["SKYDIVE_MEMORY_PROFILE": "compact"], defaultMode: .fullPerformance),
            .fullPerformance
        )

        SkydiveMemoryBudgetMode.persist(.lowMemory4GB, to: defaults)
        XCTAssertEqual(
            SkydiveMemoryBudgetMode.resolveCurrent(
                environment: ["SKYDIVE_LOW_MEMORY": "0", "SKYDIVE_MEMORY_PROFILE": "4gb"],
                defaults: defaults
            ),
            .fullPerformance
        )
        XCTAssertEqual(
            SkydiveMemoryBudgetMode.resolveCurrent(environment: [:], defaults: defaults),
            .lowMemory4GB
        )
    }

    func testWindowContextLLMPreferencePersistenceAndEnvResolution() {
        let suiteName = "com.skydive.tests.ctxllm.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        // Default is true when unset (backward compatible)
        XCTAssertTrue(WindowContextLLMPreference.loadPersisted(from: defaults))
        WindowContextLLMPreference.persist(false, to: defaults)
        XCTAssertFalse(WindowContextLLMPreference.loadPersisted(from: defaults))
        WindowContextLLMPreference.persist(true, to: defaults)
        XCTAssertTrue(WindowContextLLMPreference.loadPersisted(from: defaults))

        for raw in ["0", "false", "NO", "off"] {
            XCTAssertFalse(WindowContextLLMPreference.resolve(environment: ["SKYDIVE_WINDOW_CONTEXT_LLM": raw], defaultEnabled: true))
        }
        for raw in ["1", "true", "YES", "on"] {
            XCTAssertTrue(WindowContextLLMPreference.resolve(environment: ["SKYDIVE_WINDOW_CONTEXT_LLM": raw], defaultEnabled: false))
        }
        XCTAssertFalse(WindowContextLLMPreference.resolve(environment: ["SKYDIVE_WINDOW_CONTEXT_LLM": "invalid"], defaultEnabled: false))
        XCTAssertTrue(WindowContextLLMPreference.resolve(environment: ["SKYDIVE_WINDOW_CONTEXT_LLM": ""], defaultEnabled: true))

        WindowContextLLMPreference.persist(false, to: defaults)
        XCTAssertFalse(WindowContextLLMPreference.resolveCurrent(environment: [:], defaults: defaults))
        XCTAssertTrue(WindowContextLLMPreference.resolveCurrent(environment: ["SKYDIVE_WINDOW_CONTEXT_LLM": "1"], defaults: defaults))
    }

    // MARK: - 2. Dynamic 4 GB Allocation Matrix & Budget Breakdown

    func testDynamic4GBAllocationPlanCoversAllSixFeatureCombinations() {
        // Case 1: Direct Dictation, Cleanup OFF, Context OFF -> Cohere 2 Nano Pure-ANE, 0 MB LLM
        let c1 = LowMemoryAllocationPlan.resolve(
            for: .init(deliveryMode: .directCursorDictation, speechRefinementEnabled: false, windowContextLLMEnabled: false)
        )
        XCTAssertEqual(c1.sttSelection, .cohere2NanoANE)
        XCTAssertEqual(c1.llmBudgetMB, 0)
        XCTAssertFalse(c1.useDrafterContextMutex)
        XCTAssertTrue(c1.fitsWithinHardBudget)
        XCTAssertLessThan(c1.estimatedPeakMB, 4096)

        // Case 2: Direct Dictation, Cleanup OFF, Context ON -> Cohere 2 Nano Pure-ANE + Context LLM (no mutex needed!)
        let c2 = LowMemoryAllocationPlan.resolve(
            for: .init(deliveryMode: .directCursorDictation, speechRefinementEnabled: false, windowContextLLMEnabled: true)
        )
        XCTAssertEqual(c2.sttSelection, .cohere2NanoANE)
        XCTAssertFalse(c2.useDrafterContextMutex)
        XCTAssertTrue(c2.pauseContextLLMWhileListening)
        XCTAssertTrue(c2.contextLLMUnloadImmediatelyAfterSummary)
        XCTAssertGreaterThan(c2.llmBudgetMB, 0)
        XCTAssertTrue(c2.fitsWithinHardBudget)
        XCTAssertLessThan(c2.estimatedPeakMB, 4096)

        // Case 3a & 3b: Direct Dictation, Cleanup ON (Context OFF/ON) -> Cohere 2 Nano Pure-ANE + shared Q4 LLM
        for ctxOn in [false, true] {
            let c3 = LowMemoryAllocationPlan.resolve(
                for: .init(deliveryMode: .directCursorDictation, speechRefinementEnabled: true, windowContextLLMEnabled: ctxOn)
            )
            XCTAssertEqual(c3.sttSelection, .cohere2NanoANE)
            XCTAssertFalse(c3.loadWhisperVerifyModel)
            XCTAssertFalse(c3.useDrafterContextMutex)
            XCTAssertTrue(c3.pauseContextLLMWhileListening)
            XCTAssertTrue(c3.fitsWithinHardBudget)
            XCTAssertLessThan(c3.estimatedPeakMB, 4096)
        }

        // Case 4a & 4b: Agent + Dictation (Context OFF/ON) -> Cohere 2 Nano Pure-ANE + shared Q4 LLM
        for ctxOn in [false, true] {
            let c4 = LowMemoryAllocationPlan.resolve(
                for: .init(deliveryMode: .agentAndDictation, speechRefinementEnabled: false, windowContextLLMEnabled: ctxOn)
            )
            XCTAssertEqual(c4.sttSelection, .cohere2NanoANE)
            XCTAssertFalse(c4.loadWhisperVerifyModel)
            XCTAssertTrue(c4.fitsWithinHardBudget)
            XCTAssertLessThan(c4.estimatedPeakMB, 4096)
        }

        let low = SkydiveMemoryBudgetMode.lowMemory4GB.budgetBreakdown
        XCTAssertEqual(low.hardBudgetMB, 4096)
        XCTAssertTrue(low.fitsWithinHardBudget)
        XCTAssertLessThan(low.peakConcurrentMB, 4096)
        XCTAssertFalse(low.components.isEmpty)
        XCTAssertGreaterThan(SkydiveMemoryBudgetMode.fullPerformance.budgetBreakdown.peakConcurrentMB, low.peakConcurrentMB)
    }

    func testProcessMemoryMonitorAndSnapshotBoundaries() {
        let selfBytes = SkydiveProcessMemoryMonitor.currentProcessPhysicalFootprintBytes()
        XCTAssertGreaterThan(selfBytes, 0)

        XCTAssertEqual(SkydiveProcessMemoryMonitor.physicalFootprintBytes(forPID: -1), 0)
        XCTAssertEqual(SkydiveProcessMemoryMonitor.physicalFootprintBytes(forPID: 0), 0)
        XCTAssertEqual(SkydiveProcessMemoryMonitor.physicalFootprintBytes(forPID: 999_999), 0)

        let selfPID = getpid()
        let snap = SkydiveProcessMemoryMonitor.measureSystemFootprint(
            childPIDs: [selfPID, -5, 0, 999_999, 999_999],
            budgetMode: .lowMemory4GB
        )
        XCTAssertEqual(snap.childProcessIDs, [999_999])
        XCTAssertEqual(snap.childProcessPhysFootprintBytes, 0)
        XCTAssertEqual(snap.appPhysFootprintBytes, snap.totalPhysFootprintBytes)
        XCTAssertTrue(snap.formattedSummary.contains("/ 4.0 GB"))

        let budgetBytes = SkydiveMemoryBudgetMode.lowMemory4GB.maxSystemRAMBudgetBytes
        XCTAssertTrue(SkydiveMemoryUsageSnapshot(appPhysFootprintBytes: budgetBytes, childProcessPhysFootprintBytes: 0, childProcessIDs: [], budgetMode: .lowMemory4GB).isWithinBudget)
        XCTAssertFalse(SkydiveMemoryUsageSnapshot(appPhysFootprintBytes: budgetBytes, childProcessPhysFootprintBytes: 1, childProcessIDs: [], budgetMode: .lowMemory4GB).isWithinBudget)
    }

    // MARK: - 3. Dynamic STT Selection Under 4 GB Budget

    func testSpeechBackendFactoryFollowsDynamic4GBAllocationPlan() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let cohereDir = dir.appendingPathComponent("cohere-transcribe-2.0-nano-ane", isDirectory: true)
        try createSyntheticCohereBundle(at: cohereDir)
        let turboDir = dir.appendingPathComponent("whisper-large-v3-turbo-ane", isDirectory: true)
        try createSyntheticWhisperV2Bundle(at: turboDir, includeSplitEncoder: true)

        let env = [
            "SKYDIVE_MODELS_DIR": dir.path,
            "SKYDIVE_REPO_ROOT": dir.appendingPathComponent("no-repo").path,
        ]

        // Default selects Cohere 2 Nano Pure-ANE across both full and low-memory modes!
        XCTAssertTrue(
            SpeechInputBackendFactory.makeDefault(environment: env, memoryMode: .fullPerformance)
                is Cohere2NanoANEBackend
        )
        let planCase2 = LowMemoryAllocationPlan.resolve(
            for: .init(deliveryMode: .directCursorDictation, speechRefinementEnabled: false, windowContextLLMEnabled: true)
        )
        let case2Backend = SpeechInputBackendFactory.makeDefault(
            environment: env,
            memoryMode: .lowMemory4GB,
            lowMemoryPlan: planCase2
        )
        XCTAssertTrue(case2Backend is Cohere2NanoANEBackend)

        // Low-memory ranked offline backends return at most 1 model
        let rankedLow = SpeechInputBackendFactory.makeRankedOfflineBackends(
            activeBackend: case2Backend,
            environment: env,
            memoryMode: .lowMemory4GB
        )
        XCTAssertEqual(rankedLow.count, 1)
        XCTAssertEqual(rankedLow[0].offlineModelID, "cohere_2_nano_ane")

        // Explicit Apple override still wins
        var appleEnv = env
        appleEnv["SKYDIVE_STT_ENGINE"] = "apple"
        XCTAssertTrue(
            SpeechInputBackendFactory.makeDefault(environment: appleEnv, memoryMode: .lowMemory4GB, lowMemoryPlan: planCase2)
                is AppleSpeechAnalyzerBackend
        )

        // When Cohere is missing, falls back gracefully to legacy Whisper V2 backend
        try FileManager.default.removeItem(at: cohereDir)
        let fallbackBackend = SpeechInputBackendFactory.makeDefault(
            environment: env,
            memoryMode: .lowMemory4GB,
            lowMemoryPlan: planCase2
        )
        XCTAssertTrue(fallbackBackend is WhisperCoreMLANEBackend)
    }

    // MARK: - 4. Metal Configuration Force-Q4, --low-memory Flag & Idle Auto-Unload

    func testMetalConfigForcesQ4NoANEAndLowMemoryMmap() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let binURL = dir.appendingPathComponent("qwen3_metal_single_encoder")
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: binURL)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: binURL.path)

        let tokURL = dir.appendingPathComponent("tokenizer.json")
        try Data("{}".utf8).write(to: tokURL)

        let modelsDir = dir.appendingPathComponent("models", isDirectory: true)
        let llmDir = modelsDir.appendingPathComponent("qwen3-1.7b-4bit", isDirectory: true)
        try FileManager.default.createDirectory(at: llmDir, withIntermediateDirectories: true)

        let envNoQ4: [String: String] = [
            "SKYDIVE_METAL_DECODE_BIN": binURL.path,
            "SKYDIVE_METAL_DECODE_TOKENIZER": tokURL.path,
            "SKYDIVE_CONTEXT_LLM_TOKENIZER": tokURL.path,
            "SKYDIVE_MODELS_DIR": modelsDir.path,
            "SKYDIVE_REPO_ROOT": dir.appendingPathComponent("no-repo").path,
        ]
        XCTAssertNil(MetalDecodeBackendConfiguration.fromEnvironment(envNoQ4, memoryMode: .lowMemory4GB))

        let q4URL = llmDir.appendingPathComponent("qwen3_base_instruct_q4_g64.bin")
        try Data([1, 2, 3, 4]).write(to: q4URL)
        let cfg = try XCTUnwrap(MetalDecodeBackendConfiguration.fromEnvironment(envNoQ4, memoryMode: .lowMemory4GB))
        XCTAssertEqual(cfg.weightsPath, q4URL.path)
        XCTAssertEqual(cfg.draftMode, .none)
        XCTAssertEqual(cfg.idleUnloadSeconds, 45.0)
        XCTAssertTrue(cfg.lowMemoryMmap)

        let ctxCfg = try XCTUnwrap(MetalDecodeBackendConfiguration.forContextSummarizer(environment: envNoQ4, memoryMode: .lowMemory4GB))
        XCTAssertEqual(ctxCfg.draftMode, .none)
        XCTAssertEqual(ctxCfg.idleUnloadSeconds, 45.0)
        XCTAssertTrue(ctxCfg.lowMemoryMmap)
    }

    func testLiveMetalExecutorPassesLowMemoryFlagIdleUnloadsAndRespawns() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let mockHelper = dir.appendingPathComponent("mock_metal_stdio.py")
        let script = """
        #!/usr/bin/env python3
        import json, sys
        args = sys.argv[1:]
        print(json.dumps({"ready": True}), flush=True)
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            has_low = "--low-memory" in args
            has_no_ane = "--no-ane" in args
            text = json.dumps({
                "cleanedText": f"low={has_low} no_ane={has_no_ane}",
                "isMeaningfulSpeech": True,
                "removedFillersCount": 0,
                "detectedSelfCorrection": False
            })
            print(json.dumps({
                "text": text,
                "decode_tok_s": 120.0,
                "effective_bw_gbs": 200.0,
                "accepted_per_verify": 1.0,
                "ttft_ms": 10.0,
                "ane_active": False
            }), flush=True)
        """
        try Data(script.utf8).write(to: mockHelper)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: mockHelper.path)

        let dummyWeights = dir.appendingPathComponent("weights.bin")
        let dummyTok = dir.appendingPathComponent("tokenizer.json")
        try Data([1]).write(to: dummyWeights)
        try Data("{}".utf8).write(to: dummyTok)

        let cfg = MetalDecodeBackendConfiguration(
            binaryPath: mockHelper.path,
            weightsPath: dummyWeights.path,
            tokenizerPath: dummyTok.path,
            draftMode: .none,
            timeoutSeconds: 5.0,
            idleUnloadSeconds: 0.25,
            lowMemoryMmap: true
        )
        let executor = LiveMetalDirectDecodeExecutor()
        defer { executor.terminateImmediately() }

        let req = StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "hello", temperature: 0.0, maxTokens: 32)
        let out1 = try await executor.execute(configuration: cfg, request: req)
        XCTAssertTrue(out1.rawText.contains("low=True"), "Must pass --low-memory flag to child process")
        XCTAssertTrue(out1.rawText.contains("no_ane=True"), "Must pass --no-ane flag to child process")
        let firstPID = await executor.activeProcessIdentifier()
        XCTAssertNotNil(firstPID)

        try await Task.sleep(nanoseconds: 650_000_000)
        let pidAfterIdle = await executor.activeProcessIdentifier()
        XCTAssertNil(pidAfterIdle, "Child process must auto-unload after idle timeout")

        let out2 = try await executor.execute(configuration: cfg, request: req)
        XCTAssertTrue(out2.rawText.contains("low=True"))
        let secondPID = await executor.activeProcessIdentifier()
        XCTAssertNotNil(secondPID)

        executor.terminateImmediately()
        try await Task.sleep(nanoseconds: 100_000_000)
        let pidAfterKill = await executor.activeProcessIdentifier()
        XCTAssertNil(pidAfterKill)
    }

    // MARK: - 5. WindowContextSummarizer Mutex Hooks (Cache Miss Only + Error Safety)

    func testWindowContextSummarizerExecutionHooksRunOnlyOnCacheMissAndOnError() async {
        let trace = EventTraceRecorder()
        let stubLLM = RecordingContextSummaryLLM(trace: trace, shouldFail: false)
        let hooks = WindowContextLLMExecutionHooks(
            beforeLLMCall: { await trace.append("before") },
            afterLLMCall: { await trace.append("after") }
        )
        let summarizer = WindowContextSummarizer(backend: stubLLM, executionHooks: hooks)
        let raw = WindowContextRawInput(appName: "Terminal", windowTitle: "skydive", rawWindowText: "Working on Swift concurrency and Whisper CoreML ANE decoding.", userGlossary: ["Skydive"])

        // 1. Cache miss -> before -> llm -> after
        let r1 = await summarizer.summarizeRawInput(raw, focusSessionKey: "term:1")
        XCTAssertEqual(r1.source, .llmGenerated)
        let events1 = await trace.snapshot()
        XCTAssertEqual(events1, ["before", "llm", "after"])

        // 2. Cache hit -> ZERO hook invocations
        let r2 = await summarizer.summarizeRawInput(raw, focusSessionKey: "term:1")
        XCTAssertEqual(r2.source, .cacheHit)
        let events2 = await trace.snapshot()
        XCTAssertEqual(events2, ["before", "llm", "after"])

        // 3. Empty input -> ZERO hook invocations
        let r3 = await summarizer.summarizeRawInput(WindowContextRawInput(appName: "Notes", windowTitle: "", rawWindowText: "", userGlossary: []), focusSessionKey: "notes:1")
        XCTAssertEqual(r3.source, .emptyInput)
        let events3 = await trace.snapshot()
        XCTAssertEqual(events3, ["before", "llm", "after"])

        // 4. Error path -> afterLLMCall STILL runs so drafter is never stuck suspended!
        let failTrace = EventTraceRecorder()
        let failLLM = RecordingContextSummaryLLM(trace: failTrace, shouldFail: true)
        let failHooks = WindowContextLLMExecutionHooks(
            beforeLLMCall: { await failTrace.append("before") },
            afterLLMCall: { await failTrace.append("after") }
        )
        let failSummarizer = WindowContextSummarizer(backend: failLLM, executionHooks: failHooks)
        let r4 = await failSummarizer.summarizeRawInput(raw, focusSessionKey: "term:fail")
        XCTAssertEqual(r4.source, .llmFailed)
        let failEvents = await failTrace.snapshot()
        XCTAssertEqual(failEvents, ["before", "llm", "after"])
    }

    // MARK: - 6. Model Manager & Allocation-Aware Defaults

    func testModelManagerDefaultsFollowDynamicAllocationPlan() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let modelsDir = dir.appendingPathComponent("models", isDirectory: true)
        let cohereDir = modelsDir.appendingPathComponent("cohere-transcribe-2.0-nano-ane", isDirectory: true)
        let ttsDir = modelsDir.appendingPathComponent("supertonic-3-ane", isDirectory: true)
        let vadDir = modelsDir.appendingPathComponent("silero-vad-coreml", isDirectory: true)
        try createSyntheticCohereBundle(at: cohereDir)
        for rel in DefaultModelDescriptor.supertonic3ANE.requiredRelativeFiles {
            let itemURL = ttsDir.appendingPathComponent(rel)
            if rel.hasSuffix(".mlmodelc") {
                try FileManager.default.createDirectory(at: itemURL, withIntermediateDirectories: true)
            } else {
                try FileManager.default.createDirectory(at: itemURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                try Data("{}".utf8).write(to: itemURL)
            }
        }
        for rel in DefaultModelDescriptor.sileroVAD.requiredRelativeFiles {
            let fileURL = vadDir.appendingPathComponent(rel)
            try FileManager.default.createDirectory(at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data("vad".utf8).write(to: fileURL)
        }

        let manager = SkydiveModelManager(environment: [
            "SKYDIVE_MODELS_DIR": modelsDir.path,
            "SKYDIVE_REPO_ROOT": dir.appendingPathComponent("no-repo").path,
        ])

        // Case 1 (no LLM at all) needs Cohere 2 Nano + Supertonic 3 + Silero VAD (already installed!)
        let planNoLLM = LowMemoryAllocationPlan.resolve(
            for: .init(deliveryMode: .directCursorDictation, speechRefinementEnabled: false, windowContextLLMEnabled: false)
        )
        XCTAssertEqual(
            DefaultModelDescriptor.defaults(for: .lowMemory4GB, allocation: planNoLLM).map(\.id),
            [.cohere2NanoANE, .supertonic3ANE, .sileroVAD]
        )
        XCTAssertTrue(manager.areAllDefaultModelsInstalled(for: .lowMemory4GB, allocation: planNoLLM))

        // Case 3 (LLM Cleanup ON) needs Cohere 2 Nano + Qwen3 + Supertonic 3 + Silero VAD (Qwen3 missing!)
        let planStandalone = LowMemoryAllocationPlan.resolve(
            for: .init(deliveryMode: .directCursorDictation, speechRefinementEnabled: true, windowContextLLMEnabled: false)
        )
        XCTAssertEqual(
            DefaultModelDescriptor.defaults(for: .lowMemory4GB, allocation: planStandalone).map(\.id),
            [.cohere2NanoANE, .qwen3Instruct1_7BQ4, .supertonic3ANE, .sileroVAD]
        )
        XCTAssertFalse(manager.areAllDefaultModelsInstalled(for: .lowMemory4GB, allocation: planStandalone))

        // Default low-memory download includes all 4 default models
        XCTAssertEqual(DefaultModelDescriptor.defaults(for: .lowMemory4GB).count, 4)
    }

    // MARK: - 7. Orchestrator Toggles, Non-Overlap Guard & Backend Teardown

    @MainActor
    func testOrchestratorLowMemoryContextToggleAndNoOverlapWhileListening() async throws {
        let suiteName = "com.skydive.tests.orchmem.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let trace = EventTraceRecorder()
        let spyLLM = SpyLifecycleLLMBackend()
        let spyCtxLLM = RecordingContextSummaryLLM(trace: trace, shouldFail: false)
        let spySpeech = SpyLifecycleSpeechBackend()
        let summarizer = WindowContextSummarizer(backend: spyCtxLLM)

        let orch = SkydiveOrchestrator(
            backend: spyLLM,
            speechInput: spySpeech,
            speechOutput: MockSpeechOutput(),
            windowContextSummarizer: summarizer,
            flightRecorder: InteractionFlightRecorder(rootDirectory: dir),
            benchmarksDirectory: dir,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false,
            initialLowMemoryModeEnabled: true,
            initialWindowContextLLMEnabled: true
        )

        // Starts in Case 2 (Cohere 2 Nano Pure-ANE + Context LLM, no drafter mutex needed)
        XCTAssertEqual(orch.state.lowMemoryAllocationPlan?.sttSelection, .cohere2NanoANE)
        XCTAssertEqual(orch.state.lowMemoryAllocationPlan?.useDrafterContextMutex, false)

        // While actively listening in Low-Memory Mode, scheduleWindowContextSummaryRefresh MUST NOT invoke Context LLM!
        await orch.dispatch(.primaryHotkeyPressed)
        XCTAssertTrue(orch.state.isListening)
        let ws = WorkspaceSnapshot(cursor: CursorContext(appName: "Terminal", bundleIdentifier: "com.apple.Terminal", windowTitle: "test", precedingText: "Some long context about Swift actors and CoreML Whisper models running on Apple Silicon."))
        orch.scheduleWindowContextSummaryRefresh(workspace: ws, expectedEpoch: 0)
        try await Task.sleep(nanoseconds: 120_000_000)
        let duringListenCalls = await trace.snapshot()
        XCTAssertTrue(duringListenCalls.isEmpty, "Context LLM must NEVER run on cache miss while mic is active in Low-Memory Mode")
        await orch.stopListening()

        // Disabling Window Context LLM persists and switches plan to Case 1 (0 MB LLM) and reloads backends
        orch.setWindowContextLLMEnabled(false, persistTo: defaults)
        XCTAssertFalse(orch.state.windowContextLLMEnabled)
        XCTAssertFalse(WindowContextLLMPreference.loadPersisted(from: defaults))
        XCTAssertEqual(orch.state.lowMemoryAllocationPlan?.llmBudgetMB, 0)
        XCTAssertEqual(orch.state.lowMemoryAllocationPlan?.useDrafterContextMutex, false)

        for _ in 0..<40 {
            let u = await spySpeech.unloadCount
            let s = await spyLLM.shutdownCount
            if u > 0 && s > 0 && orch.state.memoryUsage != nil { break }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        let unloaded = await spySpeech.unloadCount
        let shutDown = await spyLLM.shutdownCount
        XCTAssertEqual(unloaded, 1)
        XCTAssertEqual(shutDown, 1)
        XCTAssertNotNil(orch.state.memoryUsage)
    }

    // MARK: - Helpers

    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-lowmem-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func createSyntheticCohereBundle(at dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        for rel in DefaultModelDescriptor.cohere2NanoANE.requiredRelativeFiles {
            let itemURL = dir.appendingPathComponent(rel)
            if rel.hasSuffix(".mlmodelc") {
                try FileManager.default.createDirectory(at: itemURL, withIntermediateDirectories: true)
            } else {
                try Data("{}".utf8).write(to: itemURL)
            }
        }
    }

    private func createSyntheticWhisperV2Bundle(
        at dir: URL,
        includeSplitEncoder: Bool
    ) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var items = ["MelSpectrogram.mlmodelc", "TextDecoder_v2.mlmodelc", "decoder_token_embeddings.bin", "decoder_pos_embeddings.bin", "v2_config.json", "tokenizer.json"]
        if includeSplitEncoder {
            items.append(contentsOf: ["AudioEncoder.mlmodelc", "CrossKVProjector_v2.mlmodelc"])
        } else {
            items.append("AudioEncoder_v2.mlmodelc")
        }
        for rel in items {
            let itemURL = dir.appendingPathComponent(rel)
            if rel.hasSuffix(".mlmodelc") {
                try FileManager.default.createDirectory(at: itemURL, withIntermediateDirectories: true)
            } else {
                try Data("{}".utf8).write(to: itemURL)
            }
        }
    }

    func testLowMemoryModePreservesSileroNeuralVADAcrossAllAllocationPlansAndLifecycleOps() async {
        // 1. All 4 Low-Memory workload combinations keep Silero Neural VAD enabled within 4 GB.
        let cases: [LowMemoryWorkloadFeatures] = [
            .init(deliveryMode: .directCursorDictation, speechRefinementEnabled: false, windowContextLLMEnabled: false),
            .init(deliveryMode: .directCursorDictation, speechRefinementEnabled: false, windowContextLLMEnabled: true),
            .init(deliveryMode: .directCursorDictation, speechRefinementEnabled: true, windowContextLLMEnabled: false),
            .init(deliveryMode: .agentAndDictation, speechRefinementEnabled: true, windowContextLLMEnabled: true),
        ]
        for features in cases {
            let plan = LowMemoryAllocationPlan.resolve(for: features)
            XCTAssertTrue(plan.neuralVADEnabled, "Silero Neural VAD must stay enabled in Low-Memory plan: \(plan.summaryLabel)")
            XCTAssertTrue(plan.fitsWithinHardBudget)
            XCTAssertTrue(
                DefaultModelDescriptor.defaults(for: .lowMemory4GB, allocation: plan).contains(.sileroVAD),
                "Low-Memory default models must always include .sileroVAD"
            )
        }
        XCTAssertTrue(DefaultModelDescriptor.defaults(for: .lowMemory4GB).contains(.sileroVAD))

        // 2. Budget breakdown explicitly accounts for Silero VAD & Supertonic 3 and stays within hard budget.
        let lowBreakdown = SkydiveMemoryBudgetMode.lowMemory4GB.budgetBreakdown
        XCTAssertTrue(lowBreakdown.fitsWithinHardBudget)
        XCTAssertTrue(lowBreakdown.components.contains { $0.name.localizedCaseInsensitiveContains("Silero VAD") })
        XCTAssertTrue(lowBreakdown.components.contains { $0.name.localizedCaseInsensitiveContains("Supertonic 3") })
        let fullBreakdown = SkydiveMemoryBudgetMode.fullPerformance.budgetBreakdown
        XCTAssertTrue(fullBreakdown.components.contains { $0.name.localizedCaseInsensitiveContains("Silero VAD") })
        XCTAssertTrue(fullBreakdown.components.contains { $0.name.localizedCaseInsensitiveContains("Supertonic 3") })

        // 3. Explicit SKYDIVE_VAD_MODE=energy override falls back cleanly to energy VAD.
        let energyFallback = HysteresisVAD.makeLiveDictationVAD(
            maxUtteranceSeconds: 28.0,
            environment: ["SKYDIVE_VAD_MODE": "energy"]
        )
        XCTAssertFalse(energyFallback.usesNeuralVAD)

        // 4. When Silero VAD is installed locally, legacy Whisper + Qwen3 backends keep it enabled.
        if SileroCoreMLSpeechScorer.loadDefault() != nil {
            let largeCfg = WhisperCoreMLANEConfiguration(variant: .largeV3, modelDirectory: "/nonexistent/large")
            let standalone = WhisperCoreMLANEBackend(configuration: largeCfg, memoryMode: .lowMemory4GB)
            let standaloneBefore = await standalone.debugUsesNeuralVAD()
            XCTAssertTrue(standaloneBefore)
            await standalone.unloadModels()
            let standaloneAfter = await standalone.debugUsesNeuralVAD()
            XCTAssertTrue(standaloneAfter)

            let qwen = Qwen3ASRHybridBackend(
                configuration: Qwen3ASRConfiguration(
                    aneModelDirectory: "/nonexistent/ane",
                    metalBinaryPath: "/nonexistent/metal",
                    metalWeightsPath: "/nonexistent/weights",
                    tokenizerPath: "/nonexistent/tokenizer"
                )
            )
            let qwenUsesNeural = await qwen.debugUsesNeuralVAD()
            XCTAssertTrue(qwenUsesNeural)
        }
    }
}

private actor EventTraceRecorder {
    private var events: [String] = []
    func append(_ event: String) { events.append(event) }
    func snapshot() -> [String] { events }
}

private actor RecordingContextSummaryLLM: StochasticModelBackend {
    nonisolated let backendName = "RecordingContextSummaryLLM"
    private let trace: EventTraceRecorder
    private let shouldFail: Bool

    init(trace: EventTraceRecorder, shouldFail: Bool) {
        self.trace = trace
        self.shouldFail = shouldFail
    }

    func checkHealth() async -> StochasticBackendStatus {
        StochasticBackendStatus(backendName: backendName, isAvailable: true, detail: "mock", activeModel: "mock")
    }

    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        await trace.append("llm")
        if shouldFail {
            throw StochasticBackendError.backendUnavailable("injected failure")
        }
        let out = WindowContextSummaryOutput(asrInitialContext: "Working on Skydive.", keyTerms: ["Skydive"], topicSummary: "Skydive")
        return out as! T
    }
}

private actor SpyLifecycleLLMBackend: StochasticModelBackend {
    nonisolated let backendName = "SpyLifecycleLLM"
    private(set) var shutdownCount = 0

    func checkHealth() async -> StochasticBackendStatus {
        StochasticBackendStatus(backendName: backendName, isAvailable: false, detail: "spy", activeModel: nil)
    }

    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        throw StochasticBackendError.backendUnavailable("spy")
    }

    func shutdown() async {
        shutdownCount += 1
    }
}

private actor SpyLifecycleSpeechBackend: SpeechInputBackend {
    nonisolated let backendName = "SpyLifecycleSpeech"
    private(set) var unloadCount = 0

    func startListening(onEvent: @escaping @Sendable (SpeechInputEvent) -> Void) async throws {}
    func stopListening() async {}
    func unloadModels() async {
        unloadCount += 1
    }
}

private actor MockSpeechOutput: SpeechOutputBackend {
    nonisolated let backendName = "MockSpeechOutput"
    var isSpeaking: Bool { false }
    func speak(_ text: String, rate: Float?) async {}
    func stopImmediately() async {}
}
