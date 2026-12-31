import Foundation
import XCTest
@testable import SkydiveCore

final class LowMemoryModeTests: XCTestCase {
    // MARK: - 1. Unified Policy Resolution & Environment Edge Cases

    func testMemoryPolicyDefaultsBudgetBreakdownAndIdleTimeoutParsing() {
        let defaults = SkydiveMemoryPolicy.resolve(environment: [:])
        XCTAssertTrue(defaults.shareSingleLLMProcessForContext)
        XCTAssertTrue(defaults.useZeroCopyMmapEmbeddings)
        XCTAssertTrue(defaults.preferQ4MetalWeights)
        XCTAssertEqual(defaults.preferredMetalDraftMode, .hybridANEOverlapped)
        XCTAssertEqual(defaults.metalIdleUnloadSeconds, 90.0)
        XCTAssertEqual(defaults.ttsIdleUnloadSeconds, 120.0)
        XCTAssertFalse(defaults.prewarmTTSOnLaunch)
        XCTAssertTrue(defaults.pauseContextLLMWhileListening)
        XCTAssertEqual(defaults.softTargetBudgetMB, 2560)
        XCTAssertEqual(defaults.memoryFootprintProfile, .compact)

        let breakdown = defaults.budgetBreakdown
        XCTAssertEqual(breakdown.hardBudgetMB, 2560)
        XCTAssertTrue(breakdown.fitsWithinHardBudget)
        XCTAssertLessThanOrEqual(breakdown.peakConcurrentMB, 2560)
        XCTAssertLessThan(breakdown.idleMB, 1000)
        XCTAssertFalse(breakdown.components.isEmpty)
        XCTAssertTrue(breakdown.components.contains { $0.name.localizedCaseInsensitiveContains("Silero") || $0.notes.localizedCaseInsensitiveContains("Silero") })
        XCTAssertTrue(breakdown.components.contains { $0.name.localizedCaseInsensitiveContains("Supertonic 3") })

        // Explicit 0 disables idle unload
        let disabled = SkydiveMemoryPolicy.resolve(environment: [
            "SKYDIVE_LLM_IDLE_UNLOAD_SECONDS": "0",
            "SKYDIVE_TTS_IDLE_UNLOAD_SECONDS": " 0 ",
        ])
        XCTAssertNil(disabled.metalIdleUnloadSeconds)
        XCTAssertNil(disabled.ttsIdleUnloadSeconds)

        // Valid custom values
        let custom = SkydiveMemoryPolicy.resolve(environment: [
            "SKYDIVE_LLM_IDLE_UNLOAD_SECONDS": "12.5",
            "SKYDIVE_TTS_IDLE_UNLOAD_SECONDS": "0.01", // clamped to 0.05 minimum
        ])
        XCTAssertEqual(custom.metalIdleUnloadSeconds, 12.5)
        XCTAssertEqual(custom.ttsIdleUnloadSeconds, 0.05)

        // Invalid, negative, NaN, inf, empty values fall back to default
        for bad in ["", "   ", "-5", "abc", "nan", "inf", "-inf"] {
            let p = SkydiveMemoryPolicy.resolve(environment: [
                "SKYDIVE_LLM_IDLE_UNLOAD_SECONDS": bad,
                "SKYDIVE_TTS_IDLE_UNLOAD_SECONDS": bad,
            ])
            XCTAssertEqual(p.metalIdleUnloadSeconds, 90.0, "Expected default LLM idle for '\(bad)'")
            XCTAssertEqual(p.ttsIdleUnloadSeconds, 120.0, "Expected default TTS idle for '\(bad)'")
        }

        // Legacy SKYDIVE_LOW_MEMORY tightens defaults, explicit timeout env overrides it
        for raw in ["1", "true", "YES", "on", "low", "low_memory", "low_memory_4gb", "4gb"] {
            let legacy = SkydiveMemoryPolicy.resolve(environment: ["SKYDIVE_LOW_MEMORY": raw])
            XCTAssertEqual(legacy.metalIdleUnloadSeconds, 30.0, "Expected tightened LLM idle for SKYDIVE_LOW_MEMORY=\(raw)")
            XCTAssertEqual(legacy.ttsIdleUnloadSeconds, 45.0, "Expected tightened TTS idle for SKYDIVE_LOW_MEMORY=\(raw)")
        }
        let legacyOverridden = SkydiveMemoryPolicy.resolve(environment: [
            "SKYDIVE_LOW_MEMORY": "1",
            "SKYDIVE_LLM_IDLE_UNLOAD_SECONDS": "60",
            "SKYDIVE_TTS_IDLE_UNLOAD_SECONDS": "0",
        ])
        XCTAssertEqual(legacyOverridden.metalIdleUnloadSeconds, 60.0)
        XCTAssertNil(legacyOverridden.ttsIdleUnloadSeconds)
    }

    // MARK: - 2. Window Context LLM Preference Persistence & Env Resolution

    func testWindowContextLLMPreferencePersistenceAndEnvResolution() {
        let suiteName = "com.skydive.tests.ctxllm.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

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

    // MARK: - 3. Process Memory Monitor & Snapshot Boundaries

    func testProcessMemoryMonitorAndSnapshotBoundaries() {
        let selfBytes = SkydiveProcessMemoryMonitor.currentProcessPhysicalFootprintBytes()
        XCTAssertGreaterThan(selfBytes, 0)

        XCTAssertEqual(SkydiveProcessMemoryMonitor.physicalFootprintBytes(forPID: -1), 0)
        XCTAssertEqual(SkydiveProcessMemoryMonitor.physicalFootprintBytes(forPID: 0), 0)
        XCTAssertEqual(SkydiveProcessMemoryMonitor.physicalFootprintBytes(forPID: 999_999), 0)

        let selfPID = getpid()
        let snap = SkydiveProcessMemoryMonitor.measureSystemFootprint(
            childPIDs: [selfPID, -5, 0, 999_999, 999_999],
            budgetMB: 2560,
            pressureLevel: .warning
        )
        XCTAssertEqual(snap.childProcessIDs, [999_999])
        XCTAssertEqual(snap.childProcessPhysFootprintBytes, 0)
        XCTAssertEqual(snap.appPhysFootprintBytes, snap.totalPhysFootprintBytes)
        XCTAssertEqual(snap.pressureLevel, .warning)
        XCTAssertEqual(snap.budgetMB, 2560)
        XCTAssertTrue(snap.formattedSummary.hasSuffix(" GB"))

        let budgetBytes = UInt64(2560) * 1024 * 1024
        XCTAssertTrue(SkydiveMemoryUsageSnapshot(appPhysFootprintBytes: budgetBytes, childProcessPhysFootprintBytes: 0, childProcessIDs: [], budgetMB: 2560).isWithinBudget)
        XCTAssertFalse(SkydiveMemoryUsageSnapshot(appPhysFootprintBytes: budgetBytes, childProcessPhysFootprintBytes: 1, childProcessIDs: [], budgetMB: 2560).isWithinBudget)

        XCTAssertLessThan(SkydiveMemoryPressureLevel.normal, .warning)
        XCTAssertLessThan(SkydiveMemoryPressureLevel.warning, .critical)
    }

    // MARK: - 4. Metal Default Hygiene: Zero-Copy mmap, Q4 Resolution, Idle Unload & Shared PID

    func testMetalConfigEnablesMmapQ4AndIdleUnloadByDefault() throws {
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
        let q4URL = llmDir.appendingPathComponent("qwen3_base_instruct_q4_g64.bin")
        try Data([1, 2, 3, 4]).write(to: q4URL)

        let env: [String: String] = [
            "SKYDIVE_METAL_DECODE_BIN": binURL.path,
            "SKYDIVE_METAL_DECODE_TOKENIZER": tokURL.path,
            "SKYDIVE_CONTEXT_LLM_TOKENIZER": tokURL.path,
            "SKYDIVE_MODELS_DIR": modelsDir.path,
            "SKYDIVE_REPO_ROOT": dir.appendingPathComponent("no-repo").path,
        ]

        let cfg = try XCTUnwrap(MetalDecodeBackendConfiguration.fromEnvironment(env))
        XCTAssertEqual(cfg.weightsPath, q4URL.path)
        XCTAssertEqual(cfg.draftMode, .hybridANEOverlapped)
        XCTAssertEqual(cfg.idleUnloadSeconds, 90.0)
        XCTAssertTrue(cfg.lowMemoryMmap)

        let ctxCfg = try XCTUnwrap(MetalDecodeBackendConfiguration.forContextSummarizer(environment: env))
        XCTAssertEqual(ctxCfg.weightsPath, q4URL.path)
        XCTAssertEqual(ctxCfg.draftMode, .hybridANEOverlapped)
        XCTAssertEqual(ctxCfg.idleUnloadSeconds, 90.0)
        XCTAssertTrue(ctxCfg.lowMemoryMmap)

        var disabledIdleEnv = env
        disabledIdleEnv["SKYDIVE_LLM_IDLE_UNLOAD_SECONDS"] = "0"
        let noIdleCfg = try XCTUnwrap(MetalDecodeBackendConfiguration.fromEnvironment(disabledIdleEnv))
        XCTAssertNil(noIdleCfg.idleUnloadSeconds)
        XCTAssertTrue(noIdleCfg.lowMemoryMmap)
    }

    func testLiveMetalExecutorPassesLowMemoryFlagSharesSinglePIDIdleUnloadsAndRespawns() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let mockHelper = dir.appendingPathComponent("mock_metal_stdio.py")
        let script = """
        #!/usr/bin/env python3
        import json, os, sys
        args = sys.argv[1:]
        print(json.dumps({"ready": True}), flush=True)
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            has_low = "--low-memory" in args
            text = json.dumps({
                "cleanedText": f"pid={os.getpid()} low={has_low}",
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
        let sharedExecutor = LiveMetalDirectDecodeExecutor()
        defer { sharedExecutor.terminateImmediately() }

        let req = StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "hello", temperature: 0.0, maxTokens: 32)
        let out1 = try await sharedExecutor.execute(configuration: cfg, request: req)
        XCTAssertTrue(out1.rawText.contains("low=True"), "Must pass --low-memory flag to child process")
        let firstPID = await sharedExecutor.activeProcessIdentifier()
        XCTAssertNotNil(firstPID)

        // Second call sharing the exact same executor reuses the same single child process PID
        let outShared = try await sharedExecutor.execute(configuration: cfg, request: req)
        let sharedPID = await sharedExecutor.activeProcessIdentifier()
        XCTAssertEqual(sharedPID, firstPID)
        XCTAssertTrue(outShared.rawText.contains("low=True"))

        try await Task.sleep(nanoseconds: 650_000_000)
        let pidAfterIdle = await sharedExecutor.activeProcessIdentifier()
        XCTAssertNil(pidAfterIdle, "Child process must auto-unload after idle timeout")

        let out2 = try await sharedExecutor.execute(configuration: cfg, request: req)
        XCTAssertTrue(out2.rawText.contains("low=True"))
        let secondPID = await sharedExecutor.activeProcessIdentifier()
        XCTAssertNotNil(secondPID)

        sharedExecutor.terminateImmediately()
        try await Task.sleep(nanoseconds: 100_000_000)
        let pidAfterKill = await sharedExecutor.activeProcessIdentifier()
        XCTAssertNil(pidAfterKill)
    }

    // MARK: - 5. Supertonic 3 TTS Lazy-Load & Idle Auto-Unload

    @MainActor
    func testSupertonicTTSLazyLoadIdleUnloadGenerationGuardAndStop() async throws {
        let controller = SpySupertonicEngineController()
        let cfg = Supertonic3ANEConfiguration(modelDirectory: "/nonexistent/supertonic")

        // 1. Auto-unloads after idle timeout post-speak; never pre-loads on init
        let tts = Supertonic3NativeANESpeechOutputBackend(
            configuration: cfg,
            idleUnloadSeconds: 0.15,
            engineController: controller
        )
        let initialSynth = await controller.synthCount
        let initialUnload = await controller.unloadCount
        XCTAssertEqual(initialSynth, 0)
        XCTAssertEqual(initialUnload, 0)

        await tts.speak("hi")
        // Wait for playbackTask to finish and trigger idle unload
        for _ in 0..<25 {
            let u = await controller.unloadCount
            if u > 0 { break }
            try await Task.sleep(nanoseconds: 40_000_000)
        }
        let synthAfterSpeak = await controller.synthCount
        let unloadAfterIdle = await controller.unloadCount
        XCTAssertGreaterThan(synthAfterSpeak, 0)
        XCTAssertEqual(unloadAfterIdle, 1)

        // 2. Second speak before timer fires cancels the stale timer via generation guard
        await tts.speak("first")
        try await Task.sleep(nanoseconds: 70_000_000)
        await tts.speak("second")
        try await Task.sleep(nanoseconds: 100_000_000)
        let unloadBeforeNewExpiry = await controller.unloadCount
        XCTAssertEqual(unloadBeforeNewExpiry, 1, "Stale idle timer must not unload after a newer speak()")
        for _ in 0..<20 {
            let u = await controller.unloadCount
            if u >= 2 { break }
            try await Task.sleep(nanoseconds: 40_000_000)
        }
        let unloadAfterSecondIdle = await controller.unloadCount
        XCTAssertEqual(unloadAfterSecondIdle, 2)

        // 3. stopImmediately() schedules idle unload cleanly
        await tts.speak("interrupt me")
        await tts.stopImmediately()
        for _ in 0..<20 {
            let u = await controller.unloadCount
            if u >= 3 { break }
            try await Task.sleep(nanoseconds: 40_000_000)
        }
        let unloadAfterStop = await controller.unloadCount
        XCTAssertEqual(unloadAfterStop, 3)

        // 4. Explicit unloadModels() cancels any pending timer and unloads immediately
        await tts.prewarm()
        await tts.unloadModels()
        let unloadExplicit = await controller.unloadCount
        XCTAssertEqual(unloadExplicit, 4)
        try await Task.sleep(nanoseconds: 250_000_000)
        let unloadAfterCancelledTimer = await controller.unloadCount
        XCTAssertEqual(unloadAfterCancelledTimer, 4, "Explicit unloadModels() must not double-unload after timer")

        // 5. idleUnloadSeconds == nil never auto-unloads
        let persistentController = SpySupertonicEngineController()
        let persistentTTS = Supertonic3NativeANESpeechOutputBackend(
            configuration: cfg,
            idleUnloadSeconds: nil,
            engineController: persistentController
        )
        await persistentTTS.prewarm()
        try await Task.sleep(nanoseconds: 200_000_000)
        let persistentUnloads = await persistentController.unloadCount
        XCTAssertEqual(persistentUnloads, 0)
    }

    // MARK: - 6. DispatchMemoryPressureMonitor Lifecycle Idempotency

    func testDispatchMemoryPressureMonitorIdempotentStartAndStop() {
        let monitor = DispatchMemoryPressureMonitor()
        // Stop before start is safe
        monitor.stop()
        // Repeated start and stop are safe and idempotent
        monitor.start { _ in }
        monitor.start { _ in }
        monitor.stop()
        monitor.stop()
        // Restarting after stop is safe
        monitor.start { _ in }
        monitor.stop()
    }

    // MARK: - 7. Orchestrator Pressure Eviction, Active-Work Guards, Non-Overlap & Launch Prewarm

    @MainActor
    func testOrchestratorMemoryPressureEvictionAndActiveWorkProtection() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let trace = EventTraceRecorder()
        let spyLLM = SpyLifecycleLLMBackend()
        let spyCtxLLM = RecordingContextSummaryLLM(trace: trace, shouldFail: false)
        let spySpeech = SpyLifecycleSpeechBackend()
        let spyTTS = SpyLifecycleTTSBackend()
        let summarizer = WindowContextSummarizer(backend: spyCtxLLM)
        let pressureMonitor = StubMemoryPressureMonitor()

        let orch = SkydiveOrchestrator(
            backend: spyLLM,
            speechInput: spySpeech,
            speechOutput: spyTTS,
            windowContextSummarizer: summarizer,
            flightRecorder: InteractionFlightRecorder(rootDirectory: dir),
            benchmarksDirectory: dir,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false,
            initialWindowContextLLMEnabled: true,
            memoryPolicy: .default,
            memoryPressureMonitor: pressureMonitor
        )

        orch.startMemoryPressureMonitoring()
        let startCount = pressureMonitor.startCount
        XCTAssertEqual(startCount, 1)

        // Prewarm on launch warms STT and SKIPS TTS prewarm
        orch.prewarmSpeechBackend()
        try await Task.sleep(nanoseconds: 80_000_000)
        let sttPrewarm = await spySpeech.prewarmCount
        let ttsPrewarm = await spyTTS.prewarmCount
        XCTAssertEqual(sttPrewarm, 1)
        XCTAssertEqual(ttsPrewarm, 0, "Default policy must lazy-load Supertonic 3 TTS instead of prewarming on launch")

        // .normal -> no eviction
        await orch.handleMemoryPressure(.normal)
        XCTAssertEqual(orch.state.memoryPressureLevel, .normal)
        let llmNormal = await spyLLM.shutdownCount
        let ttsNormal = await spyTTS.unloadCount
        let sttNormal = await spySpeech.unloadCount
        XCTAssertEqual(llmNormal, 0)
        XCTAssertEqual(ttsNormal, 0)
        XCTAssertEqual(sttNormal, 0)

        // .warning while idle -> evicts LLM + Context LLM + TTS, keeps STT warm
        await orch.handleMemoryPressure(.warning)
        XCTAssertEqual(orch.state.memoryPressureLevel, .warning)
        let llmWarn = await spyLLM.shutdownCount
        let ttsWarn = await spyTTS.unloadCount
        let sttWarn = await spySpeech.unloadCount
        XCTAssertEqual(llmWarn, 1)
        XCTAssertEqual(ttsWarn, 1)
        XCTAssertEqual(sttWarn, 0, "Warning pressure must keep STT warm")

        // .warning while speaking -> protects active TTS while still evicting idle LLM
        await orch.dispatch(.readingStarted(headline: "Reading"))
        XCTAssertTrue(orch.state.isSpeaking)
        await orch.handleMemoryPressure(.warning)
        let llmWhileSpeaking = await spyLLM.shutdownCount
        let ttsProtected = await spyTTS.unloadCount
        XCTAssertEqual(llmWhileSpeaking, 2, "Idle LLM should still be evicted while speaking")
        XCTAssertEqual(ttsProtected, 1, "Active TTS must not be evicted while speaking")
        await orch.dispatch(.ttsFinished)
        XCTAssertFalse(orch.state.isSpeaking)

        // .warning while processing -> protects active LLM & STT while evicting idle TTS
        orch.setSpeechRefinementEnabled(true)
        await spyLLM.setHoldNextRequest(true)
        let processTask = Task { @MainActor in
            await orch.dispatch(.finalTranscript("hello world"))
        }
        for _ in 0..<40 {
            if orch.state.isProcessing { break }
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        XCTAssertTrue(orch.state.isProcessing, "Expected orchestrator to be in processing state")
        await orch.handleMemoryPressure(.warning)
        let llmProtected = await spyLLM.shutdownCount
        let ttsWhileProcessing = await spyTTS.unloadCount
        XCTAssertEqual(llmProtected, 2, "Active LLM must not be evicted while processing")
        XCTAssertEqual(ttsWhileProcessing, 2, "Idle TTS should still be evicted while processing")
        await spyLLM.releaseHeldRequest()
        _ = await processTask.value
        orch.setSpeechRefinementEnabled(false)

        // .critical while actively listening -> protects active STT while still evicting idle LLM + TTS
        await orch.dispatch(.primaryHotkeyPressed)
        XCTAssertTrue(orch.state.isListening)
        await orch.handleMemoryPressure(.critical)
        XCTAssertEqual(orch.state.memoryPressureLevel, .critical)
        let sttListeningProtected = await spySpeech.unloadCount
        let llmCritListening = await spyLLM.shutdownCount
        let ttsCritListening = await spyTTS.unloadCount
        XCTAssertEqual(sttListeningProtected, 0, "Active STT must never be evicted while listening")
        XCTAssertEqual(llmCritListening, 3)
        XCTAssertEqual(ttsCritListening, 3)
        await orch.stopListening()

        // .critical while completely idle -> evicts LLM + TTS + STT
        await orch.handleMemoryPressure(.critical)
        let sttCritIdle = await spySpeech.unloadCount
        XCTAssertEqual(sttCritIdle, 1, "Idle STT must be evicted under critical pressure")

        // shutdownBackendsImmediately stops pressure monitor
        orch.shutdownBackendsImmediately()
        XCTAssertEqual(pressureMonitor.stopCount, 1)
    }

    @MainActor
    func testOrchestratorUnconditionallyDefersContextLLMWhileListeningAndToggleDisablesIt() async throws {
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
            speechOutput: SpyLifecycleTTSBackend(),
            windowContextSummarizer: summarizer,
            flightRecorder: InteractionFlightRecorder(rootDirectory: dir),
            benchmarksDirectory: dir,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false,
            initialWindowContextLLMEnabled: true
        )

        // Even with NO manual mode toggle, Context LLM cache misses NEVER overlap active listening
        await orch.dispatch(.primaryHotkeyPressed)
        XCTAssertTrue(orch.state.isListening)
        let ws = WorkspaceSnapshot(cursor: CursorContext(appName: "Terminal", bundleIdentifier: "com.apple.Terminal", windowTitle: "test", precedingText: "Some long context about Swift actors and CoreML models running on Apple Silicon."))
        orch.scheduleWindowContextSummaryRefresh(workspace: ws, expectedEpoch: 0)
        try await Task.sleep(nanoseconds: 120_000_000)
        let duringListenCalls = await trace.snapshot()
        XCTAssertTrue(duringListenCalls.isEmpty, "Context LLM must NEVER run on cache miss while mic is active")
        await orch.stopListening()

        // Disabling Window Context LLM persists and leaves STT warm (no unnecessary backend reload!)
        orch.setWindowContextLLMEnabled(false, persistTo: defaults)
        XCTAssertFalse(orch.state.windowContextLLMEnabled)
        XCTAssertFalse(WindowContextLLMPreference.loadPersisted(from: defaults))
        try await Task.sleep(nanoseconds: 80_000_000)
        let unloaded = await spySpeech.unloadCount
        XCTAssertEqual(unloaded, 0, "Disabling Context LLM must not tear down warm STT")
    }

    // MARK: - 8. WindowContextSummarizer Hooks (Cache Miss Only + Error Safety)

    func testWindowContextSummarizerExecutionHooksRunOnlyOnCacheMissAndOnError() async {
        let trace = EventTraceRecorder()
        let stubLLM = RecordingContextSummaryLLM(trace: trace, shouldFail: false)
        let hooks = WindowContextLLMExecutionHooks(
            beforeLLMCall: { await trace.append("before") },
            afterLLMCall: { await trace.append("after") }
        )
        let summarizer = WindowContextSummarizer(backend: stubLLM, executionHooks: hooks)
        let raw = WindowContextRawInput(appName: "Terminal", windowTitle: "skydive", rawWindowText: "Working on Swift concurrency and CoreML ANE decoding.", userGlossary: ["Skydive"])

        let r1 = await summarizer.summarizeRawInput(raw, focusSessionKey: "term:1")
        XCTAssertEqual(r1.source, .llmGenerated)
        let events1 = await trace.snapshot()
        XCTAssertEqual(events1, ["before", "llm", "after"])

        let r2 = await summarizer.summarizeRawInput(raw, focusSessionKey: "term:1")
        XCTAssertEqual(r2.source, .cacheHit)
        let events2 = await trace.snapshot()
        XCTAssertEqual(events2, ["before", "llm", "after"])

        let r3 = await summarizer.summarizeRawInput(WindowContextRawInput(appName: "Notes", windowTitle: "", rawWindowText: "", userGlossary: []), focusSessionKey: "notes:1")
        XCTAssertEqual(r3.source, .emptyInput)
        let events3 = await trace.snapshot()
        XCTAssertEqual(events3, ["before", "llm", "after"])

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

    // MARK: - 9. Speech Backend Default & Silero Neural VAD Preservation

    func testSpeechBackendDefaultAndSileroVADPreserved() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let cohereDir = dir.appendingPathComponent("cohere-transcribe-2.0-nano-ane", isDirectory: true)
        try createSyntheticCohereBundle(at: cohereDir)
        let env = [
            "SKYDIVE_MODELS_DIR": dir.path,
            "SKYDIVE_REPO_ROOT": dir.appendingPathComponent("no-repo").path,
        ]
        XCTAssertTrue(SpeechInputBackendFactory.makeDefault(environment: env) is Cohere2NanoANEBackend)

        var appleEnv = env
        appleEnv["SKYDIVE_STT_ENGINE"] = "apple"
        XCTAssertTrue(SpeechInputBackendFactory.makeDefault(environment: appleEnv) is AppleSpeechAnalyzerBackend)

        let energyFallback = HysteresisVAD.makeLiveDictationVAD(
            maxUtteranceSeconds: 28.0,
            environment: ["SKYDIVE_VAD_MODE": "energy"]
        )
        XCTAssertFalse(energyFallback.usesNeuralVAD)

        if SileroCoreMLSpeechScorer.loadDefault() != nil {
            let largeCfg = WhisperCoreMLANEConfiguration(variant: .largeV3, modelDirectory: "/nonexistent/large")
            let standalone = WhisperCoreMLANEBackend(configuration: largeCfg)
            let before = await standalone.debugUsesNeuralVAD()
            XCTAssertTrue(before)
            await standalone.unloadModels()
            let after = await standalone.debugUsesNeuralVAD()
            XCTAssertTrue(after)
        }
    }

    // MARK: - Helpers

    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-mempolicy-test-\(UUID().uuidString)", isDirectory: true)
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
    private var holdNextRequest = false
    private var pendingContinuation: CheckedContinuation<Void, Never>?

    func setHoldNextRequest(_ hold: Bool) {
        holdNextRequest = hold
    }

    func releaseHeldRequest() {
        holdNextRequest = false
        pendingContinuation?.resume()
        pendingContinuation = nil
    }

    func checkHealth() async -> StochasticBackendStatus {
        StochasticBackendStatus(backendName: backendName, isAvailable: false, detail: "spy", activeModel: nil)
    }

    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        if holdNextRequest {
            await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
                pendingContinuation = cont
            }
        }
        throw StochasticBackendError.backendUnavailable("spy")
    }

    func shutdown() async {
        shutdownCount += 1
    }
}

private actor SpyLifecycleSpeechBackend: SpeechInputBackend {
    nonisolated let backendName = "SpyLifecycleSpeech"
    private(set) var prewarmCount = 0
    private(set) var unloadCount = 0

    func startListening(onEvent: @escaping @Sendable (SpeechInputEvent) -> Void) async throws {}
    func stopListening() async {}
    func prewarm() async {
        prewarmCount += 1
    }
    func unloadModels() async {
        unloadCount += 1
    }
}

private actor SpyLifecycleTTSBackend: SpeechOutputBackend {
    nonisolated let backendName = "SpyLifecycleTTS"
    private(set) var prewarmCount = 0
    private(set) var unloadCount = 0
    var isSpeaking: Bool { false }

    func speak(_ text: String, rate: Float?) async {}
    func stopImmediately() async {}
    func prewarm() async {
        prewarmCount += 1
    }
    func unloadModels() async {
        unloadCount += 1
    }
}

private actor SpySupertonicEngineController: Supertonic3ANEEngineControlling {
    private(set) var prewarmCount = 0
    private(set) var synthCount = 0
    private(set) var unloadCount = 0

    func prewarm() async {
        prewarmCount += 1
    }

    func synthesizeWAV(text: String, voice: String?, speed: Float?) async -> Data? {
        synthCount += 1
        // Return empty Data so playbackTask exits immediately without touching audio hardware
        return Data()
    }

    func unloadModels() async {
        unloadCount += 1
    }
}

private final class StubMemoryPressureMonitor: MemoryPressureObserving, @unchecked Sendable {
    private let lock = NSLock()
    private(set) var startCount = 0
    private(set) var stopCount = 0
    private var handler: (@Sendable (SkydiveMemoryPressureLevel) -> Void)?

    func start(onChange: @escaping @Sendable (SkydiveMemoryPressureLevel) -> Void) {
        lock.lock()
        startCount += 1
        handler = onChange
        lock.unlock()
    }

    func stop() {
        lock.lock()
        stopCount += 1
        handler = nil
        lock.unlock()
    }
}
