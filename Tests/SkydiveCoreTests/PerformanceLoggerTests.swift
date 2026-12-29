import Foundation
import XCTest
@testable import SkydiveCore

final class PerformanceLoggerTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-perf-logger-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func makeHardware(chip: String = "Apple M4") -> SkydiveHardwareProfile {
        SkydiveHardwareProfile(
            chipName: chip,
            modelIdentifier: "Mac16,1",
            physicalMemoryGB: 16.0,
            logicalCPUCount: 10,
            performanceCoreCount: 4,
            efficiencyCoreCount: 6,
            gpuName: chip,
            gpuRecommendedMaxWorkingSetMB: 10_922,
            osVersion: "Version 26.0",
            appVersion: "v0.3.5"
        )
    }

    private func makePressure(
        thermal: String = "nominal",
        lowPower: Bool = false,
        swapMB: Double = 0,
        compressedMB: Double = 100,
        pressureLevel: String = "normal"
    ) -> SkydiveSystemPressureSnapshot {
        SkydiveSystemPressureSnapshot(
            thermalState: thermal,
            lowPowerMode: lowPower,
            appFootprintMB: 180,
            childFootprintMB: 0,
            totalFootprintMB: 180,
            compressedMemoryMB: compressedMB,
            swapUsedMB: swapMB,
            availableMemoryMB: 4096,
            memoryPressureLevel: pressureLevel
        )
    }

    // MARK: - 1. Logger Edge Cases

    func testDisabledLoggerWritesNothingAndAllEventKindsRoundTrip() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let logURL = dir.appendingPathComponent("nested/perf.jsonl")

        let disabled = SkydivePerformanceLogger(logFileURL: logURL, enabled: false)
        disabled.recordMicStart(
            MicStartPerfPayload(
                totalMs: 32,
                captureMode: "direct_dictation",
                requireEchoCancellation: false,
                engineMode: "direct_hal",
                usedStandby: true,
                retriedFallback: false,
                deviceName: "Built-in Mic"
            )
        )
        XCTAssertFalse(FileManager.default.fileExists(atPath: logURL.path))
        XCTAssertTrue(disabled.readEvents().isEmpty)

        let logger = SkydivePerformanceLogger(logFileURL: logURL, enabled: true, sessionID: "sess1234")
        let baseDate = Date(timeIntervalSince1970: 1_700_000_000)

        logger.record(SkydivePerfEvent(
            timestamp: baseDate,
            kind: .sessionHeader,
            pressure: makePressure(),
            sessionHeader: SessionHeaderPerfPayload(
                reason: "launch",
                hardware: makeHardware(),
                sttBackend: "Whisper Spec V2",
                llmBackend: "Metal Direct",
                whisperComputeMode: "ane",
                lowMemoryMode: false,
                deliveryMode: "direct_cursor_dictation",
                speechRefinementEnabled: false,
                windowContextLLMEnabled: true,
                windowContextMaxChars: 2400,
                vadMode: "silero_auto",
                audioRoute: "MacBook Pro Microphone"
            )
        ))
        logger.record(SkydivePerfEvent(
            timestamp: baseDate.addingTimeInterval(1),
            kind: .modelLoad,
            pressure: makePressure(),
            modelLoad: ModelLoadPerfPayload(
                component: "whisper_v2_whisper_large_v3_ane",
                variant: "whisper_large_v3_ane",
                computeUnits: "enc=cpu_ane,dec=cpu_ane",
                isSplitEncoder: true,
                verifyT: 16,
                loadVerifyModel: true,
                melLoadMs: 50,
                encoderLoadMs: 400,
                crossKVLoadMs: 120,
                prefillLoadMs: 250,
                decodeLoadMs: 250,
                verifyLoadMs: 260,
                tokenizerLoadMs: 40,
                totalMs: 1370,
                wasReload: false
            )
        ))
        logger.record(SkydivePerfEvent(
            timestamp: baseDate.addingTimeInterval(2),
            kind: .micStart,
            micStart: MicStartPerfPayload(
                totalMs: 35,
                captureMode: "direct_dictation",
                requireEchoCancellation: false,
                engineMode: "direct_hal",
                usedStandby: true,
                retriedFallback: false,
                deviceName: "Built-in Mic"
            )
        ))
        logger.record(SkydivePerfEvent(
            timestamp: baseDate.addingTimeInterval(3),
            kind: .sttUtterance,
            sttUtterance: STTUtterancePerfSnapshot(
                engine: "whisper_spec",
                variant: "whisper_large_v3_ane",
                computeMode: "ane",
                vadMode: "silero",
                completionReason: "hangover",
                audioDurationSec: 2.5,
                hangoverDurationMs: 750,
                queueWaitMs: 1.2,
                preEncodeHit: true,
                preEncodeMissReason: "none",
                hangoverWaitMs: 20,
                hangoverPreEncodeMs: 140,
                hangoverDraftMs: 90,
                encoderTotalMs: 130,
                decodeLoopMs: 110,
                generatedTokens: 12,
                verifyCalls: 3,
                draftTokens: 11,
                acceptedDraftTokens: 10,
                acceptanceRate: 0.91,
                usedSpecVerify: true,
                msPerToken: 9.1,
                msPerVerifyCall: 36.7,
                sttWallMs: 145,
                sttPostSpeechEstimateMs: 895,
                vadFramesScored: 75,
                vadAvgFrameMs: 0.8,
                vadMaxFrameMs: 2.1,
                emittedAtUptimeSeconds: 1234.5 // transient; must not be serialized
            )
        ))
        logger.record(SkydivePerfEvent(
            timestamp: baseDate.addingTimeInterval(4),
            kind: .turnEndToEnd,
            turnEndToEnd: TurnEndToEndPerfPayload(
                appName: "Terminal",
                deliveryMode: "direct_cursor_dictation",
                speechRefinementEnabled: false,
                injectionMethod: "pasteboard_cmd_v",
                wordCount: 8,
                charCount: 42,
                sttEngine: "whisper_spec",
                sttComputeMode: "ane",
                preEncodeHit: true,
                usedSpecVerify: true,
                audioDurationSec: 2.5,
                hangoverDurationMs: 750,
                sttWallMs: 145,
                dispatchHopMs: 2,
                cursorInspectMs: 8,
                ocrContextMs: 0,
                refineMs: 0,
                routeMs: 0.2,
                actuatorMs: 18,
                recordAndRefreshMs: 5,
                orchestratorTotalMs: 32,
                endToEndPostVadMs: 173.2,
                perceivedTotalMs: 923.2
            )
        ))
        logger.record(SkydivePerfEvent(
            timestamp: baseDate.addingTimeInterval(5),
            kind: .llmInference,
            llmInference: LLMInferencePerfPayload(
                backendName: "MetalDirect",
                schemaName: "WindowContextSummaryOutput",
                draftMode: "none",
                lowMemoryMmap: true,
                wasColdSpawn: true,
                spawnMs: 420,
                ttftMs: 55,
                totalMs: 650,
                decodeTokensPerSecond: 85.0,
                effectiveBandwidthGBs: 92.5,
                acceptedPerVerify: 1.0,
                aneActive: false,
                aneDraftStepMs: 0,
                prefillCachedTokens: 0,
                prefillComputedTokens: 120
            )
        ))
        logger.record(SkydivePerfEvent(
            timestamp: baseDate.addingTimeInterval(6),
            kind: .contextSummary,
            contextSummary: ContextSummaryPerfPayload(
                appName: "Terminal",
                source: "llm_generated",
                rawChars: 1800,
                totalMs: 700,
                ocrMs: 20,
                llmMs: 650,
                mutexOverheadMs: 30
            )
        ))
        logger.record(SkydivePerfEvent(
            timestamp: baseDate.addingTimeInterval(7),
            kind: .focusSwitch,
            focusSwitch: FocusSwitchPerfPayload(
                fromApp: "Terminal",
                toApp: "Xcode",
                micActive: true,
                totalMs: 12,
                sttResetMs: 5,
                terminalRefreshMs: 0
            )
        ))

        let events = logger.readEvents()
        XCTAssertEqual(events.count, 8)
        XCTAssertEqual(events.map(\.kind), SkydivePerfEventKind.allCases)
        XCTAssertTrue(events.allSatisfy { $0.sessionID == "sess1234" })
        // Transient emittedAtUptimeSeconds must not be persisted.
        XCTAssertNil(events[3].sttUtterance?.emittedAtUptimeSeconds)
        let rawText = try String(contentsOf: logURL, encoding: .utf8)
        XCTAssertFalse(rawText.contains("emittedAtUptimeSeconds"))

        // Boundary filters: limit & since
        XCTAssertTrue(logger.readEvents(limit: 0).isEmpty)
        XCTAssertEqual(logger.readEvents(limit: 2).count, 2)
        XCTAssertEqual(logger.readEvents(limit: 50).count, 8)
        XCTAssertEqual(logger.readEvents(since: baseDate.addingTimeInterval(5)).count, 3)
        XCTAssertTrue(logger.readEvents(since: baseDate.addingTimeInterval(100)).isEmpty)
    }

    func testRotationCorruptedLineSkippingAndClearLogs() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let logURL = dir.appendingPathComponent("perf.jsonl")
        let backupURL = URL(fileURLWithPath: logURL.path + ".1")

        let logger = SkydivePerformanceLogger(logFileURL: logURL, maxFileBytes: 1024, enabled: true)
        let baseDate = Date(timeIntervalSince1970: 1_700_000_000)
        for i in 0..<18 {
            logger.record(SkydivePerfEvent(
                timestamp: baseDate.addingTimeInterval(Double(i)),
                kind: .focusSwitch,
                focusSwitch: FocusSwitchPerfPayload(
                    fromApp: "App\(i)",
                    toApp: "Target\(i)",
                    micActive: true,
                    totalMs: Double(i),
                    sttResetMs: 1,
                    terminalRefreshMs: 0
                )
            ))
        }

        XCTAssertTrue(FileManager.default.fileExists(atPath: logURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: backupURL.path))

        // Inject a malformed/truncated line into the active file and verify skipping.
        let handle = try FileHandle(forWritingTo: logURL)
        try handle.seekToEnd()
        try handle.write(contentsOf: Data("{corrupted json line\n\n".utf8))
        try handle.close()

        let stitched = logger.readEvents()
        XCTAssertGreaterThan(stitched.count, 5)
        // Must remain in chronological order across `.1` -> active file.
        for i in 1..<stitched.count {
            XCTAssertLessThanOrEqual(stitched[i - 1].timestamp, stitched[i].timestamp)
        }
        XCTAssertEqual(stitched.last?.focusSwitch?.toApp, "Target17")

        logger.clearLogs()
        XCTAssertFalse(FileManager.default.fileExists(atPath: logURL.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: backupURL.path))
        XCTAssertTrue(logger.readEvents().isEmpty)
    }

    func testConcurrentWritesProduceValidJSONLRecords() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let logURL = dir.appendingPathComponent("concurrent.jsonl")
        let logger = SkydivePerformanceLogger(logFileURL: logURL, maxFileBytes: 1024 * 1024, enabled: true)

        await withTaskGroup(of: Void.self) { group in
            for i in 0..<40 {
                group.addTask {
                    logger.recordMicStart(MicStartPerfPayload(
                        totalMs: Double(i),
                        captureMode: "direct_dictation",
                        requireEchoCancellation: false,
                        engineMode: "direct_hal",
                        usedStandby: true,
                        retriedFallback: false,
                        deviceName: "Mic-\(i % 4)"
                    ))
                }
            }
        }

        XCTAssertEqual(logger.readEvents().count, 40)
    }

    // MARK: - 2. Hardware & Pressure Probes

    func testHardwareProfileAndPressureSnapshotAreSane() {
        let hw = SkydiveHardwareProfile.current()
        XCTAssertFalse(hw.chipName.isEmpty)
        XCTAssertFalse(hw.osVersion.isEmpty)
        XCTAssertGreaterThan(hw.physicalMemoryGB, 0)
        XCTAssertGreaterThan(hw.logicalCPUCount, 0)
        XCTAssertFalse(hw.sanitizedChipSlug.isEmpty)

        let p = SkydiveSystemPressureSnapshot.capture()
        XCTAssertTrue(["nominal", "fair", "serious", "critical", "unknown"].contains(p.thermalState))
        XCTAssertTrue(["normal", "warn", "critical", "unknown"].contains(p.memoryPressureLevel))
        XCTAssertTrue(p.appFootprintMB.isFinite && p.appFootprintMB >= 0)
        XCTAssertTrue(p.compressedMemoryMB.isFinite && p.compressedMemoryMB >= 0)
        XCTAssertTrue(p.swapUsedMB.isFinite && p.swapUsedMB >= 0)
        XCTAssertTrue(p.availableMemoryMB.isFinite && p.availableMemoryMB >= 0)
    }

    // MARK: - 3. Analyzer Math & Diagnostic Rules

    func testLatencyDistributionEdgeCases() {
        XCTAssertEqual(LatencyDistribution.compute(from: []), .empty)
        XCTAssertEqual(LatencyDistribution.compute(from: [-5, .nan, .infinity, -.infinity]), .empty)

        let single = LatencyDistribution.compute(from: [42.0])
        XCTAssertEqual(single.count, 1)
        XCTAssertEqual(single.min, 42.0)
        XCTAssertEqual(single.p50, 42.0)
        XCTAssertEqual(single.p90, 42.0)
        XCTAssertEqual(single.p99, 42.0)
        XCTAssertEqual(single.max, 42.0)
        XCTAssertEqual(single.mean, 42.0)

        let ten = LatencyDistribution.compute(from: [10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
        XCTAssertEqual(ten.count, 10)
        XCTAssertEqual(ten.min, 10)
        XCTAssertEqual(ten.max, 100)
        XCTAssertEqual(ten.mean, 55.0, accuracy: 0.001)
        XCTAssertEqual(ten.p50, 55.0, accuracy: 0.001)
        XCTAssertEqual(ten.p90, 91.0, accuracy: 0.001)
        XCTAssertEqual(ten.p99, 99.1, accuracy: 0.001)
    }

    func testEmptyEventsProduceValidReportAndMarkdown() {
        let report = SkydivePerformanceAnalyzer.analyze(events: [])
        XCTAssertEqual(report.eventCount, 0)
        XCTAssertTrue(report.findings.isEmpty)
        let md = SkydivePerformanceAnalyzer.renderMarkdownReport(for: report)
        XCTAssertTrue(md.contains("# Skydive Performance Report"))
        XCTAssertTrue(md.contains("No bottlenecks detected"))
    }

    func testHealthyBaselineProducesZeroWarnings() {
        let events: [SkydivePerfEvent] = [
            SkydivePerfEvent(
                kind: .sessionHeader,
                pressure: makePressure(),
                sessionHeader: SessionHeaderPerfPayload(
                    reason: "launch",
                    hardware: makeHardware(chip: "Apple M4 Max"),
                    sttBackend: "Whisper Spec V2",
                    llmBackend: "Metal Direct",
                    whisperComputeMode: "gpu",
                    lowMemoryMode: false,
                    deliveryMode: "direct_cursor_dictation",
                    speechRefinementEnabled: false,
                    windowContextLLMEnabled: false,
                    windowContextMaxChars: 2400,
                    vadMode: "silero_auto",
                    audioRoute: "MacBook Pro Microphone"
                )
            ),
            SkydivePerfEvent(
                kind: .micStart,
                pressure: makePressure(),
                micStart: MicStartPerfPayload(
                    totalMs: 36,
                    captureMode: "direct_dictation",
                    requireEchoCancellation: false,
                    engineMode: "direct_hal",
                    usedStandby: true,
                    retriedFallback: false,
                    deviceName: "Built-in Mic"
                )
            ),
            SkydivePerfEvent(
                kind: .sttUtterance,
                pressure: makePressure(),
                sttUtterance: STTUtterancePerfSnapshot(
                    engine: "whisper_spec",
                    variant: "whisper_large_v3_ane",
                    computeMode: "gpu",
                    vadMode: "silero",
                    preEncodeHit: true,
                    hangoverWaitMs: 10,
                    hangoverPreEncodeMs: 90,
                    encoderTotalMs: 90,
                    decodeLoopMs: 120,
                    generatedTokens: 15,
                    verifyCalls: 3,
                    acceptanceRate: 0.9,
                    usedSpecVerify: true,
                    msPerVerifyCall: 40,
                    sttWallMs: 140,
                    vadAvgFrameMs: 0.6,
                    vadMaxFrameMs: 1.8
                )
            ),
            SkydivePerfEvent(
                kind: .turnEndToEnd,
                pressure: makePressure(),
                turnEndToEnd: TurnEndToEndPerfPayload(
                    appName: "Terminal",
                    deliveryMode: "direct_cursor_dictation",
                    speechRefinementEnabled: false,
                    injectionMethod: "pasteboard_cmd_v",
                    wordCount: 6,
                    charCount: 30,
                    sttEngine: "whisper_spec",
                    sttComputeMode: "gpu",
                    preEncodeHit: true,
                    usedSpecVerify: true,
                    audioDurationSec: 2.0,
                    hangoverDurationMs: 750,
                    sttWallMs: 140,
                    dispatchHopMs: 2,
                    cursorInspectMs: 6,
                    ocrContextMs: 0,
                    refineMs: 0,
                    routeMs: 0,
                    actuatorMs: 18,
                    recordAndRefreshMs: 4,
                    orchestratorTotalMs: 28,
                    endToEndPostVadMs: 166,
                    perceivedTotalMs: 916
                )
            ),
        ]

        let report = SkydivePerformanceAnalyzer.analyze(events: events)
        XCTAssertTrue(report.findings.isEmpty, "Unexpected findings: \(report.findings.map(\.id))")
    }

    func testAllDiagnosticRulesTriggerOnBottleneckedM4Trace() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let stressedPressure = makePressure(
            thermal: "serious",
            lowPower: true,
            swapMB: 2500,
            compressedMB: 4000,
            pressureLevel: "warn"
        )
        var events: [SkydivePerfEvent] = [
            SkydivePerfEvent(
                kind: .sessionHeader,
                pressure: stressedPressure,
                sessionHeader: SessionHeaderPerfPayload(
                    reason: "launch",
                    hardware: makeHardware(chip: "Apple M4"),
                    sttBackend: "Whisper Spec V2",
                    llmBackend: "Metal Direct",
                    whisperComputeMode: "ane",
                    lowMemoryMode: true,
                    lowMemoryPlan: "mutex",
                    deliveryMode: "direct_cursor_dictation",
                    speechRefinementEnabled: false,
                    windowContextLLMEnabled: true,
                    windowContextMaxChars: 2400,
                    vadMode: "silero_auto",
                    audioRoute: "Built-in Mic"
                )
            ),
        ]

        // 3 reloads
        for r in 0..<3 {
            events.append(SkydivePerfEvent(
                kind: .modelLoad,
                pressure: stressedPressure,
                modelLoad: ModelLoadPerfPayload(
                    component: "whisper_v2_whisper_large_v3_turbo_ane",
                    variant: "whisper_large_v3_turbo_ane",
                    computeUnits: "enc=cpu_ane,dec=cpu_ane",
                    totalMs: 1200,
                    wasReload: r > 0
                )
            ))
        }
        // Cold mic starts
        for _ in 0..<2 {
            events.append(SkydivePerfEvent(
                kind: .micStart,
                pressure: stressedPressure,
                micStart: MicStartPerfPayload(
                    totalMs: 1500,
                    captureMode: "direct_dictation",
                    requireEchoCancellation: false,
                    engineMode: "voice_processing",
                    usedStandby: false,
                    retriedFallback: true,
                    deviceName: "Bluetooth"
                )
            ))
        }
        // 3 slow STT utterances with pre-encode misses, fallback draft, slow encoder/decode, slow VAD
        for _ in 0..<3 {
            events.append(SkydivePerfEvent(
                kind: .sttUtterance,
                pressure: stressedPressure,
                sttUtterance: STTUtterancePerfSnapshot(
                    engine: "whisper_spec",
                    variant: "whisper_large_v3_ane",
                    computeMode: "ane",
                    vadMode: "silero",
                    preEncodeHit: false,
                    preEncodeMissReason: "tail_not_silent",
                    hangoverWaitMs: 320,
                    hangoverPreEncodeMs: 410,
                    fallbackPreEncodeMs: 220,
                    fallbackDraftMs: 180,
                    encoderTotalMs: 290,
                    decodeLoopMs: 480,
                    generatedTokens: 12,
                    verifyCalls: 4,
                    acceptanceRate: 0.4,
                    usedSpecVerify: false,
                    msPerVerifyCall: 120,
                    sttWallMs: 920,
                    vadAvgFrameMs: 6.5,
                    vadMaxFrameMs: 21.0
                )
            ))
        }
        // Slow cursor/paste turn
        events.append(SkydivePerfEvent(
            kind: .turnEndToEnd,
            pressure: stressedPressure,
            turnEndToEnd: TurnEndToEndPerfPayload(
                appName: "SlowElectronApp",
                deliveryMode: "direct_cursor_dictation",
                speechRefinementEnabled: false,
                injectionMethod: "pasteboard_cmd_v",
                wordCount: 5,
                charCount: 25,
                sttEngine: "whisper_spec",
                sttComputeMode: "ane",
                preEncodeHit: false,
                usedSpecVerify: false,
                audioDurationSec: 2.0,
                hangoverDurationMs: 750,
                sttWallMs: 920,
                dispatchHopMs: 5,
                cursorInspectMs: 85,
                ocrContextMs: 0,
                refineMs: 0,
                routeMs: 0,
                actuatorMs: 140,
                recordAndRefreshMs: 10,
                orchestratorTotalMs: 240,
                endToEndPostVadMs: 1150,
                perceivedTotalMs: 1900
            )
        ))
        // Slow context LLM with mutex overhead
        events.append(SkydivePerfEvent(
            kind: .contextSummary,
            pressure: stressedPressure,
            contextSummary: ContextSummaryPerfPayload(
                appName: "Terminal",
                source: "llm_generated",
                rawChars: 2400,
                totalMs: 2400,
                ocrMs: 50,
                llmMs: 1900,
                mutexOverheadMs: 450
            )
        ))

        let report = SkydivePerformanceAnalyzer.analyze(events: events)
        let findingIDs = Set(report.findings.map(\.id))
        let expected: Set<String> = [
            "memory_pressure_or_swap",
            "thermal_throttling",
            "low_power_mode",
            "frequent_model_reloads",
            "hidden_fallback_draft_or_preencode",
            "hangover_preencode_miss",
            "whisper_encoder_slow",
            "whisper_decode_slow",
            "silero_vad_cpu_stall",
            "mic_cold_start",
            "slow_cursor_or_paste",
            "slow_context_llm",
        ]
        XCTAssertEqual(findingIDs, expected)

        let logger = SkydivePerformanceLogger(logFileURL: dir.appendingPathComponent("perf.jsonl"), enabled: true)
        for ev in events { logger.record(ev) }
        let outURL = dir.appendingPathComponent("report.md")
        let exported = try SkydivePerformanceAnalyzer.exportMarkdownReport(from: logger, to: outURL)
        XCTAssertEqual(exported, outURL)
        let md = try String(contentsOf: outURL, encoding: .utf8)
        XCTAssertTrue(md.contains("## Automated Bottleneck Findings"))
        XCTAssertTrue(md.contains("Apple M4"))
        XCTAssertTrue(md.contains("## STT Internal Breakdown"))
        XCTAssertTrue(md.contains("tail_not_silent"))
    }

    // MARK: - 4. Orchestrator End-to-End Integration & Privacy Invariant

    @MainActor
    func testOrchestratorRecordsTurnPerfWithoutLeakingTranscriptText() async throws {
        let dir = try makeTempDir()
        let logURL = dir.appendingPathComponent("perf.jsonl")
        defer {
            SkydivePerformanceLogger.shared.configure(
                logFileURL: SkydivePerformanceLogger.defaultLogFileURL,
                enabled: false,
                mirrorSummaryToRuntimeLog: false
            )
            try? FileManager.default.removeItem(at: dir)
        }
        SkydivePerformanceLogger.shared.configure(
            logFileURL: logURL,
            enabled: true,
            mirrorSummaryToRuntimeLog: false
        )

        let secret = "SUPER_SECRET_PASSWORD_12345"
        let mockSTT = PerfMockSpeechInput(
            snapshot: STTUtterancePerfSnapshot(
                engine: "whisper_spec",
                variant: "whisper_large_v3_ane",
                computeMode: "ane",
                vadMode: "silero",
                audioDurationSec: 1.8,
                hangoverDurationMs: 750,
                preEncodeHit: true,
                usedSpecVerify: true,
                sttWallMs: 185,
                emittedAtUptimeSeconds: CFAbsoluteTimeGetCurrent() - 0.012
            )
        )
        let recorder = InteractionFlightRecorder(rootDirectory: dir.appendingPathComponent("rec"))
        let orch = SkydiveOrchestrator(
            backend: PerfDummyBackend(),
            speechInput: mockSTT,
            speechOutput: PerfDummySpeechOutput(),
            cursorInspector: PerfStaticCursorInspector(),
            textInjector: PerfDummyInjector(),
            terminalProvider: PerfDummyTerminalProvider(),
            antigravityClient: PerfDummyAntigravityClient(),
            screenCapture: nil,
            flightRecorder: recorder,
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false
        )

        _ = await orch.processUtterance(secret)

        XCTAssertNotNil(orch.state.lastTurnPerfSummary)
        let events = SkydivePerformanceLogger.shared.readEvents()
        let turn = try XCTUnwrap(events.first(where: { $0.kind == .turnEndToEnd })?.turnEndToEnd)
        XCTAssertEqual(turn.sttEngine, "whisper_spec")
        XCTAssertEqual(turn.sttWallMs, 185)
        XCTAssertEqual(turn.hangoverDurationMs, 750)
        XCTAssertTrue(turn.preEncodeHit)
        XCTAssertTrue(turn.usedSpecVerify)
        XCTAssertEqual(turn.wordCount, 1)
        XCTAssertEqual(turn.charCount, secret.count)
        XCTAssertGreaterThanOrEqual(turn.dispatchHopMs, 10.0)
        XCTAssertGreaterThan(turn.endToEndPostVadMs, 185.0)
        XCTAssertEqual(turn.perceivedTotalMs, turn.hangoverDurationMs + turn.endToEndPostVadMs, accuracy: 0.01)

        // Privacy invariant: neither perf.jsonl nor Markdown report may ever contain the transcript.
        let rawLog = try String(contentsOf: logURL, encoding: .utf8)
        XCTAssertFalse(rawLog.contains(secret))
        let md = orch.generatePerformanceReportMarkdown()
        XCTAssertFalse(md.contains(secret))
    }

    // MARK: - 5. VAD Timing Stats

    func testSpeechProbabilityScorerDefaultStatsAndHangoverDuration() {
        let dummyScorer = PerfDummySpeechScorer()
        let stats = dummyScorer.consumeTimingStats()
        XCTAssertEqual(stats.frames, 0)
        XCTAssertEqual(stats.avgMs, 0)
        XCTAssertEqual(stats.maxMs, 0)

        var vad = HysteresisVAD(
            onsetThreshold: 0.01,
            releaseThreshold: 0.005,
            onsetFramesRequired: 1,
            hangoverSeconds: 0.10,
            maxUtteranceSeconds: 5.0,
            analysisFrameSeconds: 0.020
        )
        let loud = [Float](repeating: 0.2, count: 320)
        let silent = [Float](repeating: 0.0, count: 320)
        _ = vad.processFrames(monoSamples: loud, sampleRate: 16_000)
        var completed = false
        for _ in 0..<10 {
            let actions = vad.processFrames(monoSamples: silent, sampleRate: 16_000)
            if actions.contains(where: { if case .utteranceComplete = $0 { return true }; return false }) {
                completed = true
                break
            }
        }
        XCTAssertTrue(completed)
        XCTAssertEqual(vad.lastCompletionReason, .hangover)
        XCTAssertGreaterThanOrEqual(vad.lastUtteranceHangoverMs, 95.0)

        // Flush resets hangover duration to 0
        _ = vad.processFrames(monoSamples: loud, sampleRate: 16_000)
        _ = vad.flush()
        XCTAssertEqual(vad.lastCompletionReason, .flushed)
        XCTAssertEqual(vad.lastUtteranceHangoverMs, 0.0)
    }
}

// MARK: - Test Doubles

private final class PerfDummySpeechScorer: SpeechProbabilityScorer {
    let name = "dummy"
    let chunkSampleCount = 512
    func predictSpeechProbability(chunk16k: [Float]) -> Float { 0 }
    func resetState() {}
}

private actor PerfMockSpeechInput: SpeechInputBackend {
    nonisolated let backendName = "PerfMockSTT"
    private var queued: [STTUtterancePerfSnapshot]

    init(snapshot: STTUtterancePerfSnapshot) {
        self.queued = [snapshot]
    }

    func startListening(onEvent: @escaping @Sendable (SpeechInputEvent) -> Void) async throws {}
    func stopListening() async {}
    func consumeLastUtterancePerfMetrics() async -> STTUtterancePerfSnapshot? {
        guard !queued.isEmpty else { return nil }
        return queued.removeFirst()
    }
}

private struct PerfDummyBackend: StochasticModelBackend {
    let backendName = "PerfDummyLLM"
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

private struct PerfDummySpeechOutput: SpeechOutputBackend {
    let backendName = "PerfDummyTTS"
    var isSpeaking: Bool { false }
    func speak(_ text: String, rate: Float?) async {}
    func stopImmediately() async {}
}

private struct PerfStaticCursorInspector: CursorInspector {
    func isAccessibilityTrusted() -> Bool { true }
    func inspectFocusedCursor() async -> CursorContext {
        CursorContext(
            appName: "Terminal",
            bundleIdentifier: "com.apple.Terminal",
            windowTitle: "bash",
            elementRole: "AXTextArea",
            isEditable: true,
            isTerminalOrAgentPrompt: true
        )
    }
}

private struct PerfDummyInjector: TextInjector {
    func inject(text: String, submit: Bool, cursor: CursorContext) async throws -> TextInjectionResult {
        TextInjectionResult(method: .pasteboardCmdV, submittedReturn: submit, restoredPasteboard: true)
    }
    func submitCurrentInput() async throws -> TextInjectionResult {
        TextInjectionResult(method: .submitReturnOnly, submittedReturn: true, restoredPasteboard: false)
    }
}

private struct PerfDummyTerminalProvider: TerminalSurfaceProvider {
    func listTerminalTabs() async -> [TerminalTabSnapshot] { [] }
    func focusWindow(windowID: Int, tabIndex: Int?, appBundleID: String?) async -> CodableRect? { nil }
    func openCommandInNewTerminalTab(command: String) async throws {}
}

private struct PerfDummyAntigravityClient: AntigravitySessionClient {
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
