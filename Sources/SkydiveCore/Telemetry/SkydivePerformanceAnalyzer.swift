import Foundation

// MARK: - Distribution & Diagnostic Data Types

public struct LatencyDistribution: Codable, Sendable, Equatable {
    public let count: Int
    public let min: Double
    public let p50: Double
    public let p90: Double
    public let p99: Double
    public let max: Double
    public let mean: Double

    public static let empty = LatencyDistribution(count: 0, min: 0, p50: 0, p90: 0, p99: 0, max: 0, mean: 0)

    public init(count: Int, min: Double, p50: Double, p90: Double, p99: Double, max: Double, mean: Double) {
        self.count = count
        self.min = min
        self.p50 = p50
        self.p90 = p90
        self.p99 = p99
        self.max = max
        self.mean = mean
    }

    public static func compute(from values: [Double]) -> LatencyDistribution {
        let valid = values.filter { $0.isFinite && $0 >= 0 }.sorted()
        guard !valid.isEmpty else { return .empty }
        let sum = valid.reduce(0.0, +)
        return LatencyDistribution(
            count: valid.count,
            min: valid.first ?? 0,
            p50: percentile(sorted: valid, p: 0.50),
            p90: percentile(sorted: valid, p: 0.90),
            p99: percentile(sorted: valid, p: 0.99),
            max: valid.last ?? 0,
            mean: sum / Double(valid.count)
        )
    }

    private static func percentile(sorted: [Double], p: Double) -> Double {
        guard !sorted.isEmpty else { return 0 }
        if sorted.count == 1 { return sorted[0] }
        let clampedP = Swift.max(0.0, Swift.min(1.0, p))
        let pos = clampedP * Double(sorted.count - 1)
        let lo = Int(pos.rounded(.down))
        let hi = Int(pos.rounded(.up))
        if lo == hi { return sorted[lo] }
        let weight = pos - Double(lo)
        return sorted[lo] + (sorted[hi] - sorted[lo]) * weight
    }
}

public enum PerformanceDiagnosticSeverity: String, Codable, Sendable, Equatable {
    case info = "info"
    case warning = "warning"
    case critical = "critical"

    public var badge: String {
        switch self {
        case .info: return "INFO"
        case .warning: return "WARN"
        case .critical: return "CRITICAL"
        }
    }
}

public struct PerformanceDiagnosticFinding: Codable, Sendable, Equatable {
    public let id: String
    public let severity: PerformanceDiagnosticSeverity
    public let title: String
    public let detail: String
    public let recommendation: String

    public init(
        id: String,
        severity: PerformanceDiagnosticSeverity,
        title: String,
        detail: String,
        recommendation: String
    ) {
        self.id = id
        self.severity = severity
        self.title = title
        self.detail = detail
        self.recommendation = recommendation
    }
}

public struct PressureSummary: Codable, Sendable, Equatable {
    public let sampleCount: Int
    public let peakAppFootprintMB: Double
    public let peakTotalFootprintMB: Double
    public let peakCompressedMB: Double
    public let peakSwapUsedMB: Double
    public let minAvailableMB: Double
    public let worstThermalState: String
    public let worstMemoryPressureLevel: String
    public let elevatedThermalRatio: Double
    public let lowPowerModeRatio: Double
    public let memoryPressureWarnOrCriticalRatio: Double
}

public struct TurnPerfSummary: Codable, Sendable, Equatable {
    public let turnCount: Int
    public let perceivedTotalMs: LatencyDistribution
    public let endToEndPostVadMs: LatencyDistribution
    public let sttWallMs: LatencyDistribution
    public let dispatchHopMs: LatencyDistribution
    public let cursorInspectMs: LatencyDistribution
    public let ocrContextMs: LatencyDistribution
    public let refineMs: LatencyDistribution
    public let routeMs: LatencyDistribution
    public let actuatorMs: LatencyDistribution
    public let recordAndRefreshMs: LatencyDistribution
}

public struct STTPerfSummary: Codable, Sendable, Equatable {
    public let utteranceCount: Int
    public let suppressedCount: Int
    public let preEncodeHitRate: Double
    public let preEncodeMissReasons: [String: Int]
    public let specVerifyRate: Double
    public let meanAcceptanceRate: Double
    public let meanAcceptedPerVerify: Double
    public let sttWallMs: LatencyDistribution
    public let queueWaitMs: LatencyDistribution
    public let hangoverWaitMs: LatencyDistribution
    public let hangoverPreEncodeMs: LatencyDistribution
    public let hangoverDraftMs: LatencyDistribution
    public let fallbackPreEncodeMs: LatencyDistribution
    public let fallbackDraftMs: LatencyDistribution
    public let melMs: LatencyDistribution
    public let encoderCoreMs: LatencyDistribution
    public let crossKVMs: LatencyDistribution
    public let encoderTotalMs: LatencyDistribution
    public let sotDetectMs: LatencyDistribution
    public let prefillMs: LatencyDistribution
    public let decodeLoopMs: LatencyDistribution
    public let msPerToken: LatencyDistribution
    public let msPerVerifyCall: LatencyDistribution
    public let vadAvgFrameMs: LatencyDistribution
    public let vadMaxFrameMs: LatencyDistribution
}

public struct LLMPerfSummary: Codable, Sendable, Equatable {
    public let callCount: Int
    public let coldSpawnCount: Int
    public let ttftMs: LatencyDistribution
    public let totalMs: LatencyDistribution
    public let spawnMs: LatencyDistribution
    public let decodeTokensPerSecond: LatencyDistribution
    public let effectiveBandwidthGBs: LatencyDistribution
}

public struct ContextSummaryPerfSummary: Codable, Sendable, Equatable {
    public let totalCalls: Int
    public let cacheHits: Int
    public let llmGenerated: Int
    public let failures: Int
    public let totalMs: LatencyDistribution
    public let llmMs: LatencyDistribution
    public let mutexOverheadMs: LatencyDistribution
}

public struct StartupPerfSummary: Codable, Sendable, Equatable {
    public let micStartCount: Int
    public let micStandbyHitRate: Double
    public let micStartMs: LatencyDistribution
    public let modelLoadCountsByComponent: [String: Int]
    public let modelReloadCountsByComponent: [String: Int]
    public let modelLoadMsByComponent: [String: LatencyDistribution]
}

public struct SkydivePerformanceReport: Codable, Sendable, Equatable {
    public let generatedAt: Date
    public let eventCount: Int
    public let timeRangeStart: Date?
    public let timeRangeEnd: Date?
    public let hardware: SkydiveHardwareProfile?
    public let hardwareRoofline: AppleSiliconRooflineSpecs?
    public let latestConfig: SessionHeaderPerfPayload?
    public let pressureSummary: PressureSummary
    public let turnSummary: TurnPerfSummary
    public let sttSummary: STTPerfSummary
    public let llmSummary: LLMPerfSummary
    public let contextSummary: ContextSummaryPerfSummary
    public let startupSummary: StartupPerfSummary
    public let minedMetrics: MinedPerformanceMetrics
    public let findings: [PerformanceDiagnosticFinding]
}

// MARK: - Analyzer & Markdown Report Generator

public enum SkydivePerformanceAnalyzer {
    public static func analyze(
        events: [SkydivePerfEvent],
        now: Date = Date()
    ) -> SkydivePerformanceReport {
        let timeStart = events.map(\.timestamp).min()
        let timeEnd = events.map(\.timestamp).max()

        let headers = events.compactMap(\.sessionHeader)
        let latestConfig = headers.last
        let hardware = latestConfig?.hardware

        // Pressure summary
        let pressures = events.compactMap(\.pressure)
        let pressureSummary = buildPressureSummary(pressures)

        // Turn E2E summary
        let turns = events.compactMap(\.turnEndToEnd)
        let turnSummary = TurnPerfSummary(
            turnCount: turns.count,
            perceivedTotalMs: .compute(from: turns.map(\.perceivedTotalMs)),
            endToEndPostVadMs: .compute(from: turns.map(\.endToEndPostVadMs)),
            sttWallMs: .compute(from: turns.map(\.sttWallMs)),
            dispatchHopMs: .compute(from: turns.map(\.dispatchHopMs)),
            cursorInspectMs: .compute(from: turns.map(\.cursorInspectMs)),
            ocrContextMs: .compute(from: turns.map(\.ocrContextMs)),
            refineMs: .compute(from: turns.map(\.refineMs)),
            routeMs: .compute(from: turns.map(\.routeMs)),
            actuatorMs: .compute(from: turns.map(\.actuatorMs)),
            recordAndRefreshMs: .compute(from: turns.map(\.recordAndRefreshMs))
        )

        // STT summary
        let stts = events.compactMap(\.sttUtterance)
        let finalizedSTTs = stts.filter { $0.suppressedReason == nil }
        let suppressedCount = stts.count - finalizedSTTs.count
        let sttPool = finalizedSTTs.isEmpty ? stts : finalizedSTTs

        let preHitCount = sttPool.filter(\.preEncodeHit).count
        let preEncodeHitRate = sttPool.isEmpty ? 0.0 : Double(preHitCount) / Double(sttPool.count)
        var missReasons: [String: Int] = [:]
        for s in sttPool where !s.preEncodeHit && !s.preEncodeMissReason.isEmpty && s.preEncodeMissReason != "none" {
            missReasons[s.preEncodeMissReason, default: 0] += 1
        }
        let specPool = sttPool.filter(\.usedSpecVerify)
        let specVerifyRate = sttPool.isEmpty ? 0.0 : Double(specPool.count) / Double(sttPool.count)
        let meanAccRate = specPool.isEmpty ? 0.0 : specPool.reduce(0.0) { $0 + $1.acceptanceRate } / Double(specPool.count)
        let totalVerifyCalls = specPool.reduce(0) { $0 + $1.verifyCalls }
        let totalAcceptedPerVerify: Double
        if totalVerifyCalls > 0 {
            totalAcceptedPerVerify = Double(specPool.reduce(0) { $0 + $1.generatedTokens }) / Double(totalVerifyCalls)
        } else {
            totalAcceptedPerVerify = 0.0
        }

        let sttSummary = STTPerfSummary(
            utteranceCount: stts.count,
            suppressedCount: suppressedCount,
            preEncodeHitRate: preEncodeHitRate,
            preEncodeMissReasons: missReasons,
            specVerifyRate: specVerifyRate,
            meanAcceptanceRate: meanAccRate,
            meanAcceptedPerVerify: totalAcceptedPerVerify,
            sttWallMs: .compute(from: sttPool.map(\.sttWallMs)),
            queueWaitMs: .compute(from: sttPool.map(\.queueWaitMs)),
            hangoverWaitMs: .compute(from: sttPool.map(\.hangoverWaitMs).filter { $0 > 0 }),
            hangoverPreEncodeMs: .compute(from: sttPool.map(\.hangoverPreEncodeMs).filter { $0 > 0 }),
            hangoverDraftMs: .compute(from: sttPool.map(\.hangoverDraftMs).filter { $0 > 0 }),
            fallbackPreEncodeMs: .compute(from: sttPool.map(\.fallbackPreEncodeMs).filter { $0 > 0 }),
            fallbackDraftMs: .compute(from: sttPool.map(\.fallbackDraftMs).filter { $0 > 0 }),
            melMs: .compute(from: sttPool.map(\.melMs).filter { $0 > 0 }),
            encoderCoreMs: .compute(from: sttPool.map(\.encoderCoreMs).filter { $0 > 0 }),
            crossKVMs: .compute(from: sttPool.map(\.crossKVMs).filter { $0 > 0 }),
            encoderTotalMs: .compute(from: sttPool.map(\.encoderTotalMs).filter { $0 > 0 }),
            sotDetectMs: .compute(from: sttPool.map(\.sotDetectMs).filter { $0 > 0 }),
            prefillMs: .compute(from: sttPool.map(\.prefillMs).filter { $0 > 0 }),
            decodeLoopMs: .compute(from: sttPool.map(\.decodeLoopMs).filter { $0 > 0 }),
            msPerToken: .compute(from: sttPool.map(\.msPerToken).filter { $0 > 0 }),
            msPerVerifyCall: .compute(from: sttPool.map(\.msPerVerifyCall).filter { $0 > 0 }),
            vadAvgFrameMs: .compute(from: sttPool.map(\.vadAvgFrameMs).filter { $0 > 0 }),
            vadMaxFrameMs: .compute(from: sttPool.map(\.vadMaxFrameMs).filter { $0 > 0 })
        )

        // LLM summary
        let llms = events.compactMap(\.llmInference)
        let llmSummary = LLMPerfSummary(
            callCount: llms.count,
            coldSpawnCount: llms.filter(\.wasColdSpawn).count,
            ttftMs: .compute(from: llms.map(\.ttftMs).filter { $0 > 0 }),
            totalMs: .compute(from: llms.map(\.totalMs)),
            spawnMs: .compute(from: llms.filter(\.wasColdSpawn).map(\.spawnMs).filter { $0 > 0 }),
            decodeTokensPerSecond: .compute(from: llms.map(\.decodeTokensPerSecond).filter { $0 > 0 }),
            effectiveBandwidthGBs: .compute(from: llms.map(\.effectiveBandwidthGBs).filter { $0 > 0 })
        )

        // Context summary
        let ctxs = events.compactMap(\.contextSummary)
        let contextSummary = ContextSummaryPerfSummary(
            totalCalls: ctxs.count,
            cacheHits: ctxs.filter { $0.source == "cache_hit" }.count,
            llmGenerated: ctxs.filter { $0.source == "llm_generated" }.count,
            failures: ctxs.filter { $0.source == "llm_failed" || $0.source == "fallback_cached" }.count,
            totalMs: .compute(from: ctxs.map(\.totalMs)),
            llmMs: .compute(from: ctxs.map(\.llmMs).filter { $0 > 0 }),
            mutexOverheadMs: .compute(from: ctxs.map(\.mutexOverheadMs).filter { $0 > 0 })
        )

        // Startup & model load summary
        let mics = events.compactMap(\.micStart)
        let standbyHits = mics.filter(\.usedStandby).count
        let modelLoads = events.compactMap(\.modelLoad)
        var loadCounts: [String: Int] = [:]
        var reloadCounts: [String: Int] = [:]
        var loadTimesByComp: [String: [Double]] = [:]
        for ml in modelLoads {
            loadCounts[ml.component, default: 0] += 1
            if ml.wasReload {
                reloadCounts[ml.component, default: 0] += 1
            }
            loadTimesByComp[ml.component, default: []].append(ml.totalMs)
        }
        var loadDists: [String: LatencyDistribution] = [:]
        for (comp, times) in loadTimesByComp {
            loadDists[comp] = .compute(from: times)
        }
        let startupSummary = StartupPerfSummary(
            micStartCount: mics.count,
            micStandbyHitRate: mics.isEmpty ? 0.0 : Double(standbyHits) / Double(mics.count),
            micStartMs: .compute(from: mics.map(\.totalMs)),
            modelLoadCountsByComponent: loadCounts,
            modelReloadCountsByComponent: reloadCounts,
            modelLoadMsByComponent: loadDists
        )

        let findings = diagnose(
            latestConfig: latestConfig,
            pressure: pressureSummary,
            turn: turnSummary,
            stt: sttSummary,
            sttRaw: sttPool,
            context: contextSummary,
            startup: startupSummary
        )

        let hardwareRoofline = hardware?.rooflineSpecs
        let minedMetrics = SkydiveMetricsMiner.mine(
            events: events,
            hardware: hardware,
            pressure: pressureSummary,
            turn: turnSummary,
            stt: sttSummary,
            llm: llmSummary,
            context: contextSummary,
            startup: startupSummary
        )

        return SkydivePerformanceReport(
            generatedAt: now,
            eventCount: events.count,
            timeRangeStart: timeStart,
            timeRangeEnd: timeEnd,
            hardware: hardware,
            hardwareRoofline: hardwareRoofline,
            latestConfig: latestConfig,
            pressureSummary: pressureSummary,
            turnSummary: turnSummary,
            sttSummary: sttSummary,
            llmSummary: llmSummary,
            contextSummary: contextSummary,
            startupSummary: startupSummary,
            minedMetrics: minedMetrics,
            findings: findings
        )
    }

    // MARK: - Diagnostics Engine

    private static func diagnose(
        latestConfig: SessionHeaderPerfPayload?,
        pressure: PressureSummary,
        turn: TurnPerfSummary,
        stt: STTPerfSummary,
        sttRaw: [STTUtterancePerfSnapshot],
        context: ContextSummaryPerfSummary,
        startup: StartupPerfSummary
    ) -> [PerformanceDiagnosticFinding] {
        var findings: [PerformanceDiagnosticFinding] = []

        // 1. Memory pressure / swap
        if pressure.peakSwapUsedMB >= 512 || pressure.memoryPressureWarnOrCriticalRatio > 0.10 {
            let severity: PerformanceDiagnosticSeverity = (pressure.peakSwapUsedMB >= 2048 || pressure.worstMemoryPressureLevel == "critical") ? .critical : .warning
            findings.append(PerformanceDiagnosticFinding(
                id: "memory_pressure_or_swap",
                severity: severity,
                title: "Memory pressure or swap activity detected",
                detail: String(
                    format: "Peak swap=%.0f MB, compressed=%.0f MB, worst pressure=%@, warn/crit ratio=%.0f%%.",
                    pressure.peakSwapUsedMB, pressure.peakCompressedMB, pressure.worstMemoryPressureLevel,
                    pressure.memoryPressureWarnOrCriticalRatio * 100.0
                ),
                recommendation: "Skydive automatically evicts idle LLM/TTS/STT weights under macOS memory pressure. Close memory-heavy background apps or disable Window Context LLM to reduce paging."
            ))
        }

        // 2. Thermal throttling
        if pressure.worstThermalState == "serious" || pressure.worstThermalState == "critical" || pressure.elevatedThermalRatio >= 0.25 {
            let severity: PerformanceDiagnosticSeverity = pressure.worstThermalState == "critical" ? .critical : .warning
            findings.append(PerformanceDiagnosticFinding(
                id: "thermal_throttling",
                severity: severity,
                title: "Elevated thermal state may be throttling clocks",
                detail: String(
                    format: "Worst thermal state=%@, elevated ratio=%.0f%%.",
                    pressure.worstThermalState, pressure.elevatedThermalRatio * 100.0
                ),
                recommendation: "Thermal throttling slows ANE/GPU/CPU inference (especially on fanless MacBook Air). Let the Mac cool or reduce sustained GPU/LLM load."
            ))
        }

        // 3. Low Power Mode
        if pressure.lowPowerModeRatio > 0 {
            findings.append(PerformanceDiagnosticFinding(
                id: "low_power_mode",
                severity: .warning,
                title: "macOS Low Power Mode was active",
                detail: String(format: "Low Power Mode active in %.0f%% of recorded samples.", pressure.lowPowerModeRatio * 100.0),
                recommendation: "Disable Low Power Mode in System Settings > Battery when comparing latency; it caps P-cores and GPU clocks."
            ))
        }

        // 4. Frequent model reloads
        let thrashingComponents = startup.modelLoadCountsByComponent.keys.sorted().filter { comp in
            let loads = startup.modelLoadCountsByComponent[comp] ?? 0
            let reloads = startup.modelReloadCountsByComponent[comp] ?? 0
            return reloads >= 2 || loads > 2
        }
        if !thrashingComponents.isEmpty {
            let detail = thrashingComponents.map { comp in
                "\(comp) (loads=\(startup.modelLoadCountsByComponent[comp] ?? 0), reloads=\(startup.modelReloadCountsByComponent[comp] ?? 0))"
            }.joined(separator: ", ")
            findings.append(PerformanceDiagnosticFinding(
                id: "frequent_model_reloads",
                severity: .warning,
                title: "Frequent model reloads detected",
                detail: "Components reloaded repeatedly: \(detail).",
                recommendation: "Consider raising SKYDIVE_LLM_IDLE_UNLOAD_SECONDS / SKYDIVE_TTS_IDLE_UNLOAD_SECONDS or disabling Window Context LLM if models are reloading frequently."
            ))
        }

        // 5. Hidden post-hangover fallback draft / pre-encode
        if stt.fallbackDraftMs.p50 >= 80 || stt.fallbackPreEncodeMs.p50 >= 80 || stt.fallbackDraftMs.max >= 200 || stt.fallbackPreEncodeMs.max >= 200 {
            findings.append(PerformanceDiagnosticFinding(
                id: "hidden_fallback_draft_or_preencode",
                severity: .warning,
                title: "Synchronous post-hangover fallback draft/pre-encode stall",
                detail: String(
                    format: "Fallback pre-encode p50=%.0f ms (max %.0f ms), fallback draft p50=%.0f ms (max %.0f ms).",
                    stt.fallbackPreEncodeMs.p50, stt.fallbackPreEncodeMs.max,
                    stt.fallbackDraftMs.p50, stt.fallbackDraftMs.max
                ),
                recommendation: "Pre-encode/draft did not complete inside the VAD hangover window and ran synchronously after speech ended. Check miss reasons or enable GPU encoder acceleration."
            ))
        }

        // 6. Hangover pre-encode miss rate
        if stt.utteranceCount >= 3 && (stt.preEncodeHitRate < 0.70 || stt.hangoverWaitMs.p50 >= 150) {
            let topReasons = stt.preEncodeMissReasons
                .sorted { $0.value > $1.value }
                .prefix(3)
                .map { "\($0.key)=\($0.value)" }
                .joined(separator: ", ")
            findings.append(PerformanceDiagnosticFinding(
                id: "hangover_preencode_miss",
                severity: .warning,
                title: "Low speculative hangover pre-encode hit rate",
                detail: String(
                    format: "Pre-encode hit rate=%.0f%%, hangoverWait p50=%.0f ms%@.",
                    stt.preEncodeHitRate * 100.0,
                    stt.hangoverWaitMs.p50,
                    topReasons.isEmpty ? "" : " (top misses: \(topReasons))"
                ),
                recommendation: "On Pure ANE mode, serial pre-encode + Turbo draft share one ANE engine and can spill past the hangover window. Try GPU Acceleration (Whisper Encoder) or check trailing-audio noise."
            ))
        }

        // 7. Whisper encoder slow
        if stt.encoderTotalMs.p50 >= 180 || stt.hangoverPreEncodeMs.p50 >= 250 {
            let computeModes = Set(sttRaw.map(\.computeMode))
            let usingANE = computeModes.contains("ane") || latestConfig?.whisperComputeMode == "ane"
            let recommendation = usingANE
                ? "Running Pure ANE encoder. Try enabling 'GPU Acceleration (Whisper Encoder)' in the menu bar to overlap GPU encode with ANE decode."
                : "Already using GPU encoder; slower latency likely reflects fewer GPU cores / lower memory bandwidth compared to M4 Max."
            findings.append(PerformanceDiagnosticFinding(
                id: "whisper_encoder_slow",
                severity: .warning,
                title: "Whisper encoder latency is high",
                detail: String(
                    format: "Encoder total p50=%.0f ms (p90=%.0f ms), hangoverPreEncode p50=%.0f ms.",
                    stt.encoderTotalMs.p50, stt.encoderTotalMs.p90, stt.hangoverPreEncodeMs.p50
                ),
                recommendation: recommendation
            ))
        }

        // 8. Whisper decode / verify slow
        let usesSpecPair = sttRaw.contains { $0.engine.contains("spec") }
        if stt.decodeLoopMs.p50 >= 250 || stt.msPerVerifyCall.p50 >= 65 || (usesSpecPair && stt.utteranceCount >= 3 && stt.specVerifyRate < 0.50) {
            findings.append(PerformanceDiagnosticFinding(
                id: "whisper_decode_slow",
                severity: .warning,
                title: "Whisper decoder / speculative verify is slow",
                detail: String(
                    format: "Decode loop p50=%.0f ms, ms/verify p50=%.1f ms, specVerifyRate=%.0f%%, meanAcc=%.0f%%.",
                    stt.decodeLoopMs.p50, stt.msPerVerifyCall.p50, stt.specVerifyRate * 100.0, stt.meanAcceptanceRate * 100.0
                ),
                recommendation: "32-layer Large-v3 verification dominates post-hangover decode time. Consider comparing standalone Whisper Large-v3 Turbo on base M4 hardware."
            ))
        }

        // 9. Silero VAD CPU frame stalls
        if stt.vadMaxFrameMs.p90 >= 16 || stt.vadAvgFrameMs.p50 >= 5 {
            findings.append(PerformanceDiagnosticFinding(
                id: "silero_vad_cpu_stall",
                severity: .warning,
                title: "Silero Neural VAD approaching 32 ms CPU frame budget",
                detail: String(
                    format: "VAD frame avg p50=%.2f ms, max p90=%.2f ms (max=%.2f ms).",
                    stt.vadAvgFrameMs.p50, stt.vadMaxFrameMs.p90, stt.vadMaxFrameMs.max
                ),
                recommendation: "Check CPU contention from background builds/apps, or test `SKYDIVE_VAD_MODE=energy` to isolate neural VAD CPU overhead."
            ))
        }

        // 10. Mic cold start
        if startup.micStartMs.p50 >= 180 || (startup.micStartCount >= 2 && startup.micStandbyHitRate < 0.50) {
            findings.append(PerformanceDiagnosticFinding(
                id: "mic_cold_start",
                severity: .warning,
                title: "Microphone startup frequently misses standby AUHAL",
                detail: String(
                    format: "Mic start p50=%.0f ms (p90=%.0f ms), standby hit rate=%.0f%% (%d starts).",
                    startup.micStartMs.p50, startup.micStartMs.p90, startup.micStandbyHitRate * 100.0, startup.micStartCount
                ),
                recommendation: "Cold VoiceProcessingIO starts take ~1.5–2 s vs ~35 ms standby DirectHAL. Check Bluetooth HFP routes or sleep/wake standby refresh."
            ))
        }

        // 11. Slow cursor inspection or paste actuator
        if turn.cursorInspectMs.p50 >= 50 || turn.actuatorMs.p50 >= 100 {
            findings.append(PerformanceDiagnosticFinding(
                id: "slow_cursor_or_paste",
                severity: .warning,
                title: "Cursor inspection or text injection latency is elevated",
                detail: String(
                    format: "Cursor inspect p50=%.0f ms (p90=%.0f ms), actuator paste p50=%.0f ms (p90=%.0f ms).",
                    turn.cursorInspectMs.p50, turn.cursorInspectMs.p90,
                    turn.actuatorMs.p50, turn.actuatorMs.p90
                ),
                recommendation: "Target app Accessibility IPC or pasteboard sync is slow. Compare against a lightweight native app (e.g. TextEdit) to isolate app-specific AX lag."
            ))
        }

        // 12. Slow context summarizer LLM
        if context.llmMs.p50 >= 1500 || context.mutexOverheadMs.p50 >= 300 {
            findings.append(PerformanceDiagnosticFinding(
                id: "slow_context_llm",
                severity: .warning,
                title: "Window Context LLM priming is slow",
                detail: String(
                    format: "Context LLM p50=%.0f ms (p90=%.0f ms), mutex overhead p50=%.0f ms.",
                    context.llmMs.p50, context.llmMs.p90, context.mutexOverheadMs.p50
                ),
                recommendation: "Reduce Window Context Size or toggle off Window Context LLM in the menu bar to free memory bandwidth and eliminate mutex contention."
            ))
        }

        return findings
    }

    private static func buildPressureSummary(_ pressures: [SkydiveSystemPressureSnapshot]) -> PressureSummary {
        guard !pressures.isEmpty else {
            return PressureSummary(
                sampleCount: 0,
                peakAppFootprintMB: 0,
                peakTotalFootprintMB: 0,
                peakCompressedMB: 0,
                peakSwapUsedMB: 0,
                minAvailableMB: 0,
                worstThermalState: "unknown",
                worstMemoryPressureLevel: "unknown",
                elevatedThermalRatio: 0,
                lowPowerModeRatio: 0,
                memoryPressureWarnOrCriticalRatio: 0
            )
        }

        func thermalRank(_ s: String) -> Int {
            switch s {
            case "nominal": return 0
            case "fair": return 1
            case "serious": return 2
            case "critical": return 3
            default: return -1
            }
        }
        func pressureRank(_ s: String) -> Int {
            switch s {
            case "normal": return 0
            case "warn": return 1
            case "critical": return 2
            default: return -1
            }
        }

        let count = Double(pressures.count)
        let worstThermal = pressures.max { thermalRank($0.thermalState) < thermalRank($1.thermalState) }?.thermalState ?? "unknown"
        let worstPressure = pressures.max { pressureRank($0.memoryPressureLevel) < pressureRank($1.memoryPressureLevel) }?.memoryPressureLevel ?? "unknown"
        let elevatedThermal = pressures.filter { thermalRank($0.thermalState) >= 1 }.count
        let lowPower = pressures.filter(\.lowPowerMode).count
        let warnOrCrit = pressures.filter { pressureRank($0.memoryPressureLevel) >= 1 }.count

        return PressureSummary(
            sampleCount: pressures.count,
            peakAppFootprintMB: pressures.map(\.appFootprintMB).max() ?? 0,
            peakTotalFootprintMB: pressures.map(\.totalFootprintMB).max() ?? 0,
            peakCompressedMB: pressures.map(\.compressedMemoryMB).max() ?? 0,
            peakSwapUsedMB: pressures.map(\.swapUsedMB).max() ?? 0,
            minAvailableMB: pressures.map(\.availableMemoryMB).min() ?? 0,
            worstThermalState: worstThermal,
            worstMemoryPressureLevel: worstPressure,
            elevatedThermalRatio: Double(elevatedThermal) / count,
            lowPowerModeRatio: Double(lowPower) / count,
            memoryPressureWarnOrCriticalRatio: Double(warnOrCrit) / count
        )
    }

    // MARK: - Markdown Rendering & Export

    public static func renderMarkdownReport(for report: SkydivePerformanceReport) -> String {
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime]

        var lines: [String] = []
        lines.append("# Skydive Performance Report")
        lines.append("")
        lines.append("- **Generated:** \(iso.string(from: report.generatedAt))")
        lines.append("- **Events Analyzed:** \(report.eventCount)")
        if let start = report.timeRangeStart, let end = report.timeRangeEnd {
            lines.append("- **Window:** \(iso.string(from: start)) → \(iso.string(from: end))")
        }
        lines.append("- **Privacy:** Timing & system metrics only (zero transcripts, clipboard, or window text)")

        if let hw = report.hardware {
            lines.append("")
            lines.append("## Hardware & Environment")
            lines.append("- **Chip:** \(hw.chipName) (`\(hw.modelIdentifier)`)")
            lines.append(String(format: "- **Memory:** %.1f GB unified", hw.physicalMemoryGB))
            lines.append("- **CPU:** \(hw.logicalCPUCount) logical (\(hw.performanceCoreCount)P + \(hw.efficiencyCoreCount)E)")
            if let gpu = hw.gpuName {
                let coreStr = hw.gpuCoreCount.map { " (\($0) cores)" } ?? ""
                let wsStr = hw.gpuRecommendedMaxWorkingSetMB.map { " · max working set: \($0) MB" } ?? ""
                lines.append("- **GPU:** \(gpu)\(coreStr)\(wsStr)")
            } else if let cores = hw.gpuCoreCount {
                lines.append("- **GPU Cores:** \(cores)")
            }
            if let roof = report.hardwareRoofline, roof.theoreticalMemoryBandwidthGBs > 0 {
                let tflopsStr = roof.estimatedGPUFP16TFLOPS.map { String(format: " · GPU FP16 ~%.1f TFLOPS", $0) } ?? ""
                lines.append(String(
                    format: "- **Roofline Ceiling:** %.0f GB/s BW · %.1f TOPS ANE%@ (`%@`)",
                    roof.theoreticalMemoryBandwidthGBs, roof.theoreticalANETops, tflopsStr, roof.specConfidence
                ))
            }
            lines.append("- **macOS:** \(hw.osVersion)")
            lines.append("- **Skydive:** \(hw.appVersion)")
        }

        if let cfg = report.latestConfig {
            lines.append("")
            lines.append("## Active Configuration")
            lines.append("- **STT Backend:** \(cfg.sttBackend) (`\(cfg.whisperComputeMode)`)")
            lines.append("- **LLM Backend:** \(cfg.llmBackend)")
            lines.append("- **VAD Mode:** \(cfg.vadMode)")
            lines.append("- **Delivery Mode:** \(cfg.deliveryMode) (refine=\(cfg.speechRefinementEnabled ? "on" : "off"))")
            if cfg.lowMemoryMode {
                lines.append("- **Memory Policy:** Legacy Low Memory Mode\(cfg.lowMemoryPlan.map { " (\($0))" } ?? "")")
            } else {
                lines.append("- **Memory Policy:** Auto (pressure-aware)\(cfg.lowMemoryPlan.map { " (\($0))" } ?? "")")
            }
            lines.append("- **Window Context LLM:** \(cfg.windowContextLLMEnabled ? "ON" : "OFF") (maxChars=\(cfg.windowContextMaxChars))")
            lines.append("- **Audio Route:** \(cfg.audioRoute)")
        }

        lines.append("")
        lines.append("## System Pressure & Thermal Summary")
        let p = report.pressureSummary
        if p.sampleCount == 0 {
            lines.append("_No pressure samples recorded._")
        } else {
            lines.append(String(format: "- **Peak Footprint:** app %.0f MB · total %.0f MB", p.peakAppFootprintMB, p.peakTotalFootprintMB))
            lines.append(String(format: "- **Peak Swap / Compressed:** swap %.0f MB · compressed %.0f MB · min avail %.0f MB", p.peakSwapUsedMB, p.peakCompressedMB, p.minAvailableMB))
            lines.append(String(format: "- **Thermal:** worst=`%@` · elevated=%.0f%%", p.worstThermalState, p.elevatedThermalRatio * 100.0))
            lines.append(String(format: "- **Memory Pressure:** worst=`%@` · warn/crit=%.0f%%", p.worstMemoryPressureLevel, p.memoryPressureWarnOrCriticalRatio * 100.0))
            lines.append(String(format: "- **Low Power Mode:** %.0f%% of samples", p.lowPowerModeRatio * 100.0))
        }

        lines.append("")
        lines.append("## Automated Bottleneck Findings")
        if report.findings.isEmpty {
            lines.append("- No bottlenecks detected in the analyzed window.")
        } else {
            for f in report.findings {
                lines.append("- **[\(f.severity.badge)] \(f.title)** (`\(f.id)`)")
                lines.append("  - Detail: \(f.detail)")
                lines.append("  - Action: \(f.recommendation)")
            }
        }

        lines.append("")
        lines.append("## End-to-End Turn Latency (ms)")
        if report.turnSummary.turnCount == 0 {
            lines.append("_No completed turns recorded._")
        } else {
            let t = report.turnSummary
            lines.append("| Stage | Count | p50 | p90 | p99 | Max |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
            lines.append(distRow("Perceived Total (incl. hangover)", t.perceivedTotalMs))
            lines.append(distRow("Post-VAD End-to-End", t.endToEndPostVadMs))
            lines.append(distRow("STT Wall", t.sttWallMs))
            lines.append(distRow("Dispatch Hop", t.dispatchHopMs))
            lines.append(distRow("Cursor Inspect (AX)", t.cursorInspectMs))
            if t.ocrContextMs.count > 0 && t.ocrContextMs.max > 0 {
                lines.append(distRow("OCR Context", t.ocrContextMs))
            }
            if t.refineMs.count > 0 && t.refineMs.max > 0 {
                lines.append(distRow("LLM Refine", t.refineMs))
            }
            if t.routeMs.count > 0 && t.routeMs.max > 0 {
                lines.append(distRow("Intent Route", t.routeMs))
            }
            lines.append(distRow("Actuator (Paste)", t.actuatorMs))
            lines.append(distRow("Record & Refresh", t.recordAndRefreshMs))
        }

        lines.append("")
        lines.append("## STT Internal Breakdown (ms)")
        if report.sttSummary.utteranceCount == 0 {
            lines.append("_No STT utterances recorded._")
        } else {
            let s = report.sttSummary
            lines.append(String(
                format: "- **Utterances:** %d (suppressed: %d) · **Pre-Encode Hit:** %.0f%% · **Spec Verify:** %.0f%% · **Mean Accept:** %.0f%% (%.2f tok/v)",
                s.utteranceCount, s.suppressedCount, s.preEncodeHitRate * 100.0, s.specVerifyRate * 100.0,
                s.meanAcceptanceRate * 100.0, s.meanAcceptedPerVerify
            ))
            if !s.preEncodeMissReasons.isEmpty {
                let reasons = s.preEncodeMissReasons.sorted { $0.value > $1.value }.map { "\($0.key)=\($0.value)" }.joined(separator: ", ")
                lines.append("- **Pre-Encode Miss Reasons:** \(reasons)")
            }
            lines.append("")
            lines.append("| Stage | Count | p50 | p90 | p99 | Max |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
            lines.append(distRow("STT Wall", s.sttWallMs))
            lines.append(distRow("Queue Wait", s.queueWaitMs))
            lines.append(distRow("Hangover Wait", s.hangoverWaitMs))
            lines.append(distRow("Hangover Pre-Encode", s.hangoverPreEncodeMs))
            lines.append(distRow("Hangover Draft (Turbo)", s.hangoverDraftMs))
            lines.append(distRow("Fallback Pre-Encode", s.fallbackPreEncodeMs))
            lines.append(distRow("Fallback Draft (Turbo)", s.fallbackDraftMs))
            lines.append(distRow("Mel Spectrogram", s.melMs))
            lines.append(distRow("Encoder Core", s.encoderCoreMs))
            lines.append(distRow("CrossKV Projector", s.crossKVMs))
            lines.append(distRow("Encoder Total", s.encoderTotalMs))
            lines.append(distRow("SOT Language Detect", s.sotDetectMs))
            lines.append(distRow("Decoder Prefill", s.prefillMs))
            lines.append(distRow("Decode Loop", s.decodeLoopMs))
            lines.append(distRow("ms / Token", s.msPerToken, decimals: 1))
            lines.append(distRow("ms / Verify Call", s.msPerVerifyCall, decimals: 1))
            lines.append(distRow("Silero VAD Avg Frame", s.vadAvgFrameMs, decimals: 2))
            lines.append(distRow("Silero VAD Max Frame", s.vadMaxFrameMs, decimals: 2))
        }

        if report.llmSummary.callCount > 0 {
            let l = report.llmSummary
            lines.append("")
            lines.append("## Metal LLM Performance")
            lines.append("- **Calls:** \(l.callCount) (cold spawns: \(l.coldSpawnCount))")
            lines.append("")
            lines.append("| Metric | Count | p50 | p90 | p99 | Max |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
            lines.append(distRow("TTFT (ms)", l.ttftMs))
            lines.append(distRow("Total (ms)", l.totalMs))
            lines.append(distRow("Cold Spawn (ms)", l.spawnMs))
            lines.append(distRow("Decode (tok/s)", l.decodeTokensPerSecond, decimals: 1))
            lines.append(distRow("Effective BW (GB/s)", l.effectiveBandwidthGBs, decimals: 1))
        }

        if report.contextSummary.totalCalls > 0 {
            let c = report.contextSummary
            lines.append("")
            lines.append("## Window Context Summarizer")
            lines.append("- **Calls:** \(c.totalCalls) (cache hits: \(c.cacheHits), LLM: \(c.llmGenerated), failures: \(c.failures))")
            lines.append("")
            lines.append("| Stage | Count | p50 | p90 | p99 | Max |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
            lines.append(distRow("Total (ms)", c.totalMs))
            lines.append(distRow("LLM Call (ms)", c.llmMs))
            lines.append(distRow("Mutex Overhead (ms)", c.mutexOverheadMs))
        }

        if report.startupSummary.micStartCount > 0 || !report.startupSummary.modelLoadCountsByComponent.isEmpty {
            let st = report.startupSummary
            lines.append("")
            lines.append("## Startup, Mic & Model Loads")
            if st.micStartCount > 0 {
                lines.append(String(format: "- **Mic Starts:** %d (standby hit: %.0f%%)", st.micStartCount, st.micStandbyHitRate * 100.0))
                lines.append("")
                lines.append("| Metric | Count | p50 | p90 | p99 | Max |")
                lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
                lines.append(distRow("Mic Start (ms)", st.micStartMs))
                for comp in st.modelLoadMsByComponent.keys.sorted() {
                    if let dist = st.modelLoadMsByComponent[comp] {
                        let reloads = st.modelReloadCountsByComponent[comp] ?? 0
                        lines.append(distRow("Load \(comp) (reloads=\(reloads))", dist))
                    }
                }
            } else {
                lines.append("| Component | Loads | p50 | p90 | p99 | Max |")
                lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
                for comp in st.modelLoadMsByComponent.keys.sorted() {
                    if let dist = st.modelLoadMsByComponent[comp] {
                        let reloads = st.modelReloadCountsByComponent[comp] ?? 0
                        lines.append(distRow("\(comp) (reloads=\(reloads))", dist))
                    }
                }
            }
        }

        appendMinedMetricsMarkdown(into: &lines, mined: report.minedMetrics)

        lines.append("")
        return lines.joined(separator: "\n")
    }

    private static func appendMinedMetricsMarkdown(into lines: inout [String], mined: MinedPerformanceMetrics) {
        // 1. Roofline & Bandwidth Utilization
        let rf = mined.roofline
        lines.append("")
        lines.append("## Roofline & Bandwidth Utilization")
        lines.append("- **Bottleneck Regime:** `\(rf.bottleneckRegime)`")
        if rf.hardwareCeilingBWGBs > 0 {
            lines.append(String(
                format: "- **Hardware Ceiling:** %.0f GB/s BW · %.1f TOPS ANE",
                rf.hardwareCeilingBWGBs, rf.hardwareCeilingANETops
            ))
        }
        if rf.whisperEncoderBWGBs.count > 0 || rf.whisperDecoderBWGBs.count > 0 || rf.llmEffectiveBWGBs.count > 0 || rf.whisperAudioRTFx.count > 0 {
            lines.append("")
            lines.append("| Metric | Count | p50 | p90 | p99 | Max | % Ceiling |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
            lines.append(roofRow("Whisper Encoder BW (GB/s)", rf.whisperEncoderBWGBs, utilPct: rf.whisperEncoderBWUtilizationPct, decimals: 1))
            lines.append(roofRow("Whisper Encoder Eff TOPS", rf.whisperEncoderEffectiveTOPS, utilPct: rf.whisperEncoderANETOPSUtilizationPct, decimals: 2))
            lines.append(roofRow("Whisper Decoder BW (GB/s)", rf.whisperDecoderBWGBs, utilPct: rf.whisperDecoderBWUtilizationPct, decimals: 1))
            lines.append(roofRow("Whisper Decoder (tok/s)", rf.whisperDecoderTokensPerSec, utilPct: 0, decimals: 1))
            lines.append(roofRow("Whisper Audio RTFx (x)", rf.whisperAudioRTFx, utilPct: 0, decimals: 2))
            if rf.llmEffectiveBWGBs.count > 0 {
                lines.append(roofRow("LLM Effective BW (GB/s)", rf.llmEffectiveBWGBs, utilPct: rf.llmBWUtilizationPct, decimals: 1))
                lines.append(roofRow("LLM Decode (tok/s)", rf.llmDecodeTokensPerSec, utilPct: 0, decimals: 1))
            }
        }

        // 2. Latency Budget Attribution
        let attr = mined.stageAttribution
        if !attr.items.isEmpty {
            lines.append("")
            lines.append("## Latency Budget Attribution")
            lines.append(String(
                format: "- **Dominant Stage:** `%@` (%.1f%% of %.0f ms mean post-VAD)",
                attr.dominantStage, attr.dominantStagePct, attr.totalMeanPostVadMs
            ))
            lines.append("")
            lines.append("| Stage | Mean (ms) | Share (%) |")
            lines.append("| :--- | ---: | ---: |")
            for item in attr.items {
                lines.append(String(format: "| %@ | %.1f | %.1f%% |", item.stage, item.meanMs, item.sharePct))
            }
        }

        // 3. Speculative Hangover & Pre-Encode Margin
        let sh = mined.speculativeHangover
        if sh.preEncodeHitCount > 0 || sh.preEncodeMissCount > 0 || sh.effectiveHangoverWorkMs.count > 0 {
            lines.append("")
            lines.append("## Speculative Hangover & Pre-Encode Margin")
            lines.append(String(
                format: "- **Margin (p50 / mean):** %.0f ms / %.0f ms · **Spill Rate:** %.0f%% (mean spill: %.0f ms)",
                sh.p50HangoverMarginMs, sh.meanHangoverMarginMs, sh.hangoverSpillRate * 100.0, sh.meanHangoverSpillMs
            ))
            lines.append(String(
                format: "- **Pre-Encode Hit vs Miss (p50):** hit %.0f ms (n=%d) vs miss %.0f ms (n=%d) · **Penalty:** %.0f ms",
                sh.preEncodeHitP50Ms, sh.preEncodeHitCount, sh.preEncodeMissP50Ms, sh.preEncodeMissCount, sh.preEncodeMissPenaltyMs
            ))
            if sh.meanTokensPerVerifyCall > 0 {
                lines.append(String(
                    format: "- **Speculative Verify:** %.2f tok/verify · est. speedup **%.2fx**",
                    sh.meanTokensPerVerifyCall, sh.estimatedSpecSpeedupFactor
                ))
            }
        }

        // 4. Stratified Performance Slices
        func appendSliceTable(_ title: String, _ slices: [StratifiedPerfSlice]) {
            guard !slices.isEmpty else { return }
            let hasSecondary = slices.contains { $0.secondaryLabel != nil }
            lines.append("")
            lines.append("### \(title)")
            if hasSecondary {
                lines.append("| Slice | Count | p50 (ms) | p90 (ms) | Mean (ms) | Secondary |")
                lines.append("| :--- | ---: | ---: | ---: | ---: | :--- |")
                for s in slices {
                    let sec: String
                    if let lbl = s.secondaryLabel, let val = s.secondaryValue {
                        sec = String(format: "%@: %.1f", lbl, val)
                    } else {
                        sec = "-"
                    }
                    lines.append(String(format: "| %@ | %d | %.0f | %.0f | %.0f | %@ |", s.label, s.count, s.p50Ms, s.p90Ms, s.meanMs, sec))
                }
            } else {
                lines.append("| Slice | Count | p50 (ms) | p90 (ms) | Mean (ms) |")
                lines.append("| :--- | ---: | ---: | ---: | ---: |")
                for s in slices {
                    lines.append(String(format: "| %@ | %d | %.0f | %.0f | %.0f |", s.label, s.count, s.p50Ms, s.p90Ms, s.meanMs))
                }
            }
        }
        let hasAnySlice = !mined.byEngineAndComputeMode.isEmpty || !mined.byAudioDurationBucket.isEmpty
            || !mined.byTargetApp.isEmpty || !mined.byThermalState.isEmpty || !mined.bySwapTier.isEmpty || !mined.byPromptContext.isEmpty
        if hasAnySlice {
            lines.append("")
            lines.append("## Stratified Performance Slices")
            appendSliceTable("By Engine & Compute Mode", mined.byEngineAndComputeMode)
            appendSliceTable("By Audio Duration", mined.byAudioDurationBucket)
            appendSliceTable("By Prompt Context", mined.byPromptContext)
            appendSliceTable("By Thermal State", mined.byThermalState)
            appendSliceTable("By Swap Tier", mined.bySwapTier)
            appendSliceTable("By Target App (Top 8)", mined.byTargetApp)
        }

        // 5. Driver Correlations
        if !mined.correlations.isEmpty {
            lines.append("")
            lines.append("## Driver Correlations (Pearson r)")
            lines.append("| Metric A | Metric B | n | r | Strength |")
            lines.append("| :--- | :--- | ---: | ---: | :--- |")
            for c in mined.correlations {
                lines.append(String(format: "| %@ | %@ | %d | %+.3f | `%@` |", c.metricA, c.metricB, c.sampleCount, c.pearsonR, c.strength))
            }
        }

        // 6. Slow Outliers
        if !mined.slowOutliers.isEmpty {
            lines.append("")
            lines.append("## Top Slowest Outliers")
            lines.append("| App | Mode | Dur (s) | Tok | Pre | Thermal | Swap (MB) | STT (ms) | FB (ms) | Enc (ms) | Dec (ms) | Cur (ms) | Act (ms) | E2E (ms) |")
            lines.append("| :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for o in mined.slowOutliers {
                let preStr = o.preEncodeHit ? "hit" : "miss(\(o.preEncodeMissReason))"
                lines.append(String(
                    format: "| %@ | %@ | %.1f | %d | %@ | %@ | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f |",
                    o.appName, o.computeMode, o.audioDurationSec, o.generatedTokens, preStr,
                    o.thermalState, o.swapUsedMB, o.sttWallMs, o.fallbackTotalMs, o.encoderTotalMs,
                    o.decodeLoopMs, o.cursorInspectMs, o.actuatorMs, o.endToEndPostVadMs
                ))
            }
        }

        // 7. Ranked Tuning Opportunities
        if !mined.tuningOpportunities.isEmpty {
            lines.append("")
            lines.append("## Ranked Tuning Opportunities (Estimated Headroom)")
            for opp in mined.tuningOpportunities {
                lines.append(String(
                    format: "- **%@** (`%@`) — est. **-%.0f ms/turn** (%.0f%% affected, weighted **-%.0f ms**)",
                    opp.title, opp.id, opp.estimatedSavingsMsPerTurn, opp.affectedTurnRatio * 100.0, opp.weightedImpactMs
                ))
                lines.append("  - Action: \(opp.action)")
            }
        }
    }

    private static func roofRow(_ label: String, _ d: LatencyDistribution, utilPct: Double, decimals: Int = 1) -> String {
        guard d.count > 0 else {
            return "| \(label) | 0 | - | - | - | - | - |"
        }
        let fmt = "%.\(decimals)f"
        let utilStr = utilPct > 0 ? String(format: "%.1f%%", utilPct) : "-"
        return "| \(label) | \(d.count) | \(String(format: fmt, d.p50)) | \(String(format: fmt, d.p90)) | \(String(format: fmt, d.p99)) | \(String(format: fmt, d.max)) | \(utilStr) |"
    }

    @discardableResult
    public static func exportMarkdownReport(
        from logger: SkydivePerformanceLogger = .shared,
        to destinationURL: URL? = nil,
        limit: Int = 2000,
        since: Date? = nil
    ) throws -> URL {
        let events = logger.readEvents(limit: limit, since: since)
        let report = analyze(events: events)
        let markdown = renderMarkdownReport(for: report)

        let targetURL: URL
        if let explicit = destinationURL {
            targetURL = explicit
        } else {
            let fmt = DateFormatter()
            fmt.locale = Locale(identifier: "en_US_POSIX")
            fmt.dateFormat = "yyyyMMdd-HHmmss"
            let chipSlug = (report.hardware ?? SkydiveHardwareProfile.current()).sanitizedChipSlug
            let fileName = "skydive-perf-report-\(chipSlug)-\(fmt.string(from: Date())).md"
            targetURL = FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent("Desktop")
                .appendingPathComponent(fileName)
        }

        try FileManager.default.createDirectory(
            at: targetURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try Data(markdown.utf8).write(to: targetURL, options: .atomic)
        return targetURL
    }

    @discardableResult
    public static func exportJSONReport(
        from logger: SkydivePerformanceLogger = .shared,
        to destinationURL: URL? = nil,
        limit: Int = 2000,
        since: Date? = nil
    ) throws -> URL {
        let events = logger.readEvents(limit: limit, since: since)
        let report = analyze(events: events)
        let targetURL: URL
        if let explicit = destinationURL {
            targetURL = explicit
        } else {
            let fmt = DateFormatter()
            fmt.locale = Locale(identifier: "en_US_POSIX")
            fmt.dateFormat = "yyyyMMdd-HHmmss"
            let chipSlug = (report.hardware ?? SkydiveHardwareProfile.current()).sanitizedChipSlug
            let fileName = "skydive-perf-report-\(chipSlug)-\(fmt.string(from: Date())).json"
            targetURL = FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent("Desktop")
                .appendingPathComponent(fileName)
        }
        let enc = JSONEncoder()
        enc.dateEncodingStrategy = .iso8601
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try enc.encode(report)
        try FileManager.default.createDirectory(
            at: targetURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try data.write(to: targetURL, options: .atomic)
        return targetURL
    }

    /// Loads a `SkydivePerformanceReport` from either an exported `.json` report OR a raw `perf.jsonl` log file.
    public static func loadReport(from url: URL) throws -> SkydivePerformanceReport {
        let ext = url.pathExtension.lowercased()
        if ext == "jsonl" {
            let logger = SkydivePerformanceLogger(logFileURL: url, enabled: true)
            return analyze(events: logger.readEvents(limit: 10_000))
        }
        let data = try Data(contentsOf: url)
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        if let decoded = try? dec.decode(SkydivePerformanceReport.self, from: data) {
            return decoded
        }
        // Fallback: try parsing as JSONL even if extension wasn't `.jsonl`
        let logger = SkydivePerformanceLogger(logFileURL: url, enabled: true)
        let events = logger.readEvents(limit: 10_000)
        if !events.isEmpty {
            return analyze(events: events)
        }
        return try dec.decode(SkydivePerformanceReport.self, from: data)
    }

    private static func distRow(_ label: String, _ d: LatencyDistribution, decimals: Int = 0) -> String {
        guard d.count > 0 else {
            return "| \(label) | 0 | - | - | - | - |"
        }
        let fmt = "%.\(decimals)f"
        return "| \(label) | \(d.count) | \(String(format: fmt, d.p50)) | \(String(format: fmt, d.p90)) | \(String(format: fmt, d.p99)) | \(String(format: fmt, d.max)) |"
    }
}
