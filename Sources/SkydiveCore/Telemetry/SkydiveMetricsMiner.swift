import Foundation

// MARK: - Mined Metrics Data Types (Strictly Privacy-Safe)

public struct RooflineBandwidthMetrics: Codable, Sendable, Equatable {
    public let hardwareCeilingBWGBs: Double
    public let hardwareCeilingANETops: Double
    public let estimatedGPUCoreCount: Int?
    public let estimatedGPUFP16TFLOPS: Double?
    public let whisperEncoderBWGBs: LatencyDistribution
    public let whisperEncoderBWUtilizationPct: Double
    public let whisperEncoderEffectiveTOPS: LatencyDistribution
    public let whisperEncoderANETOPSUtilizationPct: Double
    public let whisperDecoderBWGBs: LatencyDistribution
    public let whisperDecoderBWUtilizationPct: Double
    public let whisperDecoderTokensPerSec: LatencyDistribution
    public let whisperAudioRTFx: LatencyDistribution
    public let llmEffectiveBWGBs: LatencyDistribution
    public let llmBWUtilizationPct: Double
    public let llmDecodeTokensPerSec: LatencyDistribution
    public let bottleneckRegime: String
}

public struct StageAttributionItem: Codable, Sendable, Equatable {
    public let stage: String
    public let meanMs: Double
    public let sharePct: Double

    public init(stage: String, meanMs: Double, sharePct: Double) {
        self.stage = stage
        self.meanMs = meanMs
        self.sharePct = sharePct
    }
}

public struct StageAttributionBreakdown: Codable, Sendable, Equatable {
    public let totalMeanPostVadMs: Double
    public let dominantStage: String
    public let dominantStagePct: Double
    public let items: [StageAttributionItem]
}

public struct SpeculativeHangoverMining: Codable, Sendable, Equatable {
    public let hangoverBudgetMs: LatencyDistribution
    public let effectiveHangoverWorkMs: LatencyDistribution
    public let meanHangoverMarginMs: Double
    public let p50HangoverMarginMs: Double
    public let hangoverSpillRate: Double
    public let meanHangoverSpillMs: Double
    public let preEncodeHitCount: Int
    public let preEncodeHitP50Ms: Double
    public let preEncodeMissCount: Int
    public let preEncodeMissP50Ms: Double
    public let preEncodeMissPenaltyMs: Double
    public let meanTokensPerVerifyCall: Double
    public let estimatedSpecSpeedupFactor: Double
}

public struct StratifiedPerfSlice: Codable, Sendable, Equatable {
    public let label: String
    public let count: Int
    public let p50Ms: Double
    public let p90Ms: Double
    public let meanMs: Double
    public let secondaryLabel: String?
    public let secondaryValue: Double?

    public init(
        label: String,
        count: Int,
        p50Ms: Double,
        p90Ms: Double,
        meanMs: Double,
        secondaryLabel: String? = nil,
        secondaryValue: Double? = nil
    ) {
        self.label = label
        self.count = count
        self.p50Ms = p50Ms
        self.p90Ms = p90Ms
        self.meanMs = meanMs
        self.secondaryLabel = secondaryLabel
        self.secondaryValue = secondaryValue
    }
}

public struct MetricCorrelation: Codable, Sendable, Equatable {
    public let metricA: String
    public let metricB: String
    public let sampleCount: Int
    public let pearsonR: Double
    public let strength: String

    public init(metricA: String, metricB: String, sampleCount: Int, pearsonR: Double, strength: String) {
        self.metricA = metricA
        self.metricB = metricB
        self.sampleCount = sampleCount
        self.pearsonR = pearsonR
        self.strength = strength
    }
}

public struct SlowOutlierRecord: Codable, Sendable, Equatable {
    public let timestamp: Date
    public let appName: String
    public let engine: String
    public let computeMode: String
    public let audioDurationSec: Double
    public let generatedTokens: Int
    public let preEncodeHit: Bool
    public let preEncodeMissReason: String
    public let thermalState: String
    public let swapUsedMB: Double
    public let sttWallMs: Double
    public let fallbackTotalMs: Double
    public let encoderTotalMs: Double
    public let decodeLoopMs: Double
    public let cursorInspectMs: Double
    public let refineMs: Double
    public let actuatorMs: Double
    public let endToEndPostVadMs: Double
}

public struct QuantifiedTuningOpportunity: Codable, Sendable, Equatable {
    public let id: String
    public let title: String
    public let estimatedSavingsMsPerTurn: Double
    public let affectedTurnRatio: Double
    public let weightedImpactMs: Double
    public let action: String

    public init(
        id: String,
        title: String,
        estimatedSavingsMsPerTurn: Double,
        affectedTurnRatio: Double,
        weightedImpactMs: Double,
        action: String
    ) {
        self.id = id
        self.title = title
        self.estimatedSavingsMsPerTurn = estimatedSavingsMsPerTurn
        self.affectedTurnRatio = affectedTurnRatio
        self.weightedImpactMs = weightedImpactMs
        self.action = action
    }
}

public struct MinedPerformanceMetrics: Codable, Sendable, Equatable {
    public let roofline: RooflineBandwidthMetrics
    public let stageAttribution: StageAttributionBreakdown
    public let speculativeHangover: SpeculativeHangoverMining
    public let byEngineAndComputeMode: [StratifiedPerfSlice]
    public let byAudioDurationBucket: [StratifiedPerfSlice]
    public let byTargetApp: [StratifiedPerfSlice]
    public let byThermalState: [StratifiedPerfSlice]
    public let bySwapTier: [StratifiedPerfSlice]
    public let byPromptContext: [StratifiedPerfSlice]
    public let correlations: [MetricCorrelation]
    public let slowOutliers: [SlowOutlierRecord]
    public let tuningOpportunities: [QuantifiedTuningOpportunity]
}

// MARK: - Cross-Machine Comparison Types

public struct ComparisonMetricRow: Codable, Sendable, Equatable {
    public let metric: String
    public let unit: String
    public let baselineValue: Double
    public let targetValue: Double
    public let delta: Double
    public let ratio: Double

    public init(metric: String, unit: String, baselineValue: Double, targetValue: Double) {
        self.metric = metric
        self.unit = unit
        self.baselineValue = Self.clean(baselineValue)
        self.targetValue = Self.clean(targetValue)
        self.delta = Self.clean(targetValue - baselineValue)
        if baselineValue > 0 && baselineValue.isFinite && targetValue.isFinite {
            self.ratio = Self.clean(targetValue / baselineValue)
        } else {
            self.ratio = 0
        }
    }

    private static func clean(_ v: Double) -> Double {
        v.isFinite ? v : 0
    }
}

public struct SkydivePerformanceComparison: Codable, Sendable, Equatable {
    public let baselineChip: String
    public let targetChip: String
    public let baselineMemoryGB: Double
    public let targetMemoryGB: Double
    public let hardwareRows: [ComparisonMetricRow]
    public let rooflineRows: [ComparisonMetricRow]
    public let latencyRows: [ComparisonMetricRow]
    public let headlineSummary: String
}

// MARK: - Metrics Miner Implementation

public enum SkydiveMetricsMiner {
    /// Approximate FLOPs (in TOPs, i.e. 10^12 ops) of Whisper 32-layer encoder forward pass at T=1500.
    private static let whisper32LEncoderTOPs: Double = 0.360

    public static func mine(
        events: [SkydivePerfEvent],
        hardware: SkydiveHardwareProfile?,
        pressure: PressureSummary,
        turn: TurnPerfSummary,
        stt: STTPerfSummary,
        llm: LLMPerfSummary,
        context: ContextSummaryPerfSummary,
        startup: StartupPerfSummary
    ) -> MinedPerformanceMetrics {
        let specs = hardware?.rooflineSpecs ?? .unknown

        let sttEvents = events.compactMap { ev -> (event: SkydivePerfEvent, stt: STTUtterancePerfSnapshot)? in
            guard let s = ev.sttUtterance else { return nil }
            return (ev, s)
        }
        let finalizedSTTEvents = sttEvents.filter { $0.stt.suppressedReason == nil }
        let sttPool = finalizedSTTEvents.isEmpty ? sttEvents : finalizedSTTEvents
        let sttSnapshots = sttPool.map(\.stt)

        let turnEvents = events.compactMap { ev -> (event: SkydivePerfEvent, turn: TurnEndToEndPerfPayload)? in
            guard let t = ev.turnEndToEnd else { return nil }
            return (ev, t)
        }

        // Build fallback model weights lookup from model_load events in the same session.
        var learnedWeightsByVariant: [String: (encMB: Double, decMB: Double, crossKVMB: Double)] = [:]
        for ml in events.compactMap(\.modelLoad) {
            let enc = (ml.encoderWeightsMB ?? 0) + (ml.crossKVWeightsMB ?? 0)
            let dec = ml.decoderWeightsMB ?? 0
            let kv = ml.crossKVActivationMB ?? 0
            if enc > 0 || dec > 0 || kv > 0 {
                learnedWeightsByVariant[ml.variant] = (enc, dec, kv)
            }
        }

        // 1. Roofline & Bandwidth
        let roofline = computeRoofline(
            specs: specs,
            pressure: pressure,
            sttSnapshots: sttSnapshots,
            learnedWeightsByVariant: learnedWeightsByVariant,
            turn: turn,
            stt: stt,
            llm: llm
        )

        // 2. Stage Attribution
        let stageAttribution = computeStageAttribution(sttSnapshots: sttSnapshots, turn: turn)

        // 3. Speculative Hangover & Pre-Encode Margin
        let specHangover = computeSpeculativeHangover(sttSnapshots: sttSnapshots, stt: stt)

        // 4. Stratified Slices
        let byEngineMode = computeEngineModeSlices(sttSnapshots: sttSnapshots, learnedWeightsByVariant: learnedWeightsByVariant)
        let byDuration = computeDurationSlices(sttSnapshots: sttSnapshots)
        let byApp = computeAppSlices(turnEvents: turnEvents)
        let byThermal = computeThermalSlices(turnEvents: turnEvents, sttPool: sttPool)
        let bySwap = computeSwapSlices(turnEvents: turnEvents, sttPool: sttPool)
        let byPrompt = computePromptSlices(sttSnapshots: sttSnapshots)

        // 5. Correlations
        let correlations = computeCorrelations(sttPool: sttPool, turnEvents: turnEvents)

        // 6. Slow Outliers (Top 5)
        let outliers = computeSlowOutliers(turnEvents: turnEvents, sttPool: sttPool)

        // 7. Ranked Tuning Opportunities
        let opportunities = computeTuningOpportunities(
            specs: specs,
            pressure: pressure,
            stt: stt,
            sttSnapshots: sttSnapshots,
            specHangover: specHangover,
            byEngineMode: byEngineMode,
            context: context,
            startup: startup
        )

        return MinedPerformanceMetrics(
            roofline: roofline,
            stageAttribution: stageAttribution,
            speculativeHangover: specHangover,
            byEngineAndComputeMode: byEngineMode,
            byAudioDurationBucket: byDuration,
            byTargetApp: byApp,
            byThermalState: byThermal,
            bySwapTier: bySwap,
            byPromptContext: byPrompt,
            correlations: correlations,
            slowOutliers: outliers,
            tuningOpportunities: opportunities
        )
    }

    // MARK: - Weight Resolution & Bandwidth Helpers

    private static func resolveWeights(
        for s: STTUtterancePerfSnapshot,
        learned: [String: (encMB: Double, decMB: Double, crossKVMB: Double)]
    ) -> (encMB: Double, decMB: Double, crossKVMB: Double) {
        if s.encoderWeightsMB > 0 || s.decoderWeightsMB > 0 || s.crossKVActivationMB > 0 {
            return (s.encoderWeightsMB, s.decoderWeightsMB, s.crossKVActivationMB)
        }
        if let hit = learned[s.variant] {
            return hit
        }
        let lower = s.variant.lowercased()
        if lower.contains("turbo") {
            return (432.0, 155.0, 30.72)
        }
        if lower.contains("large") {
            return (744.0, 803.0, 245.76)
        }
        return (0, 0, 0)
    }

    private static func encoderBWGBs(
        for s: STTUtterancePerfSnapshot,
        learned: [String: (encMB: Double, decMB: Double, crossKVMB: Double)]
    ) -> Double {
        if s.effectiveEncoderBWGBs > 0 && s.effectiveEncoderBWGBs.isFinite {
            return s.effectiveEncoderBWGBs
        }
        let w = resolveWeights(for: s, learned: learned)
        let encMs = s.encoderTotalMs > 0 ? s.encoderTotalMs : s.hangoverPreEncodeMs
        let totalMB = w.encMB + w.crossKVMB
        guard encMs > 0, totalMB > 0 else { return 0 }
        let val = (totalMB / 1000.0) / (encMs / 1000.0)
        return val.isFinite ? val : 0
    }

    private static func decoderBWGBs(
        for s: STTUtterancePerfSnapshot,
        learned: [String: (encMB: Double, decMB: Double, crossKVMB: Double)]
    ) -> Double {
        if s.effectiveDecoderBWGBs > 0 && s.effectiveDecoderBWGBs.isFinite {
            return s.effectiveDecoderBWGBs
        }
        let w = resolveWeights(for: s, learned: learned)
        let decMs = s.decodeLoopMs
        let totalMB = w.decMB + w.crossKVMB
        let calls = s.usedSpecVerify ? max(1, s.verifyCalls) : max(1, s.generatedTokens)
        guard decMs > 0, totalMB > 0, calls > 0 else { return 0 }
        let val = ((totalMB * Double(calls)) / 1000.0) / (decMs / 1000.0)
        return val.isFinite ? val : 0
    }

    // MARK: - 1. Roofline & Bandwidth

    private static func computeRoofline(
        specs: AppleSiliconRooflineSpecs,
        pressure: PressureSummary,
        sttSnapshots: [STTUtterancePerfSnapshot],
        learnedWeightsByVariant: [String: (encMB: Double, decMB: Double, crossKVMB: Double)],
        turn: TurnPerfSummary,
        stt: STTPerfSummary,
        llm: LLMPerfSummary
    ) -> RooflineBandwidthMetrics {
        let encBWVals = sttSnapshots.map { encoderBWGBs(for: $0, learned: learnedWeightsByVariant) }.filter { $0 > 0 }
        let decBWVals = sttSnapshots.map { decoderBWGBs(for: $0, learned: learnedWeightsByVariant) }.filter { $0 > 0 }
        let encTOPSVals = sttSnapshots.compactMap { s -> Double? in
            let encMs = s.encoderTotalMs > 0 ? s.encoderTotalMs : s.hangoverPreEncodeMs
            guard encMs > 0, s.engine.contains("whisper") else { return nil }
            let tops = whisper32LEncoderTOPs / (encMs / 1000.0)
            return tops.isFinite && tops > 0 ? tops : nil
        }
        let decTokSVals = sttSnapshots.compactMap { s -> Double? in
            if s.decodeTokensPerSecond > 0 && s.decodeTokensPerSecond.isFinite {
                return s.decodeTokensPerSecond
            }
            guard s.decodeLoopMs > 0, s.generatedTokens > 0 else { return nil }
            let tokS = Double(s.generatedTokens) / (s.decodeLoopMs / 1000.0)
            return tokS.isFinite && tokS > 0 ? tokS : nil
        }
        let rtfxVals = sttSnapshots.compactMap { s -> Double? in
            if s.audioRTFx > 0 && s.audioRTFx.isFinite {
                return s.audioRTFx
            }
            guard s.sttWallMs > 0, s.audioDurationSec > 0 else { return nil }
            let r = s.audioDurationSec / (s.sttWallMs / 1000.0)
            return r.isFinite && r > 0 ? r : nil
        }

        let encBWDist = LatencyDistribution.compute(from: encBWVals)
        let decBWDist = LatencyDistribution.compute(from: decBWVals)
        let encTOPSDist = LatencyDistribution.compute(from: encTOPSVals)
        let decTokSDist = LatencyDistribution.compute(from: decTokSVals)
        let rtfxDist = LatencyDistribution.compute(from: rtfxVals)

        let ceilingBW = specs.theoreticalMemoryBandwidthGBs
        let ceilingANE = specs.theoreticalANETops
        let encBWUtil = (ceilingBW > 0 && encBWDist.p50 > 0) ? min(200.0, (encBWDist.p50 / ceilingBW) * 100.0) : 0
        let decBWUtil = (ceilingBW > 0 && decBWDist.p50 > 0) ? min(200.0, (decBWDist.p50 / ceilingBW) * 100.0) : 0
        let encTOPSUtil = (ceilingANE > 0 && encTOPSDist.p50 > 0) ? min(200.0, (encTOPSDist.p50 / ceilingANE) * 100.0) : 0
        let llmBWUtil = (ceilingBW > 0 && llm.effectiveBandwidthGBs.p50 > 0)
            ? min(200.0, (llm.effectiveBandwidthGBs.p50 / ceilingBW) * 100.0)
            : 0

        let regime: String
        if sttSnapshots.isEmpty && turn.turnCount == 0 && llm.callCount == 0 {
            regime = "insufficient_data"
        } else if pressure.peakSwapUsedMB >= 1024 || pressure.worstThermalState == "serious" || pressure.worstThermalState == "critical" {
            regime = "memory_paging_or_thermal_bound"
        } else if turn.turnCount > 0 && (turn.cursorInspectMs.p50 + turn.actuatorMs.p50 + turn.refineMs.p50) > (turn.sttWallMs.p50 * 0.6) && turn.sttWallMs.p50 > 0 {
            regime = "app_or_llm_bound"
        } else if stt.hangoverWaitMs.p50 >= 150 || stt.fallbackDraftMs.p50 >= 80 || stt.fallbackPreEncodeMs.p50 >= 80 {
            regime = "hangover_or_dispatch_overhead_bound"
        } else if decBWUtil >= 55.0 || llmBWUtil >= 55.0 {
            regime = "memory_bandwidth_bound"
        } else if encTOPSUtil >= 40.0 || stt.encoderTotalMs.p50 >= 180 {
            regime = "compute_or_ane_bound"
        } else {
            regime = "balanced"
        }

        return RooflineBandwidthMetrics(
            hardwareCeilingBWGBs: ceilingBW,
            hardwareCeilingANETops: ceilingANE,
            estimatedGPUCoreCount: specs.estimatedGPUCoreCount,
            estimatedGPUFP16TFLOPS: specs.estimatedGPUFP16TFLOPS,
            whisperEncoderBWGBs: encBWDist,
            whisperEncoderBWUtilizationPct: cleanPct(encBWUtil),
            whisperEncoderEffectiveTOPS: encTOPSDist,
            whisperEncoderANETOPSUtilizationPct: cleanPct(encTOPSUtil),
            whisperDecoderBWGBs: decBWDist,
            whisperDecoderBWUtilizationPct: cleanPct(decBWUtil),
            whisperDecoderTokensPerSec: decTokSDist,
            whisperAudioRTFx: rtfxDist,
            llmEffectiveBWGBs: llm.effectiveBandwidthGBs,
            llmBWUtilizationPct: cleanPct(llmBWUtil),
            llmDecodeTokensPerSec: llm.decodeTokensPerSecond,
            bottleneckRegime: regime
        )
    }

    // MARK: - 2. Stage Attribution

    private static func computeStageAttribution(
        sttSnapshots: [STTUtterancePerfSnapshot],
        turn: TurnPerfSummary
    ) -> StageAttributionBreakdown {
        func meanOf(_ vals: [Double]) -> Double {
            let valid = vals.filter { $0.isFinite && $0 > 0 }
            guard !valid.isEmpty else { return 0 }
            return valid.reduce(0, +) / Double(valid.count)
        }
        let sttCount = Double(max(1, sttSnapshots.count))
        func avgAcrossSTT(_ fn: (STTUtterancePerfSnapshot) -> Double) -> Double {
            guard !sttSnapshots.isEmpty else { return 0 }
            return sttSnapshots.map(fn).filter { $0.isFinite && $0 > 0 }.reduce(0, +) / sttCount
        }

        let qWait = avgAcrossSTT(\.queueWaitMs)
        let hangWait = avgAcrossSTT(\.hangoverWaitMs)
        let fbPre = avgAcrossSTT(\.fallbackPreEncodeMs)
        let fbDraft = avgAcrossSTT(\.fallbackDraftMs)
        let onlineMelEnc = avgAcrossSTT { $0.preEncodeHit ? 0 : ($0.melMs + $0.encoderTotalMs) }
        let sotPrefill = avgAcrossSTT { $0.sotDetectMs + $0.prefillMs }
        let decLoop = avgAcrossSTT(\.decodeLoopMs)
        let echoGuard = avgAcrossSTT(\.echoGuardRedecodeMs)
        let accountedSTT = qWait + hangWait + fbPre + fbDraft + onlineMelEnc + sotPrefill + decLoop + echoGuard
        let sttMean = sttSnapshots.isEmpty ? turn.sttWallMs.mean : meanOf(sttSnapshots.map(\.sttWallMs))
        let sttUnaccounted = max(0, sttMean - accountedSTT)

        let rawItems: [(String, Double)] = [
            ("STT: Queue Wait", qWait),
            ("STT: Hangover Wait", hangWait),
            ("STT: Fallback Pre-Encode", fbPre),
            ("STT: Fallback Draft", fbDraft),
            ("STT: Online Mel+Encoder", onlineMelEnc),
            ("STT: SOT + Prefill", sotPrefill),
            ("STT: Decode / Verify Loop", decLoop),
            ("STT: Echo-Guard Redecode", echoGuard),
            ("STT: Dispatch / Unaccounted", sttUnaccounted),
            ("Dispatch Hop", turn.dispatchHopMs.mean),
            ("Cursor Inspect (AX)", turn.cursorInspectMs.mean),
            ("OCR Context", turn.ocrContextMs.mean),
            ("LLM Refine", turn.refineMs.mean),
            ("Intent Route", turn.routeMs.mean),
            ("Actuator (Paste)", turn.actuatorMs.mean),
        ]

        let total = rawItems.reduce(0.0) { $0 + max(0, $1.1) }
        let items: [StageAttributionItem] = rawItems
            .filter { $0.1 >= 0.05 }
            .map { name, val in
                let pct = total > 0 ? (val / total) * 100.0 : 0
                return StageAttributionItem(stage: name, meanMs: val, sharePct: cleanPct(pct))
            }
            .sorted { $0.meanMs > $1.meanMs }

        let dom = items.first
        return StageAttributionBreakdown(
            totalMeanPostVadMs: total,
            dominantStage: dom?.stage ?? "none",
            dominantStagePct: dom?.sharePct ?? 0,
            items: items
        )
    }

    // MARK: - 3. Speculative Hangover & Pre-Encode Margin

    private static func computeSpeculativeHangover(
        sttSnapshots: [STTUtterancePerfSnapshot],
        stt: STTPerfSummary
    ) -> SpeculativeHangoverMining {
        let budgets = sttSnapshots.map(\.hangoverDurationMs).filter { $0 > 0 }
        var effectiveWorks: [Double] = []
        var margins: [Double] = []
        var spills: [Double] = []

        for s in sttSnapshots {
            let work: Double
            if s.computeMode == "gpu" {
                work = max(s.hangoverPreEncodeMs, s.hangoverDraftMs)
            } else {
                work = s.hangoverPreEncodeMs + s.hangoverDraftMs
            }
            if work > 0 {
                effectiveWorks.append(work)
                if s.hangoverDurationMs > 0 {
                    let available = max(0, s.hangoverDurationMs - 150.0)
                    let margin = available - work
                    margins.append(margin)
                    if margin < 0 {
                        spills.append(-margin)
                    }
                }
            }
        }

        let hits = sttSnapshots.filter(\.preEncodeHit)
        let misses = sttSnapshots.filter { !$0.preEncodeHit }
        let hitDist = LatencyDistribution.compute(from: hits.map(\.sttWallMs))
        let missDist = LatencyDistribution.compute(from: misses.map(\.sttWallMs))
        let penalty = (hits.isEmpty || misses.isEmpty) ? 0 : max(0, missDist.p50 - hitDist.p50)

        let marginDist = LatencyDistribution.compute(from: margins.map { $0 })
        // Compute signed mean/p50 margin explicitly (LatencyDistribution filters negatives!)
        let sortedMargins = margins.sorted()
        let meanMargin = sortedMargins.isEmpty ? 0 : sortedMargins.reduce(0, +) / Double(sortedMargins.count)
        let p50Margin = sortedMargins.isEmpty ? 0 : sortedMargins[sortedMargins.count / 2]
        let spillRate = margins.isEmpty ? 0 : Double(spills.count) / Double(margins.count)
        let meanSpill = spills.isEmpty ? 0 : spills.reduce(0, +) / Double(spills.count)
        _ = marginDist

        let tokPerV = stt.meanAcceptedPerVerify
        let estSpeedup = tokPerV > 1.0 ? min(10.0, tokPerV * 0.85) : (stt.specVerifyRate > 0 ? 1.0 : 0.0)

        return SpeculativeHangoverMining(
            hangoverBudgetMs: .compute(from: budgets),
            effectiveHangoverWorkMs: .compute(from: effectiveWorks),
            meanHangoverMarginMs: cleanDouble(meanMargin),
            p50HangoverMarginMs: cleanDouble(p50Margin),
            hangoverSpillRate: cleanDouble(spillRate),
            meanHangoverSpillMs: cleanDouble(meanSpill),
            preEncodeHitCount: hits.count,
            preEncodeHitP50Ms: hitDist.p50,
            preEncodeMissCount: misses.count,
            preEncodeMissP50Ms: missDist.p50,
            preEncodeMissPenaltyMs: penalty,
            meanTokensPerVerifyCall: cleanDouble(tokPerV),
            estimatedSpecSpeedupFactor: cleanDouble(estSpeedup)
        )
    }

    // MARK: - 4. Stratified Slices

    private static func computeEngineModeSlices(
        sttSnapshots: [STTUtterancePerfSnapshot],
        learnedWeightsByVariant: [String: (encMB: Double, decMB: Double, crossKVMB: Double)]
    ) -> [StratifiedPerfSlice] {
        let grouped = Dictionary(grouping: sttSnapshots) { "\($0.engine) / \($0.computeMode)" }
        return grouped.keys.sorted().compactMap { key in
            guard let items = grouped[key], !items.isEmpty else { return nil }
            let d = LatencyDistribution.compute(from: items.map(\.sttWallMs))
            let decBWs = items.map { decoderBWGBs(for: $0, learned: learnedWeightsByVariant) }.filter { $0 > 0 }
            let avgBW = decBWs.isEmpty ? nil : (decBWs.reduce(0, +) / Double(decBWs.count))
            return StratifiedPerfSlice(
                label: key,
                count: items.count,
                p50Ms: d.p50,
                p90Ms: d.p90,
                meanMs: d.mean,
                secondaryLabel: avgBW != nil ? "dec BW GB/s" : nil,
                secondaryValue: avgBW.map(cleanDouble)
            )
        }
    }

    private static func computeDurationSlices(sttSnapshots: [STTUtterancePerfSnapshot]) -> [StratifiedPerfSlice] {
        func bucket(_ sec: Double) -> String {
            if sec < 2.0 { return "01_lt_2s (< 2s)" }
            if sec < 5.0 { return "02_2_to_5s (2-5s)" }
            if sec < 10.0 { return "03_5_to_10s (5-10s)" }
            return "04_gt_10s (> 10s)"
        }
        let grouped = Dictionary(grouping: sttSnapshots.filter { $0.audioDurationSec > 0 }) { bucket($0.audioDurationSec) }
        return grouped.keys.sorted().compactMap { key in
            guard let items = grouped[key], !items.isEmpty else { return nil }
            let display = String(key.dropFirst(key.firstIndex(of: "(").map { key.distance(from: key.startIndex, to: $0) } ?? 0))
                .trimmingCharacters(in: CharacterSet(charactersIn: "()"))
            let d = LatencyDistribution.compute(from: items.map(\.sttWallMs))
            let rtfx = items.compactMap { s -> Double? in
                let r = s.audioRTFx > 0 ? s.audioRTFx : (s.sttWallMs > 0 ? s.audioDurationSec / (s.sttWallMs / 1000.0) : 0)
                return r.isFinite && r > 0 ? r : nil
            }
            let avgRTFx = rtfx.isEmpty ? nil : (rtfx.reduce(0, +) / Double(rtfx.count))
            return StratifiedPerfSlice(
                label: display,
                count: items.count,
                p50Ms: d.p50,
                p90Ms: d.p90,
                meanMs: d.mean,
                secondaryLabel: avgRTFx != nil ? "mean RTFx" : nil,
                secondaryValue: avgRTFx.map(cleanDouble)
            )
        }
    }

    private static func computeAppSlices(
        turnEvents: [(event: SkydivePerfEvent, turn: TurnEndToEndPerfPayload)]
    ) -> [StratifiedPerfSlice] {
        let grouped = Dictionary(grouping: turnEvents) { $0.turn.appName.isEmpty ? "Unknown" : $0.turn.appName }
        return grouped.compactMap { key, items -> StratifiedPerfSlice? in
            guard !items.isEmpty else { return nil }
            let d = LatencyDistribution.compute(from: items.map(\.turn.endToEndPostVadMs))
            let curAct = LatencyDistribution.compute(from: items.map { $0.turn.cursorInspectMs + $0.turn.actuatorMs })
            return StratifiedPerfSlice(
                label: key,
                count: items.count,
                p50Ms: d.p50,
                p90Ms: d.p90,
                meanMs: d.mean,
                secondaryLabel: "cur+act p50 ms",
                secondaryValue: cleanDouble(curAct.p50)
            )
        }
        .sorted { $0.count == $1.count ? $0.p50Ms > $1.p50Ms : $0.count > $1.count }
        .prefix(8)
        .map { $0 }
    }

    private static func computeThermalSlices(
        turnEvents: [(event: SkydivePerfEvent, turn: TurnEndToEndPerfPayload)],
        sttPool: [(event: SkydivePerfEvent, stt: STTUtterancePerfSnapshot)]
    ) -> [StratifiedPerfSlice] {
        let pairs: [(label: String, ms: Double)]
        if !turnEvents.isEmpty {
            pairs = turnEvents.compactMap { item in
                guard let thermal = item.event.pressure?.thermalState else { return nil }
                return (thermal, item.turn.endToEndPostVadMs)
            }
        } else {
            pairs = sttPool.compactMap { item in
                guard let thermal = item.event.pressure?.thermalState else { return nil }
                return (thermal, item.stt.sttWallMs)
            }
        }
        let grouped = Dictionary(grouping: pairs, by: \.label)
        let order = ["nominal", "fair", "serious", "critical", "unknown"]
        return order.compactMap { key in
            guard let items = grouped[key], !items.isEmpty else { return nil }
            let d = LatencyDistribution.compute(from: items.map(\.ms))
            return StratifiedPerfSlice(label: key, count: items.count, p50Ms: d.p50, p90Ms: d.p90, meanMs: d.mean)
        }
    }

    private static func computeSwapSlices(
        turnEvents: [(event: SkydivePerfEvent, turn: TurnEndToEndPerfPayload)],
        sttPool: [(event: SkydivePerfEvent, stt: STTUtterancePerfSnapshot)]
    ) -> [StratifiedPerfSlice] {
        func tier(_ swapMB: Double) -> (rank: Int, label: String) {
            if swapMB < 512 { return (0, "< 512 MB") }
            if swapMB < 2048 { return (1, "512-2048 MB") }
            return (2, ">= 2048 MB")
        }
        let pairs: [(rank: Int, label: String, ms: Double)]
        if !turnEvents.isEmpty {
            pairs = turnEvents.compactMap { item in
                guard let swap = item.event.pressure?.swapUsedMB else { return nil }
                let t = tier(swap)
                return (t.rank, t.label, item.turn.endToEndPostVadMs)
            }
        } else {
            pairs = sttPool.compactMap { item in
                guard let swap = item.event.pressure?.swapUsedMB else { return nil }
                let t = tier(swap)
                return (t.rank, t.label, item.stt.sttWallMs)
            }
        }
        let grouped = Dictionary(grouping: pairs, by: \.label)
        return grouped.compactMap { label, items -> (Int, StratifiedPerfSlice)? in
            guard let first = items.first else { return nil }
            let d = LatencyDistribution.compute(from: items.map(\.ms))
            return (first.rank, StratifiedPerfSlice(label: label, count: items.count, p50Ms: d.p50, p90Ms: d.p90, meanMs: d.mean))
        }
        .sorted { $0.0 < $1.0 }
        .map(\.1)
    }

    private static func computePromptSlices(sttSnapshots: [STTUtterancePerfSnapshot]) -> [StratifiedPerfSlice] {
        let noPrompt = sttSnapshots.filter { $0.promptTokens == 0 }
        let withPrompt = sttSnapshots.filter { $0.promptTokens > 0 }
        var slices: [StratifiedPerfSlice] = []
        if !noPrompt.isEmpty {
            let d = LatencyDistribution.compute(from: noPrompt.map(\.sttWallMs))
            slices.append(StratifiedPerfSlice(label: "no_prompt (0 tok)", count: noPrompt.count, p50Ms: d.p50, p90Ms: d.p90, meanMs: d.mean))
        }
        if !withPrompt.isEmpty {
            let d = LatencyDistribution.compute(from: withPrompt.map(\.sttWallMs))
            let avgTok = Double(withPrompt.reduce(0) { $0 + $1.promptTokens }) / Double(withPrompt.count)
            slices.append(StratifiedPerfSlice(label: "with_prompt (>0 tok)", count: withPrompt.count, p50Ms: d.p50, p90Ms: d.p90, meanMs: d.mean, secondaryLabel: "avg tok", secondaryValue: cleanDouble(avgTok)))
        }
        return slices
    }

    // MARK: - 5. Pearson Correlations

    public static func pearsonCorrelation(xs: [Double], ys: [Double]) -> Double? {
        let n = min(xs.count, ys.count)
        guard n >= 4 else { return nil }
        var pairs: [(Double, Double)] = []
        pairs.reserveCapacity(n)
        for i in 0..<n {
            let x = xs[i]
            let y = ys[i]
            if x.isFinite && y.isFinite {
                pairs.append((x, y))
            }
        }
        guard pairs.count >= 4 else { return nil }
        let count = Double(pairs.count)
        let meanX = pairs.reduce(0) { $0 + $1.0 } / count
        let meanY = pairs.reduce(0) { $0 + $1.1 } / count
        var cov = 0.0
        var varX = 0.0
        var varY = 0.0
        for (x, y) in pairs {
            let dx = x - meanX
            let dy = y - meanY
            cov += dx * dy
            varX += dx * dx
            varY += dy * dy
        }
        let denom = sqrt(varX * varY)
        guard denom > 1e-12, denom.isFinite else { return nil }
        let r = cov / denom
        guard r.isFinite else { return nil }
        return max(-1.0, min(1.0, r))
    }

    private static func correlationStrength(_ r: Double) -> String {
        if r >= 0.7 { return "strong_positive" }
        if r >= 0.4 { return "moderate_positive" }
        if r <= -0.7 { return "strong_negative" }
        if r <= -0.4 { return "moderate_negative" }
        return "weak"
    }

    private static func computeCorrelations(
        sttPool: [(event: SkydivePerfEvent, stt: STTUtterancePerfSnapshot)],
        turnEvents: [(event: SkydivePerfEvent, turn: TurnEndToEndPerfPayload)]
    ) -> [MetricCorrelation] {
        var out: [MetricCorrelation] = []
        func tryAdd(_ nameA: String, _ nameB: String, _ xs: [Double], _ ys: [Double]) {
            guard let r = pearsonCorrelation(xs: xs, ys: ys) else { return }
            out.append(MetricCorrelation(
                metricA: nameA,
                metricB: nameB,
                sampleCount: min(xs.count, ys.count),
                pearsonR: (r * 1000.0).rounded() / 1000.0,
                strength: correlationStrength(r)
            ))
        }

        let sttWalls = sttPool.map(\.stt.sttWallMs)
        tryAdd("sttWallMs", "generatedTokens", sttWalls, sttPool.map { Double($0.stt.generatedTokens) })
        tryAdd("sttWallMs", "audioDurationSec", sttWalls, sttPool.map(\.stt.audioDurationSec))
        tryAdd("sttWallMs", "hangoverWaitMs", sttWalls, sttPool.map(\.stt.hangoverWaitMs))
        tryAdd("sttWallMs", "promptTokens", sttWalls, sttPool.map { Double($0.stt.promptTokens) })

        let swapPairs = sttPool.compactMap { item -> (Double, Double)? in
            guard let swap = item.event.pressure?.swapUsedMB else { return nil }
            return (item.stt.sttWallMs, swap)
        }
        tryAdd("sttWallMs", "swapUsedMB", swapPairs.map(\.0), swapPairs.map(\.1))
        tryAdd("endToEndPostVadMs", "cursorInspectMs", turnEvents.map(\.turn.endToEndPostVadMs), turnEvents.map(\.turn.cursorInspectMs))
        return out
    }

    // MARK: - 6. Slow Outliers

    private static func computeSlowOutliers(
        turnEvents: [(event: SkydivePerfEvent, turn: TurnEndToEndPerfPayload)],
        sttPool: [(event: SkydivePerfEvent, stt: STTUtterancePerfSnapshot)]
    ) -> [SlowOutlierRecord] {
        if !turnEvents.isEmpty {
            let sortedTurns = turnEvents.sorted { $0.turn.endToEndPostVadMs > $1.turn.endToEndPostVadMs }.prefix(5)
            return sortedTurns.map { item in
                let t = item.turn
                // Match nearest preceding STT utterance within 5s if present.
                let nearestSTT = sttPool.last(where: { $0.event.timestamp <= item.event.timestamp && item.event.timestamp.timeIntervalSince($0.event.timestamp) <= 5.0 })?.stt
                return SlowOutlierRecord(
                    timestamp: item.event.timestamp,
                    appName: t.appName.isEmpty ? "Unknown" : t.appName,
                    engine: t.sttEngine,
                    computeMode: t.sttComputeMode,
                    audioDurationSec: t.audioDurationSec,
                    generatedTokens: nearestSTT?.generatedTokens ?? 0,
                    preEncodeHit: t.preEncodeHit,
                    preEncodeMissReason: nearestSTT?.preEncodeMissReason ?? "none",
                    thermalState: item.event.pressure?.thermalState ?? "unknown",
                    swapUsedMB: item.event.pressure?.swapUsedMB ?? 0,
                    sttWallMs: t.sttWallMs,
                    fallbackTotalMs: (nearestSTT?.fallbackPreEncodeMs ?? 0) + (nearestSTT?.fallbackDraftMs ?? 0),
                    encoderTotalMs: nearestSTT?.encoderTotalMs ?? 0,
                    decodeLoopMs: nearestSTT?.decodeLoopMs ?? 0,
                    cursorInspectMs: t.cursorInspectMs,
                    refineMs: t.refineMs,
                    actuatorMs: t.actuatorMs,
                    endToEndPostVadMs: t.endToEndPostVadMs
                )
            }
        }
        return sttPool
            .sorted { $0.stt.sttWallMs > $1.stt.sttWallMs }
            .prefix(5)
            .map { item in
                let s = item.stt
                return SlowOutlierRecord(
                    timestamp: item.event.timestamp,
                    appName: "n/a",
                    engine: s.engine,
                    computeMode: s.computeMode,
                    audioDurationSec: s.audioDurationSec,
                    generatedTokens: s.generatedTokens,
                    preEncodeHit: s.preEncodeHit,
                    preEncodeMissReason: s.preEncodeMissReason,
                    thermalState: item.event.pressure?.thermalState ?? "unknown",
                    swapUsedMB: item.event.pressure?.swapUsedMB ?? 0,
                    sttWallMs: s.sttWallMs,
                    fallbackTotalMs: s.fallbackPreEncodeMs + s.fallbackDraftMs,
                    encoderTotalMs: s.encoderTotalMs,
                    decodeLoopMs: s.decodeLoopMs,
                    cursorInspectMs: 0,
                    refineMs: 0,
                    actuatorMs: 0,
                    endToEndPostVadMs: s.sttWallMs
                )
            }
    }

    // MARK: - 7. Quantified Tuning Opportunities

    private static func computeTuningOpportunities(
        specs: AppleSiliconRooflineSpecs,
        pressure: PressureSummary,
        stt: STTPerfSummary,
        sttSnapshots: [STTUtterancePerfSnapshot],
        specHangover: SpeculativeHangoverMining,
        byEngineMode: [StratifiedPerfSlice],
        context: ContextSummaryPerfSummary,
        startup: StartupPerfSummary
    ) -> [QuantifiedTuningOpportunity] {
        var opps: [QuantifiedTuningOpportunity] = []

        if specHangover.preEncodeMissCount > 0 && specHangover.preEncodeMissPenaltyMs >= 20 {
            let missRatio = 1.0 - stt.preEncodeHitRate
            opps.append(QuantifiedTuningOpportunity(
                id: "eliminate_preencode_misses",
                title: "Eliminate speculative hangover pre-encode misses",
                estimatedSavingsMsPerTurn: cleanDouble(specHangover.preEncodeMissPenaltyMs),
                affectedTurnRatio: cleanDouble(missRatio),
                weightedImpactMs: cleanDouble(specHangover.preEncodeMissPenaltyMs * missRatio),
                action: "Investigate top miss reasons (\(stt.preEncodeMissReasons.sorted { $0.value > $1.value }.map { "\($0.key)=\($0.value)" }.joined(separator: ", "))) or enable GPU encoder overlap."
            ))
        }

        let fbAffected = sttSnapshots.filter { ($0.fallbackPreEncodeMs + $0.fallbackDraftMs) > 0 }
        if !fbAffected.isEmpty {
            let avgFb = fbAffected.map { $0.fallbackPreEncodeMs + $0.fallbackDraftMs }.reduce(0, +) / Double(fbAffected.count)
            let ratio = Double(fbAffected.count) / Double(max(1, sttSnapshots.count))
            if avgFb >= 30 {
                opps.append(QuantifiedTuningOpportunity(
                    id: "remove_fallback_sync_draft",
                    title: "Avoid post-hangover synchronous fallback pre-encode/draft",
                    estimatedSavingsMsPerTurn: cleanDouble(avgFb),
                    affectedTurnRatio: cleanDouble(ratio),
                    weightedImpactMs: cleanDouble(avgFb * ratio),
                    action: "Complete pre-encode/draft during VAD hangover or skip drafter on short/missed utterances."
                ))
            }
        }

        // Measured A/B delta if both ANE and GPU modes appear in the log.
        if let aneSlice = byEngineMode.first(where: { $0.label.hasSuffix("/ ane") }),
           let gpuSlice = byEngineMode.first(where: { $0.label.hasSuffix("/ gpu") }),
           aneSlice.p50Ms > gpuSlice.p50Ms + 25
        {
            let delta = aneSlice.p50Ms - gpuSlice.p50Ms
            let aneRatio = Double(aneSlice.count) / Double(max(1, aneSlice.count + gpuSlice.count))
            opps.append(QuantifiedTuningOpportunity(
                id: "switch_ane_to_gpu_encoder",
                title: "Switch Whisper encoder from Pure ANE to GPU+ANE (measured delta)",
                estimatedSavingsMsPerTurn: cleanDouble(delta),
                affectedTurnRatio: cleanDouble(aneRatio),
                weightedImpactMs: cleanDouble(delta * aneRatio),
                action: String(format: "Measured GPU+ANE p50=%.0f ms vs Pure ANE p50=%.0f ms. Enable 'GPU Acceleration (Whisper Encoder)' in Menu Bar.", gpuSlice.p50Ms, aneSlice.p50Ms)
            ))
        } else if sttSnapshots.contains(where: { $0.computeMode == "ane" }) && (specHangover.hangoverSpillRate >= 0.25 || stt.encoderTotalMs.p50 >= 180) {
            let est = max(specHangover.meanHangoverSpillMs, stt.encoderTotalMs.p50 * 0.45)
            let aneRatio = Double(sttSnapshots.filter { $0.computeMode == "ane" }.count) / Double(max(1, sttSnapshots.count))
            opps.append(QuantifiedTuningOpportunity(
                id: "test_gpu_encoder_overlap",
                title: "Test GPU Whisper encoder to unblock ANE hangover overlap",
                estimatedSavingsMsPerTurn: cleanDouble(est),
                affectedTurnRatio: cleanDouble(aneRatio),
                weightedImpactMs: cleanDouble(est * aneRatio),
                action: "Pure ANE serializes pre-encode + draft on one engine. Toggle on 'GPU Acceleration (Whisper Encoder)' and re-export to measure."
            ))
        }

        if specs.theoreticalMemoryBandwidthGBs > 0 && specs.theoreticalMemoryBandwidthGBs <= 150.0 && stt.decodeLoopMs.p50 >= 200 {
            let est = stt.decodeLoopMs.p50 * 0.65
            opps.append(QuantifiedTuningOpportunity(
                id: "large_v3_decode_bw_wall",
                title: "Mitigate 32L Large-v3 decode bandwidth wall on lower-BW Apple Silicon",
                estimatedSavingsMsPerTurn: cleanDouble(est),
                affectedTurnRatio: 1.0,
                weightedImpactMs: cleanDouble(est),
                action: "32-layer Large-v3 reads ~1.05 GB (weights+crossKV) per verify call vs ~0.19 GB for 4-layer Turbo. Test standalone Turbo V2 on base M4."
            ))
        }

        if pressure.peakSwapUsedMB >= 512 {
            let est = max(50.0, min(400.0, pressure.peakSwapUsedMB * 0.08))
            opps.append(QuantifiedTuningOpportunity(
                id: "eliminate_swap_pressure",
                title: "Reduce unified memory swap pressure",
                estimatedSavingsMsPerTurn: cleanDouble(est),
                affectedTurnRatio: 1.0,
                weightedImpactMs: cleanDouble(est),
                action: String(format: "Peak swap=%.0f MB. Skydive auto-evicts idle weights under pressure; consider disabling Window Context LLM or closing heavy background apps.", pressure.peakSwapUsedMB)
            ))
        }

        let totalReloads = startup.modelReloadCountsByComponent.values.reduce(0, +)
        if context.mutexOverheadMs.p50 >= 200 || totalReloads >= 2 {
            let est = max(context.mutexOverheadMs.p50, 250.0)
            opps.append(QuantifiedTuningOpportunity(
                id: "disable_context_llm_mutex",
                title: "Eliminate Window Context LLM mutex / reload overhead",
                estimatedSavingsMsPerTurn: cleanDouble(est),
                affectedTurnRatio: 0.5,
                weightedImpactMs: cleanDouble(est * 0.5),
                action: "Toggle off Window Context LLM in the menu bar to keep zero-RAM vocabulary priming and prevent repeated LLM reloads."
            ))
        }

        return opps.sorted { $0.weightedImpactMs > $1.weightedImpactMs }
    }

    // MARK: - Cross-Machine Comparison

    public static func compare(
        baseline: SkydivePerformanceReport,
        target: SkydivePerformanceReport
    ) -> SkydivePerformanceComparison {
        let baseHW = baseline.hardware
        let targHW = target.hardware
        let baseSpecs = baseline.hardwareRoofline ?? baseHW?.rooflineSpecs ?? .unknown
        let targSpecs = target.hardwareRoofline ?? targHW?.rooflineSpecs ?? .unknown

        let baseChip = baseHW?.chipName ?? "Baseline"
        let targChip = targHW?.chipName ?? "Target"

        let hardwareRows: [ComparisonMetricRow] = [
            ComparisonMetricRow(metric: "Unified Memory", unit: "GB", baselineValue: baseHW?.physicalMemoryGB ?? 0, targetValue: targHW?.physicalMemoryGB ?? 0),
            ComparisonMetricRow(metric: "Memory BW Ceiling", unit: "GB/s", baselineValue: baseSpecs.theoreticalMemoryBandwidthGBs, targetValue: targSpecs.theoreticalMemoryBandwidthGBs),
            ComparisonMetricRow(metric: "GPU Cores", unit: "cores", baselineValue: Double(baseSpecs.estimatedGPUCoreCount ?? 0), targetValue: Double(targSpecs.estimatedGPUCoreCount ?? 0)),
            ComparisonMetricRow(metric: "ANE Ceiling", unit: "TOPS", baselineValue: baseSpecs.theoreticalANETops, targetValue: targSpecs.theoreticalANETops),
        ]

        let bm = baseline.minedMetrics.roofline
        let tm = target.minedMetrics.roofline
        let rooflineRows: [ComparisonMetricRow] = [
            ComparisonMetricRow(metric: "Whisper Enc BW (p50)", unit: "GB/s", baselineValue: bm.whisperEncoderBWGBs.p50, targetValue: tm.whisperEncoderBWGBs.p50),
            ComparisonMetricRow(metric: "Whisper Enc BW Util", unit: "%", baselineValue: bm.whisperEncoderBWUtilizationPct, targetValue: tm.whisperEncoderBWUtilizationPct),
            ComparisonMetricRow(metric: "Whisper Dec BW (p50)", unit: "GB/s", baselineValue: bm.whisperDecoderBWGBs.p50, targetValue: tm.whisperDecoderBWGBs.p50),
            ComparisonMetricRow(metric: "Whisper Dec BW Util", unit: "%", baselineValue: bm.whisperDecoderBWUtilizationPct, targetValue: tm.whisperDecoderBWUtilizationPct),
            ComparisonMetricRow(metric: "Whisper Audio RTFx (p50)", unit: "x", baselineValue: bm.whisperAudioRTFx.p50, targetValue: tm.whisperAudioRTFx.p50),
            ComparisonMetricRow(metric: "LLM Eff BW (p50)", unit: "GB/s", baselineValue: bm.llmEffectiveBWGBs.p50, targetValue: tm.llmEffectiveBWGBs.p50),
            ComparisonMetricRow(metric: "LLM BW Util", unit: "%", baselineValue: bm.llmBWUtilizationPct, targetValue: tm.llmBWUtilizationPct),
            ComparisonMetricRow(metric: "Pre-Encode Hit Rate", unit: "%", baselineValue: baseline.sttSummary.preEncodeHitRate * 100.0, targetValue: target.sttSummary.preEncodeHitRate * 100.0),
            ComparisonMetricRow(metric: "Peak Swap Used", unit: "MB", baselineValue: baseline.pressureSummary.peakSwapUsedMB, targetValue: target.pressureSummary.peakSwapUsedMB),
        ]

        let latencyRows: [ComparisonMetricRow] = [
            ComparisonMetricRow(metric: "Perceived Total (p50)", unit: "ms", baselineValue: baseline.turnSummary.perceivedTotalMs.p50, targetValue: target.turnSummary.perceivedTotalMs.p50),
            ComparisonMetricRow(metric: "Post-VAD E2E (p50)", unit: "ms", baselineValue: baseline.turnSummary.endToEndPostVadMs.p50, targetValue: target.turnSummary.endToEndPostVadMs.p50),
            ComparisonMetricRow(metric: "STT Wall (p50)", unit: "ms", baselineValue: baseline.sttSummary.sttWallMs.p50, targetValue: target.sttSummary.sttWallMs.p50),
            ComparisonMetricRow(metric: "Hangover Wait (p50)", unit: "ms", baselineValue: baseline.sttSummary.hangoverWaitMs.p50, targetValue: target.sttSummary.hangoverWaitMs.p50),
            ComparisonMetricRow(metric: "Fallback Pre-Encode (p50)", unit: "ms", baselineValue: baseline.sttSummary.fallbackPreEncodeMs.p50, targetValue: target.sttSummary.fallbackPreEncodeMs.p50),
            ComparisonMetricRow(metric: "Fallback Draft (p50)", unit: "ms", baselineValue: baseline.sttSummary.fallbackDraftMs.p50, targetValue: target.sttSummary.fallbackDraftMs.p50),
            ComparisonMetricRow(metric: "Encoder Total (p50)", unit: "ms", baselineValue: baseline.sttSummary.encoderTotalMs.p50, targetValue: target.sttSummary.encoderTotalMs.p50),
            ComparisonMetricRow(metric: "Decode Loop (p50)", unit: "ms", baselineValue: baseline.sttSummary.decodeLoopMs.p50, targetValue: target.sttSummary.decodeLoopMs.p50),
            ComparisonMetricRow(metric: "ms / Verify Call (p50)", unit: "ms", baselineValue: baseline.sttSummary.msPerVerifyCall.p50, targetValue: target.sttSummary.msPerVerifyCall.p50),
            ComparisonMetricRow(metric: "Cursor Inspect (p50)", unit: "ms", baselineValue: baseline.turnSummary.cursorInspectMs.p50, targetValue: target.turnSummary.cursorInspectMs.p50),
            ComparisonMetricRow(metric: "Actuator Paste (p50)", unit: "ms", baselineValue: baseline.turnSummary.actuatorMs.p50, targetValue: target.turnSummary.actuatorMs.p50),
        ]

        let e2eRow = latencyRows[1]
        let sttRow = latencyRows[2]
        let headline: String
        if e2eRow.ratio > 0 {
            headline = String(
                format: "%@ vs %@: Post-VAD E2E p50 %.0f ms vs %.0f ms (%.2fx), STT Wall %.2fx (regime: %@ vs %@).",
                targChip, baseChip, e2eRow.targetValue, e2eRow.baselineValue, e2eRow.ratio,
                sttRow.ratio > 0 ? sttRow.ratio : 0,
                tm.bottleneckRegime, bm.bottleneckRegime
            )
        } else if sttRow.ratio > 0 {
            headline = String(
                format: "%@ vs %@: STT Wall p50 %.0f ms vs %.0f ms (%.2fx) (regime: %@ vs %@).",
                targChip, baseChip, sttRow.targetValue, sttRow.baselineValue, sttRow.ratio,
                tm.bottleneckRegime, bm.bottleneckRegime
            )
        } else {
            headline = "\(targChip) vs \(baseChip): insufficient paired latency samples."
        }

        return SkydivePerformanceComparison(
            baselineChip: baseChip,
            targetChip: targChip,
            baselineMemoryGB: baseHW?.physicalMemoryGB ?? 0,
            targetMemoryGB: targHW?.physicalMemoryGB ?? 0,
            hardwareRows: hardwareRows,
            rooflineRows: rooflineRows,
            latencyRows: latencyRows,
            headlineSummary: headline
        )
    }

    public static func renderComparisonMarkdown(_ comparison: SkydivePerformanceComparison) -> String {
        var lines: [String] = []
        lines.append("# Skydive Performance Comparison")
        lines.append("")
        lines.append("- **Baseline:** \(comparison.baselineChip) (\(String(format: "%.1f", comparison.baselineMemoryGB)) GB)")
        lines.append("- **Target:** \(comparison.targetChip) (\(String(format: "%.1f", comparison.targetMemoryGB)) GB)")
        lines.append("- **Summary:** \(comparison.headlineSummary)")

        func appendTable(title: String, rows: [ComparisonMetricRow]) {
            lines.append("")
            lines.append("## \(title)")
            lines.append("| Metric | Unit | Baseline | Target | Delta | Target/Base |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
            for r in rows {
                let ratioStr = r.ratio > 0 ? String(format: "%.2fx", r.ratio) : "-"
                let deltaSign = r.delta > 0 ? "+" : ""
                lines.append(String(
                    format: "| %@ | %@ | %.1f | %.1f | %@%.1f | %@ |",
                    r.metric, r.unit, r.baselineValue, r.targetValue, deltaSign, r.delta, ratioStr
                ))
            }
        }

        appendTable(title: "Hardware Roofline", rows: comparison.hardwareRows)
        appendTable(title: "Bandwidth & Efficiency", rows: comparison.rooflineRows)
        appendTable(title: "Latency Breakdown", rows: comparison.latencyRows)
        lines.append("")
        return lines.joined(separator: "\n")
    }

    private static func cleanDouble(_ v: Double) -> Double {
        guard v.isFinite else { return 0 }
        return (v * 100.0).rounded() / 100.0
    }

    private static func cleanPct(_ v: Double) -> Double {
        guard v.isFinite else { return 0 }
        return (v * 10.0).rounded() / 10.0
    }
}
