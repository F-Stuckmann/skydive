import Darwin
import Foundation

/// All five model modalities supported by Skydive's evaluation and fine-tuning pipeline.
public enum FineTuneModality: String, Codable, Sendable, CaseIterable, Hashable {
    case vision = "vision"
    case voice = "voice"
    case speech = "speech"
    case transcription = "transcription"
    case llmControl = "llm_control"

    public var displayName: String {
        switch self {
        case .vision: return "Vision (Window VLM Grounding)"
        case .voice: return "Voice (TTS Prosody & Pronunciation)"
        case .speech: return "Speech (Cleanup & Spoken Reader)"
        case .transcription: return "Transcription (Whisper ASR)"
        case .llmControl: return "LLM Control (Intent & Session Router)"
        }
    }

    public var benchmarkFileName: String {
        switch self {
        case .vision: return "vision_grounding_eval.jsonl"
        case .voice: return "voice_tts_eval.jsonl"
        case .speech: return "speech_refinement_eval.jsonl"
        case .transcription: return "transcription_eval.jsonl"
        case .llmControl: return "control_decision_eval.jsonl"
        }
    }
}

/// Memory footprint policy because Skydive shares Unified Memory with Xcode, Antigravity,
/// Codex/Claude sessions, Docker, and browsers on the developer's Mac.
public enum MemoryFootprintProfile: String, Codable, Sendable, CaseIterable {
    /// Default shared-machine profile: targets ~2.0 GB combined resident RAM across all 5 modalities
    /// by sharing a single 1.7B 4-bit LoRA backbone for Speech + LLM Control, lazy-loading a
    /// 500M VLM on demand, and running 4-bit Whisper Turbo + AVSpeech/Kokoro-82M.
    case compact = "compact"

    /// Dedicated-workstation profile: permits 7B–8B local LLMs and 3B–7B VLMs (~6–8 GB RAM).
    case standard = "standard"

    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> MemoryFootprintProfile {
        if let raw = env["SKYDIVE_MEMORY_PROFILE"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           let parsed = MemoryFootprintProfile(rawValue: raw)
        {
            return parsed
        }
        return .compact
    }

    public var maxScreenshotWidth: Int {
        self == .compact ? 960 : 1440
    }

    public var maxScreenshotHeight: Int {
        self == .compact ? 600 : 900
    }
}

public struct ModalityModelRecommendation: Codable, Sendable, Equatable {
    public let modality: FineTuneModality
    public let recommendedModelID: String
    public let estimatedMemoryMB: Int
    public let residencyPolicy: String
    public let notes: String

    public init(
        modality: FineTuneModality,
        recommendedModelID: String,
        estimatedMemoryMB: Int,
        residencyPolicy: String,
        notes: String
    ) {
        self.modality = modality
        self.recommendedModelID = recommendedModelID
        self.estimatedMemoryMB = estimatedMemoryMB
        self.residencyPolicy = residencyPolicy
        self.notes = notes
    }
}

/// Canonical accelerator execution modes for Skydive's single `Qwen3-1.7B-Skydive` backbone.
public enum ExecutionAcceleratorMode: String, Codable, Sendable, CaseIterable, Equatable {
    /// Single canonical Metal GPU path (MLX / Native Metal fused FP16 prefill + single-encoder quantized decode).
    case gpu = "gpu"
    /// Single canonical Apple Neural Engine path (`ane.cpp` / `_ANEInMemoryModel` W8A8 INT8 & FP16, 0 MB GPU VRAM).
    case ane = "ane"
    /// Concurrent Hybrid GPU + ANE pipeline splitting `Qwen3-1.7B-Skydive` layers simultaneously across Metal GPU and ANE.
    case hybridGPUAndANE = "hybrid_gpu_ane"

    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> ExecutionAcceleratorMode {
        if let raw = env["SKYDIVE_ACCELERATOR"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           let parsed = ExecutionAcceleratorMode(rawValue: raw)
        {
            return parsed
        }
        if env["SKYDIVE_PREFER_ANE"] == "1" || env["SKYDIVE_PREFER_ANE"]?.lowercased() == "true" {
            return .ane
        }
        return .gpu
    }
}

/// Machine-readable roofline measurement for a single execution mode (GPU Compute, GPU Bandwidth, ANE, or Hybrid).
public struct RooflineModeMeasurement: Codable, Sendable, Equatable {
    public let mode: String
    public let metricName: String
    public let measuredValue: Double
    public let ceilingValue: Double
    public let utilizationRatio: Double
    public let cosineSimilarity: Double?

    public init(
        mode: String,
        metricName: String,
        measuredValue: Double,
        ceilingValue: Double,
        utilizationRatio: Double,
        cosineSimilarity: Double? = nil
    ) {
        self.mode = mode
        self.metricName = metricName
        self.measuredValue = measuredValue
        self.ceilingValue = ceilingValue
        self.utilizationRatio = utilizationRatio
        self.cosineSimilarity = cosineSimilarity
    }
}

/// Deterministic CI/Verification gate asserting >=95% roofline utilization across GPU, ANE, and Hybrid GPU+ANE.
public struct RooflineGateEvaluator: Sendable {
    public let minUtilizationRatio: Double
    public let minCosineSimilarity: Double

    public init(minUtilizationRatio: Double = 0.95, minCosineSimilarity: Double = 0.99) {
        self.minUtilizationRatio = minUtilizationRatio
        self.minCosineSimilarity = minCosineSimilarity
    }

    public struct Verdict: Codable, Sendable, Equatable {
        public let passed: Bool
        public let failures: [String]
    }

    public func evaluate(measurements: [RooflineModeMeasurement]) -> Verdict {
        guard !measurements.isEmpty else {
            return Verdict(passed: false, failures: ["No roofline measurements provided."])
        }
        var failures: [String] = []
        for m in measurements {
            if m.ceilingValue <= 0 || m.measuredValue <= 0 {
                failures.append("\(m.mode): invalid non-positive ceiling/measured value.")
                continue
            }
            let recomputed = m.measuredValue / m.ceilingValue
            let effective = min(m.utilizationRatio, recomputed)
            if effective < minUtilizationRatio {
                failures.append(
                    String(
                        format: "%@ (%@) utilization %.1f%% < required %.1f%% (%.2f / %.2f)",
                        m.mode, m.metricName, effective * 100.0, minUtilizationRatio * 100.0, m.measuredValue, m.ceilingValue
                    )
                )
            }
            if let cos = m.cosineSimilarity, cos < minCosineSimilarity {
                failures.append(
                    String(format: "%@ numerical cosine similarity %.4f < %.4f", m.mode, cos, minCosineSimilarity)
                )
            }
        }
        return Verdict(passed: failures.isEmpty, failures: failures)
    }
}

/// Canonical catalog of small-footprint local models across all 5 Skydive modalities.
/// Standardized around ONE canonical LLM backbone (`Qwen3-1.7B-Skydive`) across GPU, ANE, and Hybrid GPU+ANE.
public enum SmallFootprintModelCatalog {
    public static let canonicalBackboneID = "Qwen3-1.7B-Skydive"

    public static func recommendations(for profile: MemoryFootprintProfile) -> [ModalityModelRecommendation] {
        switch profile {
        case .compact:
            return [
                ModalityModelRecommendation(
                    modality: .llmControl,
                    recommendedModelID: "Qwen3-1.7B-Skydive (GPU 4-bit Folded / ANE W8A8)",
                    estimatedMemoryMB: 1050,
                    residencyPolicy: "resident single backbone (GPU Metal / ANE h16 / Hybrid)",
                    notes: "Single calibrated backbone replacing llama3: 72.5% GPU 4-bit (56.8 ms TTFT) / 78.3% ANE (0 MB GPU VRAM)."
                ),
                ModalityModelRecommendation(
                    modality: .speech,
                    recommendedModelID: "Qwen3-1.7B-Skydive (Folded In-Place — 0 MB Adapter Delta)",
                    estimatedMemoryMB: 0,
                    residencyPolicy: "folded in-place into shared Qwen3-1.7B-Skydive weights",
                    notes: "Streaming-folded in 207 ms with zero BF16 master weights and zero LoRA runtime overhead."
                ),
                ModalityModelRecommendation(
                    modality: .transcription,
                    recommendedModelID: "Parakeet-TDT-0.6B-v3 / whisper-large-v3-turbo-q4",
                    estimatedMemoryMB: 480,
                    residencyPolicy: "resident on Metal/ANE",
                    notes: "CoreAudio hardware AEC + Silero VAD v6.2 (CPU) / HysteresisVAD + developer initial_prompt biasing."
                ),
                ModalityModelRecommendation(
                    modality: .vision,
                    recommendedModelID: "AXTree + ANE Vision.framework OCR + Lazy SmolVLM2-500M SoM",
                    estimatedMemoryMB: 420,
                    residencyPolicy: "0 MB for Tier 1/2 (~95% GUI); lazy-loaded 420 MB VLM only on Tier 3 visual queries",
                    notes: "3-tier GUI grounding: native AXUIElement -> ANE VNRecognizeTextRequest -> Set-of-Marks VLM."
                ),
                ModalityModelRecommendation(
                    modality: .voice,
                    recommendedModelID: "Supertonic 3 TTS (Pure ANE · 0% GPU)",
                    estimatedMemoryMB: 220,
                    residencyPolicy: "lazy-loaded on speak (~197 MB disk, 0% GPU)",
                    notes: "Native in-process 8-step unrolled CoreML V2 flow-matching TTS (~207x RTFx) with instant barge-in."
                ),
            ]

        case .standard:
            return [
                ModalityModelRecommendation(
                    modality: .llmControl,
                    recommendedModelID: "Qwen3-1.7B-Skydive-Fused (Hybrid GPU FP16 + ANE W8A8)",
                    estimatedMemoryMB: 2150,
                    residencyPolicy: "resident hybrid GPU + ANE pipeline (>=95% combined 50.21 TOPS)",
                    notes: "Splits Qwen3-1.7B-Skydive concurrently across Metal GPU FP16 and ANE h16 INT8 W8A8."
                ),
                ModalityModelRecommendation(
                    modality: .speech,
                    recommendedModelID: "Qwen3-1.7B-Skydive-Fused (Shared Backbone)",
                    estimatedMemoryMB: 0,
                    residencyPolicy: "shared weights for SpeechRefinementOutput & ReadingSynthesisOutput",
                    notes: "Zero extra parameter RAM; 0.918 held-out Token F1."
                ),
                ModalityModelRecommendation(
                    modality: .transcription,
                    recommendedModelID: "mlx-community/whisper-large-v3-turbo",
                    estimatedMemoryMB: 1550,
                    residencyPolicy: "resident on Metal",
                    notes: "Full FP16 Whisper Large v3 Turbo."
                ),
                ModalityModelRecommendation(
                    modality: .vision,
                    recommendedModelID: "AXTree + ANE Vision OCR + Qwen2.5-VL-3B-4bit (SoM)",
                    estimatedMemoryMB: 1850,
                    residencyPolicy: "lazy-loaded on Tier 3 Set-of-Marks escalation",
                    notes: "High-detail visual affordance grounding over annotated frames."
                ),
                ModalityModelRecommendation(
                    modality: .voice,
                    recommendedModelID: "Supertonic 3 TTS (Pure ANE · 0% GPU)",
                    estimatedMemoryMB: 220,
                    residencyPolicy: "lazy-loaded on speak (~197 MB disk, 0% GPU)",
                    notes: "Native in-process 8-step unrolled CoreML V2 flow-matching TTS (~207x RTFx) with instant barge-in."
                ),
            ]
        }
    }

    public static func totalEstimatedMemoryMB(for profile: MemoryFootprintProfile) -> Int {
        recommendations(for: profile).reduce(0) { $0 + $1.estimatedMemoryMB }
    }
}

// MARK: - Canonical Shared Preferences & Pressure-Aware Memory Policy

/// Shared preferences store accessible from both `Skydive.app` and the `skydive` CLI.
/// Avoids the Apple trap where `UserDefaults(suiteName:)` returns `nil` when passed
/// the current app's own bundle identifier.
public enum SkydivePreferences {
    public static let suiteName = "com.skydive.macos"

    public static func sharedStore() -> UserDefaults {
        if Bundle.main.bundleIdentifier == suiteName {
            return .standard
        }
        return UserDefaults(suiteName: suiteName) ?? .standard
    }
}

/// System memory pressure levels reported by macOS `DispatchSourceMemoryPressure`.
public enum SkydiveMemoryPressureLevel: String, Codable, Sendable, Equatable, Comparable {
    case normal = "normal"
    case warning = "warning"
    case critical = "critical"

    private var severityRank: Int {
        switch self {
        case .normal: return 0
        case .warning: return 1
        case .critical: return 2
        }
    }

    public static func < (lhs: SkydiveMemoryPressureLevel, rhs: SkydiveMemoryPressureLevel) -> Bool {
        lhs.severityRank < rhs.severityRank
    }

    public var displayName: String {
        switch self {
        case .normal: return "Normal"
        case .warning: return "Pressure: Warning"
        case .critical: return "Pressure: Critical"
        }
    }
}

/// Testable abstraction over macOS system memory-pressure notifications.
public protocol MemoryPressureObserving: Sendable {
    func start(onChange: @escaping @Sendable (SkydiveMemoryPressureLevel) -> Void)
    func stop()
}

/// Live `DispatchSourceMemoryPressure` observer mapping kernel pressure events onto
/// `SkydiveMemoryPressureLevel`. Safe to call `start()`/`stop()` idempotently from any thread.
public final class DispatchMemoryPressureMonitor: MemoryPressureObserving, @unchecked Sendable {
    private let lock = NSLock()
    private var source: DispatchSourceMemoryPressure?
    private var isRunning = false

    public init() {}

    public func start(onChange: @escaping @Sendable (SkydiveMemoryPressureLevel) -> Void) {
        lock.lock()
        guard !isRunning else {
            lock.unlock()
            return
        }
        let pressureSource = DispatchSource.makeMemoryPressureSource(
            eventMask: [.normal, .warning, .critical],
            queue: .global(qos: .utility)
        )
        pressureSource.setEventHandler { [weak pressureSource] in
            guard let flags = pressureSource?.data else { return }
            let level: SkydiveMemoryPressureLevel
            if flags.contains(.critical) {
                level = .critical
            } else if flags.contains(.warning) {
                level = .warning
            } else {
                level = .normal
            }
            onChange(level)
        }
        source = pressureSource
        isRunning = true
        lock.unlock()
        pressureSource.resume()
    }

    public func stop() {
        lock.lock()
        let activeSource = source
        source = nil
        isRunning = false
        lock.unlock()
        activeSource?.cancel()
    }

    deinit {
        stop()
    }
}

/// Breakdown entry for a single subsystem in Skydive's total system RAM budget.
public struct SystemMemoryComponentBudget: Codable, Sendable, Equatable {
    public let name: String
    public let activeMB: Int
    public let idleMB: Int
    public let notes: String

    public init(name: String, activeMB: Int, idleMB: Int, notes: String) {
        self.name = name
        self.activeMB = activeMB
        self.idleMB = idleMB
        self.notes = notes
    }
}

/// Complete system RAM budget breakdown across app, STT, TTS, LLM, and caches.
public struct SystemMemoryBudgetBreakdown: Codable, Sendable, Equatable {
    public let policyLabel: String
    public let hardBudgetMB: Int
    public let components: [SystemMemoryComponentBudget]
    public let peakConcurrentMB: Int
    public let idleMB: Int
    public let fitsWithinHardBudget: Bool

    public init(
        policyLabel: String = "Auto",
        hardBudgetMB: Int,
        components: [SystemMemoryComponentBudget]
    ) {
        self.policyLabel = policyLabel
        self.hardBudgetMB = hardBudgetMB
        self.components = components
        self.peakConcurrentMB = components.reduce(0) { $0 + $1.activeMB }
        self.idleMB = components.reduce(0) { $0 + $1.idleMB }
        self.fitsWithinHardBudget = self.peakConcurrentMB <= hardBudgetMB
    }
}

/// Unified default memory policy baked directly into Skydive:
/// - single shared Qwen3-1.7B-4bit Metal+ANE child process (shared between Refiner & Context Summarizer)
/// - zero-copy file-backed `--low-memory` mmap for `embed_fp16` (-593 MB dirty RAM)
/// - automatic idle unload for Qwen3 Metal LLM (90 s default) and Supertonic 3 Pure-ANE TTS (120 s default)
/// - lazy-loaded TTS (no launch prewarm)
/// - Window Context LLM deferred during active dictation
/// - automatic eviction of idle LLM/TTS (on `.warning`) and idle STT (on `.critical`) under macOS memory pressure
public struct SkydiveMemoryPolicy: Codable, Sendable, Equatable {
    public static let defaultSoftTargetBudgetMB: Int = 2560
    public static let defaultMetalIdleUnloadSeconds: TimeInterval = 90.0
    public static let defaultTTSIdleUnloadSeconds: TimeInterval = 120.0
    public static let legacyLowMemMetalIdleUnloadSeconds: TimeInterval = 30.0
    public static let legacyLowMemTTSIdleUnloadSeconds: TimeInterval = 45.0

    public let softTargetBudgetMB: Int
    public let shareSingleLLMProcessForContext: Bool
    public let useZeroCopyMmapEmbeddings: Bool
    public let preferQ4MetalWeights: Bool
    public let preferredMetalDraftMode: MetalDecodeDraftMode
    public let metalIdleUnloadSeconds: TimeInterval?
    public let ttsIdleUnloadSeconds: TimeInterval?
    public let prewarmTTSOnLaunch: Bool
    public let pauseContextLLMWhileListening: Bool
    public let maxCachedSummaryWindows: Int
    public let maxCuratorEnsembleModels: Int
    public let audioRingBufferMaxSeconds: Double
    public let audioRingBufferMaxQueuedUtterances: Int
    public let memoryFootprintProfile: MemoryFootprintProfile

    public init(
        softTargetBudgetMB: Int = SkydiveMemoryPolicy.defaultSoftTargetBudgetMB,
        shareSingleLLMProcessForContext: Bool = true,
        useZeroCopyMmapEmbeddings: Bool = true,
        preferQ4MetalWeights: Bool = true,
        preferredMetalDraftMode: MetalDecodeDraftMode = .hybridANEOverlapped,
        metalIdleUnloadSeconds: TimeInterval? = SkydiveMemoryPolicy.defaultMetalIdleUnloadSeconds,
        ttsIdleUnloadSeconds: TimeInterval? = SkydiveMemoryPolicy.defaultTTSIdleUnloadSeconds,
        prewarmTTSOnLaunch: Bool = false,
        pauseContextLLMWhileListening: Bool = true,
        maxCachedSummaryWindows: Int = 12,
        maxCuratorEnsembleModels: Int = 2,
        audioRingBufferMaxSeconds: Double = 60.0,
        audioRingBufferMaxQueuedUtterances: Int = 8,
        memoryFootprintProfile: MemoryFootprintProfile = .compact
    ) {
        self.softTargetBudgetMB = max(1, softTargetBudgetMB)
        self.shareSingleLLMProcessForContext = shareSingleLLMProcessForContext
        self.useZeroCopyMmapEmbeddings = useZeroCopyMmapEmbeddings
        self.preferQ4MetalWeights = preferQ4MetalWeights
        self.preferredMetalDraftMode = preferredMetalDraftMode
        self.metalIdleUnloadSeconds = metalIdleUnloadSeconds.map { max(0.05, $0) }
        self.ttsIdleUnloadSeconds = ttsIdleUnloadSeconds.map { max(0.05, $0) }
        self.prewarmTTSOnLaunch = prewarmTTSOnLaunch
        self.pauseContextLLMWhileListening = pauseContextLLMWhileListening
        self.maxCachedSummaryWindows = max(1, maxCachedSummaryWindows)
        self.maxCuratorEnsembleModels = max(1, maxCuratorEnsembleModels)
        self.audioRingBufferMaxSeconds = max(1.0, audioRingBufferMaxSeconds)
        self.audioRingBufferMaxQueuedUtterances = max(1, audioRingBufferMaxQueuedUtterances)
        self.memoryFootprintProfile = memoryFootprintProfile
    }

    public static let `default` = SkydiveMemoryPolicy()

    public var softTargetBudgetBytes: UInt64 {
        UInt64(max(1, softTargetBudgetMB)) * 1024 * 1024
    }

    public static func resolve(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> SkydiveMemoryPolicy {
        let isLegacyLowMem: Bool = {
            guard let raw = environment["SKYDIVE_LOW_MEMORY"]?
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased(),
                !raw.isEmpty
            else {
                return false
            }
            switch raw {
            case "1", "true", "yes", "on", "low", "low_memory", "low_memory_4gb", "4gb":
                return true
            default:
                return false
            }
        }()

        let defaultLLMIdle = isLegacyLowMem ? legacyLowMemMetalIdleUnloadSeconds : defaultMetalIdleUnloadSeconds
        let defaultTTSIdle = isLegacyLowMem ? legacyLowMemTTSIdleUnloadSeconds : defaultTTSIdleUnloadSeconds

        let llmIdle = parseIdleUnloadSeconds(
            environment["SKYDIVE_LLM_IDLE_UNLOAD_SECONDS"],
            defaultSeconds: defaultLLMIdle
        )
        let ttsIdle = parseIdleUnloadSeconds(
            environment["SKYDIVE_TTS_IDLE_UNLOAD_SECONDS"],
            defaultSeconds: defaultTTSIdle
        )

        return SkydiveMemoryPolicy(
            metalIdleUnloadSeconds: llmIdle,
            ttsIdleUnloadSeconds: ttsIdle,
            memoryFootprintProfile: MemoryFootprintProfile.fromEnvironment(environment)
        )
    }

    private static func parseIdleUnloadSeconds(
        _ raw: String?,
        defaultSeconds: TimeInterval
    ) -> TimeInterval? {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines),
              !trimmed.isEmpty,
              let parsed = Double(trimmed),
              parsed.isFinite
        else {
            return defaultSeconds
        }
        if parsed == 0 {
            return nil
        }
        if parsed < 0 {
            return defaultSeconds
        }
        return max(0.05, parsed)
    }

    public var budgetBreakdown: SystemMemoryBudgetBreakdown {
        let llmIdleNote: String = metalIdleUnloadSeconds
            .map { String(format: "auto-unloads after %.0f s idle", $0) }
            ?? "idle auto-unload disabled"
        let ttsIdleNote: String = ttsIdleUnloadSeconds
            .map { String(format: "auto-unloads after %.0f s idle", $0) }
            ?? "idle auto-unload disabled"
        return SystemMemoryBudgetBreakdown(
            policyLabel: "Auto (Pressure-Aware)",
            hardBudgetMB: softTargetBudgetMB,
            components: [
                SystemMemoryComponentBudget(
                    name: "Cohere Transcribe 2 Nano Pure-ANE (B=4 AC Ctx)",
                    activeMB: 717,
                    idleMB: 571,
                    notes: "Pure ANE (0% GPU) + Aho-Corasick context biasing + EN+DE+12 auto-LID; evicts under critical memory pressure"
                ),
                SystemMemoryComponentBudget(
                    name: "Qwen3-1.7B-4bit (Shared Q4 Metal+ANE, --low-memory mmap)",
                    activeMB: 1310,
                    idleMB: 0,
                    notes: "Single shared child process with file-backed embed_fp16 mmap (-593 MB dirty RAM); \(llmIdleNote)"
                ),
                SystemMemoryComponentBudget(
                    name: "Supertonic 3 TTS (Pure ANE · 0% GPU)",
                    activeMB: 220,
                    idleMB: 0,
                    notes: "Lazy-loaded on first speak (~197 MB disk, 207x RTFx); \(ttsIdleNote)"
                ),
                SystemMemoryComponentBudget(
                    name: "SkydiveApp + CoreAudio + Silero VAD + Vision OCR + Ring Buffer",
                    activeMB: 280,
                    idleMB: 280,
                    notes: "Silero VAD v6.2 (~2 MB CPU · 0% ANE/GPU), 60 s / 8 utterance ring buffer, \(maxCachedSummaryWindows) cached context windows"
                ),
            ]
        )
    }
}

/// Live physical memory footprint snapshot spanning the host process and managed child processes.
public struct SkydiveMemoryUsageSnapshot: Codable, Sendable, Equatable {
    public let appPhysFootprintBytes: UInt64
    public let childProcessPhysFootprintBytes: UInt64
    public let childProcessIDs: [Int32]
    public let budgetMB: Int
    public let pressureLevel: SkydiveMemoryPressureLevel
    public let measuredAt: Date

    public init(
        appPhysFootprintBytes: UInt64,
        childProcessPhysFootprintBytes: UInt64,
        childProcessIDs: [Int32],
        budgetMB: Int = SkydiveMemoryPolicy.defaultSoftTargetBudgetMB,
        pressureLevel: SkydiveMemoryPressureLevel = .normal,
        measuredAt: Date = Date()
    ) {
        self.appPhysFootprintBytes = appPhysFootprintBytes
        self.childProcessPhysFootprintBytes = childProcessPhysFootprintBytes
        self.childProcessIDs = childProcessIDs
        self.budgetMB = max(1, budgetMB)
        self.pressureLevel = pressureLevel
        self.measuredAt = measuredAt
    }

    public var totalPhysFootprintBytes: UInt64 {
        appPhysFootprintBytes &+ childProcessPhysFootprintBytes
    }

    public var appMB: Double {
        Double(appPhysFootprintBytes) / (1024.0 * 1024.0)
    }

    public var childMB: Double {
        Double(childProcessPhysFootprintBytes) / (1024.0 * 1024.0)
    }

    public var totalMB: Double {
        Double(totalPhysFootprintBytes) / (1024.0 * 1024.0)
    }

    public var isWithinBudget: Bool {
        totalPhysFootprintBytes <= UInt64(max(1, budgetMB)) * 1024 * 1024
    }

    public var formattedSummary: String {
        let totalGB = totalMB / 1024.0
        return String(format: "%.2f GB", totalGB)
    }
}

/// Cross-process physical memory footprint reader using Darwin `task_info` and `proc_pid_rusage`.
public enum SkydiveProcessMemoryMonitor {
    public static func currentProcessPhysicalFootprintBytes() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<integer_t>.stride)
        let kr: kern_return_t = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return 0 }
        return info.phys_footprint
    }

    public static func physicalFootprintBytes(forPID pid: Int32) -> UInt64 {
        guard pid > 0 else { return 0 }
        if pid == getpid() {
            return currentProcessPhysicalFootprintBytes()
        }
        var usage = rusage_info_v4()
        let rc: Int32 = withUnsafeMutablePointer(to: &usage) { ptr in
            ptr.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { rusagePtr in
                proc_pid_rusage(pid, RUSAGE_INFO_V4, rusagePtr)
            }
        }
        guard rc == 0 else { return 0 }
        return usage.ri_phys_footprint
    }

    public static func measureSystemFootprint(
        childPIDs: [Int32] = [],
        budgetMB: Int = SkydiveMemoryPolicy.defaultSoftTargetBudgetMB,
        pressureLevel: SkydiveMemoryPressureLevel = .normal
    ) -> SkydiveMemoryUsageSnapshot {
        let selfPID = getpid()
        var uniqueChildren: [Int32] = []
        var seen = Set<Int32>()
        for pid in childPIDs where pid > 0 && pid != selfPID {
            if seen.insert(pid).inserted {
                uniqueChildren.append(pid)
            }
        }
        let appBytes = currentProcessPhysicalFootprintBytes()
        let childBytes = uniqueChildren.reduce(UInt64(0)) { $0 &+ physicalFootprintBytes(forPID: $1) }
        return SkydiveMemoryUsageSnapshot(
            appPhysFootprintBytes: appBytes,
            childProcessPhysFootprintBytes: childBytes,
            childProcessIDs: uniqueChildren,
            budgetMB: budgetMB,
            pressureLevel: pressureLevel
        )
    }
}

// MARK: - Window Context LLM Preference

/// Persisted user preference controlling whether `WindowContextSummarizer` invokes the local
/// Qwen3 LLM on window focus changes (when disabled, zero-RAM custom vocabulary + heuristics are used).
public enum WindowContextLLMPreference {
    public static let userDefaultsKey = "skydive.windowContextLLMEnabled"

    public static func loadPersisted(
        from defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) -> Bool {
        guard defaults.object(forKey: userDefaultsKey) != nil else {
            return true
        }
        return defaults.bool(forKey: userDefaultsKey)
    }

    public static func persist(
        _ enabled: Bool,
        to defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) {
        defaults.set(enabled, forKey: userDefaultsKey)
    }

    public static func resolve(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        defaultEnabled: Bool = true
    ) -> Bool {
        if let raw = environment["SKYDIVE_WINDOW_CONTEXT_LLM"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(),
           !raw.isEmpty
        {
            switch raw {
            case "1", "true", "yes", "on":
                return true
            case "0", "false", "no", "off":
                return false
            default:
                break
            }
        }
        return defaultEnabled
    }

    public static func resolveCurrent(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) -> Bool {
        resolve(environment: environment, defaultEnabled: loadPersisted(from: defaults))
    }
}
