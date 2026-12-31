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

// MARK: - System-Wide 4 GB Low-Memory Budget Policy & Live Process Monitor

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

/// Complete system RAM budget breakdown across app, STT, LLM, and caches.
public struct SystemMemoryBudgetBreakdown: Codable, Sendable, Equatable {
    public let mode: SkydiveMemoryBudgetMode
    public let hardBudgetMB: Int
    public let components: [SystemMemoryComponentBudget]
    public let peakConcurrentMB: Int
    public let idleMB: Int
    public let fitsWithinHardBudget: Bool

    public init(
        mode: SkydiveMemoryBudgetMode,
        hardBudgetMB: Int,
        components: [SystemMemoryComponentBudget]
    ) {
        self.mode = mode
        self.hardBudgetMB = hardBudgetMB
        self.components = components
        self.peakConcurrentMB = components.reduce(0) { $0 + $1.activeMB }
        self.idleMB = components.reduce(0) { $0 + $1.idleMB }
        self.fitsWithinHardBudget = self.peakConcurrentMB <= hardBudgetMB
    }
}

/// System-wide RAM budget mode governing STT pairing, LLM process sharing, quantization,
/// idle auto-unload, cache limits, and default model downloads.
public enum SkydiveMemoryBudgetMode: String, Codable, Sendable, CaseIterable, Equatable {
    /// Full-performance workstation mode: speculative Whisper Large-v3 + Turbo V2 pair
    /// plus dedicated Metal+ANE LLM processes (~6.5–7.8 GB peak RAM).
    case fullPerformance = "full"

    /// Low-memory mode guaranteed <= 4,096 MB total system RAM (app + all child processes):
    /// single Whisper Large-v3 Turbo V2 ANE, ONE shared Q4 Metal LLM (`--no-ane`) with 45 s
    /// idle auto-unload, compact screenshots, and tightened caches/ring buffers.
    case lowMemory4GB = "low_memory_4gb"

    public static let userDefaultsKey = "skydive.lowMemoryModeEnabled"
    public static let preferencesSuiteName = "com.skydive.macos"
    public static let lowMemoryHardBudgetMB: Int = 4096
    public static let fullPerformanceBudgetMB: Int = 8192

    /// Shared preferences store accessible from both `Skydive.app` and the `skydive` CLI.
    /// Avoids the Apple trap where `UserDefaults(suiteName:)` returns `nil` when passed
    /// the current app's own bundle identifier.
    public static func sharedPreferencesStore() -> UserDefaults {
        if Bundle.main.bundleIdentifier == preferencesSuiteName {
            return .standard
        }
        return UserDefaults(suiteName: preferencesSuiteName) ?? .standard
    }

    public static func loadPersisted(
        from defaults: UserDefaults = sharedPreferencesStore()
    ) -> SkydiveMemoryBudgetMode {
        defaults.bool(forKey: userDefaultsKey) ? .lowMemory4GB : .fullPerformance
    }

    public static func persist(
        _ mode: SkydiveMemoryBudgetMode,
        to defaults: UserDefaults = sharedPreferencesStore()
    ) {
        defaults.set(mode.isLowMemory, forKey: userDefaultsKey)
    }

    public static func resolve(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        defaultMode: SkydiveMemoryBudgetMode = .fullPerformance
    ) -> SkydiveMemoryBudgetMode {
        if let rawLow = environment["SKYDIVE_LOW_MEMORY"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(),
           !rawLow.isEmpty
        {
            switch rawLow {
            case "1", "true", "yes", "on", "low", "low_memory", "low_memory_4gb", "4gb":
                return .lowMemory4GB
            case "0", "false", "no", "off", "full", "standard":
                return .fullPerformance
            default:
                break
            }
        }
        if let rawProfile = environment["SKYDIVE_MEMORY_PROFILE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(),
           !rawProfile.isEmpty
        {
            switch rawProfile {
            case "low", "low_memory", "low_memory_4gb", "4gb":
                return .lowMemory4GB
            default:
                break
            }
        }
        return defaultMode
    }

    public static func resolveCurrent(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        defaults: UserDefaults = sharedPreferencesStore()
    ) -> SkydiveMemoryBudgetMode {
        resolve(environment: environment, defaultMode: loadPersisted(from: defaults))
    }

    public var isLowMemory: Bool { self == .lowMemory4GB }

    public var displayName: String {
        switch self {
        case .fullPerformance: return "Full Performance"
        case .lowMemory4GB: return "Low Memory (≤ 4 GB)"
        }
    }

    public var shortTag: String {
        switch self {
        case .fullPerformance: return "Full"
        case .lowMemory4GB: return "≤4 GB"
        }
    }

    public var maxSystemRAMBudgetMB: Int {
        switch self {
        case .fullPerformance: return Self.fullPerformanceBudgetMB
        case .lowMemory4GB: return Self.lowMemoryHardBudgetMB
        }
    }

    public var maxSystemRAMBudgetBytes: UInt64 {
        UInt64(maxSystemRAMBudgetMB) * 1024 * 1024
    }

    public var memoryFootprintProfile: MemoryFootprintProfile {
        isLowMemory ? .compact : .fromEnvironment()
    }

    public var allowSpeculativeWhisperPair: Bool { !isLowMemory }
    public var shareSingleLLMProcessForContext: Bool { isLowMemory }
    public var forceQ4MetalWeights: Bool { isLowMemory }
    public var preferredMetalDraftMode: MetalDecodeDraftMode { isLowMemory ? .none : .hybridANEOverlapped }
    public var metalIdleUnloadSeconds: TimeInterval? { isLowMemory ? 45.0 : nil }
    public var maxCachedSummaryWindows: Int { isLowMemory ? 4 : 16 }
    public var maxCuratorEnsembleModels: Int { isLowMemory ? 1 : 2 }
    public var audioRingBufferMaxSeconds: Double { isLowMemory ? 30.0 : 60.0 }
    public var audioRingBufferMaxQueuedUtterances: Int { isLowMemory ? 3 : 8 }

    public func allocationPlan(for features: LowMemoryWorkloadFeatures) -> LowMemoryAllocationPlan {
        LowMemoryAllocationPlan.resolve(for: features)
    }

    public var budgetBreakdown: SystemMemoryBudgetBreakdown {
        switch self {
        case .lowMemory4GB:
            return SystemMemoryBudgetBreakdown(
                mode: self,
                hardBudgetMB: Self.lowMemoryHardBudgetMB,
                components: [
                    SystemMemoryComponentBudget(
                        name: "Cohere Transcribe 2 Nano Pure-ANE (B=4 AC Ctx)",
                        activeMB: 717,
                        idleMB: 571,
                        notes: "Pure ANE (0% GPU) + Aho-Corasick context biasing + EN+DE+12 auto-LID; ~530 MB disk"
                    ),
                    SystemMemoryComponentBudget(
                        name: "Qwen3-1.7B-4bit (Shared Q4 Metal, --no-ane --low-memory)",
                        activeMB: 1310,
                        idleMB: 0,
                        notes: "File-backed embed_fp16 mmap (-593 MB dirty RAM); unloads immediately after Context LLM run or 45 s idle"
                    ),
                    SystemMemoryComponentBudget(
                        name: "Supertonic 3 TTS (Pure ANE · 0% GPU)",
                        activeMB: 220,
                        idleMB: 0,
                        notes: "Native in-process CoreML V2 TTS (~197 MB disk, 207x RTFx); lazy-loaded on speak"
                    ),
                    SystemMemoryComponentBudget(
                        name: "SkydiveApp + CoreAudio + Silero VAD + Vision OCR + Ring Buffer",
                        activeMB: 280,
                        idleMB: 280,
                        notes: "Silero VAD v6.2 (~2 MB CPU · 0% ANE/GPU), 30 s / 3 utterance ring buffer, 4 cached context windows, 960x600 captures"
                    ),
                ]
            )
        case .fullPerformance:
            return SystemMemoryBudgetBreakdown(
                mode: self,
                hardBudgetMB: Self.fullPerformanceBudgetMB,
                components: [
                    SystemMemoryComponentBudget(
                        name: "Cohere Transcribe 2 Nano Pure-ANE (B=4 AC Ctx)",
                        activeMB: 717,
                        idleMB: 571,
                        notes: "Pure ANE (0% GPU) + Aho-Corasick context biasing + EN+DE+12 auto-LID; ~530 MB disk"
                    ),
                    SystemMemoryComponentBudget(
                        name: "Qwen3-1.7B Metal+ANE (Refiner + Context Summarizer)",
                        activeMB: 2560,
                        idleMB: 2560,
                        notes: "Persistent warm stdio LLM engines for instant latency"
                    ),
                    SystemMemoryComponentBudget(
                        name: "Supertonic 3 TTS (Pure ANE · 0% GPU)",
                        activeMB: 220,
                        idleMB: 0,
                        notes: "Native in-process CoreML V2 TTS (~197 MB disk, 207x RTFx); lazy-loaded on speak"
                    ),
                    SystemMemoryComponentBudget(
                        name: "SkydiveApp + CoreAudio + Silero VAD + Vision OCR + Ring Buffer",
                        activeMB: 300,
                        idleMB: 300,
                        notes: "Silero VAD v6.2 (~2 MB CPU · 0% ANE/GPU), 60 s / 8 utterance ring buffer, 16 cached context windows"
                    ),
                ]
            )
        }
    }
}

/// Live physical memory footprint snapshot spanning the host process and managed child processes.
public struct SkydiveMemoryUsageSnapshot: Codable, Sendable, Equatable {
    public let appPhysFootprintBytes: UInt64
    public let childProcessPhysFootprintBytes: UInt64
    public let childProcessIDs: [Int32]
    public let budgetMode: SkydiveMemoryBudgetMode
    public let measuredAt: Date

    public init(
        appPhysFootprintBytes: UInt64,
        childProcessPhysFootprintBytes: UInt64,
        childProcessIDs: [Int32],
        budgetMode: SkydiveMemoryBudgetMode,
        measuredAt: Date = Date()
    ) {
        self.appPhysFootprintBytes = appPhysFootprintBytes
        self.childProcessPhysFootprintBytes = childProcessPhysFootprintBytes
        self.childProcessIDs = childProcessIDs
        self.budgetMode = budgetMode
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

    public var budgetMB: Int {
        budgetMode.maxSystemRAMBudgetMB
    }

    public var isWithinBudget: Bool {
        totalPhysFootprintBytes <= budgetMode.maxSystemRAMBudgetBytes
    }

    public var formattedSummary: String {
        let totalGB = totalMB / 1024.0
        if budgetMode.isLowMemory {
            let budgetGB = Double(budgetMB) / 1024.0
            return String(format: "%.2f / %.1f GB", totalGB, budgetGB)
        }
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
        budgetMode: SkydiveMemoryBudgetMode = .fullPerformance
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
            budgetMode: budgetMode
        )
    }
}

// MARK: - Window Context LLM Preference & Dynamic 4 GB Allocation Plan

/// Persisted user preference controlling whether `WindowContextSummarizer` invokes the local
/// Qwen3 LLM on window focus changes (when disabled, zero-RAM custom vocabulary + heuristics are used).
public enum WindowContextLLMPreference {
    public static let userDefaultsKey = "skydive.windowContextLLMEnabled"

    public static func loadPersisted(
        from defaults: UserDefaults = SkydiveMemoryBudgetMode.sharedPreferencesStore()
    ) -> Bool {
        guard defaults.object(forKey: userDefaultsKey) != nil else {
            return true
        }
        return defaults.bool(forKey: userDefaultsKey)
    }

    public static func persist(
        _ enabled: Bool,
        to defaults: UserDefaults = SkydiveMemoryBudgetMode.sharedPreferencesStore()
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
        defaults: UserDefaults = SkydiveMemoryBudgetMode.sharedPreferencesStore()
    ) -> Bool {
        resolve(environment: environment, defaultEnabled: loadPersisted(from: defaults))
    }
}

/// Dynamic STT tier chosen by the 4 GB Low-Memory allocator for the current workload features.
public enum LowMemorySTTSelection: String, Codable, Sendable, Equatable {
    /// Cohere Transcribe 2 Nano Pure-ANE + Aho-Corasick Ctx (B=4) + Silero VAD (~717 MB peak RSS).
    case cohere2NanoANE = "cohere_2_nano_ane"
}

/// Workload feature flags driving the dynamic 4 GB RAM budget allocator.
public struct LowMemoryWorkloadFeatures: Codable, Sendable, Equatable {
    public let deliveryMode: DictationDeliveryMode
    public let speechRefinementEnabled: Bool
    public let windowContextLLMEnabled: Bool

    public init(
        deliveryMode: DictationDeliveryMode,
        speechRefinementEnabled: Bool,
        windowContextLLMEnabled: Bool
    ) {
        self.deliveryMode = deliveryMode
        self.speechRefinementEnabled = speechRefinementEnabled
        self.windowContextLLMEnabled = windowContextLLMEnabled
    }

    public var requiresContinuousLLM: Bool {
        deliveryMode == .agentAndDictation || speechRefinementEnabled
    }

    public var requiresAnyLLM: Bool {
        requiresContinuousLLM || windowContextLLMEnabled
    }

    public static let defaultDirectDictation = LowMemoryWorkloadFeatures(
        deliveryMode: .directCursorDictation,
        speechRefinementEnabled: false,
        windowContextLLMEnabled: true
    )
}

/// Deterministic dynamic 4 GB budget allocation plan guaranteeing Cohere 2 Nano Pure-ANE + zero RAM pressure.
public struct LowMemoryAllocationPlan: Codable, Sendable, Equatable {
    public let features: LowMemoryWorkloadFeatures
    public let sttSelection: LowMemorySTTSelection
    public let loadWhisperVerifyModel: Bool
    public let useDrafterContextMutex: Bool
    public let pauseContextLLMWhileListening: Bool
    public let contextLLMUnloadImmediatelyAfterSummary: Bool
    public let neuralVADEnabled: Bool
    public let llmBudgetMB: Int
    public let sttBudgetMB: Int
    public let appOverheadMB: Int
    public let estimatedPeakMB: Int
    public let estimatedIdleMB: Int
    public let fitsWithinHardBudget: Bool
    public let summaryLabel: String

    public static func resolve(for features: LowMemoryWorkloadFeatures) -> LowMemoryAllocationPlan {
        let hardBudget = SkydiveMemoryBudgetMode.lowMemoryHardBudgetMB
        if !features.requiresContinuousLLM && !features.windowContextLLMEnabled {
            return LowMemoryAllocationPlan(
                features: features,
                sttSelection: .cohere2NanoANE,
                loadWhisperVerifyModel: false,
                useDrafterContextMutex: false,
                pauseContextLLMWhileListening: true,
                contextLLMUnloadImmediatelyAfterSummary: false,
                neuralVADEnabled: true,
                llmBudgetMB: 0,
                sttBudgetMB: 900,
                appOverheadMB: 280,
                estimatedPeakMB: 997,
                estimatedIdleMB: 851,
                fitsWithinHardBudget: 997 <= hardBudget,
                summaryLabel: "Cohere 2 Nano Pure-ANE (B=4 AC Ctx) · 0 MB LLM"
            )
        }
        if !features.requiresContinuousLLM && features.windowContextLLMEnabled {
            return LowMemoryAllocationPlan(
                features: features,
                sttSelection: .cohere2NanoANE,
                loadWhisperVerifyModel: false,
                useDrafterContextMutex: false,
                pauseContextLLMWhileListening: true,
                contextLLMUnloadImmediatelyAfterSummary: true,
                neuralVADEnabled: true,
                llmBudgetMB: 1310,
                sttBudgetMB: 900,
                appOverheadMB: 280,
                estimatedPeakMB: 2307,
                estimatedIdleMB: 851,
                fitsWithinHardBudget: 2307 <= hardBudget,
                summaryLabel: "Cohere 2 Nano Pure-ANE + Context LLM (≤2.3 GB)"
            )
        }
        return LowMemoryAllocationPlan(
            features: features,
            sttSelection: .cohere2NanoANE,
            loadWhisperVerifyModel: false,
            useDrafterContextMutex: false,
            pauseContextLLMWhileListening: true,
            contextLLMUnloadImmediatelyAfterSummary: false,
            neuralVADEnabled: true,
            llmBudgetMB: 1310,
            sttBudgetMB: 900,
            appOverheadMB: 280,
            estimatedPeakMB: 2307,
            estimatedIdleMB: 851,
            fitsWithinHardBudget: 2307 <= hardBudget,
            summaryLabel: "Cohere 2 Nano Pure-ANE + Shared Q4 LLM (≤2.3 GB)"
        )
    }
}
