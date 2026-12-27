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
                    notes: "CoreAudio hardware AEC + HysteresisVAD + developer initial_prompt biasing."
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
                    recommendedModelID: "AVSpeechSynthesizer / Kokoro-82M-4bit",
                    estimatedMemoryMB: 90,
                    residencyPolicy: "0 MB (AVSpeech) or 90 MB (Kokoro-82M)",
                    notes: "Instant barge-in playback with developer acronym/flag pronunciation lexicon."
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
                    recommendedModelID: "mlx-community/Kokoro-82M-bf16",
                    estimatedMemoryMB: 180,
                    residencyPolicy: "resident",
                    notes: "Natural neural TTS with instant barge-in."
                ),
            ]
        }
    }

    public static func totalEstimatedMemoryMB(for profile: MemoryFootprintProfile) -> Int {
        recommendations(for: profile).reduce(0) { $0 + $1.estimatedMemoryMB }
    }
}
