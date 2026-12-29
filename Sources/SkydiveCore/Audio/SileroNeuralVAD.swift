import CoreML
import Foundation

/// Canonical protocol for frame-level neural voice activity scorers.
/// Operates on fixed-size 16 kHz mono PCM chunks (512 samples = 32 ms for Silero VAD v6.2).
public protocol SpeechProbabilityScorer: Sendable {
    var name: String { get }
    var chunkSampleCount: Int { get }
    func predictSpeechProbability(chunk16k: [Float]) -> Float
    func resetState()
    func consumeTimingStats() -> (frames: Int, avgMs: Double, maxMs: Double)
}

public extension SpeechProbabilityScorer {
    func consumeTimingStats() -> (frames: Int, avgMs: Double, maxMs: Double) {
        (0, 0, 0)
    }
}

/// CoreML CPU-only runner for `snakers4/silero-vad` v6.2.1 (`aufklarer/Silero-VAD-v6.2.1-CoreML`).
///
/// Design invariants:
/// - Runs strictly on CPU (`.cpuOnly`: 0% ANE, 0% GPU) so it never contends with Whisper or Qwen3.
/// - Compiles/caches the underlying `MLModel` once per bundle path while isolating LSTM state
///   (`h`, `c`, 64-sample left context) per scorer instance.
/// - Gracefully returns `nil` from `loadDefault(...)` if the model bundle is absent or if
///   `SKYDIVE_VAD_MODE=energy` is explicitly requested.
public final class SileroCoreMLSpeechScorer: SpeechProbabilityScorer, @unchecked Sendable {
    public static let expectedSampleRate: Double = 16_000.0
    public static let defaultChunkSamples: Int = 512
    public static let contextSamples: Int = 64
    public static let inputSamples: Int = contextSamples + defaultChunkSamples // 576
    public static let hiddenSize: Int = 128
    public static let modelSubdirName: String = "silero_vad.mlmodelc"

    public let name: String = "silero-vad-v6.2-cpu"
    public let chunkSampleCount: Int = SileroCoreMLSpeechScorer.defaultChunkSamples

    private let model: MLModel
    private let lock = NSLock()
    private var context: [Float16]
    private var hiddenH: [Float16]
    private var hiddenC: [Float16]
    private let audioArray: MLMultiArray
    private let hArray: MLMultiArray
    private let cArray: MLMultiArray
    private let probOutArray: MLMultiArray
    private let hOutArray: MLMultiArray
    private let cOutArray: MLMultiArray
    private let inputProvider: MLDictionaryFeatureProvider
    private let predictionOptions: MLPredictionOptions
    private var scoredFrames: Int = 0
    private var totalPredictMs: Double = 0
    private var maxPredictMs: Double = 0

    private static let cacheLock = NSLock()
    nonisolated(unsafe) private static var cachedModels: [String: MLModel] = [:]

    public convenience init?(modelURL: URL) {
        guard let loaded = Self.loadCachedModel(at: modelURL) else {
            return nil
        }
        self.init(preloadedModel: loaded)
    }

    internal init?(preloadedModel: MLModel) {
        guard let audioArr = try? MLMultiArray(shape: [1, 1, NSNumber(value: Self.inputSamples)], dataType: .float16),
              let hArr = try? MLMultiArray(shape: [1, 1, NSNumber(value: Self.hiddenSize)], dataType: .float16),
              let cArr = try? MLMultiArray(shape: [1, 1, NSNumber(value: Self.hiddenSize)], dataType: .float16),
              let probOut = try? MLMultiArray(shape: [1], dataType: .float16),
              let hOut = try? MLMultiArray(shape: [1, 1, NSNumber(value: Self.hiddenSize)], dataType: .float16),
              let cOut = try? MLMultiArray(shape: [1, 1, NSNumber(value: Self.hiddenSize)], dataType: .float16),
              let provider = try? MLDictionaryFeatureProvider(dictionary: [
                  "audio": MLFeatureValue(multiArray: audioArr),
                  "h": MLFeatureValue(multiArray: hArr),
                  "c": MLFeatureValue(multiArray: cArr),
              ])
        else {
            return nil
        }
        let options = MLPredictionOptions()
        options.outputBackings = [
            "probability": probOut,
            "h_out": hOut,
            "c_out": cOut,
        ]
        self.model = preloadedModel
        self.context = [Float16](repeating: 0, count: Self.contextSamples)
        self.hiddenH = [Float16](repeating: 0, count: Self.hiddenSize)
        self.hiddenC = [Float16](repeating: 0, count: Self.hiddenSize)
        self.audioArray = audioArr
        self.hArray = hArr
        self.cArray = cArr
        self.probOutArray = probOut
        self.hOutArray = hOut
        self.cOutArray = cOut
        self.inputProvider = provider
        self.predictionOptions = options
    }

    /// Loads the default Silero VAD CoreML model from canonical Skydive artifact paths.
    /// Returns `nil` when `SKYDIVE_VAD_MODE=energy` or when the bundle has not been downloaded yet.
    public static func loadDefault(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundle: Bundle = .main
    ) -> SileroCoreMLSpeechScorer? {
        let mode = environment["SKYDIVE_VAD_MODE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() ?? ""
        if mode == "energy" || mode == "dsp" || mode == "off" {
            return nil
        }

        let resolved = SkydiveArtifactPaths.resolveModelArtifactWithSource(
            modelRelativeSubpath: "silero-vad-coreml/\(modelSubdirName)",
            legacyRelativePath: "experiments/models/silero-vad-coreml/\(modelSubdirName)",
            environment: environment,
            bundle: bundle
        )
        guard resolved.source != .missing else {
            return nil
        }
        let url = URL(fileURLWithPath: resolved.path, isDirectory: true)
        guard let scorer = SileroCoreMLSpeechScorer(modelURL: url) else {
            SkydiveRuntimeLogger.shared.warn("vad.silero", "failed to initialize CoreML model at \(url.path); falling back to energy VAD")
            return nil
        }
        return scorer
    }

    private static func loadCachedModel(at url: URL) -> MLModel? {
        let key = url.standardizedFileURL.path
        cacheLock.lock()
        if let existing = cachedModels[key] {
            cacheLock.unlock()
            return existing
        }
        cacheLock.unlock()

        guard FileManager.default.fileExists(atPath: key) else {
            return nil
        }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        do {
            let tLoad0 = CFAbsoluteTimeGetCurrent()
            let compiled = try MLModel(contentsOf: url, configuration: config)
            let loadMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0)
            cacheLock.lock()
            cachedModels[key] = compiled
            cacheLock.unlock()
            SkydiveRuntimeLogger.shared.info("vad.silero", String(format: "loaded %@ (cpuOnly, %.0fms)", url.path, loadMs))
            SkydivePerformanceLogger.shared.recordModelLoad(
                ModelLoadPerfPayload(
                    component: "silero_vad",
                    variant: "silero-vad-v6.2",
                    computeUnits: "cpuOnly",
                    totalMs: loadMs,
                    wasReload: false
                )
            )
            return compiled
        } catch {
            SkydiveRuntimeLogger.shared.warn("vad.silero", "MLModel load error for \(key): \(error.localizedDescription)")
            return nil
        }
    }

    public func resetState() {
        lock.lock()
        for i in 0..<context.count { context[i] = 0 }
        for i in 0..<hiddenH.count { hiddenH[i] = 0 }
        for i in 0..<hiddenC.count { hiddenC[i] = 0 }
        scoredFrames = 0
        totalPredictMs = 0
        maxPredictMs = 0
        lock.unlock()
    }

    public func consumeTimingStats() -> (frames: Int, avgMs: Double, maxMs: Double) {
        lock.lock()
        defer { lock.unlock() }
        let frames = scoredFrames
        let avgMs = frames > 0 ? (totalPredictMs / Double(frames)) : 0
        let maxMs = maxPredictMs
        scoredFrames = 0
        totalPredictMs = 0
        maxPredictMs = 0
        return (frames, avgMs, maxMs)
    }

    public func predictSpeechProbability(chunk16k: [Float]) -> Float {
        lock.lock()
        defer { lock.unlock() }

        let audioPtr = audioArray.dataPointer.assumingMemoryBound(to: Float16.self)
        let audioStride = audioArray.strides.last?.intValue ?? 1
        // Left context (64 samples)
        for i in 0..<Self.contextSamples {
            audioPtr[i * audioStride] = context[i]
        }
        // New samples (512 samples, zero-padded if short, clamped & NaN-safe)
        let copyCount = min(Self.defaultChunkSamples, chunk16k.count)
        for i in 0..<copyCount {
            let raw = chunk16k[i]
            let clean: Float = raw.isFinite ? max(-1.0, min(1.0, raw)) : 0.0
            audioPtr[(Self.contextSamples + i) * audioStride] = Float16(clean)
        }
        if copyCount < Self.defaultChunkSamples {
            for i in copyCount..<Self.defaultChunkSamples {
                audioPtr[(Self.contextSamples + i) * audioStride] = 0
            }
        }

        // Write LSTM hidden states
        let hPtr = hArray.dataPointer.assumingMemoryBound(to: Float16.self)
        let cPtr = cArray.dataPointer.assumingMemoryBound(to: Float16.self)
        let hStride = hArray.strides.last?.intValue ?? 1
        let cStride = cArray.strides.last?.intValue ?? 1
        for i in 0..<Self.hiddenSize {
            hPtr[i * hStride] = hiddenH[i]
            cPtr[i * cStride] = hiddenC[i]
        }

        // Advance rolling 64-sample context from the tail of the 512-sample window
        let tailOffset = Self.inputSamples - Self.contextSamples // 512
        for i in 0..<Self.contextSamples {
            context[i] = audioPtr[(tailOffset + i) * audioStride]
        }

        // Run inside autoreleasepool with pre-allocated outputBackings so CoreML E5RT never
        // leaks or exhausts IOSurface buffer objects during long continuous dictation sessions.
        let tPred0 = CFAbsoluteTimeGetCurrent()
        let prob: Float = autoreleasepool {
            guard (try? model.prediction(from: inputProvider, options: predictionOptions)) != nil else {
                return 0.0
            }
            Self.copyLastAxisFloat16(from: hOutArray, into: &hiddenH)
            Self.copyLastAxisFloat16(from: cOutArray, into: &hiddenC)
            return Self.readScalarProbability(from: probOutArray)
        }
        let predMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tPred0) * 1000.0)
        scoredFrames += 1
        totalPredictMs += predMs
        if predMs > maxPredictMs {
            maxPredictMs = predMs
        }
        return prob.isFinite ? max(0.0, min(1.0, prob)) : 0.0
    }

    private static func copyLastAxisFloat16(from array: MLMultiArray, into dst: inout [Float16]) {
        guard array.dataType == .float16 else {
            let count = min(dst.count, array.count)
            for i in 0..<count {
                dst[i] = Float16(array[i].floatValue)
            }
            return
        }
        let ptr = array.dataPointer.assumingMemoryBound(to: Float16.self)
        let stride = array.strides.last?.intValue ?? 1
        let count = min(dst.count, array.count)
        for i in 0..<count {
            dst[i] = ptr[i * stride]
        }
    }

    private static func readScalarProbability(from array: MLMultiArray) -> Float {
        guard array.count > 0 else { return 0.0 }
        switch array.dataType {
        case .float16:
            return Float(array.dataPointer.assumingMemoryBound(to: Float16.self)[0])
        case .float32:
            return array.dataPointer.assumingMemoryBound(to: Float.self)[0]
        case .double:
            return Float(array.dataPointer.assumingMemoryBound(to: Double.self)[0])
        default:
            return array[0].floatValue
        }
    }

    /// Lightweight linear resampler converting mono audio from `sampleRate` to 16 kHz.
    /// Fast-paths exact/near-16 kHz inputs with zero allocation copy.
    public static func resampleTo16kHz(_ samples: [Float], from sampleRate: Double) -> [Float] {
        guard !samples.isEmpty, sampleRate.isFinite, sampleRate > 0 else { return [] }
        if abs(sampleRate - expectedSampleRate) < 1.0 {
            return samples
        }
        let ratio = sampleRate / expectedSampleRate
        let outCount = max(1, Int((Double(samples.count) / ratio).rounded()))
        var out = [Float](repeating: 0, count: outCount)
        let maxIdx = samples.count - 1
        for i in 0..<outCount {
            let srcPos = Double(i) * ratio
            let lo = min(maxIdx, Int(srcPos))
            let hi = min(maxIdx, lo + 1)
            let frac = Float(srcPos - Double(lo))
            let a = samples[lo].isFinite ? samples[lo] : 0
            let b = samples[hi].isFinite ? samples[hi] : 0
            out[i] = a + (b - a) * frac
        }
        return out
    }
}
