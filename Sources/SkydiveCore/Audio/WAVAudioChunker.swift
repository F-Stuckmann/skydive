import AVFAudio
import Foundation

/// Deterministic, hysteresis-based Voice Activity Detector (VAD) and utterance chunker.
/// Prevents single-frame keyboard clicks from falsely triggering barge-in while preserving
/// natural mid-sentence thinking pauses via configurable silence hangover.
///
/// Supports both legacy callback-frame mode and canonical time-based sub-frame mode
/// (`analysisFrameSeconds` + `onsetDurationSeconds` + `preRollSeconds` + `adaptiveNoiseFloor`),
/// which guarantees identical speech onset/pre-roll behavior across macOS `AVAudioEngine.installTap`
/// (~100 ms callbacks) and `DirectHALAudioInputCapture` (~10.7 ms callbacks).
public struct HysteresisVAD: Sendable {
    public enum VADAction: Sendable, Equatable {
        case none
        case speechStarted
        case speechContinuing
        case utteranceComplete([Float])
    }

    public enum CompletionReason: String, Sendable, Equatable {
        case none
        case hangover
        case maxDuration
        case flushed
    }

    public let onsetThreshold: Float
    public let releaseThreshold: Float
    public let onsetFramesRequired: Int
    public let hangoverSeconds: Double
    public let maxUtteranceSeconds: Double
    public let analysisFrameSeconds: Double?
    public let onsetDurationSeconds: Double?
    public let preRollSeconds: Double?
    public let adaptiveNoiseFloor: Bool
    public let maxAdaptiveOnsetThreshold: Float
    public let maxAdaptiveReleaseThreshold: Float
    public let neuralScorer: (any SpeechProbabilityScorer)?
    public let neuralOnsetThreshold: Float
    public let neuralReleaseThreshold: Float

    public var usesNeuralVAD: Bool { neuralScorer != nil }

    private var consecutiveOnsetFrames: Int = 0
    private var onsetAccumulatedSeconds: Double = 0
    private var isSpeaking: Bool = false
    private var silenceDuration: Double = 0
    private var accumulatedDuration: Double = 0
    private var activeSpeechDuration: Double = 0
    private var preRollFrames: [[Float]] = []
    private var preRollSamples: [Float] = []
    private var pendingSubFrameSamples: [Float] = []
    private var pendingSubFrameControlSamples: [Float] = []
    private var speechBuffer: [Float] = []
    private var estimatedNoiseFloor: Float = 0.0005
    private var noiseFloorWarmupFrames: Int = 0
    private var activeSpeechPeakRMS: Float = 0
    private var utterancePeakRMS: Float = 0
    private var consecutiveSubOnsetResumeFrames: Int = 0
    private var recentFrameRMS: [Float] = []
    private var recentFrameCrestFactors: [Float] = []
    private var recentFrameSpectralShapes: [[Float]] = []
    private var recentFrameSpectralFlatness: [Float] = []
    private var preEncodeEmittedForCurrentSilence: Bool = false
    private var hasActivePreEncodeSnapshot: Bool = false
    private var maxTrailingSpeechProbSincePreEncode: Float = 0
    private var preEncodeNoiseFloorCeiling: Float = 0.004
    public private(set) var lastPreEncodeMaxTrailingRMS: Float = 0.004
    public private(set) var lastUtteranceTrailingSafeForPreEncode: Bool = true
    public private(set) var lastSpeechProbability: Float = 0
    public private(set) var lastCompletionReason: CompletionReason = .none
    public private(set) var lastUtteranceHangoverMs: Double = 0

    /// Returns and resets accumulated neural VAD frame timing statistics (frames, avgMs, maxMs).
    public func consumeNeuralVADTimingStats() -> (frames: Int, avgMs: Double, maxMs: Double) {
        neuralScorer?.consumeTimingStats() ?? (0, 0, 0)
    }

    public init(
        onsetThreshold: Float = 0.008,
        releaseThreshold: Float = 0.004,
        onsetFramesRequired: Int = 2,
        hangoverSeconds: Double = 0.65,
        maxUtteranceSeconds: Double = 12.0,
        analysisFrameSeconds: Double? = nil,
        onsetDurationSeconds: Double? = nil,
        preRollSeconds: Double? = nil,
        adaptiveNoiseFloor: Bool = false,
        maxAdaptiveOnsetThreshold: Float = 0.025,
        maxAdaptiveReleaseThreshold: Float = 0.015,
        neuralScorer: (any SpeechProbabilityScorer)? = nil,
        neuralOnsetThreshold: Float = 0.50,
        neuralReleaseThreshold: Float = 0.35
    ) {
        self.onsetThreshold = max(0, onsetThreshold)
        self.releaseThreshold = max(0, min(releaseThreshold, onsetThreshold))
        self.onsetFramesRequired = max(1, onsetFramesRequired)
        self.hangoverSeconds = max(0.05, hangoverSeconds)
        self.maxUtteranceSeconds = max(1.0, maxUtteranceSeconds)
        self.analysisFrameSeconds = analysisFrameSeconds.map { max(0.005, $0) }
        self.onsetDurationSeconds = onsetDurationSeconds.map { max(0.01, $0) }
        self.preRollSeconds = preRollSeconds.map { max(0.0, $0) }
        self.adaptiveNoiseFloor = adaptiveNoiseFloor
        self.maxAdaptiveOnsetThreshold = max(self.onsetThreshold, maxAdaptiveOnsetThreshold)
        self.maxAdaptiveReleaseThreshold = max(self.releaseThreshold, maxAdaptiveReleaseThreshold)
        self.neuralScorer = neuralScorer
        self.neuralOnsetThreshold = max(0.05, min(0.99, neuralOnsetThreshold))
        self.neuralReleaseThreshold = max(0.01, min(self.neuralOnsetThreshold, neuralReleaseThreshold))
    }

    public var isCurrentlySpeaking: Bool { isSpeaking }

    /// Current learned ambient noise floor RMS estimate.
    public var currentNoiseFloorEstimate: Float { estimatedNoiseFloor }

    /// Physical upper bound for the adaptive noise floor, derived directly from
    /// `maxAdaptiveReleaseThreshold` rather than a hardcoded room-noise guess.
    public var maxAdaptiveNoiseFloor: Float {
        max(releaseThreshold, maxAdaptiveReleaseThreshold / 1.5)
    }

    /// Scale-invariant sustained-speech gate thresholds derived from the active adaptive
    /// ambient floor so all STT backends share one canonical boundary.
    public var sustainedSpeechGateThresholds: (frameRMSFloor: Float, minPeak: Float) {
        let floor = max(releaseThreshold, estimatedNoiseFloor)
        let frameFloor = max(0.0022, min(maxAdaptiveOnsetThreshold, floor * 1.6))
        let minPeak = max(0.0030, min(maxAdaptiveOnsetThreshold * 2.0, floor * 2.5))
        return (frameFloor, minPeak)
    }

    /// Feeds ambient/non-speech segment RMS back into the adaptive noise floor estimate so
    /// rejected clicks or breathing bursts calibrate the threshold against repeated false triggers.
    public mutating func observeAmbientNoise(rms: Float) {
        guard adaptiveNoiseFloor, rms.isFinite, rms > 0 else { return }
        let clamped = min(rms, maxAdaptiveNoiseFloor)
        let alpha: Float = 0.45
        estimatedNoiseFloor = max(estimatedNoiseFloor, estimatedNoiseFloor * (1.0 - alpha) + clamped * alpha)
    }

    /// Calibrates the adaptive noise floor from a rejected or Whisper-suppressed audio segment
    /// only when its 20 ms frame RMS envelope is genuinely stationary ambient noise, preventing
    /// transient clicks, coughs, or short suppressed speech bursts from poisoning the floor.
    public mutating func observeNonSpeechSegment(samples: [Float], sampleRate: Double) {
        guard adaptiveNoiseFloor, !samples.isEmpty, sampleRate.isFinite, sampleRate > 0 else { return }
        let frameSamples = max(1, Int((sampleRate * 0.020).rounded()))
        let frameCount = samples.count / frameSamples
        guard frameCount >= 5 else { return } // Ignore <100 ms transient clicks
        var frameRMS: [Float] = []
        frameRMS.reserveCapacity(frameCount)
        var offset = 0
        for _ in 0..<frameCount {
            var sumSq: Float = 0
            for i in offset..<(offset + frameSamples) {
                let s = samples[i]
                sumSq += s * s
            }
            let rms = sqrt(sumSq / Float(frameSamples))
            if rms.isFinite {
                frameRMS.append(rms)
            }
            offset += frameSamples
        }
        guard frameRMS.count >= 5 else { return }
        frameRMS.sort()
        let lastIdx = frameRMS.count - 1
        let p10 = frameRMS[max(0, Int(Double(lastIdx) * 0.10))]
        let p50 = frameRMS[frameRMS.count / 2]
        let p80 = frameRMS[min(lastIdx, Int(Double(lastIdx) * 0.80))]
        // Reject non-stationary bursts (clicks, coughs, short speech over quiet silence).
        guard p80 <= max(p10 * 3.5, 0.002) else { return }
        let stationaryRMS = min(p50, max(p10 * 2.0, 0.001))
        observeAmbientNoise(rms: stationaryRMS)
    }

    /// Canonical VAD configuration tuned for continuous dictation across both on-axis and
    /// quieter off-axis desk-distance microphones without chopping mid-thought pauses.
    public static func makeContinuousDictationVAD(maxUtteranceSeconds: Double = 28.0) -> HysteresisVAD {
        HysteresisVAD(
            onsetThreshold: 0.0035,
            releaseThreshold: 0.0018,
            onsetFramesRequired: 4,
            hangoverSeconds: 0.75,
            maxUtteranceSeconds: maxUtteranceSeconds,
            analysisFrameSeconds: 0.020,
            onsetDurationSeconds: 0.080,
            preRollSeconds: 0.40,
            adaptiveNoiseFloor: true,
            maxAdaptiveOnsetThreshold: 0.35,
            maxAdaptiveReleaseThreshold: 0.25
        )
    }

    /// Canonical live dictation VAD factory shared by all STT backends.
    /// Prefers Silero Neural VAD v6.2 (CPU-only, 0% ANE/GPU) when available and not disabled via
    /// `SKYDIVE_VAD_MODE=energy`; otherwise falls back cleanly to the spectrally-hardened energy VAD.
    public static func makeLiveDictationVAD(
        maxUtteranceSeconds: Double = 28.0,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundle: Bundle = .main,
        neuralScorer: (any SpeechProbabilityScorer)? = nil
    ) -> HysteresisVAD {
        let resolvedScorer = neuralScorer
            ?? SileroCoreMLSpeechScorer.loadDefault(environment: environment, bundle: bundle)
        guard let scorer = resolvedScorer else {
            return makeContinuousDictationVAD(maxUtteranceSeconds: maxUtteranceSeconds)
        }
        let chunkDuration = Double(max(1, scorer.chunkSampleCount)) / SileroCoreMLSpeechScorer.expectedSampleRate
        return HysteresisVAD(
            onsetThreshold: 0.0035,
            releaseThreshold: 0.0018,
            onsetFramesRequired: 2,
            hangoverSeconds: 0.75,
            maxUtteranceSeconds: maxUtteranceSeconds,
            analysisFrameSeconds: chunkDuration,
            onsetDurationSeconds: chunkDuration * 2.0,
            preRollSeconds: 0.40,
            adaptiveNoiseFloor: false,
            maxAdaptiveOnsetThreshold: 0.35,
            maxAdaptiveReleaseThreshold: 0.25,
            neuralScorer: scorer,
            neuralOnsetThreshold: 0.50,
            neuralReleaseThreshold: 0.35
        )
    }

    public var currentSilenceDuration: Double {
        silenceDuration
    }

    /// Effective onset RMS threshold (incorporating adaptive ambient noise floor when enabled).
    public var currentEffectiveOnsetThreshold: Float {
        guard adaptiveNoiseFloor else { return onsetThreshold }
        return min(maxAdaptiveOnsetThreshold, max(onsetThreshold, estimatedNoiseFloor * 2.5))
    }

    /// Effective release RMS threshold (incorporating adaptive ambient noise floor and bounded
    /// peak-relative release while preserving strict hysteresis `effRelease < effOnset`).
    public var currentEffectiveReleaseThreshold: Float {
        guard adaptiveNoiseFloor else { return releaseThreshold }
        let effOnset = currentEffectiveOnsetThreshold
        let noiseBased = max(releaseThreshold, estimatedNoiseFloor * 1.5)
        let peakBased: Float = (activeSpeechPeakRMS >= onsetThreshold * 3.0)
            ? min(maxAdaptiveReleaseThreshold, activeSpeechPeakRMS * 0.10)
            : 0
        let hysteresisCap = max(releaseThreshold, effOnset * 0.85)
        return min(maxAdaptiveReleaseThreshold, min(hysteresisCap, max(noiseBased, peakBased)))
    }

    /// Processes an arbitrarily sized incoming audio buffer and returns all VAD transitions emitted.
    /// When `analysisFrameSeconds` is configured, incoming chunks (e.g. 10.7 ms DirectHAL or 102 ms
    /// VPIO `installTap`) are evaluated in uniform time-based sub-frames for complete frame-size invariance.
    public mutating func processFrames(monoSamples: [Float], sampleRate: Double) -> [VADAction] {
        processFrames(monoSamples: monoSamples, vadControlSamples: nil, sampleRate: sampleRate)
    }

    /// Dual-path variant: when `vadControlSamples` is supplied (e.g. `layer2_full` from AEC3),
    /// Silero VAD scores `vadControlSamples` while `speechBuffer` and `preRollSamples` retain the
    /// exact un-chopped `monoSamples` (e.g. `layer2_linear`) for optimal ASR accuracy.
    public mutating func processFrames(
        monoSamples: [Float],
        vadControlSamples: [Float]?,
        sampleRate: Double
    ) -> [VADAction] {
        guard !monoSamples.isEmpty, sampleRate.isFinite, sampleRate > 0 else { return [] }

        let alignedControl: [Float]?
        if let ctrl = vadControlSamples, ctrl.count == monoSamples.count {
            alignedControl = ctrl
        } else {
            alignedControl = nil
        }

        guard let subFrameSec = analysisFrameSeconds else {
            let action = processSingleUnit(
                monoSamples: monoSamples,
                vadControlSamples: alignedControl,
                sampleRate: sampleRate
            )
            return action == .none ? [] : [action]
        }

        let subFrameCount = max(1, Int((sampleRate * subFrameSec).rounded()))
        pendingSubFrameSamples.append(contentsOf: monoSamples)
        if let ctrl = alignedControl {
            // Keep control buffer length aligned if switching into dual-path mid-stream.
            if pendingSubFrameControlSamples.count < pendingSubFrameSamples.count - monoSamples.count {
                pendingSubFrameControlSamples.append(
                    contentsOf: [Float](
                        repeating: 0.0,
                        count: (pendingSubFrameSamples.count - monoSamples.count) - pendingSubFrameControlSamples.count
                    )
                )
            }
            pendingSubFrameControlSamples.append(contentsOf: ctrl)
        } else if !pendingSubFrameControlSamples.isEmpty {
            pendingSubFrameControlSamples.append(contentsOf: monoSamples)
        }

        var actions: [VADAction] = []
        var offset = 0
        while offset + subFrameCount <= pendingSubFrameSamples.count {
            let slice = Array(pendingSubFrameSamples[offset..<(offset + subFrameCount)])
            let ctrlSlice: [Float]?
            if offset + subFrameCount <= pendingSubFrameControlSamples.count {
                ctrlSlice = Array(pendingSubFrameControlSamples[offset..<(offset + subFrameCount)])
            } else {
                ctrlSlice = nil
            }
            offset += subFrameCount
            let action = processSingleUnit(
                monoSamples: slice,
                vadControlSamples: ctrlSlice,
                sampleRate: sampleRate
            )
            if action != .none {
                actions.append(action)
            }
        }
        if offset > 0 {
            pendingSubFrameSamples.removeFirst(offset)
            if pendingSubFrameControlSamples.count >= offset {
                pendingSubFrameControlSamples.removeFirst(offset)
            } else {
                pendingSubFrameControlSamples.removeAll(keepingCapacity: true)
            }
        }
        return actions
    }

    public mutating func processFrame(monoSamples: [Float], sampleRate: Double) -> VADAction {
        guard !monoSamples.isEmpty, sampleRate.isFinite, sampleRate > 0 else { return .none }
        guard analysisFrameSeconds != nil else {
            return processSingleUnit(monoSamples: monoSamples, vadControlSamples: nil, sampleRate: sampleRate)
        }

        let actions = processFrames(monoSamples: monoSamples, sampleRate: sampleRate)
        // Prioritize utterance completion, then onset transition, then continuing.
        for action in actions {
            if case .utteranceComplete = action {
                return action
            }
        }
        if actions.contains(.speechStarted) {
            return .speechStarted
        }
        if actions.contains(.speechContinuing) {
            return .speechContinuing
        }
        return .none
    }

    private mutating func processSingleUnit(
        monoSamples: [Float],
        vadControlSamples: [Float]?,
        sampleRate: Double
    ) -> VADAction {
        let frameDuration = Double(monoSamples.count) / sampleRate
        let rms = Self.computeRMS(monoSamples)
        let useTimePreRoll = (preRollSeconds != nil)
        let maxPreRollFrames = max(2, onsetFramesRequired + 2)
        let maxPreRollSampleCount = preRollSeconds.map { max(0, Int(($0 * sampleRate).rounded())) } ?? 0
        let maxOnsetCarrySamples = onsetDurationSeconds.map { max(0, Int(($0 * sampleRate).rounded())) } ?? 0

        if let scorer = neuralScorer {
            let vadSource = vadControlSamples ?? monoSamples
            let chunk16k = SileroCoreMLSpeechScorer.resampleTo16kHz(vadSource, from: sampleRate)
            let prob = scorer.predictSpeechProbability(chunk16k: chunk16k)
            lastSpeechProbability = prob

            if !isSpeaking {
                if prob >= neuralOnsetThreshold {
                    consecutiveOnsetFrames += 1
                    onsetAccumulatedSeconds += frameDuration
                    let triggered: Bool
                    if let requiredDuration = onsetDurationSeconds {
                        triggered = (onsetAccumulatedSeconds + 1e-6) >= requiredDuration
                    } else {
                        triggered = consecutiveOnsetFrames >= onsetFramesRequired
                    }
                    if triggered {
                        isSpeaking = true
                        silenceDuration = 0
                        activeSpeechPeakRMS = rms
                        utterancePeakRMS = rms
                        hasActivePreEncodeSnapshot = false
                        maxTrailingSpeechProbSincePreEncode = 0
                        preEncodeEmittedForCurrentSilence = false
                        speechBuffer.removeAll(keepingCapacity: true)
                        if useTimePreRoll {
                            speechBuffer.append(contentsOf: preRollSamples)
                            preRollSamples.removeAll(keepingCapacity: true)
                        } else {
                            for frame in preRollFrames {
                                speechBuffer.append(contentsOf: frame)
                            }
                            preRollFrames.removeAll(keepingCapacity: true)
                        }
                        speechBuffer.append(contentsOf: monoSamples)
                        accumulatedDuration = Double(speechBuffer.count) / sampleRate
                        activeSpeechDuration = frameDuration
                        return .speechStarted
                    } else {
                        appendPreRoll(
                            monoSamples: monoSamples,
                            useTimePreRoll: useTimePreRoll,
                            maxPreRollSampleCount: maxPreRollSampleCount + maxOnsetCarrySamples + monoSamples.count,
                            maxPreRollFrames: maxPreRollFrames
                        )
                        return .none
                    }
                } else {
                    consecutiveOnsetFrames = 0
                    onsetAccumulatedSeconds = 0
                    if rms.isFinite {
                        let clamped = min(rms, maxAdaptiveNoiseFloor)
                        let alpha: Float = noiseFloorWarmupFrames < 15 ? 0.25 : 0.05
                        estimatedNoiseFloor = estimatedNoiseFloor * (1.0 - alpha) + clamped * alpha
                        noiseFloorWarmupFrames += 1
                    }
                    appendPreRoll(
                        monoSamples: monoSamples,
                        useTimePreRoll: useTimePreRoll,
                        maxPreRollSampleCount: maxPreRollSampleCount,
                        maxPreRollFrames: maxPreRollFrames
                    )
                    return .none
                }
            }

            // Currently in active neural-confirmed speech (zero Path A/B ratcheting).
            speechBuffer.append(contentsOf: monoSamples)
            accumulatedDuration += frameDuration
            activeSpeechDuration += frameDuration
            activeSpeechPeakRMS = max(rms, activeSpeechPeakRMS * 0.985)
            utterancePeakRMS = max(utterancePeakRMS, rms)

            if hasActivePreEncodeSnapshot {
                maxTrailingSpeechProbSincePreEncode = max(maxTrailingSpeechProbSincePreEncode, prob)
            }

            if prob >= neuralReleaseThreshold {
                silenceDuration = 0
                preEncodeEmittedForCurrentSilence = false
                hasActivePreEncodeSnapshot = false
                maxTrailingSpeechProbSincePreEncode = 0
            } else {
                silenceDuration += frameDuration
            }

            if silenceDuration >= hangoverSeconds || accumulatedDuration >= maxUtteranceSeconds {
                let completedByHangover = (silenceDuration >= hangoverSeconds)
                lastCompletionReason = completedByHangover ? .hangover : .maxDuration
                lastUtteranceHangoverMs = completedByHangover ? (silenceDuration * 1000.0) : 0.0
                lastUtteranceTrailingSafeForPreEncode = !hasActivePreEncodeSnapshot
                    || maxTrailingSpeechProbSincePreEncode < neuralReleaseThreshold
                let completed = speechBuffer
                resetSpeechSegmentOnly()
                return .utteranceComplete(completed)
            }

            return .speechContinuing
        }

        let effOnset = currentEffectiveOnsetThreshold

        if adaptiveNoiseFloor {
            var framePeak: Float = 0
            for s in monoSamples {
                let a = abs(s)
                if a > framePeak { framePeak = a }
            }
            recentFrameRMS.append(min(rms, 1.0))
            recentFrameCrestFactors.append(rms > 1e-6 ? (framePeak / rms) : 1.0)
            let spectral = Self.computeSpectralSummary(monoSamples: monoSamples, sampleRate: sampleRate)
            recentFrameSpectralShapes.append(spectral.shape)
            recentFrameSpectralFlatness.append(spectral.flatness)
            let windowCapacity = max(25, Int((2.5 / max(frameDuration, 0.01)).rounded()))
            if recentFrameRMS.count > windowCapacity {
                recentFrameRMS.removeFirst(recentFrameRMS.count - windowCapacity)
            }
            if recentFrameCrestFactors.count > windowCapacity {
                recentFrameCrestFactors.removeFirst(recentFrameCrestFactors.count - windowCapacity)
            }
            if recentFrameSpectralShapes.count > windowCapacity {
                recentFrameSpectralShapes.removeFirst(recentFrameSpectralShapes.count - windowCapacity)
            }
            if recentFrameSpectralFlatness.count > windowCapacity {
                recentFrameSpectralFlatness.removeFirst(recentFrameSpectralFlatness.count - windowCapacity)
            }
        }

        if !isSpeaking {
            if rms >= effOnset {
                consecutiveOnsetFrames += 1
                onsetAccumulatedSeconds += frameDuration
                let triggered: Bool
                if let requiredDuration = onsetDurationSeconds {
                    triggered = (onsetAccumulatedSeconds + 1e-6) >= requiredDuration
                } else {
                    triggered = consecutiveOnsetFrames >= onsetFramesRequired
                }

                if triggered {
                    isSpeaking = true
                    silenceDuration = 0
                    activeSpeechPeakRMS = rms
                    utterancePeakRMS = rms
                    speechBuffer.removeAll(keepingCapacity: true)
                    if useTimePreRoll {
                        speechBuffer.append(contentsOf: preRollSamples)
                        preRollSamples.removeAll(keepingCapacity: true)
                    } else {
                        for frame in preRollFrames {
                            speechBuffer.append(contentsOf: frame)
                        }
                        preRollFrames.removeAll(keepingCapacity: true)
                    }
                    speechBuffer.append(contentsOf: monoSamples)
                    accumulatedDuration = Double(speechBuffer.count) / sampleRate
                    activeSpeechDuration = frameDuration
                    return .speechStarted
                } else {
                    if useTimePreRoll {
                        preRollSamples.append(contentsOf: monoSamples)
                        let cap = maxPreRollSampleCount + maxOnsetCarrySamples + monoSamples.count
                        if cap > 0 && preRollSamples.count > cap {
                            preRollSamples.removeFirst(preRollSamples.count - cap)
                        }
                    } else {
                        preRollFrames.append(monoSamples)
                        if preRollFrames.count > maxPreRollFrames {
                            preRollFrames.removeFirst(preRollFrames.count - maxPreRollFrames)
                        }
                    }
                    return .none
                }
            } else {
                consecutiveOnsetFrames = 0
                onsetAccumulatedSeconds = 0
                if adaptiveNoiseFloor {
                    let clampedSample = min(rms, maxAdaptiveNoiseFloor)
                    // Converge quickly during the first ~300 ms of quiet audio so real room/fan noise
                    // is learned immediately instead of triggering false onset on ambient background.
                    // Allow gentle downward recovery when moving to a quieter environment.
                    let alpha: Float
                    if noiseFloorWarmupFrames < 15 {
                        alpha = 0.25
                    } else if clampedSample < estimatedNoiseFloor {
                        alpha = 0.08
                    } else {
                        alpha = 0.05
                    }
                    estimatedNoiseFloor = estimatedNoiseFloor * (1.0 - alpha) + clampedSample * alpha
                    noiseFloorWarmupFrames += 1
                }
                if useTimePreRoll {
                    if maxPreRollSampleCount > 0 {
                        preRollSamples.append(contentsOf: monoSamples)
                        if preRollSamples.count > maxPreRollSampleCount {
                            preRollSamples.removeFirst(preRollSamples.count - maxPreRollSampleCount)
                        }
                    }
                } else {
                    preRollFrames.append(monoSamples)
                    if preRollFrames.count > maxPreRollFrames {
                        preRollFrames.removeFirst(preRollFrames.count - maxPreRollFrames)
                    }
                }
                return .none
            }
        }

        // Currently in active speech
        speechBuffer.append(contentsOf: monoSamples)
        accumulatedDuration += frameDuration
        activeSpeechDuration += frameDuration
        activeSpeechPeakRMS = max(rms, activeSpeechPeakRMS * 0.985)
        utterancePeakRMS = max(utterancePeakRMS, rms)

        if adaptiveNoiseFloor {
            let maxFloor = maxAdaptiveNoiseFloor
            let trailCount = max(16, Int((0.64 / max(frameDuration, 0.01)).rounded()))
            let minActiveTrailDuration = Double(trailCount) * frameDuration
            if activeSpeechDuration + 1e-6 >= minActiveTrailDuration,
               recentFrameRMS.count >= trailCount,
               recentFrameCrestFactors.count >= trailCount
            {
                let sortedTrail = recentFrameRMS.suffix(trailCount).sorted()
                let countMinusOne = sortedTrail.count - 1
                let trailP10 = sortedTrail[max(0, Int(Double(countMinusOne) * 0.10))]
                let trailP50 = sortedTrail[sortedTrail.count / 2]
                let trailP70 = sortedTrail[min(countMinusOne, Int(Double(countMinusOne) * 0.70))]
                let trailP80 = sortedTrail[min(countMinusOne, Int(Double(countMinusOne) * 0.80))]
                let trailP90 = sortedTrail[min(countMinusOne, Int(Double(countMinusOne) * 0.90))]
                let trailCrestSlice = recentFrameCrestFactors.suffix(trailCount)
                let trailMeanCrest = trailCrestSlice.reduce(Float(0), +) / Float(trailCrestSlice.count)
                // Path A: Stationary broadband post-speech noise plateau holding VAD above release.
                // Requires elevated lower envelope, tight quantile spread, broadband crest factor,
                // drop from peak, AND gain-invariant spectral stationarity + non-tonality so fluent
                // connected speech tails never poison the floor. Never synthetically jumps silenceDuration.
                if trailP10 >= max(releaseThreshold, estimatedNoiseFloor * 0.50),
                   trailP80 >= currentEffectiveReleaseThreshold,
                   utterancePeakRMS >= max(onsetThreshold * 2.5, trailP50 * 2.0),
                   trailP90 <= utterancePeakRMS * 0.35,
                   trailP80 <= max(trailP10 * 3.0, 0.001),
                   trailP90 <= max(trailP10 * 3.5, 0.0015),
                   trailMeanCrest >= 1.75,
                   trailP70 <= maxFloor,
                   isSpectrallyStationaryNoise(windowLength: trailCount)
                {
                    let targetFloor = min(maxFloor, min(trailP70 * 0.95, trailP10 * 2.2))
                    if targetFloor > estimatedNoiseFloor {
                        estimatedNoiseFloor = max(
                            estimatedNoiseFloor,
                            estimatedNoiseFloor * 0.70 + targetFloor * 0.30
                        )
                    }
                }
            }

            // Path B: Stationary jittery broadband ambient room noise without speech.
            let humCount = max(20, Int((1.5 / max(frameDuration, 0.01)).rounded()))
            let minActiveHumDuration = Double(humCount) * frameDuration
            if activeSpeechDuration + 1e-6 >= minActiveHumDuration,
               recentFrameRMS.count >= humCount,
               recentFrameCrestFactors.count >= humCount
            {
                let sorted = recentFrameRMS.suffix(humCount).sorted()
                let p10 = sorted[max(0, Int(Double(sorted.count - 1) * 0.10))]
                let p75 = sorted[min(sorted.count - 1, Int(Double(sorted.count - 1) * 0.75))]
                let p90 = sorted[min(sorted.count - 1, Int(Double(sorted.count - 1) * 0.90))]
                let crestSlice = recentFrameCrestFactors.suffix(humCount)
                let meanCrest = crestSlice.reduce(Float(0), +) / Float(crestSlice.count)
                if p10 >= max(releaseThreshold, estimatedNoiseFloor * 0.50),
                   p75 <= maxFloor,
                   p90 <= max(p10 * 2.6, 0.0008),
                   p75 > estimatedNoiseFloor * 1.25,
                   meanCrest >= 1.75,
                   isSpectrallyStationaryNoise(windowLength: humCount)
                {
                    let targetFloor = min(maxFloor, min(p75 * 0.90, p10 * 1.8))
                    if targetFloor > estimatedNoiseFloor {
                        estimatedNoiseFloor = max(estimatedNoiseFloor, targetFloor)
                    }
                }
            }
        }

        let dynamicEffRelease = currentEffectiveReleaseThreshold
        let dynamicEffOnset = currentEffectiveOnsetThreshold
        if rms >= dynamicEffRelease {
            if silenceDuration == 0 || rms >= dynamicEffOnset || analysisFrameSeconds == nil {
                silenceDuration = 0
                preEncodeEmittedForCurrentSilence = false
                hasActivePreEncodeSnapshot = false
                maxTrailingSpeechProbSincePreEncode = 0
                consecutiveSubOnsetResumeFrames = 0
            } else {
                consecutiveSubOnsetResumeFrames += 1
                if consecutiveSubOnsetResumeFrames >= 2 {
                    silenceDuration = 0
                    preEncodeEmittedForCurrentSilence = false
                    hasActivePreEncodeSnapshot = false
                    maxTrailingSpeechProbSincePreEncode = 0
                    consecutiveSubOnsetResumeFrames = 0
                }
            }
        } else {
            consecutiveSubOnsetResumeFrames = 0
            silenceDuration += frameDuration
        }

        if silenceDuration >= hangoverSeconds || accumulatedDuration >= maxUtteranceSeconds {
            let completedByHangover = (silenceDuration >= hangoverSeconds)
            lastCompletionReason = completedByHangover ? .hangover : .maxDuration
            lastUtteranceHangoverMs = completedByHangover ? (silenceDuration * 1000.0) : 0.0
            let completionNoiseCeiling = max(0.004, max(releaseThreshold, estimatedNoiseFloor * 1.5) * 1.15)
            lastPreEncodeMaxTrailingRMS = hasActivePreEncodeSnapshot
                ? min(preEncodeNoiseFloorCeiling, completionNoiseCeiling)
                : completionNoiseCeiling
            lastUtteranceTrailingSafeForPreEncode = true
            let completed = speechBuffer
            resetSpeechSegmentOnly()
            return .utteranceComplete(completed)
        }

        return .speechContinuing
    }

    /// Returns a snapshot of the active utterance buffer once per silence pause so Mel+Encoder
    /// can run speculatively during the trailing VAD hangover window. Resets automatically if
    /// the speaker resumes talking before hangover completes.
    public mutating func takePreEncodeCandidateIfReady(
        minSilenceSeconds: Double = 0.25,
        minSpeechSeconds: Double = 0.35
    ) -> [Float]? {
        guard isSpeaking,
              !preEncodeEmittedForCurrentSilence,
              silenceDuration >= minSilenceSeconds,
              accumulatedDuration >= minSpeechSeconds,
              !speechBuffer.isEmpty
        else {
            return nil
        }
        preEncodeEmittedForCurrentSilence = true
        hasActivePreEncodeSnapshot = true
        maxTrailingSpeechProbSincePreEncode = 0
        preEncodeNoiseFloorCeiling = max(0.004, max(releaseThreshold, estimatedNoiseFloor * 1.5) * 1.15)
        lastPreEncodeMaxTrailingRMS = preEncodeNoiseFloorCeiling
        return speechBuffer
    }

    /// Flushes any buffered speech immediately (e.g., when hotkey is toggled off).
    public mutating func flush() -> [Float]? {
        if isSpeaking && !pendingSubFrameSamples.isEmpty {
            speechBuffer.append(contentsOf: pendingSubFrameSamples)
            pendingSubFrameSamples.removeAll(keepingCapacity: false)
            pendingSubFrameControlSamples.removeAll(keepingCapacity: false)
        }
        guard !speechBuffer.isEmpty else {
            reset()
            return nil
        }
        let completed = speechBuffer
        reset()
        lastCompletionReason = .flushed
        lastUtteranceHangoverMs = 0.0
        lastUtteranceTrailingSafeForPreEncode = false
        return completed
    }

    /// Resets active utterance state after emitting a completed segment while preserving
    /// learned ambient noise floor and any partial sub-frame remainder.
    private mutating func resetSpeechSegmentOnly() {
        consecutiveOnsetFrames = 0
        onsetAccumulatedSeconds = 0
        isSpeaking = false
        silenceDuration = 0
        accumulatedDuration = 0
        activeSpeechDuration = 0
        activeSpeechPeakRMS = 0
        utterancePeakRMS = 0
        consecutiveSubOnsetResumeFrames = 0
        preEncodeEmittedForCurrentSilence = false
        hasActivePreEncodeSnapshot = false
        maxTrailingSpeechProbSincePreEncode = 0
        preRollFrames.removeAll(keepingCapacity: false)
        preRollSamples.removeAll(keepingCapacity: false)
        speechBuffer.removeAll(keepingCapacity: false)
    }

    /// Resets active utterance and pending buffers while preserving the learned ambient room
    /// noise floor across focus switches or mic re-opens in the same environment.
    public mutating func resetUtterancePreservingNoiseFloor() {
        consecutiveOnsetFrames = 0
        onsetAccumulatedSeconds = 0
        isSpeaking = false
        silenceDuration = 0
        accumulatedDuration = 0
        activeSpeechDuration = 0
        activeSpeechPeakRMS = 0
        utterancePeakRMS = 0
        consecutiveSubOnsetResumeFrames = 0
        preEncodeEmittedForCurrentSilence = false
        hasActivePreEncodeSnapshot = false
        maxTrailingSpeechProbSincePreEncode = 0
        lastSpeechProbability = 0
        lastUtteranceTrailingSafeForPreEncode = true
        preRollFrames.removeAll(keepingCapacity: false)
        preRollSamples.removeAll(keepingCapacity: false)
        pendingSubFrameSamples.removeAll(keepingCapacity: false)
        pendingSubFrameControlSamples.removeAll(keepingCapacity: false)
        speechBuffer.removeAll(keepingCapacity: false)
        lastCompletionReason = .none
        lastUtteranceHangoverMs = 0.0
        neuralScorer?.resetState()
    }

    public mutating func reset() {
        resetUtterancePreservingNoiseFloor()
        recentFrameRMS.removeAll(keepingCapacity: false)
        recentFrameCrestFactors.removeAll(keepingCapacity: false)
        recentFrameSpectralShapes.removeAll(keepingCapacity: false)
        recentFrameSpectralFlatness.removeAll(keepingCapacity: false)
        estimatedNoiseFloor = 0.0005
        noiseFloorWarmupFrames = 0
    }

    private mutating func appendPreRoll(
        monoSamples: [Float],
        useTimePreRoll: Bool,
        maxPreRollSampleCount: Int,
        maxPreRollFrames: Int
    ) {
        if useTimePreRoll {
            if maxPreRollSampleCount > 0 {
                preRollSamples.append(contentsOf: monoSamples)
                if preRollSamples.count > maxPreRollSampleCount {
                    preRollSamples.removeFirst(preRollSamples.count - maxPreRollSampleCount)
                }
            }
        } else {
            preRollFrames.append(monoSamples)
            if preRollFrames.count > maxPreRollFrames {
                preRollFrames.removeFirst(preRollFrames.count - maxPreRollFrames)
            }
        }
    }

    private func isSpectrallyStationaryNoise(windowLength: Int) -> Bool {
        guard windowLength > 0,
              recentFrameSpectralShapes.count >= windowLength,
              recentFrameSpectralFlatness.count >= windowLength
        else {
            return false
        }
        let shapes = recentFrameSpectralShapes.suffix(windowLength)
        let flatnesses = recentFrameSpectralFlatness.suffix(windowLength)
        let bandCount = 6
        var meanVec = [Float](repeating: 0, count: bandCount)
        for vec in shapes {
            for b in 0..<bandCount {
                meanVec[b] += vec[b]
            }
        }
        let invN = 1.0 / Float(windowLength)
        for b in 0..<bandCount { meanVec[b] *= invN }

        var sumDev: Float = 0
        for vec in shapes {
            var sq: Float = 0
            for b in 0..<bandCount {
                let d = vec[b] - meanVec[b]
                sq += d * d
            }
            sumDev += sqrt(sq / Float(bandCount))
        }
        let meanDev = sumDev * invN
        let meanFlatness = flatnesses.reduce(Float(0), +) * invN
        return meanDev <= 0.72 && meanFlatness >= 0.12
    }

    private static let fftWindowSize = 256
    private static let hannWindow: [Double] = {
        let n = fftWindowSize
        return (0..<n).map { i in 0.5 * (1.0 - cos(2.0 * Double.pi * Double(i) / Double(n - 1))) }
    }()

    /// Gain-invariant 6-band log-spectral shape vector + speech-band spectral flatness (Wiener entropy).
    private static func computeSpectralSummary(
        monoSamples: [Float],
        sampleRate: Double
    ) -> (shape: [Float], flatness: Float) {
        let n = fftWindowSize
        guard monoSamples.count >= 16, sampleRate.isFinite, sampleRate > 0 else {
            return ([Float](repeating: 0, count: 6), 0.0)
        }
        let usable = min(n, monoSamples.count)
        var mean: Double = 0
        for i in 0..<usable {
            let s = monoSamples[i]
            if s.isFinite { mean += Double(s) }
        }
        mean /= Double(usable)

        var real = [Double](repeating: 0, count: n)
        var imag = [Double](repeating: 0, count: n)
        for i in 0..<usable {
            let s = monoSamples[i]
            let centered = (s.isFinite ? Double(s) : 0.0) - mean
            real[i] = centered * hannWindow[i]
        }

        // In-place radix-2 Cooley-Tukey FFT (256-pt)
        var j = 0
        for i in 1..<n {
            var bit = n >> 1
            while (j & bit) != 0 {
                j ^= bit
                bit >>= 1
            }
            j ^= bit
            if i < j {
                real.swapAt(i, j)
                imag.swapAt(i, j)
            }
        }
        var length = 2
        while length <= n {
            let half = length >> 1
            let angle = -2.0 * Double.pi / Double(length)
            let wLenR = cos(angle)
            let wLenI = sin(angle)
            var i = 0
            while i < n {
                var wR = 1.0
                var wI = 0.0
                for k in 0..<half {
                    let uIdx = i + k
                    let vIdx = uIdx + half
                    let vR = real[vIdx] * wR - imag[vIdx] * wI
                    let vI = real[vIdx] * wI + imag[vIdx] * wR
                    real[vIdx] = real[uIdx] - vR
                    imag[vIdx] = imag[uIdx] - vI
                    real[uIdx] += vR
                    imag[uIdx] += vI
                    let nextWR = wR * wLenR - wI * wLenI
                    wI = wR * wLenI + wI * wLenR
                    wR = nextWR
                }
                i += length
            }
            length <<= 1
        }

        let numBins = n / 2 + 1
        var power = [Double](repeating: 0, count: numBins)
        var totalPower = 1e-18
        for k in 0..<numBins {
            let p = real[k] * real[k] + imag[k] * imag[k]
            power[k] = p
            totalPower += p
        }

        // 6 bands mapped proportionally to Nyquist (matches 0-250, 250-500, 500-1k, 1k-2k, 2k-4k, 4k-8k at 16 kHz)
        let bandEdges: [(Int, Int)] = [(0, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, numBins)]
        var logBands = [Double](repeating: 0, count: 6)
        var logMean = 0.0
        for b in 0..<6 {
            var bandSum = 0.0
            let (lo, hi) = bandEdges[b]
            for k in lo..<hi { bandSum += power[k] }
            let val = log((bandSum / totalPower) + 1e-8)
            logBands[b] = val
            logMean += val
        }
        logMean /= 6.0
        let shape = logBands.map { Float($0 - logMean) }

        // Speech-band spectral flatness (250 Hz .. min(4000 Hz, 0.9 * Nyquist))
        let binHz = sampleRate / Double(n)
        let loBin = max(1, min(numBins - 2, Int((250.0 / binHz).rounded())))
        let hiHz = min(4000.0, sampleRate * 0.45)
        let hiBin = max(loBin + 1, min(numBins, Int((hiHz / binHz).rounded())))
        var logSum = 0.0
        var linSum = 0.0
        let count = hiBin - loBin
        for k in loBin..<hiBin {
            let p = max(power[k], 1e-18)
            logSum += log(p)
            linSum += p
        }
        let flatness = (linSum > 0 && count > 0)
            ? Float(exp(logSum / Double(count)) / (linSum / Double(count)))
            : 0.0
        return (shape, flatness.isFinite ? max(0.0, min(1.0, flatness)) : 0.0)
    }

    public static func computeRMS(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        var sumSquares: Float = 0
        for s in samples {
            sumSquares += s * s
        }
        return sqrt(sumSquares / Float(samples.count))
    }

    public static func extractMonoFloatSamples(from buffer: AVAudioPCMBuffer) -> [Float] {
        guard let channelData = buffer.floatChannelData else { return [] }
        let frameCount = Int(buffer.frameLength)
        guard frameCount > 0 else { return [] }
        let channelCount = Int(buffer.format.channelCount)
        if channelCount <= 1 {
            return Array(UnsafeBufferPointer(start: channelData[0], count: frameCount))
        }
        var mono = [Float](repeating: 0, count: frameCount)
        let invChannels = 1.0 / Float(channelCount)
        for ch in 0..<channelCount {
            let ptr = channelData[ch]
            for i in 0..<frameCount {
                mono[i] += ptr[i] * invChannels
            }
        }
        return mono
    }
}

/// Deterministic full-utterance audio buffer for hotkey-delimited manual toggle dictation.
/// Captures all mono audio from start-hotkey to stop-hotkey without premature mid-thought VAD cutoffs
/// or dropping quiet voices, while rejecting pure digital silence and enforcing a memory safety cap.
public struct ManualUtteranceRecorder: Sendable {
    public let silencePeakFloor: Float
    public let maxDurationSeconds: Double

    private var samples: [Float] = []
    private var peakAmplitude: Float = 0
    private var accumulatedDuration: Double = 0

    public init(
        silencePeakFloor: Float = 0.0015,
        maxDurationSeconds: Double = 120.0
    ) {
        self.silencePeakFloor = max(0, silencePeakFloor)
        self.maxDurationSeconds = max(1.0, maxDurationSeconds)
    }

    public var isEmpty: Bool { samples.isEmpty }
    public var durationSeconds: Double { accumulatedDuration }
    public var maxAmplitude: Float { peakAmplitude }
    public var hasAudibleSignal: Bool { peakAmplitude >= silencePeakFloor && !samples.isEmpty }

    /// Appends mono samples while within `maxDurationSeconds`. Returns true when new audio was recorded.
    @discardableResult
    public mutating func append(monoSamples: [Float], sampleRate: Double) -> Bool {
        guard !monoSamples.isEmpty, sampleRate > 0 else { return false }
        let remainingSeconds = maxDurationSeconds - accumulatedDuration
        guard remainingSeconds > 0 else { return false }

        let maxAllowedSamples = max(1, Int((remainingSeconds * sampleRate).rounded(.down)))
        let sliceCount = min(monoSamples.count, maxAllowedSamples)
        let slice = monoSamples.prefix(sliceCount)

        for s in slice {
            let a = abs(s)
            if a > peakAmplitude { peakAmplitude = a }
        }
        samples.append(contentsOf: slice)
        accumulatedDuration += Double(sliceCount) / sampleRate
        return true
    }

    /// Flushes and resets the buffer. Returns `nil` if empty or pure digital silence below `silencePeakFloor`.
    public mutating func flush() -> [Float]? {
        defer { reset() }
        guard !samples.isEmpty, peakAmplitude >= silencePeakFloor else {
            return nil
        }
        return samples
    }

    public mutating func reset() {
        samples.removeAll(keepingCapacity: false)
        peakAmplitude = 0
        accumulatedDuration = 0
    }
}

/// Shared voice-processing DSP utilities matching the Codex / Command Code local talk pipeline:
/// - RMS normalization (`target_rms_dbfs = -20`, `max_gain = 4`, `ceiling = 0.98`) from `vad_recorder.py`
/// - Digital-silence hallucination guard (`max(abs) >= 1e-4`) from `whisper_stt.py`
/// - 6 ms onset/offset WAV fade-in/out anti-pop ramp from `tts_backends.sh`
/// - ~180-character sentence/paragraph chunking for low-latency streaming Supertonic playback
public enum AudioSignalProcessor {
    public static func hasAudiblePeak(_ samples: [Float], minPeak: Float = 1e-4) -> Bool {
        guard !samples.isEmpty else { return false }
        var peak: Float = 0
        for s in samples {
            guard s.isFinite else { continue }
            let a = abs(s)
            if a > peak { peak = a }
        }
        return peak >= minPeak
    }

    /// Rejects isolated transient clicks, keystrokes, or breaths that have a brief amplitude spike
    /// without sustained vocal energy, while retaining short real spoken words (e.g. "Yes", "Do it").
    public static func hasSustainedSpeech(
        _ samples: [Float],
        sampleRate: Double = 16_000.0,
        minActiveSeconds: Double = 0.16,
        frameRMSFloor: Float = 0.006,
        minPeak: Float = 0.004
    ) -> Bool {
        guard !samples.isEmpty, sampleRate.isFinite, sampleRate > 0 else { return false }
        guard hasAudiblePeak(samples, minPeak: minPeak) else { return false }

        let windowSamples = max(1, Int((sampleRate * 0.020).rounded()))
        let minActiveFrames = max(1, Int((minActiveSeconds / 0.020).rounded(.up)))
        var activeFrames = 0
        var idx = 0
        while idx < samples.count {
            let end = min(idx + windowSamples, samples.count)
            let count = end - idx
            var sumSq: Float = 0
            for i in idx..<end {
                let s = samples[i]
                if s.isFinite { sumSq += s * s }
            }
            let rms = sqrt(sumSq / Float(count))
            if rms >= frameRMSFloor {
                activeFrames += 1
                if activeFrames >= minActiveFrames {
                    return true
                }
            }
            idx = end
        }
        return false
    }

    public static func normalizeRMS(
        _ samples: [Float],
        targetRMSdBFS: Float = -20.0,
        maxGain: Float = 4.0,
        ceiling: Float = 0.98
    ) -> [Float] {
        guard !samples.isEmpty else { return [] }
        var sumSq: Double = 0
        for s in samples {
            let d = Double(s)
            sumSq += d * d
        }
        let rms = sqrt(sumSq / Double(samples.count))
        guard rms.isFinite, rms >= 1e-10 else {
            return samples
        }
        let target = pow(10.0, Double(targetRMSdBFS) / 20.0)
        let gain = Float(min(Double(maxGain), target / rms))
        let limit = abs(ceiling)
        return samples.map { max(-limit, min(limit, $0 * gain)) }
    }

    /// Speech-aware active-RMS normalization for ASR frontends (Whisper & Qwen3-ASR).
    /// Removes DC offset, estimates active speech RMS over 20 ms frames (ignoring pre-roll and
    /// hangover silence padding), and boosts quiet off-axis microphone recordings toward
    /// `targetRMSdBFS` while clamping both true peak (`ceiling`) and background noise floor
    /// (`maxAmplifiedNoiseFloor`).
    public static func normalizeSpeechForASR(
        _ samples: [Float],
        sampleRate: Double = 16_000.0,
        targetRMSdBFS: Float = -20.0,
        maxGain: Float = 14.0,
        ceiling: Float = 0.95,
        minPeakToBoost: Float = 0.002,
        bypassActiveRMSAbove: Float = 0.08,
        maxAmplifiedNoiseFloor: Float = 0.020
    ) -> [Float] {
        guard !samples.isEmpty else { return [] }

        var sum: Double = 0
        var centered = [Float](repeating: 0, count: samples.count)
        for i in 0..<samples.count {
            let s = samples[i]
            let clean: Float = s.isFinite ? s : 0
            centered[i] = clean
            sum += Double(clean)
        }
        let mean = Float(sum / Double(samples.count))
        var peak: Float = 0
        for i in 0..<centered.count {
            let v = centered[i] - mean
            centered[i] = v
            let a = abs(v)
            if a > peak { peak = a }
        }
        guard peak >= minPeakToBoost else {
            return centered
        }

        let safeRate = max(1_000.0, sampleRate.isFinite ? sampleRate : 16_000.0)
        let win = max(1, Int((safeRate * 0.020).rounded()))
        var frameRMS: [Float] = []
        frameRMS.reserveCapacity((centered.count + win - 1) / win)
        var idx = 0
        while idx < centered.count {
            let end = min(idx + win, centered.count)
            let count = end - idx
            var sumSq: Double = 0
            for i in idx..<end {
                let d = Double(centered[i])
                sumSq += d * d
            }
            frameRMS.append(Float(sqrt(sumSq / Double(count))))
            idx = end
        }
        guard !frameRMS.isEmpty else { return centered }

        let sorted = frameRMS.sorted()
        let p10Idx = Int(0.10 * Double(sorted.count - 1))
        let p90Idx = Int(0.90 * Double(sorted.count - 1))
        let p10 = sorted[p10Idx]
        let p90 = sorted[p90Idx]

        let activeThreshold = max(0.0025, min(p10 * 2.5, p90 * 0.40))
        let activeFrames = frameRMS.filter { $0 >= activeThreshold }
        let selectedFrames: [Float]
        if !activeFrames.isEmpty {
            selectedFrames = activeFrames
        } else {
            let topStart = Int(0.75 * Double(sorted.count - 1))
            selectedFrames = Array(sorted[topStart...])
        }

        var activeSumSq: Double = 0
        for r in selectedFrames {
            let d = Double(r)
            activeSumSq += d * d
        }
        let activeRMS = sqrt(activeSumSq / Double(selectedFrames.count))
        guard activeRMS.isFinite, activeRMS >= 1e-10, activeRMS < Double(bypassActiveRMSAbove) else {
            return centered
        }

        let target = pow(10.0, Double(targetRMSdBFS) / 20.0)
        let limit = abs(ceiling)
        var gain = min(Double(max(1.0, maxGain)), target / activeRMS)
        gain = min(gain, Double(limit) / Double(peak))
        if p10 > 0.0005 && p90 > p10 * 2.0 {
            gain = min(gain, Double(maxAmplifiedNoiseFloor) / Double(p10))
        }
        guard gain > 1.02 else {
            return centered
        }

        let gainF = Float(gain)
        for i in 0..<centered.count {
            centered[i] = max(-limit, min(limit, centered[i] * gainF))
        }
        return centered
    }

    /// Applies a short linear fade-in/fade-out ramp in place to PCM16 little-endian WAV bytes
    /// to eliminate onset/offset clicks on neural TTS chunks (e.g., Supertonic 3).
    public static func applyFadeEdgesPCM16WAV(_ wavData: Data, fadeMs: Double = 6.0) -> Data {
        guard fadeMs > 0, wavData.count >= 44 else { return wavData }
        guard String(data: wavData.subdata(in: 0..<4), encoding: .ascii) == "RIFF",
              String(data: wavData.subdata(in: 8..<12), encoding: .ascii) == "WAVE"
        else {
            return wavData
        }

        // Parse fmt & data subchunks cleanly (handles non-44-byte extended RIFF headers too).
        var offset = 12
        var channels = 1
        var sampleRate = 16_000
        var bitsPerSample = 16
        var audioFormat = 1
        var dataOffset: Int?
        var dataSize = 0

        while offset + 8 <= wavData.count {
            let id = String(data: wavData.subdata(in: offset..<(offset + 4)), encoding: .ascii) ?? ""
            let chunkSize = Int(wavData.subdata(in: (offset + 4)..<(offset + 8)).withUnsafeBytes {
                $0.load(as: UInt32.self).littleEndian
            })
            let bodyStart = offset + 8
            guard bodyStart + chunkSize <= wavData.count else { break }

            if id == "fmt ", chunkSize >= 16 {
                audioFormat = Int(wavData.subdata(in: bodyStart..<(bodyStart + 2)).withUnsafeBytes { $0.load(as: UInt16.self).littleEndian })
                channels = max(1, Int(wavData.subdata(in: (bodyStart + 2)..<(bodyStart + 4)).withUnsafeBytes { $0.load(as: UInt16.self).littleEndian }))
                sampleRate = max(1, Int(wavData.subdata(in: (bodyStart + 4)..<(bodyStart + 8)).withUnsafeBytes { $0.load(as: UInt32.self).littleEndian }))
                bitsPerSample = Int(wavData.subdata(in: (bodyStart + 14)..<(bodyStart + 16)).withUnsafeBytes { $0.load(as: UInt16.self).littleEndian })
            } else if id == "data" {
                dataOffset = bodyStart
                dataSize = chunkSize
                break
            }

            offset = bodyStart + chunkSize + (chunkSize & 1)
        }

        guard audioFormat == 1, bitsPerSample == 16, let pcmStart = dataOffset, dataSize >= 4 else {
            return wavData
        }

        let totalSamples = dataSize / 2
        let fadeSamples = Int(Double(sampleRate) * fadeMs / 1000.0) * channels
        guard fadeSamples > 0, totalSamples > fadeSamples * 2 else {
            return wavData
        }

        var out = wavData
        out.withUnsafeMutableBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return }
            let pcmPtr = base.advanced(by: pcmStart).assumingMemoryBound(to: Int16.self)
            for i in 0..<fadeSamples {
                let g = Double(i) / Double(fadeSamples)
                let head = Int16(clamping: Int((Double(Int16(littleEndian: pcmPtr[i])) * g).rounded()))
                let tailIdx = totalSamples - 1 - i
                let tail = Int16(clamping: Int((Double(Int16(littleEndian: pcmPtr[tailIdx])) * g).rounded()))
                pcmPtr[i] = head.littleEndian
                pcmPtr[tailIdx] = tail.littleEndian
            }
        }
        return out
    }

    /// Splits spoken replies into sentence-aware chunks with a fast, compact Chunk 0 for minimal
    /// time-to-first-audio (TTFA) while packing subsequent chunks up to `maxCharacters` so pipelined
    /// synthesis keeps pace with playback. Default `maxCharacters = 114` keeps every chunk strictly
    /// inside Supertonic 3's prewarmed `t128_l128` bucket (accounting for `<xx>...</xx>` tags + `.`),
    /// and default `firstChunkTargetCharacters = 52` targets the ultra-fast `t64_l64` bucket.
    public static func splitForSpokenChunks(
        _ text: String,
        maxCharacters: Int = 114,
        firstChunkTargetCharacters: Int? = 52
    ) -> [String] {
        splitForSpokenChunksWithPauses(
            text,
            maxCharacters: maxCharacters,
            firstChunkTargetCharacters: firstChunkTargetCharacters
        ).map(\.text)
    }

    /// Structure-aware spoken chunker preserving titles/headings, paragraph breaks, and list items
    /// while attaching natural pause boundaries after each chunk. Never merges across structural
    /// boundaries, keeping every chunk strictly `<= maxCharacters` (min 40) and marking the final
    /// chunk with `.endOfText`.
    public static func splitForSpokenChunksWithPauses(
        _ text: String,
        maxCharacters: Int = 114,
        firstChunkTargetCharacters: Int? = 52
    ) -> [SpokenTextChunk] {
        let blocks = parseSpokenBlocks(text)
        guard !blocks.isEmpty else { return [] }

        let steadyLimit = max(40, maxCharacters)
        let firstTarget = firstChunkTargetCharacters.map { max(24, min($0, steadyLimit)) }

        var output: [SpokenTextChunk] = []

        for (blockIdx, block) in blocks.enumerated() {
            let sentences = splitParagraphIntoSentences(block.text)
            guard !sentences.isEmpty else { continue }

            let isLastBlock = (blockIdx == blocks.count - 1)
            let trailingBoundary: SpokenChunkBoundary
            if isLastBlock {
                trailingBoundary = .endOfText
            } else if block.isHeading {
                trailingBoundary = .heading
            } else if block.followedByBlankLine {
                trailingBoundary = .paragraph
            } else {
                trailingBoundary = .lineBreak
            }

            let isFirstBlock = output.isEmpty
            var blockPieces: [(text: String, boundary: SpokenChunkBoundary)] = []
            var remainingSentences: [String] = []

            if isFirstBlock {
                // Fast-First-Chunk (Chunk 0): prioritize lowest TTFA + natural prosody within this block only.
                var firstSentence = sentences[0]
                var idx = 1
                let tinyMergeLimit = firstTarget ?? steadyLimit
                while firstSentence.count < 16 && idx < sentences.count {
                    let candidate = firstSentence + " " + sentences[idx]
                    if candidate.count <= tinyMergeLimit {
                        firstSentence = candidate
                        idx += 1
                    } else {
                        break
                    }
                }
                if idx < sentences.count {
                    remainingSentences.append(contentsOf: sentences[idx...])
                }

                if firstSentence.count <= steadyLimit {
                    if let target = firstTarget, firstSentence.count > target {
                        let allowComma = firstSentence.count > max(target + 24, 80)
                        if let split = splitAtClauseBoundary(
                            firstSentence,
                            minPrefixLength: 24,
                            maxPrefixLength: target,
                            allowComma: allowComma
                        ) {
                            blockPieces.append((text: split.prefix, boundary: .continuation))
                            if !split.remainder.isEmpty {
                                remainingSentences.insert(split.remainder, at: 0)
                            }
                        } else {
                            blockPieces.append((text: firstSentence, boundary: .sentence))
                        }
                    } else {
                        blockPieces.append((text: firstSentence, boundary: .sentence))
                    }
                } else {
                    let split: (prefix: String, remainder: String)
                    if let target = firstTarget,
                       let fastClause = splitAtClauseBoundary(
                           firstSentence,
                           minPrefixLength: 24,
                           maxPrefixLength: target,
                           allowComma: true
                       )
                    {
                        split = fastClause
                    } else if let steadyClause = splitAtClauseBoundary(
                        firstSentence,
                        minPrefixLength: 24,
                        maxPrefixLength: steadyLimit,
                        allowComma: true
                    ) {
                        split = steadyClause
                    } else {
                        split = splitAtWordOrHardLimit(firstSentence, maxCharacters: steadyLimit)
                    }
                    blockPieces.append((text: split.prefix, boundary: .continuation))
                    if !split.remainder.isEmpty {
                        remainingSentences.insert(split.remainder, at: 0)
                    }
                }
            } else {
                remainingSentences = sentences
            }

            // Pipelined steady chunks strictly within this block.
            var buffer = ""
            var bufferBoundary: SpokenChunkBoundary = .sentence
            for item in remainingSentences {
                let trimmed = item.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { continue }

                if trimmed.count > steadyLimit {
                    if !buffer.isEmpty {
                        blockPieces.append((text: buffer, boundary: bufferBoundary))
                        buffer = ""
                    }
                    let slices = splitOversizedSegment(trimmed, maxCharacters: steadyLimit)
                    for (sliceIdx, slice) in slices.enumerated() {
                        let isLastSlice = (sliceIdx == slices.count - 1)
                        blockPieces.append((text: slice, boundary: isLastSlice ? .sentence : .continuation))
                    }
                    continue
                }

                if buffer.isEmpty {
                    buffer = trimmed
                    bufferBoundary = .sentence
                } else if buffer.count + 1 + trimmed.count <= steadyLimit {
                    buffer += " " + trimmed
                    bufferBoundary = .sentence
                } else {
                    blockPieces.append((text: buffer, boundary: bufferBoundary))
                    buffer = trimmed
                    bufferBoundary = .sentence
                }
            }
            if !buffer.isEmpty {
                blockPieces.append((text: buffer, boundary: bufferBoundary))
            }

            guard !blockPieces.isEmpty else { continue }
            for pieceIdx in blockPieces.indices {
                let isLastInBlock = (pieceIdx == blockPieces.count - 1)
                let resolvedBoundary = isLastInBlock ? trailingBoundary : blockPieces[pieceIdx].boundary
                output.append(
                    SpokenTextChunk(
                        text: blockPieces[pieceIdx].text,
                        boundaryAfter: resolvedBoundary
                    )
                )
            }
        }

        if let lastIndex = output.indices.last, output[lastIndex].boundaryAfter != .endOfText {
            output[lastIndex] = SpokenTextChunk(
                text: output[lastIndex].text,
                boundaryAfter: .endOfText
            )
        }
        return output
    }

    private struct SpokenBlock {
        var text: String
        var isHeading: Bool
        var isListItem: Bool
        var followedByBlankLine: Bool
        var didMergeLines: Bool
    }

    private static func parseSpokenBlocks(_ text: String) -> [SpokenBlock] {
        let normalizedLineEndings = text
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
        let rawLines = normalizedLineEndings.components(separatedBy: "\n")

        var blocks: [SpokenBlock] = []
        var sawBlankLineSinceLastBlock = false

        for rawLine in rawLines {
            var line = rawLine
                .replacingOccurrences(of: #"[ \t]+"#, with: " ", options: .regularExpression)
                .trimmingCharacters(in: .whitespacesAndNewlines)

            if line.isEmpty {
                if !blocks.isEmpty {
                    blocks[blocks.count - 1].followedByBlankLine = true
                }
                sawBlankLineSinceLastBlock = true
                continue
            }

            // Strip leading blockquote markers (`> `, `> > `).
            while line.hasPrefix(">") {
                line = String(line.dropFirst()).trimmingCharacters(in: .whitespacesAndNewlines)
            }
            if line.isEmpty {
                if !blocks.isEmpty {
                    blocks[blocks.count - 1].followedByBlankLine = true
                }
                sawBlankLineSinceLastBlock = true
                continue
            }

            // Detect Setext heading underline (`===` or `---`) immediately following a single line.
            if let setextKind = classifyHorizontalOrSetextLine(line) {
                if !sawBlankLineSinceLastBlock,
                   let lastIdx = blocks.indices.last,
                   !blocks[lastIdx].isHeading,
                   !blocks[lastIdx].isListItem,
                   !blocks[lastIdx].didMergeLines,
                   (setextKind == .equals || setextKind == .hyphens)
                {
                    blocks[lastIdx].isHeading = true
                    blocks[lastIdx].followedByBlankLine = true
                } else if !blocks.isEmpty {
                    blocks[blocks.count - 1].followedByBlankLine = true
                }
                sawBlankLineSinceLastBlock = true
                continue
            }

            // Markdown ATX heading (`# Title` .. `###### Title`, optional trailing `###`).
            if let headingText = stripMarkdownATXHeading(line) {
                let cleaned = stripInlineMarkdownBold(headingText)
                if !cleaned.isEmpty {
                    if !blocks.isEmpty {
                        blocks[blocks.count - 1].followedByBlankLine = true
                    }
                    blocks.append(
                        SpokenBlock(
                            text: cleaned,
                            isHeading: true,
                            isListItem: false,
                            followedByBlankLine: false,
                            didMergeLines: false
                        )
                    )
                    sawBlankLineSinceLastBlock = false
                }
                continue
            }

            // Bullet or numbered list item (never merged with neighboring lines).
            if let bulletText = stripBulletListMarker(line) {
                let cleaned = stripInlineMarkdownBold(bulletText)
                if !cleaned.isEmpty {
                    blocks.append(
                        SpokenBlock(
                            text: cleaned,
                            isHeading: false,
                            isListItem: true,
                            followedByBlankLine: false,
                            didMergeLines: false
                        )
                    )
                    sawBlankLineSinceLastBlock = false
                }
                continue
            }

            let isNumbered = isNumberedListItem(line)
            let cleaned = stripInlineMarkdownBold(line)
            guard !cleaned.isEmpty else { continue }

            // Soft-wrapped prose unwrapping: merge only consecutive non-heading, non-list lines
            // with no blank line between them when line 1 clearly continues onto line 2.
            if !isNumbered,
               !sawBlankLineSinceLastBlock,
               let lastIdx = blocks.indices.last,
               !blocks[lastIdx].isHeading,
               !blocks[lastIdx].isListItem,
               shouldMergeSoftWrappedLine(previousLine: blocks[lastIdx].text, nextLine: cleaned)
            {
                blocks[lastIdx].text += " " + cleaned
                blocks[lastIdx].didMergeLines = true
                continue
            }

            blocks.append(
                SpokenBlock(
                    text: cleaned,
                    isHeading: false,
                    isListItem: isNumbered,
                    followedByBlankLine: false,
                    didMergeLines: false
                )
            )
            sawBlankLineSinceLastBlock = false
        }

        // Plain-text standalone title heuristic (for Safari/PDF/Notes selections without `#`).
        guard blocks.count > 1 else { return blocks }
        for idx in 0..<(blocks.count - 1) {
            if blocks[idx].isHeading || blocks[idx].isListItem || blocks[idx].didMergeLines {
                continue
            }
            if isLikelyStandaloneHeading(blocks[idx], nextBlock: blocks[idx + 1]) {
                blocks[idx].isHeading = true
            }
        }
        return blocks
    }

    private enum RuleLineKind {
        case equals
        case hyphens
        case other
    }

    private static func classifyHorizontalOrSetextLine(_ line: String) -> RuleLineKind? {
        let compact = line.filter { !$0.isWhitespace }
        guard compact.count >= 3, let first = compact.first else { return nil }
        guard first == "-" || first == "=" || first == "*" || first == "_" else { return nil }
        guard compact.allSatisfy({ $0 == first }) else { return nil }
        if first == "=" { return .equals }
        if first == "-" { return .hyphens }
        return .other
    }

    private static func stripMarkdownATXHeading(_ line: String) -> String? {
        let chars = Array(line)
        var hashCount = 0
        while hashCount < chars.count && chars[hashCount] == "#" {
            hashCount += 1
        }
        guard (1...6).contains(hashCount),
              hashCount < chars.count,
              chars[hashCount].isWhitespace
        else {
            return nil
        }
        var content = String(chars[hashCount...]).trimmingCharacters(in: .whitespacesAndNewlines)
        // Strip optional trailing ATX closing hashes when preceded by whitespace.
        if let range = content.range(of: #"\s+#+$"#, options: .regularExpression) {
            content.removeSubrange(range)
            content = content.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return content.isEmpty ? nil : content
    }

    private static func stripBulletListMarker(_ line: String) -> String? {
        let prefixes = ["- ", "* ", "+ ", "• ", "◦ ", "▪ "]
        for prefix in prefixes where line.hasPrefix(prefix) {
            let rest = String(line.dropFirst(prefix.count)).trimmingCharacters(in: .whitespacesAndNewlines)
            return rest.isEmpty ? nil : rest
        }
        return nil
    }

    private static func isNumberedListItem(_ line: String) -> Bool {
        line.range(of: #"^\d+[.)]\s+\S"#, options: .regularExpression) != nil
    }

    private static func stripInlineMarkdownBold(_ line: String) -> String {
        guard line.contains("**") else { return line }
        return line.replacingOccurrences(
            of: #"\*\*(?=\S)(.+?)(?<=\S)\*\*"#,
            with: "$1",
            options: .regularExpression
        )
    }

    private static func endsWithSentenceOrHeaderPunctuation(_ text: String) -> Bool {
        guard let last = text.last else { return false }
        return last == ":" || last == "." || last == "!" || last == "?" || last == "\u{2026}"
    }

    private static func shouldMergeSoftWrappedLine(previousLine: String, nextLine: String) -> Bool {
        guard let prevLast = previousLine.last, let nextFirst = nextLine.first else {
            return false
        }
        if endsWithSentenceOrHeaderPunctuation(previousLine) {
            return false
        }
        return prevLast == "," || prevLast == ";" || nextFirst.isLowercase
    }

    private static func isLikelyStandaloneHeading(_ block: SpokenBlock, nextBlock: SpokenBlock) -> Bool {
        let text = block.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, text.count <= 90 else { return false }

        let words = text.split(whereSeparator: { $0.isWhitespace })
        guard !words.isEmpty, words.count <= 12 else { return false }

        let letters = text.filter(\.isLetter)
        guard !letters.isEmpty else { return false }

        guard let last = text.last else { return false }
        let disallowedEndings: Set<Character> = [".", "!", "?", "\u{2026}", ",", ";"]
        if disallowedEndings.contains(last) {
            return false
        }

        if last == ":" {
            return true
        }
        if block.followedByBlankLine {
            return true
        }
        if letters.count >= 2 && letters.allSatisfy(\.isUppercase) {
            return true
        }
        return isBodyProseBlock(nextBlock)
    }

    private static func isBodyProseBlock(_ block: SpokenBlock) -> Bool {
        if block.isHeading || block.isListItem {
            return false
        }
        let text = block.text.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.count > 90 {
            return true
        }
        if let last = text.last, last == "." || last == "!" || last == "?" || last == "\u{2026}" {
            return true
        }
        return splitParagraphIntoSentences(text).count >= 2
    }

    private static let spokenAbbreviations: Set<String> = [
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc",
        "e.g", "i.e", "eg", "ie", "fig", "no", "inc", "ltd", "approx", "dept", "est",
    ]

    private static func splitParagraphIntoSentences(_ paragraph: String) -> [String] {
        var sentences: [String] = []
        let chars = Array(paragraph)
        var start = 0
        var i = 0

        func isClosingWrapper(_ ch: Character) -> Bool {
            ch == "\"" || ch == "'" || ch == "\u{201D}" || ch == "\u{2019}" || ch == ")" || ch == "]"
        }

        func isOpeningWrapper(_ ch: Character) -> Bool {
            ch == "\"" || ch == "'" || ch == "\u{201C}" || ch == "\u{2018}" || ch == "(" || ch == "["
        }

        func isTerminal(_ ch: Character) -> Bool {
            ch == "." || ch == "!" || ch == "?" || ch == "\u{2026}"
        }

        while i < chars.count {
            let ch = chars[i]
            guard isTerminal(ch) else {
                i += 1
                continue
            }

            // Consume consecutive terminal punctuation (e.g. "...", "?!", "!!").
            var end = i + 1
            while end < chars.count && isTerminal(chars[end]) {
                end += 1
            }
            let punctuationRun = String(chars[i..<end])
            let hasOnlyPeriods = punctuationRun.allSatisfy { $0 == "." }

            // For period(s), require end-of-paragraph or whitespace afterwards (avoids 3.14, v0.5.4, 127.0.0.1, foo.swift).
            var trailingEnd = end
            while trailingEnd < chars.count && isClosingWrapper(chars[trailingEnd]) {
                trailingEnd += 1
            }

            let atParagraphEnd = trailingEnd >= chars.count
            let followedByWhitespace = trailingEnd < chars.count && chars[trailingEnd].isWhitespace
            guard atParagraphEnd || followedByWhitespace else {
                i = trailingEnd
                continue
            }

            // Suppress splits on single-letter initials and common abbreviations when more text follows.
            if hasOnlyPeriods && punctuationRun.count == 1 && !atParagraphEnd {
                var tokenStart = i
                while tokenStart > start && !chars[tokenStart - 1].isWhitespace {
                    tokenStart -= 1
                }
                while tokenStart < i && isOpeningWrapper(chars[tokenStart]) {
                    tokenStart += 1
                }
                let precedingToken = String(chars[tokenStart..<i]).lowercased()
                if (precedingToken.count == 1 && precedingToken.first?.isLetter == true)
                    || spokenAbbreviations.contains(precedingToken)
                {
                    i = trailingEnd
                    continue
                }
            }

            let piece = String(chars[start..<trailingEnd]).trimmingCharacters(in: .whitespacesAndNewlines)
            if !piece.isEmpty {
                sentences.append(piece)
            }
            var nextStart = trailingEnd
            while nextStart < chars.count && chars[nextStart].isWhitespace {
                nextStart += 1
            }
            start = nextStart
            i = nextStart
        }

        if start < chars.count {
            let tail = String(chars[start...]).trimmingCharacters(in: .whitespacesAndNewlines)
            if !tail.isEmpty {
                sentences.append(tail)
            }
        }
        return sentences
    }

    private static func splitAtClauseBoundary(
        _ text: String,
        minPrefixLength: Int,
        maxPrefixLength: Int,
        allowComma: Bool
    ) -> (prefix: String, remainder: String)? {
        guard maxPrefixLength >= minPrefixLength else { return nil }
        let chars = Array(text)

        func rightmostStrongDelimiter() -> (prefix: String, remainder: String)? {
            var best: (prefix: String, remainder: String)?
            var i = 0
            while i < chars.count {
                let ch = chars[i]
                var splitCandidate: (prefix: String, remainder: String)?
                if ch == ";" || ch == ":" {
                    // Only treat ':' or ';' as clause boundary when followed by whitespace (avoid URLs / times like 12:30).
                    if i + 1 < chars.count && chars[i + 1].isWhitespace {
                        let p = String(chars[0...i]).trimmingCharacters(in: .whitespacesAndNewlines)
                        let r = String(chars[(i + 1)...]).trimmingCharacters(in: .whitespacesAndNewlines)
                        splitCandidate = (p, r)
                    }
                } else if ch == "\u{2014}" || ch == "\u{2013}" { // em-dash / en-dash
                    let p = String(chars[0..<i]).trimmingCharacters(in: .whitespacesAndNewlines)
                    let r = String(chars[(i + 1)...]).trimmingCharacters(in: .whitespacesAndNewlines)
                    splitCandidate = (p, r)
                } else if ch == "-",
                          i > 0, i + 1 < chars.count,
                          chars[i - 1].isWhitespace, chars[i + 1].isWhitespace
                {
                    let p = String(chars[0..<i]).trimmingCharacters(in: .whitespacesAndNewlines)
                    let r = String(chars[(i + 1)...]).trimmingCharacters(in: .whitespacesAndNewlines)
                    splitCandidate = (p, r)
                }

                if let cand = splitCandidate,
                   !cand.remainder.isEmpty,
                   cand.prefix.count >= minPrefixLength,
                   cand.prefix.count <= maxPrefixLength
                {
                    best = cand
                } else if let cand = splitCandidate, cand.prefix.count > maxPrefixLength {
                    break
                }
                i += 1
            }
            return best
        }

        if let strong = rightmostStrongDelimiter() {
            return strong
        }

        guard allowComma else { return nil }
        var bestComma: (prefix: String, remainder: String)?
        var i = 0
        while i < chars.count {
            if chars[i] == ",", i + 1 < chars.count, chars[i + 1].isWhitespace {
                let p = String(chars[0...i]).trimmingCharacters(in: .whitespacesAndNewlines)
                let r = String(chars[(i + 1)...]).trimmingCharacters(in: .whitespacesAndNewlines)
                if !r.isEmpty && p.count >= minPrefixLength && p.count <= maxPrefixLength {
                    bestComma = (p, r)
                } else if p.count > maxPrefixLength {
                    break
                }
            }
            i += 1
        }
        return bestComma
    }

    private static func splitAtWordOrHardLimit(
        _ text: String,
        maxCharacters: Int
    ) -> (prefix: String, remainder: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count > maxCharacters else {
            return (trimmed, "")
        }

        let chars = Array(trimmed)
        // Find the rightmost whitespace at or before maxCharacters so prefix stays within limit.
        var lastSpace: Int?
        for idx in 0..<min(maxCharacters + 1, chars.count) {
            if chars[idx].isWhitespace {
                lastSpace = idx
            }
        }
        if let spaceIdx = lastSpace {
            let p = String(chars[0..<spaceIdx]).trimmingCharacters(in: .whitespacesAndNewlines)
            let r = String(chars[(spaceIdx + 1)...]).trimmingCharacters(in: .whitespacesAndNewlines)
            if !p.isEmpty && p.count <= maxCharacters {
                return (p, r)
            }
        }

        // Single unbroken token longer than maxCharacters: hard-slice cleanly.
        let p = String(chars[0..<maxCharacters])
        let r = String(chars[maxCharacters...]).trimmingCharacters(in: .whitespacesAndNewlines)
        return (p, r)
    }

    private static func splitOversizedSegment(_ text: String, maxCharacters: Int) -> [String] {
        var result: [String] = []
        var cursor = text.trimmingCharacters(in: .whitespacesAndNewlines)
        while cursor.count > maxCharacters {
            let split: (prefix: String, remainder: String)
            if let clause = splitAtClauseBoundary(
                cursor,
                minPrefixLength: 24,
                maxPrefixLength: maxCharacters,
                allowComma: true
            ) {
                split = clause
            } else {
                split = splitAtWordOrHardLimit(cursor, maxCharacters: maxCharacters)
            }
            guard !split.prefix.isEmpty else { break }
            result.append(split.prefix)
            cursor = split.remainder
        }
        if !cursor.isEmpty {
            result.append(cursor)
        }
        return result
    }
}

/// Structural boundary following a spoken chunk, determining the natural pause duration inserted
/// before the next chunk plays.
public enum SpokenChunkBoundary: String, Sendable, Equatable, Codable {
    /// Mid-sentence clause or word split (seamless, no extra pause).
    case continuation
    /// Sentence break across chunks within the same paragraph.
    case sentence
    /// Explicit line break or list-item separation.
    case lineBreak
    /// Blank-line paragraph break.
    case paragraph
    /// Heading or standalone title.
    case heading
    /// Final chunk of the spoken text (no trailing wait).
    case endOfText
}

/// Base pause durations (at 1.0x speed) and speed-scaling policy for Reading Mode TTS.
public enum SpokenPausePolicy {
    public static let continuationSeconds: Double = 0.0
    public static let sentenceSeconds: Double = 0.14
    public static let lineBreakSeconds: Double = 0.30
    public static let paragraphSeconds: Double = 0.50
    public static let headingSeconds: Double = 0.62
    public static let endOfTextSeconds: Double = 0.0

    public static func basePauseSeconds(for boundary: SpokenChunkBoundary) -> Double {
        switch boundary {
        case .continuation: return continuationSeconds
        case .sentence: return sentenceSeconds
        case .lineBreak: return lineBreakSeconds
        case .paragraph: return paragraphSeconds
        case .heading: return headingSeconds
        case .endOfText: return endOfTextSeconds
        }
    }

    public static func effectivePauseSeconds(baseSeconds: Double, speed: Float) -> Double {
        guard baseSeconds.isFinite, baseSeconds > 0 else { return 0.0 }
        let clampedSpeed = SpeechOutputPreferences.clampSpeed(speed)
        let scale = min(1.5, max(0.5, 1.0 / Double(clampedSpeed)))
        return baseSeconds * scale
    }
}

/// A single synthesized speech chunk paired with its trailing structural pause boundary.
public struct SpokenTextChunk: Sendable, Equatable {
    public let text: String
    public let boundaryAfter: SpokenChunkBoundary
    public let basePauseAfterSeconds: Double

    public init(text: String, boundaryAfter: SpokenChunkBoundary) {
        self.text = text
        self.boundaryAfter = boundaryAfter
        self.basePauseAfterSeconds = SpokenPausePolicy.basePauseSeconds(for: boundaryAfter)
    }

    public func pauseAfterSeconds(atSpeed speed: Float) -> Double {
        SpokenPausePolicy.effectivePauseSeconds(baseSeconds: basePauseAfterSeconds, speed: speed)
    }

    /// Joins remaining chunks using separators that preserve heading/paragraph/line boundaries
    /// when falling back mid-stream to `AVSpeechOutputBackend`.
    public static func joinPreservingBoundaries(_ chunks: ArraySlice<SpokenTextChunk>) -> String {
        guard !chunks.isEmpty else { return "" }
        var result = ""
        for (offset, chunk) in chunks.enumerated() {
            result += chunk.text
            if offset < chunks.count - 1 {
                switch chunk.boundaryAfter {
                case .heading, .paragraph:
                    result += "\n\n"
                case .lineBreak:
                    result += "\n"
                case .sentence, .continuation, .endOfText:
                    result += " "
                }
            }
        }
        return result
    }
}

/// Pure Swift 16 kHz Mono Int16 RIFF/WAVE encoder for local Whisper HTTP and CLI engines.
public enum PCM16WAVEncoder {
    public static let targetSampleRate: Double = 16_000.0

    public static func resampleTo16kHzMono(samples: [Float], sourceSampleRate: Double) -> [Float] {
        guard !samples.isEmpty, sourceSampleRate > 0 else { return [] }
        if abs(sourceSampleRate - targetSampleRate) <= 1.0 {
            return samples
        }
        let ratio = sourceSampleRate / targetSampleRate
        let outputCount = max(1, Int((Double(samples.count) / ratio).rounded(.down)))
        var output = [Float](repeating: 0, count: outputCount)
        for i in 0..<outputCount {
            let srcPos = Double(i) * ratio
            let idx0 = min(Int(srcPos), samples.count - 1)
            let idx1 = min(idx0 + 1, samples.count - 1)
            let frac = Float(srcPos - Double(idx0))
            output[i] = samples[idx0] * (1.0 - frac) + samples[idx1] * frac
        }
        return output
    }

    public static func encode16kHzMonoWAV(samples: [Float], sourceSampleRate: Double = 16_000.0) -> Data {
        let mono16k = resampleTo16kHzMono(samples: samples, sourceSampleRate: sourceSampleRate)
        let numChannels: UInt16 = 1
        let sampleRate: UInt32 = 16_000
        let bitsPerSample: UInt16 = 16
        let byteRate: UInt32 = sampleRate * UInt32(numChannels) * UInt32(bitsPerSample / 8)
        let blockAlign: UInt16 = numChannels * (bitsPerSample / 8)
        let dataSize: UInt32 = UInt32(mono16k.count * MemoryLayout<Int16>.size)
        let riffChunkSize: UInt32 = 36 + dataSize

        var data = Data(capacity: 44 + Int(dataSize))

        func appendASCII(_ str: String) {
            data.append(contentsOf: str.utf8)
        }
        func appendLE<T: FixedWidthInteger>(_ value: T) {
            var le = value.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }

        // RIFF header
        appendASCII("RIFF")
        appendLE(riffChunkSize)
        appendASCII("WAVE")

        // fmt subchunk
        appendASCII("fmt ")
        appendLE(UInt32(16)) // PCM subchunk size
        appendLE(UInt16(1))  // AudioFormat = 1 (PCM)
        appendLE(numChannels)
        appendLE(sampleRate)
        appendLE(byteRate)
        appendLE(blockAlign)
        appendLE(bitsPerSample)

        // data subchunk
        appendASCII("data")
        appendLE(dataSize)

        for sample in mono16k {
            let clamped = max(-1.0, min(1.0, sample))
            let scaled = Int16((clamped * 32767.0).rounded())
            appendLE(scaled)
        }

        return data
    }

    /// Encodes mono floating-point audio as PCM16 little-endian RIFF/WAVE at the native `sampleRate`
    /// (e.g. 44,100 Hz for Supertonic 3) without downsampling. Sanitizes non-finite samples to 0.
    public static func encodeMonoWAV(samples: [Float], sampleRate: Int) -> Data {
        let safeRate = UInt32(max(1_000, sampleRate))
        let numChannels: UInt16 = 1
        let bitsPerSample: UInt16 = 16
        let byteRate: UInt32 = safeRate * UInt32(numChannels) * UInt32(bitsPerSample / 8)
        let blockAlign: UInt16 = numChannels * (bitsPerSample / 8)
        let dataSize: UInt32 = UInt32(samples.count * MemoryLayout<Int16>.size)
        let riffChunkSize: UInt32 = 36 + dataSize

        var data = Data(capacity: 44 + Int(dataSize))

        func appendASCII(_ str: String) {
            data.append(contentsOf: str.utf8)
        }
        func appendLE<T: FixedWidthInteger>(_ value: T) {
            var le = value.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }

        appendASCII("RIFF")
        appendLE(riffChunkSize)
        appendASCII("WAVE")

        appendASCII("fmt ")
        appendLE(UInt32(16))
        appendLE(UInt16(1))
        appendLE(numChannels)
        appendLE(safeRate)
        appendLE(byteRate)
        appendLE(blockAlign)
        appendLE(bitsPerSample)

        appendASCII("data")
        appendLE(dataSize)

        for sample in samples {
            let finite = sample.isFinite ? sample : 0
            let clamped = max(-1.0, min(1.0, finite))
            let scaled = Int16((clamped * 32767.0).rounded())
            appendLE(scaled)
        }

        return data
    }

    /// Bit-exact PCM16 RIFF/WAVE encoder for already-quantized Int16 mono samples (e.g. macOS
    /// `SpeechAnalyzer.bestAvailableAudioFormat` at 16 kHz Int16). Avoids lossy Int16 -> Float -> Int16 drift.
    public static func encodePCM16WAV(int16Samples: [Int16], sampleRate: Double = 16_000.0) -> Data {
        let clampedRate = max(1_000.0, sampleRate.isFinite ? sampleRate : 16_000.0)
        if abs(clampedRate - targetSampleRate) > 1.0 {
            let floats = int16Samples.map { Float($0) / 32768.0 }
            return encode16kHzMonoWAV(samples: floats, sourceSampleRate: clampedRate)
        }
        let numChannels: UInt16 = 1
        let rateU32: UInt32 = 16_000
        let bitsPerSample: UInt16 = 16
        let byteRate: UInt32 = rateU32 * UInt32(numChannels) * UInt32(bitsPerSample / 8)
        let blockAlign: UInt16 = numChannels * (bitsPerSample / 8)
        let dataSize: UInt32 = UInt32(int16Samples.count * MemoryLayout<Int16>.size)
        let riffChunkSize: UInt32 = 36 + dataSize

        var data = Data(capacity: 44 + Int(dataSize))

        func appendASCII(_ str: String) {
            data.append(contentsOf: str.utf8)
        }
        func appendLE<T: FixedWidthInteger>(_ value: T) {
            var le = value.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }

        appendASCII("RIFF")
        appendLE(riffChunkSize)
        appendASCII("WAVE")
        appendASCII("fmt ")
        appendLE(UInt32(16))
        appendLE(UInt16(1))
        appendLE(numChannels)
        appendLE(rateU32)
        appendLE(byteRate)
        appendLE(blockAlign)
        appendLE(bitsPerSample)
        appendASCII("data")
        appendLE(dataSize)

        for sample in int16Samples {
            appendLE(sample)
        }

        return data
    }

    /// Parses RIFF/WAVE `fmt ` + `data` chunks to compute exact audio duration in seconds.
    /// Returns `nil` for empty, truncated, non-WAVE, or invalid-header data.
    public static func wavDurationSeconds(data: Data) -> Double? {
        guard data.count >= 44 else { return nil }
        guard String(data: data.subdata(in: 0..<4), encoding: .ascii) == "RIFF",
              String(data: data.subdata(in: 8..<12), encoding: .ascii) == "WAVE"
        else {
            return nil
        }

        var offset = 12
        var byteRate: UInt32 = 0
        var dataSize: UInt32?

        while offset + 8 <= data.count {
            let id = String(data: data.subdata(in: offset..<(offset + 4)), encoding: .ascii) ?? ""
            let chunkSize = data.subdata(in: (offset + 4)..<(offset + 8)).withUnsafeBytes {
                $0.load(as: UInt32.self).littleEndian
            }
            let bodyStart = offset + 8
            guard bodyStart <= data.count else { break }

            if id == "fmt ", chunkSize >= 16, bodyStart + 16 <= data.count {
                let channels = data.subdata(in: (bodyStart + 2)..<(bodyStart + 4)).withUnsafeBytes {
                    $0.load(as: UInt16.self).littleEndian
                }
                let sampleRate = data.subdata(in: (bodyStart + 4)..<(bodyStart + 8)).withUnsafeBytes {
                    $0.load(as: UInt32.self).littleEndian
                }
                let headerByteRate = data.subdata(in: (bodyStart + 8)..<(bodyStart + 12)).withUnsafeBytes {
                    $0.load(as: UInt32.self).littleEndian
                }
                let bitsPerSample = data.subdata(in: (bodyStart + 14)..<(bodyStart + 16)).withUnsafeBytes {
                    $0.load(as: UInt16.self).littleEndian
                }
                if headerByteRate > 0 {
                    byteRate = headerByteRate
                } else if sampleRate > 0, channels > 0, bitsPerSample >= 8 {
                    byteRate = sampleRate * UInt32(channels) * UInt32(bitsPerSample / 8)
                }
            } else if id == "data" {
                let available = UInt32(max(0, data.count - bodyStart))
                dataSize = min(chunkSize, available)
                break
            }

            let step = Int(chunkSize) + (Int(chunkSize) & 1)
            guard step >= 0, bodyStart + step <= data.count else { break }
            offset = bodyStart + step
        }

        guard byteRate > 0, let pcmBytes = dataSize else { return nil }
        return Double(pcmBytes) / Double(byteRate)
    }
}

/// Thread-safe, strictly-FIFO synchronous audio ring buffer for lossless flight-recorder & flagging capture.
/// Eliminates unstructured `Task {}` reordering races from CoreAudio tap callbacks, preserves bit-exact
/// 16 kHz Int16 samples when available, and queues per-utterance WAV snapshots so rapid follow-up
/// utterances never overwrite an in-flight interaction's audio.
public final class LosslessAudioCaptureRingBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private let maxDurationSeconds: Double
    private let maxQueuedUtterances: Int

    private var liveInt16Samples: [Int16] = []
    private var liveFloatSamples: [Float] = []
    private var isCapturingInt16: Bool = true
    private var sampleRate: Double = PCM16WAVEncoder.targetSampleRate

    private var queuedUtteranceWAVs: [Data] = []
    private var latestWAV: Data?

    // Paired multi-track buffers for Layer 1 isolation + offline Layer 2 AEC3 benchmarking
    private var liveRawMicSamples: [Float] = []
    private var rawMicSampleRate: Double = PCM16WAVEncoder.targetSampleRate
    private var rawMicStartHostTimeNs: UInt64?
    private var liveSystemOutputSamples: [Float] = []
    private var systemOutputStartHostTimeNs: UInt64?
    private var queuedUtteranceAudios: [CapturedUtteranceAudio] = []
    private var latestAudio: CapturedUtteranceAudio?

    public init(maxDurationSeconds: Double = 60.0, maxQueuedUtterances: Int = 8) {
        self.maxDurationSeconds = max(1.0, maxDurationSeconds)
        self.maxQueuedUtterances = max(1, maxQueuedUtterances)
    }

    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        liveInt16Samples.removeAll(keepingCapacity: false)
        liveFloatSamples.removeAll(keepingCapacity: false)
        isCapturingInt16 = true
        sampleRate = PCM16WAVEncoder.targetSampleRate
        queuedUtteranceWAVs.removeAll(keepingCapacity: false)
        latestWAV = nil
        liveRawMicSamples.removeAll(keepingCapacity: false)
        rawMicSampleRate = PCM16WAVEncoder.targetSampleRate
        rawMicStartHostTimeNs = nil
        liveSystemOutputSamples.removeAll(keepingCapacity: false)
        systemOutputStartHostTimeNs = nil
        queuedUtteranceAudios.removeAll(keepingCapacity: false)
        latestAudio = nil
    }

    /// Synchronously appends mono audio from an `AVAudioPCMBuffer` in strict callback order.
    public func append(buffer: AVAudioPCMBuffer) {
        let frameCount = Int(buffer.frameLength)
        let sr = buffer.format.sampleRate
        guard frameCount > 0, sr.isFinite, sr > 0 else { return }

        let channels = max(1, Int(buffer.format.channelCount))
        let isInterleaved = buffer.format.isInterleaved

        if let int16Ptr = buffer.int16ChannelData?[0] {
            var chunk = [Int16]()
            chunk.reserveCapacity(frameCount)
            if isInterleaved && channels > 1 {
                for i in 0..<frameCount {
                    chunk.append(int16Ptr[i * channels])
                }
            } else {
                chunk.append(contentsOf: UnsafeBufferPointer(start: int16Ptr, count: frameCount))
            }
            appendInt16(chunk, sampleRate: sr)
            return
        }

        if let floatPtr = buffer.floatChannelData?[0] {
            var chunk = [Float]()
            chunk.reserveCapacity(frameCount)
            if isInterleaved && channels > 1 {
                for i in 0..<frameCount {
                    chunk.append(floatPtr[i * channels])
                }
            } else {
                chunk.append(contentsOf: UnsafeBufferPointer(start: floatPtr, count: frameCount))
            }
            appendFloats(chunk, sampleRate: sr)
            return
        }

        if let int32Ptr = buffer.int32ChannelData?[0] {
            var chunk = [Float]()
            chunk.reserveCapacity(frameCount)
            let scale = 1.0 / Float(Int32.max)
            let stride = (isInterleaved && channels > 1) ? channels : 1
            for i in 0..<frameCount {
                chunk.append(Float(int32Ptr[i * stride]) * scale)
            }
            appendFloats(chunk, sampleRate: sr)
        }
    }

    public func appendInt16(_ samples: [Int16], sampleRate: Double) {
        guard !samples.isEmpty, sampleRate.isFinite, sampleRate > 0 else { return }
        lock.lock()
        defer { lock.unlock() }
        self.sampleRate = sampleRate
        if isCapturingInt16 {
            liveInt16Samples.append(contentsOf: samples)
            let maxSamples = max(16_000, Int((sampleRate * maxDurationSeconds).rounded(.up)))
            if liveInt16Samples.count > maxSamples {
                liveInt16Samples.removeFirst(liveInt16Samples.count - maxSamples)
            }
        } else {
            liveFloatSamples.append(contentsOf: samples.map { Float($0) / 32768.0 })
            let maxSamples = max(16_000, Int((sampleRate * maxDurationSeconds).rounded(.up)))
            if liveFloatSamples.count > maxSamples {
                liveFloatSamples.removeFirst(liveFloatSamples.count - maxSamples)
            }
        }
    }

    public func appendFloats(_ samples: [Float], sampleRate: Double) {
        guard !samples.isEmpty, sampleRate.isFinite, sampleRate > 0 else { return }
        lock.lock()
        defer { lock.unlock() }
        self.sampleRate = sampleRate
        if isCapturingInt16 {
            if !liveInt16Samples.isEmpty {
                liveFloatSamples = liveInt16Samples.map { Float($0) / 32768.0 }
                liveInt16Samples.removeAll(keepingCapacity: false)
            }
            isCapturingInt16 = false
        }
        liveFloatSamples.append(contentsOf: samples)
        let maxSamples = max(16_000, Int((sampleRate * maxDurationSeconds).rounded(.up)))
        if liveFloatSamples.count > maxSamples {
            liveFloatSamples.removeFirst(liveFloatSamples.count - maxSamples)
        }
    }

    /// Returns any unflushed live audio samples as mono Float samples (optionally clearing the live buffer)
    /// so `stopListening()` can recover short or quiet speech that did not trigger VAD onset before stop.
    public func snapshotLiveMonoFloatSamples(clearLiveBuffer: Bool = false) -> (samples: [Float], sampleRate: Double)? {
        lock.lock()
        defer { lock.unlock() }
        let sr = sampleRate
        if isCapturingInt16 {
            guard !liveInt16Samples.isEmpty else { return nil }
            let floats = liveInt16Samples.map { Float($0) / 32768.0 }
            if clearLiveBuffer {
                liveInt16Samples.removeAll(keepingCapacity: true)
            }
            return (floats, sr)
        } else {
            guard !liveFloatSamples.isEmpty else { return nil }
            let copy = liveFloatSamples
            if clearLiveBuffer {
                liveFloatSamples.removeAll(keepingCapacity: true)
            }
            return (copy, sr)
        }
    }

    /// Snapshots accumulated live audio as a 16 kHz mono PCM16 WAV and queues it for the finalized utterance.
    @discardableResult
    public func snapshotCurrentUtteranceWAV(clearLiveBuffer: Bool = true) -> Data? {
        lock.lock()
        let wav: Data?
        if isCapturingInt16 {
            if liveInt16Samples.isEmpty {
                wav = nil
            } else {
                let copy = liveInt16Samples
                let sr = sampleRate
                if clearLiveBuffer {
                    liveInt16Samples.removeAll(keepingCapacity: true)
                }
                wav = PCM16WAVEncoder.encodePCM16WAV(int16Samples: copy, sampleRate: sr)
            }
        } else {
            if liveFloatSamples.isEmpty {
                wav = nil
            } else {
                let copy = liveFloatSamples
                let sr = sampleRate
                if clearLiveBuffer {
                    liveFloatSamples.removeAll(keepingCapacity: true)
                }
                wav = PCM16WAVEncoder.encode16kHzMonoWAV(samples: copy, sourceSampleRate: sr)
            }
        }
        if let wav {
            latestWAV = wav
            queuedUtteranceWAVs.append(wav)
            if queuedUtteranceWAVs.count > maxQueuedUtterances {
                queuedUtteranceWAVs.removeFirst(queuedUtteranceWAVs.count - maxQueuedUtterances)
            }
        }
        lock.unlock()
        return wav
    }

    /// Encodes and enqueues a specific segmented utterance directly (avoiding prepending
    /// multi-second pre-speech silence from the live ring buffer) and clears the live buffer.
    @discardableResult
    public func recordUtteranceWAV(
        samples: [Float],
        sampleRate: Double = PCM16WAVEncoder.targetSampleRate,
        clearLiveBuffer: Bool = true
    ) -> Data? {
        guard !samples.isEmpty, sampleRate.isFinite, sampleRate > 0 else { return nil }
        let wav = PCM16WAVEncoder.encode16kHzMonoWAV(samples: samples, sourceSampleRate: sampleRate)
        lock.lock()
        if clearLiveBuffer {
            liveInt16Samples.removeAll(keepingCapacity: true)
            liveFloatSamples.removeAll(keepingCapacity: true)
        }
        latestWAV = wav
        queuedUtteranceWAVs.append(wav)
        if queuedUtteranceWAVs.count > maxQueuedUtterances {
            queuedUtteranceWAVs.removeFirst(queuedUtteranceWAVs.count - maxQueuedUtterances)
        }
        lock.unlock()
        return wav
    }

    /// Consumes the oldest finalized utterance WAV in strict FIFO order (falling back to `latestWAV` if empty).
    public func consumeNextUtteranceWAV() -> Data? {
        lock.lock()
        defer { lock.unlock() }
        if !queuedUtteranceAudios.isEmpty {
            let audio = queuedUtteranceAudios.removeFirst()
            if !queuedUtteranceWAVs.isEmpty {
                queuedUtteranceWAVs.removeFirst()
            }
            return audio.utteranceWAV
        }
        if !queuedUtteranceWAVs.isEmpty {
            return queuedUtteranceWAVs.removeFirst()
        }
        return latestWAV
    }

    /// Returns the most recently snapshotted utterance WAV without dequeuing.
    public func latestCapturedWAVData() -> Data? {
        lock.lock()
        defer { lock.unlock() }
        return latestWAV
    }

    /// Appends pre-isolation mono microphone samples along with the host clock timestamp of the first frame.
    public func appendRawMicFloats(_ samples: [Float], sampleRate: Double, hostTimeNs: UInt64?) {
        guard !samples.isEmpty, sampleRate.isFinite, sampleRate > 0 else { return }
        lock.lock()
        defer { lock.unlock() }
        if rawMicStartHostTimeNs == nil {
            rawMicStartHostTimeNs = hostTimeNs
        }
        rawMicSampleRate = sampleRate
        liveRawMicSamples.append(contentsOf: samples)
        let maxSamples = max(16_000, Int((sampleRate * maxDurationSeconds).rounded(.up)))
        if liveRawMicSamples.count > maxSamples {
            let dropCount = liveRawMicSamples.count - maxSamples
            liveRawMicSamples.removeFirst(dropCount)
            if let anchor = rawMicStartHostTimeNs {
                let dropNs = UInt64((Double(dropCount) / sampleRate * 1_000_000_000.0).rounded())
                rawMicStartHostTimeNs = anchor &+ dropNs
            }
        }
    }

    /// Appends 16 kHz mono system speaker output samples captured via CoreAudio Process Tap.
    public func appendSystemOutputFloats(_ samples: [Float], hostTimeNs: UInt64?) {
        guard !samples.isEmpty else { return }
        let sr = PCM16WAVEncoder.targetSampleRate
        lock.lock()
        defer { lock.unlock() }
        if systemOutputStartHostTimeNs == nil {
            systemOutputStartHostTimeNs = hostTimeNs
        }
        liveSystemOutputSamples.append(contentsOf: samples)
        let maxSamples = max(16_000, Int((sr * maxDurationSeconds).rounded(.up)))
        if liveSystemOutputSamples.count > maxSamples {
            let dropCount = liveSystemOutputSamples.count - maxSamples
            liveSystemOutputSamples.removeFirst(dropCount)
            if let anchor = systemOutputStartHostTimeNs {
                let dropNs = UInt64((Double(dropCount) / sr * 1_000_000_000.0).rounded())
                systemOutputStartHostTimeNs = anchor &+ dropNs
            }
        }
    }

    /// Encodes a segmented utterance together with optional pre-isolation `rawMicWAV` and
    /// host-clock-aligned `systemOutputWAV`, keeping both multi-track and legacy WAV queues in sync.
    @discardableResult
    public func recordUtteranceAudio(
        samples: [Float],
        sampleRate: Double = PCM16WAVEncoder.targetSampleRate,
        diagnostics: CapturedAudioDiagnostics,
        clearLiveBuffer: Bool = true
    ) -> CapturedUtteranceAudio? {
        guard !samples.isEmpty, sampleRate.isFinite, sampleRate > 0 else { return nil }
        let utteranceWAV = PCM16WAVEncoder.encode16kHzMonoWAV(samples: samples, sourceSampleRate: sampleRate)

        let rawCopy: [Float]
        let rawSR: Double
        let rawStartNs: UInt64?
        let sysCopy: [Float]
        let sysStartNs: UInt64?

        lock.lock()
        rawCopy = liveRawMicSamples
        rawSR = rawMicSampleRate
        rawStartNs = rawMicStartHostTimeNs
        sysCopy = liveSystemOutputSamples
        sysStartNs = systemOutputStartHostTimeNs
        if clearLiveBuffer {
            liveInt16Samples.removeAll(keepingCapacity: true)
            liveFloatSamples.removeAll(keepingCapacity: true)
            liveRawMicSamples.removeAll(keepingCapacity: true)
            rawMicStartHostTimeNs = nil
            liveSystemOutputSamples.removeAll(keepingCapacity: true)
            systemOutputStartHostTimeNs = nil
        }
        lock.unlock()

        let audio = Self.buildCapturedUtteranceAudio(
            utteranceWAV: utteranceWAV,
            utteranceSamples: samples,
            utteranceSampleRate: sampleRate,
            rawMicSamples: rawCopy,
            rawMicSampleRate: rawSR,
            rawMicStartHostTimeNs: rawStartNs,
            systemOutputSamples: sysCopy,
            systemOutputStartHostTimeNs: sysStartNs,
            diagnostics: diagnostics
        )

        enqueueAudio(audio)
        return audio
    }

    /// Snapshots accumulated live audio (used by streaming `AppleSpeechAnalyzerBackend`) into a
    /// synchronized `CapturedUtteranceAudio` payload and optionally clears live buffers.
    @discardableResult
    public func snapshotCurrentUtteranceAudio(
        diagnostics: CapturedAudioDiagnostics,
        clearLiveBuffer: Bool = true
    ) -> CapturedUtteranceAudio? {
        lock.lock()
        let wav: Data?
        let utteranceFloats: [Float]
        let sr = sampleRate
        if isCapturingInt16 {
            if liveInt16Samples.isEmpty {
                wav = nil
                utteranceFloats = []
            } else {
                let copy = liveInt16Samples
                utteranceFloats = copy.map { Float($0) / 32768.0 }
                wav = PCM16WAVEncoder.encodePCM16WAV(int16Samples: copy, sampleRate: sr)
            }
        } else {
            if liveFloatSamples.isEmpty {
                wav = nil
                utteranceFloats = []
            } else {
                utteranceFloats = liveFloatSamples
                wav = PCM16WAVEncoder.encode16kHzMonoWAV(samples: utteranceFloats, sourceSampleRate: sr)
            }
        }
        let rawCopy = liveRawMicSamples
        let rawSR = rawMicSampleRate
        let rawStartNs = rawMicStartHostTimeNs
        let sysCopy = liveSystemOutputSamples
        let sysStartNs = systemOutputStartHostTimeNs
        if clearLiveBuffer {
            liveInt16Samples.removeAll(keepingCapacity: true)
            liveFloatSamples.removeAll(keepingCapacity: true)
            liveRawMicSamples.removeAll(keepingCapacity: true)
            rawMicStartHostTimeNs = nil
            liveSystemOutputSamples.removeAll(keepingCapacity: true)
            systemOutputStartHostTimeNs = nil
        }
        lock.unlock()

        guard let utteranceWAV = wav else { return nil }
        let audio = Self.buildCapturedUtteranceAudio(
            utteranceWAV: utteranceWAV,
            utteranceSamples: utteranceFloats,
            utteranceSampleRate: sr,
            rawMicSamples: rawCopy,
            rawMicSampleRate: rawSR,
            rawMicStartHostTimeNs: rawStartNs,
            systemOutputSamples: sysCopy,
            systemOutputStartHostTimeNs: sysStartNs,
            diagnostics: diagnostics
        )
        enqueueAudio(audio)
        return audio
    }

    /// Enqueues an already-built `CapturedUtteranceAudio` payload (preserving FIFO across all 3 tracks).
    public func enqueueCapturedAudio(_ audio: CapturedUtteranceAudio) {
        enqueueAudio(audio)
    }

    /// Consumes the oldest finalized `CapturedUtteranceAudio` in strict FIFO order (falling back to `latestAudio`).
    public func consumeNextUtteranceAudio() -> CapturedUtteranceAudio? {
        lock.lock()
        defer { lock.unlock() }
        if !queuedUtteranceAudios.isEmpty {
            let audio = queuedUtteranceAudios.removeFirst()
            if !queuedUtteranceWAVs.isEmpty {
                queuedUtteranceWAVs.removeFirst()
            }
            return audio
        }
        return latestAudio
    }

    /// Returns the most recently snapshotted `CapturedUtteranceAudio` without dequeuing.
    public func latestCapturedAudio() -> CapturedUtteranceAudio? {
        lock.lock()
        defer { lock.unlock() }
        return latestAudio
    }

    private func enqueueAudio(_ audio: CapturedUtteranceAudio) {
        lock.lock()
        latestAudio = audio
        queuedUtteranceAudios.append(audio)
        if queuedUtteranceAudios.count > maxQueuedUtterances {
            queuedUtteranceAudios.removeFirst(queuedUtteranceAudios.count - maxQueuedUtterances)
        }
        latestWAV = audio.utteranceWAV
        queuedUtteranceWAVs.append(audio.utteranceWAV)
        if queuedUtteranceWAVs.count > maxQueuedUtterances {
            queuedUtteranceWAVs.removeFirst(queuedUtteranceWAVs.count - maxQueuedUtterances)
        }
        lock.unlock()
    }

    private static func buildCapturedUtteranceAudio(
        utteranceWAV: Data,
        utteranceSamples: [Float],
        utteranceSampleRate: Double,
        rawMicSamples: [Float],
        rawMicSampleRate: Double,
        rawMicStartHostTimeNs: UInt64?,
        systemOutputSamples: [Float],
        systemOutputStartHostTimeNs: UInt64?,
        diagnostics: CapturedAudioDiagnostics
    ) -> CapturedUtteranceAudio {
        let targetSR = PCM16WAVEncoder.targetSampleRate
        let utterance16k = SileroCoreMLSpeechScorer.resampleTo16kHz(utteranceSamples, from: utteranceSampleRate)
        let raw16k = rawMicSamples.isEmpty
            ? []
            : SileroCoreMLSpeechScorer.resampleTo16kHz(rawMicSamples, from: rawMicSampleRate)

        var rawMicWAV: Data?
        var referenceMic16k = utterance16k
        var effectiveMicStartNs = rawMicStartHostTimeNs

        let shouldSaveSeparateRawMic: Bool = {
            guard let mode = diagnostics.audioProcessingMode?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !mode.isEmpty, mode != "raw"
            else {
                return false
            }
            return true
        }()

        if !raw16k.isEmpty {
            // Trim raw mic tail to match utterance duration when the live buffer spans longer than the utterance.
            if raw16k.count > utterance16k.count && !utterance16k.isEmpty {
                let dropCount = raw16k.count - utterance16k.count
                let trimmed = Array(raw16k.suffix(utterance16k.count))
                referenceMic16k = trimmed
                if let anchor = rawMicStartHostTimeNs {
                    let dropNs = UInt64((Double(dropCount) / targetSR * 1_000_000_000.0).rounded())
                    effectiveMicStartNs = anchor &+ dropNs
                }
                if shouldSaveSeparateRawMic {
                    rawMicWAV = PCM16WAVEncoder.encode16kHzMonoWAV(samples: trimmed, sourceSampleRate: targetSR)
                }
            } else {
                referenceMic16k = raw16k
                if shouldSaveSeparateRawMic {
                    rawMicWAV = PCM16WAVEncoder.encode16kHzMonoWAV(samples: raw16k, sourceSampleRate: targetSR)
                }
            }
        }

        let alignment = TimestampedAudioTimelineAligner.alignSystemOutput(
            micSampleCount: referenceMic16k.count,
            micStartHostTimeNs: effectiveMicStartNs,
            systemSamples: systemOutputSamples,
            systemStartHostTimeNs: systemOutputStartHostTimeNs,
            sampleRate: targetSR
        )

        var systemOutputWAV: Data?
        if let alignedSys = alignment.alignedSystemSamples, !alignedSys.isEmpty {
            systemOutputWAV = PCM16WAVEncoder.encode16kHzMonoWAV(samples: alignedSys, sourceSampleRate: targetSR)
        }

        let updatedDiagnostics = diagnostics.withSystemOutputMetadata(
            peakDBFS: alignment.peakDBFS,
            alignmentOffsetMs: alignment.alignmentOffsetMs,
            captured: systemOutputWAV != nil
        )

        return CapturedUtteranceAudio(
            utteranceWAV: utteranceWAV,
            rawMicWAV: rawMicWAV,
            systemOutputWAV: systemOutputWAV,
            diagnostics: updatedDiagnostics
        )
    }
}

/// Builds a concise developer-biased Whisper `initial_prompt` seeded with active workspace
/// code symbols, CLI tools, and Antigravity terms so Whisper avoids mishearing jargon.
public enum TechnicalVocabularyPromptBuilder {
    private static let baselineDeveloperTerms: [String] = [
        "Claude Code", "Codex", "Antigravity", "Skydive", "agy",
        "FSM", "LoRA", "MLX", "Swift", "Package.swift", "JSONL",
        "Whisper", "Terminal", "GitHub", "stdout",
    ]

    public static func buildInitialPrompt(contextualStrings: [String], maxCharacters: Int = 580) -> String {
        var seen = Set<String>()
        var merged: [String] = []

        for term in baselineDeveloperTerms + contextualStrings {
            let cleaned = term.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !cleaned.isEmpty else { continue }
            if seen.insert(cleaned.lowercased()).inserted {
                merged.append(cleaned)
            }
        }

        let prefix = "Technical macOS developer dictation with CLI flags and code symbols: "
        var result = prefix
        for (index, term) in merged.enumerated() {
            let separator = index == 0 ? "" : ", "
            let candidate = result + separator + term
            if candidate.count > maxCharacters {
                break
            }
            result = candidate
        }
        return result
    }
}
