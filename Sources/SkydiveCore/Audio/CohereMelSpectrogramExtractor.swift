import Accelerate
import Foundation

/// Exact Accelerate (`vDSP`) pure-Swift port of Hugging Face `CohereAsrFeatureExtractor`.
///
/// Key invariants:
/// - `sampling_rate = 16000`, `num_mel_bins = 128`, `n_fft = 512`, `win_length = 400`, `hop_length = 160`.
/// - Preemphasis `0.97`, symmetric Hann window (`periodic=False`) centered inside the 512-pt FFT frame.
/// - Slaney mel scale + Slaney area normalization (`0...8000 Hz`).
/// - **Critical:** `validMelFrames = samples.count / hopLength` (excluding the trailing `attention_mask[-1] = False`
///   pad frame emitted by `torch.stft(..., center=True)`), normalized over `[0 ..< validMelFrames]` using
///   **unbiased variance** (`features_lengths - 1`).
public enum CohereMelSpectrogramExtractor {
    public static let sampleRate: Int = 16_000
    public static let numMelBins: Int = 128
    public static let nFFT: Int = 512
    public static let numFreqBins: Int = nFFT / 2 + 1 // 257
    public static let winLength: Int = 400
    public static let hopLength: Int = 160
    public static let preemphasis: Float = 0.97
    public static let logZeroGuard: Float = 5.960464477539063e-08 // 2^-24
    public static let normEpsilon: Float = 1e-5
    public static let maxAudioClipSeconds: Double = 35.0
    public static let overlapChunkSeconds: Double = 5.0
    public static let minEnergyWindowSamples: Int = 1600

    public static let encoderBuckets: [(name: String, tMel: Int, tEnc: Int)] = [
        ("encode_10s", 1024, 128),
        ("encode_20s", 2048, 256),
        ("encode_35s", 3520, 440),
    ]
    public static let maxMelFrames: Int = 3520
    public static let maxEncFrames: Int = 440

    private static let hannWindow512: [Float] = {
        var w = [Float](repeating: 0, count: nFFT)
        let padLeft = (nFFT - winLength) / 2 // 56
        let denom = Double(winLength - 1)
        for i in 0..<winLength {
            w[padLeft + i] = Float(0.5 * (1.0 - cos(2.0 * Double.pi * Double(i) / denom)))
        }
        return w
    }()

    /// Slaney mel filterbank flattened row-major `[numMelBins, numFreqBins]`.
    private static let melFiltersRowMajor: [Float] = {
        let minFreq = 0.0
        let maxFreq = Double(sampleRate) / 2.0
        let fMin = hertzToMelSlaney(minFreq)
        let fMax = hertzToMelSlaney(maxFreq)

        var filterFreqs = [Double](repeating: 0, count: numMelBins + 2)
        for i in 0..<(numMelBins + 2) {
            let m = fMin + (fMax - fMin) * Double(i) / Double(numMelBins + 1)
            filterFreqs[i] = melToHertzSlaney(m)
        }

        var fftFreqs = [Double](repeating: 0, count: numFreqBins)
        for k in 0..<numFreqBins {
            fftFreqs[k] = maxFreq * Double(k) / Double(numFreqBins - 1)
        }

        var weights = [Float](repeating: 0, count: numMelBins * numFreqBins)
        for m in 0..<numMelBins {
            let fLow = filterFreqs[m]
            let fCenter = filterFreqs[m + 1]
            let fHigh = filterFreqs[m + 2]
            let downDenom = fCenter - fLow
            let upDenom = fHigh - fCenter
            let areaSpan = fHigh - fLow
            guard downDenom > 0, upDenom > 0, areaSpan > 0 else { continue }
            let enorm = 2.0 / areaSpan
            let rowOff = m * numFreqBins
            for k in 0..<numFreqBins {
                let f = fftFreqs[k]
                let down = (f - fLow) / downDenom
                let up = (fHigh - f) / upDenom
                let tri = max(0.0, min(down, up))
                weights[rowOff + k] = Float(tri * enorm)
            }
        }
        return weights
    }()

    @inline(__always)
    private static func hertzToMelSlaney(_ freq: Double) -> Double {
        let minLogHertz = 1000.0
        let minLogMel = 15.0
        let logStep = 27.0 / log(6.4)
        if freq >= minLogHertz {
            return minLogMel + log(freq / minLogHertz) * logStep
        }
        return 3.0 * freq / 200.0
    }

    @inline(__always)
    private static func melToHertzSlaney(_ mel: Double) -> Double {
        let minLogHertz = 1000.0
        let minLogMel = 15.0
        let logStep = log(6.4) / 27.0
        if mel >= minLogMel {
            return minLogHertz * exp(logStep * (mel - minLogMel))
        }
        return 200.0 * mel / 3.0
    }

    nonisolated(unsafe) private static let fftSetup: FFTSetup? = vDSP_create_fftsetup(vDSP_Length(9), FFTRadix(kFFTRadix2)) // 2^9 = 512

    /// Exact match for `CohereAsrV2EncoderSubsamplingConv2D._get_output_length`.
    public static func convOutLen(_ length: Int, kernelSize: Int = 3, stride: Int = 2, padding: Int = 1) -> Int {
        guard length > 0 else { return 0 }
        return max(0, (length + 2 * padding - kernelSize) / stride + 1)
    }

    /// Selects the smallest static encoder bucket covering `validMelFrames` (clamping to 35s max).
    public static func selectEncoderBucket(validMelFrames: Int) -> (name: String, tMel: Int, tEnc: Int) {
        for bucket in encoderBuckets {
            if validMelFrames <= bucket.tMel {
                return bucket
            }
        }
        return encoderBuckets[encoderBuckets.count - 1]
    }

    /// Builds static FP16 subsampling & encoder masks matching `build_subsampling_masks` in Python.
    public struct SubsamplingMasks: Sendable {
        public let subMask0: [Float16]     // [1, 1, tMel, 1]
        public let subMask1: [Float16]     // [1, 1, t1, 1]
        public let subMask2: [Float16]     // [1, 1, t2, 1]
        public let encValidMask: [Float16] // [1, 1, 1, tEnc]
        public let encAttnBias: [Float16]  // [1, 1, 1, tEnc]
        public let validEncFrames: Int
        public let bucketEncFrames: Int
    }

    public static func buildSubsamplingMasks(validMelFrames: Int, bucketMelFrames: Int) -> SubsamplingMasks {
        let valid = max(0, min(validMelFrames, bucketMelFrames))
        let t0 = bucketMelFrames
        let t1 = convOutLen(t0)
        let t2 = convOutLen(t1)
        let tEnc = convOutLen(t2)

        let l1 = convOutLen(valid)
        let l2 = convOutLen(l1)
        let lEnc = convOutLen(l2)

        func makeMask(total: Int, count: Int) -> [Float16] {
            var arr = [Float16](repeating: 0, count: total)
            let fill = min(max(0, count), total)
            for i in 0..<fill { arr[i] = 1.0 }
            return arr
        }

        let encValid = makeMask(total: tEnc, count: lEnc)
        var encBias = [Float16](repeating: Float16(-1e4), count: tEnc)
        let fillEnc = min(max(0, lEnc), tEnc)
        for i in 0..<fillEnc { encBias[i] = 0.0 }

        return SubsamplingMasks(
            subMask0: makeMask(total: t0, count: valid),
            subMask1: makeMask(total: t1, count: l1),
            subMask2: makeMask(total: t2, count: l2),
            encValidMask: encValid,
            encAttnBias: encBias,
            validEncFrames: lEnc,
            bucketEncFrames: tEnc
        )
    }

    /// Splits audio longer than `30s` at energy-based quiet boundaries, matching Hugging Face `CohereAsrFeatureExtractor`.
    public static func splitAudioChunksByEnergy(_ samples: [Float]) -> [[Float]] {
        let chunkSize = max(1, Int((maxAudioClipSeconds * Double(sampleRate)).rounded()))
        let fastThreshold = max(1, Int(((maxAudioClipSeconds - overlapChunkSeconds) * Double(sampleRate)).rounded()))
        let boundaryContext = max(1, Int((overlapChunkSeconds * Double(sampleRate)).rounded()))
        let total = samples.count

        if total == 0 { return [] }
        if total <= fastThreshold { return [samples] }

        var chunks: [[Float]] = []
        var idx = 0
        while idx < total {
            if idx + chunkSize >= total {
                chunks.append(Array(samples[idx..<total]))
                break
            }
            let searchStart = max(idx, idx + chunkSize - boundaryContext)
            let searchEnd = min(idx + chunkSize, total)
            let splitPoint: Int
            if searchEnd - searchStart <= minEnergyWindowSamples {
                splitPoint = (searchStart + searchEnd) / 2
            } else {
                var minEnergy = Double.greatestFiniteMagnitude
                var quietest = searchStart
                let upper = searchEnd - minEnergyWindowSamples
                var i = searchStart
                while i < upper {
                    var sumSq: Double = 0
                    let end = i + minEnergyWindowSamples
                    for j in i..<end {
                        let s = samples[j]
                        if s.isFinite {
                            sumSq += Double(s) * Double(s)
                        }
                    }
                    let rms = sqrt(sumSq / Double(minEnergyWindowSamples))
                    if rms < minEnergy {
                        minEnergy = rms
                        quietest = i
                    }
                    i += minEnergyWindowSamples
                }
                splitPoint = quietest
            }
            let clamped = max(idx + 1, min(splitPoint, total))
            chunks.append(Array(samples[idx..<clamped]))
            idx = clamped
        }
        return chunks.filter { !$0.isEmpty }
    }

    /// Extracts per-feature normalized log-mel spectrogram of shape `[validMelFrames, 128]` (row-major).
    /// Returns `([], 0)` if `samples` is empty or shorter than one hop (`160` samples).
    public static func extract(samples: [Float]) -> (features: [Float], validMelFrames: Int) {
        guard !samples.isEmpty else { return ([], 0) }
        let nSamples = samples.count
        let validFrames = min(nSamples / hopLength, maxMelFrames)
        guard validFrames > 0 else { return ([], 0) }

        // 1. Sanitize non-finite values & apply preemphasis (y[0] = x[0], y[i] = x[i] - 0.97*x[i-1]).
        let padHalf = nFFT / 2 // 256
        let paddedLen = nSamples + 2 * padHalf
        var padded = [Float](repeating: 0, count: paddedLen)
        var prev: Float = 0
        for i in 0..<nSamples {
            let raw = samples[i]
            let clean: Float = raw.isFinite ? raw : 0
            padded[padHalf + i] = (i == 0) ? clean : (clean - preemphasis * prev)
            prev = clean
        }

        // 2. Windowed STFT power spectrum + Slaney mel filterbank + log.
        guard let setup = fftSetup else { return ([], 0) }
        let halfN = nFFT / 2 // 256
        var frameBuf = [Float](repeating: 0, count: nFFT)
        var realBuf = [Float](repeating: 0, count: halfN)
        var imagBuf = [Float](repeating: 0, count: halfN)
        var powerSpec = [Float](repeating: 0, count: numFreqBins)
        var features = [Float](repeating: 0, count: validFrames * numMelBins)

        for t in 0..<validFrames {
            let start = t * hopLength
            padded.withUnsafeBufferPointer { pPtr in
                hannWindow512.withUnsafeBufferPointer { wPtr in
                    vDSP_vmul(pPtr.baseAddress! + start, 1, wPtr.baseAddress!, 1, &frameBuf, 1, vDSP_Length(nFFT))
                }
            }

            realBuf.withUnsafeMutableBufferPointer { rPtr in
                imagBuf.withUnsafeMutableBufferPointer { iPtr in
                    var split = DSPSplitComplex(realp: rPtr.baseAddress!, imagp: iPtr.baseAddress!)
                    frameBuf.withUnsafeBytes { rawBytes in
                        let complexPtr = rawBytes.bindMemory(to: DSPComplex.self)
                        vDSP_ctoz(complexPtr.baseAddress!, 2, &split, 1, vDSP_Length(halfN))
                    }
                    vDSP_fft_zrip(setup, &split, 1, vDSP_Length(9), FFTDirection(kFFTDirection_Forward))

                    // vDSP_fft_zrip scales output by 2.0 -> power = 0.25 * (re^2 + im^2)
                    let re0 = rPtr[0]
                    let im0 = iPtr[0] // Nyquist real component
                    powerSpec[0] = 0.25 * re0 * re0
                    powerSpec[halfN] = 0.25 * im0 * im0
                    for k in 1..<halfN {
                        let re = rPtr[k]
                        let im = iPtr[k]
                        powerSpec[k] = 0.25 * (re * re + im * im)
                    }
                }
            }

            // Matrix-vector multiply: melFiltersRowMajor [128, 257] * powerSpec [257] -> [128]
            let outOff = t * numMelBins
            melFiltersRowMajor.withUnsafeBufferPointer { fPtr in
                powerSpec.withUnsafeBufferPointer { sPtr in
                    features.withUnsafeMutableBufferPointer { oPtr in
                        vDSP_mmul(
                            fPtr.baseAddress!, 1,
                            sPtr.baseAddress!, 1,
                            oPtr.baseAddress! + outOff, 1,
                            vDSP_Length(numMelBins),
                            1,
                            vDSP_Length(numFreqBins)
                        )
                    }
                }
            }
            for m in 0..<numMelBins {
                let v = features[outOff + m]
                features[outOff + m] = log(max(0, v) + logZeroGuard)
            }
        }

        // 3. Per-mel-bin zero-mean unit-variance normalization using unbiased variance (N - 1).
        let invCount = 1.0 / Double(validFrames)
        let varDenom = Double(max(1, validFrames - 1))
        for m in 0..<numMelBins {
            var sum = 0.0
            for t in 0..<validFrames {
                sum += Double(features[t * numMelBins + m])
            }
            let mean = sum * invCount
            var sumSq = 0.0
            if validFrames > 1 {
                for t in 0..<validFrames {
                    let d = Double(features[t * numMelBins + m]) - mean
                    sumSq += d * d
                }
            }
            let std = sqrt(sumSq / varDenom)
            let denom = Float(std) + normEpsilon
            let meanF = Float(mean)
            for t in 0..<validFrames {
                let idx = t * numMelBins + m
                let norm = (features[idx] - meanF) / denom
                features[idx] = norm.isFinite ? norm : 0
            }
        }

        return (features, validFrames)
    }

    /// Decodes a 16 kHz mono Int16 RIFF/WAVE buffer cleanly via the shared Skydive PCM helper.
    public static func decodePCM16WAVToMono16k(_ wavData: Data) -> [Float]? {
        WhisperMelSpectrogramExtractor.decodePCM16WAVToMono16k(wavData)
    }
}
