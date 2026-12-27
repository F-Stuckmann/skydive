import Accelerate
import Foundation

/// Single 8-second window prepared for the Qwen3-ASR-1.7B ANE audio encoder (`encoder.mlmodelc`).
public struct Qwen3ASREncoderWindow: Sendable, Equatable {
    /// `[128, 800]` row-major FP16 log-mel spectrogram (zero-padded to 800 frames).
    public let melFP16: [UInt16]
    /// `[104]` FP16 validity mask (`1.0` for valid audio tokens, `0.0` for padding).
    public let tokenMaskFP16: [UInt16]
    /// Number of valid output audio tokens for this window (`<= 104`).
    public let validTokenCount: Int
    /// Number of unpadded mel frames in this window (`<= 800`).
    public let validFrameCount: Int
}

/// Pure-Swift + Apple Accelerate (`vDSP`) Whisper 128-bin log-mel spectrogram extractor matching
/// HuggingFace `WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, n_fft=400, hop_length=160)`.
/// Zero Python dependency, < 2 ms per 10-second utterance on Apple Silicon.
public enum WhisperMelSpectrogramExtractor {
    public static let sampleRate: Int = 16_000
    public static let nFFT: Int = 400
    public static let hopLength: Int = 160
    public static let nFreqBins: Int = 201 // nFFT / 2 + 1
    public static let nMels: Int = 128
    public static let windowFrames: Int = 800
    public static let windowTokens: Int = 104
    public static let chunkFrames: Int = 100
    public static let tokensPerChunk: Int = 13

    private static let hannWindow: [Float] = {
        // Periodic Hann window matching torch.hann_window(400, periodic=True)
        var w = [Float](repeating: 0, count: nFFT)
        let twoPi = 2.0 * Double.pi
        for n in 0..<nFFT {
            w[n] = Float(0.5 * (1.0 - cos(twoPi * Double(n) / Double(nFFT))))
        }
        return w
    }()

    /// Slaney-normalized 128-bin Mel filterbank `[nMels, nFreqBins]` matching librosa / HuggingFace Whisper.
    public static let slaneyMelFilters: [Float] = {
        func hzToMelSlaney(_ hz: Double) -> Double {
            let fMin = 0.0
            let fSp = 200.0 / 3.0
            let minLogHz = 1000.0
            let minLogMel = (minLogHz - fMin) / fSp
            let logStep = log(6.4) / 27.0
            if hz >= minLogHz {
                return minLogMel + log(hz / minLogHz) / logStep
            }
            return (hz - fMin) / fSp
        }

        func melToHzSlaney(_ mel: Double) -> Double {
            let fMin = 0.0
            let fSp = 200.0 / 3.0
            let minLogHz = 1000.0
            let minLogMel = (minLogHz - fMin) / fSp
            let logStep = log(6.4) / 27.0
            if mel >= minLogMel {
                return minLogHz * exp(logStep * (mel - minLogMel))
            }
            return fMin + fSp * mel
        }

        let minMel = hzToMelSlaney(0.0)
        let maxMel = hzToMelSlaney(Double(sampleRate) / 2.0)
        var melPoints = [Double](repeating: 0, count: nMels + 2)
        for i in 0..<(nMels + 2) {
            melPoints[i] = minMel + (maxMel - minMel) * Double(i) / Double(nMels + 1)
        }
        let hzPoints = melPoints.map(melToHzSlaney)

        var fftFreqs = [Double](repeating: 0, count: nFreqBins)
        for k in 0..<nFreqBins {
            fftFreqs[k] = Double(k) * Double(sampleRate) / Double(nFFT)
        }

        var filters = [Float](repeating: 0, count: nMels * nFreqBins)
        for m in 0..<nMels {
            let left = hzPoints[m]
            let center = hzPoints[m + 1]
            let right = hzPoints[m + 2]
            let enorm = 2.0 / max(right - left, 1e-12)
            let leftSpan = max(center - left, 1e-12)
            let rightSpan = max(right - center, 1e-12)
            for k in 0..<nFreqBins {
                let f = fftFreqs[k]
                let lower = (f - left) / leftSpan
                let upper = (right - f) / rightSpan
                let w = max(0.0, min(lower, upper)) * enorm
                filters[m * nFreqBins + k] = Float(w)
            }
        }
        return filters
    }()

    /// Precomputed DFT cosine/sine tables (`nFreqBins x nFFT`) for exact 400-point STFT via BLAS `cblas_sgemm`.
    private static let dftCosTable: [Float] = {
        var tbl = [Float](repeating: 0, count: nFreqBins * nFFT)
        let factor = -2.0 * Double.pi / Double(nFFT)
        for k in 0..<nFreqBins {
            for n in 0..<nFFT {
                tbl[k * nFFT + n] = Float(cos(factor * Double(k * n)))
            }
        }
        return tbl
    }()

    private static let dftSinTable: [Float] = {
        var tbl = [Float](repeating: 0, count: nFreqBins * nFFT)
        let factor = -2.0 * Double.pi / Double(nFFT)
        for k in 0..<nFreqBins {
            for n in 0..<nFFT {
                tbl[k * nFFT + n] = Float(sin(factor * Double(k * n)))
            }
        }
        return tbl
    }()

    /// Exact Qwen3-ASR 3× stride-2 Conv2D audio token count for `frameCount` mel frames.
    public static func audioTokenCount(forMelFrames frameCount: Int) -> Int {
        guard frameCount > 0 else { return 0 }
        func convLen(_ f: Int) -> Int {
            let f1 = (f - 1) / 2 + 1
            let f2 = (f1 - 1) / 2 + 1
            let f3 = (f2 - 1) / 2 + 1
            return f3
        }
        let full = frameCount / chunkFrames
        let rem = frameCount % chunkFrames
        return full * tokensPerChunk + (rem > 0 ? convLen(rem) : 0)
    }

    /// Computes `[nMels, numFrames]` row-major normalized log-mel spectrogram matching `WhisperFeatureExtractor`.
    public static func extractLogMel(mono16kSamples rawSamples: [Float]) -> (mel: [Float], numFrames: Int) {
        guard !rawSamples.isEmpty else { return ([], 0) }
        // Sanitize NaN/Inf and clamp to [-1, 1]
        let samples = rawSamples.map { s -> Float in
            guard s.isFinite else { return 0 }
            return max(-1.0, min(1.0, s))
        }

        // Reflect-pad by nFFT/2 = 200 on both ends (matching torch.stft(..., center=True, pad_mode='reflect'))
        let pad = nFFT / 2
        let n = samples.count
        var padded = [Float](repeating: 0, count: n + 2 * pad)
        func reflectIndex(_ idx: Int) -> Int {
            if n <= 1 { return 0 }
            var i = idx
            while i < 0 || i >= n {
                if i < 0 { i = -i }
                if i >= n { i = 2 * n - 2 - i }
            }
            return i
        }
        for i in 0..<padded.count {
            padded[i] = samples[reflectIndex(i - pad)]
        }

        // Whisper drops the final STFT frame (`magnitudes = stft[..., :-1]`) so T = n / hopLength
        let totalSTFTFrames = max(1, (padded.count - nFFT) / hopLength + 1)
        let numFrames = max(1, totalSTFTFrames - 1)

        // Build windowed frame matrix `X^T` of shape `[nFFT, numFrames]` row-major so vDSP_mmul needs zero transpose
        var framesT = [Float](repeating: 0, count: nFFT * numFrames)
        var tmpFrame = [Float](repeating: 0, count: nFFT)
        hannWindow.withUnsafeBufferPointer { winPtr in
            padded.withUnsafeBufferPointer { padPtr in
                for t in 0..<numFrames {
                    let start = t * hopLength
                    vDSP_vmul(
                        padPtr.baseAddress!.advanced(by: start), 1,
                        winPtr.baseAddress!, 1,
                        &tmpFrame, 1,
                        vDSP_Length(nFFT)
                    )
                    for nIdx in 0..<nFFT {
                        framesT[nIdx * numFrames + t] = tmpFrame[nIdx]
                    }
                }
            }
        }

        // Exact 400-pt DFT via Apple Accelerate vDSP_mmul (zero deprecated CBLAS warnings):
        // realOut[nFreqBins, numFrames] = dftCos[nFreqBins, nFFT] * framesT[nFFT, numFrames]
        var realOut = [Float](repeating: 0, count: nFreqBins * numFrames)
        var imagOut = [Float](repeating: 0, count: nFreqBins * numFrames)

        vDSP_mmul(
            dftCosTable, 1,
            framesT, 1,
            &realOut, 1,
            vDSP_Length(nFreqBins), vDSP_Length(numFrames), vDSP_Length(nFFT)
        )
        vDSP_mmul(
            dftSinTable, 1,
            framesT, 1,
            &imagOut, 1,
            vDSP_Length(nFreqBins), vDSP_Length(numFrames), vDSP_Length(nFFT)
        )

        // Power spectrum: |X|^2 = real^2 + imag^2
        var power = [Float](repeating: 0, count: nFreqBins * numFrames)
        vDSP_vsq(realOut, 1, &realOut, 1, vDSP_Length(power.count))
        vDSP_vsq(imagOut, 1, &imagOut, 1, vDSP_Length(power.count))
        vDSP_vadd(realOut, 1, imagOut, 1, &power, 1, vDSP_Length(power.count))

        // Mel projection: mel[nMels, numFrames] = slaneyMelFilters[nMels, nFreqBins] * power[nFreqBins, numFrames]
        var mel = [Float](repeating: 0, count: nMels * numFrames)
        vDSP_mmul(
            slaneyMelFilters, 1,
            power, 1,
            &mel, 1,
            vDSP_Length(nMels), vDSP_Length(numFrames), vDSP_Length(nFreqBins)
        )

        // Log10 + Whisper dynamic range clamp (max - 8.0) + normalize (x + 4.0) / 4.0
        var maxLog: Float = -Float.greatestFiniteMagnitude
        for i in 0..<mel.count {
            let clamped = max(mel[i], 1e-10)
            let lv = log10f(clamped)
            mel[i] = lv
            if lv > maxLog { maxLog = lv }
        }
        let floorVal = maxLog - 8.0
        for i in 0..<mel.count {
            mel[i] = (max(mel[i], floorVal) + 4.0) * 0.25
        }
        return (mel, numFrames)
    }

    /// Slices normalized log-mel into 800-frame (8s) FP16 windows + `[104]` validity masks for `encoder.mlmodelc`.
    public static func buildEncoderWindows(mono16kSamples: [Float]) -> [Qwen3ASREncoderWindow] {
        let (mel, numFrames) = extractLogMel(mono16kSamples: mono16kSamples)
        guard numFrames > 0, !mel.isEmpty else { return [] }

        let zeroFP16 = Float16(0.0).bitPattern
        let oneFP16 = Float16(1.0).bitPattern

        var windows: [Qwen3ASREncoderWindow] = []
        var start = 0
        while start < numFrames {
            let validF = min(windowFrames, numFrames - start)
            var melFP16 = [UInt16](repeating: zeroFP16, count: nMels * windowFrames)
            for m in 0..<nMels {
                let srcRow = m * numFrames + start
                let dstRow = m * windowFrames
                for f in 0..<validF {
                    melFP16[dstRow + f] = Float16(mel[srcRow + f]).bitPattern
                }
            }
            let validT = min(windowTokens, audioTokenCount(forMelFrames: validF))
            var maskFP16 = [UInt16](repeating: zeroFP16, count: windowTokens)
            for t in 0..<validT {
                maskFP16[t] = oneFP16
            }
            windows.append(Qwen3ASREncoderWindow(
                melFP16: melFP16,
                tokenMaskFP16: maskFP16,
                validTokenCount: validT,
                validFrameCount: validF
            ))
            start += windowFrames
        }
        return windows
    }

    /// Decodes a 16-bit PCM RIFF/WAVE file into normalized 16 kHz mono `Float` samples.
    public static func decodePCM16WAVToMono16k(_ wavData: Data) -> [Float]? {
        guard wavData.count >= 44 else { return nil }
        guard String(data: wavData.subdata(in: 0..<4), encoding: .ascii) == "RIFF",
              String(data: wavData.subdata(in: 8..<12), encoding: .ascii) == "WAVE"
        else {
            return nil
        }
        var offset = 12
        var channels = 1
        var srcRate = 16_000.0
        var bitsPerSample = 16
        var pcmRange: Range<Int>?

        while offset + 8 <= wavData.count {
            let id = String(data: wavData.subdata(in: offset..<(offset + 4)), encoding: .ascii) ?? ""
            let chunkSize = Int(wavData.subdata(in: (offset + 4)..<(offset + 8)).withUnsafeBytes {
                $0.load(as: UInt32.self).littleEndian
            })
            let bodyStart = offset + 8
            guard bodyStart <= wavData.count else { break }

            if id == "fmt ", chunkSize >= 16, bodyStart + 16 <= wavData.count {
                channels = Int(wavData.subdata(in: (bodyStart + 2)..<(bodyStart + 4)).withUnsafeBytes {
                    $0.load(as: UInt16.self).littleEndian
                })
                srcRate = Double(wavData.subdata(in: (bodyStart + 4)..<(bodyStart + 8)).withUnsafeBytes {
                    $0.load(as: UInt32.self).littleEndian
                })
                bitsPerSample = Int(wavData.subdata(in: (bodyStart + 14)..<(bodyStart + 16)).withUnsafeBytes {
                    $0.load(as: UInt16.self).littleEndian
                })
            } else if id == "data" {
                let end = min(wavData.count, bodyStart + chunkSize)
                pcmRange = bodyStart..<end
                break
            }
            let step = chunkSize + (chunkSize & 1)
            guard step >= 0, bodyStart + step <= wavData.count else { break }
            offset = bodyStart + step
        }

        guard bitsPerSample == 16, channels >= 1, srcRate > 0, let range = pcmRange else { return nil }
        let bytes = wavData.subdata(in: range)
        let frameBytes = channels * 2
        let frameCount = bytes.count / frameBytes
        guard frameCount > 0 else { return [] }

        var mono = [Float](repeating: 0, count: frameCount)
        let invCh = 1.0 / Float(channels)
        bytes.withUnsafeBytes { raw in
            let ptr = raw.bindMemory(to: Int16.self)
            for f in 0..<frameCount {
                var sum: Float = 0
                for c in 0..<channels {
                    sum += Float(Int16(littleEndian: ptr[f * channels + c])) / 32768.0
                }
                mono[f] = sum * invCh
            }
        }
        return PCM16WAVEncoder.resampleTo16kHzMono(samples: mono, sourceSampleRate: srcRate)
    }
}
