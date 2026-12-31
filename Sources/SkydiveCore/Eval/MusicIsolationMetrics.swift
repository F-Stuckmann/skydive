import Foundation

/// Pure signal & ASR metrics for benchmarking voice/music isolation & echo cancellation
/// (`Baseline` vs `Layer 2 WebRTC AEC3` full / linear-only / dual-path VAD-gated).
public enum MusicIsolationMetrics {
    /// Normalizes a transcript to lowercase alphanumeric word tokens matching Skydive's canonical WER rules.
    public static func normalizeWords(_ text: String) -> [String] {
        let unified = text
            .lowercased()
            .replacingOccurrences(of: "\u{2019}", with: "'")
            .replacingOccurrences(of: "\u{2018}", with: "'")
            .replacingOccurrences(of: "\u{2014}", with: " ")
            .replacingOccurrences(of: "\u{2013}", with: " ")

        var tokens: [String] = []
        var cur = ""
        func flush() {
            let trimmed = cur.trimmingCharacters(in: CharacterSet(charactersIn: "'-"))
            if !trimmed.isEmpty { tokens.append(trimmed) }
            cur.removeAll(keepingCapacity: true)
        }
        for scalar in unified.unicodeScalars {
            if CharacterSet.alphanumerics.contains(scalar) || scalar == "'" {
                cur.unicodeScalars.append(scalar)
            } else {
                flush()
            }
        }
        flush()
        return tokens
    }

    /// Word-level Levenshtein edit distance between `reference` and `hypothesis` tokens.
    public static func wordEditDistance(reference: [String], hypothesis: [String]) -> Int {
        let n = reference.count
        let m = hypothesis.count
        if n == 0 { return m }
        if m == 0 { return n }
        var prev = Array(0...m)
        var cur = [Int](repeating: 0, count: m + 1)
        for i in 1...n {
            cur[0] = i
            let r = reference[i - 1]
            for j in 1...m {
                let cost = (r == hypothesis[j - 1]) ? 0 : 1
                let del = prev[j] + 1
                let ins = cur[j - 1] + 1
                let sub = prev[j - 1] + cost
                cur[j] = min(del, min(ins, sub))
            }
            swap(&prev, &cur)
        }
        return prev[m]
    }

    /// Word Error Rate (WER) as a ratio (`editDistance / refWordCount`). Returns `0.0` if both empty.
    public static func wordErrorRate(reference: String, hypothesis: String) -> (wer: Double, edits: Int, refWords: Int) {
        let rw = normalizeWords(reference)
        let hw = normalizeWords(hypothesis)
        if rw.isEmpty {
            return (hw.isEmpty ? 0.0 : 1.0, hw.count, 0)
        }
        let ed = wordEditDistance(reference: rw, hypothesis: hw)
        return (Double(ed) / Double(rw.count), ed, rw.count)
    }

    /// Echo Return Loss Enhancement (dB): `10 * log10((E_in + eps) / (E_out + eps))`.
    /// Positive values indicate attenuation of unwanted signal energy.
    public static func erleDB(input: [Float], output: [Float], eps: Double = 1e-12) -> Double? {
        let n = min(input.count, output.count)
        guard n > 0 else { return nil }
        var eIn = 0.0
        var eOut = 0.0
        for i in 0..<n {
            let x = input[i].isFinite ? Double(input[i]) : 0.0
            let y = output[i].isFinite ? Double(output[i]) : 0.0
            eIn += x * x
            eOut += y * y
        }
        guard eIn > eps else { return nil }
        return 10.0 * log10((eIn + eps) / (eOut + eps))
    }

    /// Scale-Invariant Signal-to-Distortion Ratio (SI-SDR, dB) of `estimate` against clean `reference`.
    /// Zero-means both signals, computes projection `alpha = <est, ref> / <ref, ref>`, and returns
    /// `10 * log10(||s_target||^2 / ||e_noise||^2)`.
    public static func siSDRDB(reference: [Float], estimate: [Float], eps: Double = 1e-12) -> Double? {
        let n = min(reference.count, estimate.count)
        guard n > 0 else { return nil }
        var meanR = 0.0
        var meanE = 0.0
        for i in 0..<n {
            meanR += reference[i].isFinite ? Double(reference[i]) : 0.0
            meanE += estimate[i].isFinite ? Double(estimate[i]) : 0.0
        }
        meanR /= Double(n)
        meanE /= Double(n)

        var dot = 0.0
        var refNormSq = 0.0
        for i in 0..<n {
            let r = (reference[i].isFinite ? Double(reference[i]) : 0.0) - meanR
            let e = (estimate[i].isFinite ? Double(estimate[i]) : 0.0) - meanE
            dot += e * r
            refNormSq += r * r
        }
        guard refNormSq > eps else { return nil }
        let alpha = dot / (refNormSq + eps)

        var targetEnergy = 0.0
        var noiseEnergy = 0.0
        for i in 0..<n {
            let r = (reference[i].isFinite ? Double(reference[i]) : 0.0) - meanR
            let e = (estimate[i].isFinite ? Double(estimate[i]) : 0.0) - meanE
            let sTarget = alpha * r
            let eNoise = e - sTarget
            targetEnergy += sTarget * sTarget
            noiseEnergy += eNoise * eNoise
        }
        guard targetEnergy > eps else { return -60.0 }
        let db = 10.0 * log10((targetEnergy + eps) / (noiseEnergy + eps))
        return max(-60.0, min(60.0, db))
    }

    /// Lag-aligned SI-SDR (dB): searches integer sample shifts in `[-maxLagSamples, +maxLagSamples]`
    /// (positive lag = `estimate` delayed relative to `reference`) using fast coarse-to-fine
    /// cross-correlation so causal framing/lookahead delays (e.g. WebRTC AEC3)
    /// do not artificially destroy SI-SDR.
    public static func lagAlignedSISDRDB(
        reference: [Float],
        estimate: [Float],
        maxLagSamples: Int = 1600,
        eps: Double = 1e-12
    ) -> Double? {
        let n = min(reference.count, estimate.count)
        guard n > 64 else { return siSDRDB(reference: reference, estimate: estimate, eps: eps) }
        let maxLag = min(maxLagSamples, n / 4)
        // Use up to 4 s of audio for lag estimation so it stays fast.
        let winLen = min(n, 64_000)
        let evalStart = max(0, (n - winLen) / 2)

        func corr(lag: Int) -> Double {
            let rStart = evalStart + max(0, -lag)
            let eStart = evalStart + max(0, lag)
            let len = min(winLen - abs(lag), n - max(rStart, eStart))
            guard len > 0 else { return -Double.infinity }
            var sum = 0.0
            var i = 0
            while i < len {
                sum += Double(reference[rStart + i]) * Double(estimate[eStart + i])
                i += 2
            }
            return sum
        }

        // Coarse search (step 8) across [-maxLag, +maxLag]
        var bestLag = 0
        var bestScore = -Double.infinity
        var lag = -maxLag
        while lag <= maxLag {
            let s = corr(lag: lag)
            if s > bestScore {
                bestScore = s
                bestLag = lag
            }
            lag += 8
        }

        // Fine search (step 1) around coarse peak
        let fineLo = max(-maxLag, bestLag - 16)
        let fineHi = min(maxLag, bestLag + 16)
        for cand in fineLo...fineHi {
            let s = corr(lag: cand)
            if s > bestScore {
                bestScore = s
                bestLag = cand
            }
        }

        let rStart = max(0, -bestLag)
        let eStart = max(0, bestLag)
        let alignedLen = min(reference.count - rStart, estimate.count - eStart)
        guard alignedLen > 0 else { return nil }
        return siSDRDB(
            reference: Array(reference[rStart..<(rStart + alignedLen)]),
            estimate: Array(estimate[eStart..<(eStart + alignedLen)]),
            eps: eps
        )
    }

    /// Computes Silero VAD speech-frame ratio (`prob >= threshold`) across 512-sample chunks.
    public static func vadSpeechFrameRatio(
        samples16k: [Float],
        scorer: any SpeechProbabilityScorer,
        threshold: Float = 0.50
    ) -> Double {
        let chunk = scorer.chunkSampleCount
        guard chunk > 0, !samples16k.isEmpty else { return 0.0 }
        scorer.resetState()
        var totalFrames = 0
        var speechFrames = 0
        var offset = 0
        while offset + chunk <= samples16k.count {
            let slice = Array(samples16k[offset..<(offset + chunk)])
            let prob = scorer.predictSpeechProbability(chunk16k: slice)
            totalFrames += 1
            if prob >= threshold { speechFrames += 1 }
            offset += chunk
        }
        guard totalFrames > 0 else { return 0.0 }
        return Double(speechFrames) / Double(totalFrames)
    }
}

/// Result produced by `DualPathVADGate.apply(...)`.
public struct DualPathVADGateResult: Sendable, Equatable {
    public let hasSustainedSpeech: Bool
    public let speechFrameRatio: Double
    public let activeFrameCount: Int
    public let maskedSamples: [Float]

    public init(
        hasSustainedSpeech: Bool,
        speechFrameRatio: Double,
        activeFrameCount: Int,
        maskedSamples: [Float]
    ) {
        self.hasSustainedSpeech = hasSustainedSpeech
        self.speechFrameRatio = speechFrameRatio
        self.activeFrameCount = activeFrameCount
        self.maskedSamples = maskedSamples
    }
}

/// Dual-path echo-aware VAD gate:
/// Runs Silero VAD on the aggressive AEC3-suppressed control stream (`vadSignal16k`) so
/// far-end speaker/music audio cannot false-trigger transcription, while extracting clean
/// speech regions (with pre-roll & hangover + 10 ms fades) from the gentler `sttSignal16k`
/// stream (raw mic or pure linear AEC3 subtraction) to preserve ASR accuracy during double-talk.
public enum DualPathVADGate {
    /// Utterance-level speech gate: runs Silero VAD with onset/release hysteresis on the
    /// nonlinear-suppressed AEC3 control signal (`vadSignal16k`) without masking or chopping
    /// any samples of the STT audio stream (`layer2_linear`).
    public static func hasSustainedSpeech(
        vadSignal16k: [Float],
        scorer: any SpeechProbabilityScorer,
        onsetThreshold: Float = 0.50,
        releaseThreshold: Float = 0.35,
        minConsecutiveOnsetFrames: Int = 2,
        minTotalSpeechFrames: Int = 3
    ) -> Bool {
        let chunk = scorer.chunkSampleCount
        guard chunk > 0, vadSignal16k.count >= chunk else { return false }
        let frameCount = vadSignal16k.count / chunk
        scorer.resetState()

        var inSpeech = false
        var consecutiveOnset = 0
        var activeCount = 0
        let requiredTotal = max(1, minTotalSpeechFrames)
        let requiredOnset = max(1, minConsecutiveOnsetFrames)

        for f in 0..<frameCount {
            let start = f * chunk
            let slice = Array(vadSignal16k[start..<(start + chunk)])
            let prob = scorer.predictSpeechProbability(chunk16k: slice)
            if inSpeech {
                if prob >= releaseThreshold {
                    activeCount += 1
                    if activeCount >= requiredTotal { return true }
                } else {
                    inSpeech = false
                    consecutiveOnset = 0
                }
            } else {
                if prob >= onsetThreshold {
                    consecutiveOnset += 1
                    if consecutiveOnset >= requiredOnset {
                        inSpeech = true
                        activeCount += consecutiveOnset
                        if activeCount >= requiredTotal { return true }
                    }
                } else {
                    consecutiveOnset = 0
                }
            }
        }
        return activeCount >= requiredTotal
    }

    public static func apply(
        vadSignal16k: [Float],
        sttSignal16k: [Float],
        scorer: any SpeechProbabilityScorer,
        onsetThreshold: Float = 0.50,
        releaseThreshold: Float = 0.35,
        minConsecutiveOnsetFrames: Int = 2,
        minTotalSpeechFrames: Int = 4,
        preRollFrames: Int = 8,
        hangoverFrames: Int = 16,
        fadeSamples: Int = 160
    ) -> DualPathVADGateResult {
        let chunk = scorer.chunkSampleCount
        let n = min(vadSignal16k.count, sttSignal16k.count)
        guard chunk > 0, n >= chunk else {
            return DualPathVADGateResult(
                hasSustainedSpeech: false,
                speechFrameRatio: 0.0,
                activeFrameCount: 0,
                maskedSamples: []
            )
        }

        let frameCount = n / chunk
        scorer.resetState()

        var active = [Bool](repeating: false, count: frameCount)
        var inSpeech = false
        var consecutiveOnset = 0
        var activeCount = 0

        for f in 0..<frameCount {
            let start = f * chunk
            let slice = Array(vadSignal16k[start..<(start + chunk)])
            let prob = scorer.predictSpeechProbability(chunk16k: slice)
            if inSpeech {
                if prob >= releaseThreshold {
                    active[f] = true
                    activeCount += 1
                } else {
                    inSpeech = false
                    consecutiveOnset = 0
                }
            } else {
                if prob >= onsetThreshold {
                    consecutiveOnset += 1
                    if consecutiveOnset >= max(1, minConsecutiveOnsetFrames) {
                        inSpeech = true
                        let backfillStart = max(0, f - consecutiveOnset + 1)
                        for b in backfillStart...f {
                            if !active[b] {
                                active[b] = true
                                activeCount += 1
                            }
                        }
                    }
                } else {
                    consecutiveOnset = 0
                }
            }
        }

        let speechRatio = frameCount > 0 ? Double(activeCount) / Double(frameCount) : 0.0
        guard activeCount >= max(1, minTotalSpeechFrames) else {
            return DualPathVADGateResult(
                hasSustainedSpeech: false,
                speechFrameRatio: speechRatio,
                activeFrameCount: activeCount,
                maskedSamples: []
            )
        }

        // Expand active mask with pre-roll before and hangover after each active frame.
        var keep = [Bool](repeating: false, count: frameCount)
        let pre = max(0, preRollFrames)
        let hang = max(0, hangoverFrames)
        for f in 0..<frameCount where active[f] {
            let lo = max(0, f - pre)
            let hi = min(frameCount - 1, f + hang)
            for k in lo...hi {
                keep[k] = true
            }
        }

        // Build sample-aligned mask with short linear fades at inactive<->active boundaries.
        var masked = [Float](repeating: 0.0, count: n)
        let fade = max(0, fadeSamples)
        var f = 0
        while f < frameCount {
            guard keep[f] else {
                f += 1
                continue
            }
            let segStartFrame = f
            while f < frameCount && keep[f] {
                f += 1
            }
            let segEndFrame = f
            let sStart = segStartFrame * chunk
            let sEnd = min(n, segEndFrame == frameCount ? n : segEndFrame * chunk)
            let segLen = sEnd - sStart
            for i in 0..<segLen {
                var gain: Float = 1.0
                if segStartFrame > 0 && fade > 0 && i < fade {
                    gain = min(gain, Float(i) / Float(fade))
                }
                if segEndFrame < frameCount && fade > 0 && i >= segLen - fade {
                    gain = min(gain, Float(segLen - 1 - i) / Float(fade))
                }
                let raw = sttSignal16k[sStart + i]
                masked[sStart + i] = raw.isFinite ? raw * gain : 0.0
            }
        }

        return DualPathVADGateResult(
            hasSustainedSpeech: true,
            speechFrameRatio: speechRatio,
            activeFrameCount: activeCount,
            maskedSamples: masked
        )
    }
}
