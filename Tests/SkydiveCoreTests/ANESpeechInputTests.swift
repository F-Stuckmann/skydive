import AVFAudio
import Foundation
import XCTest
@testable import SkydiveCore

final class ANESpeechInputTests: XCTestCase {
    func testHysteresisVADRejectsSingleFrameClickAndRetainsMidSentencePause() {
        var vad = HysteresisVAD(
            onsetThreshold: 0.05,
            releaseThreshold: 0.02,
            onsetFramesRequired: 2,
            hangoverSeconds: 0.30,
            maxUtteranceSeconds: 5.0
        )
        let rate: Double = 16_000
        let frame100ms = 1_600
        let loudFrame = [Float](repeating: 0.25, count: frame100ms)
        let quietFrame = [Float](repeating: 0.001, count: frame100ms)

        // Empty frame is safe no-op
        XCTAssertEqual(vad.processFrame(monoSamples: [], sampleRate: rate), .none)

        // Single transient click frame MUST NOT trigger speechStarted
        XCTAssertEqual(vad.processFrame(monoSamples: loudFrame, sampleRate: rate), .none)
        XCTAssertEqual(vad.processFrame(monoSamples: quietFrame, sampleRate: rate), .none)
        XCTAssertFalse(vad.isCurrentlySpeaking)

        // Two consecutive loud frames trigger speechStarted
        XCTAssertEqual(vad.processFrame(monoSamples: loudFrame, sampleRate: rate), .none)
        XCTAssertEqual(vad.processFrame(monoSamples: loudFrame, sampleRate: rate), .speechStarted)
        XCTAssertTrue(vad.isCurrentlySpeaking)

        // 200ms mid-sentence pause (< 300ms hangover) keeps utterance alive
        XCTAssertEqual(vad.processFrame(monoSamples: quietFrame, sampleRate: rate), .speechContinuing)
        XCTAssertEqual(vad.processFrame(monoSamples: quietFrame, sampleRate: rate), .speechContinuing)

        // Speaking resumes -> silence counter resets
        XCTAssertEqual(vad.processFrame(monoSamples: loudFrame, sampleRate: rate), .speechContinuing)

        // 300ms trailing silence -> completes utterance with pre-roll + speech samples
        XCTAssertEqual(vad.processFrame(monoSamples: quietFrame, sampleRate: rate), .speechContinuing)
        XCTAssertEqual(vad.processFrame(monoSamples: quietFrame, sampleRate: rate), .speechContinuing)
        let completion = vad.processFrame(monoSamples: quietFrame, sampleRate: rate)
        guard case .utteranceComplete(let samples) = completion else {
            return XCTFail("Expected utteranceComplete after hangover silence, got \(completion)")
        }
        XCTAssertGreaterThanOrEqual(samples.count, frame100ms * 7)
        XCTAssertFalse(vad.isCurrentlySpeaking)
    }

    func testAdaptiveHysteresisVADReleasesCleanlyInElevatedAmbientRoomNoise() {
        // Reproduce real room conditions: 0.0033 RMS ambient noise (above fixed 0.0020 releaseThreshold)
        // surrounding 0.016 RMS speech -> VAD must NOT stay stuck open until hotkey stop.
        let rate = 16_000.0
        var vad = HysteresisVAD(
            onsetThreshold: 0.0040,
            releaseThreshold: 0.0020,
            onsetFramesRequired: 3,
            hangoverSeconds: 0.42,
            maxUtteranceSeconds: 18.0,
            analysisFrameSeconds: 0.020,
            onsetDurationSeconds: 0.060,
            preRollSeconds: 0.35,
            adaptiveNoiseFloor: true
        )

        var waveform: [Float] = []
        // 0.6s ambient room noise (~0.0033 RMS)
        for i in 0..<Int(rate * 0.6) {
            waveform.append(Float(0.0046 * sin(Double(i) * 0.17)))
        }
        // 1.5s real speech (~0.016 RMS)
        for i in 0..<Int(rate * 1.5) {
            waveform.append(Float(0.023 * sin(Double(i) * 0.09)))
        }
        // 1.0s trailing ambient room noise (~0.0033 RMS)
        for i in 0..<Int(rate * 1.0) {
            waveform.append(Float(0.0046 * sin(Double(i) * 0.17)))
        }

        let actions = vad.processFrames(monoSamples: waveform, sampleRate: rate)
        let startedCount = actions.filter { $0 == .speechStarted }.count
        let completedCount = actions.filter {
            if case .utteranceComplete = $0 { return true }
            return false
        }.count

        XCTAssertEqual(startedCount, 1, "Ambient room noise must not trigger false speech onset")
        XCTAssertEqual(completedCount, 1, "VAD must release ~0.42s after speech ends even when room noise is 0.0033 RMS")
        XCTAssertFalse(vad.isCurrentlySpeaking)
    }

    func testPCM16WAVEncoderHeaderResamplingAndClippingSafety() {
        let emptyWAV = PCM16WAVEncoder.encode16kHzMonoWAV(samples: [], sourceSampleRate: 48_000)
        XCTAssertEqual(emptyWAV.count, 44)
        XCTAssertEqual(String(data: emptyWAV.subdata(in: 0..<4), encoding: .ascii), "RIFF")
        XCTAssertEqual(String(data: emptyWAV.subdata(in: 8..<12), encoding: .ascii), "WAVE")

        var samples48k = [Float](repeating: 0.5, count: 24_000)
        samples48k[0] = 2.5
        samples48k[3] = -3.0

        let wav = PCM16WAVEncoder.encode16kHzMonoWAV(samples: samples48k, sourceSampleRate: 48_000)
        XCTAssertEqual(wav.count, 44 + 8_000 * 2)

        let sampleRateLE = wav.subdata(in: 24..<28).withUnsafeBytes { $0.load(as: UInt32.self).littleEndian }
        XCTAssertEqual(sampleRateLE, 16_000)

        let firstSample = wav.subdata(in: 44..<46).withUnsafeBytes { $0.load(as: Int16.self).littleEndian }
        XCTAssertEqual(firstSample, 32767)

        let secondSample = wav.subdata(in: 46..<48).withUnsafeBytes { $0.load(as: Int16.self).littleEndian }
        XCTAssertEqual(secondSample, -32767)
    }

    func testAppleSpeechAnalyzerLocaleResolutionAndANEFormatConversionEdgeCases() async throws {
        // 1. Non-standard region locale like `en_DE` resolves cleanly to a supported English locale
        let resolvedEnDE = await AppleSpeechAnalyzerBackend.resolveBestLocale(
            preferredLocale: Locale(identifier: "en_DE"),
            environment: [:]
        )
        XCTAssertEqual(resolvedEnDE.language.languageCode?.identifier, "en")

        // 2. Explicit env override `SKYDIVE_STT_LOCALE=de_DE` resolves to German
        let resolvedDE = await AppleSpeechAnalyzerBackend.resolveBestLocale(
            preferredLocale: Locale(identifier: "en_US"),
            environment: ["SKYDIVE_STT_LOCALE": "de_DE"]
        )
        XCTAssertEqual(resolvedDE.language.languageCode?.identifier, "de")

        // 3. Static status reports local ANE SpeechAnalyzer
        let status = AppleSpeechAnalyzerBackend.checkStaticStatus()
        XCTAssertTrue(status.isLocal)
        XCTAssertTrue(status.name.contains("ANE"))

        // 4. Multi-channel VoiceProcessingIO layout -> Int16 16 kHz Mono (`SpeechAnalyzer` native format) preserves ch 0
        let aneFormat = try XCTUnwrap(AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000, channels: 1, interleaved: false))
        let layout = try XCTUnwrap(AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_DiscreteInOrder | 3))
        let sourceFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000, interleaved: false, channelLayout: layout)
        let converter = try XCTUnwrap(VoiceProcessingAudioCapture.makeConverter(from: sourceFormat, to: aneFormat))
        let input = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: sourceFormat, frameCapacity: 512))
        let output = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: aneFormat, frameCapacity: 512))
        input.frameLength = 512
        for ch in 0..<3 {
            for i in 0..<512 {
                input.floatChannelData![ch][i] = (ch == 0) ? 0.5 : 0.0
            }
        }
        try converter.convert(to: output, from: input)
        XCTAssertEqual(output.frameLength, 512)
        let midVal = try XCTUnwrap(output.int16ChannelData?[0][256])
        XCTAssertGreaterThan(midVal, 15_000, "Channel 0 signal must map cleanly into Int16 ANE SpeechAnalyzer buffer")
        XCTAssertGreaterThan(AudioEnergyVAD.rmsLevel(buffer: output), 0.4)
    }

    func testLosslessAudioCaptureRingBufferBitExactInt16FIFOAndEdgeCases() throws {
        // 1. Bit-exact Int16 encoding preserves boundary values (including Int16.min = -32768)
        let boundarySamples: [Int16] = [Int16.min, -12345, -1, 0, 1, 12345, Int16.max]
        let wav = PCM16WAVEncoder.encodePCM16WAV(int16Samples: boundarySamples, sampleRate: 16_000)
        XCTAssertEqual(wav.count, 44 + boundarySamples.count * 2)
        for (idx, expected) in boundarySamples.enumerated() {
            let offset = 44 + idx * 2
            let decoded = wav.subdata(in: offset..<(offset + 2)).withUnsafeBytes {
                $0.load(as: Int16.self).littleEndian
            }
            XCTAssertEqual(decoded, expected, "Sample \(idx) must survive Int16 WAV encoding bit-exactly")
        }

        // Empty Int16 input produces valid 44-byte header
        let emptyInt16WAV = PCM16WAVEncoder.encodePCM16WAV(int16Samples: [], sampleRate: 16_000)
        XCTAssertEqual(emptyInt16WAV.count, 44)

        // 2. Synchronous AVAudioPCMBuffer capture preserves bit-exact Int16 values & strict FIFO order
        let ring = LosslessAudioCaptureRingBuffer(maxDurationSeconds: 1.0, maxQueuedUtterances: 4)
        XCTAssertNil(ring.snapshotCurrentUtteranceWAV(), "Empty buffer snapshot must return nil")
        XCTAssertNil(ring.consumeNextUtteranceWAV())

        let fmt16kInt16 = try XCTUnwrap(AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000, channels: 1, interleaved: true))
        let buf1 = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: fmt16kInt16, frameCapacity: 4))
        buf1.frameLength = 4
        let expected1: [Int16] = [101, -202, 303, Int16.min]
        for i in 0..<4 { buf1.int16ChannelData![0][i] = expected1[i] }

        // Zero-length buffer must be ignored safely
        let emptyBuf = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: fmt16kInt16, frameCapacity: 4))
        emptyBuf.frameLength = 0
        ring.append(buffer: emptyBuf)
        ring.append(buffer: buf1)

        let snap1 = try XCTUnwrap(ring.snapshotCurrentUtteranceWAV(clearLiveBuffer: true))
        XCTAssertEqual(snap1.count, 44 + 8)
        for i in 0..<4 {
            let val = snap1.subdata(in: (44 + i * 2)..<(46 + i * 2)).withUnsafeBytes {
                $0.load(as: Int16.self).littleEndian
            }
            XCTAssertEqual(val, expected1[i])
        }

        // 3. Back-to-back utterances stay isolated in FIFO queue (utterance 2 never overwrites utterance 1)
        let buf2 = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: fmt16kInt16, frameCapacity: 2))
        buf2.frameLength = 2
        buf2.int16ChannelData![0][0] = 777
        buf2.int16ChannelData![0][1] = -888
        ring.append(buffer: buf2)
        let snap2 = try XCTUnwrap(ring.snapshotCurrentUtteranceWAV(clearLiveBuffer: true))
        XCTAssertEqual(snap2.count, 44 + 4)

        XCTAssertEqual(ring.consumeNextUtteranceWAV(), snap1, "First consume must return utterance 1")
        XCTAssertEqual(ring.consumeNextUtteranceWAV(), snap2, "Second consume must return utterance 2")
        XCTAssertEqual(ring.consumeNextUtteranceWAV(), snap2, "Fallback returns latest WAV after queue drains")

        // 4. Max-duration ring eviction keeps newest samples and caps memory
        let huge = [Int16](repeating: 42, count: 20_000) // > 1.0s (16_000 samples)
        ring.appendInt16(huge, sampleRate: 16_000)
        ring.appendInt16([9999], sampleRate: 16_000)
        let capped = try XCTUnwrap(ring.snapshotCurrentUtteranceWAV(clearLiveBuffer: true))
        XCTAssertEqual(capped.count, 44 + 16_000 * 2)
        let lastVal = capped.subdata(in: (capped.count - 2)..<capped.count).withUnsafeBytes {
            $0.load(as: Int16.self).littleEndian
        }
        XCTAssertEqual(lastVal, 9999, "Ring eviction must retain newest trailing samples")

        // 5. Reset clears live buffer and queued snapshots
        ring.reset()
        XCTAssertNil(ring.latestCapturedWAVData())
        XCTAssertNil(ring.consumeNextUtteranceWAV())

        // 6. Direct segmented utterance recording encodes exact samples without prior silence
        ring.appendInt16([Int16](repeating: 0, count: 16_000), sampleRate: 16_000)
        let directWAV = try XCTUnwrap(ring.recordUtteranceWAV(samples: [0.25, -0.25, 0.5, -0.5], sampleRate: 16_000))
        XCTAssertEqual(directWAV.count, 44 + 8)
        XCTAssertEqual(ring.consumeNextUtteranceWAV(), directWAV)
    }

    func testHysteresisVADMultiFramePreRollPreservesLeadingConsonantsAndRejectsClicks() {
        var vad = HysteresisVAD(
            onsetThreshold: 0.010,
            releaseThreshold: 0.005,
            onsetFramesRequired: 4,
            hangoverSeconds: 0.20,
            maxUtteranceSeconds: 5.0
        )
        let rate: Double = 16_000
        let frame50ms = 800
        let silence = [Float](repeating: 0.0005, count: frame50ms)
        let click = [Float](repeating: 0.05, count: frame50ms)
        let speech = [Float](repeating: 0.03, count: frame50ms)

        // 3 frames of click (< onsetFramesRequired=4) must NOT trigger speechStarted
        XCTAssertEqual(vad.processFrame(monoSamples: silence, sampleRate: rate), .none)
        XCTAssertEqual(vad.processFrame(monoSamples: click, sampleRate: rate), .none)
        XCTAssertEqual(vad.processFrame(monoSamples: click, sampleRate: rate), .none)
        XCTAssertEqual(vad.processFrame(monoSamples: click, sampleRate: rate), .none)
        XCTAssertEqual(vad.processFrame(monoSamples: silence, sampleRate: rate), .none)
        XCTAssertFalse(vad.isCurrentlySpeaking)

        // 4 consecutive speech frames DO trigger, and retain pre-roll frames prior to onset
        XCTAssertEqual(vad.processFrame(monoSamples: speech, sampleRate: rate), .none)
        XCTAssertEqual(vad.processFrame(monoSamples: speech, sampleRate: rate), .none)
        XCTAssertEqual(vad.processFrame(monoSamples: speech, sampleRate: rate), .none)
        XCTAssertEqual(vad.processFrame(monoSamples: speech, sampleRate: rate), .speechStarted)
        XCTAssertTrue(vad.isCurrentlySpeaking)

        // 4 silent frames (200ms hangover) complete utterance with all 4 onset frames + pre-roll
        XCTAssertEqual(vad.processFrame(monoSamples: silence, sampleRate: rate), .speechContinuing)
        XCTAssertEqual(vad.processFrame(monoSamples: silence, sampleRate: rate), .speechContinuing)
        XCTAssertEqual(vad.processFrame(monoSamples: silence, sampleRate: rate), .speechContinuing)
        let done = vad.processFrame(monoSamples: silence, sampleRate: rate)
        guard case .utteranceComplete(let completed) = done else {
            return XCTFail("Expected utteranceComplete, got \(done)")
        }
        // At least 4 onset + 4 hangover + pre-roll frames preserved
        XCTAssertGreaterThanOrEqual(completed.count, frame50ms * 9)
    }

    func testTimeBasedSubFrameVADIsInvariantAcrossVPIO100msAndDirectHAL10msBuffers() {
        let rate: Double = 16_000.0
        func makeVAD() -> HysteresisVAD {
            HysteresisVAD(
                onsetThreshold: 0.0040,
                releaseThreshold: 0.0020,
                onsetFramesRequired: 3,
                hangoverSeconds: 0.40,
                maxUtteranceSeconds: 10.0,
                analysisFrameSeconds: 0.020,
                onsetDurationSeconds: 0.060,
                preRollSeconds: 0.35,
                adaptiveNoiseFloor: true
            )
        }

        // Build realistic quiet desk-distance MacBook Pro mic recording:
        // 0.6s ambient noise (~0.0007 RMS) + 1.0s quiet speech (0.0055 RMS) + 0.6s trailing silence
        var waveform: [Float] = []
        let ambientSamples = Int(rate * 0.6)
        let speechSamples = Int(rate * 1.0)
        let tailSamples = Int(rate * 0.6)
        waveform.reserveCapacity(ambientSamples + speechSamples + tailSamples)
        for i in 0..<ambientSamples {
            waveform.append(Float(0.0009 * sin(Double(i) * 0.13)))
        }
        for i in 0..<speechSamples {
            // Speech-like modulated amplitude (~0.0055 RMS, peak ~0.009 — below old 0.010 threshold!)
            waveform.append(Float(0.0085 * sin(Double(i) * 0.09)))
        }
        for i in 0..<tailSamples {
            waveform.append(Float(0.0007 * sin(Double(i) * 0.13)))
        }

        func run(chunkSize: Int) -> (startedCount: Int, utterances: [[Float]]) {
            var vad = makeVAD()
            // Edge cases: empty & invalid rate are safe no-ops
            XCTAssertTrue(vad.processFrames(monoSamples: [], sampleRate: rate).isEmpty)
            XCTAssertTrue(vad.processFrames(monoSamples: [0.1, 0.2], sampleRate: 0).isEmpty)

            var started = 0
            var utterances: [[Float]] = []
            var idx = 0
            while idx < waveform.count {
                let end = min(idx + chunkSize, waveform.count)
                let slice = Array(waveform[idx..<end])
                for action in vad.processFrames(monoSamples: slice, sampleRate: rate) {
                    switch action {
                    case .speechStarted: started += 1
                    case .utteranceComplete(let utt): utterances.append(utt)
                    case .none, .speechContinuing: break
                    }
                }
                idx = end
            }
            if let flushed = vad.flush() {
                utterances.append(flushed)
            }
            return (started, utterances)
        }

        // Run identical quiet speech through BOTH VPIO (~102 ms = 1632 samples) and DirectHAL (~10.7 ms = 171 samples)
        let vpioResult = run(chunkSize: 1632)
        let halResult = run(chunkSize: 171)

        XCTAssertEqual(vpioResult.startedCount, 1, "102 ms VPIO tap callbacks must trigger onset on quiet desk speech")
        XCTAssertEqual(halResult.startedCount, 1, "10.7 ms DirectHAL callbacks must trigger onset on quiet desk speech")
        XCTAssertEqual(vpioResult.utterances.count, 1)
        XCTAssertEqual(halResult.utterances.count, 1)

        // Captured lengths must match closely and preserve >= 300ms pre-roll + 1.0s speech + 0.4s hangover
        let vpioDur = Double(vpioResult.utterances[0].count) / rate
        let halDur = Double(halResult.utterances[0].count) / rate
        XCTAssertEqual(vpioDur, halDur, accuracy: 0.05, "VPIO and DirectHAL must segment identical utterance durations")
        XCTAssertGreaterThanOrEqual(vpioDur, 1.65, "Must preserve 350ms pre-roll + speech + hangover")

        // Edge case: ambient noise + isolated 30 ms transient keyboard click MUST NOT trigger either chunk size
        var clickWave = [Float](repeating: 0, count: Int(rate * 1.5))
        for i in 0..<clickWave.count {
            clickWave[i] = Float(0.0010 * sin(Double(i) * 0.17))
        }
        for i in 8_000..<(8_000 + 480) { // 30 ms click (< 60 ms onsetDurationSeconds)
            clickWave[i] = 0.08
        }
        for chunkSize in [1632, 171] {
            var vad = makeVAD()
            var triggered = false
            var idx = 0
            while idx < clickWave.count {
                let end = min(idx + chunkSize, clickWave.count)
                let acts = vad.processFrames(monoSamples: Array(clickWave[idx..<end]), sampleRate: rate)
                if acts.contains(where: { if case .speechStarted = $0 { return true }; if case .utteranceComplete = $0 { return true }; return false }) {
                    triggered = true
                }
                idx = end
            }
            XCTAssertFalse(triggered, "30 ms click in ambient noise must NOT trigger VAD at chunkSize=\(chunkSize)")
        }

        // Edge case: adaptive noise floor rises above continuous background hum (0.004 RMS) without false-triggering
        var humVAD = makeVAD()
        let humFrame = [Float](repeating: 0.0035, count: 320) // 20 ms at 16 kHz, just under 0.0040 base onset
        for _ in 0..<60 {
            _ = humVAD.processFrames(monoSamples: humFrame, sampleRate: rate)
        }
        XCTAssertGreaterThan(humVAD.currentEffectiveOnsetThreshold, 0.006, "Adaptive noise floor must raise onset above steady hum")
        XCTAssertLessThanOrEqual(humVAD.currentEffectiveOnsetThreshold, humVAD.maxAdaptiveOnsetThreshold)
    }

    func testLosslessAudioCaptureRingBufferSnapshotLiveMonoFloatSamplesEdgeCases() {
        let ring = LosslessAudioCaptureRingBuffer(maxDurationSeconds: 2.0, maxQueuedUtterances: 4)
        XCTAssertNil(ring.snapshotLiveMonoFloatSamples(), "Empty ring buffer must return nil")

        // Float path + preserve vs clear
        ring.appendFloats([0.1, -0.2, 0.3], sampleRate: 16_000)
        let peeked = ring.snapshotLiveMonoFloatSamples(clearLiveBuffer: false)
        XCTAssertEqual(peeked?.samples.count, 3)
        XCTAssertEqual(peeked?.sampleRate, 16_000)

        let cleared = ring.snapshotLiveMonoFloatSamples(clearLiveBuffer: true)
        XCTAssertEqual(cleared?.samples.count, 3)
        XCTAssertNil(ring.snapshotLiveMonoFloatSamples(), "Live buffer must be empty after clearLiveBuffer: true")

        // Int16 path converts cleanly to normalized floats
        let intRing = LosslessAudioCaptureRingBuffer(maxDurationSeconds: 2.0, maxQueuedUtterances: 4)
        intRing.appendInt16([16384, -16384], sampleRate: 16_000)
        let intSnap = intRing.snapshotLiveMonoFloatSamples(clearLiveBuffer: true)
        XCTAssertEqual(intSnap?.samples.count, 2)
        XCTAssertEqual(intSnap?.samples[0] ?? 0, 0.5, accuracy: 1e-4)
        XCTAssertEqual(intSnap?.samples[1] ?? 0, -0.5, accuracy: 1e-4)
    }

    func testHysteresisVADPreservesHysteresisInvariantAndMidThoughtPauseForOffAxisSpeech() {
        let rate = 16_000.0
        var vad = HysteresisVAD.makeContinuousDictationVAD()

        // 1. Feed ambient noise, then a loud syllable peak (~0.04 RMS), verify strict hysteresis invariant
        //    `effRelease <= effOnset * 0.85` (never inverts release above onset).
        let loudSyllable = (0..<Int(rate * 0.25)).map { i in Float(0.056 * sin(Double(i) * 0.11)) }
        _ = vad.processFrames(monoSamples: loudSyllable, sampleRate: rate)
        XCTAssertTrue(vad.isCurrentlySpeaking)
        XCTAssertLessThanOrEqual(
            vad.currentEffectiveReleaseThreshold,
            vad.currentEffectiveOnsetThreshold * 0.85 + 1e-6,
            "Release threshold must stay strictly below onset threshold even after a loud syllable"
        )

        // 2. Quiet off-axis speech (0.005 RMS) with a 0.60s mid-thought pause must stay ONE utterance
        //    under makeContinuousDictationVAD (hangoverSeconds = 0.75s).
        var offAxisVAD = HysteresisVAD.makeContinuousDictationVAD()
        var waveform: [Float] = []
        waveform.append(contentsOf: [Float](repeating: 0.0005, count: Int(rate * 0.5))) // leading ambient
        waveform.append(contentsOf: (0..<Int(rate * 0.8)).map { i in Float(0.0072 * sin(Double(i) * 0.09)) }) // ~0.0051 RMS
        waveform.append(contentsOf: [Float](repeating: 0.0005, count: Int(rate * 0.60))) // mid-thought pause < 0.75s
        waveform.append(contentsOf: (0..<Int(rate * 0.8)).map { i in Float(0.0072 * sin(Double(i) * 0.09)) }) // continues
        waveform.append(contentsOf: [Float](repeating: 0.0005, count: Int(rate * 1.0))) // trailing silence > 0.75s

        let actions = offAxisVAD.processFrames(monoSamples: waveform, sampleRate: rate)
        let started = actions.filter { $0 == .speechStarted }.count
        let completed = actions.compactMap { action -> [Float]? in
            if case .utteranceComplete(let seg) = action { return seg }
            return nil
        }
        XCTAssertEqual(started, 1, "0.60s mid-thought pause in quiet off-axis speech must not split utterance")
        XCTAssertEqual(completed.count, 1)

        // 3. observeAmbientNoise raises noise floor monotonically up to cap and ignores invalid inputs.
        let initialFloor = offAxisVAD.currentNoiseFloorEstimate
        offAxisVAD.observeAmbientNoise(rms: .nan)
        offAxisVAD.observeAmbientNoise(rms: .infinity)
        offAxisVAD.observeAmbientNoise(rms: -0.05)
        offAxisVAD.observeAmbientNoise(rms: 0.0)
        XCTAssertEqual(offAxisVAD.currentNoiseFloorEstimate, initialFloor)

        offAxisVAD.observeAmbientNoise(rms: 0.004)
        let raisedFloor = offAxisVAD.currentNoiseFloorEstimate
        XCTAssertGreaterThan(raisedFloor, initialFloor)
        // Lower RMS must not lower the floor
        offAxisVAD.observeAmbientNoise(rms: 0.0001)
        XCTAssertEqual(offAxisVAD.currentNoiseFloorEstimate, raisedFloor)
        // Extreme RMS is clamped to maxAdaptiveNoiseFloor (derived from maxAdaptiveReleaseThreshold)
        for _ in 0..<40 {
            offAxisVAD.observeAmbientNoise(rms: 0.5)
        }
        XCTAssertLessThanOrEqual(offAxisVAD.currentNoiseFloorEstimate, offAxisVAD.maxAdaptiveNoiseFloor + 1e-6)
    }

    func testNormalizeSpeechForASROffAxisQuietSpeechAndEdgeCases() {
        let rate = 16_000.0

        // 1. Empty input
        XCTAssertTrue(AudioSignalProcessor.normalizeSpeechForASR([]).isEmpty)

        // 2. NaN / Inf sanitization & pure silence untouched
        let dirtySilence: [Float] = [.nan, .infinity, -.infinity, 0.0, 0.0002, -0.0002]
        let cleanedSilence = AudioSignalProcessor.normalizeSpeechForASR(dirtySilence)
        XCTAssertEqual(cleanedSilence.count, dirtySilence.count)
        XCTAssertTrue(cleanedSilence.allSatisfy(\.isFinite))
        XCTAssertLessThan(cleanedSilence.map(abs).max() ?? 1, 0.001)

        // 3. DC offset removal
        let dcOnly = [Float](repeating: 0.05, count: 1600)
        let centered = AudioSignalProcessor.normalizeSpeechForASR(dcOnly)
        XCTAssertLessThan(centered.map(abs).max() ?? 1, 1e-5)

        // 4. Quiet off-axis speech (actRMS ~0.008, peak ~0.066) padded with silence boosts > 4x toward -20 dBFS
        var offAxis: [Float] = [Float](repeating: 0.0003, count: Int(rate * 1.2))
        var speechPart: [Float] = []
        for i in 0..<Int(rate * 1.2) {
            let env: Float = (i % 4000 < 200) ? 0.066 : 0.0113
            speechPart.append(env * sin(Float(i) * 0.12))
        }
        offAxis.append(contentsOf: speechPart)
        offAxis.append(contentsOf: [Float](repeating: 0.0003, count: Int(rate * 1.0)))

        let boosted = AudioSignalProcessor.normalizeSpeechForASR(offAxis, sampleRate: rate)
        let origPeak = offAxis.map(abs).max() ?? 0
        let boostedPeak = boosted.map(abs).max() ?? 0
        let gainRatio = boostedPeak / max(origPeak, 1e-9)
        XCTAssertGreaterThan(gainRatio, 6.0, "Off-axis quiet speech must receive more than legacy 4x whole-clip gain cap")
        XCTAssertLessThanOrEqual(boostedPeak, 0.9501, "Peak must be capped safely at ceiling=0.95")

        // 5. Already-loud speech (activeRMS >= 0.08) is untouched (modulo DC removal)
        let loud = (0..<Int(rate * 0.5)).map { i in Float(0.25 * sin(Double(i) * 0.1)) }
        let loudOut = AudioSignalProcessor.normalizeSpeechForASR(loud, sampleRate: rate)
        XCTAssertEqual(loudOut.map(abs).max() ?? 0, loud.map(abs).max() ?? 0, accuracy: 0.01)

        // 6. Noisy background floor (p10 = 0.003, p90 = 0.015) caps gain so amplified noise floor <= 0.020
        var noisy: [Float] = []
        for i in 0..<Int(rate * 0.8) {
            noisy.append(Float(0.00425 * sin(Double(i) * 0.37))) // p10 ~0.0030
        }
        for i in 0..<Int(rate * 0.8) {
            noisy.append(Float(0.0212 * sin(Double(i) * 0.11))) // p90 ~0.015
        }
        let noisyOut = AudioSignalProcessor.normalizeSpeechForASR(noisy, sampleRate: rate, maxAmplifiedNoiseFloor: 0.020)
        let origNoisyPeak = noisy.map(abs).max() ?? 1
        let outNoisyPeak = noisyOut.map(abs).max() ?? 0
        let noisyGain = outNoisyPeak / origNoisyPeak
        XCTAssertLessThanOrEqual(noisyGain * 0.0030, 0.021, "Amplified background noise floor must stay <= 0.020")
    }

    func testHysteresisVADPreEncodeCandidateFiresOncePerSilenceAndResetsOnResumedSpeech() {
        var vad = HysteresisVAD(
            onsetThreshold: 0.05,
            releaseThreshold: 0.02,
            onsetFramesRequired: 2,
            hangoverSeconds: 0.75,
            maxUtteranceSeconds: 10.0
        )
        let rate: Double = 16_000
        let frame100ms = 1_600
        let loud = [Float](repeating: 0.25, count: frame100ms)
        let quiet = [Float](repeating: 0.001, count: frame100ms)

        // Not speaking -> never emits candidate
        XCTAssertNil(vad.takePreEncodeCandidateIfReady())

        // Trigger speech (400ms total >= 350ms minSpeechSeconds)
        _ = vad.processFrame(monoSamples: loud, sampleRate: rate)
        _ = vad.processFrame(monoSamples: loud, sampleRate: rate)
        _ = vad.processFrame(monoSamples: loud, sampleRate: rate)
        _ = vad.processFrame(monoSamples: loud, sampleRate: rate)
        XCTAssertTrue(vad.isCurrentlySpeaking)
        XCTAssertNil(vad.takePreEncodeCandidateIfReady())

        // 200ms silence (< 250ms default) -> nil
        _ = vad.processFrame(monoSamples: quiet, sampleRate: rate)
        _ = vad.processFrame(monoSamples: quiet, sampleRate: rate)
        XCTAssertNil(vad.takePreEncodeCandidateIfReady())

        // 300ms silence (>= 250ms) -> emits buffered samples ONCE
        _ = vad.processFrame(monoSamples: quiet, sampleRate: rate)
        let first = vad.takePreEncodeCandidateIfReady()
        XCTAssertNotNil(first)
        XCTAssertGreaterThanOrEqual(first?.count ?? 0, frame100ms * 7)

        // Subsequent silent frame in same pause -> nil (no duplicate encoder runs)
        _ = vad.processFrame(monoSamples: quiet, sampleRate: rate)
        XCTAssertNil(vad.takePreEncodeCandidateIfReady())

        // User resumes speaking -> resets flag cleanly
        _ = vad.processFrame(monoSamples: loud, sampleRate: rate)
        XCTAssertEqual(vad.currentSilenceDuration, 0.0, accuracy: 1e-9)

        // Next 300ms pause emits a fresh candidate again
        _ = vad.processFrame(monoSamples: quiet, sampleRate: rate)
        _ = vad.processFrame(monoSamples: quiet, sampleRate: rate)
        _ = vad.processFrame(monoSamples: quiet, sampleRate: rate)
        let second = vad.takePreEncodeCandidateIfReady()
        XCTAssertNotNil(second)
        XCTAssertGreaterThan(second?.count ?? 0, first?.count ?? 0)

        // reset() clears speaking and pre-encode state
        vad.reset()
        XCTAssertNil(vad.takePreEncodeCandidateIfReady())
    }

    func testHysteresisVADRecoversFromImmediateElevatedAmbientFanNoiseWithoutLockingToMaxCap() {
        let rate = 16_000.0
        func sine(durationSec: Double, rms: Double, freqPhase: Double = 0.09) -> [Float] {
            let count = Int((rate * durationSec).rounded())
            let amp = rms * sqrt(2.0)
            return (0..<count).map { i in Float(amp * sin(Double(i) * freqPhase)) }
        }
        // Deterministic LCG broadband noise (realistic room/fan crest factor ~2.5-3.5).
        func broadbandNoise(durationSec: Double, targetRMS: Double, seed: UInt64 = 0x5EED_CAFE) -> [Float] {
            let count = Int((rate * durationSec).rounded())
            var state = seed
            var raw: [Float] = []
            raw.reserveCapacity(count)
            var sumSq: Double = 0
            for _ in 0..<count {
                // Sum 3 uniform values -> bell-shaped crest factor ~2.5-3.2 matching real mic/fan noise.
                var acc: Double = 0
                for _ in 0..<3 {
                    state = state &* 6364136223846793005 &+ 1442695040888963407
                    let u = Double((state >> 33) & 0x7FFF_FFFF) / Double(0x7FFF_FFFF)
                    acc += (u * 2.0 - 1.0)
                }
                let s = acc / 3.0
                raw.append(Float(s))
                sumSq += s * s
            }
            let rms = sqrt(sumSq / Double(max(1, count)))
            let scale = Float(targetRMS / max(rms, 1e-9))
            return raw.map { $0 * scale }
        }

        // Case 1: Multi-gain scale invariance (0.008, 0.025 reproducing user's 0.0189 RMS, and 0.060 RMS).
        // Zero hardcoded ceiling must trap the VAD at any microphone gain level.
        for ambientRMS in [0.008, 0.025, 0.060] {
            var vad = HysteresisVAD.makeContinuousDictationVAD(maxUtteranceSeconds: 28.0)
            var wave: [Float] = []
            wave.append(contentsOf: broadbandNoise(durationSec: 0.4, targetRMS: ambientRMS, seed: 101))
            wave.append(contentsOf: sine(durationSec: 1.5, rms: ambientRMS * 3.5, freqPhase: 0.09))
            wave.append(contentsOf: broadbandNoise(durationSec: 1.5, targetRMS: ambientRMS, seed: 202))

            let actions = vad.processFrames(monoSamples: wave, sampleRate: rate)
            let completed = actions.compactMap { action -> [Float]? in
                if case .utteranceComplete(let seg) = action { return seg }
                return nil
            }
            XCTAssertFalse(
                completed.isEmpty,
                "VAD must release after speech stops at ambientRMS=\(ambientRMS)"
            )
            XCTAssertEqual(
                vad.lastCompletionReason,
                .hangover,
                "VAD must release via hangover (not maxDuration) at ambientRMS=\(ambientRMS)"
            )
            XCTAssertLessThan(Double(completed[0].count) / rate, 4.5)
            XCTAssertFalse(vad.isCurrentlySpeaking)
        }

        // Case 2: Stationary broadband noise only (0.025 RMS — above old 0.014/0.016 caps) self-releases
        // via Path B and learned floor prevents re-triggering across subsequent steady room noise.
        var vad2 = HysteresisVAD.makeContinuousDictationVAD(maxUtteranceSeconds: 28.0)
        let humActions = vad2.processFrames(
            monoSamples: broadbandNoise(durationSec: 4.0, targetRMS: 0.025, seed: 303),
            sampleRate: rate
        )
        let humCompleted = humActions.compactMap { action -> [Float]? in
            if case .utteranceComplete(let seg) = action { return seg }
            return nil
        }
        XCTAssertEqual(humCompleted.count, 1, "Stationary 0.025 RMS broadband noise must self-release well before 28s cap")
        XCTAssertEqual(vad2.lastCompletionReason, .hangover)
        XCTAssertGreaterThan(vad2.currentNoiseFloorEstimate, 0.018)
        XCTAssertFalse(vad2.isCurrentlySpeaking)

        let postHumActions = vad2.processFrames(
            monoSamples: broadbandNoise(durationSec: 2.0, targetRMS: 0.025, seed: 404),
            sampleRate: rate
        )
        XCTAssertFalse(postHumActions.contains(.speechStarted), "Learned ambient floor must prevent re-triggering on steady 0.025 RMS noise")

        // Case 2b: resetUtterancePreservingNoiseFloor preserves learned ambient floor while clearing speaking state.
        let learnedFloor = vad2.currentNoiseFloorEstimate
        let gateBefore = vad2.sustainedSpeechGateThresholds
        vad2.resetUtterancePreservingNoiseFloor()
        XCTAssertFalse(vad2.isCurrentlySpeaking)
        XCTAssertEqual(vad2.currentNoiseFloorEstimate, learnedFloor, accuracy: 1e-6)
        XCTAssertGreaterThan(gateBefore.frameRMSFloor, 0.025, "Canonical speech gate must scale above 0.008 old cap")
        XCTAssertGreaterThan(gateBefore.minPeak, 0.040, "Canonical minPeak must scale above 0.015 old cap")

        // Case 3: loud continuous speech with zero silence still completes via .maxDuration without premature cutoff.
        var vad3 = HysteresisVAD.makeContinuousDictationVAD(maxUtteranceSeconds: 4.0)
        let continuousActions = vad3.processFrames(monoSamples: sine(durationSec: 4.2, rms: 0.040, freqPhase: 0.09), sampleRate: rate)
        let continuousCompleted = continuousActions.compactMap { action -> [Float]? in
            if case .utteranceComplete(let seg) = action { return seg }
            return nil
        }
        XCTAssertEqual(continuousCompleted.count, 1)
        XCTAssertEqual(vad3.lastCompletionReason, .maxDuration)
    }

    func testHysteresisVADReleasesOnHighJitterRealMicRoomNoiseAfterLowInitialFloor() {
        let rate = 16_000.0
        func broadbandFrame(sampleCount: Int, targetRMS: Double, seed: UInt64) -> [Float] {
            var state = seed
            var raw: [Float] = []
            raw.reserveCapacity(sampleCount)
            var sumSq: Double = 0
            for _ in 0..<sampleCount {
                var acc: Double = 0
                for _ in 0..<3 {
                    state = state &* 6364136223846793005 &+ 1442695040888963407
                    let u = Double((state >> 33) & 0x7FFF_FFFF) / Double(0x7FFF_FFFF)
                    acc += (u * 2.0 - 1.0)
                }
                let s = acc / 3.0
                raw.append(Float(s))
                sumSq += s * s
            }
            let rms = sqrt(sumSq / Double(max(1, sampleCount)))
            let scale = Float(targetRMS / max(rms, 1e-9))
            return raw.map { $0 * scale }
        }

        // Reproduce exact runtime.log line 3309 scenario:
        // 1. 0.2s quiet 0.0003 RMS on mic open -> floor drops to ~0.0003.
        // 2. 1.5s speech (0.06 RMS).
        // 3. 2.5s high-jitter broadband room noise fluctuating 0.005..0.019 RMS (max/min > 3.5x)
        //    plus isolated 0.016 sub-onset spikes.
        var vad = HysteresisVAD.makeContinuousDictationVAD(maxUtteranceSeconds: 28.0)
        var wave: [Float] = []
        wave.append(contentsOf: broadbandFrame(sampleCount: Int(rate * 0.2), targetRMS: 0.0003, seed: 1))
        let speechCount = Int(rate * 1.5)
        wave.append(contentsOf: (0..<speechCount).map { i in Float(0.06 * sqrt(2.0) * sin(Double(i) * 0.09)) })

        let frameSamples = Int(rate * 0.020) // 20 ms
        let frameCount = Int(2.5 / 0.020)
        var jitterState: UInt64 = 0xCAFE_BABE
        for idx in 0..<frameCount {
            jitterState = jitterState &* 6364136223846793005 &+ 1442695040888963407
            let u = Double((jitterState >> 33) & 0x7FFF_FFFF) / Double(0x7FFF_FFFF)
            // Fluctuate wildly between 0.005 and 0.019 RMS, with occasional isolated 0.016 spikes.
            let targetRMS: Double = (idx % 12 == 5) ? 0.016 : (0.005 + u * 0.014)
            wave.append(contentsOf: broadbandFrame(sampleCount: frameSamples, targetRMS: targetRMS, seed: UInt64(1000 + idx)))
        }

        let actions = vad.processFrames(monoSamples: wave, sampleRate: rate)
        let completed = actions.compactMap { action -> [Float]? in
            if case .utteranceComplete(let seg) = action { return seg }
            return nil
        }
        XCTAssertFalse(completed.isEmpty, "VAD must release on high-jitter broadband room noise after low initial floor")
        XCTAssertEqual(vad.lastCompletionReason, .hangover)
        XCTAssertLessThan(Double(completed[0].count) / rate, 4.5)
        XCTAssertGreaterThan(vad.currentNoiseFloorEstimate, 0.008)
        XCTAssertFalse(vad.isCurrentlySpeaking)
    }

    func testHysteresisVADPathADoesNotPoisonFloorOnSpeechOnsetOrMidSentencePause() {
        let rate = 16_000.0
        func sine(durationSec: Double, rms: Double, freqPhase: Double = 0.09) -> [Float] {
            let count = Int((rate * durationSec).rounded())
            let amp = rms * sqrt(2.0)
            return (0..<count).map { i in Float(amp * sin(Double(i) * freqPhase)) }
        }
        func broadband(durationSec: Double, targetRMS: Double, seed: UInt64) -> [Float] {
            let count = Int((rate * durationSec).rounded())
            var state = seed
            var raw: [Float] = []
            raw.reserveCapacity(count)
            var sumSq: Double = 0
            for _ in 0..<count {
                var acc: Double = 0
                for _ in 0..<3 {
                    state = state &* 6364136223846793005 &+ 1442695040888963407
                    let u = Double((state >> 33) & 0x7FFF_FFFF) / Double(0x7FFF_FFFF)
                    acc += (u * 2.0 - 1.0)
                }
                let s = acc / 3.0
                raw.append(Float(s))
                sumSq += s * s
            }
            let rms = sqrt(sumSq / Double(max(1, count)))
            let scale = Float(targetRMS / max(rms, 1e-9))
            return raw.map { $0 * scale }
        }

        // 1. Pre-roll + immediate loud onset must NOT trigger Path A 20 ms after onset.
        var onsetVAD = HysteresisVAD.makeContinuousDictationVAD(maxUtteranceSeconds: 28.0)
        var onsetWave: [Float] = []
        onsetWave.append(contentsOf: broadband(durationSec: 0.50, targetRMS: 0.0015, seed: 11))
        onsetWave.append(contentsOf: sine(durationSec: 0.08, rms: 0.035))
        onsetWave.append(contentsOf: sine(durationSec: 0.08, rms: 0.120))
        _ = onsetVAD.processFrames(monoSamples: onsetWave, sampleRate: rate)
        XCTAssertTrue(onsetVAD.isCurrentlySpeaking)
        XCTAssertLessThan(
            onsetVAD.currentNoiseFloorEstimate,
            0.004,
            "Pre-roll silence must not trigger Path A right after speech onset"
        )

        // 2. Exact 20261228T204510Z dynamics: loud syllable + 0.68s quiet pause + softer resumed word.
        var pauseVAD = HysteresisVAD.makeContinuousDictationVAD(maxUtteranceSeconds: 28.0)
        var pauseWave: [Float] = []
        pauseWave.append(contentsOf: broadband(durationSec: 0.50, targetRMS: 0.0012, seed: 21))
        pauseWave.append(contentsOf: sine(durationSec: 0.15, rms: 0.120))
        pauseWave.append(contentsOf: sine(durationSec: 0.40, rms: 0.045))
        pauseWave.append(contentsOf: broadband(durationSec: 0.68, targetRMS: 0.0007, seed: 22))
        pauseWave.append(contentsOf: sine(durationSec: 0.80, rms: 0.035))
        pauseWave.append(contentsOf: broadband(durationSec: 1.00, targetRMS: 0.0007, seed: 23))

        let pauseActions = pauseVAD.processFrames(monoSamples: pauseWave, sampleRate: rate)
        let pauseStarts = pauseActions.filter { $0 == .speechStarted }.count
        let pauseCompleted = pauseActions.compactMap { action -> [Float]? in
            if case .utteranceComplete(let seg) = action { return seg }
            return nil
        }
        XCTAssertEqual(pauseStarts, 1)
        XCTAssertEqual(pauseCompleted.count, 1, "0.68s pause followed by softer speech must stay ONE utterance")
        XCTAssertEqual(pauseVAD.lastCompletionReason, .hangover)
        XCTAssertGreaterThanOrEqual(Double(pauseCompleted[0].count) / rate, 2.0)
        XCTAssertLessThan(pauseVAD.currentNoiseFloorEstimate, 0.005)

        // 3. Loud syllable followed by softer sustained speech (tonal and syllable-modulated broadband).
        var tonalVAD = HysteresisVAD.makeContinuousDictationVAD(maxUtteranceSeconds: 28.0)
        var tonalWave: [Float] = []
        tonalWave.append(contentsOf: broadband(durationSec: 0.50, targetRMS: 0.001, seed: 31))
        tonalWave.append(contentsOf: sine(durationSec: 0.40, rms: 0.150))
        tonalWave.append(contentsOf: sine(durationSec: 1.20, rms: 0.030))
        tonalWave.append(contentsOf: broadband(durationSec: 1.00, targetRMS: 0.001, seed: 32))

        let tonalActions = tonalVAD.processFrames(monoSamples: tonalWave, sampleRate: rate)
        let tonalCompleted = tonalActions.compactMap { action -> [Float]? in
            if case .utteranceComplete(let seg) = action { return seg }
            return nil
        }
        XCTAssertEqual(tonalCompleted.count, 1, "Softer sustained tonal speech after loud peak must not split")
        XCTAssertGreaterThanOrEqual(Double(tonalCompleted[0].count) / rate, 1.9)
        XCTAssertLessThan(tonalVAD.currentNoiseFloorEstimate, 0.005)

        var modVAD = HysteresisVAD.makeContinuousDictationVAD(maxUtteranceSeconds: 28.0)
        var modWave: [Float] = []
        modWave.append(contentsOf: broadband(durationSec: 0.50, targetRMS: 0.001, seed: 41))
        modWave.append(contentsOf: sine(durationSec: 0.40, rms: 0.150))
        for k in 0..<30 { // 1.2s of syllable-modulated broadband speech (0.012..0.040 RMS)
            modWave.append(contentsOf: broadband(durationSec: 0.040, targetRMS: (k % 3 == 0) ? 0.012 : 0.040, seed: UInt64(400 + k)))
        }
        modWave.append(contentsOf: broadband(durationSec: 1.00, targetRMS: 0.001, seed: 42))

        let modActions = modVAD.processFrames(monoSamples: modWave, sampleRate: rate)
        let modCompleted = modActions.compactMap { action -> [Float]? in
            if case .utteranceComplete(let seg) = action { return seg }
            return nil
        }
        XCTAssertEqual(modCompleted.count, 1, "Softer syllable-modulated speech after loud peak must not split")
        XCTAssertGreaterThanOrEqual(Double(modCompleted[0].count) / rate, 1.9)
        XCTAssertLessThan(modVAD.currentNoiseFloorEstimate, 0.005)

        // 4. Dynamic-range continuous speech over elevated 0.015 room noise (mirroring 200958Z/201005Z).
        var noisyVAD = HysteresisVAD.makeContinuousDictationVAD(maxUtteranceSeconds: 28.0)
        var noisyWave: [Float] = []
        noisyWave.append(contentsOf: broadband(durationSec: 0.50, targetRMS: 0.015, seed: 51))
        for k in 0..<14 { // 3.5s alternating loud (0.12-0.15) and softer (0.035-0.055) syllables over 0.015 noise
            let speechRMS = (k % 2 == 0) ? (0.12 + Double(k % 4) * 0.01) : (0.035 + Double(k % 3) * 0.01)
            let speech = sine(durationSec: 0.25, rms: speechRMS, freqPhase: 0.09 + Double(k % 3) * 0.01)
            let noise = broadband(durationSec: 0.25, targetRMS: 0.015, seed: UInt64(600 + k))
            noisyWave.append(contentsOf: zip(speech, noise).map { $0 + $1 })
        }
        noisyWave.append(contentsOf: broadband(durationSec: 1.50, targetRMS: 0.015, seed: 52))

        let noisyActions = noisyVAD.processFrames(monoSamples: noisyWave, sampleRate: rate)
        let noisyCompleted = noisyActions.compactMap { action -> [Float]? in
            if case .utteranceComplete(let seg) = action { return seg }
            return nil
        }
        XCTAssertEqual(noisyCompleted.count, 1, "Dynamic speech over 0.015 room noise must remain a single utterance")
        XCTAssertEqual(noisyVAD.lastCompletionReason, .hangover)
        XCTAssertGreaterThanOrEqual(Double(noisyCompleted[0].count) / rate, 3.5)
        XCTAssertFalse(noisyVAD.isCurrentlySpeaking)
    }

    func testHysteresisVADObserveNonSpeechSegmentIgnoresTransientBurstsAndCalibratesStationaryNoise() {
        let rate = 16_000.0
        func broadband(durationSec: Double, targetRMS: Double, seed: UInt64) -> [Float] {
            let count = Int((rate * durationSec).rounded())
            var state = seed
            var raw: [Float] = []
            raw.reserveCapacity(count)
            var sumSq: Double = 0
            for _ in 0..<count {
                var acc: Double = 0
                for _ in 0..<3 {
                    state = state &* 6364136223846793005 &+ 1442695040888963407
                    let u = Double((state >> 33) & 0x7FFF_FFFF) / Double(0x7FFF_FFFF)
                    acc += (u * 2.0 - 1.0)
                }
                let s = acc / 3.0
                raw.append(Float(s))
                sumSq += s * s
            }
            let rms = sqrt(sumSq / Double(max(1, count)))
            let scale = Float(targetRMS / max(rms, 1e-9))
            return raw.map { $0 * scale }
        }

        var vad = HysteresisVAD.makeContinuousDictationVAD(maxUtteranceSeconds: 28.0)
        let initialFloor = vad.currentNoiseFloorEstimate

        // Empty input & invalid sample rates are safe no-ops.
        vad.observeNonSpeechSegment(samples: [], sampleRate: rate)
        vad.observeNonSpeechSegment(samples: broadband(durationSec: 0.4, targetRMS: 0.05, seed: 1), sampleRate: 0)
        vad.observeNonSpeechSegment(samples: broadband(durationSec: 0.4, targetRMS: 0.05, seed: 2), sampleRate: -16_000)
        vad.observeNonSpeechSegment(samples: broadband(durationSec: 0.4, targetRMS: 0.05, seed: 3), sampleRate: .nan)
        vad.observeNonSpeechSegment(samples: broadband(durationSec: 0.4, targetRMS: 0.05, seed: 4), sampleRate: .infinity)
        XCTAssertEqual(vad.currentNoiseFloorEstimate, initialFloor)

        // Short (<100 ms) loud click burst is ignored.
        vad.observeNonSpeechSegment(samples: broadband(durationSec: 0.08, targetRMS: 0.15, seed: 5), sampleRate: rate)
        XCTAssertEqual(vad.currentNoiseFloorEstimate, initialFloor)

        // Non-stationary loud burst (cough / suppressed syllable over quiet silence) is ignored.
        var burst: [Float] = []
        burst.append(contentsOf: broadband(durationSec: 0.30, targetRMS: 0.001, seed: 6))
        burst.append(contentsOf: broadband(durationSec: 0.30, targetRMS: 0.100, seed: 7))
        burst.append(contentsOf: broadband(durationSec: 0.30, targetRMS: 0.001, seed: 8))
        vad.observeNonSpeechSegment(samples: burst, sampleRate: rate)
        XCTAssertEqual(
            vad.currentNoiseFloorEstimate,
            initialFloor,
            "Non-stationary cough/speech burst must not raise the ambient noise floor"
        )

        // Stationary broadband room noise calibrates the floor monotonically upward toward ~0.020.
        let stationaryNoise = broadband(durationSec: 0.60, targetRMS: 0.020, seed: 9)
        var prevFloor = initialFloor
        for _ in 0..<8 {
            vad.observeNonSpeechSegment(samples: stationaryNoise, sampleRate: rate)
            XCTAssertGreaterThanOrEqual(vad.currentNoiseFloorEstimate, prevFloor)
            prevFloor = vad.currentNoiseFloorEstimate
        }
        XCTAssertGreaterThan(vad.currentNoiseFloorEstimate, 0.015)
        XCTAssertLessThan(vad.currentNoiseFloorEstimate, 0.025)
    }

    func testHysteresisVADNeuralModeHandlesConnectedSoftTailLoudNoiseAndShortSpikes() {
        final class ScriptedScorer: SpeechProbabilityScorer, @unchecked Sendable {
            let name = "scripted"
            let chunkSampleCount = 512
            private let lock = NSLock()
            private var probs: [Float]
            private var idx = 0
            private(set) var resetCount = 0

            init(probs: [Float]) {
                self.probs = probs
            }

            func predictSpeechProbability(chunk16k: [Float]) -> Float {
                lock.lock()
                defer { lock.unlock() }
                guard idx < probs.count else { return 0.0 }
                let val = probs[idx]
                idx += 1
                return val
            }

            func resetState() {
                lock.lock()
                resetCount += 1
                lock.unlock()
            }
        }

        let rate = 16_000.0
        let chunk = 512 // 32 ms

        // 1. Loud noise (RMS 0.25) with low speech probability (0.10) NEVER triggers onset.
        let noiseProbs = [Float](repeating: 0.10, count: 40)
        var noiseVAD = HysteresisVAD.makeLiveDictationVAD(
            maxUtteranceSeconds: 10.0,
            neuralScorer: ScriptedScorer(probs: noiseProbs)
        )
        XCTAssertTrue(noiseVAD.usesNeuralVAD)
        let loudNoise = [Float](repeating: 0.25, count: chunk * 40)
        let noiseActions = noiseVAD.processFrames(monoSamples: loudNoise, sampleRate: rate)
        XCTAssertFalse(noiseActions.contains(.speechStarted), "Loud non-speech must not trigger neural VAD")
        XCTAssertFalse(noiseVAD.isCurrentlySpeaking)

        // 2. Single 32 ms speech spike (< 64 ms onsetDuration) is rejected.
        var spikeProbs = [Float](repeating: 0.05, count: 20)
        spikeProbs[5] = 0.95
        var spikeVAD = HysteresisVAD.makeLiveDictationVAD(
            maxUtteranceSeconds: 10.0,
            neuralScorer: ScriptedScorer(probs: spikeProbs)
        )
        let spikeActions = spikeVAD.processFrames(monoSamples: [Float](repeating: 0.05, count: chunk * 20), sampleRate: rate)
        XCTAssertFalse(spikeActions.contains(.speechStarted))

        // 3. Connected soft speech tail after loud syllable stays ONE utterance and releases cleanly
        //    only after hangover silence (even while background RMS stays elevated at 0.04!).
        // 5 noise + 10 loud speech + 40 soft speech (RMS 0.008) + 12 mid-pause (0.38s < 0.75s) + 10 resumed + 30 trailing noise (0.96s)
        var seq: [Float] = []
        seq.append(contentsOf: [Float](repeating: 0.05, count: 5))
        seq.append(contentsOf: [Float](repeating: 0.95, count: 10))
        seq.append(contentsOf: [Float](repeating: 0.85, count: 40))
        seq.append(contentsOf: [Float](repeating: 0.05, count: 12))
        seq.append(contentsOf: [Float](repeating: 0.90, count: 10))
        seq.append(contentsOf: [Float](repeating: 0.05, count: 30))

        var samples: [Float] = []
        samples.append(contentsOf: [Float](repeating: 0.04, count: 5 * chunk))
        samples.append(contentsOf: [Float](repeating: 0.25, count: 10 * chunk))
        samples.append(contentsOf: [Float](repeating: 0.008, count: 40 * chunk))
        samples.append(contentsOf: [Float](repeating: 0.04, count: 12 * chunk))
        samples.append(contentsOf: [Float](repeating: 0.02, count: 10 * chunk))
        samples.append(contentsOf: [Float](repeating: 0.04, count: 30 * chunk))

        var speechVAD = HysteresisVAD.makeLiveDictationVAD(
            maxUtteranceSeconds: 28.0,
            neuralScorer: ScriptedScorer(probs: seq)
        )
        let actions = speechVAD.processFrames(monoSamples: samples, sampleRate: rate)
        let starts = actions.filter { $0 == .speechStarted }.count
        let completes = actions.compactMap { action -> [Float]? in
            if case .utteranceComplete(let seg) = action { return seg }
            return nil
        }
        XCTAssertEqual(starts, 1, "Soft connected speech tail and short pause must stay ONE utterance")
        XCTAssertEqual(completes.count, 1)
        XCTAssertEqual(speechVAD.lastCompletionReason, .hangover)
        XCTAssertGreaterThanOrEqual(completes[0].count, 90 * chunk)
    }

    func testHysteresisVADNeuralModeSampleRateInvarianceNaNAndTrailingPreEncodeSafety() {
        final class SequenceScorer: SpeechProbabilityScorer, @unchecked Sendable {
            let name = "seq"
            let chunkSampleCount = 512
            private let lock = NSLock()
            private let probs: [Float]
            private var idx = 0
            private(set) var lastSeenCount = 0
            private(set) var sawNonFinite = false

            init(probs: [Float]) { self.probs = probs }
            func predictSpeechProbability(chunk16k: [Float]) -> Float {
                lock.lock()
                defer { lock.unlock() }
                lastSeenCount = chunk16k.count
                if chunk16k.contains(where: { !$0.isFinite }) { sawNonFinite = true }
                guard idx < probs.count else { return 0.0 }
                let v = probs[idx]; idx += 1
                return v
            }
            func resetState() {}
        }

        // 1. 48 kHz input resamples each 32 ms sub-frame (1536 samples) to 512 @ 16 kHz.
        let scorer48 = SequenceScorer(probs: [0.9, 0.9, 0.9])
        var vad48 = HysteresisVAD.makeLiveDictationVAD(maxUtteranceSeconds: 10.0, neuralScorer: scorer48)
        XCTAssertTrue(vad48.processFrames(monoSamples: [], sampleRate: 48_000).isEmpty)
        XCTAssertTrue(vad48.processFrames(monoSamples: [0.1, 0.2], sampleRate: 0).isEmpty)
        XCTAssertTrue(vad48.processFrames(monoSamples: [0.1, 0.2], sampleRate: .nan).isEmpty)
        var dirty48 = [Float](repeating: 0.05, count: 1536 * 2)
        dirty48[10] = .nan
        dirty48[20] = .infinity
        _ = vad48.processFrames(monoSamples: dirty48, sampleRate: 48_000)
        XCTAssertEqual(scorer48.lastSeenCount, 512)
        XCTAssertFalse(scorer48.sawNonFinite, "Resampler must sanitize NaN/Inf before neural scorer")
        XCTAssertTrue(vad48.isCurrentlySpeaking)

        // 2. Trailing pre-encode safety flag: true when all post-snapshot frames stay < releaseThreshold.
        // 3 speech frames -> 10 silent frames (take snapshot at frame 8 -> 5 silent frames remain) -> completes
        let safeProbs = [0.9, 0.9, 0.9] + [Float](repeating: 0.05, count: 30)
        var safeVAD = HysteresisVAD.makeLiveDictationVAD(
            maxUtteranceSeconds: 10.0,
            neuralScorer: SequenceScorer(probs: safeProbs)
        )
        var sawCandidate = false
        for i in 0..<safeProbs.count {
            let chunk = [Float](repeating: 0.02, count: 512)
            let acts = safeVAD.processFrames(monoSamples: chunk, sampleRate: 16_000)
            if !sawCandidate, let cand = safeVAD.takePreEncodeCandidateIfReady(minSilenceSeconds: 0.15, minSpeechSeconds: 0.05) {
                XCTAssertFalse(cand.isEmpty)
                sawCandidate = true
            }
            if acts.contains(where: { if case .utteranceComplete = $0 { return true }; return false }) {
                XCTAssertTrue(sawCandidate, "Expected pre-encode snapshot during hangover at i=\(i)")
                XCTAssertTrue(safeVAD.lastUtteranceTrailingSafeForPreEncode)
                break
            }
        }

        // 3. Flush marks trailing pre-encode unsafe so a mid-speech flush never reuses stale pre-encode.
        var flushVAD = HysteresisVAD.makeLiveDictationVAD(
            maxUtteranceSeconds: 10.0,
            neuralScorer: SequenceScorer(probs: [0.9, 0.9, 0.9, 0.9])
        )
        _ = flushVAD.processFrames(monoSamples: [Float](repeating: 0.02, count: 512 * 4), sampleRate: 16_000)
        let flushed = flushVAD.flush()
        XCTAssertNotNil(flushed)
        XCTAssertFalse(flushVAD.lastUtteranceTrailingSafeForPreEncode)

        // 4. Resampler edge cases
        XCTAssertTrue(SileroCoreMLSpeechScorer.resampleTo16kHz([], from: 48_000).isEmpty)
        XCTAssertTrue(SileroCoreMLSpeechScorer.resampleTo16kHz([0.1, 0.2], from: -16_000).isEmpty)
        XCTAssertEqual(SileroCoreMLSpeechScorer.resampleTo16kHz([0.1, 0.2, 0.3], from: 16_000).count, 3)
        XCTAssertEqual(SileroCoreMLSpeechScorer.resampleTo16kHz([Float](repeating: 0.2, count: 800), from: 8_000).count, 1600)
    }

    func testHysteresisVADEnergyFallbackDoesNotCutOffConnectedLowerVolumeSpeechTail() {
        // Reproduce the exact 20261229T120504Z-e87e24 dynamics under energy fallback:
        // loud initial syllable (0.23 RMS) followed by 1.2s of connected lower-volume modulated
        // speech (0.02-0.05 RMS) with moving formant frequencies — Path A must NOT poison floor.
        let rate = 16_000.0
        var vad = HysteresisVAD.makeContinuousDictationVAD(maxUtteranceSeconds: 28.0)
        var wave: [Float] = []
        wave.append(contentsOf: [Float](repeating: 0.0005, count: Int(rate * 0.40))) // quiet pre-roll
        // Initial stressed syllable ~0.23 RMS
        wave.append(contentsOf: (0..<Int(rate * 0.30)).map { i in Float(0.32 * sin(Double(i) * 0.14)) })
        // 1.2s connected speech with alternating vowels/consonants (0.02..0.05 RMS, shifting spectrum)
        for k in 0..<24 {
            let durSamples = Int(rate * 0.050)
            let rms = (k % 3 == 0) ? 0.018 : ((k % 3 == 1) ? 0.048 : 0.032)
            let amp = Float(rms * sqrt(2.0))
            // Alternate between low-band vowel and high-band fricative/consonant energy
            let freqPhase = (k % 2 == 0) ? 0.08 : 0.85
            wave.append(contentsOf: (0..<durSamples).map { i in amp * sin(Float(Double(i) * freqPhase)) })
        }
        // Trailing silence to complete naturally
        wave.append(contentsOf: [Float](repeating: 0.0005, count: Int(rate * 1.00)))

        let actions = vad.processFrames(monoSamples: wave, sampleRate: rate)
        let completed = actions.compactMap { action -> [Float]? in
            if case .utteranceComplete(let seg) = action { return seg }
            return nil
        }
        XCTAssertEqual(completed.count, 1, "Energy fallback must keep connected lower-volume speech tail intact")
        XCTAssertGreaterThanOrEqual(Double(completed[0].count) / rate, 2.0)
        XCTAssertLessThan(vad.currentNoiseFloorEstimate, 0.005, "Path A must not poison noise floor on connected speech")
    }

    func testSileroCoreMLSpeechScorerSmokeOnFlaggedSession() throws {
        guard let scorer = SileroCoreMLSpeechScorer.loadDefault() else {
            throw XCTSkip("Silero VAD CoreML model not installed locally; skipping real CoreML smoke test")
        }
        let wavURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Benchmarks/samples/flagged/20261229T120504Z-e87e24/utterance.wav")
        guard FileManager.default.fileExists(atPath: wavURL.path) else {
            throw XCTSkip("Flagged sample WAV not present at \(wavURL.path)")
        }
        let data = try Data(contentsOf: wavURL)
        XCTAssertGreaterThan(data.count, 44)
        let payload = data.subdata(in: 44..<data.count)
        let samples = payload.withUnsafeBytes { raw -> [Float] in
            let ptr = raw.bindMemory(to: Int16.self)
            return ptr.map { Float($0.littleEndian) / 32768.0 }
        }
        var vad = HysteresisVAD.makeLiveDictationVAD(maxUtteranceSeconds: 28.0, neuralScorer: scorer)
        let actions = vad.processFrames(monoSamples: samples, sampleRate: 16_000.0)
        let starts = actions.filter { $0 == .speechStarted }.count
        let completed = actions.compactMap { action -> [Float]? in
            if case .utteranceComplete(let seg) = action { return seg }
            return nil
        }
        XCTAssertEqual(starts, 1, "Silero VAD must detect speech start once on e87e24")
        XCTAssertTrue(completed.isEmpty, "Silero VAD must NOT prematurely cut off e87e24 before EOF (9.48s)")
        XCTAssertTrue(vad.isCurrentlySpeaking)
        XCTAssertGreaterThan(vad.lastSpeechProbability, 0.90)
    }
}
