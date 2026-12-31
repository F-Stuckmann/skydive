import AVFAudio
import CoreAudio
import Foundation
import XCTest
@testable import SkydiveCore

private final class MockSpeechScorerSequence: SpeechProbabilityScorer, @unchecked Sendable {
    let name = "mock-sequence-vad"
    let chunkSampleCount: Int
    private let probs: [Float]
    private var idx = 0

    init(chunkSampleCount: Int = 512, probs: [Float]) {
        self.chunkSampleCount = chunkSampleCount
        self.probs = probs
    }

    func predictSpeechProbability(chunk16k: [Float]) -> Float {
        _ = chunk16k
        guard !probs.isEmpty else { return 0.0 }
        let val = idx < probs.count ? probs[idx] : 0.0
        idx += 1
        return val
    }

    func resetState() {
        idx = 0
    }
}

private final class MockSystemAudioTap: SystemAudioCapturing, @unchecked Sendable {
    let shouldFail: Bool
    private let lock = NSLock()
    var startCalls = 0
    var stopCalls = 0

    init(shouldFail: Bool = false) {
        self.shouldFail = shouldFail
    }

    func start(onMono16kChunk: @escaping @Sendable ([Float], UInt64) -> Void) throws {
        lock.lock()
        startCalls += 1
        lock.unlock()
        if shouldFail {
            throw SpeechInputError.audioEngineFailed("Simulated TCC permission denied")
        }
        onMono16kChunk([Float](repeating: 0.1, count: 160), 1_000_000_000)
    }

    func stop() {
        lock.lock()
        stopCalls += 1
        lock.unlock()
    }
}

private struct FixedAudioHardwareProbe: AudioHardwareProbing {
    let snapshot: AudioHardwareSnapshot

    func probeHardwareSnapshot() -> AudioHardwareSnapshot { snapshot }
    func probeHardwareSnapshot(allowSynchronousBluetoothRefresh: Bool) -> AudioHardwareSnapshot { snapshot }
    func warmBluetoothVendorCache() {}
}

final class AudioIsolationAndFlaggingTests: XCTestCase {

    private func makeSpeechLikeSignal(count: Int, sampleRate: Double, amplitude: Float = 0.25) -> [Float] {
        guard count > 0 else { return [] }
        return (0..<count).map { i in
            let t = Double(i) / sampleRate
            let carrier = sin(2.0 * .pi * 220.0 * t) * 0.6 + sin(2.0 * .pi * 880.0 * t) * 0.4
            let env = 0.5 + 0.5 * sin(2.0 * .pi * 3.0 * t)
            return Float(carrier * env) * amplitude
        }
    }

    private func makeTempDir(_ label: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-iso-test-\(label)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    // MARK: - 1. Preferences & Parsing Edge Cases

    func testSystemAudioFlaggingPreferenceParsingAndPersistence() {
        let suiteName = "com.skydive.tests.sysflag.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        XCTAssertTrue(SystemAudioFlaggingPreference.isEnabled(from: defaults, environment: [:]))
        SystemAudioFlaggingPreference.persist(false, to: defaults)
        XCTAssertFalse(SystemAudioFlaggingPreference.isEnabled(from: defaults, environment: [:]))
        XCTAssertTrue(
            SystemAudioFlaggingPreference.isEnabled(
                from: defaults,
                environment: [SystemAudioFlaggingPreference.environmentKey: "1"]
            )
        )
        XCTAssertFalse(
            SystemAudioFlaggingPreference.isEnabled(
                from: defaults,
                environment: [SystemAudioFlaggingPreference.environmentKey: "no"]
            )
        )
    }

    // MARK: - 2. Timeline Aligner Edge Cases

    func testTimestampedAudioTimelineAlignerCases() {
        // Empty system samples -> nil
        let emptyRes = TimestampedAudioTimelineAligner.alignSystemOutput(
            micSampleCount: 160,
            micStartHostTimeNs: 1_000_000_000,
            systemSamples: [],
            systemStartHostTimeNs: 1_000_000_000
        )
        XCTAssertNil(emptyRes.alignedSystemSamples)
        XCTAssertNil(emptyRes.peakDBFS)
        XCTAssertNil(emptyRes.alignmentOffsetMs)

        // Silence gate (< -60 dBFS) -> nil aligned WAV, peak reported
        let quietSys = [Float](repeating: 0.0001, count: 160) // -80 dBFS
        let quietRes = TimestampedAudioTimelineAligner.alignSystemOutput(
            micSampleCount: 160,
            micStartHostTimeNs: 1_000_000_000,
            systemSamples: quietSys,
            systemStartHostTimeNs: 1_000_000_000
        )
        XCTAssertNil(quietRes.alignedSystemSamples)
        XCTAssertNotNil(quietRes.peakDBFS)
        XCTAssertLessThan(quietRes.peakDBFS ?? 0, -60.0)

        // Mic starts 10 ms (160 samples at 16 kHz) BEFORE system tap -> leading zero pad
        let sysLate = (1...200).map { Float($0) / 1000.0 }
        let lateRes = TimestampedAudioTimelineAligner.alignSystemOutput(
            micSampleCount: 400,
            micStartHostTimeNs: 1_000_000_000,
            systemSamples: sysLate,
            systemStartHostTimeNs: 1_010_000_000,
            sampleRate: 16_000
        )
        guard let alignedLate = lateRes.alignedSystemSamples else {
            return XCTFail("Expected aligned late system samples")
        }
        XCTAssertEqual(alignedLate.count, 400)
        XCTAssertEqual(lateRes.alignmentOffsetMs ?? 0, 10.0, accuracy: 0.01)
        XCTAssertTrue(alignedLate[0..<160].allSatisfy { $0 == 0.0 })
        XCTAssertEqual(alignedLate[160], sysLate[0], accuracy: 1e-6)
        XCTAssertEqual(alignedLate[359], sysLate[199], accuracy: 1e-6)
        XCTAssertTrue(alignedLate[360..<400].allSatisfy { $0 == 0.0 })

        // System tap starts 10 ms (160 samples) BEFORE mic -> leading slice
        let sysEarly = (1...400).map { Float($0) / 1000.0 }
        let earlyRes = TimestampedAudioTimelineAligner.alignSystemOutput(
            micSampleCount: 200,
            micStartHostTimeNs: 1_010_000_000,
            systemSamples: sysEarly,
            systemStartHostTimeNs: 1_000_000_000,
            sampleRate: 16_000
        )
        guard let alignedEarly = earlyRes.alignedSystemSamples else {
            return XCTFail("Expected aligned early system samples")
        }
        XCTAssertEqual(alignedEarly.count, 200)
        XCTAssertEqual(earlyRes.alignmentOffsetMs ?? 0, -10.0, accuracy: 0.01)
        XCTAssertEqual(alignedEarly[0], sysEarly[160], accuracy: 1e-6)
        XCTAssertEqual(alignedEarly[199], sysEarly[359], accuracy: 1e-6)

        // Equal timestamps + NaN sanitization
        let withNaN: [Float] = [.nan, 0.5, .infinity, -0.5]
        let eqRes = TimestampedAudioTimelineAligner.alignSystemOutput(
            micSampleCount: 4,
            micStartHostTimeNs: 5_000,
            systemSamples: withNaN,
            systemStartHostTimeNs: 5_000,
            sampleRate: 16_000
        )
        XCTAssertEqual(eqRes.alignedSystemSamples, [0.0, 0.5, 0.0, -0.5])

        // Extreme clock skew clamped to ±5000 ms
        let clampRes = TimestampedAudioTimelineAligner.alignSystemOutput(
            micSampleCount: 160,
            micStartHostTimeNs: 0,
            systemSamples: [Float](repeating: 0.2, count: 160),
            systemStartHostTimeNs: 60_000_000_000,
            sampleRate: 16_000
        )
        XCTAssertEqual(clampRes.alignmentOffsetMs, TimestampedAudioTimelineAligner.maxClampOffsetMs)
    }

    // MARK: - 4. LosslessAudioCaptureRingBuffer Multi-Track FIFO

    func testLosslessRingBufferMultiTrackFIFOAndReset() {
        let ring = LosslessAudioCaptureRingBuffer(maxDurationSeconds: 10.0, maxQueuedUtterances: 4)
        let diagProc = CapturedAudioDiagnostics(
            audioProcessingMode: "dual_path_aec3",
            outputDeviceName: "MacBook Pro Speakers",
            outputTransport: AudioDeviceTransport.builtIn.rawValue
        )

        // First utterance: processed mode + audible speaker output (tap started 5 ms after mic)
        let raw1 = makeSpeechLikeSignal(count: 1600, sampleRate: 16_000, amplitude: 0.3)
        let proc1 = raw1.map { $0 * 0.6 }
        let sys1 = makeSpeechLikeSignal(count: 1600, sampleRate: 16_000, amplitude: 0.2)
        ring.appendRawMicFloats(raw1, sampleRate: 16_000, hostTimeNs: 1_000_000_000)
        ring.appendSystemOutputFloats(sys1, hostTimeNs: 1_005_000_000)
        let rec1 = ring.recordUtteranceAudio(samples: proc1, sampleRate: 16_000, diagnostics: diagProc, clearLiveBuffer: true)
        XCTAssertNotNil(rec1)
        XCTAssertNotNil(rec1?.rawMicWAV)
        XCTAssertNotNil(rec1?.systemOutputWAV)
        XCTAssertEqual(rec1?.diagnostics.systemAudioCaptured, true)
        XCTAssertEqual(rec1?.diagnostics.systemOutputAlignmentOffsetMs ?? 0, 5.0, accuracy: 0.01)

        // Second utterance: raw mode + quiet speaker output -> rawMicWAV nil, systemOutputWAV nil
        let diagRaw = CapturedAudioDiagnostics(audioProcessingMode: "raw")
        ring.appendRawMicFloats(raw1, sampleRate: 16_000, hostTimeNs: 2_000_000_000)
        ring.appendSystemOutputFloats([Float](repeating: 0.00001, count: 800), hostTimeNs: 2_000_000_000)
        let rec2 = ring.recordUtteranceAudio(samples: raw1, sampleRate: 16_000, diagnostics: diagRaw, clearLiveBuffer: true)
        XCTAssertNotNil(rec2)
        XCTAssertNil(rec2?.rawMicWAV)
        XCTAssertNil(rec2?.systemOutputWAV)
        XCTAssertEqual(rec2?.diagnostics.systemAudioCaptured, false)

        // FIFO consumption preserves order
        let pop1 = ring.consumeNextUtteranceAudio()
        XCTAssertEqual(pop1?.utteranceWAV, rec1?.utteranceWAV)
        XCTAssertNotNil(pop1?.systemOutputWAV)

        // Legacy WAV consumer stays in sync for second item
        let pop2WAV = ring.consumeNextUtteranceWAV()
        XCTAssertEqual(pop2WAV, rec2?.utteranceWAV)

        // Reset clears all tracks
        ring.reset()
        XCTAssertNil(ring.latestCapturedAudio())
        XCTAssertNil(ring.latestCapturedWAVData())
    }

    // MARK: - 5. VoiceProcessingAudioCapture Routing + Graceful Tap Failure

    func testCapturePreservesBluetoothA2DPRoutingAndPrewarmsWithoutStartingTap() {
        let builtInMic = AudioDeviceDescriptor(
            deviceID: 42,
            name: "MacBook Pro Microphone",
            uid: "BuiltInMicrophoneDevice",
            transport: .builtIn,
            inputChannelCount: 1,
            outputChannelCount: 0
        )
        let sonyHeadset = AudioDeviceDescriptor(
            deviceID: 99,
            name: "WH-1000XM6",
            manufacturer: "Sony Corporation",
            uid: "11-22-33-44-55-66:input",
            transport: .bluetooth,
            inputChannelCount: 1,
            outputChannelCount: 2,
            bluetoothVendorID: 0x054C
        )
        let snap = AudioHardwareSnapshot(
            devices: [builtInMic, sonyHeadset],
            defaultInputDeviceID: sonyHeadset.deviceID,
            defaultOutputDeviceID: sonyHeadset.deviceID,
            isClamshellClosed: false
        )
        let router = AudioInputRouter(probe: FixedAudioHardwareProbe(snapshot: snap))
        let mockTap = MockSystemAudioTap(shouldFail: true)

        let capture = VoiceProcessingAudioCapture(
            router: router,
            canPreinitializeHardwareMic: { false },
            systemAudioTapFactory: { mockTap }
        )

        capture.prewarm()
        XCTAssertEqual(mockTap.startCalls, 0, "prewarm() must never start SystemAudioTap while idle")
        let decision = capture.currentRoutingDecision
        XCTAssertEqual(decision?.preferredCaptureEngineMode, .directInputOnlyHAL)
        XCTAssertFalse(decision?.useVoiceProcessing ?? true)

        let diag = capture.currentCaptureDiagnostics()
        XCTAssertEqual(diag.audioProcessingMode, "raw")
        XCTAssertEqual(decision?.bypassedHeadset?.transport, .bluetooth)
    }

    // MARK: - 6. End-to-End Flight Recorder + Retention + Promoter + Curator

    func testMultiTrackStagingExpiryPinningPromotionAndCuratorResolution() async throws {
        let rootDir = try makeTempDir("recorder")
        let benchDir = try makeTempDir("bench")
        defer {
            try? FileManager.default.removeItem(at: rootDir)
            try? FileManager.default.removeItem(at: benchDir)
        }

        let clockBox = LockedDateBox(Date(timeIntervalSince1970: 1_750_000_000))
        let recorder = InteractionFlightRecorder(
            rootDirectory: rootDir,
            maxUnflaggedArtifacts: 10,
            unflaggedRetentionSeconds: 120.0,
            nowProvider: { clockBox.value }
        )

        let wavUtt = PCM16WAVEncoder.encode16kHzMonoWAV(samples: makeSpeechLikeSignal(count: 1600, sampleRate: 16_000, amplitude: 0.2), sourceSampleRate: 16_000)
        let wavRaw = PCM16WAVEncoder.encode16kHzMonoWAV(samples: makeSpeechLikeSignal(count: 1600, sampleRate: 16_000, amplitude: 0.3), sourceSampleRate: 16_000)
        let wavSys = PCM16WAVEncoder.encode16kHzMonoWAV(samples: makeSpeechLikeSignal(count: 1600, sampleRate: 16_000, amplitude: 0.15), sourceSampleRate: 16_000)
        let diag = CapturedAudioDiagnostics(
            audioProcessingMode: "dual_path_aec3",
            outputDeviceName: "WH-1000XM6",
            outputTransport: AudioDeviceTransport.bluetooth.rawValue,
            systemOutputPeakDBFS: -16.5,
            systemOutputAlignmentOffsetMs: 12.25,
            systemAudioCaptured: true
        )

        // A. Unflagged multi-track interaction expires and deletes all 3 WAV files
        let expiring = await recorder.recordInteraction(
            mode: .guidedHotkey,
            activeLLMBackend: "MockLLM",
            activeSTTBackend: "MockSTT",
            workspace: WorkspaceSnapshot(),
            rawTranscript: "ephemeral turn",
            refinedSpeech: nil,
            routedAction: nil,
            readingSynthesis: nil,
            actuatorSummary: "ok",
            errorMessage: nil,
            latenciesMs: InteractionLatencyBreakdown(),
            audioWAVData: wavUtt,
            rawMicWAVData: wavRaw,
            systemOutputWAVData: wavSys,
            audioCaptureDiagnostics: diag
        )
        let stagedArtDir = recorder.artifactsDirectoryURL.appendingPathComponent(expiring.interactionID)
        XCTAssertTrue(FileManager.default.fileExists(atPath: stagedArtDir.appendingPathComponent("utterance.wav").path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: stagedArtDir.appendingPathComponent("raw_mic.wav").path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: stagedArtDir.appendingPathComponent("system_output.wav").path))

        clockBox.value = clockBox.value.addingTimeInterval(130.0)
        let purge = await recorder.purgeExpiredUnflaggedData()
        XCTAssertTrue(purge.purgedInteractionIDs.contains(expiring.interactionID))
        XCTAssertFalse(FileManager.default.fileExists(atPath: stagedArtDir.path))

        // B. Flagged multi-track interaction pins all 3 WAVs & promotes into Benchmarks/transcription_eval.jsonl
        let flaggedRec = await recorder.recordInteraction(
            mode: .guidedHotkey,
            activeLLMBackend: "MockLLM",
            activeSTTBackend: "MockSTT",
            workspace: WorkspaceSnapshot(),
            rawTranscript: "wrong lyrics leaked",
            refinedSpeech: nil,
            routedAction: nil,
            readingSynthesis: nil,
            actuatorSummary: "typed",
            errorMessage: nil,
            latenciesMs: InteractionLatencyBreakdown(),
            audioWAVData: wavUtt,
            rawMicWAVData: wavRaw,
            systemOutputWAVData: wavSys,
            audioCaptureDiagnostics: diag
        )
        let bundle = try await recorder.flagInteraction(
            id: flaggedRec.interactionID,
            source: .menuBarButton,
            reason: .badTranscription,
            note: "Spotify was playing loud lyrics",
            expectedTranscript: "commit the audio isolation change",
            autoAddToBenchmarksDirectory: benchDir
        )

        XCTAssertNotNil(bundle.pinnedAudioPath)
        XCTAssertNotNil(bundle.pinnedRawMicAudioPath)
        XCTAssertNotNil(bundle.pinnedSystemOutputAudioPath)
        XCTAssertEqual(bundle.audioCaptureDiagnostics, diag)
        XCTAssertTrue(FileManager.default.fileExists(atPath: bundle.pinnedAudioPath!))
        XCTAssertTrue(FileManager.default.fileExists(atPath: bundle.pinnedRawMicAudioPath!))
        XCTAssertTrue(FileManager.default.fileExists(atPath: bundle.pinnedSystemOutputAudioPath!))

        let agentMD = try String(contentsOfFile: bundle.agentViewMarkdownPath, encoding: .utf8)
        XCTAssertTrue(agentMD.contains("raw_mic.wav"))
        XCTAssertTrue(agentMD.contains("system_output.wav"))
        XCTAssertTrue(agentMD.contains("WH-1000XM6"))

        // Verify JSONL promotion + Curator track resolution
        let curator = FlaggedDatasetCurator(benchmarksDirectory: benchDir, flightRecorder: recorder)
        let cases = try await curator.loadFlaggedCases()
        XCTAssertEqual(cases.count, 1)
        let evalCase = cases[0]
        XCTAssertNotNil(evalCase.rawMicAudioRelativePath)
        XCTAssertNotNil(evalCase.systemOutputAudioRelativePath)
        XCTAssertEqual(evalCase.audioIsolationMode, "dual_path_aec3")
        XCTAssertEqual(evalCase.outputDeviceTransport, AudioDeviceTransport.bluetooth.rawValue)
        XCTAssertEqual(evalCase.systemOutputPeakDBFS, -16.5)
        XCTAssertEqual(evalCase.systemOutputAlignmentOffsetMs, 12.25)

        XCTAssertEqual(curator.availableAudioTracks(for: evalCase), [.isolated, .rawMic, .systemOutput])
        XCTAssertNotNil(curator.resolveAudioURL(for: evalCase, track: .isolated))
        XCTAssertNotNil(curator.resolveAudioURL(for: evalCase, track: .rawMic))
        XCTAssertNotNil(curator.resolveAudioURL(for: evalCase, track: .systemOutput))

        // withCurationUpdate preserves all 6 new metadata fields
        let updated = evalCase.withCurationUpdate(
            expectedTranscript: "refined ground truth",
            userNote: "updated",
            needsGroundTruth: false,
            curationStatus: .approved,
            modelCandidates: nil,
            selectedCandidateModelID: nil,
            consensusAlignmentRatio: nil,
            preprocessedAt: nil,
            reviewedAt: Date()
        )
        XCTAssertEqual(updated.rawMicAudioRelativePath, evalCase.rawMicAudioRelativePath)
        XCTAssertEqual(updated.systemOutputAudioRelativePath, evalCase.systemOutputAudioRelativePath)
        XCTAssertEqual(updated.audioIsolationMode, evalCase.audioIsolationMode)
        XCTAssertEqual(updated.outputDeviceTransport, evalCase.outputDeviceTransport)
        XCTAssertEqual(updated.systemOutputPeakDBFS, evalCase.systemOutputPeakDBFS)
        XCTAssertEqual(updated.systemOutputAlignmentOffsetMs, evalCase.systemOutputAlignmentOffsetMs)

        // Legacy TranscriptionEvalCase JSON without new fields decodes cleanly
        let legacyJSON = """
        {"id":"flagged-legacy-1","category":"bad_transcription","audioRelativePath":"samples/legacy.wav","durationSeconds":1.2,"contextualVocabulary":[],"rawHypothesis":"foo","expectedTranscript":"bar"}
        """.data(using: .utf8)!
        let decodedLegacy = try JSONDecoder().decode(TranscriptionEvalCase.self, from: legacyJSON)
        XCTAssertNil(decodedLegacy.rawMicAudioRelativePath)
        XCTAssertNil(decodedLegacy.systemOutputAudioRelativePath)
        XCTAssertNil(decodedLegacy.audioIsolationMode)
        XCTAssertNil(curator.resolveAudioURL(for: decodedLegacy, track: .rawMic))
        XCTAssertNil(curator.resolveAudioURL(for: decodedLegacy, track: .systemOutput))
    }

    // MARK: - 7. MusicIsolationMetrics Edge Cases

    func testMusicIsolationMetricsEdgeCases() {
        // WER: empty / identical / substitutions / smart quotes & punctuation
        XCTAssertEqual(MusicIsolationMetrics.wordErrorRate(reference: "", hypothesis: "").wer, 0.0)
        XCTAssertEqual(MusicIsolationMetrics.wordErrorRate(reference: "", hypothesis: "oops").wer, 1.0)
        XCTAssertEqual(MusicIsolationMetrics.wordErrorRate(reference: "Don\u{2019}t stop, now!", hypothesis: "don't stop now").wer, 0.0)
        let sub = MusicIsolationMetrics.wordErrorRate(reference: "one two three four", hypothesis: "one two five four")
        XCTAssertEqual(sub.edits, 1)
        XCTAssertEqual(sub.refWords, 4)
        XCTAssertEqual(sub.wer, 0.25, accuracy: 1e-6)

        // ERLE: attenuation, amplification, empty, silent input
        XCTAssertNil(MusicIsolationMetrics.erleDB(input: [], output: []))
        XCTAssertNil(MusicIsolationMetrics.erleDB(input: [0, 0, 0], output: [0, 0, 0]))
        let erleAtten = MusicIsolationMetrics.erleDB(
            input: [Float](repeating: 0.2, count: 100),
            output: [Float](repeating: 0.02, count: 100)
        )
        XCTAssertEqual(erleAtten ?? 0, 20.0, accuracy: 0.1)

        // SI-SDR: scale-invariant identity, silence edge case, noisy degradation
        let ref = makeSpeechLikeSignal(count: 1600, sampleRate: 16_000, amplitude: 0.2)
        let scaled = ref.map { $0 * 3.5 }
        XCTAssertGreaterThan(MusicIsolationMetrics.siSDRDB(reference: ref, estimate: scaled) ?? -100, 50.0)
        XCTAssertNil(MusicIsolationMetrics.siSDRDB(reference: [], estimate: []))
        XCTAssertEqual(MusicIsolationMetrics.siSDRDB(reference: ref, estimate: [Float](repeating: 0, count: 1600)), -60.0)
        let noisy = ref.enumerated().map { $1 + Float(sin(Double($0) * 0.7)) * 0.2 }
        let noisySDR = MusicIsolationMetrics.siSDRDB(reference: ref, estimate: noisy) ?? 100
        XCTAssertLessThan(noisySDR, 10.0)
        XCTAssertGreaterThan(noisySDR, -15.0)

        // Lag-aligned SI-SDR recovers full quality across causal delay (e.g., 160 samples = 10 ms)
        // using an aperiodic chirp/burst signal so correlation has a unique peak.
        var rng: UInt64 = 0x1234_5678_9ABC_DEF0
        let aperiodic: [Float] = (0..<3200).map { i in
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            let noise = Float(Int64(bitPattern: rng) >> 40) / Float(1 << 23)
            let env = Float(0.2 + 0.8 * sin(.pi * Double(i) / 3200.0))
            return noise * env * 0.25
        }
        let delayed = [Float](repeating: 0.0, count: 160) + aperiodic
        let alignedSDR = MusicIsolationMetrics.lagAlignedSISDRDB(reference: aperiodic, estimate: delayed) ?? -100
        XCTAssertGreaterThan(alignedSDR, 40.0)
    }

    // MARK: - 8. DualPathVADGate Edge Cases

    func testDualPathVADGateEdgeCases() {
        let chunk = 512

        // Empty input -> no sustained speech
        let empty = DualPathVADGate.apply(
            vadSignal16k: [],
            sttSignal16k: [],
            scorer: MockSpeechScorerSequence(probs: [])
        )
        XCTAssertFalse(empty.hasSustainedSpeech)
        XCTAssertEqual(empty.maskedSamples, [])

        // Pure far-end / silence (all low probs) -> suppressed to []
        let tenFrames = [Float](repeating: 0.5, count: 10 * chunk)
        let silenceGate = DualPathVADGate.apply(
            vadSignal16k: tenFrames,
            sttSignal16k: tenFrames,
            scorer: MockSpeechScorerSequence(probs: [Float](repeating: 0.05, count: 10))
        )
        XCTAssertFalse(silenceGate.hasSustainedSpeech)
        XCTAssertEqual(silenceGate.maskedSamples, [])

        // Brief 1-frame transient spike -> rejected by minConsecutiveOnsetFrames
        var spikeProbs = [Float](repeating: 0.05, count: 10)
        spikeProbs[4] = 0.90
        let spikeGate = DualPathVADGate.apply(
            vadSignal16k: tenFrames,
            sttSignal16k: tenFrames,
            scorer: MockSpeechScorerSequence(probs: spikeProbs),
            minConsecutiveOnsetFrames: 2,
            minTotalSpeechFrames: 2
        )
        XCTAssertFalse(spikeGate.hasSustainedSpeech)
        XCTAssertEqual(spikeGate.maskedSamples, [])

        // Sustained speech in middle [5..8] of 16 frames: intro [0..2] and outro [13..15] zeroed,
        // active + pre-roll (2 frames) + hangover (2 frames) copied verbatim from sttSignal16k!
        let nFrames = 16
        let vadDummy = [Float](repeating: 0.0, count: nFrames * chunk)
        let sttSignal = [Float](repeating: 0.4, count: nFrames * chunk)
        var probs = [Float](repeating: 0.02, count: nFrames)
        probs[5] = 0.80
        probs[6] = 0.85
        probs[7] = 0.40 // stays active via releaseThreshold = 0.35
        probs[8] = 0.70

        let gate = DualPathVADGate.apply(
            vadSignal16k: vadDummy,
            sttSignal16k: sttSignal,
            scorer: MockSpeechScorerSequence(probs: probs),
            onsetThreshold: 0.50,
            releaseThreshold: 0.35,
            minConsecutiveOnsetFrames: 2,
            minTotalSpeechFrames: 4,
            preRollFrames: 2,
            hangoverFrames: 2,
            fadeSamples: 100
        )
        XCTAssertTrue(gate.hasSustainedSpeech)
        XCTAssertEqual(gate.activeFrameCount, 4)
        XCTAssertEqual(gate.maskedSamples.count, nFrames * chunk)
        // Intro frames [0..2] strictly zeroed
        XCTAssertTrue(gate.maskedSamples[0..<(3 * chunk)].allSatisfy { $0 == 0.0 })
        // Active middle frames copied verbatim from sttSignal (0.4)
        XCTAssertEqual(gate.maskedSamples[6 * chunk], 0.4, accuracy: 1e-6)
        // Outro frames [11..15] strictly zeroed (8 + 2 = 10 last kept frame)
        XCTAssertTrue(gate.maskedSamples[(11 * chunk)..<(nFrames * chunk)].allSatisfy { $0 == 0.0 })
    }
}

private final class LockedDateBox: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: Date

    init(_ date: Date) {
        self.stored = date
    }

    var value: Date {
        get {
            lock.lock()
            defer { lock.unlock() }
            return stored
        }
        set {
            lock.lock()
            stored = newValue
            lock.unlock()
        }
    }
}
