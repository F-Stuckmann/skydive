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

        // Utterance-level gate edge cases
        XCTAssertFalse(DualPathVADGate.hasSustainedSpeech(vadSignal16k: [], scorer: MockSpeechScorerSequence(probs: [])))
        XCTAssertFalse(DualPathVADGate.hasSustainedSpeech(vadSignal16k: tenFrames, scorer: MockSpeechScorerSequence(probs: spikeProbs), minConsecutiveOnsetFrames: 2, minTotalSpeechFrames: 3))
        XCTAssertTrue(DualPathVADGate.hasSustainedSpeech(vadSignal16k: vadDummy, scorer: MockSpeechScorerSequence(probs: probs), minConsecutiveOnsetFrames: 2, minTotalSpeechFrames: 3))
    }

    // MARK: - 9. v0.8.0 Release Version & Dual-Path Layer 2 Integration Edge Cases

    func testVersionIs080() {
        XCTAssertEqual(SkydiveBuildInfo.defaultVersion, "0.8.0")
    }

    func testMusicEchoCancellationPreferenceParsingAndPersistence() {
        let suiteName = "com.skydive.tests.musicaec.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        // Default true
        XCTAssertTrue(MusicEchoCancellationPreference.isEnabled(from: defaults, environment: [:]))
        MusicEchoCancellationPreference.persist(false, to: defaults)
        XCTAssertFalse(MusicEchoCancellationPreference.isEnabled(from: defaults, environment: [:]))
        // Env overrides persisted
        XCTAssertTrue(MusicEchoCancellationPreference.isEnabled(from: defaults, environment: [MusicEchoCancellationPreference.environmentKey: "1"]))
        XCTAssertFalse(MusicEchoCancellationPreference.isEnabled(from: defaults, environment: [MusicEchoCancellationPreference.environmentKey: "off"]))
        // Invalid env falls back to persisted
        XCTAssertFalse(MusicEchoCancellationPreference.isEnabled(from: defaults, environment: [MusicEchoCancellationPreference.environmentKey: "maybe"]))
    }

    func testLiveSonoraAEC3DynamicKernelLoadsAndCancelsEcho() {
        let dylibPath = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent(".build/libskydive_aec3.dylib").path
        let kernel = SonoraAEC3DynamicKernel(explicitLibraryPath: dylibPath)
        XCTAssertTrue(kernel.isAvailable, "Expected .build/libskydive_aec3.dylib to load cleanly")

        // Empty input & non-multiple-of-64 boundary
        XCTAssertEqual(kernel.process64Aligned(mic: [], farend: []).linearSamples, [])
        let odd: [Float] = [0.1, 0.2, 0.3]
        XCTAssertEqual(kernel.process64Aligned(mic: odd, farend: odd).linearSamples, odd)

        // NaN/Inf sanitization
        var dirty = [Float](repeating: 0.1, count: 128)
        dirty[5] = .nan
        dirty[12] = .infinity
        dirty[33] = -.infinity
        let dirtyOut = kernel.process64Aligned(mic: dirty, farend: dirty)
        XCTAssertEqual(dirtyOut.linearSamples.count, 128)
        XCTAssertEqual(dirtyOut.fullSamples.count, 128)
        XCTAssertTrue(dirtyOut.linearSamples.allSatisfy { $0.isFinite && abs($0) <= 1.0 })
        XCTAssertTrue(dirtyOut.fullSamples.allSatisfy { $0.isFinite && abs($0) <= 1.0 })

        // Synthetic delayed far-end echo cancellation across 2 s
        kernel.reset()
        var rng: UInt64 = 0xDEAD_BEEF_CAFE_BABE
        let total = 32_000
        let refSig: [Float] = (0..<total).map { _ in
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            return Float(Int64(bitPattern: rng) >> 40) / Float(1 << 23) * 0.25
        }
        let delaySamples = 320 // 20 ms
        let micEcho = [Float](repeating: 0.0, count: delaySamples) + refSig[0..<(total - delaySamples)].map { $0 * 0.7 }
        let res = kernel.process64Aligned(mic: Array(micEcho), farend: refSig)
        XCTAssertEqual(res.linearSamples.count, total)
        XCTAssertEqual(res.fullSamples.count, total)

        // Measure tail energy reduction (after filter converges)
        let tailIn = micEcho[(total / 2)..<total].reduce(0.0) { $0 + Double($1 * $1) }
        let tailFull = res.fullSamples[(total / 2)..<total].reduce(0.0) { $0 + Double($1 * $1) }
        let tailLin = res.linearSamples[(total / 2)..<total].reduce(0.0) { $0 + Double($1 * $1) }
        XCTAssertLessThan(tailLin, tailIn, "Linear AEC3 must attenuate synthetic echo energy")
        XCTAssertLessThan(tailFull, tailIn * 0.25, "Full AEC3 must strongly suppress far-end-only echo")
    }

    func testDualPathEchoCancellerBypassAndChunkAlignmentEdgeCases() {
        let nowBox = LockedDateBox(Date(timeIntervalSince1970: 100.0))
        let mockKernel = MockDualPathAECKernel(isAvailable: true)
        let aec = DualPathEchoCanceller(kernel: mockKernel, nowProvider: { nowBox.value.timeIntervalSince1970 })

        // 1. Disabled -> bit-exact passthrough
        aec.configureSession(enabled: false, outputTransport: .builtIn)
        let sig = [Float](repeating: 0.3, count: 170)
        aec.pushRenderSamples(sig)
        let offOut = aec.processMicSamples(sig)
        XCTAssertFalse(offOut.aecApplied)
        XCTAssertNil(offOut.vadControlSamples)
        XCTAssertEqual(offOut.sttSamples, sig)
        XCTAssertEqual(mockKernel.processCalls, 0)

        // 2. Bluetooth output -> auto-bypassed even when enabled + loud render
        aec.configureSession(enabled: true, outputTransport: .bluetooth)
        XCTAssertTrue(aec.isBluetoothBypassed)
        aec.pushRenderSamples(sig)
        let btOut = aec.processMicSamples(sig)
        XCTAssertFalse(btOut.aecApplied)
        XCTAssertNil(btOut.vadControlSamples)
        XCTAssertEqual(btOut.sttSamples, sig)
        XCTAssertEqual(mockKernel.processCalls, 0)

        // 3. Built-in output with silent speaker (< -60 dBFS) -> bit-exact passthrough
        aec.configureSession(enabled: true, outputTransport: .builtIn)
        XCTAssertFalse(aec.isBluetoothBypassed)
        aec.pushRenderSamples([Float](repeating: 0.0001, count: 170))
        let silentOut = aec.processMicSamples(sig)
        XCTAssertFalse(silentOut.aecApplied)
        XCTAssertNil(silentOut.vadControlSamples)
        XCTAssertEqual(silentOut.sttSamples, sig)
        XCTAssertEqual(mockKernel.processCalls, 0)

        // 4. Built-in output with audible speaker -> activates dual-path & handles non-64 chunk (170 samples -> 128 + 42 carry)
        aec.pushRenderSamples([Float](repeating: 0.2, count: 200))
        let r1 = aec.processMicSamples([Float](repeating: 0.3, count: 170))
        XCTAssertTrue(r1.aecApplied)
        XCTAssertEqual(r1.sttSamples.count, 128)
        XCTAssertEqual(r1.vadControlSamples?.count, 128)
        XCTAssertTrue(aec.didApplyAECInCurrentSession)
        // Linear output (0.3 - 0.1 = 0.2) differs from full VAD control (0.03)
        XCTAssertEqual(r1.sttSamples[0], 0.2, accuracy: 1e-5)
        XCTAssertEqual(r1.vadControlSamples?[0] ?? 0, 0.03, accuracy: 1e-5)

        // Next 22 samples complete the 64-sample carry (42 + 22 = 64)!
        let r2 = aec.processMicSamples([Float](repeating: 0.3, count: 22))
        XCTAssertTrue(r2.aecApplied)
        XCTAssertEqual(r2.sttSamples.count, 64)
        XCTAssertEqual(r2.vadControlSamples?.count, 64)

        // After > 1.0 s silence hold, returns cleanly to passthrough
        nowBox.value = nowBox.value.addingTimeInterval(1.5)
        let rAfter = aec.processMicSamples(sig)
        XCTAssertFalse(rAfter.aecApplied)
        XCTAssertEqual(rAfter.sttSamples, sig)
    }

    func testHysteresisVADDualPathScoresControlStreamAndEmitsLinearStream() {
        let chunk = 512
        // Use a mock scorer that returns 0.9 when mean abs(chunk) > 0.2 and 0.05 otherwise.
        final class AmplitudeScorer: SpeechProbabilityScorer, @unchecked Sendable {
            let name = "amp-vad"
            let chunkSampleCount = 512
            func predictSpeechProbability(chunk16k: [Float]) -> Float {
                let m = chunk16k.reduce(0.0) { $0 + abs($1) } / Float(max(1, chunk16k.count))
                return m > 0.2 ? 0.90 : 0.05
            }
            func resetState() {}
        }

        // Case A: linear (monoSamples) is loud (0.4), but control (layer2_full) cancelled far-end (0.01) -> NO trigger!
        var vadA = HysteresisVAD(
            hangoverSeconds: 0.10,
            maxUtteranceSeconds: 5.0,
            analysisFrameSeconds: 0.032,
            onsetDurationSeconds: 0.064,
            preRollSeconds: 0.032,
            neuralScorer: AmplitudeScorer(),
            neuralOnsetThreshold: 0.50,
            neuralReleaseThreshold: 0.35
        )
        let farEndOnly = vadA.processFrames(
            monoSamples: [Float](repeating: 0.4, count: 8 * chunk),
            vadControlSamples: [Float](repeating: 0.01, count: 8 * chunk),
            sampleRate: 16_000
        )
        XCTAssertTrue(farEndOnly.isEmpty, "Far-end-only audio suppressed by layer2_full must not trigger VAD")

        // Case B: control triggers speech (0.3), emitted utterance MUST contain exact linear values (0.42), NOT control (0.3)!
        var vadB = HysteresisVAD(
            hangoverSeconds: 0.064,
            maxUtteranceSeconds: 5.0,
            analysisFrameSeconds: 0.032,
            onsetDurationSeconds: 0.064,
            preRollSeconds: 0.032,
            neuralScorer: AmplitudeScorer(),
            neuralOnsetThreshold: 0.50,
            neuralReleaseThreshold: 0.35
        )
        let actions1 = vadB.processFrames(
            monoSamples: [Float](repeating: 0.42, count: 6 * chunk),
            vadControlSamples: [Float](repeating: 0.30, count: 6 * chunk),
            sampleRate: 16_000
        )
        XCTAssertTrue(actions1.contains(.speechStarted))
        let actions2 = vadB.processFrames(
            monoSamples: [Float](repeating: 0.0, count: 6 * chunk),
            vadControlSamples: [Float](repeating: 0.0, count: 6 * chunk),
            sampleRate: 16_000
        )
        var completedSamples: [Float]?
        for a in actions2 {
            if case .utteranceComplete(let s) = a { completedSamples = s }
        }
        guard let emitted = completedSamples else {
            return XCTFail("Expected utteranceComplete from dual-path HysteresisVAD")
        }
        XCTAssertTrue(emitted.contains(where: { abs($0 - 0.42) < 1e-5 }), "Emitted utterance must carry exact linear STT samples")
        XCTAssertFalse(emitted.contains(where: { abs($0 - 0.30) < 1e-5 }), "Emitted utterance must NOT leak vadControl samples")
    }

    // MARK: - 10. v0.8.0 Universal Background Audio Ducking Edge Cases

    func testSystemAudioDuckingPreferencesEdgeCases() {
        let suiteName = "com.skydive.tests.duckprefs.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        // Defaults: both ON, level 0.25
        XCTAssertTrue(SystemAudioDuckingPreferences.isEnabledForDictation(from: defaults, environment: [:]))
        XCTAssertTrue(SystemAudioDuckingPreferences.isEnabledForReading(from: defaults, environment: [:]))
        XCTAssertEqual(SystemAudioDuckingPreferences.loadLevel(from: defaults, environment: [:]), 0.25, accuracy: 1e-6)

        // Clamping edge cases [0.0, 0.70]
        XCTAssertEqual(SystemAudioDuckingPreferences.clampLevel(-1.0), 0.0, accuracy: 1e-6)
        XCTAssertEqual(SystemAudioDuckingPreferences.clampLevel(0.0), 0.0, accuracy: 1e-6)
        XCTAssertEqual(SystemAudioDuckingPreferences.clampLevel(0.42), 0.42, accuracy: 1e-6)
        XCTAssertEqual(SystemAudioDuckingPreferences.clampLevel(0.70), 0.70, accuracy: 1e-6)
        XCTAssertEqual(SystemAudioDuckingPreferences.clampLevel(1.50), 0.70, accuracy: 1e-6)
        XCTAssertEqual(SystemAudioDuckingPreferences.clampLevel(.nan), 0.25, accuracy: 1e-6)
        XCTAssertEqual(SystemAudioDuckingPreferences.clampLevel(.infinity), 0.25, accuracy: 1e-6)
        XCTAssertEqual(SystemAudioDuckingPreferences.clampLevel(-.infinity), 0.25, accuracy: 1e-6)

        // Persistence round-trip
        SystemAudioDuckingPreferences.persistDuckDuringDictation(false, to: defaults)
        SystemAudioDuckingPreferences.persistDuckDuringReading(false, to: defaults)
        SystemAudioDuckingPreferences.persistLevel(0.55, to: defaults)
        XCTAssertFalse(SystemAudioDuckingPreferences.isEnabledForDictation(from: defaults, environment: [:]))
        XCTAssertFalse(SystemAudioDuckingPreferences.isEnabledForReading(from: defaults, environment: [:]))
        XCTAssertEqual(SystemAudioDuckingPreferences.loadLevel(from: defaults, environment: [:]), 0.55, accuracy: 1e-6)

        // Out-of-range persisted level clamps cleanly
        SystemAudioDuckingPreferences.persistLevel(9.0, to: defaults)
        XCTAssertEqual(SystemAudioDuckingPreferences.loadLevel(from: defaults, environment: [:]), 0.70, accuracy: 1e-6)

        // Environment overrides & invalid env fallback
        let envOn: [String: String] = [
            SystemAudioDuckingPreferences.duckDuringDictationEnvKey: "true",
            SystemAudioDuckingPreferences.duckDuringReadingEnvKey: "1",
            SystemAudioDuckingPreferences.duckLevelEnvKey: "0.15",
        ]
        XCTAssertTrue(SystemAudioDuckingPreferences.isEnabledForDictation(from: defaults, environment: envOn))
        XCTAssertTrue(SystemAudioDuckingPreferences.isEnabledForReading(from: defaults, environment: envOn))
        XCTAssertEqual(SystemAudioDuckingPreferences.loadLevel(from: defaults, environment: envOn), 0.15, accuracy: 1e-6)

        let envBad: [String: String] = [
            SystemAudioDuckingPreferences.duckDuringDictationEnvKey: "maybe",
            SystemAudioDuckingPreferences.duckDuringReadingEnvKey: "??",
            SystemAudioDuckingPreferences.duckLevelEnvKey: "nan",
        ]
        XCTAssertFalse(SystemAudioDuckingPreferences.isEnabledForDictation(from: defaults, environment: envBad))
        XCTAssertFalse(SystemAudioDuckingPreferences.isEnabledForReading(from: defaults, environment: envBad))
        XCTAssertEqual(SystemAudioDuckingPreferences.loadLevel(from: defaults, environment: envBad), 0.70, accuracy: 1e-6)
    }

    func testSystemAudioDuckingGainRampDSPAndSanitization() {
        // Attack (120ms @ 1000 Hz = 120 samples from 1.0 -> 0.0; 1.0 -> 0.25 takes ~90 samples)
        var ramp = SystemAudioDuckingGainRamp(initialGain: 1.0, targetGain: 0.25, attackSeconds: 0.12, releaseSeconds: 0.25)
        XCTAssertFalse(ramp.isAtUnityRelease)
        for _ in 0..<45 { _ = ramp.stepGain(sampleRate: 1_000) }
        XCTAssertGreaterThan(ramp.currentGain, 0.25)
        XCTAssertLessThan(ramp.currentGain, 1.0)
        for _ in 0..<60 { _ = ramp.stepGain(sampleRate: 1_000) }
        XCTAssertEqual(ramp.currentGain, 0.25, accuracy: 1e-4)

        // Release (250ms @ 1000 Hz): mid-release re-ducking resumes smoothly from currentGain
        ramp.setTargetGain(1.0)
        for _ in 0..<80 { _ = ramp.stepGain(sampleRate: 1_000) }
        let midGain = ramp.currentGain
        XCTAssertGreaterThan(midGain, 0.25)
        XCTAssertLessThan(midGain, 1.0)
        ramp.setTargetGain(0.10)
        let firstStepDown = ramp.stepGain(sampleRate: 1_000)
        XCTAssertLessThan(firstStepDown, midGain)

        // Full release reaches unity
        ramp.setTargetGain(1.0)
        for _ in 0..<300 { _ = ramp.stepGain(sampleRate: 1_000) }
        XCTAssertTrue(ramp.isAtUnityRelease)

        // Invalid sampleRate falls back safely without NaN
        var invalidRateRamp = SystemAudioDuckingGainRamp(initialGain: 1.0, targetGain: 0.0)
        let gNaN = invalidRateRamp.stepGain(sampleRate: .nan)
        let gZero = invalidRateRamp.stepGain(sampleRate: 0.0)
        XCTAssertTrue(gNaN.isFinite && gZero.isFinite && gZero < gNaN)

        // Mono -> stereo duplication, non-finite sample sanitization, and >2ch zeroing
        var bufRamp = SystemAudioDuckingGainRamp(initialGain: 0.5, targetGain: 0.5)
        let monoIn: [[Float]] = [[0.8, .nan, .infinity, -2.0]]
        let out4Ch = bufRamp.processFloatBuffers(inputChannels: monoIn, outputChannelCount: 4, sampleRate: 48_000)
        XCTAssertEqual(out4Ch.count, 4)
        XCTAssertEqual(out4Ch[0][0], 0.4, accuracy: 1e-5)
        XCTAssertEqual(out4Ch[1][0], 0.4, accuracy: 1e-5)
        XCTAssertEqual(out4Ch[0][1], 0.0, accuracy: 1e-6)
        XCTAssertEqual(out4Ch[0][2], 0.0, accuracy: 1e-6)
        XCTAssertEqual(out4Ch[0][3], -1.0, accuracy: 1e-6)
        XCTAssertEqual(out4Ch[2], [0, 0, 0, 0])
        XCTAssertEqual(out4Ch[3], [0, 0, 0, 0])
    }

    @MainActor
    func testSystemAudioDuckingCoordinatorReferenceCountingPermissionsAndLiveUpdates() {
        let spy = SpySystemAudioDuckingController()
        let permitted = LockedBoolBox(false)
        let coordinator = SystemAudioDuckingCoordinator(
            controller: spy,
            duckDuringDictation: true,
            duckDuringReading: true,
            duckLevel: 0.25,
            isPermissionAllowed: { permitted.value }
        )

        // Permission denied blocks ducking completely
        coordinator.setReasonActive(.dictation, active: true)
        XCTAssertFalse(coordinator.isCurrentlyDucked)
        XCTAssertTrue(spy.events.isEmpty)

        // Granting permission + reconcile starts ducking immediately
        permitted.value = true
        coordinator.reconcile()
        XCTAssertTrue(coordinator.isCurrentlyDucked)
        XCTAssertEqual(spy.events, [.setDucking(active: true, targetGain: 0.25)])

        // Overlapping reading keeps ducked; ending dictation keeps ducked for reading
        coordinator.setReasonActive(.reading, active: true)
        XCTAssertTrue(coordinator.isCurrentlyDucked)
        coordinator.setReasonActive(.dictation, active: false)
        XCTAssertTrue(coordinator.isCurrentlyDucked)
        XCTAssertEqual(spy.events.count, 1)

        // Live duck level update while already ducked
        coordinator.updatePreferences(duckLevel: 0.15)
        XCTAssertEqual(spy.events.last, .updateTargetGain(0.15))

        // Toggling reading off while active unducks immediately
        coordinator.updatePreferences(duckDuringReading: false)
        XCTAssertFalse(coordinator.isCurrentlyDucked)
        XCTAssertEqual(spy.events.last, .setDucking(active: false, targetGain: 1.0))

        // Re-enabling reading re-ducks; stopImmediately tears down and clears reasons
        coordinator.updatePreferences(duckDuringReading: true)
        XCTAssertTrue(coordinator.isCurrentlyDucked)
        coordinator.stopImmediately()
        XCTAssertFalse(coordinator.isCurrentlyDucked)
        XCTAssertTrue(coordinator.activeReasons.isEmpty)
        XCTAssertEqual(spy.events.last, .stopImmediately)
    }

    @MainActor
    func testOrchestratorAudioDuckingLifecycleAndAutoReadArmedIdleDoesNotDuck() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-orch-duck-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let spyDuck = SpySystemAudioDuckingController()
        let orchestrator = SkydiveOrchestrator(
            backend: NoopDuckTestBackend(),
            speechInput: NoopDuckTestSpeechInput(),
            speechOutput: MockDuckTestSpeechOutput(),
            selectedTextCapture: EmptyDuckTestSelectionCapture(),
            screenCapture: nil,
            selectionObserver: NoopDuckTestSelectionObserver(),
            flightRecorder: InteractionFlightRecorder(rootDirectory: tmp),
            benchmarksDirectory: tmp,
            initialDuckDuringDictation: true,
            initialDuckDuringReading: true,
            initialAudioDuckLevel: 0.20,
            audioDuckingController: spyDuck,
            isSystemAudioDuckingPermitted: { true }
        )

        // 1. Dictation starts -> ducks; stop -> unducks
        await orchestrator.handlePrimaryHotkey()
        XCTAssertTrue(orchestrator.state.isListening)
        XCTAssertEqual(spyDuck.events, [.setDucking(active: true, targetGain: 0.20)])
        await orchestrator.handlePrimaryHotkey()
        XCTAssertFalse(orchestrator.state.isListening)
        XCTAssertEqual(spyDuck.events.last, .setDucking(active: false, targetGain: 1.0))

        // 2. Auto-Read armed-idle MUST NOT duck
        let countBeforeArm = spyDuck.events.count
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertTrue(orchestrator.state.isAutoReadSelectionEnabled)
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertEqual(spyDuck.events.count, countBeforeArm)

        // Disarm cleanly
        _ = await orchestrator.handleReadSelectedTextHotkey()
        XCTAssertFalse(orchestrator.state.isAutoReadSelectionEnabled)

        // 3. Speaking via previewSpeechVoice ducks; stopping unducks
        await orchestrator.previewSpeechVoice()
        XCTAssertTrue(orchestrator.state.isSpeaking)
        XCTAssertEqual(spyDuck.events.last, .setDucking(active: true, targetGain: 0.20))

        await orchestrator.stopReadingAloud()
        XCTAssertFalse(orchestrator.state.isSpeaking)
        XCTAssertEqual(spyDuck.events.last, .setDucking(active: false, targetGain: 1.0))

        // 4. shutdownBackendsImmediately calls stopImmediately on ducker
        orchestrator.shutdownBackendsImmediately()
        XCTAssertEqual(spyDuck.events.last, .stopImmediately)
    }

    func testSystemAudioDuckingWarmIdleTTLPreferencesAndTapConfiguration() {
        // Warm Idle TTL clamping & environment parsing
        XCTAssertEqual(SystemAudioDuckingPreferences.loadWarmIdleTTLSeconds(environment: [:]), 60.0, accuracy: 1e-6)
        XCTAssertEqual(
            SystemAudioDuckingPreferences.loadWarmIdleTTLSeconds(
                environment: [SystemAudioDuckingPreferences.warmIdleTTLSecondsEnvKey: "0"]
            ),
            0.0,
            accuracy: 1e-6
        )
        XCTAssertEqual(SystemAudioDuckingPreferences.clampWarmIdleTTLSeconds(-10.0), 0.0, accuracy: 1e-6)
        XCTAssertEqual(SystemAudioDuckingPreferences.clampWarmIdleTTLSeconds(999.0), 300.0, accuracy: 1e-6)
        XCTAssertEqual(SystemAudioDuckingPreferences.clampWarmIdleTTLSeconds(.nan), 60.0, accuracy: 1e-6)
        XCTAssertEqual(SystemAudioDuckingPreferences.clampWarmIdleTTLSeconds(.infinity), 60.0, accuracy: 1e-6)
        XCTAssertEqual(
            SystemAudioDuckingPreferences.loadWarmIdleTTLSeconds(
                environment: [SystemAudioDuckingPreferences.warmIdleTTLSecondsEnvKey: "invalid"]
            ),
            60.0,
            accuracy: 1e-6
        )

        // Stream-matched tap configuration (e.g. Bluetooth A2DP 44.1 kHz or speakers 48 kHz)
        let matched = SystemAudioDuckingTapConfiguration.resolve(
            outputDeviceUID: "58-18-62-38-7B-92:output",
            outputStreamCount: 1
        )
        XCTAssertTrue(matched.useDeviceStreamTap)
        XCTAssertFalse(matched.tapDriftCompensation)
        XCTAssertFalse(matched.tapAutoStart)
        XCTAssertFalse(matched.includeClockDeviceKey)
        XCTAssertTrue(matched.initialMuteBehaviorIsUnmuted)

        let matchedAgg = SystemAudioDuckingTapConfiguration.buildAggregateDescription(
            aggregateUID: "agg-1",
            tapUID: "tap-1",
            outputDeviceUID: "58-18-62-38-7B-92:output",
            config: matched
        )
        XCTAssertEqual(matchedAgg[kAudioAggregateDeviceMainSubDeviceKey] as? String, "58-18-62-38-7B-92:output")
        XCTAssertNil(matchedAgg[kAudioAggregateDeviceClockDeviceKey])
        XCTAssertEqual(matchedAgg[kAudioAggregateDeviceTapAutoStartKey] as? Bool, false)
        let subTaps = matchedAgg[kAudioAggregateDeviceTapListKey] as? [[String: Any]]
        XCTAssertEqual(subTaps?.first?[kAudioSubTapDriftCompensationKey] as? Bool, false)

        // Global fallback when output stream count == 0 or empty UID
        let fallbackNoStream = SystemAudioDuckingTapConfiguration.resolve(
            outputDeviceUID: "BuiltInSpeakerDevice",
            outputStreamCount: 0
        )
        XCTAssertFalse(fallbackNoStream.useDeviceStreamTap)
        XCTAssertTrue(fallbackNoStream.tapDriftCompensation)

        let fallbackEmptyUID = SystemAudioDuckingTapConfiguration.resolve(
            outputDeviceUID: "   ",
            outputStreamCount: 2
        )
        XCTAssertFalse(fallbackEmptyUID.useDeviceStreamTap)
        XCTAssertTrue(fallbackEmptyUID.tapDriftCompensation)
    }

    func testSystemAudioDuckingArmingStateMachineTransitionsAndEdgeCases() {
        var sm = SystemAudioDuckingArmingStateMachine(primingCallbackThreshold: 2)
        XCTAssertEqual(sm.state, .idle)

        // Cold enable enters .priming and waits for 2 valid callbacks
        guard case .startColdPriming(let gen1, let t1) = sm.requestDuck(targetGain: 0.25) else {
            return XCTFail("Expected .startColdPriming")
        }
        XCTAssertEqual(t1, 0.25, accuracy: 1e-6)
        XCTAssertEqual(sm.state, .priming(generation: gen1, validCallbacks: 0, targetGain: 0.25))

        // Invalid input buffer does not advance count
        XCTAssertEqual(sm.observePrimingCallback(generation: gen1, hasValidInputBuffer: false), .none)
        // Stale generation ignored
        XCTAssertEqual(sm.observePrimingCallback(generation: gen1 + 99, hasValidInputBuffer: true), .none)
        // Live target gain change while priming updates target silently
        XCTAssertEqual(sm.updateTargetGain(0.15), .none)
        // 1st valid callback stays priming; 2nd promotes to .mutedWhenTapped
        XCTAssertEqual(sm.observePrimingCallback(generation: gen1, hasValidInputBuffer: true), .none)
        XCTAssertEqual(
            sm.observePrimingCallback(generation: gen1, hasValidInputBuffer: true),
            .promoteToMutedWhenTapped(generation: gen1, targetGain: 0.15)
        )
        XCTAssertEqual(sm.state, .ducked(generation: gen1, targetGain: 0.15))

        // Duplicate timeout after promotion is a no-op
        XCTAssertEqual(sm.primingTimeoutFired(generation: gen1), .none)

        // Release with warm TTL 60s enters .warmIdle and schedules 60s teardown
        XCTAssertEqual(
            sm.requestRelease(warmIdleTTLSeconds: 60.0),
            .rampToUnityAndScheduleTeardown(generation: gen1, delaySeconds: 60.0)
        )
        XCTAssertEqual(sm.state, .warmIdle(generation: gen1))

        // Re-enable within warm window activates immediately (zero HAL calls)
        XCTAssertEqual(sm.requestDuck(targetGain: 0.30), .activateWarmImmediate(targetGain: 0.30))
        XCTAssertEqual(sm.state, .ducked(generation: gen1, targetGain: 0.30))

        // Release again -> warmIdle -> stale timeout ignored -> matching timeout tears down
        _ = sm.requestRelease(warmIdleTTLSeconds: 60.0)
        XCTAssertEqual(sm.idleTimeoutFired(generation: gen1 + 1), .none)
        XCTAssertEqual(sm.idleTimeoutFired(generation: gen1), .teardownImmediately)
        XCTAssertEqual(sm.state, .idle)

        // Rapid release during .priming tears down immediately without muting
        guard case .startColdPriming(let gen2, _) = sm.requestDuck(targetGain: 0.25) else {
            return XCTFail("Expected second .startColdPriming")
        }
        XCTAssertEqual(sm.requestRelease(warmIdleTTLSeconds: 60.0), .teardownImmediately)
        XCTAssertEqual(sm.primingTimeoutFired(generation: gen2), .none)
        XCTAssertEqual(sm.state, .idle)

        // Priming timeout promotes cleanly on silent output
        guard case .startColdPriming(let gen3, _) = sm.requestDuck(targetGain: 0.20) else {
            return XCTFail("Expected third .startColdPriming")
        }
        XCTAssertEqual(
            sm.primingTimeoutFired(generation: gen3),
            .promoteToMutedWhenTapped(generation: gen3, targetGain: 0.20)
        )

        // Default output change: same device / unknown ignored; active device rebinds
        XCTAssertEqual(sm.defaultOutputDeviceChanged(newDeviceID: 10, boundDeviceID: 10), .none)
        XCTAssertEqual(sm.defaultOutputDeviceChanged(newDeviceID: kAudioObjectUnknown, boundDeviceID: 10), .none)
        guard case .rebindActiveDevice(let gen4, let rebindGain) = sm.defaultOutputDeviceChanged(
            newDeviceID: 20,
            boundDeviceID: 10
        ) else {
            return XCTFail("Expected .rebindActiveDevice")
        }
        XCTAssertGreaterThan(gen4, gen3)
        XCTAssertEqual(rebindGain, 0.20, accuracy: 1e-6)
        XCTAssertEqual(sm.primingTimeoutFired(generation: gen4), .promoteToMutedWhenTapped(generation: gen4, targetGain: 0.20))

        // warmIdleTTLSeconds == 0 schedules 0.28s teardown directly and stale teardown after re-duck is ignored
        XCTAssertEqual(
            sm.requestRelease(warmIdleTTLSeconds: 0.0),
            .rampToUnityAndScheduleTeardown(generation: gen4, delaySeconds: SystemAudioDuckingArmingStateMachine.defaultReleaseRampGuardSeconds)
        )
        XCTAssertEqual(sm.state, .idle)
        guard case .startColdPriming = sm.requestDuck(targetGain: 0.25) else {
            return XCTFail("Expected cold priming after zero-TTL release")
        }
        XCTAssertEqual(sm.idleTimeoutFired(generation: gen4), .none)

        // Output device change during .warmIdle tears down immediately; sleep tears down non-idle
        XCTAssertEqual(sm.stopImmediately(), .teardownImmediately)
        guard case .startColdPriming(let gen5, _) = sm.requestDuck(targetGain: 0.25) else {
            return XCTFail("Expected cold priming")
        }
        _ = sm.primingTimeoutFired(generation: gen5)
        _ = sm.requestRelease(warmIdleTTLSeconds: 60.0)
        XCTAssertEqual(sm.defaultOutputDeviceChanged(newDeviceID: 99, boundDeviceID: 20), .teardownImmediately)
        XCTAssertEqual(sm.systemWillSleep(), .none)

        guard case .startColdPriming(let gen6, _) = sm.requestDuck(targetGain: 0.25) else {
            return XCTFail("Expected cold priming")
        }
        _ = sm.primingTimeoutFired(generation: gen6)
        XCTAssertEqual(sm.systemWillSleep(), .teardownImmediately)
        XCTAssertEqual(sm.state, .idle)
    }

    @MainActor
    func testSystemAudioDuckingCoordinatorReleasesWarmStandbyOnlyWhenAllTogglesOff() {
        let spy = SpySystemAudioDuckingController()
        let coordinator = SystemAudioDuckingCoordinator(
            controller: spy,
            duckDuringDictation: true,
            duckDuringReading: true,
            duckLevel: 0.25,
            isPermissionAllowed: { true }
        )

        // Turning off only one toggle while idle must NOT tear down warm standby
        coordinator.updatePreferences(duckDuringDictation: false)
        XCTAssertFalse(spy.events.contains(.stopImmediately))

        // Turning off the remaining toggle while idle calls stopImmediately() to release warm standby
        coordinator.updatePreferences(duckDuringReading: false)
        XCTAssertEqual(spy.events.last, .stopImmediately)
    }

    func testShouldStartReferenceSystemAudioTapSkipsBluetoothWithoutAEC() {
        XCTAssertFalse(
            VoiceProcessingAudioCapture.shouldStartReferenceSystemAudioTap(
                systemTapAuthorized: false,
                captureSystemAudioForFlagging: true,
                hasSystemOutputSink: true,
                shouldRunAEC: true,
                outputTransport: .builtIn
            )
        )
        XCTAssertFalse(
            VoiceProcessingAudioCapture.shouldStartReferenceSystemAudioTap(
                systemTapAuthorized: true,
                captureSystemAudioForFlagging: true,
                hasSystemOutputSink: true,
                shouldRunAEC: false,
                outputTransport: .bluetooth
            )
        )
        XCTAssertFalse(
            VoiceProcessingAudioCapture.shouldStartReferenceSystemAudioTap(
                systemTapAuthorized: true,
                captureSystemAudioForFlagging: true,
                hasSystemOutputSink: true,
                shouldRunAEC: false,
                outputTransport: .bluetoothLE
            )
        )
        XCTAssertTrue(
            VoiceProcessingAudioCapture.shouldStartReferenceSystemAudioTap(
                systemTapAuthorized: true,
                captureSystemAudioForFlagging: true,
                hasSystemOutputSink: true,
                shouldRunAEC: false,
                outputTransport: .builtIn
            )
        )
        XCTAssertFalse(
            VoiceProcessingAudioCapture.shouldStartReferenceSystemAudioTap(
                systemTapAuthorized: true,
                captureSystemAudioForFlagging: false,
                hasSystemOutputSink: true,
                shouldRunAEC: false,
                outputTransport: .builtIn
            )
        )
        XCTAssertTrue(
            VoiceProcessingAudioCapture.shouldStartReferenceSystemAudioTap(
                systemTapAuthorized: true,
                captureSystemAudioForFlagging: false,
                hasSystemOutputSink: false,
                shouldRunAEC: true,
                outputTransport: .builtIn
            )
        )
    }
}

private final class SpySystemAudioDuckingController: SystemAudioDuckingControlling, @unchecked Sendable {
    enum Event: Equatable, Sendable {
        case setDucking(active: Bool, targetGain: Float)
        case updateTargetGain(Float)
        case stopImmediately
    }
    private let lock = NSLock()
    private var _events: [Event] = []
    var events: [Event] {
        lock.lock()
        defer { lock.unlock() }
        return _events
    }
    func setDucking(active: Bool, targetGain: Float) {
        lock.lock()
        _events.append(.setDucking(active: active, targetGain: targetGain))
        lock.unlock()
    }
    func updateTargetGain(_ targetGain: Float) {
        lock.lock()
        _events.append(.updateTargetGain(targetGain))
        lock.unlock()
    }
    func stopImmediately() {
        lock.lock()
        _events.append(.stopImmediately)
        lock.unlock()
    }
}

private struct NoopDuckTestBackend: StochasticModelBackend {
    let backendName = "NoopDuckTest"
    func checkHealth() async -> StochasticBackendStatus {
        StochasticBackendStatus(backendName: backendName, isAvailable: false, detail: "noop")
    }
    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        throw StochasticBackendError.invalidResponse("noop")
    }
}

private actor NoopDuckTestSpeechInput: SpeechInputBackend {
    nonisolated let backendName = "NoopDuckSTT"
    func startListening(onEvent: @escaping @Sendable (SpeechInputEvent) -> Void) async throws {}
    func stopListening() async {}
    func cancel() async {}
}

private actor MockDuckTestSpeechOutput: SpeechOutputBackend {
    nonisolated let backendName = "MockDuckTTS"
    private(set) var isSpeaking: Bool = false
    func speak(_ text: String, rate: Float?) async { isSpeaking = true }
    func stopImmediately() async { isSpeaking = false }
}

private struct EmptyDuckTestSelectionCapture: SelectedTextCaptureProvider {
    func captureSelectedText() async -> SelectedTextCaptureResult {
        .empty(appName: "Safari")
    }
    func captureSelectedText(allowPasteboardFallback: Bool) async -> SelectedTextCaptureResult {
        .empty(appName: "Safari")
    }
}

@MainActor
private final class NoopDuckTestSelectionObserver: SelectionChangeObserver {
    func startObserving(onSelectionChange: @escaping @MainActor @Sendable (SelectionChangeEvent) -> Void) {}
    func stopObserving() {}
}

private final class MockDualPathAECKernel: DualPathAECKernel, @unchecked Sendable {
    let isAvailable: Bool
    private let lock = NSLock()
    var processCalls = 0
    var resetCalls = 0

    init(isAvailable: Bool = true) {
        self.isAvailable = isAvailable
    }

    func reset() {
        lock.lock()
        resetCalls += 1
        lock.unlock()
    }

    func process64Aligned(mic: [Float], farend: [Float]) -> DualPathAECBlockOutput {
        lock.lock()
        processCalls += 1
        lock.unlock()
        // Linear output attenuates slightly to stay distinguishable from raw mic; full suppresses aggressively.
        let linear = mic.enumerated().map { idx, m in
            let r = idx < farend.count ? farend[idx] : 0.0
            return m - r * 0.5
        }
        let full = mic.map { $0 * 0.1 }
        return DualPathAECBlockOutput(linearSamples: linear, fullSamples: full, erleDB: 12.0, delayMs: 24)
    }
}

private final class LockedBoolBox: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: Bool
    init(_ initial: Bool) { self.stored = initial }
    var value: Bool {
        get { lock.lock(); defer { lock.unlock() }; return stored }
        set { lock.lock(); stored = newValue; lock.unlock() }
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
