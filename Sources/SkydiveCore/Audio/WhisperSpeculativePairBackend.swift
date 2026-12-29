import AVFAudio
import Foundation

/// Configuration for the default speculative-decoding Whisper pair (`large_v2_spec_hangover`):
/// - `drafter`: Whisper Large v3 Turbo V2 (4-layer decoder, fast split encoder)
/// - `verifier`: Whisper Large v3 Full V2 (32-layer lossless `verify(T=verify_t)` decoder)
///
/// During `.continuousVAD` hangover (`>= 0.25s` silence), BOTH Turbo (`preEncode` + `decode`)
/// and Large-v3 (`preEncode`) run concurrently off the mic thread so post-hangover completion only
/// needs parallel lossless `verify(...)` passes (~367 ms or faster with `T=16` / GPU encoder).
public struct WhisperSpeculativePairConfiguration: Sendable, Equatable {
    public let drafter: WhisperCoreMLANEConfiguration
    public let verifier: WhisperCoreMLANEConfiguration
    public let minHangoverSilenceSeconds: Double
    public let minHangoverSpeechSeconds: Double

    public init(
        drafter: WhisperCoreMLANEConfiguration,
        verifier: WhisperCoreMLANEConfiguration,
        minHangoverSilenceSeconds: Double = 0.15,
        minHangoverSpeechSeconds: Double = 0.35
    ) {
        self.drafter = drafter
        self.verifier = verifier
        self.minHangoverSilenceSeconds = minHangoverSilenceSeconds
        self.minHangoverSpeechSeconds = minHangoverSpeechSeconds
    }

    public var computePreference: WhisperComputePreference {
        verifier.computePreference
    }

    public var hasRequiredArtifacts: Bool {
        drafter.hasV2ComputeBoundArtifacts && verifier.hasV2ComputeBoundArtifacts
    }

    public var displayName: String {
        "Whisper Large v3 + Turbo Spec V2 (\(computePreference.displayTag) · 99 langs)"
    }

    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment,
        defaultComputePreference: WhisperComputePreference = .pureANE,
        memoryMode: SkydiveMemoryBudgetMode = .fullPerformance,
        lowMemoryPlan: LowMemoryAllocationPlan? = nil
    ) -> WhisperSpeculativePairConfiguration? {
        let rawEngine = env["SKYDIVE_STT_ENGINE"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        let explicitSpecRequest = rawEngine == "whisper_spec"
            || rawEngine == "whisper_large_v2_spec"
            || rawEngine == "whisper_spec_pair"
            || rawEngine == "large_v2_spec_hangover"
        if memoryMode.isLowMemory && !explicitSpecRequest {
            let effectivePlan = lowMemoryPlan ?? LowMemoryAllocationPlan.resolve(for: .defaultDirectDictation)
            guard effectivePlan.sttSelection == .speculativePair else {
                return nil
            }
        }
        if rawEngine == "apple" || rawEngine == "speechanalyzer"
            || rawEngine.hasPrefix("qwen3")
            || rawEngine == "whisper_turbo_ane"
            || rawEngine == "whisper_large_v3_turbo_ane"
            || rawEngine == "whisper_ane"
            || rawEngine == "whisper_large_v3_ane"
            || rawEngine == "whisper_v3_ane"
            || rawEngine == "whisper_large"
        {
            return nil
        }
        // Explicit single-directory override pins a single model rather than a pair.
        if let explicitDir = env["SKYDIVE_WHISPER_ANE_DIR"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !explicitDir.isEmpty
        {
            return nil
        }

        let language = {
            if let raw = env["SKYDIVE_STT_LANGUAGE"]?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty {
                return raw
            }
            return "auto"
        }()
        let computePref = WhisperComputePreference.resolve(
            environment: env,
            defaultPreference: defaultComputePreference
        )
        let turboResolved = SkydiveArtifactPaths.resolveModelArtifactWithSource(
            modelRelativeSubpath: "whisper-large-v3-turbo-ane",
            legacyRelativePath: WhisperCoreMLANEVariant.largeV3Turbo.defaultRelativeDirectory,
            environment: env
        )
        let largeResolved = SkydiveArtifactPaths.resolveModelArtifactWithSource(
            modelRelativeSubpath: "whisper-large-v3-ane",
            legacyRelativePath: WhisperCoreMLANEVariant.largeV3.defaultRelativeDirectory,
            environment: env
        )
        guard turboResolved.source != .missing, largeResolved.source != .missing else {
            return nil
        }
        let drafter = WhisperCoreMLANEConfiguration(
            variant: .largeV3Turbo,
            modelDirectory: turboResolved.path,
            language: language,
            maxPromptTokens: 60,
            computePreference: computePref,
            allowLegacyV1: false
        )
        let verifier = WhisperCoreMLANEConfiguration(
            variant: .largeV3,
            modelDirectory: largeResolved.path,
            language: language,
            maxPromptTokens: 60,
            computePreference: computePref,
            allowLegacyV1: false
        )
        let pair = WhisperSpeculativePairConfiguration(drafter: drafter, verifier: verifier)
        return pair.hasRequiredArtifacts ? pair : nil
    }
}

private struct SpeculativeHangoverResult: Sendable {
    let sampleCount: Int
    let largePreEncoded: PreEncodedWhisperChunk?
    let draftTokens: [Int]
    let preEncodeMs: Double
    let draftMs: Double
}

private struct PendingSpeculativeUtterance: Sendable {
    let epoch: UInt64
    let samples: [Float]
    let hangoverTask: Task<SpeculativeHangoverResult, Never>?
    let maxTrailingRMS: Float
    let trailingSafeForPreEncode: Bool
    let completionReason: HysteresisVAD.CompletionReason
    let enqueuedAtUptime: CFAbsoluteTime
    let hangoverDurationMs: Double
    let vadFrames: Int
    let vadAvgFrameMs: Double
    let vadMaxFrameMs: Double
    let handler: @Sendable (SpeechInputEvent) -> Void
}

/// Default live `SpeechInputBackend` implementing `large_v2_spec_hangover`:
/// parallel Turbo V2 draft + Large-v3 V2 pre-encode during the 750 ms VAD hangover,
/// finalized by lossless Large-v3 V2 `verify(T=verify_t)`.
public actor WhisperSpeculativePairBackend: OfflineCapableSpeechInputBackend {
    public nonisolated let backendName: String
    public nonisolated let configuration: WhisperSpeculativePairConfiguration
    public let drafter: WhisperCoreMLANEBackend
    public let verifier: WhisperCoreMLANEBackend

    public nonisolated var offlineModelID: String { WhisperCoreMLANEVariant.largeV3.rawValue }
    public nonisolated var offlineModelFamily: String { "whisper" }
    public nonisolated var offlineDisplayName: String { backendName }
    public nonisolated var isOfflineTranscriptionAvailable: Bool { configuration.hasRequiredArtifacts }

    private let captureBuffer: LosslessAudioCaptureRingBuffer
    private let frameSink: WhisperAudioFrameSink
    private var voiceCapture: VoiceProcessingAudioCapture?
    private var reusableCapture: VoiceProcessingAudioCapture?
    private var activeCaptureMode: SpeechCaptureMode = .continuousVAD
    private var activeEventHandler: (@Sendable (SpeechInputEvent) -> Void)?
    private var sessionEpoch: UInt64 = 0
    private var vad = HysteresisVAD.makeLiveDictationVAD(maxUtteranceSeconds: 28.0)
    private var manualRecorder = ManualUtteranceRecorder(silencePeakFloor: 0.0015, maxDurationSeconds: 60.0)
    private var lastSpeechActive = false
    private var sessionIngestedSamples: Int = 0
    private var sessionPeakRMS: Float = 0
    private var sessionRejectedSegments: Int = 0

    private var activeInitialContextPrompt: String?
    private var activeKeyTerms: [String] = []
    private var speculativeHangoverTask: Task<SpeculativeHangoverResult, Never>?
    private var speculativeHangoverEpoch: UInt64 = 0
    private var isWarmedUp: Bool = false
    private var isDrafterSuspended: Bool = false
    private var audioConsumerTask: Task<Void, Never>?
    private var transcriptionContinuation: AsyncStream<PendingSpeculativeUtterance>.Continuation?
    private var transcriptionWorkerTask: Task<Void, Never>?
    private var utterancePerfQueue: [STTUtterancePerfSnapshot] = []

    public init(configuration: WhisperSpeculativePairConfiguration) {
        self.configuration = configuration
        self.drafter = WhisperCoreMLANEBackend(configuration: configuration.drafter)
        self.verifier = WhisperCoreMLANEBackend(configuration: configuration.verifier)
        self.backendName = configuration.displayName
        let ring = LosslessAudioCaptureRingBuffer(maxDurationSeconds: 60.0, maxQueuedUtterances: 8)
        self.captureBuffer = ring
        self.frameSink = WhisperAudioFrameSink(captureBuffer: ring)
    }

    internal init(
        configuration: WhisperSpeculativePairConfiguration,
        drafter: WhisperCoreMLANEBackend,
        verifier: WhisperCoreMLANEBackend
    ) {
        self.configuration = configuration
        self.drafter = drafter
        self.verifier = verifier
        self.backendName = configuration.displayName
        let ring = LosslessAudioCaptureRingBuffer(maxDurationSeconds: 60.0, maxQueuedUtterances: 8)
        self.captureBuffer = ring
        self.frameSink = WhisperAudioFrameSink(captureBuffer: ring)
    }

    public static func checkStaticStatus(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        defaultComputePreference: WhisperComputePreference = .pureANE,
        memoryMode: SkydiveMemoryBudgetMode = .fullPerformance,
        lowMemoryPlan: LowMemoryAllocationPlan? = nil
    ) -> SpeechBackendStatus? {
        guard let pair = WhisperSpeculativePairConfiguration.fromEnvironment(
            environment,
            defaultComputePreference: defaultComputePreference,
            memoryMode: memoryMode,
            lowMemoryPlan: lowMemoryPlan
        ) else {
            return nil
        }
        return SpeechBackendStatus(
            name: pair.displayName,
            isAvailable: true,
            isLocal: true,
            detail: "Turbo V2 draft + Large-v3 V2 lossless verify + parallel VAD-hangover pre-encode (\(pair.computePreference.displayTag), lang=\(pair.verifier.language))"
        )
    }

    public func lastCapturedWAVData() async -> Data? {
        captureBuffer.latestCapturedWAVData()
    }

    public func consumeCapturedWAVData() async -> Data? {
        captureBuffer.consumeNextUtteranceWAV()
    }

    public func consumeLastUtterancePerfMetrics() async -> STTUtterancePerfSnapshot? {
        guard !utterancePerfQueue.isEmpty else { return nil }
        return utterancePerfQueue.removeFirst()
    }

    private func kickOffWarmUpIfNeeded() {
        let d = drafter
        let v = verifier
        let shouldWarmDrafter = !isDrafterSuspended
        if !isWarmedUp {
            Task.detached(priority: .userInitiated) {
                async let vw: Void = { try? await v.warmUp() }()
                if shouldWarmDrafter {
                    async let dw: Void = { try? await d.warmUp() }()
                    _ = await (dw, vw)
                } else {
                    _ = await vw
                }
            }
            isWarmedUp = true
        } else if shouldWarmDrafter {
            Task.detached(priority: .utility) {
                try? await d.warmUp()
            }
        }
    }

    public func prewarm() async {
        let capture = reusableCapture ?? VoiceProcessingAudioCapture()
        reusableCapture = capture
        async let audioPrime: Void = Task.detached(priority: .utility) {
            capture.prewarm(outputFormat: VoiceProcessingAudioCapture.targetFormat)
        }.value
        let d = drafter
        let v = verifier
        isDrafterSuspended = false
        async let drafterWarm: Void = { try? await d.warmUp() }()
        async let verifierWarm: Void = { try? await v.warmUp() }()
        _ = await (audioPrime, drafterWarm, verifierWarm)
        isWarmedUp = true
    }

    public func unloadModels() async {
        speculativeHangoverTask?.cancel()
        speculativeHangoverTask = nil
        isWarmedUp = false
        isDrafterSuspended = false
        await drafter.unloadModels()
        await verifier.unloadModels()
    }

    public func suspendDrafterForLowMemoryLLM() async {
        speculativeHangoverTask?.cancel()
        speculativeHangoverTask = nil
        isDrafterSuspended = true
        await drafter.unloadModels()
    }

    public func resumeDrafterAfterLowMemoryLLM() async {
        isDrafterSuspended = false
        let d = drafter
        Task.detached(priority: .utility) {
            try? await d.warmUp()
        }
    }

    public func refreshAudioStandby() async {
        let capture = reusableCapture ?? VoiceProcessingAudioCapture()
        reusableCapture = capture
        await Task.detached(priority: .utility) {
            capture.refreshStandbyCapture(outputFormat: VoiceProcessingAudioCapture.targetFormat)
        }.value
    }

    public func discardBufferedVoice() async {
        sessionEpoch &+= 1
        let newEpoch = sessionEpoch
        utterancePerfQueue.removeAll()
        vad.resetUtterancePreservingNoiseFloor()
        manualRecorder.reset()
        sessionIngestedSamples = 0
        sessionPeakRMS = 0
        sessionRejectedSegments = 0
        utterancePerfQueue.removeAll()
        if lastSpeechActive {
            lastSpeechActive = false
            activeEventHandler?(.vadSpeechDetected(false))
        }

        audioConsumerTask?.cancel()
        audioConsumerTask = nil
        speculativeHangoverTask?.cancel()
        speculativeHangoverTask = nil
        transcriptionContinuation?.finish()
        transcriptionContinuation = nil
        transcriptionWorkerTask?.cancel()
        transcriptionWorkerTask = nil

        guard voiceCapture != nil, let handler = activeEventHandler else {
            frameSink.replace(epoch: newEpoch, continuation: nil, resetCaptureBuffer: true)
            return
        }

        let (audioStream, audioCont) = AsyncStream.makeStream(of: (epoch: UInt64, samples: [Float]).self)
        frameSink.replace(epoch: newEpoch, continuation: audioCont, resetCaptureBuffer: true)
        startTranscriptionWorker(expectedEpoch: newEpoch)
        audioConsumerTask = Task { [weak self] in
            for await item in audioStream {
                guard let self else { break }
                await self.ingestAudioSamples(item.samples, epoch: item.epoch, onEvent: handler)
            }
        }
    }

    public func resetTranscriptionForFocusChange() async {
        activeInitialContextPrompt = nil
        activeKeyTerms = []
        await drafter.updateInitialContextPrompt(nil, keyTerms: [])
        await verifier.updateInitialContextPrompt(nil, keyTerms: [])
        await discardBufferedVoice()
    }

    public func updateInitialContextPrompt(_ contextPrompt: String?, keyTerms: [String]) async {
        let trimmed = contextPrompt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        activeInitialContextPrompt = trimmed.isEmpty ? nil : trimmed
        activeKeyTerms = keyTerms
        await drafter.updateInitialContextPrompt(activeInitialContextPrompt, keyTerms: keyTerms)
        await verifier.updateInitialContextPrompt(activeInitialContextPrompt, keyTerms: keyTerms)
    }

    /// For offline WAV files without live hangover overlap, direct Large-v3 V2 decode is faster
    /// than serial Turbo draft + verify while maintaining the exact same lossless accuracy.
    public func transcribeOfflineWAV(url: URL, contextualVocabulary: [String]) async throws -> String {
        try await verifier.transcribeOfflineWAV(url: url, contextualVocabulary: contextualVocabulary)
    }

    public func startListening(
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        try await startListening(
            captureMode: .continuousVAD,
            requireEchoCancellation: false,
            onEvent: onEvent
        )
    }

    public func startListening(
        captureMode: SpeechCaptureMode,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        try await startListening(
            captureMode: captureMode,
            requireEchoCancellation: false,
            onEvent: onEvent
        )
    }

    public func startListening(
        captureMode: SpeechCaptureMode,
        requireEchoCancellation: Bool,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        guard configuration.hasRequiredArtifacts else {
            throw SpeechInputError.recognizerUnavailable(
                "Whisper V2 speculative pair bundles missing (\(configuration.drafter.modelDirectory), \(configuration.verifier.modelDirectory))"
            )
        }

        await stopListening(discardPending: true)
        sessionEpoch &+= 1
        let startEpoch = sessionEpoch
        activeCaptureMode = captureMode
        activeEventHandler = onEvent
        isDrafterSuspended = false
        vad.reset()
        manualRecorder.reset()
        lastSpeechActive = false
        sessionIngestedSamples = 0
        sessionPeakRMS = 0
        sessionRejectedSegments = 0
        utterancePerfQueue.removeAll()

        kickOffWarmUpIfNeeded()

        let (audioStream, audioCont) = AsyncStream.makeStream(of: (epoch: UInt64, samples: [Float]).self)
        frameSink.replace(epoch: startEpoch, continuation: audioCont, resetCaptureBuffer: true)
        startTranscriptionWorker(expectedEpoch: startEpoch)

        audioConsumerTask = Task { [weak self] in
            for await item in audioStream {
                guard let self else { break }
                await self.ingestAudioSamples(item.samples, epoch: item.epoch, onEvent: onEvent)
            }
        }

        let capture = reusableCapture ?? VoiceProcessingAudioCapture()
        reusableCapture = capture
        let sink = self.frameSink
        do {
            try capture.startBuffers(
                outputFormat: VoiceProcessingAudioCapture.targetFormat,
                requireEchoCancellation: requireEchoCancellation,
                onCaptureError: { errMsg in
                    onEvent(.error(errMsg))
                }
            ) { buffer in
                sink.appendAndYield(buffer: buffer)
            }
            voiceCapture = capture
        } catch {
            frameSink.replace(epoch: startEpoch, continuation: nil, resetCaptureBuffer: true)
            audioConsumerTask?.cancel()
            audioConsumerTask = nil
            speculativeHangoverTask?.cancel()
            speculativeHangoverTask = nil
            transcriptionContinuation?.finish()
            transcriptionContinuation = nil
            transcriptionWorkerTask?.cancel()
            transcriptionWorkerTask = nil
            activeEventHandler = nil
            throw error
        }
    }

    public func stopListening() async {
        await stopListening(discardPending: false)
    }

    public func stopListening(discardPending: Bool) async {
        let stopEpoch = sessionEpoch
        if discardPending {
            sessionEpoch &+= 1
        }

        voiceCapture?.stop()
        voiceCapture = nil
        frameSink.replace(epoch: sessionEpoch, continuation: nil, resetCaptureBuffer: discardPending)

        if discardPending {
            if sessionIngestedSamples > 0 {
                SkydiveRuntimeLogger.shared.info(
                    "stt.whisper_spec",
                    String(
                        format: "mic_stats frames=%d dur=%.2fs peakRMS=%.4f floor=%.4f onset=%.4f release=%.4f vadActive=%@ rejected=%d",
                        sessionIngestedSamples,
                        Double(sessionIngestedSamples) / VoiceProcessingAudioCapture.targetSampleRate,
                        sessionPeakRMS,
                        vad.currentNoiseFloorEstimate,
                        vad.currentEffectiveOnsetThreshold,
                        vad.currentEffectiveReleaseThreshold,
                        vad.isCurrentlySpeaking ? "true" : "false",
                        sessionRejectedSegments
                    )
                )
            }
            audioConsumerTask?.cancel()
            audioConsumerTask = nil
            speculativeHangoverTask?.cancel()
            speculativeHangoverTask = nil
            transcriptionContinuation?.finish()
            transcriptionContinuation = nil
            transcriptionWorkerTask?.cancel()
            transcriptionWorkerTask = nil
            vad.reset()
            manualRecorder.reset()
            lastSpeechActive = false
            sessionIngestedSamples = 0
            sessionPeakRMS = 0
            sessionRejectedSegments = 0
            activeEventHandler = nil
            return
        }

        if let consumer = audioConsumerTask {
            await consumer.value
            audioConsumerTask = nil
        }

        if let handler = activeEventHandler {
            let finalSamples: [Float]?
            switch activeCaptureMode {
            case .manualToggle:
                finalSamples = manualRecorder.flush()
            case .continuousVAD:
                finalSamples = vad.flush()
            }
            if let utterance = finalSamples, !utterance.isEmpty {
                let pendingSpec = (speculativeHangoverEpoch == stopEpoch) ? speculativeHangoverTask : nil
                speculativeHangoverTask = nil
                let reason: HysteresisVAD.CompletionReason = (activeCaptureMode == .continuousVAD)
                    ? vad.lastCompletionReason
                    : .flushed
                let vadStats = vad.consumeNeuralVADTimingStats()
                enqueueTranscription(
                    PendingSpeculativeUtterance(
                        epoch: stopEpoch,
                        samples: utterance,
                        hangoverTask: pendingSpec,
                        maxTrailingRMS: vad.lastPreEncodeMaxTrailingRMS,
                        trailingSafeForPreEncode: false,
                        completionReason: reason,
                        enqueuedAtUptime: CFAbsoluteTimeGetCurrent(),
                        hangoverDurationMs: vad.lastUtteranceHangoverMs,
                        vadFrames: vadStats.frames,
                        vadAvgFrameMs: vadStats.avgMs,
                        vadMaxFrameMs: vadStats.maxMs,
                        handler: handler
                    )
                )
            }
        }

        transcriptionContinuation?.finish()
        transcriptionContinuation = nil
        if let worker = transcriptionWorkerTask {
            await worker.value
            transcriptionWorkerTask = nil
        }

        vad.reset()
        manualRecorder.reset()
        sessionIngestedSamples = 0
        sessionPeakRMS = 0
        sessionRejectedSegments = 0
        utterancePerfQueue.removeAll()
        if lastSpeechActive {
            lastSpeechActive = false
            activeEventHandler?(.vadSpeechDetected(false))
        }
        activeEventHandler = nil
    }

    private func currentDecodingOptions() -> WhisperDecodingOptions {
        let hasPrompt = !(activeInitialContextPrompt?.isEmpty ?? true)
        let hasTrieTerms = !activeKeyTerms.isEmpty
        if hasPrompt || hasTrieTerms {
            return WhisperDecodingOptions(
                trieBiasTerms: activeKeyTerms,
                initialPromptText: hasPrompt ? activeInitialContextPrompt : nil,
                enablePromptEchoGuard: true
            )
        }
        return .default
    }

    private func startTranscriptionWorker(expectedEpoch: UInt64) {
        transcriptionContinuation?.finish()
        transcriptionWorkerTask?.cancel()
        let (stream, cont) = AsyncStream.makeStream(of: PendingSpeculativeUtterance.self)
        transcriptionContinuation = cont
        transcriptionWorkerTask = Task { [weak self] in
            for await job in stream {
                guard !Task.isCancelled, let self else { break }
                guard await self.isCurrentEpoch(job.epoch, expected: expectedEpoch) else { continue }
                await self.processUtterance(job)
            }
        }
    }

    private func isCurrentEpoch(_ jobEpoch: UInt64, expected: UInt64) -> Bool {
        sessionEpoch == expected && jobEpoch == sessionEpoch
    }

    private func enqueueTranscription(_ job: PendingSpeculativeUtterance) {
        transcriptionContinuation?.yield(job)
    }

    // Internal test hooks matching `WhisperCoreMLANEBackend`.
    internal func debugIngestSyntheticAudio(
        samples: [Float],
        sampleRate: Double = VoiceProcessingAudioCapture.targetSampleRate,
        captureMode: SpeechCaptureMode,
        handler: @escaping @Sendable (SpeechInputEvent) -> Void
    ) {
        activeCaptureMode = captureMode
        activeEventHandler = handler
        captureBuffer.appendFloats(samples, sampleRate: sampleRate)
        ingestAudioSamples(samples, epoch: sessionEpoch, onEvent: handler)
    }

    internal func debugHasInFlightHangoverTask() -> Bool {
        speculativeHangoverTask != nil
    }

    internal func debugUsesNeuralVAD() -> Bool {
        vad.usesNeuralVAD
    }

    internal func debugProcessUtterance(
        samples: [Float],
        hangoverResult: (sampleCount: Int, largePreEncoded: PreEncodedWhisperChunk?, draftTokens: [Int])? = nil,
        maxTrailingRMS: Float = 0.004,
        completionReason: HysteresisVAD.CompletionReason = .hangover,
        handler: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async {
        let task: Task<SpeculativeHangoverResult, Never>? = hangoverResult.map { res in
            Task {
                SpeculativeHangoverResult(
                    sampleCount: res.sampleCount,
                    largePreEncoded: res.largePreEncoded,
                    draftTokens: res.draftTokens,
                    preEncodeMs: res.largePreEncoded.map { $0.melMs + $0.encoderMs } ?? 0.0,
                    draftMs: 0.0
                )
            }
        }
        await processUtterance(
            PendingSpeculativeUtterance(
                epoch: sessionEpoch,
                samples: samples,
                hangoverTask: task,
                maxTrailingRMS: maxTrailingRMS,
                trailingSafeForPreEncode: true,
                completionReason: completionReason,
                enqueuedAtUptime: CFAbsoluteTimeGetCurrent(),
                hangoverDurationMs: 0.0,
                vadFrames: 0,
                vadAvgFrameMs: 0.0,
                vadMaxFrameMs: 0.0,
                handler: handler
            )
        )
    }

    private func ingestAudioSamples(
        _ samples: [Float],
        epoch: UInt64,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) {
        guard epoch == sessionEpoch, !samples.isEmpty else { return }
        let sampleRate = VoiceProcessingAudioCapture.targetSampleRate
        sessionIngestedSamples += samples.count
        let chunkRMS = HysteresisVAD.computeRMS(samples)
        if chunkRMS > sessionPeakRMS {
            sessionPeakRMS = chunkRMS
        }

        switch activeCaptureMode {
        case .manualToggle:
            manualRecorder.append(monoSamples: samples, sampleRate: sampleRate)
            let isTalking = chunkRMS >= 0.004
            if isTalking != lastSpeechActive {
                lastSpeechActive = isTalking
                onEvent(.vadSpeechDetected(isTalking))
            }

        case .continuousVAD:
            let actions = vad.processFrames(monoSamples: samples, sampleRate: sampleRate)
            var didComplete = false
            for action in actions {
                switch action {
                case .none, .speechContinuing:
                    break
                case .speechStarted:
                    if !lastSpeechActive {
                        lastSpeechActive = true
                        onEvent(.vadSpeechDetected(true))
                    }
                case .utteranceComplete(let completed):
                    didComplete = true
                    let pendingSpec = (speculativeHangoverEpoch == epoch) ? speculativeHangoverTask : nil
                    speculativeHangoverTask = nil
                    let maxTailRMS = vad.lastPreEncodeMaxTrailingRMS
                    let trailingSafe = vad.lastUtteranceTrailingSafeForPreEncode
                    if lastSpeechActive {
                        lastSpeechActive = false
                        onEvent(.vadSpeechDetected(false))
                    }
                    let passesGate: Bool
                    if vad.usesNeuralVAD {
                        passesGate = AudioSignalProcessor.hasAudiblePeak(completed, minPeak: 0.001)
                    } else {
                        let speechGate = vad.sustainedSpeechGateThresholds
                        passesGate = AudioSignalProcessor.hasSustainedSpeech(
                            completed,
                            sampleRate: sampleRate,
                            minActiveSeconds: 0.10,
                            frameRMSFloor: speechGate.frameRMSFloor,
                            minPeak: speechGate.minPeak
                        )
                    }
                    guard passesGate else {
                        pendingSpec?.cancel()
                        sessionRejectedSegments += 1
                        let durSec = Double(completed.count) / sampleRate
                        let segRMS = HysteresisVAD.computeRMS(completed)
                        if !vad.usesNeuralVAD {
                            vad.observeNonSpeechSegment(samples: completed, sampleRate: sampleRate)
                        }
                        SkydiveRuntimeLogger.shared.info(
                            "stt.whisper_spec",
                            String(
                                format: "vad_rejected vad=%@ dur=%.2fs rms=%.4f floor=%.4f onset=%.4f release=%.4f",
                                vad.usesNeuralVAD ? "silero" : "energy",
                                durSec,
                                segRMS,
                                vad.currentNoiseFloorEstimate,
                                vad.currentEffectiveOnsetThreshold,
                                vad.currentEffectiveReleaseThreshold
                            )
                        )
                        continue
                    }
                    _ = captureBuffer.snapshotLiveMonoFloatSamples(clearLiveBuffer: true)
                    let vadStats = vad.consumeNeuralVADTimingStats()
                    enqueueTranscription(
                        PendingSpeculativeUtterance(
                            epoch: epoch,
                            samples: completed,
                            hangoverTask: pendingSpec,
                            maxTrailingRMS: maxTailRMS,
                            trailingSafeForPreEncode: trailingSafe,
                            completionReason: vad.lastCompletionReason,
                            enqueuedAtUptime: CFAbsoluteTimeGetCurrent(),
                            hangoverDurationMs: vad.lastUtteranceHangoverMs,
                            vadFrames: vadStats.frames,
                            vadAvgFrameMs: vadStats.avgMs,
                            vadMaxFrameMs: vadStats.maxMs,
                            handler: onEvent
                        )
                    )
                }
            }
            if !didComplete {
                if vad.currentSilenceDuration == 0 {
                    speculativeHangoverTask?.cancel()
                    speculativeHangoverTask = nil
                } else if speculativeHangoverTask == nil,
                          let candidate = vad.takePreEncodeCandidateIfReady(
                            minSilenceSeconds: configuration.minHangoverSilenceSeconds,
                            minSpeechSeconds: configuration.minHangoverSpeechSeconds
                          ),
                          candidate.count <= 480_000
                {
                    let opts = currentDecodingOptions()
                    let d = drafter
                    let v = verifier
                    let sampleCount = candidate.count
                    let isGPU = configuration.computePreference.isGPUAccelerated
                    let shouldDraftInHangover = (!isDrafterSuspended && sampleCount >= 24_000)
                    speculativeHangoverEpoch = epoch
                    speculativeHangoverTask = Task.detached(priority: .userInitiated) {
                        if !shouldDraftInHangover {
                            let tPre0 = CFAbsoluteTimeGetCurrent()
                            let preRes = try? await v.preEncode(samples: candidate)
                            let preMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tPre0) * 1000.0)
                            return SpeculativeHangoverResult(
                                sampleCount: sampleCount,
                                largePreEncoded: preRes,
                                draftTokens: [],
                                preEncodeMs: preMs,
                                draftMs: 0.0
                            )
                        }
                        if isGPU {
                            async let largePreTimed: (PreEncodedWhisperChunk?, Double) = {
                                let t0 = CFAbsoluteTimeGetCurrent()
                                let pre = try? await v.preEncode(samples: candidate)
                                return (pre, max(0.0, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0))
                            }()
                            async let turboDraftTimed: (WhisperANETranscriptionResult?, Double) = {
                                let t0 = CFAbsoluteTimeGetCurrent()
                                let dr = try? await d.transcribe(samples: candidate, decodingOptions: opts)
                                return (dr, max(0.0, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0))
                            }()
                            let ((preRes, preMs), (draftRes, draftMs)) = await (largePreTimed, turboDraftTimed)
                            return SpeculativeHangoverResult(
                                sampleCount: sampleCount,
                                largePreEncoded: preRes,
                                draftTokens: draftRes?.generatedTokenIDs ?? [],
                                preEncodeMs: preMs,
                                draftMs: draftMs
                            )
                        }
                        // Pure ANE shares a single hardware engine; serialize pre-encode then draft
                        // to avoid context-switch contention spilling past the VAD hangover window.
                        let tPre0 = CFAbsoluteTimeGetCurrent()
                        let preRes = try? await v.preEncode(samples: candidate)
                        let preMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tPre0) * 1000.0)
                        if Task.isCancelled {
                            return SpeculativeHangoverResult(
                                sampleCount: sampleCount,
                                largePreEncoded: preRes,
                                draftTokens: [],
                                preEncodeMs: preMs,
                                draftMs: 0.0
                            )
                        }
                        let tDraft0 = CFAbsoluteTimeGetCurrent()
                        let draftRes = try? await d.transcribe(samples: candidate, decodingOptions: opts)
                        let draftMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tDraft0) * 1000.0)
                        return SpeculativeHangoverResult(
                            sampleCount: sampleCount,
                            largePreEncoded: preRes,
                            draftTokens: draftRes?.generatedTokenIDs ?? [],
                            preEncodeMs: preMs,
                            draftMs: draftMs
                        )
                    }
                }
            }
        }
    }

    private func processUtterance(_ job: PendingSpeculativeUtterance) async {
        let workStart = CFAbsoluteTimeGetCurrent()
        let queueWaitMs = max(0.0, (workStart - job.enqueuedAtUptime) * 1000.0)
        do {
            let liveOptions = currentDecodingOptions()
            var usablePreEncoded: PreEncodedWhisperChunk?
            var usableDraftTokens: [Int] = []
            var waitSpecMs = 0.0
            var hangoverPreEncodeMs = 0.0
            var hangoverDraftMs = 0.0
            var preEncodeMissReason = "none"
            if let specTask = job.hangoverTask {
                let waitStart = CFAbsoluteTimeGetCurrent()
                let res = await specTask.value
                waitSpecMs = max(0.0, (CFAbsoluteTimeGetCurrent() - waitStart) * 1000.0)
                hangoverPreEncodeMs = res.preEncodeMs
                hangoverDraftMs = res.draftMs
                let tailOK: Bool
                if vad.usesNeuralVAD {
                    tailOK = job.trailingSafeForPreEncode
                } else {
                    tailOK = job.trailingSafeForPreEncode
                        && WhisperSpeculativeVerifier.isTrailingAudioPureSilence(
                            fullSamples: job.samples,
                            preEncodedSampleCount: res.sampleCount,
                            maxTrailingRMS: job.maxTrailingRMS
                        )
                }
                if !tailOK {
                    preEncodeMissReason = "tail_not_silent"
                } else if res.largePreEncoded == nil {
                    preEncodeMissReason = "empty_result"
                } else {
                    usablePreEncoded = res.largePreEncoded
                    usableDraftTokens = res.draftTokens
                }
            } else if job.samples.count > 480_000 {
                preEncodeMissReason = "too_long"
            } else {
                preEncodeMissReason = "no_hangover_task"
            }

            var fallbackPreEncodeMs = 0.0
            var fallbackDraftMs = 0.0
            if !isDrafterSuspended && usableDraftTokens.isEmpty && job.samples.count >= 24_000 && job.samples.count <= 480_000 {
                let d = drafter
                let v = verifier
                let samples = job.samples
                let needPre = (usablePreEncoded == nil)
                if configuration.computePreference.isGPUAccelerated {
                    async let fallbackPreTimed: (PreEncodedWhisperChunk?, Double) = {
                        guard needPre else { return (nil, 0.0) }
                        let t0 = CFAbsoluteTimeGetCurrent()
                        let pre = try? await v.preEncode(samples: samples)
                        return (pre, max(0.0, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0))
                    }()
                    async let fallbackDraftTimed: (WhisperANETranscriptionResult?, Double) = {
                        let t0 = CFAbsoluteTimeGetCurrent()
                        let dr = try? await d.transcribe(samples: samples, decodingOptions: liveOptions)
                        return (dr, max(0.0, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0))
                    }()
                    let ((preRes, fbPreMs), (draftRes, fbDraftMs)) = await (fallbackPreTimed, fallbackDraftTimed)
                    fallbackPreEncodeMs = fbPreMs
                    fallbackDraftMs = fbDraftMs
                    if usablePreEncoded == nil {
                        usablePreEncoded = preRes
                    }
                    usableDraftTokens = draftRes?.generatedTokenIDs ?? []
                } else {
                    if needPre {
                        let t0 = CFAbsoluteTimeGetCurrent()
                        usablePreEncoded = try? await v.preEncode(samples: samples)
                        fallbackPreEncodeMs = max(0.0, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
                    }
                    let tDraft0 = CFAbsoluteTimeGetCurrent()
                    let draftRes = try? await d.transcribe(samples: samples, decodingOptions: liveOptions)
                    fallbackDraftMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tDraft0) * 1000.0)
                    usableDraftTokens = draftRes?.generatedTokenIDs ?? []
                }
            }

            let result = try await verifier.transcribeWithHints(
                samples: job.samples,
                decodingOptions: liveOptions,
                preEncoded: usablePreEncoded,
                draftSpeechTokens: usableDraftTokens
            )
            guard !Task.isCancelled, job.epoch == sessionEpoch else {
                return
            }
            let nowUptime = CFAbsoluteTimeGetCurrent()
            let sttWallMs = max(0.0, (nowUptime - job.enqueuedAtUptime) * 1000.0)
            let preEncodeHit = usablePreEncoded != nil
            let effectiveMissReason = preEncodeHit ? "none" : preEncodeMissReason
            let verifyCalls = result.speculativeStats?.verifyCalls ?? 0
            let draftToks = result.speculativeStats?.totalDraftTokens ?? usableDraftTokens.count
            let acceptedDraftToks = result.speculativeStats?.acceptedDraftTokens ?? 0
            let acceptanceRate = result.speculativeStats?.acceptanceRate ?? 0.0
            let usedSpecVerify = result.speculativeStats?.usedSpeculativeVerify ?? false
            let genToks = result.generatedTokenCount
            let decodeLoopMs = result.decodeLoopMs > 0 ? result.decodeLoopMs : result.decodeMs
            let msPerToken = genToks > 0 ? (decodeLoopMs / Double(genToks)) : 0.0
            let msPerVerifyCall = verifyCalls > 0 ? (decodeLoopMs / Double(verifyCalls)) : 0.0
            let encTotalMs = (result.encoderCoreMs + result.crossKVMs) > 0
                ? (result.encoderCoreMs + result.crossKVMs)
                : (result.usedPreEncode ? result.preEncodeEncoderMs : result.encoderMs)
            let encReadMB = result.encoderWeightsMB + result.crossKVActivationMB
            let decReadMB = result.decoderWeightsMB + result.crossKVActivationMB
            let encBWGBs = (encTotalMs > 0 && encReadMB > 0) ? (encReadMB / encTotalMs) : 0.0
            let decCalls = usedSpecVerify ? max(1, verifyCalls) : max(1, genToks)
            let decBWGBs = (decodeLoopMs > 0 && decReadMB > 0) ? ((decReadMB * Double(decCalls)) / decodeLoopMs) : 0.0
            let audioRTFx = (sttWallMs > 0 && result.audioDurationSeconds > 0) ? (result.audioDurationSeconds / (sttWallMs / 1000.0)) : 0.0
            let decTokS = (decodeLoopMs > 0 && genToks > 0) ? (Double(genToks) / (decodeLoopMs / 1000.0)) : 0.0
            let perfSnapshot = STTUtterancePerfSnapshot(
                engine: "whisper_spec",
                variant: configuration.verifier.variant.rawValue,
                computeMode: configuration.computePreference.rawValue,
                vadMode: vad.usesNeuralVAD ? "silero" : "energy",
                completionReason: job.completionReason.rawValue,
                audioDurationSec: result.audioDurationSeconds,
                hangoverDurationMs: job.hangoverDurationMs,
                queueWaitMs: queueWaitMs,
                preEncodeHit: preEncodeHit,
                preEncodeMissReason: effectiveMissReason,
                hangoverWaitMs: waitSpecMs,
                hangoverPreEncodeMs: hangoverPreEncodeMs,
                hangoverDraftMs: hangoverDraftMs,
                fallbackPreEncodeMs: fallbackPreEncodeMs,
                fallbackDraftMs: fallbackDraftMs,
                normalizeMs: result.normalizeMs,
                melMs: result.usedPreEncode ? result.preEncodeMelMs : result.melMs,
                encoderCoreMs: result.encoderCoreMs,
                crossKVMs: result.crossKVMs,
                encoderTotalMs: encTotalMs,
                sotDetectMs: result.sotDetectMs,
                prefillMs: result.prefillMs,
                prefillChunks: result.prefillChunks,
                promptTokens: result.promptTokens,
                decodeLoopMs: decodeLoopMs,
                echoGuardRedecodeMs: result.echoGuardRedecodeMs,
                generatedTokens: genToks,
                verifyCalls: verifyCalls,
                draftTokens: draftToks,
                acceptedDraftTokens: acceptedDraftToks,
                acceptanceRate: acceptanceRate,
                usedSpecVerify: usedSpecVerify,
                usedBeamRescore: result.usedBeamRescore,
                msPerToken: msPerToken,
                msPerVerifyCall: msPerVerifyCall,
                sttWallMs: sttWallMs,
                sttPostSpeechEstimateMs: job.hangoverDurationMs + sttWallMs,
                vadFramesScored: job.vadFrames,
                vadAvgFrameMs: job.vadAvgFrameMs,
                vadMaxFrameMs: job.vadMaxFrameMs,
                suppressedReason: result.suppressionReason,
                encoderWeightsMB: result.encoderWeightsMB,
                decoderWeightsMB: result.decoderWeightsMB,
                crossKVActivationMB: result.crossKVActivationMB,
                effectiveEncoderBWGBs: encBWGBs.isFinite ? encBWGBs : 0.0,
                effectiveDecoderBWGBs: decBWGBs.isFinite ? decBWGBs : 0.0,
                audioRTFx: audioRTFx.isFinite ? audioRTFx : 0.0,
                decodeTokensPerSecond: decTokS.isFinite ? decTokS : 0.0,
                emittedAtUptimeSeconds: nowUptime
            )
            SkydivePerformanceLogger.shared.recordSTTUtterance(perfSnapshot)

            let segRMS = HysteresisVAD.computeRMS(job.samples)
            let floorRMS = vad.currentNoiseFloorEstimate
            let cleaned = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if let reason = result.suppressionReason {
                if !reason.contains("repetition_loop") && !reason.contains("compression_ratio") {
                    vad.observeNonSpeechSegment(
                        samples: job.samples,
                        sampleRate: VoiceProcessingAudioCapture.targetSampleRate
                    )
                }
                SkydiveRuntimeLogger.shared.info(
                    "stt.whisper_spec",
                    String(
                        format: "suppressed reason=%@ vad=%@ release=%@ dur=%.2fs rms=%.4f floor=%.4f lang=%@(%.2f) ns=%.2f eos=%.2f ft=%.2f lp=%.2f ms=%.0f wallMs=%.0f waitSpecMs=%.0f fbPre=%.0f fbDraft=%.0f pre=%@(%@) drafts=%d text=\"%@\"",
                        reason,
                        vad.usesNeuralVAD ? "silero" : "energy",
                        job.completionReason.rawValue,
                        result.audioDurationSeconds,
                        segRMS,
                        floorRMS,
                        result.detectedLanguage,
                        result.languageConfidence,
                        result.noSpeechProb,
                        result.step0EOSProb,
                        result.firstTokenLogProb,
                        result.avgLogProb,
                        result.totalMs,
                        sttWallMs,
                        waitSpecMs,
                        fallbackPreEncodeMs,
                        fallbackDraftMs,
                        preEncodeHit ? "hit" : "miss",
                        effectiveMissReason,
                        usableDraftTokens.count,
                        result.suppressedText ?? ""
                    )
                )
            } else if !cleaned.isEmpty {
                captureBuffer.recordUtteranceWAV(
                    samples: job.samples,
                    sampleRate: VoiceProcessingAudioCapture.targetSampleRate,
                    clearLiveBuffer: false
                )
                utterancePerfQueue.append(perfSnapshot)
                if utterancePerfQueue.count > 16 {
                    utterancePerfQueue.removeFirst(utterancePerfQueue.count - 16)
                }
                let accStr = result.speculativeStats.map {
                    String(format: "acc=%.0f%% tok/v=%.2f", $0.acceptanceRate * 100.0, $0.acceptedPerVerify)
                } ?? "acc=n/a"
                SkydiveRuntimeLogger.shared.info(
                    "stt.whisper_spec",
                    String(
                        format: "final vad=%@ release=%@ dur=%.2fs rms=%.4f floor=%.4f lang=%@(%.2f) ms=%.0f wallMs=%.0f waitSpecMs=%.0f fbPre=%.0f fbDraft=%.0f enc=%.0f dec=%.0f pre=%@(%@) drafts=%d %@ mode=%@ text=\"%@\"",
                        vad.usesNeuralVAD ? "silero" : "energy",
                        job.completionReason.rawValue,
                        result.audioDurationSeconds,
                        segRMS,
                        floorRMS,
                        result.detectedLanguage,
                        result.languageConfidence,
                        result.totalMs,
                        sttWallMs,
                        waitSpecMs,
                        fallbackPreEncodeMs,
                        fallbackDraftMs,
                        result.encoderMs,
                        result.decodeMs,
                        preEncodeHit ? "hit" : "miss",
                        effectiveMissReason,
                        usableDraftTokens.count,
                        accStr,
                        configuration.computePreference.rawValue,
                        cleaned
                    )
                )
                job.handler(.finalTranscript(cleaned))
            }
        } catch {
            guard !Task.isCancelled, job.epoch == sessionEpoch else { return }
            SkydiveRuntimeLogger.shared.error("stt.whisper_spec", "failed: \(error.localizedDescription)")
            job.handler(.error("Whisper Speculative V2 failed: \(error.localizedDescription)"))
        }
    }
}
