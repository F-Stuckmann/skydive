import Foundation

/// Output of `LogAnomalyAnalyzer` diagnosing likely root causes and fine-tuning modalities for a logged turn.
public struct LogAnomalyDiagnosis: Codable, Sendable, Equatable {
    public let anomalies: [String]
    public let suspectedModalities: [FineTuneModality]

    public init(anomalies: [String], suspectedModalities: [FineTuneModality]) {
        self.anomalies = anomalies
        self.suspectedModalities = suspectedModalities
    }
}

/// Deterministic heuristic analyzer that inspects recorded/flagged interactions so agents
/// (and `scripts/triage_flagged_logs.py`) immediately pinpoint which NN modality or FSM stage failed.
public enum LogAnomalyAnalyzer {
    public static func analyze(
        _ record: InteractionTraceRecord,
        flagReason: FlagReason? = nil
    ) -> LogAnomalyDiagnosis {
        var anomalies: [String] = []
        var modalities: [FineTuneModality] = []

        func addModality(_ m: FineTuneModality) {
            if !modalities.contains(m) {
                modalities.append(m)
            }
        }

        let effectiveReason = flagReason ?? record.flag?.reason
        if effectiveReason == .badTranscription {
            anomalies.append("user_flagged_bad_transcription")
            addModality(.transcription)
        } else if effectiveReason == .contextLeak {
            anomalies.append("asr_context_prompt_leaked")
            addModality(.transcription)
        }

        // 1. Transcription / STT checks
        let trimmedRaw = record.rawTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmedRaw.isEmpty && record.audioWAVPath != nil {
            anomalies.append("empty_transcript_with_audio")
            addModality(.transcription)
        }
        if let err = record.errorMessage, err.lowercased().contains("mic") || err.lowercased().contains("whisper") || err.lowercased().contains("speech") {
            anomalies.append("stt_or_microphone_error")
            addModality(.transcription)
        }

        // 2. Speech refinement checks
        if let refined = record.refinedSpeech {
            if refined.usedOfflineFallback {
                anomalies.append("speech_refiner_offline_fallback")
                addModality(.speech)
            }
            if EvalMetricsMath.hasLeakedFillers(refined.cleanedText) {
                anomalies.append("leaked_filler_words")
                addModality(.speech)
            }
            let rawWords = EvalMetricsMath.tokenize(trimmedRaw).count
            let cleanWords = EvalMetricsMath.tokenize(refined.cleanedText).count
            if rawWords >= 3 && cleanWords > max(15, Int(Double(rawWords) * 2.2)) {
                anomalies.append("possible_chatbot_hallucination_expansion")
                addModality(.speech)
            }
        }

        // 3. LLM Control routing checks
        if let routed = record.routedAction {
            if routed.usedOfflineFallback {
                anomalies.append("intent_router_offline_fallback")
                addModality(.llmControl)
            }
            if routed.decision.action == .noOp && (record.refinedSpeech?.isMeaningfulSpeech == true) {
                anomalies.append("noop_on_meaningful_speech")
                addModality(.llmControl)
            }
            if routed.decision.action == .navigateTerminal && routed.decision.targetWindowID == nil && routed.decision.targetConversationID == nil {
                anomalies.append("missing_navigation_target")
                addModality(.llmControl)
                if record.windowPNGPath != nil {
                    addModality(.vision)
                }
            }
            if routed.safety.blockedDestructiveCommand {
                anomalies.append("destructive_command_blocked")
                addModality(.llmControl)
            }
        }

        // 4. Vision grounding checks
        if record.windowPNGPath != nil {
            if record.routedAction?.decision.action == .navigateTerminal || record.errorMessage != nil {
                addModality(.vision)
            }
        }

        // 5. Voice / Reading checks
        if let reading = record.readingSynthesis {
            if reading.spokenText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                anomalies.append("empty_reading_synthesis")
                addModality(.voice)
                addModality(.speech)
            }
        }

        // 6. FSM & Actuator checks
        if record.errorMessage != nil {
            anomalies.append("fsm_or_actuator_error")
        }
        if record.fsmTransitions.contains(where: { $0.eventDescription.contains("Failed") }) {
            anomalies.append("fsm_failure_transition")
        }

        if modalities.isEmpty {
            let isDirectDictationTurn = record.routedAction?.decision.reasoningSummary
                .localizedCaseInsensitiveContains("direct cursor dictation") == true
                || (record.routedAction?.decision.action == .dictate
                    && record.audioWAVPath != nil
                    && record.refinedSpeech?.rawText == record.refinedSpeech?.cleanedText)
            if isDirectDictationTurn {
                addModality(.transcription)
            } else {
                addModality(.llmControl)
            }
        }

        return LogAnomalyDiagnosis(anomalies: anomalies, suspectedModalities: modalities)
    }
}

public enum PromotionError: Error, Sendable, Equatable, LocalizedError {
    case interactionNotFound(String)
    case noEligibleInteraction
    case missingExpectedCorrection(String)

    public var errorDescription: String? {
        switch self {
        case .interactionNotFound(let id):
            return "Interaction '\(id)' not found in flight recorder logs."
        case .noEligibleInteraction:
            return "No recent transcription is within the retention grace period."
        case .missingExpectedCorrection(let detail):
            return "Cannot promote without ground truth: \(detail)"
        }
    }
}

/// Result of promoting a flagged bad transcription into the canonical `transcription_eval.jsonl` dataset.
public struct TranscriptionDatasetPromotionResult: Codable, Sendable, Equatable {
    public let benchmarkFileURL: URL
    public let copiedAudioURL: URL?
    public let audioRelativePath: String
    public let caseID: String
    public let totalCases: Int
    public let audioDurationSeconds: Double
    public let needsGroundTruth: Bool

    public init(
        benchmarkFileURL: URL,
        copiedAudioURL: URL?,
        audioRelativePath: String,
        caseID: String,
        totalCases: Int,
        audioDurationSeconds: Double,
        needsGroundTruth: Bool
    ) {
        self.benchmarkFileURL = benchmarkFileURL
        self.copiedAudioURL = copiedAudioURL
        self.audioRelativePath = audioRelativePath
        self.caseID = caseID
        self.totalCases = totalCases
        self.audioDurationSeconds = audioDurationSeconds
        self.needsGroundTruth = needsGroundTruth
    }
}

/// Promotes a flagged interaction directly into the canonical `Benchmarks/<modality>_eval.jsonl`
/// regression suite (deduplicated by `id`) so `swift test`, `skydive eval`, and `skydive export-finetune`
/// immediately incorporate the fix!
public enum FlaggedLogPromoter {
    /// Resolves the canonical `Benchmarks` directory across CLI, unit tests, and installed `Skydive.app`:
    /// 1. `SKYDIVE_BENCHMARKS_DIR` environment variable
    /// 2. `SKYDIVE_REPO_ROOT` environment variable (`<root>/Benchmarks`)
    /// 3. `Info.plist` keys `SkydiveBenchmarksDirectory` or `SkydiveRepoRoot` (embedded by `scripts/build_app_bundle.sh`)
    /// 4. `<currentDirectory>/Benchmarks` when present
    /// 5. Fallback `<fallbackRoot>/eval_dataset` (always writable even outside a repo checkout)
    public static func defaultBenchmarksDirectory(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundle: Bundle = .main,
        currentDirectory: String = FileManager.default.currentDirectoryPath,
        fallbackRoot: URL = InteractionFlightRecorder.defaultRootDirectory()
    ) -> URL {
        if let explicit = environment["SKYDIVE_BENCHMARKS_DIR"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !explicit.isEmpty
        {
            return URL(fileURLWithPath: (explicit as NSString).expandingTildeInPath)
        }
        if let repoRoot = environment["SKYDIVE_REPO_ROOT"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !repoRoot.isEmpty
        {
            return URL(fileURLWithPath: (repoRoot as NSString).expandingTildeInPath)
                .appendingPathComponent("Benchmarks")
        }
        if let plistBench = (bundle.object(forInfoDictionaryKey: "SkydiveBenchmarksDirectory") as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !plistBench.isEmpty
        {
            return URL(fileURLWithPath: (plistBench as NSString).expandingTildeInPath)
        }
        if let plistRepo = (bundle.object(forInfoDictionaryKey: "SkydiveRepoRoot") as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !plistRepo.isEmpty
        {
            return URL(fileURLWithPath: (plistRepo as NSString).expandingTildeInPath)
                .appendingPathComponent("Benchmarks")
        }
        let cwdBench = URL(fileURLWithPath: currentDirectory).appendingPathComponent("Benchmarks")
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: cwdBench.path, isDirectory: &isDir), isDir.boolValue {
            return cwdBench
        }
        return fallbackRoot.appendingPathComponent("eval_dataset")
    }

    /// Canonical bad-transcription promotion into `<benchmarksDirectory>/transcription_eval.jsonl`
    /// plus copying the pinned WAV audio into `<benchmarksDirectory>/samples/flagged/<id>/utterance.wav`.
    /// Deduplicates by `id == "flagged-<interactionID>"` so re-flagging or adding ground truth updates in place.
    @discardableResult
    public static func promoteBadTranscriptionRecord(
        _ record: InteractionTraceRecord,
        overrideExpectedText: String? = nil,
        benchmarksDirectory: URL,
        allowPendingGroundTruth: Bool = true
    ) throws -> TranscriptionDatasetPromotionResult {
        let correction = record.expectedCorrection
        let resolvedExpected = (overrideExpectedText ?? correction?.expectedTranscript ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        if !allowPendingGroundTruth && resolvedExpected.isEmpty {
            throw PromotionError.missingExpectedCorrection(
                "Provide --expected-text or edit expectedCorrection.expectedTranscript"
            )
        }

        let caseID = "flagged-\(record.interactionID)"
        let targetURL = benchmarksDirectory.appendingPathComponent(FineTuneModality.transcription.benchmarkFileName)
        try FileManager.default.createDirectory(at: benchmarksDirectory, withIntermediateDirectories: true)

        // Copy pinned WAV into Benchmarks/samples/flagged/<id>/utterance.wav so evals have portable audio.
        var copiedAudioURL: URL?
        var audioRelativePath = "flagged/\(record.interactionID)/utterance.wav"
        var durationSeconds = 0.0

        if let srcAudioPath = record.audioWAVPath,
           !srcAudioPath.isEmpty,
           FileManager.default.fileExists(atPath: srcAudioPath)
        {
            let relPath = "samples/flagged/\(record.interactionID)/utterance.wav"
            let destAudioURL = benchmarksDirectory.appendingPathComponent(relPath)
            try FileManager.default.createDirectory(
                at: destAudioURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            if srcAudioPath != destAudioURL.path {
                if FileManager.default.fileExists(atPath: destAudioURL.path) {
                    try? FileManager.default.removeItem(at: destAudioURL)
                }
                try? FileManager.default.copyItem(
                    at: URL(fileURLWithPath: srcAudioPath),
                    to: destAudioURL
                )
            }
            if FileManager.default.fileExists(atPath: destAudioURL.path) {
                copiedAudioURL = destAudioURL
                audioRelativePath = relPath
                if let wavData = try? Data(contentsOf: destAudioURL),
                   let parsedDuration = PCM16WAVEncoder.wavDurationSeconds(data: wavData)
                {
                    durationSeconds = (parsedDuration * 1000.0).rounded() / 1000.0
                }
            } else {
                audioRelativePath = srcAudioPath
            }
        } else if let rawAudioPath = record.audioWAVPath, !rawAudioPath.isEmpty {
            audioRelativePath = rawAudioPath
        }

        func copyOptionalTrack(sourcePath: String?, fileName: String) -> String? {
            guard let src = sourcePath, !src.isEmpty, FileManager.default.fileExists(atPath: src) else {
                return nil
            }
            let relPath = "samples/flagged/\(record.interactionID)/\(fileName)"
            let destURL = benchmarksDirectory.appendingPathComponent(relPath)
            try? FileManager.default.createDirectory(
                at: destURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            if src != destURL.path {
                if FileManager.default.fileExists(atPath: destURL.path) {
                    try? FileManager.default.removeItem(at: destURL)
                }
                try? FileManager.default.copyItem(at: URL(fileURLWithPath: src), to: destURL)
            }
            return FileManager.default.fileExists(atPath: destURL.path) ? relPath : src
        }

        let rawMicRelativePath = copyOptionalTrack(sourcePath: record.rawMicAudioWAVPath, fileName: "raw_mic.wav")
        let systemOutputRelativePath = copyOptionalTrack(sourcePath: record.systemOutputAudioWAVPath, fileName: "system_output.wav")

        let needsGroundTruth = resolvedExpected.isEmpty
        let category: String
        switch record.flag?.reason {
        case .badTranscription:
            category = "bad_transcription"
        case .contextLeak:
            category = "context_leak"
        default:
            category = "flagged_regression"
        }

        var existing = (try? GoldenBenchmarks.loadJSONL(TranscriptionEvalCase.self, from: targetURL)) ?? []
        let previous = existing.first(where: { $0.id == caseID })
        existing.removeAll { $0.id == caseID }
        let resolvedStatus: TranscriptCurationStatus = needsGroundTruth
            ? (previous?.curationStatus ?? .pendingPreprocess)
            : .approved
        existing.append(
            TranscriptionEvalCase(
                id: caseID,
                category: category,
                audioRelativePath: audioRelativePath,
                durationSeconds: durationSeconds,
                contextualVocabulary: record.workspace.contextualVocabulary,
                rawHypothesis: record.rawTranscript,
                expectedTranscript: resolvedExpected,
                sttBackend: record.activeSTTBackend,
                cursorApp: record.workspace.cursor.appName.isEmpty ? nil : record.workspace.cursor.appName,
                userNote: record.flag?.userNote ?? previous?.userNote,
                flaggedAt: record.flag?.flaggedAt ?? previous?.flaggedAt ?? Date(),
                needsGroundTruth: needsGroundTruth,
                curationStatus: resolvedStatus,
                modelCandidates: previous?.modelCandidates,
                selectedCandidateModelID: previous?.selectedCandidateModelID,
                consensusAlignmentRatio: previous?.consensusAlignmentRatio,
                preprocessedAt: previous?.preprocessedAt,
                reviewedAt: needsGroundTruth ? previous?.reviewedAt : Date(),
                rawMicAudioRelativePath: rawMicRelativePath ?? previous?.rawMicAudioRelativePath,
                systemOutputAudioRelativePath: systemOutputRelativePath ?? previous?.systemOutputAudioRelativePath,
                audioIsolationMode: record.audioCaptureDiagnostics?.audioProcessingMode ?? previous?.audioIsolationMode,
                outputDeviceTransport: record.audioCaptureDiagnostics?.outputTransport ?? previous?.outputDeviceTransport,
                systemOutputPeakDBFS: record.audioCaptureDiagnostics?.systemOutputPeakDBFS ?? previous?.systemOutputPeakDBFS,
                systemOutputAlignmentOffsetMs: record.audioCaptureDiagnostics?.systemOutputAlignmentOffsetMs ?? previous?.systemOutputAlignmentOffsetMs
            )
        )
        try GoldenBenchmarks.writeJSONL(existing, to: targetURL)

        return TranscriptionDatasetPromotionResult(
            benchmarkFileURL: targetURL,
            copiedAudioURL: copiedAudioURL,
            audioRelativePath: audioRelativePath,
            caseID: caseID,
            totalCases: existing.count,
            audioDurationSeconds: durationSeconds,
            needsGroundTruth: needsGroundTruth
        )
    }

    @discardableResult
    public static func promote(
        interactionID: String,
        modality: FineTuneModality,
        overrideExpectedText: String? = nil,
        overrideExpectedAction: IntentActionKind? = nil,
        allowPendingGroundTruth: Bool = false,
        recorder: InteractionFlightRecorder,
        benchmarksDirectory: URL
    ) async throws -> URL {
        guard let loaded = await recorder.loadInteraction(idOrLatest: interactionID) else {
            throw PromotionError.interactionNotFound(interactionID)
        }
        let record = loaded.record
        let correction = record.expectedCorrection
        let caseID = "flagged-\(record.interactionID)"
        let targetURL = benchmarksDirectory.appendingPathComponent(modality.benchmarkFileName)

        try FileManager.default.createDirectory(at: benchmarksDirectory, withIntermediateDirectories: true)

        switch modality {
        case .speech:
            let expectedCleaned = overrideExpectedText
                ?? correction?.expectedCleanedSpeech
                ?? record.refinedSpeech?.cleanedText
                ?? ""
            guard !expectedCleaned.isEmpty || record.rawTranscript.isEmpty else {
                throw PromotionError.missingExpectedCorrection("Provide --expected-text or edit expectedCorrection.expectedCleanedSpeech")
            }
            var existing = (try? GoldenBenchmarks.loadJSONL(SpeechRefinementEvalCase.self, from: targetURL)) ?? []
            existing.removeAll { $0.id == caseID }
            existing.append(
                SpeechRefinementEvalCase(
                    id: caseID,
                    category: "flagged_regression",
                    rawTranscript: record.rawTranscript,
                    cursor: record.workspace.cursor,
                    vocabulary: record.workspace.contextualVocabulary,
                    expectedMeaningful: !expectedCleaned.isEmpty,
                    expectedCleanedText: expectedCleaned
                )
            )
            try GoldenBenchmarks.writeJSONL(existing, to: targetURL)

        case .llmControl:
            let expectedAction = overrideExpectedAction
                ?? correction?.expectedAction
                ?? record.routedAction?.decision.action
            guard let expectedAction else {
                throw PromotionError.missingExpectedCorrection("Provide --expected-action or edit expectedCorrection.expectedAction")
            }
            var existing = (try? GoldenBenchmarks.loadJSONL(ControlDecisionEvalCase.self, from: targetURL)) ?? []
            existing.removeAll { $0.id == caseID }
            let refinedText = overrideExpectedText
                ?? correction?.expectedCleanedSpeech
                ?? record.refinedSpeech?.cleanedText
                ?? record.rawTranscript
            existing.append(
                ControlDecisionEvalCase(
                    id: caseID,
                    category: "flagged_regression",
                    rawTranscript: record.rawTranscript,
                    refinedText: refinedText,
                    workspace: record.workspace,
                    expectedAction: expectedAction,
                    expectedEffectiveSubmit: expectedAction == .submitInput,
                    expectedWindowID: correction?.expectedWindowID ?? record.routedAction?.decision.targetWindowID,
                    expectedTabIndex: correction?.expectedTabIndex ?? record.routedAction?.decision.targetTabIndex,
                    expectedConversationID: correction?.expectedConversationID ?? record.routedAction?.decision.targetConversationID,
                    expectedReadingSource: correction?.expectedReadingSource ?? record.routedAction?.decision.readingSource
                )
            )
            try GoldenBenchmarks.writeJSONL(existing, to: targetURL)

        case .transcription:
            let promoted = try promoteBadTranscriptionRecord(
                record,
                overrideExpectedText: overrideExpectedText,
                benchmarksDirectory: benchmarksDirectory,
                allowPendingGroundTruth: allowPendingGroundTruth
            )
            return promoted.benchmarkFileURL

        case .vision:
            let expectedSummary = overrideExpectedText ?? correction?.agentNotes ?? record.flag?.userNote
            guard let expectedSummary, !expectedSummary.isEmpty else {
                throw PromotionError.missingExpectedCorrection("Provide --expected-text describing expected visual grounding")
            }
            var existing = (try? GoldenBenchmarks.loadJSONL(VisionGroundingEvalCase.self, from: targetURL)) ?? []
            existing.removeAll { $0.id == caseID }
            existing.append(
                VisionGroundingEvalCase(
                    id: caseID,
                    category: "flagged_regression",
                    imageRelativePath: record.windowPNGPath ?? "flagged/\(record.interactionID)/window.png",
                    userQuestion: record.rawTranscript.isEmpty ? "What is visible in the focused window?" : record.rawTranscript,
                    workspaceSummary: "\(record.workspace.cursor.appName) — \(record.workspace.cursor.windowTitle)",
                    expectedOutput: VisionGroundingOutput(
                        focusedAppSummary: expectedSummary,
                        detectedWaitingPromptOrQuestion: false,
                        suggestedTargetText: record.workspace.cursor.windowTitle,
                        visibleErrorSummary: record.errorMessage
                    )
                )
            )
            try GoldenBenchmarks.writeJSONL(existing, to: targetURL)

        case .voice:
            let expectedSpoken = overrideExpectedText ?? correction?.expectedSpokenText
            guard let expectedSpoken, !expectedSpoken.isEmpty else {
                throw PromotionError.missingExpectedCorrection("Provide --expected-text with expected spoken pronunciation")
            }
            var existing = (try? GoldenBenchmarks.loadJSONL(VoiceTTSEvalCase.self, from: targetURL)) ?? []
            existing.removeAll { $0.id == caseID }
            existing.append(
                VoiceTTSEvalCase(
                    id: caseID,
                    category: "flagged_regression",
                    audioRelativePath: record.audioWAVPath,
                    rawTechnicalText: record.readingSynthesis?.spokenText ?? record.rawTranscript,
                    expectedSpokenPhoneticText: expectedSpoken
                )
            )
            try GoldenBenchmarks.writeJSONL(existing, to: targetURL)
        }

        return targetURL
    }
}
