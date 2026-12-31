import Foundation
import XCTest
@testable import SkydiveCore

private final class MockOfflineASRProvider: OfflineTranscriptionModelProvider, @unchecked Sendable {
    let modelID: String
    let modelFamily: String
    let displayName: String
    let isAvailable: Bool
    private let lock = NSLock()
    private var _batchInvocationCount = 0
    private let handler: @Sendable (OfflineTranscriptionRequest) throws -> String

    var batchInvocationCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return _batchInvocationCount
    }

    init(
        modelID: String,
        modelFamily: String? = nil,
        displayName: String,
        isAvailable: Bool = true,
        handler: @escaping @Sendable (OfflineTranscriptionRequest) throws -> String
    ) {
        self.modelID = modelID
        self.modelFamily = modelFamily ?? modelID
        self.displayName = displayName
        self.isAvailable = isAvailable
        self.handler = handler
    }

    func transcribe(wavURL: URL, contextualVocabulary: [String]) async throws -> String {
        try handler(OfflineTranscriptionRequest(caseID: "single", wavURL: wavURL, contextualVocabulary: contextualVocabulary))
    }

    private func incrementBatchCount() {
        lock.withLock {
            _batchInvocationCount += 1
        }
    }

    func transcribeBatch(_ requests: [OfflineTranscriptionRequest]) async -> [String: Result<(transcript: String, latencyMs: Double), Error>] {
        incrementBatchCount()

        var out: [String: Result<(transcript: String, latencyMs: Double), Error>] = [:]
        for req in requests {
            do {
                let text = try handler(req)
                out[req.caseID] = .success((text, 42.0))
            } catch {
                out[req.caseID] = .failure(error)
            }
        }
        return out
    }
}

final class FlaggedDatasetCurationTests: XCTestCase {
    // MARK: - Consensus Alignment Edge Cases

    func testConsensusAnalyzerUnanimousAlignmentPicksBestFormattedRepresentative() {
        let candidates = [
            ModelTranscriptCandidate(modelID: "canary-1b-v2", modelDisplayName: "Canary", transcript: "where is redis running"),
            ModelTranscriptCandidate(modelID: "qwen3-asr-1.7b", modelDisplayName: "Qwen3", transcript: "Where is Redis running?"),
            ModelTranscriptCandidate(modelID: "whisper-large-v3-mlx", modelDisplayName: "Whisper", transcript: "  Where is redis running?  "),
        ]

        let result = TranscriptConsensusAnalyzer.evaluate(candidates: candidates)
        XCTAssertTrue(result.isUnanimous)
        XCTAssertEqual(result.recommendedStatus, .preliminaryApproved)
        XCTAssertEqual(result.agreementRatio, 1.0, accuracy: 0.0001)
        XCTAssertEqual(result.matchingModelCount, 3)
        XCTAssertEqual(result.succeededModelCount, 3)
        XCTAssertEqual(result.consensusTranscript, "Where is Redis running?")
        XCTAssertEqual(result.consensusRepresentativeModelID, "qwen3-asr-1.7b")
    }

    func testConsensusAnalyzerSmartApostrophesAndDashesNormalizeCleanly() {
        let candidates = [
            ModelTranscriptCandidate(modelID: "m1", modelDisplayName: "M1", transcript: "Let\u{2019}s run swift test."),
            ModelTranscriptCandidate(modelID: "m2", modelDisplayName: "M2", transcript: "Let's run swift test!"),
        ]
        let result = TranscriptConsensusAnalyzer.evaluate(candidates: candidates)
        XCTAssertTrue(result.isUnanimous)
        XCTAssertEqual(result.recommendedStatus, .preliminaryApproved)

        // Exact-text mode catches punctuation difference ("." vs "!")
        let strict = TranscriptConsensusAnalyzer.evaluate(candidates: candidates, mode: .exactText)
        XCTAssertFalse(strict.isUnanimous)
        XCTAssertEqual(strict.recommendedStatus, .needsManualReview)
    }

    func testConsensusAnalyzerDisagreementAndInsufficientModelEdgeCasesRequireManualReview() {
        // 2 agree, 1 disagrees -> NOT 100% aligned -> needs manual review!
        let partialDisagree = [
            ModelTranscriptCandidate(modelID: "m1", modelDisplayName: "M1", transcript: "Do it."),
            ModelTranscriptCandidate(modelID: "m2", modelDisplayName: "M2", transcript: "Do it."),
            ModelTranscriptCandidate(modelID: "m3", modelDisplayName: "M3", transcript: "Let's do it."),
        ]
        let r1 = TranscriptConsensusAnalyzer.evaluate(candidates: partialDisagree)
        XCTAssertFalse(r1.isUnanimous)
        XCTAssertEqual(r1.recommendedStatus, .needsManualReview)
        XCTAssertNil(r1.consensusTranscript)
        XCTAssertEqual(r1.agreementRatio, 2.0 / 3.0, accuracy: 0.001)

        // 2 succeed and agree 100%, 1 errored -> still preliminaryApproved (2 >= minimum 2)!
        let twoOfThreeOK = [
            ModelTranscriptCandidate(modelID: "m1", modelDisplayName: "M1", transcript: "Check the distillation script."),
            ModelTranscriptCandidate(modelID: "m2", modelDisplayName: "M2", transcript: "Check the distillation script."),
            ModelTranscriptCandidate(modelID: "m3", modelDisplayName: "M3", transcript: "", errorMessage: "Worker timeout"),
        ]
        let r2 = TranscriptConsensusAnalyzer.evaluate(candidates: twoOfThreeOK)
        XCTAssertTrue(r2.isUnanimous)
        XCTAssertEqual(r2.recommendedStatus, .preliminaryApproved)
        XCTAssertEqual(r2.succeededModelCount, 2)
        XCTAssertEqual(r2.totalModelCount, 3)

        // Only 1 model succeeded -> NEVER auto-approved!
        let singleModelOnly = [
            ModelTranscriptCandidate(modelID: "m1", modelDisplayName: "M1", transcript: "Where is Redis running?"),
            ModelTranscriptCandidate(modelID: "m2", modelDisplayName: "M2", transcript: "", errorMessage: "Model missing"),
        ]
        let r3 = TranscriptConsensusAnalyzer.evaluate(candidates: singleModelOnly)
        XCTAssertFalse(r3.isUnanimous)
        XCTAssertEqual(r3.recommendedStatus, .needsManualReview)
        XCTAssertNil(r3.consensusTranscript)

        // Empty / punctuation-only / zero candidates
        let emptyResult = TranscriptConsensusAnalyzer.evaluate(candidates: [])
        XCTAssertFalse(emptyResult.isUnanimous)
        XCTAssertEqual(emptyResult.recommendedStatus, .needsManualReview)
        XCTAssertEqual(emptyResult.agreementRatio, 0.0)

        let punctOnly = [
            ModelTranscriptCandidate(modelID: "m1", modelDisplayName: "M1", transcript: "... ???"),
            ModelTranscriptCandidate(modelID: "m2", modelDisplayName: "M2", transcript: "   "),
        ]
        let r4 = TranscriptConsensusAnalyzer.evaluate(candidates: punctOnly)
        XCTAssertFalse(r4.isUnanimous)
        XCTAssertEqual(r4.recommendedStatus, .needsManualReview)
    }

    // MARK: - Canonical Curator Batch Pre-Processing, Editing, Sync & Safe Deletion Edge Cases

    func testCuratorBatchPreprocessClassifyEditSyncDeleteAndPathSafety() async throws {
        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-curate-tests-\(UUID().uuidString)")
        let benchDir = tmpRoot.appendingPathComponent("Benchmarks")
        let logDir = tmpRoot.appendingPathComponent("logs")
        defer { try? FileManager.default.removeItem(at: tmpRoot) }

        try FileManager.default.createDirectory(at: benchDir.appendingPathComponent("samples/audio"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: benchDir.appendingPathComponent("samples/flagged/turn-agree"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: benchDir.appendingPathComponent("samples/flagged/turn-disagree"), withIntermediateDirectories: true)

        let wavData = PCM16WAVEncoder.encode16kHzMonoWAV(samples: [Float](repeating: 0.05, count: 16_000), sourceSampleRate: 16_000)
        let goldenAudio = benchDir.appendingPathComponent("samples/audio/eval_01.wav")
        try wavData.write(to: goldenAudio)
        try wavData.write(to: benchDir.appendingPathComponent("samples/flagged/turn-agree/utterance.wav"))
        try wavData.write(to: benchDir.appendingPathComponent("samples/flagged/turn-disagree/utterance.wav"))

        // Also record a real interaction in InteractionFlightRecorder for turn-disagree to test round-trip sync & bundle deletion.
        let recorder = InteractionFlightRecorder(rootDirectory: logDir)
        let recorded = await recorder.recordInteraction(
            mode: .guidedHotkey,
            activeLLMBackend: "Bypassed",
            activeSTTBackend: "Apple SpeechAnalyzer",
            workspace: GoldenBenchmarks.sampleWorkspace(),
            rawTranscript: "Where is red-is running?",
            refinedSpeech: nil,
            routedAction: nil,
            readingSynthesis: nil,
            actuatorSummary: "Inserted",
            errorMessage: nil,
            latenciesMs: InteractionLatencyBreakdown(),
            audioWAVData: wavData
        )
        let flaggedBundle = try await recorder.flagInteraction(
            id: recorded.interactionID,
            source: .menuBarButton,
            reason: .badTranscription,
            autoAddToBenchmarksDirectory: benchDir
        )
        let recordedCaseID = try XCTUnwrap(flaggedBundle.evalDatasetCaseID)

        // Seed additional legacy JSONL rows (no explicit curationStatus):
        // - 1 synthetic golden eval case (must NEVER be touched or treated as flagged)
        // - 1 pending flagged case where all 3 models align 100%
        // - 1 pending flagged case with missing WAV file
        // - 1 legacy already-approved flagged case
        var seeded = try GoldenBenchmarks.loadJSONL(
            TranscriptionEvalCase.self,
            from: benchDir.appendingPathComponent("transcription_eval.jsonl")
        )
        seeded.insert(
            TranscriptionEvalCase(
                id: "asr-eval-01",
                category: "tool_names",
                audioRelativePath: "samples/audio/eval_01.wav",
                durationSeconds: 1.0,
                contextualVocabulary: ["Skydive"],
                rawHypothesis: "golden raw",
                expectedTranscript: "golden expected"
            ),
            at: 0
        )
        seeded.append(
            TranscriptionEvalCase(
                id: "flagged-turn-agree",
                category: "bad_transcription",
                audioRelativePath: "samples/flagged/turn-agree/utterance.wav",
                durationSeconds: 1.0,
                contextualVocabulary: ["Colab"],
                rawHypothesis: "check build",
                expectedTranscript: "",
                flaggedAt: Date(),
                needsGroundTruth: true
            )
        )
        seeded.append(
            TranscriptionEvalCase(
                id: "flagged-missing-wav",
                category: "bad_transcription",
                audioRelativePath: "samples/flagged/missing-dir/utterance.wav",
                durationSeconds: 0.0,
                contextualVocabulary: [],
                rawHypothesis: "phantom",
                expectedTranscript: "",
                flaggedAt: Date().addingTimeInterval(-60),
                needsGroundTruth: true
            )
        )
        seeded.append(
            TranscriptionEvalCase(
                id: "flagged-legacy-approved",
                category: "bad_transcription",
                audioRelativePath: "samples/audio/eval_01.wav", // intentionally points outside samples/flagged to verify path guard!
                durationSeconds: 1.0,
                contextualVocabulary: [],
                rawHypothesis: "old wrong",
                expectedTranscript: "Old corrected transcript.",
                flaggedAt: Date().addingTimeInterval(-120),
                needsGroundTruth: false
            )
        )
        try GoldenBenchmarks.writeJSONL(seeded, to: benchDir.appendingPathComponent("transcription_eval.jsonl"))

        let p1 = MockOfflineASRProvider(modelID: "qwen3-asr-1.7b", displayName: "Qwen3-ASR-1.7B") { req in
            req.caseID == "flagged-turn-agree" ? "Check the build status." : "Where is Redis running?"
        }
        let p2 = MockOfflineASRProvider(modelID: "whisper-large-v3-mlx", displayName: "Whisper Large v3") { req in
            req.caseID == "flagged-turn-agree" ? "check the build status" : "Where is Reddit?"
        }
        let p3 = MockOfflineASRProvider(modelID: "canary-1b-v2", displayName: "Canary-1B-v2") { req in
            req.caseID == "flagged-turn-agree" ? "Check the build status." : "Where is Radish running?"
        }

        let curator = FlaggedDatasetCurator(
            benchmarksDirectory: benchDir,
            flightRecorder: recorder,
            ensembleRunner: TranscriptionEnsembleRunner(providers: [p1, p2, p3])
        )

        // 1. Legacy inference: legacy approved -> .approved; pending -> .pendingPreprocess; golden excluded from flagged list
        let initialSummary = try await curator.summary()
        XCTAssertEqual(initialSummary.totalFlagged, 4)
        XCTAssertEqual(initialSummary.pendingPreprocessCount, 3)
        XCTAssertEqual(initialSummary.approvedCount, 1)

        // 2. Batch pre-process all pending cases -> each model's batch method invoked ONCE!
        let preprocessed = try await curator.preprocessPendingCases()
        XCTAssertEqual(preprocessed.count, 3)
        XCTAssertEqual(p1.batchInvocationCount, 1)
        XCTAssertEqual(p2.batchInvocationCount, 1)
        XCTAssertEqual(p3.batchInvocationCount, 1)

        let agreeCase = try XCTUnwrap(preprocessed.first(where: { $0.id == "flagged-turn-agree" }))
        XCTAssertEqual(agreeCase.effectiveCurationStatus, .preliminaryApproved)
        XCTAssertEqual(agreeCase.expectedTranscript, "Check the build status.")
        XCTAssertEqual(agreeCase.consensusAlignmentRatio, 1.0)
        XCTAssertEqual(agreeCase.modelCandidates?.count, 3)
        XCTAssertEqual(agreeCase.needsGroundTruth, false)

        let disagreeCase = try XCTUnwrap(preprocessed.first(where: { $0.id == recordedCaseID }))
        XCTAssertEqual(disagreeCase.effectiveCurationStatus, .needsManualReview)
        XCTAssertEqual(disagreeCase.expectedTranscript, "")
        XCTAssertEqual(disagreeCase.needsGroundTruth, true)
        XCTAssertEqual(disagreeCase.modelCandidates?.count, 3)

        let missingCase = try XCTUnwrap(preprocessed.first(where: { $0.id == "flagged-missing-wav" }))
        XCTAssertEqual(missingCase.effectiveCurationStatus, .needsManualReview)
        XCTAssertEqual(missingCase.modelCandidates?.first?.errorMessage?.contains("missing"), true)

        // 3. Approving empty transcript must fail with emptyExpectedTranscript
        do {
            _ = try await curator.saveCuratedCase(id: recordedCaseID, expectedTranscript: "   ", status: .approved)
            XCTFail("Expected emptyExpectedTranscript error")
        } catch let err as FlaggedDatasetCurationError {
            XCTAssertEqual(err, .emptyExpectedTranscript)
        }

        // 4. Select candidate / manually edit transcript + note, then clear note -> syncs to FlightRecorder!
        let savedEdited = try await curator.saveCuratedCase(
            id: recordedCaseID,
            expectedTranscript: "Where is Redis running?",
            status: .approved,
            selectedCandidateModelID: "qwen3-asr-1.7b",
            userNote: "Redis domain term"
        )
        XCTAssertEqual(savedEdited.effectiveCurationStatus, .approved)
        XCTAssertEqual(savedEdited.expectedTranscript, "Where is Redis running?")
        XCTAssertEqual(savedEdited.userNote, "Redis domain term")

        let syncedRecord = await recorder.loadInteraction(idOrLatest: recorded.interactionID)?.record
        XCTAssertEqual(syncedRecord?.expectedCorrection?.expectedTranscript, "Where is Redis running?")

        // Clearing note with empty string clears it cleanly (does not retain old note!)
        let clearedNote = try await curator.saveCuratedCase(
            id: recordedCaseID,
            expectedTranscript: "Where is Redis running?",
            status: .approved,
            userNote: ""
        )
        XCTAssertNil(clearedNote.userNote)

        // Re-running ensemble on an already-approved case preserves user's ground truth & .approved status!
        let rerunApproved = try await curator.preprocessCase(id: recordedCaseID)
        XCTAssertEqual(rerunApproved.effectiveCurationStatus, .approved)
        XCTAssertEqual(rerunApproved.expectedTranscript, "Where is Redis running?")

        // 5. Export curated dataset excludes .needsManualReview ("flagged-missing-wav") and includes .approved + .preliminaryApproved
        let exportDir = tmpRoot.appendingPathComponent("export")
        let exportSummary = try await curator.exportCuratedFineTuningDataset(
            outputDirectory: exportDir,
            includePreliminaryApproved: true,
            includeGoldenCases: false
        )
        let exportedCount = exportSummary.modalityCounts.first.map { $0.trainCount + $0.validCount } ?? 0
        XCTAssertEqual(exportedCount, 3) // turn-agree (prelim) + recordedCaseID (approved) + legacy-approved (approved)

        // 6. Approve all preliminary -> promotes flagged-turn-agree only
        let promotedCount = try await curator.approveAllPreliminaryCases()
        XCTAssertEqual(promotedCount, 1)

        // 7. Deleting flagged-turn-agree deletes its samples/flagged/turn-agree folder;
        //    Deleting flagged-legacy-approved (whose audio points to samples/audio/eval_01.wav) MUST NOT delete samples/audio/eval_01.wav!
        let deletedAgree = try await curator.deleteCase(id: "flagged-turn-agree")
        XCTAssertTrue(deletedAgree)
        XCTAssertFalse(FileManager.default.fileExists(atPath: benchDir.appendingPathComponent("samples/flagged/turn-agree").path))

        let deletedLegacy = try await curator.deleteCase(id: "flagged-legacy-approved")
        XCTAssertTrue(deletedLegacy)
        XCTAssertTrue(FileManager.default.fileExists(atPath: goldenAudio.path), "Path safety guard must protect files outside samples/flagged/")

        // Deleting recordedCaseID also removes its flight recorder flagged bundle directory
        let deletedRecorded = try await curator.deleteCase(id: recordedCaseID, removePinnedAudio: true, removeFlightRecorderBundle: true)
        XCTAssertTrue(deletedRecorded)
        XCTAssertFalse(FileManager.default.fileExists(atPath: flaggedBundle.bundleDirectoryPath))

        // Deleting non-existent ID returns false safely
        let deletedMissing = try await curator.deleteCase(id: "flagged-does-not-exist")
        XCTAssertFalse(deletedMissing)

        // Golden case `asr-eval-01` must remain completely intact!
        let remainingAll = try await curator.loadAllCases()
        XCTAssertEqual(remainingAll.map(\.id), ["asr-eval-01", "flagged-missing-wav"])
    }

    func testPromoteBadTranscriptionPreservesExistingEnsembleCandidates() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-preserve-cand-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let caseID = "flagged-20261222T120000Z-abc123"
        let fixedDate = Date(timeIntervalSince1970: 1_766_400_000)
        let cand = ModelTranscriptCandidate(
            modelID: "qwen3-asr-1.7b",
            modelDisplayName: "Qwen3",
            transcript: "Test transcript",
            generatedAt: fixedDate
        )
        let initial = TranscriptionEvalCase(
            id: caseID,
            category: "bad_transcription",
            audioRelativePath: "samples/flagged/20261222T120000Z-abc123/utterance.wav",
            durationSeconds: 2.0,
            contextualVocabulary: [],
            rawHypothesis: "test tran script",
            expectedTranscript: "",
            needsGroundTruth: true,
            curationStatus: .needsManualReview,
            modelCandidates: [cand],
            consensusAlignmentRatio: 0.5,
            preprocessedAt: fixedDate
        )
        try GoldenBenchmarks.writeJSONL([initial], to: tmpDir.appendingPathComponent("transcription_eval.jsonl"))

        let rec = InteractionTraceRecord(
            interactionID: "20261222T120000Z-abc123",
            mode: .guidedHotkey,
            activeLLMBackend: "Bypassed",
            activeSTTBackend: "Apple SpeechAnalyzer",
            rawTranscript: "test tran script",
            flag: InteractionFlagInfo(source: .menuBarButton, reason: .badTranscription),
            expectedCorrection: InteractionExpectedCorrection(expectedTranscript: "Test transcript.")
        )
        _ = try FlaggedLogPromoter.promoteBadTranscriptionRecord(rec, benchmarksDirectory: tmpDir)

        let reloaded = try GoldenBenchmarks.loadJSONL(
            TranscriptionEvalCase.self,
            from: tmpDir.appendingPathComponent("transcription_eval.jsonl")
        )
        XCTAssertEqual(reloaded.count, 1)
        XCTAssertEqual(reloaded[0].expectedTranscript, "Test transcript.")
        XCTAssertEqual(reloaded[0].curationStatus, .approved)
        XCTAssertEqual(reloaded[0].modelCandidates, [cand])
        XCTAssertEqual(reloaded[0].consensusAlignmentRatio, 0.5)
    }

    // MARK: - Dynamic Active + Second-Best Ensemble Selection Edge Cases

    func testSelectEnsembleProvidersPrefersActiveModelAndSecondBestDistinctFamily() {
        let pCurrent = MockOfflineASRProvider(
            modelID: "whisper_large_v3_turbo_ane",
            modelFamily: "whisper",
            displayName: "Whisper Large v3 Turbo Pure ANE"
        ) { _ in "ok" }
        let pDuplicateCurrent = MockOfflineASRProvider(
            modelID: "whisper_large_v3_turbo_ane",
            modelFamily: "whisper",
            displayName: "Whisper Large v3 Turbo Pure ANE (dup)"
        ) { _ in "ok" }
        let pSameFamilyVariant = MockOfflineASRProvider(
            modelID: "whisper_large_v3_ane",
            modelFamily: "whisper",
            displayName: "Whisper Large v3 Pure ANE"
        ) { _ in "ok" }
        let pSecondFamily = MockOfflineASRProvider(
            modelID: "qwen3-asr-1.7b",
            modelFamily: "qwen3-asr",
            displayName: "Qwen3-ASR-1.7B (Pure ANE)"
        ) { _ in "ok" }
        let pThirdFamily = MockOfflineASRProvider(
            modelID: "canary-1b-v2",
            modelFamily: "canary",
            displayName: "Canary-1B-v2"
        ) { _ in "ok" }

        // Default maxModels=2 picks active model + second-best distinct family (skipping duplicate & same-family variant).
        let picked = TranscriptionEnsembleRunner.selectEnsembleProviders(
            from: [pCurrent, pDuplicateCurrent, pSameFamilyVariant, pSecondFamily, pThirdFamily],
            maxModels: 2
        )
        XCTAssertEqual(picked.map(\.modelID), ["whisper_large_v3_turbo_ane", "qwen3-asr-1.7b"])
        XCTAssertEqual(picked[0].displayName, "Whisper Large v3 Turbo Pure ANE")
    }

    func testSelectEnsembleProvidersEdgeCasesSameFamilyFillUnavailableAndInvalidLimit() {
        let pUnavailablePrimary = MockOfflineASRProvider(
            modelID: "future-asr-v9",
            modelFamily: "future",
            displayName: "Future ASR v9",
            isAvailable: false
        ) { _ in "ok" }
        let pWhisperTurbo = MockOfflineASRProvider(
            modelID: "whisper_large_v3_turbo_ane",
            modelFamily: "whisper",
            displayName: "Whisper Turbo",
            isAvailable: true
        ) { _ in "ok" }
        let pWhisperFull = MockOfflineASRProvider(
            modelID: "whisper_large_v3_ane",
            modelFamily: "whisper",
            displayName: "Whisper Full",
            isAvailable: true
        ) { _ in "ok" }
        let pUnavailableQwen = MockOfflineASRProvider(
            modelID: "qwen3-asr-1.7b",
            modelFamily: "qwen3-asr",
            displayName: "Qwen3-ASR",
            isAvailable: false
        ) { _ in "ok" }

        // When only same-family variants are available, Pass 2 fills slot 2 with the alternate variant.
        let sameFamilyFill = TranscriptionEnsembleRunner.selectEnsembleProviders(
            from: [pUnavailablePrimary, pWhisperTurbo, pUnavailableQwen, pWhisperFull],
            maxModels: 2
        )
        XCTAssertEqual(sameFamilyFill.map(\.modelID), ["whisper_large_v3_turbo_ane", "whisper_large_v3_ane"])

        // When zero providers are available, returns bounded non-empty deduped list safely.
        let noneAvailable = TranscriptionEnsembleRunner.selectEnsembleProviders(
            from: [pUnavailablePrimary, pUnavailablePrimary, pUnavailableQwen],
            maxModels: 2
        )
        XCTAssertEqual(noneAvailable.map(\.modelID), ["future-asr-v9", "qwen3-asr-1.7b"])

        // Non-positive maxModels clamps cleanly to 1.
        let clamped = TranscriptionEnsembleRunner.selectEnsembleProviders(
            from: [pWhisperTurbo, pWhisperFull],
            maxModels: 0
        )
        XCTAssertEqual(clamped.map(\.modelID), ["whisper_large_v3_turbo_ane"])

        // Empty input returns empty safely.
        XCTAssertTrue(TranscriptionEnsembleRunner.selectEnsembleProviders(from: [], maxModels: 2).isEmpty)
    }

    func testConsensusAnalyzerTieBreakerPrefersPrimaryModelOrderOverHardcodedID() {
        let candidates = [
            ModelTranscriptCandidate(modelID: "whisper_large_v3_turbo_ane", modelDisplayName: "Current", transcript: "Check the build."),
            ModelTranscriptCandidate(modelID: "qwen3-asr-1.7b", modelDisplayName: "Second", transcript: "Check the build."),
        ]
        let result = TranscriptConsensusAnalyzer.evaluate(candidates: candidates)
        XCTAssertTrue(result.isUnanimous)
        XCTAssertEqual(result.consensusRepresentativeModelID, "whisper_large_v3_turbo_ane")
    }

    func testDefaultEnsembleTracksActiveBackendAndSecondBestAcrossEngineOverrides() async throws {
        // 1. Default environment: slot 0 matches SpeechInputBackendFactory.makeDefault(), optional slot 1 is second-best distinct family.
        let defaultEnv: [String: String] = [:]
        let activeDefault = SpeechInputBackendFactory.makeDefault(environment: defaultEnv)
        let defaultEnsemble = TranscriptionEnsembleRunner.makeDefaultLocalEnsemble(environment: defaultEnv)
        XCTAssertTrue((1...2).contains(defaultEnsemble.providers.count), "Default pre-processing ensemble must run current (+ optional second-best) models")
        if let offlineActive = activeDefault as? any OfflineCapableSpeechInputBackend,
           offlineActive.isOfflineTranscriptionAvailable
        {
            XCTAssertEqual(defaultEnsemble.providers.first?.modelID, offlineActive.offlineModelID)
            if defaultEnsemble.providers.count >= 2 {
                XCTAssertNotEqual(defaultEnsemble.providers[1].modelID, offlineActive.offlineModelID)
            }
        }

        // 2. Switching active engine to Qwen3 via SKYDIVE_STT_ENGINE puts Qwen3 in slot 0
        //    AND still discovers Whisper CoreML ANE (if staged) as slot 1.
        let qwenEnv = ["SKYDIVE_STT_ENGINE": "qwen3_ane_only"]
        let qwenActive = SpeechInputBackendFactory.makeDefault(environment: qwenEnv)
        if let qwenOffline = qwenActive as? any OfflineCapableSpeechInputBackend,
           qwenOffline.isOfflineTranscriptionAvailable
        {
            let qwenEnsemble = TranscriptionEnsembleRunner.makeDefaultLocalEnsemble(environment: qwenEnv)
            XCTAssertTrue((1...2).contains(qwenEnsemble.providers.count))
            XCTAssertEqual(qwenEnsemble.providers.first?.modelID, "qwen3-asr-1.7b")
            if qwenEnsemble.providers.count >= 2 {
                XCTAssertNotEqual(qwenEnsemble.providers[1].modelID, "qwen3-asr-1.7b")
                XCTAssertNotEqual(qwenEnsemble.providers[1].modelFamily, "qwen3-asr")
            }
        }

        // 3. Switching active engine to Apple SpeechAnalyzer (non-offline) gracefully falls through to top 1–2 offline models.
        let appleEnv = ["SKYDIVE_STT_ENGINE": "apple"]
        let appleEnsemble = TranscriptionEnsembleRunner.makeDefaultLocalEnsemble(environment: appleEnv)
        XCTAssertTrue((1...2).contains(appleEnsemble.providers.count))
        if appleEnsemble.providers.count >= 2 {
            XCTAssertNotEqual(appleEnsemble.providers[0].modelID, appleEnsemble.providers[1].modelID)
        }

        // 4. Injecting a future/custom OfflineCapableSpeechInputBackend directly into SkydiveOrchestrator
        //    automatically wires it as model #1 in datasetCurator (never hardcoded to an old model!).
        let customBackend = MockFutureOfflineSpeechBackend(
            offlineModelID: "nextgen-asr-v4-ane",
            offlineModelFamily: "nextgen-asr",
            offlineDisplayName: "NextGen-ASR v4 (Pure ANE)",
            transcript: "Next generation ASR works."
        )
        let customEnsemble = TranscriptionEnsembleRunner.makeDefaultLocalEnsemble(
            activeSpeechBackend: customBackend,
            environment: defaultEnv
        )
        XCTAssertEqual(customEnsemble.providers.first?.modelID, "nextgen-asr-v4-ane")
        XCTAssertEqual(customEnsemble.providers.first?.displayName, "NextGen-ASR v4 (Pure ANE)")
        if customEnsemble.providers.count >= 2 {
            XCTAssertNotEqual(customEnsemble.providers[1].modelFamily, "nextgen-asr")
        }

        // Verify SpeechInputBackendOfflineProvider executes offline transcription against the injected backend.
        let tmpWAV = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-offline-bridge-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: tmpWAV) }
        try PCM16WAVEncoder.encode16kHzMonoWAV(samples: [Float](repeating: 0.05, count: 1600), sourceSampleRate: 16_000)
            .write(to: tmpWAV)
        let bridgedTranscript = try await customEnsemble.providers[0].transcribe(wavURL: tmpWAV, contextualVocabulary: ["Skydive"])
        XCTAssertEqual(bridgedTranscript, "Next generation ASR works.")

        // Verify SkydiveOrchestrator automatically binds its live speechInput as curator model #1.
        let orchestrator = await MainActor.run {
            SkydiveOrchestrator(
                backend: MockStochasticNoopBackend(),
                speechInput: customBackend,
                speechOutput: MockSpeechOutputNoop()
            )
        }
        let curatorModels = await MainActor.run { orchestrator.datasetCurator.availableModelNames }
        XCTAssertEqual(curatorModels.first, "NextGen-ASR v4 (Pure ANE)")
    }
}

private actor MockFutureOfflineSpeechBackend: OfflineCapableSpeechInputBackend {
    nonisolated let backendName: String
    nonisolated let offlineModelID: String
    nonisolated let offlineModelFamily: String
    nonisolated let offlineDisplayName: String
    nonisolated let isOfflineTranscriptionAvailable = true
    private let transcript: String

    init(offlineModelID: String, offlineModelFamily: String, offlineDisplayName: String, transcript: String) {
        self.backendName = offlineDisplayName
        self.offlineModelID = offlineModelID
        self.offlineModelFamily = offlineModelFamily
        self.offlineDisplayName = offlineDisplayName
        self.transcript = transcript
    }

    func startListening(
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {}

    func stopListening() async {}

    func transcribeOfflineWAV(url: URL, contextualVocabulary: [String]) async throws -> String {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw OfflineASRError.missingAudioFile(url.path)
        }
        return transcript
    }
}

private struct MockStochasticNoopBackend: StochasticModelBackend {
    let backendName = "MockNoop"
    func checkHealth() async -> StochasticBackendStatus {
        StochasticBackendStatus(backendName: backendName, isAvailable: true, detail: "ok", activeModel: "mock")
    }
    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        throw StochasticBackendError.backendUnavailable("mock")
    }
}

private actor MockSpeechOutputNoop: SpeechOutputBackend {
    nonisolated let backendName = "MockTTS"
    var isSpeaking: Bool { false }
    func speak(_ text: String, rate: Float?) async {}
    func stopImmediately() async {}
}
