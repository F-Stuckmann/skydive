import Foundation

/// Lifecycle / curation status of a flagged transcription case in `Benchmarks/transcription_eval.jsonl`.
public enum TranscriptCurationStatus: String, Codable, Sendable, Equatable, CaseIterable {
    /// Newly flagged; multi-model ensemble pre-processing has not been run yet.
    case pendingPreprocess = "pending_preprocess"
    /// 2+ top ASR models aligned 100% on the transcript; pre-filled & ready for quick verification or batch approval.
    case preliminaryApproved = "preliminary_approved"
    /// Models disagreed, or fewer than 2 models produced a valid transcript; requires manual listening & editing.
    case needsManualReview = "needs_manual_review"
    /// Explicitly reviewed, selected, or edited & approved by the user.
    case approved = "approved"

    public var displayName: String {
        switch self {
        case .pendingPreprocess: return "Pending"
        case .preliminaryApproved: return "Preliminary Approved"
        case .needsManualReview: return "Needs Review"
        case .approved: return "Approved"
        }
    }

    public var isFineTuneEligible: Bool {
        switch self {
        case .approved, .preliminaryApproved:
            return true
        case .pendingPreprocess, .needsManualReview:
            return false
        }
    }
}

/// Output produced by one ASR model in the multi-model pre-processing ensemble.
public struct ModelTranscriptCandidate: Codable, Sendable, Equatable, Identifiable {
    public var id: String { modelID }

    public let modelID: String
    public let modelDisplayName: String
    public let transcript: String
    public let latencyMs: Double
    public let errorMessage: String?
    public let generatedAt: Date

    public init(
        modelID: String,
        modelDisplayName: String,
        transcript: String,
        latencyMs: Double = 0,
        errorMessage: String? = nil,
        generatedAt: Date = Date()
    ) {
        self.modelID = modelID
        self.modelDisplayName = modelDisplayName
        self.transcript = transcript
        self.latencyMs = latencyMs
        self.errorMessage = errorMessage
        self.generatedAt = generatedAt
    }

    public var isSuccess: Bool {
        errorMessage == nil && !transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }
}

/// Comparison strictness for checking 100% alignment across ensemble ASR models.
public enum TranscriptConsensusMode: String, Codable, Sendable, Equatable {
    /// Normalizes case, smart quotes/apostrophes, punctuation, and whitespace; every word token must match 100%.
    case normalizedWords = "normalized_words"
    /// Exact character-for-character match after trimming outer whitespace.
    case exactText = "exact_text"
}

/// Result of analyzing agreement across ensemble model candidates for a flagged audio sample.
public struct TranscriptConsensusResult: Codable, Sendable, Equatable {
    public let isUnanimous: Bool
    public let consensusTranscript: String?
    public let consensusRepresentativeModelID: String?
    public let agreementRatio: Double
    public let matchingModelCount: Int
    public let succeededModelCount: Int
    public let totalModelCount: Int
    public let recommendedStatus: TranscriptCurationStatus
    public let summary: String

    public init(
        isUnanimous: Bool,
        consensusTranscript: String?,
        consensusRepresentativeModelID: String?,
        agreementRatio: Double,
        matchingModelCount: Int,
        succeededModelCount: Int,
        totalModelCount: Int,
        recommendedStatus: TranscriptCurationStatus,
        summary: String
    ) {
        self.isUnanimous = isUnanimous
        self.consensusTranscript = consensusTranscript
        self.consensusRepresentativeModelID = consensusRepresentativeModelID
        self.agreementRatio = agreementRatio
        self.matchingModelCount = matchingModelCount
        self.succeededModelCount = succeededModelCount
        self.totalModelCount = totalModelCount
        self.recommendedStatus = recommendedStatus
        self.summary = summary
    }
}

/// Pure, deterministic analyzer that checks whether 2+ ensemble ASR models align 100% on a transcript.
public enum TranscriptConsensusAnalyzer {
    /// Canonical normalization for word-level 100% alignment:
    /// - normalizes curly apostrophes/quotes & dashes
    /// - preserves inner contractions (`let's` != `lets` or stays consistent across models)
    /// - strips surrounding/standalone punctuation, lowercases, and collapses whitespace
    public static func normalizeForComparison(
        _ text: String,
        mode: TranscriptConsensusMode = .normalizedWords
    ) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }

        let unifiedQuotes = trimmed
            .replacingOccurrences(of: "\u{2019}", with: "'")
            .replacingOccurrences(of: "\u{2018}", with: "'")
            .replacingOccurrences(of: "\u{201C}", with: "\"")
            .replacingOccurrences(of: "\u{201D}", with: "\"")
            .replacingOccurrences(of: "\u{2014}", with: " ")
            .replacingOccurrences(of: "\u{2013}", with: " ")

        switch mode {
        case .exactText:
            return unifiedQuotes
                .split(whereSeparator: \.isWhitespace)
                .joined(separator: " ")

        case .normalizedWords:
            let lower = unifiedQuotes.lowercased()
            var tokens: [String] = []
            var current = ""

            func flushCurrent() {
                let cleaned = current.trimmingCharacters(in: CharacterSet(charactersIn: "'-"))
                if !cleaned.isEmpty {
                    tokens.append(cleaned)
                }
                current.removeAll(keepingCapacity: true)
            }

            for scalar in lower.unicodeScalars {
                if CharacterSet.alphanumerics.contains(scalar) || scalar == "'" {
                    current.unicodeScalars.append(scalar)
                } else if scalar == "-" {
                    // Treat hyphenated compounds ("call-up" vs "call up") as separate word tokens so
                    // hyphenation style alone doesn't mask or invent words, while preserving both tokens.
                    flushCurrent()
                } else {
                    flushCurrent()
                }
            }
            flushCurrent()
            return tokens.joined(separator: " ")
        }
    }

    /// Evaluates model candidates and classifies as `.preliminaryApproved` iff at least
    /// `minimumModelsForApproval` (default: 2) models succeeded AND 100% of succeeded models align.
    /// Otherwise classifies as `.needsManualReview`.
    public static func evaluate(
        candidates: [ModelTranscriptCandidate],
        mode: TranscriptConsensusMode = .normalizedWords,
        minimumModelsForApproval: Int = 2
    ) -> TranscriptConsensusResult {
        let minRequired = max(2, minimumModelsForApproval)
        let total = candidates.count
        let succeeded = candidates.filter(\.isSuccess)

        guard !succeeded.isEmpty else {
            return TranscriptConsensusResult(
                isUnanimous: false,
                consensusTranscript: nil,
                consensusRepresentativeModelID: nil,
                agreementRatio: 0.0,
                matchingModelCount: 0,
                succeededModelCount: 0,
                totalModelCount: total,
                recommendedStatus: .needsManualReview,
                summary: total == 0
                    ? "No ensemble models configured — manual review required"
                    : "0/\(total) models produced a transcript — manual review required"
            )
        }

        var buckets: [String: [ModelTranscriptCandidate]] = [:]
        var bucketOrder: [String] = []
        for candidate in succeeded {
            let key = normalizeForComparison(candidate.transcript, mode: mode)
            guard !key.isEmpty else { continue }
            if buckets[key] == nil {
                bucketOrder.append(key)
            }
            buckets[key, default: []].append(candidate)
        }

        let validCount = buckets.values.reduce(0) { $0 + $1.count }
        guard validCount > 0 else {
            return TranscriptConsensusResult(
                isUnanimous: false,
                consensusTranscript: nil,
                consensusRepresentativeModelID: nil,
                agreementRatio: 0.0,
                matchingModelCount: 0,
                succeededModelCount: 0,
                totalModelCount: total,
                recommendedStatus: .needsManualReview,
                summary: "All model outputs were empty or punctuation-only — manual review required"
            )
        }

        let largestBucketKey = bucketOrder.max { lhs, rhs in
            (buckets[lhs]?.count ?? 0) < (buckets[rhs]?.count ?? 0)
        } ?? bucketOrder[0]
        let largestBucket = buckets[largestBucketKey] ?? []
        let matchingCount = largestBucket.count
        let ratio = Double(matchingCount) / Double(validCount)

        if validCount < minRequired {
            return TranscriptConsensusResult(
                isUnanimous: false,
                consensusTranscript: nil,
                consensusRepresentativeModelID: nil,
                agreementRatio: ratio,
                matchingModelCount: matchingCount,
                succeededModelCount: validCount,
                totalModelCount: total,
                recommendedStatus: .needsManualReview,
                summary: "Only \(validCount)/\(total) model succeeded (need >=\(minRequired) for auto-consensus) — manual review required"
            )
        }

        let isUnanimous = (buckets.count == 1) && (matchingCount == validCount)
        if isUnanimous {
            let best = chooseBestFormattedRepresentative(from: largestBucket)
            let suffix = (validCount < total) ? " (\(total - validCount) failed)" : ""
            return TranscriptConsensusResult(
                isUnanimous: true,
                consensusTranscript: best.transcript.trimmingCharacters(in: .whitespacesAndNewlines),
                consensusRepresentativeModelID: best.modelID,
                agreementRatio: 1.0,
                matchingModelCount: matchingCount,
                succeededModelCount: validCount,
                totalModelCount: total,
                recommendedStatus: .preliminaryApproved,
                summary: "\(validCount)/\(validCount) models aligned 100%\(suffix) — preliminary approved"
            )
        }

        return TranscriptConsensusResult(
            isUnanimous: false,
            consensusTranscript: nil,
            consensusRepresentativeModelID: nil,
            agreementRatio: ratio,
            matchingModelCount: matchingCount,
            succeededModelCount: validCount,
            totalModelCount: total,
            recommendedStatus: .needsManualReview,
            summary: "\(matchingCount)/\(validCount) models agreed (\(buckets.count) distinct transcripts) — manual review required"
        )
    }

    /// Picks the cleanest cased & punctuated surface form among 100%-aligned candidates.
    private static func chooseBestFormattedRepresentative(
        from candidates: [ModelTranscriptCandidate]
    ) -> ModelTranscriptCandidate {
        let scored = candidates.enumerated().map { idx, candidate -> (score: Int, idx: Int, candidate: ModelTranscriptCandidate) in
            let text = candidate.transcript.trimmingCharacters(in: .whitespacesAndNewlines)
            var score = 0
            if let first = text.first, first.isUppercase { score += 3 }
            if let last = text.last, [".", "?", "!"].contains(last) { score += 3 }
            // Prefer transcripts with mixed-case technical terms (e.g. Colab, Skydive, Qwen3)
            let uppercaseCount = text.filter(\.isUppercase).count
            if uppercaseCount >= 2 && uppercaseCount < text.count { score += 2 }
            return (score, idx, candidate)
        }
        return scored.max { lhs, rhs in
            if lhs.score != rhs.score { return lhs.score < rhs.score }
            return lhs.idx > rhs.idx
        }?.candidate ?? candidates[0]
    }
}

// MARK: - Offline Multi-Model ASR Ensemble Providers

public struct OfflineTranscriptionRequest: Sendable, Equatable {
    public let caseID: String
    public let wavURL: URL
    public let contextualVocabulary: [String]

    public init(caseID: String, wavURL: URL, contextualVocabulary: [String] = []) {
        self.caseID = caseID
        self.wavURL = wavURL
        self.contextualVocabulary = contextualVocabulary
    }
}

/// Canonical abstraction for an offline ASR model participating in flagged-dataset consensus pre-processing.
public protocol OfflineTranscriptionModelProvider: Sendable {
    var modelID: String { get }
    var modelFamily: String { get }
    var displayName: String { get }
    var isAvailable: Bool { get }

    func transcribe(wavURL: URL, contextualVocabulary: [String]) async throws -> String
    func transcribeBatch(_ requests: [OfflineTranscriptionRequest]) async -> [String: Result<(transcript: String, latencyMs: Double), Error>]
}

public extension OfflineTranscriptionModelProvider {
    var modelFamily: String { modelID }

    func transcribeBatch(_ requests: [OfflineTranscriptionRequest]) async -> [String: Result<(transcript: String, latencyMs: Double), Error>] {
        let clock = ContinuousClock()
        var results: [String: Result<(transcript: String, latencyMs: Double), Error>] = [:]
        for req in requests {
            let start = clock.now
            do {
                let text = try await transcribe(wavURL: req.wavURL, contextualVocabulary: req.contextualVocabulary)
                let dur = clock.now - start
                let ms = Double(dur.components.seconds) * 1000.0 + Double(dur.components.attoseconds) / 1e15
                results[req.caseID] = .success((text, ms))
            } catch {
                results[req.caseID] = .failure(error)
            }
        }
        return results
    }
}

public enum OfflineASRError: Error, Sendable, LocalizedError {
    case modelUnavailable(String)
    case missingAudioFile(String)
    case processFailed(String)
    case invalidOutput(String)

    public var errorDescription: String? {
        switch self {
        case .modelUnavailable(let detail): return "ASR model unavailable: \(detail)"
        case .missingAudioFile(let path): return "Audio WAV not found: \(path)"
        case .processFailed(let detail): return "ASR worker failed: \(detail)"
        case .invalidOutput(let detail): return "Invalid ASR worker output: \(detail)"
        }
    }
}

/// Canonical adapter exposing any `OfflineCapableSpeechInputBackend` (including Skydive's live
/// pre-warmed `speechInput` actor) as an `OfflineTranscriptionModelProvider` without hardcoding model versions.
public struct SpeechInputBackendOfflineProvider: OfflineTranscriptionModelProvider {
    private let backend: any OfflineCapableSpeechInputBackend

    public init(backend: any OfflineCapableSpeechInputBackend) {
        self.backend = backend
    }

    public var modelID: String { backend.offlineModelID }
    public var modelFamily: String { backend.offlineModelFamily }
    public var displayName: String { backend.offlineDisplayName }
    public var isAvailable: Bool { backend.isOfflineTranscriptionAvailable }

    public func transcribe(wavURL: URL, contextualVocabulary: [String]) async throws -> String {
        try await backend.transcribeOfflineWAV(url: wavURL, contextualVocabulary: contextualVocabulary)
    }
}

/// Native Swift, 0% GPU Pure ANE / Hybrid Qwen3-ASR-1.7B provider with contextual vocabulary biasing.
public final class Qwen3ASRModelProvider: OfflineTranscriptionModelProvider, @unchecked Sendable {
    public let modelID = "qwen3-asr-1.7b"
    public let modelFamily = "qwen3-asr"
    public let displayName: String
    private let configuration: Qwen3ASRConfiguration?
    private let backend: Qwen3ASRHybridBackend?

    public init(backend: Qwen3ASRHybridBackend) {
        self.configuration = backend.configuration
        self.backend = backend
        self.displayName = backend.offlineDisplayName
    }

    public init(environment: [String: String] = ProcessInfo.processInfo.environment) {
        let cfg = Qwen3ASRConfiguration.fromEnvironment(environment)
        self.configuration = cfg
        if let cfg {
            let live = Qwen3ASRHybridBackend(configuration: cfg)
            self.backend = live
            self.displayName = live.offlineDisplayName
        } else {
            self.backend = nil
            self.displayName = "Qwen3-ASR-1.7B (ANE)"
        }
    }

    public var isAvailable: Bool {
        backend?.isOfflineTranscriptionAvailable ?? false
    }

    public func transcribe(wavURL: URL, contextualVocabulary: [String]) async throws -> String {
        guard let backend else {
            throw OfflineASRError.modelUnavailable("Qwen3-ASR-1.7B ANE artifacts not found")
        }
        return try await backend.transcribeOfflineWAV(url: wavURL, contextualVocabulary: contextualVocabulary)
    }
}

/// Shared helper to execute self-contained Python batch ASR workers cleanly off the main thread.
private enum PythonASRSubprocessRunner {
    struct WorkerResultRow: Decodable {
        let id: String
        let text: String?
        let latencyMs: Double?
        let error: String?
    }

    static func runBatch(
        pythonExecutable: String,
        script: String,
        payload: [String: Any],
        extraEnvironment: [String: String] = [:]
    ) async throws -> [String: Result<(transcript: String, latencyMs: Double), Error>] {
        let payloadData = try JSONSerialization.data(withJSONObject: payload)
        return try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    let process = Process()
                    process.executableURL = URL(fileURLWithPath: pythonExecutable)
                    process.arguments = ["-c", script]

                    var env = ProcessInfo.processInfo.environment
                    env["PYTHONUNBUFFERED"] = "1"
                    env["TOKENIZERS_PARALLELISM"] = "false"
                    // Ensure Homebrew/local tools remain discoverable when launched from macOS LaunchAgent / .app bundle.
                    let existingPath = env["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin"
                    let requiredPaths = ["/opt/homebrew/bin", "/usr/local/bin"]
                    let missingPaths = requiredPaths.filter { !existingPath.split(separator: ":").contains(Substring($0)) }
                    if !missingPaths.isEmpty {
                        env["PATH"] = (missingPaths + [existingPath]).joined(separator: ":")
                    }
                    for (k, v) in extraEnvironment {
                        env[k] = v
                    }
                    process.environment = env

                    let inPipe = Pipe()
                    let outPipe = Pipe()
                    let errPipe = Pipe()
                    process.standardInput = inPipe
                    process.standardOutput = outPipe
                    process.standardError = errPipe

                    try process.run()
                    inPipe.fileHandleForWriting.write(payloadData)
                    try? inPipe.fileHandleForWriting.close()

                    let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
                    let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
                    process.waitUntilExit()

                    let outText = String(decoding: outData, as: UTF8.self)
                    let errText = String(decoding: errData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)

                    // Find last JSON line emitted by worker (resilient to third-party stdout noise).
                    let jsonLine = outText
                        .components(separatedBy: .newlines)
                        .reversed()
                        .first { $0.trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("[") }

                    guard process.terminationStatus == 0, let jsonLine, let jsonData = jsonLine.data(using: .utf8) else {
                        let detail = errText.isEmpty ? "exit \(process.terminationStatus)" : String(errText.suffix(400))
                        continuation.resume(throwing: OfflineASRError.processFailed(detail))
                        return
                    }

                    let rows = try JSONDecoder().decode([WorkerResultRow].self, from: jsonData)
                    var map: [String: Result<(transcript: String, latencyMs: Double), Error>] = [:]
                    for row in rows {
                        if let err = row.error, !err.isEmpty {
                            map[row.id] = .failure(OfflineASRError.processFailed(err))
                        } else {
                            let text = (row.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                            map[row.id] = .success((text, row.latencyMs ?? 0))
                        }
                    }
                    continuation.resume(returning: map)
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    static func resolveExecutable(candidates: [String]) -> String? {
        let fm = FileManager.default
        for raw in candidates {
            let expanded = (raw as NSString).expandingTildeInPath
            if !expanded.isEmpty, fm.isExecutableFile(atPath: expanded) {
                return expanded
            }
        }
        return nil
    }

    static func hasCachedHFModel(_ repoID: String) -> Bool {
        let slug = "models--" + repoID.replacingOccurrences(of: "/", with: "--")
        let hub = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/huggingface/hub")
            .appendingPathComponent(slug)
            .appendingPathComponent("snapshots")
        guard let entries = try? FileManager.default.contentsOfDirectory(atPath: hub.path) else {
            return false
        }
        return !entries.isEmpty
    }
}

/// Fallback OpenAI / MLX on Apple Silicon: Whisper Large v3 (with contextual `initial_prompt`).
public struct WhisperLargeV3MLXProvider: OfflineTranscriptionModelProvider {
    public let modelID: String
    public let modelFamily = "whisper"
    public let displayName: String
    public let pythonPath: String?
    public let hfRepoID: String
    public let isCachedLocally: Bool

    public init(environment: [String: String] = ProcessInfo.processInfo.environment) {
        let envPython = environment["SKYDIVE_WHISPER_PYTHON"] ?? ""
        self.pythonPath = PythonASRSubprocessRunner.resolveExecutable(candidates: [
            envPython,
            "~/.config/opencode/whisper-venv/bin/python3",
        ])

        let preferredRepo = environment["SKYDIVE_WHISPER_CURATION_MODEL"]
            ?? (PythonASRSubprocessRunner.hasCachedHFModel("mlx-community/whisper-large-v3-mlx")
                ? "mlx-community/whisper-large-v3-mlx"
                : "mlx-community/whisper-large-v3-turbo")
        self.hfRepoID = preferredRepo
        self.isCachedLocally = PythonASRSubprocessRunner.hasCachedHFModel(preferredRepo)
        let isTurbo = preferredRepo.localizedCaseInsensitiveContains("turbo")
        self.modelID = isTurbo ? "whisper-large-v3-turbo-mlx" : "whisper-large-v3-mlx"
        self.displayName = isTurbo ? "Whisper Large v3 Turbo (MLX)" : "Whisper Large v3 (MLX)"
    }

    public var isAvailable: Bool {
        pythonPath != nil && isCachedLocally
    }

    public func transcribe(wavURL: URL, contextualVocabulary: [String]) async throws -> String {
        let batch = await transcribeBatch([
            OfflineTranscriptionRequest(caseID: "single", wavURL: wavURL, contextualVocabulary: contextualVocabulary),
        ])
        switch batch["single"] {
        case .success(let value): return value.transcript
        case .failure(let err): throw err
        case .none: throw OfflineASRError.invalidOutput("No response for single Whisper request")
        }
    }

    public func transcribeBatch(_ requests: [OfflineTranscriptionRequest]) async -> [String: Result<(transcript: String, latencyMs: Double), Error>] {
        guard let pythonPath else {
            return Dictionary(uniqueKeysWithValues: requests.map {
                ($0.caseID, .failure(OfflineASRError.modelUnavailable("mlx_whisper venv python not found")))
            })
        }

        let itemsPayload: [[String: Any]] = requests.map { req in
            let prompt = TechnicalVocabularyPromptBuilder.buildInitialPrompt(contextualStrings: req.contextualVocabulary)
            return [
                "id": req.caseID,
                "wav": req.wavURL.path,
                "initial_prompt": prompt,
            ]
        }

        let script = """
        import json, os, sys, time, wave
        os.environ["HF_HUB_OFFLINE"] = "1"
        import numpy as np
        import mlx_whisper

        def load_audio_no_ffmpeg(wav_path):
            try:
                with wave.open(wav_path, "rb") as wf:
                    sr = wf.getframerate()
                    ch = wf.getnchannels()
                    sw = wf.getsampwidth()
                    if sw == 2 and sr == 16000:
                        raw = wf.readframes(wf.getnframes())
                        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                        if ch > 1:
                            pcm = pcm.reshape(-1, ch).mean(axis=1)
                        return pcm
            except Exception:
                pass
            return wav_path

        req = json.loads(sys.stdin.read())
        repo = req["repo"]
        results = []
        for item in req["items"]:
            t0 = time.perf_counter()
            try:
                kwargs = {"path_or_hf_repo": repo}
                prompt = (item.get("initial_prompt") or "").strip()
                if prompt:
                    kwargs["initial_prompt"] = prompt
                audio_input = load_audio_no_ffmpeg(item["wav"])
                res = mlx_whisper.transcribe(audio_input, **kwargs)
                text = (res.get("text") or "").strip()
                results.append({"id": item["id"], "text": text, "latencyMs": (time.perf_counter() - t0) * 1000.0})
            except Exception as exc:
                results.append({"id": item["id"], "error": str(exc), "latencyMs": (time.perf_counter() - t0) * 1000.0})
        print(json.dumps(results), flush=True)
        """

        do {
            return try await PythonASRSubprocessRunner.runBatch(
                pythonExecutable: pythonPath,
                script: script,
                payload: ["repo": hfRepoID, "items": itemsPayload],
                extraEnvironment: ["HF_HUB_OFFLINE": "1"]
            )
        } catch {
            return Dictionary(uniqueKeysWithValues: requests.map { ($0.caseID, .failure(error)) })
        }
    }
}

/// Model 3 & Optional 4 (NVIDIA NeMo FastConformer via local `onnx_asr` int8):
/// - `nemo-canary-1b-v2` (NVIDIA Canary-1B-v2)
/// - `nemo-parakeet-tdt-0.6b-v2` (NVIDIA Parakeet-TDT-0.6B-v2)
public struct ONNXASRModelProvider: OfflineTranscriptionModelProvider {
    public let modelID: String
    public let modelFamily: String
    public let displayName: String
    public let onnxModelName: String
    public let hfCacheRepoID: String
    public let quantization: String
    public let pythonPath: String?

    public init(
        modelID: String,
        modelFamily: String? = nil,
        displayName: String,
        onnxModelName: String,
        hfCacheRepoID: String,
        quantization: String = "int8",
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) {
        self.modelID = modelID
        self.modelFamily = modelFamily ?? String(modelID.split(separator: "-").first ?? Substring(modelID))
        self.displayName = displayName
        self.onnxModelName = onnxModelName
        self.hfCacheRepoID = hfCacheRepoID
        self.quantization = quantization
        let envPython = environment["SKYDIVE_ONNX_ASR_PYTHON"] ?? ""
        self.pythonPath = PythonASRSubprocessRunner.resolveExecutable(candidates: [
            envPython,
            "~/.config/opencode/parakeet-stt/.venv/bin/python3",
        ])
    }

    public static func canary1Bv2(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> ONNXASRModelProvider {
        ONNXASRModelProvider(
            modelID: "canary-1b-v2",
            displayName: "NVIDIA Canary-1B-v2 (ONNX)",
            onnxModelName: "nemo-canary-1b-v2",
            hfCacheRepoID: "istupakov/canary-1b-v2-onnx",
            quantization: "int8",
            environment: environment
        )
    }

    public static func parakeetTDT06Bv2(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> ONNXASRModelProvider {
        ONNXASRModelProvider(
            modelID: "parakeet-tdt-0.6b-v2",
            displayName: "NVIDIA Parakeet-TDT-0.6B-v2 (ONNX)",
            onnxModelName: "nemo-parakeet-tdt-0.6b-v2",
            hfCacheRepoID: "istupakov/parakeet-tdt-0.6b-v2-onnx",
            quantization: "int8",
            environment: environment
        )
    }

    public var isAvailable: Bool {
        pythonPath != nil && PythonASRSubprocessRunner.hasCachedHFModel(hfCacheRepoID)
    }

    public func transcribe(wavURL: URL, contextualVocabulary: [String]) async throws -> String {
        let batch = await transcribeBatch([
            OfflineTranscriptionRequest(caseID: "single", wavURL: wavURL, contextualVocabulary: contextualVocabulary),
        ])
        switch batch["single"] {
        case .success(let value): return value.transcript
        case .failure(let err): throw err
        case .none: throw OfflineASRError.invalidOutput("No response for single onnx_asr request")
        }
    }

    public func transcribeBatch(_ requests: [OfflineTranscriptionRequest]) async -> [String: Result<(transcript: String, latencyMs: Double), Error>] {
        guard let pythonPath else {
            return Dictionary(uniqueKeysWithValues: requests.map {
                ($0.caseID, .failure(OfflineASRError.modelUnavailable("onnx_asr venv python not found")))
            })
        }

        let itemsPayload: [[String: Any]] = requests.map { req in
            ["id": req.caseID, "wav": req.wavURL.path]
        }

        let script = """
        import json, os, sys, time
        os.environ["HF_HUB_OFFLINE"] = "1"
        import onnx_asr

        req = json.loads(sys.stdin.read())
        model = onnx_asr.load_model(req["model"], quantization=req["quantization"])
        results = []
        for item in req["items"]:
            t0 = time.perf_counter()
            try:
                out = model.recognize(item["wav"])
                if isinstance(out, list):
                    text = " ".join(str(x) for x in out).strip()
                else:
                    text = str(out or "").strip()
                results.append({"id": item["id"], "text": text, "latencyMs": (time.perf_counter() - t0) * 1000.0})
            except Exception as exc:
                results.append({"id": item["id"], "error": str(exc), "latencyMs": (time.perf_counter() - t0) * 1000.0})
        print(json.dumps(results), flush=True)
        """

        do {
            return try await PythonASRSubprocessRunner.runBatch(
                pythonExecutable: pythonPath,
                script: script,
                payload: [
                    "model": onnxModelName,
                    "quantization": quantization,
                    "items": itemsPayload,
                ],
                extraEnvironment: ["HF_HUB_OFFLINE": "1"]
            )
        } catch {
            return Dictionary(uniqueKeysWithValues: requests.map { ($0.caseID, .failure(error)) })
        }
    }
}

/// Live progress update emitted during single or batch multi-model pre-processing.
public struct CurationPreprocessProgress: Sendable, Equatable {
    public let completedSteps: Int
    public let totalSteps: Int
    public let activeModelName: String
    public let message: String

    public init(completedSteps: Int, totalSteps: Int, activeModelName: String, message: String) {
        self.completedSteps = completedSteps
        self.totalSteps = totalSteps
        self.activeModelName = activeModelName
        self.message = message
    }

    public var fractionCompleted: Double {
        guard totalSteps > 0 else { return 0 }
        return min(1.0, max(0.0, Double(completedSteps) / Double(totalSteps)))
    }
}

/// Runs Skydive's current active local ASR model paired with the second-best available local ASR model
/// over flagged audio clips and computes 100% alignment consensus.
public struct TranscriptionEnsembleRunner: Sendable {
    public let providers: [any OfflineTranscriptionModelProvider]
    public let consensusMode: TranscriptConsensusMode
    public let minimumModelsForApproval: Int

    public init(
        providers: [any OfflineTranscriptionModelProvider],
        consensusMode: TranscriptConsensusMode = .normalizedWords,
        minimumModelsForApproval: Int = 2
    ) {
        self.providers = providers
        self.consensusMode = consensusMode
        self.minimumModelsForApproval = max(2, minimumModelsForApproval)
    }

    /// Pure, deterministic selector that picks up to `maxModels` available providers in priority order:
    /// 1. Deduplicates by `modelID` while keeping the highest-ranked entry (slot 0 = current active model).
    /// 2. First pass selects distinct `modelFamily` providers so the active model is cross-checked by the
    ///    second-best independent architecture (e.g. current Whisper ANE + Qwen3-ASR ANE).
    /// 3. Second pass fills any remaining slots with distinct-ID same-family variants only if fewer than
    ///    `maxModels` distinct families are installed on disk.
    public static func selectEnsembleProviders(
        from candidates: [any OfflineTranscriptionModelProvider],
        maxModels: Int = 2
    ) -> [any OfflineTranscriptionModelProvider] {
        let limit = max(1, maxModels)

        var dedupedAll: [any OfflineTranscriptionModelProvider] = []
        var seenAllIDs = Set<String>()
        for provider in candidates {
            if seenAllIDs.insert(provider.modelID).inserted {
                dedupedAll.append(provider)
            }
        }

        let available = dedupedAll.filter(\.isAvailable)
        guard !available.isEmpty else {
            return Array(dedupedAll.prefix(limit))
        }

        var selected: [any OfflineTranscriptionModelProvider] = []
        var selectedIDs = Set<String>()
        var selectedFamilies = Set<String>()

        // Pass 1: Highest-ranked providers across distinct model families (always keeps slot 0 = current active model).
        for provider in available {
            guard selected.count < limit else { break }
            if selectedFamilies.insert(provider.modelFamily).inserted {
                selected.append(provider)
                selectedIDs.insert(provider.modelID)
            }
        }

        // Pass 2: Fill remaining slots with alternate available variants if fewer than `limit` distinct families exist.
        if selected.count < limit {
            for provider in available {
                guard selected.count < limit else { break }
                if selectedIDs.insert(provider.modelID).inserted {
                    selected.append(provider)
                }
            }
        }

        return selected
    }

    /// Dynamically resolves Skydive's current active STT model plus the second-best available local STT model
    /// directly from `SpeechInputBackendFactory.makeRankedOfflineBackends(...)` (never hardcoded to an old model
    /// list). External ONNX/MLX providers are appended strictly as lower-priority fallbacks if fewer than
    /// `maxModels` native local backends are installed.
    public static func makeDefaultLocalEnsemble(
        activeSpeechBackend: (any SpeechInputBackend)? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        maxModels: Int = 2,
        memoryMode: SkydiveMemoryBudgetMode = .fullPerformance
    ) -> TranscriptionEnsembleRunner {
        let effectiveMaxModels = memoryMode.isLowMemory
            ? min(maxModels, memoryMode.maxCuratorEnsembleModels)
            : maxModels
        let nativeRanked: [any OfflineTranscriptionModelProvider] = SpeechInputBackendFactory
            .makeRankedOfflineBackends(
                activeBackend: activeSpeechBackend,
                environment: environment,
                memoryMode: memoryMode
            )
            .map { SpeechInputBackendOfflineProvider(backend: $0) }

        let fallbackExternal: [any OfflineTranscriptionModelProvider] = memoryMode.isLowMemory ? [] : [
            ONNXASRModelProvider.canary1Bv2(environment: environment),
            ONNXASRModelProvider.parakeetTDT06Bv2(environment: environment),
            WhisperLargeV3MLXProvider(environment: environment),
        ]

        let selected = selectEnsembleProviders(
            from: nativeRanked + fallbackExternal,
            maxModels: effectiveMaxModels
        )
        return TranscriptionEnsembleRunner(providers: selected)
    }

    public var activeModelNames: [String] {
        providers.map(\.displayName)
    }

    /// Runs every configured model across `requests` (batching per model so each model loads once)
    /// and returns per-case candidate arrays + consensus evaluation.
    public func runBatch(
        requests: [OfflineTranscriptionRequest],
        onProgress: (@Sendable (CurationPreprocessProgress) -> Void)? = nil
    ) async -> [String: (candidates: [ModelTranscriptCandidate], consensus: TranscriptConsensusResult)] {
        guard !requests.isEmpty else { return [:] }
        var candidatesByCase: [String: [ModelTranscriptCandidate]] = Dictionary(
            uniqueKeysWithValues: requests.map { ($0.caseID, []) }
        )

        let totalSteps = max(1, providers.count)
        for (idx, provider) in providers.enumerated() {
            onProgress?(
                CurationPreprocessProgress(
                    completedSteps: idx,
                    totalSteps: totalSteps,
                    activeModelName: provider.displayName,
                    message: "Running \(provider.displayName) on \(requests.count) clip\(requests.count == 1 ? "" : "s")..."
                )
            )
            let batchResults = await provider.transcribeBatch(requests)
            let now = Date()
            for req in requests {
                let candidate: ModelTranscriptCandidate
                switch batchResults[req.caseID] {
                case .success(let value):
                    let trimmed = value.transcript.trimmingCharacters(in: .whitespacesAndNewlines)
                    candidate = ModelTranscriptCandidate(
                        modelID: provider.modelID,
                        modelDisplayName: provider.displayName,
                        transcript: trimmed,
                        latencyMs: (value.latencyMs * 10.0).rounded() / 10.0,
                        errorMessage: trimmed.isEmpty ? "Model returned empty transcript" : nil,
                        generatedAt: now
                    )
                case .failure(let error):
                    candidate = ModelTranscriptCandidate(
                        modelID: provider.modelID,
                        modelDisplayName: provider.displayName,
                        transcript: "",
                        latencyMs: 0,
                        errorMessage: error.localizedDescription,
                        generatedAt: now
                    )
                case .none:
                    candidate = ModelTranscriptCandidate(
                        modelID: provider.modelID,
                        modelDisplayName: provider.displayName,
                        transcript: "",
                        latencyMs: 0,
                        errorMessage: "No output returned by \(provider.displayName)",
                        generatedAt: now
                    )
                }
                candidatesByCase[req.caseID, default: []].append(candidate)
            }
        }

        onProgress?(
            CurationPreprocessProgress(
                completedSteps: totalSteps,
                totalSteps: totalSteps,
                activeModelName: "Consensus",
                message: "Evaluating model alignment..."
            )
        )

        var output: [String: (candidates: [ModelTranscriptCandidate], consensus: TranscriptConsensusResult)] = [:]
        for req in requests {
            let candidates = candidatesByCase[req.caseID] ?? []
            let consensus = TranscriptConsensusAnalyzer.evaluate(
                candidates: candidates,
                mode: consensusMode,
                minimumModelsForApproval: minimumModelsForApproval
            )
            output[req.caseID] = (candidates, consensus)
        }
        return output
    }
}

// MARK: - Flagged Dataset Summary & Canonical Curator Actor

public struct FlaggedDatasetSummary: Codable, Sendable, Equatable {
    public let totalFlagged: Int
    public let pendingPreprocessCount: Int
    public let needsManualReviewCount: Int
    public let preliminaryApprovedCount: Int
    public let approvedCount: Int

    public init(
        totalFlagged: Int = 0,
        pendingPreprocessCount: Int = 0,
        needsManualReviewCount: Int = 0,
        preliminaryApprovedCount: Int = 0,
        approvedCount: Int = 0
    ) {
        self.totalFlagged = totalFlagged
        self.pendingPreprocessCount = pendingPreprocessCount
        self.needsManualReviewCount = needsManualReviewCount
        self.preliminaryApprovedCount = preliminaryApprovedCount
        self.approvedCount = approvedCount
    }

    public var actionableCount: Int {
        pendingPreprocessCount + needsManualReviewCount + preliminaryApprovedCount
    }

    public static func from(cases: [TranscriptionEvalCase]) -> FlaggedDatasetSummary {
        let flagged = cases.filter(\.isFlaggedCase)
        var pending = 0
        var review = 0
        var prelim = 0
        var approved = 0
        for item in flagged {
            switch item.effectiveCurationStatus {
            case .pendingPreprocess: pending += 1
            case .needsManualReview: review += 1
            case .preliminaryApproved: prelim += 1
            case .approved: approved += 1
            }
        }
        return FlaggedDatasetSummary(
            totalFlagged: flagged.count,
            pendingPreprocessCount: pending,
            needsManualReviewCount: review,
            preliminaryApprovedCount: prelim,
            approvedCount: approved
        )
    }
}

public enum FlaggedDatasetCurationError: Error, Sendable, Equatable, LocalizedError {
    case caseNotFound(String)
    case audioMissing(String)
    case emptyExpectedTranscript
    case noEligibleCasesToExport

    public var errorDescription: String? {
        switch self {
        case .caseNotFound(let id):
            return "Flagged dataset item '\(id)' was not found."
        case .audioMissing(let id):
            return "Audio WAV file for '\(id)' is missing on disk."
        case .emptyExpectedTranscript:
            return "Cannot approve an item with an empty transcript."
        case .noEligibleCasesToExport:
            return "No approved or preliminary-approved flagged items are ready to export yet."
        }
    }
}

private final class EnsembleRunnerBox: @unchecked Sendable {
    private let lock = NSLock()
    private var runner: TranscriptionEnsembleRunner

    init(_ runner: TranscriptionEnsembleRunner) {
        self.runner = runner
    }

    func get() -> TranscriptionEnsembleRunner {
        lock.lock()
        defer { lock.unlock() }
        return runner
    }

    func set(_ newRunner: TranscriptionEnsembleRunner) {
        lock.lock()
        runner = newRunner
        lock.unlock()
    }
}

/// Canonical persistence & curation coordinator for flagged transcriptions across
/// `Benchmarks/transcription_eval.jsonl`, `Benchmarks/samples/flagged/<id>/`, and `InteractionFlightRecorder`.
public actor FlaggedDatasetCurator {
    public nonisolated let benchmarksDirectory: URL
    public let flightRecorder: InteractionFlightRecorder?
    private let runnerBox: EnsembleRunnerBox

    public nonisolated var ensembleRunner: TranscriptionEnsembleRunner {
        runnerBox.get()
    }

    public init(
        benchmarksDirectory: URL,
        flightRecorder: InteractionFlightRecorder? = nil,
        ensembleRunner: TranscriptionEnsembleRunner = .makeDefaultLocalEnsemble()
    ) {
        self.benchmarksDirectory = benchmarksDirectory
        self.flightRecorder = flightRecorder
        self.runnerBox = EnsembleRunnerBox(ensembleRunner)
    }

    public func replaceEnsembleRunner(_ newRunner: TranscriptionEnsembleRunner) {
        runnerBox.set(newRunner)
    }

    public nonisolated var datasetFileURL: URL {
        benchmarksDirectory.appendingPathComponent(FineTuneModality.transcription.benchmarkFileName)
    }

    public nonisolated var availableModelNames: [String] {
        ensembleRunner.activeModelNames
    }

    public func loadAllCases() throws -> [TranscriptionEvalCase] {
        guard FileManager.default.fileExists(atPath: datasetFileURL.path) else {
            return []
        }
        return try GoldenBenchmarks.loadJSONL(TranscriptionEvalCase.self, from: datasetFileURL)
    }

    public func loadFlaggedCases() throws -> [TranscriptionEvalCase] {
        let all = try loadAllCases()
        return all
            .filter(\.isFlaggedCase)
            .sorted { lhs, rhs in
                let lDate = lhs.flaggedAt ?? .distantPast
                let rDate = rhs.flaggedAt ?? .distantPast
                if lDate != rDate { return lDate > rDate }
                return lhs.id > rhs.id
            }
    }

    public func summary() throws -> FlaggedDatasetSummary {
        FlaggedDatasetSummary.from(cases: try loadAllCases())
    }

    /// Selectable audio track stored alongside a flagged transcription case.
    public enum FlaggedAudioTrack: String, CaseIterable, Sendable, Identifiable {
        case isolated = "isolated"
        case rawMic = "raw_mic"
        case systemOutput = "system_output"

        public var id: String { rawValue }

        public var displayName: String {
            switch self {
            case .isolated: return "STT Input"
            case .rawMic: return "Raw Mic"
            case .systemOutput: return "Speaker Audio"
            }
        }

        public var pinnedFileName: String {
            switch self {
            case .isolated: return "utterance.wav"
            case .rawMic: return "raw_mic.wav"
            case .systemOutput: return "system_output.wav"
            }
        }
    }

    /// Resolves the playable WAV URL for a flagged case (checking `Benchmarks/<relPath>`, absolute path,
    /// and `~/.skydive/logs/flagged/<interactionID>/utterance.wav` fallback).
    public nonisolated func resolveAudioURL(for evalCase: TranscriptionEvalCase) -> URL? {
        resolveAudioURL(for: evalCase, track: .isolated)
    }

    /// Resolves a specific audio track (`STT Input`, `Raw Mic`, or `Speaker Audio`) for a flagged case.
    public nonisolated func resolveAudioURL(
        for evalCase: TranscriptionEvalCase,
        track: FlaggedAudioTrack
    ) -> URL? {
        let fm = FileManager.default
        let rawRel: String?
        switch track {
        case .isolated:
            rawRel = evalCase.audioRelativePath
        case .rawMic:
            rawRel = evalCase.rawMicAudioRelativePath
        case .systemOutput:
            rawRel = evalCase.systemOutputAudioRelativePath
        }
        if let rel = rawRel?.trimmingCharacters(in: .whitespacesAndNewlines), !rel.isEmpty {
            if rel.hasPrefix("/") {
                let absURL = URL(fileURLWithPath: rel)
                if fm.fileExists(atPath: absURL.path) { return absURL }
            } else {
                let benchURL = benchmarksDirectory.appendingPathComponent(rel)
                if fm.fileExists(atPath: benchURL.path) { return benchURL }
            }
        }
        if let recorder = flightRecorder, let iid = evalCase.interactionIDFromFlaggedCase {
            let pinned = recorder.flaggedDirectoryURL
                .appendingPathComponent(iid)
                .appendingPathComponent(track.pinnedFileName)
            if fm.fileExists(atPath: pinned.path) { return pinned }
        }
        return nil
    }

    /// Returns all available audio tracks for a flagged case in canonical display order.
    public nonisolated func availableAudioTracks(for evalCase: TranscriptionEvalCase) -> [FlaggedAudioTrack] {
        FlaggedAudioTrack.allCases.filter { resolveAudioURL(for: evalCase, track: $0) != nil }
    }

    /// Runs the multi-model ASR ensemble on a single flagged case and persists candidates + alignment classification.
    @discardableResult
    public func preprocessCase(
        id: String,
        onProgress: (@Sendable (CurationPreprocessProgress) -> Void)? = nil
    ) async throws -> TranscriptionEvalCase {
        let updated = try await preprocessCases(ids: [id], onProgress: onProgress)
        guard let first = updated.first else {
            throw FlaggedDatasetCurationError.caseNotFound(id)
        }
        return first
    }

    /// Batch pre-processes all flagged items matching `statuses` (by default `.pendingPreprocess`,
    /// or also `.needsManualReview` when `includeNeedsReview == true`), loading each ASR model once.
    @discardableResult
    public func preprocessPendingCases(
        includeNeedsReview: Bool = false,
        onProgress: (@Sendable (CurationPreprocessProgress) -> Void)? = nil
    ) async throws -> [TranscriptionEvalCase] {
        let flagged = try loadFlaggedCases()
        let targetIDs = flagged
            .filter { item in
                let st = item.effectiveCurationStatus
                if st == .pendingPreprocess { return true }
                if includeNeedsReview && st == .needsManualReview { return true }
                return false
            }
            .map(\.id)
        guard !targetIDs.isEmpty else { return [] }
        return try await preprocessCases(ids: targetIDs, onProgress: onProgress)
    }

    /// Batch pre-processes the specified case IDs with the multi-model ensemble.
    @discardableResult
    public func preprocessCases(
        ids: [String],
        onProgress: (@Sendable (CurationPreprocessProgress) -> Void)? = nil
    ) async throws -> [TranscriptionEvalCase] {
        var all = try loadAllCases()
        let idSet = Set(ids)
        let targetCases = all.filter { idSet.contains($0.id) }
        guard !targetCases.isEmpty else {
            throw FlaggedDatasetCurationError.caseNotFound(ids.first ?? "")
        }

        var requests: [OfflineTranscriptionRequest] = []
        var missingAudioIDs = Set<String>()
        for item in targetCases {
            if let wavURL = resolveAudioURL(for: item) {
                requests.append(
                    OfflineTranscriptionRequest(
                        caseID: item.id,
                        wavURL: wavURL,
                        contextualVocabulary: item.contextualVocabulary
                    )
                )
            } else {
                missingAudioIDs.insert(item.id)
            }
        }

        let batchResults = await ensembleRunner.runBatch(requests: requests, onProgress: onProgress)
        let now = Date()
        var updatedCases: [TranscriptionEvalCase] = []

        for idx in all.indices where idSet.contains(all[idx].id) {
            let existing = all[idx]
            if missingAudioIDs.contains(existing.id) {
                let missingCandidate = ModelTranscriptCandidate(
                    modelID: "audio-check",
                    modelDisplayName: "Audio Check",
                    transcript: "",
                    latencyMs: 0,
                    errorMessage: "Audio WAV file missing at \(existing.audioRelativePath)",
                    generatedAt: now
                )
                let nextStatus: TranscriptCurationStatus = existing.effectiveCurationStatus == .approved
                    ? .approved
                    : .needsManualReview
                let updated = existing.withCurationUpdate(
                    expectedTranscript: existing.expectedTranscript,
                    userNote: existing.userNote,
                    needsGroundTruth: existing.expectedTranscript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                    curationStatus: nextStatus,
                    modelCandidates: [missingCandidate],
                    selectedCandidateModelID: existing.selectedCandidateModelID,
                    consensusAlignmentRatio: 0.0,
                    preprocessedAt: now,
                    reviewedAt: existing.reviewedAt
                )
                all[idx] = updated
                updatedCases.append(updated)
                continue
            }

            guard let result = batchResults[existing.id] else { continue }
            let consensus = result.consensus
            let preserveUserApproval = (existing.effectiveCurationStatus == .approved)
                && !existing.expectedTranscript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty

            let newStatus: TranscriptCurationStatus
            let newExpected: String
            let newSelectedModelID: String?
            let newNeedsGroundTruth: Bool

            if preserveUserApproval {
                newStatus = .approved
                newExpected = existing.expectedTranscript
                newSelectedModelID = existing.selectedCandidateModelID
                newNeedsGroundTruth = false
            } else if consensus.isUnanimous, let consensusText = consensus.consensusTranscript {
                newStatus = .preliminaryApproved
                newExpected = consensusText
                newSelectedModelID = consensus.consensusRepresentativeModelID
                newNeedsGroundTruth = false
            } else {
                newStatus = .needsManualReview
                newExpected = existing.expectedTranscript
                newSelectedModelID = existing.selectedCandidateModelID
                newNeedsGroundTruth = newExpected.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            }

            let updated = existing.withCurationUpdate(
                expectedTranscript: newExpected,
                userNote: existing.userNote,
                needsGroundTruth: newNeedsGroundTruth,
                curationStatus: newStatus,
                modelCandidates: result.candidates,
                selectedCandidateModelID: newSelectedModelID,
                consensusAlignmentRatio: consensus.agreementRatio,
                preprocessedAt: now,
                reviewedAt: existing.reviewedAt
            )
            all[idx] = updated
            updatedCases.append(updated)
        }

        try GoldenBenchmarks.writeJSONL(all, to: datasetFileURL)
        return updatedCases
    }

    /// Saves a user-edited or candidate-selected ground-truth transcript and classification status,
    /// syncing the expected transcript back to `InteractionFlightRecorder` when present.
    @discardableResult
    public func saveCuratedCase(
        id: String,
        expectedTranscript: String,
        status: TranscriptCurationStatus,
        selectedCandidateModelID: String? = nil,
        userNote: String? = nil
    ) async throws -> TranscriptionEvalCase {
        let trimmedExpected = expectedTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
        if status == .approved && trimmedExpected.isEmpty {
            throw FlaggedDatasetCurationError.emptyExpectedTranscript
        }

        var all = try loadAllCases()
        guard let idx = all.firstIndex(where: { $0.id == id }) else {
            throw FlaggedDatasetCurationError.caseNotFound(id)
        }

        let existing = all[idx]
        let trimmedNote = userNote?.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalizedNote: String? = (userNote != nil)
            ? (trimmedNote?.isEmpty == true ? nil : trimmedNote)
            : existing.userNote

        let now = Date()
        let updated = existing.withCurationUpdate(
            expectedTranscript: trimmedExpected,
            userNote: normalizedNote,
            needsGroundTruth: trimmedExpected.isEmpty,
            curationStatus: status,
            modelCandidates: existing.modelCandidates,
            selectedCandidateModelID: selectedCandidateModelID ?? existing.selectedCandidateModelID,
            consensusAlignmentRatio: existing.consensusAlignmentRatio,
            preprocessedAt: existing.preprocessedAt,
            reviewedAt: (status == .approved || status == .needsManualReview) ? now : existing.reviewedAt
        )
        all[idx] = updated
        try GoldenBenchmarks.writeJSONL(all, to: datasetFileURL)

        // Sync expected transcript back to flight recorder bundle (if this interaction exists there).
        if !trimmedExpected.isEmpty,
           let recorder = flightRecorder,
           let iid = existing.interactionIDFromFlaggedCase,
           await recorder.loadInteraction(idOrLatest: iid) != nil
        {
            // Pass benchmarksDirectory = nil so we don't overwrite the curation fields we just persisted.
            _ = try? await recorder.updateExpectedTranscript(
                interactionID: iid,
                expectedTranscript: trimmedExpected,
                benchmarksDirectory: nil
            )
        }

        return updated
    }

    /// Promotes every `.preliminaryApproved` flagged case (with non-empty transcript) to `.approved`.
    @discardableResult
    public func approveAllPreliminaryCases() async throws -> Int {
        var all = try loadAllCases()
        let now = Date()
        var promotedCount = 0

        for idx in all.indices {
            let item = all[idx]
            guard item.isFlaggedCase,
                  item.effectiveCurationStatus == .preliminaryApproved
            else {
                continue
            }
            let trimmed = item.expectedTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            all[idx] = item.withCurationUpdate(
                expectedTranscript: trimmed,
                userNote: item.userNote,
                needsGroundTruth: false,
                curationStatus: .approved,
                modelCandidates: item.modelCandidates,
                selectedCandidateModelID: item.selectedCandidateModelID,
                consensusAlignmentRatio: item.consensusAlignmentRatio,
                preprocessedAt: item.preprocessedAt,
                reviewedAt: now
            )
            promotedCount += 1
        }

        if promotedCount > 0 {
            try GoldenBenchmarks.writeJSONL(all, to: datasetFileURL)
        }
        return promotedCount
    }

    /// Permanently deletes a flagged case from `Benchmarks/transcription_eval.jsonl` and safely cleans up
    /// its copied audio under `Benchmarks/samples/flagged/<id>/` (and optionally its flight-recorder bundle).
    /// Returns `true` if the case existed and was removed, or `false` if not found.
    @discardableResult
    public func deleteCase(
        id: String,
        removePinnedAudio: Bool = true,
        removeFlightRecorderBundle: Bool = true
    ) async throws -> Bool {
        var all = try loadAllCases()
        guard let idx = all.firstIndex(where: { $0.id == id }) else {
            return false
        }
        let removed = all.remove(at: idx)
        try GoldenBenchmarks.writeJSONL(all, to: datasetFileURL)

        let fm = FileManager.default
        if removePinnedAudio {
            let flaggedSamplesRoot = benchmarksDirectory
                .appendingPathComponent("samples/flagged")
                .standardizedFileURL
            let rel = removed.audioRelativePath.trimmingCharacters(in: .whitespacesAndNewlines)
            if !rel.isEmpty, !rel.hasPrefix("/") {
                let candidateFile = benchmarksDirectory.appendingPathComponent(rel).standardizedFileURL
                let candidateDir = candidateFile.deletingLastPathComponent().standardizedFileURL
                // Strict path containment check: only delete directories strictly inside Benchmarks/samples/flagged/
                let rootPrefix = flaggedSamplesRoot.path.hasSuffix("/") ? flaggedSamplesRoot.path : flaggedSamplesRoot.path + "/"
                if candidateDir.path.hasPrefix(rootPrefix), fm.fileExists(atPath: candidateDir.path) {
                    try? fm.removeItem(at: candidateDir)
                }
            }
        }

        if removeFlightRecorderBundle,
           let recorder = flightRecorder,
           let iid = removed.interactionIDFromFlaggedCase
        {
            let flaggedRoot = recorder.flaggedDirectoryURL.standardizedFileURL
            let bundleDir = flaggedRoot.appendingPathComponent(iid).standardizedFileURL
            let rootPrefix = flaggedRoot.path.hasSuffix("/") ? flaggedRoot.path : flaggedRoot.path + "/"
            if bundleDir.path.hasPrefix(rootPrefix), fm.fileExists(atPath: bundleDir.path) {
                try? fm.removeItem(at: bundleDir)
            }
        }

        return true
    }

    /// Exports curated transcription cases (approved + optionally preliminary-approved) into MLX fine-tuning JSONL.
    public func exportCuratedFineTuningDataset(
        outputDirectory: URL,
        includePreliminaryApproved: Bool = true,
        includeGoldenCases: Bool = true,
        validationRatio: Double = 0.2
    ) throws -> MultiModalFineTuneSummary {
        let all = try loadAllCases()
        let eligible = all.filter { item in
            let text = item.expectedTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { return false }
            if !item.isFlaggedCase {
                return includeGoldenCases
            }
            switch item.effectiveCurationStatus {
            case .approved:
                return true
            case .preliminaryApproved:
                return includePreliminaryApproved
            case .pendingPreprocess, .needsManualReview:
                return false
            }
        }
        guard !eligible.isEmpty else {
            throw FlaggedDatasetCurationError.noEligibleCasesToExport
        }
        return try FineTuningExporter.exportAllModalities(
            outputDirectory: outputDirectory,
            validationRatio: validationRatio,
            modalities: [.transcription],
            transcriptionCases: eligible
        )
    }
}
