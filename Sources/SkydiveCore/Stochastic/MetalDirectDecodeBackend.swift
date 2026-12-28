import Foundation

/// Decode strategy supported by the native C++/Metal+ANE single-encoder `Qwen3-1.7B-Skydive` engine.
public enum MetalDecodeDraftMode: String, Codable, Sendable, Equatable {
    /// Canonical default: live concurrent `24 MiB` ANE SRAM pre-drafter overlapped beneath Metal GPU `B=2` exact-greedy verify.
    case hybridANEOverlapped = "hybrid_ane_overlapped"
    /// Lossless exact-greedy Metal GPU speculative verify without the background ANE SRAM drafter.
    case specB4 = "spec_b4"
    /// Exact greedy `batch=1` decode with 4-deep async command-buffer pipelining.
    case none

    public static func parse(_ raw: String?) -> MetalDecodeDraftMode {
        guard let normalized = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !normalized.isEmpty
        else {
            return .hybridANEOverlapped
        }
        switch normalized {
        case "hybrid_ane_overlapped", "hybrid", "overlapped", "default":
            return .hybridANEOverlapped
        case "spec_b4", "spec_b2", "specb4", "b4", "b2", "speculative":
            return .specB4
        case "none", "batch1", "b1", "greedy":
            return .none
        default:
            return .hybridANEOverlapped
        }
    }
}

/// Configuration for the native Single-Encoder Metal GPU + ANE Overlapped `Qwen3-1.7B-Skydive` decode engine.
public struct MetalDecodeBackendConfiguration: Sendable, Equatable {
    public static let defaultRelativeBinaryPath = ".build/qwen3_metal_single_encoder"
    public static let defaultRelativeWeightsPath = ".build/qwen3_skydive_w8_row.bin"
    public static let defaultRelativeQ4WeightsPath = ".build/qwen3_skydive_q4_g64.bin"
    public static let defaultRelativeBaseInstructQ4WeightsPath = ".build/qwen3_base_instruct_q4_g64.bin"
    public static let defaultRelativeTokenizerPath = "experiments/models/qwen3-1.7b-skydive-fused-bf16/tokenizer.json"

    public let binaryPath: String
    public let weightsPath: String
    public let tokenizerPath: String
    public let draftMode: MetalDecodeDraftMode
    public let timeoutSeconds: TimeInterval

    public init(
        binaryPath: String,
        weightsPath: String,
        tokenizerPath: String = MetalDecodeBackendConfiguration.resolveDefaultPath(
            MetalDecodeBackendConfiguration.defaultRelativeTokenizerPath
        ),
        draftMode: MetalDecodeDraftMode = .hybridANEOverlapped,
        timeoutSeconds: TimeInterval = 30.0
    ) {
        self.binaryPath = binaryPath
        self.weightsPath = weightsPath
        self.tokenizerPath = tokenizerPath
        self.draftMode = draftMode
        self.timeoutSeconds = max(0.05, timeoutSeconds)
    }

    public static func resolveDefaultPath(
        _ relativePath: String,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> String {
        SkydiveArtifactPaths.resolveLegacyPath(relativePath, environment: environment)
    }

    public static func forContextSummarizer(
        environment env: [String: String] = ProcessInfo.processInfo.environment
    ) -> MetalDecodeBackendConfiguration? {
        let rawBin = env["SKYDIVE_METAL_DECODE_BIN"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let binPath = (rawBin?.isEmpty == false) ? rawBin! : resolveDefaultPath(defaultRelativeBinaryPath, environment: env)
        guard FileManager.default.isExecutableFile(atPath: binPath) else { return nil }

        let rawWeights = env["SKYDIVE_CONTEXT_LLM_WEIGHTS"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let weightsPath: String
        if let rawWeights, !rawWeights.isEmpty {
            weightsPath = rawWeights
        } else {
            weightsPath = resolveDefaultPath(defaultRelativeBaseInstructQ4WeightsPath, environment: env)
        }
        guard FileManager.default.fileExists(atPath: weightsPath) else { return nil }

        let rawTok = env["SKYDIVE_CONTEXT_LLM_TOKENIZER"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let baseTok = resolveDefaultPath("experiments/models/qwen3-1.7b-4bit/tokenizer.json", environment: env)
        let tokPath: String
        if let rawTok, !rawTok.isEmpty {
            tokPath = rawTok
        } else if FileManager.default.fileExists(atPath: baseTok) {
            tokPath = baseTok
        } else {
            tokPath = resolveDefaultPath(defaultRelativeTokenizerPath, environment: env)
        }
        guard FileManager.default.fileExists(atPath: tokPath) else { return nil }

        return MetalDecodeBackendConfiguration(
            binaryPath: binPath,
            weightsPath: weightsPath,
            tokenizerPath: tokPath,
            draftMode: MetalDecodeDraftMode.parse(env["SKYDIVE_METAL_DRAFT_MODE"])
        )
    }

    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> MetalDecodeBackendConfiguration? {
        let rawBin = env["SKYDIVE_METAL_DECODE_BIN"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let rawWeights = env["SKYDIVE_METAL_DECODE_WEIGHTS"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let rawTokenizer = env["SKYDIVE_METAL_DECODE_TOKENIZER"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let rawPrefer = env["SKYDIVE_PREFER_METAL_DECODE"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let explicitPrefer = rawPrefer == "1" || rawPrefer == "true"

        let binPath = (rawBin?.isEmpty == false) ? rawBin! : resolveDefaultPath(defaultRelativeBinaryPath, environment: env)
        let quantPref = env["SKYDIVE_METAL_DECODE_QUANT"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let defaultWeightsPath: String = {
            if quantPref == "w8" || quantPref == "int8" {
                return resolveDefaultPath(defaultRelativeWeightsPath, environment: env)
            }
            let q4Candidate = resolveDefaultPath(defaultRelativeQ4WeightsPath, environment: env)
            if quantPref == "q4" || quantPref == "q4_g64" || FileManager.default.fileExists(atPath: q4Candidate) {
                return q4Candidate
            }
            let baseInstructCandidate = resolveDefaultPath(defaultRelativeBaseInstructQ4WeightsPath, environment: env)
            if FileManager.default.fileExists(atPath: baseInstructCandidate) {
                return baseInstructCandidate
            }
            return resolveDefaultPath(defaultRelativeWeightsPath, environment: env)
        }()
        let weightsPath = (rawWeights?.isEmpty == false) ? rawWeights! : defaultWeightsPath
        let tokenizerPath: String = {
            if let rawTokenizer, !rawTokenizer.isEmpty {
                return rawTokenizer
            }
            let primaryTok = resolveDefaultPath(defaultRelativeTokenizerPath, environment: env)
            if FileManager.default.fileExists(atPath: primaryTok) {
                return primaryTok
            }
            let baseTok = resolveDefaultPath("experiments/models/qwen3-1.7b-4bit/tokenizer.json", environment: env)
            if FileManager.default.fileExists(atPath: baseTok) {
                return baseTok
            }
            return primaryTok
        }()

        // Return nil if neither explicitly requested/configured nor present on disk.
        let hasExplicitPath = (rawBin?.isEmpty == false)
            || (rawWeights?.isEmpty == false)
            || (rawTokenizer?.isEmpty == false)
        let filesPresent = FileManager.default.isExecutableFile(atPath: binPath)
            && FileManager.default.fileExists(atPath: weightsPath)
            && FileManager.default.fileExists(atPath: tokenizerPath)
        guard explicitPrefer || hasExplicitPath || filesPresent else {
            return nil
        }

        let draftMode = MetalDecodeDraftMode.parse(env["SKYDIVE_METAL_DECODE_DRAFT_MODE"])
        let timeout: TimeInterval = {
            if let rawTimeout = env["SKYDIVE_METAL_DECODE_TIMEOUT"], let parsed = Double(rawTimeout), parsed > 0 {
                return parsed
            }
            return 30.0
        }()

        return MetalDecodeBackendConfiguration(
            binaryPath: binPath,
            weightsPath: weightsPath,
            tokenizerPath: tokenizerPath,
            draftMode: draftMode,
            timeoutSeconds: timeout
        )
    }
}

/// Typed errors emitted by `MetalDirectDecodeBackend`.
public enum MetalDirectDecodeError: Error, Sendable, Equatable, LocalizedError {
    case emptyPrompt
    case missingArtifacts(binaryPath: String, weightsPath: String)
    case processFailed(exitCode: Int32, detail: String)
    case malformedOutput(String)

    public var errorDescription: String? {
        switch self {
        case .emptyPrompt:
            return "Metal direct decode request contains an empty user prompt"
        case .missingArtifacts(let bin, let weights):
            return "Metal direct decode artifacts missing (binary: \(bin), weights: \(weights))"
        case .processFailed(let code, let detail):
            return "Metal direct decode process exited with status \(code): \(detail)"
        case .malformedOutput(let detail):
            return "Metal direct decode returned malformed output: \(detail)"
        }
    }
}

/// Raw execution payload returned by a `MetalDirectDecodeExecuting` implementation.
public struct MetalDecodeExecutionOutput: Sendable, Equatable {
    public let rawText: String
    public let decodeTokensPerSecond: Double
    public let effectiveBandwidthGBs: Double
    public let acceptedPerVerify: Double
    public let ttftMs: Double
    public let aneActive: Bool
    public let aneDraftStepMs: Double
    public let prefillCachedTokens: Int
    public let prefillComputedTokens: Int

    public init(
        rawText: String,
        decodeTokensPerSecond: Double,
        effectiveBandwidthGBs: Double,
        acceptedPerVerify: Double = 1.0,
        ttftMs: Double = 0.0,
        aneActive: Bool = false,
        aneDraftStepMs: Double = 0.0,
        prefillCachedTokens: Int = 0,
        prefillComputedTokens: Int = 0
    ) {
        self.rawText = rawText
        self.decodeTokensPerSecond = decodeTokensPerSecond
        self.effectiveBandwidthGBs = effectiveBandwidthGBs
        self.acceptedPerVerify = acceptedPerVerify
        self.ttftMs = ttftMs
        self.aneActive = aneActive
        self.aneDraftStepMs = aneDraftStepMs
        self.prefillCachedTokens = prefillCachedTokens
        self.prefillComputedTokens = prefillComputedTokens
    }
}

/// Telemetry snapshot recorded from the most recent single-encoder Metal GPU + ANE overlapped decode call.
public struct MetalDecodeInferenceMetrics: Codable, Sendable, Equatable {
    public let decodeTokensPerSecond: Double
    public let effectiveBandwidthGBs: Double
    public let acceptedPerVerify: Double
    public let ttftMs: Double
    public let totalLatencyMs: Double
    public let draftMode: MetalDecodeDraftMode
    public let aneActive: Bool
    public let aneDraftStepMs: Double
    public let prefillCachedTokens: Int
    public let prefillComputedTokens: Int

    public init(
        decodeTokensPerSecond: Double,
        effectiveBandwidthGBs: Double,
        acceptedPerVerify: Double,
        ttftMs: Double,
        totalLatencyMs: Double,
        draftMode: MetalDecodeDraftMode,
        aneActive: Bool = false,
        aneDraftStepMs: Double = 0.0,
        prefillCachedTokens: Int = 0,
        prefillComputedTokens: Int = 0
    ) {
        self.decodeTokensPerSecond = decodeTokensPerSecond
        self.effectiveBandwidthGBs = effectiveBandwidthGBs
        self.acceptedPerVerify = acceptedPerVerify
        self.ttftMs = ttftMs
        self.totalLatencyMs = totalLatencyMs
        self.draftMode = draftMode
        self.aneActive = aneActive
        self.aneDraftStepMs = aneDraftStepMs
        self.prefillCachedTokens = prefillCachedTokens
        self.prefillComputedTokens = prefillComputedTokens
    }
}

/// Injectable execution seam for `MetalDirectDecodeBackend` so unit tests verify all edge cases
/// deterministically without spawning GPU binaries inside the sandbox.
public protocol MetalDirectDecodeExecuting: Sendable {
    func isAvailable(configuration: MetalDecodeBackendConfiguration) async -> Bool
    func execute(
        configuration: MetalDecodeBackendConfiguration,
        request: StochasticGenerationRequest
    ) async throws -> MetalDecodeExecutionOutput
}

/// Actor-isolated warm persistent `--stdio` session manager for `.build/qwen3_metal_single_encoder`.
/// Eliminates model reload latency across turns, enforces hard per-request deadlines, and auto-respawns on crash.
private actor PersistentMetalStdioSession {
    private struct SessionKey: Equatable {
        let binaryPath: String
        let weightsPath: String
        let tokenizerPath: String
        let disableANE: Bool
    }

    private struct ActiveProcess {
        let key: SessionKey
        let process: Process
        let stdinHandle: FileHandle
        let stdoutHandle: FileHandle
        let stderrHandle: FileHandle
    }

    private var active: ActiveProcess?
    private var stdoutRemainder = Data()

    func shutdown() {
        guard let current = active else { return }
        active = nil
        stdoutRemainder.removeAll(keepingCapacity: false)
        try? current.stdinHandle.close()
        if current.process.isRunning {
            current.process.terminate()
        }
        try? current.stdoutHandle.close()
        try? current.stderrHandle.close()
    }

    func execute(
        configuration: MetalDecodeBackendConfiguration,
        request: StochasticGenerationRequest
    ) async throws -> MetalDecodeExecutionOutput {
        let key = SessionKey(
            binaryPath: configuration.binaryPath,
            weightsPath: configuration.weightsPath,
            tokenizerPath: configuration.tokenizerPath,
            disableANE: configuration.draftMode == .none
        )

        if let current = active, (current.key != key || !current.process.isRunning) {
            shutdown()
        }

        if active == nil {
            try await spawn(key: key, timeoutSeconds: configuration.timeoutSeconds)
        }

        guard let current = active else {
            throw MetalDirectDecodeError.processFailed(exitCode: -1, detail: "Failed to initialize stdio process")
        }

        let payload: [String: Any] = [
            "system_prompt": request.systemInstructions,
            "user_prompt": request.userPrompt,
            "max_tokens": max(1, request.maxTokens),
            "draft_mode": configuration.draftMode.rawValue,
        ]
        let jsonData: Data
        do {
            jsonData = try JSONSerialization.data(withJSONObject: payload, options: [])
        } catch {
            throw MetalDirectDecodeError.malformedOutput("Failed to serialize JSON request: \(error.localizedDescription)")
        }

        var lineData = jsonData
        lineData.append(0x0A)
        do {
            try current.stdinHandle.write(contentsOf: lineData)
        } catch {
            let errDetail = drainStderr(current.stderrHandle)
            let code = current.process.isRunning ? Int32(-1) : current.process.terminationStatus
            shutdown()
            throw MetalDirectDecodeError.processFailed(
                exitCode: code,
                detail: errDetail.isEmpty ? error.localizedDescription : errDetail
            )
        }

        let responseLine: String
        do {
            responseLine = try await readLineWithTimeout(
                handle: current.stdoutHandle,
                process: current.process,
                stderrHandle: current.stderrHandle,
                timeoutSeconds: configuration.timeoutSeconds
            )
        } catch {
            shutdown()
            throw error
        }

        guard let respData = responseLine.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: respData) as? [String: Any]
        else {
            throw MetalDirectDecodeError.malformedOutput("Invalid JSON response line from Metal stdio engine")
        }

        if let engineErr = obj["error"] as? String {
            throw MetalDirectDecodeError.malformedOutput("Metal stdio engine error: \(engineErr)")
        }

        guard let text = obj["text"] as? String else {
            throw MetalDirectDecodeError.malformedOutput("Missing decoded 'text' field in Metal stdio response")
        }

        let decodeTokS = (obj["decode_tok_s"] as? NSNumber)?.doubleValue ?? 0.0
        let bwGBs = (obj["effective_bw_gbs"] as? NSNumber)?.doubleValue ?? 0.0
        let accPerVerify = (obj["accepted_per_verify"] as? NSNumber)?.doubleValue ?? 1.0
        let ttftMs = (obj["ttft_ms"] as? NSNumber)?.doubleValue ?? 0.0
        let aneActive = (obj["ane_active"] as? NSNumber)?.boolValue ?? false
        let aneDraftMs = (obj["ane_draft_ms"] as? NSNumber)?.doubleValue ?? 0.0
        let prefillCached = (obj["prefill_cached_tokens"] as? NSNumber)?.intValue ?? 0
        let prefillComputed = (obj["prefill_computed_tokens"] as? NSNumber)?.intValue ?? 0

        return MetalDecodeExecutionOutput(
            rawText: text,
            decodeTokensPerSecond: decodeTokS,
            effectiveBandwidthGBs: bwGBs,
            acceptedPerVerify: accPerVerify,
            ttftMs: ttftMs,
            aneActive: aneActive,
            aneDraftStepMs: aneDraftMs,
            prefillCachedTokens: prefillCached,
            prefillComputedTokens: prefillComputed
        )
    }

    private func spawn(key: SessionKey, timeoutSeconds: TimeInterval) async throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: key.binaryPath)
        var args = [
            "--weights", key.weightsPath,
            "--tokenizer", key.tokenizerPath,
            "--stdio",
        ]
        if key.disableANE {
            args.append("--no-ane")
        }
        process.arguments = args

        let stdinPipe = Pipe()
        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()
        process.standardInput = stdinPipe
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe

        do {
            try process.run()
        } catch {
            throw MetalDirectDecodeError.processFailed(exitCode: -1, detail: error.localizedDescription)
        }

        active = ActiveProcess(
            key: key,
            process: process,
            stdinHandle: stdinPipe.fileHandleForWriting,
            stdoutHandle: stdoutPipe.fileHandleForReading,
            stderrHandle: stderrPipe.fileHandleForReading
        )
        stdoutRemainder.removeAll(keepingCapacity: false)

        let readyLine: String
        do {
            readyLine = try await readLineWithTimeout(
                handle: stdoutPipe.fileHandleForReading,
                process: process,
                stderrHandle: stderrPipe.fileHandleForReading,
                timeoutSeconds: timeoutSeconds
            )
        } catch {
            shutdown()
            throw error
        }

        guard let readyData = readyLine.data(using: .utf8),
              let readyObj = try? JSONSerialization.jsonObject(with: readyData) as? [String: Any],
              (readyObj["ready"] as? Bool) == true
        else {
            shutdown()
            throw MetalDirectDecodeError.malformedOutput("Metal stdio engine failed ready handshake: \(readyLine)")
        }
    }

    private func readLineWithTimeout(
        handle: FileHandle,
        process: Process,
        stderrHandle: FileHandle,
        timeoutSeconds: TimeInterval
    ) async throws -> String {
        if let buffered = popBufferedLine() {
            return buffered
        }

        let initialRemainder = stdoutRemainder
        stdoutRemainder.removeAll(keepingCapacity: true)

        let fd = handle.fileDescriptor
        enum ReadOutcome: Sendable {
            case line(String, Data)
            case eof
            case timedOut
        }

        let outcome: ReadOutcome = await withTaskGroup(of: ReadOutcome.self) { group in
            group.addTask {
                await Task.detached(priority: .userInitiated) {
                    var buffer = initialRemainder
                    var chunk = [UInt8](repeating: 0, count: 4096)
                    while true {
                        if let nl = buffer.firstIndex(of: 0x0A) {
                            let lineBytes = buffer.prefix(upTo: nl)
                            let rest = Data(buffer.suffix(from: buffer.index(after: nl)))
                            let str = String(decoding: lineBytes, as: UTF8.self)
                            return ReadOutcome.line(str, rest)
                        }
                        let n = Darwin.read(fd, &chunk, chunk.count)
                        if n > 0 {
                            buffer.append(contentsOf: chunk[0..<n])
                        } else if n == 0 {
                            if !buffer.isEmpty {
                                return ReadOutcome.line(String(decoding: buffer, as: UTF8.self), Data())
                            }
                            return ReadOutcome.eof
                        } else {
                            if errno == EINTR { continue }
                            return ReadOutcome.eof
                        }
                    }
                }.value
            }

            group.addTask {
                let ns = UInt64(max(0.05, timeoutSeconds) * 1_000_000_000.0)
                try? await Task.sleep(nanoseconds: ns)
                return ReadOutcome.timedOut
            }

            let first = await group.next() ?? .eof
            if case .timedOut = first {
                if process.isRunning {
                    process.terminate()
                }
            }
            group.cancelAll()
            return first
        }

        switch outcome {
        case .line(let line, let remainder):
            stdoutRemainder = remainder
            return line
        case .timedOut:
            throw StochasticBackendError.timeout(
                "Metal direct decode timed out after \(String(format: "%.2f", timeoutSeconds))s"
            )
        case .eof:
            if process.isRunning {
                process.waitUntilExit()
            }
            let errDetail = drainStderr(stderrHandle)
            let code = process.terminationStatus
            throw MetalDirectDecodeError.processFailed(
                exitCode: code,
                detail: errDetail.isEmpty ? "Unexpected EOF from Metal stdio engine" : errDetail
            )
        }
    }

    private func popBufferedLine() -> String? {
        guard let nl = stdoutRemainder.firstIndex(of: 0x0A) else { return nil }
        let lineData = stdoutRemainder.prefix(upTo: nl)
        stdoutRemainder = Data(stdoutRemainder.suffix(from: stdoutRemainder.index(after: nl)))
        return String(decoding: lineData, as: UTF8.self)
    }

    private func drainStderr(_ handle: FileHandle) -> String {
        let fd = handle.fileDescriptor
        let oldFlags = fcntl(fd, F_GETFL)
        _ = fcntl(fd, F_SETFL, oldFlags | O_NONBLOCK)
        defer { _ = fcntl(fd, F_SETFL, oldFlags) }
        var data = Data()
        var buf = [UInt8](repeating: 0, count: 1024)
        while true {
            let n = Darwin.read(fd, &buf, buf.count)
            if n > 0 {
                data.append(contentsOf: buf[0..<n])
            } else {
                break
            }
        }
        return String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// Default live zero-Python executor driving a warm persistent `.build/qwen3_metal_single_encoder --stdio`
/// process with built-in Qwen3 BPE tokenization and concurrent ANE SRAM + Metal GPU speculative overlap.
public final class LiveMetalDirectDecodeExecutor: MetalDirectDecodeExecuting, Sendable {
    private let session = PersistentMetalStdioSession()

    public init() {}

    public func shutdown() async {
        await session.shutdown()
    }

    public func isAvailable(configuration: MetalDecodeBackendConfiguration) async -> Bool {
        FileManager.default.isExecutableFile(atPath: configuration.binaryPath)
            && FileManager.default.fileExists(atPath: configuration.weightsPath)
            && FileManager.default.fileExists(atPath: configuration.tokenizerPath)
    }

    public func execute(
        configuration: MetalDecodeBackendConfiguration,
        request: StochasticGenerationRequest
    ) async throws -> MetalDecodeExecutionOutput {
        guard await isAvailable(configuration: configuration) else {
            throw MetalDirectDecodeError.missingArtifacts(
                binaryPath: configuration.binaryPath,
                weightsPath: configuration.weightsPath
            )
        }
        return try await session.execute(configuration: configuration, request: request)
    }
}

/// Canonical `StochasticModelBackend` backed by the single-encoder Metal GPU + ANE Overlapped
/// `Qwen3-1.7B-Skydive` engine (defaulting to `hybrid_ane_overlapped` zero-Python native execution).
public actor MetalDirectDecodeBackend: StochasticModelBackend {
    public nonisolated let backendName = "Metal Single-Encoder Direct (Qwen3-1.7B-Skydive W8/Q4)"
    public nonisolated let configuration: MetalDecodeBackendConfiguration
    private let executor: any MetalDirectDecodeExecuting
    private var latestMetrics: MetalDecodeInferenceMetrics?

    public init(
        configuration: MetalDecodeBackendConfiguration,
        executor: any MetalDirectDecodeExecuting = LiveMetalDirectDecodeExecutor()
    ) {
        self.configuration = configuration
        self.executor = executor
    }

    public func lastMetrics() -> MetalDecodeInferenceMetrics? {
        latestMetrics
    }

    public func checkHealth() async -> StochasticBackendStatus {
        let ready = await executor.isAvailable(configuration: configuration)
        let modelTag = configuration.weightsPath.lowercased().contains("q4")
            ? "Qwen3-1.7B-Skydive-Q4G64"
            : "Qwen3-1.7B-Skydive-W8"
        if ready {
            return StochasticBackendStatus(
                backendName: backendName,
                isAvailable: true,
                detail: "Single-encoder Metal+ANE decode ready (\(modelTag), \(configuration.draftMode.rawValue)) at \(configuration.binaryPath)",
                activeModel: modelTag
            )
        }
        return StochasticBackendStatus(
            backendName: backendName,
            isAvailable: false,
            detail: "Metal decode binary, packed weights, or tokenizer missing (\(configuration.binaryPath))",
            activeModel: nil
        )
    }

    public func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        if request.imageAttachment != nil {
            throw StochasticBackendError.backendUnavailable(
                "MetalDirectDecodeBackend is text-only; failing over to multimodal VLM backend for imageAttachment"
            )
        }

        let trimmedPrompt = request.userPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedPrompt.isEmpty else {
            throw MetalDirectDecodeError.emptyPrompt
        }

        let clock = ContinuousClock()
        let start = clock.now
        let output = try await executor.execute(configuration: configuration, request: request)

        let jsonString: String
        do {
            jsonString = try JSONPayloadExtractor.extractJSONObjectString(from: output.rawText)
        } catch {
            throw MetalDirectDecodeError.malformedOutput(error.localizedDescription)
        }

        guard let jsonData = jsonString.data(using: .utf8) else {
            throw MetalDirectDecodeError.malformedOutput("UTF-8 encoding failed for extracted JSON")
        }

        let decoded: T
        do {
            decoded = try JSONDecoder().decode(T.self, from: jsonData)
        } catch {
            throw StochasticBackendError.decodingFailed(
                "\(T.schemaName) decode failed from Metal direct output: \(error.localizedDescription)"
            )
        }

        let duration = start.duration(to: clock.now)
        let elapsedMs = Double(duration.components.seconds) * 1000.0
            + Double(duration.components.attoseconds) / 1e15

        latestMetrics = MetalDecodeInferenceMetrics(
            decodeTokensPerSecond: output.decodeTokensPerSecond,
            effectiveBandwidthGBs: output.effectiveBandwidthGBs,
            acceptedPerVerify: output.acceptedPerVerify,
            ttftMs: output.ttftMs,
            totalLatencyMs: elapsedMs,
            draftMode: configuration.draftMode,
            aneActive: output.aneActive,
            aneDraftStepMs: output.aneDraftStepMs,
            prefillCachedTokens: output.prefillCachedTokens,
            prefillComputedTokens: output.prefillComputedTokens
        )

        return decoded
    }
}
