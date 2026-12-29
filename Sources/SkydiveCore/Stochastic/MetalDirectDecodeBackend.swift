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
    public let idleUnloadSeconds: TimeInterval?
    public let lowMemoryMmap: Bool

    public init(
        binaryPath: String,
        weightsPath: String,
        tokenizerPath: String = MetalDecodeBackendConfiguration.resolveDefaultPath(
            MetalDecodeBackendConfiguration.defaultRelativeTokenizerPath
        ),
        draftMode: MetalDecodeDraftMode = .hybridANEOverlapped,
        timeoutSeconds: TimeInterval = 30.0,
        idleUnloadSeconds: TimeInterval? = nil,
        lowMemoryMmap: Bool = false
    ) {
        self.binaryPath = binaryPath
        self.weightsPath = weightsPath
        self.tokenizerPath = tokenizerPath
        self.draftMode = draftMode
        self.timeoutSeconds = max(0.05, timeoutSeconds)
        self.idleUnloadSeconds = idleUnloadSeconds.map { max(0.05, $0) }
        self.lowMemoryMmap = lowMemoryMmap
    }

    public static func resolveDefaultPath(
        _ relativePath: String,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> String {
        SkydiveArtifactPaths.resolveLegacyPath(relativePath, environment: environment)
    }

    public static func forContextSummarizer(
        environment env: [String: String] = ProcessInfo.processInfo.environment,
        memoryMode: SkydiveMemoryBudgetMode = .fullPerformance
    ) -> MetalDecodeBackendConfiguration? {
        let rawBin = env["SKYDIVE_METAL_DECODE_BIN"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let binPath = (rawBin?.isEmpty == false) ? rawBin! : resolveDefaultPath(defaultRelativeBinaryPath, environment: env)
        guard FileManager.default.isExecutableFile(atPath: binPath) else { return nil }

        let rawWeights = env["SKYDIVE_CONTEXT_LLM_WEIGHTS"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let weightsPath: String
        if let rawWeights, !rawWeights.isEmpty {
            weightsPath = rawWeights
            guard FileManager.default.fileExists(atPath: weightsPath) else { return nil }
        } else {
            let resolved = SkydiveArtifactPaths.resolveModelArtifactWithSource(
                modelRelativeSubpath: "qwen3-1.7b-4bit/qwen3_base_instruct_q4_g64.bin",
                legacyRelativePath: defaultRelativeBaseInstructQ4WeightsPath,
                environment: env
            )
            guard resolved.source != .missing, FileManager.default.fileExists(atPath: resolved.path) else { return nil }
            weightsPath = resolved.path
        }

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

        let rawDraft = env["SKYDIVE_METAL_DRAFT_MODE"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let draftMode: MetalDecodeDraftMode = (rawDraft?.isEmpty == false)
            ? MetalDecodeDraftMode.parse(rawDraft)
            : memoryMode.preferredMetalDraftMode

        return MetalDecodeBackendConfiguration(
            binaryPath: binPath,
            weightsPath: weightsPath,
            tokenizerPath: tokPath,
            draftMode: draftMode,
            idleUnloadSeconds: memoryMode.metalIdleUnloadSeconds,
            lowMemoryMmap: memoryMode.isLowMemory
        )
    }

    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment,
        memoryMode: SkydiveMemoryBudgetMode = .fullPerformance
    ) -> MetalDecodeBackendConfiguration? {
        let rawBin = env["SKYDIVE_METAL_DECODE_BIN"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let rawWeights = env["SKYDIVE_METAL_DECODE_WEIGHTS"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let rawTokenizer = env["SKYDIVE_METAL_DECODE_TOKENIZER"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let rawPrefer = env["SKYDIVE_PREFER_METAL_DECODE"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let explicitPrefer = rawPrefer == "1" || rawPrefer == "true"

        let binPath = (rawBin?.isEmpty == false) ? rawBin! : resolveDefaultPath(defaultRelativeBinaryPath, environment: env)
        let quantPref = env["SKYDIVE_METAL_DECODE_QUANT"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let hasExplicitWeights = (rawWeights?.isEmpty == false)
        let weightsPath: String
        if hasExplicitWeights {
            weightsPath = rawWeights!
        } else if memoryMode.forceQ4MetalWeights {
            let q4Resolved = SkydiveArtifactPaths.resolveModelArtifactWithSource(
                modelRelativeSubpath: "qwen3-1.7b-skydive/qwen3_skydive_q4_g64.bin",
                legacyRelativePath: defaultRelativeQ4WeightsPath,
                environment: env
            )
            let baseResolved = SkydiveArtifactPaths.resolveModelArtifactWithSource(
                modelRelativeSubpath: "qwen3-1.7b-4bit/qwen3_base_instruct_q4_g64.bin",
                legacyRelativePath: defaultRelativeBaseInstructQ4WeightsPath,
                environment: env
            )
            if q4Resolved.source != .missing && FileManager.default.fileExists(atPath: q4Resolved.path) {
                weightsPath = q4Resolved.path
            } else if baseResolved.source != .missing && FileManager.default.fileExists(atPath: baseResolved.path) {
                weightsPath = baseResolved.path
            } else {
                // Never fall back to W8 (~2.2 GB on disk) in low-memory <=4 GB mode.
                return nil
            }
        } else {
            if quantPref == "w8" || quantPref == "int8" {
                weightsPath = resolveDefaultPath(defaultRelativeWeightsPath, environment: env)
            } else {
                let q4Candidate = resolveDefaultPath(defaultRelativeQ4WeightsPath, environment: env)
                if quantPref == "q4" || quantPref == "q4_g64" || FileManager.default.fileExists(atPath: q4Candidate) {
                    weightsPath = q4Candidate
                } else {
                    let baseInstructCandidate = resolveDefaultPath(defaultRelativeBaseInstructQ4WeightsPath, environment: env)
                    if FileManager.default.fileExists(atPath: baseInstructCandidate) {
                        weightsPath = baseInstructCandidate
                    } else {
                        weightsPath = resolveDefaultPath(defaultRelativeWeightsPath, environment: env)
                    }
                }
            }
        }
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
            || hasExplicitWeights
            || (rawTokenizer?.isEmpty == false)
        let filesPresent = FileManager.default.isExecutableFile(atPath: binPath)
            && FileManager.default.fileExists(atPath: weightsPath)
            && FileManager.default.fileExists(atPath: tokenizerPath)
        guard explicitPrefer || hasExplicitPath || filesPresent else {
            return nil
        }

        let rawDraft = env["SKYDIVE_METAL_DECODE_DRAFT_MODE"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let draftMode: MetalDecodeDraftMode = (rawDraft?.isEmpty == false)
            ? MetalDecodeDraftMode.parse(rawDraft)
            : memoryMode.preferredMetalDraftMode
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
            timeoutSeconds: timeout,
            idleUnloadSeconds: memoryMode.metalIdleUnloadSeconds,
            lowMemoryMmap: memoryMode.isLowMemory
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
    public let wasColdSpawn: Bool
    public let spawnMs: Double

    public init(
        rawText: String,
        decodeTokensPerSecond: Double,
        effectiveBandwidthGBs: Double,
        acceptedPerVerify: Double = 1.0,
        ttftMs: Double = 0.0,
        aneActive: Bool = false,
        aneDraftStepMs: Double = 0.0,
        prefillCachedTokens: Int = 0,
        prefillComputedTokens: Int = 0,
        wasColdSpawn: Bool = false,
        spawnMs: Double = 0.0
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
        self.wasColdSpawn = wasColdSpawn
        self.spawnMs = spawnMs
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
    public let wasColdSpawn: Bool
    public let spawnMs: Double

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
        prefillComputedTokens: Int = 0,
        wasColdSpawn: Bool = false,
        spawnMs: Double = 0.0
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
        self.wasColdSpawn = wasColdSpawn
        self.spawnMs = spawnMs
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
    func shutdown() async
    func terminateImmediately()
    func activeProcessIdentifier() async -> Int32?
}

public extension MetalDirectDecodeExecuting {
    func shutdown() async {}
    func terminateImmediately() {}
    func activeProcessIdentifier() async -> Int32? { nil }
}

/// Thread-safe handle box allowing synchronous termination of a spawned stdio child process
/// from `applicationWillTerminate` or `deinit` without waiting on an actor hop.
private final class ManagedProcessHandleBox: @unchecked Sendable {
    private let lock = NSLock()
    private var process: Process?

    func set(_ process: Process?) {
        lock.lock()
        self.process = process
        lock.unlock()
    }

    func terminateImmediately() {
        lock.lock()
        let proc = self.process
        self.process = nil
        lock.unlock()
        if let proc, proc.isRunning {
            proc.terminate()
        }
    }
}

/// Actor-isolated warm persistent `--stdio` session manager for `.build/qwen3_metal_single_encoder`.
/// Eliminates model reload latency across turns, enforces hard per-request deadlines, supports
/// idle auto-unload in low-memory mode, and auto-respawns on crash.
private actor PersistentMetalStdioSession {
    private struct SessionKey: Equatable {
        let binaryPath: String
        let weightsPath: String
        let tokenizerPath: String
        let disableANE: Bool
        let lowMemoryMmap: Bool
    }

    private final class ActiveProcess: @unchecked Sendable {
        let key: SessionKey
        let process: Process
        let stdinHandle: FileHandle
        let stdoutHandle: FileHandle
        let stderrHandle: FileHandle
        private let lock = NSLock()
        private var stdoutFD: Int32
        private var stderrFD: Int32
        private var handlesClosed = false

        init(
            key: SessionKey,
            process: Process,
            stdinHandle: FileHandle,
            stdoutHandle: FileHandle,
            stderrHandle: FileHandle
        ) {
            self.key = key
            self.process = process
            self.stdinHandle = stdinHandle
            self.stdoutHandle = stdoutHandle
            self.stderrHandle = stderrHandle
            self.stdoutFD = stdoutHandle.fileDescriptor
            self.stderrFD = stderrHandle.fileDescriptor
        }

        func currentStdoutFD() -> Int32 {
            lock.lock()
            defer { lock.unlock() }
            return handlesClosed ? -1 : stdoutFD
        }

        func currentStderrFD() -> Int32 {
            lock.lock()
            defer { lock.unlock() }
            return handlesClosed ? -1 : stderrFD
        }

        var isClosed: Bool {
            lock.lock()
            defer { lock.unlock() }
            return handlesClosed
        }

        func closeHandlesOnce() {
            let stdinToClose: FileHandle
            let stdoutToClose: FileHandle
            let stderrToClose: FileHandle
            lock.lock()
            guard !handlesClosed else {
                lock.unlock()
                return
            }
            handlesClosed = true
            stdoutFD = -1
            stderrFD = -1
            stdinToClose = stdinHandle
            stdoutToClose = stdoutHandle
            stderrToClose = stderrHandle
            lock.unlock()

            try? stdinToClose.close()
            try? stdoutToClose.close()
            try? stderrToClose.close()
        }
    }

    private struct TurnWaiter {
        let id: UUID
        let allowCancellation: Bool
        let grant: () -> Void
        let cancel: () -> Void
    }

    private let processBox: ManagedProcessHandleBox
    private var active: ActiveProcess?
    private var stdoutRemainder = Data()
    private var idleUnloadTask: Task<Void, Never>?
    private var generation: UInt64 = 0
    private var spawnCount: Int = 0
    private var isBusy = false
    private var waiters: [TurnWaiter] = []

    init(processBox: ManagedProcessHandleBox = ManagedProcessHandleBox()) {
        self.processBox = processBox
    }

    func activeProcessIdentifier() -> Int32? {
        guard let proc = active?.process, proc.isRunning else { return nil }
        return proc.processIdentifier
    }

    private func acquireExclusiveTurn() async throws {
        try Task.checkCancellation()
        if !isBusy {
            isBusy = true
            return
        }
        let id = UUID()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
                if Task.isCancelled {
                    cont.resume(throwing: CancellationError())
                    return
                }
                waiters.append(
                    TurnWaiter(
                        id: id,
                        allowCancellation: true,
                        grant: { cont.resume(returning: ()) },
                        cancel: { cont.resume(throwing: CancellationError()) }
                    )
                )
            }
        } onCancel: {
            Task { await self.cancelWaiter(id: id) }
        }
    }

    private func acquireExclusiveTurnForShutdown() async {
        if !isBusy {
            isBusy = true
            return
        }
        let id = UUID()
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            waiters.append(
                TurnWaiter(
                    id: id,
                    allowCancellation: false,
                    grant: { cont.resume(returning: ()) },
                    cancel: { cont.resume(returning: ()) }
                )
            )
        }
    }

    private func cancelWaiter(id: UUID) {
        guard let idx = waiters.firstIndex(where: { $0.id == id && $0.allowCancellation }) else {
            return
        }
        let entry = waiters.remove(at: idx)
        entry.cancel()
    }

    private func releaseExclusiveTurn() {
        if !waiters.isEmpty {
            let next = waiters.removeFirst()
            next.grant()
        } else {
            isBusy = false
        }
    }

    func shutdown() async {
        idleUnloadTask?.cancel()
        idleUnloadTask = nil
        generation &+= 1
        if isBusy {
            if let proc = active?.process, proc.isRunning {
                proc.terminate()
            }
            await acquireExclusiveTurnForShutdown()
            shutdownLocked()
            releaseExclusiveTurn()
            return
        }
        shutdownLocked()
    }

    private func shutdownLocked() {
        idleUnloadTask?.cancel()
        idleUnloadTask = nil
        generation &+= 1
        guard let current = active else {
            processBox.set(nil)
            return
        }
        active = nil
        processBox.set(nil)
        stdoutRemainder.removeAll(keepingCapacity: false)
        if current.process.isRunning {
            current.process.terminate()
        }
        current.closeHandlesOnce()
    }

    private func shutdownIfUnchanged(expectedGeneration: UInt64) {
        guard generation == expectedGeneration, !isBusy else { return }
        shutdownLocked()
    }

    private func scheduleIdleUnloadIfNeeded(seconds: TimeInterval?) {
        idleUnloadTask?.cancel()
        idleUnloadTask = nil
        guard let seconds, seconds > 0, active != nil else { return }
        let expectedGen = generation
        let sleepNs = UInt64(max(0.05, seconds) * 1_000_000_000.0)
        idleUnloadTask = Task { [weak self] in
            do {
                try await Task.sleep(nanoseconds: sleepNs)
            } catch {
                return
            }
            guard !Task.isCancelled, let self else { return }
            await self.shutdownIfUnchanged(expectedGeneration: expectedGen)
        }
    }

    func execute(
        configuration: MetalDecodeBackendConfiguration,
        request: StochasticGenerationRequest
    ) async throws -> MetalDecodeExecutionOutput {
        try await acquireExclusiveTurn()
        defer { releaseExclusiveTurn() }

        try Task.checkCancellation()
        idleUnloadTask?.cancel()
        idleUnloadTask = nil
        generation &+= 1

        let key = SessionKey(
            binaryPath: configuration.binaryPath,
            weightsPath: configuration.weightsPath,
            tokenizerPath: configuration.tokenizerPath,
            disableANE: configuration.draftMode == .none,
            lowMemoryMmap: configuration.lowMemoryMmap
        )

        if let current = active, (current.key != key || !current.process.isRunning || current.isClosed) {
            shutdownLocked()
            generation &+= 1
        }

        var wasColdSpawn = false
        var spawnMs = 0.0
        if active == nil {
            let tSpawn0 = CFAbsoluteTimeGetCurrent()
            try await spawn(key: key, timeoutSeconds: configuration.timeoutSeconds)
            spawnMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tSpawn0) * 1000.0)
            spawnCount += 1
            wasColdSpawn = true
            let weightsName = URL(fileURLWithPath: key.weightsPath).lastPathComponent
            let weightBytes = ((try? FileManager.default.attributesOfItem(atPath: key.weightsPath)[.size]) as? NSNumber)?.doubleValue ?? 0
            let totalWeightsMB = weightBytes > 0 ? (weightBytes / 1_000_000.0) : nil
            let childPID = active?.process.processIdentifier
            SkydivePerformanceLogger.shared.recordModelLoad(
                ModelLoadPerfPayload(
                    component: "metal_llm",
                    variant: weightsName,
                    computeUnits: key.disableANE ? "metal_only" : "metal_ane",
                    totalMs: spawnMs,
                    wasReload: spawnCount > 1,
                    totalWeightsMB: totalWeightsMB
                ),
                pressure: .capture(childPIDs: childPID.map { [$0] } ?? [])
            )
        }

        defer {
            scheduleIdleUnloadIfNeeded(seconds: configuration.idleUnloadSeconds)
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
            let errDetail = drainStderr(current)
            let code = current.process.isRunning ? Int32(-1) : current.process.terminationStatus
            shutdownLocked()
            throw MetalDirectDecodeError.processFailed(
                exitCode: code,
                detail: errDetail.isEmpty ? error.localizedDescription : errDetail
            )
        }

        let responseLine: String
        do {
            responseLine = try await readLineWithTimeout(
                activeProcess: current,
                timeoutSeconds: configuration.timeoutSeconds
            )
        } catch {
            shutdownLocked()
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
            prefillComputedTokens: prefillComputed,
            wasColdSpawn: wasColdSpawn,
            spawnMs: spawnMs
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
        if key.lowMemoryMmap {
            args.append("--low-memory")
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

        let activeProcess = ActiveProcess(
            key: key,
            process: process,
            stdinHandle: stdinPipe.fileHandleForWriting,
            stdoutHandle: stdoutPipe.fileHandleForReading,
            stderrHandle: stderrPipe.fileHandleForReading
        )
        processBox.set(process)
        active = activeProcess
        stdoutRemainder.removeAll(keepingCapacity: false)

        let readyLine: String
        do {
            readyLine = try await readLineWithTimeout(
                activeProcess: activeProcess,
                timeoutSeconds: timeoutSeconds
            )
        } catch {
            shutdownLocked()
            throw error
        }

        guard let readyData = readyLine.data(using: .utf8),
              let readyObj = try? JSONSerialization.jsonObject(with: readyData) as? [String: Any],
              (readyObj["ready"] as? Bool) == true
        else {
            shutdownLocked()
            throw MetalDirectDecodeError.malformedOutput("Metal stdio engine failed ready handshake: \(readyLine)")
        }
    }

    private func readLineWithTimeout(
        activeProcess: ActiveProcess,
        timeoutSeconds: TimeInterval
    ) async throws -> String {
        if let buffered = popBufferedLine() {
            return buffered
        }

        let fd = activeProcess.currentStdoutFD()
        guard fd >= 0 else {
            let errDetail = drainStderr(activeProcess)
            let code = activeProcess.process.isRunning ? Int32(-1) : activeProcess.process.terminationStatus
            throw MetalDirectDecodeError.processFailed(
                exitCode: code,
                detail: errDetail.isEmpty ? "Metal stdio stdout pipe is closed" : errDetail
            )
        }

        let initialRemainder = stdoutRemainder
        stdoutRemainder.removeAll(keepingCapacity: true)
        let deadline = CFAbsoluteTimeGetCurrent() + max(0.05, timeoutSeconds)

        enum ReadOutcome: Sendable {
            case line(String, Data)
            case eof
            case timedOut
            case cancelled
        }

        let readerTask = Task.detached(priority: .userInitiated) { () -> ReadOutcome in
            var buffer = initialRemainder
            var chunk = [UInt8](repeating: 0, count: 4096)
            var pfd = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)

            while true {
                if let nl = buffer.firstIndex(of: 0x0A) {
                    let lineBytes = buffer.prefix(upTo: nl)
                    let rest = Data(buffer.suffix(from: buffer.index(after: nl)))
                    let str = String(decoding: lineBytes, as: UTF8.self)
                    return .line(str, rest)
                }
                if Task.isCancelled {
                    return .cancelled
                }
                let remaining = deadline - CFAbsoluteTimeGetCurrent()
                if remaining <= 0 {
                    return .timedOut
                }
                let waitMs = Int32(max(1, min(25, Int((remaining * 1000.0).rounded(.up)))))
                pfd.revents = 0
                let ready = Darwin.poll(&pfd, 1, waitMs)
                if ready < 0 {
                    if errno == EINTR { continue }
                    return .eof
                }
                if ready == 0 {
                    continue
                }
                if (pfd.revents & Int16(POLLIN)) != 0 {
                    let n = Darwin.read(fd, &chunk, chunk.count)
                    if n > 0 {
                        buffer.append(contentsOf: chunk[0..<n])
                        continue
                    } else if n == 0 {
                        if !buffer.isEmpty {
                            return .line(String(decoding: buffer, as: UTF8.self), Data())
                        }
                        return .eof
                    } else {
                        if errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK { continue }
                        return .eof
                    }
                }
                if (pfd.revents & Int16(POLLHUP | POLLERR | POLLNVAL)) != 0 {
                    if !buffer.isEmpty {
                        return .line(String(decoding: buffer, as: UTF8.self), Data())
                    }
                    return .eof
                }
            }
        }

        let outcome = await withTaskCancellationHandler {
            await readerTask.value
        } onCancel: {
            readerTask.cancel()
        }

        switch outcome {
        case .line(let line, let remainder):
            stdoutRemainder = remainder
            return line
        case .cancelled:
            if activeProcess.process.isRunning {
                activeProcess.process.terminate()
            }
            throw CancellationError()
        case .timedOut:
            if activeProcess.process.isRunning {
                activeProcess.process.terminate()
            }
            throw StochasticBackendError.timeout(
                "Metal direct decode timed out after \(String(format: "%.2f", timeoutSeconds))s"
            )
        case .eof:
            if activeProcess.process.isRunning {
                activeProcess.process.waitUntilExit()
            }
            let errDetail = drainStderr(activeProcess)
            let code = activeProcess.process.terminationStatus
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

    private func drainStderr(_ activeProcess: ActiveProcess) -> String {
        let fd = activeProcess.currentStderrFD()
        guard fd >= 0 else { return "" }
        let oldFlags = fcntl(fd, F_GETFL)
        guard oldFlags >= 0 else { return "" }
        _ = fcntl(fd, F_SETFL, oldFlags | O_NONBLOCK)
        defer { _ = fcntl(fd, F_SETFL, oldFlags) }
        var data = Data()
        var buf = [UInt8](repeating: 0, count: 1024)
        while true {
            let n = Darwin.read(fd, &buf, buf.count)
            if n > 0 {
                data.append(contentsOf: buf[0..<n])
            } else if n < 0 && errno == EINTR {
                continue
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
    private let processBox: ManagedProcessHandleBox
    private let session: PersistentMetalStdioSession

    public init() {
        let box = ManagedProcessHandleBox()
        self.processBox = box
        self.session = PersistentMetalStdioSession(processBox: box)
    }

    deinit {
        processBox.terminateImmediately()
    }

    public func shutdown() async {
        await session.shutdown()
    }

    public func terminateImmediately() {
        processBox.terminateImmediately()
    }

    public func activeProcessIdentifier() async -> Int32? {
        await session.activeProcessIdentifier()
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

    public func shutdown() async {
        await executor.shutdown()
    }

    public nonisolated func terminateImmediately() {
        executor.terminateImmediately()
    }

    public func activeChildProcessIDs() async -> [Int32] {
        guard let pid = await executor.activeProcessIdentifier(), pid > 0 else {
            return []
        }
        return [pid]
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

        let metrics = MetalDecodeInferenceMetrics(
            decodeTokensPerSecond: output.decodeTokensPerSecond,
            effectiveBandwidthGBs: output.effectiveBandwidthGBs,
            acceptedPerVerify: output.acceptedPerVerify,
            ttftMs: output.ttftMs,
            totalLatencyMs: elapsedMs,
            draftMode: configuration.draftMode,
            aneActive: output.aneActive,
            aneDraftStepMs: output.aneDraftStepMs,
            prefillCachedTokens: output.prefillCachedTokens,
            prefillComputedTokens: output.prefillComputedTokens,
            wasColdSpawn: output.wasColdSpawn,
            spawnMs: output.spawnMs
        )
        latestMetrics = metrics
        let activePID = await executor.activeProcessIdentifier()
        SkydivePerformanceLogger.shared.recordLLMInference(
            LLMInferencePerfPayload(
                backendName: backendName,
                schemaName: T.schemaName,
                draftMode: configuration.draftMode.rawValue,
                lowMemoryMmap: configuration.lowMemoryMmap,
                wasColdSpawn: output.wasColdSpawn,
                spawnMs: output.spawnMs,
                ttftMs: output.ttftMs,
                totalMs: elapsedMs,
                decodeTokensPerSecond: output.decodeTokensPerSecond,
                effectiveBandwidthGBs: output.effectiveBandwidthGBs,
                acceptedPerVerify: output.acceptedPerVerify,
                aneActive: output.aneActive,
                aneDraftStepMs: output.aneDraftStepMs,
                prefillCachedTokens: output.prefillCachedTokens,
                prefillComputedTokens: output.prefillComputedTokens
            ),
            pressure: .capture(childPIDs: activePID.map { [$0] } ?? [])
        )

        return decoded
    }
}
