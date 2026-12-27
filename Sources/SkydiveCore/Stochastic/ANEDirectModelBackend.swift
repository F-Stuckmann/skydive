import Foundation

/// Configuration for direct Apple Neural Engine (ANE) inference via `ane.cpp` / `ANE-LM`
/// (either a warm localhost OpenAI-compatible bridge keeping compiled ANE MIL graphs in memory,
/// or direct single-shot CLI execution against a local Hugging Face `safetensors` directory).
public struct ANEBackendConfiguration: Sendable, Equatable {
    public let warmBridgeBaseURL: URL?
    public let binaryPath: String?
    public let modelDirectoryPath: String?
    public let timeoutSeconds: TimeInterval

    public init(
        warmBridgeBaseURL: URL? = nil,
        binaryPath: String? = nil,
        modelDirectoryPath: String? = nil,
        timeoutSeconds: TimeInterval = 45
    ) {
        self.warmBridgeBaseURL = warmBridgeBaseURL
        self.binaryPath = binaryPath
        self.modelDirectoryPath = modelDirectoryPath
        self.timeoutSeconds = timeoutSeconds
    }

    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> ANEBackendConfiguration? {
        let rawURL = env["SKYDIVE_ANE_BASE_URL"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let bridgeURL = (rawURL?.isEmpty == false) ? URL(string: rawURL!) : nil
        let binPath = env["SKYDIVE_ANE_BIN"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let modelPath = env["SKYDIVE_ANE_MODEL"]?.trimmingCharacters(in: .whitespacesAndNewlines)

        let validBin = (binPath?.isEmpty == false) ? binPath : nil
        let validModel = (modelPath?.isEmpty == false) ? modelPath : nil

        guard bridgeURL != nil || (validBin != nil && validModel != nil) else {
            return nil
        }

        return ANEBackendConfiguration(
            warmBridgeBaseURL: bridgeURL,
            binaryPath: validBin,
            modelDirectoryPath: validModel
        )
    }
}

/// Telemetry snapshot recorded from the most recent ANE generation.
public struct ANEInferenceMetrics: Codable, Sendable, Equatable {
    public let tokensPerSecond: Double?
    public let totalLatencyMs: Double
    public let executionMode: String

    public init(tokensPerSecond: Double?, totalLatencyMs: Double, executionMode: String) {
        self.tokensPerSecond = tokensPerSecond
        self.totalLatencyMs = totalLatencyMs
        self.executionMode = executionMode
    }
}

/// Canonical `StochasticModelBackend` executing structured LLM generation directly on the
/// Apple Neural Engine (ANE) via `skyfallsin/ane.cpp` or `johnmai-dev/ANE-LM` (0 MB Metal GPU usage).
public actor ANEDirectModelBackend: StochasticModelBackend {
    public nonisolated let backendName = "Apple Neural Engine Direct (ane.cpp / ANE-LM)"
    public nonisolated let configuration: ANEBackendConfiguration
    private let session: URLSession
    private var latestMetrics: ANEInferenceMetrics?

    public init(
        configuration: ANEBackendConfiguration,
        session: URLSession? = nil
    ) {
        self.configuration = configuration
        if let session {
            self.session = session
        } else {
            let cfg = URLSessionConfiguration.ephemeral
            cfg.timeoutIntervalForRequest = configuration.timeoutSeconds
            cfg.timeoutIntervalForResource = configuration.timeoutSeconds
            self.session = URLSession(configuration: cfg)
        }
    }

    public func lastMetrics() -> ANEInferenceMetrics? {
        latestMetrics
    }

    public func checkHealth() async -> StochasticBackendStatus {
        if let bridgeURL = configuration.warmBridgeBaseURL {
            var req = URLRequest(url: bridgeURL.appendingPathComponent("models"))
            req.timeoutInterval = 2.0
            do {
                let (_, response) = try await session.data(for: req)
                if let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) {
                    return StochasticBackendStatus(
                        backendName: backendName,
                        isAvailable: true,
                        detail: "Warm ANE bridge reachable at \(bridgeURL.absoluteString)",
                        activeModel: configuration.modelDirectoryPath ?? "ane-qwen3-1.7b"
                    )
                }
            } catch {
                // Fall through to check direct binary mode if configured.
            }
        }

        if let bin = configuration.binaryPath,
           let modelDir = configuration.modelDirectoryPath,
           FileManager.default.isExecutableFile(atPath: bin),
           FileManager.default.fileExists(atPath: modelDir)
        {
            return StochasticBackendStatus(
                backendName: backendName,
                isAvailable: true,
                detail: "Direct ANE binary ready at \(bin)",
                activeModel: URL(fileURLWithPath: modelDir).lastPathComponent
            )
        }

        return StochasticBackendStatus(
            backendName: backendName,
            isAvailable: false,
            detail: "Neither warm ANE bridge nor ANE binary+model directory is available",
            activeModel: nil
        )
    }

    public func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        let clock = ContinuousClock()
        let start = clock.now

        if let bridgeURL = configuration.warmBridgeBaseURL {
            let output = try await generateViaWarmBridge(type, bridgeURL: bridgeURL, request: request)
            let elapsed = Self.elapsedMs(since: start, clock: clock)
            latestMetrics = ANEInferenceMetrics(tokensPerSecond: output.tokPerSec, totalLatencyMs: elapsed, executionMode: "warm_http_bridge")
            return output.decoded
        }

        if let bin = configuration.binaryPath, let modelDir = configuration.modelDirectoryPath {
            let output = try await generateViaDirectBinary(type, binaryPath: bin, modelDir: modelDir, request: request)
            let elapsed = Self.elapsedMs(since: start, clock: clock)
            latestMetrics = ANEInferenceMetrics(tokensPerSecond: output.tokPerSec, totalLatencyMs: elapsed, executionMode: "direct_cli_binary")
            return output.decoded
        }

        throw StochasticBackendError.backendUnavailable("ANE backend has no bridge URL or binary/model configured")
    }

    private func generateViaWarmBridge<T: StructuredGenerable>(
        _ type: T.Type,
        bridgeURL: URL,
        request: StochasticGenerationRequest
    ) async throws -> (decoded: T, tokPerSec: Double?) {
        var urlRequest = URLRequest(url: bridgeURL.appendingPathComponent("chat/completions"))
        urlRequest.httpMethod = "POST"
        urlRequest.timeoutInterval = configuration.timeoutSeconds
        urlRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")

        let payload: [String: Any] = [
            "model": configuration.modelDirectoryPath ?? "ane-qwen3-1.7b",
            "temperature": request.temperature,
            "max_tokens": request.maxTokens,
            "chat_template_kwargs": ["enable_thinking": false],
            "messages": [
                ["role": "system", "content": request.systemInstructions],
                ["role": "user", "content": request.userPrompt],
            ],
            "response_format": [
                "type": "json_schema",
                "json_schema": [
                    "name": T.schemaName,
                    "strict": true,
                    "schema": T.schemaDescriptor.toJSONObject(),
                ],
            ],
        ]
        urlRequest.httpBody = try JSONSerialization.data(withJSONObject: payload)

        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: urlRequest)
        } catch {
            throw StochasticBackendError.backendUnavailable("ANE warm bridge error: \(error.localizedDescription)")
        }

        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            let preview = String(data: data.prefix(240), encoding: .utf8) ?? ""
            throw StochasticBackendError.invalidResponse("ANE warm bridge HTTP error: \(preview)")
        }

        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let choices = root["choices"] as? [[String: Any]],
              let message = choices.first?["message"] as? [String: Any],
              let content = message["content"] as? String
        else {
            throw StochasticBackendError.invalidResponse("Malformed ANE bridge completion payload")
        }

        let tps = (root["timings"] as? [String: Any])?["decode_tokens_per_second"] as? Double
            ?? (root["usage"] as? [String: Any])?["tokens_per_second"] as? Double
        let decoded = try JSONPayloadExtractor.decode(T.self, from: content)
        return (decoded, tps)
    }

    private func generateViaDirectBinary<T: StructuredGenerable>(
        _ type: T.Type,
        binaryPath: String,
        modelDir: String,
        request: StochasticGenerationRequest
    ) async throws -> (decoded: T, tokPerSec: Double?) {
        guard FileManager.default.isExecutableFile(atPath: binaryPath) else {
            throw StochasticBackendError.backendUnavailable("ANE binary not executable at \(binaryPath)")
        }

        let combinedPrompt = """
        /no_think
        \(request.systemInstructions)

        \(request.userPrompt)

        Respond with ONLY valid JSON matching \(T.schemaName):
        """

        let (stdout, stderr) = try await runProcess(
            executable: binaryPath,
            arguments: [
                "generate",
                "--model", modelDir,
                "--max-tokens", String(request.maxTokens),
                "--temp", String(format: "%.2f", request.temperature),
                "--prompt", combinedPrompt,
            ]
        )

        let tps = Self.parseTokensPerSecond(from: stderr + "\n" + stdout)
        let responseSource = stdout.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? stderr : stdout
        let decoded = try JSONPayloadExtractor.decode(T.self, from: responseSource)
        return (decoded, tps)
    }

    public static func parseTokensPerSecond(from text: String) -> Double? {
        let pattern = #"([0-9]+(?:\.[0-9]+)?)\s*(?:tok(?:ens)?/s|tokens-per-sec|t/s)"#
        guard let regex = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) else {
            return nil
        }
        let range = NSRange(text.startIndex..., in: text)
        let matches = regex.matches(in: text, range: range)
        // Return the last match (decode speed is typically printed after prefill speed).
        guard let last = matches.last,
              let numRange = Range(last.range(at: 1), in: text)
        else {
            return nil
        }
        return Double(text[numRange])
    }

    private func runProcess(executable: String, arguments: [String]) async throws -> (String, String) {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                let proc = Process()
                proc.executableURL = URL(fileURLWithPath: executable)
                proc.arguments = arguments

                let outPipe = Pipe()
                let errPipe = Pipe()
                proc.standardOutput = outPipe
                proc.standardError = errPipe

                do {
                    try proc.run()
                    proc.waitUntilExit()
                    let outStr = String(data: outPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
                    let errStr = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
                    if proc.terminationStatus == 0 {
                        continuation.resume(returning: (outStr, errStr))
                    } else {
                        continuation.resume(throwing: StochasticBackendError.invalidResponse("ANE binary exited \(proc.terminationStatus): \(errStr.prefix(240))"))
                    }
                } catch {
                    continuation.resume(throwing: StochasticBackendError.backendUnavailable(error.localizedDescription))
                }
            }
        }
    }

    private static func elapsedMs(since start: ContinuousClock.Instant, clock: ContinuousClock) -> Double {
        let d = clock.now - start
        return Double(d.components.seconds) * 1000.0 + Double(d.components.attoseconds) / 1e15
    }
}
