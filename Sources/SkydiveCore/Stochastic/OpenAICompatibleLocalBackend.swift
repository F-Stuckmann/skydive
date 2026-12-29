import Foundation

/// Configuration for an OpenAI-compatible local model server (LM Studio, MLX server, or Apple `fm serve`).
public struct LocalEndpointConfiguration: Sendable, Equatable {
    public let name: String
    public let baseURL: URL
    public let preferredModel: String?
    public let apiKey: String?
    public let timeoutSeconds: TimeInterval
    public let memoryProfile: MemoryFootprintProfile

    public init(
        name: String,
        baseURL: URL,
        preferredModel: String? = nil,
        apiKey: String? = nil,
        timeoutSeconds: TimeInterval = 15,
        memoryProfile: MemoryFootprintProfile = .fromEnvironment()
    ) {
        self.name = name
        self.baseURL = baseURL
        self.preferredModel = preferredModel
        self.apiKey = apiKey
        self.timeoutSeconds = timeoutSeconds
        self.memoryProfile = memoryProfile
    }

    /// Default probe order on macOS: explicit env override -> LM Studio -> MLX / fm serve.
    public static func defaultConfigurations(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        memoryProfile: MemoryFootprintProfile = .fromEnvironment()
    ) -> [LocalEndpointConfiguration] {
        var configs: [LocalEndpointConfiguration] = []
        let envModel = environment["SKYDIVE_MODEL"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let preferredModel = (envModel?.isEmpty == false) ? envModel : nil

        if let rawURL = environment["SKYDIVE_LLM_BASE_URL"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !rawURL.isEmpty,
           let url = URL(string: rawURL)
        {
            configs.append(
                LocalEndpointConfiguration(
                    name: "Custom Local LLM (\(url.host ?? "localhost"))",
                    baseURL: url,
                    preferredModel: preferredModel,
                    apiKey: environment["SKYDIVE_LLM_API_KEY"],
                    timeoutSeconds: 20,
                    memoryProfile: memoryProfile
                )
            )
        }

        if let lmStudioURL = URL(string: "http://127.0.0.1:1234/v1") {
            configs.append(
                LocalEndpointConfiguration(
                    name: "LM Studio Local",
                    baseURL: lmStudioURL,
                    preferredModel: preferredModel,
                    timeoutSeconds: 15,
                    memoryProfile: memoryProfile
                )
            )
        }

        if let mlxURL = URL(string: "http://127.0.0.1:8080/v1") {
            configs.append(
                LocalEndpointConfiguration(
                    name: "MLX / fm serve Local",
                    baseURL: mlxURL,
                    preferredModel: preferredModel,
                    timeoutSeconds: 15,
                    memoryProfile: memoryProfile
                )
            )
        }

        return configs
    }
}

/// Local HTTP backend talking OpenAI-compatible `/v1/chat/completions` with `response_format: json_schema`
/// and optional multimodal base64 PNG image attachments for VLM grounding.
public actor OpenAICompatibleLocalBackend: StochasticModelBackend {
    public nonisolated let backendName: String
    public nonisolated let configuration: LocalEndpointConfiguration
    private let session: URLSession
    private var cachedDiscoveredModel: String?

    public init(
        configuration: LocalEndpointConfiguration,
        session: URLSession? = nil
    ) {
        self.backendName = configuration.name
        self.configuration = configuration
        if let session {
            self.session = session
        } else {
            let urlConfig = URLSessionConfiguration.ephemeral
            urlConfig.timeoutIntervalForRequest = configuration.timeoutSeconds
            urlConfig.timeoutIntervalForResource = configuration.timeoutSeconds
            self.session = URLSession(configuration: urlConfig)
        }
    }

    public func checkHealth() async -> StochasticBackendStatus {
        do {
            let model = try await resolveModelName()
            return StochasticBackendStatus(
                backendName: backendName,
                isAvailable: true,
                detail: "Reachable at \(configuration.baseURL.absoluteString)",
                activeModel: model
            )
        } catch {
            return StochasticBackendStatus(
                backendName: backendName,
                isAvailable: false,
                detail: error.localizedDescription,
                activeModel: nil
            )
        }
    }

    public func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        let model = try await resolveModelName()
        let endpoint = configuration.baseURL.appendingPathComponent("chat/completions")

        var urlRequest = URLRequest(url: endpoint)
        urlRequest.httpMethod = "POST"
        urlRequest.timeoutInterval = configuration.timeoutSeconds
        urlRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let apiKey = configuration.apiKey, !apiKey.isEmpty {
            urlRequest.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }

        let userContent: Any
        if let image = request.imageAttachment {
            userContent = [
                ["type": "text", "text": request.userPrompt],
                [
                    "type": "image_url",
                    "image_url": ["url": image.base64DataURL],
                ],
            ]
        } else {
            userContent = request.userPrompt
        }

        let payload: [String: Any] = [
            "model": model,
            "temperature": request.temperature,
            "max_tokens": request.maxTokens,
            "chat_template_kwargs": ["enable_thinking": false],
            "messages": [
                ["role": "system", "content": request.systemInstructions],
                ["role": "user", "content": userContent],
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

        urlRequest.httpBody = try JSONSerialization.data(withJSONObject: payload, options: [])

        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: urlRequest)
        } catch let urlError as URLError where urlError.code == .timedOut {
            throw StochasticBackendError.timeout("\(backendName) timed out after \(configuration.timeoutSeconds)s")
        } catch {
            throw StochasticBackendError.backendUnavailable("\(backendName): \(error.localizedDescription)")
        }

        guard let http = response as? HTTPURLResponse else {
            throw StochasticBackendError.invalidResponse("Non-HTTP response from \(backendName)")
        }
        guard (200...299).contains(http.statusCode) else {
            let bodyPreview = String(data: data.prefix(300), encoding: .utf8) ?? ""
            throw StochasticBackendError.invalidResponse("HTTP \(http.statusCode) from \(backendName): \(bodyPreview)")
        }

        let parsed = try JSONDecoder().decode(ChatCompletionResponse.self, from: data)
        guard let content = parsed.choices.first?.message.content, !content.isEmpty else {
            throw StochasticBackendError.invalidResponse("Empty completion message from \(backendName)")
        }

        return try JSONPayloadExtractor.decode(T.self, from: content)
    }

    /// Resolves the model ID to query, preferring explicit config, then cached discovery,
    /// then OpenAI-compatible `/v1/models`.
    public func resolveModelName() async throws -> String {
        if let preferred = configuration.preferredModel, !preferred.isEmpty {
            return preferred
        }
        if let cached = cachedDiscoveredModel {
            return cached
        }

        // Query OpenAI-compatible /v1/models.
        if let models = try? await fetchOpenAIModels(),
           let best = Self.selectBestModel(from: models, memoryProfile: configuration.memoryProfile)
        {
            cachedDiscoveredModel = best
            return best
        }

        throw StochasticBackendError.backendUnavailable("No models reachable at \(configuration.baseURL.absoluteString)")
    }

    private func fetchOpenAIModels() async throws -> [String] {
        let url = configuration.baseURL.appendingPathComponent("models")
        var req = URLRequest(url: url)
        req.timeoutInterval = min(configuration.timeoutSeconds, 3.0)
        let (data, response) = try await session.data(for: req)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            throw StochasticBackendError.backendUnavailable("Model list failed")
        }
        let decoded = try JSONDecoder().decode(OpenAIModelListResponse.self, from: data)
        return decoded.data.map(\.id)
    }

    /// Ranks available local models respecting `memoryProfile`.
    /// In `.compact` mode (default on shared developer Macs), prioritizes small 0.5B–4B quantized
    /// models (e.g. `Qwen3-1.7B-4bit`, `Qwen3-4B-4bit`) and strongly deprioritizes heavy >=14B/32B/70B models.
    public static func selectBestModel(
        from candidates: [String],
        memoryProfile: MemoryFootprintProfile = .compact
    ) -> String? {
        let filtered = candidates.filter { name in
            let lower = name.lowercased()
            return !lower.contains("embed") && !lower.contains("nomic") && !lower.contains("bge-")
        }
        guard !filtered.isEmpty else { return nil }

        let familyKeywords = ["qwen3", "qwen2.5-vl", "qwen2.5", "gemma3", "gemma-3", "llama3.2", "llama3.1", "llama3.3", "smolvlm", "mistral"]

        func score(_ name: String) -> Int {
            let lower = name.lowercased()
            var points = 0

            for (idx, kw) in familyKeywords.enumerated() {
                if lower.contains(kw) {
                    points += (familyKeywords.count - idx) * 10
                    break
                }
            }

            let isQuantizedSmall = lower.contains("4bit") || lower.contains("q4") || lower.contains("q5") || lower.contains("gguf")
            if isQuantizedSmall {
                points += 15
            }

            let isCompactSize = lower.contains("0.5b") || lower.contains("0.6b") || lower.contains("1b")
                || lower.contains("1.5b") || lower.contains("1.7b") || lower.contains("2b")
                || lower.contains("3b") || lower.contains("4b") || lower.contains("500m")
                || lower.contains("mini") || lower.contains("nano") || lower.contains("smol")
            let isMediumSize = lower.contains("7b") || lower.contains("8b") || lower.contains("9b")
            let isHeavySize = lower.contains("14b") || lower.contains("27b") || lower.contains("32b")
                || lower.contains("70b") || lower.contains("72b") || lower.contains("120b")

            switch memoryProfile {
            case .compact:
                if isCompactSize { points += 300 }
                else if isMediumSize { points += 120 }
                else if isHeavySize { points -= 250 }
                else { points += 80 }
            case .standard:
                if isMediumSize { points += 250 }
                else if isCompactSize { points += 180 }
                else if isHeavySize { points -= 50 }
                else { points += 120 }
            }

            return points
        }

        return filtered.max { lhs, rhs in
            let lScore = score(lhs)
            let rScore = score(rhs)
            if lScore != rScore { return lScore < rScore }
            return lhs > rhs
        }
    }
}

private struct ChatCompletionResponse: Decodable {
    struct Choice: Decodable {
        struct Message: Decodable {
            let content: String?
        }
        let message: Message
    }
    let choices: [Choice]
}

private struct OpenAIModelListResponse: Decodable {
    struct Entry: Decodable {
        let id: String
    }
    let data: [Entry]
}
