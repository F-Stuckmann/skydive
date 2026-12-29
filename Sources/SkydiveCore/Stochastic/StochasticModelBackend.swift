import Foundation

/// Multimodal PNG image payload attached to local VLM requests (e.g., ScreenCaptureKit window frame).
public struct ImageAttachmentPayload: Sendable, Equatable {
    public let pngData: Data
    public let mimeType: String
    public let label: String

    public init(pngData: Data, mimeType: String = "image/png", label: String = "screen_context") {
        self.pngData = pngData
        self.mimeType = mimeType
        self.label = label
    }

    public var base64DataURL: String {
        "data:\(mimeType);base64,\(pngData.base64EncodedString())"
    }
}

/// Request passed into any `StochasticModelBackend`.
public struct StochasticGenerationRequest: Sendable {
    public let systemInstructions: String
    public let userPrompt: String
    public let temperature: Double
    public let maxTokens: Int
    public let imageAttachment: ImageAttachmentPayload?

    public init(
        systemInstructions: String,
        userPrompt: String,
        temperature: Double = 0.1,
        maxTokens: Int = 512,
        imageAttachment: ImageAttachmentPayload? = nil
    ) {
        self.systemInstructions = systemInstructions
        self.userPrompt = userPrompt
        self.temperature = temperature
        self.maxTokens = maxTokens
        self.imageAttachment = imageAttachment
    }
}

/// Health and availability status for a local model backend.
public struct StochasticBackendStatus: Codable, Sendable, Equatable {
    public let backendName: String
    public let isAvailable: Bool
    public let detail: String
    public let activeModel: String?

    public init(
        backendName: String,
        isAvailable: Bool,
        detail: String,
        activeModel: String? = nil
    ) {
        self.backendName = backendName
        self.isAvailable = isAvailable
        self.detail = detail
        self.activeModel = activeModel
    }
}

/// Canonical error enum for local stochastic model execution.
public enum StochasticBackendError: Error, Sendable, Equatable, LocalizedError {
    case backendUnavailable(String)
    case timeout(String)
    case invalidResponse(String)
    case decodingFailed(String)
    case allBackendsFailed([String])

    public var errorDescription: String? {
        switch self {
        case .backendUnavailable(let detail):
            return "Stochastic backend unavailable: \(detail)"
        case .timeout(let detail):
            return "Stochastic backend timed out: \(detail)"
        case .invalidResponse(let detail):
            return "Invalid stochastic backend response: \(detail)"
        case .decodingFailed(let detail):
            return "Failed to decode structured output: \(detail)"
        case .allBackendsFailed(let reasons):
            return "All local stochastic backends failed: \(reasons.joined(separator: " | "))"
        }
    }
}

/// Canonical abstraction boundary for all local LLM/VLM structured inference across Skydive.
public protocol StochasticModelBackend: Sendable {
    var backendName: String { get }
    func checkHealth() async -> StochasticBackendStatus
    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T
    func shutdown() async
    func terminateImmediately()
    func activeChildProcessIDs() async -> [Int32]
}

public extension StochasticModelBackend {
    func shutdown() async {}
    func terminateImmediately() {}
    func activeChildProcessIDs() async -> [Int32] { [] }
}

/// Extracts valid JSON objects from raw, `<think>...</think>`-prefixed, or markdown-fenced local model responses.
public enum JSONPayloadExtractor {
    /// Strips Qwen3/reasoning `<think>...</think>` blocks before JSON brace scanning so curly braces
    /// inside chain-of-thought traces never get mistaken for the structured JSON payload.
    public static func stripThinkingBlocks(_ raw: String) throws -> String {
        guard !raw.isEmpty else { return "" }
        var output = raw

        if let closedRegex = try? NSRegularExpression(
            pattern: #"<think>[\s\S]*?</think>"#,
            options: [.caseInsensitive]
        ) {
            let fullRange = NSRange(output.startIndex..., in: output)
            output = closedRegex.stringByReplacingMatches(in: output, range: fullRange, withTemplate: "")
        }

        // Handle unclosed <think> tag (e.g., model hit max_tokens while thinking).
        if let openRange = output.range(of: "<think>", options: .caseInsensitive) {
            let beforeOpen = String(output[..<openRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            if beforeOpen.contains("{") && beforeOpen.contains("}") {
                return beforeOpen
            }
            throw StochasticBackendError.invalidResponse("Truncated inside <think> block before emitting JSON")
        }

        return output.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public static func extractJSONObjectString(from raw: String) throws -> String {
        let stripped = try stripThinkingBlocks(raw)
        let trimmed = stripped.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw StochasticBackendError.invalidResponse("Empty model response")
        }

        // 1. Direct JSON object
        if trimmed.hasPrefix("{") && trimmed.hasSuffix("}") {
            return trimmed
        }

        // 2. Markdown code fence ```json ... ``` or ``` ... ```
        if let fenceStart = trimmed.range(of: "```") {
            let afterFence = trimmed[fenceStart.upperBound...]
            let contentStart: String.Index
            if let newline = afterFence.firstIndex(of: "\n") {
                contentStart = afterFence.index(after: newline)
            } else {
                contentStart = afterFence.startIndex
            }
            if let fenceEnd = trimmed[contentStart...].range(of: "```") {
                let inner = String(trimmed[contentStart..<fenceEnd.lowerBound])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if inner.hasPrefix("{") && inner.hasSuffix("}") {
                    return inner
                }
            }
        }

        // 3. Balanced top-level braces scan (handles leading/trailing commentary)
        var depth = 0
        var inString = false
        var escaped = false
        var startIdx: String.Index?

        for idx in trimmed.indices {
            let ch = trimmed[idx]
            if inString {
                if escaped {
                    escaped = false
                } else if ch == "\\" {
                    escaped = true
                } else if ch == "\"" {
                    inString = false
                }
                continue
            }

            if ch == "\"" {
                inString = true
            } else if ch == "{" {
                if depth == 0 { startIdx = idx }
                depth += 1
            } else if ch == "}" {
                depth -= 1
                if depth == 0, let start = startIdx {
                    return String(trimmed[start...idx])
                }
            }
        }

        throw StochasticBackendError.invalidResponse("No balanced JSON object found in output")
    }

    public static func decode<T: Decodable>(_ type: T.Type, from raw: String) throws -> T {
        let jsonString = try extractJSONObjectString(from: raw)
        guard let data = jsonString.data(using: .utf8) else {
            throw StochasticBackendError.decodingFailed("UTF-8 encoding error")
        }
        do {
            return try JSONDecoder().decode(T.self, from: data)
        } catch {
            throw StochasticBackendError.decodingFailed("\(error.localizedDescription) — payload: \(jsonString)")
        }
    }
}
