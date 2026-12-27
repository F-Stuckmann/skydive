import Foundation
import FoundationModels

/// Native macOS 26/27 on-device Apple FoundationModels backend using `DynamicGenerationSchema`
/// and `GeneratedContent.jsonString` (zero macro plugins required).
public struct AppleFoundationModelsBackend: StochasticModelBackend, Sendable {
    public let backendName = "Apple FoundationModels (ANE)"

    public init() {}

    public func checkHealth() async -> StochasticBackendStatus {
        let availability = SystemLanguageModel.default.availability
        switch availability {
        case .available:
            return StochasticBackendStatus(
                backendName: backendName,
                isAvailable: true,
                detail: "SystemLanguageModel available on-device",
                activeModel: "apple-system-foundation-model"
            )
        case .unavailable(let reason):
            return StochasticBackendStatus(
                backendName: backendName,
                isAvailable: false,
                detail: "Unavailable (\(String(describing: reason)))",
                activeModel: nil
            )
        @unknown default:
            return StochasticBackendStatus(
                backendName: backendName,
                isAvailable: false,
                detail: "Unknown availability state",
                activeModel: nil
            )
        }
    }

    public func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        guard case .available = SystemLanguageModel.default.availability else {
            let status = await checkHealth()
            throw StochasticBackendError.backendUnavailable(status.detail)
        }

        let schema: GenerationSchema
        do {
            schema = try T.schemaDescriptor.toFoundationModelsSchema()
        } catch {
            throw StochasticBackendError.invalidResponse("FoundationModels schema build error: \(error)")
        }

        let session = LanguageModelSession(instructions: Instructions(request.systemInstructions))
        let options = GenerationOptions(
            temperature: request.temperature,
            maximumResponseTokens: request.maxTokens
        )

        let response: LanguageModelSession.Response<GeneratedContent>
        do {
            response = try await session.respond(
                to: Prompt(request.userPrompt),
                schema: schema,
                options: options
            )
        } catch {
            throw StochasticBackendError.invalidResponse("FoundationModels generation error: \(error.localizedDescription)")
        }

        return try JSONPayloadExtractor.decode(T.self, from: response.content.jsonString)
    }
}
