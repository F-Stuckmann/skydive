import Foundation
import XCTest
@testable import SkydiveCore

final class StructuredSchemasAndBackendTests: XCTestCase {
    func testAllSchemasCompileToJSONAndFoundationModelsGenerationSchema() throws {
        // Every StructuredGenerable type must cleanly convert to both JSON Schema and FoundationModels GenerationSchema.
        let types: [(String, JSONSchemaDescriptor)] = [
            (SpeechRefinementOutput.schemaName, SpeechRefinementOutput.schemaDescriptor),
            (SkydiveIntentDecision.schemaName, SkydiveIntentDecision.schemaDescriptor),
            (ReadingSynthesisOutput.schemaName, ReadingSynthesisOutput.schemaDescriptor),
        ]

        for (name, descriptor) in types {
            let jsonObj = descriptor.toJSONObject()
            XCTAssertEqual(jsonObj["type"] as? String, "object", "Schema \(name) must be object")
            XCTAssertNotNil(jsonObj["properties"], "Schema \(name) must define properties")
            XCTAssertNoThrow(
                try descriptor.toFoundationModelsSchema(),
                "FoundationModels DynamicGenerationSchema compilation failed for \(name)"
            )
        }
    }

    func testJSONPayloadExtractorHandlesCleanFencedCommentaryAndErrors() throws {
        // 1. Clean JSON
        let clean = #"{"isMeaningfulSpeech":true,"cleanedText":"Hello world.","removedFillersCount":1,"detectedSelfCorrection":false}"#
        let decodedClean = try JSONPayloadExtractor.decode(SpeechRefinementOutput.self, from: clean)
        XCTAssertEqual(decodedClean.cleanedText, "Hello world.")

        // 2. Markdown code-fenced JSON
        let fenced = """
        Here is the structured result:
        ```json
        {"isMeaningfulSpeech":true,"cleanedText":"Refactor the router.","removedFillersCount":2,"detectedSelfCorrection":true}
        ```
        """
        let decodedFenced = try JSONPayloadExtractor.decode(SpeechRefinementOutput.self, from: fenced)
        XCTAssertEqual(decodedFenced.cleanedText, "Refactor the router.")
        XCTAssertTrue(decodedFenced.detectedSelfCorrection)

        // 3. Leading and trailing commentary around braces (with nested string braces inside)
        let noisy = #"Sure! {"spokenText":"Status {ok}.","headline":"All good","hasUrgentQuestionOrError":false} Hope that helps."#
        let decodedNoisy = try JSONPayloadExtractor.decode(ReadingSynthesisOutput.self, from: noisy)
        XCTAssertEqual(decodedNoisy.spokenText, "Status {ok}.")

        // 4. Empty string error
        XCTAssertThrowsError(try JSONPayloadExtractor.extractJSONObjectString(from: "   \n  "))

        // 5. Truncated / malformed JSON error
        XCTAssertThrowsError(try JSONPayloadExtractor.decode(SpeechRefinementOutput.self, from: #"{"isMeaningfulSpeech": true, "cleanedText":"#))
    }

    func testCompositeBackendFailsOverFromUnavailableAndTimeoutToHealthySecondary() async throws {
        let failingPrimary = MockStochasticBackend(
            backendName: "PrimaryDown",
            behavior: .fail(.backendUnavailable("ANE disabled"))
        )
        let timingOutSecondary = MockStochasticBackend(
            backendName: "SecondaryTimeout",
            behavior: .fail(.timeout("15s exceeded"))
        )
        let healthyTertiary = MockStochasticBackend(
            backendName: "MLXHealthy",
            behavior: .respondJSON(#"{"isMeaningfulSpeech":true,"cleanedText":"Ship it.","removedFillersCount":1,"detectedSelfCorrection":false}"#)
        )

        let composite = CompositeStochasticBackend(backends: [failingPrimary, timingOutSecondary, healthyTertiary])
        let output = try await composite.generateStructured(
            SpeechRefinementOutput.self,
            request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "um ship it")
        )

        XCTAssertEqual(output.cleanedText, "Ship it.")
        let active = await composite.activeBackendName()
        XCTAssertEqual(active, "MLXHealthy")
    }

    func testCompositeBackendReportsAllBackendsFailedWhenEmptyOrAllFail() async {
        let emptyComposite = CompositeStochasticBackend(backends: [])
        do {
            _ = try await emptyComposite.generateStructured(
                SpeechRefinementOutput.self,
                request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "test")
            )
            XCTFail("Expected empty composite backend to throw")
        } catch let err as StochasticBackendError {
            guard case .allBackendsFailed = err else {
                return XCTFail("Expected allBackendsFailed, got \(err)")
            }
        } catch {
            XCTFail("Unexpected error: \(error)")
        }
    }

    func testOpenAIModelRankingPrefersQwenLlamaGemmaOverEmbeddings() {
        let candidates = ["nomic-embed-text:latest", "bge-m3:latest", "qwen3:8b", "llama3.2:3b"]
        // Compact profile (default) prioritizes <=4B models; standard profile prefers 8B Qwen3.
        XCTAssertEqual(OpenAICompatibleLocalBackend.selectBestModel(from: candidates, memoryProfile: .compact), "llama3.2:3b")
        XCTAssertEqual(OpenAICompatibleLocalBackend.selectBestModel(from: candidates, memoryProfile: .standard), "qwen3:8b")

        let onlyEmbeddings = ["nomic-embed-text:latest", "bge-large"]
        XCTAssertNil(OpenAICompatibleLocalBackend.selectBestModel(from: onlyEmbeddings))
    }

    func testDefaultLocalEndpointConfigurationsExcludeOllamaAndHandleEnvOverrides() {
        let defaults = LocalEndpointConfiguration.defaultConfigurations(environment: [:])
        XCTAssertEqual(defaults.map(\.baseURL.absoluteString), [
            "http://127.0.0.1:1234/v1",
            "http://127.0.0.1:8080/v1",
        ])
        XCTAssertFalse(defaults.contains { $0.baseURL.port == 11434 || $0.name.lowercased().contains("ollama") })
        XCTAssertTrue(defaults.allSatisfy { $0.preferredModel == nil })

        // Whitespace-only env values should be ignored cleanly.
        let blankEnv = LocalEndpointConfiguration.defaultConfigurations(environment: [
            "SKYDIVE_LLM_BASE_URL": "   ",
            "SKYDIVE_MODEL": "  \n ",
        ])
        XCTAssertEqual(blankEnv.count, 2)
        XCTAssertTrue(blankEnv.allSatisfy { $0.preferredModel == nil })

        // Valid custom endpoint should be prepended ahead of defaults and inherit model + API key.
        let customEnv = LocalEndpointConfiguration.defaultConfigurations(environment: [
            "SKYDIVE_LLM_BASE_URL": "http://127.0.0.1:9000/v1",
            "SKYDIVE_MODEL": "Qwen3-1.7B-Skydive",
            "SKYDIVE_LLM_API_KEY": "local-key",
        ])
        XCTAssertEqual(customEnv.count, 3)
        XCTAssertEqual(customEnv.first?.baseURL.absoluteString, "http://127.0.0.1:9000/v1")
        XCTAssertEqual(customEnv.first?.apiKey, "local-key")
        XCTAssertTrue(customEnv.allSatisfy { $0.preferredModel == "Qwen3-1.7B-Skydive" })
    }
}

// MARK: - Shared Test Mocks

final class MockStochasticBackend: StochasticModelBackend, @unchecked Sendable {
    enum Behavior: Sendable {
        case respondJSON(String)
        case fail(StochasticBackendError)
        case handler(@Sendable (String, StochasticGenerationRequest) async throws -> String)
    }

    let backendName: String
    private let behavior: Behavior
    private let lock = NSLock()
    private(set) var capturedRequests: [StochasticGenerationRequest] = []

    init(backendName: String = "MockStochastic", behavior: Behavior) {
        self.backendName = backendName
        self.behavior = behavior
    }

    func checkHealth() async -> StochasticBackendStatus {
        switch behavior {
        case .fail(let err):
            return StochasticBackendStatus(backendName: backendName, isAvailable: false, detail: err.localizedDescription)
        case .respondJSON, .handler:
            return StochasticBackendStatus(backendName: backendName, isAvailable: true, detail: "OK", activeModel: "mock-model")
        }
    }

    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        lock.withLock {
            capturedRequests.append(request)
        }
        switch behavior {
        case .fail(let error):
            throw error
        case .respondJSON(let json):
            return try JSONPayloadExtractor.decode(T.self, from: json)
        case .handler(let fn):
            let json = try await fn(T.schemaName, request)
            return try JSONPayloadExtractor.decode(T.self, from: json)
        }
    }
}
