import Foundation
import XCTest
@testable import SkydiveCore

final class ANEDirectBackendAndThinkExtractorTests: XCTestCase {
    override func tearDown() {
        ANEMockURLProtocol.handler = nil
        super.tearDown()
    }

    func testJSONPayloadExtractorStripsQwen3ThinkBlocksWithCurlyBraces() throws {
        // Curly braces inside <think>...</think> must NOT be mistakenly extracted as the JSON payload.
        let raw = """
        <think>
        The user wants to switch to Auth Tests which is Window {102} tab {1}.
        Draft object: {"wrong": true}
        </think>
        {"action":"navigate_terminal","dictationText":null,"requestSubmit":false,"targetWindowID":102,"targetTabIndex":1,"targetConversationID":null,"readingSource":null,"readingStyle":null,"sessionOperation":null,"sessionParameter":null,"targetMode":null,"overlayMessage":"Auth Tests","reasoningSummary":"Matched Auth Tests tab."}
        """

        let decision = try JSONPayloadExtractor.decode(SkydiveIntentDecision.self, from: raw)
        XCTAssertEqual(decision.action, .navigateTerminal)
        XCTAssertEqual(decision.targetWindowID, 102)
        XCTAssertEqual(decision.targetTabIndex, 1)
    }

    func testJSONPayloadExtractorHandlesMultipleThinkBlocksAndUnclosedThinkEdgeCases() throws {
        // Multiple <think> blocks + markdown fence
        let multi = """
        <THINK>First scratch {a}</THINK>
        <think>Second scratch {b}</think>
        ```json
        {"isMeaningfulSpeech":true,"cleanedText":"Check ANE throughput.","removedFillersCount":0,"detectedSelfCorrection":false}
        ```
        """
        let refined = try JSONPayloadExtractor.decode(SpeechRefinementOutput.self, from: multi)
        XCTAssertEqual(refined.cleanedText, "Check ANE throughput.")

        // Unclosed <think> truncation must throw StochasticBackendError.invalidResponse
        let truncated = "<think>Thinking about window 102 and {\"partial\": 1"
        XCTAssertThrowsError(try JSONPayloadExtractor.decode(SkydiveIntentDecision.self, from: truncated)) { error in
            guard case StochasticBackendError.invalidResponse(let detail) = error else {
                return XCTFail("Expected invalidResponse for truncated <think>, got \(error)")
            }
            XCTAssertTrue(detail.contains("<think>"))
        }

        // Empty input returns empty string from stripThinkingBlocks
        XCTAssertEqual(try JSONPayloadExtractor.stripThinkingBlocks(""), "")
    }

    func testANEParseTokensPerSecondEdgeCases() {
        XCTAssertEqual(ANEDirectModelBackend.parseTokensPerSecond(from: "prefill: 118.4 tok/s | decode: 34.75 tokens/s"), 34.75)
        XCTAssertEqual(ANEDirectModelBackend.parseTokensPerSecond(from: "Prompt: 120 tokens, 48.100 tokens-per-sec\nGeneration: 42 tokens, 22.850 tokens-per-sec"), 22.85)
        XCTAssertEqual(ANEDirectModelBackend.parseTokensPerSecond(from: "Speed: 42.1 t/s"), 42.1)
        XCTAssertNil(ANEDirectModelBackend.parseTokensPerSecond(from: "no throughput reported here"))
        XCTAssertNil(ANEDirectModelBackend.parseTokensPerSecond(from: ""))
    }

    func testANEBackendConfigurationFromEnvironment() {
        XCTAssertNil(ANEBackendConfiguration.fromEnvironment([:]))
        XCTAssertNil(ANEBackendConfiguration.fromEnvironment(["SKYDIVE_ANE_BIN": "/tmp/ane"]))

        let urlCfg = ANEBackendConfiguration.fromEnvironment(["SKYDIVE_ANE_BASE_URL": "http://127.0.0.1:8090/v1"])
        XCTAssertEqual(urlCfg?.warmBridgeBaseURL?.absoluteString, "http://127.0.0.1:8090/v1")

        let cliCfg = ANEBackendConfiguration.fromEnvironment([
            "SKYDIVE_ANE_BIN": "/tmp/ane-lm",
            "SKYDIVE_ANE_MODEL": "/tmp/qwen3-1.7b",
        ])
        XCTAssertEqual(cliCfg?.binaryPath, "/tmp/ane-lm")
        XCTAssertEqual(cliCfg?.modelDirectoryPath, "/tmp/qwen3-1.7b")
    }

    func testANEDirectModelBackendWarmHTTPBridgeAndMetrics() async throws {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [ANEMockURLProtocol.self]
        let session = URLSession(configuration: cfg)

        ANEMockURLProtocol.handler = { request in
            let url = request.url!
            if url.path.hasSuffix("/models") {
                let resp = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil)!
                return (resp, Data(#"{"data":[{"id":"ane-qwen3-1.7b"}]}"#.utf8))
            }
            // Verify chat_template_kwargs.enable_thinking == false is sent on warm bridge
            let bodyData = Self.readBody(from: request)
            let json = try XCTUnwrap(JSONSerialization.jsonObject(with: bodyData) as? [String: Any])
            let templateKwargs = json["chat_template_kwargs"] as? [String: Any]
            XCTAssertEqual(templateKwargs?["enable_thinking"] as? Bool, false)

            let completionPayload = """
            {
              "choices": [
                {
                  "message": {
                    "content": "<think>ignored {brace}</think>{\\"isMeaningfulSpeech\\":true,\\"cleanedText\\":\\"Ship the ANE backend.\\",\\"removedFillersCount\\":1,\\"detectedSelfCorrection\\":false}"
                  }
                }
              ],
              "timings": {
                "decode_tokens_per_second": 36.8
              }
            }
            """
            let resp = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil)!
            return (resp, Data(completionPayload.utf8))
        }

        let backend = ANEDirectModelBackend(
            configuration: ANEBackendConfiguration(
                warmBridgeBaseURL: URL(string: "http://127.0.0.1:8090/v1")!,
                modelDirectoryPath: "qwen3-1.7b-skydive-ane"
            ),
            session: session
        )

        let health = await backend.checkHealth()
        XCTAssertTrue(health.isAvailable)
        XCTAssertEqual(health.activeModel, "qwen3-1.7b-skydive-ane")

        let output = try await backend.generateStructured(
            SpeechRefinementOutput.self,
            request: StochasticGenerationRequest(systemInstructions: "Refine", userPrompt: "um ship the ANE backend")
        )
        XCTAssertEqual(output.cleanedText, "Ship the ANE backend.")

        let metrics = await backend.lastMetrics()
        XCTAssertEqual(metrics?.tokensPerSecond, 36.8)
        XCTAssertEqual(metrics?.executionMode, "warm_http_bridge")
    }

    func testANEDirectModelBackendDirectCLIBinaryAndNonZeroExitHandling() async throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-ane-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let modelDir = tmpDir.appendingPathComponent("qwen3-1.7b-ane")
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)

        // 1. Healthy fake ANE CLI emitting JSON on stdout and speed on stderr
        let okScript = tmpDir.appendingPathComponent("fake-ane-ok.sh")
        let okBody = """
        #!/bin/sh
        echo "prefill: 112.0 tok/s | decode: 31.4 tok/s" >&2
        echo '{"isMeaningfulSpeech":true,"cleanedText":"Run ANE benchmark.","removedFillersCount":0,"detectedSelfCorrection":false}'
        """
        try okBody.write(to: okScript, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: okScript.path)

        let okBackend = ANEDirectModelBackend(
            configuration: ANEBackendConfiguration(binaryPath: okScript.path, modelDirectoryPath: modelDir.path)
        )
        let okHealth = await okBackend.checkHealth()
        XCTAssertTrue(okHealth.isAvailable)

        let okResult = try await okBackend.generateStructured(
            SpeechRefinementOutput.self,
            request: StochasticGenerationRequest(systemInstructions: "Refine", userPrompt: "run ANE benchmark")
        )
        XCTAssertEqual(okResult.cleanedText, "Run ANE benchmark.")
        let okMetrics = await okBackend.lastMetrics()
        XCTAssertEqual(okMetrics?.tokensPerSecond, 31.4)
        XCTAssertEqual(okMetrics?.executionMode, "direct_cli_binary")

        // 2. Failing fake ANE CLI (non-zero exit code)
        let failScript = tmpDir.appendingPathComponent("fake-ane-fail.sh")
        let failBody = """
        #!/bin/sh
        echo "ANE MIL compile failed" >&2
        exit 2
        """
        try failBody.write(to: failScript, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: failScript.path)

        let failBackend = ANEDirectModelBackend(
            configuration: ANEBackendConfiguration(binaryPath: failScript.path, modelDirectoryPath: modelDir.path)
        )
        do {
            _ = try await failBackend.generateStructured(
                SpeechRefinementOutput.self,
                request: StochasticGenerationRequest(systemInstructions: "Refine", userPrompt: "test")
            )
            XCTFail("Expected non-zero ANE CLI exit to throw")
        } catch let err as StochasticBackendError {
            guard case .invalidResponse(let detail) = err else {
                return XCTFail("Expected invalidResponse, got \(err)")
            }
            XCTAssertTrue(detail.contains("exited 2"))
        }

        // 3. Unconfigured ANE backend reports unavailable
        let emptyBackend = ANEDirectModelBackend(configuration: ANEBackendConfiguration())
        let emptyHealth = await emptyBackend.checkHealth()
        XCTAssertFalse(emptyHealth.isAvailable)
    }

    func testCompositeBackendOrdersANEFirstWhenPreferredAndParakeetSTTFirstByDefault() async {
        let envPreferANE: [String: String] = [
            "SKYDIVE_PREFER_ANE": "1",
            "SKYDIVE_ANE_BIN": "/nonexistent/ane-lm",
            "SKYDIVE_ANE_MODEL": "/nonexistent/model",
        ]
        let preferredStack = CompositeStochasticBackend.makeDefaultMacOSStack(environment: envPreferANE)
        let preferredStatuses = await preferredStack.probeAllBackends()
        XCTAssertTrue(preferredStatuses.first?.backendName.contains("Apple Neural Engine") == true)

        let envFallbackANE: [String: String] = [
            "SKYDIVE_ANE_BIN": "/nonexistent/ane-lm",
            "SKYDIVE_ANE_MODEL": "/nonexistent/model",
        ]
        let fallbackStack = CompositeStochasticBackend.makeDefaultMacOSStack(environment: envFallbackANE)
        let fallbackStatuses = await fallbackStack.probeAllBackends()
        XCTAssertTrue(fallbackStatuses.last?.backendName.contains("Apple Neural Engine") == true)

        // Default macOS STT stack uses native Apple SpeechAnalyzer on ANE (0% GPU).
        let sttStatus = AppleSpeechAnalyzerBackend.checkStaticStatus()
        XCTAssertTrue(sttStatus.isLocal)
        XCTAssertTrue(sttStatus.name.contains("ANE"))
    }

    private static func readBody(from request: URLRequest) -> Data {
        if let body = request.httpBody { return body }
        guard let stream = request.httpBodyStream else { return Data() }
        stream.open()
        defer { stream.close() }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while stream.hasBytesAvailable {
            let count = stream.read(&buffer, maxLength: buffer.count)
            if count > 0 { data.append(buffer, count: count) } else { break }
        }
        return data
    }
}

private final class ANEMockURLProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var handler: ((URLRequest) throws -> (HTTPURLResponse, Data))?

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let handler = Self.handler else {
            client?.urlProtocol(self, didFailWithError: URLError(.badServerResponse))
            return
        }
        do {
            let (response, data) = try handler(request)
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)
        } catch {
            client?.urlProtocol(self, didFailWithError: error)
        }
    }

    override func stopLoading() {}
}
