import Foundation
import XCTest
@testable import SkydiveCore

final class MetalDirectDecodeAndRooflineTests: XCTestCase {
    private func repoRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // SkydiveCoreTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // repo root
    }

    // MARK: - 1. Configuration & Default Hybrid ANE+GPU Draft Mode Edge Cases

    func testDraftModeParsingAndConfigurationEnvironmentEdgeCases() {
        // Default draft mode is live concurrent ANE+GPU overlapped speculative decode
        XCTAssertEqual(MetalDecodeDraftMode.parse(nil), .hybridANEOverlapped)
        XCTAssertEqual(MetalDecodeDraftMode.parse(""), .hybridANEOverlapped)
        XCTAssertEqual(MetalDecodeDraftMode.parse("   "), .hybridANEOverlapped)
        XCTAssertEqual(MetalDecodeDraftMode.parse("unknown_mode"), .hybridANEOverlapped)
        XCTAssertEqual(MetalDecodeDraftMode.parse("HYBRID"), .hybridANEOverlapped)
        XCTAssertEqual(MetalDecodeDraftMode.parse("hybrid_ane_overlapped"), .hybridANEOverlapped)
        XCTAssertEqual(MetalDecodeDraftMode.parse("overlapped"), .hybridANEOverlapped)

        // Explicit opt-down to GPU-only speculative or Batch=1 greedy
        XCTAssertEqual(MetalDecodeDraftMode.parse("SPEC_B4"), .specB4)
        XCTAssertEqual(MetalDecodeDraftMode.parse("speculative"), .specB4)
        XCTAssertEqual(MetalDecodeDraftMode.parse("b2"), .specB4)
        XCTAssertEqual(MetalDecodeDraftMode.parse("batch1"), .none)
        XCTAssertEqual(MetalDecodeDraftMode.parse("none"), .none)
        XCTAssertEqual(MetalDecodeDraftMode.parse("greedy"), .none)

        let explicitMissing = MetalDecodeBackendConfiguration.fromEnvironment([
            "SKYDIVE_METAL_DECODE_BIN": "/nonexistent/metal_bin",
            "SKYDIVE_METAL_DECODE_WEIGHTS": "/nonexistent/weights.bin",
            "SKYDIVE_METAL_DECODE_TOKENIZER": "/nonexistent/tokenizer.json",
            "SKYDIVE_METAL_DECODE_DRAFT_MODE": "spec_b4",
            "SKYDIVE_METAL_DECODE_TIMEOUT": "12.5",
        ])
        XCTAssertEqual(explicitMissing?.binaryPath, "/nonexistent/metal_bin")
        XCTAssertEqual(explicitMissing?.weightsPath, "/nonexistent/weights.bin")
        XCTAssertEqual(explicitMissing?.tokenizerPath, "/nonexistent/tokenizer.json")
        XCTAssertEqual(explicitMissing?.draftMode, .specB4)
        XCTAssertEqual(explicitMissing?.timeoutSeconds, 12.5)

        // Invalid or negative timeout falls back safely to default 30.0s, draftMode defaults to hybridANEOverlapped
        let badTimeout = MetalDecodeBackendConfiguration.fromEnvironment([
            "SKYDIVE_PREFER_METAL_DECODE": "true",
            "SKYDIVE_METAL_DECODE_TIMEOUT": "-5",
        ])
        XCTAssertEqual(badTimeout?.timeoutSeconds, 30.0)
        XCTAssertEqual(badTimeout?.draftMode, .hybridANEOverlapped)

        // Explicit quant preference toggles between W8 and Q4 defaults cleanly
        let preferW8 = MetalDecodeBackendConfiguration.fromEnvironment([
            "SKYDIVE_PREFER_METAL_DECODE": "true",
            "SKYDIVE_METAL_DECODE_QUANT": "w8",
        ])
        XCTAssertTrue(preferW8?.weightsPath.hasSuffix("qwen3_skydive_w8_row.bin") == true)

        let preferQ4 = MetalDecodeBackendConfiguration.fromEnvironment([
            "SKYDIVE_PREFER_METAL_DECODE": "true",
            "SKYDIVE_METAL_DECODE_QUANT": "q4",
        ])
        XCTAssertTrue(preferQ4?.weightsPath.hasSuffix("qwen3_skydive_q4_g64.bin") == true)
    }

    // MARK: - 2. MetalDirectDecodeBackend Happy Path, <think> Stripping & ANE Overlap Telemetry

    func testMetalDirectDecodeBackendDecodesStructuredOutputAndRecordsRooflineMetrics() async throws {
        let cfg = MetalDecodeBackendConfiguration(
            binaryPath: "/tmp/fake_metal",
            weightsPath: "/tmp/fake_w8.bin",
            tokenizerPath: "/tmp/fake_tok.json"
        )
        XCTAssertEqual(cfg.draftMode, .hybridANEOverlapped)

        let stubExec = StubMetalDecodeExecutor(
            available: true,
            result: .success(
                MetalDecodeExecutionOutput(
                    rawText: """
                    <think>internal trace with {braces}</think>
                    ```json
                    {"isMeaningfulSpeech": true, "cleanedText": "Run swift test now.", "removedFillersCount": 2, "detectedSelfCorrection": false}
                    ```
                    """,
                    decodeTokensPerSecond: 248.4,
                    effectiveBandwidthGBs: 327.5,
                    acceptedPerVerify: 1.62,
                    ttftMs: 42.1,
                    aneActive: true,
                    aneDraftStepMs: 0.32
                )
            )
        )
        let backend = MetalDirectDecodeBackend(configuration: cfg, executor: stubExec)

        let health = await backend.checkHealth()
        XCTAssertTrue(health.isAvailable)
        XCTAssertEqual(health.activeModel, "Qwen3-1.7B-Skydive-W8")
        XCTAssertTrue(health.detail.contains("hybrid_ane_overlapped"))

        let decoded: SpeechRefinementOutput = try await backend.generateStructured(
            SpeechRefinementOutput.self,
            request: StochasticGenerationRequest(
                systemInstructions: "Clean speech to JSON.",
                userPrompt: "uh um run swift test now"
            )
        )
        XCTAssertTrue(decoded.isMeaningfulSpeech)
        XCTAssertEqual(decoded.cleanedText, "Run swift test now.")
        XCTAssertEqual(decoded.removedFillersCount, 2)
        XCTAssertFalse(decoded.detectedSelfCorrection)

        let rawMetrics = await backend.lastMetrics()
        let metrics = try XCTUnwrap(rawMetrics)
        XCTAssertEqual(metrics.decodeTokensPerSecond, 248.4, accuracy: 0.01)
        XCTAssertEqual(metrics.effectiveBandwidthGBs, 327.5, accuracy: 0.01)
        XCTAssertEqual(metrics.acceptedPerVerify, 1.62, accuracy: 0.001)
        XCTAssertEqual(metrics.draftMode, .hybridANEOverlapped)
        XCTAssertTrue(metrics.aneActive)
        XCTAssertEqual(metrics.aneDraftStepMs, 0.32, accuracy: 0.001)
        XCTAssertGreaterThanOrEqual(metrics.totalLatencyMs, 0.0)
    }

    // MARK: - 3. Error, Multimodal Failover & Boundary Edge Cases

    func testMetalDirectDecodeBackendErrorMultimodalFailoverAndBoundaryPaths() async throws {
        let cfg = MetalDecodeBackendConfiguration(
            binaryPath: "/nonexistent/qwen3_metal_single_encoder",
            weightsPath: "/nonexistent/qwen3_skydive_w8_row.bin",
            tokenizerPath: "/nonexistent/tokenizer.json",
            draftMode: .none
        )

        // 3A. Live executor reports unavailable when binary/weights/tokenizer are missing
        let liveBackend = MetalDirectDecodeBackend(configuration: cfg)
        let liveHealth = await liveBackend.checkHealth()
        XCTAssertFalse(liveHealth.isAvailable)

        // 3B. Empty/whitespace prompt rejected before invoking executor
        let spyExec = StubMetalDecodeExecutor(
            available: true,
            result: .success(MetalDecodeExecutionOutput(rawText: "{}", decodeTokensPerSecond: 300, effectiveBandwidthGBs: 320))
        )
        let backend = MetalDirectDecodeBackend(configuration: cfg, executor: spyExec)
        do {
            let _: SpeechRefinementOutput = try await backend.generateStructured(
                SpeechRefinementOutput.self,
                request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "   \n\t  ")
            )
            XCTFail("Expected emptyPrompt error")
        } catch let err as MetalDirectDecodeError {
            XCTAssertEqual(err, .emptyPrompt)
        }
        XCTAssertEqual(spyExec.callCount, 0, "Empty prompt must fail fast without invoking executor")

        // 3C. Multimodal imageAttachment fails over cleanly without invoking text-only Metal binary
        let vlmFallback = StubMetalDecodeExecutor(
            available: true,
            result: .success(
                MetalDecodeExecutionOutput(
                    rawText: "{\"isMeaningfulSpeech\": true, \"cleanedText\": \"VLM handled image\", \"removedFillersCount\": 0, \"detectedSelfCorrection\": false}",
                    decodeTokensPerSecond: 120,
                    effectiveBandwidthGBs: 150
                )
            )
        )
        let vlmMock = MockVLMBackend(
            json: "{\"isMeaningfulSpeech\": true, \"cleanedText\": \"VLM handled image\", \"removedFillersCount\": 0, \"detectedSelfCorrection\": false}"
        )
        let multimodalComposite = CompositeStochasticBackend(backends: [backend, vlmMock])
        let imgReq = StochasticGenerationRequest(
            systemInstructions: "Inspect screenshot",
            userPrompt: "Click the blue submit button",
            imageAttachment: ImageAttachmentPayload(pngData: Data([0x89, 0x50, 0x4E, 0x47]))
        )
        let multimodalOut: SpeechRefinementOutput = try await multimodalComposite.generateStructured(
            SpeechRefinementOutput.self,
            request: imgReq
        )
        XCTAssertEqual(multimodalOut.cleanedText, "VLM handled image")
        XCTAssertEqual(spyExec.callCount, 0, "Text-only Metal backend must not execute on multimodal imageAttachment")
        _ = vlmFallback

        // 3D. Process crash error propagates cleanly
        let crashBackend = MetalDirectDecodeBackend(
            configuration: cfg,
            executor: StubMetalDecodeExecutor(
                available: true,
                result: .failure(MetalDirectDecodeError.processFailed(exitCode: 2, detail: "corrupt header"))
            )
        )
        do {
            let _: SpeechRefinementOutput = try await crashBackend.generateStructured(
                SpeechRefinementOutput.self,
                request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "hello")
            )
            XCTFail("Expected processFailed error")
        } catch let err as MetalDirectDecodeError {
            XCTAssertEqual(err, .processFailed(exitCode: 2, detail: "corrupt header"))
        }

        // 3E. Truncated <think> block without JSON throws malformedOutput
        let truncatedBackend = MetalDirectDecodeBackend(
            configuration: cfg,
            executor: StubMetalDecodeExecutor(
                available: true,
                result: .success(MetalDecodeExecutionOutput(rawText: "<think>still thinking...", decodeTokensPerSecond: 310, effectiveBandwidthGBs: 318))
            )
        )
        do {
            let _: SpeechRefinementOutput = try await truncatedBackend.generateStructured(
                SpeechRefinementOutput.self,
                request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "hello")
            )
            XCTFail("Expected malformedOutput for truncated <think>")
        } catch let err as MetalDirectDecodeError {
            if case .malformedOutput = err {
                // expected
            } else {
                XCTFail("Unexpected error variant: \(err)")
            }
        }

        // 3F. Valid JSON missing required schema fields throws decodingFailed
        let schemaMismatchBackend = MetalDirectDecodeBackend(
            configuration: cfg,
            executor: StubMetalDecodeExecutor(
                available: true,
                result: .success(MetalDecodeExecutionOutput(rawText: "{\"unexpected\": 123}", decodeTokensPerSecond: 310, effectiveBandwidthGBs: 318))
            )
        )
        do {
            let _: SpeechRefinementOutput = try await schemaMismatchBackend.generateStructured(
                SpeechRefinementOutput.self,
                request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "hello")
            )
            XCTFail("Expected decodingFailed for schema mismatch")
        } catch let err as StochasticBackendError {
            if case .decodingFailed = err {
                // expected
            } else {
                XCTFail("Unexpected StochasticBackendError: \(err)")
            }
        }
    }

    // MARK: - 4. Persistent Zero-Python `--stdio` Executor Edge Cases (Reuse, Escaping, Crash Respawn, Timeout)

    func testLivePersistentStdioExecutorReusesProcessHandlesEscapingRespawnsOnCrashAndEnforcesTimeout() async throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-metal-stdio-tests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let fakeWeights = tmpDir.appendingPathComponent("fake_w8.bin")
        let fakeTok = tmpDir.appendingPathComponent("tokenizer.json")
        let spawnCounterFile = tmpDir.appendingPathComponent("spawns.txt")
        let crashFlagFile = tmpDir.appendingPathComponent("crash_once.flag")
        try Data("W8".utf8).write(to: fakeWeights)
        try Data("{}".utf8).write(to: fakeTok)
        try Data("1".utf8).write(to: crashFlagFile)

        // 4A. Persistent multi-turn mock stdio binary (zero Python, pure /bin/sh)
        let stdioScript = tmpDir.appendingPathComponent("fake_metal_stdio.sh")
        let scriptBody = #"""
        #!/bin/sh
        echo "spawn" >> "\#(spawnCounterFile.path)"
        printf '%s\n' '{"ready":true,"default_draft_mode":"hybrid_ane_overlapped","ane_drafter_ready":true}'
        while IFS= read -r line; do
            if [ -f "\#(crashFlagFile.path)" ] && echo "$line" | grep -q "TRIGGER_CRASH"; then
                rm -f "\#(crashFlagFile.path)"
                echo "simulated GPU fault" >&2
                exit 42
            fi
            if echo "$line" | grep -q "TRIGGER_HANG"; then
                sleep 5
            fi
            printf '%s\n' '{"text":"{\"isMeaningfulSpeech\":true,\"cleanedText\":\"Handled quote & newline.\",\"removedFillersCount\":1,\"detectedSelfCorrection\":false}","decode_tok_s":254.2,"effective_bw_gbs":328.4,"accepted_per_verify":1.65,"ttft_ms":18.5,"ane_active":true,"ane_draft_ms":0.31,"prefill_cached_tokens":196,"prefill_computed_tokens":42}'
        done
        """#
        try scriptBody.write(to: stdioScript, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: stdioScript.path)

        let executor = LiveMetalDirectDecodeExecutor()
        let cfg = MetalDecodeBackendConfiguration(
            binaryPath: stdioScript.path,
            weightsPath: fakeWeights.path,
            tokenizerPath: fakeTok.path,
            draftMode: .hybridANEOverlapped,
            timeoutSeconds: 2.0
        )
        let backend = MetalDirectDecodeBackend(configuration: cfg, executor: executor)

        // Turn 1 & Turn 2 with quotes/newlines/backslashes must reuse the SAME warm process (spawn count == 1)
        let out1: SpeechRefinementOutput = try await backend.generateStructured(
            SpeechRefinementOutput.self,
            request: StochasticGenerationRequest(
                systemInstructions: "Return \"JSON\"\nstrictly.",
                userPrompt: "um handle \"quotes\" \\ and\nnewlines"
            )
        )
        XCTAssertEqual(out1.cleanedText, "Handled quote & newline.")
        let rawM1 = await backend.lastMetrics()
        let m1 = try XCTUnwrap(rawM1)
        XCTAssertTrue(m1.aneActive)
        XCTAssertEqual(m1.aneDraftStepMs, 0.31, accuracy: 0.001)
        XCTAssertEqual(m1.draftMode, .hybridANEOverlapped)
        XCTAssertEqual(m1.prefillCachedTokens, 196)
        XCTAssertEqual(m1.prefillComputedTokens, 42)

        let out2: SpeechRefinementOutput = try await backend.generateStructured(
            SpeechRefinementOutput.self,
            request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "second turn")
        )
        XCTAssertEqual(out2.cleanedText, "Handled quote & newline.")

        let spawnsAfterTwoTurns = try String(contentsOf: spawnCounterFile, encoding: .utf8)
            .split(separator: "\n").count
        XCTAssertEqual(spawnsAfterTwoTurns, 1, "Persistent stdio executor must reuse warm process across turns")

        // Turn 3 triggers simulated crash -> surfaces processFailed(exitCode: 42), then Turn 4 auto-respawns!
        do {
            let _: SpeechRefinementOutput = try await backend.generateStructured(
                SpeechRefinementOutput.self,
                request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "TRIGGER_CRASH")
            )
            XCTFail("Expected processFailed on simulated crash")
        } catch let err as MetalDirectDecodeError {
            if case .processFailed(let code, let detail) = err {
                XCTAssertEqual(code, 42)
                XCTAssertTrue(detail.contains("simulated GPU fault"))
            } else {
                XCTFail("Unexpected MetalDirectDecodeError: \(err)")
            }
        }

        let out4: SpeechRefinementOutput = try await backend.generateStructured(
            SpeechRefinementOutput.self,
            request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "recover after crash")
        )
        XCTAssertEqual(out4.cleanedText, "Handled quote & newline.")
        let spawnsAfterRecovery = try String(contentsOf: spawnCounterFile, encoding: .utf8)
            .split(separator: "\n").count
        XCTAssertEqual(spawnsAfterRecovery, 2, "Executor must auto-respawn once after crash")

        // Turn 5 triggers hard timeout -> terminates hung process and throws StochasticBackendError.timeout
        let shortTimeoutCfg = MetalDecodeBackendConfiguration(
            binaryPath: stdioScript.path,
            weightsPath: fakeWeights.path,
            tokenizerPath: fakeTok.path,
            draftMode: .hybridANEOverlapped,
            timeoutSeconds: 0.2
        )
        let timeoutBackend = MetalDirectDecodeBackend(configuration: shortTimeoutCfg, executor: executor)
        do {
            let _: SpeechRefinementOutput = try await timeoutBackend.generateStructured(
                SpeechRefinementOutput.self,
                request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "TRIGGER_HANG")
            )
            XCTFail("Expected timeout error on hung stdio process")
        } catch let err as StochasticBackendError {
            if case .timeout = err {
                // expected
            } else {
                XCTFail("Unexpected StochasticBackendError: \(err)")
            }
        }

        await executor.shutdown()
    }

    func testLivePersistentStdioExecutorSerializesConcurrentCallsAndHandlesShutdownRace() async throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-metal-stdio-race-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let fakeWeights = tmpDir.appendingPathComponent("fake_q4.bin")
        let fakeTok = tmpDir.appendingPathComponent("tokenizer.json")
        try Data("Q4".utf8).write(to: fakeWeights)
        try Data("{}".utf8).write(to: fakeTok)

        // Echoes each request's user_prompt back inside cleanedText after a short delay so overlapping
        // callers would corrupt stdoutRemainder or cross-talk responses if not FIFO-serialized.
        let stdioScript = tmpDir.appendingPathComponent("fake_metal_echo.sh")
        let scriptBody = #"""
        #!/bin/sh
        printf '%s\n' '{"ready":true,"default_draft_mode":"hybrid_ane_overlapped","ane_drafter_ready":true}'
        while IFS= read -r line; do
            id=$(printf '%s' "$line" | sed -n 's/.*"user_prompt"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
            case "$id" in
                SLOW_*)
                    sleep 0.25
                    ;;
                *)
                    sleep 0.02
                    ;;
            esac
            printf '{"text":"{\\"isMeaningfulSpeech\\":true,\\"cleanedText\\":\\"%s\\",\\"removedFillersCount\\":0,\\"detectedSelfCorrection\\":false}","decode_tok_s":240.0,"effective_bw_gbs":310.0,"accepted_per_verify":1.5,"ttft_ms":10.0,"ane_active":true,"ane_draft_ms":0.3}\n' "$id"
        done
        """#
        try scriptBody.write(to: stdioScript, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: stdioScript.path)

        let executor = LiveMetalDirectDecodeExecutor()
        let cfg = MetalDecodeBackendConfiguration(
            binaryPath: stdioScript.path,
            weightsPath: fakeWeights.path,
            tokenizerPath: fakeTok.path,
            draftMode: .hybridANEOverlapped,
            timeoutSeconds: 5.0
        )
        let backend = MetalDirectDecodeBackend(configuration: cfg, executor: executor)

        // 1. Six concurrent overlapping calls must serialize strictly with zero cross-talk or crashes.
        let prompts = (0..<6).map { "REQ_\($0)" }
        let results = try await withThrowingTaskGroup(of: (String, String).self) { group in
            for p in prompts {
                group.addTask {
                    let out: SpeechRefinementOutput = try await backend.generateStructured(
                        SpeechRefinementOutput.self,
                        request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: p)
                    )
                    return (p, out.cleanedText)
                }
            }
            var pairs: [(String, String)] = []
            for try await pair in group {
                pairs.append(pair)
            }
            return pairs
        }
        XCTAssertEqual(results.count, prompts.count)
        for (expected, actual) in results {
            XCTAssertEqual(actual, expected, "Concurrent stdio call received wrong response")
        }

        // 2. Calling shutdown() while a slow request is in flight must never raise NSFileHandleOperationException
        //    and the executor must cleanly recover on the next call.
        let slowTask = Task {
            let _: SpeechRefinementOutput = try await backend.generateStructured(
                SpeechRefinementOutput.self,
                request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "SLOW_SHUTDOWN")
            )
        }
        try await Task.sleep(nanoseconds: 50_000_000)
        let shutdownTask = Task { await executor.shutdown() }
        await shutdownTask.value
        _ = try? await slowTask.value

        // Repeated idempotent shutdowns must be safe.
        await executor.shutdown()
        await executor.shutdown()

        let recovered: SpeechRefinementOutput = try await backend.generateStructured(
            SpeechRefinementOutput.self,
            request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "AFTER_RACE")
        )
        XCTAssertEqual(recovered.cleanedText, "AFTER_RACE")

        // 3. Task cancellation while queued behind a slow request must cancel cleanly without wedging the queue.
        let blocker = Task {
            let _: SpeechRefinementOutput = try await backend.generateStructured(
                SpeechRefinementOutput.self,
                request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "SLOW_BLOCK")
            )
        }
        try await Task.sleep(nanoseconds: 30_000_000)
        let queued = Task {
            let _: SpeechRefinementOutput = try await backend.generateStructured(
                SpeechRefinementOutput.self,
                request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "QUEUED_CANCEL")
            )
        }
        try await Task.sleep(nanoseconds: 20_000_000)
        queued.cancel()
        do {
            try await queued.value
            XCTFail("Expected cancelled queued request to throw CancellationError")
        } catch is CancellationError {
            // expected
        }
        _ = try await blocker.value

        let afterCancel: SpeechRefinementOutput = try await backend.generateStructured(
            SpeechRefinementOutput.self,
            request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "QUEUE_HEALTHY")
        )
        XCTAssertEqual(afterCancel.cleanedText, "QUEUE_HEALTHY")

        await executor.shutdown()
    }

    // MARK: - 5. CompositeStochasticBackend Default Priority, Opt-Out & Overrides

    func testCompositeStochasticBackendDefaultsToMetalHybridAndRespectsOverrides() async throws {
        // Default stack puts MetalDirectDecodeBackend (hybrid_ane_overlapped) FIRST when configured/present
        let defaultStack = CompositeStochasticBackend.makeDefaultMacOSStack(environment: [
            "SKYDIVE_METAL_DECODE_BIN": "/nonexistent/metal",
            "SKYDIVE_METAL_DECODE_WEIGHTS": "/nonexistent/weights.bin",
            "SKYDIVE_METAL_DECODE_TOKENIZER": "/nonexistent/tok.json",
        ])
        let defaultProbed = await defaultStack.probeAllBackends()
        XCTAssertEqual(defaultProbed.first?.backendName, "Metal Single-Encoder Direct (Qwen3-1.7B-Skydive W8/Q4)")

        // Explicit SKYDIVE_PREFER_METAL_DECODE=0 disables Metal priority
        let disabledStack = CompositeStochasticBackend.makeDefaultMacOSStack(environment: [
            "SKYDIVE_PREFER_METAL_DECODE": "0",
            "SKYDIVE_METAL_DECODE_BIN": "/nonexistent/metal",
            "SKYDIVE_METAL_DECODE_WEIGHTS": "/nonexistent/weights.bin",
        ])
        let disabledProbed = await disabledStack.probeAllBackends()
        XCTAssertFalse(disabledProbed.contains { $0.backendName.contains("Metal Single-Encoder Direct") })

        // Explicit SKYDIVE_LLM_BASE_URL takes priority over default Metal
        let customURLStack = CompositeStochasticBackend.makeDefaultMacOSStack(environment: [
            "SKYDIVE_LLM_BASE_URL": "http://127.0.0.1:9999/v1",
            "SKYDIVE_METAL_DECODE_BIN": "/nonexistent/metal",
            "SKYDIVE_METAL_DECODE_WEIGHTS": "/nonexistent/weights.bin",
        ])
        let customProbed = await customURLStack.probeAllBackends()
        XCTAssertNotEqual(customProbed.first?.backendName, "Metal Single-Encoder Direct (Qwen3-1.7B-Skydive W8/Q4)")

        // Failover from unavailable Metal to healthy secondary
        let cfg = MetalDecodeBackendConfiguration(binaryPath: "/tmp/bin", weightsPath: "/tmp/w.bin", tokenizerPath: "/tmp/t.json")
        let failingMetal = MetalDirectDecodeBackend(
            configuration: cfg,
            executor: StubMetalDecodeExecutor(
                available: false,
                result: .failure(MetalDirectDecodeError.missingArtifacts(binaryPath: "/tmp/bin", weightsPath: "/tmp/w.bin"))
            )
        )
        let fallbackMetal = MetalDirectDecodeBackend(
            configuration: cfg,
            executor: StubMetalDecodeExecutor(
                available: true,
                result: .success(
                    MetalDecodeExecutionOutput(
                        rawText: "{\"isMeaningfulSpeech\": true, \"cleanedText\": \"Fallback succeeded\", \"removedFillersCount\": 0, \"detectedSelfCorrection\": false}",
                        decodeTokensPerSecond: 325.0,
                        effectiveBandwidthGBs: 320.0
                    )
                )
            )
        )
        let composite = CompositeStochasticBackend(backends: [failingMetal, fallbackMetal])
        let out: SpeechRefinementOutput = try await composite.generateStructured(
            SpeechRefinementOutput.self,
            request: StochasticGenerationRequest(systemInstructions: "sys", userPrompt: "test failover")
        )
        XCTAssertEqual(out.cleanedText, "Fallback succeeded")
    }

    // MARK: - 6. End-to-End Decode >=95% Roofline, Live ANE Overlap & Native C++ Tokenizer Parity Gate

    func testEndToEndDecodeRooflineReportPasses95PercentGateAndLosslessParity() throws {
        let reportURL = repoRootURL().appendingPathComponent("Benchmarks/results/decode_roofline_e2e.json")
        guard FileManager.default.fileExists(atPath: reportURL.path) else {
            throw XCTSkip("Benchmarks/results/decode_roofline_e2e.json not found (local-only artifact; generate it with scripts/eval_decode_roofline_e2e.py)")
        }
        let data = try Data(contentsOf: reportURL)

        struct SpecEvalSummary: Decodable {
            let exact_greedy_token_match_rate: Double
            let json_validity: Double
            let pass_rate: Double
            let median_decode_tok_s: Double
        }
        struct Batch1EvalSummary: Decodable {
            let json_validity: Double
            let pass_rate: Double
            let median_decode_tok_s: Double
        }
        struct DiskDecodeRooflineReport: Decodable {
            let backbone: String
            let default_draft_mode: String
            let c_tokenizer_exact_match_rate: Double
            let ane_overlapped_live_active: Bool
            let roofline_95pct_gate_passed: Bool
            let lossless_speculative_parity_passed: Bool
            let held_out_eval_batch1: Batch1EvalSummary
            let held_out_eval_spec_b4_lossless: SpecEvalSummary
            let measurements: [RooflineModeMeasurement]
        }

        let report = try JSONDecoder().decode(DiskDecodeRooflineReport.self, from: data)
        XCTAssertTrue(report.backbone.contains("Qwen3-1.7B-Skydive"))
        XCTAssertEqual(report.default_draft_mode, "hybrid_ane_overlapped")
        XCTAssertEqual(report.c_tokenizer_exact_match_rate, 1.0, accuracy: 1e-6, "Native C++ BPE tokenizer must match HuggingFace 20/20")
        XCTAssertTrue(report.ane_overlapped_live_active, "Live 24 MiB ANE SRAM drafter must run concurrently during overlapped decode")
        XCTAssertTrue(report.roofline_95pct_gate_passed, "All 3 E2E decode modes (GPU, ANE Cold-DRAM, Hybrid Spec) must hit >=95% roofline")
        XCTAssertTrue(report.lossless_speculative_parity_passed, "Lossless overlapped decode must match Batch=1 bit-for-bit with >=95% JSON validity")
        XCTAssertEqual(report.held_out_eval_spec_b4_lossless.exact_greedy_token_match_rate, 1.0, accuracy: 1e-6)
        XCTAssertGreaterThan(
            report.held_out_eval_spec_b4_lossless.median_decode_tok_s,
            report.held_out_eval_batch1.median_decode_tok_s,
            "Live overlapped ANE+GPU speculative decode must be strictly faster than Batch=1"
        )
        XCTAssertGreaterThanOrEqual(report.held_out_eval_batch1.json_validity, 0.95)
        XCTAssertGreaterThanOrEqual(report.held_out_eval_spec_b4_lossless.json_validity, 0.95)
        XCTAssertGreaterThanOrEqual(report.measurements.count, 3)

        let gate = RooflineGateEvaluator(minUtilizationRatio: 0.95, minCosineSimilarity: 0.99)
        let verdict = gate.evaluate(measurements: report.measurements)
        XCTAssertTrue(verdict.passed, "E2E Decode Roofline 95% gate failed: \(verdict.failures.joined(separator: "; "))")
    }

    func testQ4G64MetalKernelsUseFP32AccumulatorsToPreventHalfOverflow() throws {
        let srcURL = repoRootURL().appendingPathComponent("scripts/qwen3_metal_single_encoder.mm")
        let source = try String(contentsOf: srcURL, encoding: .utf8)
        XCTAssertFalse(
            source.contains("half qd = dot("),
            "Q4_G64 GEMV/GEMM kernels must accumulate in float32, not FP16 half (prevents Inf/NaN -> token-0 '!!!!!' degeneration)"
        )
        XCTAssertFalse(
            source.contains("half qg = dot("),
            "Q4_G64 SwiGLU kernels must accumulate gate/up dots in float32, not FP16 half"
        )
        XCTAssertTrue(
            source.contains("float qd = dot(x0, float4(gx & uchar4(0x0F)))"),
            "q4_dot_b1 must use FP32 float4 dot accumulation"
        )
    }
}

// MARK: - Thread-Safe Test Doubles

private final class StubMetalDecodeExecutor: MetalDirectDecodeExecuting, @unchecked Sendable {
    private let lock = NSLock()
    private let available: Bool
    private let result: Result<MetalDecodeExecutionOutput, Error>
    private var _calls = 0

    init(available: Bool, result: Result<MetalDecodeExecutionOutput, Error>) {
        self.available = available
        self.result = result
    }

    var callCount: Int { lock.withLock { _calls } }

    func isAvailable(configuration: MetalDecodeBackendConfiguration) async -> Bool {
        available
    }

    func execute(
        configuration: MetalDecodeBackendConfiguration,
        request: StochasticGenerationRequest
    ) async throws -> MetalDecodeExecutionOutput {
        lock.withLock { _calls += 1 }
        return try result.get()
    }
}

private struct MockVLMBackend: StochasticModelBackend {
    let backendName = "MockVLMSecondary"
    let json: String

    func checkHealth() async -> StochasticBackendStatus {
        StochasticBackendStatus(backendName: backendName, isAvailable: true, detail: "OK", activeModel: "SmolVLM2")
    }

    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        try JSONPayloadExtractor.decode(T.self, from: json)
    }
}
