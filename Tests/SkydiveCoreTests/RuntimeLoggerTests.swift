import Foundation
import XCTest
@testable import SkydiveCore

final class RuntimeLoggerTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-runtime-logger-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    func testSanitizeSingleLineEdgeCases() {
        XCTAssertEqual(SkydiveRuntimeLogger.sanitizeSingleLine(""), "")
        XCTAssertEqual(SkydiveRuntimeLogger.sanitizeSingleLine("   \n\t\r  "), "")
        XCTAssertEqual(SkydiveRuntimeLogger.sanitizeSingleLine("hello", maxLength: 0), "")
        XCTAssertEqual(
            SkydiveRuntimeLogger.sanitizeSingleLine("line1\n\tline2\r\n  line3\u{0007}\u{001B}"),
            "line1 line2 line3"
        )
        let truncated = SkydiveRuntimeLogger.sanitizeSingleLine(String(repeating: "a", count: 50), maxLength: 10)
        XCTAssertEqual(truncated, "aaaaaaa...")
        XCTAssertEqual(truncated.count, 10)
    }

    func testWritesFormattedLinesAndRespectsDisabledFlag() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let logURL = dir.appendingPathComponent("nested/runtime.log")

        // Disabled logger must not create file or write lines
        let disabled = SkydiveRuntimeLogger(logFileURL: logURL, mirrorToStderr: false, enabled: false)
        disabled.info("orchestrator", "should not be written")
        XCTAssertFalse(FileManager.default.fileExists(atPath: logURL.path))
        XCTAssertTrue(disabled.recentLines().isEmpty)

        // Enabled logger creates parent directory & writes clean single-line entries
        let logger = SkydiveRuntimeLogger(logFileURL: logURL, mirrorToStderr: false, enabled: true)
        logger.info("", "empty component defaults to skydive")
        logger.warn("stt.whisper", "multi\nline\tmessage")
        logger.error("orchestrator", "boom")

        let lines = logger.recentLines(limit: 10)
        XCTAssertEqual(lines.count, 3)
        XCTAssertTrue(lines[0].contains("[INFO] [skydive] empty component defaults to skydive"))
        XCTAssertTrue(lines[1].contains("[WARN] [stt.whisper] multi line message"))
        XCTAssertTrue(lines[2].contains("[ERROR] [orchestrator] boom"))

        // Boundary limits on recentLines
        XCTAssertTrue(logger.recentLines(limit: 0).isEmpty)
        XCTAssertEqual(logger.recentLines(limit: 2).count, 2)
        XCTAssertEqual(logger.recentLines(limit: 1).first, lines[2])
    }

    func testRotatesLogFileWhenExceedingMaxBytesAndReplacesPreviousBackup() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let logURL = dir.appendingPathComponent("runtime.log")
        let backupURL = URL(fileURLWithPath: logURL.path + ".1")

        // Minimum cap is clamped to 1024 bytes; write enough lines to trigger at least two rotations.
        let logger = SkydiveRuntimeLogger(logFileURL: logURL, maxFileBytes: 1024, mirrorToStderr: false, enabled: true)
        let payload = String(repeating: "x", count: 160)
        for i in 0..<20 {
            logger.info("rot", "seq=\(i) \(payload)")
        }

        XCTAssertTrue(FileManager.default.fileExists(atPath: logURL.path), "Active runtime.log must exist after rotation")
        XCTAssertTrue(FileManager.default.fileExists(atPath: backupURL.path), "Rotated runtime.log.1 backup must exist")

        let activeSize = ((try? FileManager.default.attributesOfItem(atPath: logURL.path)[.size]) as? NSNumber)?.intValue ?? 0
        XCTAssertLessThanOrEqual(activeSize, 1024, "Active log file must remain bounded by maxFileBytes")

        let latestLines = logger.recentLines(limit: 5)
        XCTAssertTrue(latestLines.last?.contains("seq=19") == true, "Latest line must be preserved in active log")
    }

    func testConcurrentWritesRemainWellFormedSingleLines() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let logURL = dir.appendingPathComponent("concurrent.log")
        let logger = SkydiveRuntimeLogger(logFileURL: logURL, maxFileBytes: 1024 * 1024, mirrorToStderr: false, enabled: true)

        await withTaskGroup(of: Void.self) { group in
            for idx in 0..<40 {
                group.addTask {
                    logger.info("worker-\(idx % 4)", "entry-\(idx)")
                }
            }
        }

        let lines = logger.recentLines(limit: 100)
        XCTAssertEqual(lines.count, 40)
        for line in lines {
            XCTAssertTrue(line.contains("[INFO] [worker-"))
        }
    }

    @MainActor
    func testOrchestratorLogsDeliveryMethodAndInjectionFailureErrors() async throws {
        let dir = try makeTempDir()
        defer {
            SkydiveRuntimeLogger.shared.configure(
                logFileURL: SkydiveRuntimeLogger.defaultLogFileURL,
                mirrorToStderr: false,
                enabled: false
            )
            try? FileManager.default.removeItem(at: dir)
        }
        let logURL = dir.appendingPathComponent("orchestrator.log")
        SkydiveRuntimeLogger.shared.configure(logFileURL: logURL, mirrorToStderr: false, enabled: true)

        let antigravityCursor = CursorContext(
            appName: "Antigravity",
            bundleIdentifier: "com.google.antigravity",
            windowTitle: "Problem Definition and Gr...",
            elementRole: "AXTextArea",
            isEditable: true,
            isTerminalOrAgentPrompt: false
        )

        // 1. Successful dictation turn records `method=pasteboard_cmd_v`.
        let okRecorder = InteractionFlightRecorder(rootDirectory: dir.appendingPathComponent("ok-rec"))
        let okOrch = SkydiveOrchestrator(
            backend: LoggerDummyBackend(),
            speechInput: LoggerDummySpeechInput(),
            speechOutput: LoggerDummySpeechOutput(),
            cursorInspector: LoggerStaticCursorInspector(cursor: antigravityCursor),
            textInjector: LoggerControlledInjector(error: nil),
            terminalProvider: LoggerDummyTerminalProvider(),
            antigravityClient: LoggerDummyAntigravityClient(),
            screenCapture: nil,
            flightRecorder: okRecorder,
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false
        )
        _ = await okOrch.dispatch(.finalTranscript("hello world"))

        // 2. Failed injection logs `[ERROR] [orchestrator] injection failed` and `err=`.
        let errRecorder = InteractionFlightRecorder(rootDirectory: dir.appendingPathComponent("err-rec"))
        let errOrch = SkydiveOrchestrator(
            backend: LoggerDummyBackend(),
            speechInput: LoggerDummySpeechInput(),
            speechOutput: LoggerDummySpeechOutput(),
            cursorInspector: LoggerStaticCursorInspector(cursor: antigravityCursor),
            textInjector: LoggerControlledInjector(error: KeystrokeSynthesisError.accessibilityPermissionRequired),
            terminalProvider: LoggerDummyTerminalProvider(),
            antigravityClient: LoggerDummyAntigravityClient(),
            screenCapture: nil,
            flightRecorder: errRecorder,
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false
        )
        _ = await errOrch.dispatch(.finalTranscript("hello again"))

        let lines = SkydiveRuntimeLogger.shared.recentLines(limit: 20)
        XCTAssertTrue(
            lines.contains { $0.contains("turn app=\"Antigravity\" action=dictate method=pasteboard_cmd_v") },
            "Expected successful turn log to record method=pasteboard_cmd_v, got: \(lines)"
        )
        XCTAssertTrue(
            lines.contains { $0.contains("[ERROR] [orchestrator] injection failed app=\"Antigravity\" action=dictate") },
            "Expected injection failure ERROR line, got: \(lines)"
        )
        XCTAssertTrue(
            lines.contains { $0.contains("action=dictate err=") },
            "Expected failed turn summary to include err=..., got: \(lines)"
        )
    }
}

private struct LoggerDummyBackend: StochasticModelBackend {
    let backendName = "LoggerDummy"
    func checkHealth() async -> StochasticBackendStatus {
        StochasticBackendStatus(backendName: backendName, isAvailable: true, detail: "ok")
    }
    func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        throw StochasticBackendError.invalidResponse("unused")
    }
}

private struct LoggerDummySpeechInput: SpeechInputBackend {
    let backendName = "LoggerSTT"
    func startListening(onEvent: @escaping @Sendable (SpeechInputEvent) -> Void) async throws {}
    func stopListening() async {}
}

private struct LoggerDummySpeechOutput: SpeechOutputBackend {
    let backendName = "LoggerTTS"
    var isSpeaking: Bool { false }
    func speak(_ text: String, rate: Float?) async {}
    func stopImmediately() async {}
}

private struct LoggerStaticCursorInspector: CursorInspector {
    let cursor: CursorContext
    func isAccessibilityTrusted() -> Bool { true }
    func inspectFocusedCursor() async -> CursorContext { cursor }
}

private struct LoggerControlledInjector: TextInjector {
    let error: Error?
    func inject(text: String, submit: Bool, cursor: CursorContext) async throws -> TextInjectionResult {
        if let error { throw error }
        return TextInjectionResult(method: .pasteboardCmdV, submittedReturn: submit, restoredPasteboard: true)
    }
    func submitCurrentInput() async throws -> TextInjectionResult {
        if let error { throw error }
        return TextInjectionResult(method: .submitReturnOnly, submittedReturn: true, restoredPasteboard: false)
    }
}

private struct LoggerDummyTerminalProvider: TerminalSurfaceProvider {
    func listTerminalTabs() async -> [TerminalTabSnapshot] { [] }
    func focusWindow(windowID: Int, tabIndex: Int?, appBundleID: String?) async -> CodableRect? { nil }
    func openCommandInNewTerminalTab(command: String) async throws {}
}

private struct LoggerDummyAntigravityClient: AntigravitySessionClient {
    func listSessions(limit: Int, includeArchived: Bool) async -> [AntigravitySessionSnapshot] { [] }
    func getSession(conversationID: String) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: conversationID, title: "Stub")
    }
    func createSession(title: String?, prompt: String?, tags: [String]) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: "conv-new", title: title ?? "New")
    }
    func updateSession(conversationID: String, title: String?, pinned: Bool?, starred: Bool?, archived: Bool?) async throws -> AntigravitySessionSnapshot {
        AntigravitySessionSnapshot(id: conversationID, title: title ?? "Updated")
    }
    func buildResumeCommand(conversationID: String?) -> String { "agy" }
}
