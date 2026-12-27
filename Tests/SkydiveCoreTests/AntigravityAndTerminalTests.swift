import Foundation
import XCTest
@testable import SkydiveCore

final class AntigravityAndTerminalTests: XCTestCase {
    override func tearDown() {
        MockURLProtocol.handler = nil
        super.tearDown()
    }

    func testAntigravityClientSendsConnectHeadersAndParsesConversations() async throws {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [MockURLProtocol.self]
        let session = URLSession(configuration: config)

        let tempRoot = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-ag-test-\(UUID().uuidString)")
        let logDir = tempRoot
            .appendingPathComponent("brain/conv-123/.system_generated/logs")
        try FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let jsonl = """
        {"role":"user","text":"Implement Skydive locally"}
        not valid json line
        {"role":"assistant","text":"All 24 unit tests passed."}
        {"role":"assistant","text":"truncated trailing
        """
        try jsonl.write(to: logDir.appendingPathComponent("transcript.jsonl"), atomically: true, encoding: .utf8)

        MockURLProtocol.handler = { request in
            XCTAssertEqual(request.value(forHTTPHeaderField: "Connect-Protocol-Version"), "1")
            XCTAssertEqual(request.value(forHTTPHeaderField: "x-antigravity-csrf-token"), "csrf-secret")
            XCTAssertEqual(request.value(forHTTPHeaderField: "Content-Type"), "application/json")
            XCTAssertTrue(request.url?.path.contains("ListConversations") == true)

            let payload = """
            {
              "conversations": [
                {
                  "id": "conv-123",
                  "metadata": { "projectId": "proj-1", "tags": ["skydive"] },
                  "annotations": { "title": "Local Skydive Build", "pinned": true, "starred": false, "archived": false },
                  "state": { "summary": "Building Skydive in Swift", "runState": "RUN_STATE_IDLE" }
                }
              ]
            }
            """
            let response = HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            return (response, Data(payload.utf8))
        }

        let client = LiveAntigravitySessionClient(
            configuration: AntigravityConfiguration(
                lsAddress: "127.0.0.1:55221",
                csrfToken: "csrf-secret",
                projectId: "proj-1",
                appDataDirectory: tempRoot
            ),
            session: session
        )

        let sessions = await client.listSessions(limit: 10, includeArchived: false)
        XCTAssertEqual(sessions.count, 1)
        XCTAssertEqual(sessions[0].id, "conv-123")
        XCTAssertEqual(sessions[0].displayName, "Local Skydive Build")
        XCTAssertTrue(sessions[0].pinned)
        XCTAssertEqual(sessions[0].recentMessages.count, 2)
        XCTAssertEqual(sessions[0].recentMessages.last?.text, "All 24 unit tests passed.")
    }

    func testAntigravityClientGracefullyFallsBackToBrainDirOnHTTP500() async throws {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [MockURLProtocol.self]
        let session = URLSession(configuration: config)

        let tempRoot = FileManager.default.temporaryDirectory.appendingPathComponent("skydive-ag-fb-\(UUID().uuidString)")
        let logDir = tempRoot.appendingPathComponent("brain/conv-offline/.system_generated/logs")
        try FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        try #"{"role":"user","text":"Check offline fallback"}"#.write(
            to: logDir.appendingPathComponent("transcript.jsonl"),
            atomically: true,
            encoding: .utf8
        )

        MockURLProtocol.handler = { request in
            let response = HTTPURLResponse(url: request.url!, statusCode: 500, httpVersion: nil, headerFields: nil)!
            return (response, Data("internal error".utf8))
        }

        let client = LiveAntigravitySessionClient(
            configuration: AntigravityConfiguration(
                lsAddress: "127.0.0.1:55221",
                csrfToken: "csrf-secret",
                appDataDirectory: tempRoot
            ),
            session: session
        )

        let sessions = await client.listSessions(limit: 5, includeArchived: false)
        XCTAssertEqual(sessions.count, 1)
        XCTAssertEqual(sessions[0].id, "conv-offline")
        XCTAssertEqual(sessions[0].summary, "Check offline fallback")
    }

    func testTerminalAppleScriptSnapshotParserAndANSISanitizer() {
        let fieldSep = String(UnicodeScalar(31))
        let recSep = String(UnicodeScalar(30))
        let rawRecord = [
            "108",
            "2",
            "skydive — agy — 120x40",
            "Skydive Session",
            "/dev/ttys004",
            "login,zsh,agy",
            "true",
            "true",
            "true",
            "100,80,1100,780",
            "\u{001B}[32m✓ Build complete!\u{001B}[0m\n⠋⠙⠹ ──────────\nReady for input",
        ].joined(separator: fieldSep) + recSep

        let tabs = MacOSTerminalSurfaceProvider.parseAppleTerminalSnapshot(rawRecord)
        XCTAssertEqual(tabs.count, 1)
        let tab = tabs[0]
        XCTAssertEqual(tab.windowID, 108)
        XCTAssertEqual(tab.tabIndex, 2)
        XCTAssertEqual(tab.displayTitle, "Skydive Session")
        XCTAssertEqual(tab.processes, ["login", "zsh", "agy"])
        XCTAssertTrue(tab.isFrontmost)
        XCTAssertEqual(tab.bounds, CodableRect(x: 100, y: 80, width: 1000, height: 700))

        let cleaned = ANSITextSanitizer.stripANSIAndControlSequences(tab.visibleContents)
        XCTAssertTrue(cleaned.contains("Build complete!"))
        XCTAssertTrue(cleaned.contains("Ready for input"))
        XCTAssertFalse(cleaned.contains("\u{001B}"))
        XCTAssertFalse(cleaned.contains("⠋"))
        XCTAssertFalse(cleaned.contains("──────────"))
    }
}

final class MockURLProtocol: URLProtocol, @unchecked Sendable {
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
