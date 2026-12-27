import Foundation

/// Configuration for connecting to Antigravity's local Connect HTTP+JSON `ConversationService`
/// and reading local conversation transcripts (`~/.gemini/antigravity-cli/brain`).
public struct AntigravityConfiguration: Sendable, Equatable {
    public let lsAddress: String?
    public let csrfToken: String?
    public let projectId: String?
    public let appDataDirectory: URL
    public let agyExecutablePath: String

    public init(
        lsAddress: String? = nil,
        csrfToken: String? = nil,
        projectId: String? = nil,
        appDataDirectory: URL? = nil,
        agyExecutablePath: String = "\(FileManager.default.homeDirectoryForCurrentUser.path)/.local/bin/agy"
    ) {
        self.lsAddress = lsAddress
        self.csrfToken = csrfToken
        self.projectId = projectId
        self.appDataDirectory = appDataDirectory
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".gemini/antigravity-cli")
        self.agyExecutablePath = agyExecutablePath
    }

    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> AntigravityConfiguration {
        let dataDir: URL
        if let rawDir = env["ANTIGRAVITY_APP_DATA_DIR"], !rawDir.isEmpty {
            dataDir = URL(fileURLWithPath: rawDir)
        } else {
            dataDir = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".gemini/antigravity-cli")
        }
        let agyExe = env["ANTIGRAVITY_AGENTAPI_EXE"]
            ?? "\(FileManager.default.homeDirectoryForCurrentUser.path)/.local/bin/agy"

        return AntigravityConfiguration(
            lsAddress: env["ANTIGRAVITY_LS_ADDRESS"],
            csrfToken: env["ANTIGRAVITY_CSRF_TOKEN"],
            projectId: env["ANTIGRAVITY_PROJECT_ID"],
            appDataDirectory: dataDir,
            agyExecutablePath: agyExe
        )
    }

    public var isServiceConfigured: Bool {
        guard let addr = lsAddress, !addr.isEmpty, let token = csrfToken, !token.isEmpty else {
            return false
        }
        return true
    }
}

public enum AntigravityClientError: Error, Sendable, Equatable, LocalizedError {
    case notConfigured
    case httpError(Int, String)
    case transportError(String)
    case decodingError(String)

    public var errorDescription: String? {
        switch self {
        case .notConfigured:
            return "Antigravity ConversationService environment variables (ANTIGRAVITY_LS_ADDRESS / ANTIGRAVITY_CSRF_TOKEN) are not set."
        case .httpError(let code, let body):
            return "Antigravity ConversationService returned HTTP \(code): \(body)"
        case .transportError(let detail):
            return "Antigravity ConversationService transport error: \(detail)"
        case .decodingError(let detail):
            return "Antigravity ConversationService decoding error: \(detail)"
        }
    }
}

/// Canonical abstraction for inspecting and managing Antigravity sessions.
public protocol AntigravitySessionClient: Sendable {
    func listSessions(limit: Int, includeArchived: Bool) async -> [AntigravitySessionSnapshot]
    func getSession(conversationID: String) async throws -> AntigravitySessionSnapshot
    func createSession(title: String?, prompt: String?, tags: [String]) async throws -> AntigravitySessionSnapshot
    func updateSession(
        conversationID: String,
        title: String?,
        pinned: Bool?,
        starred: Bool?,
        archived: Bool?
    ) async throws -> AntigravitySessionSnapshot
    func buildResumeCommand(conversationID: String?) -> String
}

/// Live client speaking Connect HTTP+JSON to Antigravity's `product.v1.ConversationService`
/// with automatic local `transcript.jsonl` enrichment & filesystem fallback.
public struct LiveAntigravitySessionClient: AntigravitySessionClient, Sendable {
    public let configuration: AntigravityConfiguration
    private let session: URLSession

    public init(
        configuration: AntigravityConfiguration = .fromEnvironment(),
        session: URLSession? = nil
    ) {
        self.configuration = configuration
        if let session {
            self.session = session
        } else {
            let cfg = URLSessionConfiguration.ephemeral
            cfg.timeoutIntervalForRequest = 5
            cfg.timeoutIntervalForResource = 8
            self.session = URLSession(configuration: cfg)
        }
    }

    public func listSessions(limit: Int = 20, includeArchived: Bool = false) async -> [AntigravitySessionSnapshot] {
        if configuration.isServiceConfigured {
            let body: [String: Any] = [
                "pageSize": min(max(limit, 1), 100),
                "includeArchived": includeArchived,
            ]
            if let response: ListConversationsResponse = try? await callRPC(
                method: "ListConversations",
                jsonBody: body
            ) {
                return response.conversations.map { conv in
                    var snapshot = conv.toSnapshot()
                    snapshot.recentMessages = Self.readTranscriptTail(
                        conversationID: conv.id,
                        appDataDirectory: configuration.appDataDirectory,
                        maxTurns: 4
                    )
                    return snapshot
                }
            }
        }

        // Graceful fallback: enumerate local brain directories if ConversationService is unreachable.
        return Self.discoverLocalBrainSessions(
            appDataDirectory: configuration.appDataDirectory,
            limit: limit
        )
    }

    public func getSession(conversationID: String) async throws -> AntigravitySessionSnapshot {
        let response: ConversationDTO = try await callRPC(
            method: "GetConversation",
            jsonBody: ["conversationId": conversationID]
        )
        var snapshot = response.toSnapshot()
        snapshot.recentMessages = Self.readTranscriptTail(
            conversationID: conversationID,
            appDataDirectory: configuration.appDataDirectory,
            maxTurns: 6
        )
        return snapshot
    }

    public func createSession(
        title: String?,
        prompt: String?,
        tags: [String] = ["skydive"]
    ) async throws -> AntigravitySessionSnapshot {
        var body: [String: Any] = ["tags": tags]
        if let projectId = configuration.projectId, !projectId.isEmpty {
            body["projectId"] = projectId
        }
        if let title, !title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            body["title"] = title
        }
        if let prompt, !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            body["prompt"] = [["text": prompt]]
        }

        let response: CreateConversationResponse = try await callRPC(
            method: "CreateConversation",
            jsonBody: body
        )
        return response.conversation.toSnapshot()
    }

    public func updateSession(
        conversationID: String,
        title: String? = nil,
        pinned: Bool? = nil,
        starred: Bool? = nil,
        archived: Bool? = nil
    ) async throws -> AntigravitySessionSnapshot {
        var annotations: [String: Any] = [:]
        if let title { annotations["title"] = title }
        if let pinned { annotations["pinned"] = pinned }
        if let starred { annotations["starred"] = starred }
        if let archived { annotations["archived"] = archived }

        let response: ConversationDTO = try await callRPC(
            method: "UpdateConversation",
            jsonBody: [
                "conversationId": conversationID,
                "annotations": annotations,
            ]
        )
        return response.toSnapshot()
    }

    public func buildResumeCommand(conversationID: String?) -> String {
        let quotedExe = Self.shellQuote(configuration.agyExecutablePath)
        if let conversationID, !conversationID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return "\(quotedExe) --conversation \(Self.shellQuote(conversationID))"
        }
        return quotedExe
    }

    // MARK: - Connect HTTP+JSON Transport

    private func callRPC<T: Decodable>(method: String, jsonBody: [String: Any]) async throws -> T {
        guard let address = configuration.lsAddress, !address.isEmpty,
              let csrfToken = configuration.csrfToken, !csrfToken.isEmpty,
              let url = URL(string: "http://\(address)/product.v1.ConversationService/\(method)")
        else {
            throw AntigravityClientError.notConfigured
        }

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("1", forHTTPHeaderField: "Connect-Protocol-Version")
        request.setValue(csrfToken, forHTTPHeaderField: "x-antigravity-csrf-token")
        request.httpBody = try JSONSerialization.data(withJSONObject: jsonBody, options: [])

        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: request)
        } catch {
            throw AntigravityClientError.transportError(error.localizedDescription)
        }

        guard let http = response as? HTTPURLResponse else {
            throw AntigravityClientError.transportError("Non-HTTP response")
        }
        guard (200...299).contains(http.statusCode) else {
            let preview = String(data: data.prefix(300), encoding: .utf8) ?? ""
            throw AntigravityClientError.httpError(http.statusCode, preview)
        }

        do {
            return try JSONDecoder().decode(T.self, from: data)
        } catch {
            throw AntigravityClientError.decodingError(error.localizedDescription)
        }
    }

    // MARK: - Local Transcript JSONL Reader (Resilient to Malformed / Truncated Lines)

    public static func readTranscriptTail(
        conversationID: String,
        appDataDirectory: URL,
        maxTurns: Int = 6
    ) -> [TranscriptTurnSummary] {
        let transcriptURL = appDataDirectory
            .appendingPathComponent("brain")
            .appendingPathComponent(conversationID)
            .appendingPathComponent(".system_generated/logs/transcript.jsonl")

        guard FileManager.default.fileExists(atPath: transcriptURL.path),
              let data = try? Data(contentsOf: transcriptURL),
              !data.isEmpty
        else {
            return []
        }

        // Read at most the trailing 128 KB so huge transcripts stay instant.
        let tailData = data.count > 131_072 ? data.suffix(131_072) : data
        let content = String(decoding: tailData, as: UTF8.self)
        return parseTranscriptJSONL(content, maxTurns: maxTurns)
    }

    public static func parseTranscriptJSONL(_ jsonl: String, maxTurns: Int = 6) -> [TranscriptTurnSummary] {
        guard !jsonl.isEmpty, maxTurns > 0 else { return [] }
        var turns: [TranscriptTurnSummary] = []

        for rawLine in jsonl.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            guard line.hasPrefix("{"), line.hasSuffix("}"),
                  let lineData = line.data(using: .utf8),
                  let obj = (try? JSONSerialization.jsonObject(with: lineData)) as? [String: Any]
            else {
                continue
            }

            let role = (obj["role"] as? String)
                ?? (obj["sender"] as? String)
                ?? (obj["type"] as? String)
                ?? "unknown"
            let timestamp = obj["timestamp"] as? String

            let text = extractTextField(from: obj).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { continue }
            turns.append(TranscriptTurnSummary(role: role, text: text, timestamp: timestamp))
        }

        return Array(turns.suffix(maxTurns))
    }

    private static func extractTextField(from obj: [String: Any]) -> String {
        if let direct = obj["text"] as? String, !direct.isEmpty {
            return direct
        }
        if let content = obj["content"] as? String, !content.isEmpty {
            return content
        }
        if let message = obj["message"] as? String, !message.isEmpty {
            return message
        }
        if let parts = obj["parts"] as? [[String: Any]] {
            let joined = parts.compactMap { $0["text"] as? String }.joined(separator: " ")
            if !joined.isEmpty { return joined }
        }
        if let contentArray = obj["content"] as? [[String: Any]] {
            let joined = contentArray.compactMap { $0["text"] as? String }.joined(separator: " ")
            if !joined.isEmpty { return joined }
        }
        return ""
    }

    public static func discoverLocalBrainSessions(appDataDirectory: URL, limit: Int) -> [AntigravitySessionSnapshot] {
        let brainDir = appDataDirectory.appendingPathComponent("brain")
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: brainDir,
            includingPropertiesForKeys: [.isDirectoryKey, .contentModificationDateKey],
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }

        let sorted = entries.sorted { lhs, rhs in
            let lDate = (try? lhs.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            let rDate = (try? rhs.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            return lDate > rDate
        }

        var sessions: [AntigravitySessionSnapshot] = []
        for dir in sorted.prefix(limit) {
            let isDir = (try? dir.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false
            guard isDir else { continue }
            let convID = dir.lastPathComponent
            let recent = readTranscriptTail(conversationID: convID, appDataDirectory: appDataDirectory, maxTurns: 3)
            let summary = recent.first(where: { $0.role.lowercased().contains("user") })?.text
                ?? recent.last?.text
                ?? ""
            sessions.append(
                AntigravitySessionSnapshot(
                    id: convID,
                    title: "",
                    summary: String(summary.prefix(120)),
                    runState: "RUN_STATE_IDLE",
                    recentMessages: recent
                )
            )
        }
        return sessions
    }

    public static func shellQuote(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }
}

// MARK: - Connect Wire DTOs

private struct ListConversationsResponse: Decodable {
    let conversations: [ConversationDTO]
    let nextPageToken: String?

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.conversations = (try? container.decode([ConversationDTO].self, forKey: .conversations)) ?? []
        self.nextPageToken = try? container.decode(String.self, forKey: .nextPageToken)
    }

    enum CodingKeys: String, CodingKey {
        case conversations
        case nextPageToken
    }
}

private struct CreateConversationResponse: Decodable {
    let conversation: ConversationDTO
}

private struct ConversationDTO: Decodable {
    struct Metadata: Decodable {
        let projectId: String?
        let tags: [String]?
    }
    struct Annotations: Decodable {
        let title: String?
        let tags: [String]?
        let archived: Bool?
        let pinned: Bool?
        let starred: Bool?
    }
    struct State: Decodable {
        let summary: String?
        let runState: String?
        let updateTime: String?
    }

    let id: String
    let metadata: Metadata?
    let annotations: Annotations?
    let state: State?

    func toSnapshot() -> AntigravitySessionSnapshot {
        let combinedTags = (annotations?.tags ?? []) + (metadata?.tags ?? [])
        var seen = Set<String>()
        let dedupTags = combinedTags.filter { seen.insert($0).inserted }

        return AntigravitySessionSnapshot(
            id: id,
            title: annotations?.title ?? "",
            summary: state?.summary ?? "",
            runState: state?.runState ?? "RUN_STATE_IDLE",
            updateTime: state?.updateTime,
            projectId: metadata?.projectId,
            pinned: annotations?.pinned ?? false,
            starred: annotations?.starred ?? false,
            archived: annotations?.archived ?? false,
            tags: dedupTags
        )
    }
}
