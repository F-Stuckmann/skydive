import Foundation

/// Strips ANSI CSI/OSC escape sequences, terminal spinner braille characters, and noisy box-drawing borders
/// so local models and TTS engines receive clean text.
public enum ANSITextSanitizer {
    public static func stripANSIAndControlSequences(_ input: String) -> String {
        guard !input.isEmpty else { return "" }
        var output = input

        // 1. Strip OSC sequences (e.g. hyperlinks, window title updates): ESC ] ... (BEL | ESC \)
        output = output.replacingOccurrences(
            of: #"\u001B\][^\u0007\u001B]*(\u0007|\u001B\\)"#,
            with: "",
            options: .regularExpression
        )
        // 2. Strip CSI sequences (colors, cursor movement, erase line): ESC [ ... final byte
        output = output.replacingOccurrences(
            of: #"\u001B\[[0-?]*[ -/]*[@-~]"#,
            with: "",
            options: .regularExpression
        )
        // 3. Strip remaining 2-byte ESC sequences
        output = output.replacingOccurrences(
            of: #"\u001B[@-Z\\-_]"#,
            with: "",
            options: .regularExpression
        )
        // 4. Remove braille spinner glyphs (U+2800..U+28FF) and repeated box-drawing runs
        output = output.replacingOccurrences(
            of: #"[\u2800-\u28FF]+"#,
            with: "",
            options: .regularExpression
        )
        output = output.replacingOccurrences(
            of: #"[─━│┃┌┐└┘├┤┬┴┼═║╔╗╚╝╠╣╦╩╬╭╮╯╰]{3,}"#,
            with: " ",
            options: .regularExpression
        )
        // 5. Normalize CR/LF and excessive blank lines
        output = output.replacingOccurrences(of: "\r\n", with: "\n")
        output = output.replacingOccurrences(of: "\r", with: "\n")
        output = output.replacingOccurrences(of: #"\n{3,}"#, with: "\n\n", options: .regularExpression)
        output = output.replacingOccurrences(of: #"[ \t]{2,}"#, with: " ", options: .regularExpression)

        return output.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// Stochastic reader that transforms terminal buffers, Antigravity transcripts, multi-session overviews,
/// or selected text anywhere on macOS into crisp, natural ear-friendly spoken output.
public struct StochasticContentReader: Sendable {
    private let backend: any StochasticModelBackend

    public init(backend: any StochasticModelBackend) {
        self.backend = backend
    }

    public func synthesize(
        sourceKind: ReadingSourceKind,
        style: ReadingStyleKind = .conciseSummary,
        workspace: WorkspaceSnapshot,
        targetConversationID: String? = nil,
        targetWindowID: Int? = nil,
        userQuestion: String? = nil
    ) async -> ReadingSynthesisOutput {
        let extracted = extractRawSource(
            sourceKind: sourceKind,
            workspace: workspace,
            targetConversationID: targetConversationID,
            targetWindowID: targetWindowID
        )

        guard !extracted.body.isEmpty else {
            return ReadingSynthesisOutput(
                spokenText: "There is nothing to read right now.",
                headline: "Nothing to read",
                hasUrgentQuestionOrError: false
            )
        }

        let styleInstruction: String
        switch style {
        case .conciseSummary:
            styleInstruction = "Synthesize a concise, natural spoken briefing (2 to 4 short sentences) optimized for listening. Omit raw file paths, markdown ticks, and noisy log prefixes; highlight any waiting questions, approvals, or errors."
        case .verbatimExcerpt:
            styleInstruction = "Clean only raw markdown/ANSI noise while reading the key message or error nearly verbatim so the user hears the exact wording."
        }

        let systemInstructions = """
        You are Skydive's spoken content reader.
        \(styleInstruction)
        Write plain spoken English (no markdown asterisks, no backticks, no bullet symbols).
        """

        let prompt = """
        Source Label: \(extracted.label)
        Reading Style: \(style.rawValue)
        User Request: \(userQuestion ?? "Read this aloud")

        CONTENT:
        \(String(extracted.body.suffix(4000)))
        """

        let request = StochasticGenerationRequest(
            systemInstructions: systemInstructions,
            userPrompt: prompt,
            temperature: 0.15,
            maxTokens: 400
        )

        do {
            let output = try await backend.generateStructured(ReadingSynthesisOutput.self, request: request)
            let cleanedSpoken = output.spokenText.trimmingCharacters(in: .whitespacesAndNewlines)
            if !cleanedSpoken.isEmpty {
                return output
            }
        } catch {
            // Fall through to deterministic clean speech fallback below.
        }

        return fallbackSpokenOutput(label: extracted.label, body: extracted.body, style: style)
    }

    public func extractRawSource(
        sourceKind: ReadingSourceKind,
        workspace: WorkspaceSnapshot,
        targetConversationID: String? = nil,
        targetWindowID: Int? = nil
    ) -> (label: String, body: String) {
        switch sourceKind {
        case .selectedText:
            let selected = ANSITextSanitizer.stripANSIAndControlSequences(workspace.cursor.selectedText)
            return ("Selected text in \(workspace.cursor.appName)", selected)

        case .activeTerminal:
            let tab: TerminalTabSnapshot?
            if let windowID = targetWindowID {
                tab = workspace.terminalTabs.first(where: { $0.windowID == windowID && $0.isSelected })
                    ?? workspace.terminalTabs.first(where: { $0.windowID == windowID })
            } else {
                tab = workspace.activeTerminalTab
            }
            guard let tab else {
                return ("Terminal", "")
            }
            let cleaned = ANSITextSanitizer.stripANSIAndControlSequences(tab.visibleContents)
            return ("Terminal: \(tab.displayTitle)", cleaned)

        case .matchedSession:
            let session: AntigravitySessionSnapshot?
            if let id = targetConversationID {
                session = workspace.antigravitySessions.first(where: { $0.id == id })
            } else {
                session = workspace.antigravitySessions.first
            }
            guard let session else {
                return ("Antigravity session", "")
            }
            var parts: [String] = [
                "Session: \(session.displayName)",
                "State: \(session.runState)",
            ]
            if !session.summary.isEmpty {
                parts.append("Summary: \(session.summary)")
            }
            for turn in session.recentMessages.suffix(4) {
                parts.append("\(turn.role): \(ANSITextSanitizer.stripANSIAndControlSequences(turn.text))")
            }
            return ("Antigravity: \(session.displayName)", parts.joined(separator: "\n"))

        case .allSessionsOverview:
            guard !workspace.antigravitySessions.isEmpty else {
                // If no ConversationService sessions are listed, summarize open Terminal tabs instead.
                if workspace.terminalTabs.isEmpty {
                    return ("Sessions Overview", "")
                }
                let tabLines = workspace.terminalTabs.map { tab in
                    "\(tab.displayTitle) (\(tab.isBusy ? "busy" : "idle"), processes: \(tab.processes.joined(separator: ", ")))"
                }
                return ("Open Terminals Overview", tabLines.joined(separator: "\n"))
            }
            let lines = workspace.antigravitySessions.prefix(10).map { session in
                let lastAssistant = session.recentMessages.last(where: { $0.role.lowercased().contains("assistant") || $0.role.lowercased().contains("model") })?.text ?? session.summary
                return "\(session.displayName) [\(session.runState)]: \(String(lastAssistant.prefix(160)))"
            }
            return ("Antigravity Sessions Overview", lines.joined(separator: "\n"))
        }
    }

    private func fallbackSpokenOutput(label: String, body: String, style: ReadingStyleKind) -> ReadingSynthesisOutput {
        let stripped = body
            .replacingOccurrences(of: #"[`*_#>]+"#, with: "", options: .regularExpression)
            .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)

        let limit = (style == .verbatimExcerpt) ? 700 : 320
        let spoken = stripped.count > limit ? String(stripped.prefix(limit)) + "..." : stripped
        let lower = spoken.lowercased()
        let urgent = lower.contains("error") || lower.contains("failed") || lower.contains("?") || lower.contains("approve")
        return ReadingSynthesisOutput(
            spokenText: spoken,
            headline: label,
            hasUrgentQuestionOrError: urgent
        )
    }
}
