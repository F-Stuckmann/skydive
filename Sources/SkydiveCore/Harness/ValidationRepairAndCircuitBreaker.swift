import Foundation

// MARK: - 1. Hard Async Execution Deadline

public enum ExecutionDeadline {
    /// Runs an async operation with a strict wall-clock cancellation deadline so hung local endpoints
    /// cannot stall the voice pipeline indefinitely.
    public static func run<T: Sendable>(
        timeoutSeconds: TimeInterval,
        operationName: String,
        operation: @escaping @Sendable () async throws -> T
    ) async throws -> T {
        let nanos = UInt64(max(0.01, timeoutSeconds) * 1_000_000_000)
        return try await withThrowingTaskGroup(of: T.self) { group in
            group.addTask {
                try await operation()
            }
            group.addTask {
                try await Task.sleep(nanoseconds: nanos)
                throw StochasticBackendError.timeout("\(operationName) exceeded deadline of \(String(format: "%.2f", timeoutSeconds))s")
            }

            guard let first = try await group.next() else {
                throw StochasticBackendError.timeout("\(operationName) cancelled")
            }
            group.cancelAll()
            return first
        }
    }
}

// MARK: - 2. Per-Backend Circuit Breaker

/// Thread-safe actor implementing `closed -> open -> halfOpen` resilience per stochastic backend.
public actor BackendCircuitBreaker: BackendCircuitBreaking {
    private struct Entry {
        var state: CircuitBreakerState = .closed
        var consecutiveFailures: Int = 0
        var totalTrips: Int = 0
        var lastFailureReason: String?
    }

    public let failureThreshold: Int
    public let cooldownSeconds: TimeInterval
    private let nowProvider: @Sendable () -> Date
    private var entries: [String: Entry] = [:]

    public init(
        failureThreshold: Int = 2,
        cooldownSeconds: TimeInterval = 30.0,
        nowProvider: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.failureThreshold = max(1, failureThreshold)
        self.cooldownSeconds = max(0.01, cooldownSeconds)
        self.nowProvider = nowProvider
    }

    public func shouldAllowRequest(for backendName: String) async -> Bool {
        var entry = entries[backendName] ?? Entry()
        switch entry.state {
        case .closed, .halfOpen:
            return true
        case .open(let until):
            if nowProvider() >= until {
                entry.state = .halfOpen
                entries[backendName] = entry
                return true
            }
            return false
        }
    }

    public func recordSuccess(for backendName: String) async {
        var entry = entries[backendName] ?? Entry()
        entry.state = .closed
        entry.consecutiveFailures = 0
        entries[backendName] = entry
    }

    public func recordFailure(for backendName: String, reason: String) async {
        var entry = entries[backendName] ?? Entry()
        entry.consecutiveFailures += 1
        entry.lastFailureReason = reason

        if case .halfOpen = entry.state {
            // Half-open probe failed: immediately re-open for another cooldown window.
            entry.state = .open(until: nowProvider().addingTimeInterval(cooldownSeconds))
            entry.totalTrips += 1
        } else if entry.consecutiveFailures >= failureThreshold {
            entry.state = .open(until: nowProvider().addingTimeInterval(cooldownSeconds))
            entry.totalTrips += 1
        }
        entries[backendName] = entry
    }

    public func snapshotAll() async -> [CircuitBreakerMetrics] {
        let now = nowProvider()
        return entries.keys.sorted().map { name in
            let e = entries[name] ?? Entry()
            let effectiveState: CircuitBreakerState
            if case .open(let until) = e.state, now >= until {
                effectiveState = .halfOpen
            } else {
                effectiveState = e.state
            }
            return CircuitBreakerMetrics(
                backendName: name,
                state: effectiveState,
                consecutiveFailures: e.consecutiveFailures,
                totalTrips: e.totalTrips,
                lastFailureReason: e.lastFailureReason
            )
        }
    }
}

// MARK: - 3. Tier-2 Deterministic Semantic & World-State Validator

/// Validates structured outputs against world-state invariants and neural degeneration sensors
/// (Catching hallucinated window/session IDs, empty required arguments, repetition loops, and leaked `<think>` tags).
public struct DeterministicSemanticValidator: SemanticValidating, Sendable {
    public init() {}

    public func validateSpeechRefinement(
        _ output: SpeechRefinementOutput,
        rawTranscript: String
    ) -> SemanticValidationResult {
        validateSpeechRefinement(output, rawTranscript: rawTranscript, contextSnippets: [])
    }

    public func validateSpeechRefinement(
        _ output: SpeechRefinementOutput,
        rawTranscript: String,
        contextSnippets: [String]
    ) -> SemanticValidationResult {
        var issues: [SemanticValidationIssue] = []
        let trimmed = output.cleanedText.trimmingCharacters(in: .whitespacesAndNewlines)

        if !output.isMeaningfulSpeech && !trimmed.isEmpty {
            issues.append(SemanticValidationIssue(
                code: "non_meaningful_non_empty",
                field: "cleanedText",
                message: "isMeaningfulSpeech is false, so cleanedText MUST be empty string \"\"."
            ))
        }

        if output.isMeaningfulSpeech && trimmed.isEmpty {
            issues.append(SemanticValidationIssue(
                code: "meaningful_but_empty",
                field: "cleanedText",
                message: "isMeaningfulSpeech is true, so cleanedText MUST be non-empty."
            ))
        }

        let lower = trimmed.lowercased()
        if lower.contains("<think>") || lower.contains("</think>") {
            issues.append(SemanticValidationIssue(
                code: "leaked_think_tag",
                field: "cleanedText",
                message: "cleanedText must never contain <think> or </think> reasoning tags."
            ))
        }

        if Self.hasRepetitionDegeneration(trimmed) {
            issues.append(SemanticValidationIssue(
                code: "repetition_degeneration",
                field: "cleanedText",
                message: "cleanedText contains degenerate token repetition loop; emit clean concise speech only."
            ))
        }

        let maxAllowedLen = max(240, rawTranscript.count * 4)
        if trimmed.count > maxAllowedLen {
            issues.append(SemanticValidationIssue(
                code: "length_explosion",
                field: "cleanedText",
                message: "cleanedText (\(trimmed.count) chars) exploded far beyond rawTranscript (\(rawTranscript.count) chars); do not answer or elaborate."
            ))
        }

        if output.isMeaningfulSpeech && !trimmed.isEmpty {
            if let truncationMessage = Self.detectContentTruncation(
                rawTranscript: rawTranscript,
                cleanedText: trimmed,
                detectedSelfCorrection: output.detectedSelfCorrection
            ) {
                issues.append(SemanticValidationIssue(
                    code: "content_truncation",
                    field: "cleanedText",
                    message: truncationMessage
                ))
            }
            if let echoMessage = Self.detectContextEcho(
                rawTranscript: rawTranscript,
                cleanedText: trimmed,
                contextSnippets: contextSnippets
            ) {
                issues.append(SemanticValidationIssue(
                    code: "context_echo_hallucination",
                    field: "cleanedText",
                    message: echoMessage
                ))
            } else if let ungroundedMessage = Self.detectUngroundedHallucination(
                rawTranscript: rawTranscript,
                cleanedText: trimmed
            ) {
                issues.append(SemanticValidationIssue(
                    code: "ungrounded_hallucination",
                    field: "cleanedText",
                    message: ungroundedMessage
                ))
            }
        }

        guard !issues.isEmpty else { return .valid }
        let feedback = issues.map { "- [\($0.code)] \($0.field): \($0.message)" }.joined(separator: "\n")
        return SemanticValidationResult(isValid: false, issues: issues, repairFeedbackPrompt: feedback)
    }

    private static let fillerAndFunctionWords: Set<String> = [
        "um", "uh", "uhh", "umm", "erm", "er", "ah", "ahh", "hmm", "hm", "mm", "mhm",
        "like", "basically", "actually", "literally", "well", "so", "okay", "ok",
        "just", "really", "very", "sort", "kind", "know", "mean",
        "the", "and", "that", "this", "with", "from", "for", "are", "was", "were",
        "have", "has", "had", "can", "could", "would", "should", "will", "its", "not",
        "but", "you", "your", "they", "them", "our", "she", "him", "her", "his",
        "into", "onto", "about", "there", "here", "then", "than", "when", "where",
    ]

    private static let selfCorrectionMarkers: [String] = [
        "—no actually ", "--no actually ", " no actually ", " actually no ", " wait no ", " i mean ",
    ]

    /// Detects when an LLM refiner destructively deletes meaningful clauses or trailing words
    /// instead of merely removing fillers/stutters or resolving an explicit self-correction.
    public static func detectContentTruncation(
        rawTranscript: String,
        cleanedText: String,
        detectedSelfCorrection: Bool
    ) -> String? {
        func extractSalientTokens(_ text: String) -> [String] {
            let expanded = text
                .lowercased()
                .replacingOccurrences(of: "’", with: "'")
                .replacingOccurrences(of: "n't", with: " not")
                .replacingOccurrences(of: "'re", with: " are")
                .replacingOccurrences(of: "'m", with: " am")
                .replacingOccurrences(of: "'ve", with: " have")
                .replacingOccurrences(of: "'ll", with: " will")
                .replacingOccurrences(of: "'d", with: " would")
                .replacingOccurrences(of: "'s", with: "")
            let rawTokens = expanded
                .components(separatedBy: CharacterSet.alphanumerics.inverted)
                .filter { !$0.isEmpty }
            // Collapse immediate stutter repetitions ("the the" -> "the") and drop fillers/short stop words.
            var deduped: [String] = []
            for tok in rawTokens {
                if deduped.last == tok { continue }
                guard tok.count >= 3, !fillerAndFunctionWords.contains(tok) else { continue }
                deduped.append(tok)
            }
            return deduped
        }

        func tokenMatchesCleaned(_ token: String, cleanedTokens: [String]) -> Bool {
            let prefixLen = min(4, token.count)
            let stem = String(token.prefix(prefixLen))
            for cand in cleanedTokens {
                if cand == token { return true }
                if token.count >= 4 && cand.count >= 4 {
                    if cand.hasPrefix(stem) || token.hasPrefix(String(cand.prefix(4))) {
                        return true
                    }
                }
            }
            return false
        }

        let rawSalient = extractSalientTokens(rawTranscript)
        guard rawSalient.count >= 3 else { return nil }

        let cleanedSalient = extractSalientTokens(cleanedText)
        let cleanedAllTokens = cleanedText
            .lowercased()
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { !$0.isEmpty }
        let searchableCleaned = cleanedSalient.isEmpty ? cleanedAllTokens : (cleanedSalient + cleanedAllTokens)

        if detectedSelfCorrection {
            // Even in a genuine self-correction, any explicit post-correction clause and the speaker's
            // final intended words at the end of the utterance MUST NOT be silently truncated off.
            let lowerRaw = rawTranscript.lowercased()
            var postCorrectionTail: String?
            var latestRangeEnd: String.Index?
            for marker in selfCorrectionMarkers {
                if let range = lowerRaw.range(of: marker, options: .backwards) {
                    if latestRangeEnd == nil || range.upperBound > latestRangeEnd! {
                        latestRangeEnd = range.upperBound
                        postCorrectionTail = String(rawTranscript[range.upperBound...])
                    }
                }
            }

            if let tail = postCorrectionTail {
                let tailSalient = extractSalientTokens(tail)
                if tailSalient.count >= 3 {
                    let missingTail = tailSalient.filter { !tokenMatchesCleaned($0, cleanedTokens: searchableCleaned) }
                    let retainedRatio = Double(tailSalient.count - missingTail.count) / Double(tailSalient.count)
                    if retainedRatio < 0.75 {
                        return "cleanedText dropped post-correction content words (\(missingTail.joined(separator: ", "))); preserve the entire final intended clause."
                    }
                }
            }

            if rawSalient.count >= 4 {
                let lastTwo = Array(rawSalient.suffix(2))
                let missingLastTwo = lastTwo.filter { !tokenMatchesCleaned($0, cleanedTokens: searchableCleaned) }
                if missingLastTwo.count == 2 {
                    return "cleanedText truncated trailing intended words (\(missingLastTwo.joined(separator: ", "))); preserve the end of the utterance."
                }
            }
            return nil
        }

        // Standard non-self-correction cleanup: must preserve >= 75% of salient content words
        // and must not drop the final 2 salient content words of the sentence.
        let missing = rawSalient.filter { !tokenMatchesCleaned($0, cleanedTokens: searchableCleaned) }
        let retainedRatio = Double(rawSalient.count - missing.count) / Double(rawSalient.count)

        if rawSalient.count >= 4 && retainedRatio < 0.75 {
            return "cleanedText dropped too many meaningful content words (\(missing.joined(separator: ", "))); remove only fillers/stutters and preserve all clauses."
        }

        if rawSalient.count >= 4 {
            let lastTwo = Array(rawSalient.suffix(2))
            if lastTwo.allSatisfy({ !tokenMatchesCleaned($0, cleanedTokens: searchableCleaned) }) {
                return "cleanedText truncated the trailing clause (\(lastTwo.joined(separator: ", "))); preserve the full utterance."
            }
        }

        return nil
    }

    private static func normalizedAlnumTokens(_ text: String) -> [String] {
        let expanded = text
            .lowercased()
            .replacingOccurrences(of: "’", with: "'")
            .replacingOccurrences(of: "n't", with: " not")
            .replacingOccurrences(of: "'re", with: " are")
            .replacingOccurrences(of: "'m", with: " am")
            .replacingOccurrences(of: "'ve", with: " have")
            .replacingOccurrences(of: "'ll", with: " will")
            .replacingOccurrences(of: "'d", with: " would")
            .replacingOccurrences(of: "'s", with: "")
        return expanded
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { !$0.isEmpty }
    }

    private static func stemsMatch(_ a: String, _ b: String) -> Bool {
        if a == b { return true }
        if a.count >= 4 && b.count >= 4 {
            let aPrefix = String(a.prefix(4))
            let bPrefix = String(b.prefix(4))
            if b.hasPrefix(aPrefix) || a.hasPrefix(bPrefix) {
                return true
            }
        }
        return false
    }

    /// Detects when the speech-refinement LLM echoes text from `Preceding Text Near Cursor`,
    /// `Selected Text`, or `Focused Window Context` that the speaker never actually spoke in `rawTranscript`.
    public static func detectContextEcho(
        rawTranscript: String,
        cleanedText: String,
        contextSnippets: [String]
    ) -> String? {
        let cleanedTokens = normalizedAlnumTokens(cleanedText)
        guard cleanedTokens.count >= 3 else { return nil }
        let rawTokens = normalizedAlnumTokens(rawTranscript)
        let nonEmptySnippets = contextSnippets
            .map { normalizedAlnumTokens($0) }
            .filter { $0.count >= 3 }
        guard !nonEmptySnippets.isEmpty else { return nil }

        func sliceExistsInRaw(_ slice: ArraySlice<String>) -> Bool {
            let matched = slice.filter { tok in rawTokens.contains(where: { stemsMatch(tok, $0) }) }.count
            return Double(matched) / Double(slice.count) >= 0.67
        }

        for snippetTokens in nonEmptySnippets {
            // 1. Check for any contiguous >=3-token phrase copied from context that was NOT in rawTranscript.
            let n = cleanedTokens.count
            let m = snippetTokens.count
            var prev = [Int](repeating: 0, count: m + 1)
            var curr = [Int](repeating: 0, count: m + 1)
            for i in 1...n {
                for j in 1...m {
                    if cleanedTokens[i - 1] == snippetTokens[j - 1] {
                        let runLen = prev[j - 1] + 1
                        curr[j] = runLen
                        if runLen >= 3 {
                            let phraseSlice = cleanedTokens[(i - runLen)..<i]
                            if !sliceExistsInRaw(phraseSlice) {
                                let preview = phraseSlice.joined(separator: " ")
                                return "cleanedText copied un-spoken context text (\"\(preview)\") from cursor/window context instead of refining rawTranscript."
                            }
                        }
                    } else {
                        curr[j] = 0
                    }
                }
                swap(&prev, &curr)
                for j in 0...m { curr[j] = 0 }
            }

            // 2. Check for high non-contiguous token overlap with context while ungrounded in rawTranscript.
            if cleanedTokens.count >= 4 {
                let snippetSet = Set(snippetTokens)
                let contextMatches = cleanedTokens.filter { snippetSet.contains($0) }.count
                let rawMatches = cleanedTokens.filter { tok in rawTokens.contains(where: { stemsMatch(tok, $0) }) }.count
                let rawRatio = Double(rawMatches) / Double(cleanedTokens.count)
                if contextMatches >= 4 && rawRatio < 0.40 {
                    return "cleanedText echoed cursor/window context instead of refining rawTranscript."
                }
            }
        }
        return nil
    }

    /// Detects when the speech-refinement LLM invents a multi-word sentence mostly ungrounded in `rawTranscript`
    /// (closing the loophole where short <3-word raw transcripts skipped truncation validation).
    public static func detectUngroundedHallucination(
        rawTranscript: String,
        cleanedText: String
    ) -> String? {
        let rawAll = normalizedAlnumTokens(rawTranscript)
        let cleanedAll = normalizedAlnumTokens(cleanedText)
        guard !rawAll.isEmpty, cleanedAll.count >= rawAll.count + 3 else { return nil }

        let cleanedSalient = cleanedAll.filter { $0.count >= 3 && !fillerAndFunctionWords.contains($0) }
        guard cleanedSalient.count >= 4 else { return nil }

        let groundedCount = cleanedSalient.filter { tok in
            rawAll.contains(where: { stemsMatch(tok, $0) })
        }.count
        let groundedRatio = Double(groundedCount) / Double(cleanedSalient.count)
        if groundedRatio < 0.40 {
            return "cleanedText introduced ungrounded hallucinated content not present in rawTranscript."
        }
        return nil
    }

    public func validateIntentDecision(
        _ decision: SkydiveIntentDecision,
        workspace: WorkspaceSnapshot
    ) -> SemanticValidationResult {
        var issues: [SemanticValidationIssue] = []

        switch decision.action {
        case .dictate:
            if (decision.dictationText?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true) {
                issues.append(SemanticValidationIssue(
                    code: "missing_dictation_text",
                    field: "dictationText",
                    message: "action is `dictate` so `dictationText` MUST be a non-empty string."
                ))
            }

        case .navigateTerminal:
            let validWindowIDs = Set(workspace.terminalTabs.map(\.windowID))
            let validSessionIDs = Set(workspace.antigravitySessions.map(\.id))

            if let winID = decision.targetWindowID {
                if !validWindowIDs.isEmpty && !validWindowIDs.contains(winID) {
                    issues.append(SemanticValidationIssue(
                        code: "hallucinated_window_id",
                        field: "targetWindowID",
                        message: "targetWindowID=\(winID) does not exist in workspace. Valid windowIDs: \(validWindowIDs.sorted())."
                    ))
                } else if let tabIdx = decision.targetTabIndex, !validWindowIDs.isEmpty {
                    let matchingTabs = workspace.terminalTabs.filter { $0.windowID == winID }.map(\.tabIndex)
                    if !matchingTabs.contains(tabIdx) {
                        issues.append(SemanticValidationIssue(
                            code: "hallucinated_tab_index",
                            field: "targetTabIndex",
                            message: "targetTabIndex=\(tabIdx) does not exist in windowID=\(winID). Valid tabs: \(matchingTabs.sorted())."
                        ))
                    }
                }
            } else if let convID = decision.targetConversationID {
                if !validSessionIDs.isEmpty && !validSessionIDs.contains(convID) {
                    issues.append(SemanticValidationIssue(
                        code: "hallucinated_conversation_id",
                        field: "targetConversationID",
                        message: "targetConversationID='\(convID)' does not exist. Valid IDs: \(validSessionIDs.sorted())."
                    ))
                }
            } else {
                issues.append(SemanticValidationIssue(
                    code: "missing_navigation_target",
                    field: "targetWindowID",
                    message: "action `navigate_terminal` requires a valid `targetWindowID` (from \(validWindowIDs.sorted())) or `targetConversationID`."
                ))
            }

        case .manageSession:
            let validSessionIDs = Set(workspace.antigravitySessions.map(\.id))
            guard let op = decision.sessionOperation else {
                issues.append(SemanticValidationIssue(
                    code: "missing_session_operation",
                    field: "sessionOperation",
                    message: "action `manage_session` requires `sessionOperation` (create, open_in_terminal, pin, unpin, star, archive, rename)."
                ))
                break
            }
            switch op {
            case .pin, .unpin, .star, .archive, .rename:
                guard let convID = decision.targetConversationID, !convID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                    issues.append(SemanticValidationIssue(
                        code: "missing_conversation_id",
                        field: "targetConversationID",
                        message: "sessionOperation `\(op.rawValue)` requires `targetConversationID` from \(validSessionIDs.sorted())."
                    ))
                    break
                }
                if !validSessionIDs.isEmpty && !validSessionIDs.contains(convID) {
                    issues.append(SemanticValidationIssue(
                        code: "hallucinated_conversation_id",
                        field: "targetConversationID",
                        message: "targetConversationID='\(convID)' does not exist in workspace. Valid IDs: \(validSessionIDs.sorted())."
                    ))
                }
                if op == .rename && (decision.sessionParameter?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true) {
                    issues.append(SemanticValidationIssue(
                        code: "missing_rename_title",
                        field: "sessionParameter",
                        message: "sessionOperation `rename` requires non-empty `sessionParameter` for the new title."
                    ))
                }
            case .openInTerminal:
                if let convID = decision.targetConversationID, !convID.isEmpty,
                   !validSessionIDs.isEmpty && !validSessionIDs.contains(convID)
                {
                    issues.append(SemanticValidationIssue(
                        code: "hallucinated_conversation_id",
                        field: "targetConversationID",
                        message: "targetConversationID='\(convID)' does not exist in workspace. Valid IDs: \(validSessionIDs.sorted())."
                    ))
                }
            case .create:
                break
            }

        case .readOutLoud:
            let validSessionIDs = Set(workspace.antigravitySessions.map(\.id))
            if decision.readingSource == .matchedSession {
                guard let convID = decision.targetConversationID, !convID.isEmpty else {
                    issues.append(SemanticValidationIssue(
                        code: "missing_reading_session_id",
                        field: "targetConversationID",
                        message: "readingSource `matched_session` requires `targetConversationID` from \(validSessionIDs.sorted())."
                    ))
                    break
                }
                if !validSessionIDs.isEmpty && !validSessionIDs.contains(convID) {
                    issues.append(SemanticValidationIssue(
                        code: "hallucinated_conversation_id",
                        field: "targetConversationID",
                        message: "targetConversationID='\(convID)' does not exist. Valid IDs: \(validSessionIDs.sorted())."
                    ))
                }
            }

        case .switchMode:
            if decision.targetMode == nil {
                issues.append(SemanticValidationIssue(
                    code: "missing_target_mode",
                    field: "targetMode",
                    message: "action `switch_mode` requires `targetMode` (`guided_hotkey` or `live_hands_free`)."
                ))
            }

        case .interactGUI:
            guard let elemID = decision.targetGUIElementID?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !elemID.isEmpty
            else {
                issues.append(SemanticValidationIssue(
                    code: "missing_gui_element_id",
                    field: "targetGUIElementID",
                    message: "action `interact_gui` requires `targetGUIElementID` from active GUI_ELEMENTS."
                ))
                break
            }
            if decision.guiOperation == nil {
                issues.append(SemanticValidationIssue(
                    code: "missing_gui_operation",
                    field: "guiOperation",
                    message: "action `interact_gui` requires `guiOperation` (click, double_click, right_click, focus, set_value, scroll_down, scroll_up)."
                ))
            }
            if !workspace.guiElements.isEmpty {
                if let matched = workspace.guiElements.first(where: { $0.id == elemID }) {
                    if !matched.isEnabled {
                        issues.append(SemanticValidationIssue(
                            code: "disabled_gui_element",
                            field: "targetGUIElementID",
                            message: "targetGUIElementID='\(elemID)' ('\(matched.label)') is disabled."
                        ))
                    }
                    if matched.bounds.isEmpty && matched.source != .accessibilityTree {
                        issues.append(SemanticValidationIssue(
                            code: "invalid_gui_bounds",
                            field: "targetGUIElementID",
                            message: "targetGUIElementID='\(elemID)' has empty bounds and cannot be clicked."
                        ))
                    }
                } else {
                    let validIDs = workspace.guiElements.map(\.id)
                    issues.append(SemanticValidationIssue(
                        code: "hallucinated_gui_element_id",
                        field: "targetGUIElementID",
                        message: "targetGUIElementID='\(elemID)' does not exist in GUI_ELEMENTS. Valid IDs: \(validIDs)."
                    ))
                }
            }

        case .submitInput, .noOp:
            break
        }

        guard !issues.isEmpty else { return .valid }
        let feedback = issues.map { "- [\($0.code)] \($0.field): \($0.message)" }.joined(separator: "\n")
        return SemanticValidationResult(isValid: false, issues: issues, repairFeedbackPrompt: feedback)
    }

    /// Detects neural degeneration loops such as "Er: Er: Er: Er: Er:" or 4+ consecutive identical tokens.
    public static func hasRepetitionDegeneration(_ text: String) -> Bool {
        let tokens = text
            .lowercased()
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { !$0.isEmpty }
        guard tokens.count >= 4 else { return false }

        var consecutive = 1
        for i in 1..<tokens.count {
            if tokens[i] == tokens[i - 1] {
                consecutive += 1
                if consecutive >= 4 { return true }
            } else {
                consecutive = 1
            }
        }

        // Check repeating 2-gram cycles (A B A B A B A B)
        if tokens.count >= 8 {
            var pairRepeats = 1
            var i = 2
            while i + 1 < tokens.count {
                if tokens[i] == tokens[i - 2] && tokens[i + 1] == tokens[i - 1] {
                    pairRepeats += 1
                    if pairRepeats >= 4 { return true }
                    i += 2
                } else {
                    pairRepeats = 1
                    i += 1
                }
            }
        }
        return false
    }
}

// MARK: - 4. Bounded Self-Correction Repair Engine

/// Wraps any `StochasticModelBackend` with hard call deadlines + Two-Tier validation + bounded repair retries.
public struct BoundedSemanticRepairEngine: Sendable {
    public let backend: any StochasticModelBackend
    public let budget: HarnessExecutionBudget

    public init(
        backend: any StochasticModelBackend,
        budget: HarnessExecutionBudget = .default
    ) {
        self.backend = backend
        self.budget = budget
    }

    public struct GenerationOutcome<T: Sendable>: Sendable {
        public let value: T
        public let attempts: Int
        public let repairTriggered: Bool
        public let validationIssues: [String]
    }

    public func generateAndValidate<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest,
        validate: @Sendable (T) -> SemanticValidationResult
    ) async throws -> GenerationOutcome<T> {
        var currentRequest = request
        var allIssues: [String] = []
        let maxAttempts = 1 + budget.maxRepairAttempts

        for attempt in 1...maxAttempts {
            do {
                let candidate = try await ExecutionDeadline.run(
                    timeoutSeconds: budget.perCallTimeoutSeconds,
                    operationName: "\(backend.backendName).\(T.schemaName)"
                ) { [backend, currentRequest] in
                    try await backend.generateStructured(type, request: currentRequest)
                }

                let check = validate(candidate)
                if check.isValid {
                    return GenerationOutcome(
                        value: candidate,
                        attempts: attempt,
                        repairTriggered: attempt > 1,
                        validationIssues: allIssues
                    )
                }

                let issueLabels = check.issues.map { "\($0.code):\($0.field)" }
                allIssues.append(contentsOf: issueLabels)

                if attempt < maxAttempts {
                    let repairSuffix = """

                    [HARNESS VALIDATION ERROR — FIX AND OUTPUT VALID JSON ONLY]:
                    Your previous JSON failed semantic validation:
                    \(check.repairFeedbackPrompt)
                    Re-emit the corrected JSON matching \(T.schemaName) with NO commentary.
                    """
                    currentRequest = StochasticGenerationRequest(
                        systemInstructions: request.systemInstructions,
                        userPrompt: request.userPrompt + repairSuffix,
                        temperature: 0.0,
                        maxTokens: request.maxTokens,
                        imageAttachment: request.imageAttachment
                    )
                } else {
                    throw StochasticBackendError.invalidResponse(
                        "Semantic validation failed after \(attempt) attempt(s): \(issueLabels.joined(separator: ", "))"
                    )
                }
            } catch let err as StochasticBackendError {
                // Only attempt repair on decoding/invalidResponse errors — never retry dead/unavailable backends!
                switch err {
                case .decodingFailed(let detail), .invalidResponse(let detail):
                    allIssues.append("tier1_decode_error")
                    if attempt < maxAttempts {
                        let repairSuffix = """

                        [HARNESS SCHEMA ERROR — FIX AND OUTPUT VALID JSON ONLY]:
                        Your previous response could not be parsed as \(T.schemaName): \(detail.prefix(200))
                        Output ONLY one valid JSON object matching \(T.schemaName).
                        """
                        currentRequest = StochasticGenerationRequest(
                            systemInstructions: request.systemInstructions,
                            userPrompt: request.userPrompt + repairSuffix,
                            temperature: 0.0,
                            maxTokens: request.maxTokens,
                            imageAttachment: request.imageAttachment
                        )
                    } else {
                        throw err
                    }
                case .backendUnavailable, .timeout, .allBackendsFailed:
                    throw err
                }
            }
        }

        throw StochasticBackendError.invalidResponse("Bounded repair loop exhausted without valid output")
    }
}

// MARK: - 5. World-State Actuator Integrity Gate

/// Deterministic pre-execution guard preventing mid-inference focus-shift accidents and silent entity failures.
public struct ActuatorIntegrityGate: ActuatorIntegrityChecking, Sendable {
    public init() {}

    public func verifyCursorBeforeInjection(
        snapshotCursor: CursorContext,
        liveCursor: CursorContext,
        requestedSubmit: Bool
    ) -> ActuatorPrecheckVerdict {
        // If snapshot recorded a real target app/window and the user clicked into a different app or window
        // while the LLM was thinking, NEVER auto-press Return into the newly focused window!
        let hasSnapshotIdentity = !snapshotCursor.bundleIdentifier.isEmpty
        let hasLiveIdentity = !liveCursor.bundleIdentifier.isEmpty
        if hasSnapshotIdentity && hasLiveIdentity {
            let bundleChanged = snapshotCursor.bundleIdentifier != liveCursor.bundleIdentifier
            let windowChanged = !snapshotCursor.windowTitle.isEmpty
                && !liveCursor.windowTitle.isEmpty
                && snapshotCursor.windowTitle != liveCursor.windowTitle

            if requestedSubmit && (bundleChanged || windowChanged) {
                return .downgradedSubmitDueToFocusShift(
                    reason: "Cursor shifted from '\(snapshotCursor.appName)' (\(snapshotCursor.windowTitle)) to '\(liveCursor.appName)' (\(liveCursor.windowTitle)) during inference; staged without pressing Enter."
                )
            }
        }
        return .proceed(effectiveSubmit: requestedSubmit)
    }

    public func verifyNavigationTarget(
        decision: SkydiveIntentDecision,
        workspace: WorkspaceSnapshot
    ) -> ActuatorPrecheckVerdict {
        if let winID = decision.targetWindowID {
            if !workspace.terminalTabs.isEmpty && !workspace.terminalTabs.contains(where: { $0.windowID == winID }) {
                return .rejected(reason: "Navigation target windowID=\(winID) does not exist in active workspace.")
            }
            return .proceed(effectiveSubmit: false)
        }
        if let convID = decision.targetConversationID, !convID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            if !workspace.antigravitySessions.isEmpty && !workspace.antigravitySessions.contains(where: { $0.id == convID }) {
                return .rejected(reason: "Navigation target conversationID='\(convID)' does not exist in active workspace.")
            }
            return .proceed(effectiveSubmit: false)
        }
        return .rejected(reason: "Navigation action has neither targetWindowID nor targetConversationID.")
    }

    public func verifySessionOperation(
        decision: SkydiveIntentDecision,
        workspace: WorkspaceSnapshot
    ) -> ActuatorPrecheckVerdict {
        guard let op = decision.sessionOperation else {
            return .rejected(reason: "Session management action missing sessionOperation.")
        }
        switch op {
        case .create, .openInTerminal:
            if let convID = decision.targetConversationID, !convID.isEmpty,
               !workspace.antigravitySessions.isEmpty,
               !workspace.antigravitySessions.contains(where: { $0.id == convID })
            {
                return .rejected(reason: "Session operation \(op.rawValue) referenced unknown conversationID='\(convID)'.")
            }
            return .proceed(effectiveSubmit: false)

        case .pin, .unpin, .star, .archive, .rename:
            guard let convID = decision.targetConversationID, !convID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                return .rejected(reason: "Session operation \(op.rawValue) missing required targetConversationID.")
            }
            if !workspace.antigravitySessions.isEmpty && !workspace.antigravitySessions.contains(where: { $0.id == convID }) {
                return .rejected(reason: "Session operation \(op.rawValue) referenced unknown conversationID='\(convID)'.")
            }
            if op == .rename && (decision.sessionParameter?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true) {
                return .rejected(reason: "Session operation rename missing required new title in sessionParameter.")
            }
            return .proceed(effectiveSubmit: false)
        }
    }

    public func verifyGUIInteraction(
        decision: SkydiveIntentDecision,
        workspace: WorkspaceSnapshot
    ) -> ActuatorPrecheckVerdict {
        guard let elemID = decision.targetGUIElementID?.trimmingCharacters(in: .whitespacesAndNewlines),
              !elemID.isEmpty
        else {
            return .rejected(reason: "GUI interaction missing targetGUIElementID.")
        }
        guard let matched = workspace.guiElements.first(where: { $0.id == elemID }) else {
            return .rejected(reason: "GUI interaction target '\(elemID)' does not exist in active GUI snapshot.")
        }
        guard matched.isEnabled else {
            return .rejected(reason: "GUI element '\(elemID)' ('\(matched.label)') is disabled.")
        }
        if matched.bounds.isEmpty && matched.source != .accessibilityTree {
            return .rejected(reason: "GUI element '\(elemID)' has empty screen bounds.")
        }
        return .proceed(effectiveSubmit: false)
    }
}
