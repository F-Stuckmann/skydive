import Foundation

/// Canonical persistence and suggestion store for user-curated custom vocabulary (`~/.skydive/vocabulary.txt`).
/// Shared across `ContextualVocabularyBuilder` (ASR biasing), `SkydiveOrchestrator` (live reload + LLM cleanup hints),
/// `SkydiveMenuBarView`, and `FlaggedDatasetCuratorWindow`.
public struct CustomVocabularyStore: Sendable {
    public static let defaultFileURL: URL = FileManager.default
        .homeDirectoryForCurrentUser
        .appendingPathComponent(".skydive/vocabulary.txt")

    public static let defaultFileHeader: String = """
    # Skydive Custom Vocabulary
    # One term or phrase per line (comments starting with '#' are ignored).
    # Terms here get highest priority in ASR context biasing and LLM Cleanup.
    """

    public let fileURL: URL

    public init(fileURL: URL = CustomVocabularyStore.defaultFileURL) {
        self.fileURL = fileURL
    }

    /// Loads deduplicated, trimmed user vocabulary terms from disk in file order.
    public func loadTerms() -> [String] {
        guard let raw = try? String(contentsOf: fileURL, encoding: .utf8) else { return [] }
        return Self.parseTerms(fromFileContents: raw)
    }

    /// Parses terms from raw `vocabulary.txt` contents, ignoring blank lines and `#` comments.
    public static func parseTerms(fromFileContents raw: String) -> [String] {
        var ordered: [String] = []
        var seen = Set<String>()
        for line in raw.components(separatedBy: .newlines) {
            guard let cleaned = normalizeTerm(line), !cleaned.hasPrefix("#") else { continue }
            let key = cleaned.lowercased()
            if seen.insert(key).inserted {
                ordered.append(cleaned)
            }
        }
        return ordered
    }

    /// Parses user-entered text (single term, comma/semicolon-separated list, or multi-line paste)
    /// into clean individual vocabulary terms while preserving multi-word phrases and exact casing.
    public static func parseInputTerms(_ rawInput: String) -> [String] {
        let chunks = rawInput
            .components(separatedBy: CharacterSet(charactersIn: ",;\r\n"))
        var ordered: [String] = []
        var seen = Set<String>()
        for chunk in chunks {
            guard let cleaned = normalizeTerm(chunk), !cleaned.hasPrefix("#") else { continue }
            let key = cleaned.lowercased()
            if seen.insert(key).inserted {
                ordered.append(cleaned)
            }
        }
        return ordered
    }

    /// Normalizes whitespace inside a single term while preserving casing, hyphens, slashes, and symbols (e.g. `C++`, `Qwen3-ASR`, `Google Colab`).
    public static func normalizeTerm(_ raw: String) -> String? {
        let collapsed = raw
            .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !collapsed.isEmpty, collapsed.count <= 80 else { return nil }
        return collapsed
    }

    /// Ensures `~/.skydive/vocabulary.txt` exists on disk with its header comment so external editors can open it immediately.
    @discardableResult
    public func ensureFileExists() throws -> URL {
        let fm = FileManager.default
        let dir = fileURL.deletingLastPathComponent()
        if !fm.fileExists(atPath: dir.path) {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        if !fm.fileExists(atPath: fileURL.path) {
            let content = Self.defaultFileHeader + "\n"
            try content.write(to: fileURL, atomically: true, encoding: .utf8)
        }
        return fileURL
    }

    /// Persists the given term list atomically while preserving any leading `#` comment lines already in the file.
    @discardableResult
    public func saveTerms(_ terms: [String]) throws -> [String] {
        var normalized: [String] = []
        var seen = Set<String>()
        for term in terms {
            guard let cleaned = Self.normalizeTerm(term), !cleaned.hasPrefix("#") else { continue }
            let key = cleaned.lowercased()
            if seen.insert(key).inserted {
                normalized.append(cleaned)
            }
        }

        let fm = FileManager.default
        let dir = fileURL.deletingLastPathComponent()
        if !fm.fileExists(atPath: dir.path) {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }

        let headerLines = existingLeadingComments() ?? Self.defaultFileHeader.components(separatedBy: .newlines)
        var outputLines = headerLines
        if !normalized.isEmpty {
            outputLines.append(contentsOf: normalized)
        }
        let body = outputLines.joined(separator: "\n") + "\n"
        try body.write(to: fileURL, atomically: true, encoding: .utf8)
        return normalized
    }

    /// Adds one or more terms (supporting comma/newline-separated input). If a term already exists with different
    /// casing (e.g. `llm` -> `LLM`), updates its stored casing in place and counts it as added/updated.
    @discardableResult
    public func addTerms(from rawInput: String) throws -> (terms: [String], added: [String]) {
        let candidates = Self.parseInputTerms(rawInput)
        var current = loadTerms()
        guard !candidates.isEmpty else {
            return (current, [])
        }

        var added: [String] = []
        for candidate in candidates {
            let key = candidate.lowercased()
            if let existingIndex = current.firstIndex(where: { $0.lowercased() == key }) {
                if current[existingIndex] != candidate {
                    current[existingIndex] = candidate
                    added.append(candidate)
                }
            } else {
                current.append(candidate)
                added.append(candidate)
            }
        }

        if !added.isEmpty || !FileManager.default.fileExists(atPath: fileURL.path) {
            let saved = try saveTerms(current)
            return (saved, added)
        }
        return (current, [])
    }

    /// Adds a single term cleanly.
    @discardableResult
    public func addTerm(_ term: String) throws -> (terms: [String], added: Bool) {
        guard let cleaned = Self.normalizeTerm(term), !cleaned.hasPrefix("#") else {
            return (loadTerms(), false)
        }
        var current = loadTerms()
        let key = cleaned.lowercased()
        if let existingIndex = current.firstIndex(where: { $0.lowercased() == key }) {
            if current[existingIndex] == cleaned {
                return (current, false)
            }
            current[existingIndex] = cleaned
            let saved = try saveTerms(current)
            return (saved, true)
        }
        current.append(cleaned)
        let saved = try saveTerms(current)
        return (saved, true)
    }

    /// Removes a term (matched case-insensitively) and persists the updated file.
    @discardableResult
    public func removeTerm(_ term: String) throws -> (terms: [String], removed: Bool) {
        guard let cleaned = Self.normalizeTerm(term) else {
            return (loadTerms(), false)
        }
        var current = loadTerms()
        let key = cleaned.lowercased()
        let originalCount = current.count
        current.removeAll { $0.lowercased() == key }
        guard current.count != originalCount else {
            return (current, false)
        }
        let saved = try saveTerms(current)
        return (saved, true)
    }

    // MARK: - Curator Vocabulary Suggestions

    private static let commonEnglishWords: Set<String> = [
        "a", "about", "above", "after", "again", "all", "also", "am", "an", "and", "any", "are",
        "as", "at", "be", "because", "been", "before", "being", "between", "both", "but", "by",
        "can", "could", "did", "do", "does", "doing", "done", "down", "during", "each", "even",
        "few", "for", "from", "further", "get", "gets", "getting", "got", "had", "has", "have",
        "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i",
        "if", "in", "into", "is", "it", "its", "itself", "just", "know", "let", "like", "make",
        "many", "may", "me", "might", "more", "most", "much", "must", "my", "myself", "need",
        "new", "no", "nor", "not", "now", "of", "off", "on", "once", "one", "only", "or", "other",
        "our", "ours", "out", "over", "own", "really", "right", "same", "say", "see", "she",
        "should", "so", "some", "something", "sometimes", "still", "such", "take", "than", "that",
        "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they", "thing",
        "think", "this", "those", "through", "to", "too", "try", "under", "until", "up", "us",
        "use", "used", "using", "very", "want", "was", "way", "we", "well", "were", "what", "when",
        "where", "which", "while", "who", "whom", "why", "will", "with", "without", "work", "would",
        "yes", "yet", "you", "your", "yours", "yourself",
    ]

    /// Suggests candidate custom vocabulary terms introduced or casing-corrected when turning
    /// a raw ASR hypothesis into a curated ground-truth transcript.
    public static func suggestNewTerms(
        fromHypothesis rawHypothesis: String,
        corrected: String,
        existingTerms: [String] = [],
        maxSuggestions: Int = 8
    ) -> [String] {
        let trimmedCorrected = corrected.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedCorrected.isEmpty, maxSuggestions > 0 else { return [] }

        let hypothesisTokens = extractCandidateTokens(from: rawHypothesis)
        let hypothesisExact = Set(hypothesisTokens)
        let hypothesisLower = Set(hypothesisTokens.map { $0.lowercased() })
        let existingLower = Set(existingTerms.compactMap { normalizeTerm($0)?.lowercased() })

        let correctedTokens = extractCandidateTokens(from: trimmedCorrected)
        var suggestions: [String] = []
        var seen = Set<String>()

        for (index, token) in correctedTokens.enumerated() {
            guard suggestions.count < maxSuggestions else { break }
            let lower = token.lowercased()
            guard token.count >= 2, !existingLower.contains(lower), !seen.contains(lower) else {
                continue
            }

            let isExactMatchInHypothesis = hypothesisExact.contains(token)
            let isLowerMatchInHypothesis = hypothesisLower.contains(lower)
            let isSpecialized = isHighSignalVocabularyToken(token, isSentenceStart: index == 0)

            // Suggest if:
            // 1. The word is genuinely new in the corrected transcript and not a common English word, OR
            // 2. It's a specialized casing/acronym form (like `LLM`, `LLMs`, `Skydive`, `Qwen3-ASR`) that wasn't
            //    already matched verbatim in the raw hypothesis.
            if !isLowerMatchInHypothesis {
                if isSpecialized || !commonEnglishWords.contains(lower) {
                    seen.insert(lower)
                    suggestions.append(token)
                }
            } else if !isExactMatchInHypothesis && isSpecialized {
                seen.insert(lower)
                suggestions.append(token)
            }
        }

        return suggestions
    }

    private static func extractCandidateTokens(from text: String) -> [String] {
        let trimSet = CharacterSet.whitespacesAndNewlines
            .union(CharacterSet(charactersIn: ".,;:!?()[]{}\"'`<>·—–|\\"))
        return text
            .split(whereSeparator: \.isWhitespace)
            .map { String($0).trimmingCharacters(in: trimSet) }
            .filter { token in
                guard token.count >= 2 else { return false }
                return token.unicodeScalars.contains { CharacterSet.letters.contains($0) }
            }
    }

    private static func isHighSignalVocabularyToken(_ token: String, isSentenceStart: Bool) -> Bool {
        let scalars = Array(token.unicodeScalars)
        let uppercaseCount = scalars.filter { CharacterSet.uppercaseLetters.contains($0) }.count
        let lowercaseCount = scalars.filter { CharacterSet.lowercaseLetters.contains($0) }.count
        let digitCount = scalars.filter { CharacterSet.decimalDigits.contains($0) }.count

        // Acronyms & plural acronyms: LLM, LLMs, ANE, API, MLX, GPUs
        if uppercaseCount >= 2 { return true }
        // Identifiers with digits or technical punctuation: Qwen3-ASR, model-distill, C++, foo_bar
        if digitCount > 0 || token.contains("-") || token.contains("_") || token.contains("+") || token.contains("/") {
            return true
        }
        // Internal CamelCase or mid-sentence Proper Noun: iOS, macOS, Skydive, Antigravity
        if !isSentenceStart && uppercaseCount >= 1 && lowercaseCount >= 1 {
            return true
        }
        if uppercaseCount >= 1 && scalars.dropFirst().contains(where: { CharacterSet.uppercaseLetters.contains($0) }) {
            return true
        }
        return false
    }

    private func existingLeadingComments() -> [String]? {
        guard let raw = try? String(contentsOf: fileURL, encoding: .utf8) else { return nil }
        var comments: [String] = []
        for line in raw.components(separatedBy: .newlines) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.hasPrefix("#") {
                comments.append(line)
            } else if trimmed.isEmpty && comments.isEmpty {
                continue
            } else {
                break
            }
        }
        return comments.isEmpty ? nil : comments
    }
}
