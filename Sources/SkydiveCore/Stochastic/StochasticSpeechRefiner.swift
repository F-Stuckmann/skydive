import Foundation

/// Full result returned by `StochasticSpeechRefiner` including fallback diagnostics.
public struct RefinedSpeechResult: Codable, Sendable, Equatable {
    public let rawText: String
    public let cleanedText: String
    public let isMeaningfulSpeech: Bool
    public let removedFillersCount: Int
    public let detectedSelfCorrection: Bool
    public let usedOfflineFallback: Bool

    public init(
        rawText: String,
        cleanedText: String,
        isMeaningfulSpeech: Bool,
        removedFillersCount: Int = 0,
        detectedSelfCorrection: Bool = false,
        usedOfflineFallback: Bool = false
    ) {
        self.rawText = rawText
        self.cleanedText = cleanedText
        self.isMeaningfulSpeech = isMeaningfulSpeech
        self.removedFillersCount = removedFillersCount
        self.detectedSelfCorrection = detectedSelfCorrection
        self.usedOfflineFallback = usedOfflineFallback
    }
}

/// Stochastic local-model speech polisher that removes filler words, stutters, and false starts
/// while resolving self-corrections for coherency and clarity across any macOS cursor target.
/// Delegates to `SkydiveExecutionHarness` for canonical Prompt Contracts, Tier-2 validation, and bounded repair.
public struct StochasticSpeechRefiner: Sendable {
    private let harness: SkydiveExecutionHarness

    public init(
        backend: any StochasticModelBackend,
        contracts: any PromptContractProviding = CanonicalPromptContractRegistry.shared,
        validator: any SemanticValidating = DeterministicSemanticValidator(),
        budget: HarnessExecutionBudget = .default
    ) {
        self.harness = SkydiveExecutionHarness(
            backend: backend,
            contracts: contracts,
            validator: validator,
            budget: budget
        )
    }

    public func refine(
        rawTranscript: String,
        cursor: CursorContext = CursorContext(),
        vocabulary: [String] = [],
        focusedWindowContext: String = ""
    ) async -> RefinedSpeechResult {
        await harness.refineSpeech(
            rawTranscript: rawTranscript,
            cursor: cursor,
            vocabulary: vocabulary,
            focusedWindowContext: focusedWindowContext
        ).result
    }

    public func refineWithSpan(
        rawTranscript: String,
        cursor: CursorContext = CursorContext(),
        vocabulary: [String] = [],
        focusedWindowContext: String = ""
    ) async -> (result: RefinedSpeechResult, span: HarnessStepSpan) {
        await harness.refineSpeech(
            rawTranscript: rawTranscript,
            cursor: cursor,
            vocabulary: vocabulary,
            focusedWindowContext: focusedWindowContext
        )
    }
}

/// Deterministic offline emergency fallback used ONLY when zero local LLM backends are reachable.
public enum FallbackSpeechCleaner {
    private static let singleWordFillers: Set<String> = [
        "um", "uh", "uhh", "umm", "erm", "er", "ah", "ahh", "hmm", "hm", "mm", "mhm",
    ]

    private static let multiWordFillers: [String] = [
        "you know", "i mean", "kind of", "sort of", "like uh", "like um", "so basically", "basically",
    ]

    private static let correctionMarkers: [String] = [
        "—no actually ", "--no actually ", " no actually ", " actually no ", " wait no ", " i mean ",
    ]

    public static func countFillerTokens(_ text: String) -> Int {
        let tokens = text
            .lowercased()
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { !$0.isEmpty }
        return tokens.filter { singleWordFillers.contains($0) || $0 == "like" || $0 == "basically" }.count
    }

    public static func isPureFillerOrNoise(_ text: String) -> Bool {
        let tokens = text
            .lowercased()
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { !$0.isEmpty }
        guard !tokens.isEmpty else { return true }
        let pureNoiseWords: Set<String> = singleWordFillers.union(["like", "so", "well", "basically", "actually", "literally"])
        return tokens.allSatisfy { pureNoiseWords.contains($0) }
    }

    public static func clean(_ raw: String) -> RefinedSpeechResult {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !isPureFillerOrNoise(trimmed) else {
            return RefinedSpeechResult(
                rawText: raw,
                cleanedText: "",
                isMeaningfulSpeech: false,
                removedFillersCount: countFillerTokens(trimmed),
                detectedSelfCorrection: false,
                usedOfflineFallback: true
            )
        }

        var working = trimmed
        var removedCount = 0
        var detectedSelfCorrection = false

        // Resolve simple mid-sentence self-correction markers (e.g. "foo—no actually bar").
        for marker in correctionMarkers {
            if let range = working.range(of: marker, options: .caseInsensitive) {
                let prefix = String(working[..<range.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                let suffix = String(working[range.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
                if !suffix.isEmpty {
                    let prefixWords = prefix.split(separator: " ")
                    let suffixWords = suffix.split(separator: " ")
                    // Keep leading context before the replaced phrase if prefix is longer than 3 words.
                    if prefixWords.count > 3, let firstSuffix = suffixWords.first {
                        if let overlapIdx = prefixWords.lastIndex(where: { $0.lowercased() == firstSuffix.lowercased() }) {
                            let keptPrefix = prefixWords[..<overlapIdx].joined(separator: " ")
                            working = keptPrefix.isEmpty ? suffix : "\(keptPrefix) \(suffix)"
                        } else {
                            // If prefix ends with "<preposition/article> <value>" (e.g. "change the timeout to five"),
                            // replace only the final value token so "change the timeout to" stays intact.
                            let boundaryPrepositions: Set<String> = [
                                "to", "in", "at", "for", "of", "by", "on", "from", "as", "with", "into", "the", "a", "an",
                            ]
                            let dropCount: Int
                            if prefixWords.count >= 2,
                               boundaryPrepositions.contains(prefixWords[prefixWords.count - 2].lowercased())
                            {
                                dropCount = 1
                            } else {
                                dropCount = min(2, prefixWords.count - 1)
                            }
                            let keptPrefix = prefixWords.dropLast(dropCount).joined(separator: " ")
                            working = keptPrefix.isEmpty ? suffix : "\(keptPrefix) \(suffix)"
                        }
                    } else {
                        working = suffix
                    }
                    detectedSelfCorrection = true
                    break
                }
            }
        }

        // Remove multi-word fillers (word-boundary regex).
        for phrase in multiWordFillers {
            let pattern = "(?i)(^|[\\s,;—–-])\(NSRegularExpression.escapedPattern(for: phrase))(?=[\\s,;:.!?—–-]|$)"
            if let regex = try? NSRegularExpression(pattern: pattern) {
                let nsRange = NSRange(working.startIndex..., in: working)
                let matches = regex.numberOfMatches(in: working, range: nsRange)
                if matches > 0 {
                    removedCount += matches
                    working = regex.stringByReplacingMatches(in: working, range: nsRange, withTemplate: "$1")
                }
            }
        }

        // Remove standalone filler words.
        let singlePattern = "(?i)(^|[\\s,;—–-])(um+|uh+|erm|er|ah+|hm+|mhm)(?=[\\s,;:.!?—–-]|$)"
        if let regex = try? NSRegularExpression(pattern: singlePattern) {
            let nsRange = NSRange(working.startIndex..., in: working)
            let matches = regex.numberOfMatches(in: working, range: nsRange)
            if matches > 0 {
                removedCount += matches
                working = regex.stringByReplacingMatches(in: working, range: nsRange, withTemplate: "$1")
            }
        }

        // Collapse immediate stuttered word repetitions ("the the" -> "the").
        let stutterPattern = "(?i)\\b([a-z]+)(\\s+\\1)+\\b"
        if let regex = try? NSRegularExpression(pattern: stutterPattern) {
            let nsRange = NSRange(working.startIndex..., in: working)
            let matches = regex.numberOfMatches(in: working, range: nsRange)
            if matches > 0 {
                removedCount += matches
                working = regex.stringByReplacingMatches(in: working, range: nsRange, withTemplate: "$1")
            }
        }

        // Normalize punctuation & whitespace.
        working = working
            .replacingOccurrences(of: "\\s+([,.!?;:])", with: "$1", options: .regularExpression)
            .replacingOccurrences(of: "^[,;:\\s—–-]+", with: "", options: .regularExpression)
            .replacingOccurrences(of: "\\s{2,}", with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)

        guard !working.isEmpty else {
            return RefinedSpeechResult(
                rawText: raw,
                cleanedText: "",
                isMeaningfulSpeech: false,
                removedFillersCount: max(1, removedCount),
                detectedSelfCorrection: detectedSelfCorrection,
                usedOfflineFallback: true
            )
        }

        // Capitalize first letter if it starts with a lowercase ASCII letter (preserving CLI flags/paths like --flag or /usr).
        if let first = working.first, first.isLowercase, !working.hasPrefix("/") {
            working = first.uppercased() + working.dropFirst()
        }

        return RefinedSpeechResult(
            rawText: raw,
            cleanedText: working,
            isMeaningfulSpeech: true,
            removedFillersCount: removedCount,
            detectedSelfCorrection: detectedSelfCorrection,
            usedOfflineFallback: true
        )
    }
}
