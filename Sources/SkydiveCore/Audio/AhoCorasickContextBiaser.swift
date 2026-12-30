import Foundation

/// Canonical configuration for Aho-Corasick shallow-fusion context biasing shared across token-level STT backends.
public struct ContextBiasingConfiguration: Codable, Sendable, Equatable {
    public static let `default` = ContextBiasingConfiguration()

    public let score: Float
    public let beamSize: Int
    public let maxPhrases: Int
    public let lengthPenalty: Float

    public init(
        score: Float = 1.3,
        beamSize: Int = 4,
        maxPhrases: Int = 32,
        lengthPenalty: Float = 0.0
    ) {
        self.score = max(0.0, score)
        self.beamSize = max(1, min(8, beamSize))
        self.maxPhrases = max(0, maxPhrases)
        self.lengthPenalty = max(0.0, lengthPenalty)
    }
}

/// Zero-stopword BPE-fertility phrase extractor matching Skydive's verified Python `extract_context_phrases`.
/// Strictly operates on raw window title/text and explicit user glossary terms (never ground-truth labels).
public enum ContextPhraseExtractor {
    public static func extract(
        fromContextText contextText: String?,
        title: String? = nil,
        keyTerms: [String] = [],
        encode: (String) -> [Int],
        vocabSize: Int,
        maxPhrases: Int = ContextBiasingConfiguration.default.maxPhrases
    ) -> [String] {
        guard maxPhrases > 0, vocabSize > 0 else { return [] }

        var best: [String: (display: String, score: Double)] = [:]
        func addCandidate(_ display: String, score: Double) {
            let trimmed = display.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return }
            let key = trimmed.lowercased()
            if let prev = best[key], prev.score >= score {
                return
            }
            best[key] = (trimmed, score)
        }

        // 1. Explicit key terms / glossary entries get highest priority.
        for (idx, rawTerm) in keyTerms.enumerated() {
            let cleaned = rawTerm.trimmingCharacters(in: .whitespacesAndNewlines)
            guard cleaned.count >= 2, cleaned.count <= 48 else { continue }
            let priorityBoost = 100.0 - Double(min(idx, 50)) * 0.1
            addCandidate(cleaned, score: priorityBoost)
        }

        // 2. BPE-fertility scoring on title (2.0x) and raw context text (1.0x).
        var sources: [(text: String, weight: Double)] = []
        if let title, !title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            sources.append((title, 2.0))
        }
        if let contextText, !contextText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            sources.append((contextText, 1.0))
        }

        for (text, srcWeight) in sources {
            let isTitle = srcWeight >= 1.8
            var prevSentEnd = true
            var prevWord: (word: String, nPieces: Int, isRare: Bool)? = nil

            for rawSub in text.split(whereSeparator: \.isWhitespace) {
                let raw = String(rawSub)
                let endsSent = raw.hasSuffix(".") || raw.hasSuffix("!") || raw.hasSuffix("?")
                    || raw.hasSuffix("…") || raw.hasSuffix(";") || raw.hasSuffix(":")
                let cleaned = cleanToken(raw)
                let charLen = cleaned.count
                guard charLen >= 2, charLen <= 32, isPronounceable(cleaned) else {
                    prevSentEnd = endsSent
                    prevWord = nil
                    continue
                }

                let lower = cleaned.lowercased()
                let lowerIDs = encode(lower)
                guard !lowerIDs.isEmpty else {
                    prevSentEnd = endsSent
                    prevWord = nil
                    continue
                }

                let flags = orthoFlags(cleaned, midSentence: !prevSentEnd)
                let nPieces = lowerIDs.count
                let isRare = nPieces >= 2 || flags.isCamel || flags.isAcronym || flags.isMidCap || flags.isAlnumID

                let keep: Bool
                if flags.isAlnumID {
                    keep = true
                } else if charLen < 3 {
                    keep = false
                } else if nPieces <= 1 {
                    keep = isTitle && (flags.isCamel || flags.isAcronym)
                } else {
                    keep = nPieces <= 8
                }

                if keep {
                    let sumIDs = lowerIDs.reduce(0, +)
                    let avgRank = Double(sumIDs) / Double(max(1, nPieces) * max(1, vocabSize))
                    let orthoBoost = (flags.isCamel ? 1.5 : 0.0)
                        + (flags.isMidCap ? 1.0 : 0.0)
                        + (flags.isAcronym ? 1.2 : 0.0)
                        + (flags.isAlnumID ? 1.4 : 0.0)
                    let score = srcWeight * (Double(nPieces) + avgRank + orthoBoost)
                    addCandidate(cleaned, score: score)
                    if cleaned.contains("-") {
                        let spaced = cleaned.split(separator: "-").filter { !$0.isEmpty }.joined(separator: " ")
                        if spaced.contains(" ") {
                            addCandidate(spaced, score: score + 0.1)
                        }
                    }
                }

                if let pw = prevWord, nPieces <= 6 {
                    if isTitle || (isRare && pw.isRare) || (pw.isRare && charLen >= 4 && nPieces >= 2) {
                        let combined = pw.nPieces + nPieces
                        if (3...9).contains(combined) {
                            let bigram = "\(pw.word) \(cleaned)"
                            let bigramScore = srcWeight * (Double(combined) + (isTitle ? 1.5 : 0.8))
                            addCandidate(bigram, score: bigramScore)
                        }
                    }
                }

                prevWord = (!endsSent && nPieces <= 6) ? (cleaned, nPieces, isRare) : nil
                prevSentEnd = endsSent
            }
        }

        return best.values
            .sorted { $0.score > $1.score }
            .prefix(maxPhrases)
            .map(\.display)
    }

    private static func cleanToken(_ raw: String) -> String {
        let trimStart = Set<Character>(["@", "#", "(", "[", "{", "\"", "'", "«", "“", "—", "–", "-"])
        var start = raw.startIndex
        while start < raw.endIndex && trimStart.contains(raw[start]) {
            start = raw.index(after: start)
        }
        var end = raw.endIndex
        while end > start {
            let prev = raw.index(before: end)
            if raw[prev].isLetter || raw[prev].isNumber {
                break
            }
            end = prev
        }
        return String(raw[start..<end])
    }

    private static func isPronounceable(_ s: String) -> Bool {
        var letters = 0
        var digits = 0
        for ch in s {
            if ch == "_" || ch == "/" || ch == "=" || ch == "\\" {
                return false
            }
            if ch.isLetter {
                letters += 1
            } else if ch.isNumber {
                digits += 1
            } else if ch != "-" && ch != "'" && ch != "’" {
                return false
            }
        }
        if letters >= 1 && digits >= 1 && s.count <= 4 {
            return true
        }
        return letters >= 2 && digits <= 2
    }

    private static func orthoFlags(
        _ s: String,
        midSentence: Bool
    ) -> (isMidCap: Bool, isCamel: Bool, isAcronym: Bool, isAlnumID: Bool) {
        guard let first = s.first else {
            return (false, false, false, false)
        }
        let firstUpper = first.isUppercase
        var hasLower = first.isLowercase
        var hasInternalUpper = false
        var allUpper = firstUpper
        var letterCount = first.isLetter ? 1 : 0
        var hasDigit = first.isNumber

        for ch in s.dropFirst() {
            if ch.isNumber {
                hasDigit = true
            } else if ch.isLetter {
                letterCount += 1
                if ch.isUppercase {
                    if hasLower { hasInternalUpper = true }
                } else {
                    allUpper = false
                    if ch.isLowercase { hasLower = true }
                }
            }
        }
        let isAcronym = allUpper && letterCount >= 3 && letterCount <= 6
        let isCamel = hasInternalUpper || (firstUpper && hasLower && s.dropFirst().contains(where: { $0.isUppercase }))
        let isMidCap = midSentence && firstUpper && hasLower
        let isAlnumID = hasDigit && letterCount >= 1 && s.count <= 6
        return (isMidCap, isCamel, isAcronym, isAlnumID)
    }
}

/// Canonical shallow-fusion Aho-Corasick context biasing graph with exact partial-match & EOS refund.
///
/// Guarantees zero phantom phrase leakage on unrelated speech: any partial prefix reward granted
/// while matching a trie branch is refunded immediately on mismatch/failure or on EOS if incomplete.
public final class AhoCorasickContextGraph: Sendable {
    private struct Node: Sendable {
        var edges: [Int: Int]
        var fail: Int = 0
        var pending: Float = 0.0
        var output: Float = 0.0
    }

    private let nodes: [Node]
    public let score: Float

    public var isEmpty: Bool { nodes.count <= 1 }
    public var nodeCount: Int { nodes.count }

    private init(nodes: [Node], score: Float) {
        self.nodes = nodes
        self.score = score
    }

    /// Builds a graph from text phrases (inserting original, lowercased, and title-cased variants
    /// of length `2...12` tokens). Returns `nil` when no valid multi-token phrases remain.
    public static func fromPhrases(
        _ phrases: [String],
        encode: (String) -> [Int],
        score: Float = ContextBiasingConfiguration.default.score,
        maxPhrases: Int = ContextBiasingConfiguration.default.maxPhrases
    ) -> AhoCorasickContextGraph? {
        let effScore = score > 0 ? score : ContextBiasingConfiguration.default.score
        guard maxPhrases > 0, !phrases.isEmpty else { return nil }

        var seqs: [[Int]] = []
        var seen = Set<[Int]>()
        for raw in phrases.prefix(maxPhrases * 2) {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            var variants: [String] = [trimmed]
            let lower = trimmed.lowercased()
            if lower != trimmed { variants.append(lower) }
            let titled = trimmed.capitalized
            if titled != trimmed && titled != lower { variants.append(titled) }

            for v in variants {
                let ids = encode(v)
                if ids.count >= 2 && ids.count <= 12 && seen.insert(ids).inserted {
                    seqs.append(ids)
                }
            }
        }
        guard !seqs.isEmpty else { return nil }
        return fromTokenSequences(seqs, score: effScore)
    }

    /// Builds a graph directly from token ID sequences (also used by unit tests).
    public static func fromTokenSequences(
        _ sequences: [[Int]],
        score: Float = ContextBiasingConfiguration.default.score
    ) -> AhoCorasickContextGraph {
        var nodes: [Node] = [Node(edges: [:])]
        var isEnd: [Bool] = [false]

        for seq in sequences where !seq.isEmpty {
            var cur = 0
            for tok in seq {
                if let existing = nodes[cur].edges[tok] {
                    cur = existing
                } else {
                    let nxt = nodes.count
                    nodes[cur].edges[tok] = nxt
                    nodes.append(Node(edges: [:]))
                    isEnd.append(false)
                    cur = nxt
                }
            }
            isEnd[cur] = true
        }

        // BFS failure links + cumulative pending/output rewards
        var queue: [Int] = []
        var head = 0
        for (_, child) in nodes[0].edges {
            nodes[child].fail = 0
            if isEnd[child] {
                nodes[child].output = score
                nodes[child].pending = 0.0
            } else {
                nodes[child].pending = score
            }
            queue.append(child)
        }

        while head < queue.count {
            let u = queue[head]
            head += 1
            let uPending = nodes[u].pending
            for (tok, child) in nodes[u].edges {
                if isEnd[child] {
                    nodes[child].output = uPending + score
                    nodes[child].pending = 0.0
                } else {
                    nodes[child].pending = uPending + score
                }
                var f = nodes[u].fail
                while f != 0 && nodes[f].edges[tok] == nil {
                    f = nodes[f].fail
                }
                nodes[child].fail = nodes[f].edges[tok] ?? 0
                queue.append(child)
            }
        }

        return AhoCorasickContextGraph(nodes: nodes, score: score)
    }

    /// Advances AC state by `tokenID`, returning `(nextState, deltaScore)` with exact partial-match refund.
    public func step(state: Int, tokenID: Int) -> (nextState: Int, deltaScore: Float) {
        let safeState = (state >= 0 && state < nodes.count) ? state : 0
        let prevPending = nodes[safeState].pending
        var cur = safeState
        var nxt = 0
        while true {
            if let child = nodes[cur].edges[tokenID] {
                nxt = child
                break
            }
            if cur == 0 {
                nxt = 0
                break
            }
            cur = nodes[cur].fail
        }
        let nxtNode = nodes[nxt]
        return (nxt, nxtNode.pending + nxtNode.output - prevPending)
    }

    /// Refunds any unfinished partial-match reward on EOS.
    @inline(__always)
    public func eosRefund(state: Int) -> Float {
        guard state >= 0 && state < nodes.count else { return 0.0 }
        return -nodes[state].pending
    }

    /// Computes `(tokenDeltaOverrides, defaultFallbackDelta)` for fast vocab-wide logit adjustment.
    public func scoreNextTokens(state: Int) -> (overrides: [Int: Float], defaultDelta: Float) {
        let safeState = (state >= 0 && state < nodes.count) ? state : 0
        let prevPending = nodes[safeState].pending
        let defaultDelta = -prevPending
        var overrides: [Int: Float] = [:]

        var cur = safeState
        var visited = Set<Int>()
        while visited.insert(cur).inserted {
            for (tok, nxt) in nodes[cur].edges {
                if overrides[tok] == nil {
                    let n = nodes[nxt]
                    overrides[tok] = n.pending + n.output - prevPending
                }
            }
            if cur == 0 { break }
            cur = nodes[cur].fail
        }
        return (overrides, defaultDelta)
    }

    /// Gathers KV cache slabs `[B, elementsPerBeam]` along the batch axis during batched beam search.
    public static func reorderBeamKV(
        src: UnsafePointer<Float16>,
        dst: UnsafeMutablePointer<Float16>,
        beamIndices: [Int],
        elementsPerBeam: Int
    ) {
        guard elementsPerBeam > 0 else { return }
        let bytesPerBeam = elementsPerBeam * MemoryLayout<Float16>.stride
        for (dstBatch, srcBatch) in beamIndices.enumerated() {
            let s = src.advanced(by: srcBatch * elementsPerBeam)
            let d = dst.advanced(by: dstBatch * elementsPerBeam)
            memcpy(d, s, bytesPerBeam)
        }
    }
}
