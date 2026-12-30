import Foundation

/// Pure-Swift zero-Python SentencePiece-style BPE tokenizer for Cohere Transcribe 2 Nano.
///
/// Matches Hugging Face `tokenizer.json` (`model.type = "BPE"`, `byte_fallback = true`,
/// `normalizer = Precompiled + Prepend("▁") + Replace(" ", "▁")`,
/// `decoder = Replace("▁", " ") + ByteFallback + Fuse + Strip(" ", start=1)`).
public final class CohereSentencePieceTokenizer: @unchecked Sendable {
    public static let unkTokenID: Int = 0
    public static let noSpeechTokenID: Int = 1
    public static let padTokenID: Int = 2
    public static let eosTokenID: Int = 3
    public static let bosTokenID: Int = 4
    public static let pncTokenID: Int = 5
    public static let noPncTokenID: Int = 6
    public static let startOfContextTokenID: Int = 7
    public static let unkLangTokenID: Int = 21
    public static let cleanTokenID: Int = 222
    public static let decoderStartTokenID: Int = 13_764
    public static let defaultVocabSize: Int = 16_384

    public let vocabSize: Int
    public let decoderStartID: Int
    public let eosID: Int
    private let pieceToID: [String: Int]
    private let idToPiece: [String]
    private let specialTokenIDs: Set<Int>
    private let mergeRanks: [String: Int]
    private let byteTokenIDs: [Int] // index 0...255 -> token ID (<0x00>...<0xFF>)
    private let idToByte: [Int: UInt8]
    private let languageTokenIDs: [String: Int]

    private static let metaspace: Character = "▁"
    private static let metaspaceStr = "▁"

    public init(tokenizerURL: URL, configURL: URL? = nil) throws {
        guard let rawData = try? Data(contentsOf: tokenizerURL),
              let root = try? JSONSerialization.jsonObject(with: rawData) as? [String: Any],
              let modelObj = root["model"] as? [String: Any],
              let vocabObj = modelObj["vocab"] as? [String: Int]
        else {
            throw CohereCoreMLANEError.tokenizerLoadFailed("Could not parse vocab from \(tokenizerURL.path)")
        }

        var maxID = vocabObj.values.max() ?? 0
        var specials = Set<Int>()
        var addedMap: [Int: String] = [:]
        var langMap: [String: Int] = [:]

        if let added = root["added_tokens"] as? [[String: Any]] {
            for item in added {
                guard let id = item["id"] as? Int,
                      let content = item["content"] as? String
                else { continue }
                addedMap[id] = content
                if id > maxID { maxID = id }
                if (item["special"] as? Bool) == true {
                    specials.insert(id)
                    if content.hasPrefix("<|"), content.hasSuffix("|>"), content.count == 6 {
                        let code = String(content.dropFirst(2).dropLast(2)).lowercased()
                        langMap[code] = id
                    }
                }
            }
        }
        // Fallback if added_tokens omits special flags
        if specials.isEmpty {
            for i in 0...254 { specials.insert(i) }
        }

        let size = max(maxID + 1, vocabObj.count)
        var p2id = vocabObj
        var id2p = [String](repeating: "", count: size)
        for (piece, id) in vocabObj where id >= 0 && id < size {
            id2p[id] = piece
        }
        for (id, content) in addedMap where id >= 0 && id < size {
            id2p[id] = content
            p2id[content] = id
        }

        // Byte fallback tokens `<0x00>` ... `<0xFF>`
        var b2id = [Int](repeating: Self.unkTokenID, count: 256)
        var id2b: [Int: UInt8] = [:]
        for b in 0..<256 {
            let key = String(format: "<0x%02X>", b)
            if let tid = p2id[key] {
                b2id[b] = tid
                id2b[tid] = UInt8(b)
            }
        }

        var ranks: [String: Int] = [:]
        if let merges = modelObj["merges"] as? [[String]] {
            ranks.reserveCapacity(merges.count)
            for (idx, pair) in merges.enumerated() where pair.count == 2 {
                ranks["\(pair[0])\u{0}\(pair[1])"] = idx
            }
        } else if let merges = modelObj["merges"] as? [String] {
            ranks.reserveCapacity(merges.count)
            for (idx, line) in merges.enumerated() {
                let parts = line.split(separator: " ", maxSplits: 1, omittingEmptySubsequences: false)
                if parts.count == 2 {
                    ranks["\(parts[0])\u{0}\(parts[1])"] = idx
                }
            }
        }

        var decStart = Self.decoderStartTokenID
        var eosTok = Self.eosTokenID
        if let configURL,
           let cfgData = try? Data(contentsOf: configURL),
           let cfgObj = try? JSONSerialization.jsonObject(with: cfgData) as? [String: Any]
        {
            if let ds = cfgObj["decoder_start_token_id"] as? Int { decStart = ds }
            if let e = cfgObj["eos_token_id"] as? Int { eosTok = e }
        }

        self.vocabSize = size
        self.decoderStartID = decStart
        self.eosID = eosTok
        self.pieceToID = p2id
        self.idToPiece = id2p
        self.specialTokenIDs = specials
        self.mergeRanks = ranks
        self.byteTokenIDs = b2id
        self.idToByte = id2b
        self.languageTokenIDs = langMap
    }

    /// Lightweight initializer for unit tests without a full `tokenizer.json` file on disk.
    internal init(
        vocab: [String: Int],
        merges: [(String, String)] = [],
        specialTokenIDs: Set<Int> = Set(0...254),
        decoderStartID: Int = CohereSentencePieceTokenizer.decoderStartTokenID,
        eosID: Int = CohereSentencePieceTokenizer.eosTokenID
    ) {
        let size = max((vocab.values.max() ?? 0) + 1, vocab.count)
        var id2p = [String](repeating: "", count: size)
        var langMap: [String: Int] = [:]
        for (k, v) in vocab where v >= 0 && v < size {
            id2p[v] = k
            if specialTokenIDs.contains(v), k.hasPrefix("<|"), k.hasSuffix("|>"), k.count == 6 {
                langMap[String(k.dropFirst(2).dropLast(2)).lowercased()] = v
            }
        }
        var b2id = [Int](repeating: Self.unkTokenID, count: 256)
        var id2b: [Int: UInt8] = [:]
        for b in 0..<256 {
            let key = String(format: "<0x%02X>", b)
            if let tid = vocab[key] {
                b2id[b] = tid
                id2b[tid] = UInt8(b)
            }
        }
        var ranks: [String: Int] = [:]
        for (idx, pair) in merges.enumerated() {
            ranks["\(pair.0)\u{0}\(pair.1)"] = idx
        }
        self.vocabSize = size
        self.decoderStartID = decoderStartID
        self.eosID = eosID
        self.pieceToID = vocab
        self.idToPiece = id2p
        self.specialTokenIDs = specialTokenIDs
        self.mergeRanks = ranks
        self.byteTokenIDs = b2id
        self.idToByte = id2b
        self.languageTokenIDs = langMap
    }

    /// Returns the 6-token decoder prefill prompt for Cohere Transcribe 2 Nano.
    /// Default (`language: "auto"`, `transcriptMode: "clean"`) -> `[13764, 7, 4, 5, 222, 21]`.
    public func promptTokens(language: String? = "auto", transcriptMode: String = "clean") -> [Int] {
        let soc = pieceToID["<|startofcontext|>"] ?? Self.startOfContextTokenID
        let sot = pieceToID["<|startoftranscript|>"] ?? Self.bosTokenID
        let pnc = pieceToID["<|pnc|>"] ?? Self.pncTokenID
        let modeTok: Int
        if transcriptMode.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "verbatim" {
            modeTok = pieceToID["<|verbatim|>"] ?? (pieceToID["<|clean|>"] ?? Self.cleanTokenID)
        } else {
            modeTok = pieceToID["<|clean|>"] ?? Self.cleanTokenID
        }

        let normLang = (language ?? "auto").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let langTok: Int
        if normLang.isEmpty || normLang == "auto" || normLang == "unk" || normLang == "unklang" || normLang == "detect" {
            langTok = pieceToID["<|unklang|>"] ?? Self.unkLangTokenID
        } else {
            let alias: String
            switch normLang {
            case "english", "en-us", "en-gb": alias = "en"
            case "german", "deutsch", "de-de": alias = "de"
            case "french", "français": alias = "fr"
            case "spanish", "español": alias = "es"
            case "italian": alias = "it"
            case "portuguese": alias = "pt"
            case "dutch": alias = "nl"
            default: alias = normLang
            }
            langTok = languageTokenIDs[alias] ?? pieceToID["<|\(alias)|>"] ?? (pieceToID["<|unklang|>"] ?? Self.unkLangTokenID)
        }
        return [decoderStartID, soc, sot, pnc, modeTok, langTok]
    }

    /// Encodes plain UTF-8 text into Cohere SentencePiece BPE token IDs.
    public func encode(_ text: String) -> [Int] {
        guard !text.isEmpty else { return [] }
        // NFKC normalization + SentencePiece metaspace prepend/replace
        let nfkc = text.precomposedStringWithCompatibilityMapping
        let normalized = Self.metaspaceStr + nfkc.replacingOccurrences(of: " ", with: Self.metaspaceStr)

        var symbols: [String] = []
        symbols.reserveCapacity(normalized.count)
        for ch in normalized {
            let s = String(ch)
            if pieceToID[s] != nil {
                symbols.append(s)
            } else {
                for byte in s.utf8 {
                    let key = String(format: "<0x%02X>", byte)
                    if pieceToID[key] != nil {
                        symbols.append(key)
                    } else {
                        symbols.append(s)
                    }
                }
            }
        }

        let merged = applyBPE(symbols)
        var ids: [Int] = []
        ids.reserveCapacity(merged.count)
        for piece in merged {
            if let id = pieceToID[piece] {
                ids.append(id)
            } else {
                for byte in piece.utf8 {
                    ids.append(byteTokenIDs[Int(byte)])
                }
            }
        }
        return ids
    }

    private func applyBPE(_ initial: [String]) -> [String] {
        guard initial.count > 1, !mergeRanks.isEmpty else { return initial }
        var word = initial
        while word.count > 1 {
            var bestRank = Int.max
            var bestIdx = -1
            for i in 0..<(word.count - 1) {
                let key = "\(word[i])\u{0}\(word[i + 1])"
                if let rank = mergeRanks[key], rank < bestRank {
                    bestRank = rank
                    bestIdx = i
                }
            }
            guard bestIdx >= 0 else { break }
            let mergedPiece = word[bestIdx] + word[bestIdx + 1]
            var next: [String] = []
            next.reserveCapacity(word.count - 1)
            var i = 0
            while i < word.count {
                if i + 1 < word.count && word[i] == word[bestIdx] && word[i + 1] == word[bestIdx + 1] {
                    next.append(mergedPiece)
                    i += 2
                } else {
                    next.append(word[i])
                    i += 1
                }
            }
            word = next
        }
        return word
    }

    /// Decodes generated token IDs into UTF-8 text (skipping specials, resolving `<0xXX>` byte runs,
    /// replacing `"▁"` with `" "`, and stripping at most one leading space).
    public func decode(_ tokenIDs: [Int]) -> String {
        guard !tokenIDs.isEmpty else { return "" }
        var out = ""
        var byteBuf: [UInt8] = []

        func flushBytes() {
            if !byteBuf.isEmpty {
                out.append(String(decoding: byteBuf, as: UTF8.self))
                byteBuf.removeAll(keepingCapacity: true)
            }
        }

        for id in tokenIDs {
            guard id >= 0, id < idToPiece.count else { continue }
            if specialTokenIDs.contains(id) { continue }
            if let b = idToByte[id] {
                byteBuf.append(b)
                continue
            }
            flushBytes()
            let piece = idToPiece[id]
            if !piece.isEmpty {
                out.append(piece.replacingOccurrences(of: Self.metaspaceStr, with: " "))
            }
        }
        flushBytes()

        if out.hasPrefix(" ") {
            out.removeFirst()
        }
        return out
    }
}
