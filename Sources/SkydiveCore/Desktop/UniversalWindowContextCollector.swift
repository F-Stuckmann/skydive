import CoreGraphics
import Foundation
import ImageIO

/// Raw visible text snippet harvested from a focused window (via Accessibility tree or Vision OCR)
/// before spatial ranking, deduplication, and noise filtering.
public struct SurroundingTextSnippet: Sendable, Equatable {
    public let text: String
    public let role: String
    public let bounds: CodableRect?

    public init(text: String, role: String = "", bounds: CodableRect? = nil) {
        self.text = text
        self.role = role
        self.bounds = bounds
    }
}

/// Pure, app-agnostic ranker that turns raw Accessibility/OCR snippets from any macOS window
/// into compact surrounding prose nearest the user's cursor for downstream LLM speech cleanup.
public enum SurroundingWindowContextRanker {
    private static let telemetryNoiseSubstrings: [String] = [
        "unified ram", "swap ", "ssd free", "0.0 w", "0.1w", "hover for",
        "ane / aie", "cpu (", "gpu (metal)", "gpu 0/", "gpu 1/",
    ]

    public static func assemble(
        snippets: [SurroundingTextSnippet],
        cursorBounds: CodableRect? = nil,
        windowBounds: CodableRect? = nil,
        maxCharacters: Int = 900
    ) -> String {
        let budget = max(0, maxCharacters)
        guard budget > 0, !snippets.isEmpty else { return "" }

        let cleaned = snippets.compactMap { snippet -> (text: String, bounds: CodableRect?)? in
            let normalized = snippet.text
                .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard normalized.count >= 2 else { return nil }
            let lower = normalized.lowercased()
            if telemetryNoiseSubstrings.contains(where: { lower.contains($0) }) {
                return nil
            }
            return (text: normalized, bounds: validBounds(snippet.bounds))
        }
        guard !cleaned.isEmpty else { return "" }

        // Deduplicate exact and substring-redundant snippets while preserving original order.
        var unique: [(index: Int, text: String, bounds: CodableRect?)] = []
        var seenLower = Set<String>()
        for (idx, item) in cleaned.enumerated() {
            let lower = item.text.lowercased()
            if seenLower.contains(lower) {
                continue
            }
            if let last = unique.last {
                let lastLower = last.text.lowercased()
                if lastLower.contains(lower) {
                    continue
                }
                if lower.contains(lastLower) {
                    seenLower.remove(lastLower)
                    seenLower.insert(lower)
                    unique[unique.count - 1] = (index: idx, text: item.text, bounds: item.bounds)
                    continue
                }
            }
            seenLower.insert(lower)
            unique.append((index: idx, text: item.text, bounds: item.bounds))
        }

        let ordered: [(index: Int, text: String, bounds: CodableRect?)]
        let keepTrailingFromEnd: Bool
        if let cursor = validBounds(cursorBounds) {
            let cursorTop = cursor.y
            let aboveThreshold = cursorTop + 24.0
            let withBoundsAbove = unique.filter { item in
                guard let b = item.bounds else { return false }
                let midY = b.y + (b.height * 0.5)
                return midY <= aboveThreshold
            }
            if !withBoundsAbove.isEmpty {
                // Sort top-to-bottom in reading order, then keep the trailing ones closest above the cursor.
                ordered = withBoundsAbove.sorted { lhs, rhs in
                    guard let lb = lhs.bounds, let rb = rhs.bounds else { return lhs.index < rhs.index }
                    if abs(lb.y - rb.y) > 8.0 { return lb.y < rb.y }
                    if abs(lb.x - rb.x) > 4.0 { return lb.x < rb.x }
                    return lhs.index < rhs.index
                }
                keepTrailingFromEnd = true
            } else {
                // No snippets strictly above cursor: fall back to nearest snippets by vertical distance.
                let cursorMidY = cursor.y + (cursor.height * 0.5)
                ordered = unique.sorted { lhs, rhs in
                    let ld = distanceFromCursor(lhs.bounds, cursorMidY: cursorMidY, fallbackIndex: lhs.index)
                    let rd = distanceFromCursor(rhs.bounds, cursorMidY: cursorMidY, fallbackIndex: rhs.index)
                    if abs(ld - rd) > 1.0 { return ld < rd }
                    return lhs.index < rhs.index
                }
                keepTrailingFromEnd = false
            }
        } else {
            ordered = unique
            keepTrailingFromEnd = true
        }

        let joined = ordered.map(\.text).joined(separator: " ")
        guard joined.count > budget else { return joined }

        if keepTrailingFromEnd {
            let tail = joined.suffix(budget)
            if let firstSpace = tail.firstIndex(of: " "), tail.distance(from: tail.startIndex, to: firstSpace) < 24 {
                let trimmed = String(tail[tail.index(after: firstSpace)...])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty { return trimmed }
            }
            return String(tail).trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            let head = joined.prefix(budget)
            if let lastSpace = head.lastIndex(of: " "), head.distance(from: lastSpace, to: head.endIndex) < 24 {
                let trimmed = String(head[..<lastSpace])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty { return trimmed }
            }
            return String(head).trimmingCharacters(in: .whitespacesAndNewlines)
        }
    }

    private static func validBounds(_ rect: CodableRect?) -> CodableRect? {
        guard let r = rect,
              r.x.isFinite, r.y.isFinite, r.width.isFinite, r.height.isFinite,
              !r.isEmpty
        else {
            return nil
        }
        return r
    }

    private static func distanceFromCursor(_ bounds: CodableRect?, cursorMidY: Double, fallbackIndex: Int) -> Double {
        guard let b = bounds else { return 100_000.0 + Double(fallbackIndex) }
        return abs((b.y + b.height * 0.5) - cursorMidY)
    }
}

/// Maintains a compact rolling window of recently injected dictation phrases strictly scoped to
/// the active `focusSessionKey`, giving LLM cleanup continuity in apps that don't expose `AXValue`.
public struct RollingDictationContinuityBuffer: Sendable, Equatable {
    public let maxChunks: Int
    public let maxCharacters: Int

    private var activeFocusSessionKey: String = ""
    private var chunks: [String] = []

    public init(maxChunks: Int = 4, maxCharacters: Int = 450) {
        self.maxChunks = max(1, maxChunks)
        self.maxCharacters = max(32, maxCharacters)
    }

    public mutating func recordInjected(_ text: String, focusSessionKey: String) {
        let key = focusSessionKey.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !cleaned.isEmpty else { return }

        if activeFocusSessionKey != key {
            activeFocusSessionKey = key
            chunks.removeAll(keepingCapacity: true)
        }
        chunks.append(cleaned)
        if chunks.count > maxChunks {
            chunks.removeFirst(chunks.count - maxChunks)
        }
        while chunks.count > 1 && joinedText().count > maxCharacters {
            chunks.removeFirst()
        }
    }

    public func recentText(for focusSessionKey: String) -> String {
        let key = focusSessionKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, key == activeFocusSessionKey, !chunks.isEmpty else {
            return ""
        }
        let joined = joinedText()
        if joined.count <= maxCharacters {
            return joined
        }
        return String(joined.suffix(maxCharacters)).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public mutating func clear() {
        activeFocusSessionKey = ""
        chunks.removeAll(keepingCapacity: false)
    }

    private func joinedText() -> String {
        chunks.joined(separator: " ")
    }
}

/// Cached, on-demand ScreenCaptureKit + Apple Vision (`VNRecognizeTextRequest` on ANE) fallback
/// that extracts visible window text ONLY when LLM cleanup is active and AX/terminal context is sparse.
public actor CachedWindowOCRContextProvider {
    private struct CacheEntry {
        let text: String
        let capturedAt: Date
    }

    private let screenCapture: (any ScreenCaptureProvider)?
    private let ocrEngine: any VisionOCRRecognizing
    private let cacheTTLSeconds: TimeInterval
    private let minExistingWordsThreshold: Int
    private let nowProvider: @Sendable () -> Date
    private var cacheByFocusKey: [String: CacheEntry] = [:]

    public init(
        screenCapture: (any ScreenCaptureProvider)? = ScreenCaptureKitProvider(),
        ocrEngine: any VisionOCRRecognizing = VisionFrameworkOCREngine(),
        cacheTTLSeconds: TimeInterval = 12.0,
        minExistingWordsThreshold: Int = 20,
        nowProvider: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.screenCapture = screenCapture
        self.ocrEngine = ocrEngine
        self.cacheTTLSeconds = max(0, cacheTTLSeconds)
        self.minExistingWordsThreshold = max(1, minExistingWordsThreshold)
        self.nowProvider = nowProvider
    }

    public func resolveOCRContextIfNeeded(
        windowID: Int?,
        windowBounds: CodableRect?,
        cursorBounds: CodableRect?,
        focusSessionKey: String,
        existingContextText: String,
        maxCharacters: Int = WindowContextBudget.defaultMaxCharacters
    ) async -> String {
        let existingWordCount = existingContextText.split(whereSeparator: \.isWhitespace).count
        guard existingWordCount < minExistingWordsThreshold else {
            return ""
        }
        guard let windowID, let capture = screenCapture else {
            return ""
        }

        let budget = max(64, maxCharacters)
        let baseKey = focusSessionKey.isEmpty ? "win:\(windowID)" : focusSessionKey
        let key = "\(baseKey)|\(budget)"
        let now = nowProvider()
        if let entry = cacheByFocusKey[key], now.timeIntervalSince(entry.capturedAt) < cacheTTLSeconds {
            return entry.text
        }

        guard let payload = await capture.captureWindowPNG(windowID: windowID),
              !payload.pngData.isEmpty,
              let cgImage = Self.decodeCGImage(from: payload.pngData)
        else {
            cacheByFocusKey[key] = CacheEntry(text: "", capturedAt: now)
            return ""
        }

        let effectiveBounds: CodableRect
        if let wb = windowBounds, !wb.isEmpty {
            effectiveBounds = wb
        } else {
            effectiveBounds = CodableRect(
                x: 0,
                y: 0,
                width: Double(cgImage.width),
                height: Double(cgImage.height)
            )
        }

        do {
            let elements = try ocrEngine.recognizeTextElements(
                in: cgImage,
                windowBounds: effectiveBounds,
                minimumConfidence: 0.45
            )
            let snippets = elements.map { elem in
                SurroundingTextSnippet(text: elem.label, role: elem.role, bounds: elem.bounds)
            }
            let assembled = SurroundingWindowContextRanker.assemble(
                snippets: snippets,
                cursorBounds: cursorBounds,
                windowBounds: effectiveBounds,
                maxCharacters: budget
            )
            cacheByFocusKey[key] = CacheEntry(text: assembled, capturedAt: now)
            return assembled
        } catch {
            cacheByFocusKey[key] = CacheEntry(text: "", capturedAt: now)
            return ""
        }
    }

    public func invalidate(focusSessionKey: String? = nil) {
        if let key = focusSessionKey {
            cacheByFocusKey.removeValue(forKey: key)
        } else {
            cacheByFocusKey.removeAll()
        }
    }

    private static func decodeCGImage(from pngData: Data) -> CGImage? {
        guard let source = CGImageSourceCreateWithData(pngData as CFData, nil) else {
            return nil
        }
        return CGImageSourceCreateImageAtIndex(source, 0, nil)
    }
}
