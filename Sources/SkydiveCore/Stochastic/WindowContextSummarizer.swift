import Foundation

/// Single canonical budget definition governing how much raw active-window text
/// is harvested and sent to `WindowContextSummarizer` for Whisper priming.
public enum WindowContextBudget {
    public static let minCharacters: Int = 600
    public static let maxCharacters: Int = 4_000
    public static let stepCharacters: Int = 200
    public static let defaultMaxCharacters: Int = 2_400
    public static let userDefaultsKey: String = "skydive.windowContextMaxCharacters"

    public static func clamp(_ characters: Int) -> Int {
        max(minCharacters, min(maxCharacters, characters))
    }

    public static func estimatedTokens(forCharacters characters: Int) -> Int {
        max(1, Int((Double(clamp(characters)) / 3.0).rounded()))
    }

    public static func loadPersistedMaxCharacters(from defaults: UserDefaults = .standard) -> Int {
        guard defaults.object(forKey: userDefaultsKey) != nil else {
            return defaultMaxCharacters
        }
        let stored = defaults.integer(forKey: userDefaultsKey)
        guard stored > 0 else {
            return defaultMaxCharacters
        }
        return clamp(stored)
    }

    public static func persistMaxCharacters(_ characters: Int, to defaults: UserDefaults = .standard) {
        defaults.set(clamp(characters), forKey: userDefaultsKey)
    }
}

/// Pure, deterministic change detector ignoring volatile UI noise (clocks, percentages, memory/power readouts)
/// so `WindowContextSummarizer` only calls the LLM when the active window context meaningfully changes.
public enum WindowContextChangeDetector {
    public static func normalizeForDiff(_ rawText: String) -> String {
        guard !rawText.isEmpty else { return "" }
        var text = ANSITextSanitizer.stripANSIAndControlSequences(rawText)
        // Strip volatile timestamps (e.g. 13:18, 13:18:42)
        text = text.replacingOccurrences(
            of: #"\b\d{1,2}:\d{2}(?::\d{2})?\b"#,
            with: " ",
            options: .regularExpression
        )
        // Strip telemetry percentages (e.g. 68%, 68.4%)
        text = text.replacingOccurrences(
            of: #"\b\d+(?:\.\d+)?%"#,
            with: " ",
            options: .regularExpression
        )
        // Strip volatile memory/power/timing readouts (e.g. 24.5 GiB, 0.2W, 145ms, 12.3s)
        text = text.replacingOccurrences(
            of: #"\b\d+(?:\.\d+)?\s*(?:GiB|MiB|GB|MB|KB|W|ms|s)\b"#,
            with: " ",
            options: [.regularExpression, .caseInsensitive]
        )
        text = text
            .lowercased()
            .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return text
    }

    public static func contentFingerprint(_ normalized: String) -> String {
        PromptContract.fnv1a64Hex(normalized)
    }

    public static func tokenJaccardSimilarity(_ lhs: String, _ rhs: String) -> Double {
        let leftTokens = tokenize(lhs)
        let rightTokens = tokenize(rhs)
        if leftTokens.isEmpty && rightTokens.isEmpty { return 1.0 }
        if leftTokens.isEmpty || rightTokens.isEmpty { return 0.0 }
        let intersection = leftTokens.intersection(rightTokens).count
        let union = leftTokens.union(rightTokens).count
        guard union > 0 else { return 1.0 }
        return Double(intersection) / Double(union)
    }

    public static func hasMeaningfulChange(
        previousNormalized: String,
        newNormalized: String,
        similarityThreshold: Double = 0.85
    ) -> Bool {
        if previousNormalized == newNormalized { return false }
        if previousNormalized.isEmpty || newNormalized.isEmpty { return true }
        return tokenJaccardSimilarity(previousNormalized, newNormalized) < similarityThreshold
    }

    private static func tokenize(_ normalized: String) -> Set<String> {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-_"))
        var tokens = Set<String>()
        for piece in normalized.components(separatedBy: allowed.inverted) where piece.count >= 2 {
            tokens.insert(piece)
        }
        return tokens
    }
}

/// Raw, heuristic-free text harvested from the currently focused window for LLM summarization.
public struct WindowContextRawInput: Sendable, Equatable {
    public let appName: String
    public let windowTitle: String
    public let rawWindowText: String
    public let userGlossary: [String]

    public init(
        appName: String,
        windowTitle: String,
        rawWindowText: String,
        userGlossary: [String] = []
    ) {
        self.appName = appName
        self.windowTitle = windowTitle
        self.rawWindowText = rawWindowText
        self.userGlossary = userGlossary
    }

    public static func collectRawInput(
        from workspace: WorkspaceSnapshot,
        ocrText: String = "",
        userGlossary: [String] = [],
        maxRawCharacters: Int = WindowContextBudget.defaultMaxCharacters
    ) -> WindowContextRawInput {
        var sections: [String] = []

        func appendSection(_ raw: String) {
            let cleaned = ANSITextSanitizer.stripANSIAndControlSequences(raw)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !cleaned.isEmpty else { return }
            if let existing = sections.last {
                let probe = String(cleaned.suffix(min(60, cleaned.count)))
                if !probe.isEmpty && existing.contains(probe) {
                    return
                }
            }
            sections.append(cleaned)
        }

        // Focused Antigravity session recent turns (natural prose)
        if let session = workspace.matchedActiveSession {
            for msg in session.recentMessages.suffix(3) {
                appendSection(msg.text)
            }
        }

        // Active terminal tab visible buffer tail
        if let tab = workspace.focusedTerminalTab, !tab.visibleContents.isEmpty {
            appendSection(String(tab.visibleContents.suffix(max(64, maxRawCharacters))))
        }

        // Cursor surrounding, selected, and preceding text
        appendSection(workspace.cursor.surroundingText)
        appendSection(workspace.cursor.selectedText)
        appendSection(workspace.cursor.precedingText)
        appendSection(ocrText)

        let combined = sections.joined(separator: "\n")
        let limit = max(64, maxRawCharacters)
        let clipped: String
        if combined.count > limit {
            clipped = String(combined.suffix(limit)).trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            clipped = combined
        }

        return WindowContextRawInput(
            appName: workspace.cursor.appName,
            windowTitle: workspace.focusedTerminalTab?.displayTitle ?? workspace.cursor.windowTitle,
            rawWindowText: clipped,
            userGlossary: userGlossary
        )
    }
}

public enum WindowContextResolutionSource: String, Codable, Sendable, Equatable {
    case cacheHit = "cache_hit"
    case llmGenerated = "llm_generated"
    case emptyInput = "empty_input"
    case fallbackCached = "fallback_cached"
    case llmFailed = "llm_failed"
}

public struct WindowContextResolution: Sendable, Equatable {
    public let summary: WindowContextSummaryOutput
    public let source: WindowContextResolutionSource
    public let focusSessionKey: String
    public let latencyMs: Double

    public init(
        summary: WindowContextSummaryOutput,
        source: WindowContextResolutionSource,
        focusSessionKey: String,
        latencyMs: Double
    ) {
        self.summary = summary
        self.source = source
        self.focusSessionKey = focusSessionKey
        self.latencyMs = latencyMs
    }
}

public struct WindowContextCacheMetrics: Sendable, Equatable {
    public let cacheHits: Int
    public let llmCalls: Int
    public let llmFailures: Int
    public let cachedWindowCount: Int

    public init(cacheHits: Int, llmCalls: Int, llmFailures: Int, cachedWindowCount: Int) {
        self.cacheHits = cacheHits
        self.llmCalls = llmCalls
        self.llmFailures = llmFailures
        self.cachedWindowCount = cachedWindowCount
    }
}

/// Lifecycle hooks invoked strictly around real LLM cache-miss executions so Low-Memory Mode
/// can enforce mutual exclusion between the Whisper Turbo drafter and the Context LLM.
public struct WindowContextLLMExecutionHooks: Sendable {
    public let beforeLLMCall: @Sendable () async -> Void
    public let afterLLMCall: @Sendable () async -> Void

    public init(
        beforeLLMCall: @escaping @Sendable () async -> Void,
        afterLLMCall: @escaping @Sendable () async -> Void
    ) {
        self.beforeLLMCall = beforeLLMCall
        self.afterLLMCall = afterLLMCall
    }
}

/// Canonical LLM-backed window context summarizer with semantic change-gated LRU caching.
/// Replaces static keyword/stop-word heuristics for Whisper `<|startofprev|>` initial context.
public actor WindowContextSummarizer {
    private struct CacheEntry {
        var normalizedRaw: String
        var fingerprint: String
        var glossaryHash: String
        var summary: WindowContextSummaryOutput
        var createdAt: Date
        var lastAccessedAt: Date
    }

    private let backend: any StochasticModelBackend
    private let ocrContextProvider: CachedWindowOCRContextProvider?
    private let contracts: any PromptContractProviding
    private let similarityThreshold: Double
    private let cacheTTLSeconds: TimeInterval
    private let maxCachedWindows: Int
    private let llmTimeoutSeconds: TimeInterval
    private let executionHooks: WindowContextLLMExecutionHooks?
    private let nowProvider: @Sendable () -> Date
    private var maxRawCharacters: Int

    private var cache: [String: CacheEntry] = [:]
    private var inFlightTasks: [String: Task<WindowContextResolution, Never>] = [:]
    private var cacheHits: Int = 0
    private var llmCalls: Int = 0
    private var llmFailures: Int = 0

    public init(
        backend: any StochasticModelBackend,
        ocrContextProvider: CachedWindowOCRContextProvider? = nil,
        contracts: any PromptContractProviding = CanonicalPromptContractRegistry.shared,
        similarityThreshold: Double = 0.85,
        cacheTTLSeconds: TimeInterval = 120.0,
        maxCachedWindows: Int = 16,
        llmTimeoutSeconds: TimeInterval = 6.0,
        maxRawCharacters: Int = WindowContextBudget.defaultMaxCharacters,
        executionHooks: WindowContextLLMExecutionHooks? = nil,
        nowProvider: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.backend = backend
        self.ocrContextProvider = ocrContextProvider
        self.contracts = contracts
        self.similarityThreshold = max(0.0, min(1.0, similarityThreshold))
        self.cacheTTLSeconds = max(0.0, cacheTTLSeconds)
        self.maxCachedWindows = max(1, maxCachedWindows)
        self.llmTimeoutSeconds = max(0.05, llmTimeoutSeconds)
        self.maxRawCharacters = WindowContextBudget.clamp(maxRawCharacters)
        self.executionHooks = executionHooks
        self.nowProvider = nowProvider
    }

    public func currentMaxRawCharacters() -> Int {
        maxRawCharacters
    }

    public func setMaxRawCharacters(_ newValue: Int) {
        let clamped = WindowContextBudget.clamp(newValue)
        guard clamped != maxRawCharacters else { return }
        maxRawCharacters = clamped
        cache.removeAll()
    }

    public func shutdown() async {
        await backend.shutdown()
    }

    public nonisolated func terminateImmediately() {
        backend.terminateImmediately()
    }

    public func activeChildProcessIDs() async -> [Int32] {
        await backend.activeChildProcessIDs()
    }

    public func summarizeIfNeeded(
        workspace: WorkspaceSnapshot,
        userGlossary: [String] = [],
        forceRefresh: Bool = false
    ) async -> WindowContextResolution {
        let focusKey = Self.resolveFocusKey(for: workspace)
        let activeMaxChars = maxRawCharacters
        var rawInput = WindowContextRawInput.collectRawInput(
            from: workspace,
            userGlossary: userGlossary,
            maxRawCharacters: activeMaxChars
        )

        let rawWordCount = rawInput.rawWindowText.split(whereSeparator: \.isWhitespace).count
        var ocrMs = 0.0
        if rawWordCount < 20, let ocrProvider = ocrContextProvider {
            let tOcr0 = CFAbsoluteTimeGetCurrent()
            let ocrText = await ocrProvider.resolveOCRContextIfNeeded(
                windowID: workspace.cursor.windowID,
                windowBounds: workspace.cursor.windowBounds,
                cursorBounds: workspace.cursor.elementBounds,
                focusSessionKey: focusKey,
                existingContextText: rawInput.rawWindowText,
                maxCharacters: activeMaxChars
            )
            ocrMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tOcr0) * 1000.0)
            if !ocrText.isEmpty {
                rawInput = WindowContextRawInput.collectRawInput(
                    from: workspace,
                    ocrText: ocrText,
                    userGlossary: userGlossary,
                    maxRawCharacters: activeMaxChars
                )
            }
        }

        return await summarizeRawInput(
            rawInput,
            focusSessionKey: focusKey,
            forceRefresh: forceRefresh,
            ocrMs: ocrMs
        )
    }

    public func summarizeRawInput(
        _ rawInput: WindowContextRawInput,
        focusSessionKey: String,
        forceRefresh: Bool = false
    ) async -> WindowContextResolution {
        await summarizeRawInput(rawInput, focusSessionKey: focusSessionKey, forceRefresh: forceRefresh, ocrMs: 0.0)
    }

    private func summarizeRawInput(
        _ rawInput: WindowContextRawInput,
        focusSessionKey: String,
        forceRefresh: Bool,
        ocrMs: Double
    ) async -> WindowContextResolution {
        let clock = ContinuousClock()
        let start = clock.now
        let now = nowProvider()

        let normalizedRaw = WindowContextChangeDetector.normalizeForDiff(rawInput.rawWindowText)
        let normalizedGlossary = rawInput.userGlossary
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !normalizedRaw.isEmpty || !normalizedGlossary.isEmpty else {
            return WindowContextResolution(
                summary: .empty,
                source: .emptyInput,
                focusSessionKey: focusSessionKey,
                latencyMs: Self.elapsedMs(since: start, clock: clock)
            )
        }

        let fingerprint = WindowContextChangeDetector.contentFingerprint(normalizedRaw)
        let glossaryHash = PromptContract.fnv1a64Hex(normalizedGlossary.map { $0.lowercased() }.sorted().joined(separator: "|"))

        if !forceRefresh, var entry = cache[focusSessionKey] {
            let fresh = now.timeIntervalSince(entry.createdAt) < cacheTTLSeconds
            let sameGlossary = (entry.glossaryHash == glossaryHash)
            let unchanged = !WindowContextChangeDetector.hasMeaningfulChange(
                previousNormalized: entry.normalizedRaw,
                newNormalized: normalizedRaw,
                similarityThreshold: similarityThreshold
            )
            if fresh && sameGlossary && unchanged {
                entry.lastAccessedAt = now
                cache[focusSessionKey] = entry
                cacheHits += 1
                let hitMs = Self.elapsedMs(since: start, clock: clock)
                SkydivePerformanceLogger.shared.recordContextSummary(
                    ContextSummaryPerfPayload(
                        appName: rawInput.appName,
                        source: WindowContextResolutionSource.cacheHit.rawValue,
                        rawChars: rawInput.rawWindowText.count,
                        totalMs: hitMs + ocrMs,
                        ocrMs: ocrMs,
                        llmMs: 0.0,
                        mutexOverheadMs: 0.0
                    )
                )
                return WindowContextResolution(
                    summary: entry.summary,
                    source: .cacheHit,
                    focusSessionKey: focusSessionKey,
                    latencyMs: hitMs
                )
            }
        }

        let inFlightKey = "\(focusSessionKey)|\(fingerprint)|\(glossaryHash)"
        if let existingTask = inFlightTasks[inFlightKey] {
            return await existingTask.value
        }

        let priorCached = cache[focusSessionKey]?.summary
        let backend = self.backend
        let contract = contracts.windowContextSummaryContract
        let userPrompt = contracts.formatWindowContextSummaryUserPrompt(
            appName: rawInput.appName,
            windowTitle: rawInput.windowTitle,
            rawWindowText: rawInput.rawWindowText,
            userGlossary: normalizedGlossary,
            maxRawCharacters: maxRawCharacters
        )
        let timeoutSeconds = self.llmTimeoutSeconds
        let hooks = self.executionHooks
        llmCalls += 1

        let task = Task<(resolution: WindowContextResolution, llmMs: Double, mutexMs: Double), Never> {
            let request = StochasticGenerationRequest(
                systemInstructions: contract.systemInstructions,
                userPrompt: userPrompt,
                temperature: 0.1,
                maxTokens: 256
            )
            var mutexOverheadMs = 0.0
            if let hooks {
                let tBefore = CFAbsoluteTimeGetCurrent()
                await hooks.beforeLLMCall()
                mutexOverheadMs += max(0.0, (CFAbsoluteTimeGetCurrent() - tBefore) * 1000.0)
            }
            let tLLM0 = CFAbsoluteTimeGetCurrent()
            do {
                let rawOutput = try await ExecutionDeadline.run(
                    timeoutSeconds: timeoutSeconds,
                    operationName: "WindowContextSummarizer"
                ) {
                    try await backend.generateStructured(WindowContextSummaryOutput.self, request: request)
                }
                let llmMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tLLM0) * 1000.0)
                let sanitized = Self.sanitize(rawOutput)
                if let hooks {
                    let tAfter = CFAbsoluteTimeGetCurrent()
                    await hooks.afterLLMCall()
                    mutexOverheadMs += max(0.0, (CFAbsoluteTimeGetCurrent() - tAfter) * 1000.0)
                }
                return (
                    WindowContextResolution(
                        summary: sanitized,
                        source: .llmGenerated,
                        focusSessionKey: focusSessionKey,
                        latencyMs: Self.elapsedMs(since: start, clock: clock)
                    ),
                    llmMs,
                    mutexOverheadMs
                )
            } catch {
                let llmMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tLLM0) * 1000.0)
                if let hooks {
                    let tAfter = CFAbsoluteTimeGetCurrent()
                    await hooks.afterLLMCall()
                    mutexOverheadMs += max(0.0, (CFAbsoluteTimeGetCurrent() - tAfter) * 1000.0)
                }
                if let fallback = priorCached {
                    return (
                        WindowContextResolution(
                            summary: fallback,
                            source: .fallbackCached,
                            focusSessionKey: focusSessionKey,
                            latencyMs: Self.elapsedMs(since: start, clock: clock)
                        ),
                        llmMs,
                        mutexOverheadMs
                    )
                }
                return (
                    WindowContextResolution(
                        summary: .empty,
                        source: .llmFailed,
                        focusSessionKey: focusSessionKey,
                        latencyMs: Self.elapsedMs(since: start, clock: clock)
                    ),
                    llmMs,
                    mutexOverheadMs
                )
            }
        }

        let wrappedTask = Task<WindowContextResolution, Never> {
            await task.value.resolution
        }
        inFlightTasks[inFlightKey] = wrappedTask
        let outcome = await task.value
        let resolution = outcome.resolution
        inFlightTasks.removeValue(forKey: inFlightKey)

        SkydivePerformanceLogger.shared.recordContextSummary(
            ContextSummaryPerfPayload(
                appName: rawInput.appName,
                source: resolution.source.rawValue,
                rawChars: rawInput.rawWindowText.count,
                totalMs: resolution.latencyMs + ocrMs,
                ocrMs: ocrMs,
                llmMs: outcome.llmMs,
                mutexOverheadMs: outcome.mutexMs
            )
        )

        switch resolution.source {
        case .llmGenerated:
            storeCacheEntry(
                for: focusSessionKey,
                entry: CacheEntry(
                    normalizedRaw: normalizedRaw,
                    fingerprint: fingerprint,
                    glossaryHash: glossaryHash,
                    summary: resolution.summary,
                    createdAt: nowProvider(),
                    lastAccessedAt: nowProvider()
                )
            )
        case .fallbackCached, .llmFailed:
            llmFailures += 1
        case .cacheHit, .emptyInput:
            break
        }

        return resolution
    }

    public func cachedSummary(for focusSessionKey: String) -> WindowContextSummaryOutput? {
        guard var entry = cache[focusSessionKey] else { return nil }
        let now = nowProvider()
        guard now.timeIntervalSince(entry.createdAt) < cacheTTLSeconds else {
            return nil
        }
        entry.lastAccessedAt = now
        cache[focusSessionKey] = entry
        return entry.summary
    }

    public func invalidate(focusSessionKey: String? = nil) {
        if let key = focusSessionKey {
            cache.removeValue(forKey: key)
        } else {
            cache.removeAll()
        }
    }

    public func metrics() -> WindowContextCacheMetrics {
        WindowContextCacheMetrics(
            cacheHits: cacheHits,
            llmCalls: llmCalls,
            llmFailures: llmFailures,
            cachedWindowCount: cache.count
        )
    }

    public static func sanitize(_ output: WindowContextSummaryOutput) -> WindowContextSummaryOutput {
        var prose = output.asrInitialContext
            .replacingOccurrences(of: "`", with: "")
            .replacingOccurrences(of: "**", with: "")
            .replacingOccurrences(of: "*", with: "")
            .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)

        if prose.count > 320 {
            let prefix = prose.prefix(320)
            if let lastSpace = prefix.lastIndex(of: " "), prefix.distance(from: lastSpace, to: prefix.endIndex) < 48 {
                prose = String(prefix[..<lastSpace]).trimmingCharacters(in: .whitespacesAndNewlines)
            } else {
                prose = String(prefix).trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }

        var cleanTerms: [String] = []
        var seen = Set<String>()
        for raw in output.keyTerms {
            let trimmed = raw
                .replacingOccurrences(of: "`", with: "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard trimmed.count >= 2, trimmed.count <= 64 else { continue }
            if seen.insert(trimmed.lowercased()).inserted {
                cleanTerms.append(trimmed)
                if cleanTerms.count >= 16 { break }
            }
        }

        let topic = output.topicSummary
            .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return WindowContextSummaryOutput(
            asrInitialContext: prose,
            keyTerms: cleanTerms,
            topicSummary: String(topic.prefix(160))
        )
    }

    private func storeCacheEntry(for key: String, entry: CacheEntry) {
        cache[key] = entry
        while cache.count > maxCachedWindows {
            if let lruKey = cache.min(by: { $0.value.lastAccessedAt < $1.value.lastAccessedAt })?.key {
                cache.removeValue(forKey: lruKey)
            } else {
                break
            }
        }
    }

    private static func resolveFocusKey(for workspace: WorkspaceSnapshot) -> String {
        let key = workspace.cursor.focusIdentity.sessionKey.trimmingCharacters(in: .whitespacesAndNewlines)
        if !key.isEmpty { return key }
        return "\(workspace.cursor.appName)|\(workspace.cursor.windowTitle)"
    }

    private static func elapsedMs(since start: ContinuousClock.Instant, clock: ContinuousClock) -> Double {
        let d = clock.now - start
        return Double(d.components.seconds) * 1000.0 + Double(d.components.attoseconds) / 1e15
    }
}
