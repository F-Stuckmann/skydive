import Foundation

/// How a user or agent triggered flagging of an interaction for triage/fine-tuning.
public enum FlagTriggerSource: String, Codable, Sendable, Equatable {
    case menuBarButton = "menu_bar_button"
    case hudButton = "hud_button"
    case globalHotkey = "global_hotkey"
    case voiceCommand = "voice_command"
    case cli = "cli"
    case automaticLeakDetector = "automatic_leak_detector"
}

/// Primary reason an interaction was flagged.
public enum FlagReason: String, Codable, Sendable, Equatable {
    case badTranscription = "bad_transcription"
    case contextLeak = "context_leak"
    case generalBug = "general_bug"
}

/// Recorded single step inside `SkydiveControlFSM.reduce`.
public struct FSMTransitionRecord: Codable, Sendable, Equatable {
    public let timestamp: Date
    public let eventDescription: String
    public let fromPhase: SkydiveControlPhase
    public let toPhase: SkydiveControlPhase
    public let effectsSummary: [String]

    public init(
        timestamp: Date = Date(),
        eventDescription: String,
        fromPhase: SkydiveControlPhase,
        toPhase: SkydiveControlPhase,
        effectsSummary: [String]
    ) {
        self.timestamp = timestamp
        self.eventDescription = eventDescription
        self.fromPhase = fromPhase
        self.toPhase = toPhase
        self.effectsSummary = effectsSummary
    }
}

/// Per-stage wall-clock latency breakdown recorded on every interaction.
public struct InteractionLatencyBreakdown: Codable, Sendable, Equatable {
    public var refineMs: Double
    public var routeMs: Double
    public var actuatorMs: Double
    public var totalMs: Double

    public init(refineMs: Double = 0, routeMs: Double = 0, actuatorMs: Double = 0, totalMs: Double = 0) {
        self.refineMs = refineMs
        self.routeMs = routeMs
        self.actuatorMs = actuatorMs
        self.totalMs = totalMs
    }
}

/// Editable ground-truth block stored inside `flagged/<id>/interaction.json` so an agent
/// or developer can fill in the expected output and promote straight to Benchmarks + Fine-Tuning.
public struct InteractionExpectedCorrection: Codable, Sendable, Equatable {
    public var expectedTranscript: String?
    public var expectedCleanedSpeech: String?
    public var expectedAction: IntentActionKind?
    public var expectedWindowID: Int?
    public var expectedTabIndex: Int?
    public var expectedConversationID: String?
    public var expectedReadingSource: ReadingSourceKind?
    public var expectedSpokenText: String?
    public var agentNotes: String?

    public init(
        expectedTranscript: String? = nil,
        expectedCleanedSpeech: String? = nil,
        expectedAction: IntentActionKind? = nil,
        expectedWindowID: Int? = nil,
        expectedTabIndex: Int? = nil,
        expectedConversationID: String? = nil,
        expectedReadingSource: ReadingSourceKind? = nil,
        expectedSpokenText: String? = nil,
        agentNotes: String? = nil
    ) {
        self.expectedTranscript = expectedTranscript
        self.expectedCleanedSpeech = expectedCleanedSpeech
        self.expectedAction = expectedAction
        self.expectedWindowID = expectedWindowID
        self.expectedTabIndex = expectedTabIndex
        self.expectedConversationID = expectedConversationID
        self.expectedReadingSource = expectedReadingSource
        self.expectedSpokenText = expectedSpokenText
        self.agentNotes = agentNotes
    }
}

/// Metadata attached when an interaction is flagged via Menu Bar, HUD button, `⌥⇧F`, voice `"flag that"`, or CLI.
public struct InteractionFlagInfo: Codable, Sendable, Equatable {
    public let flaggedAt: Date
    public let source: FlagTriggerSource
    public var reason: FlagReason?
    public var userNote: String?
    public var suspectedModalities: [FineTuneModality]
    public var detectedAnomalies: [String]
    public var evalDatasetPath: String?
    public var evalDatasetCaseID: String?

    public init(
        flaggedAt: Date = Date(),
        source: FlagTriggerSource,
        reason: FlagReason? = nil,
        userNote: String? = nil,
        suspectedModalities: [FineTuneModality] = [],
        detectedAnomalies: [String] = [],
        evalDatasetPath: String? = nil,
        evalDatasetCaseID: String? = nil
    ) {
        self.flaggedAt = flaggedAt
        self.source = source
        self.reason = reason
        self.userNote = userNote
        self.suspectedModalities = suspectedModalities
        self.detectedAnomalies = detectedAnomalies
        self.evalDatasetPath = evalDatasetPath
        self.evalDatasetCaseID = evalDatasetCaseID
    }
}

/// Complete structured telemetry record written for every Skydive interaction turn.
public struct InteractionTraceRecord: Codable, Sendable, Equatable, Identifiable {
    public var id: String { interactionID }

    public let interactionID: String
    public let timestamp: Date
    public let mode: InteractionMode
    public let activeLLMBackend: String
    public let activeSTTBackend: String
    public let fsmTransitions: [FSMTransitionRecord]
    public let workspace: WorkspaceSnapshot
    public let rawTranscript: String
    public let refinedSpeech: RefinedSpeechResult?
    public let routedAction: RoutedSkydiveAction?
    public let readingSynthesis: ReadingSynthesisOutput?
    public let actuatorSummary: String
    public let errorMessage: String?
    public let latenciesMs: InteractionLatencyBreakdown
    public var audioWAVPath: String?
    public var rawMicAudioWAVPath: String?
    public var systemOutputAudioWAVPath: String?
    public var audioCaptureDiagnostics: CapturedAudioDiagnostics?
    public var windowPNGPath: String?
    public var flag: InteractionFlagInfo?
    public var expectedCorrection: InteractionExpectedCorrection?
    public var promptContractVersion: String?
    public var harnessSpans: [HarnessStepSpan]?

    public init(
        interactionID: String,
        timestamp: Date = Date(),
        mode: InteractionMode,
        activeLLMBackend: String,
        activeSTTBackend: String,
        fsmTransitions: [FSMTransitionRecord] = [],
        workspace: WorkspaceSnapshot = WorkspaceSnapshot(),
        rawTranscript: String = "",
        refinedSpeech: RefinedSpeechResult? = nil,
        routedAction: RoutedSkydiveAction? = nil,
        readingSynthesis: ReadingSynthesisOutput? = nil,
        actuatorSummary: String = "",
        errorMessage: String? = nil,
        latenciesMs: InteractionLatencyBreakdown = InteractionLatencyBreakdown(),
        audioWAVPath: String? = nil,
        rawMicAudioWAVPath: String? = nil,
        systemOutputAudioWAVPath: String? = nil,
        audioCaptureDiagnostics: CapturedAudioDiagnostics? = nil,
        windowPNGPath: String? = nil,
        flag: InteractionFlagInfo? = nil,
        expectedCorrection: InteractionExpectedCorrection? = nil,
        promptContractVersion: String? = CanonicalPromptContractRegistry.canonicalVersion,
        harnessSpans: [HarnessStepSpan]? = nil
    ) {
        self.interactionID = interactionID
        self.timestamp = timestamp
        self.mode = mode
        self.activeLLMBackend = activeLLMBackend
        self.activeSTTBackend = activeSTTBackend
        self.fsmTransitions = fsmTransitions
        self.workspace = workspace
        self.rawTranscript = rawTranscript
        self.refinedSpeech = refinedSpeech
        self.routedAction = routedAction
        self.readingSynthesis = readingSynthesis
        self.actuatorSummary = actuatorSummary
        self.errorMessage = errorMessage
        self.latenciesMs = latenciesMs
        self.audioWAVPath = audioWAVPath
        self.rawMicAudioWAVPath = rawMicAudioWAVPath
        self.systemOutputAudioWAVPath = systemOutputAudioWAVPath
        self.audioCaptureDiagnostics = audioCaptureDiagnostics
        self.windowPNGPath = windowPNGPath
        self.flag = flag
        self.expectedCorrection = expectedCorrection
        self.promptContractVersion = promptContractVersion
        self.harnessSpans = harnessSpans
    }

    public var isFlagged: Bool { flag != nil }
}

/// Self-contained Agent Triage Bundle created whenever an interaction is flagged.
public struct FlaggedInteractionBundle: Codable, Sendable, Equatable {
    public let interactionID: String
    public let bundleDirectoryPath: String
    public let agentViewMarkdownPath: String
    public let interactionJSONPath: String
    public let pinnedAudioPath: String?
    public let pinnedRawMicAudioPath: String?
    public let pinnedSystemOutputAudioPath: String?
    public let audioCaptureDiagnostics: CapturedAudioDiagnostics?
    public let pinnedImagePath: String?
    public let detectedAnomalies: [String]
    public let suspectedModalities: [FineTuneModality]
    public let rawTranscript: String
    public let expectedTranscript: String?
    public let audioDurationSeconds: Double?
    public let evalDatasetPath: String?
    public let evalDatasetAudioPath: String?
    public let evalDatasetCaseID: String?
    public let evalDatasetTotalCases: Int?

    public init(
        interactionID: String,
        bundleDirectoryPath: String,
        agentViewMarkdownPath: String,
        interactionJSONPath: String,
        pinnedAudioPath: String?,
        pinnedRawMicAudioPath: String? = nil,
        pinnedSystemOutputAudioPath: String? = nil,
        audioCaptureDiagnostics: CapturedAudioDiagnostics? = nil,
        pinnedImagePath: String?,
        detectedAnomalies: [String],
        suspectedModalities: [FineTuneModality],
        rawTranscript: String = "",
        expectedTranscript: String? = nil,
        audioDurationSeconds: Double? = nil,
        evalDatasetPath: String? = nil,
        evalDatasetAudioPath: String? = nil,
        evalDatasetCaseID: String? = nil,
        evalDatasetTotalCases: Int? = nil
    ) {
        self.interactionID = interactionID
        self.bundleDirectoryPath = bundleDirectoryPath
        self.agentViewMarkdownPath = agentViewMarkdownPath
        self.interactionJSONPath = interactionJSONPath
        self.pinnedAudioPath = pinnedAudioPath
        self.pinnedRawMicAudioPath = pinnedRawMicAudioPath
        self.pinnedSystemOutputAudioPath = pinnedSystemOutputAudioPath
        self.audioCaptureDiagnostics = audioCaptureDiagnostics
        self.pinnedImagePath = pinnedImagePath
        self.detectedAnomalies = detectedAnomalies
        self.suspectedModalities = suspectedModalities
        self.rawTranscript = rawTranscript
        self.expectedTranscript = expectedTranscript
        self.audioDurationSeconds = audioDurationSeconds
        self.evalDatasetPath = evalDatasetPath
        self.evalDatasetAudioPath = evalDatasetAudioPath
        self.evalDatasetCaseID = evalDatasetCaseID
        self.evalDatasetTotalCases = evalDatasetTotalCases
    }

    public var shortID: String {
        String(interactionID.suffix(6))
    }

    public var addedToEvalDataset: Bool {
        evalDatasetPath != nil
    }
}

/// Result returned by `InteractionFlightRecorder.purgeExpiredUnflaggedData(now:)`.
public struct UnflaggedPurgeResult: Sendable, Equatable {
    public let purgedInteractionIDs: [String]
    public let remainingStagedCount: Int
    public let nextExpirationDate: Date?

    public init(
        purgedInteractionIDs: [String],
        remainingStagedCount: Int,
        nextExpirationDate: Date?
    ) {
        self.purgedInteractionIDs = purgedInteractionIDs
        self.remainingStagedCount = remainingStagedCount
        self.nextExpirationDate = nextExpirationDate
    }
}

/// Recent interaction paired with its current retention deadline (nil while paused during active dictation
/// or when time-based expiry is disabled).
public struct GraceWindowInteractionEntry: Sendable, Equatable {
    public let record: InteractionTraceRecord
    public let expiresAt: Date?

    public init(record: InteractionTraceRecord, expiresAt: Date?) {
        self.record = record
        self.expiresAt = expiresAt
    }
}

/// Always-on flight recorder managing:
/// - Ephemeral unflagged interaction staging (`artifacts/<id>/ephemeral_record.json` + `utterance.wav` + `window.png`)
///   with automatic time-based expiration (default: 2-minute grace period, paused while dictating and reset when
///   dictation is disabled) so unflagged audio & transcripts are completely purged after the grace window.
/// - Permanent Agent Triage Bundles (`flagged/<id>/AGENT_VIEW.md` + `interaction.json` + pinned audio/screenshot)
///   and persistent flagged history in `interactions.jsonl` whenever an interaction is flagged.
public actor InteractionFlightRecorder {
    private struct EphemeralStagedInteraction: Codable, Sendable {
        var record: InteractionTraceRecord
        var graceAnchorAt: Date
        var isRetentionPaused: Bool
        var expiresAt: Date?
    }

    private struct RecentFlaggedGraceEntry: Sendable {
        var record: InteractionTraceRecord
        var graceAnchorAt: Date
        var isRetentionPaused: Bool
        var expiresAt: Date?
    }

    public static let defaultUnflaggedRetentionSeconds: TimeInterval = 120.0
    private static let ephemeralRecordFileName = "ephemeral_record.json"

    public nonisolated let rootDirectory: URL
    public let maxUnflaggedArtifacts: Int
    public let unflaggedRetentionSeconds: TimeInterval?

    private let nowProvider: @Sendable () -> Date
    private var recentFSMTransitions: [FSMTransitionRecord] = []
    private var lastRecordedInteraction: InteractionTraceRecord?
    private var stagedInteractions: [String: EphemeralStagedInteraction] = [:]
    private var stagedOrder: [String] = []
    private var recentFlaggedInGraceWindow: [String: RecentFlaggedGraceEntry] = [:]
    private var recentFlaggedOrder: [String] = []
    private var isDictationSessionActive: Bool = false
    private var hasLoadedStagedFromDisk: Bool = false

    public init(
        rootDirectory: URL? = nil,
        maxUnflaggedArtifacts: Int = 25,
        unflaggedRetentionSeconds: TimeInterval? = InteractionFlightRecorder.resolveDefaultRetentionSeconds(),
        nowProvider: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.rootDirectory = rootDirectory ?? Self.defaultRootDirectory()
        self.maxUnflaggedArtifacts = max(1, maxUnflaggedArtifacts)
        if let rawRetention = unflaggedRetentionSeconds {
            self.unflaggedRetentionSeconds = rawRetention.isFinite ? max(0.0, rawRetention) : Self.defaultUnflaggedRetentionSeconds
        } else {
            self.unflaggedRetentionSeconds = nil
        }
        self.nowProvider = nowProvider
    }

    public static func resolveDefaultRetentionSeconds(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> TimeInterval? {
        guard let raw = environment["SKYDIVE_UNFLAGGED_RETENTION_SECONDS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
              !raw.isEmpty
        else {
            return defaultUnflaggedRetentionSeconds
        }
        let lower = raw.lowercased()
        if lower == "none" || lower == "infinite" || lower == "off" || lower == "disabled" {
            return nil
        }
        if let parsed = Double(raw), parsed.isFinite, parsed >= 0 {
            return parsed
        }
        return defaultUnflaggedRetentionSeconds
    }

    public static func defaultRootDirectory(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        if let raw = environment["SKYDIVE_LOG_DIR"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !raw.isEmpty
        {
            return URL(fileURLWithPath: raw)
        }
        let homeLogs = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".skydive/logs")
        do {
            try FileManager.default.createDirectory(at: homeLogs, withIntermediateDirectories: true)
            return homeLogs
        } catch {
            // Inside sandboxed environments where ~/.skydive is read-only, fall back cleanly to /tmp/skydive-logs.
            return FileManager.default.temporaryDirectory.appendingPathComponent("skydive-logs")
        }
    }

    public nonisolated var interactionsLogURL: URL {
        rootDirectory.appendingPathComponent("interactions.jsonl")
    }

    public nonisolated var artifactsDirectoryURL: URL {
        rootDirectory.appendingPathComponent("artifacts")
    }

    public nonisolated var flaggedDirectoryURL: URL {
        rootDirectory.appendingPathComponent("flagged")
    }

    public func recordFSMTransition(_ transition: FSMTransitionRecord) {
        recentFSMTransitions.append(transition)
        if recentFSMTransitions.count > 40 {
            recentFSMTransitions.removeFirst(recentFSMTransitions.count - 40)
        }
    }

    /// Updates whether a live dictation session is currently active (Option 3A):
    /// - While `active == true`: pauses expiration on all currently unexpired staged interactions so
    ///   utterances never expire mid-session.
    /// - When `active == false`: anchors all live staged interactions to `now` so the user always gets
    ///   a full retention grace window (default 2 minutes) after disabling dictation.
    /// Returns the next scheduled expiration date (or `nil` while paused / when nothing is staged).
    @discardableResult
    public func setDictationSessionActive(_ active: Bool) -> Date? {
        let now = nowProvider()
        // Always purge anything that ALREADY expired before changing session state so stale data
        // from earlier sessions is never resurrected.
        _ = purgeExpiredUnflaggedData(now: now)

        isDictationSessionActive = active
        if active {
            for id in stagedOrder {
                guard var entry = stagedInteractions[id] else { continue }
                entry.isRetentionPaused = true
                entry.expiresAt = nil
                stagedInteractions[id] = entry
                writeEphemeralRecord(entry)
            }
            for id in recentFlaggedOrder {
                guard var entry = recentFlaggedInGraceWindow[id] else { continue }
                entry.isRetentionPaused = true
                entry.expiresAt = nil
                recentFlaggedInGraceWindow[id] = entry
            }
            return nil
        } else {
            let newExpiry = unflaggedRetentionSeconds.map { now.addingTimeInterval($0) }
            for id in stagedOrder {
                guard var entry = stagedInteractions[id] else { continue }
                entry.graceAnchorAt = now
                entry.isRetentionPaused = false
                entry.expiresAt = newExpiry
                stagedInteractions[id] = entry
                writeEphemeralRecord(entry)
            }
            for id in recentFlaggedOrder {
                guard var entry = recentFlaggedInGraceWindow[id] else { continue }
                entry.graceAnchorAt = now
                entry.isRetentionPaused = false
                entry.expiresAt = newExpiry
                recentFlaggedInGraceWindow[id] = entry
            }
            return nextUnflaggedExpirationDate()
        }
    }

    /// Purges all expired unflagged audio/image artifacts and ephemeral transcripts from memory and disk.
    /// Flagged bundles (`flagged/<id>/`) and flagged rows in `interactions.jsonl` are never deleted.
    @discardableResult
    public func purgeExpiredUnflaggedData(now explicitNow: Date? = nil) -> UnflaggedPurgeResult {
        let now = explicitNow ?? nowProvider()
        loadStagedFromDiskIfNeeded(now: now)

        var purgedIDs: [String] = []
        var keptOrder: [String] = []

        for id in stagedOrder {
            guard let entry = stagedInteractions[id] else { continue }
            if shouldExpire(isPaused: entry.isRetentionPaused, expiresAt: entry.expiresAt, now: now) {
                stagedInteractions.removeValue(forKey: id)
                removeArtifactDirectory(interactionID: id)
                purgedIDs.append(id)
                if lastRecordedInteraction?.interactionID == id {
                    lastRecordedInteraction = nil
                }
            } else {
                keptOrder.append(id)
            }
        }
        stagedOrder = keptOrder

        var keptFlaggedOrder: [String] = []
        for id in recentFlaggedOrder {
            guard let entry = recentFlaggedInGraceWindow[id] else { continue }
            if shouldExpire(isPaused: entry.isRetentionPaused, expiresAt: entry.expiresAt, now: now) {
                recentFlaggedInGraceWindow.removeValue(forKey: id)
                if lastRecordedInteraction?.interactionID == id {
                    lastRecordedInteraction = nil
                }
            } else {
                keptFlaggedOrder.append(id)
            }
        }
        recentFlaggedOrder = keptFlaggedOrder

        if lastRecordedInteraction == nil, let latestID = latestGraceWindowInteractionIDLocked() {
            lastRecordedInteraction = stagedInteractions[latestID]?.record
                ?? recentFlaggedInGraceWindow[latestID]?.record
        }

        return UnflaggedPurgeResult(
            purgedInteractionIDs: purgedIDs,
            remainingStagedCount: stagedInteractions.count,
            nextExpirationDate: nextUnflaggedExpirationDateLocked()
        )
    }

    public func nextUnflaggedExpirationDate() -> Date? {
        let now = nowProvider()
        loadStagedFromDiskIfNeeded(now: now)
        return nextUnflaggedExpirationDateLocked()
    }

    public func latestFlaggableInteractionID() -> String? {
        _ = purgeExpiredUnflaggedData()
        return latestGraceWindowInteractionIDLocked()
    }

    public func hasFlaggableRecentInteraction() -> Bool {
        latestFlaggableInteractionID() != nil
    }

    /// Returns recent interactions still inside the active retention grace window (newest first),
    /// including unflagged staged turns and turns flagged during this active window.
    public func listRecentGraceWindowInteractions(limit: Int = 6) -> [GraceWindowInteractionEntry] {
        _ = purgeExpiredUnflaggedData()
        var entries: [GraceWindowInteractionEntry] = []
        var seen: Set<String> = []

        for id in recentFlaggedOrder.reversed() {
            guard let item = recentFlaggedInGraceWindow[id], !seen.contains(id) else { continue }
            seen.insert(id)
            entries.append(GraceWindowInteractionEntry(record: item.record, expiresAt: item.expiresAt))
        }
        for id in stagedOrder.reversed() {
            guard let item = stagedInteractions[id], !seen.contains(id) else { continue }
            seen.insert(id)
            entries.append(GraceWindowInteractionEntry(record: item.record, expiresAt: item.expiresAt))
        }

        entries.sort { lhs, rhs in
            if lhs.record.timestamp != rhs.record.timestamp {
                return lhs.record.timestamp > rhs.record.timestamp
            }
            return lhs.record.interactionID > rhs.record.interactionID
        }
        return Array(entries.prefix(max(1, limit)))
    }

    @discardableResult
    public func recordInteraction(
        mode: InteractionMode,
        activeLLMBackend: String,
        activeSTTBackend: String,
        workspace: WorkspaceSnapshot,
        rawTranscript: String,
        refinedSpeech: RefinedSpeechResult?,
        routedAction: RoutedSkydiveAction?,
        readingSynthesis: ReadingSynthesisOutput?,
        actuatorSummary: String,
        errorMessage: String?,
        latenciesMs: InteractionLatencyBreakdown,
        audioWAVData: Data? = nil,
        rawMicWAVData: Data? = nil,
        systemOutputWAVData: Data? = nil,
        audioCaptureDiagnostics: CapturedAudioDiagnostics? = nil,
        windowPNGData: Data? = nil,
        harnessSpans: [HarnessStepSpan] = []
    ) -> InteractionTraceRecord {
        let now = nowProvider()
        _ = purgeExpiredUnflaggedData(now: now)

        let interactionID = Self.generateInteractionID(date: now)
        let transitions = recentFSMTransitions
        recentFSMTransitions.removeAll(keepingCapacity: true)

        var savedAudioPath: String?
        var savedRawMicAudioPath: String?
        var savedSystemOutputAudioPath: String?
        var savedImagePath: String?

        let artDir = artifactsDirectoryURL.appendingPathComponent(interactionID)
        try? FileManager.default.createDirectory(at: artDir, withIntermediateDirectories: true)
        if let audioWAVData, !audioWAVData.isEmpty {
            let wavURL = artDir.appendingPathComponent("utterance.wav")
            if (try? audioWAVData.write(to: wavURL)) != nil {
                savedAudioPath = wavURL.path
            }
        }
        if let rawMicWAVData, !rawMicWAVData.isEmpty {
            let rawURL = artDir.appendingPathComponent("raw_mic.wav")
            if (try? rawMicWAVData.write(to: rawURL)) != nil {
                savedRawMicAudioPath = rawURL.path
            }
        }
        if let systemOutputWAVData, !systemOutputWAVData.isEmpty {
            let sysURL = artDir.appendingPathComponent("system_output.wav")
            if (try? systemOutputWAVData.write(to: sysURL)) != nil {
                savedSystemOutputAudioPath = sysURL.path
            }
        }
        if let windowPNGData, !windowPNGData.isEmpty {
            let pngURL = artDir.appendingPathComponent("window.png")
            if (try? windowPNGData.write(to: pngURL)) != nil {
                savedImagePath = pngURL.path
            }
        }

        let record = InteractionTraceRecord(
            interactionID: interactionID,
            timestamp: now,
            mode: mode,
            activeLLMBackend: activeLLMBackend,
            activeSTTBackend: activeSTTBackend,
            fsmTransitions: transitions,
            workspace: workspace,
            rawTranscript: rawTranscript,
            refinedSpeech: refinedSpeech,
            routedAction: routedAction,
            readingSynthesis: readingSynthesis,
            actuatorSummary: actuatorSummary,
            errorMessage: errorMessage,
            latenciesMs: latenciesMs,
            audioWAVPath: savedAudioPath,
            rawMicAudioWAVPath: savedRawMicAudioPath,
            systemOutputAudioWAVPath: savedSystemOutputAudioPath,
            audioCaptureDiagnostics: audioCaptureDiagnostics,
            windowPNGPath: savedImagePath,
            promptContractVersion: CanonicalPromptContractRegistry.canonicalVersion,
            harnessSpans: harnessSpans.isEmpty ? nil : harnessSpans
        )

        let expiresAt: Date? = isDictationSessionActive
            ? nil
            : unflaggedRetentionSeconds.map { now.addingTimeInterval($0) }
        let staged = EphemeralStagedInteraction(
            record: record,
            graceAnchorAt: now,
            isRetentionPaused: isDictationSessionActive,
            expiresAt: expiresAt
        )
        stagedInteractions[interactionID] = staged
        stagedOrder.removeAll { $0 == interactionID }
        stagedOrder.append(interactionID)
        writeEphemeralRecord(staged)

        lastRecordedInteraction = record
        pruneOldUnflaggedArtifacts()
        return record
    }

    /// Flags the most recent interaction (or creates a live cold-start diagnostic snapshot when
    /// `allowColdStartFallback` is enabled) and writes a permanent Agent Triage Bundle into `flagged/<id>/`.
    /// When `autoAddToBenchmarksDirectory` is provided, automatically appends/updates the flagged bad
    /// transcription in `<benchmarksDir>/transcription_eval.jsonl` and copies its pinned WAV audio for future evals.
    public func flagLatestInteraction(
        source: FlagTriggerSource,
        note: String? = nil,
        reason: FlagReason = .generalBug,
        expectedTranscript: String? = nil,
        fallbackState: SkydiveStateSnapshot? = nil,
        fallbackScreenshot: ImageAttachmentPayload? = nil,
        autoAddToBenchmarksDirectory: URL? = nil,
        allowColdStartFallback: Bool? = nil
    ) throws -> FlaggedInteractionBundle {
        let resolvedColdStart = allowColdStartFallback ?? (fallbackState != nil)
        return try flagInteraction(
            id: nil,
            source: source,
            reason: reason,
            note: note,
            expectedTranscript: expectedTranscript,
            fallbackState: fallbackState,
            fallbackScreenshot: fallbackScreenshot,
            autoAddToBenchmarksDirectory: autoAddToBenchmarksDirectory,
            allowColdStartFallback: resolvedColdStart
        )
    }

    /// Flags a specific interaction by `id` (or the latest unexpired interaction when `id == nil`), writes the permanent
    /// Agent Triage Bundle, and optionally auto-promotes it into the transcription eval dataset.
    /// When `id == nil` and `allowColdStartFallback == false`, throws `PromotionError.noEligibleInteraction`
    /// if no interaction remains within the retention grace period.
    public func flagInteraction(
        id: String?,
        source: FlagTriggerSource,
        reason: FlagReason = .badTranscription,
        note: String? = nil,
        expectedTranscript: String? = nil,
        fallbackState: SkydiveStateSnapshot? = nil,
        fallbackScreenshot: ImageAttachmentPayload? = nil,
        autoAddToBenchmarksDirectory: URL? = nil,
        allowColdStartFallback: Bool = false
    ) throws -> FlaggedInteractionBundle {
        let now = nowProvider()
        _ = purgeExpiredUnflaggedData(now: now)

        var target: InteractionTraceRecord
        if let requestedID = id?.trimmingCharacters(in: .whitespacesAndNewlines), !requestedID.isEmpty {
            if let existing = loadInteractionLocked(idOrLatest: requestedID)?.record {
                target = existing
            } else {
                throw PromotionError.interactionNotFound(requestedID)
            }
        } else if let latestID = latestGraceWindowInteractionIDLocked(),
                  let existing = loadInteractionLocked(idOrLatest: latestID)?.record
        {
            target = existing
        } else if allowColdStartFallback {
            // Explicit cold-start diagnostic snapshot (e.g. CLI `--cold-start` or explicit diagnostic capture).
            let generatedID = Self.generateInteractionID(date: now)
            let transitions = recentFSMTransitions
            recentFSMTransitions.removeAll(keepingCapacity: true)
            target = InteractionTraceRecord(
                interactionID: generatedID,
                timestamp: now,
                mode: fallbackState?.mode ?? .guidedHotkey,
                activeLLMBackend: fallbackState?.activeBackendName ?? "Unknown",
                activeSTTBackend: fallbackState?.activeSpeechBackendName ?? "Unknown",
                fsmTransitions: transitions,
                workspace: fallbackState?.workspace ?? WorkspaceSnapshot(),
                rawTranscript: fallbackState?.lastRawTranscript ?? "",
                actuatorSummary: "Cold-start diagnostic snapshot (no prior voice interaction recorded)",
                errorMessage: fallbackState?.lastError
            )
        } else {
            throw PromotionError.noEligibleInteraction
        }

        return try persistFlaggedBundle(
            for: target,
            source: source,
            reason: reason,
            note: note,
            expectedTranscript: expectedTranscript,
            fallbackScreenshot: fallbackScreenshot,
            autoAddToBenchmarksDirectory: autoAddToBenchmarksDirectory,
            now: now
        )
    }

    /// Updates the ground-truth `expectedTranscript` for an existing (or newly flagged) interaction
    /// and syncs it into both `flagged/<id>/interaction.json` and `Benchmarks/transcription_eval.jsonl`.
    public func updateExpectedTranscript(
        interactionID: String,
        expectedTranscript: String,
        benchmarksDirectory: URL? = nil
    ) throws -> FlaggedInteractionBundle {
        let now = nowProvider()
        _ = purgeExpiredUnflaggedData(now: now)
        guard let loaded = loadInteractionLocked(idOrLatest: interactionID) else {
            throw PromotionError.interactionNotFound(interactionID)
        }
        let existingFlag = loaded.record.flag
        return try persistFlaggedBundle(
            for: loaded.record,
            source: existingFlag?.source ?? .menuBarButton,
            reason: existingFlag?.reason ?? .badTranscription,
            note: existingFlag?.userNote,
            expectedTranscript: expectedTranscript,
            fallbackScreenshot: nil,
            autoAddToBenchmarksDirectory: benchmarksDirectory,
            now: now
        )
    }

    private func persistFlaggedBundle(
        for initialRecord: InteractionTraceRecord,
        source: FlagTriggerSource,
        reason: FlagReason,
        note: String?,
        expectedTranscript: String?,
        fallbackScreenshot: ImageAttachmentPayload?,
        autoAddToBenchmarksDirectory: URL?,
        now: Date
    ) throws -> FlaggedInteractionBundle {
        var target = initialRecord
        let previousStaged = stagedInteractions[target.interactionID]
        let previousRecentFlagged = recentFlaggedInGraceWindow[target.interactionID]

        let bundleDir = flaggedDirectoryURL.appendingPathComponent(target.interactionID)
        try FileManager.default.createDirectory(at: bundleDir, withIntermediateDirectories: true)

        // Permanently pin WAV audio & window PNG into the flagged bundle directory.
        var pinnedAudioPath: String?
        if let srcAudio = target.audioWAVPath, FileManager.default.fileExists(atPath: srcAudio) {
            let destAudio = bundleDir.appendingPathComponent("utterance.wav")
            if srcAudio != destAudio.path && !FileManager.default.fileExists(atPath: destAudio.path) {
                try? FileManager.default.copyItem(atPath: srcAudio, toPath: destAudio.path)
            }
            pinnedAudioPath = destAudio.path
            target.audioWAVPath = destAudio.path
        }

        var pinnedRawMicAudioPath: String?
        if let srcRawMic = target.rawMicAudioWAVPath, FileManager.default.fileExists(atPath: srcRawMic) {
            let destRawMic = bundleDir.appendingPathComponent("raw_mic.wav")
            if srcRawMic != destRawMic.path && !FileManager.default.fileExists(atPath: destRawMic.path) {
                try? FileManager.default.copyItem(atPath: srcRawMic, toPath: destRawMic.path)
            }
            pinnedRawMicAudioPath = destRawMic.path
            target.rawMicAudioWAVPath = destRawMic.path
        }

        var pinnedSystemOutputAudioPath: String?
        if let srcSys = target.systemOutputAudioWAVPath, FileManager.default.fileExists(atPath: srcSys) {
            let destSys = bundleDir.appendingPathComponent("system_output.wav")
            if srcSys != destSys.path && !FileManager.default.fileExists(atPath: destSys.path) {
                try? FileManager.default.copyItem(atPath: srcSys, toPath: destSys.path)
            }
            pinnedSystemOutputAudioPath = destSys.path
            target.systemOutputAudioWAVPath = destSys.path
        }

        var pinnedImagePath: String?
        if let srcImg = target.windowPNGPath, FileManager.default.fileExists(atPath: srcImg) {
            let destImg = bundleDir.appendingPathComponent("window.png")
            if srcImg != destImg.path && !FileManager.default.fileExists(atPath: destImg.path) {
                try? FileManager.default.copyItem(atPath: srcImg, toPath: destImg.path)
            }
            pinnedImagePath = destImg.path
            target.windowPNGPath = destImg.path
        } else if let screenshot = fallbackScreenshot, !screenshot.pngData.isEmpty {
            let destImg = bundleDir.appendingPathComponent("window.png")
            try screenshot.pngData.write(to: destImg)
            pinnedImagePath = destImg.path
            target.windowPNGPath = destImg.path
        }

        let trimmedNote = note?.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalizedNote = (trimmedNote?.isEmpty == false) ? trimmedNote : target.flag?.userNote
        let trimmedExpected = expectedTranscript?.trimmingCharacters(in: .whitespacesAndNewlines)

        var correction = target.expectedCorrection ?? InteractionExpectedCorrection()
        if let trimmedExpected, !trimmedExpected.isEmpty {
            correction.expectedTranscript = trimmedExpected
        }
        target.expectedCorrection = correction

        let diagnosis = LogAnomalyAnalyzer.analyze(target, flagReason: reason)
        let flaggedTimestamp = target.flag?.flaggedAt ?? now
        target.flag = InteractionFlagInfo(
            flaggedAt: flaggedTimestamp,
            source: source,
            reason: reason,
            userNote: normalizedNote,
            suspectedModalities: diagnosis.suspectedModalities,
            detectedAnomalies: diagnosis.anomalies,
            evalDatasetPath: target.flag?.evalDatasetPath,
            evalDatasetCaseID: target.flag?.evalDatasetCaseID
        )

        var promotionResult: TranscriptionDatasetPromotionResult?
        if let benchmarksDir = autoAddToBenchmarksDirectory {
            let promoted = try FlaggedLogPromoter.promoteBadTranscriptionRecord(
                target,
                overrideExpectedText: correction.expectedTranscript,
                benchmarksDirectory: benchmarksDir,
                allowPendingGroundTruth: true
            )
            promotionResult = promoted
            target.flag?.evalDatasetPath = promoted.benchmarkFileURL.path
            target.flag?.evalDatasetCaseID = promoted.caseID
        }

        var audioDuration: Double? = promotionResult?.audioDurationSeconds
        if audioDuration == nil,
           let audioPath = pinnedAudioPath,
           let wavData = try? Data(contentsOf: URL(fileURLWithPath: audioPath))
        {
            audioDuration = PCM16WAVEncoder.wavDurationSeconds(data: wavData)
        }

        // Write pretty-printed interaction.json
        let jsonURL = bundleDir.appendingPathComponent("interaction.json")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        try encoder.encode(target).write(to: jsonURL)

        // Write Agent-friendly AGENT_VIEW.md dossier
        let mdURL = bundleDir.appendingPathComponent("AGENT_VIEW.md")
        let markdown = Self.renderAgentViewMarkdown(for: target, bundleDir: bundleDir)
        try markdown.write(to: mdURL, atomically: true, encoding: .utf8)

        // Now that the bundle is permanently pinned in `flagged/<id>/`, remove any ephemeral copy in `artifacts/<id>/`.
        stagedInteractions.removeValue(forKey: target.interactionID)
        stagedOrder.removeAll { $0 == target.interactionID }
        removeArtifactDirectory(interactionID: target.interactionID)

        if source != .automaticLeakDetector {
            let inheritedAnchor = previousStaged?.graceAnchorAt ?? previousRecentFlagged?.graceAnchorAt ?? now
            let inheritedPaused = isDictationSessionActive
            let inheritedExpiry: Date?
            if inheritedPaused {
                inheritedExpiry = nil
            } else if let prevExp = previousStaged?.expiresAt ?? previousRecentFlagged?.expiresAt {
                inheritedExpiry = prevExp
            } else {
                inheritedExpiry = unflaggedRetentionSeconds.map { now.addingTimeInterval($0) }
            }
            recentFlaggedInGraceWindow[target.interactionID] = RecentFlaggedGraceEntry(
                record: target,
                graceAnchorAt: inheritedAnchor,
                isRetentionPaused: inheritedPaused,
                expiresAt: inheritedExpiry
            )
            recentFlaggedOrder.removeAll { $0 == target.interactionID }
            recentFlaggedOrder.append(target.interactionID)
        }

        if lastRecordedInteraction == nil || lastRecordedInteraction?.interactionID == target.interactionID {
            lastRecordedInteraction = target
        }
        upsertRecordInJSONL(target)

        return FlaggedInteractionBundle(
            interactionID: target.interactionID,
            bundleDirectoryPath: bundleDir.path,
            agentViewMarkdownPath: mdURL.path,
            interactionJSONPath: jsonURL.path,
            pinnedAudioPath: pinnedAudioPath,
            pinnedRawMicAudioPath: pinnedRawMicAudioPath,
            pinnedSystemOutputAudioPath: pinnedSystemOutputAudioPath,
            audioCaptureDiagnostics: target.audioCaptureDiagnostics,
            pinnedImagePath: pinnedImagePath,
            detectedAnomalies: diagnosis.anomalies,
            suspectedModalities: diagnosis.suspectedModalities,
            rawTranscript: target.rawTranscript,
            expectedTranscript: target.expectedCorrection?.expectedTranscript,
            audioDurationSeconds: audioDuration,
            evalDatasetPath: promotionResult?.benchmarkFileURL.path ?? target.flag?.evalDatasetPath,
            evalDatasetAudioPath: promotionResult?.copiedAudioURL?.path,
            evalDatasetCaseID: promotionResult?.caseID ?? target.flag?.evalDatasetCaseID,
            evalDatasetTotalCases: promotionResult?.totalCases
        )
    }

    public func listInteractions(flaggedOnly: Bool = false, limit: Int = 30) -> [InteractionTraceRecord] {
        _ = purgeExpiredUnflaggedData()
        return listInteractionsLocked(flaggedOnly: flaggedOnly, limit: limit)
    }

    public func loadInteraction(idOrLatest: String) -> (record: InteractionTraceRecord, agentViewMarkdown: String)? {
        _ = purgeExpiredUnflaggedData()
        return loadInteractionLocked(idOrLatest: idOrLatest)
    }

    private func listInteractionsLocked(flaggedOnly: Bool, limit: Int) -> [InteractionTraceRecord] {
        var byID: [String: InteractionTraceRecord] = [:]
        var orderedIDs: [String] = []

        // 1. Load persistent records from interactions.jsonl (flagged records are permanent).
        for rec in readPersistentJSONLRecords() {
            if flaggedOnly && !rec.isFlagged { continue }
            if byID[rec.interactionID] == nil {
                orderedIDs.append(rec.interactionID)
            }
            byID[rec.interactionID] = rec
        }

        // 2. Merge live unexpired ephemeral staged records when not filtering to flaggedOnly.
        if !flaggedOnly {
            for id in stagedOrder {
                guard let staged = stagedInteractions[id] else { continue }
                if byID[id] == nil {
                    orderedIDs.append(id)
                    byID[id] = staged.record
                }
            }
        }

        var all = orderedIDs.compactMap { byID[$0] }
        if flaggedOnly {
            all = all.filter(\.isFlagged)
        }
        all.sort { lhs, rhs in
            if lhs.timestamp != rhs.timestamp {
                return lhs.timestamp > rhs.timestamp
            }
            return lhs.interactionID > rhs.interactionID
        }
        return Array(all.prefix(max(1, limit)))
    }

    private func loadInteractionLocked(idOrLatest: String) -> (record: InteractionTraceRecord, agentViewMarkdown: String)? {
        let targetRecord: InteractionTraceRecord?
        let lower = idOrLatest.lowercased()
        if lower == "latest" || lower == "latest-flagged" {
            targetRecord = listInteractionsLocked(flaggedOnly: true, limit: 1).first
                ?? listInteractionsLocked(flaggedOnly: false, limit: 1).first
        } else {
            // Check flagged/<id>/interaction.json first so manual agent edits to expectedCorrection are picked up!
            let flaggedJSON = flaggedDirectoryURL.appendingPathComponent(idOrLatest).appendingPathComponent("interaction.json")
            let decoder = JSONDecoder()
            decoder.dateDecodingStrategy = .iso8601
            if let data = try? Data(contentsOf: flaggedJSON),
               let decoded = try? decoder.decode(InteractionTraceRecord.self, from: data)
            {
                targetRecord = decoded
            } else if let staged = stagedInteractions[idOrLatest] {
                targetRecord = staged.record
            } else {
                targetRecord = listInteractionsLocked(flaggedOnly: false, limit: 500).first(where: { $0.interactionID == idOrLatest })
            }
        }

        guard let record = targetRecord else { return nil }
        let bundleDir = flaggedDirectoryURL.appendingPathComponent(record.interactionID)
        let mdURL = bundleDir.appendingPathComponent("AGENT_VIEW.md")
        if let existingMD = try? String(contentsOf: mdURL, encoding: .utf8) {
            return (record, existingMD)
        }
        return (record, Self.renderAgentViewMarkdown(for: record, bundleDir: bundleDir))
    }

    // MARK: - Agent View Markdown Renderer

    public static func renderAgentViewMarkdown(for record: InteractionTraceRecord, bundleDir: URL) -> String {
        let iso = ISO8601DateFormatter().string(from: record.timestamp)
        let modalitiesStr = (record.flag?.suspectedModalities ?? []).map(\.rawValue).joined(separator: ", ")
        let anomaliesList = (record.flag?.detectedAnomalies ?? []).map { "- `\($0)`" }.joined(separator: "\n")

        let fsmRows: String
        if record.fsmTransitions.isEmpty {
            fsmRows = "| _(none recorded)_ | — | — | — |"
        } else {
            fsmRows = record.fsmTransitions.map { t in
                "| `\(t.eventDescription)` | `\(t.fromPhase)` | `\(t.toPhase)` | \(t.effectsSummary.joined(separator: ", ")) |"
            }.joined(separator: "\n")
        }

        let decisionSummary: String
        if let routed = record.routedAction {
            decisionSummary = """
            - **Action**: `\(routed.decision.action.rawValue)` (offlineFallback: `\(routed.usedOfflineFallback)`)
            - **Effective Submit**: `\(routed.safety.effectiveSubmit)` (blockedDestructive: `\(routed.safety.blockedDestructiveCommand)`)
            - **Target Window / Tab**: `\(routed.decision.targetWindowID.map(String.init) ?? "nil")` / `\(routed.decision.targetTabIndex.map(String.init) ?? "nil")`
            - **Target Antigravity Session**: `\(routed.decision.targetConversationID ?? "nil")` (`\(routed.decision.sessionOperation?.rawValue ?? "nil")`)
            - **Reading Source**: `\(routed.decision.readingSource?.rawValue ?? "nil")`
            - **Overlay Message**: \(routed.decision.overlayMessage)
            - **Reasoning**: \(routed.decision.reasoningSummary)
            """
        } else {
            decisionSummary = "- _(no routed decision recorded)_"
        }

        let primaryModality = record.flag?.suspectedModalities.first?.rawValue ?? "llm_control"

        return """
        # Skydive Agent Triage View — `\(record.interactionID)`

        ## Summary
        - **Timestamp**: `\(iso)`
        - **Mode**: `\(record.mode.rawValue)` (\(record.mode.displayName))
        - **Flag Source**: `\(record.flag?.source.rawValue ?? "unflagged")` | **Flag Reason**: `\(record.flag?.reason?.rawValue ?? "none")`
        - **Eval Dataset**: `\(record.flag?.evalDatasetPath ?? "not yet promoted")` (`\(record.flag?.evalDatasetCaseID ?? "n/a")`)
        - **Expected Transcript**: \(record.expectedCorrection?.expectedTranscript ?? "_pending ground truth_")
        - **User Note**: \(record.flag?.userNote ?? "_none_")
        - **LLM Backend**: `\(record.activeLLMBackend)` | **STT Backend**: `\(record.activeSTTBackend)`
        - **Prompt Contract**: `\(record.promptContractVersion ?? CanonicalPromptContractRegistry.canonicalVersion)` | **Harness Spans**: `\(record.harnessSpans?.count ?? 0)` (repairs: `\((record.harnessSpans ?? []).filter(\.repairTriggered).count)`)
        - **Latencies (ms)**: refine=`\(String(format: "%.1f", record.latenciesMs.refineMs))`, route=`\(String(format: "%.1f", record.latenciesMs.routeMs))`, actuator=`\(String(format: "%.1f", record.latenciesMs.actuatorMs))`, total=`\(String(format: "%.1f", record.latenciesMs.totalMs))`
        - **Actuator Outcome**: \(record.actuatorSummary.isEmpty ? "_none_" : record.actuatorSummary)
        - **Error**: \(record.errorMessage ?? "_none_")

        ## Automatic Anomaly & Modality Triage
        - **Suspected Modalities**: `\(modalitiesStr.isEmpty ? "none" : modalitiesStr)`
        \(anomaliesList.isEmpty ? "- _No automatic anomalies detected; inspect user note & diff below._" : anomaliesList)

        ## Speech & LLM Control Pipeline
        - **Raw STT Transcript**: `\(record.rawTranscript)`
        - **Refined Speech**: `\(record.refinedSpeech?.cleanedText ?? "")` (meaningful: `\(record.refinedSpeech?.isMeaningfulSpeech ?? false)`, fillersRemoved: `\(record.refinedSpeech?.removedFillersCount ?? 0)`, offlineFallback: `\(record.refinedSpeech?.usedOfflineFallback ?? false)`)
        \(decisionSummary)

        ## FSM State Transition Trace
        | Event | From Phase | To Phase | Effects |
        | --- | --- | --- | --- |
        \(fsmRows)

        ## Cursor, Terminal & Antigravity Snapshot
        - **Cursor App**: `\(record.workspace.cursor.appName)` (`\(record.workspace.cursor.bundleIdentifier)`) | role=`\(record.workspace.cursor.elementRole)` | terminalOrAgent=`\(record.workspace.cursor.isTerminalOrAgentPrompt)`
        - **Window Title**: `\(record.workspace.cursor.windowTitle)`
        - **Open Terminal Tabs**: \(record.workspace.terminalTabs.count)
        - **Antigravity Sessions**: \(record.workspace.antigravitySessions.count)

        ## Pinned Multimodal Artifacts
        - **Interaction JSON**: `\(bundleDir.appendingPathComponent("interaction.json").path)`
        - **Audio WAV (16 kHz, STT Input)**: `\(record.audioWAVPath ?? "not captured")`
        - **Raw Mic WAV (pre-isolation)**: `\(record.rawMicAudioWAVPath ?? "not captured")`
        - **System Speaker WAV (aligned reference)**: `\(record.systemOutputAudioWAVPath ?? "not captured")`
        - **Audio Diagnostics**: `mode=\(record.audioCaptureDiagnostics?.audioProcessingMode ?? "raw")`, `output=\(record.audioCaptureDiagnostics?.outputDeviceName ?? "unknown") (\(record.audioCaptureDiagnostics?.outputTransport ?? "unknown"))`, `sysPeak=\(record.audioCaptureDiagnostics?.systemOutputPeakDBFS.map { String(format: "%.1fdBFS", $0) } ?? "n/a")`, `offset=\(record.audioCaptureDiagnostics?.systemOutputAlignmentOffsetMs.map { String(format: "%+.1fms", $0) } ?? "n/a")`
        - **Window PNG**: `\(record.windowPNGPath ?? "not captured")`

        ## Agent Reproduce & Promote Commands
        ```bash
        # 1. Inspect or edit ground truth in interaction.json, then promote to Benchmarks/*.jsonl:
        skydive logs promote \(record.interactionID) --modality \(primaryModality) --benchmarks-dir Benchmarks

        # 2. Re-export all 5 small-footprint fine-tuning datasets & re-run eval:
        skydive export-finetune --modality all --output-dir ./finetune-data
        skydive eval --suite all --benchmarks-dir Benchmarks
        ```
        """
    }

    // MARK: - Persistence & Ephemeral Retention Helpers

    private func shouldExpire(isPaused: Bool, expiresAt: Date?, now: Date) -> Bool {
        guard !isPaused, let expiresAt else { return false }
        return now >= expiresAt
    }

    private func nextUnflaggedExpirationDateLocked() -> Date? {
        guard !isDictationSessionActive, unflaggedRetentionSeconds != nil else { return nil }
        var earliest: Date?
        for entry in stagedInteractions.values where !entry.isRetentionPaused {
            if let exp = entry.expiresAt {
                if let current = earliest {
                    if exp < current { earliest = exp }
                } else {
                    earliest = exp
                }
            }
        }
        for entry in recentFlaggedInGraceWindow.values where !entry.isRetentionPaused {
            if let exp = entry.expiresAt {
                if let current = earliest {
                    if exp < current { earliest = exp }
                } else {
                    earliest = exp
                }
            }
        }
        return earliest
    }

    private func latestGraceWindowInteractionIDLocked() -> String? {
        var bestID: String?
        var bestTimestamp: Date = .distantPast

        for id in stagedOrder {
            guard let item = stagedInteractions[id] else { continue }
            if bestID == nil || item.record.timestamp >= bestTimestamp {
                bestID = id
                bestTimestamp = item.record.timestamp
            }
        }
        for id in recentFlaggedOrder {
            guard let item = recentFlaggedInGraceWindow[id] else { continue }
            if bestID == nil || item.record.timestamp > bestTimestamp {
                bestID = id
                bestTimestamp = item.record.timestamp
            }
        }
        return bestID
    }

    private func loadStagedFromDiskIfNeeded(now: Date) {
        guard !hasLoadedStagedFromDisk else { return }
        hasLoadedStagedFromDisk = true

        compactLegacyUnflaggedJSONL(now: now)

        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: artifactsDirectoryURL,
            includingPropertiesForKeys: [.contentModificationDateKey, .creationDateKey, .isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return
        }

        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        var loaded: [EphemeralStagedInteraction] = []

        for dirURL in entries {
            let recordURL = dirURL.appendingPathComponent(Self.ephemeralRecordFileName)
            if let data = try? Data(contentsOf: recordURL),
               var decoded = try? decoder.decode(EphemeralStagedInteraction.self, from: data)
            {
                // If a previous process exited/crashed while dictation was active, resume expiration from its anchor.
                if decoded.isRetentionPaused && !isDictationSessionActive {
                    decoded.isRetentionPaused = false
                    if let ttl = unflaggedRetentionSeconds {
                        decoded.expiresAt = decoded.graceAnchorAt.addingTimeInterval(ttl)
                    }
                }
                if shouldExpire(isPaused: decoded.isRetentionPaused, expiresAt: decoded.expiresAt, now: now) {
                    try? FileManager.default.removeItem(at: dirURL)
                } else {
                    loaded.append(decoded)
                }
            } else if let ttl = unflaggedRetentionSeconds {
                // Legacy or orphaned artifact directory without an ephemeral_record.json envelope.
                let fallbackDate = Self.parseTimestampFromInteractionID(dirURL.lastPathComponent)
                    ?? (try? dirURL.resourceValues(forKeys: [.contentModificationDateKey, .creationDateKey]))
                        .flatMap { $0.contentModificationDate ?? $0.creationDate }
                    ?? .distantPast
                if now >= fallbackDate.addingTimeInterval(ttl) {
                    try? FileManager.default.removeItem(at: dirURL)
                }
            }
        }

        loaded.sort { lhs, rhs in
            if lhs.record.timestamp != rhs.record.timestamp {
                return lhs.record.timestamp < rhs.record.timestamp
            }
            return lhs.record.interactionID < rhs.record.interactionID
        }

        for item in loaded {
            let id = item.record.interactionID
            if stagedInteractions[id] == nil {
                stagedInteractions[id] = item
                stagedOrder.append(id)
            }
        }
    }

    private func writeEphemeralRecord(_ entry: EphemeralStagedInteraction) {
        let artDir = artifactsDirectoryURL.appendingPathComponent(entry.record.interactionID)
        try? FileManager.default.createDirectory(at: artDir, withIntermediateDirectories: true)
        let recordURL = artDir.appendingPathComponent(Self.ephemeralRecordFileName)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        if let data = try? encoder.encode(entry) {
            try? data.write(to: recordURL, options: .atomic)
        }
    }

    private func removeArtifactDirectory(interactionID: String) {
        let artDir = artifactsDirectoryURL.appendingPathComponent(interactionID)
        if FileManager.default.fileExists(atPath: artDir.path) {
            try? FileManager.default.removeItem(at: artDir)
        }
    }

    private func readPersistentJSONLRecords() -> [InteractionTraceRecord] {
        guard let content = try? String(contentsOf: interactionsLogURL, encoding: .utf8), !content.isEmpty else {
            return []
        }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601

        var orderedIDs: [String] = []
        var byID: [String: InteractionTraceRecord] = [:]
        for line in content.split(whereSeparator: \.isNewline) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard trimmed.hasPrefix("{"), let data = trimmed.data(using: .utf8),
                  let rec = try? decoder.decode(InteractionTraceRecord.self, from: data)
            else {
                continue
            }
            if byID[rec.interactionID] == nil {
                orderedIDs.append(rec.interactionID)
            }
            byID[rec.interactionID] = rec
        }
        return orderedIDs.compactMap { byID[$0] }
    }

    /// Removes expired legacy unflagged records from `interactions.jsonl` (from older versions before
    /// ephemeral staging) while preserving every flagged record permanently.
    private func compactLegacyUnflaggedJSONL(now: Date) {
        guard let ttl = unflaggedRetentionSeconds else { return }
        let existing = readPersistentJSONLRecords()
        guard !existing.isEmpty else { return }

        var kept: [InteractionTraceRecord] = []
        var droppedAny = false
        for rec in existing {
            if rec.isFlagged {
                kept.append(rec)
            } else if now >= rec.timestamp.addingTimeInterval(ttl) {
                droppedAny = true
                removeArtifactDirectory(interactionID: rec.interactionID)
            } else {
                // Still within the grace window: migrate into ephemeral staging and omit from persistent JSONL.
                droppedAny = true
                if stagedInteractions[rec.interactionID] == nil {
                    let staged = EphemeralStagedInteraction(
                        record: rec,
                        graceAnchorAt: rec.timestamp,
                        isRetentionPaused: isDictationSessionActive,
                        expiresAt: isDictationSessionActive ? nil : rec.timestamp.addingTimeInterval(ttl)
                    )
                    stagedInteractions[rec.interactionID] = staged
                    stagedOrder.append(rec.interactionID)
                    writeEphemeralRecord(staged)
                }
            }
        }
        guard droppedAny else { return }

        if kept.isEmpty {
            try? FileManager.default.removeItem(at: interactionsLogURL)
            return
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        var out = Data()
        for rec in kept {
            if let data = try? encoder.encode(rec) {
                out.append(data)
                out.append(0x0A)
            }
        }
        try? out.write(to: interactionsLogURL, options: .atomic)
    }

    private func appendRecordToJSONL(_ record: InteractionTraceRecord) {
        try? FileManager.default.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        guard let data = try? encoder.encode(record) else { return }
        var line = data
        line.append(0x0A)

        if FileManager.default.fileExists(atPath: interactionsLogURL.path),
           let handle = try? FileHandle(forWritingTo: interactionsLogURL)
        {
            defer { try? handle.close() }
            _ = try? handle.seekToEnd()
            try? handle.write(contentsOf: line)
        } else {
            try? line.write(to: interactionsLogURL)
        }
    }

    private func upsertRecordInJSONL(_ record: InteractionTraceRecord) {
        // Append updated revision; `readPersistentJSONLRecords` deduplicates by interactionID keeping latest revision.
        appendRecordToJSONL(record)
    }

    private func pruneOldUnflaggedArtifacts() {
        if stagedOrder.count > maxUnflaggedArtifacts {
            let overflow = stagedOrder.count - maxUnflaggedArtifacts
            let evicted = Array(stagedOrder.prefix(overflow))
            stagedOrder.removeFirst(overflow)
            for id in evicted {
                stagedInteractions.removeValue(forKey: id)
                removeArtifactDirectory(interactionID: id)
                if lastRecordedInteraction?.interactionID == id {
                    lastRecordedInteraction = nil
                }
            }
        }

        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: artifactsDirectoryURL,
            includingPropertiesForKeys: [.creationDateKey],
            options: [.skipsHiddenFiles]
        ) else {
            return
        }
        guard entries.count > maxUnflaggedArtifacts else { return }
        let sorted = entries.sorted { lhs, rhs in
            lhs.lastPathComponent > rhs.lastPathComponent
        }
        for stale in sorted.dropFirst(maxUnflaggedArtifacts) {
            let id = stale.lastPathComponent
            stagedInteractions.removeValue(forKey: id)
            stagedOrder.removeAll { $0 == id }
            try? FileManager.default.removeItem(at: stale)
        }
    }

    private static func parseTimestampFromInteractionID(_ interactionID: String) -> Date? {
        guard interactionID.count >= 16 else { return nil }
        let prefix = String(interactionID.prefix(16))
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyyMMdd'T'HHmmss'Z'"
        return formatter.date(from: prefix)
    }

    public static func generateInteractionID(date: Date = Date()) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyyMMdd'T'HHmmss'Z'"
        let stamp = formatter.string(from: date)
        let suffix = String(UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased().prefix(6))
        return "\(stamp)-\(suffix)"
    }
}
