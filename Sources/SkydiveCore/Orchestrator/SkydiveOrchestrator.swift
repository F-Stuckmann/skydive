import Foundation

/// Lightweight summary of a recorded transcription for quick one-click flagging in the Menu Bar.
public struct RecentTranscriptionSummary: Codable, Sendable, Equatable, Identifiable {
    public let id: String
    public let timestamp: Date
    public let rawTranscript: String
    public let refinedText: String
    public let cursorApp: String
    public let hasAudio: Bool
    public let isFlagged: Bool
    public let addedToEvalDataset: Bool
    public let expectedTranscript: String?
    public let expiresAt: Date?

    public init(
        id: String,
        timestamp: Date,
        rawTranscript: String,
        refinedText: String,
        cursorApp: String,
        hasAudio: Bool,
        isFlagged: Bool,
        addedToEvalDataset: Bool,
        expectedTranscript: String? = nil,
        expiresAt: Date? = nil
    ) {
        self.id = id
        self.timestamp = timestamp
        self.rawTranscript = rawTranscript
        self.refinedText = refinedText
        self.cursorApp = cursorApp
        self.hasAudio = hasAudio
        self.isFlagged = isFlagged
        self.addedToEvalDataset = addedToEvalDataset
        self.expectedTranscript = expectedTranscript
        self.expiresAt = expiresAt
    }

    public init(record: InteractionTraceRecord, expiresAt: Date? = nil) {
        self.id = record.interactionID
        self.timestamp = record.timestamp
        self.rawTranscript = record.rawTranscript
        self.refinedText = record.refinedSpeech?.cleanedText ?? ""
        self.cursorApp = record.workspace.cursor.appName
        self.hasAudio = record.audioWAVPath.map { !$0.isEmpty && FileManager.default.fileExists(atPath: $0) } ?? false
        self.isFlagged = record.isFlagged
        self.addedToEvalDataset = record.flag?.evalDatasetPath != nil
        self.expectedTranscript = record.expectedCorrection?.expectedTranscript
        self.expiresAt = expiresAt
    }

    public init(entry: GraceWindowInteractionEntry) {
        self.init(record: entry.record, expiresAt: entry.expiresAt)
    }

    public var displayText: String {
        let primary = refinedText.trimmingCharacters(in: .whitespacesAndNewlines)
        if !primary.isEmpty { return primary }
        let raw = rawTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
        return raw.isEmpty ? "(empty transcription)" : raw
    }
}

/// Snapshot of Skydive's live state published to the floating HUD, Menu Bar, and CLI.
public struct SkydiveStateSnapshot: Sendable, Equatable {
    public var mode: InteractionMode
    public var deliveryMode: DictationDeliveryMode
    public var speechRefinementEnabled: Bool
    public var fsmPhase: SkydiveControlPhase
    public var isListening: Bool
    public var isSpeaking: Bool
    public var isAutoReadSelectionEnabled: Bool
    public var isProcessing: Bool
    public var activeBackendName: String
    public var activeSpeechBackendName: String
    public var activeSpeechOutputBackendName: String
    public var speechVoice: String
    public var speechSpeed: Float
    public var speechVolume: Float
    public var availableSpeechVoices: [SpeechVoiceOption]
    public var livePartialTranscript: String
    public var lastRawTranscript: String
    public var lastRefinedText: String
    public var lastOverlayMessage: String
    public var lastDecision: SkydiveIntentDecision?
    public var lastSafetyVerdict: CommandSafetyVerdict?
    public var highlightedWindowRect: CodableRect?
    public var highlightedWindowLabel: String?
    public var workspace: WorkspaceSnapshot
    public var lastError: String?
    public var lastInteractionID: String?
    public var lastFlaggedBundle: FlaggedInteractionBundle?
    public var recentTranscriptions: [RecentTranscriptionSummary]
    public var evalDatasetDirectoryPath: String
    public var flaggedDatasetSummary: FlaggedDatasetSummary
    public var unflaggedRetentionExpiresAt: Date?
    public var hasFlaggableRecentTranscription: Bool
    public var customVocabularyTerms: [String]
    public var activeWindowContextSummary: String
    public var windowContextMaxCharacters: Int
    public var whisperGPUAccelerationEnabled: Bool
    public var windowContextLLMEnabled: Bool
    public var captureSystemAudioForFlagging: Bool
    public var musicEchoCancellationEnabled: Bool
    public var musicEchoCancellationAvailable: Bool
    public var duckDuringDictation: Bool
    public var duckDuringReading: Bool
    public var audioDuckLevel: Float
    public var memoryPressureLevel: SkydiveMemoryPressureLevel
    public var memoryUsage: SkydiveMemoryUsageSnapshot?
    public var lastTurnPerfSummary: String?

    public init(
        mode: InteractionMode = .guidedHotkey,
        deliveryMode: DictationDeliveryMode = .agentAndDictation,
        speechRefinementEnabled: Bool = true,
        fsmPhase: SkydiveControlPhase = .idle,
        isListening: Bool = false,
        isSpeaking: Bool = false,
        isAutoReadSelectionEnabled: Bool = false,
        isProcessing: Bool = false,
        activeBackendName: String = "Local Stochastic Engine",
        activeSpeechBackendName: String = "Apple SpeechAnalyzer (ANE · 0% GPU)",
        activeSpeechOutputBackendName: String = "Supertonic 3 Native ANE",
        speechVoice: String = SpeechOutputPreferences.defaultVoice,
        speechSpeed: Float = SpeechOutputPreferences.defaultSpeed,
        speechVolume: Float = SpeechOutputPreferences.defaultVolume,
        availableSpeechVoices: [SpeechVoiceOption] = SpeechVoiceOption.supertonicDefaults,
        livePartialTranscript: String = "",
        lastRawTranscript: String = "",
        lastRefinedText: String = "",
        lastOverlayMessage: String = "Ready",
        lastDecision: SkydiveIntentDecision? = nil,
        lastSafetyVerdict: CommandSafetyVerdict? = nil,
        highlightedWindowRect: CodableRect? = nil,
        highlightedWindowLabel: String? = nil,
        workspace: WorkspaceSnapshot = WorkspaceSnapshot(),
        lastError: String? = nil,
        lastInteractionID: String? = nil,
        lastFlaggedBundle: FlaggedInteractionBundle? = nil,
        recentTranscriptions: [RecentTranscriptionSummary] = [],
        evalDatasetDirectoryPath: String = "",
        flaggedDatasetSummary: FlaggedDatasetSummary = FlaggedDatasetSummary(),
        unflaggedRetentionExpiresAt: Date? = nil,
        hasFlaggableRecentTranscription: Bool = false,
        customVocabularyTerms: [String] = [],
        activeWindowContextSummary: String = "",
        windowContextMaxCharacters: Int = WindowContextBudget.defaultMaxCharacters,
        whisperGPUAccelerationEnabled: Bool = false,
        windowContextLLMEnabled: Bool = true,
        captureSystemAudioForFlagging: Bool = true,
        musicEchoCancellationEnabled: Bool = true,
        musicEchoCancellationAvailable: Bool = false,
        duckDuringDictation: Bool = SystemAudioDuckingPreferences.defaultDuckDuringDictation,
        duckDuringReading: Bool = SystemAudioDuckingPreferences.defaultDuckDuringReading,
        audioDuckLevel: Float = SystemAudioDuckingPreferences.defaultDuckLevel,
        memoryPressureLevel: SkydiveMemoryPressureLevel = .normal,
        memoryUsage: SkydiveMemoryUsageSnapshot? = nil,
        lastTurnPerfSummary: String? = nil
    ) {
        self.mode = mode
        self.deliveryMode = deliveryMode
        self.speechRefinementEnabled = speechRefinementEnabled
        self.fsmPhase = fsmPhase
        self.isListening = isListening
        self.isSpeaking = isSpeaking
        self.isAutoReadSelectionEnabled = isAutoReadSelectionEnabled
        self.isProcessing = isProcessing
        self.activeBackendName = activeBackendName
        self.activeSpeechBackendName = activeSpeechBackendName
        self.activeSpeechOutputBackendName = activeSpeechOutputBackendName
        self.speechVoice = SpeechOutputPreferences.normalizeVoice(speechVoice)
        self.speechSpeed = SpeechOutputPreferences.clampSpeed(speechSpeed)
        self.speechVolume = SpeechOutputPreferences.clampVolume(speechVolume)
        self.availableSpeechVoices = availableSpeechVoices.isEmpty ? SpeechVoiceOption.supertonicDefaults : availableSpeechVoices
        self.livePartialTranscript = livePartialTranscript
        self.lastRawTranscript = lastRawTranscript
        self.lastRefinedText = lastRefinedText
        self.lastOverlayMessage = lastOverlayMessage
        self.lastDecision = lastDecision
        self.lastSafetyVerdict = lastSafetyVerdict
        self.highlightedWindowRect = highlightedWindowRect
        self.highlightedWindowLabel = highlightedWindowLabel
        self.workspace = workspace
        self.lastError = lastError
        self.lastInteractionID = lastInteractionID
        self.lastFlaggedBundle = lastFlaggedBundle
        self.recentTranscriptions = recentTranscriptions
        self.evalDatasetDirectoryPath = evalDatasetDirectoryPath
        self.flaggedDatasetSummary = flaggedDatasetSummary
        self.unflaggedRetentionExpiresAt = unflaggedRetentionExpiresAt
        self.hasFlaggableRecentTranscription = hasFlaggableRecentTranscription
        self.customVocabularyTerms = customVocabularyTerms
        self.activeWindowContextSummary = activeWindowContextSummary
        self.windowContextMaxCharacters = WindowContextBudget.clamp(windowContextMaxCharacters)
        self.whisperGPUAccelerationEnabled = whisperGPUAccelerationEnabled
        self.windowContextLLMEnabled = windowContextLLMEnabled
        self.captureSystemAudioForFlagging = captureSystemAudioForFlagging
        self.musicEchoCancellationEnabled = musicEchoCancellationEnabled
        self.musicEchoCancellationAvailable = musicEchoCancellationAvailable
        self.duckDuringDictation = duckDuringDictation
        self.duckDuringReading = duckDuringReading
        self.audioDuckLevel = SystemAudioDuckingPreferences.clampLevel(audioDuckLevel)
        self.memoryPressureLevel = memoryPressureLevel
        self.memoryUsage = memoryUsage
        self.lastTurnPerfSummary = lastTurnPerfSummary
    }

    /// True whenever Skydive has an active dictation/insertion operation that bare `Escape`
    /// should intercept and abort. Strictly `false` when idle.
    public var hasAbortableVoiceOrInsertion: Bool {
        if isListening || isProcessing { return true }
        switch fsmPhase {
        case .listening, .inferring, .executingActuator, .awaitingDestructiveConfirmation:
            return true
        case .idle, .speaking:
            return false
        }
    }
}

/// Pure helper that inserts a single separating space between consecutive streamed dictation chunks
/// targeting the same cursor window, while avoiding double spaces or spaces before punctuation.
public enum StreamingChunkSpacer {
    private static let noLeadingSpacePunctuation: Set<Character> = [",", ".", "!", "?", ";", ":", ")", "]", "}"]

    public static func formatChunk(_ chunk: String, hasPreviousChunkInSession: Bool) -> String {
        let trimmed = chunk.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        guard hasPreviousChunkInSession, let first = trimmed.first else {
            return trimmed
        }
        if noLeadingSpacePunctuation.contains(first) {
            return trimmed
        }
        return " " + trimmed
    }
}

/// Lock-protected async drain barrier used to serialize disable-dictation flushes,
/// speech-event delivery, and inference completion before resolving `flagLastInteraction`.
private final class AsyncDrainBarrier: @unchecked Sendable {
    private let lock = NSLock()
    private var activeCount: Int = 0
    private var waiters: [CheckedContinuation<Void, Never>] = []

    var isIdle: Bool {
        lock.lock()
        defer { lock.unlock() }
        return activeCount == 0
    }

    func enter() {
        lock.lock()
        activeCount += 1
        lock.unlock()
    }

    func leave() {
        lock.lock()
        activeCount = max(0, activeCount - 1)
        let toResume: [CheckedContinuation<Void, Never>]
        if activeCount == 0 {
            toResume = waiters
            waiters.removeAll(keepingCapacity: false)
        } else {
            toResume = []
        }
        lock.unlock()
        for waiter in toResume {
            waiter.resume()
        }
    }

    func waitUntilIdle() async {
        await withCheckedContinuation { cont in
            lock.lock()
            if activeCount == 0 {
                lock.unlock()
                cont.resume()
            } else {
                waiters.append(cont)
                lock.unlock()
            }
        }
    }
}

/// Thread-safe monotonic voice-epoch and discard-window gate used to drop stale or mid-abort
/// speech events across background STT callbacks and the MainActor speech-event pipeline.
private final class SpeechVoiceEpochGate: @unchecked Sendable {
    private let lock = NSLock()
    private var epoch: UInt64 = 0
    private var activeDiscardToken: UInt64?

    var currentEpoch: UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return epoch
    }

    var isDiscarding: Bool {
        lock.lock()
        defer { lock.unlock() }
        return activeDiscardToken != nil
    }

    func stampEvent() -> (epoch: UInt64, isDiscarding: Bool) {
        lock.lock()
        defer { lock.unlock() }
        return (epoch, activeDiscardToken != nil)
    }

    func beginDiscard() -> UInt64 {
        lock.lock()
        defer { lock.unlock() }
        epoch &+= 1
        activeDiscardToken = epoch
        return epoch
    }

    func endDiscard(token: UInt64) {
        lock.lock()
        defer { lock.unlock() }
        if activeDiscardToken == token {
            activeDiscardToken = nil
        }
    }

    func resetForNewSession() {
        lock.lock()
        defer { lock.unlock() }
        epoch &+= 1
        activeDiscardToken = nil
    }
}

/// Opaque token bridging synchronous Escape-abort invalidation (safe to call inside `CGEventTap`)
/// with async STT buffer disposal and clipboard-restore unwinding.
public struct ImmediateAbortToken: Sendable {
    internal let discardToken: UInt64
    internal let transitionRecord: FSMTransitionRecord?
    internal let cancelledInjectionTask: Task<TextInjectionResult, Error>?
}

/// Opaque token bridging synchronous Reader-Mode stop invalidation (safe to call inside `CGEventTap`)
/// with async speech-output teardown and flight-recorder logging.
public struct ImmediateStopReadingToken: Sendable {
    internal let stopEpoch: UInt64
    internal let transitionRecord: FSMTransitionRecord?
}

/// Canonical effect-interpreting coordinator driven by pure `SkydiveControlFSM`.
/// Unites Mode 1 (Guided Hotkey) & Mode 2 (Live Hands-Free), VAD barge-in interruption,
/// Whisper+AEC speech input, stochastic speech refinement, intent routing, universal cursor
/// injection, terminal navigation, Antigravity session management, and spoken reading.
@MainActor
public final class SkydiveOrchestrator {
    public private(set) var fsmContext: SkydiveFSMContext
    public private(set) var state: SkydiveStateSnapshot {
        didSet {
            if state.isListening != oldValue.isListening {
                audioDuckingCoordinator.setReasonActive(.dictation, active: state.isListening)
            }
            if state.isSpeaking != oldValue.isSpeaking {
                audioDuckingCoordinator.setReasonActive(.reading, active: state.isSpeaking)
            }
            onStateChange?(state)
        }
    }

    public var onStateChange: (@MainActor (SkydiveStateSnapshot) -> Void)?
    public var onWindowHighlight: (@MainActor (CodableRect, String) -> Void)?

    private var backend: any StochasticModelBackend
    private var executionHarness: any ExecutionHarnessProtocol
    private var directDictationHarness: any ExecutionHarnessProtocol
    private let integrityGate: any ActuatorIntegrityChecking
    private var reader: StochasticContentReader
    private var speechInput: any SpeechInputBackend
    private var speechOutput: any SpeechOutputBackend
    private let audioDuckingCoordinator: SystemAudioDuckingCoordinator
    private let selectedTextCapture: any SelectedTextCaptureProvider
    private let cursorInspector: any CursorInspector
    private let textInjector: any TextInjector
    private let terminalProvider: any TerminalSurfaceProvider
    private let antigravityClient: any AntigravitySessionClient
    private let screenCapture: (any ScreenCaptureProvider)?
    private let guiPerception: any GUIPerceptionProvider
    private let guiActuator: any GUIActuator
    private let focusObserver: (any WorkspaceFocusObserver)?
    private let selectionObserver: (any SelectionChangeObserver)?
    private let ignoredFocusBundleIDs: Set<String>
    private let focusChangeDebounceNanoseconds: UInt64
    public let flightRecorder: InteractionFlightRecorder
    public let benchmarksDirectory: URL
    public let datasetCurator: FlaggedDatasetCurator
    public let vocabularyStore: CustomVocabularyStore
    private var streamedCursorSessionKey: String?
    private var injectedCountInCurrentSession: Int = 0
    private var lastTurnInjectionMethod: TextInjectionMethod?
    private var lastTurnInjectionError: String?
    private var rollingContinuityBuffer = RollingDictationContinuityBuffer()
    private let windowOCRContextProvider: CachedWindowOCRContextProvider
    private var windowContextSummarizer: WindowContextSummarizer?
    private var windowContextSummaryTask: Task<Void, Never>?
    private var cachedUserGlossary: [String] = []
    private var backgroundContextRefreshTask: Task<Void, Never>?
    private var backgroundPrewarmTask: Task<Void, Never>?
    private var speakingMonitorTask: Task<Void, Never>?
    private var activeReadCaptureTask: Task<SelectedTextCaptureResult, Never>?
    private var activeAutoReadProbeTask: Task<Void, Never>?
    private var autoReadProbeGeneration: UInt64 = 0
    private var lastAutoReadSignature: (appName: String, text: String)?
    private var lastAutoReadAt: Date = .distantPast
    private var activeReadingSelectionSignature: (appName: String, text: String)?
    private var droppedAbortedSelectionSignature: (appName: String, text: String)?
    private var activeSpeechOwnerEpoch: UInt64?
    private var pendingStopSpeechOutputEpoch: UInt64?
    private var readingEpoch: UInt64 = 0
    private var isReadingStartupInFlight: Bool = false
    private var focusDebounceTask: Task<Void, Never>?
    private var terminalContextRefreshTask: Task<Void, Never>?
    private var isFocusMonitoringActive: Bool = false
    private var activeFocusResetCount: Int = 0
    private var isResettingFocusTranscription: Bool { activeFocusResetCount > 0 }
    private var activeFocusEpoch: UInt64 = 0
    private var dictationSessionEpoch: UInt64 = 0
    private var lastStoppedContinuousSessionEpoch: UInt64 = 0
    private var activeSessionCaptureMode: SpeechCaptureMode?
    private var activeInjectionTask: Task<TextInjectionResult, Error>?
    private var activeListeningFocusIdentity: FocusTargetIdentity?
    private var contextRefreshGeneration: UInt64 = 0
    private var vocabularyMutationGeneration: UInt64 = 0
    private var lastTerminalsRefreshAt: Date = .distantPast
    private var lastSessionsRefreshAt: Date = .distantPast
    private let nowProvider: @Sendable () -> Date
    private let memoryPolicy: SkydiveMemoryPolicy
    private let memoryPressureMonitor: (any MemoryPressureObserving)?
    private let speechEventBarrier = AsyncDrainBarrier()
    private let stopMicrophoneBarrier = AsyncDrainBarrier()
    private let inferenceBarrier = AsyncDrainBarrier()
    private let voiceEpochGate = SpeechVoiceEpochGate()
    private var speechEventContinuation: AsyncStream<(dictationEpoch: UInt64, voiceEpoch: UInt64, wasDiscarding: Bool, captureMode: SpeechCaptureMode, event: SpeechInputEvent)>.Continuation?
    private var speechEventConsumerTask: Task<Void, Never>?
    private var unflaggedPurgeTask: Task<Void, Never>?
    private var isInsideSpeechEventHandler: Bool = false
    private var isInsideInference: Bool = false

    private static let spokenFlagCommands: Set<String> = [
        "flag that", "flag last interaction", "flag bug", "flag this bug", "flag previous", "report bug",
    ]

    public init(
        backend: any StochasticModelBackend,
        speechInput: any SpeechInputBackend,
        speechOutput: any SpeechOutputBackend,
        selectedTextCapture: any SelectedTextCaptureProvider = AppleNativeSelectedTextCaptureProvider(),
        executionHarness: (any ExecutionHarnessProtocol)? = nil,
        integrityGate: any ActuatorIntegrityChecking = ActuatorIntegrityGate(),
        cursorInspector: any CursorInspector = AXCursorInspector(),
        textInjector: any TextInjector = UniversalTextInjector(),
        terminalProvider: any TerminalSurfaceProvider = MacOSTerminalSurfaceProvider(),
        antigravityClient: any AntigravitySessionClient = LiveAntigravitySessionClient(),
        screenCapture: (any ScreenCaptureProvider)? = ScreenCaptureKitProvider(),
        windowOCRContextProvider: CachedWindowOCRContextProvider? = nil,
        windowContextSummarizer: WindowContextSummarizer? = nil,
        guiPerception: (any GUIPerceptionProvider)? = nil,
        guiActuator: any GUIActuator = MacOSGUIActuator(),
        focusObserver: (any WorkspaceFocusObserver)? = nil,
        selectionObserver: (any SelectionChangeObserver)? = nil,
        ignoredFocusBundleIDs: Set<String> = MacOSWorkspaceFocusObserver.defaultIgnoredBundleIDs(),
        focusChangeDebounceNanoseconds: UInt64 = 120_000_000,
        flightRecorder: InteractionFlightRecorder = InteractionFlightRecorder(),
        benchmarksDirectory: URL? = nil,
        datasetCurator: FlaggedDatasetCurator? = nil,
        vocabularyStore: CustomVocabularyStore = CustomVocabularyStore(),
        initialMode: InteractionMode = .guidedHotkey,
        initialDeliveryMode: DictationDeliveryMode = .agentAndDictation,
        initialSpeechRefinementEnabled: Bool = true,
        initialWindowContextMaxCharacters: Int = WindowContextBudget.defaultMaxCharacters,
        initialWhisperGPUAccelerationEnabled: Bool = false,
        initialWindowContextLLMEnabled: Bool = true,
        initialCaptureSystemAudioForFlagging: Bool = SystemAudioFlaggingPreference.isEnabled(),
        initialMusicEchoCancellationEnabled: Bool = MusicEchoCancellationPreference.isEnabled(),
        initialMusicEchoCancellationAvailable: Bool = SonoraAEC3DynamicKernel.isLibraryAvailable(),
        initialSpeechVoice: String = SpeechOutputPreferences.defaultVoice,
        initialSpeechSpeed: Float = SpeechOutputPreferences.defaultSpeed,
        initialSpeechVolume: Float = SpeechOutputPreferences.defaultVolume,
        initialAvailableSpeechVoices: [SpeechVoiceOption] = SpeechVoiceOption.supertonicDefaults,
        initialDuckDuringDictation: Bool = SystemAudioDuckingPreferences.defaultDuckDuringDictation,
        initialDuckDuringReading: Bool = SystemAudioDuckingPreferences.defaultDuckDuringReading,
        initialAudioDuckLevel: Float = SystemAudioDuckingPreferences.defaultDuckLevel,
        audioDuckingController: any SystemAudioDuckingControlling = NoopSystemAudioDuckingController(),
        isSystemAudioDuckingPermitted: @escaping @Sendable () -> Bool = {
            SkydivePermissionPreferences.isSystemAudioCaptureAllowed()
        },
        memoryPolicy: SkydiveMemoryPolicy = .default,
        memoryPressureMonitor: (any MemoryPressureObserving)? = nil,
        nowProvider: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.backend = backend
        self.executionHarness = executionHarness ?? SkydiveExecutionHarness(backend: backend)
        self.directDictationHarness = executionHarness ?? SkydiveExecutionHarness(
            backend: backend,
            budget: .realtimeDictation
        )
        self.integrityGate = integrityGate
        self.reader = StochasticContentReader(backend: backend)
        self.speechInput = speechInput
        self.speechOutput = speechOutput
        self.selectedTextCapture = selectedTextCapture
        self.cursorInspector = cursorInspector
        self.textInjector = textInjector
        self.terminalProvider = terminalProvider
        self.antigravityClient = antigravityClient
        self.screenCapture = screenCapture
        self.windowOCRContextProvider = windowOCRContextProvider ?? CachedWindowOCRContextProvider(
            screenCapture: screenCapture,
            ocrEngine: VisionFrameworkOCREngine()
        )
        self.windowContextSummarizer = windowContextSummarizer
        self.guiPerception = guiPerception ?? MacOSHybridGUIPerceptionEngine(screenCapture: screenCapture)
        self.guiActuator = guiActuator
        self.focusObserver = focusObserver
        self.selectionObserver = selectionObserver
        self.ignoredFocusBundleIDs = ignoredFocusBundleIDs
        self.focusChangeDebounceNanoseconds = focusChangeDebounceNanoseconds
        self.flightRecorder = flightRecorder
        self.memoryPolicy = memoryPolicy
        self.memoryPressureMonitor = memoryPressureMonitor
        self.nowProvider = nowProvider

        let resolvedBenchmarksDir: URL
        if let explicit = benchmarksDirectory {
            resolvedBenchmarksDir = explicit
        } else {
            let tempRoot = FileManager.default.temporaryDirectory.standardizedFileURL.path
            let recorderPath = flightRecorder.rootDirectory.standardizedFileURL.path
            if recorderPath.hasPrefix(tempRoot) {
                resolvedBenchmarksDir = flightRecorder.rootDirectory.appendingPathComponent("eval_dataset")
            } else {
                resolvedBenchmarksDir = FlaggedLogPromoter.defaultBenchmarksDirectory(
                    fallbackRoot: flightRecorder.rootDirectory
                )
            }
        }
        self.benchmarksDirectory = resolvedBenchmarksDir
        self.datasetCurator = datasetCurator ?? FlaggedDatasetCurator(
            benchmarksDirectory: resolvedBenchmarksDir,
            flightRecorder: flightRecorder,
            ensembleRunner: .makeDefaultLocalEnsemble(
                activeSpeechBackend: speechInput,
                memoryPolicy: memoryPolicy
            )
        )
        self.vocabularyStore = vocabularyStore
        let initialGlossary = vocabularyStore.loadTerms()
        self.cachedUserGlossary = initialGlossary
        self.audioDuckingCoordinator = SystemAudioDuckingCoordinator(
            controller: audioDuckingController,
            duckDuringDictation: initialDuckDuringDictation,
            duckDuringReading: initialDuckDuringReading,
            duckLevel: initialAudioDuckLevel,
            isPermissionAllowed: isSystemAudioDuckingPermitted
        )
        self.fsmContext = SkydiveFSMContext(mode: initialMode, phase: .idle, micActive: false)
        self.state = SkydiveStateSnapshot(
            mode: initialMode,
            deliveryMode: initialDeliveryMode,
            speechRefinementEnabled: initialSpeechRefinementEnabled,
            fsmPhase: .idle,
            activeBackendName: backend.backendName,
            activeSpeechBackendName: speechInput.backendName,
            activeSpeechOutputBackendName: speechOutput.backendName,
            speechVoice: initialSpeechVoice,
            speechSpeed: initialSpeechSpeed,
            speechVolume: initialSpeechVolume,
            availableSpeechVoices: initialAvailableSpeechVoices,
            evalDatasetDirectoryPath: resolvedBenchmarksDir.path,
            customVocabularyTerms: initialGlossary,
            windowContextMaxCharacters: initialWindowContextMaxCharacters,
            whisperGPUAccelerationEnabled: initialWhisperGPUAccelerationEnabled,
            windowContextLLMEnabled: initialWindowContextLLMEnabled,
            captureSystemAudioForFlagging: initialCaptureSystemAudioForFlagging,
            musicEchoCancellationEnabled: initialMusicEchoCancellationEnabled,
            musicEchoCancellationAvailable: initialMusicEchoCancellationAvailable,
            duckDuringDictation: initialDuckDuringDictation,
            duckDuringReading: initialDuckDuringReading,
            audioDuckLevel: initialAudioDuckLevel,
            memoryPressureLevel: .normal
        )
    }

    public static func makeDefault(
        initialDeliveryMode: DictationDeliveryMode = .agentAndDictation,
        initialSpeechRefinementEnabled: Bool = true
    ) -> SkydiveOrchestrator {
        let env = ProcessInfo.processInfo.environment
        let policy = SkydiveMemoryPolicy.resolve(environment: env)
        let windowContextLLMEnabled = WindowContextLLMPreference.resolveCurrent(environment: env)
        let sharedMetalExecutor: LiveMetalDirectDecodeExecutor? = policy.shareSingleLLMProcessForContext
            ? LiveMetalDirectDecodeExecutor()
            : nil
        let compositeBackend = CompositeStochasticBackend.makeDefaultMacOSStack(
            environment: env,
            memoryPolicy: policy,
            sharedMetalExecutor: sharedMetalExecutor
        )
        let whisperComputePref = WhisperComputePreference.loadPersisted()
        let aneSpeech = SpeechInputBackendFactory.makeDefault(
            environment: env,
            computePreference: whisperComputePref,
            memoryPolicy: policy
        )
        let speechVoice = SpeechOutputPreferences.resolveVoice(environment: env)
        let speechSpeed = SpeechOutputPreferences.resolveSpeed(environment: env)
        let speechVolume = SpeechOutputPreferences.resolveVolume(environment: env)
        let duckDictation = SystemAudioDuckingPreferences.isEnabledForDictation(environment: env)
        let duckReading = SystemAudioDuckingPreferences.isEnabledForReading(environment: env)
        let duckLevel = SystemAudioDuckingPreferences.loadLevel(environment: env)
        let availableVoices = SpeechVoiceOption.discoverInstalledVoices(
            in: Supertonic3ANEConfiguration.fromEnvironment(env)?.voiceStylesDirectoryURL
        )
        let speechOut: any SpeechOutputBackend = SpeechOutputBackendFactory.makeDefault(
            environment: env,
            memoryPolicy: policy
        )
        let recorder = InteractionFlightRecorder()
        let benchmarksDir = FlaggedLogPromoter.defaultBenchmarksDirectory(
            environment: env,
            fallbackRoot: recorder.rootDirectory
        )
        let screenCap = ScreenCaptureKitProvider(memoryProfile: policy.memoryFootprintProfile)
        let ocrProvider = CachedWindowOCRContextProvider(
            screenCapture: screenCap,
            ocrEngine: VisionFrameworkOCREngine()
        )
        let contextBackend: any StochasticModelBackend
        if let ctxCfg = MetalDecodeBackendConfiguration.forContextSummarizer(
            environment: env,
            memoryPolicy: policy
        ) {
            if let sharedMetalExecutor {
                contextBackend = MetalDirectDecodeBackend(configuration: ctxCfg, executor: sharedMetalExecutor)
            } else {
                contextBackend = MetalDirectDecodeBackend(configuration: ctxCfg)
            }
        } else {
            contextBackend = compositeBackend
        }
        let initialContextChars = WindowContextBudget.loadPersistedMaxCharacters()
        let contextSummarizer = WindowContextSummarizer(
            backend: contextBackend,
            ocrContextProvider: ocrProvider,
            maxCachedWindows: policy.maxCachedSummaryWindows,
            maxRawCharacters: initialContextChars
        )
        let curator = FlaggedDatasetCurator(
            benchmarksDirectory: benchmarksDir,
            flightRecorder: recorder,
            ensembleRunner: .makeDefaultLocalEnsemble(
                activeSpeechBackend: aneSpeech,
                environment: env,
                memoryPolicy: policy
            )
        )
        return SkydiveOrchestrator(
            backend: compositeBackend,
            speechInput: aneSpeech,
            speechOutput: speechOut,
            screenCapture: screenCap,
            windowOCRContextProvider: ocrProvider,
            windowContextSummarizer: contextSummarizer,
            focusObserver: MacOSWorkspaceFocusObserver(),
            selectionObserver: MacOSSelectionChangeObserver(),
            flightRecorder: recorder,
            benchmarksDirectory: benchmarksDir,
            datasetCurator: curator,
            initialDeliveryMode: initialDeliveryMode,
            initialSpeechRefinementEnabled: initialSpeechRefinementEnabled,
            initialWindowContextMaxCharacters: initialContextChars,
            initialWhisperGPUAccelerationEnabled: whisperComputePref.isGPUAccelerated,
            initialWindowContextLLMEnabled: windowContextLLMEnabled,
            initialCaptureSystemAudioForFlagging: SystemAudioFlaggingPreference.isEnabled(environment: env),
            initialMusicEchoCancellationEnabled: MusicEchoCancellationPreference.isEnabled(environment: env),
            initialMusicEchoCancellationAvailable: SonoraAEC3DynamicKernel.isLibraryAvailable(environment: env),
            initialSpeechVoice: speechVoice,
            initialSpeechSpeed: speechSpeed,
            initialSpeechVolume: speechVolume,
            initialAvailableSpeechVoices: availableVoices,
            initialDuckDuringDictation: duckDictation,
            initialDuckDuringReading: duckReading,
            initialAudioDuckLevel: duckLevel,
            audioDuckingController: CoreAudioSystemAudioDucker(),
            memoryPolicy: policy,
            memoryPressureMonitor: DispatchMemoryPressureMonitor()
        )
    }

    public func startMemoryPressureMonitoring() {
        memoryPressureMonitor?.start { [weak self] level in
            Task { @MainActor [weak self] in
                await self?.handleMemoryPressure(level)
            }
        }
    }

    public func stopMemoryPressureMonitoring() {
        memoryPressureMonitor?.stop()
    }

    /// Responds automatically to macOS system memory pressure events:
    /// - `.normal`: clears pressure indicator (no eviction).
    /// - `.warning`: evicts idle LLM + Context Summarizer (when `!isProcessing`) and idle TTS (when `!isSpeaking`).
    /// - `.critical`: everything from `.warning`, plus cancels prewarm and evicts idle STT (when `!isListening && !isProcessing`).
    public func handleMemoryPressure(_ level: SkydiveMemoryPressureLevel) async {
        state.memoryPressureLevel = level
        guard level != .normal else {
            SkydiveRuntimeLogger.shared.info("memory", "memory pressure returned to normal")
            return
        }

        var evicted: [String] = []
        if !state.isProcessing {
            windowContextSummaryTask?.cancel()
            windowContextSummaryTask = nil
            await windowContextSummarizer?.shutdown()
            await backend.shutdown()
            evicted.append("llm")
        }
        if !state.isSpeaking {
            await speechOutput.unloadModels()
            evicted.append("tts")
        }
        if level == .critical {
            backgroundPrewarmTask?.cancel()
            backgroundPrewarmTask = nil
            if !state.isListening && !state.isProcessing {
                await speechInput.unloadModels()
                evicted.append("stt")
            }
        }
        let evictedLabel = evicted.isEmpty ? "none (all active)" : evicted.joined(separator: ",")
        SkydiveRuntimeLogger.shared.info(
            "memory",
            "memory pressure level=\(level.rawValue) evicted=[\(evictedLabel)]"
        )
        _ = await refreshMemoryUsage()
    }

    public func setWindowContextLLMEnabled(
        _ enabled: Bool,
        persistTo defaults: UserDefaults? = SkydivePreferences.sharedStore()
    ) {
        guard state.windowContextLLMEnabled != enabled else { return }
        state.windowContextLLMEnabled = enabled
        if let defaults {
            WindowContextLLMPreference.persist(enabled, to: defaults)
        }
        SkydiveRuntimeLogger.shared.info("orchestrator", "windowContextLLMEnabled -> \(enabled)")
        if !enabled {
            windowContextSummaryTask?.cancel()
            windowContextSummaryTask = nil
            state.activeWindowContextSummary = ""
            let terms = currentContextualVocabulary(for: state.workspace)
            let input = speechInput
            let summarizer = windowContextSummarizer
            Task { @MainActor in
                await input.updateInitialContextPrompt(nil, keyTerms: terms)
                if !state.isProcessing {
                    await summarizer?.shutdown()
                }
            }
            state.lastOverlayMessage = "Window Context LLM disabled (zero-RAM vocabulary)"
        } else {
            state.lastOverlayMessage = "Window Context LLM enabled"
            scheduleWindowContextSummaryRefresh(workspace: state.workspace, expectedEpoch: activeFocusEpoch)
        }
    }

    public func shutdownBackendsImmediately() {
        stopMemoryPressureMonitoring()
        backgroundPrewarmTask?.cancel()
        backgroundPrewarmTask = nil
        audioDuckingCoordinator.stopImmediately()
        invalidateReadingSessionSynchronously()
        backend.terminateImmediately()
        windowContextSummarizer?.terminateImmediately()
        let output = self.speechOutput
        Task {
            await output.stopImmediately()
            await output.unloadModels()
        }
    }

    /// Emits a privacy-safe hardware & active-configuration session header into `perf.jsonl`.
    public func logSessionPerformanceHeader(reason: String = "launch") {
        let env = ProcessInfo.processInfo.environment
        let vadEnv = env["SKYDIVE_VAD_MODE"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        let vadMode = (vadEnv == "energy" || vadEnv == "dsp" || vadEnv == "off") ? "energy" : "silero_auto"
        let route = AudioInputRouter.shared.resolveFastRoutingDecision().menuBarSummary
        let payload = SessionHeaderPerfPayload(
            reason: reason,
            hardware: SkydiveHardwareProfile.current(),
            sttBackend: state.activeSpeechBackendName,
            llmBackend: state.activeBackendName,
            whisperComputeMode: state.whisperGPUAccelerationEnabled ? "gpu" : "ane",
            lowMemoryMode: false,
            lowMemoryPlan: "auto_pressure_aware",
            deliveryMode: state.deliveryMode.rawValue,
            speechRefinementEnabled: state.speechRefinementEnabled,
            windowContextLLMEnabled: state.windowContextLLMEnabled,
            windowContextMaxChars: state.windowContextMaxCharacters,
            vadMode: vadMode,
            audioRoute: route
        )
        let cachedPIDs = state.memoryUsage?.childProcessIDs ?? []
        SkydivePerformanceLogger.shared.recordSessionHeader(payload, pressure: .capture(childPIDs: cachedPIDs))
    }

    /// Generates a privacy-safe Markdown performance report from recorded `perf.jsonl` telemetry.
    public func generatePerformanceReportMarkdown(limit: Int = 2000) -> String {
        let events = SkydivePerformanceLogger.shared.readEvents(limit: limit)
        let report = SkydivePerformanceAnalyzer.analyze(events: events)
        return SkydivePerformanceAnalyzer.renderMarkdownReport(for: report)
    }

    /// Exports a privacy-safe Markdown performance report (defaulting to `~/Desktop/skydive-perf-report-<chip>-<timestamp>.md`)
    /// plus a companion `.json` sidecar for cross-machine `skydive perf compare` diffing.
    @discardableResult
    public func exportPerformanceReport(to destinationURL: URL? = nil, limit: Int = 2000) throws -> URL {
        let mdURL = try SkydivePerformanceAnalyzer.exportMarkdownReport(
            from: .shared,
            to: destinationURL,
            limit: limit
        )
        let sidecarURL = mdURL.deletingPathExtension().appendingPathExtension("json")
        if sidecarURL != mdURL {
            _ = try? SkydivePerformanceAnalyzer.exportJSONReport(
                from: .shared,
                to: sidecarURL,
                limit: limit
            )
        }
        return mdURL
    }

    @discardableResult
    public func refreshMemoryUsage() async -> SkydiveMemoryUsageSnapshot {
        var pids = await backend.activeChildProcessIDs()
        if let ctxPIDs = await windowContextSummarizer?.activeChildProcessIDs() {
            pids.append(contentsOf: ctxPIDs)
        }
        let snapshot = SkydiveProcessMemoryMonitor.measureSystemFootprint(
            childPIDs: pids,
            budgetMB: memoryPolicy.softTargetBudgetMB,
            pressureLevel: state.memoryPressureLevel
        )
        state.memoryUsage = snapshot
        return snapshot
    }

    public func setDeliveryMode(_ newMode: DictationDeliveryMode) {
        guard state.deliveryMode != newMode else { return }
        state.deliveryMode = newMode
        state.lastOverlayMessage = "Mode: \(newMode.displayName)"
        SkydiveRuntimeLogger.shared.info("orchestrator", "deliveryMode -> \(newMode.rawValue)")
    }

    public func setMusicEchoCancellationEnabled(
        _ enabled: Bool,
        persistTo defaults: UserDefaults? = SkydivePreferences.sharedStore()
    ) {
        state.musicEchoCancellationEnabled = enabled
        if let defaults {
            MusicEchoCancellationPreference.persist(enabled, to: defaults)
        }
        if !state.musicEchoCancellationAvailable {
            state.lastOverlayMessage = "Music AEC3 helper library not bundled"
        } else {
            state.lastOverlayMessage = enabled
                ? "Music echo cancellation (AEC3) enabled"
                : "Music echo cancellation (AEC3) disabled"
        }
        SkydiveRuntimeLogger.shared.info("orchestrator", "musicEchoCancellationEnabled -> \(enabled)")
    }

    public func setDuckDuringDictation(
        _ enabled: Bool,
        persistTo defaults: UserDefaults? = SkydivePreferences.sharedStore()
    ) {
        state.duckDuringDictation = enabled
        if let defaults {
            SystemAudioDuckingPreferences.persistDuckDuringDictation(enabled, to: defaults)
        }
        audioDuckingCoordinator.updatePreferences(duckDuringDictation: enabled)
        state.lastOverlayMessage = enabled
            ? "Duck background audio while dictating"
            : "Dictation audio ducking disabled"
        SkydiveRuntimeLogger.shared.info("audio.duck", "duckDuringDictation -> \(enabled)")
    }

    public func setDuckDuringReading(
        _ enabled: Bool,
        persistTo defaults: UserDefaults? = SkydivePreferences.sharedStore()
    ) {
        state.duckDuringReading = enabled
        if let defaults {
            SystemAudioDuckingPreferences.persistDuckDuringReading(enabled, to: defaults)
        }
        audioDuckingCoordinator.updatePreferences(duckDuringReading: enabled)
        state.lastOverlayMessage = enabled
            ? "Duck background audio while reading"
            : "Reading audio ducking disabled"
        SkydiveRuntimeLogger.shared.info("audio.duck", "duckDuringReading -> \(enabled)")
    }

    public func setAudioDuckLevel(
        _ level: Float,
        persistTo defaults: UserDefaults? = SkydivePreferences.sharedStore()
    ) {
        let clamped = SystemAudioDuckingPreferences.clampLevel(level)
        state.audioDuckLevel = clamped
        if let defaults {
            SystemAudioDuckingPreferences.persistLevel(clamped, to: defaults)
        }
        audioDuckingCoordinator.updatePreferences(duckLevel: clamped)
        let pct = Int((clamped * 100.0).rounded())
        state.lastOverlayMessage = "Background duck level set to \(pct)%"
        SkydiveRuntimeLogger.shared.info("audio.duck", "audioDuckLevel -> \(pct)%")
    }

    public func setCaptureSystemAudioForFlagging(
        _ enabled: Bool,
        persistTo defaults: UserDefaults? = SkydivePreferences.sharedStore()
    ) {
        state.captureSystemAudioForFlagging = enabled
        if let defaults {
            SystemAudioFlaggingPreference.persist(enabled, to: defaults)
        }
        state.lastOverlayMessage = enabled
            ? "Speaker audio capture on flag enabled"
            : "Speaker audio capture on flag disabled"
        SkydiveRuntimeLogger.shared.info("orchestrator", "captureSystemAudioForFlagging -> \(enabled)")
    }

    public func setWhisperGPUAccelerationEnabled(
        _ enabled: Bool,
        persistTo defaults: UserDefaults? = .standard
    ) {
        let pref: WhisperComputePreference = enabled ? .gpuAccelerated : .pureANE
        state.whisperGPUAccelerationEnabled = enabled
        if let defaults {
            WhisperComputePreference.persist(pref, to: defaults)
        }
        state.lastOverlayMessage = enabled
            ? "Whisper GPU encoder acceleration enabled (lowest latency)"
            : "Whisper pure ANE mode enabled (0% GPU)"
        SkydiveRuntimeLogger.shared.info("orchestrator", "whisperGPUAccelerationEnabled -> \(enabled)")
        Task { @MainActor [weak self] in
            guard let self else { return }
            _ = await self.reloadDefaultBackends()
        }
    }

    public func setWindowContextMaxCharacters(
        _ characters: Int,
        persistTo defaults: UserDefaults? = .standard
    ) {
        let clamped = WindowContextBudget.clamp(characters)
        state.windowContextMaxCharacters = clamped
        if let defaults {
            WindowContextBudget.persistMaxCharacters(clamped, to: defaults)
        }
        SkydiveRuntimeLogger.shared.info("orchestrator", "windowContextMaxCharacters -> \(clamped)")
        let summarizer = self.windowContextSummarizer
        let epoch = activeFocusEpoch
        let workspace = state.workspace
        Task { @MainActor [weak self] in
            if let summarizer {
                await summarizer.setMaxRawCharacters(clamped)
            }
            guard let self, self.activeFocusEpoch == epoch else { return }
            self.scheduleWindowContextSummaryRefresh(workspace: workspace, expectedEpoch: epoch)
        }
    }

    // MARK: - Automatic Context Switching (Focus Monitoring)

    /// Starts observing macOS app, window, terminal tab, and Space switches so `state.workspace`
    /// and live ASR contextual vocabulary automatically follow wherever the user currently is.
    public func startFocusMonitoring() {
        guard !isFocusMonitoringActive else { return }
        isFocusMonitoringActive = true
        focusObserver?.startObserving { [weak self] event in
            self?.scheduleFocusChangeRefresh(event)
        }
    }

    /// Stops automatic macOS focus observation and cancels any pending debounced refresh.
    public func stopFocusMonitoring() {
        focusDebounceTask?.cancel()
        focusDebounceTask = nil
        terminalContextRefreshTask?.cancel()
        terminalContextRefreshTask = nil
        focusObserver?.stopObserving()
        isFocusMonitoringActive = false
    }

    private func scheduleFocusChangeRefresh(_ event: FocusChangeEvent) {
        // Phase 1 (focus detection + dropping previous audio/transcription) runs IMMEDIATELY (0 ms delay)
        // so no stale audio or partial transcript can leak into the newly focused window;
        // Phase 2 (slower Terminal/Antigravity I/O refresh) is debounced to coalesce rapid Cmd+Tab bursts.
        focusDebounceTask?.cancel()
        focusDebounceTask = Task { [weak self] in
            guard !Task.isCancelled, let self else { return }
            await self.handleFocusChange(event, debounceTerminalRefresh: true)
        }
    }

    /// Canonical automatic context-switch handler with guaranteed transcription isolation:
    /// 1. Immediately detects target switches, bumps `activeFocusEpoch`, resets FSM/HUD partial state,
    ///    and calls `speechInput.resetTranscriptionForFocusChange(...)` so ALL previous audio buffers,
    ///    queued utterances, and in-flight decodes are dropped and the new focus starts fresh like a new hotkey press.
    /// 2. Refreshes Terminal tab contents and Antigravity sessions (debounced when requested) and enriches
    ///    the active focus's contextual strings without disrupting audio already spoken in the new focus.
    public func handleFocusChange(
        _ event: FocusChangeEvent? = nil,
        forceTerminalRefresh: Bool = false,
        debounceTerminalRefresh: Bool = false
    ) async {
        contextRefreshGeneration &+= 1
        let generation = contextRefreshGeneration

        let newCursor = await cursorInspector.inspectFocusedCursor()
        guard generation == contextRefreshGeneration, !Task.isCancelled else { return }

        // Never let Skydive's own Menu Bar or HUD overwrite the user's active terminal/editor context.
        if !newCursor.bundleIdentifier.isEmpty && ignoredFocusBundleIDs.contains(newCursor.bundleIdentifier) {
            return
        }

        let previousCursor = state.workspace.cursor
        let previousIdentity = previousCursor.focusIdentity
        let newIdentity = newCursor.focusIdentity
        let switchedFromListeningTarget: Bool = {
            guard fsmContext.micActive,
                  let listeningID = activeListeningFocusIdentity,
                  listeningID.isKnown,
                  newIdentity.isKnown
            else {
                return false
            }
            return listeningID != newIdentity
        }()
        let didSwitchTarget = (previousIdentity != newIdentity) || switchedFromListeningTarget
        let didChangeNormalizedTitle = (previousIdentity.windowTitle != newIdentity.windowTitle)
        let didChangeCursorText = (previousCursor.selectedText != newCursor.selectedText)
            || (previousCursor.precedingText != newCursor.precedingText)

        if !didSwitchTarget
            && !didChangeCursorText
            && !forceTerminalRefresh
            && !(event?.trigger == .windowTitleChanged && didChangeNormalizedTitle)
        {
            return
        }

        // 1. Immediately update cursor & isolate the new focus target (0 ms wait).
        var updated = state.workspace
        updated.cursor = newCursor
        updated.mode = fsmContext.mode
        updated.timestamp = Date()
        state.workspace = updated

        let tFocus0 = CFAbsoluteTimeGetCurrent()
        var sttResetMs = 0.0
        if didSwitchTarget {
            activeFocusEpoch &+= 1
            activeInjectionTask?.cancel()
            streamedCursorSessionKey = nil
            injectedCountInCurrentSession = 0
            rollingContinuityBuffer.clear()
            backgroundContextRefreshTask?.cancel()
            backgroundContextRefreshTask = nil
            windowContextSummaryTask?.cancel()
            windowContextSummaryTask = nil
            state.activeWindowContextSummary = ""

            SkydiveRuntimeLogger.shared.info(
                "orchestrator",
                "focus switched -> \(newIdentity.displayLabel) (mic=\(fsmContext.micActive))"
            )

            _ = await dispatch(.focusTargetChanged)

            if fsmContext.micActive {
                activeListeningFocusIdentity = newIdentity.isKnown ? newIdentity : nil

                // Block any stale events already queued on MainActor while the STT backend tears down
                // and drops the previous focus target's audio buffers, queues, and in-flight decodes.
                // Re-entrancy-safe counter ensures concurrent focus switches never clear the guard early.
                do {
                    let focusDiscardToken = voiceEpochGate.beginDiscard()
                    activeFocusResetCount += 1
                    defer {
                        activeFocusResetCount = max(0, activeFocusResetCount - 1)
                        voiceEpochGate.endDiscard(token: focusDiscardToken)
                    }
                    let tReset0 = CFAbsoluteTimeGetCurrent()
                    await speechInput.resetTranscriptionForFocusChange()
                    sttResetMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tReset0) * 1000.0)
                }
                state.lastOverlayMessage = (state.deliveryMode == .directCursorDictation || fsmContext.mode == .liveHandsFree)
                    ? "Switched -> \(newIdentity.displayLabel) (listening...)"
                    : "Listening in \(newIdentity.displayLabel)..."
            }
            if windowContextSummarizer != nil {
                scheduleWindowContextSummaryRefresh(workspace: state.workspace, expectedEpoch: activeFocusEpoch)
            }
            let focusTotalMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tFocus0) * 1000.0)
            SkydivePerformanceLogger.shared.recordFocusSwitch(
                FocusSwitchPerfPayload(
                    fromApp: previousCursor.appName,
                    toApp: newCursor.appName,
                    micActive: fsmContext.micActive,
                    totalMs: focusTotalMs,
                    sttResetMs: sttResetMs,
                    terminalRefreshMs: 0.0
                ),
                pressure: .capture(childPIDs: state.memoryUsage?.childProcessIDs ?? [])
            )
        }

        // 2. When focusing or switching between terminals/IDEs (or when forced), refresh terminal tab contents
        //    and Antigravity sessions so the newly focused terminal's buffer & matched session become active.
        let now = Date()
        let isTerminalOrMatchedApp = newCursor.isTerminalOrAgentPrompt
            || updated.terminalTabs.contains(where: {
                !newCursor.bundleIdentifier.isEmpty
                    && $0.appBundleID.caseInsensitiveCompare(newCursor.bundleIdentifier) == .orderedSame
            })
        let shouldRefreshTerminals = forceTerminalRefresh
            || (isTerminalOrMatchedApp && (
                didSwitchTarget
                    || (event?.trigger == .windowTitleChanged && didChangeNormalizedTitle)
                    || now.timeIntervalSince(lastTerminalsRefreshAt) > 15.0
                    || updated.terminalTabs.isEmpty
            ))
        let shouldRefreshSessions = forceTerminalRefresh
            || (isTerminalOrMatchedApp && (
                didSwitchTarget
                    || now.timeIntervalSince(lastSessionsRefreshAt) > 15.0
                    || updated.antigravitySessions.isEmpty
            ))

        guard shouldRefreshTerminals || shouldRefreshSessions else {
            return
        }

        let targetEpoch = activeFocusEpoch
        if debounceTerminalRefresh && focusChangeDebounceNanoseconds > 0 {
            terminalContextRefreshTask?.cancel()
            let delay = focusChangeDebounceNanoseconds
            terminalContextRefreshTask = Task { [weak self] in
                try? await Task.sleep(nanoseconds: delay)
                guard !Task.isCancelled, let self else { return }
                await self.refreshTerminalAndSessionContext(
                    expectedGeneration: generation,
                    expectedEpoch: targetEpoch,
                    cursor: newCursor,
                    refreshTerminals: shouldRefreshTerminals,
                    refreshSessions: shouldRefreshSessions
                )
            }
        } else {
            terminalContextRefreshTask?.cancel()
            terminalContextRefreshTask = nil
            await refreshTerminalAndSessionContext(
                expectedGeneration: generation,
                expectedEpoch: targetEpoch,
                cursor: newCursor,
                refreshTerminals: shouldRefreshTerminals,
                refreshSessions: shouldRefreshSessions
            )
        }
    }

    private func refreshTerminalAndSessionContext(
        expectedGeneration: UInt64,
        expectedEpoch: UInt64,
        cursor: CursorContext,
        refreshTerminals: Bool,
        refreshSessions: Bool
    ) async {
        guard expectedGeneration == contextRefreshGeneration,
              expectedEpoch == activeFocusEpoch,
              !Task.isCancelled
        else {
            return
        }

        let refreshedTabs: [TerminalTabSnapshot]?
        let refreshedSessions: [AntigravitySessionSnapshot]?
        if refreshTerminals && refreshSessions {
            async let tabsTask = terminalProvider.listTerminalTabs()
            async let sessionsTask = antigravityClient.listSessions(limit: 20, includeArchived: false)
            refreshedTabs = await tabsTask
            refreshedSessions = await sessionsTask
        } else if refreshTerminals {
            refreshedTabs = await terminalProvider.listTerminalTabs()
            refreshedSessions = nil
        } else {
            refreshedTabs = nil
            refreshedSessions = await antigravityClient.listSessions(limit: 20, includeArchived: false)
        }

        // Discard out-of-order results if the user already switched to another terminal while osascript ran.
        guard expectedGeneration == contextRefreshGeneration,
              expectedEpoch == activeFocusEpoch,
              !Task.isCancelled
        else {
            return
        }

        var finalized = state.workspace
        finalized.cursor = cursor
        finalized.mode = fsmContext.mode
        finalized.timestamp = Date()
        if let tabs = refreshedTabs {
            finalized.terminalTabs = tabs
            lastTerminalsRefreshAt = finalized.timestamp
        }
        if let sessions = refreshedSessions {
            finalized.antigravitySessions = sessions
            lastSessionsRefreshAt = finalized.timestamp
        }
        state.workspace = finalized
        scheduleWindowContextSummaryRefresh(workspace: finalized, expectedEpoch: expectedEpoch)
    }

    public func scheduleWindowContextSummaryRefresh(
        workspace: WorkspaceSnapshot,
        expectedEpoch: UInt64
    ) {
        windowContextSummaryTask?.cancel()
        let input = self.speechInput
        // When Window Context LLM is disabled, push zero-RAM focused window context + custom vocabulary directly
        // so Cohere's Aho-Corasick context biasing extracts domain phrases at 0 MB LLM RAM.
        if !state.windowContextLLMEnabled {
            let terms = currentContextualVocabulary(for: workspace)
            let focusedContext = currentFocusedWindowContext(for: workspace)
            state.activeWindowContextSummary = ""
            windowContextSummaryTask = Task { @MainActor in
                await input.updateInitialContextPrompt(
                    focusedContext.isEmpty ? nil : focusedContext,
                    keyTerms: terms
                )
            }
            return
        }
        guard let summarizer = windowContextSummarizer else { return }
        let glossary = cachedUserGlossary
        // Never overlap Context LLM cache misses with active dictation:
        // use an existing cache hit (<1 ms, 0 MB) or defer LLM summarization until mic is idle.
        if memoryPolicy.pauseContextLLMWhileListening && fsmContext.micActive {
            let focusKey = workspace.cursor.focusIdentity.sessionKey.trimmingCharacters(in: .whitespacesAndNewlines)
            let resolvedKey = focusKey.isEmpty ? "\(workspace.cursor.appName)|\(workspace.cursor.windowTitle)" : focusKey
            let fallbackTerms = currentContextualVocabulary(for: workspace)
            windowContextSummaryTask = Task { @MainActor [weak self] in
                if let cached = await summarizer.cachedSummary(for: resolvedKey) {
                    guard !Task.isCancelled, let self, self.activeFocusEpoch == expectedEpoch else { return }
                    self.state.activeWindowContextSummary = cached.asrInitialContext
                    await input.updateInitialContextPrompt(
                        cached.asrInitialContext.isEmpty ? nil : cached.asrInitialContext,
                        keyTerms: cached.keyTerms
                    )
                } else {
                    guard !Task.isCancelled, let self, self.activeFocusEpoch == expectedEpoch else { return }
                    await input.updateInitialContextPrompt(nil, keyTerms: fallbackTerms)
                }
            }
            return
        }
        windowContextSummaryTask = Task { @MainActor [weak self] in
            let resolution = await summarizer.summarizeIfNeeded(
                workspace: workspace,
                userGlossary: glossary
            )
            guard !Task.isCancelled,
                  let self,
                  self.activeFocusEpoch == expectedEpoch
            else {
                return
            }
            let prose = resolution.summary.asrInitialContext
            self.state.activeWindowContextSummary = prose
            await input.updateInitialContextPrompt(
                prose.isEmpty ? nil : prose,
                keyTerms: resolution.summary.keyTerms
            )
        }
    }

    private func currentContextualVocabulary(for workspace: WorkspaceSnapshot) -> [String] {
        ContextualVocabularyBuilder.extract(
            from: workspace,
            userGlossary: cachedUserGlossary,
            includeBackgroundTerminals: state.deliveryMode == .agentAndDictation
        )
    }

    private func currentFocusedWindowContext(for workspace: WorkspaceSnapshot) -> String {
        ContextualVocabularyBuilder.buildFocusedWindowContextPrompt(
            from: workspace,
            userGlossary: cachedUserGlossary
        )
    }

    public var customVocabularyFileURL: URL {
        vocabularyStore.fileURL
    }

    @discardableResult
    public func reloadCustomVocabulary() async -> [String] {
        vocabularyMutationGeneration &+= 1
        let expectedGen = vocabularyMutationGeneration
        let store = self.vocabularyStore
        let loaded = await Task.detached(priority: .utility) {
            store.loadTerms()
        }.value
        guard vocabularyMutationGeneration == expectedGen else {
            return cachedUserGlossary
        }
        cachedUserGlossary = loaded
        if state.customVocabularyTerms != loaded {
            state.customVocabularyTerms = loaded
        }
        return loaded
    }

    @discardableResult
    public func addCustomVocabularyTerms(from rawInput: String) async throws -> [String] {
        vocabularyMutationGeneration &+= 1
        let result = try vocabularyStore.addTerms(from: rawInput)
        cachedUserGlossary = result.terms
        state.customVocabularyTerms = result.terms
        return result.added
    }

    @discardableResult
    public func removeCustomVocabularyTerm(_ term: String) async throws -> Bool {
        vocabularyMutationGeneration &+= 1
        let result = try vocabularyStore.removeTerm(term)
        cachedUserGlossary = result.terms
        state.customVocabularyTerms = result.terms
        return result.removed
    }

    @discardableResult
    public func ensureCustomVocabularyFileExists() throws -> URL {
        try vocabularyStore.ensureFileExists()
    }

    public func setSpeechRefinementEnabled(_ enabled: Bool) {
        guard state.speechRefinementEnabled != enabled else { return }
        state.speechRefinementEnabled = enabled
        state.lastOverlayMessage = enabled ? "LLM cleanup enabled" : "Instant streaming (no LLM)"
    }

    /// Pre-warms the active STT backend (e.g., Cohere 2 Nano Pure-ANE or Apple SpeechAnalyzer)
    /// and caches the user glossary in the background at app launch so hotkey dictation starts instantaneously.
    /// Supertonic 3 TTS is lazy-loaded on first speak unless `memoryPolicy.prewarmTTSOnLaunch` is true.
    public func prewarmSpeechBackend() {
        guard backgroundPrewarmTask == nil else { return }
        let input = self.speechInput
        let output = self.speechOutput
        let shouldPrewarmTTS = memoryPolicy.prewarmTTSOnLaunch
        let store = self.vocabularyStore
        let expectedVocabGen = vocabularyMutationGeneration
        backgroundPrewarmTask = Task { [weak self] in
            let glossary = await Task.detached(priority: .utility) {
                store.loadTerms()
            }.value
            await MainActor.run { [weak self] in
                guard let self, self.vocabularyMutationGeneration == expectedVocabGen else { return }
                self.cachedUserGlossary = glossary
                if self.state.customVocabularyTerms != glossary {
                    self.state.customVocabularyTerms = glossary
                }
            }
            if shouldPrewarmTTS && !Task.isCancelled {
                async let inputWarm: Void = input.prewarm()
                async let outputWarm: Void = output.prewarm()
                _ = await (inputWarm, outputWarm)
            } else {
                await input.prewarm()
            }
        }
    }

    /// Rebuilds the pre-initialized standby CoreAudio input unit cleanly (e.g. after macOS
    /// sleep/wake or microphone authorization grant) so hotkey startup stays instantaneous.
    public func refreshAudioStandby() {
        let input = self.speechInput
        Task(priority: .utility) {
            await input.refreshAudioStandby()
        }
    }

    public func probeStackHealth() async -> (sttLabel: String, llmLabel: String) {
        let computePref: WhisperComputePreference = state.whisperGPUAccelerationEnabled ? .gpuAccelerated : .pureANE
        let sttStatus = SpeechInputBackendFactory.checkDefaultStatus(
            computePreference: computePref,
            memoryPolicy: memoryPolicy
        )
        let sttLabel = sttStatus.isAvailable ? sttStatus.name : "ANE STT unavailable"

        let llmHealth = await backend.checkHealth()
        let llmLabel: String
        if !state.speechRefinementEnabled {
            llmLabel = "Bypassed (Instant Raw Streaming)"
        } else if llmHealth.isAvailable {
            llmLabel = llmHealth.activeModel.map { "\(llmHealth.backendName) (\($0))" } ?? llmHealth.backendName
        } else {
            llmLabel = "Fast Offline Cleaner (no LLM active)"
        }

        state.activeSpeechBackendName = sttLabel
        state.activeBackendName = llmLabel
        _ = await refreshMemoryUsage()
        return (sttLabel, llmLabel)
    }

    /// Re-probes and swaps default STT/LLM/context backends after new models are downloaded
    /// or compute preferences change. Releases old CoreML models and terminates old
    /// Metal child processes immediately so RAM is reclaimed without restarting Skydive.
    /// Safely no-ops the swap when a dictation/processing session is currently active.
    public func reloadDefaultBackends(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) async -> (sttLabel: String, llmLabel: String) {
        guard !state.isListening && !state.isProcessing else {
            return await probeStackHealth()
        }

        let computePref: WhisperComputePreference = state.whisperGPUAccelerationEnabled ? .gpuAccelerated : .pureANE
        let policy = SkydiveMemoryPolicy.resolve(environment: environment)

        backgroundPrewarmTask?.cancel()
        backgroundPrewarmTask = nil
        windowContextSummaryTask?.cancel()
        windowContextSummaryTask = nil

        let oldSpeech = self.speechInput
        let oldSpeechOutput = self.speechOutput
        let oldBackend = self.backend
        let oldSummarizer = self.windowContextSummarizer

        let sharedMetalExecutor: LiveMetalDirectDecodeExecutor? = policy.shareSingleLLMProcessForContext
            ? LiveMetalDirectDecodeExecutor()
            : nil
        let compositeBackend = CompositeStochasticBackend.makeDefaultMacOSStack(
            environment: environment,
            memoryPolicy: policy,
            sharedMetalExecutor: sharedMetalExecutor
        )
        let newSpeech = SpeechInputBackendFactory.makeDefault(
            environment: environment,
            computePreference: computePref,
            memoryPolicy: policy
        )
        let newSpeechOutput = SpeechOutputBackendFactory.makeDefault(
            environment: environment,
            memoryPolicy: policy
        )
        await newSpeechOutput.applyVoicePreferences(voice: state.speechVoice, speed: state.speechSpeed)
        await newSpeechOutput.applyOutputVolume(state.speechVolume)
        self.state.availableSpeechVoices = SpeechVoiceOption.discoverInstalledVoices(
            in: Supertonic3ANEConfiguration.fromEnvironment(environment)?.voiceStylesDirectoryURL
        )
        let contextBackend: any StochasticModelBackend
        if let ctxCfg = MetalDecodeBackendConfiguration.forContextSummarizer(
            environment: environment,
            memoryPolicy: policy
        ) {
            if let sharedMetalExecutor {
                contextBackend = MetalDirectDecodeBackend(configuration: ctxCfg, executor: sharedMetalExecutor)
            } else {
                contextBackend = MetalDirectDecodeBackend(configuration: ctxCfg)
            }
        } else {
            contextBackend = compositeBackend
        }

        self.backend = compositeBackend
        self.speechInput = newSpeech
        self.speechOutput = newSpeechOutput
        self.state.activeSpeechOutputBackendName = newSpeechOutput.backendName
        self.executionHarness = SkydiveExecutionHarness(backend: compositeBackend)
        self.directDictationHarness = SkydiveExecutionHarness(
            backend: compositeBackend,
            budget: .realtimeDictation
        )
        self.reader = StochasticContentReader(backend: compositeBackend)
        self.windowContextSummarizer = WindowContextSummarizer(
            backend: contextBackend,
            ocrContextProvider: windowOCRContextProvider,
            maxCachedWindows: policy.maxCachedSummaryWindows,
            maxRawCharacters: state.windowContextMaxCharacters
        )

        // Replace curator's ensemble runner so it drops any strong reference to the old speech backend.
        await self.datasetCurator.replaceEnsembleRunner(
            .makeDefaultLocalEnsemble(
                activeSpeechBackend: newSpeech,
                environment: environment,
                memoryPolicy: policy
            )
        )

        // Reclaim old CoreML weights and terminate old LLM subprocesses immediately.
        await oldSpeech.unloadModels()
        await oldSpeechOutput.unloadModels()
        await oldBackend.shutdown()
        await oldSummarizer?.shutdown()

        prewarmSpeechBackend()
        let health = await probeStackHealth()
        SkydiveRuntimeLogger.shared.info(
            "orchestrator",
            "reloaded default backends policy=auto stt=\"\(health.sttLabel)\" llm=\"\(health.llmLabel)\""
        )
        logSessionPerformanceHeader(reason: "reload")
        return health
    }

    // MARK: - FSM Event Dispatch & Effect Interpreter

    @discardableResult
    public func dispatch(_ event: SkydiveFSMEvent) async -> [SkydiveFSMEffect] {
        if case .abortCurrentInsertion = event {
            let plannedEffects = SkydiveControlFSM.reduce(state: fsmContext, event: .abortCurrentInsertion).effects
            _ = await handleAbortCurrentInsertion()
            return plannedEffects
        }

        let previousPhase = fsmContext.phase
        let (nextContext, effects) = SkydiveControlFSM.reduce(state: fsmContext, event: event)
        fsmContext = nextContext
        syncStateFromFSM()
        let dispatchFocusEpoch = activeFocusEpoch

        let transitionRecord = FSMTransitionRecord(
            eventDescription: String(describing: event),
            fromPhase: previousPhase,
            toPhase: nextContext.phase,
            effectsSummary: effects.map { String(describing: $0) }
        )

        // Synchronously invalidate continuous dictation BEFORE any `await` when stopping the mic so
        // no queued speech event, in-flight LLM refinement, or pending paste can run after hotkey stop.
        let isImmediateTransition = effects.contains(.startMicrophone)
            || effects.contains(.stopMicrophone)
            || effects.contains(.stopSpeakingImmediately)
        if effects.contains(.stopMicrophone), activeSessionCaptureMode != .manualToggle {
            invalidateContinuousDictationForImmediateStop()
        }

        // Run immediate hardware transitions BEFORE awaiting the flight-recorder actor
        // so zero actor-hop latency sits between hotkey/barge-in press and audio start/stop.
        if isImmediateTransition {
            for effect in effects {
                await performEffect(effect)
            }
            await flightRecorder.recordFSMTransition(transitionRecord)
            return effects
        }

        await flightRecorder.recordFSMTransition(transitionRecord)
        for effect in effects {
            switch effect {
            case .executeActuator, .submitConfirmedDestructiveCommand:
                guard dispatchFocusEpoch == activeFocusEpoch else { continue }
            default:
                break
            }
            await performEffect(effect)
        }
        return effects
    }

    private func syncStateFromFSM() {
        state.mode = fsmContext.mode
        state.fsmPhase = fsmContext.phase
        state.isListening = fsmContext.micActive
        state.isSpeaking = fsmContext.phase.isSpeaking
        state.isProcessing = fsmContext.phase.isProcessing
        if case .listening(let partial) = fsmContext.phase {
            state.livePartialTranscript = partial
        } else {
            state.livePartialTranscript = ""
        }
        if let err = fsmContext.lastError {
            state.lastError = err
        }
    }

    private func performEffect(_ effect: SkydiveFSMEffect) async {
        switch effect {
        case .startMicrophone:
            await startMicrophoneHardware()

        case .stopMicrophone:
            await stopMicrophoneHardware()

        case .discardBufferedVoiceAndAbortInsertion:
            await speechInput.discardBufferedVoice()

        case .stopSpeakingImmediately:
            let stopEpoch = invalidateReadingSessionSynchronously()
            pendingStopSpeechOutputEpoch = nil
            await speechOutput.stopImmediately()
            if readingEpoch == stopEpoch {
                state.isSpeaking = false
                state.lastOverlayMessage = "Reading interrupted"
            }

        case .runNNPipeline(let rawTranscript):
            _ = await runNNInference(rawTranscript: rawTranscript, attachActiveWindowScreenshot: false)

        case .executeActuator(let routed):
            let workspace = state.workspace
            await executeRoutedAction(routed, workspace: workspace)

        case .submitConfirmedDestructiveCommand:
            do {
                _ = try await textInjector.submitCurrentInput()
                state.lastOverlayMessage = "Submitted confirmed command"
            } catch {
                _ = await dispatch(.actuatorFailed(error.localizedDescription))
            }
        }
    }

    // MARK: - Mode Switching & Listening Controls

    public func setMode(_ newMode: InteractionMode) async {
        guard fsmContext.mode != newMode else { return }
        state.lastOverlayMessage = "Switched to \(newMode.displayName)"
        _ = await dispatch(.setMode(newMode))
    }

    public func toggleMode() async {
        await setMode(fsmContext.mode.toggled)
    }

    /// Global hotkey handler (Option+Space):
    /// Driven purely through `SkydiveControlFSM.reduce(.primaryHotkeyPressed)`.
    public func handlePrimaryHotkey() async {
        _ = await dispatch(.primaryHotkeyPressed)
    }

    /// True whenever Skydive has an active dictation/processing/insertion operation that bare `Escape`
    /// should intercept and abort. Strictly `false` when idle so Escape passes through untouched.
    public var hasAbortableVoiceOrInsertion: Bool {
        fsmContext.hasAbortableVoiceOrInsertion
            || state.isProcessing
            || activeInjectionTask != nil
            || isInsideInference
    }

    /// Performs synchronous Escape-abort invalidation immediately (safe to call directly from the
    /// `CGEventTap` callback before returning) so zero queued speech events, in-flight LLM calls,
    /// or pending cursor insertions can slip through. Keeps the microphone active with a clean slate.
    public func beginImmediateAbort() -> ImmediateAbortToken? {
        guard hasAbortableVoiceOrInsertion else {
            return nil
        }

        activeFocusEpoch &+= 1
        let discardToken = voiceEpochGate.beginDiscard()
        if !fsmContext.micActive {
            // Aborting post-stop finalization (e.g. manual-toggle stopListening still unwinding):
            // permanently invalidate the stopped session epoch so a late transcript arriving after
            // `finishImmediateAbort` returns can NEVER leak through and paste!
            dictationSessionEpoch &+= 1
            activeSessionCaptureMode = nil
        }
        let pendingInjection = activeInjectionTask
        pendingInjection?.cancel()
        rollingContinuityBuffer.clear()
        SkydiveRuntimeLogger.shared.info("orchestrator", "escape abort triggered (mic=\(fsmContext.micActive))")

        let previousPhase = fsmContext.phase
        let (nextContext, effects) = SkydiveControlFSM.reduce(state: fsmContext, event: .abortCurrentInsertion)
        fsmContext = nextContext
        syncStateFromFSM()

        // Also clear manual-toggle post-stop processing where FSM is already `.idle`
        // while `stopMicrophoneHardware` is still awaiting STT finalization.
        state.isProcessing = false
        state.livePartialTranscript = ""
        state.lastError = nil
        state.lastOverlayMessage = fsmContext.micActive ? "Aborted — listening..." : "Aborted"

        let transitionRecord: FSMTransitionRecord? = effects.isEmpty
            ? nil
            : FSMTransitionRecord(
                eventDescription: String(describing: SkydiveFSMEvent.abortCurrentInsertion),
                fromPhase: previousPhase,
                toPhase: nextContext.phase,
                effectsSummary: effects.map { String(describing: $0) }
            )

        return ImmediateAbortToken(
            discardToken: discardToken,
            transitionRecord: transitionRecord,
            cancelledInjectionTask: pendingInjection
        )
    }

    /// Completes the async portion of an Escape abort: unwinds any cancelled injection task
    /// (guaranteeing immediate clipboard restoration), drops all buffered audio & in-flight decodes
    /// in the STT backend without turning off the mic, and re-opens the voice gate for fresh speech.
    public func finishImmediateAbort(token: ImmediateAbortToken) async {
        defer {
            voiceEpochGate.endDiscard(token: token.discardToken)
        }

        if let pendingInjection = token.cancelledInjectionTask {
            _ = try? await pendingInjection.value
            if activeInjectionTask == pendingInjection {
                activeInjectionTask = nil
            }
        }

        await speechInput.discardBufferedVoice()

        if let transitionRecord = token.transitionRecord {
            await flightRecorder.recordFSMTransition(transitionRecord)
        }
    }

    /// Canonical Escape-abort entry point: drops all buffered voice and aborts any in-flight
    /// transcription, refinement, staged destructive command, or cursor insertion while keeping
    /// the microphone active. Returns `false` as a no-op when Skydive is idle.
    @discardableResult
    public func handleAbortCurrentInsertion() async -> Bool {
        guard let token = beginImmediateAbort() else {
            return false
        }
        await finishImmediateAbort(token: token)
        return true
    }

    public func startListening() async {
        await startMicrophoneHardware()
    }

    public func stopListening() async {
        if activeSessionCaptureMode != .manualToggle {
            invalidateContinuousDictationForImmediateStop()
        }
        await stopMicrophoneHardware()
        _ = await dispatch(.micStopped)
    }

    private func invalidateContinuousDictationForImmediateStop() {
        lastStoppedContinuousSessionEpoch = dictationSessionEpoch
        dictationSessionEpoch &+= 1
        activeFocusEpoch &+= 1
        activeInjectionTask?.cancel()
        backgroundContextRefreshTask?.cancel()
        backgroundContextRefreshTask = nil
    }

    public func stopReadingImmediately() async {
        _ = await dispatch(.stopReadingRequested)
    }

    public func confirmDestructiveCommand() async {
        _ = await dispatch(.confirmStagedDestructiveCommand)
    }

    public func cancelDestructiveCommand() async {
        state.lastOverlayMessage = "Cancelled staged command"
        _ = await dispatch(.cancelStagedDestructiveCommand)
    }

    /// Cancels the scheduled unflagged-retention purge task and stops the speech event consumer on shutdown.
    public func cancelRetentionTimer() {
        unflaggedPurgeTask?.cancel()
        unflaggedPurgeTask = nil
    }

    private func ensureSpeechEventPipeline() -> AsyncStream<(dictationEpoch: UInt64, voiceEpoch: UInt64, wasDiscarding: Bool, captureMode: SpeechCaptureMode, event: SpeechInputEvent)>.Continuation {
        if let existing = speechEventContinuation {
            return existing
        }
        let (stream, continuation) = AsyncStream<(dictationEpoch: UInt64, voiceEpoch: UInt64, wasDiscarding: Bool, captureMode: SpeechCaptureMode, event: SpeechInputEvent)>.makeStream()
        speechEventContinuation = continuation
        let barrier = speechEventBarrier
        speechEventConsumerTask = Task { @MainActor [weak self] in
            for await item in stream {
                defer { barrier.leave() }
                guard let self else { continue }
                if item.wasDiscarding || item.voiceEpoch != self.voiceEpochGate.currentEpoch {
                    continue
                }
                if item.captureMode == .manualToggle {
                    guard item.dictationEpoch == self.dictationSessionEpoch else {
                        continue
                    }
                } else {
                    let isCurrentListeningSession = (item.dictationEpoch == self.dictationSessionEpoch) && self.fsmContext.micActive
                    if !isCurrentListeningSession {
                        // Never allow post-stop transcript/paste events from a stopped continuous dictation
                        // session; only allow `.missedSpeechAudio` (which records audio for Flag without pasting).
                        if case .missedSpeechAudio = item.event,
                           item.dictationEpoch == self.lastStoppedContinuousSessionEpoch
                        {
                            // Allowed below: records audio without any cursor injection.
                        } else {
                            continue
                        }
                    }
                }
                let previous = self.isInsideSpeechEventHandler
                self.isInsideSpeechEventHandler = true
                defer { self.isInsideSpeechEventHandler = previous }
                await self.handleSpeechEvent(item.event)
            }
        }
        return continuation
    }

    /// Awaits any in-flight disable-dictation flush (`stopListening`), queued speech events, and
    /// active inference/recording turns so pressing Flag immediately after disabling dictation
    /// deterministically captures the just-finished transcription instead of racing to N-1.
    public func drainPendingDictationWorkBeforeFlagging() async {
        for _ in 0..<8 {
            let needStop = !stopMicrophoneBarrier.isIdle
            let needSpeech = !isInsideSpeechEventHandler && !speechEventBarrier.isIdle
            let needInference = !isInsideInference && !inferenceBarrier.isIdle
            if !needStop && !needSpeech && !needInference {
                break
            }
            if needStop {
                await stopMicrophoneBarrier.waitUntilIdle()
            }
            if !isInsideSpeechEventHandler && !speechEventBarrier.isIdle {
                await speechEventBarrier.waitUntilIdle()
            }
            if !isInsideInference && !inferenceBarrier.isIdle {
                await inferenceBarrier.waitUntilIdle()
            }
        }
    }

    private func scheduleUnflaggedPurgeTimer(for expiresAt: Date?) {
        unflaggedPurgeTask?.cancel()
        unflaggedPurgeTask = nil
        guard let expiresAt, !fsmContext.micActive else { return }

        let now = nowProvider()
        let remaining = max(0.0, expiresAt.timeIntervalSince(now))
        // Add a tiny 25 ms cushion on non-zero waits so wall-clock timers wake strictly at/after expiresAt.
        let sleepNs: UInt64
        if remaining <= 0 {
            sleepNs = 0
        } else {
            let clampedSeconds = min(remaining, 86_400.0)
            sleepNs = UInt64(clampedSeconds * 1_000_000_000.0) + 25_000_000
        }

        unflaggedPurgeTask = Task { @MainActor [weak self] in
            if sleepNs > 0 {
                try? await Task.sleep(nanoseconds: sleepNs)
            }
            guard !Task.isCancelled, let self else { return }
            await self.purgeExpiredUnflaggedTranscriptionsIfNeeded()
        }
    }

    /// Purges expired unflagged audio/transcripts from `InteractionFlightRecorder` and clears
    /// stale transient transcript UI state once the retention grace window has elapsed.
    @discardableResult
    public func purgeExpiredUnflaggedTranscriptionsIfNeeded() async -> UnflaggedPurgeResult {
        let purgeResult = await flightRecorder.purgeExpiredUnflaggedData()
        _ = await refreshRecentTranscriptions()
        if !state.hasFlaggableRecentTranscription {
            state.lastRawTranscript = ""
            state.lastRefinedText = ""
            state.lastInteractionID = nil
            state.lastDecision = nil
            state.lastSafetyVerdict = nil
            if !state.isListening && !state.isProcessing && !state.isSpeaking {
                if state.lastOverlayMessage != "Ready" && state.lastOverlayMessage != "Dictation off" {
                    state.lastOverlayMessage = "Ready"
                }
            }
        }
        scheduleUnflaggedPurgeTimer(for: purgeResult.nextExpirationDate)
        return purgeResult
    }

    /// Refreshes the Menu Bar's recent transcription list (scoped to the active retention grace window)
    /// and flagged dataset curation counts.
    @discardableResult
    public func refreshRecentTranscriptions(limit: Int = 6) async -> [RecentTranscriptionSummary] {
        let entries = await flightRecorder.listRecentGraceWindowInteractions(limit: limit)
        let summaries = entries.map(RecentTranscriptionSummary.init(entry:))
        state.recentTranscriptions = summaries
        let latestFlaggableID = await flightRecorder.latestFlaggableInteractionID()
        state.lastInteractionID = latestFlaggableID
        state.hasFlaggableRecentTranscription = (latestFlaggableID != nil)
        let nextExpiry = await flightRecorder.nextUnflaggedExpirationDate()
        state.unflaggedRetentionExpiresAt = nextExpiry
        if let summary = try? await datasetCurator.summary() {
            state.flaggedDatasetSummary = summary
        }
        if !fsmContext.micActive {
            scheduleUnflaggedPurgeTimer(for: nextExpiry)
        }
        return summaries
    }

    @discardableResult
    public func refreshFlaggedDatasetSummary() async -> FlaggedDatasetSummary {
        let summary = (try? await datasetCurator.summary()) ?? FlaggedDatasetSummary()
        state.flaggedDatasetSummary = summary
        return summary
    }

    /// Instantly flags the latest unexpired transcription as bad, pins its WAV audio & triage bundle into
    /// `~/.skydive/logs/flagged/<id>/`, and automatically adds it to `Benchmarks/transcription_eval.jsonl`
    /// (with copied audio WAV) for future model evaluations.
    /// Returns `nil` as a silent no-op if no transcription remains within the retention grace period
    /// (unless `allowColdStartFallback` is explicitly set to `true`).
    @discardableResult
    public func flagLastInteraction(
        source: FlagTriggerSource,
        note: String? = nil,
        reason: FlagReason = .badTranscription,
        expectedTranscript: String? = nil,
        autoAddToEvalDataset: Bool = true,
        allowColdStartFallback: Bool = false
    ) async -> FlaggedInteractionBundle? {
        await flagTranscription(
            interactionID: nil,
            source: source,
            reason: reason,
            note: note,
            expectedTranscript: expectedTranscript,
            autoAddToEvalDataset: autoAddToEvalDataset,
            allowColdStartFallback: allowColdStartFallback
        )
    }

    /// Flags a specific recorded transcription (or the latest unexpired one when `interactionID == nil`) as a bad
    /// transcription and automatically adds it to the transcription eval dataset (`transcription_eval.jsonl`).
    @discardableResult
    public func flagTranscription(
        interactionID: String?,
        source: FlagTriggerSource,
        reason: FlagReason = .badTranscription,
        note: String? = nil,
        expectedTranscript: String? = nil,
        autoAddToEvalDataset: Bool = true,
        allowColdStartFallback: Bool = false
    ) async -> FlaggedInteractionBundle? {
        await drainPendingDictationWorkBeforeFlagging()
        _ = await purgeExpiredUnflaggedTranscriptionsIfNeeded()

        if interactionID == nil && !allowColdStartFallback {
            let hasFlaggable = await flightRecorder.hasFlaggableRecentInteraction()
            guard hasFlaggable else {
                // Silent no-op after the retention grace period expires (or before any dictation).
                return nil
            }
        }

        let fallbackScreenshot = await screenCapture?.captureFrontmostWindowPNG()
        do {
            let bundle = try await flightRecorder.flagInteraction(
                id: interactionID,
                source: source,
                reason: reason,
                note: note,
                expectedTranscript: expectedTranscript,
                fallbackState: state,
                fallbackScreenshot: fallbackScreenshot,
                autoAddToBenchmarksDirectory: autoAddToEvalDataset ? benchmarksDirectory : nil,
                allowColdStartFallback: allowColdStartFallback
            )
            state.lastFlaggedBundle = bundle
            _ = await refreshRecentTranscriptions()
            if bundle.addedToEvalDataset {
                let countSuffix = bundle.evalDatasetTotalCases.map { " · \($0) eval cases" } ?? ""
                state.lastOverlayMessage = "🚩 Added bad transcription to eval dataset (#\(bundle.shortID)\(countSuffix))"
            } else {
                state.lastOverlayMessage = "🚩 Flagged #\(bundle.shortID) for review"
            }
            return bundle
        } catch PromotionError.noEligibleInteraction {
            // Clean silent no-op when the retention grace period expired before flagging.
            _ = await refreshRecentTranscriptions()
            return nil
        } catch {
            state.lastError = error.localizedDescription
            state.lastOverlayMessage = "Flag failed"
            return nil
        }
    }

    /// Saves or updates the expected ground-truth transcript for a flagged bad transcription,
    /// syncing directly into both the triage bundle and `Benchmarks/transcription_eval.jsonl`.
    @discardableResult
    public func saveExpectedTranscript(
        interactionID: String,
        expectedTranscript: String
    ) async -> FlaggedInteractionBundle? {
        do {
            let bundle = try await flightRecorder.updateExpectedTranscript(
                interactionID: interactionID,
                expectedTranscript: expectedTranscript,
                benchmarksDirectory: benchmarksDirectory
            )
            state.lastFlaggedBundle = bundle
            _ = await refreshRecentTranscriptions()
            state.lastOverlayMessage = "✓ Updated eval ground truth (#\(bundle.shortID))"
            return bundle
        } catch {
            state.lastError = error.localizedDescription
            state.lastOverlayMessage = "Save ground truth failed"
            return nil
        }
    }

    private func startMicrophoneHardware() async {
        activeFocusEpoch &+= 1
        dictationSessionEpoch &+= 1
        voiceEpochGate.resetForNewSession()
        let sessionEpoch = dictationSessionEpoch
        streamedCursorSessionKey = nil
        injectedCountInCurrentSession = 0
        activeFocusResetCount = 0
        activeListeningFocusIdentity = state.workspace.cursor.focusIdentity.isKnown
            ? state.workspace.cursor.focusIdentity
            : nil
        backgroundContextRefreshTask?.cancel()
        backgroundContextRefreshTask = nil
        windowContextSummaryTask?.cancel()
        windowContextSummaryTask = nil

        // Start microphone capture IMMEDIATELY (0 ms I/O wait!).
        // Never block mic open on `osascript` Terminal inspection, Antigravity HTTP/disk scans, or GUI OCR.
        state.lastError = nil
        state.lastOverlayMessage = (state.deliveryMode == .directCursorDictation || fsmContext.mode == .liveHandsFree)
            ? "Listening... (Fn+Space to stop)"
            : "Listening..."

        // Pause retention expiry countdown while dictation is active (Option 3A).
        cancelRetentionTimer()

        // Direct cursor dictation inserts each spoken phrase on VAD pause while active;
        // pressing the hotkey a second time immediately stops dictation with zero post-stop pasting.
        let captureMode: SpeechCaptureMode = (state.deliveryMode == .directCursorDictation || fsmContext.mode == .liveHandsFree)
            ? .continuousVAD
            : .manualToggle
        activeSessionCaptureMode = captureMode
        // Only Mode 2 (continuous live hands-free with simultaneous TTS barge-in) needs VPIO hardware AEC;
        // hotkey dictation uses pre-initialized Direct Input-Only AUHAL (~32–42 ms vs ~1,700–2,100 ms cold VPIO).
        let requireEchoCancellation = (fsmContext.mode == .liveHandsFree)

        let eventContinuation = ensureSpeechEventPipeline()
        let eventBarrier = speechEventBarrier
        let voiceGate = voiceEpochGate

        do {
            try await speechInput.startListening(
                captureMode: captureMode,
                requireEchoCancellation: requireEchoCancellation
            ) { event in
                // Synchronously mark in-flight BEFORE returning to the STT backend so stopListening()
                // + flagLastInteraction() can never race ahead of a delivered transcript, and stamp
                // the live voice epoch so Escape aborts drop stale queued events atomically.
                let stamp = voiceGate.stampEvent()
                eventBarrier.enter()
                eventContinuation.yield((
                    dictationEpoch: sessionEpoch,
                    voiceEpoch: stamp.epoch,
                    wasDiscarding: stamp.isDiscarding,
                    captureMode: captureMode,
                    event: event
                ))
            }
            // Guard against a rapid hotkey double-tap turning the mic off while startListening was awaiting.
            guard fsmContext.micActive, sessionEpoch == dictationSessionEpoch else {
                await speechInput.stopListening(discardPending: captureMode != .manualToggle)
                activeSessionCaptureMode = nil
                let nextExpiry = await flightRecorder.setDictationSessionActive(false)
                state.unflaggedRetentionExpiresAt = nextExpiry
                scheduleUnflaggedPurgeTimer(for: nextExpiry)
                return
            }
            let (next, _) = SkydiveControlFSM.reduce(state: fsmContext, event: .micStarted)
            fsmContext = next
            syncStateFromFSM()

            SkydiveRuntimeLogger.shared.info(
                "orchestrator",
                "mic started mode=\(captureMode.rawValue) stt=\"\(speechInput.backendName)\" refine=\(state.speechRefinementEnabled) focus=\"\(state.workspace.cursor.focusIdentity.displayLabel)\""
            )

            _ = await flightRecorder.setDictationSessionActive(true)
            state.unflaggedRetentionExpiresAt = nil

            // Refresh cursor, terminal tabs, Antigravity sessions, and user glossary asynchronously
            // AFTER the mic is already open (used by downstream LLM Refiner & Intent Router).
            scheduleBackgroundContextRefreshWhileListening()
        } catch {
            activeSessionCaptureMode = nil
            let nextExpiry = await flightRecorder.setDictationSessionActive(false)
            state.unflaggedRetentionExpiresAt = nextExpiry
            scheduleUnflaggedPurgeTimer(for: nextExpiry)
            state.lastOverlayMessage = "Mic error"
            SkydiveRuntimeLogger.shared.error("orchestrator", "mic start failed: \(error.localizedDescription)")
            _ = await dispatch(.micStartFailed(error.localizedDescription))
        }
    }

    private func scheduleBackgroundContextRefreshWhileListening() {
        backgroundContextRefreshTask?.cancel()
        let deliveryMode = state.deliveryMode
        let mode = fsmContext.mode
        let expectedEpoch = activeFocusEpoch
        let store = self.vocabularyStore
        let expectedVocabGen = vocabularyMutationGeneration
        backgroundContextRefreshTask = Task { [weak self] in
            guard let self else { return }
            let glossary = await Task.detached(priority: .utility) {
                store.loadTerms()
            }.value
            guard !Task.isCancelled, self.fsmContext.micActive, self.activeFocusEpoch == expectedEpoch else { return }
            if self.vocabularyMutationGeneration == expectedVocabGen {
                self.cachedUserGlossary = glossary
                if self.state.customVocabularyTerms != glossary {
                    self.state.customVocabularyTerms = glossary
                }
            }

            if deliveryMode == .directCursorDictation {
                let rawCursor = await self.cursorInspector.inspectFocusedCursor()
                guard !Task.isCancelled, self.fsmContext.micActive, self.activeFocusEpoch == expectedEpoch else { return }
                let cursor: CursorContext
                if !rawCursor.bundleIdentifier.isEmpty && self.ignoredFocusBundleIDs.contains(rawCursor.bundleIdentifier) {
                    cursor = self.state.workspace.cursor
                } else {
                    cursor = rawCursor
                }
                if cursor.focusIdentity.isKnown {
                    self.activeListeningFocusIdentity = cursor.focusIdentity
                }
                var updated = self.state.workspace
                let didSwitchFocus = (cursor.focusIdentity != updated.cursor.focusIdentity)
                let now = Date()
                let isStale = now.timeIntervalSince(self.lastTerminalsRefreshAt) > 15.0
                    || (updated.terminalTabs.isEmpty && updated.antigravitySessions.isEmpty)
                let shouldRefreshTerminalContext = (didSwitchFocus && cursor.isTerminalOrAgentPrompt) || isStale
                if shouldRefreshTerminalContext {
                    async let tabs = self.terminalProvider.listTerminalTabs()
                    async let sessions = self.antigravityClient.listSessions(limit: 20, includeArchived: false)
                    updated.terminalTabs = await tabs
                    updated.antigravitySessions = await sessions
                    let refreshedAt = Date()
                    self.lastTerminalsRefreshAt = refreshedAt
                    self.lastSessionsRefreshAt = refreshedAt
                }
                guard !Task.isCancelled, self.fsmContext.micActive, self.activeFocusEpoch == expectedEpoch else { return }
                updated.timestamp = Date()
                updated.mode = mode
                updated.cursor = cursor
                self.state.workspace = updated
                self.scheduleWindowContextSummaryRefresh(workspace: updated, expectedEpoch: expectedEpoch)
            } else {
                let refreshedWorkspace = await self.refreshWorkspaceSnapshot()
                if refreshedWorkspace.cursor.focusIdentity.isKnown {
                    self.activeListeningFocusIdentity = refreshedWorkspace.cursor.focusIdentity
                }
                self.scheduleWindowContextSummaryRefresh(workspace: refreshedWorkspace, expectedEpoch: expectedEpoch)
            }
        }
    }

    private func stopMicrophoneHardware() async {
        stopMicrophoneBarrier.enter()
        defer { stopMicrophoneBarrier.leave() }

        let discardPending = (activeSessionCaptureMode != .manualToggle)
        backgroundContextRefreshTask?.cancel()
        backgroundContextRefreshTask = nil
        if discardPending {
            activeInjectionTask?.cancel()
        }

        let shouldShowStopping = (fsmContext.mode == .guidedHotkey) && !discardPending
        if shouldShowStopping {
            state.isProcessing = true
            state.lastOverlayMessage = "Finishing dictation..."
        } else if discardPending {
            state.isProcessing = false
            state.livePartialTranscript = ""
        }

        // Wait for any already-started cancelled injection task to unwind so no pasting action
        // can possibly remain in flight once hotkey stop finishes.
        if discardPending, let pendingInjection = activeInjectionTask {
            _ = try? await pendingInjection.value
            if activeInjectionTask == pendingInjection {
                activeInjectionTask = nil
            }
        }

        await speechInput.stopListening(discardPending: discardPending)
        SkydiveRuntimeLogger.shared.info("orchestrator", "mic stopped discardPending=\(discardPending)")

        // Drain queued speech events and in-flight inference/recording turns so:
        // - in continuous dictation, stale post-stop transcripts are dropped (zero pasting) while
        //   already-completed interactions settle cleanly before starting the 2-minute grace window;
        // - in manual-toggle mode, the flushed utterance completes before resolving Flag.
        if !isInsideSpeechEventHandler {
            await speechEventBarrier.waitUntilIdle()
        }
        if !isInsideInference {
            await inferenceBarrier.waitUntilIdle()
        }

        streamedCursorSessionKey = nil
        injectedCountInCurrentSession = 0
        rollingContinuityBuffer.clear()
        activeListeningFocusIdentity = nil
        activeSessionCaptureMode = nil
        activeFocusResetCount = 0

        // Option 3A: Start a fresh full grace window (default 2 minutes) from the moment dictation stops.
        let nextExpiry = await flightRecorder.setDictationSessionActive(false)
        _ = await refreshRecentTranscriptions()
        scheduleUnflaggedPurgeTimer(for: nextExpiry)

        if discardPending {
            state.isProcessing = false
            state.livePartialTranscript = ""
            if fsmContext.mode == .guidedHotkey {
                state.lastOverlayMessage = "Dictation off"
            } else if state.lastOverlayMessage.hasPrefix("Streaming")
                || state.lastOverlayMessage.hasPrefix("Listening")
                || state.lastOverlayMessage == "Live listening (VAD ready)..."
            {
                state.lastOverlayMessage = "Ready"
            }
        } else if shouldShowStopping && !fsmContext.phase.isProcessing && state.lastOverlayMessage == "Finishing dictation..." {
            state.isProcessing = false
            state.lastOverlayMessage = "Dictation off"
        } else if state.lastOverlayMessage.hasPrefix("Streaming")
            || state.lastOverlayMessage.hasPrefix("Listening")
            || state.lastOverlayMessage == "Live listening (VAD ready)..."
        {
            state.lastOverlayMessage = "Ready"
        }
    }

    // MARK: - Workspace Snapshot Refresh

    @discardableResult
    public func refreshWorkspaceSnapshot(userQuery: String? = nil) async -> WorkspaceSnapshot {
        async let cursor = cursorInspector.inspectFocusedCursor()
        async let tabs = terminalProvider.listTerminalTabs()
        async let sessions = antigravityClient.listSessions(limit: 20, includeArchived: false)
        async let gui = guiPerception.inspectActiveWindowGUI(userQuery: userQuery, forceOCR: false)

        let guiResult = await gui
        let now = Date()
        let rawCursor = await cursor
        let resolvedCursor: CursorContext
        if !rawCursor.bundleIdentifier.isEmpty
            && ignoredFocusBundleIDs.contains(rawCursor.bundleIdentifier)
            && state.workspace.cursor.focusIdentity.isKnown
        {
            resolvedCursor = state.workspace.cursor
        } else {
            resolvedCursor = rawCursor
        }
        let snapshot = WorkspaceSnapshot(
            timestamp: now,
            mode: fsmContext.mode,
            cursor: resolvedCursor,
            terminalTabs: await tabs,
            antigravitySessions: await sessions,
            guiElements: guiResult.elements,
            guiGroundingTier: guiResult.activeTier
        )
        lastTerminalsRefreshAt = now
        lastSessionsRefreshAt = now
        state.workspace = snapshot
        return snapshot
    }

    // MARK: - Speech Event & Barge-In Handling

    public func handleSpeechEvent(_ event: SpeechInputEvent) async {
        // Strict focus-boundary and Escape-abort isolation: drop any late event emitted while
        // tearing down old audio buffers & decode queues.
        if isResettingFocusTranscription || voiceEpochGate.isDiscarding {
            return
        }

        switch event {
        case .vadSpeechDetected(let detected):
            if detected {
                let outputIsSpeaking = await speechOutput.isSpeaking
                if outputIsSpeaking && !fsmContext.phase.isSpeaking {
                    // Sync FSM phase if TTS started externally before VAD fired.
                    let (synced, _) = SkydiveControlFSM.reduce(state: fsmContext, event: .readingStarted(headline: "Reading"))
                    fsmContext = synced
                }
            }
            _ = await dispatch(.vadSpeechDetected(detected))

        case .partialTranscript(let partial):
            guard fsmContext.micActive || activeSessionCaptureMode == .manualToggle else { return }
            _ = await dispatch(.partialTranscript(partial))

        case .finalTranscript(let rawText):
            guard fsmContext.micActive || activeSessionCaptureMode == .manualToggle else { return }
            _ = await dispatch(.finalTranscript(rawText))

        case .missedSpeechAudio(let wavData):
            SkydiveRuntimeLogger.shared.info("orchestrator", "missed speech audio bytes=\(wavData.count)")
            await recordMissedSpeechAudio(wavData)

        case .error(let message):
            SkydiveRuntimeLogger.shared.error("orchestrator", "speech input error: \(message)")
            state.lastError = message
            state.lastOverlayMessage = "Speech input error"
            if fsmContext.micActive {
                invalidateContinuousDictationForImmediateStop()
                activeListeningFocusIdentity = nil
                activeSessionCaptureMode = nil
                activeFocusResetCount = 0
                await speechInput.stopListening(discardPending: true)
                _ = await dispatch(.micStartFailed(message))
                let nextExpiry = await flightRecorder.setDictationSessionActive(false)
                state.unflaggedRetentionExpiresAt = nextExpiry
                scheduleUnflaggedPurgeTimer(for: nextExpiry)
            }
        }
    }

    /// Records audible speech whose ASR returned empty text into the ephemeral retention window
    /// (without injecting anything at the cursor) so pressing Flag captures the missed WAV audio
    /// instead of silently falling back to an older transcription.
    private func recordMissedSpeechAudio(_ wavData: Data) async {
        guard !wavData.isEmpty else { return }
        let capturedAudio = await speechInput.consumeCapturedAudio()
        let recorded = await flightRecorder.recordInteraction(
            mode: fsmContext.mode,
            activeLLMBackend: backend.backendName,
            activeSTTBackend: speechInput.backendName,
            workspace: state.workspace,
            rawTranscript: "",
            refinedSpeech: nil,
            routedAction: RoutedSkydiveAction(
                decision: SkydiveIntentDecision(
                    action: .noOp,
                    overlayMessage: fsmContext.micActive ? "Streaming dictation live..." : "Dictation off",
                    reasoningSummary: "Captured audible speech whose ASR returned empty text."
                ),
                safety: CommandSafetyVerdict(effectiveSubmit: false)
            ),
            readingSynthesis: nil,
            actuatorSummary: "Audio captured, but ASR returned empty transcript",
            errorMessage: nil,
            latenciesMs: InteractionLatencyBreakdown(),
            audioWAVData: wavData,
            rawMicWAVData: capturedAudio?.rawMicWAV,
            systemOutputWAVData: capturedAudio?.systemOutputWAV,
            audioCaptureDiagnostics: capturedAudio?.diagnostics,
            windowPNGData: nil,
            harnessSpans: []
        )
        state.lastInteractionID = recorded.interactionID
        state.lastRawTranscript = ""
        state.lastRefinedText = ""
        _ = await refreshRecentTranscriptions()
    }

    // MARK: - Core Stochastic Pipeline

    @discardableResult
    public func processUtterance(
        _ rawTranscript: String,
        attachActiveWindowScreenshot: Bool = false
    ) async -> RoutedSkydiveAction {
        let trimmed = rawTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return RoutedSkydiveAction(
                decision: SkydiveIntentDecision(action: .noOp, overlayMessage: "Empty utterance"),
                safety: CommandSafetyVerdict(effectiveSubmit: false)
            )
        }

        // Intercept spoken "flag that" / "flag bug" BEFORE recording a new turn so the immediately
        // preceding defective interaction is what gets flagged!
        let normalizedFlagCheck = trimmed
            .lowercased()
            .trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespacesAndNewlines))
        if Self.spokenFlagCommands.contains(normalizedFlagCheck) || normalizedFlagCheck.hasPrefix("flag that ") {
            let note = normalizedFlagCheck.hasPrefix("flag that ")
                ? String(trimmed.dropFirst("flag that ".count))
                : nil
            _ = await flagLastInteraction(source: .voiceCommand, note: note)
            return RoutedSkydiveAction(
                decision: SkydiveIntentDecision(action: .noOp, overlayMessage: state.lastOverlayMessage, reasoningSummary: "Flagged previous interaction by voice."),
                safety: CommandSafetyVerdict(effectiveSubmit: false)
            )
        }

        // Snapshot this utterance's captured audio & STT perf metrics IMMEDIATELY before LLM refinement
        // / actuator latency so rapid follow-up speech can never overwrite this interaction's data.
        let capturedAudio = await speechInput.consumeCapturedAudio()
        let capturedSTTPerf = await speechInput.consumeLastUtterancePerfMetrics()

        // If awaiting destructive confirmation and user speaks explicit confirm/cancel, let FSM handle it.
        if case .awaitingDestructiveConfirmation = fsmContext.phase {
            let (next, effects) = SkydiveControlFSM.reduce(state: fsmContext, event: .finalTranscript(trimmed))
            if effects.contains(.submitConfirmedDestructiveCommand) || !effects.contains(.runNNPipeline(rawTranscript: trimmed)) {
                fsmContext = next
                syncStateFromFSM()
                for eff in effects {
                    await performEffect(eff)
                }
                let action: IntentActionKind = effects.contains(.submitConfirmedDestructiveCommand) ? .submitInput : .noOp
                return RoutedSkydiveAction(
                    decision: SkydiveIntentDecision(action: action, overlayMessage: state.lastOverlayMessage),
                    safety: CommandSafetyVerdict(effectiveSubmit: action == .submitInput)
                )
            }
        }

        let (inferringState, preEffects) = SkydiveControlFSM.reduce(state: fsmContext, event: .finalTranscript(trimmed))
        fsmContext = inferringState
        syncStateFromFSM()
        for eff in preEffects where eff == .stopSpeakingImmediately {
            await performEffect(eff)
        }

        return await runNNInference(
            rawTranscript: trimmed,
            attachActiveWindowScreenshot: attachActiveWindowScreenshot,
            preCapturedAudio: capturedAudio,
            preCapturedSTTPerf: capturedSTTPerf
        )
    }

    private func runNNInference(
        rawTranscript: String,
        attachActiveWindowScreenshot: Bool,
        preCapturedAudio: CapturedUtteranceAudio? = nil,
        preCapturedSTTPerf: STTUtterancePerfSnapshot? = nil
    ) async -> RoutedSkydiveAction {
        inferenceBarrier.enter()
        let previousInsideInference = isInsideInference
        isInsideInference = true
        defer {
            isInsideInference = previousInsideInference
            inferenceBarrier.leave()
        }

        let clock = ContinuousClock()
        let totalStart = clock.now
        let inferenceEpoch = activeFocusEpoch

        func droppedForFocusSwitchAction(_ reason: String) -> RoutedSkydiveAction {
            SkydiveRuntimeLogger.shared.info("orchestrator", "dropped utterance: \(reason)")
            return RoutedSkydiveAction(
                decision: SkydiveIntentDecision(
                    action: .noOp,
                    overlayMessage: fsmContext.micActive ? "Listening..." : "Ready",
                    reasoningSummary: reason
                ),
                safety: CommandSafetyVerdict(effectiveSubmit: false)
            )
        }

        let effectiveRawTranscript = rawTranscript.trimmingCharacters(in: .whitespacesAndNewlines)

        state.lastRawTranscript = effectiveRawTranscript
        state.lastError = nil
        let capturedAudio: CapturedUtteranceAudio?
        if let preCapturedAudio {
            capturedAudio = preCapturedAudio
        } else {
            capturedAudio = await speechInput.consumeCapturedAudio()
        }
        let capturedWAV = capturedAudio?.utteranceWAV
        let sttPerf: STTUtterancePerfSnapshot?
        if let preCapturedSTTPerf {
            sttPerf = preCapturedSTTPerf
        } else {
            sttPerf = await speechInput.consumeLastUtterancePerfMetrics()
        }
        let dispatchHopMs: Double
        if let emitted = sttPerf?.emittedAtUptimeSeconds {
            dispatchHopMs = max(0.0, (CFAbsoluteTimeGetCurrent() - emitted) * 1000.0)
        } else {
            dispatchHopMs = 0.0
        }

        let cursorStart = clock.now
        let workspace: WorkspaceSnapshot
        if state.deliveryMode == .directCursorDictation {
            let rawCursor = await cursorInspector.inspectFocusedCursor()
            guard inferenceEpoch == activeFocusEpoch else {
                return droppedForFocusSwitchAction("Dropped stale utterance after focus switched during cursor check.")
            }
            let cursor: CursorContext
            if !rawCursor.bundleIdentifier.isEmpty
                && ignoredFocusBundleIDs.contains(rawCursor.bundleIdentifier)
                && state.workspace.cursor.focusIdentity.isKnown
            {
                cursor = state.workspace.cursor
            } else {
                cursor = rawCursor
            }
            // Race-free focus isolation: if the user already moved focus to a different window/terminal
            // BEFORE macOS delivered the AX/NSWorkspace focus notification, this utterance was recorded in
            // the PREVIOUS window — drop it cleanly and reset STT for the new focus instead of leaking it!
            if fsmContext.micActive,
               let recordedFocus = activeListeningFocusIdentity,
               recordedFocus.isKnown,
               cursor.focusIdentity.isKnown,
               cursor.focusIdentity != recordedFocus
            {
                await handleFocusChange(
                    FocusChangeEvent(
                        trigger: .focusedWindowChanged,
                        bundleIdentifier: cursor.bundleIdentifier,
                        appName: cursor.appName
                    )
                )
                return droppedForFocusSwitchAction("Dropped utterance recorded in '\(recordedFocus.displayLabel)' after focus switched to '\(cursor.focusIdentity.displayLabel)'.")
            }
            var updated = state.workspace
            updated.timestamp = Date()
            updated.mode = fsmContext.mode
            updated.cursor = cursor
            state.workspace = updated
            workspace = updated
        } else {
            workspace = await refreshWorkspaceSnapshot(userQuery: effectiveRawTranscript)
            guard inferenceEpoch == activeFocusEpoch else {
                return droppedForFocusSwitchAction("Dropped stale utterance after focus switched during workspace refresh.")
            }
            if fsmContext.micActive,
               let recordedFocus = activeListeningFocusIdentity,
               recordedFocus.isKnown,
               workspace.cursor.focusIdentity.isKnown,
               workspace.cursor.focusIdentity != recordedFocus
            {
                await handleFocusChange(
                    FocusChangeEvent(
                        trigger: .focusedWindowChanged,
                        bundleIdentifier: workspace.cursor.bundleIdentifier,
                        appName: workspace.cursor.appName
                    )
                )
                return droppedForFocusSwitchAction("Dropped utterance recorded in '\(recordedFocus.displayLabel)' after focus switched to '\(workspace.cursor.focusIdentity.displayLabel)'.")
            }
        }
        let cursorInspectMs = Self.elapsedMs(since: cursorStart, clock: clock)

        let refineStart = clock.now
        let refined: RefinedSpeechResult
        var spans: [HarnessStepSpan] = []
        var ocrContextMs = 0.0

        if state.deliveryMode == .directCursorDictation && !state.speechRefinementEnabled {
            let cleanRaw = effectiveRawTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
            refined = RefinedSpeechResult(
                rawText: effectiveRawTranscript,
                cleanedText: cleanRaw,
                isMeaningfulSpeech: !cleanRaw.isEmpty,
                removedFillersCount: 0,
                detectedSelfCorrection: false,
                usedOfflineFallback: false
            )
        } else {
            let activeHarness: any ExecutionHarnessProtocol = (state.deliveryMode == .directCursorDictation)
                ? directDictationHarness
                : executionHarness
            var refineWorkspace = workspace
            if refineWorkspace.cursor.precedingText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                let continuity = rollingContinuityBuffer.recentText(
                    for: refineWorkspace.cursor.focusIdentity.sessionKey
                )
                if !continuity.isEmpty {
                    refineWorkspace.cursor.precedingText = continuity
                }
            }
            var focusedContext = currentFocusedWindowContext(for: refineWorkspace)
            if let summarizer = windowContextSummarizer,
               let cached = await summarizer.cachedSummary(for: refineWorkspace.cursor.focusIdentity.sessionKey),
               !cached.asrInitialContext.isEmpty
            {
                focusedContext = focusedContext.isEmpty
                    ? cached.asrInitialContext
                    : "\(cached.asrInitialContext)\n\(focusedContext)"
            }
            if focusedContext.split(whereSeparator: \.isWhitespace).count < 20 {
                let ocrStart = clock.now
                let ocrContext = await windowOCRContextProvider.resolveOCRContextIfNeeded(
                    windowID: refineWorkspace.cursor.windowID,
                    windowBounds: refineWorkspace.cursor.windowBounds,
                    cursorBounds: refineWorkspace.cursor.elementBounds,
                    focusSessionKey: refineWorkspace.cursor.focusIdentity.sessionKey,
                    existingContextText: focusedContext
                )
                ocrContextMs = Self.elapsedMs(since: ocrStart, clock: clock)
                if !ocrContext.isEmpty {
                    refineWorkspace.cursor.surroundingText = ocrContext
                    focusedContext = currentFocusedWindowContext(for: refineWorkspace)
                }
            }
            let (harnessRefined, refineSpan) = await activeHarness.refineSpeech(
                rawTranscript: effectiveRawTranscript,
                cursor: refineWorkspace.cursor,
                vocabulary: currentContextualVocabulary(for: refineWorkspace),
                focusedWindowContext: focusedContext
            )
            refined = harnessRefined
            spans.append(refineSpan)
        }
        let refineMs = Self.elapsedMs(since: refineStart, clock: clock)
        // Strict epoch guard: if focus switched while LLM speech refinement was running,
        // abandon this stale utterance completely so it can NEVER be injected into the new focus!
        guard inferenceEpoch == activeFocusEpoch else {
            return droppedForFocusSwitchAction("Dropped stale utterance after focus switched during speech refinement.")
        }
        state.lastRefinedText = refined.cleanedText

        var imageAttachment: ImageAttachmentPayload?
        let routed: RoutedSkydiveAction
        let routeMs: Double

        if state.deliveryMode == .directCursorDictation {
            let routeStart = clock.now
            let decision: SkydiveIntentDecision
            if refined.isMeaningfulSpeech && !refined.cleanedText.isEmpty {
                let cursorKey = workspace.cursor.focusIdentity.sessionKey
                let sameCursor = (streamedCursorSessionKey == cursorKey) && injectedCountInCurrentSession > 0
                let formattedChunk = StreamingChunkSpacer.formatChunk(
                    refined.cleanedText,
                    hasPreviousChunkInSession: sameCursor
                )
                streamedCursorSessionKey = cursorKey
                injectedCountInCurrentSession += 1

                let targetLabel = workspace.cursor.appName.isEmpty ? "cursor" : workspace.cursor.appName
                decision = SkydiveIntentDecision(
                    action: .dictate,
                    dictationText: formattedChunk,
                    requestSubmit: false,
                    overlayMessage: fsmContext.micActive ? "Streamed -> \(targetLabel) (listening...)" : "Inserted into \(targetLabel)",
                    reasoningSummary: state.speechRefinementEnabled
                        ? "Direct cursor dictation mode refined and streamed speech into the active cursor."
                        : "Direct cursor dictation mode streamed raw STT directly into the active cursor (LLM bypassed)."
                )
            } else {
                decision = SkydiveIntentDecision(
                    action: .noOp,
                    overlayMessage: fsmContext.micActive ? "Streaming dictation live..." : "Ignored silence/filler",
                    reasoningSummary: "Speech refiner determined utterance was non-meaningful filler."
                )
            }
            routed = RoutedSkydiveAction(
                decision: decision,
                safety: CommandSafetyVerdict(effectiveSubmit: false),
                usedOfflineFallback: refined.usedOfflineFallback
            )
            routeMs = Self.elapsedMs(since: routeStart, clock: clock)
        } else {
            if attachActiveWindowScreenshot,
               let frontWindowID = workspace.terminalTabs.first(where: \.isFrontmost)?.windowID
            {
                imageAttachment = await screenCapture?.captureWindowPNG(windowID: frontWindowID)
            }

            let routeStart = clock.now
            let (agentRouted, routeSpan) = await executionHarness.routeIntent(
                rawTranscript: effectiveRawTranscript,
                refinedSpeech: refined,
                workspace: workspace,
                screenAttachment: imageAttachment
            )
            routed = agentRouted
            routeMs = Self.elapsedMs(since: routeStart, clock: clock)
            spans.append(routeSpan)
        }

        // Final pre-actuation epoch guard: if focus switched during intent routing or screenshot capture,
        // drop the stale decision completely without touching the new window's cursor or flight recorder!
        guard inferenceEpoch == activeFocusEpoch else {
            return droppedForFocusSwitchAction("Dropped stale utterance after focus switched during intent routing.")
        }

        state.lastDecision = routed.decision
        state.lastSafetyVerdict = routed.safety
        state.lastOverlayMessage = routed.decision.overlayMessage.isEmpty ? routed.decision.action.rawValue : routed.decision.overlayMessage

        let actuatorStart = clock.now
        lastTurnInjectionMethod = nil
        lastTurnInjectionError = nil
        _ = await dispatch(.nnInferenceSucceeded(refined: refined, routed: routed))
        if (routed.decision.action == .dictate || routed.decision.action == .submitInput),
           inferenceEpoch != activeFocusEpoch
        {
            return droppedForFocusSwitchAction("Cancelled paste after dictation stopped or focus switched.")
        }
        let actuatorMs = Self.elapsedMs(since: actuatorStart, clock: clock)
        let totalMs = Self.elapsedMs(since: totalStart, clock: clock)

        var turnParts: [String] = [
            String(format: "turn app=\"%@\" action=%@", workspace.cursor.appName, routed.decision.action.rawValue),
        ]
        if let method = lastTurnInjectionMethod {
            turnParts.append("method=\(method.rawValue)")
        }
        if let injErr = lastTurnInjectionError {
            turnParts.append("err=\"\(injErr)\"")
        }
        turnParts.append(
            String(
                format: "raw=\"%@\" refined=\"%@\" refineMs=%.0f actMs=%.0f totalMs=%.0f",
                effectiveRawTranscript,
                refined.cleanedText,
                refineMs,
                actuatorMs,
                totalMs
            )
        )
        SkydiveRuntimeLogger.shared.info("orchestrator", turnParts.joined(separator: " "))

        let recordStart = clock.now
        let recorded = await flightRecorder.recordInteraction(
            mode: fsmContext.mode,
            activeLLMBackend: backend.backendName,
            activeSTTBackend: speechInput.backendName,
            workspace: workspace,
            rawTranscript: effectiveRawTranscript,
            refinedSpeech: refined,
            routedAction: routed,
            readingSynthesis: nil,
            actuatorSummary: state.lastOverlayMessage,
            errorMessage: state.lastError,
            latenciesMs: InteractionLatencyBreakdown(
                refineMs: refineMs,
                routeMs: routeMs,
                actuatorMs: actuatorMs,
                totalMs: totalMs
            ),
            audioWAVData: capturedWAV,
            rawMicWAVData: capturedAudio?.rawMicWAV,
            systemOutputWAVData: capturedAudio?.systemOutputWAV,
            audioCaptureDiagnostics: capturedAudio?.diagnostics,
            windowPNGData: imageAttachment?.pngData,
            harnessSpans: spans
        )
        state.lastInteractionID = recorded.interactionID
        _ = await refreshRecentTranscriptions()
        let recordAndRefreshMs = Self.elapsedMs(since: recordStart, clock: clock)

        let sttWallMs = sttPerf?.sttWallMs ?? 0.0
        let hangoverMs = sttPerf?.hangoverDurationMs ?? 0.0
        let endToEndPostVadMs = sttWallMs + dispatchHopMs + cursorInspectMs + refineMs + routeMs + actuatorMs
        let perceivedTotalMs = hangoverMs + endToEndPostVadMs
        let wordCount = effectiveRawTranscript.split(whereSeparator: \.isWhitespace).count
        let charCount = effectiveRawTranscript.count

        if refineMs >= 1.0 {
            state.lastTurnPerfSummary = String(
                format: "%.0f ms (STT %.0f · Ref %.0f · Act %.0f)",
                endToEndPostVadMs, sttWallMs, refineMs, actuatorMs
            )
        } else {
            state.lastTurnPerfSummary = String(
                format: "%.0f ms (STT %.0f · Act %.0f)",
                endToEndPostVadMs, sttWallMs, actuatorMs
            )
        }

        SkydivePerformanceLogger.shared.recordTurnEndToEnd(
            TurnEndToEndPerfPayload(
                appName: workspace.cursor.appName,
                deliveryMode: state.deliveryMode.rawValue,
                speechRefinementEnabled: state.speechRefinementEnabled,
                injectionMethod: lastTurnInjectionMethod?.rawValue ?? "none",
                wordCount: wordCount,
                charCount: charCount,
                sttEngine: sttPerf?.engine ?? "unknown",
                sttComputeMode: sttPerf?.computeMode ?? (state.whisperGPUAccelerationEnabled ? "gpu" : "ane"),
                preEncodeHit: sttPerf?.preEncodeHit ?? false,
                usedSpecVerify: sttPerf?.usedSpecVerify ?? false,
                audioDurationSec: sttPerf?.audioDurationSec ?? 0.0,
                hangoverDurationMs: hangoverMs,
                sttWallMs: sttWallMs,
                dispatchHopMs: dispatchHopMs,
                cursorInspectMs: cursorInspectMs,
                ocrContextMs: ocrContextMs,
                refineMs: refineMs,
                routeMs: routeMs,
                actuatorMs: actuatorMs,
                recordAndRefreshMs: recordAndRefreshMs,
                orchestratorTotalMs: totalMs,
                endToEndPostVadMs: endToEndPostVadMs,
                perceivedTotalMs: perceivedTotalMs
            ),
            pressure: .capture(childPIDs: state.memoryUsage?.childProcessIDs ?? [])
        )
        return routed
    }

    private static func elapsedMs(since start: ContinuousClock.Instant, clock: ContinuousClock) -> Double {
        let d = clock.now - start
        return Double(d.components.seconds) * 1000.0 + Double(d.components.attoseconds) / 1e15
    }

    // MARK: - Direct UI / CLI Actions

    public func focusTerminalTab(_ tab: TerminalTabSnapshot) async {
        if let rect = await terminalProvider.focusWindow(
            windowID: tab.windowID,
            tabIndex: tab.tabIndex,
            appBundleID: tab.appBundleID
        ) {
            emitHighlight(rect: rect, label: tab.displayTitle)
        }
        state.lastOverlayMessage = "Focused \(tab.displayTitle)"
        await handleFocusChange(
            FocusChangeEvent(
                trigger: .focusedWindowChanged,
                bundleIdentifier: tab.appBundleID,
                appName: tab.appName
            ),
            forceTerminalRefresh: true
        )
    }

    public func openAntigravitySessionInTerminal(_ session: AntigravitySessionSnapshot) async {
        let cmd = antigravityClient.buildResumeCommand(conversationID: session.id)
        do {
            try await terminalProvider.openCommandInNewTerminalTab(command: cmd)
            state.lastOverlayMessage = "Opened \(session.displayName)"
        } catch {
            state.lastError = error.localizedDescription
            state.lastOverlayMessage = "Failed to open session"
        }
    }

    @discardableResult
    public func readSourceAloud(
        source: ReadingSourceKind,
        style: ReadingStyleKind = .conciseSummary,
        conversationID: String? = nil,
        windowID: Int? = nil,
        userQuestion: String? = nil,
        speakAudio: Bool = true
    ) async -> ReadingSynthesisOutput {
        let myEpoch: UInt64?
        if speakAudio {
            readingEpoch &+= 1
            let epoch = readingEpoch
            myEpoch = epoch
            isReadingStartupInFlight = true
        } else {
            myEpoch = nil
        }
        defer {
            if let myEpoch, readingEpoch == myEpoch {
                isReadingStartupInFlight = false
            }
        }

        let workspace = await refreshWorkspaceSnapshot(userQuery: userQuestion)
        if let myEpoch, readingEpoch != myEpoch {
            return ReadingSynthesisOutput(spokenText: "", headline: "Reading stopped", hasUrgentQuestionOrError: false)
        }
        let synthesis = await reader.synthesize(
            sourceKind: source,
            style: style,
            workspace: workspace,
            targetConversationID: conversationID,
            targetWindowID: windowID,
            userQuestion: userQuestion
        )
        if let myEpoch, readingEpoch != myEpoch {
            return synthesis
        }
        state.lastOverlayMessage = synthesis.headline
        if speakAudio {
            await startSpeakingText(
                synthesis.spokenText,
                headline: synthesis.headline,
                expectedEpoch: myEpoch,
                selectionSignature: nil
            )
        }
        return synthesis
    }

    private var isSpeakingPhase: Bool {
        if case .speaking = fsmContext.phase { return true }
        return false
    }

    /// True whenever Reader Mode or spoken output is actively playing, starting up, or armed for auto-read.
    public var isReadingActiveOrStarting: Bool {
        state.isSpeaking || isSpeakingPhase || isReadingStartupInFlight || state.isAutoReadSelectionEnabled
    }

    /// Disarms Auto-Read Selection Mode, cancels any pending selection probe, and tears down live observers.
    public func stopSelectionMonitoring() {
        state.isAutoReadSelectionEnabled = false
        activeAutoReadProbeTask?.cancel()
        activeAutoReadProbeTask = nil
        autoReadProbeGeneration &+= 1
        lastAutoReadSignature = nil
        selectionObserver?.stopObserving()
    }

    private func selectionSignatureMatches(
        _ lhs: (appName: String, text: String),
        appName: String,
        text: String
    ) -> Bool {
        lhs.text == text && (lhs.appName == appName || lhs.appName.isEmpty || appName.isEmpty)
    }

    @discardableResult
    private func invalidateReadingSessionSynchronously() -> UInt64 {
        let wasReadingActive = state.isSpeaking || isSpeakingPhase || isReadingStartupInFlight
        if wasReadingActive, let activeSelection = activeReadingSelectionSignature {
            droppedAbortedSelectionSignature = activeSelection
        }
        activeReadingSelectionSignature = nil
        activeSpeechOwnerEpoch = nil
        readingEpoch &+= 1
        isReadingStartupInFlight = false
        stopSelectionMonitoring()
        activeReadCaptureTask?.cancel()
        activeReadCaptureTask = nil
        speakingMonitorTask?.cancel()
        speakingMonitorTask = nil
        state.isSpeaking = false
        if let syncStoppable = speechOutput as? any MainActorSynchronouslyStoppableSpeechOutput {
            syncStoppable.stopSynchronouslyForImmediateAbort()
        }
        return readingEpoch
    }

    /// Performs synchronous Reader-Mode stop invalidation immediately (safe to call directly from
    /// the `CGEventTap` callback before returning) so pressing the read hotkey again during capture,
    /// startup, or playback always stops reading cleanly without restarting.
    public func beginImmediateStopReadingIfActive() -> ImmediateStopReadingToken? {
        guard isReadingActiveOrStarting else {
            return nil
        }
        let previousPhase = fsmContext.phase
        let wasSpeakingPhase = isSpeakingPhase
        let stopEpoch = invalidateReadingSessionSynchronously()
        pendingStopSpeechOutputEpoch = stopEpoch
        var record: FSMTransitionRecord?
        if wasSpeakingPhase {
            let (nextContext, _) = SkydiveControlFSM.reduce(state: fsmContext, event: .ttsFinished)
            fsmContext = nextContext
            syncStateFromFSM()
            record = FSMTransitionRecord(
                eventDescription: String(describing: SkydiveFSMEvent.stopReadingRequested),
                fromPhase: previousPhase,
                toPhase: nextContext.phase,
                effectsSummary: [String(describing: SkydiveFSMEffect.stopSpeakingImmediately)]
            )
        }
        state.lastOverlayMessage = "Reading stopped"
        return ImmediateStopReadingToken(stopEpoch: stopEpoch, transitionRecord: record)
    }

    /// Completes the async portion of a synchronous Reader-Mode stop.
    public func finishImmediateStopReading(token: ImmediateStopReadingToken) async {
        if pendingStopSpeechOutputEpoch == token.stopEpoch {
            pendingStopSpeechOutputEpoch = nil
            if activeSpeechOwnerEpoch == nil {
                await speechOutput.stopImmediately()
            }
        }
        if let record = token.transitionRecord {
            await flightRecorder.recordFSMTransition(record)
        }
        if readingEpoch == token.stopEpoch {
            state.isSpeaking = false
            state.lastOverlayMessage = "Reading stopped"
        }
        SkydiveRuntimeLogger.shared.info("reader", "read_selected_text stopped")
    }

    /// Stops any active Reader Mode or spoken output immediately.
    public func stopReadingAloud() async {
        if let token = beginImmediateStopReadingIfActive() {
            await finishImmediateStopReading(token: token)
            return
        }
        let stopEpoch = invalidateReadingSessionSynchronously()
        pendingStopSpeechOutputEpoch = nil
        await speechOutput.stopImmediately()
        if readingEpoch == stopEpoch {
            state.isSpeaking = false
            state.lastOverlayMessage = "Reading stopped"
        }
        SkydiveRuntimeLogger.shared.info("reader", "read_selected_text stopped")
    }

    /// Sets the active TTS voice immediately across backends (zero reload) and optionally persists it.
    public func setSpeechVoice(
        _ voice: String,
        persistTo defaults: UserDefaults? = SkydivePreferences.sharedStore()
    ) {
        let normalized = SpeechOutputPreferences.normalizeVoice(voice)
        state.speechVoice = normalized
        if let defaults {
            SpeechOutputPreferences.persistVoice(normalized, to: defaults)
        }
        let speed = state.speechSpeed
        state.lastOverlayMessage = "Voice set to \(normalized)"
        SkydiveRuntimeLogger.shared.info("tts", "voice -> \(normalized) speed=\(String(format: "%.2f", speed))")
        Task { @MainActor [weak self] in
            guard let self else { return }
            await self.speechOutput.applyVoicePreferences(voice: normalized, speed: speed)
            self.state.activeSpeechOutputBackendName = self.speechOutput.backendName
        }
    }

    /// Sets the active TTS speaking speed immediately across backends (zero reload) and optionally persists it.
    public func setSpeechSpeed(
        _ speed: Float,
        persistTo defaults: UserDefaults? = SkydivePreferences.sharedStore()
    ) {
        let clamped = SpeechOutputPreferences.clampSpeed(speed)
        state.speechSpeed = clamped
        if let defaults {
            SpeechOutputPreferences.persistSpeed(clamped, to: defaults)
        }
        let voice = state.speechVoice
        let label = String(format: "%.2fx", clamped)
        state.lastOverlayMessage = "Voice speed set to \(label)"
        SkydiveRuntimeLogger.shared.info("tts", "speed -> \(label) voice=\(voice)")
        Task { @MainActor [weak self] in
            guard let self else { return }
            await self.speechOutput.applyVoicePreferences(voice: voice, speed: clamped)
            self.state.activeSpeechOutputBackendName = self.speechOutput.backendName
        }
    }

    /// Sets the active TTS reading volume (0.0–1.0) live across backends and optionally persists it.
    public func setSpeechVolume(
        _ volume: Float,
        persistTo defaults: UserDefaults? = SkydivePreferences.sharedStore()
    ) {
        let clamped = SpeechOutputPreferences.clampVolume(volume)
        state.speechVolume = clamped
        if let defaults {
            SpeechOutputPreferences.persistVolume(clamped, to: defaults)
        }
        let pct = Int((clamped * 100.0).rounded())
        state.lastOverlayMessage = "Reading volume set to \(pct)%"
        SkydiveRuntimeLogger.shared.info("tts", "volume -> \(pct)%")
        Task { @MainActor [weak self] in
            guard let self else { return }
            await self.speechOutput.applyOutputVolume(clamped)
        }
    }

    /// Toggles a short spoken preview using the currently selected voice & speed.
    public func previewSpeechVoice() async {
        if isReadingActiveOrStarting {
            await stopReadingAloud()
            return
        }
        readingEpoch &+= 1
        let myEpoch = readingEpoch
        isReadingStartupInFlight = true
        defer {
            if readingEpoch == myEpoch {
                isReadingStartupInFlight = false
            }
        }
        let outputSpeaking = await speechOutput.isSpeaking
        guard readingEpoch == myEpoch else { return }
        if outputSpeaking {
            await stopReadingAloud()
            return
        }
        let voice = state.speechVoice
        let speed = state.speechSpeed
        await speechOutput.applyVoicePreferences(voice: voice, speed: speed)
        guard readingEpoch == myEpoch else { return }
        state.activeSpeechOutputBackendName = speechOutput.backendName
        let sample = String(format: "Skydive voice %@, speaking at %.2f speed.", voice, speed)
        await startSpeakingText(sample, headline: "Voice Preview (\(voice))", expectedEpoch: myEpoch)
    }

    private func startSpeakingText(
        _ text: String,
        headline: String,
        expectedEpoch: UInt64? = nil,
        selectionSignature: (appName: String, text: String)? = nil
    ) async {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        let myEpoch: UInt64
        if let expectedEpoch {
            guard readingEpoch == expectedEpoch else { return }
            myEpoch = expectedEpoch
        } else {
            readingEpoch &+= 1
            myEpoch = readingEpoch
        }

        isReadingStartupInFlight = true
        defer {
            if readingEpoch == myEpoch {
                isReadingStartupInFlight = false
            }
        }

        speakingMonitorTask?.cancel()
        speakingMonitorTask = nil

        droppedAbortedSelectionSignature = nil
        activeReadingSelectionSignature = selectionSignature
        activeSpeechOwnerEpoch = myEpoch
        state.lastOverlayMessage = headline
        state.isSpeaking = true
        await speechOutput.speak(trimmed, rate: nil)
        guard readingEpoch == myEpoch else {
            if activeSpeechOwnerEpoch == nil || activeSpeechOwnerEpoch == myEpoch {
                activeSpeechOwnerEpoch = nil
                await speechOutput.stopImmediately()
            }
            return
        }
        let stillSpeaking = await speechOutput.isSpeaking
        guard readingEpoch == myEpoch else {
            if activeSpeechOwnerEpoch == nil || activeSpeechOwnerEpoch == myEpoch {
                activeSpeechOwnerEpoch = nil
                await speechOutput.stopImmediately()
            }
            return
        }
        if stillSpeaking {
            _ = await dispatch(.readingStarted(headline: headline))
            guard readingEpoch == myEpoch else {
                if activeSpeechOwnerEpoch == nil || activeSpeechOwnerEpoch == myEpoch {
                    activeSpeechOwnerEpoch = nil
                    await speechOutput.stopImmediately()
                }
                return
            }
            let output = self.speechOutput
            speakingMonitorTask = Task { @MainActor [weak self] in
                while !Task.isCancelled {
                    try? await Task.sleep(nanoseconds: 150_000_000)
                    guard !Task.isCancelled, let self, self.readingEpoch == myEpoch else { return }
                    let active = await output.isSpeaking
                    guard !Task.isCancelled, self.readingEpoch == myEpoch else { return }
                    if !active {
                        self.speakingMonitorTask = nil
                        if self.activeSpeechOwnerEpoch == myEpoch {
                            self.activeSpeechOwnerEpoch = nil
                        }
                        self.activeReadingSelectionSignature = nil
                        self.state.isSpeaking = false
                        if self.isSpeakingPhase {
                            _ = await self.dispatch(.ttsFinished)
                        }
                        if self.state.isAutoReadSelectionEnabled {
                            self.state.lastOverlayMessage = "Reading mode active — highlight text to read"
                        }
                        return
                    }
                }
            }
        } else {
            if activeSpeechOwnerEpoch == myEpoch {
                activeSpeechOwnerEpoch = nil
            }
            activeReadingSelectionSignature = nil
            state.isSpeaking = false
            if isSpeakingPhase {
                _ = await dispatch(.ttsFinished)
            }
            if state.isAutoReadSelectionEnabled {
                state.lastOverlayMessage = "Reading mode active — highlight text to read"
            }
        }
    }

    private func startSelectionObserverIfNeeded() {
        selectionObserver?.startObserving { [weak self] event in
            self?.handleObservedSelectionChange(event)
        }
    }

    /// Handles live text-selection events while Auto-Read Selection Mode is armed.
    /// Captures the new selection (respecting `event.allowPasteboardFallback`) and interrupts any
    /// ongoing speech to read the new selection immediately. Empty/duplicate selections and events
    /// during dictation or processing are ignored safely without interrupting playback.
    public func handleObservedSelectionChange(_ event: SelectionChangeEvent) {
        guard state.isAutoReadSelectionEnabled,
              !state.isListening,
              !fsmContext.micActive,
              !state.isProcessing
        else {
            return
        }

        activeAutoReadProbeTask?.cancel()
        autoReadProbeGeneration &+= 1
        let probeGen = autoReadProbeGeneration
        let captureProvider = self.selectedTextCapture

        activeAutoReadProbeTask = Task { @MainActor [weak self] in
            let captureStartNs = DispatchTime.now().uptimeNanoseconds
            let captured = await captureProvider.captureSelectedText(
                allowPasteboardFallback: event.allowPasteboardFallback
            )
            let captureMs = Double(DispatchTime.now().uptimeNanoseconds - captureStartNs) / 1_000_000.0
            guard !Task.isCancelled,
                  let self,
                  self.autoReadProbeGeneration == probeGen
            else {
                return
            }
            self.activeAutoReadProbeTask = nil

            guard self.state.isAutoReadSelectionEnabled,
                  !self.state.isListening,
                  !self.fsmContext.micActive,
                  !self.state.isProcessing
            else {
                return
            }

            let trimmed = captured.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else {
                return
            }

            if let prev = self.lastAutoReadSignature,
               prev.appName == captured.appName,
               prev.text == trimmed
            {
                let isCurrentlySpeaking = self.state.isSpeaking || self.isSpeakingPhase || self.isReadingStartupInFlight
                let isWithinCooldown = self.nowProvider().timeIntervalSince(self.lastAutoReadAt) < 1.5
                if event.trigger == .accessibilitySelectionChanged || isCurrentlySpeaking || isWithinCooldown {
                    return
                }
            }

            self.lastAutoReadSignature = (captured.appName, trimmed)
            self.lastAutoReadAt = self.nowProvider()
            self.readingEpoch &+= 1
            let myEpoch = self.readingEpoch

            let headline = captured.appName.isEmpty
                ? "Reading selected text"
                : "Reading selection (\(captured.appName))"
            SkydiveRuntimeLogger.shared.info(
                "reader",
                String(
                    format: "auto_read_selection app=\"%@\" trigger=%@ source=%@ chars=%d restoredClipboard=%@ captureMs=%.1f",
                    captured.appName,
                    event.trigger.rawValue,
                    captured.source.rawValue,
                    trimmed.count,
                    captured.restoredPasteboard ? "true" : "false",
                    captureMs
                )
            )
            await self.startSpeakingText(
                trimmed,
                headline: headline,
                expectedEpoch: myEpoch,
                selectionSignature: (captured.appName, trimmed)
            )
        }
    }

    /// Global hotkey toggle for Auto-Read Selection Mode:
    /// - When OFF: arms live selection observation AND immediately reads any currently highlighted text.
    /// - When ON (speaking, starting, capturing, or armed and idle): stops speech immediately and disarms.
    @discardableResult
    public func handleReadSelectedTextHotkey() async -> SelectedTextCaptureResult {
        if isReadingActiveOrStarting {
            await stopReadingAloud()
            return .empty()
        }

        readingEpoch &+= 1
        let myEpoch = readingEpoch
        isReadingStartupInFlight = true
        defer {
            if readingEpoch == myEpoch {
                isReadingStartupInFlight = false
            }
        }

        if pendingStopSpeechOutputEpoch != nil {
            pendingStopSpeechOutputEpoch = nil
            await speechOutput.stopImmediately()
            guard readingEpoch == myEpoch else {
                return .empty()
            }
        }

        let outputSpeaking = await speechOutput.isSpeaking
        guard readingEpoch == myEpoch else {
            return .empty()
        }
        if outputSpeaking {
            await stopReadingAloud()
            return .empty()
        }

        state.isAutoReadSelectionEnabled = true
        lastAutoReadSignature = nil
        startSelectionObserverIfNeeded()

        let captureStartNs = DispatchTime.now().uptimeNanoseconds
        let captureProvider = self.selectedTextCapture
        let captureTask = Task {
            await captureProvider.captureSelectedText(allowPasteboardFallback: true)
        }
        activeReadCaptureTask = captureTask
        let captured = await captureTask.value
        if readingEpoch == myEpoch {
            activeReadCaptureTask = nil
        }
        let captureMs = Double(DispatchTime.now().uptimeNanoseconds - captureStartNs) / 1_000_000.0
        guard readingEpoch == myEpoch, state.isAutoReadSelectionEnabled else {
            return .empty()
        }
        let trimmed = captured.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            droppedAbortedSelectionSignature = nil
            state.lastOverlayMessage = "Reading mode active — highlight text to read"
            SkydiveRuntimeLogger.shared.info(
                "reader",
                String(
                    format: "read_selected_text armed_empty app=\"%@\" source=%@ captureMs=%.1f",
                    captured.appName, captured.source.rawValue, captureMs
                )
            )
            return captured
        }

        if let dropped = droppedAbortedSelectionSignature,
           selectionSignatureMatches(dropped, appName: captured.appName, text: trimmed)
        {
            droppedAbortedSelectionSignature = nil
            lastAutoReadSignature = (captured.appName, trimmed)
            lastAutoReadAt = nowProvider()
            state.lastOverlayMessage = "Reading mode active — highlight text to read"
            SkydiveRuntimeLogger.shared.info(
                "reader",
                String(
                    format: "read_selected_text dropped_aborted_selection app=\"%@\" source=%@ chars=%d restoredClipboard=%@ captureMs=%.1f",
                    captured.appName,
                    captured.source.rawValue,
                    trimmed.count,
                    captured.restoredPasteboard ? "true" : "false",
                    captureMs
                )
            )
            return .empty(appName: captured.appName, restoredPasteboard: captured.restoredPasteboard)
        }

        droppedAbortedSelectionSignature = nil
        lastAutoReadSignature = (captured.appName, trimmed)
        lastAutoReadAt = nowProvider()
        let headline = captured.appName.isEmpty
            ? "Reading selected text"
            : "Reading selection (\(captured.appName))"
        SkydiveRuntimeLogger.shared.info(
            "reader",
            String(
                format: "read_selected_text app=\"%@\" source=%@ chars=%d restoredClipboard=%@ captureMs=%.1f",
                captured.appName,
                captured.source.rawValue,
                trimmed.count,
                captured.restoredPasteboard ? "true" : "false",
                captureMs
            )
        )
        await startSpeakingText(
            trimmed,
            headline: headline,
            expectedEpoch: myEpoch,
            selectionSignature: (captured.appName, trimmed)
        )
        return captured
    }

    // MARK: - Deterministic Actuator Execution

    private func executeRoutedAction(_ routed: RoutedSkydiveAction, workspace: WorkspaceSnapshot) async {
        let actEpoch = activeFocusEpoch
        let decision = routed.decision
        switch decision.action {
        case .dictate:
            let textToType = decision.dictationText ?? state.lastRefinedText
            guard !textToType.isEmpty else {
                _ = await dispatch(.actuatorSucceeded(startedSpeakingHeadline: nil, blockedDestructiveCommand: nil))
                return
            }
            // Harness Integrity Check: re-verify live cursor before pressing Return so a mid-inference
            // focus shift never submits a command into the wrong app/window!
            var effectiveSubmit = routed.safety.effectiveSubmit
            var focusShiftWarning: String?
            if effectiveSubmit {
                let liveCursor = await cursorInspector.inspectFocusedCursor()
                guard actEpoch == activeFocusEpoch else { return }
                switch integrityGate.verifyCursorBeforeInjection(
                    snapshotCursor: workspace.cursor,
                    liveCursor: liveCursor,
                    requestedSubmit: effectiveSubmit
                ) {
                case .proceed(let allowSubmit):
                    effectiveSubmit = allowSubmit
                case .downgradedSubmitDueToFocusShift(let reason):
                    effectiveSubmit = false
                    focusShiftWarning = reason
                case .rejected(let reason):
                    state.lastOverlayMessage = reason
                    _ = await dispatch(.actuatorFailed(reason))
                    return
                }
            }
            guard actEpoch == activeFocusEpoch else { return }
            let injector = self.textInjector
            let injectionTask = Task {
                try await injector.inject(
                    text: textToType,
                    submit: effectiveSubmit,
                    cursor: workspace.cursor
                )
            }
            activeInjectionTask = injectionTask
            do {
                let injectionResult = try await injectionTask.value
                lastTurnInjectionMethod = injectionResult.method
                if activeInjectionTask == injectionTask {
                    activeInjectionTask = nil
                }
                guard actEpoch == activeFocusEpoch else { return }
                rollingContinuityBuffer.recordInjected(
                    textToType,
                    focusSessionKey: workspace.cursor.focusIdentity.sessionKey
                )
                if let focusShiftWarning {
                    state.lastOverlayMessage = focusShiftWarning
                    _ = await dispatch(.actuatorSucceeded(startedSpeakingHeadline: nil, blockedDestructiveCommand: nil))
                } else if routed.safety.blockedDestructiveCommand, let warn = routed.safety.warningMessage {
                    state.lastOverlayMessage = warn
                    await speechOutput.speak(warn, rate: nil)
                    _ = await dispatch(.actuatorSucceeded(startedSpeakingHeadline: nil, blockedDestructiveCommand: textToType))
                } else {
                    _ = await dispatch(.actuatorSucceeded(startedSpeakingHeadline: nil, blockedDestructiveCommand: nil))
                }
            } catch is CancellationError {
                if activeInjectionTask == injectionTask {
                    activeInjectionTask = nil
                }
                return
            } catch {
                lastTurnInjectionError = error.localizedDescription
                SkydiveRuntimeLogger.shared.error(
                    "orchestrator",
                    "injection failed app=\"\(workspace.cursor.appName)\" action=\(decision.action.rawValue) error=\"\(error.localizedDescription)\""
                )
                if activeInjectionTask == injectionTask {
                    activeInjectionTask = nil
                }
                guard actEpoch == activeFocusEpoch else { return }
                state.lastOverlayMessage = "Cursor injection failed"
                _ = await dispatch(.actuatorFailed(error.localizedDescription))
            }

        case .submitInput:
            guard actEpoch == activeFocusEpoch else { return }
            let injector = self.textInjector
            let submitTask = Task {
                try await injector.submitCurrentInput()
            }
            activeInjectionTask = submitTask
            do {
                let submitResult = try await submitTask.value
                lastTurnInjectionMethod = submitResult.method
                if activeInjectionTask == submitTask {
                    activeInjectionTask = nil
                }
                guard actEpoch == activeFocusEpoch else { return }
                state.lastOverlayMessage = "Submitted input"
                _ = await dispatch(.actuatorSucceeded(startedSpeakingHeadline: nil, blockedDestructiveCommand: nil))
            } catch is CancellationError {
                if activeInjectionTask == submitTask {
                    activeInjectionTask = nil
                }
                return
            } catch {
                lastTurnInjectionError = error.localizedDescription
                SkydiveRuntimeLogger.shared.error(
                    "orchestrator",
                    "injection failed app=\"\(workspace.cursor.appName)\" action=\(decision.action.rawValue) error=\"\(error.localizedDescription)\""
                )
                if activeInjectionTask == submitTask {
                    activeInjectionTask = nil
                }
                guard actEpoch == activeFocusEpoch else { return }
                _ = await dispatch(.actuatorFailed(error.localizedDescription))
            }

        case .navigateTerminal:
            if case .rejected(let reason) = integrityGate.verifyNavigationTarget(decision: decision, workspace: workspace) {
                state.lastOverlayMessage = reason
                _ = await dispatch(.actuatorFailed(reason))
                return
            }
            if let windowID = decision.targetWindowID {
                let matchedTab = workspace.terminalTabs.first(where: { $0.windowID == windowID })
                let rect = await terminalProvider.focusWindow(
                    windowID: windowID,
                    tabIndex: decision.targetTabIndex,
                    appBundleID: matchedTab?.appBundleID
                )
                if let rect {
                    emitHighlight(rect: rect, label: matchedTab?.displayTitle ?? decision.overlayMessage)
                }
                await handleFocusChange(
                    FocusChangeEvent(
                        trigger: .focusedWindowChanged,
                        bundleIdentifier: matchedTab?.appBundleID,
                        appName: matchedTab?.appName
                    ),
                    forceTerminalRefresh: true
                )
                _ = await dispatch(.actuatorSucceeded(startedSpeakingHeadline: nil, blockedDestructiveCommand: nil))
            } else if let convID = decision.targetConversationID {
                let cmd = antigravityClient.buildResumeCommand(conversationID: convID)
                do {
                    try await terminalProvider.openCommandInNewTerminalTab(command: cmd)
                    _ = await dispatch(.actuatorSucceeded(startedSpeakingHeadline: nil, blockedDestructiveCommand: nil))
                } catch {
                    state.lastOverlayMessage = "Failed to open session terminal"
                    _ = await dispatch(.actuatorFailed(error.localizedDescription))
                }
            } else {
                _ = await dispatch(.actuatorFailed("Navigation target missing"))
            }

        case .interactGUI:
            if case .rejected(let reason) = integrityGate.verifyGUIInteraction(decision: decision, workspace: workspace) {
                state.lastOverlayMessage = reason
                _ = await dispatch(.actuatorFailed(reason))
                return
            }
            guard let elemID = decision.targetGUIElementID,
                  let target = workspace.guiElements.first(where: { $0.id == elemID })
            else {
                _ = await dispatch(.actuatorFailed("GUI target element missing"))
                return
            }
            let op = decision.guiOperation ?? .click
            do {
                let summary = try await guiActuator.perform(
                    operation: op,
                    target: target,
                    value: decision.dictationText ?? decision.sessionParameter
                )
                if !target.bounds.isEmpty {
                    emitHighlight(rect: target.bounds, label: target.label.isEmpty ? target.id : target.label)
                }
                state.lastOverlayMessage = summary
                _ = await dispatch(.actuatorSucceeded(startedSpeakingHeadline: nil, blockedDestructiveCommand: nil))
            } catch {
                state.lastOverlayMessage = "GUI action failed"
                _ = await dispatch(.actuatorFailed(error.localizedDescription))
            }

        case .readOutLoud:
            let source = decision.readingSource ?? (workspace.cursor.selectedText.isEmpty ? .activeTerminal : .selectedText)
            let style = decision.readingStyle ?? .conciseSummary
            let synthesis = await readSourceAloud(
                source: source,
                style: style,
                conversationID: decision.targetConversationID,
                windowID: decision.targetWindowID,
                userQuestion: state.lastRefinedText,
                speakAudio: true
            )
            let stillSpeaking = await speechOutput.isSpeaking
            _ = await dispatch(.actuatorSucceeded(
                startedSpeakingHeadline: stillSpeaking ? synthesis.headline : nil,
                blockedDestructiveCommand: nil
            ))

        case .manageSession:
            await executeSessionOperation(decision)

        case .switchMode:
            if let target = decision.targetMode {
                await setMode(target)
            } else {
                await toggleMode()
            }
            _ = await dispatch(.actuatorSucceeded(startedSpeakingHeadline: nil, blockedDestructiveCommand: nil))

        case .noOp:
            _ = await dispatch(.actuatorSucceeded(startedSpeakingHeadline: nil, blockedDestructiveCommand: nil))
        }
    }

    private func executeSessionOperation(_ decision: SkydiveIntentDecision) async {
        if case .rejected(let reason) = integrityGate.verifySessionOperation(decision: decision, workspace: state.workspace) {
            state.lastOverlayMessage = reason
            _ = await dispatch(.actuatorFailed(reason))
            return
        }
        guard let op = decision.sessionOperation else {
            _ = await dispatch(.actuatorFailed("Session operation missing"))
            return
        }
        do {
            switch op {
            case .openInTerminal:
                let cmd = antigravityClient.buildResumeCommand(conversationID: decision.targetConversationID)
                try await terminalProvider.openCommandInNewTerminalTab(command: cmd)
                state.lastOverlayMessage = "Opened session in Terminal"

            case .create:
                let created = try await antigravityClient.createSession(
                    title: decision.sessionParameter,
                    prompt: decision.sessionParameter,
                    tags: ["skydive"]
                )
                state.lastOverlayMessage = "Created session \(created.displayName)"

            case .pin:
                guard let id = decision.targetConversationID else {
                    _ = await dispatch(.actuatorFailed("Pin requires targetConversationID"))
                    return
                }
                _ = try await antigravityClient.updateSession(conversationID: id, title: nil, pinned: true, starred: nil, archived: nil)
                state.lastOverlayMessage = "Pinned session"

            case .unpin:
                guard let id = decision.targetConversationID else {
                    _ = await dispatch(.actuatorFailed("Unpin requires targetConversationID"))
                    return
                }
                _ = try await antigravityClient.updateSession(conversationID: id, title: nil, pinned: false, starred: nil, archived: nil)
                state.lastOverlayMessage = "Unpinned session"

            case .star:
                guard let id = decision.targetConversationID else {
                    _ = await dispatch(.actuatorFailed("Star requires targetConversationID"))
                    return
                }
                _ = try await antigravityClient.updateSession(conversationID: id, title: nil, pinned: nil, starred: true, archived: nil)
                state.lastOverlayMessage = "Starred session"

            case .archive:
                guard let id = decision.targetConversationID else {
                    _ = await dispatch(.actuatorFailed("Archive requires targetConversationID"))
                    return
                }
                _ = try await antigravityClient.updateSession(conversationID: id, title: nil, pinned: nil, starred: nil, archived: true)
                state.lastOverlayMessage = "Archived session"

            case .rename:
                guard let id = decision.targetConversationID, let newTitle = decision.sessionParameter else {
                    _ = await dispatch(.actuatorFailed("Rename requires targetConversationID and sessionParameter"))
                    return
                }
                _ = try await antigravityClient.updateSession(conversationID: id, title: newTitle, pinned: nil, starred: nil, archived: nil)
                state.lastOverlayMessage = "Renamed to \(newTitle)"
            }
            _ = await refreshWorkspaceSnapshot()
            _ = await dispatch(.actuatorSucceeded(startedSpeakingHeadline: nil, blockedDestructiveCommand: nil))
        } catch {
            state.lastOverlayMessage = "Session update failed"
            _ = await dispatch(.actuatorFailed(error.localizedDescription))
        }
    }

    private func emitHighlight(rect: CodableRect, label: String) {
        state.highlightedWindowRect = rect
        state.highlightedWindowLabel = label
        onWindowHighlight?(rect, label)
    }
}
