import AVFAudio
import Foundation

/// Canonical selectable voice descriptor for Skydive speech output.
public struct SpeechVoiceOption: Codable, Sendable, Equatable, Identifiable {
    public let id: String
    public let label: String
    public let group: String

    public init(id: String, label: String, group: String) {
        self.id = id
        self.label = label
        self.group = group
    }

    public static let supertonicDefaults: [SpeechVoiceOption] = [
        SpeechVoiceOption(id: "F1", label: "Female 1", group: "Female"),
        SpeechVoiceOption(id: "F2", label: "Female 2", group: "Female"),
        SpeechVoiceOption(id: "F3", label: "Female 3", group: "Female"),
        SpeechVoiceOption(id: "F4", label: "Female 4", group: "Female"),
        SpeechVoiceOption(id: "F5", label: "Female 5", group: "Female"),
        SpeechVoiceOption(id: "M1", label: "Male 1", group: "Male"),
        SpeechVoiceOption(id: "M2", label: "Male 2", group: "Male"),
        SpeechVoiceOption(id: "M3", label: "Male 3", group: "Male"),
        SpeechVoiceOption(id: "M4", label: "Male 4", group: "Male"),
        SpeechVoiceOption(id: "M5", label: "Male 5", group: "Male"),
    ]

    /// Discovers installed `*.json` voice styles in `stylesDirectory`, falling back to `supertonicDefaults`
    /// when unavailable or empty. Sorts deterministically: Female -> Male -> Custom.
    public static func discoverInstalledVoices(in stylesDirectory: URL?) -> [SpeechVoiceOption] {
        guard let stylesDirectory,
              let entries = try? FileManager.default.contentsOfDirectory(
                  at: stylesDirectory,
                  includingPropertiesForKeys: nil,
                  options: [.skipsHiddenFiles]
              )
        else {
            return supertonicDefaults
        }

        let defaultByUpperID = Dictionary(
            uniqueKeysWithValues: supertonicDefaults.map { ($0.id.uppercased(), $0) }
        )
        var seen = Set<String>()
        var found: [SpeechVoiceOption] = []

        for url in entries where url.pathExtension.lowercased() == "json" {
            let stem = url.deletingPathExtension().lastPathComponent.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !stem.isEmpty else { continue }
            let upper = stem.uppercased()
            guard seen.insert(upper).inserted else { continue }
            if let canonical = defaultByUpperID[upper] {
                found.append(canonical)
            } else {
                found.append(SpeechVoiceOption(id: stem, label: stem, group: "Custom"))
            }
        }

        guard !found.isEmpty else {
            return supertonicDefaults
        }

        func groupRank(_ group: String) -> Int {
            switch group {
            case "Female": return 0
            case "Male": return 1
            default: return 2
            }
        }

        return found.sorted { lhs, rhs in
            let lg = groupRank(lhs.group)
            let rg = groupRank(rhs.group)
            if lg != rg { return lg < rg }
            return lhs.id.localizedStandardCompare(rhs.id) == .orderedAscending
        }
    }
}

/// Canonical persistent voice, speed & volume preferences shared across `Skydive.app`, `skydive` CLI,
/// and all `SpeechOutputBackend` implementations.
public enum SpeechOutputPreferences {
    public static let voiceUserDefaultsKey = "skydive.speechOutputVoice"
    public static let speedUserDefaultsKey = "skydive.speechOutputSpeed"
    public static let volumeUserDefaultsKey = "skydive.speechOutputVolume"
    public static let defaultVoice: String = Supertonic3ANEConfiguration.defaultVoice
    public static let defaultSpeed: Float = Supertonic3ANEConfiguration.defaultSpeed
    public static let defaultVolume: Float = 1.0
    public static let minSpeed: Float = 0.50
    public static let maxSpeed: Float = 2.00
    public static let speedStep: Float = 0.05
    public static let speedPresets: [Float] = [0.80, 1.00, 1.05, 1.25, 1.50]
    public static let minVolume: Float = 0.0
    public static let maxVolume: Float = 1.0
    public static let volumeStep: Float = 0.05
    public static let volumePresets: [Float] = [0.25, 0.50, 0.75, 1.00]

    public static func normalizeVoice(_ raw: String?) -> String {
        let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return trimmed.isEmpty ? defaultVoice : trimmed
    }

    public static func clampSpeed(_ raw: Float) -> Float {
        guard raw.isFinite else { return defaultSpeed }
        return max(minSpeed, min(maxSpeed, raw))
    }

    public static func clampVolume(_ raw: Float) -> Float {
        guard raw.isFinite else { return defaultVolume }
        return max(minVolume, min(maxVolume, raw))
    }

    public static func loadPersistedVoice(
        from defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) -> String {
        normalizeVoice(defaults.string(forKey: voiceUserDefaultsKey))
    }

    public static func persistVoice(
        _ voice: String,
        to defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) {
        defaults.set(normalizeVoice(voice), forKey: voiceUserDefaultsKey)
    }

    public static func loadPersistedSpeed(
        from defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) -> Float {
        guard let raw = defaults.object(forKey: speedUserDefaultsKey) as? NSNumber else {
            return defaultSpeed
        }
        return clampSpeed(raw.floatValue)
    }

    public static func persistSpeed(
        _ speed: Float,
        to defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) {
        defaults.set(clampSpeed(speed), forKey: speedUserDefaultsKey)
    }

    public static func loadPersistedVolume(
        from defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) -> Float {
        guard let raw = defaults.object(forKey: volumeUserDefaultsKey) as? NSNumber else {
            return defaultVolume
        }
        return clampVolume(raw.floatValue)
    }

    public static func persistVolume(
        _ volume: Float,
        to defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) {
        defaults.set(clampVolume(volume), forKey: volumeUserDefaultsKey)
    }

    public static func resolveVoice(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) -> String {
        if let raw = environment["SUPERTONIC_VOICE"]?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty {
            return raw
        }
        if let raw = environment["SKYDIVE_TTS_VOICE"]?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty {
            return raw
        }
        return loadPersistedVoice(from: defaults)
    }

    public static func resolveSpeed(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) -> Float {
        if let rawStr = environment["SKYDIVE_TTS_SPEED"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !rawStr.isEmpty,
           let parsed = Float(rawStr),
           parsed.isFinite
        {
            return clampSpeed(parsed)
        }
        return loadPersistedSpeed(from: defaults)
    }

    public static func resolveVolume(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) -> Float {
        if let rawStr = environment["SKYDIVE_TTS_VOLUME"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !rawStr.isEmpty,
           let parsed = Float(rawStr),
           parsed.isFinite
        {
            return clampVolume(parsed)
        }
        return loadPersistedVolume(from: defaults)
    }
}

private final class LockedNameBox: @unchecked Sendable {
    private let lock = NSLock()
    private var value: String

    init(_ value: String) {
        self.value = value
    }

    func get() -> String {
        lock.lock()
        defer { lock.unlock() }
        return value
    }

    func set(_ newValue: String) {
        lock.lock()
        value = newValue
        lock.unlock()
    }
}

/// Canonical abstraction for low-latency spoken reading with instant barge-in cancellation.
public protocol SpeechOutputBackend: Sendable {
    var backendName: String { get }
    var isSpeaking: Bool { get async }
    func speak(_ text: String, rate: Float?) async
    func stopImmediately() async
    func prewarm() async
    func unloadModels() async
    func applyVoicePreferences(voice: String, speed: Float) async
    func applyOutputVolume(_ volume: Float) async
}

extension SpeechOutputBackend {
    public func prewarm() async {}
    public func unloadModels() async {}
    public func applyVoicePreferences(voice: String, speed: Float) async {}
    public func applyOutputVolume(_ volume: Float) async {}
}

/// Optional `@MainActor` refinement allowing zero-latency synchronous abort of active TTS playback
/// (safe to invoke directly inside `CGEventTap` callbacks before any `await` hop).
@MainActor
public protocol MainActorSynchronouslyStoppableSpeechOutput: SpeechOutputBackend {
    func stopSynchronouslyForImmediateAbort()
}

/// Native macOS `AVSpeechSynthesizer` backend: 0ms cold start and instant `.immediate` stop for VAD barge-in.
@MainActor
public final class AVSpeechOutputBackend: NSObject, MainActorSynchronouslyStoppableSpeechOutput, AVSpeechSynthesizerDelegate {
    private let nameBox: LockedNameBox
    public nonisolated var backendName: String { nameBox.get() }

    private let synthesizer = AVSpeechSynthesizer()
    private var speakingState = false
    private var activeUtterance: AVSpeechUtterance?
    private var finalUtteranceID: ObjectIdentifier?
    private let preferredVoiceIdentifier: String?
    private var currentRate: Float
    private var currentSpeed: Float = SpeechOutputPreferences.defaultSpeed
    private var currentVolume: Float

    public init(
        preferredVoiceIdentifier: String? = nil,
        defaultRate: Float = AVSpeechUtteranceDefaultSpeechRate * 1.06,
        defaultVolume: Float = SpeechOutputPreferences.defaultVolume
    ) {
        self.preferredVoiceIdentifier = preferredVoiceIdentifier
        self.currentRate = defaultRate
        self.currentVolume = SpeechOutputPreferences.clampVolume(defaultVolume)
        self.nameBox = LockedNameBox("macOS AVSpeechSynthesizer")
        super.init()
        self.synthesizer.delegate = self
    }

    public func applyVoicePreferences(voice: String, speed: Float) async {
        let clamped = SpeechOutputPreferences.clampSpeed(speed)
        self.currentSpeed = clamped
        let mapped = AVSpeechUtteranceDefaultSpeechRate * (clamped / SpeechOutputPreferences.defaultSpeed)
        self.currentRate = max(AVSpeechUtteranceMinimumSpeechRate, min(AVSpeechUtteranceMaximumSpeechRate, mapped))
        let formattedSpeed = String(format: "%.2fx", clamped)
        self.nameBox.set("macOS AVSpeechSynthesizer (\(formattedSpeed))")
    }

    public func applyOutputVolume(_ volume: Float) async {
        self.currentVolume = SpeechOutputPreferences.clampVolume(volume)
    }

    /// Builds structure-aware `AVSpeechUtterance` entries with `postUtteranceDelay` scaled by `speed`.
    public static func buildUtterances(
        for text: String,
        speed: Float,
        rate: Float,
        volume: Float = SpeechOutputPreferences.defaultVolume,
        voice: AVSpeechSynthesisVoice?
    ) -> [AVSpeechUtterance] {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }
        let chunks = AudioSignalProcessor.splitForSpokenChunksWithPauses(
            trimmed,
            maxCharacters: 400,
            firstChunkTargetCharacters: nil
        )
        let clampedVolume = SpeechOutputPreferences.clampVolume(volume)
        return chunks.map { chunk in
            let utterance = AVSpeechUtterance(string: chunk.text)
            utterance.rate = rate
            utterance.volume = clampedVolume
            utterance.voice = voice
            utterance.postUtteranceDelay = chunk.pauseAfterSeconds(atSpeed: speed)
            return utterance
        }
    }

    public var isSpeaking: Bool {
        get async {
            speakingState || synthesizer.isSpeaking
        }
    }

    public func speak(_ text: String, rate: Float? = nil) async {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        if activeUtterance != nil || finalUtteranceID != nil || speakingState || synthesizer.isSpeaking || synthesizer.isPaused {
            synthesizer.stopSpeaking(at: .immediate)
        }

        let resolvedVoice: AVSpeechSynthesisVoice?
        if let preferredVoiceIdentifier, let voice = AVSpeechSynthesisVoice(identifier: preferredVoiceIdentifier) {
            resolvedVoice = voice
        } else {
            resolvedVoice = Self.pickBestEnglishVoice()
        }

        let utterances = Self.buildUtterances(
            for: trimmed,
            speed: currentSpeed,
            rate: rate ?? currentRate,
            volume: currentVolume,
            voice: resolvedVoice
        )
        guard let last = utterances.last else { return }

        activeUtterance = last
        finalUtteranceID = ObjectIdentifier(last)
        speakingState = true
        for utterance in utterances {
            synthesizer.speak(utterance)
        }
    }

    public func stopSynchronouslyForImmediateAbort() {
        let shouldStop = activeUtterance != nil || finalUtteranceID != nil || speakingState || synthesizer.isSpeaking || synthesizer.isPaused
        activeUtterance = nil
        finalUtteranceID = nil
        speakingState = false
        if shouldStop {
            synthesizer.stopSpeaking(at: .immediate)
        }
    }

    public func stopImmediately() async {
        stopSynchronouslyForImmediateAbort()
    }

    private static func pickBestEnglishVoice() -> AVSpeechSynthesisVoice? {
        let voices = AVSpeechSynthesisVoice.speechVoices().filter { $0.language.hasPrefix("en") }
        if let premium = voices.first(where: { $0.quality == .premium }) {
            return premium
        }
        if let enhanced = voices.first(where: { $0.quality == .enhanced }) {
            return enhanced
        }
        return AVSpeechSynthesisVoice(language: "en-US")
    }

    public nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        let finishedID = ObjectIdentifier(utterance)
        Task { @MainActor [weak self] in
            guard let self, self.finalUtteranceID == finishedID else { return }
            self.activeUtterance = nil
            self.finalUtteranceID = nil
            self.speakingState = false
        }
    }

    public nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        let cancelledID = ObjectIdentifier(utterance)
        Task { @MainActor [weak self] in
            guard let self, self.finalUtteranceID == cancelledID else { return }
            self.activeUtterance = nil
            self.finalUtteranceID = nil
            self.speakingState = false
        }
    }
}

/// Local neural TTS backend defaulting to the user's Supertonic 3 server (`http://127.0.0.1:8766/v1/audio/speech`,
/// voice `F4`) with fast-first-chunk pipelined sentence splitting, eager next-chunk `AVAudioPlayer`
/// preparation, 6 ms onset/offset anti-pop fade ramps, and instant barge-in cancellation.
/// Falls back to `AVSpeechOutputBackend` only if Supertonic is unreachable.
@MainActor
public final class LocalHTTPNeuralTTSBackend: NSObject, MainActorSynchronouslyStoppableSpeechOutput, AVAudioPlayerDelegate {
    private let nameBox: LockedNameBox
    public nonisolated var backendName: String { nameBox.get() }

    private let endpointURL: URL
    private let model: String
    private var activeVoice: String
    private var activeSpeed: Float
    private var activeVolume: Float
    private let fadeMs: Double
    private let maxChunkCharacters: Int
    private let firstChunkTargetCharacters: Int
    private let fallback: AVSpeechOutputBackend
    private let chunkSynthesizer: (@Sendable (String, String, Float) async -> Data?)?
    private let chunkPlayer: (@MainActor (Data, UInt64) async -> Void)?
    private let pauseHandler: (@MainActor (Double, UInt64) async -> Void)?
    private var player: AVAudioPlayer?
    private var preparedNextPlayer: AVAudioPlayer?
    private var activeNextSynthTask: Task<Data?, Never>?
    private var activeNextPrepTask: Task<Data?, Never>?
    private var playbackTask: Task<Void, Never>?
    private var chunkCompletion: CheckedContinuation<Void, Never>?
    private var speakingState = false
    private var playbackGeneration: UInt64 = 0

    public static let defaultSupertonicEndpoint = URL(string: "http://127.0.0.1:8766/v1/audio/speech")!
    public static let defaultSupertonicModel = "supertonic-3"
    public static let defaultSupertonicVoice = "F4"

    public init(
        endpointURL: URL = LocalHTTPNeuralTTSBackend.defaultSupertonicEndpoint,
        model: String = LocalHTTPNeuralTTSBackend.defaultSupertonicModel,
        voice: String = LocalHTTPNeuralTTSBackend.defaultSupertonicVoice,
        speed: Float = SpeechOutputPreferences.defaultSpeed,
        volume: Float = SpeechOutputPreferences.defaultVolume,
        fadeMs: Double = 6.0,
        maxChunkCharacters: Int = 140,
        firstChunkTargetCharacters: Int = 60,
        fallback: AVSpeechOutputBackend = AVSpeechOutputBackend()
    ) {
        self.endpointURL = endpointURL
        self.model = model
        let normalizedVoice = SpeechOutputPreferences.normalizeVoice(voice)
        let clampedSpeed = SpeechOutputPreferences.clampSpeed(speed)
        let clampedVolume = SpeechOutputPreferences.clampVolume(volume)
        self.activeVoice = normalizedVoice
        self.activeSpeed = clampedSpeed
        self.activeVolume = clampedVolume
        self.fadeMs = fadeMs
        self.maxChunkCharacters = max(40, maxChunkCharacters)
        self.firstChunkTargetCharacters = max(24, min(firstChunkTargetCharacters, self.maxChunkCharacters))
        self.fallback = fallback
        self.chunkSynthesizer = nil
        self.chunkPlayer = nil
        self.pauseHandler = nil
        self.nameBox = LockedNameBox(Self.formatBackendName(voice: normalizedVoice, speed: clampedSpeed, endpointURL: endpointURL))
        super.init()
    }

    internal init(
        endpointURL: URL = LocalHTTPNeuralTTSBackend.defaultSupertonicEndpoint,
        model: String = LocalHTTPNeuralTTSBackend.defaultSupertonicModel,
        voice: String = LocalHTTPNeuralTTSBackend.defaultSupertonicVoice,
        speed: Float = SpeechOutputPreferences.defaultSpeed,
        volume: Float = SpeechOutputPreferences.defaultVolume,
        fadeMs: Double = 6.0,
        maxChunkCharacters: Int = 140,
        firstChunkTargetCharacters: Int = 60,
        fallback: AVSpeechOutputBackend = AVSpeechOutputBackend(),
        testChunkSynthesizer: (@Sendable (String, String, Float) async -> Data?)?,
        testChunkPlayer: (@MainActor (Data, UInt64) async -> Void)?,
        testPauseHandler: (@MainActor (Double, UInt64) async -> Void)? = nil
    ) {
        self.endpointURL = endpointURL
        self.model = model
        let normalizedVoice = SpeechOutputPreferences.normalizeVoice(voice)
        let clampedSpeed = SpeechOutputPreferences.clampSpeed(speed)
        let clampedVolume = SpeechOutputPreferences.clampVolume(volume)
        self.activeVoice = normalizedVoice
        self.activeSpeed = clampedSpeed
        self.activeVolume = clampedVolume
        self.fadeMs = fadeMs
        self.maxChunkCharacters = max(40, maxChunkCharacters)
        self.firstChunkTargetCharacters = max(24, min(firstChunkTargetCharacters, self.maxChunkCharacters))
        self.fallback = fallback
        self.chunkSynthesizer = testChunkSynthesizer
        self.chunkPlayer = testChunkPlayer
        self.pauseHandler = testPauseHandler
        self.nameBox = LockedNameBox(Self.formatBackendName(voice: normalizedVoice, speed: clampedSpeed, endpointURL: endpointURL))
        super.init()
    }

    private static func formatBackendName(voice: String, speed: Float, endpointURL: URL) -> String {
        let host = endpointURL.host ?? "127.0.0.1"
        let port = endpointURL.port ?? 8766
        let speedStr = String(format: "%.2fx", speed)
        return "Supertonic 3 Local TTS (\(voice) · \(speedStr) @ \(host):\(port))"
    }

    public func applyVoicePreferences(voice: String, speed: Float) async {
        let normalizedVoice = SpeechOutputPreferences.normalizeVoice(voice)
        let clampedSpeed = SpeechOutputPreferences.clampSpeed(speed)
        self.activeVoice = normalizedVoice
        self.activeSpeed = clampedSpeed
        self.nameBox.set(Self.formatBackendName(voice: normalizedVoice, speed: clampedSpeed, endpointURL: endpointURL))
        await fallback.applyVoicePreferences(voice: normalizedVoice, speed: clampedSpeed)
    }

    public func applyOutputVolume(_ volume: Float) async {
        let clamped = SpeechOutputPreferences.clampVolume(volume)
        self.activeVolume = clamped
        self.player?.volume = clamped
        self.preparedNextPlayer?.volume = clamped
        await fallback.applyOutputVolume(clamped)
    }

    public var currentOutputVolume: Float { activeVolume }

    public static func makeFromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment,
        defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) -> LocalHTTPNeuralTTSBackend {
        let rawURL = env["SKYDIVE_TTS_URL"]?.trimmingCharacters(in: .whitespacesAndNewlines)
            ?? env["SUPERTONIC_URL"].map { $0.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix("/v1/audio/speech") ? $0 : "\($0.trimmingCharacters(in: .whitespacesAndNewlines))/v1/audio/speech" }
        let url = rawURL.flatMap(URL.init(string:)) ?? defaultSupertonicEndpoint
        let model = env["SKYDIVE_TTS_MODEL"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let voice = SpeechOutputPreferences.resolveVoice(environment: env, defaults: defaults)
        let speed = SpeechOutputPreferences.resolveSpeed(environment: env, defaults: defaults)
        let volume = SpeechOutputPreferences.resolveVolume(environment: env, defaults: defaults)
        return LocalHTTPNeuralTTSBackend(
            endpointURL: url,
            model: (model?.isEmpty == false) ? model! : defaultSupertonicModel,
            voice: voice,
            speed: speed,
            volume: volume,
            fallback: AVSpeechOutputBackend(defaultVolume: volume)
        )
    }

    public var isSpeaking: Bool {
        get async {
            if speakingState || (player?.isPlaying == true) {
                return true
            }
            return await fallback.isSpeaking
        }
    }

    public func speak(_ text: String, rate: Float? = nil) async {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        let chunks = AudioSignalProcessor.splitForSpokenChunksWithPauses(
            trimmed,
            maxCharacters: maxChunkCharacters,
            firstChunkTargetCharacters: firstChunkTargetCharacters
        )
        guard !chunks.isEmpty else { return }

        playbackGeneration &+= 1
        let myGen = playbackGeneration
        stopActivePlaybackSynchronously()
        await fallback.stopImmediately()
        guard self.playbackGeneration == myGen else { return }

        speakingState = true
        let speakStartNs = DispatchTime.now().uptimeNanoseconds
        let endpoint = self.endpointURL
        let model = self.model
        let voice = self.activeVoice
        let speed = rate.map { SpeechOutputPreferences.clampSpeed($0) } ?? self.activeSpeed
        let fadeMs = self.fadeMs
        let customSynth = self.chunkSynthesizer

        func makeSynthTask(for chunkText: String) -> Task<Data?, Never> {
            if let customSynth {
                return Task.detached(priority: .userInitiated) {
                    await customSynth(chunkText, voice, speed)
                }
            }
            return Task.detached(priority: .userInitiated) {
                await Self.synthesizeChunkWAV(
                    text: chunkText,
                    endpointURL: endpoint,
                    model: model,
                    voice: voice,
                    speed: speed,
                    fadeMs: fadeMs
                )
            }
        }

        playbackTask = Task { @MainActor [weak self] in
            guard let self else { return }
            defer {
                if self.playbackGeneration == myGen {
                    self.activeNextPrepTask?.cancel()
                    self.activeNextPrepTask = nil
                    self.activeNextSynthTask?.cancel()
                    self.activeNextSynthTask = nil
                    self.preparedNextPlayer?.stop()
                    self.preparedNextPlayer = nil
                    self.speakingState = false
                    self.playbackTask = nil
                }
            }

            // Pipeline synthesis of chunk i+1 while chunk i is playing, eagerly preparing its AVAudioPlayer.
            let firstSynthTask = makeSynthTask(for: chunks[0].text)
            self.activeNextSynthTask = firstSynthTask
            var nextPrepTask: Task<Data?, Never>? = nil
            var nextSynthTask: Task<Data?, Never>? = firstSynthTask

            for idx in chunks.indices {
                guard !Task.isCancelled, self.playbackGeneration == myGen else {
                    nextPrepTask?.cancel()
                    nextSynthTask?.cancel()
                    return
                }

                let wavData: Data?
                let prebuiltPlayer: AVAudioPlayer?
                if let prep = nextPrepTask {
                    wavData = await prep.value
                    if self.playbackGeneration == myGen {
                        self.activeNextPrepTask = nil
                        prebuiltPlayer = self.preparedNextPlayer
                        self.preparedNextPlayer = nil
                    } else {
                        prebuiltPlayer = nil
                    }
                } else {
                    wavData = await nextSynthTask?.value
                    prebuiltPlayer = nil
                }
                if self.playbackGeneration == myGen && self.activeNextSynthTask == nextSynthTask {
                    self.activeNextSynthTask = nil
                }

                guard !Task.isCancelled, self.playbackGeneration == myGen else {
                    prebuiltPlayer?.stop()
                    nextPrepTask?.cancel()
                    nextSynthTask?.cancel()
                    return
                }

                if idx + 1 < chunks.count {
                    let upcoming = chunks[idx + 1].text
                    let synthTask = makeSynthTask(for: upcoming)
                    nextSynthTask = synthTask
                    self.activeNextSynthTask = synthTask
                    let customPlayer = self.chunkPlayer
                    let prepTask = Task { @MainActor [weak self] () -> Data? in
                        let data = await synthTask.value
                        guard !Task.isCancelled, let data, !data.isEmpty, let self, self.playbackGeneration == myGen else {
                            return nil
                        }
                        if customPlayer != nil {
                            return data
                        }
                        let prepared = try? AVAudioPlayer(data: data)
                        prepared?.volume = self.activeVolume
                        prepared?.prepareToPlay()
                        guard !Task.isCancelled, self.playbackGeneration == myGen else {
                            prepared?.stop()
                            return nil
                        }
                        self.preparedNextPlayer?.stop()
                        self.preparedNextPlayer = prepared
                        return data
                    }
                    nextPrepTask = prepTask
                    self.activeNextPrepTask = prepTask
                } else {
                    nextSynthTask = nil
                    nextPrepTask = nil
                }

                guard !Task.isCancelled, self.playbackGeneration == myGen else {
                    prebuiltPlayer?.stop()
                    nextPrepTask?.cancel()
                    nextSynthTask?.cancel()
                    return
                }

                if let wavData, !wavData.isEmpty {
                    if idx == 0 {
                        let ttfaMs = Double(DispatchTime.now().uptimeNanoseconds - speakStartNs) / 1_000_000.0
                        SkydiveRuntimeLogger.shared.info(
                            "tts",
                            String(
                                format: "http_tts_first_chunk chunks=%d chunk0Chars=%d ttfaMs=%.1f",
                                chunks.count, chunks[0].text.count, ttfaMs
                            )
                        )
                    }
                    if let customPlayer = self.chunkPlayer {
                        prebuiltPlayer?.stop()
                        await customPlayer(wavData, myGen)
                    } else {
                        await self.playWAVAndWait(wavData, preparedPlayer: prebuiltPlayer, generation: myGen)
                    }
                    guard !Task.isCancelled, self.playbackGeneration == myGen else {
                        nextPrepTask?.cancel()
                        nextSynthTask?.cancel()
                        return
                    }
                    if idx + 1 < chunks.count {
                        let pauseSeconds = chunks[idx].pauseAfterSeconds(atSpeed: speed)
                        if pauseSeconds > 0.005 {
                            if let customPause = self.pauseHandler {
                                await customPause(pauseSeconds, myGen)
                            } else {
                                let ns = UInt64(max(0.0, pauseSeconds) * 1_000_000_000.0)
                                try? await Task.sleep(nanoseconds: ns)
                            }
                            guard !Task.isCancelled, self.playbackGeneration == myGen else {
                                nextPrepTask?.cancel()
                                nextSynthTask?.cancel()
                                return
                            }
                        }
                    }
                } else {
                    prebuiltPlayer?.stop()
                    nextPrepTask?.cancel()
                    nextSynthTask?.cancel()
                    self.activeNextPrepTask = nil
                    self.activeNextSynthTask = nil
                    self.preparedNextPlayer?.stop()
                    self.preparedNextPlayer = nil
                    guard !Task.isCancelled, self.playbackGeneration == myGen else {
                        return
                    }
                    let remaining = SpokenTextChunk.joinPreservingBoundaries(chunks[idx...])
                    await self.fallback.speak(remaining, rate: rate)
                    return
                }
            }
        }
    }

    private func stopActivePlaybackSynchronously() {
        speakingState = false
        playbackTask?.cancel()
        playbackTask = nil
        activeNextPrepTask?.cancel()
        activeNextPrepTask = nil
        activeNextSynthTask?.cancel()
        activeNextSynthTask = nil
        preparedNextPlayer?.stop()
        preparedNextPlayer = nil
        player?.stop()
        player = nil
        if let cont = chunkCompletion {
            chunkCompletion = nil
            cont.resume()
        }
    }

    public func stopSynchronouslyForImmediateAbort() {
        playbackGeneration &+= 1
        stopActivePlaybackSynchronously()
        fallback.stopSynchronouslyForImmediateAbort()
    }

    public func stopImmediately() async {
        stopSynchronouslyForImmediateAbort()
    }

    private func playWAVAndWait(_ data: Data, preparedPlayer: AVAudioPlayer? = nil, generation myGen: UInt64) async {
        guard !Task.isCancelled, self.playbackGeneration == myGen else {
            preparedPlayer?.stop()
            return
        }
        do {
            let audioPlayer = try (preparedPlayer ?? AVAudioPlayer(data: data))
            audioPlayer.volume = self.activeVolume
            audioPlayer.delegate = self
            guard !Task.isCancelled, self.playbackGeneration == myGen else {
                audioPlayer.stop()
                return
            }
            self.player = audioPlayer
            await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                guard !Task.isCancelled, self.playbackGeneration == myGen else {
                    if self.player === audioPlayer { self.player = nil }
                    audioPlayer.stop()
                    continuation.resume()
                    return
                }
                self.chunkCompletion = continuation
                if !audioPlayer.play() {
                    if self.player === audioPlayer { self.player = nil }
                    self.chunkCompletion = nil
                    continuation.resume()
                }
            }
        } catch {
            if self.playbackGeneration == myGen {
                self.player = nil
            }
        }
    }

    private static func synthesizeChunkWAV(
        text: String,
        endpointURL: URL,
        model: String,
        voice: String,
        speed: Float,
        fadeMs: Double
    ) async -> Data? {
        var request = URLRequest(url: endpointURL)
        request.httpMethod = "POST"
        request.timeoutInterval = 12
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let body: [String: Any] = [
            "model": model,
            "voice": voice,
            "speed": speed,
            "input": text,
            "response_format": "wav",
        ]
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)

        do {
            let (data, response) = try await URLSession.shared.data(for: request)
            if let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode), data.count > 44 {
                return AudioSignalProcessor.applyFadeEdgesPCM16WAV(data, fadeMs: fadeMs)
            }
        } catch {
            return nil
        }
        return nil
    }

    public nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        let playerID = ObjectIdentifier(player)
        Task { @MainActor [weak self] in
            guard let self, self.player.map(ObjectIdentifier.init) == playerID else { return }
            self.player = nil
            if let cont = self.chunkCompletion {
                self.chunkCompletion = nil
                cont.resume()
            }
        }
    }

    public nonisolated func audioPlayerDecodeErrorDidOccur(_ player: AVAudioPlayer, error: (any Error)?) {
        let playerID = ObjectIdentifier(player)
        Task { @MainActor [weak self] in
            guard let self, self.player.map(ObjectIdentifier.init) == playerID else { return }
            self.player = nil
            if let cont = self.chunkCompletion {
                self.chunkCompletion = nil
                cont.resume()
            }
        }
    }
}

/// WAV payload plus per-chunk timing metadata returned by `Supertonic3ANEEngineControlling`.
public struct Supertonic3WAVSynthesisResult: Sendable {
    public let wavData: Data
    public let bucketName: String
    public let wasColdLoad: Bool
    public let modelLoadMs: Double
    public let synthMs: Double

    public init(
        wavData: Data,
        bucketName: String = "unknown",
        wasColdLoad: Bool = false,
        modelLoadMs: Double = 0.0,
        synthMs: Double = 0.0
    ) {
        self.wavData = wavData
        self.bucketName = bucketName
        self.wasColdLoad = wasColdLoad
        self.modelLoadMs = modelLoadMs
        self.synthMs = synthMs
    }
}

/// Testable abstraction over the lazy Supertonic 3 CoreML ANE engine actor.
public protocol Supertonic3ANEEngineControlling: Sendable {
    func prewarm() async
    func synthesizeWAV(text: String, voice: String?, speed: Float?) async -> Data?
    func synthesizeWAVWithTelemetry(text: String, voice: String?, speed: Float?) async -> Supertonic3WAVSynthesisResult?
    func unloadModels() async
}

extension Supertonic3ANEEngineControlling {
    public func synthesizeWAVWithTelemetry(text: String, voice: String?, speed: Float?) async -> Supertonic3WAVSynthesisResult? {
        guard let data = await synthesizeWAV(text: text, voice: voice, speed: speed) else {
            return nil
        }
        return Supertonic3WAVSynthesisResult(wavData: data)
    }
}

/// Thread-safe background actor owning the lazy `Supertonic3CoreMLANEEngine` instance so
/// `@MainActor` UI and hotkey handling never block on CoreML loading or ANE synthesis.
private actor Supertonic3ANEEngineActor: Supertonic3ANEEngineControlling {
    private let configuration: Supertonic3ANEConfiguration
    private var engine: Supertonic3CoreMLANEEngine?

    init(configuration: Supertonic3ANEConfiguration) {
        self.configuration = configuration
    }

    private func ensureEngine() throws -> Supertonic3CoreMLANEEngine {
        if let existing = engine {
            return existing
        }
        let created = try Supertonic3CoreMLANEEngine(configuration: configuration)
        engine = created
        return created
    }

    func prewarm() async {
        do {
            let eng = try ensureEngine()
            try eng.prewarmFastBucket()
            await Task.yield()
            guard !Task.isCancelled else { return }
            try eng.prewarmStandardBucket()
        } catch {
            SkydiveRuntimeLogger.shared.error("tts", "Supertonic 3 Native ANE prewarm failed: \(error.localizedDescription)")
        }
    }

    func synthesizeWAV(text: String, voice: String?, speed: Float?) -> Data? {
        synthesizeWAVWithTelemetry(text: text, voice: voice, speed: speed)?.wavData
    }

    func synthesizeWAVWithTelemetry(text: String, voice: String?, speed: Float?) -> Supertonic3WAVSynthesisResult? {
        guard !Task.isCancelled else { return nil }
        do {
            let eng = try ensureEngine()
            guard !Task.isCancelled else { return nil }
            let res = try eng.synthesize(text: text, voice: voice, speed: speed)
            guard !Task.isCancelled else { return nil }
            let wav = PCM16WAVEncoder.encodeMonoWAV(samples: res.samples, sampleRate: res.sampleRate)
            return Supertonic3WAVSynthesisResult(
                wavData: wav,
                bucketName: res.bucketName,
                wasColdLoad: res.wasColdLoad,
                modelLoadMs: res.modelLoadMs,
                synthMs: max(0.0, res.totalMs - res.modelLoadMs)
            )
        } catch {
            SkydiveRuntimeLogger.shared.error("tts", "Supertonic 3 Native ANE synthesis failed: \(error.localizedDescription)")
            return nil
        }
    }

    func unloadModels() {
        engine?.unloadModels()
        engine = nil
    }
}

/// Native in-process Supertonic 3 Pure-ANE TTS backend (Path B+2, 0% GPU, no daemon).
/// Pipelines chunk `i+1` synthesis off the main actor while chunk `i` plays via `AVAudioPlayer`,
/// lazy-loads on first speak, auto-unloads after idle timeout, and supports instant barge-in cancellation
/// on `stopImmediately()`. Falls back to `AVSpeechOutputBackend` only if native ANE synthesis fails.
@MainActor
public final class Supertonic3NativeANESpeechOutputBackend: NSObject, MainActorSynchronouslyStoppableSpeechOutput, AVAudioPlayerDelegate {
    private let nameBox: LockedNameBox
    public nonisolated var backendName: String { nameBox.get() }
    public let configuration: Supertonic3ANEConfiguration
    public let idleUnloadSeconds: TimeInterval?

    private var activeVoice: String
    private var activeSpeed: Float
    private var activeVolume: Float
    private let engineController: any Supertonic3ANEEngineControlling
    private let fallback: AVSpeechOutputBackend
    private let chunkPlayer: (@MainActor (Data, UInt64) async -> Void)?
    private let pauseHandler: (@MainActor (Double, UInt64) async -> Void)?
    private var player: AVAudioPlayer?
    private var preparedNextPlayer: AVAudioPlayer?
    private var activeNextSynthTask: Task<Supertonic3WAVSynthesisResult?, Never>?
    private var activeNextPrepTask: Task<Supertonic3WAVSynthesisResult?, Never>?
    private var playbackTask: Task<Void, Never>?
    private var chunkCompletion: CheckedContinuation<Void, Never>?
    private var idleUnloadTask: Task<Void, Never>?
    private var activityGeneration: UInt64 = 0
    private var playbackGeneration: UInt64 = 0
    private var hasEverUsedEngine = false
    private var speakingState = false

    public convenience init(
        configuration: Supertonic3ANEConfiguration,
        fallback: AVSpeechOutputBackend = AVSpeechOutputBackend(),
        idleUnloadSeconds: TimeInterval? = SkydiveMemoryPolicy.default.ttsIdleUnloadSeconds,
        volume: Float = SpeechOutputPreferences.defaultVolume
    ) {
        self.init(
            configuration: configuration,
            fallback: fallback,
            idleUnloadSeconds: idleUnloadSeconds,
            volume: volume,
            engineController: Supertonic3ANEEngineActor(configuration: configuration)
        )
    }

    internal init(
        configuration: Supertonic3ANEConfiguration,
        fallback: AVSpeechOutputBackend = AVSpeechOutputBackend(),
        idleUnloadSeconds: TimeInterval? = SkydiveMemoryPolicy.default.ttsIdleUnloadSeconds,
        volume: Float = SpeechOutputPreferences.defaultVolume,
        engineController: any Supertonic3ANEEngineControlling,
        testChunkPlayer: (@MainActor (Data, UInt64) async -> Void)? = nil,
        testPauseHandler: (@MainActor (Double, UInt64) async -> Void)? = nil
    ) {
        self.configuration = configuration
        self.idleUnloadSeconds = idleUnloadSeconds.map { max(0.05, $0) }
        self.activeVoice = SpeechOutputPreferences.normalizeVoice(configuration.voice)
        self.activeSpeed = SpeechOutputPreferences.clampSpeed(configuration.speed)
        self.activeVolume = SpeechOutputPreferences.clampVolume(volume)
        self.nameBox = LockedNameBox(Self.formatBackendName(voice: self.activeVoice, speed: self.activeSpeed, variant: configuration.variant))
        self.engineController = engineController
        self.fallback = fallback
        self.chunkPlayer = testChunkPlayer
        self.pauseHandler = testPauseHandler
        super.init()
    }

    public func applyOutputVolume(_ volume: Float) async {
        let clamped = SpeechOutputPreferences.clampVolume(volume)
        self.activeVolume = clamped
        self.player?.volume = clamped
        self.preparedNextPlayer?.volume = clamped
        await fallback.applyOutputVolume(clamped)
    }

    public var currentOutputVolume: Float { activeVolume }

    private static func formatBackendName(voice: String, speed: Float, variant: Supertonic3ANEVariant) -> String {
        let variantSuffix = (variant == .w8) ? " · W8" : ""
        let speedStr = String(format: "%.2fx", speed)
        return "Supertonic 3 Native ANE (\(voice) · \(speedStr)\(variantSuffix) · 0% GPU)"
    }

    private func cancelIdleUnload() {
        idleUnloadTask?.cancel()
        idleUnloadTask = nil
        activityGeneration &+= 1
    }

    private func scheduleIdleUnloadIfNeeded() {
        idleUnloadTask?.cancel()
        idleUnloadTask = nil
        guard hasEverUsedEngine, let seconds = idleUnloadSeconds, seconds > 0, !speakingState else {
            return
        }
        let expectedGen = activityGeneration
        let sleepNs = UInt64(max(0.05, seconds) * 1_000_000_000.0)
        idleUnloadTask = Task { @MainActor [weak self] in
            do {
                try await Task.sleep(nanoseconds: sleepNs)
            } catch {
                return
            }
            guard !Task.isCancelled,
                  let self,
                  self.activityGeneration == expectedGen,
                  !self.speakingState
            else {
                return
            }
            self.idleUnloadTask = nil
            self.hasEverUsedEngine = false
            await self.engineController.unloadModels()
        }
    }

    public func applyVoicePreferences(voice: String, speed: Float) async {
        let normalizedVoice = SpeechOutputPreferences.normalizeVoice(voice)
        let clampedSpeed = SpeechOutputPreferences.clampSpeed(speed)
        self.activeVoice = normalizedVoice
        self.activeSpeed = clampedSpeed
        self.nameBox.set(Self.formatBackendName(voice: normalizedVoice, speed: clampedSpeed, variant: configuration.variant))
        await fallback.applyVoicePreferences(voice: normalizedVoice, speed: clampedSpeed)
    }

    public var isSpeaking: Bool {
        get async {
            if speakingState || (player?.isPlaying == true) {
                return true
            }
            return await fallback.isSpeaking
        }
    }

    public func prewarm() async {
        cancelIdleUnload()
        hasEverUsedEngine = true
        await engineController.prewarm()
        scheduleIdleUnloadIfNeeded()
    }

    public func unloadModels() async {
        cancelIdleUnload()
        await stopPlayback(rescheduleIdleUnload: false)
        hasEverUsedEngine = false
        await engineController.unloadModels()
    }

    public func speak(_ text: String, rate: Float? = nil) async {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        let chunks = AudioSignalProcessor.splitForSpokenChunksWithPauses(
            trimmed,
            maxCharacters: configuration.maxChunkCharacters,
            firstChunkTargetCharacters: configuration.firstChunkTargetCharacters
        )
        guard !chunks.isEmpty else { return }

        cancelIdleUnload()
        playbackGeneration &+= 1
        let myGen = playbackGeneration
        stopActivePlaybackSynchronously()
        await fallback.stopImmediately()
        guard self.playbackGeneration == myGen else { return }

        let targetVoice = self.activeVoice
        let targetSpeed: Float = rate.map { SpeechOutputPreferences.clampSpeed($0) } ?? self.activeSpeed
        let controller = self.engineController
        let speakStartNs = DispatchTime.now().uptimeNanoseconds
        hasEverUsedEngine = true
        speakingState = true

        playbackTask = Task { @MainActor [weak self] in
            guard let self else { return }
            defer {
                if self.playbackGeneration == myGen {
                    self.activeNextPrepTask?.cancel()
                    self.activeNextPrepTask = nil
                    self.activeNextSynthTask?.cancel()
                    self.activeNextSynthTask = nil
                    self.preparedNextPlayer?.stop()
                    self.preparedNextPlayer = nil
                    self.speakingState = false
                    self.playbackTask = nil
                    self.scheduleIdleUnloadIfNeeded()
                }
            }

            let firstSynthTask = Task.detached(priority: .userInitiated) {
                await controller.synthesizeWAVWithTelemetry(text: chunks[0].text, voice: targetVoice, speed: targetSpeed)
            }
            self.activeNextSynthTask = firstSynthTask
            var nextPrepTask: Task<Supertonic3WAVSynthesisResult?, Never>? = nil
            var nextSynthTask: Task<Supertonic3WAVSynthesisResult?, Never>? = firstSynthTask

            for idx in chunks.indices {
                guard !Task.isCancelled, self.playbackGeneration == myGen else {
                    nextPrepTask?.cancel()
                    nextSynthTask?.cancel()
                    return
                }

                let synthResult: Supertonic3WAVSynthesisResult?
                let prebuiltPlayer: AVAudioPlayer?
                if let prep = nextPrepTask {
                    synthResult = await prep.value
                    if self.playbackGeneration == myGen {
                        self.activeNextPrepTask = nil
                        prebuiltPlayer = self.preparedNextPlayer
                        self.preparedNextPlayer = nil
                    } else {
                        prebuiltPlayer = nil
                    }
                } else {
                    synthResult = await nextSynthTask?.value
                    prebuiltPlayer = nil
                }
                if self.playbackGeneration == myGen && self.activeNextSynthTask == nextSynthTask {
                    self.activeNextSynthTask = nil
                }

                guard !Task.isCancelled, self.playbackGeneration == myGen else {
                    prebuiltPlayer?.stop()
                    nextPrepTask?.cancel()
                    nextSynthTask?.cancel()
                    return
                }

                if idx + 1 < chunks.count {
                    let upcoming = chunks[idx + 1].text
                    let synthTask = Task.detached(priority: .userInitiated) {
                        await controller.synthesizeWAVWithTelemetry(text: upcoming, voice: targetVoice, speed: targetSpeed)
                    }
                    nextSynthTask = synthTask
                    self.activeNextSynthTask = synthTask
                    let customPlayer = self.chunkPlayer
                    let prepTask = Task { @MainActor [weak self] () -> Supertonic3WAVSynthesisResult? in
                        let res = await synthTask.value
                        guard !Task.isCancelled, let res, !res.wavData.isEmpty, let self, self.playbackGeneration == myGen else {
                            return nil
                        }
                        if customPlayer != nil {
                            return res
                        }
                        let prepared = try? AVAudioPlayer(data: res.wavData)
                        prepared?.volume = self.activeVolume
                        prepared?.prepareToPlay()
                        guard !Task.isCancelled, self.playbackGeneration == myGen else {
                            prepared?.stop()
                            return nil
                        }
                        self.preparedNextPlayer?.stop()
                        self.preparedNextPlayer = prepared
                        return res
                    }
                    nextPrepTask = prepTask
                    self.activeNextPrepTask = prepTask
                } else {
                    nextSynthTask = nil
                    nextPrepTask = nil
                }

                guard !Task.isCancelled, self.playbackGeneration == myGen else {
                    prebuiltPlayer?.stop()
                    nextPrepTask?.cancel()
                    nextSynthTask?.cancel()
                    return
                }

                if let synthResult, !synthResult.wavData.isEmpty {
                    if idx == 0 {
                        let ttfaMs = Double(DispatchTime.now().uptimeNanoseconds - speakStartNs) / 1_000_000.0
                        SkydiveRuntimeLogger.shared.info(
                            "tts",
                            String(
                                format: "supertonic3_first_chunk chunks=%d chunk0Chars=%d bucket=%@ coldLoad=%@ loadMs=%.1f synthMs=%.1f ttfaMs=%.1f",
                                chunks.count,
                                chunks[0].text.count,
                                synthResult.bucketName,
                                synthResult.wasColdLoad ? "true" : "false",
                                synthResult.modelLoadMs,
                                synthResult.synthMs,
                                ttfaMs
                            )
                        )
                    }
                    if let customPlayer = self.chunkPlayer {
                        prebuiltPlayer?.stop()
                        await customPlayer(synthResult.wavData, myGen)
                    } else {
                        await self.playWAVAndWait(synthResult.wavData, preparedPlayer: prebuiltPlayer, generation: myGen)
                    }
                    guard !Task.isCancelled, self.playbackGeneration == myGen else {
                        nextPrepTask?.cancel()
                        nextSynthTask?.cancel()
                        return
                    }
                    if idx + 1 < chunks.count {
                        let pauseSeconds = chunks[idx].pauseAfterSeconds(atSpeed: targetSpeed)
                        if pauseSeconds > 0.005 {
                            if let customPause = self.pauseHandler {
                                await customPause(pauseSeconds, myGen)
                            } else {
                                let ns = UInt64(max(0.0, pauseSeconds) * 1_000_000_000.0)
                                try? await Task.sleep(nanoseconds: ns)
                            }
                            guard !Task.isCancelled, self.playbackGeneration == myGen else {
                                nextPrepTask?.cancel()
                                nextSynthTask?.cancel()
                                return
                            }
                        }
                    }
                } else {
                    prebuiltPlayer?.stop()
                    nextPrepTask?.cancel()
                    nextSynthTask?.cancel()
                    self.activeNextPrepTask = nil
                    self.activeNextSynthTask = nil
                    self.preparedNextPlayer?.stop()
                    self.preparedNextPlayer = nil
                    guard !Task.isCancelled, self.playbackGeneration == myGen else {
                        return
                    }
                    let remaining = SpokenTextChunk.joinPreservingBoundaries(chunks[idx...])
                    await self.fallback.speak(remaining, rate: rate)
                    return
                }
            }
        }
    }

    private func stopActivePlaybackSynchronously() {
        speakingState = false
        playbackTask?.cancel()
        playbackTask = nil
        activeNextPrepTask?.cancel()
        activeNextPrepTask = nil
        activeNextSynthTask?.cancel()
        activeNextSynthTask = nil
        preparedNextPlayer?.stop()
        preparedNextPlayer = nil
        player?.stop()
        player = nil
        if let cont = chunkCompletion {
            chunkCompletion = nil
            cont.resume()
        }
    }

    public func stopSynchronouslyForImmediateAbort() {
        playbackGeneration &+= 1
        stopActivePlaybackSynchronously()
        fallback.stopSynchronouslyForImmediateAbort()
        scheduleIdleUnloadIfNeeded()
    }

    public func stopImmediately() async {
        await stopPlayback(rescheduleIdleUnload: true)
    }

    private func stopPlayback(rescheduleIdleUnload: Bool) async {
        playbackGeneration &+= 1
        let stopGen = playbackGeneration
        stopActivePlaybackSynchronously()
        fallback.stopSynchronouslyForImmediateAbort()
        if rescheduleIdleUnload && playbackGeneration == stopGen {
            scheduleIdleUnloadIfNeeded()
        }
    }

    private func playWAVAndWait(_ data: Data, preparedPlayer: AVAudioPlayer? = nil, generation myGen: UInt64) async {
        guard !Task.isCancelled, self.playbackGeneration == myGen else {
            preparedPlayer?.stop()
            return
        }
        do {
            let audioPlayer = try (preparedPlayer ?? AVAudioPlayer(data: data))
            audioPlayer.volume = self.activeVolume
            audioPlayer.delegate = self
            guard !Task.isCancelled, self.playbackGeneration == myGen else {
                audioPlayer.stop()
                return
            }
            self.player = audioPlayer
            await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                guard !Task.isCancelled, self.playbackGeneration == myGen else {
                    if self.player === audioPlayer { self.player = nil }
                    audioPlayer.stop()
                    continuation.resume()
                    return
                }
                self.chunkCompletion = continuation
                if !audioPlayer.play() {
                    if self.player === audioPlayer { self.player = nil }
                    self.chunkCompletion = nil
                    continuation.resume()
                }
            }
        } catch {
            if self.playbackGeneration == myGen {
                self.player = nil
            }
        }
    }

    public nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        let playerID = ObjectIdentifier(player)
        Task { @MainActor [weak self] in
            guard let self, self.player.map(ObjectIdentifier.init) == playerID else { return }
            self.player = nil
            if let cont = self.chunkCompletion {
                self.chunkCompletion = nil
                cont.resume()
            }
        }
    }

    public nonisolated func audioPlayerDecodeErrorDidOccur(_ player: AVAudioPlayer, error: (any Error)?) {
        let playerID = ObjectIdentifier(player)
        Task { @MainActor [weak self] in
            guard let self, self.player.map(ObjectIdentifier.init) == playerID else { return }
            self.player = nil
            if let cont = self.chunkCompletion {
                self.chunkCompletion = nil
                cont.resume()
            }
        }
    }
}

/// Canonical factory selecting Skydive's default `SpeechOutputBackend`:
/// 1. Explicit `SKYDIVE_TTS_ENGINE=apple|avspeech` -> `AVSpeechOutputBackend`
/// 2. Explicit `SKYDIVE_TTS_ENGINE=http|daemon` -> `LocalHTTPNeuralTTSBackend`
/// 3. Explicit `SKYDIVE_TTS_URL`/`SUPERTONIC_URL` (unless `SKYDIVE_TTS_ENGINE` forces native ANE) -> `LocalHTTPNeuralTTSBackend`
/// 4. Default native in-process Supertonic 3 Pure-ANE (`Supertonic3NativeANESpeechOutputBackend`) when installed
/// 5. Fallback -> `LocalHTTPNeuralTTSBackend` (which falls back to `AVSpeechOutputBackend` if unreachable)
public enum SpeechOutputBackendFactory {
    @MainActor
    public static func makeDefault(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        defaults: UserDefaults = SkydivePreferences.sharedStore(),
        memoryPolicy: SkydiveMemoryPolicy? = nil
    ) -> any SpeechOutputBackend {
        let policy = memoryPolicy ?? SkydiveMemoryPolicy.resolve(environment: environment)
        let rawEngine = environment["SKYDIVE_TTS_ENGINE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() ?? ""

        let volume = SpeechOutputPreferences.resolveVolume(environment: environment, defaults: defaults)

        if rawEngine == "apple" || rawEngine == "avspeech" {
            let speed = SpeechOutputPreferences.resolveSpeed(environment: environment, defaults: defaults)
            let mapped = AVSpeechUtteranceDefaultSpeechRate * (speed / SpeechOutputPreferences.defaultSpeed)
            let clamped = max(AVSpeechUtteranceMinimumSpeechRate, min(AVSpeechUtteranceMaximumSpeechRate, mapped))
            return AVSpeechOutputBackend(defaultRate: clamped, defaultVolume: volume)
        }
        if rawEngine == "http" || rawEngine == "daemon" {
            return LocalHTTPNeuralTTSBackend.makeFromEnvironment(environment, defaults: defaults)
        }

        let explicitURL = environment["SKYDIVE_TTS_URL"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let supertonicURL = environment["SUPERTONIC_URL"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let hasExplicitHTTPURL = !(explicitURL?.isEmpty ?? true) || !(supertonicURL?.isEmpty ?? true)
        let forcesNativeANE = rawEngine == "ane" || rawEngine == "native" || rawEngine == "supertonic-ane"
        if hasExplicitHTTPURL && !forcesNativeANE {
            return LocalHTTPNeuralTTSBackend.makeFromEnvironment(environment, defaults: defaults)
        }

        if let cfg = Supertonic3ANEConfiguration.fromEnvironment(environment, defaults: defaults) {
            return Supertonic3NativeANESpeechOutputBackend(
                configuration: cfg,
                fallback: AVSpeechOutputBackend(defaultVolume: volume),
                idleUnloadSeconds: policy.ttsIdleUnloadSeconds,
                volume: volume
            )
        }

        return LocalHTTPNeuralTTSBackend.makeFromEnvironment(environment, defaults: defaults)
    }
}
