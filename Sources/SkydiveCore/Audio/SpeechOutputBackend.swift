import AVFAudio
import Foundation

/// Canonical abstraction for low-latency spoken reading with instant barge-in cancellation.
public protocol SpeechOutputBackend: Sendable {
    var backendName: String { get }
    var isSpeaking: Bool { get async }
    func speak(_ text: String, rate: Float?) async
    func stopImmediately() async
}

/// Native macOS `AVSpeechSynthesizer` backend: 0ms cold start and instant `.immediate` stop for VAD barge-in.
@MainActor
public final class AVSpeechOutputBackend: NSObject, SpeechOutputBackend, AVSpeechSynthesizerDelegate {
    public nonisolated let backendName = "macOS AVSpeechSynthesizer"

    private let synthesizer = AVSpeechSynthesizer()
    private var speakingState = false
    private let preferredVoiceIdentifier: String?
    private let defaultRate: Float

    public init(
        preferredVoiceIdentifier: String? = nil,
        defaultRate: Float = AVSpeechUtteranceDefaultSpeechRate * 1.06
    ) {
        self.preferredVoiceIdentifier = preferredVoiceIdentifier
        self.defaultRate = defaultRate
        super.init()
        self.synthesizer.delegate = self
    }

    public var isSpeaking: Bool {
        get async {
            speakingState || synthesizer.isSpeaking
        }
    }

    public func speak(_ text: String, rate: Float? = nil) async {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        if synthesizer.isSpeaking {
            synthesizer.stopSpeaking(at: .immediate)
        }

        let utterance = AVSpeechUtterance(string: trimmed)
        utterance.rate = rate ?? defaultRate
        if let preferredVoiceIdentifier, let voice = AVSpeechSynthesisVoice(identifier: preferredVoiceIdentifier) {
            utterance.voice = voice
        } else if let enhanced = Self.pickBestEnglishVoice() {
            utterance.voice = enhanced
        }

        speakingState = true
        synthesizer.speak(utterance)
    }

    public func stopImmediately() async {
        speakingState = false
        if synthesizer.isSpeaking || synthesizer.isPaused {
            synthesizer.stopSpeaking(at: .immediate)
        }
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
        Task { @MainActor [weak self] in
            self?.speakingState = false
        }
    }

    public nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        Task { @MainActor [weak self] in
            self?.speakingState = false
        }
    }
}

/// Local neural TTS backend defaulting to the user's Supertonic 3 server (`http://127.0.0.1:8766/v1/audio/speech`,
/// voice `F4`) with ~180-character pipelined sentence chunking, 6 ms onset/offset anti-pop fade ramps,
/// and instant barge-in cancellation. Falls back to `AVSpeechOutputBackend` only if Supertonic is unreachable.
@MainActor
public final class LocalHTTPNeuralTTSBackend: NSObject, SpeechOutputBackend, AVAudioPlayerDelegate {
    public nonisolated let backendName: String

    private let endpointURL: URL
    private let model: String
    private let voice: String
    private let fadeMs: Double
    private let maxChunkCharacters: Int
    private let fallback: AVSpeechOutputBackend
    private var player: AVAudioPlayer?
    private var playbackTask: Task<Void, Never>?
    private var chunkCompletion: CheckedContinuation<Void, Never>?
    private var speakingState = false

    public static let defaultSupertonicEndpoint = URL(string: "http://127.0.0.1:8766/v1/audio/speech")!
    public static let defaultSupertonicModel = "supertonic-3"
    public static let defaultSupertonicVoice = "F4"

    public init(
        endpointURL: URL = LocalHTTPNeuralTTSBackend.defaultSupertonicEndpoint,
        model: String = LocalHTTPNeuralTTSBackend.defaultSupertonicModel,
        voice: String = LocalHTTPNeuralTTSBackend.defaultSupertonicVoice,
        fadeMs: Double = 6.0,
        maxChunkCharacters: Int = 180,
        fallback: AVSpeechOutputBackend = AVSpeechOutputBackend()
    ) {
        self.endpointURL = endpointURL
        self.model = model
        self.voice = voice
        self.fadeMs = fadeMs
        self.maxChunkCharacters = maxChunkCharacters
        self.fallback = fallback
        self.backendName = "Supertonic 3 Local TTS (\(voice) @ \(endpointURL.host ?? "127.0.0.1"):\(endpointURL.port ?? 8766))"
        super.init()
    }

    public static func makeFromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> LocalHTTPNeuralTTSBackend {
        let rawURL = env["SKYDIVE_TTS_URL"]?.trimmingCharacters(in: .whitespacesAndNewlines)
            ?? env["SUPERTONIC_URL"].map { $0.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix("/v1/audio/speech") ? $0 : "\($0.trimmingCharacters(in: .whitespacesAndNewlines))/v1/audio/speech" }
        let url = rawURL.flatMap(URL.init(string:)) ?? defaultSupertonicEndpoint
        let model = env["SKYDIVE_TTS_MODEL"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let voice = env["SUPERTONIC_VOICE"]?.trimmingCharacters(in: .whitespacesAndNewlines)
            ?? env["SKYDIVE_TTS_VOICE"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        return LocalHTTPNeuralTTSBackend(
            endpointURL: url,
            model: (model?.isEmpty == false) ? model! : defaultSupertonicModel,
            voice: (voice?.isEmpty == false) ? voice! : defaultSupertonicVoice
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
        await stopImmediately()

        let chunks = AudioSignalProcessor.splitForSpokenChunks(trimmed, maxCharacters: maxChunkCharacters)
        guard !chunks.isEmpty else { return }

        speakingState = true
        let endpoint = self.endpointURL
        let model = self.model
        let voice = self.voice
        let fadeMs = self.fadeMs

        playbackTask = Task { @MainActor [weak self] in
            guard let self else { return }
            defer {
                self.speakingState = false
                self.playbackTask = nil
            }

            // Pipeline synthesis of chunk i+1 while chunk i is playing (matching Codex talk mode).
            var nextSynthTask: Task<Data?, Never>? = Task.detached(priority: .userInitiated) {
                await Self.synthesizeChunkWAV(
                    text: chunks[0],
                    endpointURL: endpoint,
                    model: model,
                    voice: voice,
                    fadeMs: fadeMs
                )
            }

            for idx in chunks.indices {
                guard !Task.isCancelled else {
                    nextSynthTask?.cancel()
                    return
                }
                let wavData = await nextSynthTask?.value
                if idx + 1 < chunks.count && !Task.isCancelled {
                    let upcoming = chunks[idx + 1]
                    nextSynthTask = Task.detached(priority: .userInitiated) {
                        await Self.synthesizeChunkWAV(
                            text: upcoming,
                            endpointURL: endpoint,
                            model: model,
                            voice: voice,
                            fadeMs: fadeMs
                        )
                    }
                } else {
                    nextSynthTask = nil
                }

                guard !Task.isCancelled else {
                    nextSynthTask?.cancel()
                    return
                }

                if let wavData, !wavData.isEmpty {
                    await self.playWAVAndWait(wavData)
                } else {
                    // Only fall back to AVSpeech if Supertonic is down on the first chunk.
                    nextSynthTask?.cancel()
                    let remaining = chunks[idx...].joined(separator: " ")
                    await self.fallback.speak(remaining, rate: rate)
                    return
                }
            }
        }
    }

    public func stopImmediately() async {
        speakingState = false
        playbackTask?.cancel()
        playbackTask = nil
        player?.stop()
        player = nil
        if let cont = chunkCompletion {
            chunkCompletion = nil
            cont.resume()
        }
        await fallback.stopImmediately()
    }

    private func playWAVAndWait(_ data: Data) async {
        do {
            let audioPlayer = try AVAudioPlayer(data: data)
            audioPlayer.delegate = self
            self.player = audioPlayer
            await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                self.chunkCompletion = continuation
                if !audioPlayer.play() {
                    self.chunkCompletion = nil
                    continuation.resume()
                }
            }
        } catch {
            self.player = nil
        }
    }

    private static func synthesizeChunkWAV(
        text: String,
        endpointURL: URL,
        model: String,
        voice: String,
        fadeMs: Double
    ) async -> Data? {
        var request = URLRequest(url: endpointURL)
        request.httpMethod = "POST"
        request.timeoutInterval = 12
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let body: [String: Any] = [
            "model": model,
            "voice": voice,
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
        Task { @MainActor [weak self] in
            guard let self else { return }
            if let cont = self.chunkCompletion {
                self.chunkCompletion = nil
                cont.resume()
            }
        }
    }
}
