import AppKit
@preconcurrency import CoreAudio
import Darwin
import Foundation
import Synchronization

/// Persisted preferences controlling universal selective background audio ducking
/// via Core Audio Process Tap (`CATapDescription` + `.mutedWhenTapped`).
public enum SystemAudioDuckingPreferences {
    public static let duckDuringDictationKey = "skydive.audio.duckDuringDictation"
    public static let duckDuringReadingKey = "skydive.audio.duckDuringReading"
    public static let duckLevelKey = "skydive.audio.duckLevel"

    public static let duckDuringDictationEnvKey = "SKYDIVE_DUCK_DURING_DICTATION"
    public static let duckDuringReadingEnvKey = "SKYDIVE_DUCK_DURING_READING"
    public static let duckLevelEnvKey = "SKYDIVE_DUCK_LEVEL"
    public static let warmIdleTTLSecondsEnvKey = "SKYDIVE_DUCK_WARM_IDLE_SECONDS"

    public static let defaultDuckDuringDictation = true
    public static let defaultDuckDuringReading = true
    public static let defaultDuckLevel: Float = 0.25
    public static let minDuckLevel: Float = 0.0
    public static let maxDuckLevel: Float = 0.70
    public static let duckLevelStep: Float = 0.05
    public static let duckLevelPresets: [Float] = [0.0, 0.15, 0.25, 0.40, 0.60]
    public static let defaultWarmIdleTTLSeconds: Double = 60.0
    public static let maxWarmIdleTTLSeconds: Double = 300.0

    public static func clampLevel(_ raw: Float) -> Float {
        guard raw.isFinite else { return defaultDuckLevel }
        return max(minDuckLevel, min(maxDuckLevel, raw))
    }

    public static func clampWarmIdleTTLSeconds(_ raw: Double) -> Double {
        guard raw.isFinite else { return defaultWarmIdleTTLSeconds }
        return max(0.0, min(maxWarmIdleTTLSeconds, raw))
    }

    public static func loadWarmIdleTTLSeconds(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Double {
        if let rawStr = environment[warmIdleTTLSecondsEnvKey]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !rawStr.isEmpty,
           let parsed = Double(rawStr),
           parsed.isFinite
        {
            return clampWarmIdleTTLSeconds(parsed)
        }
        return defaultWarmIdleTTLSeconds
    }

    public static func isEnabledForDictation(
        from defaults: UserDefaults = SkydivePreferences.sharedStore(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        resolveBool(
            envKey: duckDuringDictationEnvKey,
            defaultsKey: duckDuringDictationKey,
            defaultValue: defaultDuckDuringDictation,
            from: defaults,
            environment: environment
        )
    }

    public static func isEnabledForReading(
        from defaults: UserDefaults = SkydivePreferences.sharedStore(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        resolveBool(
            envKey: duckDuringReadingEnvKey,
            defaultsKey: duckDuringReadingKey,
            defaultValue: defaultDuckDuringReading,
            from: defaults,
            environment: environment
        )
    }

    public static func loadLevel(
        from defaults: UserDefaults = SkydivePreferences.sharedStore(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Float {
        if let rawStr = environment[duckLevelEnvKey]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !rawStr.isEmpty,
           let parsed = Float(rawStr),
           parsed.isFinite
        {
            return clampLevel(parsed)
        }
        guard let raw = defaults.object(forKey: duckLevelKey) as? NSNumber else {
            return defaultDuckLevel
        }
        return clampLevel(raw.floatValue)
    }

    public static func persistDuckDuringDictation(
        _ enabled: Bool,
        to defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) {
        defaults.set(enabled, forKey: duckDuringDictationKey)
    }

    public static func persistDuckDuringReading(
        _ enabled: Bool,
        to defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) {
        defaults.set(enabled, forKey: duckDuringReadingKey)
    }

    public static func persistLevel(
        _ level: Float,
        to defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) {
        defaults.set(clampLevel(level), forKey: duckLevelKey)
    }

    private static func resolveBool(
        envKey: String,
        defaultsKey: String,
        defaultValue: Bool,
        from defaults: UserDefaults,
        environment: [String: String]
    ) -> Bool {
        if let raw = environment[envKey]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           !raw.isEmpty
        {
            if ["0", "false", "no", "off"].contains(raw) { return false }
            if ["1", "true", "yes", "on"].contains(raw) { return true }
        }
        if defaults.object(forKey: defaultsKey) != nil {
            return defaults.bool(forKey: defaultsKey)
        }
        return defaultValue
    }
}

/// Active Skydive audio role requesting background audio ducking.
public enum SystemAudioDuckingReason: String, Hashable, Sendable {
    case dictation
    case reading
}

/// Pure, allocation-free per-sample gain envelope smoothing transitions between unity (`1.0`)
/// and ducked background volume with zero clicks or pops.
public struct SystemAudioDuckingGainRamp: Sendable, Equatable {
    public static let defaultAttackSeconds: Double = 0.12
    public static let defaultReleaseSeconds: Double = 0.25
    public static let fallbackSampleRate: Double = 48_000.0

    public let attackSeconds: Double
    public let releaseSeconds: Double
    public private(set) var currentGain: Float
    public private(set) var targetGain: Float

    public init(
        initialGain: Float = 1.0,
        targetGain: Float = 1.0,
        attackSeconds: Double = SystemAudioDuckingGainRamp.defaultAttackSeconds,
        releaseSeconds: Double = SystemAudioDuckingGainRamp.defaultReleaseSeconds
    ) {
        self.currentGain = Self.sanitizeGain(initialGain)
        self.targetGain = Self.sanitizeGain(targetGain)
        self.attackSeconds = (attackSeconds.isFinite && attackSeconds > 0) ? attackSeconds : Self.defaultAttackSeconds
        self.releaseSeconds = (releaseSeconds.isFinite && releaseSeconds > 0) ? releaseSeconds : Self.defaultReleaseSeconds
    }

    public var isAtUnityRelease: Bool {
        targetGain >= 0.9999 && currentGain >= 0.9995
    }

    public mutating func setTargetGain(_ newTarget: Float) {
        targetGain = Self.sanitizeGain(newTarget)
    }

    public mutating func stepGain(sampleRate: Double) -> Float {
        let safeRate = (sampleRate.isFinite && sampleRate > 0) ? sampleRate : Self.fallbackSampleRate
        let diff = targetGain - currentGain
        if abs(diff) <= 1e-5 {
            currentGain = targetGain
            return currentGain
        }
        if diff < 0 {
            let step = Float(1.0 / max(1.0, attackSeconds * safeRate))
            currentGain = max(targetGain, currentGain - step)
        } else {
            let step = Float(1.0 / max(1.0, releaseSeconds * safeRate))
            currentGain = min(targetGain, currentGain + step)
        }
        return currentGain
    }

    /// Pure testable DSP helper applying the smooth gain envelope across Float32 channel arrays.
    /// Sanitizes non-finite input samples to `0.0`, duplicates mono to stereo, and zeroes channels > 2.
    public mutating func processFloatBuffers(
        inputChannels: [[Float]],
        outputChannelCount: Int,
        sampleRate: Double
    ) -> [[Float]] {
        let outCh = max(0, outputChannelCount)
        let frameCount = inputChannels.first?.count ?? 0
        guard outCh > 0, frameCount > 0 else {
            return Array(repeating: [], count: outCh)
        }

        var output = Array(repeating: [Float](repeating: 0.0, count: frameCount), count: outCh)
        let inCh = inputChannels.count

        for frame in 0..<frameCount {
            let gain = stepGain(sampleRate: sampleRate)
            for ch in 0..<outCh {
                let rawSample: Float
                if ch == 0 {
                    rawSample = inCh >= 1 && frame < inputChannels[0].count ? inputChannels[0][frame] : 0.0
                } else if ch == 1 {
                    if inCh >= 2 && frame < inputChannels[1].count {
                        rawSample = inputChannels[1][frame]
                    } else if inCh == 1 && frame < inputChannels[0].count {
                        rawSample = inputChannels[0][frame]
                    } else {
                        rawSample = 0.0
                    }
                } else {
                    rawSample = 0.0
                }
                let sanitized = rawSample.isFinite ? rawSample : 0.0
                output[ch][frame] = max(-1.0, min(1.0, sanitized * gain))
            }
        }
        return output
    }

    private static func sanitizeGain(_ raw: Float) -> Float {
        guard raw.isFinite else { return 1.0 }
        return max(0.0, min(1.0, raw))
    }
}

/// Pure, testable configuration resolving how to build the Core Audio Process Tap and
/// private output-only `AudioAggregateDevice` for a target hardware output device.
public struct SystemAudioDuckingTapConfiguration: Sendable, Equatable {
    public let useDeviceStreamTap: Bool
    public let tapDriftCompensation: Bool
    public let tapAutoStart: Bool
    public let includeClockDeviceKey: Bool
    public let initialMuteBehaviorIsUnmuted: Bool

    public init(
        useDeviceStreamTap: Bool,
        tapDriftCompensation: Bool,
        tapAutoStart: Bool,
        includeClockDeviceKey: Bool,
        initialMuteBehaviorIsUnmuted: Bool
    ) {
        self.useDeviceStreamTap = useDeviceStreamTap
        self.tapDriftCompensation = tapDriftCompensation
        self.tapAutoStart = tapAutoStart
        self.includeClockDeviceKey = includeClockDeviceKey
        self.initialMuteBehaviorIsUnmuted = initialMuteBehaviorIsUnmuted
    }

    public static func resolve(
        outputDeviceUID: String,
        outputStreamCount: Int
    ) -> SystemAudioDuckingTapConfiguration {
        let trimmedUID = outputDeviceUID.trimmingCharacters(in: .whitespacesAndNewlines)
        let useDeviceStreamTap = !trimmedUID.isEmpty && outputStreamCount > 0
        return SystemAudioDuckingTapConfiguration(
            useDeviceStreamTap: useDeviceStreamTap,
            tapDriftCompensation: !useDeviceStreamTap,
            tapAutoStart: false,
            includeClockDeviceKey: false,
            initialMuteBehaviorIsUnmuted: true
        )
    }

    public static func buildAggregateDescription(
        aggregateUID: String,
        tapUID: String,
        outputDeviceUID: String,
        config: SystemAudioDuckingTapConfiguration
    ) -> [String: Any] {
        var description: [String: Any] = [
            kAudioAggregateDeviceNameKey: "Skydive Audio Ducker Aggregate",
            kAudioAggregateDeviceUIDKey: aggregateUID,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceIsStackedKey: false,
            kAudioAggregateDeviceTapAutoStartKey: config.tapAutoStart,
            kAudioAggregateDeviceMainSubDeviceKey: outputDeviceUID,
            kAudioAggregateDeviceSubDeviceListKey: [
                [
                    kAudioSubDeviceUIDKey: outputDeviceUID,
                    kAudioSubDeviceDriftCompensationKey: false,
                ],
            ],
            kAudioAggregateDeviceTapListKey: [
                [
                    kAudioSubTapUIDKey: tapUID,
                    kAudioSubTapDriftCompensationKey: config.tapDriftCompensation,
                ],
            ],
        ]
        if config.includeClockDeviceKey {
            description[kAudioAggregateDeviceClockDeviceKey] = outputDeviceUID
        }
        return description
    }
}

/// Lock-free real-time render mode shared between `lifecycleQueue` and the Core Audio IOProc.
public enum SystemAudioDuckingRenderMode: UInt32, Sendable, Equatable {
    /// Phase 1: tap is `.unmuted` and IOProc outputs pure silence while priming buffers.
    case primingSilent = 0
    /// Phase 2: tap is `.mutedWhenTapped` and IOProc renders smooth gain-ramped audio.
    case activePassThrough = 1
}

/// Pure, deterministic state machine governing 2-phase arming (`.unmuted` prime -> `.mutedWhenTapped`),
/// warm-idle keep-alive, output-device rebinding, and sleep/shutdown teardown.
public struct SystemAudioDuckingArmingStateMachine: Sendable, Equatable {
    public static let defaultPrimingCallbackThreshold: Int = 2
    public static let defaultPrimingTimeoutSeconds: Double = 0.08
    public static let defaultReleaseRampGuardSeconds: Double = 0.28

    public enum State: Sendable, Equatable {
        case idle
        case priming(generation: UInt64, validCallbacks: Int, targetGain: Float)
        case ducked(generation: UInt64, targetGain: Float)
        case warmIdle(generation: UInt64)
    }

    public enum Action: Sendable, Equatable {
        case none
        case startColdPriming(generation: UInt64, targetGain: Float)
        case promoteToMutedWhenTapped(generation: UInt64, targetGain: Float)
        case updateActiveTargetGain(Float)
        case activateWarmImmediate(targetGain: Float)
        case rampToUnityAndScheduleTeardown(generation: UInt64, delaySeconds: Double)
        case rebindActiveDevice(generation: UInt64, targetGain: Float)
        case teardownImmediately
    }

    public let primingCallbackThreshold: Int
    public private(set) var state: State = .idle
    private var nextGeneration: UInt64 = 0
    private var pendingTeardownGeneration: UInt64?

    public init(primingCallbackThreshold: Int = SystemAudioDuckingArmingStateMachine.defaultPrimingCallbackThreshold) {
        self.primingCallbackThreshold = max(1, primingCallbackThreshold)
    }

    public mutating func requestDuck(targetGain: Float) -> Action {
        let clamped = SystemAudioDuckingPreferences.clampLevel(targetGain)
        pendingTeardownGeneration = nil
        switch state {
        case .idle:
            nextGeneration &+= 1
            let gen = nextGeneration
            state = .priming(generation: gen, validCallbacks: 0, targetGain: clamped)
            return .startColdPriming(generation: gen, targetGain: clamped)
        case .priming(let gen, let count, _):
            state = .priming(generation: gen, validCallbacks: count, targetGain: clamped)
            return .none
        case .ducked(let gen, _):
            state = .ducked(generation: gen, targetGain: clamped)
            return .updateActiveTargetGain(clamped)
        case .warmIdle(let gen):
            state = .ducked(generation: gen, targetGain: clamped)
            return .activateWarmImmediate(targetGain: clamped)
        }
    }

    public mutating func updateTargetGain(_ targetGain: Float) -> Action {
        let clamped = SystemAudioDuckingPreferences.clampLevel(targetGain)
        switch state {
        case .priming(let gen, let count, _):
            state = .priming(generation: gen, validCallbacks: count, targetGain: clamped)
            return .none
        case .ducked(let gen, _):
            state = .ducked(generation: gen, targetGain: clamped)
            return .updateActiveTargetGain(clamped)
        case .idle, .warmIdle:
            return .none
        }
    }

    public mutating func observePrimingCallback(generation: UInt64, hasValidInputBuffer: Bool) -> Action {
        guard hasValidInputBuffer,
              case .priming(let activeGen, let count, let targetGain) = state,
              activeGen == generation
        else {
            return .none
        }
        let updatedCount = count + 1
        if updatedCount >= primingCallbackThreshold {
            state = .ducked(generation: activeGen, targetGain: targetGain)
            return .promoteToMutedWhenTapped(generation: activeGen, targetGain: targetGain)
        }
        state = .priming(generation: activeGen, validCallbacks: updatedCount, targetGain: targetGain)
        return .none
    }

    public mutating func primingTimeoutFired(generation: UInt64) -> Action {
        guard case .priming(let activeGen, _, let targetGain) = state,
              activeGen == generation
        else {
            return .none
        }
        state = .ducked(generation: activeGen, targetGain: targetGain)
        return .promoteToMutedWhenTapped(generation: activeGen, targetGain: targetGain)
    }

    public mutating func requestRelease(warmIdleTTLSeconds: Double) -> Action {
        let safeTTL = SystemAudioDuckingPreferences.clampWarmIdleTTLSeconds(warmIdleTTLSeconds)
        switch state {
        case .idle:
            return .none
        case .priming:
            state = .idle
            pendingTeardownGeneration = nil
            return .teardownImmediately
        case .ducked(let gen, _):
            if safeTTL > 0 {
                state = .warmIdle(generation: gen)
                pendingTeardownGeneration = nil
                let delay = max(Self.defaultReleaseRampGuardSeconds, safeTTL)
                return .rampToUnityAndScheduleTeardown(generation: gen, delaySeconds: delay)
            } else {
                state = .idle
                pendingTeardownGeneration = gen
                return .rampToUnityAndScheduleTeardown(
                    generation: gen,
                    delaySeconds: Self.defaultReleaseRampGuardSeconds
                )
            }
        case .warmIdle:
            return .none
        }
    }

    public mutating func idleTimeoutFired(generation: UInt64) -> Action {
        switch state {
        case .warmIdle(let activeGen) where activeGen == generation:
            state = .idle
            pendingTeardownGeneration = nil
            return .teardownImmediately
        case .idle where pendingTeardownGeneration == generation:
            pendingTeardownGeneration = nil
            return .teardownImmediately
        default:
            return .none
        }
    }

    public mutating func defaultOutputDeviceChanged(
        newDeviceID: AudioObjectID,
        boundDeviceID: AudioObjectID
    ) -> Action {
        guard newDeviceID != kAudioObjectUnknown, newDeviceID != boundDeviceID else {
            return .none
        }
        switch state {
        case .idle:
            return .none
        case .warmIdle:
            state = .idle
            pendingTeardownGeneration = nil
            return .teardownImmediately
        case .priming(_, _, let targetGain), .ducked(_, let targetGain):
            nextGeneration &+= 1
            let newGen = nextGeneration
            pendingTeardownGeneration = nil
            state = .priming(generation: newGen, validCallbacks: 0, targetGain: targetGain)
            return .rebindActiveDevice(generation: newGen, targetGain: targetGain)
        }
    }

    public mutating func systemWillSleep() -> Action {
        let wasIdle = (state == .idle && pendingTeardownGeneration == nil)
        state = .idle
        pendingTeardownGeneration = nil
        return wasIdle ? .none : .teardownImmediately
    }

    public mutating func stopImmediately() -> Action {
        state = .idle
        pendingTeardownGeneration = nil
        return .teardownImmediately
    }
}

/// Canonical abstraction controlling selective background audio ducking.
public protocol SystemAudioDuckingControlling: Sendable {
    func setDucking(active: Bool, targetGain: Float)
    func updateTargetGain(_ targetGain: Float)
    func stopImmediately()
}

/// Default no-op controller used in unit tests and headless environments so tests never touch audio hardware.
public final class NoopSystemAudioDuckingController: SystemAudioDuckingControlling, @unchecked Sendable {
    public init() {}
    public func setDucking(active: Bool, targetGain: Float) {}
    public func updateTargetGain(_ targetGain: Float) {}
    public func stopImmediately() {}
}

/// Reference-counted `@MainActor` coordinator mapping Skydive's active dictation/reading reasons
/// and persisted preferences to a single `SystemAudioDuckingControlling` instance.
@MainActor
public final class SystemAudioDuckingCoordinator {
    public private(set) var duckDuringDictation: Bool
    public private(set) var duckDuringReading: Bool
    public private(set) var duckLevel: Float
    public private(set) var activeReasons: Set<SystemAudioDuckingReason> = []
    public private(set) var isCurrentlyDucked: Bool = false

    private let controller: any SystemAudioDuckingControlling
    private let isPermissionAllowed: @Sendable () -> Bool
    private var lastAppliedTargetGain: Float?

    public init(
        controller: any SystemAudioDuckingControlling,
        duckDuringDictation: Bool = SystemAudioDuckingPreferences.defaultDuckDuringDictation,
        duckDuringReading: Bool = SystemAudioDuckingPreferences.defaultDuckDuringReading,
        duckLevel: Float = SystemAudioDuckingPreferences.defaultDuckLevel,
        isPermissionAllowed: @escaping @Sendable () -> Bool = {
            SkydivePermissionPreferences.isSystemAudioCaptureAllowed()
        }
    ) {
        self.controller = controller
        self.duckDuringDictation = duckDuringDictation
        self.duckDuringReading = duckDuringReading
        self.duckLevel = SystemAudioDuckingPreferences.clampLevel(duckLevel)
        self.isPermissionAllowed = isPermissionAllowed
    }

    public func setReasonActive(_ reason: SystemAudioDuckingReason, active: Bool) {
        if active {
            activeReasons.insert(reason)
        } else {
            activeReasons.remove(reason)
        }
        reconcile()
    }

    public func updatePreferences(
        duckDuringDictation: Bool? = nil,
        duckDuringReading: Bool? = nil,
        duckLevel: Float? = nil
    ) {
        if let duckDuringDictation {
            self.duckDuringDictation = duckDuringDictation
        }
        if let duckDuringReading {
            self.duckDuringReading = duckDuringReading
        }
        if let duckLevel {
            self.duckLevel = SystemAudioDuckingPreferences.clampLevel(duckLevel)
        }
        reconcile()
        if !self.duckDuringDictation && !self.duckDuringReading && !isCurrentlyDucked {
            controller.stopImmediately()
        }
    }

    public func reconcile() {
        let wantsDuck = (activeReasons.contains(.dictation) && duckDuringDictation)
            || (activeReasons.contains(.reading) && duckDuringReading)
        let shouldDuck = wantsDuck && isPermissionAllowed()

        if shouldDuck {
            if !isCurrentlyDucked {
                isCurrentlyDucked = true
                lastAppliedTargetGain = duckLevel
                controller.setDucking(active: true, targetGain: duckLevel)
            } else if lastAppliedTargetGain.map({ abs($0 - duckLevel) > 1e-4 }) ?? true {
                lastAppliedTargetGain = duckLevel
                controller.updateTargetGain(duckLevel)
            }
        } else if isCurrentlyDucked {
            isCurrentlyDucked = false
            lastAppliedTargetGain = nil
            controller.setDucking(active: false, targetGain: 1.0)
        }
    }

    public func stopImmediately() {
        activeReasons.removeAll()
        isCurrentlyDucked = false
        lastAppliedTargetGain = nil
        controller.stopImmediately()
    }
}

/// Universal macOS selective background audio ducker powered by a stream-matched Core Audio Process Tap
/// (`CATapDescription` with 2-phase `.unmuted` priming -> `.mutedWhenTapped`) feeding a private
/// output-only `AudioAggregateDevice` with warm-idle keep-alive and a lock-free real-time IOProc.
///
/// - Excludes Skydive's own process so Skydive TTS plays cleanly at 100% of Reading Volume.
/// - Attaches ONLY the default output device (never any input device), keeping Bluetooth headphones
///   in full-quality stereo A2DP without dropping to mono HFP/SCO.
/// - Phase 1 starts the tap `.unmuted` while the IOProc outputs silence until primed buffers arrive;
///   Phase 2 atomically flips the tap to `.mutedWhenTapped` and smoothly ramps gain `1.0 -> duckLevel`.
/// - Keeps the stream-matched tap alive in unity passthrough (`gain = 1.0`) during a configurable
///   warm-idle TTL (default `60 s`) so subsequent enables are zero-HAL-call atomic gain ramps.
/// - Rebinds automatically whenever `kAudioHardwarePropertyDefaultOutputDevice` changes and tears
///   down cleanly before system sleep, on explicit stop, or when all ducking preferences are disabled.
public final class CoreAudioSystemAudioDucker: SystemAudioDuckingControlling, @unchecked Sendable {
    /// Lock-free state shared between `lifecycleQueue` and the serialized Core Audio IOProc thread.
    private final class RealtimeDuckingRenderState: @unchecked Sendable {
        let renderMode = Atomic<UInt32>(SystemAudioDuckingRenderMode.primingSilent.rawValue)
        let targetGainBits: Atomic<UInt32>
        let currentGainBits: Atomic<UInt32>
        let primedCallbacks = Atomic<Int>(0)
        let primeSignaled = Atomic<Bool>(false)

        // Strictly owned by Core Audio's serialized IOProc thread.
        var ramp: SystemAudioDuckingGainRamp

        let tapStartBufferIndex: Int
        let sampleRate: Double
        let primingThreshold: Int
        let primeSignalSource: DispatchSourceUserDataAdd

        init(
            initialMode: SystemAudioDuckingRenderMode,
            initialGain: Float,
            targetGain: Float,
            tapStartBufferIndex: Int,
            sampleRate: Double,
            primingThreshold: Int,
            primeSignalSource: DispatchSourceUserDataAdd
        ) {
            self.renderMode.store(initialMode.rawValue, ordering: .relaxed)
            self.targetGainBits = Atomic<UInt32>(targetGain.bitPattern)
            self.currentGainBits = Atomic<UInt32>(initialGain.bitPattern)
            self.ramp = SystemAudioDuckingGainRamp(initialGain: initialGain, targetGain: targetGain)
            self.tapStartBufferIndex = tapStartBufferIndex
            self.sampleRate = sampleRate
            self.primingThreshold = max(1, primingThreshold)
            self.primeSignalSource = primeSignalSource
        }
    }

    private let lifecycleQueue = DispatchQueue(label: "com.skydive.audio.ducker", qos: .userInteractive)
    private let warmIdleTTLSeconds: Double

    // Strictly owned by `lifecycleQueue`.
    private var stateMachine = SystemAudioDuckingArmingStateMachine()
    private var tapID: AudioObjectID = kAudioObjectUnknown
    private var activeTapDescriptionAny: AnyObject?
    private var activeTapConfig: SystemAudioDuckingTapConfiguration?
    private var aggregateDeviceID: AudioObjectID = kAudioObjectUnknown
    private var ioProcID: AudioDeviceIOProcID?
    private var boundOutputDeviceID: AudioObjectID = kAudioObjectUnknown
    private var outputDeviceListenerBlock: AudioObjectPropertyListenerBlock?
    private var sleepObserverToken: (any NSObjectProtocol)?
    private var primeSignalSource: DispatchSourceUserDataAdd?
    private var activeRenderState: RealtimeDuckingRenderState?
    private var isStarted: Bool = false
    private var activeGeneration: UInt64 = 0
    private var primingStartedAtHostTime: CFAbsoluteTime = 0
    private var pendingReleaseWorkItem: DispatchWorkItem?
    private var pendingPrimeTimeoutWorkItem: DispatchWorkItem?

    public init(warmIdleTTLSeconds: Double = SystemAudioDuckingPreferences.loadWarmIdleTTLSeconds()) {
        self.warmIdleTTLSeconds = SystemAudioDuckingPreferences.clampWarmIdleTTLSeconds(warmIdleTTLSeconds)
    }

    deinit {
        stopImmediately()
    }

    public func setDucking(active: Bool, targetGain: Float) {
        let clamped = SystemAudioDuckingPreferences.clampLevel(targetGain)
        lifecycleQueue.async { [weak self] in
            guard let self else { return }
            if active {
                self.cancelPendingReleaseLocked()
                let action = self.stateMachine.requestDuck(targetGain: clamped)
                self.applyStateActionLocked(action)
            } else {
                let action = self.stateMachine.requestRelease(warmIdleTTLSeconds: self.warmIdleTTLSeconds)
                self.applyStateActionLocked(action)
            }
        }
    }

    public func updateTargetGain(_ targetGain: Float) {
        let clamped = SystemAudioDuckingPreferences.clampLevel(targetGain)
        lifecycleQueue.async { [weak self] in
            guard let self else { return }
            let action = self.stateMachine.updateTargetGain(clamped)
            self.applyStateActionLocked(action)
        }
    }

    public func stopImmediately() {
        lifecycleQueue.sync {
            _ = stateMachine.stopImmediately()
            teardownLocked()
        }
    }

    // MARK: - State Machine Action Interpreter (lifecycleQueue only)

    private func applyStateActionLocked(_ action: SystemAudioDuckingArmingStateMachine.Action) {
        switch action {
        case .none:
            break
        case .startColdPriming(let generation, let targetGain):
            startOnActiveOutputDeviceLocked(
                generation: generation,
                initialGain: 1.0,
                targetGain: targetGain,
                startDirectlyMuted: false
            )
        case .promoteToMutedWhenTapped(let generation, let targetGain):
            promoteTapToMutedWhenTappedLocked(generation: generation, targetGain: targetGain)
        case .updateActiveTargetGain(let targetGain):
            activeRenderState?.targetGainBits.store(targetGain.bitPattern, ordering: .relaxed)
        case .activateWarmImmediate(let targetGain):
            guard isStarted, let renderState = activeRenderState else {
                let gen = activeGeneration
                startOnActiveOutputDeviceLocked(
                    generation: gen,
                    initialGain: 1.0,
                    targetGain: targetGain,
                    startDirectlyMuted: false
                )
                return
            }
            cancelPendingReleaseLocked()
            renderState.targetGainBits.store(targetGain.bitPattern, ordering: .relaxed)
            renderState.renderMode.store(SystemAudioDuckingRenderMode.activePassThrough.rawValue, ordering: .releasing)
            SkydiveRuntimeLogger.shared.info(
                "audio.duck",
                String(format: "ducking activated (warm) target=%.2f", targetGain)
            )
        case .rampToUnityAndScheduleTeardown(let generation, let delaySeconds):
            cancelPendingPrimeTimeoutLocked()
            cancelPendingReleaseLocked()
            activeRenderState?.targetGainBits.store(Float(1.0).bitPattern, ordering: .relaxed)
            let workItem = DispatchWorkItem { [weak self] in
                guard let self else { return }
                let timeoutAction = self.stateMachine.idleTimeoutFired(generation: generation)
                self.applyStateActionLocked(timeoutAction)
            }
            pendingReleaseWorkItem = workItem
            lifecycleQueue.asyncAfter(deadline: .now() + delaySeconds, execute: workItem)
        case .rebindActiveDevice(let generation, let targetGain):
            cancelPendingReleaseLocked()
            let currentGain = activeRenderState.map {
                Float(bitPattern: $0.currentGainBits.load(ordering: .relaxed))
            } ?? 1.0
            startOnActiveOutputDeviceLocked(
                generation: generation,
                initialGain: currentGain,
                targetGain: targetGain,
                startDirectlyMuted: false
            )
        case .teardownImmediately:
            teardownLocked()
        }
    }

    private func handlePrimingReadyLocked(generation: UInt64) {
        guard generation == activeGeneration, isStarted, let renderState = activeRenderState else { return }
        let threshold = stateMachine.primingCallbackThreshold
        var action: SystemAudioDuckingArmingStateMachine.Action = .none
        let observed = max(1, renderState.primedCallbacks.load(ordering: .relaxed))
        let iterations = min(threshold, observed)
        for _ in 0..<iterations {
            let next = stateMachine.observePrimingCallback(generation: generation, hasValidInputBuffer: true)
            if next != .none {
                action = next
                break
            }
        }
        applyStateActionLocked(action)
    }

    private func handlePrimingTimeoutLocked(generation: UInt64) {
        guard generation == activeGeneration else { return }
        pendingPrimeTimeoutWorkItem = nil
        let action = stateMachine.primingTimeoutFired(generation: generation)
        applyStateActionLocked(action)
    }

    private func cancelPendingReleaseLocked() {
        pendingReleaseWorkItem?.cancel()
        pendingReleaseWorkItem = nil
    }

    private func cancelPendingPrimeTimeoutLocked() {
        pendingPrimeTimeoutWorkItem?.cancel()
        pendingPrimeTimeoutWorkItem = nil
    }

    // MARK: - Core Audio Tap + Output-Only Aggregate Lifecycle (lifecycleQueue only)

    private func startOnActiveOutputDeviceLocked(
        generation: UInt64,
        initialGain: Float,
        targetGain: Float,
        startDirectlyMuted: Bool
    ) {
        guard #available(macOS 14.2, *) else {
            SkydiveRuntimeLogger.shared.warn("audio.duck", "CoreAudio Process Tap requires macOS 14.2+")
            _ = stateMachine.stopImmediately()
            return
        }

        teardownLocked()
        activeGeneration = generation

        guard let outputDeviceID = Self.queryDefaultOutputDeviceID(),
              let outputDeviceUID = Self.queryDeviceUID(outputDeviceID),
              !outputDeviceUID.isEmpty
        else {
            SkydiveRuntimeLogger.shared.warn("audio.duck", "no default output device available for ducking")
            _ = stateMachine.stopImmediately()
            return
        }

        let selfProcessObjectID = Self.queryProcessObjectID(forPID: getpid())
        let selfBundleID = Bundle.main.bundleIdentifier?.trimmingCharacters(in: .whitespacesAndNewlines)
        let validBundleID = (selfBundleID?.isEmpty == false) ? selfBundleID : nil

        // Critical safety guard: never start a .mutedWhenTapped re-injection tap without excluding ourselves
        // (would cause an immediate audio feedback loop).
        guard selfProcessObjectID != kAudioObjectUnknown || validBundleID != nil else {
            SkydiveRuntimeLogger.shared.warn(
                "audio.duck",
                "unable to resolve self process/bundle ID; refusing to start ducking tap to avoid feedback"
            )
            _ = stateMachine.stopImmediately()
            return
        }

        let outputStreamCount = Self.queryStreamCount(
            deviceID: outputDeviceID,
            scope: kAudioObjectPropertyScopeOutput
        )
        var effectiveConfig = SystemAudioDuckingTapConfiguration.resolve(
            outputDeviceUID: outputDeviceUID,
            outputStreamCount: outputStreamCount
        )
        let excludedProcesses: [AudioObjectID] = (selfProcessObjectID != kAudioObjectUnknown) ? [selfProcessObjectID] : []
        let initialMuteBehavior: CATapMuteBehavior = (startDirectlyMuted || !effectiveConfig.initialMuteBehaviorIsUnmuted)
            ? .mutedWhenTapped
            : .unmuted

        func makeTapDescription(config: SystemAudioDuckingTapConfiguration) -> CATapDescription {
            let desc: CATapDescription
            if config.useDeviceStreamTap {
                desc = CATapDescription(
                    excludingProcesses: excludedProcesses,
                    deviceUID: outputDeviceUID,
                    stream: 0
                )
            } else {
                desc = CATapDescription(stereoGlobalTapButExcludeProcesses: excludedProcesses)
            }
            if selfProcessObjectID == kAudioObjectUnknown, let bundleID = validBundleID {
                desc.bundleIDs = [bundleID]
                desc.isExclusive = true
            }
            desc.name = "Skydive Background Audio Ducker"
            desc.isPrivate = true
            desc.muteBehavior = initialMuteBehavior
            return desc
        }

        var tapDescription = makeTapDescription(config: effectiveConfig)
        var createdTapID: AudioObjectID = kAudioObjectUnknown
        var tapStatus = AudioHardwareCreateProcessTap(tapDescription, &createdTapID)
        if (tapStatus != noErr || createdTapID == kAudioObjectUnknown), effectiveConfig.useDeviceStreamTap {
            SkydiveRuntimeLogger.shared.warn(
                "audio.duck",
                "stream-matched tap failed (OSStatus=\(tapStatus)); retrying global tap fallback"
            )
            effectiveConfig = SystemAudioDuckingTapConfiguration.resolve(
                outputDeviceUID: "",
                outputStreamCount: 0
            )
            tapDescription = makeTapDescription(config: effectiveConfig)
            createdTapID = kAudioObjectUnknown
            tapStatus = AudioHardwareCreateProcessTap(tapDescription, &createdTapID)
        }

        guard tapStatus == noErr, createdTapID != kAudioObjectUnknown else {
            SkydiveRuntimeLogger.shared.warn(
                "audio.duck",
                "AudioHardwareCreateProcessTap failed (OSStatus=\(tapStatus)); ducking skipped"
            )
            _ = stateMachine.stopImmediately()
            return
        }
        tapID = createdTapID
        activeTapDescriptionAny = tapDescription
        activeTapConfig = effectiveConfig

        // Skip any input streams owned by combo USB headsets so the IOProc reads ONLY the Process Tap.
        let subDeviceInputBufferCount = Self.queryStreamCount(
            deviceID: outputDeviceID,
            scope: kAudioObjectPropertyScopeInput
        )

        let aggUID = "com.skydive.audio-ducker.\(UUID().uuidString)"
        let tapUID = tapDescription.uuid.uuidString
        let aggDescription = SystemAudioDuckingTapConfiguration.buildAggregateDescription(
            aggregateUID: aggUID,
            tapUID: tapUID,
            outputDeviceUID: outputDeviceUID,
            config: effectiveConfig
        )

        var createdAggID: AudioObjectID = kAudioObjectUnknown
        let aggStatus = AudioHardwareCreateAggregateDevice(aggDescription as CFDictionary, &createdAggID)
        guard aggStatus == noErr, createdAggID != kAudioObjectUnknown else {
            SkydiveRuntimeLogger.shared.warn(
                "audio.duck",
                "AudioHardwareCreateAggregateDevice failed (OSStatus=\(aggStatus)); ducking skipped"
            )
            _ = stateMachine.stopImmediately()
            teardownLocked()
            return
        }
        aggregateDeviceID = createdAggID

        let nominalSampleRate = Self.queryEffectiveSampleRate(
            tapID: createdTapID,
            aggregateDeviceID: createdAggID,
            outputDeviceID: outputDeviceID
        )

        let signalSource = DispatchSource.makeUserDataAddSource(queue: lifecycleQueue)
        signalSource.setEventHandler { [weak self] in
            self?.handlePrimingReadyLocked(generation: generation)
        }
        signalSource.resume()
        primeSignalSource = signalSource

        let startMode: SystemAudioDuckingRenderMode = (initialMuteBehavior == .mutedWhenTapped)
            ? .activePassThrough
            : .primingSilent
        let rampTarget: Float = (startMode == .primingSilent) ? initialGain : targetGain
        let renderState = RealtimeDuckingRenderState(
            initialMode: startMode,
            initialGain: initialGain,
            targetGain: rampTarget,
            tapStartBufferIndex: subDeviceInputBufferCount,
            sampleRate: nominalSampleRate,
            primingThreshold: stateMachine.primingCallbackThreshold,
            primeSignalSource: signalSource
        )
        activeRenderState = renderState

        var createdIOProcID: AudioDeviceIOProcID?
        let ioStatus = AudioDeviceCreateIOProcIDWithBlock(&createdIOProcID, createdAggID, nil) { _, inInputData, _, outOutputData, _ in
            Self.processAudioCallback(
                state: renderState,
                inputData: inInputData,
                outputData: outOutputData
            )
        }
        guard ioStatus == noErr, let procID = createdIOProcID else {
            SkydiveRuntimeLogger.shared.warn(
                "audio.duck",
                "AudioDeviceCreateIOProcIDWithBlock failed (OSStatus=\(ioStatus)); ducking skipped"
            )
            _ = stateMachine.stopImmediately()
            teardownLocked()
            return
        }
        ioProcID = procID

        primingStartedAtHostTime = CFAbsoluteTimeGetCurrent()
        let startStatus = AudioDeviceStart(createdAggID, procID)
        guard startStatus == noErr else {
            SkydiveRuntimeLogger.shared.warn(
                "audio.duck",
                "AudioDeviceStart(ducker) failed (OSStatus=\(startStatus)); ducking skipped"
            )
            _ = stateMachine.stopImmediately()
            teardownLocked()
            return
        }

        boundOutputDeviceID = outputDeviceID
        isStarted = true
        installDefaultOutputListenerLocked()
        installSystemSleepObserverLocked()

        if startMode == .primingSilent {
            let timeoutItem = DispatchWorkItem { [weak self] in
                self?.handlePrimingTimeoutLocked(generation: generation)
            }
            pendingPrimeTimeoutWorkItem = timeoutItem
            lifecycleQueue.asyncAfter(
                deadline: .now() + SystemAudioDuckingArmingStateMachine.defaultPrimingTimeoutSeconds,
                execute: timeoutItem
            )
        }

        SkydiveRuntimeLogger.shared.info(
            "audio.duck",
            String(
                format: "ducking started gen=%llu devID=%u uid=\"%@\" streamMatched=%d mode=%@ skipInBufs=%d rate=%.0f target=%.2f warmTTL=%.0fs",
                generation,
                outputDeviceID,
                outputDeviceUID,
                effectiveConfig.useDeviceStreamTap ? 1 : 0,
                startMode == .primingSilent ? "priming" : "direct_muted",
                subDeviceInputBufferCount,
                nominalSampleRate,
                targetGain,
                warmIdleTTLSeconds
            )
        )
    }

    private func promoteTapToMutedWhenTappedLocked(generation: UInt64, targetGain: Float) {
        guard #available(macOS 14.2, *) else { return }
        cancelPendingPrimeTimeoutLocked()
        guard generation == activeGeneration,
              isStarted,
              tapID != kAudioObjectUnknown,
              let tapDesc = activeTapDescriptionAny as? CATapDescription,
              let renderState = activeRenderState
        else {
            return
        }
        guard renderState.renderMode.load(ordering: .relaxed) != SystemAudioDuckingRenderMode.activePassThrough.rawValue else {
            renderState.targetGainBits.store(targetGain.bitPattern, ordering: .relaxed)
            return
        }

        tapDesc.muteBehavior = .mutedWhenTapped
        var descAddr = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyDescription,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var cfDesc: Unmanaged<CATapDescription>? = Unmanaged.passUnretained(tapDesc)
        let size = UInt32(MemoryLayout<Unmanaged<CATapDescription>?>.size)
        let status = withUnsafePointer(to: &cfDesc) { ptr in
            AudioObjectSetPropertyData(tapID, &descAddr, 0, nil, size, ptr)
        }

        guard status == noErr else {
            SkydiveRuntimeLogger.shared.warn(
                "audio.duck",
                "kAudioTapPropertyDescription mute update failed (OSStatus=\(status)); falling back to direct muted tap"
            )
            let currentGain = Float(bitPattern: renderState.currentGainBits.load(ordering: .relaxed))
            startOnActiveOutputDeviceLocked(
                generation: generation,
                initialGain: currentGain,
                targetGain: targetGain,
                startDirectlyMuted: true
            )
            return
        }

        renderState.targetGainBits.store(targetGain.bitPattern, ordering: .relaxed)
        renderState.renderMode.store(SystemAudioDuckingRenderMode.activePassThrough.rawValue, ordering: .releasing)

        let primeMs = max(0.0, (CFAbsoluteTimeGetCurrent() - primingStartedAtHostTime) * 1000.0)
        let callbacks = renderState.primedCallbacks.load(ordering: .relaxed)
        SkydiveRuntimeLogger.shared.info(
            "audio.duck",
            String(
                format: "ducking armed (2-phase) gen=%llu callbacks=%d primeMs=%.1f target=%.2f",
                generation,
                callbacks,
                primeMs,
                targetGain
            )
        )
    }

    private func teardownLocked() {
        cancelPendingReleaseLocked()
        cancelPendingPrimeTimeoutLocked()
        removeSystemObserversLocked()

        if let source = primeSignalSource {
            source.cancel()
            primeSignalSource = nil
        }

        if let procID = ioProcID, aggregateDeviceID != kAudioObjectUnknown {
            if isStarted {
                _ = AudioDeviceStop(aggregateDeviceID, procID)
            }
            _ = AudioDeviceDestroyIOProcID(aggregateDeviceID, procID)
        }
        ioProcID = nil
        isStarted = false
        boundOutputDeviceID = kAudioObjectUnknown
        activeRenderState = nil
        activeTapDescriptionAny = nil
        activeTapConfig = nil

        if aggregateDeviceID != kAudioObjectUnknown {
            _ = AudioHardwareDestroyAggregateDevice(aggregateDeviceID)
            aggregateDeviceID = kAudioObjectUnknown
        }

        if tapID != kAudioObjectUnknown {
            if #available(macOS 14.2, *) {
                _ = AudioHardwareDestroyProcessTap(tapID)
            }
            tapID = kAudioObjectUnknown
        }
    }

    private func installDefaultOutputListenerLocked() {
        removeDefaultOutputListenerLocked()
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            guard let self else { return }
            self.lifecycleQueue.async { [weak self] in
                guard let self, self.isStarted else { return }
                let newOutput = Self.queryDefaultOutputDeviceID() ?? kAudioObjectUnknown
                let action = self.stateMachine.defaultOutputDeviceChanged(
                    newDeviceID: newOutput,
                    boundDeviceID: self.boundOutputDeviceID
                )
                guard action != .none else { return }
                SkydiveRuntimeLogger.shared.info(
                    "audio.duck",
                    "default output changed \(self.boundOutputDeviceID) -> \(newOutput); action=\(action)"
                )
                self.applyStateActionLocked(action)
            }
        }
        let status = AudioObjectAddPropertyListenerBlock(
            AudioObjectID(kAudioObjectSystemObject),
            &addr,
            lifecycleQueue,
            block
        )
        if status == noErr {
            outputDeviceListenerBlock = block
        }
    }

    private func installSystemSleepObserverLocked() {
        removeSystemSleepObserverLocked()
        sleepObserverToken = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.willSleepNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            self.lifecycleQueue.async { [weak self] in
                guard let self else { return }
                let action = self.stateMachine.systemWillSleep()
                guard action != .none else { return }
                SkydiveRuntimeLogger.shared.info("audio.duck", "system will sleep; tearing down ducker tap")
                self.applyStateActionLocked(action)
            }
        }
    }

    private func removeSystemObserversLocked() {
        removeDefaultOutputListenerLocked()
        removeSystemSleepObserverLocked()
    }

    private func removeSystemSleepObserverLocked() {
        guard let token = sleepObserverToken else { return }
        sleepObserverToken = nil
        NSWorkspace.shared.notificationCenter.removeObserver(token)
    }

    private func removeDefaultOutputListenerLocked() {
        guard let block = outputDeviceListenerBlock else { return }
        outputDeviceListenerBlock = nil
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        _ = AudioObjectRemovePropertyListenerBlock(
            AudioObjectID(kAudioObjectSystemObject),
            &addr,
            lifecycleQueue,
            block
        )
    }

    // MARK: - Lock-Free Real-Time IOProc

    private static func processAudioCallback(
        state: RealtimeDuckingRenderState,
        inputData: UnsafePointer<AudioBufferList>,
        outputData: UnsafeMutablePointer<AudioBufferList>
    ) {
        let outBuffers = UnsafeMutableAudioBufferListPointer(outputData)
        guard !outBuffers.isEmpty else { return }

        // Zero output first so partial/missing tap frames or silent priming never leak stale memory.
        for i in 0..<outBuffers.count {
            if let ptr = outBuffers[i].mData, outBuffers[i].mDataByteSize > 0 {
                memset(ptr, 0, Int(outBuffers[i].mDataByteSize))
            }
        }

        let inBuffers = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inputData))
        guard state.tapStartBufferIndex < inBuffers.count else { return }

        let firstIn = inBuffers[state.tapStartBufferIndex]
        let inChannelsPerBuf = max(1, Int(firstIn.mNumberChannels))
        let inBufferCount = inBuffers.count - state.tapStartBufferIndex

        let firstOut = outBuffers[0]
        let outChannelsPerBuf = max(1, Int(firstOut.mNumberChannels))
        let floatSize = MemoryLayout<Float>.size
        let outFrameCount = Int(firstOut.mDataByteSize) / (floatSize * outChannelsPerBuf)
        let inFrameCount = Int(firstIn.mDataByteSize) / (floatSize * inChannelsPerBuf)
        let frameCount = min(outFrameCount, inFrameCount)

        let mode = state.renderMode.load(ordering: .acquiring)
        if mode == SystemAudioDuckingRenderMode.primingSilent.rawValue {
            if frameCount > 0, firstIn.mData != nil {
                let count = state.primedCallbacks.wrappingAdd(1, ordering: .relaxed).newValue
                if count >= state.primingThreshold {
                    let exchanged = state.primeSignaled.compareExchange(
                        expected: false,
                        desired: true,
                        ordering: .relaxed
                    ).exchanged
                    if exchanged {
                        state.primeSignalSource.add(data: 1)
                    }
                }
            }
            return
        }

        guard frameCount > 0 else { return }

        let targetGain = Float(bitPattern: state.targetGainBits.load(ordering: .relaxed))
        state.ramp.setTargetGain(targetGain)

        let isInputInterleaved = (inBufferCount == 1 && inChannelsPerBuf >= 2)
        let isOutputInterleaved = (outBuffers.count == 1 && outChannelsPerBuf >= 2)
        let sampleRate = state.sampleRate

        for frame in 0..<frameCount {
            let gain = state.ramp.stepGain(sampleRate: sampleRate)

            let sampleL: Float
            let sampleR: Float
            if isInputInterleaved, let data = firstIn.mData {
                let ptr = data.assumingMemoryBound(to: Float.self)
                let totalFloats = Int(firstIn.mDataByteSize) / floatSize
                let base = frame * inChannelsPerBuf
                if base < totalFloats {
                    let rawL = ptr[base]
                    sampleL = rawL.isFinite ? rawL : 0.0
                    if base + 1 < totalFloats && inChannelsPerBuf >= 2 {
                        let rawR = ptr[base + 1]
                        sampleR = rawR.isFinite ? rawR : 0.0
                    } else {
                        sampleR = sampleL
                    }
                } else {
                    sampleL = 0.0
                    sampleR = 0.0
                }
            } else {
                var rawL: Float = 0.0
                if let dataL = firstIn.mData, frame < Int(firstIn.mDataByteSize) / floatSize {
                    rawL = dataL.assumingMemoryBound(to: Float.self)[frame]
                }
                sampleL = rawL.isFinite ? rawL : 0.0

                if inBufferCount >= 2 {
                    let bufR = inBuffers[state.tapStartBufferIndex + 1]
                    var rawR: Float = 0.0
                    if let dataR = bufR.mData, frame < Int(bufR.mDataByteSize) / floatSize {
                        rawR = dataR.assumingMemoryBound(to: Float.self)[frame]
                    }
                    sampleR = rawR.isFinite ? rawR : 0.0
                } else {
                    sampleR = sampleL
                }
            }

            let outL = max(-1.0, min(1.0, sampleL * gain))
            let outR = max(-1.0, min(1.0, sampleR * gain))

            if isOutputInterleaved, let data = firstOut.mData {
                let ptr = data.assumingMemoryBound(to: Float.self)
                let base = frame * outChannelsPerBuf
                ptr[base] = outL
                if outChannelsPerBuf >= 2 {
                    ptr[base + 1] = outR
                }
            } else {
                if let dataL = firstOut.mData, frame < Int(firstOut.mDataByteSize) / floatSize {
                    dataL.assumingMemoryBound(to: Float.self)[frame] = outL
                }
                if outBuffers.count >= 2 {
                    let bufR = outBuffers[1]
                    if let dataR = bufR.mData, frame < Int(bufR.mDataByteSize) / floatSize {
                        dataR.assumingMemoryBound(to: Float.self)[frame] = outR
                    }
                }
            }
        }

        state.currentGainBits.store(state.ramp.currentGain.bitPattern, ordering: .relaxed)
    }

    // MARK: - Core Audio Property Queries

    private static func queryEffectiveSampleRate(
        tapID: AudioObjectID,
        aggregateDeviceID: AudioObjectID,
        outputDeviceID: AudioObjectID
    ) -> Double {
        if #available(macOS 14.2, *), tapID != kAudioObjectUnknown {
            var asbd = AudioStreamBasicDescription()
            var size = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
            var addr = AudioObjectPropertyAddress(
                mSelector: kAudioTapPropertyFormat,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            if AudioObjectHasProperty(tapID, &addr),
               AudioObjectGetPropertyData(tapID, &addr, 0, nil, &size, &asbd) == noErr,
               asbd.mSampleRate.isFinite, asbd.mSampleRate > 0
            {
                return asbd.mSampleRate
            }
        }
        if aggregateDeviceID != kAudioObjectUnknown,
           let aggRate = queryOptionalNominalSampleRate(deviceID: aggregateDeviceID)
        {
            return aggRate
        }
        return queryNominalSampleRate(deviceID: outputDeviceID)
    }

    private static func queryDefaultOutputDeviceID() -> AudioObjectID? {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var deviceID: AudioObjectID = kAudioObjectUnknown
        var size = UInt32(MemoryLayout<AudioObjectID>.size)
        let status = AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &addr,
            0,
            nil,
            &size,
            &deviceID
        )
        guard status == noErr, deviceID != kAudioObjectUnknown else { return nil }
        return deviceID
    }

    private static func queryDeviceUID(_ deviceID: AudioObjectID) -> String? {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyDeviceUID,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var cfUID: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        let status = AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &size, &cfUID)
        guard status == noErr, let cfUID else { return nil }
        return cfUID.takeRetainedValue() as String
    }

    private static func queryProcessObjectID(forPID pid: pid_t) -> AudioObjectID {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyTranslatePIDToProcessObject,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var targetPID = pid
        var processObjectID: AudioObjectID = kAudioObjectUnknown
        var size = UInt32(MemoryLayout<AudioObjectID>.size)
        let status = AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &addr,
            UInt32(MemoryLayout<pid_t>.size),
            &targetPID,
            &size,
            &processObjectID
        )
        return (status == noErr) ? processObjectID : kAudioObjectUnknown
    }

    private static func queryStreamCount(deviceID: AudioObjectID, scope: AudioObjectPropertyScope) -> Int {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreams,
            mScope: scope,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(deviceID, &addr, 0, nil, &size) == noErr, size > 0 else {
            return 0
        }
        return Int(size) / MemoryLayout<AudioStreamID>.size
    }

    private static func queryOptionalNominalSampleRate(deviceID: AudioObjectID) -> Double? {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyNominalSampleRate,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var rate: Float64 = 0.0
        var size = UInt32(MemoryLayout<Float64>.size)
        let status = AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &size, &rate)
        if status == noErr, rate.isFinite, rate > 0 {
            return rate
        }
        return nil
    }

    private static func queryNominalSampleRate(deviceID: AudioObjectID) -> Double {
        queryOptionalNominalSampleRate(deviceID: deviceID) ?? SystemAudioDuckingGainRamp.fallbackSampleRate
    }
}
