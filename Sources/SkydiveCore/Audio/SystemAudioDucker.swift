@preconcurrency import CoreAudio
import Darwin
import Foundation

/// Persisted preferences controlling universal selective background audio ducking
/// via Core Audio Process Tap (`CATapDescription` + `.mutedWhenTapped`).
public enum SystemAudioDuckingPreferences {
    public static let duckDuringDictationKey = "skydive.audio.duckDuringDictation"
    public static let duckDuringReadingKey = "skydive.audio.duckDuringReading"
    public static let duckLevelKey = "skydive.audio.duckLevel"

    public static let duckDuringDictationEnvKey = "SKYDIVE_DUCK_DURING_DICTATION"
    public static let duckDuringReadingEnvKey = "SKYDIVE_DUCK_DURING_READING"
    public static let duckLevelEnvKey = "SKYDIVE_DUCK_LEVEL"

    public static let defaultDuckDuringDictation = true
    public static let defaultDuckDuringReading = true
    public static let defaultDuckLevel: Float = 0.25
    public static let minDuckLevel: Float = 0.0
    public static let maxDuckLevel: Float = 0.70
    public static let duckLevelStep: Float = 0.05
    public static let duckLevelPresets: [Float] = [0.0, 0.15, 0.25, 0.40, 0.60]

    public static func clampLevel(_ raw: Float) -> Float {
        guard raw.isFinite else { return defaultDuckLevel }
        return max(minDuckLevel, min(maxDuckLevel, raw))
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

/// Universal macOS selective background audio ducker powered by a Core Audio Process Tap
/// (`CATapDescription` with `.mutedWhenTapped`) feeding a private output-only `AudioAggregateDevice`.
///
/// - Excludes Skydive's own process so Skydive TTS plays cleanly at 100% of Reading Volume.
/// - Attaches ONLY the default output device (never any input device), keeping Bluetooth headphones
///   in full-quality stereo A2DP without dropping to mono HFP/SCO.
/// - Rebinds automatically whenever `kAudioHardwarePropertyDefaultOutputDevice` changes.
/// - macOS automatically unmutes other processes if the tap is torn down or the process exits.
public final class CoreAudioSystemAudioDucker: SystemAudioDuckingControlling, @unchecked Sendable {
    private let lifecycleQueue = DispatchQueue(label: "com.skydive.audio.ducker", qos: .userInteractive)
    private let rampLock = NSLock()
    private var ramp = SystemAudioDuckingGainRamp()

    // Strictly owned by `lifecycleQueue`.
    private var tapID: AudioObjectID = kAudioObjectUnknown
    private var aggregateDeviceID: AudioObjectID = kAudioObjectUnknown
    private var ioProcID: AudioDeviceIOProcID?
    private var boundOutputDeviceID: AudioObjectID = kAudioObjectUnknown
    private var outputDeviceListenerBlock: AudioObjectPropertyListenerBlock?
    private var isStarted: Bool = false
    private var isDuckRequested: Bool = false
    private var requestedTargetGain: Float = SystemAudioDuckingPreferences.defaultDuckLevel
    private var pendingReleaseWorkItem: DispatchWorkItem?

    public init() {}

    deinit {
        stopImmediately()
    }

    public func setDucking(active: Bool, targetGain: Float) {
        let clamped = SystemAudioDuckingPreferences.clampLevel(targetGain)
        lifecycleQueue.async { [weak self] in
            guard let self else { return }
            self.pendingReleaseWorkItem?.cancel()
            self.pendingReleaseWorkItem = nil

            if active {
                self.isDuckRequested = true
                self.requestedTargetGain = clamped
                if self.isStarted {
                    self.rampLock.lock()
                    self.ramp.setTargetGain(clamped)
                    self.rampLock.unlock()
                } else {
                    self.startOnActiveOutputDeviceLocked(initialGain: 1.0, targetGain: clamped)
                }
            } else {
                self.isDuckRequested = false
                guard self.isStarted else {
                    self.rampLock.lock()
                    self.ramp = SystemAudioDuckingGainRamp(initialGain: 1.0, targetGain: 1.0)
                    self.rampLock.unlock()
                    return
                }
                self.rampLock.lock()
                self.ramp.setTargetGain(1.0)
                self.rampLock.unlock()

                let workItem = DispatchWorkItem { [weak self] in
                    guard let self, !self.isDuckRequested else { return }
                    self.teardownLocked()
                }
                self.pendingReleaseWorkItem = workItem
                self.lifecycleQueue.asyncAfter(deadline: .now() + 0.28, execute: workItem)
            }
        }
    }

    public func updateTargetGain(_ targetGain: Float) {
        let clamped = SystemAudioDuckingPreferences.clampLevel(targetGain)
        lifecycleQueue.async { [weak self] in
            guard let self else { return }
            self.requestedTargetGain = clamped
            guard self.isDuckRequested else { return }
            self.rampLock.lock()
            self.ramp.setTargetGain(clamped)
            self.rampLock.unlock()
        }
    }

    public func stopImmediately() {
        lifecycleQueue.sync {
            pendingReleaseWorkItem?.cancel()
            pendingReleaseWorkItem = nil
            isDuckRequested = false
            teardownLocked()
            rampLock.lock()
            ramp = SystemAudioDuckingGainRamp(initialGain: 1.0, targetGain: 1.0)
            rampLock.unlock()
        }
    }

    // MARK: - Core Audio Tap + Output-Only Aggregate Lifecycle (lifecycleQueue only)

    private func startOnActiveOutputDeviceLocked(initialGain: Float, targetGain: Float) {
        guard #available(macOS 14.2, *) else {
            SkydiveRuntimeLogger.shared.warn("audio.duck", "CoreAudio Process Tap requires macOS 14.2+")
            return
        }

        teardownLocked()

        guard let outputDeviceID = Self.queryDefaultOutputDeviceID(),
              let outputDeviceUID = Self.queryDeviceUID(outputDeviceID),
              !outputDeviceUID.isEmpty
        else {
            SkydiveRuntimeLogger.shared.warn("audio.duck", "no default output device available for ducking")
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
            return
        }

        let excludedProcesses: [AudioObjectID] = (selfProcessObjectID != kAudioObjectUnknown) ? [selfProcessObjectID] : []
        let tapDescription = CATapDescription(stereoGlobalTapButExcludeProcesses: excludedProcesses)
        if selfProcessObjectID == kAudioObjectUnknown, let bundleID = validBundleID {
            tapDescription.bundleIDs = [bundleID]
            tapDescription.isExclusive = true
        }
        tapDescription.name = "Skydive Background Audio Ducker"
        tapDescription.isPrivate = true
        tapDescription.muteBehavior = .mutedWhenTapped

        var createdTapID: AudioObjectID = kAudioObjectUnknown
        let tapStatus = AudioHardwareCreateProcessTap(tapDescription, &createdTapID)
        guard tapStatus == noErr, createdTapID != kAudioObjectUnknown else {
            SkydiveRuntimeLogger.shared.warn(
                "audio.duck",
                "AudioHardwareCreateProcessTap failed (OSStatus=\(tapStatus)); ducking skipped"
            )
            return
        }
        tapID = createdTapID

        // Skip any input streams owned by combo USB headsets so the IOProc reads ONLY the Process Tap.
        let subDeviceInputBufferCount = Self.queryStreamCount(
            deviceID: outputDeviceID,
            scope: kAudioObjectPropertyScopeInput
        )

        let aggUID = "com.skydive.audio-ducker.\(UUID().uuidString)"
        let tapUID = tapDescription.uuid.uuidString
        let aggDescription: [String: Any] = [
            kAudioAggregateDeviceNameKey: "Skydive Audio Ducker Aggregate",
            kAudioAggregateDeviceUIDKey: aggUID,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceIsStackedKey: false,
            kAudioAggregateDeviceTapAutoStartKey: true,
            kAudioAggregateDeviceMainSubDeviceKey: outputDeviceUID,
            kAudioAggregateDeviceClockDeviceKey: outputDeviceUID,
            kAudioAggregateDeviceSubDeviceListKey: [
                [
                    kAudioSubDeviceUIDKey: outputDeviceUID,
                    kAudioSubDeviceDriftCompensationKey: false,
                ],
            ],
            kAudioAggregateDeviceTapListKey: [
                [
                    kAudioSubTapUIDKey: tapUID,
                    kAudioSubTapDriftCompensationKey: true,
                ],
            ],
        ]

        var createdAggID: AudioObjectID = kAudioObjectUnknown
        let aggStatus = AudioHardwareCreateAggregateDevice(aggDescription as CFDictionary, &createdAggID)
        guard aggStatus == noErr, createdAggID != kAudioObjectUnknown else {
            SkydiveRuntimeLogger.shared.warn(
                "audio.duck",
                "AudioHardwareCreateAggregateDevice failed (OSStatus=\(aggStatus)); ducking skipped"
            )
            teardownLocked()
            return
        }
        aggregateDeviceID = createdAggID

        let nominalSampleRate = Self.queryNominalSampleRate(deviceID: outputDeviceID)
        rampLock.lock()
        ramp = SystemAudioDuckingGainRamp(initialGain: initialGain, targetGain: targetGain)
        rampLock.unlock()

        var createdIOProcID: AudioDeviceIOProcID?
        let ioStatus = AudioDeviceCreateIOProcIDWithBlock(&createdIOProcID, createdAggID, nil) { [weak self] _, inInputData, _, outOutputData, _ in
            guard let self else { return }
            self.processAudioCallback(
                inputData: inInputData,
                outputData: outOutputData,
                tapStartBufferIndex: subDeviceInputBufferCount,
                sampleRate: nominalSampleRate
            )
        }
        guard ioStatus == noErr, let procID = createdIOProcID else {
            SkydiveRuntimeLogger.shared.warn(
                "audio.duck",
                "AudioDeviceCreateIOProcIDWithBlock failed (OSStatus=\(ioStatus)); ducking skipped"
            )
            teardownLocked()
            return
        }
        ioProcID = procID

        let startStatus = AudioDeviceStart(createdAggID, procID)
        guard startStatus == noErr else {
            SkydiveRuntimeLogger.shared.warn(
                "audio.duck",
                "AudioDeviceStart(ducker) failed (OSStatus=\(startStatus)); ducking skipped"
            )
            teardownLocked()
            return
        }

        boundOutputDeviceID = outputDeviceID
        isStarted = true
        installDefaultOutputListenerLocked()
        SkydiveRuntimeLogger.shared.info(
            "audio.duck",
            String(
                format: "ducking started devID=%u uid=\"%@\" skipInBufs=%d rate=%.0f target=%.2f",
                outputDeviceID,
                outputDeviceUID,
                subDeviceInputBufferCount,
                nominalSampleRate,
                targetGain
            )
        )
    }

    private func teardownLocked() {
        removeDefaultOutputListenerLocked()
        if let procID = ioProcID, aggregateDeviceID != kAudioObjectUnknown {
            if isStarted {
                _ = AudioDeviceStop(aggregateDeviceID, procID)
            }
            _ = AudioDeviceDestroyIOProcID(aggregateDeviceID, procID)
        }
        ioProcID = nil
        isStarted = false
        boundOutputDeviceID = kAudioObjectUnknown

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
                guard let self, self.isDuckRequested, self.isStarted else { return }
                let newOutput = Self.queryDefaultOutputDeviceID() ?? kAudioObjectUnknown
                guard newOutput != kAudioObjectUnknown, newOutput != self.boundOutputDeviceID else { return }
                SkydiveRuntimeLogger.shared.info(
                    "audio.duck",
                    "default output changed \(self.boundOutputDeviceID) -> \(newOutput); rebinding ducker"
                )
                self.rampLock.lock()
                let current = self.ramp.currentGain
                self.rampLock.unlock()
                self.startOnActiveOutputDeviceLocked(
                    initialGain: current,
                    targetGain: self.requestedTargetGain
                )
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

    // MARK: - Real-Time Allocation-Free IOProc

    private func processAudioCallback(
        inputData: UnsafePointer<AudioBufferList>,
        outputData: UnsafeMutablePointer<AudioBufferList>,
        tapStartBufferIndex: Int,
        sampleRate: Double
    ) {
        let outBuffers = UnsafeMutableAudioBufferListPointer(outputData)
        guard !outBuffers.isEmpty else { return }

        // Zero output first so partial/missing tap frames never leak stale memory.
        for i in 0..<outBuffers.count {
            if let ptr = outBuffers[i].mData, outBuffers[i].mDataByteSize > 0 {
                memset(ptr, 0, Int(outBuffers[i].mDataByteSize))
            }
        }

        let inBuffers = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inputData))
        guard tapStartBufferIndex < inBuffers.count else { return }

        let firstIn = inBuffers[tapStartBufferIndex]
        let inChannelsPerBuf = max(1, Int(firstIn.mNumberChannels))
        let inBufferCount = inBuffers.count - tapStartBufferIndex

        let firstOut = outBuffers[0]
        let outChannelsPerBuf = max(1, Int(firstOut.mNumberChannels))
        let floatSize = MemoryLayout<Float>.size
        let frameCount = Int(firstOut.mDataByteSize) / (floatSize * outChannelsPerBuf)
        guard frameCount > 0 else { return }

        rampLock.lock()
        var localRamp = ramp
        rampLock.unlock()

        let isInputInterleaved = (inBufferCount == 1 && inChannelsPerBuf >= 2)
        let isOutputInterleaved = (outBuffers.count == 1 && outChannelsPerBuf >= 2)

        for frame in 0..<frameCount {
            let gain = localRamp.stepGain(sampleRate: sampleRate)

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
                    let bufR = inBuffers[tapStartBufferIndex + 1]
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

        rampLock.lock()
        ramp = localRamp
        rampLock.unlock()
    }

    // MARK: - Core Audio Property Queries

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

    private static func queryNominalSampleRate(deviceID: AudioObjectID) -> Double {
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
        return SystemAudioDuckingGainRamp.fallbackSampleRate
    }
}
