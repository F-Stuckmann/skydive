import Accelerate
import AudioToolbox
import AVFAudio
import AVFoundation
import CoreAudio
import Darwin
import Foundation
@preconcurrency import Speech
import Synchronization

/// Health & availability status for Skydive's native ANE speech-to-text engine.
public struct SpeechBackendStatus: Codable, Sendable, Equatable {
    public let name: String
    public let isAvailable: Bool
    public let isLocal: Bool
    public let detail: String

    public init(name: String, isAvailable: Bool, isLocal: Bool, detail: String) {
        self.name = name
        self.isAvailable = isAvailable
        self.isLocal = isLocal
        self.detail = detail
    }
}

/// Pre-flight audio memory lock check matching `native_voice_audio.swift` (`mlock` 64 KiB).
/// Prevents silent CoreAudio VoiceProcessingIO startup failures under severe memory pressure.
public enum AudioMemoryPreflight {
    public static func validateMemoryLock(
        byteCount: Int = 65_536,
        lockFn: (UnsafeRawPointer, Int) -> Int32 = { mlock($0, $1) },
        unlockFn: (UnsafeRawPointer, Int) -> Int32 = { munlock($0, $1) }
    ) throws {
        let size = max(4096, byteCount)
        let alignment = max(4096, Int(getpagesize()))
        let buffer = UnsafeMutableRawPointer.allocate(byteCount: size, alignment: alignment)
        defer { buffer.deallocate() }
        guard lockFn(buffer, size) == 0 else {
            let code = errno
            let msg = (code == EAGAIN || code == ENOMEM)
                ? "Not enough available RAM for CoreAudio voice processing (errno=\(code)). Free memory and retry."
                : "Cannot reserve audio memory (errno=\(code))."
            throw SpeechInputError.audioEngineFailed(msg)
        }
        _ = unlockFn(buffer, size)
    }
}

/// Point-in-time health snapshot of a `DirectHALAudioInputCapture` stream.
public struct DirectHALStreamHealthSnapshot: Sendable, Equatable {
    public let deliveredBuffers: Int
    public let nonSilentBuffers: Int
    public let renderErrors: Int
    public let converterErrors: Int
    public let isDeviceAlive: Bool
    public let formatMatchesInitialized: Bool

    public init(
        deliveredBuffers: Int,
        nonSilentBuffers: Int,
        renderErrors: Int,
        converterErrors: Int,
        isDeviceAlive: Bool,
        formatMatchesInitialized: Bool
    ) {
        self.deliveredBuffers = deliveredBuffers
        self.nonSilentBuffers = nonSilentBuffers
        self.renderErrors = renderErrors
        self.converterErrors = converterErrors
        self.isDeviceAlive = isDeviceAlive
        self.formatMatchesInitialized = formatMatchesInitialized
    }
}

/// Deterministic timeout and recovery policy for the audio capture liveness watchdog.
public struct AudioCaptureLivenessPolicy: Sendable, Equatable {
    public let noFramesTimeoutSeconds: TimeInterval
    public let allZeroSilenceTimeoutSeconds: TimeInterval
    public let maxNoFramesRecoveries: Int
    public let maxAllZeroRecoveries: Int

    public init(
        noFramesTimeoutSeconds: TimeInterval,
        allZeroSilenceTimeoutSeconds: TimeInterval,
        maxNoFramesRecoveries: Int,
        maxAllZeroRecoveries: Int
    ) {
        self.noFramesTimeoutSeconds = noFramesTimeoutSeconds
        self.allZeroSilenceTimeoutSeconds = allZeroSilenceTimeoutSeconds
        self.maxNoFramesRecoveries = maxNoFramesRecoveries
        self.maxAllZeroRecoveries = maxAllZeroRecoveries
    }

    public static func forRoute(isBluetoothInput: Bool) -> AudioCaptureLivenessPolicy {
        if isBluetoothInput {
            return AudioCaptureLivenessPolicy(
                noFramesTimeoutSeconds: 0.8,
                allZeroSilenceTimeoutSeconds: 2.0,
                maxNoFramesRecoveries: 2,
                maxAllZeroRecoveries: 1
            )
        }
        return AudioCaptureLivenessPolicy(
            noFramesTimeoutSeconds: 1.5,
            allZeroSilenceTimeoutSeconds: 3.0,
            maxNoFramesRecoveries: 2,
            maxAllZeroRecoveries: 0
        )
    }
}

/// Recovery decision returned by `AudioCaptureLivenessEvaluator`.
public enum AudioCaptureLivenessVerdict: Sendable, Equatable {
    case healthy
    case waiting
    case rebuildCapture(reason: String)
    case fallbackToVPIO(reason: String)
    case warnSilentOnly(message: String)
    case fatalStall(message: String)
}

/// Pure, testable evaluator that decides when a live audio stream has stalled, drifted in format,
/// or is delivering digital silence, and whether to rebuild DirectHAL or fall back to VPIO.
public enum AudioCaptureLivenessEvaluator {
    public static func evaluate(
        elapsedSeconds: TimeInterval,
        deliveredBuffers: Int,
        nonSilentBuffers: Int,
        formatHealthy: Bool,
        isBluetoothInput: Bool,
        useVoiceProcessing: Bool,
        engineMode: AudioCaptureEngineMode,
        deviceName: String,
        noFramesRecoveryAttempts: Int,
        allZeroRecoveryAttempts: Int,
        policy: AudioCaptureLivenessPolicy
    ) -> AudioCaptureLivenessVerdict {
        if formatHealthy && nonSilentBuffers > 0 {
            return .healthy
        }

        if !formatHealthy {
            if noFramesRecoveryAttempts < policy.maxNoFramesRecoveries {
                if engineMode == .directInputOnlyHAL
                    && isBluetoothInput
                    && useVoiceProcessing
                    && noFramesRecoveryAttempts >= 1
                {
                    return .fallbackToVPIO(
                        reason: "Bluetooth DirectHAL format drift persisted on \(deviceName) after rebuild"
                    )
                }
                return .rebuildCapture(
                    reason: "CoreAudio hardware format/device drift on \(deviceName)"
                )
            }
            return .fatalStall(
                message: "Microphone format drift could not recover on \(deviceName)."
            )
        }

        if deliveredBuffers == 0 {
            if elapsedSeconds < policy.noFramesTimeoutSeconds {
                return .waiting
            }
            if noFramesRecoveryAttempts < policy.maxNoFramesRecoveries {
                if engineMode == .directInputOnlyHAL
                    && isBluetoothInput
                    && useVoiceProcessing
                    && noFramesRecoveryAttempts >= 1
                {
                    return .fallbackToVPIO(
                        reason: "Bluetooth DirectHAL stalled (0 frames) on \(deviceName) after rebuild"
                    )
                }
                return .rebuildCapture(
                    reason: String(
                        format: "No audio frames received from %@ after %.1fs",
                        deviceName,
                        elapsedSeconds
                    )
                )
            }
            return .fatalStall(
                message: "Microphone stream stalled (no audio frames received from \(deviceName))."
            )
        }

        if elapsedSeconds < policy.allZeroSilenceTimeoutSeconds {
            return .waiting
        }
        if allZeroRecoveryAttempts < policy.maxAllZeroRecoveries {
            return .rebuildCapture(
                reason: String(
                    format: "All-zero digital silence on %@ after %.1fs (buffers=%d)",
                    deviceName,
                    elapsedSeconds,
                    deliveredBuffers
                )
            )
        }
        return .warnSilentOnly(
            message: "Audio stream on \(deviceName) is delivering all-zero digital silence (buffers=\(deliveredBuffers)); check microphone mute or input route."
        )
    }
}

/// Pure CoreAudio input-only AUHAL (`kAudioUnitSubType_HALOutput`) capture unit pinned directly
/// to a concrete `AudioDeviceID` BEFORE `AudioUnitInitialize`.
///
/// Why this exists instead of `AVAudioEngine.inputNode.auAudioUnit.setDeviceID(...)`:
/// 1. Simply accessing `AVAudioEngine.inputNode` on macOS binds CoreAudio to the current system
///    default input device BEFORE `setDeviceID` can run — which immediately sends
///    `kBluetoothAudioDevicePropertyFormat 0 -> 1` and downgrades Sony/third-party Bluetooth
///    headphones from 44.1 kHz stereo A2DP to 16 kHz mono HFP/SCO.
/// 2. An `AVAudioEngine` input-only graph without an `outputNode` connection pulls 0 frames.
/// 3. Direct input-only AUHAL (input bus 1 enabled, output bus 0 disabled) can stay pre-initialized
///    (stopped, zero orange mic indicator, zero `CADefaultDeviceAggregate`, zero idle Bluetooth touch)
///    and start in ~32–42 ms on hotkey press (vs ~1,700–2,100 ms cold VPIO), never ducks music,
///    and never touches Bluetooth.
public final class DirectHALAudioInputCapture: @unchecked Sendable {
    /// Zero-allocation check returning `true` as soon as a finite sample exceeds `threshold`.
    public static func bufferHasNonZeroAudio(_ buffer: AVAudioPCMBuffer, threshold: Float = 1e-6) -> Bool {
        let frameCount = Int(buffer.frameLength)
        guard frameCount > 0 else { return false }
        if let floatData = buffer.floatChannelData {
            let samples = floatData[0]
            for i in 0..<frameCount {
                let s = samples[i]
                if s.isFinite && abs(s) > threshold {
                    return true
                }
            }
            return false
        }
        if let int16Data = buffer.int16ChannelData {
            let samples = int16Data[0]
            for i in 0..<frameCount {
                if abs(Float(samples[i]) / 32768.0) > threshold {
                    return true
                }
            }
            return false
        }
        return false
    }

    private final class RenderContext {
        static let consecutiveErrorFailureThreshold = 25

        let audioUnit: AudioUnit
        let sourceFormat: AVAudioFormat
        let outputFormat: AVAudioFormat
        let converter: AVAudioConverter
        let deliveredBuffers = Atomic<Int>(0)
        let nonSilentBuffers = Atomic<Int>(0)
        let renderErrors = Atomic<Int>(0)
        let converterErrors = Atomic<Int>(0)
        var onBuffer: (@Sendable (AVAudioPCMBuffer) -> Void)?
        var onStreamFailure: (@Sendable (OSStatus) -> Void)?
        var consecutiveRenderErrors: Int = 0
        var consecutiveConverterErrors: Int = 0
        var didReportFailure: Bool = false

        init(
            audioUnit: AudioUnit,
            sourceFormat: AVAudioFormat,
            outputFormat: AVAudioFormat,
            converter: AVAudioConverter,
            onBuffer: (@Sendable (AVAudioPCMBuffer) -> Void)? = nil,
            onStreamFailure: (@Sendable (OSStatus) -> Void)? = nil
        ) {
            self.audioUnit = audioUnit
            self.sourceFormat = sourceFormat
            self.outputFormat = outputFormat
            self.converter = converter
            self.onBuffer = onBuffer
            self.onStreamFailure = onStreamFailure
        }

        func resetHealthCounters() {
            deliveredBuffers.store(0, ordering: .relaxed)
            nonSilentBuffers.store(0, ordering: .relaxed)
            renderErrors.store(0, ordering: .relaxed)
            converterErrors.store(0, ordering: .relaxed)
            consecutiveRenderErrors = 0
            consecutiveConverterErrors = 0
            didReportFailure = false
        }
    }

    public let deviceID: AudioDeviceID
    public let sourceFormat: AVAudioFormat
    public let outputFormat: AVAudioFormat

    private let lock = NSLock()
    private var audioUnit: AudioUnit?
    private var contextRef: Unmanaged<RenderContext>?
    private var isStarted = false

    /// Thread-safe indicator of whether the CoreAudio IOProc is actively running (`AudioOutputUnitStart`).
    /// Strictly `false` when pre-initialized in warm standby or paused (no orange mic indicator).
    public var isRunning: Bool {
        lock.lock()
        defer { lock.unlock() }
        return isStarted
    }

    public init(
        deviceID: AudioDeviceID,
        outputFormat: AVAudioFormat = VoiceProcessingAudioCapture.targetFormat,
        onBuffer: (@Sendable (AVAudioPCMBuffer) -> Void)? = nil,
        onStreamFailure: (@Sendable (OSStatus) -> Void)? = nil
    ) throws {
        guard deviceID != kAudioObjectUnknown, deviceID != 0 else {
            throw SpeechInputError.audioEngineFailed("Invalid CoreAudio input device ID (\(deviceID)).")
        }

        var desc = AudioComponentDescription(
            componentType: kAudioUnitType_Output,
            componentSubType: kAudioUnitSubType_HALOutput,
            componentManufacturer: kAudioUnitManufacturer_Apple,
            componentFlags: 0,
            componentFlagsMask: 0
        )
        guard let component = AudioComponentFindNext(nil, &desc) else {
            throw SpeechInputError.audioEngineFailed("CoreAudio HALOutput AudioComponent unavailable.")
        }

        var unitOpt: AudioUnit?
        let newStatus = AudioComponentInstanceNew(component, &unitOpt)
        guard newStatus == noErr, let unit = unitOpt else {
            throw SpeechInputError.audioEngineFailed("AudioComponentInstanceNew failed (OSStatus=\(newStatus)).")
        }

        var initialized = false
        var retainedContext: Unmanaged<RenderContext>?
        var succeeded = false
        defer {
            if !succeeded {
                if initialized {
                    AudioUnitUninitialize(unit)
                }
                AudioComponentInstanceDispose(unit)
                retainedContext?.release()
            }
        }

        // 1. Enable Input (bus 1) and explicitly disable Output (bus 0) so no output device is bound.
        var enableInput: UInt32 = 1
        var disableOutput: UInt32 = 0
        let inStatus = AudioUnitSetProperty(
            unit,
            kAudioOutputUnitProperty_EnableIO,
            kAudioUnitScope_Input,
            1,
            &enableInput,
            UInt32(MemoryLayout<UInt32>.size)
        )
        guard inStatus == noErr else {
            throw SpeechInputError.audioEngineFailed("AUHAL EnableIO(input) failed (OSStatus=\(inStatus)).")
        }

        let outStatus = AudioUnitSetProperty(
            unit,
            kAudioOutputUnitProperty_EnableIO,
            kAudioUnitScope_Output,
            0,
            &disableOutput,
            UInt32(MemoryLayout<UInt32>.size)
        )
        guard outStatus == noErr else {
            throw SpeechInputError.audioEngineFailed("AUHAL EnableIO(output=0) failed (OSStatus=\(outStatus)).")
        }

        // 2. Pin the concrete input AudioDeviceID BEFORE querying format or initializing.
        var targetID = deviceID
        let devStatus = AudioUnitSetProperty(
            unit,
            kAudioOutputUnitProperty_CurrentDevice,
            kAudioUnitScope_Global,
            0,
            &targetID,
            UInt32(MemoryLayout<AudioDeviceID>.size)
        )
        guard devStatus == noErr else {
            throw SpeechInputError.audioEngineFailed(
                "AUHAL SetCurrentDevice(\(deviceID)) failed (OSStatus=\(devStatus))."
            )
        }

        // 3. Inspect hardware input format and configure canonical non-interleaved Float32 on output of bus 1.
        var hwFormat = AudioStreamBasicDescription()
        var fmtSize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        let getFmtStatus = AudioUnitGetProperty(
            unit,
            kAudioUnitProperty_StreamFormat,
            kAudioUnitScope_Input,
            1,
            &hwFormat,
            &fmtSize
        )
        guard getFmtStatus == noErr else {
            throw SpeechInputError.audioEngineFailed(
                "AUHAL GetProperty(StreamFormat) failed (OSStatus=\(getFmtStatus))."
            )
        }
        guard hwFormat.mSampleRate.isFinite, hwFormat.mSampleRate > 0, hwFormat.mChannelsPerFrame > 0 else {
            throw SpeechInputError.audioEngineFailed(
                "AUHAL input device \(deviceID) reported invalid format (\(hwFormat.mSampleRate) Hz, \(hwFormat.mChannelsPerFrame) ch)."
            )
        }

        guard let sourceFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: hwFormat.mSampleRate,
            channels: hwFormat.mChannelsPerFrame,
            interleaved: false
        ) else {
            throw SpeechInputError.audioEngineFailed("Unable to construct AVAudioFormat for AUHAL device \(deviceID).")
        }
        try VoiceProcessingAudioCapture.validateFormat(sourceFormat)

        var clientASBD = sourceFormat.streamDescription.pointee
        let setFmtStatus = AudioUnitSetProperty(
            unit,
            kAudioUnitProperty_StreamFormat,
            kAudioUnitScope_Output,
            1,
            &clientASBD,
            UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        )
        guard setFmtStatus == noErr else {
            throw SpeechInputError.audioEngineFailed(
                "AUHAL SetProperty(StreamFormat) failed (OSStatus=\(setFmtStatus))."
            )
        }

        guard let converter = VoiceProcessingAudioCapture.makeConverter(from: sourceFormat, to: outputFormat) else {
            throw SpeechInputError.audioEngineFailed(
                "Unable to create AVAudioConverter from \(sourceFormat.description) to \(outputFormat.description)."
            )
        }

        // 4. Register pull-based input callback before AudioUnitInitialize.
        let context = RenderContext(
            audioUnit: unit,
            sourceFormat: sourceFormat,
            outputFormat: outputFormat,
            converter: converter,
            onBuffer: onBuffer,
            onStreamFailure: onStreamFailure
        )
        let retained = Unmanaged.passRetained(context)
        retainedContext = retained

        let renderCallback: AURenderCallback = { inRefCon, ioActionFlags, inTimeStamp, inBusNumber, inNumberFrames, _ in
            guard inNumberFrames > 0 else { return noErr }
            let ctx = Unmanaged<RenderContext>.fromOpaque(inRefCon).takeUnretainedValue()
            guard let bufferHandler = ctx.onBuffer else { return noErr }
            guard let inBuffer = AVAudioPCMBuffer(pcmFormat: ctx.sourceFormat, frameCapacity: inNumberFrames) else {
                return kAudio_MemFullError
            }
            inBuffer.frameLength = inNumberFrames
            let renderErr = AudioUnitRender(
                ctx.audioUnit,
                ioActionFlags,
                inTimeStamp,
                inBusNumber,
                inNumberFrames,
                inBuffer.mutableAudioBufferList
            )
            if renderErr != noErr {
                ctx.renderErrors.add(1, ordering: .relaxed)
                ctx.consecutiveRenderErrors += 1
                if !ctx.didReportFailure,
                   ctx.consecutiveRenderErrors >= RenderContext.consecutiveErrorFailureThreshold,
                   let failureHandler = ctx.onStreamFailure
                {
                    ctx.didReportFailure = true
                    DispatchQueue.global(qos: .userInitiated).async {
                        failureHandler(renderErr)
                    }
                }
                return renderErr
            }
            ctx.consecutiveRenderErrors = 0

            let capacity = AVAudioFrameCount(
                ceil(Double(inNumberFrames) * ctx.outputFormat.sampleRate / ctx.sourceFormat.sampleRate)
            ) + 32
            guard let outBuffer = AVAudioPCMBuffer(pcmFormat: ctx.outputFormat, frameCapacity: capacity) else {
                return noErr
            }

            var consumed = false
            var convError: NSError?
            ctx.converter.convert(to: outBuffer, error: &convError) { _, outStatus in
                if consumed {
                    outStatus.pointee = .noDataNow
                    return nil
                }
                consumed = true
                outStatus.pointee = .haveData
                return inBuffer
            }
            if convError != nil {
                ctx.converterErrors.add(1, ordering: .relaxed)
                ctx.consecutiveConverterErrors += 1
                ctx.converter.reset()
                if !ctx.didReportFailure,
                   ctx.consecutiveConverterErrors >= RenderContext.consecutiveErrorFailureThreshold,
                   let failureHandler = ctx.onStreamFailure
                {
                    ctx.didReportFailure = true
                    DispatchQueue.global(qos: .userInitiated).async {
                        failureHandler(kAudioUnitErr_FormatNotSupported)
                    }
                }
            } else if outBuffer.frameLength > 0 {
                ctx.consecutiveConverterErrors = 0
                ctx.deliveredBuffers.add(1, ordering: .relaxed)
                if DirectHALAudioInputCapture.bufferHasNonZeroAudio(outBuffer) {
                    ctx.nonSilentBuffers.add(1, ordering: .relaxed)
                }
                bufferHandler(outBuffer)
            }
            return noErr
        }

        var cbStruct = AURenderCallbackStruct(
            inputProc: renderCallback,
            inputProcRefCon: retained.toOpaque()
        )
        let cbStatus = AudioUnitSetProperty(
            unit,
            kAudioOutputUnitProperty_SetInputCallback,
            kAudioUnitScope_Global,
            0,
            &cbStruct,
            UInt32(MemoryLayout<AURenderCallbackStruct>.size)
        )
        guard cbStatus == noErr else {
            throw SpeechInputError.audioEngineFailed("AUHAL SetInputCallback failed (OSStatus=\(cbStatus)).")
        }

        let initStatus = AudioUnitInitialize(unit)
        guard initStatus == noErr else {
            throw SpeechInputError.audioEngineFailed("AudioUnitInitialize failed (OSStatus=\(initStatus)).")
        }
        initialized = true

        self.deviceID = deviceID
        self.sourceFormat = sourceFormat
        self.outputFormat = outputFormat
        self.audioUnit = unit
        self.contextRef = retained
        succeeded = true
    }

    deinit {
        stop()
    }

    /// Fast ~0.02 ms sanity check verifying the pinned CoreAudio input device is still alive
    /// and its hardware sample rate / channel count still match this initialized AudioUnit.
    private func verifyHardwareDeviceAndFormatLocked(_ unit: AudioUnit) throws {
        var isAlive: UInt32 = 0
        var aliveSize = UInt32(MemoryLayout<UInt32>.size)
        var aliveAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyDeviceIsAlive,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let aliveStatus = AudioObjectGetPropertyData(deviceID, &aliveAddr, 0, nil, &aliveSize, &isAlive)
        guard aliveStatus == noErr, isAlive != 0 else {
            throw SpeechInputError.audioEngineFailed("CoreAudio input device \(deviceID) is no longer alive.")
        }

        var hwFormat = AudioStreamBasicDescription()
        var fmtSize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        let fmtStatus = AudioUnitGetProperty(
            unit,
            kAudioUnitProperty_StreamFormat,
            kAudioUnitScope_Input,
            1,
            &hwFormat,
            &fmtSize
        )
        guard fmtStatus == noErr,
              abs(hwFormat.mSampleRate - sourceFormat.sampleRate) <= 1.0,
              hwFormat.mChannelsPerFrame == sourceFormat.channelCount
        else {
            throw SpeechInputError.audioEngineFailed(
                "CoreAudio input device \(deviceID) stream format changed while in standby."
            )
        }
    }

    /// Returns `true` when the pinned CoreAudio input device is still alive and its hardware
    /// sample rate / channel count still match this initialized AudioUnit.
    public func isHardwareDeviceAndFormatHealthy() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let unit = audioUnit else { return false }
        return (try? verifyHardwareDeviceAndFormatLocked(unit)) != nil
    }

    /// Returns a lock-free snapshot of stream frame counters and hardware format liveness.
    public func currentStreamHealthSnapshot() -> DirectHALStreamHealthSnapshot {
        lock.lock()
        defer { lock.unlock() }
        guard let unit = audioUnit, let ref = contextRef else {
            return DirectHALStreamHealthSnapshot(
                deliveredBuffers: 0,
                nonSilentBuffers: 0,
                renderErrors: 0,
                converterErrors: 0,
                isDeviceAlive: false,
                formatMatchesInitialized: false
            )
        }
        let ctx = ref.takeUnretainedValue()
        var isAlive: UInt32 = 0
        var aliveSize = UInt32(MemoryLayout<UInt32>.size)
        var aliveAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyDeviceIsAlive,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let aliveOK = AudioObjectGetPropertyData(deviceID, &aliveAddr, 0, nil, &aliveSize, &isAlive) == noErr && isAlive != 0

        var hwFormat = AudioStreamBasicDescription()
        var fmtSize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        let fmtStatus = AudioUnitGetProperty(
            unit,
            kAudioUnitProperty_StreamFormat,
            kAudioUnitScope_Input,
            1,
            &hwFormat,
            &fmtSize
        )
        let fmtOK = fmtStatus == noErr
            && abs(hwFormat.mSampleRate - sourceFormat.sampleRate) <= 1.0
            && hwFormat.mChannelsPerFrame == sourceFormat.channelCount

        return DirectHALStreamHealthSnapshot(
            deliveredBuffers: ctx.deliveredBuffers.load(ordering: .relaxed),
            nonSilentBuffers: ctx.nonSilentBuffers.load(ordering: .relaxed),
            renderErrors: ctx.renderErrors.load(ordering: .relaxed),
            converterErrors: ctx.converterErrors.load(ordering: .relaxed),
            isDeviceAlive: aliveOK,
            formatMatchesInitialized: fmtOK
        )
    }

    public func start() throws {
        lock.lock()
        defer { lock.unlock() }
        guard let unit = audioUnit, !isStarted else { return }
        try verifyHardwareDeviceAndFormatLocked(unit)
        contextRef?.takeUnretainedValue().resetHealthCounters()
        let startStatus = AudioOutputUnitStart(unit)
        guard startStatus == noErr else {
            throw SpeechInputError.audioEngineFailed("AudioOutputUnitStart failed (OSStatus=\(startStatus)).")
        }
        isStarted = true
    }

    /// Starts (or resumes from warm pre-initialized standby) capture with fresh callbacks in ~32 ms.
    public func start(
        onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
        onStreamFailure: (@Sendable (OSStatus) -> Void)? = nil
    ) throws {
        lock.lock()
        defer { lock.unlock() }
        guard let unit = audioUnit, let ref = contextRef else {
            throw SpeechInputError.audioEngineFailed("DirectHALAudioInputCapture has already been disposed.")
        }
        guard !isStarted else { return }
        try verifyHardwareDeviceAndFormatLocked(unit)

        let ctx = ref.takeUnretainedValue()
        ctx.converter.reset()
        ctx.resetHealthCounters()
        ctx.onBuffer = onBuffer
        ctx.onStreamFailure = onStreamFailure

        let startStatus = AudioOutputUnitStart(unit)
        guard startStatus == noErr else {
            ctx.onBuffer = nil
            ctx.onStreamFailure = nil
            throw SpeechInputError.audioEngineFailed("AudioOutputUnitStart failed (OSStatus=\(startStatus)).")
        }
        isStarted = true
    }

    /// Stops active hardware capture (~5 ms, immediately turning off the macOS mic indicator) while
    /// keeping the AUHAL initialized in warm standby for instant ~32 ms restart on the next hotkey press.
    public func pause() {
        lock.lock()
        defer { lock.unlock() }
        guard let unit = audioUnit, isStarted else { return }
        // Blocks synchronously until any in-flight CoreAudio IOProc callback completes.
        AudioOutputUnitStop(unit)
        isStarted = false
        if let ctx = contextRef?.takeUnretainedValue() {
            ctx.onBuffer = nil
            ctx.onStreamFailure = nil
            ctx.resetHealthCounters()
            ctx.converter.reset()
        }
    }

    public func stop() {
        lock.lock()
        let unit = audioUnit
        let wasStarted = isStarted
        let ref = contextRef
        audioUnit = nil
        isStarted = false
        contextRef = nil
        lock.unlock()

        if let unit {
            if wasStarted {
                // Blocks until any in-flight CoreAudio IOProc callback completes.
                AudioOutputUnitStop(unit)
            }
            AudioUnitUninitialize(unit)
            AudioComponentInstanceDispose(unit)
        }
        // Safe to release only after AudioOutputUnitStop + Dispose guarantee zero callbacks remain.
        ref?.release()
    }
}

/// Canonical macOS audio capture abstraction choosing between:
/// - **Direct Input-Only AUHAL (`DirectHALAudioInputCapture`)** whenever non-Apple Bluetooth
///   headphones (e.g. Sony WH-1000XM6) are active and Mac mic bypass / A2DP preservation applies:
///   never calls `AVAudioEngine.inputNode`, never creates `CADefaultDeviceAggregate`, never drops
///   Bluetooth into 16 kHz mono HFP/SCO, and never ducks music.
/// - **`AVAudioEngine` VoiceProcessingIO** (`inputNode -> captureMixer (vol=0) -> mainMixerNode -> outputNode`,
///   `setVoiceProcessingEnabled(true)`, `isVoiceProcessingAGCEnabled = false`, `duckingLevel = .min`,
///   `channelMap = [0]`) for speakers, wired audio, AirPods, or clamshell-closed headset mic.
///
/// **Zero Idle VPIO Invariant:** Whenever capture is stopped or idle (including after `prewarm()`),
/// NO `AVAudioEngine` or `CADefaultDeviceAggregate` is kept alive, so connecting Sony/third-party
/// Bluetooth headphones later can NEVER be hijacked into HFP/SCO or ducked by an idle engine.
public final class VoiceProcessingAudioCapture: @unchecked Sendable {
    public static let targetSampleRate: Double = 16_000.0
    public static let targetFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: targetSampleRate,
        channels: 1,
        interleaved: false
    )!

    private let lock = NSLock()
    private let router: AudioInputRouter
    private let canPreinitializeHardwareMic: @Sendable () -> Bool
    private let isMicrophoneAuthorized: @Sendable () -> Bool
    private let isSystemAudioTapAuthorized: @Sendable () -> Bool
    private let onSystemAudioTapPermissionFailure: (@Sendable () -> Void)?
    private let systemAudioTapFactory: @Sendable () -> any SystemAudioCapturing
    private let dualPathAEC: DualPathEchoCanceller
    private let systemTapQueue = DispatchQueue(label: "com.skydive.audio.system-tap-ctl", qos: .utility)
    private var activeSystemAudioTap: (any SystemAudioCapturing)?
    private var activeCaptureSystemAudio: Bool = false
    private var activeMusicAECEnabled: Bool = false
    private var activeOnRawMicSamples: (@Sendable ([Float], Double, UInt64) -> Void)?
    private var activeOnSystemOutputSamples: (@Sendable ([Float], UInt64) -> Void)?
    private var activeOnVADControlSamples: (@Sendable ([Float]) -> Void)?
    private var lastOutputDeviceName: String?
    private var lastOutputTransport: String?
    private var engine: AVAudioEngine?
    private var captureMixer: AVAudioMixerNode?
    private var directHALCapture: DirectHALAudioInputCapture?
    private var standbyHALCapture: DirectHALAudioInputCapture?
    private var standbyOutputFormat: AVAudioFormat?
    private var routerRouteObserverToken: UUID?
    private var activeEngineMode: AudioCaptureEngineMode?
    private var activeRequireEchoCancellation = false
    private var tapInstalled = false
    private var lastRoutingDecision: AudioInputRoutingDecision?
    private var _lastStartDiagnostics: AudioCaptureStartDiagnostics?
    private var _lastStartUsedStandby = false
    private var activeOutputFormat: AVAudioFormat?
    private var activeOnBuffer: (@Sendable (AVAudioPCMBuffer) -> Void)?
    private var activeOnCaptureError: (@Sendable (String) -> Void)?
    private var captureSessionGeneration: UInt64 = 0
    private var isCaptureExpectedActive = false
    private var configurationChangeObserver: NSObjectProtocol?
    private var halListenerQueue = DispatchQueue(label: "com.skydive.audio.hal-route-listener", qos: .userInitiated)
    private var halPropertyListeners: [(AudioObjectPropertyAddress, AudioObjectPropertyListenerBlock)] = []
    private var halDevicePropertyListeners: [(AudioObjectID, AudioObjectPropertyAddress, AudioObjectPropertyListenerBlock)] = []
    private var livenessWatchdogTimer: DispatchSourceTimer?
    private var captureAttemptStartedAtUptime: CFAbsoluteTime = 0
    private var noFramesRecoveryAttempts: Int = 0
    private var allZeroRecoveryAttempts: Int = 0
    private var didWarnAllZeroSilence: Bool = false
    private final class VPIOStreamCounters: Sendable {
        let delivered = Atomic<Int>(0)
        let nonSilent = Atomic<Int>(0)

        func reset() {
            delivered.store(0, ordering: .relaxed)
            nonSilent.store(0, ordering: .relaxed)
        }
    }

    private let vpioCounters = VPIOStreamCounters()

    public init(
        router: AudioInputRouter = .shared,
        canPreinitializeHardwareMic: @escaping @Sendable () -> Bool = {
            AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
        },
        isMicrophoneAuthorized: @escaping @Sendable () -> Bool = {
            AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
        },
        isSystemAudioTapAuthorized: @escaping @Sendable () -> Bool = {
            SkydivePermissionPreferences.isSystemAudioCaptureAllowed()
        },
        onSystemAudioTapPermissionFailure: (@Sendable () -> Void)? = {
            SkydivePermissionPreferences.recordSystemAudioState(.denied)
        },
        systemAudioTapFactory: @escaping @Sendable () -> any SystemAudioCapturing = { CoreAudioSystemAudioTap() },
        aecKernelFactory: @escaping @Sendable () -> any DualPathAECKernel = { SonoraAEC3DynamicKernel() }
    ) {
        self.router = router
        self.canPreinitializeHardwareMic = canPreinitializeHardwareMic
        self.isMicrophoneAuthorized = isMicrophoneAuthorized
        self.isSystemAudioTapAuthorized = isSystemAudioTapAuthorized
        self.onSystemAudioTapPermissionFailure = onSystemAudioTapPermissionFailure
        self.systemAudioTapFactory = systemAudioTapFactory
        self.dualPathAEC = DualPathEchoCanceller(kernel: aecKernelFactory())
    }

    deinit {
        if let token = routerRouteObserverToken {
            router.removeRouteChangeObserver(token)
        }
        stop()
        disposeStandbyCapture()
    }

    /// Diagnostics captured from the most recent `startBuffers(...)` call.
    public struct AudioCaptureStartDiagnostics: Sendable, Equatable {
        public let engineMode: AudioCaptureEngineMode
        public let usedStandby: Bool
        public let retriedFallback: Bool
        public let deviceName: String
        public let startMs: Double

        public init(
            engineMode: AudioCaptureEngineMode,
            usedStandby: Bool,
            retriedFallback: Bool,
            deviceName: String,
            startMs: Double
        ) {
            self.engineMode = engineMode
            self.usedStandby = usedStandby
            self.retriedFallback = retriedFallback
            self.deviceName = deviceName
            self.startMs = startMs
        }
    }

    public var lastStartDiagnostics: AudioCaptureStartDiagnostics? {
        lock.lock()
        defer { lock.unlock() }
        return _lastStartDiagnostics
    }

    /// Most recent routing decision resolved/applied by this capture instance (thread-safe).
    public var currentRoutingDecision: AudioInputRoutingDecision? {
        lock.lock()
        defer { lock.unlock() }
        return lastRoutingDecision
    }

    /// Active capture engine mode while recording (`nil` when idle).
    public var activeCaptureEngineMode: AudioCaptureEngineMode? {
        lock.lock()
        defer { lock.unlock() }
        return activeEngineMode
    }

    /// Snapshot of audio processing + output device metadata for the current/last capture session.
    public func currentCaptureDiagnostics() -> CapturedAudioDiagnostics {
        lock.lock()
        let outName = lastOutputDeviceName
        let outTransport = lastOutputTransport
        lock.unlock()
        let mode = dualPathAEC.didApplyAECInCurrentSession ? "dual_path_aec3_linear" : "raw"
        return CapturedAudioDiagnostics(
            audioProcessingMode: mode,
            outputDeviceName: outName,
            outputTransport: outTransport,
            systemOutputPeakDBFS: nil,
            systemOutputAlignmentOffsetMs: nil,
            systemAudioCaptured: false
        )
    }

    /// True if an `AVAudioEngine` (and potentially a VPIO `CADefaultDeviceAggregate`) is currently
    /// retained while not actively recording. Always `false` under the zero-idle-VPIO invariant.
    public var isHoldingIdleAudioEngine: Bool {
        lock.lock()
        defer { lock.unlock() }
        return activeEngineMode == nil && (engine != nil || directHALCapture != nil)
    }

    /// True when a stopped, pre-initialized input-only AUHAL is parked in warm standby for instant
    /// ~32–42 ms hotkey startup (zero orange mic dot, zero idle VPIO aggregate, zero idle Bluetooth touch).
    public var hasStandbyDirectHALCapture: Bool {
        lock.lock()
        defer { lock.unlock() }
        return standbyHALCapture != nil
    }

    /// True if any standby AUHAL has an active IOProc running (always `false` while idle).
    public var isStandbyDirectHALRunning: Bool {
        lock.lock()
        defer { lock.unlock() }
        return standbyHALCapture?.isRunning ?? false
    }

    /// Pre-seeds Bluetooth SIG vendor IDs, enables event-driven CoreAudio HAL route caching, and
    /// pre-initializes a stopped input-only AUHAL in standby for local non-Bluetooth microphones
    /// so hotkey startup drops from ~1,700–2,100 ms (cold VPIO) to ~32–42 ms — WITHOUT ever
    /// instantiating an idle `AVAudioEngine` / VPIO `CADefaultDeviceAggregate` or lighting the mic dot.
    public func prewarm(outputFormat: AVAudioFormat = VoiceProcessingAudioCapture.targetFormat) {
        router.warmBluetoothVendorCache()
        let decision = router.resolveFastRoutingDecision()
        let outDev = router.cachedDefaultOutputDevice()

        lock.lock()
        let shouldRegisterObserver = (routerRouteObserverToken == nil)
        if activeEngineMode == nil {
            lastRoutingDecision = decision
            lastOutputDeviceName = outDev?.name
            lastOutputTransport = outDev?.transport.rawValue
            standbyOutputFormat = outputFormat
            refreshStandbyDirectHALLocked(for: decision, outputFormat: outputFormat)
        }
        lock.unlock()

        if shouldRegisterObserver {
            let token = router.addRouteChangeObserver { [weak self] updatedDecision in
                self?.handleIdleRouterRouteChange(updatedDecision)
            }
            lock.lock()
            if routerRouteObserverToken == nil {
                routerRouteObserverToken = token
            } else {
                lock.unlock()
                router.removeRouteChangeObserver(token)
                return
            }
            lock.unlock()
        }
    }

    /// Disposes any parked standby AUHAL (e.g. on sleep/wake before re-prewarming or explicit cleanup).
    public func disposeStandbyCapture() {
        lock.lock()
        let standby = standbyHALCapture
        standbyHALCapture = nil
        lock.unlock()
        standby?.stop()
    }

    /// Rebuilds the standby AUHAL cleanly after macOS sleep/wake or microphone permission grant
    /// (without touching active capture if recording is already in progress).
    public func refreshStandbyCapture(outputFormat: AVAudioFormat? = nil) {
        router.invalidateRouteCache()
        let decision = router.resolveFastRoutingDecision()
        lock.lock()
        guard activeEngineMode == nil, !isCaptureExpectedActive else {
            lock.unlock()
            return
        }
        let fmt = outputFormat ?? standbyOutputFormat ?? Self.targetFormat
        standbyOutputFormat = fmt
        lastRoutingDecision = decision
        if let stale = standbyHALCapture {
            standbyHALCapture = nil
            stale.stop()
        }
        refreshStandbyDirectHALLocked(for: decision, outputFormat: fmt)
        lock.unlock()
    }

    private func handleIdleRouterRouteChange(_ decision: AudioInputRoutingDecision) {
        lock.lock()
        guard activeEngineMode == nil, !isCaptureExpectedActive else {
            lock.unlock()
            return
        }
        lastRoutingDecision = decision
        let format = standbyOutputFormat ?? Self.targetFormat
        refreshStandbyDirectHALLocked(for: decision, outputFormat: format)
        lock.unlock()
    }

    private func refreshStandbyDirectHALLocked(
        for decision: AudioInputRoutingDecision,
        outputFormat: AVAudioFormat
    ) {
        guard decision.canPreinitializeStandbyDirectHAL,
              let targetDeviceID = decision.directHALTargetDeviceID,
              canPreinitializeHardwareMic()
        else {
            if let existing = standbyHALCapture {
                standbyHALCapture = nil
                existing.stop()
            }
            return
        }

        if let existing = standbyHALCapture,
           existing.deviceID == targetDeviceID,
           existing.outputFormat == outputFormat
        {
            return
        }

        if let existing = standbyHALCapture {
            standbyHALCapture = nil
            existing.stop()
        }

        // Pre-initialize stopped input-only AUHAL (never starts IOProc -> zero orange mic indicator).
        if let primed = try? DirectHALAudioInputCapture(
            deviceID: targetDeviceID,
            outputFormat: outputFormat
        ) {
            standbyHALCapture = primed
        }
    }

    public static func makeConverter(from source: AVAudioFormat, to destination: AVAudioFormat) -> AVAudioConverter? {
        guard let converter = AVAudioConverter(from: source, to: destination) else { return nil }
        // Voice-processing multi-channel discrete layouts can otherwise map mono output to a silent channel.
        converter.channelMap = [0]
        return converter
    }

    public static func makeMono16kConverter(from source: AVAudioFormat) -> AVAudioConverter? {
        makeConverter(from: source, to: targetFormat)
    }

    public static func validateFormat(_ format: AVAudioFormat) throws {
        guard format.sampleRate.isFinite, format.sampleRate > 0, format.channelCount > 0 else {
            throw SpeechInputError.audioEngineFailed("Audio route has invalid sample rate or channel count.")
        }
    }

    public static func shouldStartReferenceSystemAudioTap(
        systemTapAuthorized: Bool,
        captureSystemAudioForFlagging: Bool,
        hasSystemOutputSink: Bool,
        shouldRunAEC: Bool,
        outputTransport: AudioDeviceTransport?
    ) -> Bool {
        guard systemTapAuthorized else { return false }
        if shouldRunAEC { return true }
        // On Bluetooth output (where AEC3 is already disabled), avoid spawning a second concurrent
        // Core Audio Process Tap solely for flagging while background ducking manages Bluetooth output.
        if outputTransport?.isBluetooth == true { return false }
        return captureSystemAudioForFlagging && hasSystemOutputSink
    }

    /// Starts hardware capture and delivers converted `AVAudioPCMBuffer`s in `outputFormat`
    /// (defaulting to `16 kHz Float32 Mono`, or `SpeechAnalyzer.bestAvailableAudioFormat` for ANE STT).
    ///
    /// Uses pre-initialized Direct Input-Only AUHAL (~32–42 ms startup, zero system audio ducking,
    /// zero Bluetooth HFP/SCO downgrade) by default for hotkey dictation and A2DP-safe routes, and
    /// `AVAudioEngine` VoiceProcessingIO hardware AEC when `requireEchoCancellation == true` (e.g.
    /// Mode 2 continuous live hands-free TTS barge-in on non-A2DP-bypass routes).
    public func startBuffers(
        outputFormat: AVAudioFormat = VoiceProcessingAudioCapture.targetFormat,
        requireEchoCancellation: Bool = false,
        captureSystemAudioForFlagging: Bool = SystemAudioFlaggingPreference.isEnabled(),
        musicEchoCancellationEnabled: Bool = MusicEchoCancellationPreference.isEnabled(),
        onRawMicSamples: (@Sendable ([Float], Double, UInt64) -> Void)? = nil,
        onSystemOutputSamples: (@Sendable ([Float], UInt64) -> Void)? = nil,
        onVADControlSamples: (@Sendable ([Float]) -> Void)? = nil,
        onCaptureError: (@Sendable (String) -> Void)? = nil,
        onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void
    ) throws {
        let tStart0 = CFAbsoluteTimeGetCurrent()
        var retriedFallback = false

        lock.lock()
        var micPerfToRecord: MicStartPerfPayload?
        var tapToStart: (generation: UInt64, callback: @Sendable ([Float], UInt64) -> Void)?
        defer {
            lock.unlock()
            if let tapInfo = tapToStart {
                startSystemAudioTapAsync(generation: tapInfo.generation, onChunk: tapInfo.callback)
            }
            if let payload = micPerfToRecord {
                SkydivePerformanceLogger.shared.recordMicStart(payload)
            }
        }
        guard isMicrophoneAuthorized() else {
            throw SpeechInputError.permissionDenied(
                "Grant Microphone permission in the Skydive menu bar before dictating."
            )
        }
        stopLocked()
        try AudioMemoryPreflight.validateMemoryLock()

        captureSessionGeneration &+= 1
        let generation = captureSessionGeneration
        isCaptureExpectedActive = true
        activeRequireEchoCancellation = requireEchoCancellation
        activeOutputFormat = outputFormat
        standbyOutputFormat = outputFormat
        activeCaptureSystemAudio = captureSystemAudioForFlagging
        activeMusicAECEnabled = musicEchoCancellationEnabled
        activeOnRawMicSamples = onRawMicSamples
        activeOnSystemOutputSamples = onSystemOutputSamples
        activeOnVADControlSamples = onVADControlSamples
        activeOnCaptureError = onCaptureError
        _lastStartUsedStandby = false
        noFramesRecoveryAttempts = 0
        allZeroRecoveryAttempts = 0
        didWarnAllZeroSilence = false

        let decision = router.resolveFastRoutingDecision()
        let outDev = router.cachedDefaultOutputDevice()
        lastOutputDeviceName = outDev?.name
        lastOutputTransport = outDev?.transport.rawValue

        let effectiveTransport = outDev?.transport ?? decision.bypassedHeadset?.transport
        dualPathAEC.configureSession(
            enabled: musicEchoCancellationEnabled,
            outputTransport: effectiveTransport
        )
        let aec = dualPathAEC
        let systemTapAuthorized = isSystemAudioTapAuthorized()
        let is16kTarget = abs(outputFormat.sampleRate - Self.targetSampleRate) < 1.0 && outputFormat.channelCount == 1
        let shouldRunAEC = musicEchoCancellationEnabled
            && systemTapAuthorized
            && !(effectiveTransport?.isBluetooth ?? false)
            && aec.isKernelAvailable
            && is16kTarget

        let wrappedOnBuffer: @Sendable (AVAudioPCMBuffer) -> Void
        if shouldRunAEC || onRawMicSamples != nil {
            let fmt = outputFormat
            wrappedOnBuffer = { buffer in
                let rawSamples = HysteresisVAD.extractMonoFloatSamples(from: buffer)
                guard !rawSamples.isEmpty else { return }
                let hostNs = AudioHostClock.nowNanoseconds()
                onRawMicSamples?(rawSamples, buffer.format.sampleRate, hostNs)

                guard shouldRunAEC else {
                    onBuffer(buffer)
                    return
                }
                let processed = aec.processMicSamples(rawSamples)
                guard !processed.sttSamples.isEmpty else { return }
                if !processed.aecApplied {
                    onBuffer(buffer)
                    return
                }
                guard let outBuf = AVAudioPCMBuffer(
                    pcmFormat: fmt,
                    frameCapacity: AVAudioFrameCount(processed.sttSamples.count)
                ),
                      let dst = outBuf.floatChannelData?[0]
                else {
                    return
                }
                outBuf.frameLength = AVAudioFrameCount(processed.sttSamples.count)
                processed.sttSamples.withUnsafeBufferPointer { src in
                    if let base = src.baseAddress {
                        dst.update(from: base, count: processed.sttSamples.count)
                    }
                }
                if let vadCtrl = processed.vadControlSamples {
                    onVADControlSamples?(vadCtrl)
                }
                onBuffer(outBuf)
            }
        } else {
            wrappedOnBuffer = onBuffer
        }
        activeOnBuffer = wrappedOnBuffer
        do {
            try startBuffersInternalLocked(
                outputFormat: outputFormat,
                decision: decision,
                requireEchoCancellation: requireEchoCancellation,
                generation: generation,
                onBuffer: wrappedOnBuffer,
                onCaptureError: onCaptureError
            )
        } catch {
            retriedFallback = true
            // If audio route changed (e.g. headset connected/disconnected), hardware format drifted,
            // or pinned device disappeared, tear down cleanly and retry once with a fresh routing probe.
            teardownHardwareLocked(preserveStandby: false)
            router.invalidateRouteCache()
            let freshDecision = router.resolveRoutingDecision()
            do {
                try startBuffersInternalLocked(
                    outputFormat: outputFormat,
                    decision: freshDecision,
                    requireEchoCancellation: requireEchoCancellation,
                    generation: generation,
                    onBuffer: wrappedOnBuffer,
                    onCaptureError: onCaptureError
                )
            } catch {
                // Final fallback: if direct HAL or pinning an override device failed twice,
                // fall back cleanly to system default VPIO so dictation still works.
                let usedDirectHAL = freshDecision.captureEngineMode(
                    requireEchoCancellation: requireEchoCancellation
                ) == .directInputOnlyHAL
                guard freshDecision.overrideInputDeviceID != nil || usedDirectHAL else {
                    stopLocked()
                    throw error
                }
                teardownHardwareLocked(preserveStandby: false)
                let fallbackDecision = AudioInputRoutingDecision(
                    overrideInputDeviceID: nil,
                    effectiveInputDevice: nil,
                    bypassedHeadset: nil,
                    useVoiceProcessing: true,
                    isClamshellClosed: freshDecision.isClamshellClosed,
                    reason: .standardDefaultRoute
                )
                do {
                    try startBuffersInternalLocked(
                        outputFormat: outputFormat,
                        decision: fallbackDecision,
                        requireEchoCancellation: true,
                        generation: generation,
                        onBuffer: wrappedOnBuffer,
                        onCaptureError: onCaptureError
                    )
                } catch {
                    stopLocked()
                    throw error
                }
            }
        }

        let needSystemTap = Self.shouldStartReferenceSystemAudioTap(
            systemTapAuthorized: systemTapAuthorized,
            captureSystemAudioForFlagging: captureSystemAudioForFlagging,
            hasSystemOutputSink: onSystemOutputSamples != nil,
            shouldRunAEC: shouldRunAEC,
            outputTransport: effectiveTransport
        )
        if needSystemTap {
            let sysSink = onSystemOutputSamples
            let tapAEC = shouldRunAEC ? aec : nil
            tapToStart = (generation: generation, callback: { samples, hostNs in
                tapAEC?.pushRenderSamples(samples)
                sysSink?(samples, hostNs)
            })
        }

        let startMs = max(0.0, (CFAbsoluteTimeGetCurrent() - tStart0) * 1000.0)
        if let mode = activeEngineMode {
            let devName = lastRoutingDecision?.effectiveInputDevice?.name ?? "System Default"
            let diag = AudioCaptureStartDiagnostics(
                engineMode: mode,
                usedStandby: _lastStartUsedStandby,
                retriedFallback: retriedFallback,
                deviceName: devName,
                startMs: startMs
            )
            _lastStartDiagnostics = diag
            micPerfToRecord = MicStartPerfPayload(
                totalMs: startMs,
                captureMode: requireEchoCancellation ? "live_aec" : "direct_dictation",
                requireEchoCancellation: requireEchoCancellation,
                engineMode: mode.rawValue,
                usedStandby: _lastStartUsedStandby,
                retriedFallback: retriedFallback,
                deviceName: devName
            )
        }
    }

    private func startBuffersInternalLocked(
        outputFormat: AVAudioFormat,
        decision: AudioInputRoutingDecision,
        requireEchoCancellation: Bool,
        generation: UInt64,
        onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
        onCaptureError: (@Sendable (String) -> Void)?
    ) throws {
        let engineMode = decision.captureEngineMode(requireEchoCancellation: requireEchoCancellation)
        switch engineMode {
        case .directInputOnlyHAL:
            guard let targetDeviceID = decision.directHALTargetDeviceID else {
                throw SpeechInputError.audioEngineFailed(
                    "No CoreAudio input device ID available for direct HAL capture."
                )
            }
            let streamFailureHandler: @Sendable (OSStatus) -> Void = { [weak self] status in
                self?.halListenerQueue.async { [weak self] in
                    self?.handleStreamFailure(generation: generation, status: status)
                }
            }

            // Fast path: reuse already-initialized standby AUHAL if device & format match (~32 ms start!).
            let halCapture: DirectHALAudioInputCapture
            if let primed = standbyHALCapture,
               primed.deviceID == targetDeviceID,
               primed.outputFormat == outputFormat
            {
                standbyHALCapture = nil
                do {
                    try primed.start(onBuffer: onBuffer, onStreamFailure: streamFailureHandler)
                    halCapture = primed
                    _lastStartUsedStandby = true
                } catch {
                    // Standby unit became stale (e.g. sleep/wake, sample-rate drift, coreaudiod restart):
                    // dispose cleanly and fall through to fresh AUHAL construction.
                    primed.stop()
                    let fresh = try DirectHALAudioInputCapture(
                        deviceID: targetDeviceID,
                        outputFormat: outputFormat,
                        onBuffer: onBuffer,
                        onStreamFailure: streamFailureHandler
                    )
                    do {
                        try fresh.start()
                    } catch {
                        fresh.stop()
                        throw error
                    }
                    halCapture = fresh
                }
            } else {
                if let staleStandby = standbyHALCapture {
                    standbyHALCapture = nil
                    staleStandby.stop()
                }
                let fresh = try DirectHALAudioInputCapture(
                    deviceID: targetDeviceID,
                    outputFormat: outputFormat,
                    onBuffer: onBuffer,
                    onStreamFailure: streamFailureHandler
                )
                do {
                    try fresh.start()
                } catch {
                    fresh.stop()
                    throw error
                }
                halCapture = fresh
            }

            directHALCapture = halCapture
            activeEngineMode = .directInputOnlyHAL
            lastRoutingDecision = decision
            activeOutputFormat = outputFormat
            activeOnBuffer = onBuffer
            activeOnCaptureError = onCaptureError
            installHALRouteChangeListenersLocked(forDeviceID: targetDeviceID)
            captureAttemptStartedAtUptime = CFAbsoluteTimeGetCurrent()
            armLivenessWatchdogLocked(generation: generation)

        case .voiceProcessingEngine:
            // Dispose any parked standby AUHAL before starting VPIO so the mic is never double-bound.
            if let standby = standbyHALCapture {
                standbyHALCapture = nil
                standby.stop()
            }
            let newEngine = AVAudioEngine()
            let newMixer = AVAudioMixerNode()
            let input = newEngine.inputNode
            let currentInputFormat = input.outputFormat(forBus: 0)
            try Self.validateFormat(currentInputFormat)

            newEngine.attach(newMixer)
            newEngine.connect(newEngine.mainMixerNode, to: newEngine.outputNode, format: nil)
            newEngine.connect(input, to: newMixer, format: currentInputFormat)
            newEngine.connect(newMixer, to: newEngine.mainMixerNode, format: currentInputFormat)
            newMixer.outputVolume = 0

            if !input.isVoiceProcessingEnabled {
                try? input.setVoiceProcessingEnabled(true)
            }
            input.isVoiceProcessingAGCEnabled = false
            if #available(macOS 14.0, *) {
                input.voiceProcessingOtherAudioDuckingConfiguration = .init(
                    enableAdvancedDucking: true,
                    duckingLevel: .min
                )
            }

            let source = input.outputFormat(forBus: 0)
            try Self.validateFormat(source)
            guard let converter = Self.makeConverter(from: source, to: outputFormat) else {
                throw SpeechInputError.audioEngineFailed(
                    "Unable to create AVAudioConverter to \(outputFormat.description)."
                )
            }

            vpioCounters.reset()
            let targetRate = outputFormat.sampleRate
            let counters = vpioCounters
            input.installTap(onBus: 0, bufferSize: 512, format: source) { buffer, _ in
                let capacity = AVAudioFrameCount(ceil(Double(buffer.frameLength) * targetRate / source.sampleRate)) + 32
                guard let output = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: capacity) else { return }
                var consumed = false
                var convError: NSError?
                converter.convert(to: output, error: &convError) { _, outStatus in
                    if consumed {
                        outStatus.pointee = .noDataNow
                        return nil
                    }
                    consumed = true
                    outStatus.pointee = .haveData
                    return buffer
                }
                if convError != nil {
                    converter.reset()
                    return
                }
                guard output.frameLength > 0 else { return }
                counters.delivered.add(1, ordering: .relaxed)
                if DirectHALAudioInputCapture.bufferHasNonZeroAudio(output) {
                    counters.nonSilent.add(1, ordering: .relaxed)
                }
                onBuffer(output)
            }

            engine = newEngine
            captureMixer = newMixer
            tapInstalled = true
            activeEngineMode = .voiceProcessingEngine
            lastRoutingDecision = decision
            activeOutputFormat = outputFormat
            activeOnBuffer = onBuffer
            activeOnCaptureError = onCaptureError
            installConfigurationChangeObserverLocked(for: newEngine)

            do {
                try newEngine.start()
            } catch {
                teardownHardwareLocked(preserveStandby: false)
                throw SpeechInputError.audioEngineFailed(error.localizedDescription)
            }
            captureAttemptStartedAtUptime = CFAbsoluteTimeGetCurrent()
            armLivenessWatchdogLocked(generation: generation)
        }
    }

    private func installHALRouteChangeListenersLocked(forDeviceID deviceID: AudioDeviceID) {
        removeHALRouteChangeListenersLocked()
        let systemObject = AudioObjectID(kAudioObjectSystemObject)
        let selectors: [AudioObjectPropertySelector] = [
            kAudioHardwarePropertyDefaultInputDevice,
            kAudioHardwarePropertyDefaultOutputDevice,
            kAudioHardwarePropertyDevices,
        ]
        for selector in selectors {
            var address = AudioObjectPropertyAddress(
                mSelector: selector,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
                self?.handleHALRouteChange()
            }
            let status = AudioObjectAddPropertyListenerBlock(systemObject, &address, halListenerQueue, block)
            if status == noErr {
                halPropertyListeners.append((address, block))
            }
        }

        guard deviceID != kAudioObjectUnknown, deviceID != 0 else { return }
        let deviceProperties: [(AudioObjectPropertySelector, AudioObjectPropertyScope)] = [
            (kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal),
            (kAudioDevicePropertyStreamFormat, kAudioDevicePropertyScopeInput),
            (kAudioDevicePropertyStreams, kAudioDevicePropertyScopeInput),
            (kAudioDevicePropertyDeviceIsAlive, kAudioObjectPropertyScopeGlobal),
        ]
        for (selector, scope) in deviceProperties {
            var address = AudioObjectPropertyAddress(
                mSelector: selector,
                mScope: scope,
                mElement: kAudioObjectPropertyElementMain
            )
            guard AudioObjectHasProperty(deviceID, &address) else { continue }
            let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
                self?.handleHALRouteChange()
            }
            let status = AudioObjectAddPropertyListenerBlock(deviceID, &address, halListenerQueue, block)
            if status == noErr {
                halDevicePropertyListeners.append((deviceID, address, block))
            }
        }
    }

    private func removeHALRouteChangeListenersLocked() {
        if !halPropertyListeners.isEmpty {
            let systemObject = AudioObjectID(kAudioObjectSystemObject)
            for (var address, block) in halPropertyListeners {
                _ = AudioObjectRemovePropertyListenerBlock(systemObject, &address, halListenerQueue, block)
            }
            halPropertyListeners.removeAll()
        }
        if !halDevicePropertyListeners.isEmpty {
            for (deviceID, var address, block) in halDevicePropertyListeners {
                _ = AudioObjectRemovePropertyListenerBlock(deviceID, &address, halListenerQueue, block)
            }
            halDevicePropertyListeners.removeAll()
        }
    }

    private func armLivenessWatchdogLocked(generation: UInt64) {
        disarmLivenessWatchdogLocked()
        let timer = DispatchSource.makeTimerSource(queue: halListenerQueue)
        timer.schedule(deadline: .now() + 0.25, repeating: 0.25, leeway: .milliseconds(50))
        timer.setEventHandler { [weak self] in
            self?.evaluateLivenessWatchdog(generation: generation)
        }
        livenessWatchdogTimer = timer
        timer.resume()
    }

    private func disarmLivenessWatchdogLocked() {
        if let timer = livenessWatchdogTimer {
            livenessWatchdogTimer = nil
            timer.cancel()
        }
    }

    private func evaluateLivenessWatchdog(generation: UInt64) {
        lock.lock()
        guard isCaptureExpectedActive,
              captureSessionGeneration == generation,
              let mode = activeEngineMode
        else {
            lock.unlock()
            return
        }

        let delivered: Int
        let nonSilent: Int
        let formatHealthy: Bool
        switch mode {
        case .directInputOnlyHAL:
            if let snap = directHALCapture?.currentStreamHealthSnapshot() {
                delivered = snap.deliveredBuffers
                nonSilent = snap.nonSilentBuffers
                formatHealthy = snap.isDeviceAlive && snap.formatMatchesInitialized
            } else {
                delivered = 0
                nonSilent = 0
                formatHealthy = false
            }
        case .voiceProcessingEngine:
            delivered = vpioCounters.delivered.load(ordering: .relaxed)
            nonSilent = vpioCounters.nonSilent.load(ordering: .relaxed)
            formatHealthy = (engine?.isRunning ?? false)
        }

        let elapsed = max(0.0, CFAbsoluteTimeGetCurrent() - captureAttemptStartedAtUptime)
        let isBT = lastRoutingDecision?.effectiveInputDevice?.isBluetooth ?? false
        let useVPIO = lastRoutingDecision?.useVoiceProcessing ?? true
        let deviceName = lastRoutingDecision?.effectiveInputDevice?.name ?? "System Default"
        let policy = AudioCaptureLivenessPolicy.forRoute(isBluetoothInput: isBT)

        let verdict = AudioCaptureLivenessEvaluator.evaluate(
            elapsedSeconds: elapsed,
            deliveredBuffers: delivered,
            nonSilentBuffers: nonSilent,
            formatHealthy: formatHealthy,
            isBluetoothInput: isBT,
            useVoiceProcessing: useVPIO,
            engineMode: mode,
            deviceName: deviceName,
            noFramesRecoveryAttempts: noFramesRecoveryAttempts,
            allZeroRecoveryAttempts: allZeroRecoveryAttempts,
            policy: policy
        )

        switch verdict {
        case .healthy:
            disarmLivenessWatchdogLocked()
            lock.unlock()

        case .waiting:
            lock.unlock()

        case .rebuildCapture(let reason):
            SkydiveRuntimeLogger.shared.warn("audio.hal", "liveness watchdog rebuilding capture: \(reason)")
            if delivered == 0 || !formatHealthy {
                noFramesRecoveryAttempts += 1
            } else {
                allZeroRecoveryAttempts += 1
            }
            router.invalidateRouteCache()
            let freshDecision = router.resolveRoutingDecision()
            recoverCaptureLocked(
                generation: generation,
                initialDecision: freshDecision,
                allowDelayedRetry: true,
                failureContext: reason
            )
            lock.unlock()

        case .fallbackToVPIO(let reason):
            SkydiveRuntimeLogger.shared.warn("audio.hal", "liveness watchdog falling back to VPIO: \(reason)")
            noFramesRecoveryAttempts += 1
            router.invalidateRouteCache()
            let freshDecision = router.resolveRoutingDecision()
            recoverCaptureLocked(
                generation: generation,
                initialDecision: freshDecision,
                allowDelayedRetry: true,
                failureContext: reason,
                forceVPIOFallback: true
            )
            lock.unlock()

        case .warnSilentOnly(let message):
            if !didWarnAllZeroSilence {
                didWarnAllZeroSilence = true
                SkydiveRuntimeLogger.shared.warn("audio.hal", message)
            }
            disarmLivenessWatchdogLocked()
            lock.unlock()

        case .fatalStall(let message):
            SkydiveRuntimeLogger.shared.error("audio.hal", message)
            let errorHandler = activeOnCaptureError
            stopLocked()
            lock.unlock()
            if let errorHandler {
                DispatchQueue.global(qos: .userInitiated).async {
                    errorHandler(message)
                }
            }
        }
    }

    private func handleHALRouteChange() {
        lock.lock()
        guard isCaptureExpectedActive,
              activeEngineMode == .directInputOnlyHAL,
              let activeHAL = directHALCapture
        else {
            lock.unlock()
            return
        }
        let generation = captureSessionGeneration
        let requireAEC = activeRequireEchoCancellation
        let freshDecision = router.resolveRoutingDecision()
        // If we are still using Direct Input-Only HAL on the exact same device ID, only skip
        // rebuild when the hardware device & stream format still match what AUHAL initialized with.
        if freshDecision.captureEngineMode(requireEchoCancellation: requireAEC) == .directInputOnlyHAL,
           freshDecision.directHALTargetDeviceID == activeHAL.deviceID
        {
            if activeHAL.isHardwareDeviceAndFormatHealthy() {
                lastRoutingDecision = freshDecision
                lock.unlock()
                return
            }
            let devName = freshDecision.effectiveInputDevice?.name ?? "device \(activeHAL.deviceID)"
            SkydiveRuntimeLogger.shared.warn(
                "audio.hal",
                "DirectHAL format/device drift detected on \(devName); rebuilding capture"
            )
            recoverCaptureLocked(
                generation: generation,
                initialDecision: freshDecision,
                allowDelayedRetry: true,
                failureContext: "DirectHAL format/device drift on \(devName)"
            )
            lock.unlock()
            return
        }
        recoverCaptureLocked(generation: generation, initialDecision: freshDecision, allowDelayedRetry: true)
        lock.unlock()
    }

    private func handleStreamFailure(generation: UInt64, status: OSStatus) {
        lock.lock()
        guard isCaptureExpectedActive, captureSessionGeneration == generation else {
            lock.unlock()
            return
        }
        let freshDecision = router.resolveRoutingDecision()
        recoverCaptureLocked(
            generation: generation,
            initialDecision: freshDecision,
            allowDelayedRetry: true,
            failureContext: "CoreAudio HAL stream error (OSStatus=\(status))"
        )
        lock.unlock()
    }

    private func installConfigurationChangeObserverLocked(for observedEngine: AVAudioEngine) {
        removeConfigurationChangeObserverLocked()
        configurationChangeObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange,
            object: observedEngine,
            queue: nil
        ) { [weak self] _ in
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                self?.handleAudioConfigurationChange(for: observedEngine)
            }
        }
    }

    private func removeConfigurationChangeObserverLocked() {
        if let observer = configurationChangeObserver {
            NotificationCenter.default.removeObserver(observer)
            configurationChangeObserver = nil
        }
    }

    private func handleAudioConfigurationChange(for observedEngine: AVAudioEngine) {
        lock.lock()
        guard isCaptureExpectedActive,
              observedEngine === engine,
              activeEngineMode == .voiceProcessingEngine
        else {
            lock.unlock()
            return
        }
        let generation = captureSessionGeneration
        let freshDecision = router.resolveRoutingDecision()
        recoverCaptureLocked(generation: generation, initialDecision: freshDecision, allowDelayedRetry: true)
        lock.unlock()
    }

    /// Rebuilds audio capture cleanly after a CoreAudio route/configuration change or HAL stream error.
    /// Never silently swallows errors into a fake "listening" state: retries once after 150 ms with a
    /// default-VPIO fallback, and reports via `activeOnCaptureError` if capture cannot recover.
    private func recoverCaptureLocked(
        generation: UInt64,
        initialDecision: AudioInputRoutingDecision,
        allowDelayedRetry: Bool,
        failureContext: String? = nil,
        forceVPIOFallback: Bool = false
    ) {
        guard isCaptureExpectedActive,
              captureSessionGeneration == generation,
              let format = activeOutputFormat,
              let handler = activeOnBuffer
        else {
            return
        }
        let errorHandler = activeOnCaptureError
        // Never force VPIO when `initialDecision.useVoiceProcessing == false` (preserves Sony/non-Apple BT A2DP safety).
        let requireAEC = (forceVPIOFallback && initialDecision.useVoiceProcessing) ? true : activeRequireEchoCancellation
        teardownHardwareLocked(preserveStandby: false)

        do {
            try startBuffersInternalLocked(
                outputFormat: format,
                decision: initialDecision,
                requireEchoCancellation: requireAEC,
                generation: generation,
                onBuffer: handler,
                onCaptureError: errorHandler
            )
            let devName = initialDecision.effectiveInputDevice?.name ?? "System Default"
            let modeLabel = activeEngineMode?.rawValue ?? "unknown"
            SkydiveRuntimeLogger.shared.info(
                "audio.hal",
                "recovered capture mode=\(modeLabel) device=\"\(devName)\" reason=\"\(failureContext ?? "route_change")\""
            )
            return
        } catch {
            // If overriding a specific input device or direct HAL failed, try standard default VPIO immediately.
            let usedDirectHAL = initialDecision.captureEngineMode(requireEchoCancellation: requireAEC) == .directInputOnlyHAL
            if initialDecision.overrideInputDeviceID != nil || usedDirectHAL {
                teardownHardwareLocked(preserveStandby: false)
                let fallback = AudioInputRoutingDecision(
                    overrideInputDeviceID: nil,
                    effectiveInputDevice: nil,
                    bypassedHeadset: nil,
                    useVoiceProcessing: true,
                    isClamshellClosed: initialDecision.isClamshellClosed,
                    reason: .standardDefaultRoute
                )
                if (try? startBuffersInternalLocked(
                    outputFormat: format,
                    decision: fallback,
                    requireEchoCancellation: true,
                    generation: generation,
                    onBuffer: handler,
                    onCaptureError: errorHandler
                )) != nil {
                    SkydiveRuntimeLogger.shared.info(
                        "audio.hal",
                        "recovered capture via default VPIO fallback reason=\"\(failureContext ?? "route_change")\""
                    )
                    return
                }
            }

            if allowDelayedRetry {
                // CoreAudio/Bluetooth devices often need ~100-150 ms to finish switching routes.
                halListenerQueue.asyncAfter(deadline: .now() + 0.15) { [weak self] in
                    guard let self else { return }
                    self.lock.lock()
                    defer { self.lock.unlock() }
                    guard self.isCaptureExpectedActive, self.captureSessionGeneration == generation else { return }
                    let retryDecision = self.router.resolveRoutingDecision()
                    self.recoverCaptureLocked(
                        generation: generation,
                        initialDecision: retryDecision,
                        allowDelayedRetry: false,
                        failureContext: failureContext,
                        forceVPIOFallback: forceVPIOFallback
                    )
                }
                return
            }

            // Recovery exhausted: clear active state and notify the backend so the UI never pretends to listen.
            stopLocked()
            let detail = failureContext.map { "\($0): \(error.localizedDescription)" } ?? error.localizedDescription
            SkydiveRuntimeLogger.shared.error("audio.hal", "capture recovery exhausted: \(detail)")
            if let errorHandler {
                DispatchQueue.global(qos: .userInitiated).async {
                    errorHandler("Audio capture interrupted: \(detail)")
                }
            }
        }
    }

    public func start(onMono16kFrame: @escaping @Sendable ([Float]) -> Void) throws {
        try startBuffers(outputFormat: Self.targetFormat) { output in
            guard let ptr = output.floatChannelData?[0], output.frameLength > 0 else { return }
            let samples = Array(UnsafeBufferPointer(start: ptr, count: Int(output.frameLength)))
            onMono16kFrame(samples)
        }
    }

    private func startSystemAudioTapAsync(
        generation: UInt64,
        onChunk: @escaping @Sendable ([Float], UInt64) -> Void
    ) {
        systemTapQueue.async { [weak self] in
            guard let self else { return }
            self.lock.lock()
            let stillValid = self.isCaptureExpectedActive && self.captureSessionGeneration == generation
            let factory = self.systemAudioTapFactory
            self.lock.unlock()
            guard stillValid else { return }

            let tap = factory()
            do {
                try tap.start(onMono16kChunk: onChunk)
            } catch {
                SkydiveRuntimeLogger.shared.warn(
                    "audio.system_tap",
                    "system audio reference tap unavailable (degrading gracefully): \(error.localizedDescription)"
                )
                self.onSystemAudioTapPermissionFailure?()
                tap.stop()
                return
            }

            self.lock.lock()
            if self.isCaptureExpectedActive && self.captureSessionGeneration == generation {
                let stale = self.activeSystemAudioTap
                self.activeSystemAudioTap = tap
                self.lock.unlock()
                stale?.stop()
            } else {
                self.lock.unlock()
                tap.stop()
            }
        }
    }

    public func stop() {
        lock.lock()
        let tapToStop = stopLockedReturningTap()
        lock.unlock()

        tapToStop?.stop()
        dualPathAEC.reset()
    }

    private func stopLocked() {
        let tap = stopLockedReturningTap()
        tap?.stop()
    }

    private func stopLockedReturningTap() -> (any SystemAudioCapturing)? {
        captureSessionGeneration &+= 1
        isCaptureExpectedActive = false
        activeRequireEchoCancellation = false
        activeCaptureSystemAudio = false
        activeMusicAECEnabled = false
        activeOutputFormat = nil
        activeOnBuffer = nil
        activeOnRawMicSamples = nil
        activeOnSystemOutputSamples = nil
        activeOnVADControlSamples = nil
        activeOnCaptureError = nil
        let tap = activeSystemAudioTap
        activeSystemAudioTap = nil
        teardownHardwareLocked(preserveStandby: true)
        return tap
    }

    private func teardownHardwareLocked(preserveStandby: Bool) {
        disarmLivenessWatchdogLocked()
        removeConfigurationChangeObserverLocked()
        removeHALRouteChangeListenersLocked()
        activeEngineMode = nil

        if let hal = directHALCapture {
            directHALCapture = nil
            if preserveStandby,
               lastRoutingDecision?.canPreinitializeStandbyDirectHAL == true
            {
                // Pause IOProc immediately (~5 ms, turns off orange mic indicator) and park the
                // pre-initialized local non-Bluetooth AUHAL in standby for ~32 ms next hotkey start.
                hal.pause()
                if let oldStandby = standbyHALCapture, oldStandby !== hal {
                    oldStandby.stop()
                }
                standbyHALCapture = hal
                standbyOutputFormat = hal.outputFormat
            } else {
                hal.stop()
            }
        } else if !preserveStandby, let standby = standbyHALCapture {
            standbyHALCapture = nil
            standby.stop()
        }

        if let currentEngine = engine {
            if tapInstalled {
                currentEngine.inputNode.removeTap(onBus: 0)
                tapInstalled = false
            }
            if currentEngine.isRunning {
                currentEngine.stop()
            }
            currentEngine.reset()
            // Tear down the AVAudioEngine completely on stop so no idle VoiceProcessingIO
            // CADefaultDeviceAggregate remains registered to hijack Bluetooth headsets later.
            engine = nil
            captureMixer = nil
        } else {
            tapInstalled = false
            captureMixer = nil
        }
    }
}

/// Events emitted by any `SpeechInputBackend` (Whisper ANE, Qwen3-ASR, Apple SpeechAnalyzer, or mock in tests).
public enum SpeechInputEvent: Sendable, Equatable {
    case vadSpeechDetected(Bool)
    case partialTranscript(String)
    case finalTranscript(String)
    case missedSpeechAudio(Data)
    case error(String)
}

/// Controls how a `SpeechInputBackend` segments utterances while the microphone is active.
public enum SpeechCaptureMode: String, Codable, Sendable, Equatable {
    /// Hotkey toggle dictation: records until `stopListening` before finalizing.
    case manualToggle = "manual_toggle"
    /// Continuous live streaming: emits finalized segments as you speak with VAD barge-in support.
    case continuousVAD = "continuous_vad"
}

/// Canonical abstraction for streaming speech input + Voice Activity Detection (VAD).
/// STT backends run strictly context-free (no prompt biasing) so ASR context leakage is impossible;
/// domain vocabulary & window context are applied downstream by the LLM Refiner and Intent Router.
public protocol SpeechInputBackend: Sendable {
    var backendName: String { get }
    func startListening(
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws
    func startListening(
        captureMode: SpeechCaptureMode,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws
    func startListening(
        captureMode: SpeechCaptureMode,
        requireEchoCancellation: Bool,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws
    func stopListening() async
    /// Stops microphone capture; when `discardPending == true`, immediately discards any buffered
    /// audio, queued utterances, and in-flight decodes without emitting trailing transcripts.
    func stopListening(discardPending: Bool) async
    /// Pre-warms heavy ML/CoreML/Speech assets asynchronously without blocking live microphone capture.
    func prewarm() async
    /// Releases loaded ML/CoreML weights from RAM without destroying the backend wrapper.
    func unloadModels() async
    /// Refreshes standby CoreAudio capture hardware cleanly (e.g. after macOS sleep/wake or mic permission grant).
    func refreshAudioStandby() async
    /// Refreshes standby capture hardware and re-warms loaded neural graphs after macOS sleep/wake
    /// without reloading weights previously evicted by memory pressure.
    func refreshAfterSystemWake() async
    /// Atomically discards all buffered voice audio, VAD/manual-toggle speech buffers,
    /// partial transcripts, queued utterances, and in-flight decodes while keeping the
    /// microphone actively listening (if currently open) on a fresh epoch.
    func discardBufferedVoice() async
    /// Atomically discards all in-flight audio buffers, partial transcripts, queued utterances,
    /// and recorded WAV snapshots from the previous focus target and begins capturing fresh audio
    /// as a clean session without dropping the microphone.
    func resetTranscriptionForFocusChange() async
    func lastCapturedWAVData() async -> Data?
    func consumeCapturedWAVData() async -> Data?
    /// Returns the most recent synchronized multi-track audio payload (`utteranceWAV`, `rawMicWAV`,
    /// `systemOutputWAV`, and `CapturedAudioDiagnostics`) without dequeuing.
    func lastCapturedAudio() async -> CapturedUtteranceAudio?
    /// Consumes the oldest finalized synchronized multi-track audio payload in FIFO order.
    func consumeCapturedAudio() async -> CapturedUtteranceAudio?
    /// Consumes and returns the performance snapshot for the next finalized utterance, if available.
    func consumeLastUtterancePerfMetrics() async -> STTUtterancePerfSnapshot?
    /// Updates the active natural-prose initial context & key terms pushed by `WindowContextSummarizer`.
    func updateInitialContextPrompt(_ contextPrompt: String?, keyTerms: [String]) async
}

public extension SpeechInputBackend {
    func startListening(
        captureMode: SpeechCaptureMode,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        try await startListening(onEvent: onEvent)
    }

    func startListening(
        captureMode: SpeechCaptureMode,
        requireEchoCancellation: Bool,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        _ = requireEchoCancellation
        try await startListening(
            captureMode: captureMode,
            onEvent: onEvent
        )
    }

    func stopListening(discardPending: Bool) async {
        _ = discardPending
        await stopListening()
    }

    func prewarm() async {}
    func unloadModels() async {}
    func refreshAudioStandby() async { await prewarm() }
    func refreshAfterSystemWake() async { await refreshAudioStandby() }
    func discardBufferedVoice() async {}
    func resetTranscriptionForFocusChange() async {
        await discardBufferedVoice()
    }
    func lastCapturedWAVData() async -> Data? { nil }
    func consumeCapturedWAVData() async -> Data? { await lastCapturedWAVData() }
    func lastCapturedAudio() async -> CapturedUtteranceAudio? {
        guard let wav = await lastCapturedWAVData() else { return nil }
        return CapturedUtteranceAudio(utteranceWAV: wav)
    }
    func consumeCapturedAudio() async -> CapturedUtteranceAudio? {
        guard let wav = await consumeCapturedWAVData() else { return nil }
        return CapturedUtteranceAudio(utteranceWAV: wav)
    }
    func consumeLastUtterancePerfMetrics() async -> STTUtterancePerfSnapshot? { nil }
    func updateInitialContextPrompt(_ contextPrompt: String?, keyTerms: [String]) async {}
}

/// Canonical offline WAV transcription capability for any `SpeechInputBackend` that can
/// transcribe recorded utterances directly (used by flagged-dataset pre-processing & evals)
/// without duplicating model weights or hardcoding stale model versions.
public protocol OfflineCapableSpeechInputBackend: SpeechInputBackend {
    var offlineModelID: String { get }
    var offlineModelFamily: String { get }
    var offlineDisplayName: String { get }
    var isOfflineTranscriptionAvailable: Bool { get }
    func transcribeOfflineWAV(url: URL, contextualVocabulary: [String]) async throws -> String
}

public extension OfflineCapableSpeechInputBackend {
    var offlineModelFamily: String { offlineModelID }
    var offlineDisplayName: String { backendName }
}

/// Canonical factory selecting Skydive's highest-performance local speech-to-text backend:
/// 1. `Cohere2NanoANEBackend` (Pure-ANE `0% GPU` + Aho-Corasick Context Biasing `B=4` + Silero VAD,
///    14 languages incl. EN+DE auto-LID, ~530 MB disk, ~717 MB peak RSS)
/// 2. Legacy `WhisperCoreMLANEBackend` V2 (Large-v3 V2 or Turbo V2 fallback / `SKYDIVE_STT_ENGINE=whisper*`)
/// 3. `Qwen3-ASR-1.7B Pure ANE` (`SKYDIVE_STT_ENGINE=qwen3_ane|qwen3_hybrid`)
/// 4. Native macOS `AppleSpeechAnalyzerBackend` (`0% GPU`) fallback (or `SKYDIVE_STT_ENGINE=apple`)
public enum SpeechInputBackendFactory {
    public static func makeDefault(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        computePreference: WhisperComputePreference = .pureANE,
        memoryPolicy: SkydiveMemoryPolicy = .default
    ) -> any SpeechInputBackend {
        let rawPref = environment["SKYDIVE_STT_ENGINE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() ?? ""

        if rawPref == "apple" || rawPref == "speechanalyzer" {
            return AppleSpeechAnalyzerBackend()
        }
        if rawPref.hasPrefix("qwen3") {
            if let qwenCfg = Qwen3ASRConfiguration.fromEnvironment(environment) {
                return Qwen3ASRHybridBackend(configuration: qwenCfg)
            }
        }
        // Canonical default: Cohere Transcribe 2 Nano Pure-ANE + Aho-Corasick Ctx (B=4) + Silero VAD.
        if !rawPref.hasPrefix("whisper"),
           let cohereCfg = Cohere2NanoANEConfiguration.fromEnvironment(
               environment,
               defaultComputePreference: computePreference
           )
        {
            return Cohere2NanoANEBackend(configuration: cohereCfg)
        }
        if let whisperCfg = WhisperCoreMLANEConfiguration.fromEnvironment(
            environment,
            defaultComputePreference: computePreference,
            memoryPolicy: memoryPolicy
        ) {
            return WhisperCoreMLANEBackend(configuration: whisperCfg, memoryPolicy: memoryPolicy)
        }
        if let qwenCfg = Qwen3ASRConfiguration.fromEnvironment(environment) {
            return Qwen3ASRHybridBackend(configuration: qwenCfg)
        }
        return AppleSpeechAnalyzerBackend()
    }

    /// Returns Skydive's canonical ranked list of local offline-capable STT backends in priority order:
    /// - Slot 0: the currently active `SpeechInputBackend` (reusing `activeBackend` directly when provided
    ///   so pre-processing uses the exact current live model and its already-warm weights).
    /// - Following slots: the remaining ranked native local STT backends discovered from `environment`
    ///   (with `SKYDIVE_STT_ENGINE` cleared for runner-up discovery so an active engine override never hides
    ///   the second-best local model).
    public static func makeRankedOfflineBackends(
        activeBackend: (any SpeechInputBackend)? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        memoryPolicy: SkydiveMemoryPolicy = .default
    ) -> [any OfflineCapableSpeechInputBackend] {
        var ordered: [any OfflineCapableSpeechInputBackend] = []
        var seenIDs = Set<String>()

        func appendIfNew(_ candidate: any OfflineCapableSpeechInputBackend) {
            guard candidate.isOfflineTranscriptionAvailable else { return }
            if seenIDs.insert(candidate.offlineModelID).inserted {
                ordered.append(candidate)
            }
        }

        // 1. Current active backend first (reusing live instance when supplied).
        let current = activeBackend ?? makeDefault(environment: environment, memoryPolicy: memoryPolicy)
        if let offlineCurrent = current as? any OfflineCapableSpeechInputBackend {
            appendIfNew(offlineCurrent)
        }

        // 2. Discover remaining canonical local STT backends without letting SKYDIVE_STT_ENGINE hide runner-ups.
        var discoveryEnv = environment
        discoveryEnv.removeValue(forKey: "SKYDIVE_STT_ENGINE")

        if let cohereCfg = Cohere2NanoANEConfiguration.fromEnvironment(discoveryEnv) {
            appendIfNew(Cohere2NanoANEBackend(configuration: cohereCfg))
        }
        if let whisperCfg = WhisperCoreMLANEConfiguration.fromEnvironment(discoveryEnv, memoryPolicy: memoryPolicy) {
            appendIfNew(WhisperCoreMLANEBackend(configuration: whisperCfg, memoryPolicy: memoryPolicy))
        }
        if let qwenCfg = Qwen3ASRConfiguration.fromEnvironment(discoveryEnv) {
            appendIfNew(Qwen3ASRHybridBackend(configuration: qwenCfg))
        }

        // 3. Also discover any alternate staged Whisper CoreML ANE variant (e.g. Large v3 Full when Turbo is primary)
        //    only if no explicit SKYDIVE_WHISPER_ANE_DIR pinned a single directory.
        let hasExplicitWhisperDir = !(environment["SKYDIVE_WHISPER_ANE_DIR"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        if !hasExplicitWhisperDir {
            for variant in [WhisperCoreMLANEVariant.largeV3Turbo, WhisperCoreMLANEVariant.largeV3] {
                guard !seenIDs.contains(variant.rawValue) else { continue }
                var variantEnv = discoveryEnv
                variantEnv["SKYDIVE_STT_ENGINE"] = variant.rawValue
                if let cfg = WhisperCoreMLANEConfiguration.fromEnvironment(variantEnv, memoryPolicy: memoryPolicy),
                   cfg.variant == variant
                {
                    appendIfNew(WhisperCoreMLANEBackend(configuration: cfg, memoryPolicy: memoryPolicy))
                }
            }
        }

        return Array(ordered.prefix(memoryPolicy.maxCuratorEnsembleModels))
    }

    public static func checkDefaultStatus(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        computePreference: WhisperComputePreference = .pureANE,
        memoryPolicy: SkydiveMemoryPolicy = .default
    ) -> SpeechBackendStatus {
        let rawPref = environment["SKYDIVE_STT_ENGINE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() ?? ""

        if rawPref == "apple" || rawPref == "speechanalyzer" {
            return AppleSpeechAnalyzerBackend.checkStaticStatus()
        }
        if rawPref.hasPrefix("qwen3"),
           let qwenStatus = Qwen3ASRHybridBackend.checkStaticStatus(environment: environment)
        {
            return qwenStatus
        }
        if !rawPref.hasPrefix("whisper"),
           let cohereStatus = Cohere2NanoANEBackend.checkStaticStatus(
               environment: environment,
               defaultComputePreference: computePreference
           )
        {
            return cohereStatus
        }
        if let whisperStatus = WhisperCoreMLANEBackend.checkStaticStatus(
            environment: environment,
            defaultComputePreference: computePreference,
            memoryPolicy: memoryPolicy
        ) {
            return whisperStatus
        }
        if let qwenStatus = Qwen3ASRHybridBackend.checkStaticStatus(environment: environment) {
            return qwenStatus
        }
        return AppleSpeechAnalyzerBackend.checkStaticStatus()
    }
}

public enum SpeechInputError: Error, Sendable, LocalizedError {
    case permissionDenied(String)
    case recognizerUnavailable(String)
    case audioEngineFailed(String)

    public var errorDescription: String? {
        switch self {
        case .permissionDenied(let detail):
            return "Speech/Microphone permission denied: \(detail)"
        case .recognizerUnavailable(let detail):
            return "Speech recognizer unavailable: \(detail)"
        case .audioEngineFailed(let detail):
            return "Audio capture failed: \(detail)"
        }
    }
}

/// Helper to compute normalized RMS energy for lightweight fallback VAD when SpeechDetector is unavailable.
public enum AudioEnergyVAD {
    public static func rmsLevel(buffer: AVAudioPCMBuffer) -> Float {
        if let channelData = buffer.floatChannelData {
            let frameLength = Int(buffer.frameLength)
            guard frameLength > 0 else { return 0 }
            let samples = channelData[0]
            var sumSquares: Float = 0
            for i in 0..<frameLength {
                let s = samples[i]
                sumSquares += s * s
            }
            return sqrt(sumSquares / Float(frameLength))
        }
        if let int16Data = buffer.int16ChannelData {
            let frameLength = Int(buffer.frameLength)
            guard frameLength > 0 else { return 0 }
            let samples = int16Data[0]
            var sumSquares: Float = 0
            for i in 0..<frameLength {
                let s = Float(samples[i]) / 32768.0
                sumSquares += s * s
            }
            return sqrt(sumSquares / Float(frameLength))
        }
        return 0
    }
}

/// Canonical Apple Neural Engine (ANE) streaming speech input backend using macOS `SpeechAnalyzer`
/// (`SpeechTranscriber` + `SpeechDetector` VAD) paired with `VoiceProcessingAudioCapture`
/// (hardware AEC, `isVoiceProcessingAGCEnabled = false`, `channelMap = [0]`, `mlock` pre-flight).
/// Runs 100% on ANE (~45x RTFx, ~80 ms latency) with 0 MB GPU VRAM and 0% GPU contention.
public actor AppleSpeechAnalyzerBackend: SpeechInputBackend {
    public nonisolated let backendName = "Apple SpeechAnalyzer (ANE · 0% GPU)"

    private var voiceCapture: VoiceProcessingAudioCapture?
    private var reusableCapture: VoiceProcessingAudioCapture?
    private var analyzer: SpeechAnalyzer?
    private var inputContinuation: AsyncStream<AnalyzerInput>.Continuation?
    private var analysisTasks: [Task<Void, Never>] = []

    // Cached pre-warmed SpeechAnalyzer metadata so hotkey start opens the mic immediately
    private var cachedLocale: Locale?
    private var cachedTargetFormat: AVAudioFormat?

    // Legacy on-device SFSpeechRecognizer fallback state
    private var legacyRequest: SFSpeechAudioBufferRecognitionRequest?
    private var legacyTask: SFSpeechRecognitionTask?
    private var lastPartialText: String = ""
    private var lastSpeechActive: Bool = false
    private var activeCaptureMode: SpeechCaptureMode = .continuousVAD
    private var activeRequireEchoCancellation: Bool = false
    private var activeEventHandler: (@Sendable (SpeechInputEvent) -> Void)?
    private var sessionEpoch: UInt64 = 0
    private let captureBuffer = LosslessAudioCaptureRingBuffer(maxDurationSeconds: 60.0, maxQueuedUtterances: 8)
    private var perfMetricsQueue: [STTUtterancePerfSnapshot] = []
    private let speechAuthorizationStatus: @Sendable () -> SFSpeechRecognizerAuthorizationStatus

    public init(
        speechAuthorizationStatus: @escaping @Sendable () -> SFSpeechRecognizerAuthorizationStatus = {
            SFSpeechRecognizer.authorizationStatus()
        }
    ) {
        self.speechAuthorizationStatus = speechAuthorizationStatus
    }

    public func prewarm() async {
        let capture = reusableCapture ?? VoiceProcessingAudioCapture()
        reusableCapture = capture

        var fmt = VoiceProcessingAudioCapture.targetFormat
        if SpeechTranscriber.isAvailable {
            if cachedLocale == nil {
                cachedLocale = await Self.resolveBestLocale()
            }
            if cachedTargetFormat == nil, let locale = cachedLocale {
                let probeTranscriber = SpeechTranscriber(locale: locale, preset: .progressiveTranscription)
                cachedTargetFormat = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [probeTranscriber])
                    ?? VoiceProcessingAudioCapture.targetFormat
            }
            if let cached = cachedTargetFormat {
                fmt = cached
            }
        }
        let targetFormat = fmt
        await Task.detached(priority: .utility) {
            capture.prewarm(outputFormat: targetFormat)
        }.value
    }

    public func refreshAudioStandby() async {
        let capture = reusableCapture ?? VoiceProcessingAudioCapture()
        reusableCapture = capture
        let targetFormat = cachedTargetFormat ?? VoiceProcessingAudioCapture.targetFormat
        await Task.detached(priority: .utility) {
            capture.refreshStandbyCapture(outputFormat: targetFormat)
        }.value
    }

    public func discardBufferedVoice() async {
        sessionEpoch &+= 1
        lastPartialText = ""
        let hadActiveMic = (voiceCapture != nil)
        if lastSpeechActive {
            lastSpeechActive = false
            activeEventHandler?(.vadSpeechDetected(false))
        }

        // Discard in-flight audio & recognizer state WITHOUT finalizing or emitting pending partials.
        voiceCapture?.stop()
        voiceCapture = nil
        inputContinuation?.finish()
        inputContinuation = nil
        analyzer = nil
        legacyRequest?.endAudio()
        legacyRequest = nil
        legacyTask?.cancel()
        legacyTask = nil
        for task in analysisTasks {
            task.cancel()
        }
        analysisTasks.removeAll()
        captureBuffer.reset()
        perfMetricsQueue.removeAll()

        guard hadActiveMic, let handler = activeEventHandler else { return }
        if SpeechTranscriber.isAvailable {
            do {
                try await startWithSpeechAnalyzer(onEvent: handler)
                return
            } catch {
                handler(.error("SpeechAnalyzer voice-reset fallback: \(error.localizedDescription)"))
            }
        }
        try? startWithLegacyOnDeviceRecognizer(onEvent: handler)
    }

    public func resetTranscriptionForFocusChange() async {
        await discardBufferedVoice()
    }

    public func lastCapturedWAVData() async -> Data? {
        captureBuffer.latestCapturedWAVData()
    }

    public func consumeCapturedWAVData() async -> Data? {
        captureBuffer.consumeNextUtteranceWAV()
    }

    public func lastCapturedAudio() async -> CapturedUtteranceAudio? {
        captureBuffer.latestCapturedAudio()
    }

    public func consumeCapturedAudio() async -> CapturedUtteranceAudio? {
        captureBuffer.consumeNextUtteranceAudio()
    }

    public func consumeLastUtterancePerfMetrics() async -> STTUtterancePerfSnapshot? {
        guard !perfMetricsQueue.isEmpty else { return nil }
        return perfMetricsQueue.removeFirst()
    }

    private func enqueuePerfSnapshot(_ snapshot: STTUtterancePerfSnapshot) {
        perfMetricsQueue.append(snapshot)
        if perfMetricsQueue.count > 16 {
            perfMetricsQueue.removeFirst(perfMetricsQueue.count - 16)
        }
    }

    /// Resolves a guaranteed supported macOS `SpeechTranscriber` locale from `Locale.current`
    /// (e.g. `en_DE` -> `en_US` or `supportedLocale(equivalentTo:)`), respecting `SKYDIVE_STT_LOCALE`.
    public static func resolveBestLocale(
        preferredLocale: Locale = Locale.current,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) async -> Locale {
        if let explicit = environment["SKYDIVE_STT_LOCALE"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !explicit.isEmpty
        {
            let candidate = Locale(identifier: explicit)
            if let supported = await SpeechTranscriber.supportedLocale(equivalentTo: candidate) {
                return supported
            }
        }

        let installed = await SpeechTranscriber.installedLocales
        if preferredLocale.language.languageCode?.identifier == "en" {
            let enUS = Locale(identifier: "en_US")
            if installed.contains(where: { $0.identifier == "en_US" || $0.identifier == "en-US" }) {
                return enUS
            }
        }
        if let equivalent = await SpeechTranscriber.supportedLocale(equivalentTo: preferredLocale) {
            return equivalent
        }
        return Locale(identifier: "en_US")
    }

    public static func checkStaticStatus() -> SpeechBackendStatus {
        let analyzerReady = SpeechTranscriber.isAvailable
        let legacyReady = SFSpeechRecognizer(locale: Locale(identifier: "en_US"))?.isAvailable ?? false
        return SpeechBackendStatus(
            name: "Apple SpeechAnalyzer (ANE · 0% GPU)",
            isAvailable: analyzerReady || legacyReady,
            isLocal: true,
            detail: analyzerReady
                ? "SpeechTranscriber active on Apple Neural Engine (0 MB GPU VRAM, ~45x RTFx)"
                : (legacyReady ? "SFSpeechRecognizer on-device fallback available" : "Unavailable in current environment")
        )
    }

    public func startListening(
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        try await startListening(
            captureMode: .continuousVAD,
            requireEchoCancellation: false,
            onEvent: onEvent
        )
    }

    public func startListening(
        captureMode: SpeechCaptureMode,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        try await startListening(
            captureMode: captureMode,
            requireEchoCancellation: false,
            onEvent: onEvent
        )
    }

    public func startListening(
        captureMode: SpeechCaptureMode,
        requireEchoCancellation: Bool,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        if voiceCapture != nil || analyzer != nil || legacyTask != nil || activeEventHandler != nil {
            await stopListening()
        }
        sessionEpoch &+= 1
        activeCaptureMode = captureMode
        activeRequireEchoCancellation = requireEchoCancellation
        activeEventHandler = onEvent
        lastPartialText = ""
        lastSpeechActive = false
        captureBuffer.reset()
        perfMetricsQueue.removeAll()

        guard speechAuthorizationStatus() == .authorized else {
            throw SpeechInputError.permissionDenied(
                "Grant Speech Recognition permission in the Skydive menu bar before dictating."
            )
        }

        if SpeechTranscriber.isAvailable {
            do {
                try await startWithSpeechAnalyzer(onEvent: onEvent)
                return
            } catch {
                // Fall back seamlessly to on-device SFSpeechRecognizer if SpeechAnalyzer assets are unavailable.
                onEvent(.error("SpeechAnalyzer fallback: \(error.localizedDescription)"))
            }
        }

        try startWithLegacyOnDeviceRecognizer(onEvent: onEvent)
    }

    public func stopListening() async {
        await stopListening(discardPending: false)
    }

    public func stopListening(discardPending: Bool) async {
        if discardPending {
            sessionEpoch &+= 1
            activeEventHandler = nil
            lastPartialText = ""
            lastSpeechActive = false

            voiceCapture?.stop()
            voiceCapture = nil

            inputContinuation?.finish()
            inputContinuation = nil
            analyzer = nil

            legacyRequest?.endAudio()
            legacyRequest = nil
            legacyTask?.cancel()
            legacyTask = nil

            for task in analysisTasks {
                task.cancel()
            }
            analysisTasks.removeAll()
            _ = captureBuffer.snapshotLiveMonoFloatSamples(clearLiveBuffer: true)
            return
        }

        let handler = activeEventHandler

        voiceCapture?.stop()
        voiceCapture = nil

        inputContinuation?.finish()
        inputContinuation = nil

        if let currentAnalyzer = analyzer {
            try? await currentAnalyzer.finalizeAndFinishThroughEndOfInput()
        }
        analyzer = nil

        // Allow transcribeTask a brief turn to deliver any final result produced by
        // finalizeAndFinishThroughEndOfInput() before deciding whether a partial remains un-finalized.
        await Task.yield()

        legacyRequest?.endAudio()
        legacyRequest = nil
        legacyTask?.cancel()
        legacyTask = nil

        for task in analysisTasks {
            task.cancel()
        }
        analysisTasks.removeAll()

        let diagnostics = voiceCapture?.currentCaptureDiagnostics()
            ?? reusableCapture?.currentCaptureDiagnostics()
            ?? CapturedAudioDiagnostics()
        let trailingAudio = captureBuffer.snapshotCurrentUtteranceAudio(diagnostics: diagnostics, clearLiveBuffer: true)
        let trailingWAV = trailingAudio?.utteranceWAV

        let pendingPartial = lastPartialText.trimmingCharacters(in: .whitespacesAndNewlines)
        if !pendingPartial.isEmpty {
            lastPartialText = ""
            handler?(.finalTranscript(pendingPartial))
        } else if let trailingWAV,
                  let samples = WhisperMelSpectrogramExtractor.decodePCM16WAVToMono16k(trailingWAV),
                  AudioSignalProcessor.hasSustainedSpeech(samples)
        {
            handler?(.missedSpeechAudio(trailingWAV))
        }
        sessionEpoch &+= 1
        activeEventHandler = nil
    }

    private func startWithSpeechAnalyzer(
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) async throws {
        let locale: Locale
        if let cached = cachedLocale {
            locale = cached
        } else {
            locale = await Self.resolveBestLocale()
            cachedLocale = locale
        }

        let transcriber = SpeechTranscriber(locale: locale, preset: .progressiveTranscription)
        let detector = SpeechDetector(
            detectionOptions: SpeechDetector.DetectionOptions(sensitivityLevel: .medium),
            reportResults: true
        )

        let targetFormat: AVAudioFormat
        if let cached = cachedTargetFormat {
            targetFormat = cached
        } else {
            targetFormat = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber])
                ?? VoiceProcessingAudioCapture.targetFormat
            cachedTargetFormat = targetFormat
        }

        // Start microphone capture FIRST into an unbounded FIFO AsyncStream so ZERO leading words
        // are clipped while SpeechAnalyzer prepares its ANE session in parallel.
        let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
        self.inputContinuation = continuation

        let epoch = self.sessionEpoch
        let capture = reusableCapture ?? VoiceProcessingAudioCapture()
        reusableCapture = capture
        let ringBuffer = self.captureBuffer
        try capture.startBuffers(
            outputFormat: targetFormat,
            requireEchoCancellation: activeRequireEchoCancellation,
            onRawMicSamples: { samples, sr, hostNs in
                ringBuffer.appendRawMicFloats(samples, sampleRate: sr, hostTimeNs: hostNs)
            },
            onSystemOutputSamples: { samples, hostNs in
                ringBuffer.appendSystemOutputFloats(samples, hostTimeNs: hostNs)
            },
            onCaptureError: { [weak self] message in
                Task { [weak self] in
                    await self?.handleLegacyErrorIfCurrentEpoch(epoch, message: message, onEvent: onEvent)
                }
            }
        ) { buffer in
            // Synchronously capture bit-exact samples in strict CoreAudio callback FIFO order
            // right alongside SpeechAnalyzer ingestion — zero unstructured Task reordering.
            ringBuffer.append(buffer: buffer)
            continuation.yield(AnalyzerInput(buffer: buffer))
        }
        self.voiceCapture = capture

        let speechAnalyzer = SpeechAnalyzer(modules: [transcriber, detector])
        self.analyzer = speechAnalyzer

        do {
            try await speechAnalyzer.prepareToAnalyze(in: targetFormat)
            try await speechAnalyzer.start(inputSequence: stream)
        } catch {
            capture.stop()
            self.voiceCapture = nil
            continuation.finish()
            self.inputContinuation = nil
            self.analyzer = nil
            throw error
        }

        let vadTask = Task {
            do {
                for try await result in detector.results {
                    guard self.sessionEpoch == epoch else { break }
                    self.handleVADUpdate(result.speechDetected, onEvent: onEvent)
                }
            } catch {
                // Stream ended on stopListening or focus reset
            }
        }

        let captureMode = self.activeCaptureMode
        let transcribeTask = Task {
            do {
                for try await result in transcriber.results {
                    guard self.sessionEpoch == epoch else { break }
                    let plainText = String(result.text.characters)
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !plainText.isEmpty else { continue }
                    if captureMode == .continuousVAD && result.isFinal {
                        self.clearPartial()
                        self.snapshotRecordedWAV()
                        let snap = STTUtterancePerfSnapshot(
                            engine: "apple_speechanalyzer",
                            variant: "speech_transcriber",
                            computeMode: "ane",
                            vadMode: "apple_speech_detector",
                            completionReason: "final",
                            emittedAtUptimeSeconds: CFAbsoluteTimeGetCurrent()
                        )
                        SkydivePerformanceLogger.shared.recordSTTUtterance(snap)
                        self.enqueuePerfSnapshot(snap)
                        SkydiveRuntimeLogger.shared.info("stt.apple", "final=\"\(plainText)\"")
                        onEvent(.finalTranscript(plainText))
                    } else {
                        self.recordPartial(plainText)
                        onEvent(.partialTranscript(plainText))
                    }
                }
            } catch {
                // Stream ended on stopListening or focus reset
            }
        }

        analysisTasks = [vadTask, transcribeTask]
    }

    private func startWithLegacyOnDeviceRecognizer(
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) throws {
        let epoch = self.sessionEpoch
        let locale = SFSpeechRecognizer(locale: Locale.current)?.isAvailable == true
            ? Locale.current
            : Locale(identifier: "en_US")
        guard let recognizer = SFSpeechRecognizer(locale: locale), recognizer.isAvailable else {
            throw SpeechInputError.recognizerUnavailable("SFSpeechRecognizer is unavailable for locale \(locale.identifier).")
        }

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        if recognizer.supportsOnDeviceRecognition {
            request.requiresOnDeviceRecognition = true
        }

        let capture = reusableCapture ?? VoiceProcessingAudioCapture()
        reusableCapture = capture
        let ringBuffer = self.captureBuffer
        try capture.startBuffers(
            outputFormat: VoiceProcessingAudioCapture.targetFormat,
            requireEchoCancellation: activeRequireEchoCancellation,
            onRawMicSamples: { samples, sr, hostNs in
                ringBuffer.appendRawMicFloats(samples, sampleRate: sr, hostTimeNs: hostNs)
            },
            onSystemOutputSamples: { samples, hostNs in
                ringBuffer.appendSystemOutputFloats(samples, hostTimeNs: hostNs)
            },
            onCaptureError: { [weak self] message in
                Task { [weak self] in
                    await self?.handleLegacyErrorIfCurrentEpoch(epoch, message: message, onEvent: onEvent)
                }
            }
        ) { [weak self] buffer in
            ringBuffer.append(buffer: buffer)
            request.append(buffer)
            let rms = AudioEnergyVAD.rmsLevel(buffer: buffer)
            let speaking = rms > 0.008
            Task { [weak self] in
                await self?.handleVADUpdateIfCurrentEpoch(epoch, speaking, onEvent: onEvent)
            }
        }

        let task = recognizer.recognitionTask(with: request) { [weak self] result, error in
            if let result {
                let text = result.bestTranscription.formattedString
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                let isFinal = result.isFinal
                Task { [weak self] in
                    await self?.handleLegacyResultIfCurrentEpoch(
                        epoch,
                        text: text,
                        isFinal: isFinal,
                        onEvent: onEvent
                    )
                }
            }
            if let error {
                let msg = error.localizedDescription
                Task { [weak self] in
                    await self?.handleLegacyErrorIfCurrentEpoch(epoch, message: msg, onEvent: onEvent)
                }
            }
        }

        self.voiceCapture = capture
        self.legacyRequest = request
        self.legacyTask = task
    }

    private func handleVADUpdateIfCurrentEpoch(
        _ epoch: UInt64,
        _ speechDetected: Bool,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) {
        guard sessionEpoch == epoch else { return }
        handleVADUpdate(speechDetected, onEvent: onEvent)
    }

    private func handleLegacyResultIfCurrentEpoch(
        _ epoch: UInt64,
        text: String,
        isFinal: Bool,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) {
        guard sessionEpoch == epoch else { return }
        if isFinal {
            captureBuffer.snapshotCurrentUtteranceWAV(clearLiveBuffer: true)
            clearPartial()
            if !text.isEmpty {
                onEvent(.finalTranscript(text))
            }
        } else if !text.isEmpty {
            recordPartial(text)
            onEvent(.partialTranscript(text))
        }
    }

    private func handleLegacyErrorIfCurrentEpoch(
        _ epoch: UInt64,
        message: String,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) {
        guard sessionEpoch == epoch else { return }
        onEvent(.error(message))
    }

    private func snapshotRecordedWAV() {
        let diag = voiceCapture?.currentCaptureDiagnostics()
            ?? reusableCapture?.currentCaptureDiagnostics()
            ?? CapturedAudioDiagnostics()
        captureBuffer.snapshotCurrentUtteranceAudio(diagnostics: diag, clearLiveBuffer: true)
    }

    private func recordPartial(_ text: String) {
        lastPartialText = text
    }

    private func clearPartial() {
        lastPartialText = ""
    }

    private func handleVADUpdate(
        _ speechDetected: Bool,
        onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
    ) {
        if speechDetected != lastSpeechActive {
            lastSpeechActive = speechDetected
            onEvent(.vadSpeechDetected(speechDetected))
        }
    }
}
