@preconcurrency import CoreAudio
import Darwin
import Foundation

/// Diagnostics recorded alongside every captured utterance so flagged interactions explain
/// which audio processing mode ran, which output device was playing, and whether
/// synchronized speaker audio was captured & aligned.
public struct CapturedAudioDiagnostics: Codable, Sendable, Equatable {
    public let audioProcessingMode: String?
    public let outputDeviceName: String?
    public let outputTransport: String?
    public let systemOutputPeakDBFS: Double?
    public let systemOutputAlignmentOffsetMs: Double?
    public let systemAudioCaptured: Bool

    public init(
        audioProcessingMode: String? = "raw",
        outputDeviceName: String? = nil,
        outputTransport: String? = nil,
        systemOutputPeakDBFS: Double? = nil,
        systemOutputAlignmentOffsetMs: Double? = nil,
        systemAudioCaptured: Bool = false
    ) {
        self.audioProcessingMode = audioProcessingMode
        self.outputDeviceName = outputDeviceName
        self.outputTransport = outputTransport
        self.systemOutputPeakDBFS = systemOutputPeakDBFS
        self.systemOutputAlignmentOffsetMs = systemOutputAlignmentOffsetMs
        self.systemAudioCaptured = systemAudioCaptured
    }

    public func withSystemOutputMetadata(
        peakDBFS: Double?,
        alignmentOffsetMs: Double?,
        captured: Bool
    ) -> CapturedAudioDiagnostics {
        CapturedAudioDiagnostics(
            audioProcessingMode: audioProcessingMode,
            outputDeviceName: outputDeviceName,
            outputTransport: outputTransport,
            systemOutputPeakDBFS: peakDBFS,
            systemOutputAlignmentOffsetMs: alignmentOffsetMs,
            systemAudioCaptured: captured
        )
    }
}

/// Complete multi-track audio payload captured for a single utterance.
/// - `utteranceWAV`: Exact audio fed into STT.
/// - `rawMicWAV`: Optional pre-processed mic audio when an active audio processor modified `utteranceWAV`.
/// - `systemOutputWAV`: Optional host-clock-aligned macOS speaker output (only when audible > -60 dBFS).
public struct CapturedUtteranceAudio: Sendable, Equatable {
    public let utteranceWAV: Data
    public let rawMicWAV: Data?
    public let systemOutputWAV: Data?
    public let diagnostics: CapturedAudioDiagnostics

    public init(
        utteranceWAV: Data,
        rawMicWAV: Data? = nil,
        systemOutputWAV: Data? = nil,
        diagnostics: CapturedAudioDiagnostics = CapturedAudioDiagnostics()
    ) {
        self.utteranceWAV = utteranceWAV
        self.rawMicWAV = rawMicWAV
        self.systemOutputWAV = systemOutputWAV
        self.diagnostics = diagnostics
    }
}

/// Persisted preference controlling whether Skydive captures synchronized macOS speaker audio
/// (via `CATapDescription` Process Tap) while recording so flagged turns retain the original
/// playback reference for offline AEC3 / music-isolation benchmarking.
public enum SystemAudioFlaggingPreference {
    public static let userDefaultsKey = "skydive.audio.captureSystemAudioForFlagging"
    public static let environmentKey = "SKYDIVE_CAPTURE_SYSTEM_AUDIO_FOR_FLAGGING"

    public static func isEnabled(
        from defaults: UserDefaults = SkydivePreferences.sharedStore(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        if let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           !raw.isEmpty
        {
            if ["0", "false", "no", "off"].contains(raw) { return false }
            if ["1", "true", "yes", "on"].contains(raw) { return true }
        }
        if defaults.object(forKey: userDefaultsKey) != nil {
            return defaults.bool(forKey: userDefaultsKey)
        }
        return true
    }

    public static func persist(
        _ enabled: Bool,
        to defaults: UserDefaults = SkydivePreferences.sharedStore()
    ) {
        defaults.set(enabled, forKey: userDefaultsKey)
    }
}

/// Host clock conversion utility (`mach_absolute_time` ticks -> nanoseconds).
public enum AudioHostClock {
    private static let timebase: mach_timebase_info_data_t = {
        var info = mach_timebase_info_data_t()
        mach_timebase_info(&info)
        if info.denom == 0 {
            info.numer = 1
            info.denom = 1
        }
        return info
    }()

    public static func nowNanoseconds() -> UInt64 {
        nanoseconds(fromHostTicks: mach_absolute_time())
    }

    public static func nanoseconds(fromHostTicks hostTicks: UInt64) -> UInt64 {
        guard hostTicks > 0 else { return nowNanoseconds() }
        let num = UInt64(timebase.numer)
        let den = UInt64(timebase.denom)
        if num == den { return hostTicks }
        let (prod, overflow) = hostTicks.multipliedReportingOverflow(by: num)
        if !overflow {
            return prod / den
        }
        return UInt64((Double(hostTicks) * Double(num) / Double(den)).rounded())
    }
}

/// Pure, deterministic timeline aligner between mic capture and system speaker output.
///
/// Sample `0` of the returned aligned array corresponds to the exact same wall-clock instant
/// as sample `0` of `micSamples` (zero-padding leading samples if the tap started after the mic,
/// or slicing leading samples if the tap started before the mic).
public enum TimestampedAudioTimelineAligner {
    public struct AlignmentResult: Sendable, Equatable {
        public let alignedSystemSamples: [Float]?
        public let peakDBFS: Double?
        public let alignmentOffsetMs: Double?
    }

    public static let defaultSilencePeakThresholdDBFS: Double = -60.0
    public static let maxClampOffsetMs: Double = 5000.0

    public static func computePeakDBFS(_ samples: [Float]) -> Double? {
        guard !samples.isEmpty else { return nil }
        var maxAbs: Float = 0.0
        for s in samples {
            guard s.isFinite else { continue }
            let a = abs(s)
            if a > maxAbs { maxAbs = a }
        }
        if maxAbs <= 1e-7 {
            return -140.0
        }
        return 20.0 * log10(Double(maxAbs))
    }

    public static func alignSystemOutput(
        micSampleCount: Int,
        micStartHostTimeNs: UInt64?,
        systemSamples: [Float],
        systemStartHostTimeNs: UInt64?,
        sampleRate: Double = 16_000.0,
        silencePeakThresholdDBFS: Double = defaultSilencePeakThresholdDBFS
    ) -> AlignmentResult {
        guard !systemSamples.isEmpty else {
            return AlignmentResult(alignedSystemSamples: nil, peakDBFS: nil, alignmentOffsetMs: nil)
        }
        let peakDBFS = computePeakDBFS(systemSamples)
        guard let peak = peakDBFS, peak >= silencePeakThresholdDBFS else {
            return AlignmentResult(alignedSystemSamples: nil, peakDBFS: peakDBFS, alignmentOffsetMs: nil)
        }
        guard micSampleCount > 0, sampleRate.isFinite, sampleRate > 0 else {
            return AlignmentResult(alignedSystemSamples: nil, peakDBFS: peakDBFS, alignmentOffsetMs: nil)
        }

        // Raw offset = sysStart - micStart (positive means system tap started AFTER mic).
        let rawOffsetMs: Double
        if let micNs = micStartHostTimeNs, let sysNs = systemStartHostTimeNs {
            let diffNs: Double
            if sysNs >= micNs {
                diffNs = Double(sysNs - micNs)
            } else {
                diffNs = -Double(micNs - sysNs)
            }
            let ms = diffNs / 1_000_000.0
            rawOffsetMs = max(-maxClampOffsetMs, min(maxClampOffsetMs, ms))
        } else {
            rawOffsetMs = 0.0
        }

        let offsetSamples = Int((rawOffsetMs / 1000.0 * sampleRate).rounded())
        var aligned = [Float](repeating: 0.0, count: micSampleCount)

        if offsetSamples >= 0 {
            // System tap started after mic: leave leading zeros [0..<offsetSamples], then copy.
            let dstStart = offsetSamples
            if dstStart < micSampleCount {
                let copyCount = min(systemSamples.count, micSampleCount - dstStart)
                for i in 0..<copyCount {
                    let s = systemSamples[i]
                    aligned[dstStart + i] = s.isFinite ? max(-1.0, min(1.0, s)) : 0.0
                }
            }
        } else {
            // System tap started before mic: skip leading |offsetSamples| from systemSamples.
            let srcStart = -offsetSamples
            if srcStart < systemSamples.count {
                let copyCount = min(systemSamples.count - srcStart, micSampleCount)
                for i in 0..<copyCount {
                    let s = systemSamples[srcStart + i]
                    aligned[i] = s.isFinite ? max(-1.0, min(1.0, s)) : 0.0
                }
            }
        }

        return AlignmentResult(
            alignedSystemSamples: aligned,
            peakDBFS: peak,
            alignmentOffsetMs: rawOffsetMs
        )
    }
}

/// Canonical abstraction for capturing macOS system speaker output during active dictation.
public protocol SystemAudioCapturing: Sendable {
    func start(onMono16kChunk: @escaping @Sendable ([Float], UInt64) -> Void) throws
    func stop()
}

/// Core Audio Process Tap (`CATapDescription` + private aggregate device) capturing a mono
/// 16 kHz reference stream of all macOS speaker output without muting or ducking playback.
///
/// Always started lazily/asynchronously AFTER the mic is open and torn down immediately on stop.
/// Fails cleanly (throwing `SpeechInputError`) if macOS System Audio Recording permission is denied
/// or running in a headless environment, so dictation is never blocked.
public final class CoreAudioSystemAudioTap: SystemAudioCapturing, @unchecked Sendable {
    private let lock = NSLock()
    private let ioQueue = DispatchQueue(label: "com.skydive.audio.system-tap", qos: .utility)

    private var tapID: AudioObjectID = kAudioObjectUnknown
    private var aggregateDeviceID: AudioObjectID = kAudioObjectUnknown
    private var ioProcID: AudioDeviceIOProcID?
    private var isStarted: Bool = false

    public init() {}

    deinit {
        stop()
    }

    public func start(onMono16kChunk: @escaping @Sendable ([Float], UInt64) -> Void) throws {
        guard #available(macOS 14.2, *) else {
            throw SpeechInputError.audioEngineFailed("CoreAudio Process Tap requires macOS 14.2+.")
        }

        lock.lock()
        defer { lock.unlock() }
        stopLocked()

        let tapDescription = CATapDescription(monoGlobalTapButExcludeProcesses: [])
        tapDescription.name = "Skydive System Audio Reference Tap"
        tapDescription.isPrivate = true
        tapDescription.muteBehavior = .unmuted

        var createdTapID: AudioObjectID = kAudioObjectUnknown
        let tapStatus = AudioHardwareCreateProcessTap(tapDescription, &createdTapID)
        guard tapStatus == noErr, createdTapID != kAudioObjectUnknown else {
            throw SpeechInputError.audioEngineFailed("AudioHardwareCreateProcessTap failed (OSStatus=\(tapStatus)).")
        }
        tapID = createdTapID

        let aggUID = "com.skydive.system-tap.\(UUID().uuidString)"
        let tapUID = tapDescription.uuid.uuidString
        let aggDescription: [String: Any] = [
            kAudioAggregateDeviceNameKey: "Skydive System Tap Aggregate",
            kAudioAggregateDeviceUIDKey: aggUID,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceIsStackedKey: false,
            kAudioAggregateDeviceTapAutoStartKey: true,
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
            stopLocked()
            throw SpeechInputError.audioEngineFailed("AudioHardwareCreateAggregateDevice failed (OSStatus=\(aggStatus)).")
        }
        aggregateDeviceID = createdAggID

        // Query tap output format (fallback to 48 kHz mono Float32 if property lookup returns error).
        let streamFormat = Self.queryTapFormat(tapID: createdTapID, aggregateDeviceID: createdAggID)
        let sourceSampleRate = (streamFormat.mSampleRate.isFinite && streamFormat.mSampleRate > 0)
            ? streamFormat.mSampleRate
            : 48_000.0
        let isFloat = (streamFormat.mFormatFlags & kAudioFormatFlagIsFloat) != 0
        let isNonInterleaved = (streamFormat.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0
        let bitsPerChannel = streamFormat.mBitsPerChannel

        var createdIOProcID: AudioDeviceIOProcID?
        let ioStatus = AudioDeviceCreateIOProcIDWithBlock(&createdIOProcID, createdAggID, ioQueue) { _, inInputData, inInputTime, _, _ in
            let mono = Self.extractMonoFloatSamples(
                from: inInputData,
                isFloat: isFloat,
                isNonInterleaved: isNonInterleaved,
                bitsPerChannel: bitsPerChannel
            )
            guard !mono.isEmpty else { return }
            let mono16k = SileroCoreMLSpeechScorer.resampleTo16kHz(mono, from: sourceSampleRate)
            guard !mono16k.isEmpty else { return }
            let hostTimeNs = AudioHostClock.nanoseconds(fromHostTicks: inInputTime.pointee.mHostTime)
            onMono16kChunk(mono16k, hostTimeNs)
        }
        guard ioStatus == noErr, let procID = createdIOProcID else {
            stopLocked()
            throw SpeechInputError.audioEngineFailed("AudioDeviceCreateIOProcIDWithBlock failed (OSStatus=\(ioStatus)).")
        }
        ioProcID = procID

        let startStatus = AudioDeviceStart(createdAggID, procID)
        guard startStatus == noErr else {
            stopLocked()
            throw SpeechInputError.audioEngineFailed("AudioDeviceStart(system tap) failed (OSStatus=\(startStatus)).")
        }
        isStarted = true
    }

    public func stop() {
        lock.lock()
        defer { lock.unlock() }
        stopLocked()
    }

    /// Explicit, user-initiated CoreAudio Process Tap probe that triggers macOS's
    /// `NSAudioCaptureUsageDescription` prompt when permission has not yet been decided.
    /// Never called automatically during idle startup, polling, or normal dictation.
    public static func requestPermissionProbe(
        holdDurationNanoseconds: UInt64 = 350_000_000
    ) async -> Result<Void, Error> {
        let tap = CoreAudioSystemAudioTap()
        let startResult: Result<Void, Error> = await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    try tap.start { _, _ in }
                    continuation.resume(returning: .success(()))
                } catch {
                    continuation.resume(returning: .failure(error))
                }
            }
        }
        switch startResult {
        case .success:
            if holdDurationNanoseconds > 0 {
                try? await Task.sleep(nanoseconds: holdDurationNanoseconds)
            }
            tap.stop()
            return .success(())
        case .failure(let error):
            tap.stop()
            return .failure(error)
        }
    }

    private func stopLocked() {
        if let procID = ioProcID, aggregateDeviceID != kAudioObjectUnknown {
            if isStarted {
                _ = AudioDeviceStop(aggregateDeviceID, procID)
                isStarted = false
            }
            _ = AudioDeviceDestroyIOProcID(aggregateDeviceID, procID)
            ioProcID = nil
        } else {
            isStarted = false
            ioProcID = nil
        }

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

    private static func queryTapFormat(
        tapID: AudioObjectID,
        aggregateDeviceID: AudioObjectID
    ) -> AudioStreamBasicDescription {
        var asbd = AudioStreamBasicDescription()
        var size = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)

        var tapAddr = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyFormat,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        if AudioObjectHasProperty(tapID, &tapAddr),
           AudioObjectGetPropertyData(tapID, &tapAddr, 0, nil, &size, &asbd) == noErr,
           asbd.mSampleRate > 0
        {
            return asbd
        }

        var devAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreamFormat,
            mScope: kAudioDevicePropertyScopeInput,
            mElement: kAudioObjectPropertyElementMain
        )
        size = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        if AudioObjectHasProperty(aggregateDeviceID, &devAddr),
           AudioObjectGetPropertyData(aggregateDeviceID, &devAddr, 0, nil, &size, &asbd) == noErr,
           asbd.mSampleRate > 0
        {
            return asbd
        }

        return AudioStreamBasicDescription(
            mSampleRate: 48_000.0,
            mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
            mBytesPerPacket: 4,
            mFramesPerPacket: 1,
            mBytesPerFrame: 4,
            mChannelsPerFrame: 1,
            mBitsPerChannel: 32,
            mReserved: 0
        )
    }

    private static func extractMonoFloatSamples(
        from bufferListPtr: UnsafePointer<AudioBufferList>,
        isFloat: Bool,
        isNonInterleaved: Bool,
        bitsPerChannel: UInt32
    ) -> [Float] {
        let buffers = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: bufferListPtr))
        guard !buffers.isEmpty else { return [] }

        if isFloat && bitsPerChannel == 32 {
            if isNonInterleaved {
                let first = buffers[0]
                guard let firstData = first.mData else { return [] }
                let frameCount = Int(first.mDataByteSize) / MemoryLayout<Float>.size
                guard frameCount > 0 else { return [] }
                if buffers.count == 1 {
                    let ptr = firstData.assumingMemoryBound(to: Float.self)
                    return Array(UnsafeBufferPointer(start: ptr, count: frameCount))
                }
                var mono = [Float](repeating: 0.0, count: frameCount)
                let invCh = 1.0 / Float(buffers.count)
                for b in 0..<buffers.count {
                    guard let data = buffers[b].mData else { continue }
                    let chFrames = min(frameCount, Int(buffers[b].mDataByteSize) / MemoryLayout<Float>.size)
                    let ptr = data.assumingMemoryBound(to: Float.self)
                    for i in 0..<chFrames {
                        mono[i] += ptr[i] * invCh
                    }
                }
                return mono
            } else {
                let buf = buffers[0]
                guard let data = buf.mData else { return [] }
                let ch = max(1, Int(buf.mNumberChannels))
                let totalFloats = Int(buf.mDataByteSize) / MemoryLayout<Float>.size
                let frameCount = totalFloats / ch
                guard frameCount > 0 else { return [] }
                let ptr = data.assumingMemoryBound(to: Float.self)
                if ch == 1 {
                    return Array(UnsafeBufferPointer(start: ptr, count: frameCount))
                }
                var mono = [Float](repeating: 0.0, count: frameCount)
                let invCh = 1.0 / Float(ch)
                for i in 0..<frameCount {
                    var sum: Float = 0.0
                    let base = i * ch
                    for c in 0..<ch {
                        sum += ptr[base + c]
                    }
                    mono[i] = sum * invCh
                }
                return mono
            }
        }

        if !isFloat && bitsPerChannel == 16 {
            let buf = buffers[0]
            guard let data = buf.mData else { return [] }
            let ch = max(1, Int(buf.mNumberChannels))
            let totalSamples = Int(buf.mDataByteSize) / MemoryLayout<Int16>.size
            let frameCount = totalSamples / ch
            guard frameCount > 0 else { return [] }
            let ptr = data.assumingMemoryBound(to: Int16.self)
            var mono = [Float](repeating: 0.0, count: frameCount)
            let scale = 1.0 / (32768.0 * Float(ch))
            for i in 0..<frameCount {
                var sum: Float = 0.0
                let base = i * ch
                for c in 0..<ch {
                    sum += Float(ptr[base + c])
                }
                mono[i] = sum * scale
            }
            return mono
        }

        return []
    }
}
