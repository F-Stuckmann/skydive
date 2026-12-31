import Darwin
import Foundation

/// Persisted preference controlling Skydive's Dual-Path Layer 2 Music Echo Cancellation
/// (`sonora-aec3` linear output for STT + nonlinear `full` output for utterance-level VAD gating).
///
/// Auto-bypassed whenever the active output device is Bluetooth (preventing A2DP jitter divergence)
/// or no audible speaker audio (`>= -60 dBFS`) has played in the last 1.0 s (zero clean-speech regression).
public enum MusicEchoCancellationPreference {
    public static let userDefaultsKey = "skydive.audio.musicEchoCancellationEnabled"
    public static let environmentKey = "SKYDIVE_MUSIC_AEC"

    public static func isEnabled(
        from defaults: UserDefaults = SkydivePreferences.sharedStore(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        if let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           !raw.isEmpty
        {
            if ["0", "false", "no", "off", "disabled"].contains(raw) { return false }
            if ["1", "true", "yes", "on", "enabled"].contains(raw) { return true }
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

/// Output produced by one 64-sample-aligned Dual-Path Layer 2 AEC3 pass.
public struct DualPathAECBlockOutput: Sendable, Equatable {
    /// Pure linear echo-subtracted signal (`layer2_linear`) fed to STT.
    public let linearSamples: [Float]
    /// Nonlinear-suppressed signal (`layer2_full`) used strictly for VAD gating.
    public let fullSamples: [Float]
    public let erleDB: Double
    public let delayMs: Int

    public init(linearSamples: [Float], fullSamples: [Float], erleDB: Double = 0.0, delayMs: Int = 0) {
        self.linearSamples = linearSamples
        self.fullSamples = fullSamples
        self.erleDB = erleDB
        self.delayMs = delayMs
    }
}

/// Canonical kernel interface wrapping `sonora-aec3` (or a mock in unit tests).
public protocol DualPathAECKernel: Sendable {
    var isAvailable: Bool { get }
    func reset()
    func process64Aligned(mic: [Float], farend: [Float]) -> DualPathAECBlockOutput
}

/// Dynamic C-ABI loader for `libskydive_aec3.dylib` (zero external `Package.swift` deps,
/// degrades gracefully to passthrough when the helper dylib is absent).
public final class SonoraAEC3DynamicKernel: DualPathAECKernel, @unchecked Sendable {
    public static let libraryFileName = "libskydive_aec3.dylib"
    public static let legacyRelativePath = ".build/libskydive_aec3.dylib"
    public static let blockSize = 64

    private typealias CreateFn = @convention(c) (UInt32) -> UnsafeMutableRawPointer?
    private typealias ResetFn = @convention(c) (UnsafeMutableRawPointer?) -> Void
    private typealias DestroyFn = @convention(c) (UnsafeMutableRawPointer?) -> Void
    private typealias ProcessFn = @convention(c) (
        UnsafeMutableRawPointer?,
        UnsafePointer<Float>?,
        UnsafePointer<Float>?,
        Int,
        UnsafeMutablePointer<Float>?,
        UnsafeMutablePointer<Float>?,
        UnsafeMutablePointer<Double>?,
        UnsafeMutablePointer<Int32>?
    ) -> Int32

    private struct LoadedLibrary {
        let dlHandle: UnsafeMutableRawPointer
        let create: CreateFn
        let reset: ResetFn
        let destroy: DestroyFn
        let process: ProcessFn
        let resolvedPath: String
    }

    private static let loaderLock = NSLock()
    nonisolated(unsafe) private static var cachedLibrary: LoadedLibrary?
    nonisolated(unsafe) private static var attemptedLoad = false

    private let lock = NSLock()
    private var lib: LoadedLibrary?
    private var handle: UnsafeMutableRawPointer?
    public let isAvailable: Bool

    public static func isLibraryAvailable(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundle: Bundle = .main
    ) -> Bool {
        let resolved = SkydiveArtifactPaths.resolveHelperLibrary(
            named: libraryFileName,
            legacyRelativePath: legacyRelativePath,
            environment: environment,
            bundle: bundle
        )
        return resolved.source != .missing
    }

    public init(
        sampleRateHz: UInt32 = 16_000,
        explicitLibraryPath: String? = nil
    ) {
        let loaded: LoadedLibrary?
        if let explicitLibraryPath {
            loaded = Self.loadLibrary(from: explicitLibraryPath)
        } else {
            loaded = Self.loadSharedLibrary()
        }
        if let loaded, let h = loaded.create(sampleRateHz) {
            self.lib = loaded
            self.handle = h
            self.isAvailable = true
        } else {
            self.lib = nil
            self.handle = nil
            self.isAvailable = false
        }
    }

    deinit {
        lock.lock()
        let h = handle
        let l = lib
        handle = nil
        lib = nil
        lock.unlock()
        if let h, let l {
            l.destroy(h)
        }
    }

    private static func loadSharedLibrary() -> LoadedLibrary? {
        loaderLock.lock()
        defer { loaderLock.unlock() }
        if let cached = cachedLibrary {
            return cached
        }
        if attemptedLoad {
            return nil
        }
        attemptedLoad = true

        let resolved = SkydiveArtifactPaths.resolveHelperLibrary(
            named: libraryFileName,
            legacyRelativePath: legacyRelativePath
        )
        guard resolved.source != .missing else {
            return nil
        }
        guard let loaded = loadLibrary(from: resolved.path) else {
            SkydiveRuntimeLogger.shared.warn("audio.aec3", "failed to dlopen \(resolved.path); music AEC disabled")
            return nil
        }
        SkydiveRuntimeLogger.shared.info("audio.aec3", "loaded sonora-aec3 helper from \(resolved.path)")
        cachedLibrary = loaded
        return loaded
    }

    private static func loadLibrary(from path: String) -> LoadedLibrary? {
        guard let dl = dlopen(path, RTLD_NOW | RTLD_LOCAL) else {
            return nil
        }
        guard let createSym = dlsym(dl, "skydive_aec3_create"),
              let resetSym = dlsym(dl, "skydive_aec3_reset"),
              let destroySym = dlsym(dl, "skydive_aec3_destroy"),
              let processSym = dlsym(dl, "skydive_aec3_process")
        else {
            dlclose(dl)
            return nil
        }
        return LoadedLibrary(
            dlHandle: dl,
            create: unsafeBitCast(createSym, to: CreateFn.self),
            reset: unsafeBitCast(resetSym, to: ResetFn.self),
            destroy: unsafeBitCast(destroySym, to: DestroyFn.self),
            process: unsafeBitCast(processSym, to: ProcessFn.self),
            resolvedPath: path
        )
    }

    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        guard let lib, let handle else { return }
        lib.reset(handle)
    }

    public func process64Aligned(mic: [Float], farend: [Float]) -> DualPathAECBlockOutput {
        let count = mic.count
        guard count > 0, count % Self.blockSize == 0 else {
            return DualPathAECBlockOutput(linearSamples: mic, fullSamples: mic)
        }
        lock.lock()
        defer { lock.unlock() }
        guard let lib, let handle else {
            return DualPathAECBlockOutput(linearSamples: mic, fullSamples: mic)
        }

        let alignedRef: [Float]
        if farend.count == count {
            alignedRef = farend
        } else if farend.count > count {
            alignedRef = Array(farend[0..<count])
        } else {
            alignedRef = farend + [Float](repeating: 0.0, count: count - farend.count)
        }

        var fullOut = [Float](repeating: 0.0, count: count)
        var linearOut = [Float](repeating: 0.0, count: count)
        var erleDB: Double = 0.0
        var delayMs: Int32 = 0

        let status: Int32 = mic.withUnsafeBufferPointer { micPtr in
            alignedRef.withUnsafeBufferPointer { refPtr in
                fullOut.withUnsafeMutableBufferPointer { fullPtr in
                    linearOut.withUnsafeMutableBufferPointer { linPtr in
                        lib.process(
                            handle,
                            micPtr.baseAddress,
                            refPtr.baseAddress,
                            count,
                            fullPtr.baseAddress,
                            linPtr.baseAddress,
                            &erleDB,
                            &delayMs
                        )
                    }
                }
            }
        }

        guard status == Int32(count) else {
            return DualPathAECBlockOutput(linearSamples: mic, fullSamples: mic)
        }
        return DualPathAECBlockOutput(
            linearSamples: linearOut,
            fullSamples: fullOut,
            erleDB: erleDB.isFinite ? erleDB : 0.0,
            delayMs: Int(delayMs)
        )
    }
}

/// Real-time Dual-Path Layer 2 coordinator combining:
/// - `layer2_linear` (pure linear echo subtraction) for un-chopped STT audio
/// - `layer2_full` (nonlinear-suppressed AEC3) strictly for VAD gating
/// - Automatic bypass on Bluetooth output (`outputTransport.isBluetooth`) or silent speakers (`< -60 dBFS`)
/// - Streaming `< 64`-sample carry-over buffering so any CoreAudio chunk size aligns seamlessly.
public final class DualPathEchoCanceller: @unchecked Sendable {
    public static let blockSize = SonoraAEC3DynamicKernel.blockSize
    public static let maxRenderFIFOSamples = 3_200        // 200 ms @ 16 kHz
    public static let maxRenderLeadSamples = 1_280        // trim oldest excess past 80 ms ahead
    public static let audibleThreshold: Float = 0.001     // -60 dBFS
    public static let audibleHoldSeconds: Double = 1.0

    private let lock = NSLock()
    private let kernel: any DualPathAECKernel
    private let nowProvider: @Sendable () -> Double

    private var sessionEnabled = false
    private var bluetoothBypassed = false
    private var appliedInSession = false
    private var lastAudibleRenderUptime: Double = -.infinity
    private var renderFIFO: [Float] = []
    private var pendingMicSamples: [Float] = []
    private var pendingRefSamples: [Float] = []
    private var lastERLEDB: Double = 0.0
    private var lastDelayMs: Int = 0

    public init(
        kernel: any DualPathAECKernel = SonoraAEC3DynamicKernel(),
        nowProvider: @escaping @Sendable () -> Double = { CFAbsoluteTimeGetCurrent() }
    ) {
        self.kernel = kernel
        self.nowProvider = nowProvider
    }

    public var isKernelAvailable: Bool { kernel.isAvailable }

    public var didApplyAECInCurrentSession: Bool {
        lock.lock()
        defer { lock.unlock() }
        return appliedInSession
    }

    public var isBluetoothBypassed: Bool {
        lock.lock()
        defer { lock.unlock() }
        return bluetoothBypassed
    }

    public var currentMetrics: (erleDB: Double, delayMs: Int) {
        lock.lock()
        defer { lock.unlock() }
        return (lastERLEDB, lastDelayMs)
    }

    /// Configures a new capture session. Automatically bypasses AEC3 when disabled, when output
    /// is Bluetooth (A2DP jitter protection), or when the native dylib is unavailable.
    public func configureSession(enabled: Bool, outputTransport: AudioDeviceTransport?) {
        lock.lock()
        defer { lock.unlock() }
        let isBT = outputTransport?.isBluetooth ?? false
        bluetoothBypassed = enabled && isBT
        sessionEnabled = enabled && !isBT && kernel.isAvailable
        resetLocked()
    }

    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        resetLocked()
    }

    private func resetLocked() {
        appliedInSession = false
        lastAudibleRenderUptime = -.infinity
        renderFIFO.removeAll(keepingCapacity: true)
        pendingMicSamples.removeAll(keepingCapacity: true)
        pendingRefSamples.removeAll(keepingCapacity: true)
        lastERLEDB = 0.0
        lastDelayMs = 0
        kernel.reset()
    }

    /// Pushes 16 kHz mono system speaker playback samples from `CoreAudioSystemAudioTap`.
    public func pushRenderSamples(_ samples16k: [Float]) {
        guard !samples16k.isEmpty else { return }
        var peak: Float = 0.0
        for s in samples16k {
            guard s.isFinite else { continue }
            let a = abs(s)
            if a > peak { peak = a }
        }
        let now = nowProvider()

        lock.lock()
        defer { lock.unlock() }
        if peak >= Self.audibleThreshold {
            lastAudibleRenderUptime = now
        }
        guard sessionEnabled else { return }
        renderFIFO.append(contentsOf: samples16k)
        if renderFIFO.count > Self.maxRenderFIFOSamples {
            renderFIFO.removeFirst(renderFIFO.count - Self.maxRenderFIFOSamples)
        }
    }

    /// Processes a chunk of 16 kHz mono mic samples.
    /// - Returns `sttSamples` (raw mic when bypassed/silent, or `layer2_linear` when active),
    ///   `vadControlSamples` (`nil` when bypassed/silent, or `layer2_full` when active),
    ///   and `aecApplied`.
    public func processMicSamples(_ mic16k: [Float]) -> (sttSamples: [Float], vadControlSamples: [Float]?, aecApplied: Bool) {
        guard !mic16k.isEmpty else {
            return ([], nil, false)
        }
        let now = nowProvider()

        lock.lock()
        let active = sessionEnabled && kernel.isAvailable
        let speakerAudible = (now - lastAudibleRenderUptime) <= Self.audibleHoldSeconds
        guard active && speakerAudible else {
            // Clear stale carry-over and render samples when bypassed or speaker returns to silence
            // so clean speech stays bit-exact and resuming music aligns without stale silence lag.
            if !pendingMicSamples.isEmpty || !pendingRefSamples.isEmpty {
                pendingMicSamples.removeAll(keepingCapacity: true)
                pendingRefSamples.removeAll(keepingCapacity: true)
            }
            if !renderFIFO.isEmpty {
                renderFIFO.removeAll(keepingCapacity: true)
            }
            lock.unlock()
            return (mic16k, nil, false)
        }

        // Bound render queue lead so delay estimator locks quickly without stale buildup.
        if renderFIFO.count > mic16k.count + Self.maxRenderLeadSamples {
            let excess = renderFIFO.count - (mic16k.count + Self.maxRenderLeadSamples)
            renderFIFO.removeFirst(excess)
        }

        let pairedRef: [Float]
        if renderFIFO.count >= mic16k.count {
            pairedRef = Array(renderFIFO[0..<mic16k.count])
            renderFIFO.removeFirst(mic16k.count)
        } else {
            pairedRef = renderFIFO + [Float](repeating: 0.0, count: mic16k.count - renderFIFO.count)
            renderFIFO.removeAll(keepingCapacity: true)
        }

        pendingMicSamples.append(contentsOf: mic16k)
        pendingRefSamples.append(contentsOf: pairedRef)

        let alignedCount = (pendingMicSamples.count / Self.blockSize) * Self.blockSize
        guard alignedCount > 0 else {
            lock.unlock()
            return ([], nil, true)
        }

        let micBatch = Array(pendingMicSamples[0..<alignedCount])
        let refBatch = Array(pendingRefSamples[0..<alignedCount])
        pendingMicSamples.removeFirst(alignedCount)
        pendingRefSamples.removeFirst(alignedCount)
        appliedInSession = true
        lock.unlock()

        let result = kernel.process64Aligned(mic: micBatch, farend: refBatch)

        lock.lock()
        lastERLEDB = result.erleDB
        lastDelayMs = result.delayMs
        lock.unlock()

        return (result.linearSamples, result.fullSamples, true)
    }
}
