import CoreAudio
import Foundation
import IOKit

/// Canonical CoreAudio device transport classification used by `AudioInputRoutingPolicy`.
public enum AudioDeviceTransport: String, Codable, Sendable, Equatable {
    case builtIn = "built_in"
    case bluetooth = "bluetooth"
    case bluetoothLE = "bluetooth_le"
    case usb = "usb"
    case hdmi = "hdmi"
    case displayPort = "display_port"
    case continuity = "continuity"
    case virtual = "virtual"
    case airPlay = "airplay"
    case aggregate = "aggregate"
    case other = "other"

    public init(coreAudioTransportType: UInt32) {
        switch coreAudioTransportType {
        case kAudioDeviceTransportTypeBuiltIn:
            self = .builtIn
        case kAudioDeviceTransportTypeBluetooth:
            self = .bluetooth
        case kAudioDeviceTransportTypeBluetoothLE:
            self = .bluetoothLE
        case kAudioDeviceTransportTypeUSB:
            self = .usb
        case kAudioDeviceTransportTypeHDMI:
            self = .hdmi
        case kAudioDeviceTransportTypeDisplayPort:
            self = .displayPort
        case kAudioDeviceTransportTypeVirtual:
            self = .virtual
        case kAudioDeviceTransportTypeAirPlay:
            self = .airPlay
        case kAudioDeviceTransportTypeAggregate:
            self = .aggregate
        default:
            // Continuity Camera / iPhone Microphone reports fourCC 'ccwd' (0x63637764).
            if coreAudioTransportType == 0x6363_7764 {
                self = .continuity
            } else {
                self = .other
            }
        }
    }

    public var isBluetooth: Bool {
        self == .bluetooth || self == .bluetoothLE
    }
}

/// Pure, testable snapshot of a CoreAudio hardware device.
public struct AudioDeviceDescriptor: Codable, Sendable, Equatable {
    /// Apple Inc. Bluetooth SIG Company Identifier (`0x004C`).
    public static let appleBluetoothVendorID: UInt16 = 0x004C

    public let deviceID: AudioDeviceID
    public let name: String
    public let manufacturer: String
    public let uid: String
    public let modelUID: String
    public let transport: AudioDeviceTransport
    public let inputChannelCount: Int
    public let outputChannelCount: Int
    public let bluetoothVendorID: UInt16?

    public init(
        deviceID: AudioDeviceID,
        name: String,
        manufacturer: String = "",
        uid: String = "",
        modelUID: String = "",
        transport: AudioDeviceTransport,
        inputChannelCount: Int,
        outputChannelCount: Int,
        bluetoothVendorID: UInt16? = nil
    ) {
        self.deviceID = deviceID
        self.name = name
        self.manufacturer = manufacturer
        self.uid = uid
        self.modelUID = modelUID
        self.transport = transport
        self.inputChannelCount = inputChannelCount
        self.outputChannelCount = outputChannelCount
        self.bluetoothVendorID = bluetoothVendorID
    }

    public var hasInput: Bool { inputChannelCount > 0 }
    public var hasOutput: Bool { outputChannelCount > 0 }
    public var isBluetooth: Bool { transport.isBluetooth }

    /// Extracts an uppercase colon-separated Bluetooth MAC address (e.g. `02:00:5E:00:53:A1`)
    /// from CoreAudio Bluetooth device UIDs such as `02-00-5E-00-53-A1:input`.
    public static func normalizedBluetoothMACAddress(fromUID uid: String) -> String? {
        let trimmed = uid.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }

        // Strip trailing ":input" / ":output" or similar suffix if present after 17-char MAC.
        let pattern = #"([0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}"#
        guard let range = trimmed.range(of: pattern, options: .regularExpression) else {
            return nil
        }
        return trimmed[range]
            .replacingOccurrences(of: "-", with: ":")
            .uppercased()
    }

    /// True if this Bluetooth audio device is from Apple (AirPods / AirPods Pro / AirPods Max /
    /// Apple H1/H2/W1 Beats with Bluetooth Vendor ID `0x004C`).
    ///
    /// Note: macOS CoreAudio's `BluetoothAudioPlugIn` can report `"Apple Inc."` as the HAL driver
    /// `manufacturer` even for third-party Bluetooth headsets, so `manufacturer == "Apple Inc."` alone
    /// is intentionally NOT treated as sufficient proof that a Bluetooth headset is Apple hardware.
    public var isAppleBluetoothHeadphones: Bool {
        guard isBluetooth else { return false }

        // 1. Authoritative Bluetooth SIG Vendor ID (from SPBluetoothDataType / PnP metadata).
        if let vendorID = bluetoothVendorID {
            return vendorID == Self.appleBluetoothVendorID
        }

        // 2. Explicit AirPods identifier in device name or model UID.
        let lowerName = name.lowercased()
        let lowerModel = modelUID.lowercased()
        if lowerName.contains("airpod") || lowerModel.contains("airpod") {
            return true
        }

        // 3. Explicit non-Apple manufacturer string (e.g. "Sony Corporation", "Bose", "Anker").
        let lowerMfg = manufacturer.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if !lowerMfg.isEmpty && lowerMfg != "unknown" && !lowerMfg.contains("apple") {
            return false
        }

        // 4. Default for Bluetooth headsets without Apple Vendor ID or AirPods name: treat as non-Apple
        // so third-party headphones preserve stereo A2DP music quality.
        return false
    }

    /// True when this device is a non-Apple Bluetooth audio headset/headphones (e.g. Sony WH-1000XM6,
    /// Anker, Bose, Sennheiser) whose Bluetooth mic triggers HFP/SCO and degrades music quality.
    public var isNonAppleBluetoothHeadphones: Bool {
        isBluetooth && !isAppleBluetoothHeadphones
    }

    /// True when this device is a built-in Mac microphone (excludes iPhone Continuity Camera mic).
    public var isBuiltInMacMicrophone: Bool {
        transport == .builtIn && hasInput
    }

    /// Ranking priority when multiple `.builtIn` input devices exist (e.g. MacBook internal mic vs 3.5mm External Mic).
    internal var builtInMacMicPriority: Int {
        guard isBuiltInMacMicrophone else { return -1 }
        let lowerUID = uid.lowercased()
        let lowerName = name.lowercased()
        if lowerUID == "builtinmicrophonedevice" {
            return 100
        }
        if lowerName.contains("external") || lowerName.contains("line in") {
            return 10
        }
        if lowerName.contains("macbook") || lowerName.contains("imac") || lowerName.contains("internal") || lowerName.contains("built-in") {
            return 80
        }
        return 50
    }
}

/// Pure, immutable hardware snapshot queried from CoreAudio + IOKit `IOPMrootDomain`.
public struct AudioHardwareSnapshot: Codable, Sendable, Equatable {
    public let devices: [AudioDeviceDescriptor]
    public let defaultInputDeviceID: AudioDeviceID?
    public let defaultOutputDeviceID: AudioDeviceID?
    public let isClamshellClosed: Bool

    public init(
        devices: [AudioDeviceDescriptor],
        defaultInputDeviceID: AudioDeviceID?,
        defaultOutputDeviceID: AudioDeviceID?,
        isClamshellClosed: Bool
    ) {
        self.devices = devices
        self.defaultInputDeviceID = defaultInputDeviceID
        self.defaultOutputDeviceID = defaultOutputDeviceID
        self.isClamshellClosed = isClamshellClosed
    }

    public var defaultInputDevice: AudioDeviceDescriptor? {
        guard let id = defaultInputDeviceID else { return nil }
        return devices.first(where: { $0.deviceID == id })
    }

    public var defaultOutputDevice: AudioDeviceDescriptor? {
        guard let id = defaultOutputDeviceID else { return nil }
        return devices.first(where: { $0.deviceID == id })
    }

    /// Best available built-in Mac microphone (e.g. `MacBook Pro Microphone`), if present.
    public var builtInMacMicrophone: AudioDeviceDescriptor? {
        devices
            .filter(\.isBuiltInMacMicrophone)
            .sorted { lhs, rhs in
                if lhs.builtInMacMicPriority != rhs.builtInMacMicPriority {
                    return lhs.builtInMacMicPriority > rhs.builtInMacMicPriority
                }
                return lhs.deviceID < rhs.deviceID
            }
            .first
    }
}

/// Explanation of why `AudioInputRoutingPolicy` chose a particular microphone & capture mode.
public enum AudioInputRoutingReason: String, Codable, Sendable, Equatable {
    /// Non-Apple Bluetooth headset mic was bypassed in favor of the Mac's built-in microphone
    /// (lid open) to prevent Bluetooth HFP/SCO A2DP music quality degradation.
    case bypassedNonAppleBluetoothHeadset = "bypassed_non_apple_bluetooth_headset"
    /// Non-Apple Bluetooth headphones are active for output while a non-headset input (e.g. Mac mic
    /// or USB mic) is already selected; VPIO is disabled so CoreAudio never ducks or glitches A2DP audio.
    case nonAppleBluetoothOutputPreservingA2DP = "non_apple_bluetooth_output_preserving_a2dp"
    /// Non-Apple Bluetooth headset is active, but the MacBook lid is closed (clamshell mode),
    /// where the built-in mic is hardware-muted; keeping headset mic.
    case clamshellClosedUsingHeadsetMic = "clamshell_closed_using_headset_mic"
    /// Apple headphones (AirPods) are active; keeping the Apple headset microphone as requested.
    case appleHeadphonesKept = "apple_headphones_kept"
    /// Non-Apple Bluetooth headset is active and lid is open, but no built-in Mac microphone exists
    /// (e.g. Mac Studio / Mac mini); keeping default input.
    case noBuiltInMicrophoneAvailable = "no_built_in_microphone_available"
    /// Standard non-Bluetooth route (MacBook speakers, wired headphones, HDMI, USB, etc.).
    case standardDefaultRoute = "standard_default_route"
    /// User explicitly disabled the non-Apple headphone mic bypass via environment preference.
    case preferenceDisabled = "preference_disabled"
}

/// Underlying CoreAudio capture engine chosen for an `AudioInputRoutingDecision`.
public enum AudioCaptureEngineMode: String, Codable, Sendable, Equatable {
    /// Pure input-only CoreAudio AUHAL (`kAudioUnitSubType_HALOutput`, output bus disabled,
    /// `kAudioOutputUnitProperty_CurrentDevice` pinned BEFORE `AudioUnitInitialize`).
    /// Never instantiates `AVAudioEngine.inputNode`, never creates `CADefaultDeviceAggregate`,
    /// never triggers Bluetooth HFP/SCO (`kBluetoothAudioDevicePropertyFormat 0 -> 1`),
    /// and never ducks Bluetooth A2DP music.
    case directInputOnlyHAL = "direct_input_only_hal"
    /// `AVAudioEngine` with `VoiceProcessingIO` hardware AEC (speakers, wired audio, AirPods,
    /// or clamshell-closed headset mic). Always torn down completely on `stop()` so no idle
    /// `CADefaultDeviceAggregate` lingers to hijack Bluetooth headphones connected later.
    case voiceProcessingEngine = "voice_processing_engine"
}

/// Deterministic capture routing decision consumed by `VoiceProcessingAudioCapture` and Menu Bar UI.
public struct AudioInputRoutingDecision: Sendable, Equatable {
    /// Non-nil when `VoiceProcessingAudioCapture` should pin its input AudioUnit to a specific
    /// CoreAudio device (e.g. `BuiltInMicrophoneDevice`) instead of the system default input.
    public let overrideInputDeviceID: AudioDeviceID?
    /// The input device that Skydive will actually capture from.
    public let effectiveInputDevice: AudioDeviceDescriptor?
    /// The non-Apple Bluetooth headset mic that was bypassed, if any.
    public let bypassedHeadset: AudioDeviceDescriptor?
    /// Whether `AVAudioInputNode.setVoiceProcessingEnabled(true)` should be used.
    /// Set to `false` whenever bypassing a non-Apple Bluetooth headset mic or outputting to
    /// non-Apple Bluetooth headphones so CoreAudio never creates a VPIO aggregate device or ducks A2DP music.
    public let useVoiceProcessing: Bool
    public let isClamshellClosed: Bool
    public let reason: AudioInputRoutingReason

    public init(
        overrideInputDeviceID: AudioDeviceID?,
        effectiveInputDevice: AudioDeviceDescriptor?,
        bypassedHeadset: AudioDeviceDescriptor?,
        useVoiceProcessing: Bool,
        isClamshellClosed: Bool,
        reason: AudioInputRoutingReason
    ) {
        self.overrideInputDeviceID = overrideInputDeviceID
        self.effectiveInputDevice = effectiveInputDevice
        self.bypassedHeadset = bypassedHeadset
        self.useVoiceProcessing = useVoiceProcessing
        self.isClamshellClosed = isClamshellClosed
        self.reason = reason
    }

    public var isBypassingBluetoothHeadsetMic: Bool {
        overrideInputDeviceID != nil && bypassedHeadset != nil
    }

    /// Which hardware capture engine `VoiceProcessingAudioCapture` should use for this decision.
    /// Whenever `useVoiceProcessing == false` (bypassing a non-Apple Bluetooth headset mic or
    /// preserving A2DP on non-Apple Bluetooth output), direct input-only AUHAL is used so
    /// `AVAudioEngine.inputNode` never touches the Bluetooth headset or drops A2DP into HFP/SCO.
    public var preferredCaptureEngineMode: AudioCaptureEngineMode {
        useVoiceProcessing ? .voiceProcessingEngine : .directInputOnlyHAL
    }

    /// Resolves the actual hardware capture engine for a capture session:
    /// - Always `.directInputOnlyHAL` when `useVoiceProcessing == false` (non-Apple BT A2DP protection).
    /// - When `requireEchoCancellation == false` (hotkey dictation, where TTS is already stopped) and
    ///   `forceVoiceProcessingAEC == false`, uses `.directInputOnlyHAL` whenever a concrete input
    ///   `AudioDeviceID` is known — cutting mic startup latency from ~1,700–2,100 ms (cold VPIO)
    ///   down to ~32–42 ms (pre-initialized input-only AUHAL) with zero audio ducking.
    /// - When `requireEchoCancellation == true` (e.g. Mode 2 live hands-free TTS barge-in) and
    ///   `useVoiceProcessing == true`, uses `.voiceProcessingEngine` for hardware AEC.
    public func captureEngineMode(
        requireEchoCancellation: Bool,
        forceVoiceProcessingAEC: Bool = AudioInputRoutingPolicy.forceVoiceProcessingAEC()
    ) -> AudioCaptureEngineMode {
        guard useVoiceProcessing else {
            return .directInputOnlyHAL
        }
        if !requireEchoCancellation && !forceVoiceProcessingAEC, directHALTargetDeviceID != nil {
            return .directInputOnlyHAL
        }
        return .voiceProcessingEngine
    }

    /// Concrete CoreAudio `AudioDeviceID` to pin when `preferredCaptureEngineMode == .directInputOnlyHAL`.
    public var directHALTargetDeviceID: AudioDeviceID? {
        overrideInputDeviceID ?? effectiveInputDevice?.deviceID
    }

    /// True when this decision's target input device is a local non-Bluetooth microphone that is safe
    /// to keep pre-initialized (stopped, zero orange mic indicator, zero VPIO aggregate) in warm standby
    /// for instant hotkey startup without touching any Bluetooth headset while idle.
    public var canPreinitializeStandbyDirectHAL: Bool {
        guard let targetID = directHALTargetDeviceID,
              targetID != kAudioObjectUnknown,
              targetID != 0
        else {
            return false
        }
        if let device = effectiveInputDevice, device.isBluetooth {
            return false
        }
        return true
    }

    /// Concise human-readable summary for the Menu Bar status popover.
    public var menuBarSummary: String {
        let activeName = effectiveInputDevice?.name ?? "System Default"
        switch reason {
        case .bypassedNonAppleBluetoothHeadset:
            if let headsetName = bypassedHeadset?.name, !headsetName.isEmpty {
                return "\(activeName) (bypassing \(headsetName))"
            }
            return "\(activeName) (A2DP music preserved)"
        case .nonAppleBluetoothOutputPreservingA2DP:
            return "\(activeName) (A2DP safe)"
        case .clamshellClosedUsingHeadsetMic:
            return "\(activeName) (clamshell)"
        case .appleHeadphonesKept, .noBuiltInMicrophoneAvailable, .standardDefaultRoute, .preferenceDisabled:
            return activeName
        }
    }
}

/// Pure, deterministic routing policy deciding whether Skydive should capture from the Mac's
/// built-in microphone instead of a non-Apple Bluetooth headset microphone.
public enum AudioInputRoutingPolicy {
    public static func isEnabled(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        guard let raw = environment["SKYDIVE_PREFER_MAC_MIC_FOR_NON_APPLE_HEADPHONES"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(),
            !raw.isEmpty
        else {
            return true
        }
        return !["0", "false", "no", "off"].contains(raw)
    }

    /// Optional opt-in (`SKYDIVE_FORCE_VPIO_AEC=1`) to force `AVAudioEngine` VoiceProcessingIO
    /// even during hotkey dictation (default `false` for instant ~32–42 ms Direct Input-Only AUHAL startup).
    public static func forceVoiceProcessingAEC(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        guard let raw = environment["SKYDIVE_FORCE_VPIO_AEC"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(),
            !raw.isEmpty
        else {
            return false
        }
        return ["1", "true", "yes", "on"].contains(raw)
    }

    public static func resolve(
        snapshot: AudioHardwareSnapshot,
        preferMacMicForNonAppleHeadphones: Bool = true
    ) -> AudioInputRoutingDecision {
        let defaultInput = snapshot.defaultInputDevice
        let defaultOutput = snapshot.defaultOutputDevice

        guard preferMacMicForNonAppleHeadphones else {
            return AudioInputRoutingDecision(
                overrideInputDeviceID: nil,
                effectiveInputDevice: defaultInput,
                bypassedHeadset: nil,
                useVoiceProcessing: true,
                isClamshellClosed: snapshot.isClamshellClosed,
                reason: .preferenceDisabled
            )
        }

        // Case 1: The system default input device IS a non-Apple Bluetooth headphone/headset mic.
        if let input = defaultInput, input.isNonAppleBluetoothHeadphones {
            if snapshot.isClamshellClosed {
                // Lid is closed: MacBook internal mic is hardware-muted -> keep headset mic.
                return AudioInputRoutingDecision(
                    overrideInputDeviceID: nil,
                    effectiveInputDevice: input,
                    bypassedHeadset: nil,
                    useVoiceProcessing: true,
                    isClamshellClosed: true,
                    reason: .clamshellClosedUsingHeadsetMic
                )
            }
            if let builtInMic = snapshot.builtInMacMicrophone {
                // Lid is open and built-in Mac mic is available: pin capture directly to the Mac mic
                // with plain AUHAL (no VPIO) so Bluetooth headphones stay in stereo A2DP with zero ducking.
                return AudioInputRoutingDecision(
                    overrideInputDeviceID: builtInMic.deviceID,
                    effectiveInputDevice: builtInMic,
                    bypassedHeadset: input,
                    useVoiceProcessing: false,
                    isClamshellClosed: false,
                    reason: .bypassedNonAppleBluetoothHeadset
                )
            }
            // Desktop Mac without a built-in microphone -> fall back to headset mic safely.
            return AudioInputRoutingDecision(
                overrideInputDeviceID: nil,
                effectiveInputDevice: input,
                bypassedHeadset: nil,
                useVoiceProcessing: true,
                isClamshellClosed: false,
                reason: .noBuiltInMicrophoneAvailable
            )
        }

        // Case 2: Apple headphones (AirPods) are the default input -> keep AirPods mic untouched.
        if let input = defaultInput, input.isAppleBluetoothHeadphones {
            return AudioInputRoutingDecision(
                overrideInputDeviceID: nil,
                effectiveInputDevice: input,
                bypassedHeadset: nil,
                useVoiceProcessing: true,
                isClamshellClosed: snapshot.isClamshellClosed,
                reason: .appleHeadphonesKept
            )
        }

        // Case 3: Default input is already a non-headset mic (e.g. MacBook mic or USB studio mic),
        // while default output is non-Apple Bluetooth headphones -> keep user's input device,
        // but disable VPIO so CoreAudio never binds the BT headphones into an aggregate device or ducks music.
        if let output = defaultOutput, output.isNonAppleBluetoothHeadphones {
            if defaultInput == nil, !snapshot.isClamshellClosed, let builtInMic = snapshot.builtInMacMicrophone {
                return AudioInputRoutingDecision(
                    overrideInputDeviceID: builtInMic.deviceID,
                    effectiveInputDevice: builtInMic,
                    bypassedHeadset: nil,
                    useVoiceProcessing: false,
                    isClamshellClosed: false,
                    reason: .nonAppleBluetoothOutputPreservingA2DP
                )
            }
            return AudioInputRoutingDecision(
                overrideInputDeviceID: nil,
                effectiveInputDevice: defaultInput,
                bypassedHeadset: nil,
                useVoiceProcessing: false,
                isClamshellClosed: snapshot.isClamshellClosed,
                reason: .nonAppleBluetoothOutputPreservingA2DP
            )
        }

        // Case 4: Standard route (MacBook speakers, HDMI, wired headphones, etc.) -> normal VPIO AEC.
        return AudioInputRoutingDecision(
            overrideInputDeviceID: nil,
            effectiveInputDevice: defaultInput,
            bypassedHeadset: nil,
            useVoiceProcessing: true,
            isClamshellClosed: snapshot.isClamshellClosed,
            reason: .standardDefaultRoute
        )
    }
}

/// Protocol abstracting live macOS CoreAudio + IOKit clamshell probing for deterministic unit tests.
public protocol AudioHardwareProbing: Sendable {
    func probeHardwareSnapshot() -> AudioHardwareSnapshot
    func probeHardwareSnapshot(allowSynchronousBluetoothRefresh: Bool) -> AudioHardwareSnapshot
    func warmBluetoothVendorCache()
}

public extension AudioHardwareProbing {
    func probeHardwareSnapshot(allowSynchronousBluetoothRefresh: Bool) -> AudioHardwareSnapshot {
        _ = allowSynchronousBluetoothRefresh
        return probeHardwareSnapshot()
    }
}

/// Thread-safe cache of Bluetooth MAC address -> Bluetooth SIG Vendor ID (`0x004C` = Apple,
/// `0x054C` = Sony, `0x099A` = Anker, etc.) populated from `system_profiler SPBluetoothDataType -json`
/// (zero Bluetooth TCC prompt, pre-seeded once at launch so hotkey routing has 0 ms latency).
public final class BluetoothVendorIDCache: @unchecked Sendable {
    private let lock = NSLock()
    private var vendorIDsByMAC: [String: UInt16] = [:]
    private var hasLoadedOnce = false
    private var isRefreshing = false
    private var attemptedRefreshForUnknownMACs: Set<String> = []
    private let loader: @Sendable () -> [String: UInt16]

    public init(loader: @escaping @Sendable () -> [String: UInt16] = BluetoothVendorIDCache.loadFromSystemProfiler) {
        self.loader = loader
    }

    public func warmUp() {
        lock.lock()
        let shouldRun = !hasLoadedOnce && !isRefreshing
        if shouldRun {
            isRefreshing = true
        }
        lock.unlock()
        guard shouldRun else { return }

        let loaded = loader()
        lock.lock()
        for (k, v) in loaded {
            vendorIDsByMAC[k] = v
        }
        hasLoadedOnce = true
        isRefreshing = false
        lock.unlock()
    }

    public func vendorID(
        forMACAddress mac: String,
        allowSynchronousRefresh: Bool = true
    ) -> UInt16? {
        let normalized = mac.replacingOccurrences(of: "-", with: ":").uppercased()
        lock.lock()
        if let cached = vendorIDsByMAC[normalized] {
            lock.unlock()
            return cached
        }
        let shouldReload = !hasLoadedOnce || !attemptedRefreshForUnknownMACs.contains(normalized)
        if shouldReload {
            attemptedRefreshForUnknownMACs.insert(normalized)
        }
        if !shouldReload {
            lock.unlock()
            return nil
        }
        if !allowSynchronousRefresh {
            let startAsync = !isRefreshing
            if startAsync {
                isRefreshing = true
            }
            lock.unlock()
            if startAsync {
                DispatchQueue.global(qos: .utility).async { [weak self] in
                    guard let self else { return }
                    let loaded = self.loader()
                    self.lock.lock()
                    for (k, v) in loaded {
                        self.vendorIDsByMAC[k] = v
                    }
                    self.hasLoadedOnce = true
                    self.isRefreshing = false
                    self.lock.unlock()
                }
            }
            return nil
        }
        if isRefreshing {
            // Another thread is already executing `system_profiler`; return immediately instead of
            // spawning a redundant blocking subprocess.
            lock.unlock()
            return nil
        }
        isRefreshing = true
        lock.unlock()

        let loaded = loader()
        lock.lock()
        for (k, v) in loaded {
            vendorIDsByMAC[k] = v
        }
        hasLoadedOnce = true
        isRefreshing = false
        let result = vendorIDsByMAC[normalized]
        lock.unlock()
        return result
    }

    /// Parses `system_profiler SPBluetoothDataType -json` output into `[UPPERCASE_MAC: vendorID]`.
    public static func parseSystemProfilerJSON(_ data: Data) -> [String: UInt16] {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let entries = root["SPBluetoothDataType"] as? [[String: Any]]
        else {
            return [:]
        }

        var result: [String: UInt16] = [:]
        for entry in entries {
            for key in ["device_connected", "device_not_connected"] {
                guard let deviceList = entry[key] as? [[String: Any]] else { continue }
                for wrapper in deviceList {
                    for (_, value) in wrapper {
                        guard let props = value as? [String: Any],
                              let rawAddr = props["device_address"] as? String,
                              let mac = AudioDeviceDescriptor.normalizedBluetoothMACAddress(fromUID: rawAddr),
                              let rawVendor = props["device_vendorID"] as? String,
                              let vendorID = parseVendorID(rawVendor)
                        else {
                            continue
                        }
                        result[mac] = vendorID
                    }
                }
            }
        }
        return result
    }

    public static func parseVendorID(_ raw: String) -> UInt16? {
        let cleaned = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !cleaned.isEmpty else { return nil }
        if cleaned.hasPrefix("0x") {
            return UInt16(cleaned.dropFirst(2), radix: 16)
        }
        return UInt16(cleaned, radix: 10) ?? UInt16(cleaned, radix: 16)
    }

    public static func loadFromSystemProfiler() -> [String: UInt16] {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/sbin/system_profiler")
        process.arguments = ["SPBluetoothDataType", "-json"]
        let outPipe = Pipe()
        let errPipe = Pipe()
        process.standardOutput = outPipe
        process.standardError = errPipe

        do {
            try process.run()
        } catch {
            return [:]
        }
        let data = outPipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0, !data.isEmpty else { return [:] }
        return parseSystemProfilerJSON(data)
    }
}

/// Live macOS hardware probe combining CoreAudio HAL device enumeration, IOKit `AppleClamshellState`,
/// and cached Bluetooth SIG Vendor IDs.
public final class CoreAudioHardwareProbe: AudioHardwareProbing, @unchecked Sendable {
    private let bluetoothVendorCache: BluetoothVendorIDCache

    public init(bluetoothVendorCache: BluetoothVendorIDCache = BluetoothVendorIDCache()) {
        self.bluetoothVendorCache = bluetoothVendorCache
    }

    public func warmBluetoothVendorCache() {
        bluetoothVendorCache.warmUp()
    }

    /// Reads `IOPMrootDomain`'s `AppleClamshellState` property via IOKit (`true` = lid closed).
    /// Returns `false` on desktop Macs or when the lid is open.
    public static func isMacClamshellClosed() -> Bool {
        let service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOPMrootDomain"))
        guard service != IO_OBJECT_NULL else { return false }
        defer { IOObjectRelease(service) }
        guard let unmanaged = IORegistryEntryCreateCFProperty(
            service,
            "AppleClamshellState" as CFString,
            kCFAllocatorDefault,
            0
        ) else {
            return false
        }
        let value = unmanaged.takeRetainedValue()
        if let boolVal = value as? Bool {
            return boolVal
        }
        if let numVal = value as? NSNumber {
            return numVal.boolValue
        }
        return false
    }

    public func probeHardwareSnapshot() -> AudioHardwareSnapshot {
        probeHardwareSnapshot(allowSynchronousBluetoothRefresh: true)
    }

    public func probeHardwareSnapshot(allowSynchronousBluetoothRefresh: Bool) -> AudioHardwareSnapshot {
        let systemObject = AudioObjectID(kAudioObjectSystemObject)
        let defaultIn = getUInt32Property(systemObject, selector: kAudioHardwarePropertyDefaultInputDevice)
            .flatMap { $0 == kAudioObjectUnknown ? nil : AudioDeviceID($0) }
        let defaultOut = getUInt32Property(systemObject, selector: kAudioHardwarePropertyDefaultOutputDevice)
            .flatMap { $0 == kAudioObjectUnknown ? nil : AudioDeviceID($0) }
        let deviceIDs = getAllAudioDeviceIDs()

        let descriptors: [AudioDeviceDescriptor] = deviceIDs.map { id in
            let name = getStringProperty(id, selector: kAudioObjectPropertyName) ?? ""
            let manufacturer = getStringProperty(id, selector: kAudioObjectPropertyManufacturer) ?? ""
            let uid = getStringProperty(id, selector: kAudioDevicePropertyDeviceUID) ?? ""
            let modelUID = getStringProperty(id, selector: kAudioDevicePropertyModelUID) ?? ""
            let rawTransport = getUInt32Property(id, selector: kAudioDevicePropertyTransportType) ?? 0
            let transport = AudioDeviceTransport(coreAudioTransportType: rawTransport)
            let inCh = getChannelCount(id, scope: kAudioDevicePropertyScopeInput)
            let outCh = getChannelCount(id, scope: kAudioDevicePropertyScopeOutput)

            var vendorID: UInt16?
            if transport.isBluetooth, let mac = AudioDeviceDescriptor.normalizedBluetoothMACAddress(fromUID: uid) {
                vendorID = bluetoothVendorCache.vendorID(
                    forMACAddress: mac,
                    allowSynchronousRefresh: allowSynchronousBluetoothRefresh
                )
            }

            return AudioDeviceDescriptor(
                deviceID: id,
                name: name,
                manufacturer: manufacturer,
                uid: uid,
                modelUID: modelUID,
                transport: transport,
                inputChannelCount: inCh,
                outputChannelCount: outCh,
                bluetoothVendorID: vendorID
            )
        }

        return AudioHardwareSnapshot(
            devices: descriptors,
            defaultInputDeviceID: defaultIn,
            defaultOutputDeviceID: defaultOut,
            isClamshellClosed: Self.isMacClamshellClosed()
        )
    }

    private func getAllAudioDeviceIDs() -> [AudioDeviceID] {
        let systemObject = AudioObjectID(kAudioObjectSystemObject)
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(systemObject, &address, 0, nil, &size) == noErr,
              size >= UInt32(MemoryLayout<AudioDeviceID>.size)
        else {
            return []
        }
        let count = Int(size) / MemoryLayout<AudioDeviceID>.size
        var ids = [AudioDeviceID](repeating: 0, count: count)
        guard AudioObjectGetPropertyData(systemObject, &address, 0, nil, &size, &ids) == noErr else {
            return []
        }
        return ids
    }

    private func getStringProperty(
        _ objectID: AudioObjectID,
        selector: AudioObjectPropertySelector,
        scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal
    ) -> String? {
        var address = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: scope,
            mElement: kAudioObjectPropertyElementMain
        )
        guard AudioObjectHasProperty(objectID, &address) else { return nil }
        var unmanaged: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        let status = withUnsafeMutablePointer(to: &unmanaged) { ptr in
            AudioObjectGetPropertyData(objectID, &address, 0, nil, &size, ptr)
        }
        guard status == noErr, let cfString = unmanaged?.takeRetainedValue() else { return nil }
        return cfString as String
    }

    private func getUInt32Property(
        _ objectID: AudioObjectID,
        selector: AudioObjectPropertySelector,
        scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal
    ) -> UInt32? {
        var address = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: scope,
            mElement: kAudioObjectPropertyElementMain
        )
        guard AudioObjectHasProperty(objectID, &address) else { return nil }
        var value: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        let status = AudioObjectGetPropertyData(objectID, &address, 0, nil, &size, &value)
        guard status == noErr else { return nil }
        return value
    }

    private func getChannelCount(_ deviceID: AudioDeviceID, scope: AudioObjectPropertyScope) -> Int {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreamConfiguration,
            mScope: scope,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(deviceID, &address, 0, nil, &size) == noErr,
              size > 0
        else {
            return 0
        }
        let raw = UnsafeMutableRawPointer.allocate(
            byteCount: Int(size),
            alignment: MemoryLayout<AudioBufferList>.alignment
        )
        defer { raw.deallocate() }
        guard AudioObjectGetPropertyData(deviceID, &address, 0, nil, &size, raw) == noErr else {
            return 0
        }
        let bufferList = UnsafeMutableAudioBufferListPointer(raw.assumingMemoryBound(to: AudioBufferList.self))
        return bufferList.reduce(0) { $0 + Int($1.mNumberChannels) }
    }
}

/// Canonical entry point resolving Skydive's microphone routing decision before opening CoreAudio capture.
/// Supports event-driven CoreAudio HAL route caching so hotkey startup resolves routing in <0.01 ms
/// without blocking on CoreAudio device enumeration or `system_profiler`.
public final class AudioInputRouter: @unchecked Sendable {
    public static let shared = AudioInputRouter()

    private let probe: any AudioHardwareProbing
    private let preferMacMicForNonAppleHeadphones: @Sendable () -> Bool
    private let supportsLiveHALCaching: Bool
    private let lock = NSLock()
    private let listenerQueue = DispatchQueue(label: "com.skydive.audio.router-hal-cache", qos: .utility)
    private var cachedSnapshot: AudioHardwareSnapshot?
    private var cachedDecision: AudioInputRoutingDecision?
    private var isCacheDirty = true
    private var halListenersInstalled = false
    private var halPropertyListeners: [(AudioObjectPropertyAddress, AudioObjectPropertyListenerBlock)] = []
    private var routeChangeObservers: [UUID: @Sendable (AudioInputRoutingDecision) -> Void] = [:]

    public init(
        probe: any AudioHardwareProbing = CoreAudioHardwareProbe(),
        preferMacMicForNonAppleHeadphones: @escaping @Sendable () -> Bool = { AudioInputRoutingPolicy.isEnabled() }
    ) {
        self.probe = probe
        self.preferMacMicForNonAppleHeadphones = preferMacMicForNonAppleHeadphones
        self.supportsLiveHALCaching = (probe is CoreAudioHardwareProbe)
    }

    deinit {
        removeHALListeners()
    }

    public func warmBluetoothVendorCache() {
        probe.warmBluetoothVendorCache()
        invalidateRouteCache()
    }

    /// Registers a background observer notified whenever macOS CoreAudio devices or default input/output
    /// routes change, and activates event-driven HAL caching for `resolveFastRoutingDecision()`.
    @discardableResult
    public func addRouteChangeObserver(
        _ observer: @escaping @Sendable (AudioInputRoutingDecision) -> Void
    ) -> UUID {
        let token = UUID()
        lock.lock()
        routeChangeObservers[token] = observer
        let shouldInstall = supportsLiveHALCaching && !halListenersInstalled
        if shouldInstall {
            halListenersInstalled = true
        }
        lock.unlock()

        if shouldInstall {
            installHALListeners()
        }
        return token
    }

    public func removeRouteChangeObserver(_ token: UUID) {
        lock.lock()
        routeChangeObservers.removeValue(forKey: token)
        lock.unlock()
    }

    /// Invalidates the cached routing decision (e.g. after sleep/wake or Bluetooth vendor cache warmup).
    public func invalidateRouteCache() {
        lock.lock()
        isCacheDirty = true
        lock.unlock()
    }

    /// Returns the cached default output device descriptor without triggering a blocking probe.
    public func cachedDefaultOutputDevice() -> AudioDeviceDescriptor? {
        lock.lock()
        let snap = cachedSnapshot
        lock.unlock()
        return snap?.defaultOutputDevice
    }

    /// Freshly probes hardware and resolves routing (used by tests and explicit recovery retries).
    public func resolveRoutingDecision() -> AudioInputRoutingDecision {
        let snapshot = probe.probeHardwareSnapshot(allowSynchronousBluetoothRefresh: true)
        let decision = AudioInputRoutingPolicy.resolve(
            snapshot: snapshot,
            preferMacMicForNonAppleHeadphones: preferMacMicForNonAppleHeadphones()
        )
        if supportsLiveHALCaching {
            lock.lock()
            cachedSnapshot = snapshot
            cachedDecision = decision
            isCacheDirty = false
            lock.unlock()
        }
        return decision
    }

    /// Zero-stall hotkey fast path:
    /// - Returns the event-driven cached decision in <0.01 ms when live HAL listeners are active and clean
    ///   (verifying clamshell lid state via a ~0.05 ms IOKit read whenever a Bluetooth device is present).
    /// - Falls back to a non-blocking hardware probe (`allowSynchronousBluetoothRefresh: false`, ~1 ms,
    ///   never spawning synchronous `system_profiler`) when cache is cold/dirty or in mock unit tests.
    public func resolveFastRoutingDecision() -> AudioInputRoutingDecision {
        if supportsLiveHALCaching {
            ensureHALListenersInstalled()
            lock.lock()
            let dirty = isCacheDirty
            let snap = cachedSnapshot
            let dec = cachedDecision
            lock.unlock()

            if !dirty, let snap, let dec {
                let hasBluetooth = snap.devices.contains(where: \.isBluetooth)
                if !hasBluetooth {
                    return dec
                }
                let clamshellNow = CoreAudioHardwareProbe.isMacClamshellClosed()
                if clamshellNow == snap.isClamshellClosed {
                    return dec
                }
                let updatedSnap = AudioHardwareSnapshot(
                    devices: snap.devices,
                    defaultInputDeviceID: snap.defaultInputDeviceID,
                    defaultOutputDeviceID: snap.defaultOutputDeviceID,
                    isClamshellClosed: clamshellNow
                )
                let updatedDec = AudioInputRoutingPolicy.resolve(
                    snapshot: updatedSnap,
                    preferMacMicForNonAppleHeadphones: preferMacMicForNonAppleHeadphones()
                )
                lock.lock()
                cachedSnapshot = updatedSnap
                cachedDecision = updatedDec
                isCacheDirty = false
                lock.unlock()
                return updatedDec
            }
        }

        let snapshot = probe.probeHardwareSnapshot(allowSynchronousBluetoothRefresh: false)
        let decision = AudioInputRoutingPolicy.resolve(
            snapshot: snapshot,
            preferMacMicForNonAppleHeadphones: preferMacMicForNonAppleHeadphones()
        )
        if supportsLiveHALCaching {
            lock.lock()
            cachedSnapshot = snapshot
            cachedDecision = decision
            isCacheDirty = false
            lock.unlock()
        }
        return decision
    }

    private func ensureHALListenersInstalled() {
        lock.lock()
        let shouldInstall = supportsLiveHALCaching && !halListenersInstalled
        if shouldInstall {
            halListenersInstalled = true
        }
        lock.unlock()
        if shouldInstall {
            installHALListeners()
        }
    }

    private func installHALListeners() {
        let systemObject = AudioObjectID(kAudioObjectSystemObject)
        let selectors: [AudioObjectPropertySelector] = [
            kAudioHardwarePropertyDefaultInputDevice,
            kAudioHardwarePropertyDefaultOutputDevice,
            kAudioHardwarePropertyDevices,
        ]
        var installed: [(AudioObjectPropertyAddress, AudioObjectPropertyListenerBlock)] = []
        for selector in selectors {
            var address = AudioObjectPropertyAddress(
                mSelector: selector,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
                self?.handleHALHardwareChange()
            }
            if AudioObjectAddPropertyListenerBlock(systemObject, &address, listenerQueue, block) == noErr {
                installed.append((address, block))
            }
        }
        lock.lock()
        halPropertyListeners.append(contentsOf: installed)
        lock.unlock()
    }

    private func removeHALListeners() {
        lock.lock()
        let listeners = halPropertyListeners
        halPropertyListeners.removeAll()
        halListenersInstalled = false
        lock.unlock()

        let systemObject = AudioObjectID(kAudioObjectSystemObject)
        for (var address, block) in listeners {
            _ = AudioObjectRemovePropertyListenerBlock(systemObject, &address, listenerQueue, block)
        }
    }

    private func handleHALHardwareChange() {
        invalidateRouteCache()
        let snapshot = probe.probeHardwareSnapshot(allowSynchronousBluetoothRefresh: false)
        let decision = AudioInputRoutingPolicy.resolve(
            snapshot: snapshot,
            preferMacMicForNonAppleHeadphones: preferMacMicForNonAppleHeadphones()
        )
        lock.lock()
        cachedSnapshot = snapshot
        cachedDecision = decision
        isCacheDirty = false
        let observers = Array(routeChangeObservers.values)
        lock.unlock()

        for observer in observers {
            observer(decision)
        }
    }
}
