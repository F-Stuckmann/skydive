import AVFAudio
import CoreAudio
import Foundation
import XCTest
@testable import SkydiveCore

private struct MockAudioHardwareProbe: AudioHardwareProbing {
    let snapshot: AudioHardwareSnapshot

    func probeHardwareSnapshot() -> AudioHardwareSnapshot {
        snapshot
    }

    func warmBluetoothVendorCache() {}
}

final class AudioInputRoutingTests: XCTestCase {
    private let builtInMic = AudioDeviceDescriptor(
        deviceID: 98,
        name: "MacBook Pro Microphone",
        manufacturer: "Apple Inc.",
        uid: "BuiltInMicrophoneDevice",
        modelUID: "Digital Mic",
        transport: .builtIn,
        inputChannelCount: 3,
        outputChannelCount: 0
    )

    private let builtInSpeakers = AudioDeviceDescriptor(
        deviceID: 91,
        name: "MacBook Pro Speakers",
        manufacturer: "Apple Inc.",
        uid: "BuiltInSpeakerDevice",
        modelUID: "Speaker",
        transport: .builtIn,
        inputChannelCount: 0,
        outputChannelCount: 2
    )

    private let continuityIPhoneMic = AudioDeviceDescriptor(
        deviceID: 118,
        name: "Alex_iPhone Microphone",
        manufacturer: "Apple Inc.",
        uid: "AEACF22A-1734-4EC7-8169-718400000003",
        modelUID: "iPhone Mic",
        transport: .continuity,
        inputChannelCount: 1,
        outputChannelCount: 0
    )

    private let sonyWH1000XM6Input = AudioDeviceDescriptor(
        deviceID: 201,
        name: "WH-1000XM6",
        manufacturer: "Apple Inc.", // macOS BluetoothAudioPlugIn can report Apple Inc. even for Sony!
        uid: "02-00-5E-00-53-A1:input",
        modelUID: "54c f8a",
        transport: .bluetooth,
        inputChannelCount: 1,
        outputChannelCount: 0,
        bluetoothVendorID: 0x054C
    )

    private let sonyWH1000XM6Output = AudioDeviceDescriptor(
        deviceID: 202,
        name: "WH-1000XM6",
        manufacturer: "Apple Inc.",
        uid: "02-00-5E-00-53-A1:output",
        modelUID: "54c f8a",
        transport: .bluetooth,
        inputChannelCount: 0,
        outputChannelCount: 2,
        bluetoothVendorID: 0x054C
    )

    private let airPodsProInput = AudioDeviceDescriptor(
        deviceID: 301,
        name: "AirPods Pro von Alex",
        manufacturer: "Apple Inc.",
        uid: "02-00-5E-00-53-B2:input",
        modelUID: "4c 2024",
        transport: .bluetooth,
        inputChannelCount: 1,
        outputChannelCount: 0,
        bluetoothVendorID: 0x004C
    )

    private let airPodsProOutput = AudioDeviceDescriptor(
        deviceID: 302,
        name: "AirPods Pro von Alex",
        manufacturer: "Apple Inc.",
        uid: "02-00-5E-00-53-B2:output",
        modelUID: "4c 2024",
        transport: .bluetooth,
        inputChannelCount: 0,
        outputChannelCount: 2,
        bluetoothVendorID: 0x004C
    )

    private let usbStudioMic = AudioDeviceDescriptor(
        deviceID: 401,
        name: "Shure MV7",
        manufacturer: "Shure Inc.",
        uid: "AppleUSBAudioEngine:Shure:MV7:1",
        transport: .usb,
        inputChannelCount: 1,
        outputChannelCount: 0
    )

    func testNonAppleBluetoothHeadsetLidOpenBypassesHeadsetMicAndDisablesVPIO() {
        let snapshot = AudioHardwareSnapshot(
            devices: [builtInMic, builtInSpeakers, continuityIPhoneMic, sonyWH1000XM6Input, sonyWH1000XM6Output],
            defaultInputDeviceID: sonyWH1000XM6Input.deviceID,
            defaultOutputDeviceID: sonyWH1000XM6Output.deviceID,
            isClamshellClosed: false
        )

        let decision = AudioInputRoutingPolicy.resolve(snapshot: snapshot)
        XCTAssertEqual(decision.overrideInputDeviceID, builtInMic.deviceID)
        XCTAssertEqual(decision.effectiveInputDevice, builtInMic)
        XCTAssertEqual(decision.bypassedHeadset, sonyWH1000XM6Input)
        XCTAssertFalse(decision.useVoiceProcessing, "VPIO must be disabled so Bluetooth headphones stay in stereo A2DP without ducking")
        XCTAssertFalse(decision.isClamshellClosed)
        XCTAssertTrue(decision.isBypassingBluetoothHeadsetMic)
        XCTAssertEqual(decision.reason, .bypassedNonAppleBluetoothHeadset)
        XCTAssertEqual(decision.menuBarSummary, "MacBook Pro Microphone (bypassing WH-1000XM6)")
    }

    func testNonAppleBluetoothHeadsetClamshellClosedKeepsHeadsetMic() {
        let snapshot = AudioHardwareSnapshot(
            devices: [builtInMic, builtInSpeakers, sonyWH1000XM6Input, sonyWH1000XM6Output],
            defaultInputDeviceID: sonyWH1000XM6Input.deviceID,
            defaultOutputDeviceID: sonyWH1000XM6Output.deviceID,
            isClamshellClosed: true
        )

        let decision = AudioInputRoutingPolicy.resolve(snapshot: snapshot)
        XCTAssertNil(decision.overrideInputDeviceID, "Must NOT override to MacBook mic when lid is closed (hardware-muted in clamshell mode)")
        XCTAssertEqual(decision.effectiveInputDevice, sonyWH1000XM6Input)
        XCTAssertNil(decision.bypassedHeadset)
        XCTAssertTrue(decision.useVoiceProcessing)
        XCTAssertTrue(decision.isClamshellClosed)
        XCTAssertFalse(decision.isBypassingBluetoothHeadsetMic)
        XCTAssertEqual(decision.reason, .clamshellClosedUsingHeadsetMic)
        XCTAssertEqual(decision.menuBarSummary, "WH-1000XM6 (clamshell)")
    }

    func testAppleAirPodsLidOpenKeepsAirPodsMic() {
        let snapshot = AudioHardwareSnapshot(
            devices: [builtInMic, builtInSpeakers, airPodsProInput, airPodsProOutput],
            defaultInputDeviceID: airPodsProInput.deviceID,
            defaultOutputDeviceID: airPodsProOutput.deviceID,
            isClamshellClosed: false
        )

        let decision = AudioInputRoutingPolicy.resolve(snapshot: snapshot)
        XCTAssertNil(decision.overrideInputDeviceID, "Apple AirPods must keep their microphone even when lid is open")
        XCTAssertEqual(decision.effectiveInputDevice, airPodsProInput)
        XCTAssertNil(decision.bypassedHeadset)
        XCTAssertTrue(decision.useVoiceProcessing)
        XCTAssertEqual(decision.reason, .appleHeadphonesKept)
        XCTAssertEqual(decision.menuBarSummary, "AirPods Pro von Alex")
    }

    func testRenamedAppleAirPodsIdentifiedByBluetoothVendorID0x004C() {
        let renamedPods = AudioDeviceDescriptor(
            deviceID: 305,
            name: "Alex's Daily Headphones",
            manufacturer: "",
            uid: "02-00-5E-00-53-B2:input",
            transport: .bluetoothLE,
            inputChannelCount: 1,
            outputChannelCount: 0,
            bluetoothVendorID: 0x004C
        )
        XCTAssertTrue(renamedPods.isAppleBluetoothHeadphones)
        XCTAssertFalse(renamedPods.isNonAppleBluetoothHeadphones)

        let snapshot = AudioHardwareSnapshot(
            devices: [builtInMic, renamedPods],
            defaultInputDeviceID: renamedPods.deviceID,
            defaultOutputDeviceID: renamedPods.deviceID,
            isClamshellClosed: false
        )
        let decision = AudioInputRoutingPolicy.resolve(snapshot: snapshot)
        XCTAssertNil(decision.overrideInputDeviceID)
        XCTAssertEqual(decision.reason, .appleHeadphonesKept)
    }

    func testAirPodsWithoutVendorIDStillIdentifiedByNameFallback() {
        let airPodsNoVendor = AudioDeviceDescriptor(
            deviceID: 306,
            name: "AirPods Max",
            manufacturer: "",
            uid: "AA-BB-CC-DD-EE-FF:input",
            transport: .bluetooth,
            inputChannelCount: 1,
            outputChannelCount: 0,
            bluetoothVendorID: nil
        )
        XCTAssertTrue(airPodsNoVendor.isAppleBluetoothHeadphones)
        XCTAssertFalse(airPodsNoVendor.isNonAppleBluetoothHeadphones)
    }

    func testUnknownNonAppleBluetoothHeadsetWithoutVendorIDStillBypassesToMacMic() {
        // Edge case: third-party BT headset where SPBluetoothDataType has no vendor ID and
        // CoreAudio BluetoothAudioPlugIn reports generic "Apple Inc." or empty manufacturer.
        let ankerUnknown = AudioDeviceDescriptor(
            deviceID: 210,
            name: "Anker Soundcore Q45",
            manufacturer: "Apple Inc.",
            uid: "02-00-5E-00-53-C3:input",
            transport: .bluetooth,
            inputChannelCount: 1,
            outputChannelCount: 0,
            bluetoothVendorID: nil
        )
        XCTAssertFalse(ankerUnknown.isAppleBluetoothHeadphones)
        XCTAssertTrue(ankerUnknown.isNonAppleBluetoothHeadphones)

        let snapshot = AudioHardwareSnapshot(
            devices: [builtInMic, ankerUnknown],
            defaultInputDeviceID: ankerUnknown.deviceID,
            defaultOutputDeviceID: ankerUnknown.deviceID,
            isClamshellClosed: false
        )
        let decision = AudioInputRoutingPolicy.resolve(snapshot: snapshot)
        XCTAssertEqual(decision.overrideInputDeviceID, builtInMic.deviceID)
        XCTAssertFalse(decision.useVoiceProcessing)
        XCTAssertEqual(decision.reason, .bypassedNonAppleBluetoothHeadset)
    }

    func testNonAppleBluetoothOutputWithExplicitUSBMicRespectsUSBMicAndDisablesVPIO() {
        let snapshot = AudioHardwareSnapshot(
            devices: [builtInMic, usbStudioMic, sonyWH1000XM6Input, sonyWH1000XM6Output],
            defaultInputDeviceID: usbStudioMic.deviceID,
            defaultOutputDeviceID: sonyWH1000XM6Output.deviceID,
            isClamshellClosed: false
        )

        let decision = AudioInputRoutingPolicy.resolve(snapshot: snapshot)
        XCTAssertNil(decision.overrideInputDeviceID, "Must not clobber explicit external USB studio microphone")
        XCTAssertEqual(decision.effectiveInputDevice, usbStudioMic)
        XCTAssertFalse(decision.useVoiceProcessing, "Must still disable VPIO so A2DP output on Sony headphones is not ducked or degraded")
        XCTAssertEqual(decision.reason, .nonAppleBluetoothOutputPreservingA2DP)
    }

    func testNonAppleBluetoothOutputWithMacMicAlreadyDefaultDisablesVPIO() {
        let snapshot = AudioHardwareSnapshot(
            devices: [builtInMic, sonyWH1000XM6Input, sonyWH1000XM6Output],
            defaultInputDeviceID: builtInMic.deviceID,
            defaultOutputDeviceID: sonyWH1000XM6Output.deviceID,
            isClamshellClosed: false
        )

        let decision = AudioInputRoutingPolicy.resolve(snapshot: snapshot)
        XCTAssertNil(decision.overrideInputDeviceID)
        XCTAssertEqual(decision.effectiveInputDevice, builtInMic)
        XCTAssertFalse(decision.useVoiceProcessing)
        XCTAssertEqual(decision.reason, .nonAppleBluetoothOutputPreservingA2DP)
    }

    func testDesktopMacWithoutBuiltInMicrophoneFallsBackSafelyToHeadsetMic() {
        // Mac Studio / Mac mini: only iPhone Continuity Mic + Bluetooth headset (no built-in Mac mic).
        let snapshot = AudioHardwareSnapshot(
            devices: [continuityIPhoneMic, sonyWH1000XM6Input, sonyWH1000XM6Output],
            defaultInputDeviceID: sonyWH1000XM6Input.deviceID,
            defaultOutputDeviceID: sonyWH1000XM6Output.deviceID,
            isClamshellClosed: false
        )

        XCTAssertNil(snapshot.builtInMacMicrophone, "Continuity iPhone mic must never be mistaken for built-in Mac mic")
        let decision = AudioInputRoutingPolicy.resolve(snapshot: snapshot)
        XCTAssertNil(decision.overrideInputDeviceID)
        XCTAssertEqual(decision.effectiveInputDevice, sonyWH1000XM6Input)
        XCTAssertEqual(decision.reason, .noBuiltInMicrophoneAvailable)
    }

    func testBuiltInMicSelectionPrefersInternalMacMicOverWiredExternalMic() {
        let wiredExternalMic = AudioDeviceDescriptor(
            deviceID: 50, // lower deviceID than builtInMic (98)
            name: "External Microphone",
            manufacturer: "Apple Inc.",
            uid: "AppleHDAEngineInput:ExternalMic",
            transport: .builtIn,
            inputChannelCount: 1,
            outputChannelCount: 0
        )
        let snapshot = AudioHardwareSnapshot(
            devices: [wiredExternalMic, builtInMic, sonyWH1000XM6Input, sonyWH1000XM6Output],
            defaultInputDeviceID: sonyWH1000XM6Input.deviceID,
            defaultOutputDeviceID: sonyWH1000XM6Output.deviceID,
            isClamshellClosed: false
        )

        let decision = AudioInputRoutingPolicy.resolve(snapshot: snapshot)
        XCTAssertEqual(decision.overrideInputDeviceID, builtInMic.deviceID)
    }

    func testStandardMacBookSpeakersAndMicUsesVPIOUnchanged() {
        let snapshot = AudioHardwareSnapshot(
            devices: [builtInMic, builtInSpeakers],
            defaultInputDeviceID: builtInMic.deviceID,
            defaultOutputDeviceID: builtInSpeakers.deviceID,
            isClamshellClosed: false
        )

        let decision = AudioInputRoutingPolicy.resolve(snapshot: snapshot)
        XCTAssertNil(decision.overrideInputDeviceID)
        XCTAssertEqual(decision.effectiveInputDevice, builtInMic)
        XCTAssertTrue(decision.useVoiceProcessing)
        XCTAssertEqual(decision.reason, .standardDefaultRoute)
    }

    func testEmptyDeviceListAndNilDefaultsDoNotCrash() {
        let snapshot = AudioHardwareSnapshot(
            devices: [],
            defaultInputDeviceID: nil,
            defaultOutputDeviceID: nil,
            isClamshellClosed: false
        )
        let decision = AudioInputRoutingPolicy.resolve(snapshot: snapshot)
        XCTAssertNil(decision.overrideInputDeviceID)
        XCTAssertNil(decision.effectiveInputDevice)
        XCTAssertTrue(decision.useVoiceProcessing)
        XCTAssertEqual(decision.reason, .standardDefaultRoute)
        XCTAssertEqual(decision.menuBarSummary, "System Default")
    }

    func testPreferenceOptOutEnvironmentVariableDisablesBypass() {
        XCTAssertTrue(AudioInputRoutingPolicy.isEnabled(environment: [:]))
        XCTAssertTrue(AudioInputRoutingPolicy.isEnabled(environment: ["SKYDIVE_PREFER_MAC_MIC_FOR_NON_APPLE_HEADPHONES": "true"]))
        XCTAssertFalse(AudioInputRoutingPolicy.isEnabled(environment: ["SKYDIVE_PREFER_MAC_MIC_FOR_NON_APPLE_HEADPHONES": "0"]))
        XCTAssertFalse(AudioInputRoutingPolicy.isEnabled(environment: ["SKYDIVE_PREFER_MAC_MIC_FOR_NON_APPLE_HEADPHONES": "false"]))

        let snapshot = AudioHardwareSnapshot(
            devices: [builtInMic, sonyWH1000XM6Input, sonyWH1000XM6Output],
            defaultInputDeviceID: sonyWH1000XM6Input.deviceID,
            defaultOutputDeviceID: sonyWH1000XM6Output.deviceID,
            isClamshellClosed: false
        )
        let decision = AudioInputRoutingPolicy.resolve(
            snapshot: snapshot,
            preferMacMicForNonAppleHeadphones: false
        )
        XCTAssertNil(decision.overrideInputDeviceID)
        XCTAssertTrue(decision.useVoiceProcessing)
        XCTAssertEqual(decision.reason, .preferenceDisabled)
    }

    func testBluetoothMACNormalizationAndSystemProfilerJSONParsingEdgeCases() throws {
        XCTAssertEqual(
            AudioDeviceDescriptor.normalizedBluetoothMACAddress(fromUID: "02-00-5e-00-53-a1:input"),
            "02:00:5E:00:53:A1"
        )
        XCTAssertEqual(
            AudioDeviceDescriptor.normalizedBluetoothMACAddress(fromUID: "02:00:5E:00:53:B2:output"),
            "02:00:5E:00:53:B2"
        )
        XCTAssertNil(AudioDeviceDescriptor.normalizedBluetoothMACAddress(fromUID: "BuiltInMicrophoneDevice"))
        XCTAssertNil(AudioDeviceDescriptor.normalizedBluetoothMACAddress(fromUID: ""))

        // Malformed / empty JSON returns empty dictionary safely
        XCTAssertEqual(BluetoothVendorIDCache.parseSystemProfilerJSON(Data()), [:])
        XCTAssertEqual(BluetoothVendorIDCache.parseSystemProfilerJSON(Data("not json".utf8)), [:])

        let sampleJSON = """
        {
          "SPBluetoothDataType": [
            {
              "device_connected": [
                {
                  "WH-1000XM6": {
                    "device_address": "02:00:5E:00:53:A1",
                    "device_vendorID": "0x054C"
                  }
                }
              ],
              "device_not_connected": [
                {
                  "AirPods Pro von Alex": {
                    "device_address": "02:00:5E:00:53:B2",
                    "device_vendorID": "0x004C"
                  }
                },
                {
                  "Anker": {
                    "device_address": "02:00:5E:00:53:C3",
                    "device_vendorID": "0x099A"
                  }
                },
                {
                  "Apple Watch": {
                    "device_address": "02:00:5E:00:53:D4"
                  }
                }
              ]
            }
          ]
        }
        """
        let parsed = BluetoothVendorIDCache.parseSystemProfilerJSON(Data(sampleJSON.utf8))
        XCTAssertEqual(parsed["02:00:5E:00:53:A1"], 0x054C)
        XCTAssertEqual(parsed["02:00:5E:00:53:B2"], 0x004C)
        XCTAssertEqual(parsed["02:00:5E:00:53:C3"], 0x099A)
        XCTAssertNil(parsed["02:00:5E:00:53:D4"])

        // Cache deduplicates repeated unknown-MAC reloads cleanly
        final class AtomicCounter: @unchecked Sendable {
            private let lock = NSLock()
            private var value = 0
            func increment() {
                lock.lock()
                value += 1
                lock.unlock()
            }
            var current: Int {
                lock.lock()
                defer { lock.unlock() }
                return value
            }
        }
        let loadCounter = AtomicCounter()
        let cache = BluetoothVendorIDCache {
            loadCounter.increment()
            return parsed
        }
        cache.warmUp()
        cache.warmUp() // second warmUp is a no-op
        XCTAssertEqual(cache.vendorID(forMACAddress: "02-00-5e-00-53-a1"), 0x054C)
        XCTAssertEqual(cache.vendorID(forMACAddress: "02:00:5E:00:53:B2"), 0x004C)
        XCTAssertNil(cache.vendorID(forMACAddress: "11:22:33:44:55:66"))
        XCTAssertNil(cache.vendorID(forMACAddress: "11:22:33:44:55:66")) // does not reload a third time
        XCTAssertEqual(loadCounter.current, 2)
    }

    func testAudioInputRouterAndLiveHardwareProbeSmokeTest() {
        let mockSnapshot = AudioHardwareSnapshot(
            devices: [builtInMic, sonyWH1000XM6Input, sonyWH1000XM6Output],
            defaultInputDeviceID: sonyWH1000XM6Input.deviceID,
            defaultOutputDeviceID: sonyWH1000XM6Output.deviceID,
            isClamshellClosed: false
        )
        let router = AudioInputRouter(probe: MockAudioHardwareProbe(snapshot: mockSnapshot))
        let decision = router.resolveRoutingDecision()
        XCTAssertEqual(decision.overrideInputDeviceID, builtInMic.deviceID)
        XCTAssertFalse(decision.useVoiceProcessing)

        // Smoke test real CoreAudio + IOKit probe on this Mac (must never crash)
        let liveSnapshot = CoreAudioHardwareProbe().probeHardwareSnapshot()
        let liveDecision = AudioInputRoutingPolicy.resolve(snapshot: liveSnapshot)
        XCTAssertFalse(liveDecision.menuBarSummary.isEmpty)
    }

    func testPreferredCaptureEngineModeAndDirectHALTargetDeviceIDAcrossAllRoutes() {
        // 1. Sony WH-1000XM6 default input + lid OPEN -> Direct Input-Only HAL on MacBook Pro Mic
        let sonyOpen = AudioHardwareSnapshot(
            devices: [builtInMic, builtInSpeakers, sonyWH1000XM6Input, sonyWH1000XM6Output],
            defaultInputDeviceID: sonyWH1000XM6Input.deviceID,
            defaultOutputDeviceID: sonyWH1000XM6Output.deviceID,
            isClamshellClosed: false
        )
        let sonyOpenDecision = AudioInputRoutingPolicy.resolve(snapshot: sonyOpen)
        XCTAssertEqual(sonyOpenDecision.preferredCaptureEngineMode, .directInputOnlyHAL)
        XCTAssertEqual(sonyOpenDecision.directHALTargetDeviceID, builtInMic.deviceID)

        // 2. Sony WH-1000XM6 output + USB mic input -> Direct Input-Only HAL on USB mic (zero VPIO ducking)
        let sonyWithUSB = AudioHardwareSnapshot(
            devices: [builtInMic, usbStudioMic, sonyWH1000XM6Input, sonyWH1000XM6Output],
            defaultInputDeviceID: usbStudioMic.deviceID,
            defaultOutputDeviceID: sonyWH1000XM6Output.deviceID,
            isClamshellClosed: false
        )
        let sonyUSBDecision = AudioInputRoutingPolicy.resolve(snapshot: sonyWithUSB)
        XCTAssertEqual(sonyUSBDecision.preferredCaptureEngineMode, .directInputOnlyHAL)
        XCTAssertEqual(sonyUSBDecision.directHALTargetDeviceID, usbStudioMic.deviceID)

        // 3. Sony WH-1000XM6 output + nil default input + lid OPEN -> Direct Input-Only HAL falls back to Mac mic
        let sonyNilInput = AudioHardwareSnapshot(
            devices: [builtInMic, sonyWH1000XM6Output],
            defaultInputDeviceID: nil,
            defaultOutputDeviceID: sonyWH1000XM6Output.deviceID,
            isClamshellClosed: false
        )
        let sonyNilInputDecision = AudioInputRoutingPolicy.resolve(snapshot: sonyNilInput)
        XCTAssertEqual(sonyNilInputDecision.preferredCaptureEngineMode, .directInputOnlyHAL)
        XCTAssertEqual(sonyNilInputDecision.directHALTargetDeviceID, builtInMic.deviceID)
        XCTAssertEqual(sonyNilInputDecision.reason, .nonAppleBluetoothOutputPreservingA2DP)

        // 4. Sony WH-1000XM6 + lid CLOSED (clamshell) -> VPIO on headset mic
        let sonyClosed = AudioHardwareSnapshot(
            devices: [builtInMic, sonyWH1000XM6Input, sonyWH1000XM6Output],
            defaultInputDeviceID: sonyWH1000XM6Input.deviceID,
            defaultOutputDeviceID: sonyWH1000XM6Output.deviceID,
            isClamshellClosed: true
        )
        XCTAssertEqual(AudioInputRoutingPolicy.resolve(snapshot: sonyClosed).preferredCaptureEngineMode, .voiceProcessingEngine)

        // 5. AirPods Pro -> VPIO on AirPods mic
        let airPods = AudioHardwareSnapshot(
            devices: [builtInMic, airPodsProInput, airPodsProOutput],
            defaultInputDeviceID: airPodsProInput.deviceID,
            defaultOutputDeviceID: airPodsProOutput.deviceID,
            isClamshellClosed: false
        )
        XCTAssertEqual(AudioInputRoutingPolicy.resolve(snapshot: airPods).preferredCaptureEngineMode, .voiceProcessingEngine)

        // 6. Standard MacBook Speakers -> VPIO
        let speakers = AudioHardwareSnapshot(
            devices: [builtInMic, builtInSpeakers],
            defaultInputDeviceID: builtInMic.deviceID,
            defaultOutputDeviceID: builtInSpeakers.deviceID,
            isClamshellClosed: false
        )
        XCTAssertEqual(AudioInputRoutingPolicy.resolve(snapshot: speakers).preferredCaptureEngineMode, .voiceProcessingEngine)
    }

    func testPrewarmAndStopNeverRetainIdleAudioEngineOrVPIOAggregate() {
        // Speakers route (VPIO when active): prewarm must NEVER leave an idle AVAudioEngine/CADefaultDeviceAggregate alive
        let speakersSnapshot = AudioHardwareSnapshot(
            devices: [builtInMic, builtInSpeakers],
            defaultInputDeviceID: builtInMic.deviceID,
            defaultOutputDeviceID: builtInSpeakers.deviceID,
            isClamshellClosed: false
        )
        let speakersCapture = VoiceProcessingAudioCapture(
            router: AudioInputRouter(probe: MockAudioHardwareProbe(snapshot: speakersSnapshot))
        )
        speakersCapture.prewarm()
        XCTAssertFalse(
            speakersCapture.isHoldingIdleAudioEngine,
            "Idle VPIO AVAudioEngine must never persist after prewarm() or it hijacks Bluetooth headphones connected later"
        )
        XCTAssertNil(speakersCapture.activeCaptureEngineMode)
        XCTAssertEqual(speakersCapture.currentRoutingDecision?.reason, .standardDefaultRoute)
        speakersCapture.stop()
        speakersCapture.stop() // idempotent
        XCTAssertFalse(speakersCapture.isHoldingIdleAudioEngine)

        // Sony WH-1000XM6 route: prewarm resolves direct HAL decision without instantiating AVAudioEngine
        let sonySnapshot = AudioHardwareSnapshot(
            devices: [builtInMic, sonyWH1000XM6Input, sonyWH1000XM6Output],
            defaultInputDeviceID: sonyWH1000XM6Input.deviceID,
            defaultOutputDeviceID: sonyWH1000XM6Output.deviceID,
            isClamshellClosed: false
        )
        let sonyCapture = VoiceProcessingAudioCapture(
            router: AudioInputRouter(probe: MockAudioHardwareProbe(snapshot: sonySnapshot))
        )
        sonyCapture.prewarm()
        XCTAssertFalse(sonyCapture.isHoldingIdleAudioEngine)
        XCTAssertNil(sonyCapture.activeCaptureEngineMode)
        XCTAssertEqual(sonyCapture.currentRoutingDecision?.preferredCaptureEngineMode, .directInputOnlyHAL)
        XCTAssertEqual(sonyCapture.currentRoutingDecision?.directHALTargetDeviceID, builtInMic.deviceID)
    }

    func testDirectHALAudioInputCaptureRejectsInvalidAndNonExistentDeviceIDs() {
        XCTAssertThrowsError(try DirectHALAudioInputCapture(deviceID: 0) { _ in }) { error in
            XCTAssertTrue(error is SpeechInputError)
        }
        XCTAssertThrowsError(try DirectHALAudioInputCapture(deviceID: AudioDeviceID(kAudioObjectUnknown)) { _ in }) { error in
            XCTAssertTrue(error is SpeechInputError)
        }
        XCTAssertThrowsError(try DirectHALAudioInputCapture(deviceID: AudioDeviceID(0x7FFF_FFFE)) { _ in }) { error in
            XCTAssertTrue(error is SpeechInputError)
        }
    }

    func testCaptureEngineModeRespectsEchoCancellationFlagAndForceEnvOverride() {
        // Environment flag parsing edge cases
        XCTAssertFalse(AudioInputRoutingPolicy.forceVoiceProcessingAEC(environment: [:]))
        XCTAssertFalse(AudioInputRoutingPolicy.forceVoiceProcessingAEC(environment: ["SKYDIVE_FORCE_VPIO_AEC": ""]))
        XCTAssertFalse(AudioInputRoutingPolicy.forceVoiceProcessingAEC(environment: ["SKYDIVE_FORCE_VPIO_AEC": "0"]))
        XCTAssertFalse(AudioInputRoutingPolicy.forceVoiceProcessingAEC(environment: ["SKYDIVE_FORCE_VPIO_AEC": "false"]))
        XCTAssertTrue(AudioInputRoutingPolicy.forceVoiceProcessingAEC(environment: ["SKYDIVE_FORCE_VPIO_AEC": "1"]))
        XCTAssertTrue(AudioInputRoutingPolicy.forceVoiceProcessingAEC(environment: ["SKYDIVE_FORCE_VPIO_AEC": "TRUE"]))
        XCTAssertTrue(AudioInputRoutingPolicy.forceVoiceProcessingAEC(environment: ["SKYDIVE_FORCE_VPIO_AEC": "on"]))

        // 1. Standard MacBook Speakers + Built-in Mic:
        //    Hotkey dictation (requireEchoCancellation=false) -> Direct Input-Only HAL (~32-42 ms)
        //    Mode 2 Live Hands-Free (requireEchoCancellation=true) -> VPIO AEC
        let speakersDecision = AudioInputRoutingPolicy.resolve(snapshot: AudioHardwareSnapshot(
            devices: [builtInMic, builtInSpeakers],
            defaultInputDeviceID: builtInMic.deviceID,
            defaultOutputDeviceID: builtInSpeakers.deviceID,
            isClamshellClosed: false
        ))
        XCTAssertEqual(speakersDecision.captureEngineMode(requireEchoCancellation: false, forceVoiceProcessingAEC: false), .directInputOnlyHAL)
        XCTAssertEqual(speakersDecision.captureEngineMode(requireEchoCancellation: true, forceVoiceProcessingAEC: false), .voiceProcessingEngine)
        XCTAssertEqual(speakersDecision.captureEngineMode(requireEchoCancellation: false, forceVoiceProcessingAEC: true), .voiceProcessingEngine)

        // 2. Non-Apple Bluetooth (Sony WH-1000XM6, lid open): ALWAYS Direct Input-Only HAL even if AEC or force flag is true!
        let sonyOpenDecision = AudioInputRoutingPolicy.resolve(snapshot: AudioHardwareSnapshot(
            devices: [builtInMic, builtInSpeakers, sonyWH1000XM6Input, sonyWH1000XM6Output],
            defaultInputDeviceID: sonyWH1000XM6Input.deviceID,
            defaultOutputDeviceID: sonyWH1000XM6Output.deviceID,
            isClamshellClosed: false
        ))
        XCTAssertEqual(sonyOpenDecision.captureEngineMode(requireEchoCancellation: false, forceVoiceProcessingAEC: false), .directInputOnlyHAL)
        XCTAssertEqual(sonyOpenDecision.captureEngineMode(requireEchoCancellation: true, forceVoiceProcessingAEC: false), .directInputOnlyHAL)
        XCTAssertEqual(sonyOpenDecision.captureEngineMode(requireEchoCancellation: true, forceVoiceProcessingAEC: true), .directInputOnlyHAL)

        // 3. AirPods Pro: Direct HAL for fast hotkey dictation, VPIO when AEC is requested
        let airPodsDecision = AudioInputRoutingPolicy.resolve(snapshot: AudioHardwareSnapshot(
            devices: [builtInMic, airPodsProInput, airPodsProOutput],
            defaultInputDeviceID: airPodsProInput.deviceID,
            defaultOutputDeviceID: airPodsProOutput.deviceID,
            isClamshellClosed: false
        ))
        XCTAssertEqual(airPodsDecision.captureEngineMode(requireEchoCancellation: false, forceVoiceProcessingAEC: false), .directInputOnlyHAL)
        XCTAssertEqual(airPodsDecision.captureEngineMode(requireEchoCancellation: true, forceVoiceProcessingAEC: false), .voiceProcessingEngine)

        // 4. Empty / unknown default input device (nil directHALTargetDeviceID) falls back cleanly to VPIO
        let emptyDecision = AudioInputRoutingPolicy.resolve(snapshot: AudioHardwareSnapshot(
            devices: [],
            defaultInputDeviceID: nil,
            defaultOutputDeviceID: nil,
            isClamshellClosed: false
        ))
        XCTAssertNil(emptyDecision.directHALTargetDeviceID)
        XCTAssertEqual(emptyDecision.captureEngineMode(requireEchoCancellation: false, forceVoiceProcessingAEC: false), .voiceProcessingEngine)
    }

    func testStandbyDirectHALPreinitializationEligibilityAcrossRoutesAndEdgeCases() {
        // Built-in Mac mic -> eligible for stopped standby pre-initialization
        let builtInDecision = AudioInputRoutingPolicy.resolve(snapshot: AudioHardwareSnapshot(
            devices: [builtInMic, builtInSpeakers],
            defaultInputDeviceID: builtInMic.deviceID,
            defaultOutputDeviceID: builtInSpeakers.deviceID,
            isClamshellClosed: false
        ))
        XCTAssertTrue(builtInDecision.canPreinitializeStandbyDirectHAL)

        // USB studio mic -> eligible for stopped standby pre-initialization
        let usbDecision = AudioInputRoutingPolicy.resolve(snapshot: AudioHardwareSnapshot(
            devices: [builtInMic, usbStudioMic, builtInSpeakers],
            defaultInputDeviceID: usbStudioMic.deviceID,
            defaultOutputDeviceID: builtInSpeakers.deviceID,
            isClamshellClosed: false
        ))
        XCTAssertTrue(usbDecision.canPreinitializeStandbyDirectHAL)

        // Sony WH-1000XM6 (lid open, bypassed to built-in Mac mic) -> eligible (targets local Mac mic, zero BT touch)
        let sonyBypassDecision = AudioInputRoutingPolicy.resolve(snapshot: AudioHardwareSnapshot(
            devices: [builtInMic, sonyWH1000XM6Input, sonyWH1000XM6Output],
            defaultInputDeviceID: sonyWH1000XM6Input.deviceID,
            defaultOutputDeviceID: sonyWH1000XM6Output.deviceID,
            isClamshellClosed: false
        ))
        XCTAssertTrue(sonyBypassDecision.canPreinitializeStandbyDirectHAL)

        // AirPods Pro (Bluetooth input) -> MUST NOT pre-initialize idle standby AUHAL
        let airPodsDecision = AudioInputRoutingPolicy.resolve(snapshot: AudioHardwareSnapshot(
            devices: [builtInMic, airPodsProInput, airPodsProOutput],
            defaultInputDeviceID: airPodsProInput.deviceID,
            defaultOutputDeviceID: airPodsProOutput.deviceID,
            isClamshellClosed: false
        ))
        XCTAssertFalse(airPodsDecision.canPreinitializeStandbyDirectHAL)

        // Sony WH-1000XM6 (clamshell closed -> Bluetooth input) -> MUST NOT pre-initialize idle standby AUHAL
        let sonyClosedDecision = AudioInputRoutingPolicy.resolve(snapshot: AudioHardwareSnapshot(
            devices: [builtInMic, sonyWH1000XM6Input, sonyWH1000XM6Output],
            defaultInputDeviceID: sonyWH1000XM6Input.deviceID,
            defaultOutputDeviceID: sonyWH1000XM6Output.deviceID,
            isClamshellClosed: true
        ))
        XCTAssertFalse(sonyClosedDecision.canPreinitializeStandbyDirectHAL)

        // Invalid / zero / unknown device IDs -> MUST NOT pre-initialize
        let zeroIDDevice = AudioDeviceDescriptor(
            deviceID: 0,
            name: "Invalid",
            transport: .builtIn,
            inputChannelCount: 1,
            outputChannelCount: 0
        )
        let zeroDecision = AudioInputRoutingPolicy.resolve(snapshot: AudioHardwareSnapshot(
            devices: [zeroIDDevice],
            defaultInputDeviceID: 0,
            defaultOutputDeviceID: nil,
            isClamshellClosed: false
        ))
        XCTAssertFalse(zeroDecision.canPreinitializeStandbyDirectHAL)

        // Permission-denied capture must never pre-initialize hardware standby
        let unauthorizedCapture = VoiceProcessingAudioCapture(
            router: AudioInputRouter(probe: MockAudioHardwareProbe(snapshot: AudioHardwareSnapshot(
                devices: [builtInMic, builtInSpeakers],
                defaultInputDeviceID: builtInMic.deviceID,
                defaultOutputDeviceID: builtInSpeakers.deviceID,
                isClamshellClosed: false
            ))),
            canPreinitializeHardwareMic: { false }
        )
        unauthorizedCapture.prewarm()
        XCTAssertFalse(unauthorizedCapture.hasStandbyDirectHALCapture)
        XCTAssertFalse(unauthorizedCapture.isStandbyDirectHALRunning)
        XCTAssertFalse(unauthorizedCapture.isHoldingIdleAudioEngine)

        // Bluetooth route must never hold a standby AUHAL even when mic permission is authorized
        let airPodsCapture = VoiceProcessingAudioCapture(
            router: AudioInputRouter(probe: MockAudioHardwareProbe(snapshot: AudioHardwareSnapshot(
                devices: [builtInMic, airPodsProInput, airPodsProOutput],
                defaultInputDeviceID: airPodsProInput.deviceID,
                defaultOutputDeviceID: airPodsProOutput.deviceID,
                isClamshellClosed: false
            ))),
            canPreinitializeHardwareMic: { true }
        )
        airPodsCapture.prewarm()
        XCTAssertFalse(airPodsCapture.hasStandbyDirectHALCapture)
        XCTAssertFalse(airPodsCapture.isStandbyDirectHALRunning)
        XCTAssertFalse(airPodsCapture.isHoldingIdleAudioEngine)
    }

    func testBluetoothVendorIDCacheNonBlockingFastPathNeverStallsHotkey() {
        let releaseLoader = DispatchSemaphore(value: 0)
        let loaderStarted = DispatchSemaphore(value: 0)
        let loaderFinished = expectation(description: "Background vendor cache load finished")

        final class Counter: @unchecked Sendable {
            private let lock = NSLock()
            private var n = 0
            func inc() { lock.lock(); n += 1; lock.unlock() }
            var val: Int { lock.lock(); defer { lock.unlock() }; return n }
        }
        let invocations = Counter()
        let cache = BluetoothVendorIDCache {
            invocations.inc()
            loaderStarted.signal()
            _ = releaseLoader.wait(timeout: .now() + 5.0)
            DispatchQueue.global().async { loaderFinished.fulfill() }
            return ["02:00:5E:00:53:A1": 0x054C]
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        let immediateResult = cache.vendorID(
            forMACAddress: "02-00-5E-00-53-A1",
            allowSynchronousRefresh: false
        )
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

        XCTAssertNil(immediateResult, "Cold non-blocking lookup must return immediately without stalling")
        XCTAssertLessThan(elapsedMs, 50.0, "Non-blocking vendor lookup must never stall on slow loader")
        XCTAssertEqual(loaderStarted.wait(timeout: .now() + 2.0), .success)

        // A second concurrent lookup while refresh is in-flight must NOT spawn a duplicate loader
        XCTAssertNil(cache.vendorID(forMACAddress: "AA:BB:CC:DD:EE:FF", allowSynchronousRefresh: false))
        XCTAssertEqual(invocations.val, 1)

        releaseLoader.signal()
        wait(for: [loaderFinished], timeout: 3.0)

        // Wait briefly for lock release after loader returns, then verify cached value is served synchronously
        let deadline = Date().addingTimeInterval(1.0)
        var resolved: UInt16?
        while Date() < deadline {
            if let v = cache.vendorID(forMACAddress: "02:00:5E:00:53:A1", allowSynchronousRefresh: false) {
                resolved = v
                break
            }
            Thread.sleep(forTimeInterval: 0.005)
        }
        XCTAssertEqual(resolved, 0x054C)
    }

    func testDirectHALStandbyPauseResumeAndPostDisposalErrorPath() throws {
        // Exercise real local non-Bluetooth mic standby lifecycle if one is present on this Mac.
        let liveSnapshot = CoreAudioHardwareProbe().probeHardwareSnapshot(allowSynchronousBluetoothRefresh: false)
        guard let localMic = liveSnapshot.builtInMacMicrophone else {
            return
        }

        let hal = try DirectHALAudioInputCapture(deviceID: localMic.deviceID)
        XCTAssertFalse(hal.isRunning, "Pre-initialized standby AUHAL must NOT run IOProc until start()")
        XCTAssertTrue(hal.isHardwareDeviceAndFormatHealthy())

        let initialSnap = hal.currentStreamHealthSnapshot()
        XCTAssertEqual(initialSnap.deliveredBuffers, 0)
        XCTAssertEqual(initialSnap.nonSilentBuffers, 0)
        XCTAssertEqual(initialSnap.renderErrors, 0)
        XCTAssertEqual(initialSnap.converterErrors, 0)
        XCTAssertTrue(initialSnap.isDeviceAlive)
        XCTAssertTrue(initialSnap.formatMatchesInitialized)

        // Calling pause() when not running is an idempotent no-op
        hal.pause()
        XCTAssertFalse(hal.isRunning)

        // Full disposal prevents subsequent start(onBuffer:) calls cleanly
        hal.stop()
        XCTAssertFalse(hal.isRunning)
        XCTAssertFalse(hal.isHardwareDeviceAndFormatHealthy())
        let disposedSnap = hal.currentStreamHealthSnapshot()
        XCTAssertFalse(disposedSnap.isDeviceAlive)
        XCTAssertFalse(disposedSnap.formatMatchesInitialized)
        XCTAssertThrowsError(try hal.start(onBuffer: { _ in })) { error in
            XCTAssertTrue(error is SpeechInputError)
        }
    }

    func testAudioCaptureLivenessEvaluatorAirPodsStallRecoveryAndVPIOFallback() {
        let policy = AudioCaptureLivenessPolicy.forRoute(isBluetoothInput: true)
        XCTAssertEqual(policy.noFramesTimeoutSeconds, 0.8)
        XCTAssertEqual(policy.allZeroSilenceTimeoutSeconds, 2.0)
        XCTAssertEqual(policy.maxNoFramesRecoveries, 2)
        XCTAssertEqual(policy.maxAllZeroRecoveries, 1)

        // Healthy stream once format is valid and non-silent buffers arrive
        XCTAssertEqual(
            AudioCaptureLivenessEvaluator.evaluate(
                elapsedSeconds: 0.25,
                deliveredBuffers: 5,
                nonSilentBuffers: 1,
                formatHealthy: true,
                isBluetoothInput: true,
                useVoiceProcessing: true,
                engineMode: .directInputOnlyHAL,
                deviceName: "AirPods Pro",
                noFramesRecoveryAttempts: 0,
                allZeroRecoveryAttempts: 0,
                policy: policy
            ),
            .healthy
        )

        // Waiting before 0.8s timeout with 0 frames
        XCTAssertEqual(
            AudioCaptureLivenessEvaluator.evaluate(
                elapsedSeconds: 0.5,
                deliveredBuffers: 0,
                nonSilentBuffers: 0,
                formatHealthy: true,
                isBluetoothInput: true,
                useVoiceProcessing: true,
                engineMode: .directInputOnlyHAL,
                deviceName: "AirPods Pro",
                noFramesRecoveryAttempts: 0,
                allZeroRecoveryAttempts: 0,
                policy: policy
            ),
            .waiting
        )

        // 0 frames past timeout: attempt 0 -> rebuildCapture, attempt 1 -> fallbackToVPIO, attempt 2 -> fatalStall
        guard case .rebuildCapture = AudioCaptureLivenessEvaluator.evaluate(
            elapsedSeconds: 0.85,
            deliveredBuffers: 0,
            nonSilentBuffers: 0,
            formatHealthy: true,
            isBluetoothInput: true,
            useVoiceProcessing: true,
            engineMode: .directInputOnlyHAL,
            deviceName: "AirPods Pro",
            noFramesRecoveryAttempts: 0,
            allZeroRecoveryAttempts: 0,
            policy: policy
        ) else { return XCTFail("Expected rebuildCapture on first AirPods stall") }

        guard case .fallbackToVPIO = AudioCaptureLivenessEvaluator.evaluate(
            elapsedSeconds: 0.85,
            deliveredBuffers: 0,
            nonSilentBuffers: 0,
            formatHealthy: true,
            isBluetoothInput: true,
            useVoiceProcessing: true,
            engineMode: .directInputOnlyHAL,
            deviceName: "AirPods Pro",
            noFramesRecoveryAttempts: 1,
            allZeroRecoveryAttempts: 0,
            policy: policy
        ) else { return XCTFail("Expected fallbackToVPIO on second AirPods stall") }

        guard case .fatalStall = AudioCaptureLivenessEvaluator.evaluate(
            elapsedSeconds: 0.85,
            deliveredBuffers: 0,
            nonSilentBuffers: 0,
            formatHealthy: true,
            isBluetoothInput: true,
            useVoiceProcessing: true,
            engineMode: .directInputOnlyHAL,
            deviceName: "AirPods Pro",
            noFramesRecoveryAttempts: 2,
            allZeroRecoveryAttempts: 0,
            policy: policy
        ) else { return XCTFail("Expected fatalStall when AirPods recoveries are exhausted") }

        // Format drift triggers rebuild -> VPIO fallback -> fatalStall even when buffers were delivered
        guard case .rebuildCapture = AudioCaptureLivenessEvaluator.evaluate(
            elapsedSeconds: 0.1,
            deliveredBuffers: 10,
            nonSilentBuffers: 10,
            formatHealthy: false,
            isBluetoothInput: true,
            useVoiceProcessing: true,
            engineMode: .directInputOnlyHAL,
            deviceName: "AirPods Pro",
            noFramesRecoveryAttempts: 0,
            allZeroRecoveryAttempts: 0,
            policy: policy
        ) else { return XCTFail("Expected rebuildCapture on format drift attempt 0") }

        guard case .fallbackToVPIO = AudioCaptureLivenessEvaluator.evaluate(
            elapsedSeconds: 0.1,
            deliveredBuffers: 10,
            nonSilentBuffers: 10,
            formatHealthy: false,
            isBluetoothInput: true,
            useVoiceProcessing: true,
            engineMode: .directInputOnlyHAL,
            deviceName: "AirPods Pro",
            noFramesRecoveryAttempts: 1,
            allZeroRecoveryAttempts: 0,
            policy: policy
        ) else { return XCTFail("Expected fallbackToVPIO on format drift attempt 1") }

        guard case .fatalStall = AudioCaptureLivenessEvaluator.evaluate(
            elapsedSeconds: 0.1,
            deliveredBuffers: 10,
            nonSilentBuffers: 10,
            formatHealthy: false,
            isBluetoothInput: true,
            useVoiceProcessing: true,
            engineMode: .directInputOnlyHAL,
            deviceName: "AirPods Pro",
            noFramesRecoveryAttempts: 2,
            allZeroRecoveryAttempts: 0,
            policy: policy
        ) else { return XCTFail("Expected fatalStall on format drift attempt 2") }

        // All-zero digital silence: wait before 2.0s, rebuild once, then warnSilentOnly (never fatalStall)
        XCTAssertEqual(
            AudioCaptureLivenessEvaluator.evaluate(
                elapsedSeconds: 1.5,
                deliveredBuffers: 40,
                nonSilentBuffers: 0,
                formatHealthy: true,
                isBluetoothInput: true,
                useVoiceProcessing: true,
                engineMode: .directInputOnlyHAL,
                deviceName: "AirPods Pro",
                noFramesRecoveryAttempts: 0,
                allZeroRecoveryAttempts: 0,
                policy: policy
            ),
            .waiting
        )

        guard case .rebuildCapture = AudioCaptureLivenessEvaluator.evaluate(
            elapsedSeconds: 2.1,
            deliveredBuffers: 40,
            nonSilentBuffers: 0,
            formatHealthy: true,
            isBluetoothInput: true,
            useVoiceProcessing: true,
            engineMode: .directInputOnlyHAL,
            deviceName: "AirPods Pro",
            noFramesRecoveryAttempts: 0,
            allZeroRecoveryAttempts: 0,
            policy: policy
        ) else { return XCTFail("Expected rebuildCapture on first Bluetooth all-zero silence timeout") }

        guard case .warnSilentOnly = AudioCaptureLivenessEvaluator.evaluate(
            elapsedSeconds: 2.1,
            deliveredBuffers: 40,
            nonSilentBuffers: 0,
            formatHealthy: true,
            isBluetoothInput: true,
            useVoiceProcessing: true,
            engineMode: .directInputOnlyHAL,
            deviceName: "AirPods Pro",
            noFramesRecoveryAttempts: 0,
            allZeroRecoveryAttempts: 1,
            policy: policy
        ) else { return XCTFail("Expected warnSilentOnly after Bluetooth all-zero silence rebuild") }
    }

    func testAudioCaptureLivenessEvaluatorNeverFallsBackToVPIOForNonAppleBluetoothA2DPBypass() {
        let localPolicy = AudioCaptureLivenessPolicy.forRoute(isBluetoothInput: false)
        XCTAssertEqual(localPolicy.maxAllZeroRecoveries, 0)

        // When useVoiceProcessing == false (e.g. Sony A2DP bypass) or non-BT input, never emit fallbackToVPIO
        for attempt in 0..<2 {
            let verdict = AudioCaptureLivenessEvaluator.evaluate(
                elapsedSeconds: 2.0,
                deliveredBuffers: 0,
                nonSilentBuffers: 0,
                formatHealthy: true,
                isBluetoothInput: true,
                useVoiceProcessing: false,
                engineMode: .directInputOnlyHAL,
                deviceName: "MacBook Pro Microphone",
                noFramesRecoveryAttempts: attempt,
                allZeroRecoveryAttempts: 0,
                policy: localPolicy
            )
            guard case .rebuildCapture = verdict else {
                return XCTFail("Expected rebuildCapture (never fallbackToVPIO) at attempt \(attempt), got \(verdict)")
            }
        }

        let exhausted = AudioCaptureLivenessEvaluator.evaluate(
            elapsedSeconds: 2.0,
            deliveredBuffers: 0,
            nonSilentBuffers: 0,
            formatHealthy: true,
            isBluetoothInput: false,
            useVoiceProcessing: false,
            engineMode: .directInputOnlyHAL,
            deviceName: "MacBook Pro Microphone",
            noFramesRecoveryAttempts: 2,
            allZeroRecoveryAttempts: 0,
            policy: localPolicy
        )
        guard case .fatalStall = exhausted else {
            return XCTFail("Expected fatalStall when non-BT recoveries are exhausted, got \(exhausted)")
        }

        // Local muted mic (all-zero silence past 3.0s) warns immediately without rebuilding
        let silentLocal = AudioCaptureLivenessEvaluator.evaluate(
            elapsedSeconds: 3.1,
            deliveredBuffers: 60,
            nonSilentBuffers: 0,
            formatHealthy: true,
            isBluetoothInput: false,
            useVoiceProcessing: true,
            engineMode: .directInputOnlyHAL,
            deviceName: "MacBook Pro Microphone",
            noFramesRecoveryAttempts: 0,
            allZeroRecoveryAttempts: 0,
            policy: localPolicy
        )
        guard case .warnSilentOnly = silentLocal else {
            return XCTFail("Expected warnSilentOnly on muted local mic, got \(silentLocal)")
        }
    }

    func testDirectHALBufferHasNonZeroAudioEdgeCases() throws {
        let format = try XCTUnwrap(AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000, channels: 1, interleaved: false))

        // Empty buffer (frameLength == 0)
        let emptyBuf = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 16))
        emptyBuf.frameLength = 0
        XCTAssertFalse(DirectHALAudioInputCapture.bufferHasNonZeroAudio(emptyBuf))

        // All zeros
        let zeroBuf = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 16))
        zeroBuf.frameLength = 16
        for i in 0..<16 { zeroBuf.floatChannelData![0][i] = 0 }
        XCTAssertFalse(DirectHALAudioInputCapture.bufferHasNonZeroAudio(zeroBuf))

        // Sub-threshold epsilon
        let tinyBuf = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 16))
        tinyBuf.frameLength = 16
        for i in 0..<16 { tinyBuf.floatChannelData![0][i] = 1e-7 }
        XCTAssertFalse(DirectHALAudioInputCapture.bufferHasNonZeroAudio(tinyBuf))

        // Non-finite values alone must return false
        let nanBuf = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 16))
        nanBuf.frameLength = 16
        for i in 0..<16 { nanBuf.floatChannelData![0][i] = 0 }
        nanBuf.floatChannelData![0][0] = .nan
        nanBuf.floatChannelData![0][5] = .infinity
        nanBuf.floatChannelData![0][10] = -.infinity
        XCTAssertFalse(DirectHALAudioInputCapture.bufferHasNonZeroAudio(nanBuf))

        // Single finite sample above threshold at final frame index
        let signalBuf = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 16))
        signalBuf.frameLength = 16
        for i in 0..<16 { signalBuf.floatChannelData![0][i] = 0 }
        signalBuf.floatChannelData![0][15] = 0.01
        XCTAssertTrue(DirectHALAudioInputCapture.bufferHasNonZeroAudio(signalBuf))
    }

    @MainActor
    func testOrchestratorRequestsAECOnlyInLiveHandsFreeModeNotHotkeyMode() async {
        actor RecordingSpeechInput: SpeechInputBackend {
            nonisolated let backendName = "Mock-AEC-Probe"
            private(set) var recordedAECFlags: [Bool] = []

            func startListening(
                onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
            ) async throws {
                try await startListening(
                    captureMode: .continuousVAD,
                    requireEchoCancellation: false,
                    onEvent: onEvent
                )
            }

            func startListening(
                captureMode: SpeechCaptureMode,
                requireEchoCancellation: Bool,
                onEvent: @escaping @Sendable (SpeechInputEvent) -> Void
            ) async throws {
                _ = (captureMode, onEvent)
                recordedAECFlags.append(requireEchoCancellation)
            }

            func stopListening() async {}
        }

        struct MinimalBackend: StochasticModelBackend {
            let backendName = "Mock"
            func checkHealth() async -> StochasticBackendStatus {
                StochasticBackendStatus(backendName: backendName, isAvailable: true, detail: "ok", activeModel: "mock")
            }
            func generateStructured<T: StructuredGenerable>(
                _ type: T.Type,
                request: StochasticGenerationRequest
            ) async throws -> T {
                throw StochasticBackendError.backendUnavailable("unused")
            }
        }

        actor SilentSpeechOutput: SpeechOutputBackend {
            nonisolated let backendName = "SilentMock"
            var isSpeaking: Bool { false }
            func speak(_ text: String, rate: Float?) async {}
            func stopImmediately() async {}
        }

        let probeInput = RecordingSpeechInput()
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-aec-mode-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let orchestrator = SkydiveOrchestrator(
            backend: MinimalBackend(),
            speechInput: probeInput,
            speechOutput: SilentSpeechOutput(),
            flightRecorder: InteractionFlightRecorder(rootDirectory: tempDir),
            initialMode: .guidedHotkey,
            initialDeliveryMode: .directCursorDictation,
            initialSpeechRefinementEnabled: false
        )

        // 1. Mode 1 (Guided Hotkey) press -> requireEchoCancellation MUST be false (fast Direct HAL)
        await orchestrator.handlePrimaryHotkey()
        let afterHotkey = await probeInput.recordedAECFlags
        XCTAssertEqual(afterHotkey, [false])
        await orchestrator.handlePrimaryHotkey() // stop

        // 2. Mode 2 (Live Hands-Free) -> requireEchoCancellation MUST be true (VPIO AEC for TTS barge-in)
        await orchestrator.setMode(.liveHandsFree)
        let afterHandsFree = await probeInput.recordedAECFlags
        XCTAssertEqual(afterHandsFree, [false, true])
        await orchestrator.setMode(.guidedHotkey)
    }
}
