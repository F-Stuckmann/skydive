import Darwin
import Foundation
import IOKit
#if canImport(Metal)
import Metal
#endif

// MARK: - Hardware Profile, Roofline Specs & System Pressure Snapshots

/// Theoretical Apple Silicon roofline specifications used to compute achieved bandwidth & TOPS utilization.
public struct AppleSiliconRooflineSpecs: Codable, Sendable, Equatable {
    public let theoreticalMemoryBandwidthGBs: Double
    public let theoreticalANETops: Double
    public let estimatedGPUCoreCount: Int?
    public let estimatedGPUFP16TFLOPS: Double?
    /// `"exact_sku"`, `"family_estimate"`, or `"unknown"`.
    public let specConfidence: String

    public init(
        theoreticalMemoryBandwidthGBs: Double,
        theoreticalANETops: Double,
        estimatedGPUCoreCount: Int? = nil,
        estimatedGPUFP16TFLOPS: Double? = nil,
        specConfidence: String
    ) {
        self.theoreticalMemoryBandwidthGBs = theoreticalMemoryBandwidthGBs
        self.theoreticalANETops = theoreticalANETops
        self.estimatedGPUCoreCount = estimatedGPUCoreCount
        self.estimatedGPUFP16TFLOPS = estimatedGPUFP16TFLOPS
        self.specConfidence = specConfidence
    }

    public static let unknown = AppleSiliconRooflineSpecs(
        theoreticalMemoryBandwidthGBs: 0,
        theoreticalANETops: 0,
        estimatedGPUCoreCount: nil,
        estimatedGPUFP16TFLOPS: nil,
        specConfidence: "unknown"
    )
}

/// Static hardware & build profile attached to session headers for cross-machine comparisons (e.g. M4 vs M4 Max).
public struct SkydiveHardwareProfile: Codable, Sendable, Equatable {
    public let chipName: String
    public let modelIdentifier: String
    public let physicalMemoryGB: Double
    public let logicalCPUCount: Int
    public let performanceCoreCount: Int
    public let efficiencyCoreCount: Int
    public let gpuName: String?
    public let gpuCoreCount: Int?
    public let gpuRecommendedMaxWorkingSetMB: Int?
    public let osVersion: String
    public let appVersion: String

    public init(
        chipName: String,
        modelIdentifier: String,
        physicalMemoryGB: Double,
        logicalCPUCount: Int,
        performanceCoreCount: Int,
        efficiencyCoreCount: Int,
        gpuName: String? = nil,
        gpuCoreCount: Int? = nil,
        gpuRecommendedMaxWorkingSetMB: Int? = nil,
        osVersion: String,
        appVersion: String
    ) {
        self.chipName = chipName
        self.modelIdentifier = modelIdentifier
        self.physicalMemoryGB = physicalMemoryGB
        self.logicalCPUCount = logicalCPUCount
        self.performanceCoreCount = performanceCoreCount
        self.efficiencyCoreCount = efficiencyCoreCount
        self.gpuName = gpuName
        self.gpuCoreCount = gpuCoreCount
        self.gpuRecommendedMaxWorkingSetMB = gpuRecommendedMaxWorkingSetMB
        self.osVersion = osVersion
        self.appVersion = appVersion
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.chipName = try c.decode(String.self, forKey: .chipName)
        self.modelIdentifier = try c.decode(String.self, forKey: .modelIdentifier)
        self.physicalMemoryGB = try c.decode(Double.self, forKey: .physicalMemoryGB)
        self.logicalCPUCount = try c.decode(Int.self, forKey: .logicalCPUCount)
        self.performanceCoreCount = try c.decode(Int.self, forKey: .performanceCoreCount)
        self.efficiencyCoreCount = try c.decode(Int.self, forKey: .efficiencyCoreCount)
        self.gpuName = try c.decodeIfPresent(String.self, forKey: .gpuName)
        self.gpuCoreCount = try c.decodeIfPresent(Int.self, forKey: .gpuCoreCount)
        self.gpuRecommendedMaxWorkingSetMB = try c.decodeIfPresent(Int.self, forKey: .gpuRecommendedMaxWorkingSetMB)
        self.osVersion = try c.decode(String.self, forKey: .osVersion)
        self.appVersion = try c.decode(String.self, forKey: .appVersion)
    }

    public var rooflineSpecs: AppleSiliconRooflineSpecs {
        let lower = chipName.lowercased()
        let isExactCores = (gpuCoreCount != nil)

        func makeSpecs(bw: Double, ane: Double, defaultCores: Int, tflopsPerCore: Double) -> AppleSiliconRooflineSpecs {
            let cores = gpuCoreCount ?? defaultCores
            let tflops = ((Double(cores) * tflopsPerCore) * 10.0).rounded() / 10.0
            return AppleSiliconRooflineSpecs(
                theoreticalMemoryBandwidthGBs: bw,
                theoreticalANETops: ane,
                estimatedGPUCoreCount: cores,
                estimatedGPUFP16TFLOPS: tflops,
                specConfidence: isExactCores ? "exact_sku" : "family_estimate"
            )
        }

        // M5 family (45 TOPS ANE)
        if lower.contains("m5") {
            if lower.contains("ultra") { return makeSpecs(bw: 1092.0, ane: 90.0, defaultCores: 80, tflopsPerCore: 0.50) }
            if lower.contains("max") { return makeSpecs(bw: 546.0, ane: 45.0, defaultCores: 40, tflopsPerCore: 0.50) }
            if lower.contains("pro") { return makeSpecs(bw: 300.0, ane: 45.0, defaultCores: 20, tflopsPerCore: 0.50) }
            return makeSpecs(bw: 153.0, ane: 45.0, defaultCores: 10, tflopsPerCore: 0.50)
        }
        // M4 family (38 TOPS ANE)
        if lower.contains("m4") {
            if lower.contains("ultra") { return makeSpecs(bw: 819.0, ane: 76.0, defaultCores: 64, tflopsPerCore: 0.46) }
            if lower.contains("max") {
                let isLowerBin = gpuCoreCount.map { $0 <= 32 } ?? (physicalMemoryGB <= 40.0 || performanceCoreCount <= 10)
                if isLowerBin {
                    return makeSpecs(bw: 410.0, ane: 38.0, defaultCores: 32, tflopsPerCore: 0.46)
                }
                return makeSpecs(bw: 546.0, ane: 38.0, defaultCores: 40, tflopsPerCore: 0.46)
            }
            if lower.contains("pro") { return makeSpecs(bw: 273.0, ane: 38.0, defaultCores: 16, tflopsPerCore: 0.46) }
            return makeSpecs(bw: 120.0, ane: 38.0, defaultCores: 10, tflopsPerCore: 0.46)
        }
        // M3 family (18 TOPS ANE; Ultra 36 TOPS)
        if lower.contains("m3") {
            if lower.contains("ultra") { return makeSpecs(bw: 800.0, ane: 36.0, defaultCores: 60, tflopsPerCore: 0.36) }
            if lower.contains("max") {
                let isLowerBin = gpuCoreCount.map { $0 <= 30 } ?? (physicalMemoryGB <= 40.0 || performanceCoreCount <= 10)
                if isLowerBin {
                    return makeSpecs(bw: 300.0, ane: 18.0, defaultCores: 30, tflopsPerCore: 0.36)
                }
                return makeSpecs(bw: 400.0, ane: 18.0, defaultCores: 40, tflopsPerCore: 0.36)
            }
            if lower.contains("pro") { return makeSpecs(bw: 150.0, ane: 18.0, defaultCores: 14, tflopsPerCore: 0.36) }
            return makeSpecs(bw: 100.0, ane: 18.0, defaultCores: 10, tflopsPerCore: 0.36)
        }
        // M2 family (15.8 TOPS ANE; Ultra 31.6 TOPS)
        if lower.contains("m2") {
            if lower.contains("ultra") { return makeSpecs(bw: 800.0, ane: 31.6, defaultCores: 60, tflopsPerCore: 0.35) }
            if lower.contains("max") { return makeSpecs(bw: 400.0, ane: 15.8, defaultCores: 30, tflopsPerCore: 0.35) }
            if lower.contains("pro") { return makeSpecs(bw: 200.0, ane: 15.8, defaultCores: 16, tflopsPerCore: 0.35) }
            return makeSpecs(bw: 100.0, ane: 15.8, defaultCores: 10, tflopsPerCore: 0.35)
        }
        // M1 family (11 TOPS ANE; Ultra 22 TOPS)
        if lower.contains("m1") {
            if lower.contains("ultra") { return makeSpecs(bw: 800.0, ane: 22.0, defaultCores: 48, tflopsPerCore: 0.32) }
            if lower.contains("max") { return makeSpecs(bw: 400.0, ane: 11.0, defaultCores: 24, tflopsPerCore: 0.32) }
            if lower.contains("pro") { return makeSpecs(bw: 200.0, ane: 11.0, defaultCores: 14, tflopsPerCore: 0.32) }
            return makeSpecs(bw: 68.25, ane: 11.0, defaultCores: 8, tflopsPerCore: 0.32)
        }
        return .unknown
    }

    private static let cachedLock = NSLock()
    nonisolated(unsafe) private static var cachedProfile: SkydiveHardwareProfile?

    public static func current() -> SkydiveHardwareProfile {
        cachedLock.lock()
        defer { cachedLock.unlock() }
        if let existing = cachedProfile {
            return existing
        }

        let chip = sysctlString("machdep.cpu.brand_string") ?? "Unknown"
        let model = sysctlString("hw.model") ?? "Unknown"
        let physMemBytes = ProcessInfo.processInfo.physicalMemory
        let physMemGB = (Double(physMemBytes) / (1024.0 * 1024.0 * 1024.0) * 10.0).rounded() / 10.0
        let logicalCPU = ProcessInfo.processInfo.processorCount
        let pCores = sysctlInt("hw.perflevel0.physicalcpu") ?? 0
        let eCores = sysctlInt("hw.perflevel1.physicalcpu") ?? 0
        let osVersion = ProcessInfo.processInfo.operatingSystemVersionString
        let appVersion = SkydiveBuildInfo.current().displayVersionWithCommit
        let gpuCores = queryAGXGPUCoreCount()

        var gpuName: String?
        var gpuMaxWS: Int?
        #if canImport(Metal)
        if let device = MTLCreateSystemDefaultDevice() {
            gpuName = device.name
            let wsBytes = device.recommendedMaxWorkingSetSize
            if wsBytes > 0 {
                gpuMaxWS = Int(wsBytes / (1024 * 1024))
            }
        }
        #endif

        let profile = SkydiveHardwareProfile(
            chipName: chip,
            modelIdentifier: model,
            physicalMemoryGB: physMemGB,
            logicalCPUCount: logicalCPU,
            performanceCoreCount: pCores,
            efficiencyCoreCount: eCores,
            gpuName: gpuName,
            gpuCoreCount: gpuCores,
            gpuRecommendedMaxWorkingSetMB: gpuMaxWS,
            osVersion: osVersion,
            appVersion: appVersion
        )
        cachedProfile = profile
        return profile
    }

    private static func queryAGXGPUCoreCount() -> Int? {
        guard let matching = IOServiceMatching("AGXAccelerator") else { return nil }
        let service = IOServiceGetMatchingService(kIOMainPortDefault, matching)
        guard service != IO_OBJECT_NULL else { return nil }
        defer { IOObjectRelease(service) }
        guard let cfProp = IORegistryEntryCreateCFProperty(
            service,
            "gpu-core-count" as CFString,
            kCFAllocatorDefault,
            0
        ) else {
            return nil
        }
        let value = cfProp.takeRetainedValue()
        if let num = value as? NSNumber {
            let count = num.intValue
            return count > 0 ? count : nil
        }
        return nil
    }

    /// Short filename-safe chip slug (e.g. `apple-m4-max`).
    public var sanitizedChipSlug: String {
        let lower = chipName.lowercased()
        let parts = lower.components(separatedBy: CharacterSet.alphanumerics.inverted).filter { !$0.isEmpty }
        return parts.isEmpty ? "mac" : parts.joined(separator: "-")
    }

    private static func sysctlString(_ name: String) -> String? {
        var size: size_t = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
        var buf = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buf, &size, nil, 0) == 0 else { return nil }
        let trimmed = String(decoding: buf.prefix { $0 != 0 }.map(UInt8.init(bitPattern:)), as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private static func sysctlInt(_ name: String) -> Int? {
        var value: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
        return Int(value)
    }
}

/// Fast (< 0.1 ms), non-blocking snapshot of thermal, power, memory footprint, compression, and swap pressure.
public struct SkydiveSystemPressureSnapshot: Codable, Sendable, Equatable {
    public let thermalState: String
    public let lowPowerMode: Bool
    public let appFootprintMB: Double
    public let childFootprintMB: Double
    public let totalFootprintMB: Double
    public let compressedMemoryMB: Double
    public let swapUsedMB: Double
    public let availableMemoryMB: Double
    public let memoryPressureLevel: String

    public init(
        thermalState: String,
        lowPowerMode: Bool,
        appFootprintMB: Double,
        childFootprintMB: Double,
        totalFootprintMB: Double,
        compressedMemoryMB: Double,
        swapUsedMB: Double,
        availableMemoryMB: Double,
        memoryPressureLevel: String
    ) {
        self.thermalState = thermalState
        self.lowPowerMode = lowPowerMode
        self.appFootprintMB = appFootprintMB
        self.childFootprintMB = childFootprintMB
        self.totalFootprintMB = totalFootprintMB
        self.compressedMemoryMB = compressedMemoryMB
        self.swapUsedMB = swapUsedMB
        self.availableMemoryMB = availableMemoryMB
        self.memoryPressureLevel = memoryPressureLevel
    }

    public static func capture(childPIDs: [Int32] = []) -> SkydiveSystemPressureSnapshot {
        let info = ProcessInfo.processInfo
        let thermal: String
        switch info.thermalState {
        case .nominal: thermal = "nominal"
        case .fair: thermal = "fair"
        case .serious: thermal = "serious"
        case .critical: thermal = "critical"
        @unknown default: thermal = "unknown"
        }
        let lowPower = info.isLowPowerModeEnabled

        let mem = SkydiveProcessMemoryMonitor.measureSystemFootprint(childPIDs: childPIDs)

        let (compressedMB, availableMB) = readHostVMMetricsMB()
        let swapMB = readSwapUsedMB()
        let pressureLevel = readMemoryPressureLevel()

        return SkydiveSystemPressureSnapshot(
            thermalState: thermal,
            lowPowerMode: lowPower,
            appFootprintMB: clampNonNegative(mem.appMB),
            childFootprintMB: clampNonNegative(mem.childMB),
            totalFootprintMB: clampNonNegative(mem.totalMB),
            compressedMemoryMB: clampNonNegative(compressedMB),
            swapUsedMB: clampNonNegative(swapMB),
            availableMemoryMB: clampNonNegative(availableMB),
            memoryPressureLevel: pressureLevel
        )
    }

    private static func clampNonNegative(_ value: Double) -> Double {
        guard value.isFinite, value > 0 else { return 0 }
        return (value * 10.0).rounded() / 10.0
    }

    private static func readHostVMMetricsMB() -> (compressedMB: Double, availableMB: Double) {
        var stats = vm_statistics64()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
        let kr: kern_return_t = withUnsafeMutablePointer(to: &stats) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                host_statistics64(mach_host_self(), HOST_VM_INFO64, intPtr, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return (0, 0) }
        var pageSize: vm_size_t = 0
        if host_page_size(mach_host_self(), &pageSize) != KERN_SUCCESS || pageSize == 0 {
            let sysPage = sysconf(_SC_PAGESIZE)
            pageSize = sysPage > 0 ? vm_size_t(sysPage) : 16_384
        }
        let bytesPerPage = Double(pageSize)
        let bytesToMB = 1.0 / (1024.0 * 1024.0)
        let compressedMB = Double(stats.compressor_page_count) * bytesPerPage * bytesToMB
        let availablePages = UInt64(stats.free_count) &+ UInt64(stats.inactive_count) &+ UInt64(stats.speculative_count)
        let availableMB = Double(availablePages) * bytesPerPage * bytesToMB
        return (compressedMB, availableMB)
    }

    private static func readSwapUsedMB() -> Double {
        var swap = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        guard sysctlbyname("vm.swapusage", &swap, &size, nil, 0) == 0 else { return 0 }
        return Double(swap.xsu_used) / (1024.0 * 1024.0)
    }

    private static func readMemoryPressureLevel() -> String {
        var level: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nil, 0) == 0 else {
            return "unknown"
        }
        switch level {
        case 1: return "normal"
        case 2: return "warn"
        case 4: return "critical"
        default: return "unknown"
        }
    }
}

// MARK: - Event Schema (Strictly Privacy-Safe: Zero Transcript / Content Text)

public enum SkydivePerfEventKind: String, Codable, Sendable, CaseIterable {
    case sessionHeader = "session_header"
    case modelLoad = "model_load"
    case micStart = "mic_start"
    case sttUtterance = "stt_utterance"
    case turnEndToEnd = "turn_e2e"
    case llmInference = "llm_inference"
    case contextSummary = "context_summary"
    case focusSwitch = "focus_switch"
}

public struct SessionHeaderPerfPayload: Codable, Sendable, Equatable {
    public let reason: String
    public let hardware: SkydiveHardwareProfile
    public let sttBackend: String
    public let llmBackend: String
    public let whisperComputeMode: String
    public let lowMemoryMode: Bool
    public let lowMemoryPlan: String?
    public let deliveryMode: String
    public let speechRefinementEnabled: Bool
    public let windowContextLLMEnabled: Bool
    public let windowContextMaxChars: Int
    public let vadMode: String
    public let audioRoute: String

    public init(
        reason: String,
        hardware: SkydiveHardwareProfile,
        sttBackend: String,
        llmBackend: String,
        whisperComputeMode: String,
        lowMemoryMode: Bool,
        lowMemoryPlan: String? = nil,
        deliveryMode: String,
        speechRefinementEnabled: Bool,
        windowContextLLMEnabled: Bool,
        windowContextMaxChars: Int,
        vadMode: String,
        audioRoute: String
    ) {
        self.reason = reason
        self.hardware = hardware
        self.sttBackend = sttBackend
        self.llmBackend = llmBackend
        self.whisperComputeMode = whisperComputeMode
        self.lowMemoryMode = lowMemoryMode
        self.lowMemoryPlan = lowMemoryPlan
        self.deliveryMode = deliveryMode
        self.speechRefinementEnabled = speechRefinementEnabled
        self.windowContextLLMEnabled = windowContextLLMEnabled
        self.windowContextMaxChars = windowContextMaxChars
        self.vadMode = vadMode
        self.audioRoute = audioRoute
    }
}

public struct ModelLoadPerfPayload: Codable, Sendable, Equatable {
    public let component: String
    public let variant: String
    public let computeUnits: String
    public let isSplitEncoder: Bool?
    public let verifyT: Int?
    public let loadVerifyModel: Bool?
    public let melLoadMs: Double?
    public let encoderLoadMs: Double?
    public let crossKVLoadMs: Double?
    public let prefillLoadMs: Double?
    public let decodeLoadMs: Double?
    public let verifyLoadMs: Double?
    public let tokenizerLoadMs: Double?
    public let totalMs: Double
    public let wasReload: Bool
    public let encoderWeightsMB: Double?
    public let crossKVWeightsMB: Double?
    public let decoderWeightsMB: Double?
    public let crossKVActivationMB: Double?
    public let totalWeightsMB: Double?

    public init(
        component: String,
        variant: String,
        computeUnits: String,
        isSplitEncoder: Bool? = nil,
        verifyT: Int? = nil,
        loadVerifyModel: Bool? = nil,
        melLoadMs: Double? = nil,
        encoderLoadMs: Double? = nil,
        crossKVLoadMs: Double? = nil,
        prefillLoadMs: Double? = nil,
        decodeLoadMs: Double? = nil,
        verifyLoadMs: Double? = nil,
        tokenizerLoadMs: Double? = nil,
        totalMs: Double,
        wasReload: Bool,
        encoderWeightsMB: Double? = nil,
        crossKVWeightsMB: Double? = nil,
        decoderWeightsMB: Double? = nil,
        crossKVActivationMB: Double? = nil,
        totalWeightsMB: Double? = nil
    ) {
        self.component = component
        self.variant = variant
        self.computeUnits = computeUnits
        self.isSplitEncoder = isSplitEncoder
        self.verifyT = verifyT
        self.loadVerifyModel = loadVerifyModel
        self.melLoadMs = melLoadMs
        self.encoderLoadMs = encoderLoadMs
        self.crossKVLoadMs = crossKVLoadMs
        self.prefillLoadMs = prefillLoadMs
        self.decodeLoadMs = decodeLoadMs
        self.verifyLoadMs = verifyLoadMs
        self.tokenizerLoadMs = tokenizerLoadMs
        self.totalMs = totalMs
        self.wasReload = wasReload
        self.encoderWeightsMB = encoderWeightsMB
        self.crossKVWeightsMB = crossKVWeightsMB
        self.decoderWeightsMB = decoderWeightsMB
        self.crossKVActivationMB = crossKVActivationMB
        self.totalWeightsMB = totalWeightsMB
    }
}

public struct MicStartPerfPayload: Codable, Sendable, Equatable {
    public let totalMs: Double
    public let captureMode: String
    public let requireEchoCancellation: Bool
    public let engineMode: String
    public let usedStandby: Bool
    public let retriedFallback: Bool
    public let deviceName: String

    public init(
        totalMs: Double,
        captureMode: String,
        requireEchoCancellation: Bool,
        engineMode: String,
        usedStandby: Bool,
        retriedFallback: Bool,
        deviceName: String
    ) {
        self.totalMs = totalMs
        self.captureMode = captureMode
        self.requireEchoCancellation = requireEchoCancellation
        self.engineMode = engineMode
        self.usedStandby = usedStandby
        self.retriedFallback = retriedFallback
        self.deviceName = deviceName
    }
}

public struct STTUtterancePerfSnapshot: Codable, Sendable, Equatable {
    public let engine: String
    public let variant: String
    public let computeMode: String
    public let vadMode: String
    public let completionReason: String
    public let audioDurationSec: Double
    public let hangoverDurationMs: Double
    public let queueWaitMs: Double
    public let preEncodeHit: Bool
    public let preEncodeMissReason: String
    public let hangoverWaitMs: Double
    public let hangoverPreEncodeMs: Double
    public let hangoverDraftMs: Double
    public let fallbackPreEncodeMs: Double
    public let fallbackDraftMs: Double
    public let normalizeMs: Double
    public let melMs: Double
    public let encoderCoreMs: Double
    public let crossKVMs: Double
    public let encoderTotalMs: Double
    public let sotDetectMs: Double
    public let prefillMs: Double
    public let prefillChunks: Int
    public let promptTokens: Int
    public let decodeLoopMs: Double
    public let echoGuardRedecodeMs: Double
    public let generatedTokens: Int
    public let verifyCalls: Int
    public let draftTokens: Int
    public let acceptedDraftTokens: Int
    public let acceptanceRate: Double
    public let usedSpecVerify: Bool
    public let usedBeamRescore: Bool
    public let msPerToken: Double
    public let msPerVerifyCall: Double
    public let sttWallMs: Double
    public let sttPostSpeechEstimateMs: Double
    public let vadFramesScored: Int
    public let vadAvgFrameMs: Double
    public let vadMaxFrameMs: Double
    public let suppressedReason: String?
    public let encoderWeightsMB: Double
    public let decoderWeightsMB: Double
    public let crossKVActivationMB: Double
    public let effectiveEncoderBWGBs: Double
    public let effectiveDecoderBWGBs: Double
    public let audioRTFx: Double
    public let decodeTokensPerSecond: Double

    /// Transient monotonic timestamp (`CFAbsoluteTimeGetCurrent()`) used in-process to compute `dispatchHopMs`.
    /// Excluded from JSONL encoding.
    public var emittedAtUptimeSeconds: Double?

    enum CodingKeys: String, CodingKey {
        case engine, variant, computeMode, vadMode, completionReason
        case audioDurationSec, hangoverDurationMs, queueWaitMs
        case preEncodeHit, preEncodeMissReason
        case hangoverWaitMs, hangoverPreEncodeMs, hangoverDraftMs
        case fallbackPreEncodeMs, fallbackDraftMs
        case normalizeMs, melMs, encoderCoreMs, crossKVMs, encoderTotalMs
        case sotDetectMs, prefillMs, prefillChunks, promptTokens
        case decodeLoopMs, echoGuardRedecodeMs
        case generatedTokens, verifyCalls, draftTokens, acceptedDraftTokens, acceptanceRate
        case usedSpecVerify, usedBeamRescore, msPerToken, msPerVerifyCall
        case sttWallMs, sttPostSpeechEstimateMs
        case vadFramesScored, vadAvgFrameMs, vadMaxFrameMs
        case suppressedReason
        case encoderWeightsMB, decoderWeightsMB, crossKVActivationMB
        case effectiveEncoderBWGBs, effectiveDecoderBWGBs
        case audioRTFx, decodeTokensPerSecond
    }

    public init(
        engine: String,
        variant: String,
        computeMode: String,
        vadMode: String,
        completionReason: String = "unknown",
        audioDurationSec: Double = 0,
        hangoverDurationMs: Double = 0,
        queueWaitMs: Double = 0,
        preEncodeHit: Bool = false,
        preEncodeMissReason: String = "none",
        hangoverWaitMs: Double = 0,
        hangoverPreEncodeMs: Double = 0,
        hangoverDraftMs: Double = 0,
        fallbackPreEncodeMs: Double = 0,
        fallbackDraftMs: Double = 0,
        normalizeMs: Double = 0,
        melMs: Double = 0,
        encoderCoreMs: Double = 0,
        crossKVMs: Double = 0,
        encoderTotalMs: Double = 0,
        sotDetectMs: Double = 0,
        prefillMs: Double = 0,
        prefillChunks: Int = 0,
        promptTokens: Int = 0,
        decodeLoopMs: Double = 0,
        echoGuardRedecodeMs: Double = 0,
        generatedTokens: Int = 0,
        verifyCalls: Int = 0,
        draftTokens: Int = 0,
        acceptedDraftTokens: Int = 0,
        acceptanceRate: Double = 0,
        usedSpecVerify: Bool = false,
        usedBeamRescore: Bool = false,
        msPerToken: Double = 0,
        msPerVerifyCall: Double = 0,
        sttWallMs: Double = 0,
        sttPostSpeechEstimateMs: Double = 0,
        vadFramesScored: Int = 0,
        vadAvgFrameMs: Double = 0,
        vadMaxFrameMs: Double = 0,
        suppressedReason: String? = nil,
        encoderWeightsMB: Double = 0,
        decoderWeightsMB: Double = 0,
        crossKVActivationMB: Double = 0,
        effectiveEncoderBWGBs: Double = 0,
        effectiveDecoderBWGBs: Double = 0,
        audioRTFx: Double = 0,
        decodeTokensPerSecond: Double = 0,
        emittedAtUptimeSeconds: Double? = nil
    ) {
        self.engine = engine
        self.variant = variant
        self.computeMode = computeMode
        self.vadMode = vadMode
        self.completionReason = completionReason
        self.audioDurationSec = audioDurationSec
        self.hangoverDurationMs = hangoverDurationMs
        self.queueWaitMs = queueWaitMs
        self.preEncodeHit = preEncodeHit
        self.preEncodeMissReason = preEncodeMissReason
        self.hangoverWaitMs = hangoverWaitMs
        self.hangoverPreEncodeMs = hangoverPreEncodeMs
        self.hangoverDraftMs = hangoverDraftMs
        self.fallbackPreEncodeMs = fallbackPreEncodeMs
        self.fallbackDraftMs = fallbackDraftMs
        self.normalizeMs = normalizeMs
        self.melMs = melMs
        self.encoderCoreMs = encoderCoreMs
        self.crossKVMs = crossKVMs
        self.encoderTotalMs = encoderTotalMs
        self.sotDetectMs = sotDetectMs
        self.prefillMs = prefillMs
        self.prefillChunks = prefillChunks
        self.promptTokens = promptTokens
        self.decodeLoopMs = decodeLoopMs
        self.echoGuardRedecodeMs = echoGuardRedecodeMs
        self.generatedTokens = generatedTokens
        self.verifyCalls = verifyCalls
        self.draftTokens = draftTokens
        self.acceptedDraftTokens = acceptedDraftTokens
        self.acceptanceRate = acceptanceRate
        self.usedSpecVerify = usedSpecVerify
        self.usedBeamRescore = usedBeamRescore
        self.msPerToken = msPerToken
        self.msPerVerifyCall = msPerVerifyCall
        self.sttWallMs = sttWallMs
        self.sttPostSpeechEstimateMs = sttPostSpeechEstimateMs
        self.vadFramesScored = vadFramesScored
        self.vadAvgFrameMs = vadAvgFrameMs
        self.vadMaxFrameMs = vadMaxFrameMs
        self.suppressedReason = suppressedReason
        self.encoderWeightsMB = encoderWeightsMB
        self.decoderWeightsMB = decoderWeightsMB
        self.crossKVActivationMB = crossKVActivationMB
        self.effectiveEncoderBWGBs = effectiveEncoderBWGBs
        self.effectiveDecoderBWGBs = effectiveDecoderBWGBs
        self.audioRTFx = audioRTFx
        self.decodeTokensPerSecond = decodeTokensPerSecond
        self.emittedAtUptimeSeconds = emittedAtUptimeSeconds
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.engine = try c.decode(String.self, forKey: .engine)
        self.variant = try c.decode(String.self, forKey: .variant)
        self.computeMode = try c.decode(String.self, forKey: .computeMode)
        self.vadMode = try c.decode(String.self, forKey: .vadMode)
        self.completionReason = try c.decodeIfPresent(String.self, forKey: .completionReason) ?? "unknown"
        self.audioDurationSec = try c.decodeIfPresent(Double.self, forKey: .audioDurationSec) ?? 0
        self.hangoverDurationMs = try c.decodeIfPresent(Double.self, forKey: .hangoverDurationMs) ?? 0
        self.queueWaitMs = try c.decodeIfPresent(Double.self, forKey: .queueWaitMs) ?? 0
        self.preEncodeHit = try c.decodeIfPresent(Bool.self, forKey: .preEncodeHit) ?? false
        self.preEncodeMissReason = try c.decodeIfPresent(String.self, forKey: .preEncodeMissReason) ?? "none"
        self.hangoverWaitMs = try c.decodeIfPresent(Double.self, forKey: .hangoverWaitMs) ?? 0
        self.hangoverPreEncodeMs = try c.decodeIfPresent(Double.self, forKey: .hangoverPreEncodeMs) ?? 0
        self.hangoverDraftMs = try c.decodeIfPresent(Double.self, forKey: .hangoverDraftMs) ?? 0
        self.fallbackPreEncodeMs = try c.decodeIfPresent(Double.self, forKey: .fallbackPreEncodeMs) ?? 0
        self.fallbackDraftMs = try c.decodeIfPresent(Double.self, forKey: .fallbackDraftMs) ?? 0
        self.normalizeMs = try c.decodeIfPresent(Double.self, forKey: .normalizeMs) ?? 0
        self.melMs = try c.decodeIfPresent(Double.self, forKey: .melMs) ?? 0
        self.encoderCoreMs = try c.decodeIfPresent(Double.self, forKey: .encoderCoreMs) ?? 0
        self.crossKVMs = try c.decodeIfPresent(Double.self, forKey: .crossKVMs) ?? 0
        self.encoderTotalMs = try c.decodeIfPresent(Double.self, forKey: .encoderTotalMs) ?? 0
        self.sotDetectMs = try c.decodeIfPresent(Double.self, forKey: .sotDetectMs) ?? 0
        self.prefillMs = try c.decodeIfPresent(Double.self, forKey: .prefillMs) ?? 0
        self.prefillChunks = try c.decodeIfPresent(Int.self, forKey: .prefillChunks) ?? 0
        self.promptTokens = try c.decodeIfPresent(Int.self, forKey: .promptTokens) ?? 0
        self.decodeLoopMs = try c.decodeIfPresent(Double.self, forKey: .decodeLoopMs) ?? 0
        self.echoGuardRedecodeMs = try c.decodeIfPresent(Double.self, forKey: .echoGuardRedecodeMs) ?? 0
        self.generatedTokens = try c.decodeIfPresent(Int.self, forKey: .generatedTokens) ?? 0
        self.verifyCalls = try c.decodeIfPresent(Int.self, forKey: .verifyCalls) ?? 0
        self.draftTokens = try c.decodeIfPresent(Int.self, forKey: .draftTokens) ?? 0
        self.acceptedDraftTokens = try c.decodeIfPresent(Int.self, forKey: .acceptedDraftTokens) ?? 0
        self.acceptanceRate = try c.decodeIfPresent(Double.self, forKey: .acceptanceRate) ?? 0
        self.usedSpecVerify = try c.decodeIfPresent(Bool.self, forKey: .usedSpecVerify) ?? false
        self.usedBeamRescore = try c.decodeIfPresent(Bool.self, forKey: .usedBeamRescore) ?? false
        self.msPerToken = try c.decodeIfPresent(Double.self, forKey: .msPerToken) ?? 0
        self.msPerVerifyCall = try c.decodeIfPresent(Double.self, forKey: .msPerVerifyCall) ?? 0
        self.sttWallMs = try c.decodeIfPresent(Double.self, forKey: .sttWallMs) ?? 0
        self.sttPostSpeechEstimateMs = try c.decodeIfPresent(Double.self, forKey: .sttPostSpeechEstimateMs) ?? 0
        self.vadFramesScored = try c.decodeIfPresent(Int.self, forKey: .vadFramesScored) ?? 0
        self.vadAvgFrameMs = try c.decodeIfPresent(Double.self, forKey: .vadAvgFrameMs) ?? 0
        self.vadMaxFrameMs = try c.decodeIfPresent(Double.self, forKey: .vadMaxFrameMs) ?? 0
        self.suppressedReason = try c.decodeIfPresent(String.self, forKey: .suppressedReason)
        self.encoderWeightsMB = try c.decodeIfPresent(Double.self, forKey: .encoderWeightsMB) ?? 0
        self.decoderWeightsMB = try c.decodeIfPresent(Double.self, forKey: .decoderWeightsMB) ?? 0
        self.crossKVActivationMB = try c.decodeIfPresent(Double.self, forKey: .crossKVActivationMB) ?? 0
        self.effectiveEncoderBWGBs = try c.decodeIfPresent(Double.self, forKey: .effectiveEncoderBWGBs) ?? 0
        self.effectiveDecoderBWGBs = try c.decodeIfPresent(Double.self, forKey: .effectiveDecoderBWGBs) ?? 0
        self.audioRTFx = try c.decodeIfPresent(Double.self, forKey: .audioRTFx) ?? 0
        self.decodeTokensPerSecond = try c.decodeIfPresent(Double.self, forKey: .decodeTokensPerSecond) ?? 0
        self.emittedAtUptimeSeconds = nil
    }
}

public struct TurnEndToEndPerfPayload: Codable, Sendable, Equatable {
    public let appName: String
    public let deliveryMode: String
    public let speechRefinementEnabled: Bool
    public let injectionMethod: String
    public let wordCount: Int
    public let charCount: Int
    public let sttEngine: String
    public let sttComputeMode: String
    public let preEncodeHit: Bool
    public let usedSpecVerify: Bool
    public let audioDurationSec: Double
    public let hangoverDurationMs: Double
    public let sttWallMs: Double
    public let dispatchHopMs: Double
    public let cursorInspectMs: Double
    public let ocrContextMs: Double
    public let refineMs: Double
    public let routeMs: Double
    public let actuatorMs: Double
    public let recordAndRefreshMs: Double
    public let orchestratorTotalMs: Double
    public let endToEndPostVadMs: Double
    public let perceivedTotalMs: Double

    public init(
        appName: String,
        deliveryMode: String,
        speechRefinementEnabled: Bool,
        injectionMethod: String,
        wordCount: Int,
        charCount: Int,
        sttEngine: String,
        sttComputeMode: String,
        preEncodeHit: Bool,
        usedSpecVerify: Bool,
        audioDurationSec: Double,
        hangoverDurationMs: Double,
        sttWallMs: Double,
        dispatchHopMs: Double,
        cursorInspectMs: Double,
        ocrContextMs: Double,
        refineMs: Double,
        routeMs: Double,
        actuatorMs: Double,
        recordAndRefreshMs: Double,
        orchestratorTotalMs: Double,
        endToEndPostVadMs: Double,
        perceivedTotalMs: Double
    ) {
        self.appName = appName
        self.deliveryMode = deliveryMode
        self.speechRefinementEnabled = speechRefinementEnabled
        self.injectionMethod = injectionMethod
        self.wordCount = wordCount
        self.charCount = charCount
        self.sttEngine = sttEngine
        self.sttComputeMode = sttComputeMode
        self.preEncodeHit = preEncodeHit
        self.usedSpecVerify = usedSpecVerify
        self.audioDurationSec = audioDurationSec
        self.hangoverDurationMs = hangoverDurationMs
        self.sttWallMs = sttWallMs
        self.dispatchHopMs = dispatchHopMs
        self.cursorInspectMs = cursorInspectMs
        self.ocrContextMs = ocrContextMs
        self.refineMs = refineMs
        self.routeMs = routeMs
        self.actuatorMs = actuatorMs
        self.recordAndRefreshMs = recordAndRefreshMs
        self.orchestratorTotalMs = orchestratorTotalMs
        self.endToEndPostVadMs = endToEndPostVadMs
        self.perceivedTotalMs = perceivedTotalMs
    }
}

public struct LLMInferencePerfPayload: Codable, Sendable, Equatable {
    public let backendName: String
    public let schemaName: String
    public let draftMode: String
    public let lowMemoryMmap: Bool
    public let wasColdSpawn: Bool
    public let spawnMs: Double
    public let ttftMs: Double
    public let totalMs: Double
    public let decodeTokensPerSecond: Double
    public let effectiveBandwidthGBs: Double
    public let acceptedPerVerify: Double
    public let aneActive: Bool
    public let aneDraftStepMs: Double
    public let prefillCachedTokens: Int
    public let prefillComputedTokens: Int

    public init(
        backendName: String,
        schemaName: String,
        draftMode: String,
        lowMemoryMmap: Bool,
        wasColdSpawn: Bool,
        spawnMs: Double,
        ttftMs: Double,
        totalMs: Double,
        decodeTokensPerSecond: Double,
        effectiveBandwidthGBs: Double,
        acceptedPerVerify: Double,
        aneActive: Bool,
        aneDraftStepMs: Double,
        prefillCachedTokens: Int,
        prefillComputedTokens: Int
    ) {
        self.backendName = backendName
        self.schemaName = schemaName
        self.draftMode = draftMode
        self.lowMemoryMmap = lowMemoryMmap
        self.wasColdSpawn = wasColdSpawn
        self.spawnMs = spawnMs
        self.ttftMs = ttftMs
        self.totalMs = totalMs
        self.decodeTokensPerSecond = decodeTokensPerSecond
        self.effectiveBandwidthGBs = effectiveBandwidthGBs
        self.acceptedPerVerify = acceptedPerVerify
        self.aneActive = aneActive
        self.aneDraftStepMs = aneDraftStepMs
        self.prefillCachedTokens = prefillCachedTokens
        self.prefillComputedTokens = prefillComputedTokens
    }
}

public struct ContextSummaryPerfPayload: Codable, Sendable, Equatable {
    public let appName: String
    public let source: String
    public let rawChars: Int
    public let totalMs: Double
    public let ocrMs: Double
    public let llmMs: Double
    public let mutexOverheadMs: Double

    public init(
        appName: String,
        source: String,
        rawChars: Int,
        totalMs: Double,
        ocrMs: Double,
        llmMs: Double,
        mutexOverheadMs: Double
    ) {
        self.appName = appName
        self.source = source
        self.rawChars = rawChars
        self.totalMs = totalMs
        self.ocrMs = ocrMs
        self.llmMs = llmMs
        self.mutexOverheadMs = mutexOverheadMs
    }
}

public struct FocusSwitchPerfPayload: Codable, Sendable, Equatable {
    public let fromApp: String
    public let toApp: String
    public let micActive: Bool
    public let totalMs: Double
    public let sttResetMs: Double
    public let terminalRefreshMs: Double

    public init(
        fromApp: String,
        toApp: String,
        micActive: Bool,
        totalMs: Double,
        sttResetMs: Double,
        terminalRefreshMs: Double
    ) {
        self.fromApp = fromApp
        self.toApp = toApp
        self.micActive = micActive
        self.totalMs = totalMs
        self.sttResetMs = sttResetMs
        self.terminalRefreshMs = terminalRefreshMs
    }
}

public struct SkydivePerfEvent: Codable, Sendable, Equatable {
    public let schemaVersion: Int
    public let timestamp: Date
    public let sessionID: String
    public let kind: SkydivePerfEventKind
    public let pressure: SkydiveSystemPressureSnapshot?
    public let sessionHeader: SessionHeaderPerfPayload?
    public let modelLoad: ModelLoadPerfPayload?
    public let micStart: MicStartPerfPayload?
    public let sttUtterance: STTUtterancePerfSnapshot?
    public let turnEndToEnd: TurnEndToEndPerfPayload?
    public let llmInference: LLMInferencePerfPayload?
    public let contextSummary: ContextSummaryPerfPayload?
    public let focusSwitch: FocusSwitchPerfPayload?

    public init(
        schemaVersion: Int = 1,
        timestamp: Date = Date(),
        sessionID: String = "",
        kind: SkydivePerfEventKind,
        pressure: SkydiveSystemPressureSnapshot? = nil,
        sessionHeader: SessionHeaderPerfPayload? = nil,
        modelLoad: ModelLoadPerfPayload? = nil,
        micStart: MicStartPerfPayload? = nil,
        sttUtterance: STTUtterancePerfSnapshot? = nil,
        turnEndToEnd: TurnEndToEndPerfPayload? = nil,
        llmInference: LLMInferencePerfPayload? = nil,
        contextSummary: ContextSummaryPerfPayload? = nil,
        focusSwitch: FocusSwitchPerfPayload? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.timestamp = timestamp
        self.sessionID = sessionID
        self.kind = kind
        self.pressure = pressure
        self.sessionHeader = sessionHeader
        self.modelLoad = modelLoad
        self.micStart = micStart
        self.sttUtterance = sttUtterance
        self.turnEndToEnd = turnEndToEnd
        self.llmInference = llmInference
        self.contextSummary = contextSummary
        self.focusSwitch = focusSwitch
    }
}

// MARK: - Thread-Safe Rotating JSONL Performance Logger

/// Privacy-safe, thread-safe, rotating JSONL performance logger persisted to `~/.skydive/logs/perf.jsonl`.
///
/// Records structured timing breakdowns, hardware profiles, thermal/memory pressure snapshots,
/// and model-load/reload events without ever storing transcript text, clipboard contents, or window content.
public final class SkydivePerformanceLogger: @unchecked Sendable {
    public static let shared = SkydivePerformanceLogger()

    public static let defaultMaxFileBytes: Int = 5 * 1024 * 1024 // 5 MiB (<= 10 MiB with .1 backup)

    /// Returns total CoreML weight bytes for a `.mlmodelc` bundle (prefers `weights/weight.bin`, else sums regular files).
    public static func coreMLWeightBytes(at bundleURL: URL) -> UInt64 {
        let fm = FileManager.default
        let primary = bundleURL.appendingPathComponent("weights/weight.bin")
        if let attrs = try? fm.attributesOfItem(atPath: primary.path),
           let size = attrs[.size] as? NSNumber
        {
            return size.uint64Value
        }
        let weightsDir = bundleURL.appendingPathComponent("weights")
        let scanRoot = fm.fileExists(atPath: weightsDir.path) ? weightsDir : bundleURL
        guard let enumerator = fm.enumerator(
            at: scanRoot,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else {
            return 0
        }
        var total: UInt64 = 0
        for case let fileURL as URL in enumerator {
            guard let values = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  values.isRegularFile == true,
                  let size = values.fileSize, size > 0
            else {
                continue
            }
            total &+= UInt64(size)
        }
        return total
    }

    private let lock = NSLock()
    private var logFileURL: URL
    private var backupFileURL: URL
    private var maxFileBytes: Int
    private var isEnabled: Bool
    private var mirrorSummaryToRuntimeLog: Bool
    private let sessionID: String
    private let encoder: JSONEncoder
    private let decoder: JSONDecoder

    public static var defaultLogFileURL: URL {
        if let override = ProcessInfo.processInfo.environment["SKYDIVE_PERF_LOG_PATH"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !override.isEmpty
        {
            return URL(fileURLWithPath: (override as NSString).expandingTildeInPath)
        }
        let homeLogs = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".skydive/logs")
        do {
            try FileManager.default.createDirectory(at: homeLogs, withIntermediateDirectories: true)
            return homeLogs.appendingPathComponent("perf.jsonl")
        } catch {
            return FileManager.default.temporaryDirectory
                .appendingPathComponent("skydive-logs/perf.jsonl")
        }
    }

    public init(
        logFileURL: URL = SkydivePerformanceLogger.defaultLogFileURL,
        maxFileBytes: Int = SkydivePerformanceLogger.defaultMaxFileBytes,
        enabled: Bool? = nil,
        mirrorSummaryToRuntimeLog: Bool = false,
        sessionID: String = String(UUID().uuidString.prefix(8)).lowercased()
    ) {
        self.logFileURL = logFileURL
        self.backupFileURL = URL(fileURLWithPath: logFileURL.path + ".1")
        self.maxFileBytes = max(1024, maxFileBytes)
        self.isEnabled = enabled ?? !SkydiveRuntimeLogger.isRunningUnderXCTest
        self.mirrorSummaryToRuntimeLog = mirrorSummaryToRuntimeLog
        self.sessionID = sessionID

        let enc = JSONEncoder()
        enc.dateEncodingStrategy = .custom { date, encoder in
            var container = encoder.singleValueContainer()
            try container.encode(Self.formatISO8601(date))
        }
        enc.outputFormatting = [.sortedKeys]
        self.encoder = enc

        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .custom { decoder in
            let container = try decoder.singleValueContainer()
            let str = try container.decode(String.self)
            if let d = Self.parseISO8601(str) {
                return d
            }
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "Invalid ISO-8601 date: \(str)")
        }
        self.decoder = dec
    }

    private static let isoLock = NSLock()
    nonisolated(unsafe) private static let isoFormatterWithFractional: ISO8601DateFormatter = {
        let fmt = ISO8601DateFormatter()
        fmt.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return fmt
    }()
    nonisolated(unsafe) private static let isoFormatterBasic: ISO8601DateFormatter = {
        let fmt = ISO8601DateFormatter()
        fmt.formatOptions = [.withInternetDateTime]
        return fmt
    }()

    private static func formatISO8601(_ date: Date) -> String {
        isoLock.lock()
        defer { isoLock.unlock() }
        return isoFormatterWithFractional.string(from: date)
    }

    private static func parseISO8601(_ string: String) -> Date? {
        isoLock.lock()
        defer { isoLock.unlock() }
        return isoFormatterWithFractional.date(from: string) ?? isoFormatterBasic.date(from: string)
    }

    public func configure(
        logFileURL: URL? = nil,
        maxFileBytes: Int? = nil,
        enabled: Bool? = nil,
        mirrorSummaryToRuntimeLog: Bool? = nil
    ) {
        lock.lock()
        defer { lock.unlock() }
        if let url = logFileURL {
            self.logFileURL = url
            self.backupFileURL = URL(fileURLWithPath: url.path + ".1")
        }
        if let maxBytes = maxFileBytes {
            self.maxFileBytes = max(1024, maxBytes)
        }
        if let en = enabled {
            self.isEnabled = en
        }
        if let mirror = mirrorSummaryToRuntimeLog {
            self.mirrorSummaryToRuntimeLog = mirror
        }
    }

    public var currentLogFileURL: URL {
        lock.lock()
        defer { lock.unlock() }
        return logFileURL
    }

    public var currentSessionID: String {
        sessionID
    }

    public func record(_ event: SkydivePerfEvent) {
        lock.lock()
        guard isEnabled else {
            lock.unlock()
            return
        }
        let shouldMirror = mirrorSummaryToRuntimeLog
        let effectiveEvent = event.sessionID.isEmpty
            ? SkydivePerfEvent(
                schemaVersion: event.schemaVersion,
                timestamp: event.timestamp,
                sessionID: sessionID,
                kind: event.kind,
                pressure: event.pressure,
                sessionHeader: event.sessionHeader,
                modelLoad: event.modelLoad,
                micStart: event.micStart,
                sttUtterance: event.sttUtterance,
                turnEndToEnd: event.turnEndToEnd,
                llmInference: event.llmInference,
                contextSummary: event.contextSummary,
                focusSwitch: event.focusSwitch
            )
            : event

        guard var payload = try? encoder.encode(effectiveEvent) else {
            lock.unlock()
            return
        }
        payload.append(0x0A) // newline
        appendDataLocked(payload)
        lock.unlock()

        if shouldMirror, let summary = Self.formatMirrorSummary(effectiveEvent) {
            SkydiveRuntimeLogger.shared.info("perf", summary)
        }
    }

    // MARK: - Convenience Event Recorders

    public func recordSessionHeader(
        _ payload: SessionHeaderPerfPayload,
        pressure: SkydiveSystemPressureSnapshot? = .capture()
    ) {
        record(SkydivePerfEvent(kind: .sessionHeader, pressure: pressure, sessionHeader: payload))
    }

    public func recordModelLoad(
        _ payload: ModelLoadPerfPayload,
        pressure: SkydiveSystemPressureSnapshot? = .capture()
    ) {
        record(SkydivePerfEvent(kind: .modelLoad, pressure: pressure, modelLoad: payload))
    }

    public func recordMicStart(
        _ payload: MicStartPerfPayload,
        pressure: SkydiveSystemPressureSnapshot? = .capture()
    ) {
        record(SkydivePerfEvent(kind: .micStart, pressure: pressure, micStart: payload))
    }

    public func recordSTTUtterance(
        _ payload: STTUtterancePerfSnapshot,
        pressure: SkydiveSystemPressureSnapshot? = .capture()
    ) {
        record(SkydivePerfEvent(kind: .sttUtterance, pressure: pressure, sttUtterance: payload))
    }

    public func recordTurnEndToEnd(
        _ payload: TurnEndToEndPerfPayload,
        pressure: SkydiveSystemPressureSnapshot? = .capture()
    ) {
        record(SkydivePerfEvent(kind: .turnEndToEnd, pressure: pressure, turnEndToEnd: payload))
    }

    public func recordLLMInference(
        _ payload: LLMInferencePerfPayload,
        pressure: SkydiveSystemPressureSnapshot? = .capture()
    ) {
        record(SkydivePerfEvent(kind: .llmInference, pressure: pressure, llmInference: payload))
    }

    public func recordContextSummary(
        _ payload: ContextSummaryPerfPayload,
        pressure: SkydiveSystemPressureSnapshot? = .capture()
    ) {
        record(SkydivePerfEvent(kind: .contextSummary, pressure: pressure, contextSummary: payload))
    }

    public func recordFocusSwitch(
        _ payload: FocusSwitchPerfPayload,
        pressure: SkydiveSystemPressureSnapshot? = .capture()
    ) {
        record(SkydivePerfEvent(kind: .focusSwitch, pressure: pressure, focusSwitch: payload))
    }

    // MARK: - Reading & Clearing

    /// Reads events from `.1` backup then active `perf.jsonl` in chronological order,
    /// safely skipping empty or malformed/truncated lines.
    public func readEvents(limit: Int? = nil, since: Date? = nil) -> [SkydivePerfEvent] {
        if let limit, limit <= 0 {
            return []
        }

        lock.lock()
        let activeURL = logFileURL
        let backupURL = backupFileURL
        lock.unlock()

        var events: [SkydivePerfEvent] = []
        let fm = FileManager.default
        for url in [backupURL, activeURL] where fm.fileExists(atPath: url.path) {
            guard let data = try? Data(contentsOf: url), !data.isEmpty else { continue }
            for lineSlice in data.split(separator: 0x0A, omittingEmptySubsequences: true) {
                let lineData = Data(lineSlice)
                guard let decoded = try? decoder.decode(SkydivePerfEvent.self, from: lineData) else {
                    continue
                }
                if let since, decoded.timestamp < since {
                    continue
                }
                events.append(decoded)
            }
        }

        if let limit, events.count > limit {
            return Array(events.suffix(limit))
        }
        return events
    }

    public func clearLogs() {
        lock.lock()
        defer { lock.unlock() }
        let fm = FileManager.default
        if fm.fileExists(atPath: logFileURL.path) {
            try? fm.removeItem(at: logFileURL)
        }
        if fm.fileExists(atPath: backupFileURL.path) {
            try? fm.removeItem(at: backupFileURL)
        }
    }

    // MARK: - Internals

    private func appendDataLocked(_ payload: Data) {
        let fm = FileManager.default
        let dir = logFileURL.deletingLastPathComponent()
        if !fm.fileExists(atPath: dir.path) {
            try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }

        if let attrs = try? fm.attributesOfItem(atPath: logFileURL.path),
           let existingSize = attrs[.size] as? NSNumber,
           existingSize.intValue + payload.count > maxFileBytes
        {
            if fm.fileExists(atPath: backupFileURL.path) {
                try? fm.removeItem(at: backupFileURL)
            }
            try? fm.moveItem(at: logFileURL, to: backupFileURL)
        }

        if !fm.fileExists(atPath: logFileURL.path) {
            fm.createFile(atPath: logFileURL.path, contents: payload)
            return
        }

        if let handle = try? FileHandle(forWritingTo: logFileURL) {
            defer { try? handle.close() }
            do {
                try handle.seekToEnd()
                try handle.write(contentsOf: payload)
            } catch {
                // Best-effort diagnostics must never crash dictation.
            }
        }
    }

    private static func formatMirrorSummary(_ event: SkydivePerfEvent) -> String? {
        switch event.kind {
        case .sessionHeader:
            guard let h = event.sessionHeader else { return nil }
            return "session reason=\(h.reason) chip=\"\(h.hardware.chipName)\" ram=\(String(format: "%.1f", h.hardware.physicalMemoryGB))GB cores=\(h.hardware.performanceCoreCount)P+\(h.hardware.efficiencyCoreCount)E compute=\(h.whisperComputeMode) lowMem=\(h.lowMemoryMode) vad=\(h.vadMode)"
        case .modelLoad:
            guard let m = event.modelLoad else { return nil }
            return String(format: "model_load comp=%@ variant=%@ units=%@ totalMs=%.0f reload=%@", m.component, m.variant, m.computeUnits, m.totalMs, m.wasReload ? "true" : "false")
        case .micStart:
            guard let m = event.micStart else { return nil }
            return String(format: "mic_start mode=%@ engine=%@ standby=%@ fallback=%@ totalMs=%.0f", m.captureMode, m.engineMode, m.usedStandby ? "true" : "false", m.retriedFallback ? "true" : "false", m.totalMs)
        case .sttUtterance:
            guard let s = event.sttUtterance else { return nil }
            return String(
                format: "stt engine=%@ mode=%@ wallMs=%.0f enc=%.0f dec=%.0f pre=%@(%@) fbPre=%.0f fbDraft=%.0f tok=%d ver=%d vadMax=%.1fms",
                s.engine, s.computeMode, s.sttWallMs, s.encoderTotalMs, s.decodeLoopMs,
                s.preEncodeHit ? "hit" : "miss", s.preEncodeMissReason,
                s.fallbackPreEncodeMs, s.fallbackDraftMs, s.generatedTokens, s.verifyCalls, s.vadMaxFrameMs
            )
        case .turnEndToEnd:
            guard let t = event.turnEndToEnd else { return nil }
            return String(
                format: "turn_e2e app=\"%@\" words=%d sttMs=%.0f hopMs=%.0f curMs=%.0f refMs=%.0f actMs=%.0f postVadMs=%.0f perceivedMs=%.0f swapMB=%.0f thermal=%@",
                t.appName, t.wordCount, t.sttWallMs, t.dispatchHopMs, t.cursorInspectMs, t.refineMs, t.actuatorMs,
                t.endToEndPostVadMs, t.perceivedTotalMs,
                event.pressure?.swapUsedMB ?? 0,
                event.pressure?.thermalState ?? "unknown"
            )
        case .llmInference:
            guard let l = event.llmInference else { return nil }
            return String(
                format: "llm schema=%@ mode=%@ cold=%@ spawnMs=%.0f ttftMs=%.0f totalMs=%.0f tokS=%.1f bwGBs=%.1f",
                l.schemaName, l.draftMode, l.wasColdSpawn ? "true" : "false", l.spawnMs, l.ttftMs, l.totalMs,
                l.decodeTokensPerSecond, l.effectiveBandwidthGBs
            )
        case .contextSummary:
            guard let c = event.contextSummary else { return nil }
            return String(format: "ctx_summary src=%@ chars=%d totalMs=%.0f ocrMs=%.0f llmMs=%.0f mutexMs=%.0f", c.source, c.rawChars, c.totalMs, c.ocrMs, c.llmMs, c.mutexOverheadMs)
        case .focusSwitch:
            guard let f = event.focusSwitch else { return nil }
            return String(format: "focus_switch mic=%@ totalMs=%.0f sttResetMs=%.0f", f.micActive ? "true" : "false", f.totalMs, f.sttResetMs)
        }
    }
}
