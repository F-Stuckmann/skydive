import CoreML
import Foundation

// Inspects compiled CoreML (.mlmodelc) MLProgram compute placement using Apple's
// MLComputePlan API (macOS 14.4+), reporting exact op counts & percentages assigned to
// Neural Engine (ANE), CPU, and GPU, plus top non-ANE op types.
//
// Usage:
//   inspect_mlcomputeplan <model.mlmodelc> [--function <name>] [--compute-units cpu_and_ne|all|cpu_only]

struct ComputePlanSummary: Codable {
    let modelPath: String
    let functionName: String
    let computeUnits: String
    let totalOps: Int
    let neuralEngineOps: Int
    let cpuOps: Int
    let gpuOps: Int
    let unknownOps: Int
    let neuralEnginePct: Double
    let cpuPct: Double
    let gpuPct: Double
    let totalEstimatedCost: Double
    let neuralEngineCostPct: Double
    let cpuCostPct: Double
    let gpuCostPct: Double
    let topNonANEOps: [[String: String]]
    let topANEOps: [[String: String]]
    let deviceUsageBreakdown: [String: Int]
    let costUnavailable: Bool
}

enum CLIError: Error, LocalizedError {
    case invalidArgs(String)
    case unsupportedOS
    case unexpectedStructure(String)

    var errorDescription: String? {
        switch self {
        case .invalidArgs(let m): return m
        case .unsupportedOS: return "MLComputePlan requires macOS 14.4 or newer."
        case .unexpectedStructure(let m): return m
        }
    }
}

@available(macOS 14.4, *)
func deviceLabel(_ dev: MLComputeDevice) -> String {
    switch dev {
    case .neuralEngine: return "neuralEngine"
    case .cpu: return "cpu"
    case .gpu: return "gpu"
    @unknown default: return "unknown"
    }
}

@available(macOS 14.4, *)
func run() async throws {
    let args = Array(CommandLine.arguments.dropFirst())
    guard let modelPath = args.first, !modelPath.hasPrefix("-") else {
        throw CLIError.invalidArgs("Usage: inspect_mlcomputeplan <model.mlmodelc> [--function <name>] [--compute-units cpu_and_ne|all|cpu_only]")
    }

    var functionName: String? = nil
    var computeUnitsStr = "cpu_and_ne"
    var i = 1
    while i < args.count {
        switch args[i] {
        case "--function":
            guard i + 1 < args.count else { throw CLIError.invalidArgs("--function requires a value") }
            functionName = args[i + 1]
            i += 2
        case "--compute-units":
            guard i + 1 < args.count else { throw CLIError.invalidArgs("--compute-units requires a value") }
            computeUnitsStr = args[i + 1].lowercased()
            i += 2
        default:
            throw CLIError.invalidArgs("Unknown argument: \(args[i])")
        }
    }

    let config = MLModelConfiguration()
    switch computeUnitsStr {
    case "cpu_and_ne", "ane": config.computeUnits = .cpuAndNeuralEngine
    case "all": config.computeUnits = .all
    case "cpu_only", "cpu": config.computeUnits = .cpuOnly
    case "cpu_and_gpu", "gpu": config.computeUnits = .cpuAndGPU
    default: throw CLIError.invalidArgs("Invalid --compute-units: \(computeUnitsStr)")
    }
    if let fn = functionName {
        if #available(macOS 15.0, *) {
            config.functionName = fn
        }
    }

    let modelURL = URL(fileURLWithPath: modelPath)
    let plan = try await MLComputePlan.load(contentsOf: modelURL, configuration: config)

    let targetBlock: MLModelStructure.Program.Block
    let resolvedFnName: String
    switch plan.modelStructure {
    case .program(let program):
        if let fn = functionName, let pFn = program.functions[fn] {
            targetBlock = pFn.block
            resolvedFnName = fn
        } else if let pFn = program.functions["main"] {
            targetBlock = pFn.block
            resolvedFnName = "main"
        } else if let (k, v) = program.functions.sorted(by: { $0.key < $1.key }).first {
            targetBlock = v.block
            resolvedFnName = k
        } else {
            throw CLIError.unexpectedStructure("MLProgram has no functions")
        }
    case .neuralNetwork:
        throw CLIError.unexpectedStructure("Model is NeuralNetwork, expected MLProgram")
    case .pipeline:
        throw CLIError.unexpectedStructure("Model is Pipeline, expected MLProgram")
    case .unsupported:
        throw CLIError.unexpectedStructure("Model structure is unsupported")
    @unknown default:
        throw CLIError.unexpectedStructure("Unknown MLModelStructure")
    }

    var neOps = 0, cpuOps = 0, gpuOps = 0, unknownOps = 0
    var neCost = 0.0, cpuCost = 0.0, gpuCost = 0.0, totalCost = 0.0
    var costUnavailable = false
    var nonANECounts: [String: Int] = [:]
    var nonANECosts: [String: Double] = [:]
    var aneCounts: [String: Int] = [:]
    var devBreakdown: [String: Int] = [:]

    func walk(block: MLModelStructure.Program.Block) {
        for op in block.operations {
            let usage = plan.deviceUsage(for: op)
            let costObj = plan.estimatedCost(of: op)
            let cost = costObj?.weight ?? 0.0
            if costObj == nil {
                costUnavailable = true
            }
            let opName = op.operatorName
            if let preferred = usage?.preferred {
                let lbl = deviceLabel(preferred)
                devBreakdown[lbl, default: 0] += 1
                totalCost += cost
                switch preferred {
                case .neuralEngine:
                    neOps += 1
                    neCost += cost
                    aneCounts[opName, default: 0] += 1
                case .cpu:
                    cpuOps += 1
                    cpuCost += cost
                    let key = "\(opName) [cpu]"
                    nonANECounts[key, default: 0] += 1
                    nonANECosts[key, default: 0.0] += cost
                case .gpu:
                    gpuOps += 1
                    gpuCost += cost
                    let key = "\(opName) [gpu]"
                    nonANECounts[key, default: 0] += 1
                    nonANECosts[key, default: 0.0] += cost
                @unknown default:
                    unknownOps += 1
                }
            } else {
                unknownOps += 1
                devBreakdown["none", default: 0] += 1
            }

            // Recurse into nested blocks (e.g., cond / while)
            for nested in op.blocks {
                walk(block: nested)
            }
        }
    }

    walk(block: targetBlock)

    let totalOps = neOps + cpuOps + gpuOps + unknownOps
    func pct(_ part: Int, _ total: Int) -> Double {
        total > 0 ? (Double(part) * 100.0 / Double(total)) : 0.0
    }
    func cpct(_ part: Double, _ total: Double) -> Double {
        total > 0 ? (part * 100.0 / total) : 0.0
    }

    let topNonANE = nonANECounts.sorted { a, b in
        let ca = nonANECosts[a.key] ?? 0
        let cb = nonANECosts[b.key] ?? 0
        if ca != cb { return ca > cb }
        return a.value > b.value
    }.prefix(15).map { (k, v) in
        [
            "op": k,
            "count": String(v),
            "costPct": String(format: "%.2f", cpct(nonANECosts[k] ?? 0, totalCost)),
        ]
    }
    let topANE = aneCounts.sorted { $0.value > $1.value }.prefix(10).map { (k, v) in
        ["op": k, "count": String(v)]
    }

    let summary = ComputePlanSummary(
        modelPath: modelPath,
        functionName: resolvedFnName,
        computeUnits: computeUnitsStr,
        totalOps: totalOps,
        neuralEngineOps: neOps,
        cpuOps: cpuOps,
        gpuOps: gpuOps,
        unknownOps: unknownOps,
        neuralEnginePct: (pct(neOps, totalOps) * 100).rounded() / 100,
        cpuPct: (pct(cpuOps, totalOps) * 100).rounded() / 100,
        gpuPct: (pct(gpuOps, totalOps) * 100).rounded() / 100,
        totalEstimatedCost: (totalCost * 10000).rounded() / 10000,
        neuralEngineCostPct: (cpct(neCost, totalCost) * 100).rounded() / 100,
        cpuCostPct: (cpct(cpuCost, totalCost) * 100).rounded() / 100,
        gpuCostPct: (cpct(gpuCost, totalCost) * 100).rounded() / 100,
        topNonANEOps: topNonANE,
        topANEOps: topANE,
        deviceUsageBreakdown: devBreakdown,
        costUnavailable: costUnavailable
    )

    let enc = JSONEncoder()
    enc.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try enc.encode(summary)
    print(String(data: data, encoding: .utf8)!)
}

let semaphore = DispatchSemaphore(value: 0)
var exitCode: Int32 = 0
Task {
    do {
        if #available(macOS 14.4, *) {
            try await run()
        } else {
            throw CLIError.unsupportedOS
        }
    } catch {
        fputs("ERROR: \(error.localizedDescription)\n", stderr)
        exitCode = 1
    }
    semaphore.signal()
}
semaphore.wait()
exit(exitCode)
