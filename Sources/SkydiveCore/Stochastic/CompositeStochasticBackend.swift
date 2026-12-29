import Foundation

/// Canonical composite backend that probes local backends in priority order, protects against
/// cascading timeouts via `BackendCircuitBreaker` + hard per-backend deadlines, and fails over automatically.
public actor CompositeStochasticBackend: StochasticModelBackend {
    public nonisolated let backendName = "Composite Local Stochastic Engine"
    private let backends: [any StochasticModelBackend]
    private let circuitBreaker: any BackendCircuitBreaking
    private let perBackendTimeoutSeconds: TimeInterval
    private var lastSucceededBackendName: String?

    public init(
        backends: [any StochasticModelBackend],
        circuitBreaker: any BackendCircuitBreaking = BackendCircuitBreaker(),
        perBackendTimeoutSeconds: TimeInterval = 15.0
    ) {
        self.backends = backends
        self.circuitBreaker = circuitBreaker
        self.perBackendTimeoutSeconds = max(0.05, perBackendTimeoutSeconds)
    }

    public func circuitBreakerMetrics() async -> [CircuitBreakerMetrics] {
        await circuitBreaker.snapshotAll()
    }

    /// Standard macOS local stack: Metal Single-Encoder + ANE Overlapped Direct (`hybrid_ane_overlapped`,
    /// primary by default unless disabled via `SKYDIVE_PREFER_METAL_DECODE=0` or overridden by `SKYDIVE_PREFER_ANE=1`
    /// or `SKYDIVE_LLM_BASE_URL`) -> Apple FoundationModels -> Local OpenAI-compatible MLX / fm serve -> ANE Direct.
    /// In `.lowMemory4GB` mode, forces Q4 `--no-ane` with idle unload, optionally shares `sharedMetalExecutor`,
    /// and skips `ANEDirectModelBackend` (~5.4 GB RSS) unless explicitly forced via `SKYDIVE_PREFER_ANE=1`.
    public static func makeDefaultMacOSStack(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        memoryMode: SkydiveMemoryBudgetMode = .fullPerformance,
        sharedMetalExecutor: LiveMetalDirectDecodeExecutor? = nil
    ) -> CompositeStochasticBackend {
        var list: [any StochasticModelBackend] = []
        let openAIConfigs = LocalEndpointConfiguration.defaultConfigurations(
            environment: environment,
            memoryProfile: memoryMode.memoryFootprintProfile
        )
        let metalConfig = MetalDecodeBackendConfiguration.fromEnvironment(
            environment,
            memoryMode: memoryMode
        )
        let rawPreferMetal = environment["SKYDIVE_PREFER_METAL_DECODE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        let metalDisabled = rawPreferMetal == "0" || rawPreferMetal == "false"
        let explicitPreferMetal = rawPreferMetal == "1" || rawPreferMetal == "true"

        let aneConfig = ANEBackendConfiguration.fromEnvironment(environment)
        let preferANE = environment["SKYDIVE_PREFER_ANE"] == "1" || environment["SKYDIVE_PREFER_ANE"]?.lowercased() == "true"
        let allowANEInList = !memoryMode.isLowMemory || preferANE
        let hasExplicitOverride = (environment["SKYDIVE_LLM_BASE_URL"]?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false)

        // Canonical default: hybrid ANE+GPU overlapped single-encoder Metal decode comes FIRST unless explicitly overridden or disabled.
        let preferMetalFirst = !metalDisabled && (explicitPreferMetal || (!preferANE && !hasExplicitOverride))

        func makeMetalBackend(_ config: MetalDecodeBackendConfiguration) -> MetalDirectDecodeBackend {
            if let sharedMetalExecutor {
                return MetalDirectDecodeBackend(configuration: config, executor: sharedMetalExecutor)
            }
            return MetalDirectDecodeBackend(configuration: config)
        }

        if preferMetalFirst, let metalConfig {
            list.append(makeMetalBackend(metalConfig))
        }

        if preferANE, allowANEInList, let aneConfig {
            list.append(ANEDirectModelBackend(configuration: aneConfig))
        }

        // If user explicitly configured SKYDIVE_LLM_BASE_URL, put it ahead of Apple FoundationModels.
        if hasExplicitOverride, let first = openAIConfigs.first {
            list.append(OpenAICompatibleLocalBackend(configuration: first))
            list.append(AppleFoundationModelsBackend())
            for config in openAIConfigs.dropFirst() {
                list.append(OpenAICompatibleLocalBackend(configuration: config))
            }
        } else {
            list.append(AppleFoundationModelsBackend())
            for config in openAIConfigs {
                list.append(OpenAICompatibleLocalBackend(configuration: config))
            }
        }

        if !preferMetalFirst, !metalDisabled, let metalConfig {
            list.append(makeMetalBackend(metalConfig))
        }

        if !preferANE, allowANEInList, let aneConfig {
            list.append(ANEDirectModelBackend(configuration: aneConfig))
        }

        return CompositeStochasticBackend(backends: list)
    }

    public func shutdown() async {
        for backend in backends {
            await backend.shutdown()
        }
    }

    public nonisolated func terminateImmediately() {
        for backend in backends {
            backend.terminateImmediately()
        }
    }

    public func activeChildProcessIDs() async -> [Int32] {
        var pids: [Int32] = []
        var seen = Set<Int32>()
        for backend in backends {
            for pid in await backend.activeChildProcessIDs() where pid > 0 {
                if seen.insert(pid).inserted {
                    pids.append(pid)
                }
            }
        }
        return pids
    }

    public func activeBackendName() -> String {
        lastSucceededBackendName ?? "None (awaiting first local inference)"
    }

    public func probeAllBackends() async -> [StochasticBackendStatus] {
        var results: [StochasticBackendStatus] = []
        for backend in backends {
            let status = await backend.checkHealth()
            results.append(status)
        }
        return results
    }

    public func checkHealth() async -> StochasticBackendStatus {
        let statuses = await probeAllBackends()
        if let firstAvailable = statuses.first(where: \.isAvailable) {
            return StochasticBackendStatus(
                backendName: firstAvailable.backendName,
                isAvailable: true,
                detail: firstAvailable.detail,
                activeModel: firstAvailable.activeModel
            )
        }
        let summary = statuses.map { "\($0.backendName): \($0.detail)" }.joined(separator: "; ")
        return StochasticBackendStatus(
            backendName: backendName,
            isAvailable: false,
            detail: summary.isEmpty ? "No backends configured" : summary,
            activeModel: nil
        )
    }

    public func generateStructured<T: StructuredGenerable>(
        _ type: T.Type,
        request: StochasticGenerationRequest
    ) async throws -> T {
        guard !backends.isEmpty else {
            throw StochasticBackendError.allBackendsFailed(["No stochastic backends configured"])
        }

        var failureReasons: [String] = []
        for backend in backends {
            let allowed = await circuitBreaker.shouldAllowRequest(for: backend.backendName)
            guard allowed else {
                failureReasons.append("\(backend.backendName): skipped (circuit breaker OPEN)")
                continue
            }
            do {
                let output = try await ExecutionDeadline.run(
                    timeoutSeconds: perBackendTimeoutSeconds,
                    operationName: backend.backendName
                ) {
                    try await backend.generateStructured(type, request: request)
                }
                await circuitBreaker.recordSuccess(for: backend.backendName)
                lastSucceededBackendName = backend.backendName
                return output
            } catch {
                await circuitBreaker.recordFailure(for: backend.backendName, reason: error.localizedDescription)
                failureReasons.append("\(backend.backendName): \(error.localizedDescription)")
            }
        }

        throw StochasticBackendError.allBackendsFailed(failureReasons)
    }
}
