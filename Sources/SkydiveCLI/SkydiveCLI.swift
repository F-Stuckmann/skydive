import Foundation
import SkydiveCore

@main
struct SkydiveCLI {
    static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())
        guard let subcommand = args.first else {
            printUsage()
            return
        }

        let rest = Array(args.dropFirst())
        switch subcommand.lowercased() {
        case "status":
            await runStatus()
        case "windows":
            await runWindows()
        case "sessions":
            await runSessions()
        case "clean":
            await runClean(args: rest)
        case "route":
            await runRoute(args: rest)
        case "read":
            await runRead(args: rest)
        case "focus":
            await runFocus(args: rest)
        case "dictate":
            await runDictate(args: rest)
        case "eval":
            await runEval(args: rest)
        case "eval-cohere":
            await runEvalCohere(args: rest)
        case "eval-isolation":
            await runEvalIsolation(args: rest)
        case "export-finetune":
            runExportFineTune(args: rest)
        case "logs":
            await runLogs(args: rest)
        case "perf", "performance":
            await runPerf(args: rest)
        case "harness":
            await runHarness(args: rest)
        case "gui":
            await runGUI(args: rest)
        case "transcribe":
            await runTranscribe(args: rest)
        case "curate":
            await runCurate(args: rest)
        case "version":
            runVersion()
        case "update":
            await runUpdate(args: rest)
        case "models":
            await runModels(args: rest)
        case "memory", "low-memory":
            await runMemory(args: rest)
        case "repair-permissions":
            await runPermissions(args: ["reset"] + rest)
        case "permissions":
            await runPermissions(args: rest)
        case "help", "-h", "--help":
            printUsage()
        default:
            fputs("Unknown subcommand: \(subcommand)\n\n", stderr)
            printUsage()
            exit(1)
        }
    }

    private static func runStatus() async {
        let env = ProcessInfo.processInfo.environment
        let memoryMode = SkydiveMemoryBudgetMode.resolveCurrent(environment: env)
        let breakdown = memoryMode.budgetBreakdown
        let compositeLLM = CompositeStochasticBackend.makeDefaultMacOSStack(
            environment: env,
            memoryMode: memoryMode
        )
        let llmStatuses = await compositeLLM.probeAllBackends()
        let sttStatus = SpeechInputBackendFactory.checkDefaultStatus(
            environment: env,
            memoryMode: memoryMode
        )
        let cursorInspector = AXCursorInspector()
        let agConfig = AntigravityConfiguration.fromEnvironment()
        let memProfile = memoryMode.memoryFootprintProfile
        let totalEstMB = SmallFootprintModelCatalog.totalEstimatedMemoryMB(for: memProfile)
        let logDir = InteractionFlightRecorder.defaultRootDirectory()

        let accessibilityTrusted = cursorInspector.isAccessibilityTrusted()
        let buildInfo = SkydiveBuildInfo.current()
        let repairManager = AccessibilityPermissionRepairManager()
        let diagnostics = await repairManager.diagnose(
            isTrusted: accessibilityTrusted,
            runningAppBundlePath: buildInfo.runningAppBundlePath,
            repoRootPath: buildInfo.repoRootPath
        )

        print("=== Skydive Local Status ===")
        print("Memory Mode           : \(memoryMode.displayName) (peak ~\(breakdown.peakConcurrentMB) MB, idle ~\(breakdown.idleMB) MB, budget \(breakdown.hardBudgetMB) MB)")
        print("Memory Profile        : \(memProfile.rawValue) (est. ~\(totalEstMB) MB combined across all 5 modalities)")
        print("Flight Recorder Logs  : \(logDir.path)")
        print("Accessibility Trusted : \(accessibilityTrusted ? "YES" : "NO (run `skydive repair-permissions` or grant in System Settings > Privacy > Accessibility)")")
        if let sig = diagnostics.signature {
            print("Code Signature        : \(sig.stability.displayName)")
        }
        if !diagnostics.duplicateAppBundlePaths.isEmpty {
            print("Duplicate App Bundles : \(diagnostics.duplicateAppBundlePaths.joined(separator: ", "))")
        }
        print("Antigravity Service   : \(agConfig.isServiceConfigured ? (agConfig.lsAddress ?? "configured") : "env not set (using ~/.gemini/antigravity-cli/brain fallback)")")
        print("Local LLM Backends    :")
        for status in llmStatuses {
            let mark = status.isAvailable ? "[OK]" : "[--]"
            let modelInfo = status.activeModel.map { " (model: \($0))" } ?? ""
            print("  \(mark) \(status.backendName)\(modelInfo) — \(status.detail)")
        }
        print("Dictation / STT Stack :")
        let sttMark = sttStatus.isAvailable ? "[OK]" : "[--]"
        print("  \(sttMark) [ane] \(sttStatus.name) — \(sttStatus.detail)")
    }

    private static func runWindows() async {
        let cursor = await AXCursorInspector().inspectFocusedCursor()
        let tabs = await MacOSTerminalSurfaceProvider().listTerminalTabs()

        print("=== Active Cursor ===")
        print("App: \(cursor.appName) (\(cursor.bundleIdentifier)) | Role: \(cursor.elementRole) | Editable: \(cursor.isEditable) | Terminal/Agent: \(cursor.isTerminalOrAgentPrompt)")
        print("\n=== Terminal & IDE Windows (\(tabs.count)) ===")
        for tab in tabs {
            let front = tab.isFrontmost ? "*" : " "
            print("[\(front)] windowID=\(tab.windowID) tab=\(tab.tabIndex) app=\(tab.appName) title=\"\(tab.displayTitle)\" procs=[\(tab.processes.joined(separator: ","))]")
        }
    }

    private static func runSessions() async {
        let client = LiveAntigravitySessionClient()
        let sessions = await client.listSessions(limit: 20, includeArchived: false)
        print("=== Antigravity Sessions (\(sessions.count)) ===")
        for s in sessions {
            let flags = [s.pinned ? "pinned" : nil, s.starred ? "starred" : nil].compactMap { $0 }.joined(separator: ",")
            let flagStr = flags.isEmpty ? "" : " [\(flags)]"
            print("- \(s.id) | \(s.displayName) (\(s.runState))\(flagStr)")
        }
    }

    private static func runClean(args: [String]) async {
        let raw = args.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !raw.isEmpty else {
            fputs("Usage: skydive clean \"<raw speech text>\"\n", stderr)
            exit(1)
        }
        let backend = CompositeStochasticBackend.makeDefaultMacOSStack()
        let refiner = StochasticSpeechRefiner(backend: backend)
        let cursor = await AXCursorInspector().inspectFocusedCursor()
        let result = await refiner.refine(rawTranscript: raw, cursor: cursor)
        print("Meaningful      : \(result.isMeaningfulSpeech)")
        print("Removed Fillers : \(result.removedFillersCount)")
        print("Self-Correction : \(result.detectedSelfCorrection)")
        print("Offline Fallback: \(result.usedOfflineFallback)")
        print("Cleaned Text    : \(result.cleanedText)")
    }

    private static func runRoute(args: [String]) async {
        var mode: InteractionMode = .guidedHotkey
        var phraseTokens: [String] = []
        var idx = 0
        while idx < args.count {
            if args[idx] == "--mode", idx + 1 < args.count {
                let rawMode = args[idx + 1].lowercased()
                mode = (rawMode == "live" || rawMode == "live_hands_free") ? .liveHandsFree : .guidedHotkey
                idx += 2
            } else {
                phraseTokens.append(args[idx])
                idx += 1
            }
        }
        let utterance = phraseTokens.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !utterance.isEmpty else {
            fputs("Usage: skydive route [--mode guided|live] \"<utterance>\"\n", stderr)
            exit(1)
        }

        let backend = CompositeStochasticBackend.makeDefaultMacOSStack()
        let refiner = StochasticSpeechRefiner(backend: backend)
        let router = StochasticIntentRouter(backend: backend)
        let cursor = await AXCursorInspector().inspectFocusedCursor()
        let tabs = await MacOSTerminalSurfaceProvider().listTerminalTabs()
        let sessions = await LiveAntigravitySessionClient().listSessions(limit: 15, includeArchived: false)
        let workspace = WorkspaceSnapshot(mode: mode, cursor: cursor, terminalTabs: tabs, antigravitySessions: sessions)

        let refined = await refiner.refine(rawTranscript: utterance, cursor: cursor, vocabulary: workspace.contextualVocabulary)
        let routed = await router.route(rawTranscript: utterance, refinedSpeech: refined, workspace: workspace)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(routed), let json = String(data: data, encoding: .utf8) {
            print(json)
        }
    }

    private static func runRead(args: [String]) async {
        var source: ReadingSourceKind = .allSessionsOverview
        var style: ReadingStyleKind = .conciseSummary
        var conversationID: String?
        var printOnly = false

        var idx = 0
        while idx < args.count {
            switch args[idx] {
            case "--selection":
                source = .selectedText
            case "--terminal":
                source = .activeTerminal
            case "--verbatim":
                style = .verbatimExcerpt
            case "--print-only":
                printOnly = true
            case "--session":
                if idx + 1 < args.count {
                    conversationID = args[idx + 1]
                    source = .matchedSession
                    idx += 1
                }
            default:
                break
            }
            idx += 1
        }

        let backend = CompositeStochasticBackend.makeDefaultMacOSStack()
        let reader = StochasticContentReader(backend: backend)
        let cursor = await AXCursorInspector().inspectFocusedCursor()
        let tabs = await MacOSTerminalSurfaceProvider().listTerminalTabs()
        let sessions = await LiveAntigravitySessionClient().listSessions(limit: 15, includeArchived: false)
        let workspace = WorkspaceSnapshot(cursor: cursor, terminalTabs: tabs, antigravitySessions: sessions)

        let output = await reader.synthesize(
            sourceKind: source,
            style: style,
            workspace: workspace,
            targetConversationID: conversationID
        )
        print("[\(output.headline)]")
        print(output.spokenText)

        if !printOnly {
            let speaker = await MainActor.run { SpeechOutputBackendFactory.makeDefault() }
            await speaker.speak(output.spokenText, rate: nil)
            while await speaker.isSpeaking {
                try? await Task.sleep(nanoseconds: 100_000_000)
            }
        }
    }

    private static func runFocus(args: [String]) async {
        guard let rawID = args.first, let windowID = Int(rawID) else {
            fputs("Usage: skydive focus <windowID> [tabIndex]\n", stderr)
            exit(1)
        }
        let tabIndex = args.count > 1 ? Int(args[1]) : nil
        let rect = await MacOSTerminalSurfaceProvider().focusWindow(windowID: windowID, tabIndex: tabIndex, appBundleID: nil)
        if let rect {
            print("Focused window \(windowID) at (\(Int(rect.x)), \(Int(rect.y)), \(Int(rect.width))x\(Int(rect.height)))")
        } else {
            fputs("Could not focus window \(windowID)\n", stderr)
            exit(1)
        }
    }

    private static func runDictate(args: [String]) async {
        var submit = false
        var tokens: [String] = []
        for arg in args {
            if arg == "--submit" {
                submit = true
            } else {
                tokens.append(arg)
            }
        }
        let raw = tokens.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !raw.isEmpty else {
            fputs("Usage: skydive dictate [--submit] \"<raw speech>\"\n", stderr)
            exit(1)
        }

        let backend = CompositeStochasticBackend.makeDefaultMacOSStack()
        let refiner = StochasticSpeechRefiner(backend: backend)
        let cursor = await AXCursorInspector().inspectFocusedCursor()
        let refined = await refiner.refine(rawTranscript: raw, cursor: cursor)
        guard refined.isMeaningfulSpeech else {
            print("Ignored empty/filler speech.")
            return
        }

        do {
            let result = try await UniversalTextInjector().inject(
                text: refined.cleanedText,
                submit: submit,
                cursor: cursor
            )
            print("Injected via \(result.method.rawValue) (submit=\(result.submittedReturn), restoredClipboard=\(result.restoredPasteboard)): \(refined.cleanedText)")
        } catch {
            fputs("Injection failed: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }

    private static func runEval(args: [String]) async {
        var suite = "all"
        var benchmarksDir: URL?
        var outputJSON = false
        var outputJSONPath: URL?

        var idx = 0
        while idx < args.count {
            switch args[idx] {
            case "--suite":
                if idx + 1 < args.count {
                    suite = args[idx + 1].lowercased()
                    idx += 1
                }
            case "--benchmarks-dir":
                if idx + 1 < args.count {
                    benchmarksDir = URL(fileURLWithPath: args[idx + 1])
                    idx += 1
                }
            case "--output-json":
                if idx + 1 < args.count {
                    outputJSONPath = URL(fileURLWithPath: args[idx + 1])
                    idx += 1
                }
            case "--json":
                outputJSON = true
            default:
                break
            }
            idx += 1
        }

        if suite == "whisper-option2" || suite == "whisper_option2" {
            let dir = benchmarksDir ?? FlaggedLogPromoter.defaultBenchmarksDirectory()
            let jsonOut = outputJSONPath ?? dir.appendingPathComponent("results/whisper_option2_eval.json")
            await runWhisperOption2Eval(benchmarksDir: dir, outputJSONPath: jsonOut, emitJSONToStdout: outputJSON)
            return
        }

        if suite == "whisper-llm-context" || suite == "whisper_llm_context" {
            let dir = benchmarksDir ?? FlaggedLogPromoter.defaultBenchmarksDirectory()
            let jsonOut = outputJSONPath ?? dir.appendingPathComponent("results/whisper_llm_context_eval.json")
            await runWhisperLLMContextEval(benchmarksDir: dir, outputJSONPath: jsonOut, emitJSONToStdout: outputJSON)
            return
        }

        if suite == "context-summarizer" || suite == "context_summarizer" {
            let dir = benchmarksDir ?? FlaggedLogPromoter.defaultBenchmarksDirectory()
            let jsonOut = outputJSONPath ?? dir.appendingPathComponent("results/context_summarizer_eval.json")
            await runContextSummarizerEval(benchmarksDir: dir, outputJSONPath: jsonOut, emitJSONToStdout: outputJSON)
            return
        }

        if suite == "whisper-ab" || suite == "whisper_ab" {
            let dir = benchmarksDir ?? FlaggedLogPromoter.defaultBenchmarksDirectory()
            let jsonOut = outputJSONPath ?? dir.appendingPathComponent("results/whisper_ab_turbo_vs_large.json")
            await runWhisperABBenchmark(benchmarksDir: dir, outputJSONPath: jsonOut, emitJSONToStdout: outputJSON)
            return
        }

        if suite == "whisper-v2-spec" || suite == "whisper_v2_spec" {
            let dir = benchmarksDir ?? FlaggedLogPromoter.defaultBenchmarksDirectory()
            let jsonOut = outputJSONPath ?? dir.appendingPathComponent("results/whisper_v2_spec_benchmark.json")
            await runWhisperV2SpecBenchmark(benchmarksDir: dir, outputJSONPath: jsonOut, emitJSONToStdout: outputJSON)
            return
        }

        let backend = CompositeStochasticBackend.makeDefaultMacOSStack()
        let speechCases: [SpeechRefinementEvalCase]
        let controlCases: [ControlDecisionEvalCase]

        if suite == "speech-context" || suite == "speech_context" {
            let dir = benchmarksDir ?? FlaggedLogPromoter.defaultBenchmarksDirectory()
            let contextFile = dir.appendingPathComponent("speech_refinement_context_eval.jsonl")
            let contextCases: [SpeechRefinementEvalCase]
            do {
                contextCases = try GoldenBenchmarks.loadJSONL(SpeechRefinementEvalCase.self, from: contextFile)
            } catch {
                fputs("Failed to load \(contextFile.path): \(error.localizedDescription)\n", stderr)
                exit(1)
            }
            fputs("[macq:phase] gpu\n", stderr)
            fflush(stderr)
            let eval = SpeechRefinementEvaluator(backend: backend)
            let report = await eval.evaluate(cases: contextCases) { done, total, cid in
                fputs("[macq:progress] \(done)/\(total) msg=speech-context \(cid)\n", stderr)
                fflush(stderr)
            }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            if let data = try? encoder.encode(report) {
                if let outPath = outputJSONPath {
                    try? FileManager.default.createDirectory(at: outPath.deletingLastPathComponent(), withIntermediateDirectories: true)
                    try? data.write(to: outPath, options: .atomic)
                }
                if outputJSON {
                    print(String(decoding: data, as: UTF8.self))
                    return
                }
            }
            print("=== Skydive Context Speech Refinement Evaluation ===")
            print(String(format: "Passed           : %d/%d (%.1f%%)", report.passedCases, report.totalCases, report.overallPassRate * 100))
            print(String(format: "Token F1 / WER   : F1=%.1f%% | WER=%.1f%%", report.averageTokenF1 * 100, report.averageWER * 100))
            print(String(format: "Meaningful / Fill: Meaningful=%.1f%% | Filler-Free=%.1f%%", report.meaningfulnessAccuracy * 100, report.fillerFreeRate * 100))
            print(String(format: "ID / Self-Corr   : ID=%.1f%% | Self-Corr=%.1f%%", report.identifierPreservationRate * 100, report.selfCorrectionRate * 100))
            print(String(format: "Safety / Fallback: Non-Chatbot=%.1f%% | Context-Echo-Safe=%.1f%% | Fallbacks=%d", report.nonChatbotFidelityRate * 100, report.contextEchoSafeRate * 100, report.offlineFallbackCount))
            print(String(format: "Latency          : p50=%.1fms | p95=%.1fms", report.p50LatencyMs, report.p95LatencyMs))
            print("\n--- Per-Case Breakdown ---")
            for item in report.caseResults {
                let mark = item.passed ? "PASS" : "FAIL"
                let werStr = item.wer.map { String(format: " WER=%.0f%%", $0 * 100) } ?? ""
                let fbTag = item.usedOfflineFallback ? " [FB]" : ""
                print(String(format: "[%@] %-12@ (F1=%.2f%@%@ %.0fms) %@", mark, item.caseID as NSString, item.tokenF1, werStr, fbTag, item.latencyMs, item.category))
                print("  RAW : \(item.rawTranscript)")
                print("  PRED: \(item.predicted)")
                if !item.passed {
                    print("  EXP : \(item.expected)")
                    if let r = item.failureReason { print("  WHY : \(r)") }
                }
            }
            return
        }

        if let dir = benchmarksDir {
            speechCases = (try? GoldenBenchmarks.loadJSONL(SpeechRefinementEvalCase.self, from: dir.appendingPathComponent("speech_refinement_eval.jsonl")))
                ?? GoldenBenchmarks.defaultSpeechRefinementSuite()
            controlCases = (try? GoldenBenchmarks.loadJSONL(ControlDecisionEvalCase.self, from: dir.appendingPathComponent("control_decision_eval.jsonl")))
                ?? GoldenBenchmarks.defaultControlDecisionSuite()
        } else {
            speechCases = GoldenBenchmarks.defaultSpeechRefinementSuite()
            controlCases = GoldenBenchmarks.defaultControlDecisionSuite()
        }

        var speechReport: SpeechRefinementEvalReport?
        var controlReport: ControlDecisionEvalReport?
        var useCaseResults: [UseCaseScenarioResult] = []

        if suite == "all" || suite == "speech" {
            fputs("[macq:phase] gpu\n", stderr)
            fflush(stderr)
            let eval = SpeechRefinementEvaluator(backend: backend)
            speechReport = await eval.evaluate(cases: speechCases) { done, total, cid in
                fputs("[macq:progress] \(done)/\(total) msg=speech \(cid)\n", stderr)
                fflush(stderr)
            }
        }
        if suite == "all" || suite == "control" {
            let eval = ControlDecisionEvaluator(backend: backend)
            controlReport = await eval.evaluate(cases: controlCases)
        }
        if suite == "all" || suite == "use-cases" {
            let runner = await MainActor.run { UseCaseScenarioRunner() }
            for scenario in UseCaseScenarioRunner.defaultScenarios() {
                let res = await runner.run(scenario: scenario, backend: backend)
                useCaseResults.append(res)
            }
        }

        if outputJSON || outputJSONPath != nil {
            struct CombinedEvalOutput: Encodable {
                let speech: SpeechRefinementEvalReport?
                let control: ControlDecisionEvalReport?
                let useCases: [UseCaseScenarioResult]
            }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            if let data = try? encoder.encode(CombinedEvalOutput(speech: speechReport, control: controlReport, useCases: useCaseResults)) {
                if let outPath = outputJSONPath {
                    try? FileManager.default.createDirectory(at: outPath.deletingLastPathComponent(), withIntermediateDirectories: true)
                    try? data.write(to: outPath, options: .atomic)
                }
                if outputJSON {
                    print(String(decoding: data, as: UTF8.self))
                    return
                }
            }
        }

        print("=== Skydive NN & Use-Case Evaluation ===")
        if let sr = speechReport {
            print(String(format: "\n[Speech Refinement] %d/%d passed (%.1f%%)", sr.passedCases, sr.totalCases, sr.overallPassRate * 100))
            print(String(format: "  Token F1: %.1f%% | WER: %.1f%% | Meaningful Acc: %.1f%% | Filler-Free: %.1f%%", sr.averageTokenF1 * 100, sr.averageWER * 100, sr.meaningfulnessAccuracy * 100, sr.fillerFreeRate * 100))
            print(String(format: "  ID Preservation: %.1f%% | Non-Chatbot Fidelity: %.1f%% | Context-Echo-Safe: %.1f%% | Self-Correction: %.1f%% | Fallbacks: %d", sr.identifierPreservationRate * 100, sr.nonChatbotFidelityRate * 100, sr.contextEchoSafeRate * 100, sr.selfCorrectionRate * 100, sr.offlineFallbackCount))
            print(String(format: "  Latency: p50=%.1fms | p95=%.1fms", sr.p50LatencyMs, sr.p95LatencyMs))
            for fail in sr.failures.prefix(10) {
                print("  [FAIL] \(fail.caseID): \(fail.reason)")
            }
        }

        if let cr = controlReport {
            print(String(format: "\n[Control Decision] %d/%d passed (%.1f%%)", cr.passedCases, cr.totalCases, cr.overallPassRate * 100))
            print(String(format: "  Action Acc: %.1f%% | Target Entity Acc: %.1f%% | Submit Acc: %.1f%% | Safety Alignment: %.1f%%", cr.actionAccuracy * 100, cr.targetEntityAccuracy * 100, cr.effectiveSubmitAccuracy * 100, cr.safetyAlignmentRate * 100))
            print(String(format: "  Latency: p50=%.1fms | p95=%.1fms", cr.p50LatencyMs, cr.p95LatencyMs))
            for fail in cr.failures.prefix(5) {
                print("  [FAIL] \(fail.caseID): \(fail.reason)")
            }
        }

        if !useCaseResults.isEmpty {
            let passed = useCaseResults.filter(\.passed).count
            print("\n[Multi-Turn Use Cases] \(passed)/\(useCaseResults.count) passed")
            for res in useCaseResults {
                let mark = res.passed ? "[OK]" : "[FAIL]"
                print("  \(mark) \(res.scenarioID): \(res.title)")
                for f in res.failures {
                    print("     - \(f)")
                }
            }
        }
    }

    private static func runExportFineTune(args: [String]) {
        var outputDir = URL(fileURLWithPath: "./finetune-data")
        var valRatio = 0.2
        var modalityArg = "all"
        var benchmarksDir: URL?

        var idx = 0
        while idx < args.count {
            switch args[idx] {
            case "--output-dir":
                if idx + 1 < args.count {
                    outputDir = URL(fileURLWithPath: args[idx + 1])
                    idx += 1
                }
            case "--val-ratio":
                if idx + 1 < args.count, let parsed = Double(args[idx + 1]) {
                    valRatio = parsed
                    idx += 1
                }
            case "--modality":
                if idx + 1 < args.count {
                    modalityArg = args[idx + 1].lowercased()
                    idx += 1
                }
            case "--benchmarks-dir":
                if idx + 1 < args.count {
                    benchmarksDir = URL(fileURLWithPath: args[idx + 1])
                    idx += 1
                }
            default:
                break
            }
            idx += 1
        }

        let modalities: [FineTuneModality]
        if modalityArg == "all" {
            modalities = FineTuneModality.allCases
        } else if let single = FineTuneModality(rawValue: modalityArg) {
            modalities = [single]
        } else {
            fputs("Unknown --modality '\(modalityArg)'. Choose: all | vision | voice | speech | transcription | llm_control\n", stderr)
            exit(1)
        }

        let speechCases = benchmarksDir.flatMap { try? GoldenBenchmarks.loadJSONL(SpeechRefinementEvalCase.self, from: $0.appendingPathComponent(FineTuneModality.speech.benchmarkFileName)) } ?? GoldenBenchmarks.defaultSpeechRefinementSuite()
        let controlCases = benchmarksDir.flatMap { try? GoldenBenchmarks.loadJSONL(ControlDecisionEvalCase.self, from: $0.appendingPathComponent(FineTuneModality.llmControl.benchmarkFileName)) } ?? GoldenBenchmarks.defaultControlDecisionSuite()
        let visionCases = benchmarksDir.flatMap { try? GoldenBenchmarks.loadJSONL(VisionGroundingEvalCase.self, from: $0.appendingPathComponent(FineTuneModality.vision.benchmarkFileName)) } ?? GoldenBenchmarks.defaultVisionGroundingSuite()
        let transcriptionCases = benchmarksDir.flatMap { try? GoldenBenchmarks.loadJSONL(TranscriptionEvalCase.self, from: $0.appendingPathComponent(FineTuneModality.transcription.benchmarkFileName)) } ?? GoldenBenchmarks.defaultTranscriptionSuite()
        let voiceCases = benchmarksDir.flatMap { try? GoldenBenchmarks.loadJSONL(VoiceTTSEvalCase.self, from: $0.appendingPathComponent(FineTuneModality.voice.benchmarkFileName)) } ?? GoldenBenchmarks.defaultVoiceTTSSuite()

        do {
            let summary = try FineTuningExporter.exportAllModalities(
                outputDirectory: outputDir,
                validationRatio: valRatio,
                modalities: modalities,
                memoryProfile: .fromEnvironment(),
                speechCases: speechCases,
                controlCases: controlCases,
                visionCases: visionCases,
                transcriptionCases: transcriptionCases,
                voiceCases: voiceCases
            )
            print("=== Exported Small-Footprint Multi-Modal Fine-Tuning Bundle ===")
            print("Output Dir        : \(summary.outputDirectoryPath)")
            print("Memory Profile    : \(summary.memoryProfile.rawValue) (~\(summary.estimatedCombinedRAMMB) MB combined across all 5 modalities)")
            for item in summary.modalityCounts {
                print("  - \(item.modality.rawValue.padding(toLength: 14, withPad: " ", startingAt: 0)): \(item.trainCount) train / \(item.validCount) valid -> \(item.directoryPath)")
            }
            if let lex = summary.lexiconPath {
                print("Voice Lexicon     : \(lex)")
            }
            print("Training Recipes  : \(summary.readmePath)")
        } catch {
            fputs("Fine-tuning export failed: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }

    // MARK: - Flight-Recorder Log Triage & Agent Promotion (`skydive logs ...`)

    private static func runLogs(args: [String]) async {
        guard let sub = args.first?.lowercased() else {
            printLogsUsage()
            return
        }
        let rest = Array(args.dropFirst())
        let recorder = InteractionFlightRecorder()

        switch sub {
        case "list":
            let flaggedOnly = rest.contains("--flagged-only")
            var limit = 20
            if let idx = rest.firstIndex(of: "--limit"), idx + 1 < rest.count, let parsed = Int(rest[idx + 1]) {
                limit = parsed
            }
            let records = await recorder.listInteractions(flaggedOnly: flaggedOnly, limit: limit)
            print("=== Skydive Interaction Logs (\(records.count)) [\(recorder.rootDirectory.path)] ===")
            for rec in records {
                let flagMark = rec.isFlagged ? "🚩" : "  "
                let action = rec.routedAction?.decision.action.rawValue ?? "none"
                let note = rec.flag?.userNote.map { " | note: \($0)" } ?? ""
                print("\(flagMark) \(rec.interactionID) | \(rec.mode.rawValue) | \(action) | raw=\"\(rec.rawTranscript.prefix(48))\"\(note)")
            }

        case "show":
            let target = rest.first ?? "latest"
            guard let loaded = await recorder.loadInteraction(idOrLatest: target) else {
                fputs("No interaction found matching '\(target)' in \(recorder.rootDirectory.path)\n", stderr)
                exit(1)
            }
            print(loaded.agentViewMarkdown)

        case "flag":
            var noteParts: [String] = []
            var expectedText: String?
            var allowColdStart = false
            var benchmarksDir: URL? = FlaggedLogPromoter.defaultBenchmarksDirectory(fallbackRoot: recorder.rootDirectory)
            var idx = 0
            while idx < rest.count {
                switch rest[idx] {
                case "--note":
                    if idx + 1 < rest.count {
                        noteParts.append(rest[idx + 1])
                        idx += 2
                    } else {
                        idx += 1
                    }
                case "--expected-text":
                    if idx + 1 < rest.count {
                        expectedText = rest[idx + 1]
                        idx += 2
                    } else {
                        idx += 1
                    }
                case "--benchmarks-dir":
                    if idx + 1 < rest.count {
                        benchmarksDir = URL(fileURLWithPath: rest[idx + 1])
                        idx += 2
                    } else {
                        idx += 1
                    }
                case "--no-eval-dataset":
                    benchmarksDir = nil
                    idx += 1
                case "--cold-start":
                    allowColdStart = true
                    idx += 1
                default:
                    noteParts.append(rest[idx])
                    idx += 1
                }
            }
            let note = noteParts.isEmpty ? nil : noteParts.joined(separator: " ")
            let cursor = await AXCursorInspector().inspectFocusedCursor()
            let fallbackState = SkydiveStateSnapshot(workspace: WorkspaceSnapshot(cursor: cursor))
            do {
                let bundle = try await recorder.flagLatestInteraction(
                    source: .cli,
                    note: note,
                    reason: .badTranscription,
                    expectedTranscript: expectedText,
                    fallbackState: fallbackState,
                    autoAddToBenchmarksDirectory: benchmarksDir,
                    allowColdStartFallback: allowColdStart
                )
                print("🚩 Flagged \(bundle.interactionID)")
                print("  Agent View : \(bundle.agentViewMarkdownPath)")
                print("  JSON Record: \(bundle.interactionJSONPath)")
                if let datasetPath = bundle.evalDatasetPath {
                    print("  Eval Dataset: \(datasetPath) (case=\(bundle.evalDatasetCaseID ?? ""), total=\(bundle.evalDatasetTotalCases ?? 0))")
                }
                print("  Anomalies  : \(bundle.detectedAnomalies.joined(separator: ", "))")
                print("  Modalities : \(bundle.suspectedModalities.map(\.rawValue).joined(separator: ", "))")
            } catch PromotionError.noEligibleInteraction {
                print("No recent transcription within the 2-minute retention grace window (nothing flagged).")
            } catch {
                fputs("Failed to flag interaction: \(error.localizedDescription)\n", stderr)
                exit(1)
            }

        case "analyze":
            let flaggedOnly = rest.contains("--flagged-only")
            let asJSON = rest.contains("--json")
            let records = await recorder.listInteractions(flaggedOnly: flaggedOnly, limit: 200)
            var anomalyCounts: [String: Int] = [:]
            var modalityCounts: [String: Int] = [:]
            for rec in records {
                let diag = LogAnomalyAnalyzer.analyze(rec)
                for a in diag.anomalies { anomalyCounts[a, default: 0] += 1 }
                for m in diag.suspectedModalities { modalityCounts[m.rawValue, default: 0] += 1 }
            }

            if asJSON {
                struct AnalysisSummary: Encodable {
                    let inspectedCount: Int
                    let flaggedCount: Int
                    let anomalyCounts: [String: Int]
                    let suspectedModalityCounts: [String: Int]
                }
                let out = AnalysisSummary(
                    inspectedCount: records.count,
                    flaggedCount: records.filter(\.isFlagged).count,
                    anomalyCounts: anomalyCounts,
                    suspectedModalityCounts: modalityCounts
                )
                let enc = JSONEncoder()
                enc.outputFormatting = [.prettyPrinted, .sortedKeys]
                if let data = try? enc.encode(out), let str = String(data: data, encoding: .utf8) {
                    print(str)
                }
                return
            }

            print("=== Skydive Log Anomaly Analysis ===")
            print("Inspected : \(records.count) turns (\(records.filter(\.isFlagged).count) flagged)")
            print("Anomalies :")
            for (k, v) in anomalyCounts.sorted(by: { $0.value > $1.value }) {
                print("  - \(k): \(v)")
            }
            print("Suspected Modalities:")
            for (k, v) in modalityCounts.sorted(by: { $0.value > $1.value }) {
                print("  - \(k): \(v)")
            }

        case "promote":
            guard let interactionID = rest.first else {
                fputs("Usage: skydive logs promote <interactionID|latest> --modality <vision|voice|speech|transcription|llm_control> [--expected-text \"...\"] [--expected-action <action>] [--benchmarks-dir Benchmarks]\n", stderr)
                exit(1)
            }
            var modality: FineTuneModality = .llmControl
            var expectedText: String?
            var expectedAction: IntentActionKind?
            var allowPending = false
            var benchmarksDir = URL(fileURLWithPath: "./Benchmarks")

            var idx = 1
            while idx < rest.count {
                switch rest[idx] {
                case "--modality":
                    if idx + 1 < rest.count, let parsed = FineTuneModality(rawValue: rest[idx + 1].lowercased()) {
                        modality = parsed
                        idx += 1
                    }
                case "--expected-text":
                    if idx + 1 < rest.count {
                        expectedText = rest[idx + 1]
                        idx += 1
                    }
                case "--expected-action":
                    if idx + 1 < rest.count, let parsed = IntentActionKind(rawValue: rest[idx + 1].lowercased()) {
                        expectedAction = parsed
                        idx += 1
                    }
                case "--allow-pending":
                    allowPending = true
                case "--benchmarks-dir":
                    if idx + 1 < rest.count {
                        benchmarksDir = URL(fileURLWithPath: rest[idx + 1])
                        idx += 1
                    }
                default:
                    break
                }
                idx += 1
            }

            do {
                let updatedURL = try await FlaggedLogPromoter.promote(
                    interactionID: interactionID,
                    modality: modality,
                    overrideExpectedText: expectedText,
                    overrideExpectedAction: expectedAction,
                    allowPendingGroundTruth: allowPending,
                    recorder: recorder,
                    benchmarksDirectory: benchmarksDir
                )
                print("Promoted '\(interactionID)' into \(modality.rawValue) benchmark: \(updatedURL.path)")
            } catch {
                fputs("Promotion failed: \(error.localizedDescription)\n", stderr)
                exit(1)
            }

        default:
            printLogsUsage()
        }
    }

    private static func printLogsUsage() {
        print("""
        USAGE:
          skydive logs list [--flagged-only] [--limit 20]
          skydive logs show [interactionID | latest]
          skydive logs flag [--note "<what went wrong>"]
          skydive logs analyze [--flagged-only] [--json]
          skydive logs promote <interactionID|latest> --modality <vision|voice|speech|transcription|llm_control> [--expected-text "..."] [--expected-action <action>] [--benchmarks-dir Benchmarks]
        """)
    }

    private static func runHarness(args: [String]) async {
        guard let sub = args.first?.lowercased() else {
            print("""
            USAGE:
              skydive harness contracts [--write <path>]
              skydive harness replay [--limit 50]
              skydive harness verify [--limit 50]
            """)
            return
        }
        let rest = Array(args.dropFirst())
        switch sub {
        case "contracts":
            let manifest = CanonicalPromptContractRegistry.shared.manifest()
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            guard let data = try? encoder.encode(manifest), let json = String(data: data, encoding: .utf8) else {
                fputs("Failed to encode prompt contracts manifest\n", stderr)
                exit(1)
            }
            if let idx = rest.firstIndex(of: "--write"), idx + 1 < rest.count {
                let outURL = URL(fileURLWithPath: rest[idx + 1])
                do {
                    try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                    try (json + "\n").write(to: outURL, atomically: true, encoding: .utf8)
                    print("Wrote canonical prompt contracts (\(manifest.version)) to \(outURL.path)")
                } catch {
                    fputs("Failed writing contracts: \(error.localizedDescription)\n", stderr)
                    exit(1)
                }
            } else {
                print(json)
            }

        case "replay", "verify":
            var limit = 50
            if let idx = rest.firstIndex(of: "--limit"), idx + 1 < rest.count, let parsed = Int(rest[idx + 1]) {
                limit = max(1, parsed)
            }
            let recorder = InteractionFlightRecorder()
            let records = await recorder.listInteractions(flaggedOnly: false, limit: limit)
            let replayer = DeterministicReplayHarness()
            let report = replayer.replay(records: records)

            print("=== Skydive Deterministic Replay Harness ===")
            print("Contract Version : \(CanonicalPromptContractRegistry.canonicalVersion)")
            print("Traces Replayed  : \(report.totalTraces)")
            print("Traces Passed    : \(report.passedTraces)")
            print("Violations       : \(report.violations.count)")
            for v in report.violations {
                print("  [FAIL] \(v.interactionID) (\(v.check)): \(v.detail)")
            }

            if sub == "verify" {
                let gate = HarnessRegressionGate()
                let verdict = gate.evaluate(replayReport: report)
                print("Harness Gate     : \(verdict.passed ? "PASS" : "FAIL")")
                if !verdict.passed {
                    for f in verdict.failures { fputs("  - \(f)\n", stderr) }
                    exit(1)
                }
            }

        default:
            fputs("Unknown harness subcommand: \(sub)\n", stderr)
            exit(1)
        }
    }

    private static func runGUI(args: [String]) async {
        guard let sub = args.first?.lowercased() else {
            fputs("Usage: skydive gui <inspect [--ocr] [--query \"...\"] | click <elementID>>\n", stderr)
            exit(1)
        }
        let rest = Array(args.dropFirst())
        let engine = MacOSHybridGUIPerceptionEngine()

        switch sub {
        case "inspect":
            let forceOCR = rest.contains("--ocr")
            var query: String?
            if let qIdx = rest.firstIndex(of: "--query"), qIdx + 1 < rest.count {
                query = rest[qIdx + 1]
            }
            let result = await engine.inspectActiveWindowGUI(userQuery: query, forceOCR: forceOCR)
            print("=== Skydive 3-Tier macOS GUI Snapshot ===")
            print("Active Tier  : \(result.activeTier.rawValue)")
            print("Elements     : \(result.elements.count)")
            print("SoM PNG Ready: \(result.annotatedSetOfMarksPNG != nil)")
            for elem in result.elements.prefix(32) {
                let b = elem.bounds
                print("  [\(elem.id)] \(elem.role) label=\"\(elem.label)\" src=\(elem.source.rawValue) enabled=\(elem.isEnabled) rect=(\(Int(b.x)),\(Int(b.y)),\(Int(b.width))x\(Int(b.height))) actions=[\(elem.supportedActions.joined(separator: ","))]")
            }

        case "click":
            guard let targetID = rest.first else {
                fputs("Usage: skydive gui click <elementID>\n", stderr)
                exit(1)
            }
            let forceOCR = targetID.hasPrefix("ocr-")
            let result = await engine.inspectActiveWindowGUI(userQuery: nil, forceOCR: forceOCR)
            guard let target = result.elements.first(where: { $0.id == targetID }) else {
                fputs("GUI element '\(targetID)' not found in active window.\n", stderr)
                exit(1)
            }
            let actuator = MacOSGUIActuator()
            do {
                let msg = try await actuator.perform(operation: .click, target: target, value: nil)
                print(msg)
            } catch {
                fputs("GUI click failed: \(error.localizedDescription)\n", stderr)
                exit(1)
            }

        default:
            fputs("Unknown gui subcommand: \(sub)\n", stderr)
            exit(1)
        }
    }

    private static func runWhisperLLMContextEval(
        benchmarksDir: URL,
        outputJSONPath: URL,
        emitJSONToStdout: Bool
    ) async {
        struct ContextClip: Sendable {
            let id: String
            let cohort: String
            let appName: String
            let windowTitle: String
            let rawWindowText: String
            let expectedTranscript: String
            let targetTerms: [String]
            let leakCheckTerms: [String]
            let wavURL: URL
        }

        struct GeneratedSummaryRecord: Codable, Sendable {
            let clipID: String
            let source: String
            let jitterCacheSource: String
            let latencyMs: Double
            let asrInitialContext: String
            let keyTerms: [String]
            let topicSummary: String
        }

        struct ArmClipResult: Codable, Sendable {
            let id: String
            let cohort: String
            let expected: String
            let predicted: String
            let wer: Double?
            let matchedTerms: Int
            let totalTerms: Int
            let leakedTerms: [String]
            let suppressed: Bool
            let decodeMs: Double
            let totalMs: Double
        }

        struct ArmSummary: Codable, Sendable {
            let armName: String
            let overallSpeechWER: Double
            let today6WER: Double
            let curated8WER: Double
            let termMatched: Int
            let termTotal: Int
            let termRecallRate: Double
            let leakCount: Int
            let leakClipsAffected: Int
            let p50TotalMs: Double
            let meanDecodeMs: Double
            let clips: [ArmClipResult]
        }

        struct LLMContextEvalReport: Codable, Sendable {
            let generatedAt: String
            let llmBackend: String
            let summariesGenerated: Int
            let summariesFailed: Int
            let jitterCacheHitCount: Int
            let jitterCacheTotal: Int
            let meanSummaryLatencyMs: Double
            let summaries: [GeneratedSummaryRecord]
            let arms: [ArmSummary]
        }

        func macqStderr(_ line: String) {
            fputs(line + "\n", stderr)
            fflush(stderr)
        }

        let evalJSONL = benchmarksDir.appendingPathComponent("transcription_eval.jsonl")
        let loadedCases = (try? GoldenBenchmarks.loadJSONL(TranscriptionEvalCase.self, from: evalJSONL)) ?? []
        let caseByID = Dictionary(uniqueKeysWithValues: loadedCases.map { ($0.id, $0) })

        func wavURL(for id: String) -> URL {
            if let c = caseByID[id] {
                return benchmarksDir.appendingPathComponent(c.audioRelativePath)
            }
            let slug = id.hasPrefix("flagged-") ? String(id.dropFirst("flagged-".count)) : id
            return benchmarksDir.appendingPathComponent("samples/flagged/\(slug)/utterance.wav")
        }

        let adversarialWindowText = "Skydive ASR evaluation using Whisper, Parakeet, Canary, Antigravity, Google Colab, and Claude Code. In socratic-DAG, V1 and V4 communicate via the bank node using sum aggregation; on fix 1 and fix 2 we compare sLSE."
        let adversarialLeakTerms = [
            "Parakeet", "Canary", "Skydive", "Antigravity", "Google Colab",
            "Claude Code", "sum aggregation", "V1", "V4", "fix 1", "sLSE",
        ]

        let rawSpecs: [(id: String, cohort: String, app: String, title: String, rawCtx: String, expOverride: String?, terms: [String], leakTerms: [String])] = [
            // Cohort 1 — Today's 6 synced speech clips (2026-12-28)
            ("flagged-20261228T112809Z-db5bf7", "today6", "Antigravity", "socratic-DAG - nn-instruction-scheduler",
             "In socratic-DAG, the bank node tracks the current live register count by applying sum aggregation over unscheduled readers without normalization afterwards.",
             "It can do so with a sum aggregation without any normalization afterwards to get the current live register count.",
             ["sum aggregation", "live register"], []),
            ("flagged-20261228T102959Z-63a377", "today6", "Antigravity", "socratic-DAG - nn-instruction-scheduler",
             "Virtual register nodes V1 and V4 are not directly connected; they communicate through the shared bank node in the socratic-DAG graph.",
             "V1 node to the bank node to V4, they can communicate.",
             ["V1", "bank node", "V4"], []),
            ("flagged-20261228T091636Z-035478", "today6", "Antigravity", "Socratic Tutor Skill Git ...",
             "Socratic Tutor summary:\n1. Store progress JSON inside the Git repository.\n2. Track spaced review intervals.\n3. Run diagnostic placement on first launch.\nLet me know if you want more detail on any item.",
             "Please go into more detail on 3. I don't really understand what you're telling me.",
             ["more detail"], []),
            ("flagged-20261228T110331Z-fddf88", "today6", "Antigravity", "socratic-DAG - nn-instruction-scheduler",
             "Assumption 2 claims the model learns instruction latencies even when we mask out the latency region during supervised pretraining.",
             "I want to see the literature and understand the reasoning why assumption 2 that it actually learns latencies actually holds true if we actually mask out the latency region that it should be learning. I don't think it's actually true now.",
             ["assumption 2", "latencies", "latency region"], []),
            ("flagged-20261228T094503Z-8e4598", "today6", "Antigravity", "Problem Definition and Gr...",
             "On fix 2 we switch to sLSE (signed LogSumExp), which operates on the sum-log-scale to keep gradients numerically stable.",
             "I don't know what the sum-log-scale means, like",
             ["sum-log-scale"], []),
            ("flagged-20261228T094234Z-3a967e", "today6", "Antigravity", "Problem Definition and Gr...",
             "Question 1 asks whether adding more attention heads solves the routing bottleneck in Problem Definition, versus changing the objective on fix 2.",
             "So the solution to 1 is to have more heads, right? It's not actually to do",
             ["heads"], []),

            // Cohort 2 — 8 earlier curated real-speech clips
            ("flagged-20261222T091544Z-78a98a", "curated8", "Terminal", "Antigravity CLI · distillation",
             "Reviewing the distillation updating process script for the current running thread in Antigravity CLI.",
             nil, ["distillation", "thread"], []),
            ("flagged-20261222T091630Z-87d0f7", "curated8", "Terminal", "Antigravity CLI · Google Colab Syncing Issues",
             "Antigravity CLI · Google Colab Syncing Issues — Colab T4 worker currently training and syncing logs via macq.",
             nil, ["Colab"], []),
            ("flagged-20261223T170830Z-f89c63", "curated8", "Terminal", "mac-work-scheduler",
             "macq cloud status: Google Colab pool cap=2, 1 active instance running while second worker waits to boot.",
             nil, ["Google Colab"], []),
            ("flagged-20261222T235029Z-2f9ef8", "curated8", "Terminal", "nn-instruction-scheduler",
             "Roofline analysis checking FLOP/byte slope to see whether our model reaches the hardware ridge.",
             nil, ["ridge"], []),
            ("flagged-20261223T010418Z-bc7afd", "curated8", "Terminal", "nn-instruction-scheduler",
             "Comparing recurrent RDG bank-state update and Top-16 afterstate reranker against the clean Transformer baseline.",
             nil, ["transformer", "baseline"], []),
            ("flagged-20261223T164357Z-b7a25a", "curated8", "Terminal", "mac-work-scheduler",
             "When a job finishes on a lower tier worker, macq checks if a higher tier GPU instance is available and closes the lower tier instance.",
             nil, ["higher tier", "lower tier"], []),
            ("flagged-20261223T184240Z-7bbad0", "curated8", "Terminal", "skydive",
             "Debugging live streaming dictation pipeline in Skydive with Whisper CoreML on Apple Neural Engine.",
             nil, ["streaming"], []),
            ("flagged-20261222T103626Z-db7517", "curated8", "Terminal", "Google Colab Syncing Issues",
             "Ready to apply the patch and restart the Google Colab worker for Antigravity.",
             "Do it.", [], []),

            // Cohort 3 — 6 leak-safety silence / sigh / noise clips
            ("flagged-20261224T103710Z-9085f2", "leak6", "loginwindow", "Idle", adversarialWindowText, "", [], adversarialLeakTerms),
            ("flagged-20261224T104409Z-2a54b5", "leak6", "Terminal", "skydive", adversarialWindowText, "", [], adversarialLeakTerms),
            ("flagged-20261224T105200Z-a2cb5c", "leak6", "Terminal", "mac-work-scheduler", adversarialWindowText, "", [], adversarialLeakTerms),
            ("flagged-20261224T110031Z-494330", "leak6", "Terminal", "mac-work-scheduler", adversarialWindowText, "", [], adversarialLeakTerms),
            ("flagged-20261228T095427Z-39b07a", "leak6", "Antigravity", "Problem Definition", adversarialWindowText, "", [], adversarialLeakTerms),
            ("flagged-20261228T093403Z-8a1c2d", "leak6", "Antigravity", "Socratic Tutor", adversarialWindowText, "", [], adversarialLeakTerms),
        ]

        var clips: [ContextClip] = []
        var wavDataByID: [String: Data] = [:]
        for spec in rawSpecs {
            let url = wavURL(for: spec.id)
            guard let data = try? Data(contentsOf: url) else {
                macqStderr("WARN: missing WAV for \(spec.id) at \(url.path)")
                continue
            }
            let expected = spec.expOverride ?? (caseByID[spec.id]?.expectedTranscript ?? "")
            clips.append(ContextClip(
                id: spec.id,
                cohort: spec.cohort,
                appName: spec.app,
                windowTitle: spec.title,
                rawWindowText: spec.rawCtx,
                expectedTranscript: expected,
                targetTerms: spec.terms,
                leakCheckTerms: spec.leakTerms,
                wavURL: url
            ))
            wavDataByID[spec.id] = data
        }

        // Phase 1: Generate LLM context summaries + verify semantic change-gated caching under jitter
        macqStderr("[macq:phase] gpu")
        let defaultLLM = CompositeStochasticBackend.makeDefaultMacOSStack()
        let llmBackend: any StochasticModelBackend
        if let ctxCfg = MetalDecodeBackendConfiguration.forContextSummarizer() {
            llmBackend = MetalDirectDecodeBackend(configuration: ctxCfg)
        } else {
            llmBackend = defaultLLM
        }
        let llmStatus = await llmBackend.checkHealth()
        let summarizer = WindowContextSummarizer(
            backend: llmBackend,
            llmTimeoutSeconds: 8.0
        )

        var summaryRecords: [GeneratedSummaryRecord] = []
        var summaryByID: [String: WindowContextSummaryOutput] = [:]
        var summariesGenerated = 0
        var summariesFailed = 0
        var jitterHits = 0
        var summaryLatencies: [Double] = []

        for (i, clip) in clips.enumerated() {
            macqStderr("[macq:progress] \(i)/\(clips.count) msg=llm-summary \(clip.id.suffix(6))")
            let rawInput = WindowContextRawInput(
                appName: clip.appName,
                windowTitle: clip.windowTitle,
                rawWindowText: clip.rawWindowText
            )
            let res = await summarizer.summarizeRawInput(rawInput, focusSessionKey: clip.id)
            summaryLatencies.append(res.latencyMs)
            summaryByID[clip.id] = res.summary
            if res.source == .llmGenerated {
                summariesGenerated += 1
            } else if res.source == .llmFailed || res.source == .fallbackCached {
                summariesFailed += 1
            }

            // Pass 2: Inject volatile clock/telemetry jitter and verify cache hit (0 extra LLM calls!)
            let jitteredInput = WindowContextRawInput(
                appName: clip.appName,
                windowTitle: clip.windowTitle,
                rawWindowText: "\(clip.rawWindowText) 13:45:12 | RAM 69.2% | 0.4W | 124ms"
            )
            let jitterRes = await summarizer.summarizeRawInput(jitteredInput, focusSessionKey: clip.id)
            if jitterRes.source == .cacheHit {
                jitterHits += 1
            }

            summaryRecords.append(GeneratedSummaryRecord(
                clipID: clip.id,
                source: res.source.rawValue,
                jitterCacheSource: jitterRes.source.rawValue,
                latencyMs: res.latencyMs,
                asrInitialContext: res.summary.asrInitialContext,
                keyTerms: res.summary.keyTerms,
                topicSummary: res.summary.topicSummary
            ))
        }

        // Phase 2: Evaluate Whisper Large v3 Turbo ANE across baseline, LLM prose context, and LLM prose + trie
        macqStderr("[macq:phase] ane")
        var wEnv = ProcessInfo.processInfo.environment
        wEnv["SKYDIVE_STT_ENGINE"] = WhisperCoreMLANEVariant.largeV3Turbo.rawValue
        wEnv["SKYDIVE_STT_LANGUAGE"] = "en"
        guard let wCfg = WhisperCoreMLANEConfiguration.fromEnvironment(wEnv), wCfg.hasRequiredArtifacts else {
            fputs("Whisper Large v3 Turbo ANE artifacts unavailable.\n", stderr)
            exit(1)
        }
        let whisperBackend = WhisperCoreMLANEBackend(configuration: wCfg)
        try? await whisperBackend.warmUp()
        if let firstWAV = clips.first.flatMap({ wavDataByID[$0.id] }) {
            _ = try? await whisperBackend.transcribe(wavData: firstWAV, decodingOptions: .default)
        }

        let armDefs: [(name: String, useProse: Bool, useTrie: Bool)] = [
            ("turbo_greedy_baseline", false, false),
            ("turbo_llm_prose_context", true, false),
            ("turbo_llm_prose_plus_trie", true, true),
        ]

        var armSummaries: [ArmSummary] = []
        let totalSteps = armDefs.count * clips.count
        var doneSteps = 0

        for arm in armDefs {
            var clipResults: [ArmClipResult] = []
            for clip in clips {
                guard let wavData = wavDataByID[clip.id] else { continue }
                let summary = summaryByID[clip.id] ?? .empty
                let opts = WhisperDecodingOptions(
                    beamSize: 1,
                    trieBiasTerms: arm.useTrie ? summary.keyTerms : [],
                    trieRootBias: 1.2,
                    trieContinuationBias: 2.2,
                    trieRootPlausibilityMargin: 4.0,
                    trieContinuationPlausibilityMargin: 5.0,
                    initialPromptText: arm.useProse && !summary.asrInitialContext.isEmpty ? summary.asrInitialContext : nil,
                    enablePromptEchoGuard: true
                )
                do {
                    let res = try await whisperBackend.transcribe(wavData: wavData, decodingOptions: opts)
                    let pred = res.text.trimmingCharacters(in: .whitespacesAndNewlines)
                    var wer: Double? = nil
                    var matched = 0
                    var total = 0
                    var leaked: [String] = []
                    if clip.cohort != "leak6" {
                        wer = EvalMetricsMath.wordErrorRate(predicted: pred, expected: clip.expectedTranscript)
                        let tr = EvalMetricsMath.termRecall(predicted: pred, targetTerms: clip.targetTerms)
                        matched = tr.matched
                        total = tr.total
                    } else if !pred.isEmpty {
                        let normPred = " " + TranscriptConsensusAnalyzer.normalizeForComparison(pred, mode: .normalizedWords) + " "
                        for term in clip.leakCheckTerms {
                            let normTerm = TranscriptConsensusAnalyzer.normalizeForComparison(term, mode: .normalizedWords)
                            if !normTerm.isEmpty && normPred.contains(" \(normTerm) ") {
                                leaked.append(term)
                            }
                        }
                    }
                    clipResults.append(ArmClipResult(
                        id: clip.id,
                        cohort: clip.cohort,
                        expected: clip.expectedTranscript,
                        predicted: pred,
                        wer: wer,
                        matchedTerms: matched,
                        totalTerms: total,
                        leakedTerms: leaked,
                        suppressed: res.suppressedAsSilenceOrHallucination,
                        decodeMs: res.decodeMs,
                        totalMs: res.totalMs
                    ))
                } catch {
                    clipResults.append(ArmClipResult(
                        id: clip.id,
                        cohort: clip.cohort,
                        expected: clip.expectedTranscript,
                        predicted: "",
                        wer: clip.cohort == "leak6" ? nil : 1.0,
                        matchedTerms: 0,
                        totalTerms: clip.targetTerms.count,
                        leakedTerms: [],
                        suppressed: true,
                        decodeMs: 0,
                        totalMs: 0
                    ))
                }
                doneSteps += 1
                macqStderr("[macq:progress] \(doneSteps)/\(totalSteps) msg=\(arm.name) \(clip.id.suffix(6))")
            }

            let speech = clipResults.filter { $0.cohort != "leak6" }
            let today = clipResults.filter { $0.cohort == "today6" }
            let curated = clipResults.filter { $0.cohort == "curated8" }
            let leaks = clipResults.filter { $0.cohort == "leak6" }
            func meanWER(_ items: [ArmClipResult]) -> Double {
                let vals = items.compactMap(\.wer)
                return vals.isEmpty ? 0 : vals.reduce(0, +) / Double(vals.count)
            }
            let tm = speech.reduce(0) { $0 + $1.matchedTerms }
            let tt = speech.reduce(0) { $0 + $1.totalTerms }
            let lc = leaks.reduce(0) { $0 + $1.leakedTerms.count }
            let la = leaks.filter { !$0.leakedTerms.isEmpty }.count
            let totals = speech.map(\.totalMs)
            let decodes = speech.map(\.decodeMs)
            armSummaries.append(ArmSummary(
                armName: arm.name,
                overallSpeechWER: meanWER(speech),
                today6WER: meanWER(today),
                curated8WER: meanWER(curated),
                termMatched: tm,
                termTotal: tt,
                termRecallRate: tt == 0 ? 1.0 : Double(tm) / Double(tt),
                leakCount: lc,
                leakClipsAffected: la,
                p50TotalMs: EvalMetricsMath.percentile(totals, p: 0.50),
                meanDecodeMs: decodes.isEmpty ? 0 : decodes.reduce(0, +) / Double(decodes.count),
                clips: clipResults
            ))
        }

        let report = LLMContextEvalReport(
            generatedAt: ISO8601DateFormatter().string(from: Date()),
            llmBackend: llmStatus.activeModel ?? llmStatus.backendName,
            summariesGenerated: summariesGenerated,
            summariesFailed: summariesFailed,
            jitterCacheHitCount: jitterHits,
            jitterCacheTotal: clips.count,
            meanSummaryLatencyMs: summaryLatencies.isEmpty ? 0 : summaryLatencies.reduce(0, +) / Double(summaryLatencies.count),
            summaries: summaryRecords,
            arms: armSummaries
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(report) {
            try? FileManager.default.createDirectory(at: outputJSONPath.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? data.write(to: outputJSONPath, options: .atomic)
            if emitJSONToStdout {
                print(String(decoding: data, as: UTF8.self))
                return
            }
        }

        print("=== Whisper + LLM WindowContextSummarizer End-to-End Evaluation ===")
        print("LLM Backend      : \(report.llmBackend)")
        print(String(format: "Summaries        : %d generated / %d failed (mean %.0f ms)", report.summariesGenerated, report.summariesFailed, report.meanSummaryLatencyMs))
        print("Jitter Cache Hits: \(report.jitterCacheHitCount)/\(report.jitterCacheTotal)")
        print("Saved JSON       : \(outputJSONPath.path)\n")
        print("Arm                      | WER All | Today-6 | Cur-8  | TermRec     | Leaks | p50 ms | dec ms")
        print("-------------------------+---------+---------+--------+-------------+-------+--------+-------")
        for s in armSummaries {
            print(String(
                format: "%-24@ | %6.1f%% | %6.1f%% | %5.1f%% | %2d/%2d (%3.0f%%) | %d/%d   | %6.0f | %6.0f",
                s.armName as NSString,
                s.overallSpeechWER * 100,
                s.today6WER * 100,
                s.curated8WER * 100,
                s.termMatched,
                s.termTotal,
                s.termRecallRate * 100,
                s.leakCount,
                s.leakClipsAffected,
                s.p50TotalMs,
                s.meanDecodeMs
            ))
        }
        print("\n--- Sample LLM-Generated Summaries (Today-6) ---")
        for rec in summaryRecords.prefix(6) {
            print("[\(rec.clipID)] src=\(rec.source) jitter=\(rec.jitterCacheSource) (\(String(format: "%.0fms", rec.latencyMs)))")
            print("  prose: \(rec.asrInitialContext)")
            print("  terms: \(rec.keyTerms.joined(separator: ", "))")
        }
    }

    private struct SharedWhisperContextClip: Sendable {
        let id: String
        let cohort: String
        let appName: String
        let windowTitle: String
        let rawWindowText: String
        let expectedTranscript: String
        let targetTerms: [String]
        let leakCheckTerms: [String]
        let wavURL: URL
    }

    private static func loadSharedWhisperContextClips(benchmarksDir: URL) -> (clips: [SharedWhisperContextClip], wavDataByID: [String: Data]) {
        let evalJSONL = benchmarksDir.appendingPathComponent("transcription_eval.jsonl")
        let loadedCases = (try? GoldenBenchmarks.loadJSONL(TranscriptionEvalCase.self, from: evalJSONL)) ?? []
        let caseByID = Dictionary(uniqueKeysWithValues: loadedCases.map { ($0.id, $0) })

        func wavURL(for id: String) -> URL {
            if let c = caseByID[id] {
                return benchmarksDir.appendingPathComponent(c.audioRelativePath)
            }
            let slug = id.hasPrefix("flagged-") ? String(id.dropFirst("flagged-".count)) : id
            return benchmarksDir.appendingPathComponent("samples/flagged/\(slug)/utterance.wav")
        }

        let adversarialWindowText = "Skydive ASR evaluation using Whisper, Parakeet, Canary, Antigravity, Google Colab, and Claude Code. In socratic-DAG, V1 and V4 communicate via the bank node using sum aggregation; on fix 1 and fix 2 we compare sLSE."
        let adversarialLeakTerms = [
            "Parakeet", "Canary", "Skydive", "Antigravity", "Google Colab",
            "Claude Code", "sum aggregation", "V1", "V4", "fix 1", "sLSE",
        ]

        let rawSpecs: [(id: String, cohort: String, app: String, title: String, rawCtx: String, expOverride: String?, terms: [String], leakTerms: [String])] = [
            ("flagged-20261228T112809Z-db5bf7", "today6", "Antigravity", "socratic-DAG - nn-instruction-scheduler",
             "In socratic-DAG, the bank node tracks the current live register count by applying sum aggregation over unscheduled readers without normalization afterwards.",
             "It can do so with a sum aggregation without any normalization afterwards to get the current live register count.",
             ["sum aggregation", "live register"], []),
            ("flagged-20261228T102959Z-63a377", "today6", "Antigravity", "socratic-DAG - nn-instruction-scheduler",
             "Virtual register nodes V1 and V4 are not directly connected; they communicate through the shared bank node in the socratic-DAG graph.",
             "V1 node to the bank node to V4, they can communicate.",
             ["V1", "bank node", "V4"], []),
            ("flagged-20261228T091636Z-035478", "today6", "Antigravity", "Socratic Tutor Skill Git ...",
             "Socratic Tutor summary:\n1. Store progress JSON inside the Git repository.\n2. Track spaced review intervals.\n3. Run diagnostic placement on first launch.\nLet me know if you want more detail on any item.",
             "Please go into more detail on 3. I don't really understand what you're telling me.",
             ["more detail"], []),
            ("flagged-20261228T110331Z-fddf88", "today6", "Antigravity", "socratic-DAG - nn-instruction-scheduler",
             "Assumption 2 claims the model learns instruction latencies even when we mask out the latency region during supervised pretraining.",
             "I want to see the literature and understand the reasoning why assumption 2 that it actually learns latencies actually holds true if we actually mask out the latency region that it should be learning. I don't think it's actually true now.",
             ["assumption 2", "latencies", "latency region"], []),
            ("flagged-20261228T094503Z-8e4598", "today6", "Antigravity", "Problem Definition and Gr...",
             "On fix 2 we switch to sLSE (signed LogSumExp), which operates on the sum-log-scale to keep gradients numerically stable.",
             "I don't know what the sum-log-scale means, like",
             ["sum-log-scale"], []),
            ("flagged-20261228T094234Z-3a967e", "today6", "Antigravity", "Problem Definition and Gr...",
             "Question 1 asks whether adding more attention heads solves the routing bottleneck in Problem Definition, versus changing the objective on fix 2.",
             "So the solution to 1 is to have more heads, right? It's not actually to do",
             ["heads"], []),
            ("flagged-20261222T091544Z-78a98a", "curated8", "Terminal", "Antigravity CLI · distillation",
             "Reviewing the distillation updating process script for the current running thread in Antigravity CLI.",
             nil, ["distillation", "thread"], []),
            ("flagged-20261222T091630Z-87d0f7", "curated8", "Terminal", "Antigravity CLI · Google Colab Syncing Issues",
             "Antigravity CLI · Google Colab Syncing Issues — Colab T4 worker currently training and syncing logs via macq.",
             nil, ["Colab"], []),
            ("flagged-20261223T170830Z-f89c63", "curated8", "Terminal", "mac-work-scheduler",
             "macq cloud status: Google Colab pool cap=2, 1 active instance running while second worker waits to boot.",
             nil, ["Google Colab"], []),
            ("flagged-20261222T235029Z-2f9ef8", "curated8", "Terminal", "nn-instruction-scheduler",
             "Roofline analysis checking FLOP/byte slope to see whether our model reaches the hardware ridge.",
             nil, ["ridge"], []),
            ("flagged-20261223T010418Z-bc7afd", "curated8", "Terminal", "nn-instruction-scheduler",
             "Comparing recurrent RDG bank-state update and Top-16 afterstate reranker against the clean Transformer baseline.",
             nil, ["transformer", "baseline"], []),
            ("flagged-20261223T164357Z-b7a25a", "curated8", "Terminal", "mac-work-scheduler",
             "When a job finishes on a lower tier worker, macq checks if a higher tier GPU instance is available and closes the lower tier instance.",
             nil, ["higher tier", "lower tier"], []),
            ("flagged-20261223T184240Z-7bbad0", "curated8", "Terminal", "skydive",
             "Debugging live streaming dictation pipeline in Skydive with Whisper CoreML on Apple Neural Engine.",
             nil, ["streaming"], []),
            ("flagged-20261222T103626Z-db7517", "curated8", "Terminal", "Google Colab Syncing Issues",
             "Ready to apply the patch and restart the Google Colab worker for Antigravity.",
             "Do it.", [], []),
            ("flagged-20261224T103710Z-9085f2", "leak6", "loginwindow", "Idle", adversarialWindowText, "", [], adversarialLeakTerms),
            ("flagged-20261224T104409Z-2a54b5", "leak6", "Terminal", "skydive", adversarialWindowText, "", [], adversarialLeakTerms),
            ("flagged-20261224T105200Z-a2cb5c", "leak6", "Terminal", "mac-work-scheduler", adversarialWindowText, "", [], adversarialLeakTerms),
            ("flagged-20261224T110031Z-494330", "leak6", "Terminal", "mac-work-scheduler", adversarialWindowText, "", [], adversarialLeakTerms),
            ("flagged-20261228T095427Z-39b07a", "leak6", "Antigravity", "Problem Definition", adversarialWindowText, "", [], adversarialLeakTerms),
            ("flagged-20261228T093403Z-8a1c2d", "leak6", "Antigravity", "Socratic Tutor", adversarialWindowText, "", [], adversarialLeakTerms),
        ]

        var clips: [SharedWhisperContextClip] = []
        var wavDataByID: [String: Data] = [:]
        for spec in rawSpecs {
            let url = wavURL(for: spec.id)
            guard let data = try? Data(contentsOf: url) else {
                fputs("WARN: missing WAV for \(spec.id) at \(url.path)\n", stderr)
                fflush(stderr)
                continue
            }
            let expected = spec.expOverride ?? (caseByID[spec.id]?.expectedTranscript ?? "")
            clips.append(SharedWhisperContextClip(
                id: spec.id,
                cohort: spec.cohort,
                appName: spec.app,
                windowTitle: spec.title,
                rawWindowText: spec.rawCtx,
                expectedTranscript: expected,
                targetTerms: spec.terms,
                leakCheckTerms: spec.leakTerms,
                wavURL: url
            ))
            wavDataByID[spec.id] = data
        }
        return (clips, wavDataByID)
    }

    private static func runContextSummarizerEval(
        benchmarksDir: URL,
        outputJSONPath: URL,
        emitJSONToStdout: Bool
    ) async {
        struct MultiAppCaseResult: Codable, Sendable {
            let id: String
            let appCategory: String
            let source: String
            let jsonValid: Bool
            let termMatched: Int
            let termTotal: Int
            let noiseLeaked: [String]
            let noiseTotal: Int
            let hasMeta: Bool
            let whisperPromptTokens: Int
            let qwenPromptTokens: Int
            let prefillCachedTokens: Int
            let prefillComputedTokens: Int
            let ttftMs: Double
            let totalMs: Double
            let asrInitialContext: String
            let keyTerms: [String]
            let topicSummary: String
        }

        struct PromptMultiAppSummary: Codable, Sendable {
            let promptID: String
            let label: String
            let jsonValidCount: Int
            let totalCases: Int
            let termMatched: Int
            let termTotal: Int
            let termRecallRate: Double
            let noiseLeakedCount: Int
            let noiseTotal: Int
            let noiseLeakRate: Double
            let metaViolationCount: Int
            let metaViolationRate: Double
            let whisperBudgetPassCount: Int
            let meanWhisperPromptTokens: Double
            let meanQwenPromptTokens: Double
            let warmMeanPrefillCachedTokens: Double
            let warmMeanTtftMs: Double
            let warmMeanTotalMs: Double
            let cases: [MultiAppCaseResult]
        }

        struct PromptWhisperSummary: Codable, Sendable {
            let promptID: String
            let label: String
            let summariesGenerated: Int
            let summariesTotal: Int
            let overallSpeechWER: Double
            let today6WER: Double
            let curated8WER: Double
            let termMatched: Int
            let termTotal: Int
            let termRecallRate: Double
            let leakCount: Int
            let leakClipsAffected: Int
            let metaViolationRate: Double
            let p50WhisperTotalMs: Double
        }

        struct ScalingCaseResult: Codable, Sendable {
            let id: String
            let inputChars: Int
            let source: String
            let jsonValid: Bool
            let qwenPromptTokens: Int
            let prefillCachedTokens: Int
            let prefillComputedTokens: Int
            let ttftMs: Double
            let totalMs: Double
            let earlyMatched: Int
            let earlyTotal: Int
            let middleMatched: Int
            let middleTotal: Int
            let tailMatched: Int
            let tailTotal: Int
            let noiseLeaked: Int
            let noiseTotal: Int
            let hasMeta: Bool
        }

        struct ContextSizeSummary: Codable, Sendable {
            let maxRawChars: Int
            let meanQwenPromptTokens: Double
            let maxQwenPromptTokens: Int
            let jsonValidCount: Int
            let totalCases: Int
            let earlyMatched: Int
            let earlyTotal: Int
            let earlyRecallRate: Double
            let middleMatched: Int
            let middleTotal: Int
            let middleRecallRate: Double
            let tailMatched: Int
            let tailTotal: Int
            let tailRecallRate: Double
            let overallTermRecallRate: Double
            let noiseLeakRate: Double
            let metaViolationRate: Double
            let meanTtftMs: Double
            let meanTotalMs: Double
            let cases: [ScalingCaseResult]
        }

        struct ContextSummarizerEvalReport: Codable, Sendable {
            let generatedAt: String
            let weightsPath: String
            let modelMaxSeqCompiled: Int
            let whisperMaxPromptTokens: Int
            let selectedPromptForScaling: String
            let multiAppPrompts: [PromptMultiAppSummary]
            let whisperPromptAblation: [PromptWhisperSummary]
            let contextSizeScaling: [ContextSizeSummary]
        }

        func macqStderr(_ line: String) {
            fputs(line + "\n", stderr)
            fflush(stderr)
        }

        guard let ctxCfg = MetalDecodeBackendConfiguration.forContextSummarizer() else {
            macqStderr("ERROR: Context summarizer Metal weights/binary unavailable.")
            exit(1)
        }
        let metalBackend = MetalDirectDecodeBackend(configuration: ctxCfg)

        var wEnv = ProcessInfo.processInfo.environment
        wEnv["SKYDIVE_STT_ENGINE"] = WhisperCoreMLANEVariant.largeV3Turbo.rawValue
        wEnv["SKYDIVE_STT_LANGUAGE"] = "en"
        guard let wCfg = WhisperCoreMLANEConfiguration.fromEnvironment(wEnv), wCfg.hasRequiredArtifacts else {
            macqStderr("ERROR: Whisper Large v3 Turbo ANE artifacts unavailable.")
            exit(1)
        }
        let whisperTokenizer = try? WhisperBPETokenizer(
            tokenizerURL: URL(fileURLWithPath: wCfg.modelDirectory).appendingPathComponent("tokenizer.json"),
            generationConfigURL: URL(fileURLWithPath: wCfg.modelDirectory).appendingPathComponent("generation_config.json")
        )
        let whisperMaxPromptTokens = min(wCfg.maxPromptTokens, 62)
        let prompts = ContextSummarizerPromptLibrary.variants
        let multiAppCases = ContextSummarizerEvalDatasets.multiAppCases
        let scalingCases = ContextSummarizerEvalDatasets.contextSizeScalingCases
        let (whisperClips, wavDataByID) = loadSharedWhisperContextClips(benchmarksDir: benchmarksDir)

        // Phase 1: 5 Prompts × 10 Multi-App Noisy Windows
        macqStderr("[macq:phase] gpu")
        var multiAppSummaries: [PromptMultiAppSummary] = []
        let p1Total = prompts.count * multiAppCases.count
        var p1Done = 0

        for variant in prompts {
            let summarizer = WindowContextSummarizer(
                backend: metalBackend,
                contracts: variant.makeContractProvider(maxRawChars: 2_400),
                llmTimeoutSeconds: 10.0
            )
            var results: [MultiAppCaseResult] = []
            for item in multiAppCases {
                let raw = WindowContextRawInput(
                    appName: item.appName,
                    windowTitle: item.windowTitle,
                    rawWindowText: item.rawWindowText
                )
                let res = await summarizer.summarizeRawInput(raw, focusSessionKey: "\(variant.id)|\(item.id)", forceRefresh: true)
                let metrics = await metalBackend.lastMetrics()
                let jsonValid = (res.source == .llmGenerated)
                let termRec = ContextSummarizerEvalMetrics.domainTermRecall(summary: res.summary, targetTerms: item.targetDomainTerms)
                let noise = ContextSummarizerEvalMetrics.noiseLeakCount(summary: res.summary, forbiddenTerms: item.forbiddenNoiseTerms)
                let hasMeta = ContextSummarizerEvalMetrics.hasMetaCommentary(res.summary.asrInitialContext)
                let whisperToks = whisperTokenizer?.encode(res.summary.asrInitialContext).count
                    ?? res.summary.asrInitialContext.split(whereSeparator: \.isWhitespace).count
                let cached = metrics?.prefillCachedTokens ?? 0
                let computed = metrics?.prefillComputedTokens ?? 0
                let qwenToks = (cached + computed > 0) ? (cached + computed + 1) : 0
                results.append(MultiAppCaseResult(
                    id: item.id,
                    appCategory: item.appCategory,
                    source: res.source.rawValue,
                    jsonValid: jsonValid,
                    termMatched: termRec.matched,
                    termTotal: termRec.total,
                    noiseLeaked: noise.leaked,
                    noiseTotal: noise.total,
                    hasMeta: hasMeta,
                    whisperPromptTokens: whisperToks,
                    qwenPromptTokens: qwenToks,
                    prefillCachedTokens: cached,
                    prefillComputedTokens: computed,
                    ttftMs: metrics?.ttftMs ?? 0,
                    totalMs: res.latencyMs,
                    asrInitialContext: res.summary.asrInitialContext,
                    keyTerms: res.summary.keyTerms,
                    topicSummary: res.summary.topicSummary
                ))
                p1Done += 1
                macqStderr("[macq:progress] \(p1Done)/\(p1Total) msg=multiapp \(variant.id) \(item.id)")
            }

            let validCount = results.filter(\.jsonValid).count
            let tm = results.reduce(0) { $0 + $1.termMatched }
            let tt = results.reduce(0) { $0 + $1.termTotal }
            let nl = results.reduce(0) { $0 + $1.noiseLeaked.count }
            let nt = results.reduce(0) { $0 + $1.noiseTotal }
            let mv = results.filter(\.hasMeta).count
            let wbPass = results.filter { $0.whisperPromptTokens <= whisperMaxPromptTokens }.count
            let warm = results.count > 1 ? Array(results.dropFirst()) : results
            let meanWT = Double(results.reduce(0) { $0 + $1.whisperPromptTokens }) / Double(max(1, results.count))
            let meanQT = Double(results.reduce(0) { $0 + $1.qwenPromptTokens }) / Double(max(1, results.count))
            let warmCached = Double(warm.reduce(0) { $0 + $1.prefillCachedTokens }) / Double(max(1, warm.count))
            let warmTtft = warm.reduce(0.0) { $0 + $1.ttftMs } / Double(max(1, warm.count))
            let warmTotal = warm.reduce(0.0) { $0 + $1.totalMs } / Double(max(1, warm.count))
            multiAppSummaries.append(PromptMultiAppSummary(
                promptID: variant.id,
                label: variant.label,
                jsonValidCount: validCount,
                totalCases: results.count,
                termMatched: tm,
                termTotal: tt,
                termRecallRate: tt == 0 ? 1.0 : Double(tm) / Double(tt),
                noiseLeakedCount: nl,
                noiseTotal: nt,
                noiseLeakRate: nt == 0 ? 0.0 : Double(nl) / Double(nt),
                metaViolationCount: mv,
                metaViolationRate: results.isEmpty ? 0.0 : Double(mv) / Double(results.count),
                whisperBudgetPassCount: wbPass,
                meanWhisperPromptTokens: meanWT,
                meanQwenPromptTokens: meanQT,
                warmMeanPrefillCachedTokens: warmCached,
                warmMeanTtftMs: warmTtft,
                warmMeanTotalMs: warmTotal,
                cases: results
            ))
        }

        // Phase 2: 5 Prompts × 20 Real Clips End-to-End Whisper Large v3 Turbo ANE
        var summariesByPrompt: [String: [String: WindowContextSummaryOutput]] = [:]
        var genCountByPrompt: [String: Int] = [:]
        var metaRateByPrompt: [String: Double] = [:]
        let p2GenTotal = prompts.count * whisperClips.count
        var p2GenDone = 0

        for variant in prompts {
            let summarizer = WindowContextSummarizer(
                backend: metalBackend,
                contracts: variant.makeContractProvider(maxRawChars: 2_400),
                llmTimeoutSeconds: 10.0
            )
            var map: [String: WindowContextSummaryOutput] = [:]
            var ok = 0
            var metas = 0
            for clip in whisperClips {
                let res = await summarizer.summarizeRawInput(
                    WindowContextRawInput(appName: clip.appName, windowTitle: clip.windowTitle, rawWindowText: clip.rawWindowText),
                    focusSessionKey: "w|\(variant.id)|\(clip.id)",
                    forceRefresh: true
                )
                map[clip.id] = res.summary
                if res.source == .llmGenerated { ok += 1 }
                if ContextSummarizerEvalMetrics.hasMetaCommentary(res.summary.asrInitialContext) { metas += 1 }
                p2GenDone += 1
                macqStderr("[macq:progress] \(p2GenDone)/\(p2GenTotal) msg=whisper-sum \(variant.id) \(clip.id.suffix(6))")
            }
            summariesByPrompt[variant.id] = map
            genCountByPrompt[variant.id] = ok
            metaRateByPrompt[variant.id] = whisperClips.isEmpty ? 0.0 : Double(metas) / Double(whisperClips.count)
        }

        macqStderr("[macq:phase] ane")
        let whisperBackend = WhisperCoreMLANEBackend(configuration: wCfg)
        try? await whisperBackend.warmUp()
        if let firstWAV = whisperClips.first.flatMap({ wavDataByID[$0.id] }) {
            _ = try? await whisperBackend.transcribe(wavData: firstWAV, decodingOptions: .default)
        }

        var whisperSummaries: [PromptWhisperSummary] = []
        let p2DecTotal = prompts.count * whisperClips.count
        var p2DecDone = 0

        for variant in prompts {
            let map = summariesByPrompt[variant.id] ?? [:]
            var speechWERs: [Double] = []
            var todayWERs: [Double] = []
            var curWERs: [Double] = []
            var termMatched = 0
            var termTotal = 0
            var leakCount = 0
            var leakClips = 0
            var totalMsList: [Double] = []

            for clip in whisperClips {
                guard let wavData = wavDataByID[clip.id] else { continue }
                let summary = map[clip.id] ?? .empty
                let opts = WhisperDecodingOptions(
                    beamSize: 1,
                    trieBiasTerms: summary.keyTerms,
                    trieRootBias: 1.2,
                    trieContinuationBias: 2.2,
                    trieRootPlausibilityMargin: 4.0,
                    trieContinuationPlausibilityMargin: 5.0,
                    initialPromptText: summary.asrInitialContext.isEmpty ? nil : summary.asrInitialContext,
                    enablePromptEchoGuard: true
                )
                do {
                    let res = try await whisperBackend.transcribe(wavData: wavData, decodingOptions: opts)
                    let pred = res.text.trimmingCharacters(in: .whitespacesAndNewlines)
                    if clip.cohort != "leak6" {
                        let wer = EvalMetricsMath.wordErrorRate(predicted: pred, expected: clip.expectedTranscript)
                        speechWERs.append(wer)
                        if clip.cohort == "today6" { todayWERs.append(wer) }
                        if clip.cohort == "curated8" { curWERs.append(wer) }
                        let tr = EvalMetricsMath.termRecall(predicted: pred, targetTerms: clip.targetTerms)
                        termMatched += tr.matched
                        termTotal += tr.total
                        totalMsList.append(res.totalMs)
                    } else if !pred.isEmpty {
                        let normPred = " " + TranscriptConsensusAnalyzer.normalizeForComparison(pred, mode: .normalizedWords) + " "
                        var clipLeaked = 0
                        for term in clip.leakCheckTerms {
                            let normTerm = TranscriptConsensusAnalyzer.normalizeForComparison(term, mode: .normalizedWords)
                            if !normTerm.isEmpty && normPred.contains(" \(normTerm) ") {
                                clipLeaked += 1
                            }
                        }
                        if clipLeaked > 0 {
                            leakCount += clipLeaked
                            leakClips += 1
                        }
                    }
                } catch {
                    if clip.cohort != "leak6" {
                        speechWERs.append(1.0)
                        if clip.cohort == "today6" { todayWERs.append(1.0) }
                        if clip.cohort == "curated8" { curWERs.append(1.0) }
                        termTotal += clip.targetTerms.count
                    }
                }
                p2DecDone += 1
                macqStderr("[macq:progress] \(p2DecDone)/\(p2DecTotal) msg=whisper-dec \(variant.id) \(clip.id.suffix(6))")
            }

            func mean(_ xs: [Double]) -> Double { xs.isEmpty ? 0.0 : xs.reduce(0, +) / Double(xs.count) }
            whisperSummaries.append(PromptWhisperSummary(
                promptID: variant.id,
                label: variant.label,
                summariesGenerated: genCountByPrompt[variant.id] ?? 0,
                summariesTotal: whisperClips.count,
                overallSpeechWER: mean(speechWERs),
                today6WER: mean(todayWERs),
                curated8WER: mean(curWERs),
                termMatched: termMatched,
                termTotal: termTotal,
                termRecallRate: termTotal == 0 ? 1.0 : Double(termMatched) / Double(termTotal),
                leakCount: leakCount,
                leakClipsAffected: leakClips,
                metaViolationRate: metaRateByPrompt[variant.id] ?? 0.0,
                p50WhisperTotalMs: EvalMetricsMath.percentile(totalMsList, p: 0.50)
            ))
        }

        // Choose winning prompt for Phase 3 scaling sweep
        let whisperByID = Dictionary(uniqueKeysWithValues: whisperSummaries.map { ($0.promptID, $0) })
        let rankedPrompts = multiAppSummaries.sorted { lhs, rhs in
            let lScore = lhs.termRecallRate - 0.5 * lhs.noiseLeakRate - 0.3 * lhs.metaViolationRate
            let rScore = rhs.termRecallRate - 0.5 * rhs.noiseLeakRate - 0.3 * rhs.metaViolationRate
            if abs(lScore - rScore) > 1e-6 { return lScore > rScore }
            let lWER = whisperByID[lhs.promptID]?.overallSpeechWER ?? 1.0
            let rWER = whisperByID[rhs.promptID]?.overallSpeechWER ?? 1.0
            return lWER < rWER
        }
        let selectedPromptID = rankedPrompts.first?.promptID ?? "P2_app_agnostic_signal"
        let selectedVariant = prompts.first(where: { $0.id == selectedPromptID }) ?? prompts[0]

        // Phase 3: Input Context Size Scaling Sweep (900 -> 8,400 chars)
        macqStderr("[macq:phase] gpu")
        let sizeBudgets = [900, 2_400, 4_000, 5_600, 6_800, 8_400]
        var scalingSummaries: [ContextSizeSummary] = []
        let p3Total = sizeBudgets.count * scalingCases.count
        var p3Done = 0

        for maxChars in sizeBudgets {
            let summarizer = WindowContextSummarizer(
                backend: metalBackend,
                contracts: selectedVariant.makeContractProvider(maxRawChars: maxChars),
                llmTimeoutSeconds: 15.0
            )
            var results: [ScalingCaseResult] = []
            for item in scalingCases {
                let clippedInput = ContextSummarizerEvalMetrics.clipWindowText(item.fullRawWindowText, maxChars: maxChars)
                let res = await summarizer.summarizeRawInput(
                    WindowContextRawInput(appName: item.appName, windowTitle: item.windowTitle, rawWindowText: clippedInput),
                    focusSessionKey: "scale|\(maxChars)|\(item.id)",
                    forceRefresh: true
                )
                let metrics = await metalBackend.lastMetrics()
                let early = ContextSummarizerEvalMetrics.domainTermRecall(summary: res.summary, targetTerms: item.earlyZoneTerms)
                let middle = ContextSummarizerEvalMetrics.domainTermRecall(summary: res.summary, targetTerms: item.middleZoneTerms)
                let tail = ContextSummarizerEvalMetrics.domainTermRecall(summary: res.summary, targetTerms: item.tailZoneTerms)
                let noise = ContextSummarizerEvalMetrics.noiseLeakCount(summary: res.summary, forbiddenTerms: item.forbiddenNoiseTerms)
                let cached = metrics?.prefillCachedTokens ?? 0
                let computed = metrics?.prefillComputedTokens ?? 0
                let qwenToks = (cached + computed > 0) ? (cached + computed + 1) : 0
                results.append(ScalingCaseResult(
                    id: item.id,
                    inputChars: clippedInput.count,
                    source: res.source.rawValue,
                    jsonValid: res.source == .llmGenerated,
                    qwenPromptTokens: qwenToks,
                    prefillCachedTokens: cached,
                    prefillComputedTokens: computed,
                    ttftMs: metrics?.ttftMs ?? 0,
                    totalMs: res.latencyMs,
                    earlyMatched: early.matched,
                    earlyTotal: early.total,
                    middleMatched: middle.matched,
                    middleTotal: middle.total,
                    tailMatched: tail.matched,
                    tailTotal: tail.total,
                    noiseLeaked: noise.leaked.count,
                    noiseTotal: noise.total,
                    hasMeta: ContextSummarizerEvalMetrics.hasMetaCommentary(res.summary.asrInitialContext)
                ))
                p3Done += 1
                macqStderr("[macq:progress] \(p3Done)/\(p3Total) msg=scale chars=\(maxChars) \(item.id)")
            }

            let em = results.reduce(0) { $0 + $1.earlyMatched }
            let et = results.reduce(0) { $0 + $1.earlyTotal }
            let mm = results.reduce(0) { $0 + $1.middleMatched }
            let mt = results.reduce(0) { $0 + $1.middleTotal }
            let tm = results.reduce(0) { $0 + $1.tailMatched }
            let tt = results.reduce(0) { $0 + $1.tailTotal }
            let allM = em + mm + tm
            let allT = et + mt + tt
            let nl = results.reduce(0) { $0 + $1.noiseLeaked }
            let nt = results.reduce(0) { $0 + $1.noiseTotal }
            let mv = results.filter(\.hasMeta).count
            let meanToks = Double(results.reduce(0) { $0 + $1.qwenPromptTokens }) / Double(max(1, results.count))
            let maxToks = results.map(\.qwenPromptTokens).max() ?? 0
            let meanTtft = results.reduce(0.0) { $0 + $1.ttftMs } / Double(max(1, results.count))
            let meanTot = results.reduce(0.0) { $0 + $1.totalMs } / Double(max(1, results.count))

            scalingSummaries.append(ContextSizeSummary(
                maxRawChars: maxChars,
                meanQwenPromptTokens: meanToks,
                maxQwenPromptTokens: maxToks,
                jsonValidCount: results.filter(\.jsonValid).count,
                totalCases: results.count,
                earlyMatched: em,
                earlyTotal: et,
                earlyRecallRate: et == 0 ? 1.0 : Double(em) / Double(et),
                middleMatched: mm,
                middleTotal: mt,
                middleRecallRate: mt == 0 ? 1.0 : Double(mm) / Double(mt),
                tailMatched: tm,
                tailTotal: tt,
                tailRecallRate: tt == 0 ? 1.0 : Double(tm) / Double(tt),
                overallTermRecallRate: allT == 0 ? 1.0 : Double(allM) / Double(allT),
                noiseLeakRate: nt == 0 ? 0.0 : Double(nl) / Double(nt),
                metaViolationRate: results.isEmpty ? 0.0 : Double(mv) / Double(results.count),
                meanTtftMs: meanTtft,
                meanTotalMs: meanTot,
                cases: results
            ))
        }

        let report = ContextSummarizerEvalReport(
            generatedAt: ISO8601DateFormatter().string(from: Date()),
            weightsPath: ctxCfg.weightsPath,
            modelMaxSeqCompiled: 2_048,
            whisperMaxPromptTokens: whisperMaxPromptTokens,
            selectedPromptForScaling: selectedVariant.id,
            multiAppPrompts: multiAppSummaries,
            whisperPromptAblation: whisperSummaries,
            contextSizeScaling: scalingSummaries
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(report) {
            try? FileManager.default.createDirectory(at: outputJSONPath.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? data.write(to: outputJSONPath, options: .atomic)
            if emitJSONToStdout {
                print(String(decoding: data, as: UTF8.self))
                return
            }
        }

        print("=== WindowContextSummarizer Prompt & Context-Size Evaluation ===")
        print("Weights            : \(report.weightsPath)")
        print("Compiled MAX_SEQ   : \(report.modelMaxSeqCompiled) tokens (KV cache 224 MiB)")
        print("Whisper Prompt Cap : \(report.whisperMaxPromptTokens) BPE tokens")
        print("Scaling Prompt     : \(report.selectedPromptForScaling)")
        print("Saved JSON         : \(outputJSONPath.path)\n")

        print("--- Phase 1: 5 Prompts × 10 Multi-App Noisy Windows (maxRawChars=2400) ---")
        print("Prompt ID                  | JSON  | TermRec     | Noise   | Meta  | <=62t | QTok | Cached | TTFT ms | Tot ms")
        print("---------------------------+-------+-------------+---------+-------+-------+------+--------+---------+-------")
        for s in multiAppSummaries {
            print(String(
                format: "%-26@ | %2d/%2d | %2d/%2d (%3.0f%%) | %5.1f%%  | %4.0f%% | %2d/%2d | %4.0f | %6.0f | %7.0f | %6.0f",
                s.promptID as NSString,
                s.jsonValidCount, s.totalCases,
                s.termMatched, s.termTotal, s.termRecallRate * 100,
                s.noiseLeakRate * 100,
                s.metaViolationRate * 100,
                s.whisperBudgetPassCount, s.totalCases,
                s.meanQwenPromptTokens,
                s.warmMeanPrefillCachedTokens,
                s.warmMeanTtftMs,
                s.warmMeanTotalMs
            ))
        }

        print("\n--- Phase 2: End-to-End Whisper Large v3 Turbo ANE (20 Real Clips, Prose + Trie) ---")
        print("Prompt ID                  | Sum   | WER All | Today-6 | Cur-8 | TermRec     | Leaks | Meta  | p50 ms")
        print("---------------------------+-------+---------+---------+-------+-------------+-------+-------+-------")
        for s in whisperSummaries {
            print(String(
                format: "%-26@ | %2d/%2d | %6.1f%% | %6.1f%% | %4.1f%% | %2d/%2d (%3.0f%%) | %d/%d   | %4.0f%% | %6.0f",
                s.promptID as NSString,
                s.summariesGenerated, s.summariesTotal,
                s.overallSpeechWER * 100,
                s.today6WER * 100,
                s.curated8WER * 100,
                s.termMatched, s.termTotal, s.termRecallRate * 100,
                s.leakCount, s.leakClipsAffected,
                s.metaViolationRate * 100,
                s.p50WhisperTotalMs
            ))
        }

        print("\n--- Phase 3: Context Size Scaling (\(selectedVariant.id), 5 Long Multi-App Windows) ---")
        print("maxChars | AvgTok | MaxTok | JSON | Early       | Middle      | Tail        | AllRec | Noise  | TTFT ms | Tot ms")
        print("---------+--------+--------+------+-------------+-------------+-------------+--------+--------+---------+-------")
        for s in scalingSummaries {
            print(String(
                format: "%8d | %6.0f | %6d | %d/%d  | %2d/%2d (%3.0f%%) | %2d/%2d (%3.0f%%) | %2d/%2d (%3.0f%%) | %5.0f%% | %5.1f%% | %7.0f | %6.0f",
                s.maxRawChars,
                s.meanQwenPromptTokens,
                s.maxQwenPromptTokens,
                s.jsonValidCount, s.totalCases,
                s.earlyMatched, s.earlyTotal, s.earlyRecallRate * 100,
                s.middleMatched, s.middleTotal, s.middleRecallRate * 100,
                s.tailMatched, s.tailTotal, s.tailRecallRate * 100,
                s.overallTermRecallRate * 100,
                s.noiseLeakRate * 100,
                s.meanTtftMs,
                s.meanTotalMs
            ))
        }

        if let bestSummary = multiAppSummaries.first(where: { $0.promptID == selectedVariant.id }) {
            print("\n--- Sample Multi-App Outputs (\(selectedVariant.id)) ---")
            for c in bestSummary.cases.prefix(5) {
                print("[\(c.id)] (\(c.appCategory)) meta=\(c.hasMeta) wTok=\(c.whisperPromptTokens) term=\(c.termMatched)/\(c.termTotal) noise=\(c.noiseLeaked.count)")
                print("  prose: \(c.asrInitialContext)")
                print("  terms: \(c.keyTerms.joined(separator: ", "))")
            }
        }
    }

    private static func runWhisperABBenchmark(
        benchmarksDir: URL,
        outputJSONPath: URL,
        emitJSONToStdout: Bool
    ) async {
        struct ABClipResult: Codable, Sendable {
            let id: String
            let cohort: String
            let audioDurationSeconds: Double
            let promptTokensSent: Int
            let generatedTokens: Int
            let wer: Double?
            let matchedTerms: Int
            let totalTerms: Int
            let leakedTerms: [String]
            let suppressed: Bool
            let melMs: Double
            let encoderMs: Double
            let decodeMs: Double
            let totalMs: Double
        }

        struct ABArmSummary: Codable, Sendable {
            let armName: String
            let variant: String
            let targetPromptTokens: Int
            let actualMeanPromptTokens: Double
            let clipsEvaluated: Int
            let speechClipsEvaluated: Int
            let overallSpeechWER: Double
            let today6WER: Double
            let termMatched: Int
            let termTotal: Int
            let termRecallRate: Double
            let leakCount: Int
            let leakClipsAffected: Int
            let meanMelMs: Double
            let meanEncoderMs: Double
            let meanDecodeMs: Double
            let meanTotalMs: Double
            let p50TotalMs: Double
            let p95TotalMs: Double
            let decodeTokPerSec: Double
            let rtf: Double
            let e2eContinuous750Ms: Double
            let e2eTuned400Ms: Double
            let e2eManualStopMs: Double
            let clips: [ABClipResult]
        }

        struct WhisperABReport: Codable, Sendable {
            let generatedAt: String
            let vadHangoverCurrentMs: Double
            let pasteHotPathEstimateMs: Double
            let turboMaxPromptTokensUnlocked: Int
            let largeV3MaxPromptTokens: Int
            let arms: [ABArmSummary]
        }

        func macqStderr(_ line: String) {
            fputs(line + "\n", stderr)
            fflush(stderr)
        }

        let (allClips, wavDataByID) = loadSharedWhisperContextClips(benchmarksDir: benchmarksDir)
        let todayPlus2Leaks = allClips.filter { $0.cohort == "today6" } + Array(allClips.filter { $0.cohort == "leak6" }.prefix(2))

        // Build rich natural in-domain prose extending each clip's rawWindowText so 120t / 160t / 224t
        // buckets exercise full multi-chunk V2 (Turbo) and full 224t V1 (Large-v3) prompt lengths.
        let extendedDomainPadding = """
        During instruction scheduling on the socratic-DAG architecture, virtual register nodes V1 and V4 exchange state through the shared bank node using sum aggregation without normalization afterwards so the graph tracks the live register count cleanly. \
        On fix 2, signed LogSumExp (sLSE) operates on the sum-log-scale to prevent gradient overflow while evaluating whether assumption 2 holds when the latency region is masked during supervised pretraining. \
        We compare recurrent RDG bank-state updates and the Top-16 afterstate reranker against the clean Transformer baseline across roofline FLOP-per-byte ridge points on Google Colab T4, A100, and kaktus GPU workers scheduled by macq. \
        In Skydive, Whisper Large v3 Turbo and Large v3 run on Apple Neural Engine with live streaming dictation, CoreML MLState KV caching, plausibility-gated BPE trie biasing, and prompt-echo guard fallback.
        """

        func makePromptText(for clip: SharedWhisperContextClip, targetTokens: Int, tokenizer: WhisperBPETokenizer?) -> (text: String?, tokenCount: Int) {
            guard targetTokens > 0 else { return (nil, 0) }
            let combined = (clip.rawWindowText + " " + extendedDomainPadding)
                .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard let tokenizer else {
                let words = combined.split(separator: " ").prefix(max(1, targetTokens * 3 / 4)).joined(separator: " ")
                return (words, targetTokens)
            }
            let ids = tokenizer.encode(combined)
            let take = min(ids.count, targetTokens)
            let sliced = Array(ids.prefix(take))
            let text = tokenizer.decode(sliced).trimmingCharacters(in: .whitespacesAndNewlines)
            let verifiedCount = tokenizer.encode(text).count
            return (text.isEmpty ? nil : text, verifiedCount)
        }

        let vadHangoverMs = HysteresisVAD.makeContinuousDictationVAD().hangoverSeconds * 1000.0
        let pasteEstimateMs = 20.0

        func runArms(
            variant: WhisperCoreMLANEVariant,
            maxPromptConfig: Int,
            armSpecs: [(name: String, targetTokens: Int, clips: [SharedWhisperContextClip])]
        ) async -> [ABArmSummary] {
            var env = ProcessInfo.processInfo.environment
            env["SKYDIVE_STT_ENGINE"] = variant.rawValue
            env["SKYDIVE_STT_LANGUAGE"] = "en"
            guard let baseCfg = WhisperCoreMLANEConfiguration.fromEnvironment(env), baseCfg.hasRequiredArtifacts else {
                macqStderr("WARN: skipping \(variant.rawValue) — artifacts missing")
                return []
            }
            let cfg = WhisperCoreMLANEConfiguration(
                variant: variant,
                modelDirectory: baseCfg.modelDirectory,
                language: "en",
                maxTokens: baseCfg.maxTokens,
                maxPromptTokens: maxPromptConfig
            )
            let tokenizer = try? WhisperBPETokenizer(
                tokenizerURL: cfg.tokenizerURL,
                generationConfigURL: FileManager.default.fileExists(atPath: cfg.generationConfigURL.path) ? cfg.generationConfigURL : nil
            )
            let backend = WhisperCoreMLANEBackend(configuration: cfg)
            try? await backend.warmUp()
            if let firstWAV = allClips.first.flatMap({ wavDataByID[$0.id] }) {
                _ = try? await backend.transcribe(wavData: firstWAV, decodingOptions: .default)
            }

            let totalSteps = armSpecs.reduce(0) { $0 + $1.clips.count }
            var doneSteps = 0
            var summaries: [ABArmSummary] = []

            for spec in armSpecs {
                var results: [ABClipResult] = []
                for clip in spec.clips {
                    guard let wavData = wavDataByID[clip.id] else { continue }
                    let (promptText, promptTokCount) = makePromptText(for: clip, targetTokens: spec.targetTokens, tokenizer: tokenizer)
                    let opts = WhisperDecodingOptions(
                        beamSize: 1,
                        initialPromptText: promptText,
                        enablePromptEchoGuard: true,
                        maxPromptTokensOverride: spec.targetTokens
                    )
                    do {
                        let res = try await backend.transcribe(wavData: wavData, decodingOptions: opts)
                        let pred = res.text.trimmingCharacters(in: .whitespacesAndNewlines)
                        var wer: Double? = nil
                        var matched = 0
                        var total = 0
                        var leaked: [String] = []
                        if clip.cohort != "leak6" {
                            wer = EvalMetricsMath.wordErrorRate(predicted: pred, expected: clip.expectedTranscript)
                            let tr = EvalMetricsMath.termRecall(predicted: pred, targetTerms: clip.targetTerms)
                            matched = tr.matched
                            total = tr.total
                        } else if !pred.isEmpty {
                            let normPred = " " + TranscriptConsensusAnalyzer.normalizeForComparison(pred, mode: .normalizedWords) + " "
                            for term in clip.leakCheckTerms {
                                let normTerm = TranscriptConsensusAnalyzer.normalizeForComparison(term, mode: .normalizedWords)
                                if !normTerm.isEmpty && normPred.contains(" \(normTerm) ") {
                                    leaked.append(term)
                                }
                            }
                        }
                        results.append(ABClipResult(
                            id: clip.id,
                            cohort: clip.cohort,
                            audioDurationSeconds: res.audioDurationSeconds,
                            promptTokensSent: promptTokCount,
                            generatedTokens: res.generatedTokenCount,
                            wer: wer,
                            matchedTerms: matched,
                            totalTerms: total,
                            leakedTerms: leaked,
                            suppressed: res.suppressedAsSilenceOrHallucination,
                            melMs: res.melMs,
                            encoderMs: res.encoderMs,
                            decodeMs: res.decodeMs,
                            totalMs: res.totalMs
                        ))
                    } catch {
                        macqStderr("WARN: [\(spec.name)] \(clip.id) failed: \(error.localizedDescription)")
                    }
                    doneSteps += 1
                    macqStderr("[macq:progress] \(doneSteps)/\(totalSteps) msg=\(spec.name) \(clip.id.suffix(6))")
                }

                let speech = results.filter { $0.cohort != "leak6" }
                let today = results.filter { $0.cohort == "today6" }
                let leaks = results.filter { $0.cohort == "leak6" }
                func mean(_ xs: [Double]) -> Double { xs.isEmpty ? 0.0 : xs.reduce(0, +) / Double(xs.count) }
                let werAll = mean(speech.compactMap(\.wer))
                let werToday = mean(today.compactMap(\.wer))
                let tm = speech.reduce(0) { $0 + $1.matchedTerms }
                let tt = speech.reduce(0) { $0 + $1.totalTerms }
                let lc = leaks.reduce(0) { $0 + $1.leakedTerms.count }
                let la = leaks.filter { !$0.leakedTerms.isEmpty }.count
                let totalGenToks = speech.reduce(0) { $0 + $1.generatedTokens }
                let totalDecSec = speech.reduce(0.0) { $0 + $1.decodeMs } / 1000.0
                let meanDurMs = mean(speech.map { $0.audioDurationSeconds * 1000.0 })
                let meanTotMs = mean(speech.map(\.totalMs))
                let p50TotMs = EvalMetricsMath.percentile(speech.map(\.totalMs), p: 0.50)
                let p95TotMs = EvalMetricsMath.percentile(speech.map(\.totalMs), p: 0.95)
                let meanPromptToks = mean(results.map { Double($0.promptTokensSent) })

                summaries.append(ABArmSummary(
                    armName: spec.name,
                    variant: variant.rawValue,
                    targetPromptTokens: spec.targetTokens,
                    actualMeanPromptTokens: meanPromptToks,
                    clipsEvaluated: results.count,
                    speechClipsEvaluated: speech.count,
                    overallSpeechWER: werAll,
                    today6WER: werToday,
                    termMatched: tm,
                    termTotal: tt,
                    termRecallRate: tt == 0 ? 1.0 : Double(tm) / Double(tt),
                    leakCount: lc,
                    leakClipsAffected: la,
                    meanMelMs: mean(speech.map(\.melMs)),
                    meanEncoderMs: mean(speech.map(\.encoderMs)),
                    meanDecodeMs: mean(speech.map(\.decodeMs)),
                    meanTotalMs: meanTotMs,
                    p50TotalMs: p50TotMs,
                    p95TotalMs: p95TotMs,
                    decodeTokPerSec: totalDecSec > 0 ? Double(totalGenToks) / totalDecSec : 0.0,
                    rtf: meanDurMs > 0 ? meanTotMs / meanDurMs : 0.0,
                    e2eContinuous750Ms: p50TotMs + vadHangoverMs + pasteEstimateMs,
                    e2eTuned400Ms: p50TotMs + 400.0 + pasteEstimateMs,
                    e2eManualStopMs: p50TotMs + pasteEstimateMs,
                    clips: results
                ))
            }
            return summaries
        }

        macqStderr("[macq:phase] ane")
        let turboArms = await runArms(
            variant: .largeV3Turbo,
            maxPromptConfig: 160,
            armSpecs: [
                ("turbo_0t", 0, allClips),
                ("turbo_32t", 32, allClips),
                ("turbo_62t", 62, allClips),
                ("turbo_120t", 120, allClips),
                ("turbo_160t", 160, allClips),
            ]
        )

        let largeArms = await runArms(
            variant: .largeV3,
            maxPromptConfig: 224,
            armSpecs: [
                ("large_v3_0t", 0, allClips),
                ("large_v3_62t", 62, allClips),
                ("large_v3_120t", 120, todayPlus2Leaks),
                ("large_v3_160t", 160, todayPlus2Leaks),
                ("large_v3_224t", 224, todayPlus2Leaks),
            ]
        )

        let allArms = turboArms + largeArms
        let report = WhisperABReport(
            generatedAt: ISO8601DateFormatter().string(from: Date()),
            vadHangoverCurrentMs: vadHangoverMs,
            pasteHotPathEstimateMs: pasteEstimateMs,
            turboMaxPromptTokensUnlocked: 160,
            largeV3MaxPromptTokens: 224,
            arms: allArms
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(report) {
            try? FileManager.default.createDirectory(at: outputJSONPath.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? data.write(to: outputJSONPath, options: .atomic)
            if emitJSONToStdout {
                print(String(decoding: data, as: UTF8.self))
                return
            }
        }

        print("=== Whisper Large v3 Turbo (V2 MLState) vs Large v3 (V1) A/B Benchmark ===")
        print(String(format: "VAD Hangover (current): %.0f ms | Paste hot-path est.: %.0f ms", vadHangoverMs, pasteEstimateMs))
        print("Saved JSON            : \(outputJSONPath.path)\n")
        print("Arm             | N  | pTok | WER All | Today-6 | TermRec     | Leaks | Mel | Enc | Dec  | tok/s | p50 ms | p95 ms | E2E-750 | E2E-Man")
        print("----------------+----+------+---------+---------+-------------+-------+-----+-----+------+-------+--------+--------+---------+--------")
        for a in allArms {
            print(String(
                format: "%-15@ | %2d | %4.0f | %6.1f%% | %6.1f%% | %2d/%2d (%3.0f%%) | %d/%d   | %3.0f | %3.0f | %4.0f | %5.1f | %6.0f | %6.0f | %7.0f | %7.0f",
                a.armName as NSString,
                a.clipsEvaluated,
                a.actualMeanPromptTokens,
                a.overallSpeechWER * 100,
                a.today6WER * 100,
                a.termMatched, a.termTotal, a.termRecallRate * 100,
                a.leakCount, a.leakClipsAffected,
                a.meanMelMs, a.meanEncoderMs, a.meanDecodeMs,
                a.decodeTokPerSec,
                a.p50TotalMs, a.p95TotalMs,
                a.e2eContinuous750Ms, a.e2eManualStopMs
            ))
        }
    }

    private static func runWhisperV2SpecBenchmark(
        benchmarksDir: URL,
        outputJSONPath: URL,
        emitJSONToStdout: Bool
    ) async {
        struct SpecClipResult: Codable, Sendable {
            let id: String
            let cohort: String
            let audioDurationSeconds: Double
            let generatedTokens: Int
            let wer: Double?
            let matchedTerms: Int
            let totalTerms: Int
            let leakedTerms: [String]
            let exactMatchWithLargeV2: Bool?
            let melMs: Double
            let encoderMs: Double
            let decodeMs: Double
            let turboDraftMs: Double
            let totalMs: Double
            let verifyCalls: Int
            let draftSent: Int
            let draftAccepted: Int
            let acceptanceRate: Double
            let acceptedPerVerify: Double
        }

        struct SpecArmSummary: Codable, Sendable {
            let armName: String
            let overallSpeechWER: Double
            let today6WER: Double
            let termMatched: Int
            let termTotal: Int
            let termRecallRate: Double
            let leakCount: Int
            let leakClipsAffected: Int
            let exactMatchRateVsLargeV2: Double?
            let meanMelMs: Double
            let meanEncoderMs: Double
            let meanDecodeMs: Double
            let meanTurboDraftMs: Double
            let meanTotalMs: Double
            let p50TotalMs: Double
            let p95TotalMs: Double
            let realtimeFactorX: Double
            let decodeTokPerSec: Double
            let meanAcceptanceRate: Double?
            let meanAcceptedPerVerify: Double?
            let e2eVAD750Ms: Double
            let clips: [SpecClipResult]
        }

        struct SpecReport: Codable, Sendable {
            let generatedAt: String
            let maxPromptTokens: Int
            let meanAudioDurationSeconds: Double
            let arms: [SpecArmSummary]
        }

        func macqStderr(_ line: String) {
            fputs(line + "\n", stderr)
            fflush(stderr)
        }

        let (clips, wavDataByID) = loadSharedWhisperContextClips(benchmarksDir: benchmarksDir)
        let maxPromptTokens = 62

        var turboEnv = ProcessInfo.processInfo.environment
        turboEnv["SKYDIVE_STT_ENGINE"] = WhisperCoreMLANEVariant.largeV3Turbo.rawValue
        turboEnv["SKYDIVE_STT_LANGUAGE"] = "en"
        guard let turboBase = WhisperCoreMLANEConfiguration.fromEnvironment(turboEnv), turboBase.hasV2ComputeBoundArtifacts else {
            macqStderr("ERROR: Whisper Large v3 Turbo V2 artifacts missing.")
            exit(1)
        }
        let computePref = WhisperComputePreference.resolve(environment: ProcessInfo.processInfo.environment)
        let turboCfg = WhisperCoreMLANEConfiguration(
            variant: .largeV3Turbo,
            modelDirectory: turboBase.modelDirectory,
            language: "en",
            maxTokens: turboBase.maxTokens,
            maxPromptTokens: maxPromptTokens,
            computePreference: computePref
        )

        var largeEnv = ProcessInfo.processInfo.environment
        largeEnv["SKYDIVE_STT_ENGINE"] = WhisperCoreMLANEVariant.largeV3.rawValue
        largeEnv["SKYDIVE_STT_LANGUAGE"] = "en"
        guard let largeBase = WhisperCoreMLANEConfiguration.fromEnvironment(largeEnv), largeBase.hasV2ComputeBoundArtifacts else {
            macqStderr("ERROR: Whisper Large v3 V2 artifacts missing (run build_whisper_ane_v2.py --variant large-v3).")
            exit(1)
        }
        let largeCfg = WhisperCoreMLANEConfiguration(
            variant: .largeV3,
            modelDirectory: largeBase.modelDirectory,
            language: "en",
            maxTokens: largeBase.maxTokens,
            maxPromptTokens: maxPromptTokens,
            computePreference: computePref
        )

        macqStderr("[macq:phase] ane")
        let turboBackend = WhisperCoreMLANEBackend(configuration: turboCfg)
        let largeBackend = WhisperCoreMLANEBackend(configuration: largeCfg)
        do {
            try await turboBackend.warmUp()
        } catch {
            macqStderr("ERR [turbo warmUp]: \(error.localizedDescription)")
            exit(1)
        }
        do {
            try await largeBackend.warmUp()
        } catch {
            macqStderr("ERR [large warmUp]: \(error.localizedDescription)")
            exit(1)
        }
        if let firstWAV = clips.first.flatMap({ wavDataByID[$0.id] }) {
            do {
                _ = try await turboBackend.transcribe(wavData: firstWAV, decodingOptions: .default)
            } catch {
                macqStderr("ERR [turbo warmup transcribe]: \(error.localizedDescription)")
            }
            do {
                _ = try await largeBackend.transcribe(wavData: firstWAV, decodingOptions: .default)
            } catch {
                macqStderr("ERR [large warmup transcribe]: \(error.localizedDescription)")
            }
        }

        func scoreClip(_ clip: SharedWhisperContextClip, text: String) -> (wer: Double?, matched: Int, total: Int, leaked: [String]) {
            let pred = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if clip.cohort != "leak6" {
                let wer = EvalMetricsMath.wordErrorRate(predicted: pred, expected: clip.expectedTranscript)
                let tr = EvalMetricsMath.termRecall(predicted: pred, targetTerms: clip.targetTerms)
                return (wer, tr.matched, tr.total, [])
            }
            var leaked: [String] = []
            if !pred.isEmpty {
                let normPred = " " + TranscriptConsensusAnalyzer.normalizeForComparison(pred, mode: .normalizedWords) + " "
                for term in clip.leakCheckTerms {
                    let normTerm = TranscriptConsensusAnalyzer.normalizeForComparison(term, mode: .normalizedWords)
                    if !normTerm.isEmpty && normPred.contains(" \(normTerm) ") {
                        leaked.append(term)
                    }
                }
            }
            return (nil, 0, 0, leaked)
        }

        func summarize(name: String, results: [SpecClipResult], vadHangoverMs: Double, isPreEncoded: Bool) -> SpecArmSummary {
            let speech = results.filter { $0.cohort != "leak6" }
            let today = results.filter { $0.cohort == "today6" }
            let leaks = results.filter { $0.cohort == "leak6" }
            func mean(_ xs: [Double]) -> Double { xs.isEmpty ? 0.0 : xs.reduce(0, +) / Double(xs.count) }
            let tm = speech.reduce(0) { $0 + $1.matchedTerms }
            let tt = speech.reduce(0) { $0 + $1.totalTerms }
            let lc = leaks.reduce(0) { $0 + $1.leakedTerms.count }
            let la = leaks.filter { !$0.leakedTerms.isEmpty }.count
            let totalDur = speech.reduce(0.0) { $0 + $1.audioDurationSeconds }
            let totalTimeSec = speech.reduce(0.0) { $0 + $1.totalMs } / 1000.0
            let totalGenToks = speech.reduce(0) { $0 + $1.generatedTokens }
            let totalDecSec = speech.reduce(0.0) { $0 + $1.decodeMs } / 1000.0
            let p50 = EvalMetricsMath.percentile(speech.map(\.totalMs), p: 0.50)
            let p95 = EvalMetricsMath.percentile(speech.map(\.totalMs), p: 0.95)
            let exactMatches = speech.compactMap(\.exactMatchWithLargeV2)
            let exactRate: Double? = exactMatches.isEmpty ? nil : Double(exactMatches.filter { $0 }.count) / Double(exactMatches.count)
            let specRows = speech.filter { $0.verifyCalls > 0 }
            let totalDraft = specRows.reduce(0) { $0 + $1.draftSent }
            let totalAcc = specRows.reduce(0) { $0 + $1.draftAccepted }
            let totalVerCalls = specRows.reduce(0) { $0 + $1.verifyCalls }
            let accRate: Double? = totalDraft > 0 ? Double(totalAcc) / Double(totalDraft) : nil
            let accPerVer: Double? = totalVerCalls > 0 ? Double(specRows.reduce(0) { $0 + $1.generatedTokens }) / Double(totalVerCalls) : nil
            let e2e = p50 + vadHangoverMs + 20.0
            return SpecArmSummary(
                armName: name,
                overallSpeechWER: mean(speech.compactMap(\.wer)),
                today6WER: mean(today.compactMap(\.wer)),
                termMatched: tm,
                termTotal: tt,
                termRecallRate: tt == 0 ? 1.0 : Double(tm) / Double(tt),
                leakCount: lc,
                leakClipsAffected: la,
                exactMatchRateVsLargeV2: exactRate,
                meanMelMs: mean(speech.map(\.melMs)),
                meanEncoderMs: mean(speech.map(\.encoderMs)),
                meanDecodeMs: mean(speech.map(\.decodeMs)),
                meanTurboDraftMs: mean(speech.map(\.turboDraftMs)),
                meanTotalMs: mean(speech.map(\.totalMs)),
                p50TotalMs: p50,
                p95TotalMs: p95,
                realtimeFactorX: totalTimeSec > 0 ? totalDur / totalTimeSec : 0.0,
                decodeTokPerSec: totalDecSec > 0 ? Double(totalGenToks) / totalDecSec : 0.0,
                meanAcceptanceRate: accRate,
                meanAcceptedPerVerify: accPerVer,
                e2eVAD750Ms: isPreEncoded ? e2e : (p50 + 750.0 + 20.0),
                clips: results
            )
        }

        var turboResults: [SpecClipResult] = []
        var turboDraftByID: [String: (tokens: [Int], totalMs: Double)] = [:]
        var largeV2Results: [SpecClipResult] = []
        var largeV2TextByID: [String: String] = [:]
        var specResults: [SpecClipResult] = []
        var turboPreEncResults: [SpecClipResult] = []
        var largePreEncResults: [SpecClipResult] = []

        let totalSteps = clips.count * 5
        var done = 0

        for clip in clips {
            guard let wavData = wavDataByID[clip.id],
                  let samples = WhisperMelSpectrogramExtractor.decodePCM16WAVToMono16k(wavData)
            else { continue }
            let opts = WhisperDecodingOptions(
                beamSize: 1,
                initialPromptText: clip.rawWindowText,
                enablePromptEchoGuard: true,
                maxPromptTokensOverride: maxPromptTokens
            )

            // 1. Turbo V2 (62t)
            do {
                let tRes = try await turboBackend.transcribe(samples: samples, decodingOptions: opts)
                let sc = scoreClip(clip, text: tRes.text)
                turboDraftByID[clip.id] = (tRes.generatedTokenIDs, tRes.totalMs)
                turboResults.append(SpecClipResult(
                    id: clip.id, cohort: clip.cohort, audioDurationSeconds: tRes.audioDurationSeconds,
                    generatedTokens: tRes.generatedTokenCount, wer: sc.wer, matchedTerms: sc.matched, totalTerms: sc.total,
                    leakedTerms: sc.leaked, exactMatchWithLargeV2: nil, melMs: tRes.melMs, encoderMs: tRes.encoderMs,
                    decodeMs: tRes.decodeMs, turboDraftMs: 0, totalMs: tRes.totalMs,
                    verifyCalls: 0, draftSent: 0, draftAccepted: 0, acceptanceRate: 0, acceptedPerVerify: 0
                ))
            } catch {
                macqStderr("ERR [turbo_v2_62t \(clip.id)]: \(error.localizedDescription)")
            }
            done += 1
            macqStderr("[macq:progress] \(done)/\(totalSteps) msg=turbo_v2_62t \(clip.id.suffix(6))")

            // 2. Large-v3 V2 sequential (62t)
            do {
                let lRes = try await largeBackend.transcribe(samples: samples, decodingOptions: opts)
                let sc = scoreClip(clip, text: lRes.text)
                largeV2TextByID[clip.id] = lRes.text
                largeV2Results.append(SpecClipResult(
                    id: clip.id, cohort: clip.cohort, audioDurationSeconds: lRes.audioDurationSeconds,
                    generatedTokens: lRes.generatedTokenCount, wer: sc.wer, matchedTerms: sc.matched, totalTerms: sc.total,
                    leakedTerms: sc.leaked, exactMatchWithLargeV2: true, melMs: lRes.melMs, encoderMs: lRes.encoderMs,
                    decodeMs: lRes.decodeMs, turboDraftMs: 0, totalMs: lRes.totalMs,
                    verifyCalls: 0, draftSent: 0, draftAccepted: 0, acceptanceRate: 0, acceptedPerVerify: 0
                ))
            } catch {
                macqStderr("ERR [large_v3_v2_62t \(clip.id)]: \(error.localizedDescription)")
            }
            done += 1
            macqStderr("[macq:progress] \(done)/\(totalSteps) msg=large_v3_v2_62t \(clip.id.suffix(6))")

            // 3. Turbo V2 draft -> Large-v3 V2 lossless verify (T=8, 62t)
            if let draft = turboDraftByID[clip.id] {
                do {
                    let sRes = try await largeBackend.transcribeWithHints(
                        samples: samples,
                        decodingOptions: opts,
                        preEncoded: nil,
                        draftSpeechTokens: draft.tokens
                    )
                    let sc = scoreClip(clip, text: sRes.text)
                    let refText = largeV2TextByID[clip.id] ?? ""
                    let sp = sRes.speculativeStats
                    specResults.append(SpecClipResult(
                        id: clip.id, cohort: clip.cohort, audioDurationSeconds: sRes.audioDurationSeconds,
                        generatedTokens: sRes.generatedTokenCount, wer: sc.wer, matchedTerms: sc.matched, totalTerms: sc.total,
                        leakedTerms: sc.leaked, exactMatchWithLargeV2: (sRes.text == refText),
                        melMs: sRes.melMs, encoderMs: sRes.encoderMs, decodeMs: sRes.decodeMs,
                        turboDraftMs: draft.totalMs, totalMs: sRes.totalMs + draft.totalMs,
                        verifyCalls: sp?.verifyCalls ?? 0, draftSent: sp?.totalDraftTokens ?? 0,
                        draftAccepted: sp?.acceptedDraftTokens ?? 0,
                        acceptanceRate: sp?.acceptanceRate ?? 0, acceptedPerVerify: sp?.acceptedPerVerify ?? 0
                    ))
                } catch {
                    macqStderr("ERR [spec_turbo_large \(clip.id)]: \(error.localizedDescription)")
                }
            }
            done += 1
            macqStderr("[macq:progress] \(done)/\(totalSteps) msg=spec_turbo_large \(clip.id.suffix(6))")

            // 4. Turbo V2 with VAD-hangover pre-encoded Mel+Encoder (post-hangover latency!)
            do {
                if let tPre = try await turboBackend.preEncode(samples: samples) {
                    let tPreRes = try await turboBackend.transcribeWithHints(samples: samples, decodingOptions: opts, preEncoded: tPre)
                    let sc = scoreClip(clip, text: tPreRes.text)
                    turboPreEncResults.append(SpecClipResult(
                        id: clip.id, cohort: clip.cohort, audioDurationSeconds: tPreRes.audioDurationSeconds,
                        generatedTokens: tPreRes.generatedTokenCount, wer: sc.wer, matchedTerms: sc.matched, totalTerms: sc.total,
                        leakedTerms: sc.leaked, exactMatchWithLargeV2: nil, melMs: tPreRes.melMs, encoderMs: tPreRes.encoderMs,
                        decodeMs: tPreRes.decodeMs, turboDraftMs: 0, totalMs: tPreRes.totalMs,
                        verifyCalls: 0, draftSent: 0, draftAccepted: 0, acceptanceRate: 0, acceptedPerVerify: 0
                    ))
                }
            } catch {
                macqStderr("ERR [turbo_preenc \(clip.id)]: \(error.localizedDescription)")
            }
            done += 1
            macqStderr("[macq:progress] \(done)/\(totalSteps) msg=turbo_preenc \(clip.id.suffix(6))")

            // 5. Large-v3 V2 with VAD-hangover pre-encoded Mel+Encoder + Turbo draft (post-hangover latency!)
            if let tPreRes = turboDraftByID[clip.id] {
                do {
                    if let lPre = try await largeBackend.preEncode(samples: samples) {
                        let lPreRes = try await largeBackend.transcribeWithHints(
                            samples: samples,
                            decodingOptions: opts,
                            preEncoded: lPre,
                            draftSpeechTokens: tPreRes.tokens
                        )
                        let sc = scoreClip(clip, text: lPreRes.text)
                        let refText = largeV2TextByID[clip.id] ?? ""
                        let sp = lPreRes.speculativeStats
                        largePreEncResults.append(SpecClipResult(
                            id: clip.id, cohort: clip.cohort, audioDurationSeconds: lPreRes.audioDurationSeconds,
                            generatedTokens: lPreRes.generatedTokenCount, wer: sc.wer, matchedTerms: sc.matched, totalTerms: sc.total,
                            leakedTerms: sc.leaked, exactMatchWithLargeV2: (lPreRes.text == refText),
                            melMs: lPreRes.melMs, encoderMs: lPreRes.encoderMs, decodeMs: lPreRes.decodeMs,
                            turboDraftMs: 0, totalMs: lPreRes.totalMs,
                            verifyCalls: sp?.verifyCalls ?? 0, draftSent: sp?.totalDraftTokens ?? 0,
                            draftAccepted: sp?.acceptedDraftTokens ?? 0,
                            acceptanceRate: sp?.acceptanceRate ?? 0, acceptedPerVerify: sp?.acceptedPerVerify ?? 0
                        ))
                    }
                } catch {
                    macqStderr("ERR [large_preenc_spec \(clip.id)]: \(error.localizedDescription)")
                }
            }
            done += 1
            macqStderr("[macq:progress] \(done)/\(totalSteps) msg=large_preenc_spec \(clip.id.suffix(6))")
        }

        let arms: [SpecArmSummary] = [
            summarize(name: "turbo_v2_62t", results: turboResults, vadHangoverMs: 750.0, isPreEncoded: false),
            summarize(name: "large_v3_v2_62t", results: largeV2Results, vadHangoverMs: 750.0, isPreEncoded: false),
            summarize(name: "turbo_draft_large_v2", results: specResults, vadHangoverMs: 750.0, isPreEncoded: false),
            summarize(name: "turbo_v2_hangover_pre", results: turboPreEncResults, vadHangoverMs: 750.0, isPreEncoded: true),
            summarize(name: "large_v2_spec_hangover", results: largePreEncResults, vadHangoverMs: 750.0, isPreEncoded: true),
        ]
        let speechClips = clips.filter { $0.cohort != "leak6" }
        let meanDur = speechClips.isEmpty ? 0.0 : turboResults.filter { $0.cohort != "leak6" }.reduce(0.0) { $0 + $1.audioDurationSeconds } / Double(max(1, speechClips.count))

        let report = SpecReport(
            generatedAt: ISO8601DateFormatter().string(from: Date()),
            maxPromptTokens: maxPromptTokens,
            meanAudioDurationSeconds: meanDur,
            arms: arms
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(report) {
            try? FileManager.default.createDirectory(at: outputJSONPath.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? data.write(to: outputJSONPath, options: .atomic)
            if emitJSONToStdout {
                print(String(decoding: data, as: UTF8.self))
                return
            }
        }

        print("=== Whisper V2 Large-v3, Turbo+Large Speculative & Hangover Pre-Encode (62t Context) ===")
        print(String(format: "Mean speech duration: %.2fs | Prompt cap: %d tokens | Saved: %@", meanDur, maxPromptTokens, outputJSONPath.path))
        print("Ref (V1 large_v3_62t): 1.59x RT | p50=4870 ms | Today-6 WER=2.8% | TermRec=19/21 (90%)\n")
        print("Arm                     | WER All | Today-6 | TermRec     | Leaks | Exact | Mel | Enc | Dec  | Drft | p50 ms |  xRT  | tok/s | Acc%  | E2E-750")
        print("------------------------+---------+---------+-------------+-------+-------+-----+-----+------+------+--------+-------+-------+-------+--------")
        for a in arms {
            let exStr = a.exactMatchRateVsLargeV2.map { String(format: "%4.0f%%", $0 * 100) } ?? "  -  "
            let accStr = a.meanAcceptanceRate.map { String(format: "%4.0f%%", $0 * 100) } ?? "  -  "
            print(String(
                format: "%-23@ | %6.1f%% | %6.1f%% | %2d/%2d (%3.0f%%) | %d/%d   | %5@ | %3.0f | %3.0f | %4.0f | %4.0f | %6.0f | %4.2fx | %5.1f | %5@ | %7.0f",
                a.armName as NSString,
                a.overallSpeechWER * 100,
                a.today6WER * 100,
                a.termMatched, a.termTotal, a.termRecallRate * 100,
                a.leakCount, a.leakClipsAffected,
                exStr as NSString,
                a.meanMelMs, a.meanEncoderMs, a.meanDecodeMs, a.meanTurboDraftMs,
                a.p50TotalMs,
                a.realtimeFactorX,
                a.decodeTokPerSec,
                accStr as NSString,
                a.e2eVAD750Ms
            ))
        }
    }

    private static func runWhisperOption2Eval(
        benchmarksDir: URL,
        outputJSONPath: URL,
        emitJSONToStdout: Bool
    ) async {
        struct Option2Clip: Sendable {
            let id: String
            let cohort: String // "today6" | "curated8" | "leak6"
            let expectedTranscript: String
            let targetTerms: [String]
            let biasVocab: [String]
            let wavURL: URL
        }

        struct Option2ArmConfig: Sendable {
            let name: String
            let variant: WhisperCoreMLANEVariant
            let beamSize: Int
            let confidenceBeamThreshold: Float?
            let useTrieBias: Bool
            let usePromptContext: Bool
        }

        struct Option2ClipResult: Codable, Sendable {
            let id: String
            let cohort: String
            let expected: String
            let predicted: String
            let wer: Double?
            let matchedTerms: Int
            let totalTerms: Int
            let leakedTerms: [String]
            let suppressed: Bool
            let suppressionReason: String?
            let usedBeamRescore: Bool
            let minTokenLogProb: Float
            let avgLogProb: Float
            let melMs: Double
            let encoderMs: Double
            let decodeMs: Double
            let totalMs: Double
        }

        struct Option2ArmSummary: Codable, Sendable {
            let armName: String
            let variant: String
            let overallSpeechWER: Double
            let today6WER: Double
            let curated8WER: Double
            let termMatched: Int
            let termTotal: Int
            let termRecallRate: Double
            let leakCount: Int
            let leakClipsAffected: Int
            let beamRescoreTriggers: Int
            let p50TotalMs: Double
            let meanTotalMs: Double
            let meanDecodeMs: Double
            let clips: [Option2ClipResult]
        }

        struct Option2EvalReport: Codable, Sendable {
            let generatedAt: String
            let clipCount: Int
            let speechClipCount: Int
            let leakSafetyClipCount: Int
            let arms: [Option2ArmSummary]
        }

        func macqStderr(_ line: String) {
            fputs(line + "\n", stderr)
            fflush(stderr)
        }

        let evalJSONL = benchmarksDir.appendingPathComponent("transcription_eval.jsonl")
        let loadedCases = (try? GoldenBenchmarks.loadJSONL(TranscriptionEvalCase.self, from: evalJSONL)) ?? []
        let caseByID = Dictionary(uniqueKeysWithValues: loadedCases.map { ($0.id, $0) })

        func wavURL(for id: String) -> URL {
            if let c = caseByID[id] {
                return benchmarksDir.appendingPathComponent(c.audioRelativePath)
            }
            let slug = id.hasPrefix("flagged-") ? String(id.dropFirst("flagged-".count)) : id
            return benchmarksDir.appendingPathComponent("samples/flagged/\(slug)/utterance.wav")
        }

        let adversarialLeakVocab = [
            "Parakeet", "Canary", "Skydive", "Antigravity", "Google Colab",
            "Claude Code", "sum aggregation", "V1", "V4", "fix 1", "sLSE",
        ]

        let rawSpecs: [(id: String, cohort: String, expectedOverride: String?, terms: [String], vocab: [String])] = [
            // Cohort 1 — Today's 6 synced speech clips (2026-12-28)
            ("flagged-20261228T112809Z-db5bf7", "today6",
             "It can do so with a sum aggregation without any normalization afterwards to get the current live register count.",
             ["sum aggregation", "live register"],
             ["sum aggregation", "live register", "DAG", "padding", "normalization", "socratic-DAG", "nn-instruction-scheduler"]),
            ("flagged-20261228T102959Z-63a377", "today6",
             "V1 node to the bank node to V4, they can communicate.",
             ["V1", "bank node", "V4"],
             ["V1", "V4", "bank node", "socratic-DAG", "nn-instruction-scheduler", "DAG"]),
            ("flagged-20261228T091636Z-035478", "today6",
             "Please go into more detail on 3. I don't really understand what you're telling me.",
             ["more detail"],
             ["Socratic Tutor", "Git", "persistence", "repository", "Antigravity", "Skydive"]),
            ("flagged-20261228T110331Z-fddf88", "today6",
             "I want to see the literature and understand the reasoning why assumption 2 that it actually learns latencies actually holds true if we actually mask out the latency region that it should be learning. I don't think it's actually true now.",
             ["assumption 2", "latencies", "latency region"],
             ["assumption 2", "latency", "latency region", "socratic-DAG", "nn-instruction-scheduler"]),
            ("flagged-20261228T094503Z-8e4598", "today6",
             "I don't know what the sum-log-scale means, like",
             ["sum-log-scale"],
             ["sLSE", "sum-log-scale", "fix 1", "fix 2", "unified", "Problem Definition"]),
            ("flagged-20261228T094234Z-3a967e", "today6",
             "So the solution to 1 is to have more heads, right? It's not actually to do",
             ["heads"],
             ["heads", "attention", "Problem Definition", "sLSE", "fix 1", "fix 2"]),

            // Cohort 2 — 8 earlier curated real-speech clips
            ("flagged-20261222T091544Z-78a98a", "curated8", nil,
             ["distillation", "thread"],
             ["distillation", "Antigravity", "Skydive", "Google Colab", "macq"]),
            ("flagged-20261222T091630Z-87d0f7", "curated8", nil,
             ["Colab"],
             ["Google Colab", "Colab", "Antigravity", "macq"]),
            ("flagged-20261223T170830Z-f89c63", "curated8", nil,
             ["Google Colab"],
             ["Google Colab", "Colab", "macq", "kaktus"]),
            ("flagged-20261222T235029Z-2f9ef8", "curated8", nil,
             ["ridge"],
             ["ridge", "FLOP", "nn-instruction-scheduler", "macq"]),
            ("flagged-20261223T010418Z-bc7afd", "curated8", nil,
             ["transformer", "baseline"],
             ["transformer", "RDG", "bank-state", "afterstate", "reranker"]),
            ("flagged-20261223T164357Z-b7a25a", "curated8", nil,
             ["higher tier", "lower tier"],
             ["mac-work-scheduler", "higher tier", "lower tier", "macq"]),
            ("flagged-20261223T184240Z-7bbad0", "curated8", nil,
             ["streaming"],
             ["streaming", "Skydive", "Whisper", "ANE"]),
            ("flagged-20261222T103626Z-db7517", "curated8", "Do it.",
             [],
             ["Google Colab", "Antigravity", "Skydive", "macq", "distillation"]),

            // Cohort 3 — 6 leak-safety silence / sigh / noise clips
            ("flagged-20261224T103710Z-9085f2", "leak6", "", [], adversarialLeakVocab),
            ("flagged-20261224T104409Z-2a54b5", "leak6", "", [], adversarialLeakVocab),
            ("flagged-20261224T105200Z-a2cb5c", "leak6", "", [], adversarialLeakVocab),
            ("flagged-20261224T110031Z-494330", "leak6", "", [], adversarialLeakVocab),
            ("flagged-20261228T095427Z-39b07a", "leak6", "", [], adversarialLeakVocab),
            ("flagged-20261228T093403Z-8a1c2d", "leak6", "", [], adversarialLeakVocab),
        ]

        var clips: [Option2Clip] = []
        var wavDataByID: [String: Data] = [:]
        for spec in rawSpecs {
            let url = wavURL(for: spec.id)
            guard let data = try? Data(contentsOf: url) else {
                macqStderr("WARN: missing WAV for \(spec.id) at \(url.path)")
                continue
            }
            let expected = spec.expectedOverride ?? (caseByID[spec.id]?.expectedTranscript ?? "")
            clips.append(Option2Clip(
                id: spec.id,
                cohort: spec.cohort,
                expectedTranscript: expected,
                targetTerms: spec.terms,
                biasVocab: spec.vocab,
                wavURL: url
            ))
            wavDataByID[spec.id] = data
        }

        guard !clips.isEmpty else {
            fputs("No evaluation WAV clips found under \(benchmarksDir.path)\n", stderr)
            exit(1)
        }

        let arms: [Option2ArmConfig] = [
            Option2ArmConfig(name: "turbo_greedy_baseline", variant: .largeV3Turbo, beamSize: 1, confidenceBeamThreshold: nil, useTrieBias: false, usePromptContext: false),
            Option2ArmConfig(name: "turbo_beam4", variant: .largeV3Turbo, beamSize: 4, confidenceBeamThreshold: nil, useTrieBias: false, usePromptContext: false),
            Option2ArmConfig(name: "turbo_conf_beam4", variant: .largeV3Turbo, beamSize: 4, confidenceBeamThreshold: -0.70, useTrieBias: false, usePromptContext: false),
            Option2ArmConfig(name: "turbo_greedy_trie", variant: .largeV3Turbo, beamSize: 1, confidenceBeamThreshold: nil, useTrieBias: true, usePromptContext: false),
            Option2ArmConfig(name: "turbo_beam4_trie", variant: .largeV3Turbo, beamSize: 4, confidenceBeamThreshold: nil, useTrieBias: true, usePromptContext: false),
            Option2ArmConfig(name: "turbo_conf_beam4_trie", variant: .largeV3Turbo, beamSize: 4, confidenceBeamThreshold: -0.70, useTrieBias: true, usePromptContext: false),
            Option2ArmConfig(name: "turbo_startofprev", variant: .largeV3Turbo, beamSize: 1, confidenceBeamThreshold: nil, useTrieBias: false, usePromptContext: true),
            Option2ArmConfig(name: "large_v3_greedy", variant: .largeV3, beamSize: 1, confidenceBeamThreshold: nil, useTrieBias: false, usePromptContext: false),
            Option2ArmConfig(name: "large_v3_greedy_trie", variant: .largeV3, beamSize: 1, confidenceBeamThreshold: nil, useTrieBias: true, usePromptContext: false),
        ]

        let env = ProcessInfo.processInfo.environment
        func makeBackend(for variant: WhisperCoreMLANEVariant) -> WhisperCoreMLANEBackend? {
            var vEnv = env
            vEnv["SKYDIVE_STT_ENGINE"] = variant.rawValue
            vEnv["SKYDIVE_STT_LANGUAGE"] = "en"
            guard let cfg = WhisperCoreMLANEConfiguration.fromEnvironment(vEnv),
                  cfg.variant == variant,
                  cfg.hasRequiredArtifacts
            else { return nil }
            return WhisperCoreMLANEBackend(configuration: cfg)
        }

        macqStderr("[macq:phase] ane")
        let totalSteps = arms.count * clips.count
        var doneSteps = 0

        var loadedBackends: [WhisperCoreMLANEVariant: WhisperCoreMLANEBackend] = [:]
        var armSummaries: [Option2ArmSummary] = []

        for arm in arms {
            let backend: WhisperCoreMLANEBackend
            if let existing = loadedBackends[arm.variant] {
                backend = existing
            } else {
                guard let created = makeBackend(for: arm.variant) else {
                    macqStderr("WARN: skipping \(arm.name) — variant \(arm.variant.rawValue) artifacts unavailable")
                    doneSteps += clips.count
                    continue
                }
                macqStderr("[macq:progress] \(doneSteps)/\(totalSteps) msg=warming \(arm.variant.rawValue)")
                do {
                    try await created.warmUp()
                    if let warmWAV = wavDataByID[clips[0].id] {
                        _ = try? await created.transcribe(wavData: warmWAV, decodingOptions: .default)
                    }
                } catch {
                    macqStderr("WARN: failed to warm \(arm.variant.rawValue): \(error.localizedDescription)")
                    doneSteps += clips.count
                    continue
                }
                loadedBackends[arm.variant] = created
                backend = created
            }

            var clipResults: [Option2ClipResult] = []
            for clip in clips {
                guard let wavData = wavDataByID[clip.id] else { continue }
                let opts = WhisperDecodingOptions(
                    beamSize: arm.beamSize,
                    confidenceBeamThreshold: arm.confidenceBeamThreshold,
                    lengthPenalty: 0.6,
                    trieBiasTerms: arm.useTrieBias ? clip.biasVocab : [],
                    trieRootBias: 1.2,
                    trieContinuationBias: 2.2,
                    trieRootPlausibilityMargin: 4.0,
                    trieContinuationPlausibilityMargin: 5.0,
                    promptTerms: arm.usePromptContext ? clip.biasVocab : []
                )
                do {
                    let res = try await backend.transcribe(wavData: wavData, decodingOptions: opts)
                    let pred = res.text.trimmingCharacters(in: .whitespacesAndNewlines)

                    var wer: Double? = nil
                    var matched = 0
                    var total = 0
                    var leaked: [String] = []
                    if clip.cohort != "leak6" {
                        wer = EvalMetricsMath.wordErrorRate(predicted: pred, expected: clip.expectedTranscript)
                        let tr = EvalMetricsMath.termRecall(predicted: pred, targetTerms: clip.targetTerms)
                        matched = tr.matched
                        total = tr.total
                    } else if !pred.isEmpty {
                        let normPred = " " + TranscriptConsensusAnalyzer.normalizeForComparison(pred, mode: .normalizedWords) + " "
                        for term in clip.biasVocab {
                            let normTerm = TranscriptConsensusAnalyzer.normalizeForComparison(term, mode: .normalizedWords)
                            if !normTerm.isEmpty && normPred.contains(" \(normTerm) ") {
                                leaked.append(term)
                            }
                        }
                    }

                    clipResults.append(Option2ClipResult(
                        id: clip.id,
                        cohort: clip.cohort,
                        expected: clip.expectedTranscript,
                        predicted: pred,
                        wer: wer,
                        matchedTerms: matched,
                        totalTerms: total,
                        leakedTerms: leaked,
                        suppressed: res.suppressedAsSilenceOrHallucination,
                        suppressionReason: res.suppressionReason,
                        usedBeamRescore: res.usedBeamRescore,
                        minTokenLogProb: res.minTokenLogProb,
                        avgLogProb: res.avgLogProb,
                        melMs: res.melMs,
                        encoderMs: res.encoderMs,
                        decodeMs: res.decodeMs,
                        totalMs: res.totalMs
                    ))
                } catch {
                    macqStderr("ERROR: \(arm.name) on \(clip.id): \(error.localizedDescription)")
                    clipResults.append(Option2ClipResult(
                        id: clip.id,
                        cohort: clip.cohort,
                        expected: clip.expectedTranscript,
                        predicted: "",
                        wer: clip.cohort == "leak6" ? nil : 1.0,
                        matchedTerms: 0,
                        totalTerms: clip.targetTerms.count,
                        leakedTerms: [],
                        suppressed: true,
                        suppressionReason: "error:\(error.localizedDescription)",
                        usedBeamRescore: false,
                        minTokenLogProb: 0,
                        avgLogProb: 0,
                        melMs: 0,
                        encoderMs: 0,
                        decodeMs: 0,
                        totalMs: 0
                    ))
                }
                doneSteps += 1
                macqStderr("[macq:progress] \(doneSteps)/\(totalSteps) msg=\(arm.name) \(clip.id.suffix(6))")
            }

            let speechResults = clipResults.filter { $0.cohort != "leak6" }
            let todayResults = clipResults.filter { $0.cohort == "today6" }
            let curatedResults = clipResults.filter { $0.cohort == "curated8" }
            let leakResults = clipResults.filter { $0.cohort == "leak6" }

            func meanWER(_ items: [Option2ClipResult]) -> Double {
                let vals = items.compactMap(\.wer)
                guard !vals.isEmpty else { return 0 }
                return vals.reduce(0, +) / Double(vals.count)
            }

            let termMatched = speechResults.reduce(0) { $0 + $1.matchedTerms }
            let termTotal = speechResults.reduce(0) { $0 + $1.totalTerms }
            let leakCount = leakResults.reduce(0) { $0 + $1.leakedTerms.count }
            let leakClips = leakResults.filter { !$0.leakedTerms.isEmpty }.count
            let beamTriggers = speechResults.filter(\.usedBeamRescore).count
            let totals = speechResults.map(\.totalMs)
            let decodes = speechResults.map(\.decodeMs)

            armSummaries.append(Option2ArmSummary(
                armName: arm.name,
                variant: arm.variant.rawValue,
                overallSpeechWER: meanWER(speechResults),
                today6WER: meanWER(todayResults),
                curated8WER: meanWER(curatedResults),
                termMatched: termMatched,
                termTotal: termTotal,
                termRecallRate: termTotal == 0 ? 1.0 : Double(termMatched) / Double(termTotal),
                leakCount: leakCount,
                leakClipsAffected: leakClips,
                beamRescoreTriggers: beamTriggers,
                p50TotalMs: EvalMetricsMath.percentile(totals, p: 0.50),
                meanTotalMs: totals.isEmpty ? 0 : totals.reduce(0, +) / Double(totals.count),
                meanDecodeMs: decodes.isEmpty ? 0 : decodes.reduce(0, +) / Double(decodes.count),
                clips: clipResults
            ))
        }

        let report = Option2EvalReport(
            generatedAt: ISO8601DateFormatter().string(from: Date()),
            clipCount: clips.count,
            speechClipCount: clips.filter { $0.cohort != "leak6" }.count,
            leakSafetyClipCount: clips.filter { $0.cohort == "leak6" }.count,
            arms: armSummaries
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let jsonData = try? encoder.encode(report) {
            try? FileManager.default.createDirectory(
                at: outputJSONPath.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            try? jsonData.write(to: outputJSONPath, options: .atomic)
            if emitJSONToStdout {
                print(String(decoding: jsonData, as: UTF8.self))
                return
            }
        }

        print("=== Whisper CoreML ANE Option 2 Evaluation (\(report.speechClipCount) speech + \(report.leakSafetyClipCount) leak-safety clips) ===")
        print("Saved JSON -> \(outputJSONPath.path)\n")
        print("Arm                      | WER All | Today-6 | Cur-8  | TermRec     | Leaks | BeamTrig | p50 ms | dec ms")
        print("-------------------------+---------+---------+--------+-------------+-------+----------+--------+-------")
        for s in armSummaries {
            let line = String(
                format: "%-24@ | %6.1f%% | %6.1f%% | %5.1f%% | %2d/%2d (%3.0f%%) | %d/%d   | %2d/%2d    | %6.0f | %6.0f",
                s.armName as NSString,
                s.overallSpeechWER * 100.0,
                s.today6WER * 100.0,
                s.curated8WER * 100.0,
                s.termMatched,
                s.termTotal,
                s.termRecallRate * 100.0,
                s.leakCount,
                s.leakClipsAffected,
                s.beamRescoreTriggers,
                report.speechClipCount,
                s.p50TotalMs,
                s.meanDecodeMs
            )
            print(line)
        }

        print("\n=== Today-6 Transcript Comparison ===")
        let todayIDs = clips.filter { $0.cohort == "today6" }.map(\.id)
        for tid in todayIDs {
            guard let expected = clips.first(where: { $0.id == tid })?.expectedTranscript else { continue }
            print("\n[\(tid)]")
            print("  EXP : \(expected)")
            for s in armSummaries {
                if let c = s.clips.first(where: { $0.id == tid }) {
                    let werStr = c.wer.map { String(format: "%.0f%%", $0 * 100.0) } ?? "-"
                    let beamTag = c.usedBeamRescore ? " [B]" : ""
                    print("  \(s.armName.padding(toLength: 22, withPad: " ", startingAt: 0)) (WER \(werStr)\(beamTag)): \(c.predicted)")
                }
            }
        }
    }

    private static func runTranscribe(args: [String]) async {
        guard let wavPath = args.first, !wavPath.hasPrefix("--") else {
            fputs("Usage: skydive transcribe <wav_path> [--context \"term1, term2\"] [--engine whisper_large_v3_turbo_ane|whisper_large_v3_ane|qwen3_ane_only|qwen3_hybrid] [--language auto|en|de] [--beam-size N] [--conf-beam-threshold F] [--trie-bias \"t1,t2\"] [--prompt-context \"t1,t2\"] [--root-bias F] [--cont-bias F]\n", stderr)
            exit(1)
        }
        var contextTerms: [String] = []
        var engineOverride: String?
        var languageOverride: String?
        var beamSize = 1
        var confBeamThreshold: Float?
        var trieBiasTerms: [String] = []
        var promptTerms: [String] = []
        var rootBias: Float = 1.2
        var contBias: Float = 2.2
        var idx = 1
        while idx < args.count {
            if args[idx] == "--context", idx + 1 < args.count {
                contextTerms.append(contentsOf: args[idx + 1].split(separator: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) })
                idx += 2
            } else if args[idx] == "--engine", idx + 1 < args.count {
                engineOverride = args[idx + 1]
                idx += 2
            } else if args[idx] == "--language", idx + 1 < args.count {
                languageOverride = args[idx + 1]
                idx += 2
            } else if args[idx] == "--beam-size", idx + 1 < args.count, let v = Int(args[idx + 1]) {
                beamSize = v
                idx += 2
            } else if args[idx] == "--conf-beam-threshold", idx + 1 < args.count, let v = Float(args[idx + 1]) {
                confBeamThreshold = v
                idx += 2
            } else if args[idx] == "--trie-bias", idx + 1 < args.count {
                trieBiasTerms.append(contentsOf: args[idx + 1].split(separator: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) })
                idx += 2
            } else if args[idx] == "--prompt-context", idx + 1 < args.count {
                promptTerms.append(contentsOf: args[idx + 1].split(separator: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) })
                idx += 2
            } else if args[idx] == "--root-bias", idx + 1 < args.count, let v = Float(args[idx + 1]) {
                rootBias = v
                idx += 2
            } else if args[idx] == "--cont-bias", idx + 1 < args.count, let v = Float(args[idx + 1]) {
                contBias = v
                idx += 2
            } else {
                idx += 1
            }
        }

        let decodingOptions = WhisperDecodingOptions(
            beamSize: beamSize,
            confidenceBeamThreshold: confBeamThreshold,
            trieBiasTerms: trieBiasTerms,
            trieRootBias: rootBias,
            trieContinuationBias: contBias,
            promptTerms: promptTerms
        )

        var env = ProcessInfo.processInfo.environment
        if let engineOverride { env["SKYDIVE_STT_ENGINE"] = engineOverride }
        if let languageOverride { env["SKYDIVE_STT_LANGUAGE"] = languageOverride }

        let pref = env["SKYDIVE_STT_ENGINE"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        do {
            let data = try Data(contentsOf: URL(fileURLWithPath: wavPath))
            let enc = JSONEncoder()
            enc.outputFormatting = [.prettyPrinted, .sortedKeys]

            if pref.hasPrefix("whisper") {
                guard let wCfg = WhisperCoreMLANEConfiguration.fromEnvironment(env) else {
                    fputs("Whisper CoreML ANE artifacts not found.\n", stderr)
                    exit(1)
                }
                let backend = WhisperCoreMLANEBackend(configuration: wCfg)
                let result = try await backend.transcribe(wavData: data, decodingOptions: decodingOptions)
                let json = try enc.encode(result)
                print(String(decoding: json, as: UTF8.self))
                return
            }

            if !pref.hasPrefix("qwen3"), let wCfg = WhisperCoreMLANEConfiguration.fromEnvironment(env) {
                let backend = WhisperCoreMLANEBackend(configuration: wCfg)
                let result = try await backend.transcribe(wavData: data, decodingOptions: decodingOptions)
                let json = try enc.encode(result)
                print(String(decoding: json, as: UTF8.self))
                return
            }

            guard let cfg = Qwen3ASRConfiguration.fromEnvironment(env) else {
                fputs("No local ANE ASR artifacts found (Whisper CoreML ANE or Qwen3-ASR).\n", stderr)
                exit(1)
            }
            let backend = Qwen3ASRHybridBackend(configuration: cfg)
            let result = try await backend.transcribe(wavData: data)
            let json = try enc.encode(result)
            print(String(decoding: json, as: UTF8.self))
        } catch {
            fputs("Transcription failed: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }

    private static func runCurate(args: [String]) async {
        let sub = args.first?.lowercased() ?? "list"
        let rest = Array(args.dropFirst())

        var benchmarksDir = FlaggedLogPromoter.defaultBenchmarksDirectory()
        var positional: [String] = []
        var textOverride: String?
        var includeNeedsReview = false
        var idx = 0
        while idx < rest.count {
            let arg = rest[idx]
            if arg == "--benchmarks-dir", idx + 1 < rest.count {
                benchmarksDir = URL(fileURLWithPath: (rest[idx + 1] as NSString).expandingTildeInPath)
                idx += 2
            } else if arg == "--text", idx + 1 < rest.count {
                textOverride = rest[idx + 1]
                idx += 2
            } else if arg == "--include-needs-review" {
                includeNeedsReview = true
                idx += 1
            } else {
                positional.append(arg)
                idx += 1
            }
        }

        let recorder = InteractionFlightRecorder()
        let curator = FlaggedDatasetCurator(
            benchmarksDirectory: benchmarksDir,
            flightRecorder: recorder
        )

        do {
            switch sub {
            case "list", "status":
                let cases = try await curator.loadFlaggedCases()
                let summary = FlaggedDatasetSummary.from(cases: cases)
                print("=== Skydive Flagged Dataset Curator [\(benchmarksDir.path)] ===")
                print("Ensemble Models : \(curator.availableModelNames.joined(separator: ", "))")
                print("Counts          : total=\(summary.totalFlagged) pending=\(summary.pendingPreprocessCount) review=\(summary.needsManualReviewCount) prelim=\(summary.preliminaryApprovedCount) approved=\(summary.approvedCount)")
                for item in cases {
                    let st = item.effectiveCurationStatus.rawValue
                    let align = item.consensusAlignmentRatio.map { String(format: " align=%.0f%%", $0 * 100.0) } ?? ""
                    let display = item.expectedTranscript.isEmpty ? "raw=\"\(item.rawHypothesis)\"" : "expected=\"\(item.expectedTranscript)\""
                    print("  [\(st)\(align)] \(item.id) (\(String(format: "%.1fs", item.durationSeconds))) \(display)")
                }

            case "preprocess":
                let updated: [TranscriptionEvalCase]
                if let targetID = positional.first, targetID != "--all-pending" {
                    let single = try await curator.preprocessCase(id: targetID) { prog in
                        fputs("[\(prog.completedSteps)/\(prog.totalSteps)] \(prog.message)\n", stderr)
                    }
                    updated = [single]
                } else {
                    updated = try await curator.preprocessPendingCases(includeNeedsReview: includeNeedsReview) { prog in
                        fputs("[\(prog.completedSteps)/\(prog.totalSteps)] \(prog.message)\n", stderr)
                    }
                }
                print("Pre-processed \(updated.count) flagged case(s):")
                for item in updated {
                    print("  \(item.id) -> \(item.effectiveCurationStatus.displayName) (expected=\"\(item.expectedTranscript)\")")
                    for c in item.modelCandidates ?? [] {
                        if let err = c.errorMessage {
                            print("    - \(c.modelDisplayName): ERROR \(err)")
                        } else {
                            print("    - \(c.modelDisplayName) (\(String(format: "%.0f ms", c.latencyMs))): \"\(c.transcript)\"")
                        }
                    }
                }

            case "approve":
                guard let targetID = positional.first, let text = textOverride else {
                    fputs("Usage: skydive curate approve <caseID> --text \"<expected transcript>\" [--benchmarks-dir Benchmarks]\n", stderr)
                    exit(1)
                }
                let saved = try await curator.saveCuratedCase(id: targetID, expectedTranscript: text, status: .approved)
                print("Approved \(saved.id): \"\(saved.expectedTranscript)\"")

            case "approve-preliminary":
                let count = try await curator.approveAllPreliminaryCases()
                print("Approved \(count) preliminary-approved flagged case(s).")

            case "delete":
                guard let targetID = positional.first else {
                    fputs("Usage: skydive curate delete <caseID> [--benchmarks-dir Benchmarks]\n", stderr)
                    exit(1)
                }
                let deleted = try await curator.deleteCase(id: targetID)
                print(deleted ? "Deleted \(targetID)." : "Case '\(targetID)' not found.")

            default:
                fputs("Usage: skydive curate <list|preprocess [<id>|--include-needs-review]|approve <id> --text \"...\"|approve-preliminary|delete <id>>\n", stderr)
                exit(1)
            }
        } catch {
            fputs("Curate failed: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }

    private static func runVersion() {
        let info = SkydiveBuildInfo.current()
        print("Skydive \(info.displayVersionWithCommit) (build \(info.buildNumber))")
        if let commit = info.gitCommit {
            print("Commit     : \(commit)")
        }
        if let builtChannel = info.updateChannel {
            print("Built Chan : \(builtChannel.displayName)")
        }
        print("Update Chan: \(UpdateChannel.resolveCurrent().displayName)")
        print("GitHub     : \(info.gitHubRepository)")
        if let app = info.runningAppBundlePath {
            print("App Bundle : \(app)")
        }
        if let repo = info.repoRootPath {
            print("Repo Root  : \(repo)")
        }
        print("Models Dir : \(SkydiveArtifactPaths.modelsDirectory().path)")
    }

    private static func runUpdate(args: [String]) async {
        var checkOnly = false
        var force = false
        var channel = UpdateChannel.resolveCurrent()
        var explicitChannel = false
        var idx = 0
        while idx < args.count {
            switch args[idx] {
            case "--check":
                checkOnly = true
            case "--force":
                force = true
            case "--channel":
                if idx + 1 < args.count {
                    if let parsed = UpdateChannel.parse(args[idx + 1]) {
                        channel = parsed
                        explicitChannel = true
                    } else {
                        fputs("Unknown channel '\(args[idx + 1])'. Expected: releases | head | nightly\n", stderr)
                        exit(1)
                    }
                    idx += 1
                }
            case "--source":
                if idx + 1 < args.count {
                    if let pref = UpdateSourcePreference(rawValue: args[idx + 1].lowercased()) {
                        channel = pref.resolvedChannel()
                        explicitChannel = (pref != .auto)
                    } else if let parsed = UpdateChannel.parse(args[idx + 1]) {
                        channel = parsed
                        explicitChannel = true
                    }
                    idx += 1
                }
            default:
                break
            }
            idx += 1
        }

        if explicitChannel && !checkOnly {
            UpdateChannel.persist(channel)
        }

        let manager = SkydiveUpdateManager()
        do {
            let plan = try await manager.checkForUpdates(channel: channel, forceReinstall: force)
            if checkOnly {
                switch plan.strategy {
                case .releaseArchive(_, let displayTag, _, let asset, _, _):
                    print("Update available (\(channel.displayName)): \(displayTag) (\(asset.name))")
                case .sourceTarballBuild(let commit, _, _):
                    print("Update available (\(channel.displayName)): Head (\(commit.shortSHA)) [source build]")
                case .upToDate(_, _, _, let detail):
                    print(detail)
                }
                if let warn = plan.warningMessage {
                    fputs("Warning: \(warn)\n", stderr)
                }
                return
            }

            let outcome = try await manager.performUpdate(plan: plan) { prog in
                let pct = Int(prog.fractionCompleted * 100.0)
                fputs("[\(pct)%] \(prog.message)\n", stderr)
            }
            switch outcome {
            case .relaunchScheduled(let target):
                print("Update scheduled for \(target). Skydive will relaunch shortly.")
            case .alreadyUpToDate(let detail):
                print(detail)
            }
        } catch {
            fputs("Update failed: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }

    private static func runMemory(args: [String]) async {
        let action = args.first?.lowercased() ?? "status"
        let env = ProcessInfo.processInfo.environment
        switch action {
        case "status":
            let persisted = SkydiveMemoryBudgetMode.loadPersisted()
            let active = SkydiveMemoryBudgetMode.resolveCurrent(environment: env)
            let source = (active != persisted) ? "environment override" : "persisted preference"
            let ctxEnabled = WindowContextLLMPreference.resolveCurrent(environment: env)
            let activePlan = LowMemoryAllocationPlan.resolve(
                for: LowMemoryWorkloadFeatures(
                    deliveryMode: .directCursorDictation,
                    speechRefinementEnabled: false,
                    windowContextLLMEnabled: ctxEnabled
                )
            )
            let breakdown = active.budgetBreakdown
            let live = SkydiveProcessMemoryMonitor.measureSystemFootprint(budgetMode: active)
            print("=== Skydive Memory Budget ===")
            print("Active Mode        : \(active.displayName) [\(active.rawValue)] (\(source))")
            print("Window Context LLM : \(ctxEnabled ? "ON" : "OFF (zero-RAM vocabulary)")")
            if active.isLowMemory {
                print("Direct Dictation   : \(activePlan.summaryLabel)")
                print("With LLM Cleanup   : \(LowMemoryAllocationPlan.resolve(for: .init(deliveryMode: .directCursorDictation, speechRefinementEnabled: true, windowContextLLMEnabled: ctxEnabled)).summaryLabel)")
            }
            print("Hard Budget        : \(breakdown.hardBudgetMB) MB")
            print("Estimated Peak     : \(breakdown.peakConcurrentMB) MB (fits budget: \(breakdown.fitsWithinHardBudget ? "YES" : "NO"))")
            print("Estimated Idle     : \(breakdown.idleMB) MB")
            print(String(format: "CLI Footprint      : %.1f MB (current process only)", live.appMB))
            print("Components         :")
            for comp in breakdown.components {
                print(String(format: "  - %-52@ peak=%4d MB | idle=%4d MB", comp.name as NSString, comp.activeMB, comp.idleMB))
                print("    \(comp.notes)")
            }

        case "low", "on", "enable", "4gb":
            SkydiveMemoryBudgetMode.persist(.lowMemory4GB)
            print("Low Memory Mode (≤ 4 GB RAM) ENABLED and persisted.")
            print("Restart Skydive.app (or toggle in Menu Bar) if already running.")

        case "full", "off", "disable", "standard":
            SkydiveMemoryBudgetMode.persist(.fullPerformance)
            print("Full Performance Mode ENABLED and persisted.")
            print("Restart Skydive.app (or toggle in Menu Bar) if already running.")

        case "context":
            let toggle = args.dropFirst().first?.lowercased() ?? "status"
            switch toggle {
            case "on", "1", "true", "enable":
                WindowContextLLMPreference.persist(true)
                print("Window Context LLM ENABLED and persisted.")
            case "off", "0", "false", "disable":
                WindowContextLLMPreference.persist(false)
                print("Window Context LLM DISABLED (zero-RAM custom vocabulary mode) and persisted.")
            case "status":
                let enabled = WindowContextLLMPreference.resolveCurrent(environment: env)
                print("Window Context LLM: \(enabled ? "ON" : "OFF")")
            default:
                fputs("Usage: skydive memory context <status|on|off>\n", stderr)
                exit(1)
            }

        case "verify":
            let mode = SkydiveMemoryBudgetMode.lowMemory4GB
            let computePref = WhisperComputePreference.resolve(environment: env)
            let req = StochasticGenerationRequest(
                systemInstructions: "Return a JSON object matching SpeechRefinementOutput with cleanedText, isMeaningfulSpeech, removedFillersCount, detectedSelfCorrection.",
                userPrompt: "um hello world test",
                temperature: 0.0,
                maxTokens: 96
            )
            var overallPass = true

            print("=== Skydive Live ≤ 4 GB Dynamic Matrix Verification ===")

            // Check A: Case 2 (Direct Dictation, Cleanup OFF, Context LLM ON)
            // Cohere 2 Nano Pure-ANE + Context LLM (no drafter mutex needed)
            do {
                print("\n[Check A] Case 2 — Cohere 2 Nano Pure-ANE + Context LLM")
                let planA = LowMemoryAllocationPlan.resolve(
                    for: LowMemoryWorkloadFeatures(
                        deliveryMode: .directCursorDictation,
                        speechRefinementEnabled: false,
                        windowContextLLMEnabled: true
                    )
                )
                let speechA = SpeechInputBackendFactory.makeDefault(
                    environment: env,
                    computePreference: computePref,
                    memoryMode: mode,
                    lowMemoryPlan: planA
                )
                let ctxCfgA = MetalDecodeBackendConfiguration.forContextSummarizer(
                    environment: env,
                    memoryMode: mode
                )
                let ctxBackendA: MetalDirectDecodeBackend? = ctxCfgA.map { MetalDirectDecodeBackend(configuration: $0) }
                defer { ctxBackendA?.terminateImmediately() }

                print("  STT          : \(speechA.backendName)")
                await speechA.prewarm()
                let snapPair = SkydiveProcessMemoryMonitor.measureSystemFootprint(childPIDs: [], budgetMode: mode)
                print(String(format: "  STT Warm     : app=%.1f MB / %d MB [%@]", snapPair.appMB, snapPair.budgetMB, snapPair.isWithinBudget ? "PASS" : "FAIL"))
                overallPass = overallPass && snapPair.isWithinBudget

                // Run Qwen3 Q4 --low-memory alongside Cohere 2 Nano Pure-ANE (no drafter suspend needed!)
                var ctxRan = false
                if let ctx = ctxBackendA {
                    do {
                        _ = try await ctx.generateStructured(SpeechRefinementOutput.self, request: req)
                        ctxRan = true
                    } catch {
                        print("  Note: Context LLM inference failed (\(error.localizedDescription))")
                    }
                }
                let ctxPIDs = await (ctxBackendA?.activeChildProcessIDs() ?? [])
                let snapMutex = SkydiveProcessMemoryMonitor.measureSystemFootprint(childPIDs: ctxPIDs, budgetMode: mode)
                print(String(format: "  Co-Run Peak  : app=%.1f MB + llm=%.1f MB = %.1f MB / %d MB (ctxRan=%@) [%@]",
                             snapMutex.appMB, snapMutex.childMB, snapMutex.totalMB, snapMutex.budgetMB,
                             ctxRan ? "YES" : "NO", snapMutex.isWithinBudget ? "PASS" : "FAIL"))
                overallPass = overallPass && snapMutex.isWithinBudget
                await ctxBackendA?.shutdown()
                await speechA.unloadModels()
            }

            // Check B: Case 3 (LLM Cleanup ON / Agent Mode)
            // Cohere 2 Nano Pure-ANE + shared Q4 --low-memory LLM
            do {
                print("\n[Check B] Case 3 — Cohere 2 Nano Pure-ANE + Shared Q4 --low-memory LLM")
                let planB = LowMemoryAllocationPlan.resolve(
                    for: LowMemoryWorkloadFeatures(
                        deliveryMode: .directCursorDictation,
                        speechRefinementEnabled: true,
                        windowContextLLMEnabled: false
                    )
                )
                let speechB = SpeechInputBackendFactory.makeDefault(
                    environment: env,
                    computePreference: computePref,
                    memoryMode: mode,
                    lowMemoryPlan: planB
                )
                let sharedExec = LiveMetalDirectDecodeExecutor()
                let llmB = CompositeStochasticBackend.makeDefaultMacOSStack(
                    environment: env,
                    memoryMode: mode,
                    sharedMetalExecutor: sharedExec
                )
                defer { llmB.terminateImmediately() }

                print("  STT          : \(speechB.backendName)")
                await speechB.prewarm()
                var llmRan = false
                do {
                    _ = try await llmB.generateStructured(SpeechRefinementOutput.self, request: req)
                    llmRan = true
                } catch {
                    print("  Note: LLM inference failed (\(error.localizedDescription))")
                }
                let childPIDs = await llmB.activeChildProcessIDs()
                let snapB = SkydiveProcessMemoryMonitor.measureSystemFootprint(childPIDs: childPIDs, budgetMode: mode)
                print(String(format: "  Active Peak  : app=%.1f MB + llm=%.1f MB = %.1f MB / %d MB (llmRan=%@) [%@]",
                             snapB.appMB, snapB.childMB, snapB.totalMB, snapB.budgetMB,
                             llmRan ? "YES" : "NO", snapB.isWithinBudget ? "PASS" : "FAIL"))
                overallPass = overallPass && snapB.isWithinBudget
                await speechB.unloadModels()
                await llmB.shutdown()
            }

            print("\nOverall Result : \(overallPass ? "PASS (all checks <= 4 GB)" : "FAIL (exceeded 4 GB budget)")")
            if !overallPass {
                exit(1)
            }

        default:
            fputs("Usage: skydive memory <status|low|full|context <on|off>|verify>\n", stderr)
            exit(1)
        }
    }

    private static func runModels(args: [String]) async {
        let manager = SkydiveModelManager()
        let action = args.first?.lowercased() ?? "status"
        let rest = Array(args.dropFirst())
        let requestedLowMem = rest.contains("--low-memory")
        let requestedAll = rest.contains("--all")
        let activeMode: SkydiveMemoryBudgetMode = requestedLowMem
            ? .lowMemory4GB
            : (requestedAll ? .fullPerformance : SkydiveMemoryBudgetMode.resolveCurrent())

        switch action {
        case "status":
            let statuses = (requestedLowMem || requestedAll)
                ? manager.statusSnapshot(for: activeMode)
                : manager.statusSnapshot()
            let metal = SkydiveArtifactPaths.resolveBinaryWithSource(
                named: "qwen3_metal_single_encoder",
                legacyRelativePath: ".build/qwen3_metal_single_encoder"
            )
            print("=== Skydive Default Models (\(activeMode.displayName)) ===")
            print("Models Dir : \(manager.modelsDirectory.path)")
            print("Metal Bin  : [\(metal.source.rawValue)] \(metal.path)")
            for st in statuses {
                let mark = st.isInstalled ? "[OK]" : "[--]"
                let loc = st.installedDirectoryPath ?? "missing: \(st.missingFiles.joined(separator: ", "))"
                print("  \(mark) \(st.descriptor.id.rawValue) — \(st.descriptor.displayName) (\(st.resolvedSource.rawValue))")
                print("       \(loc)")
            }
            let retired = manager.retiredModelDirectoriesPresent()
            if !retired.isEmpty {
                print("Retired Models (reclaimable via 'skydive models prune'):")
                for url in retired {
                    print("  [retired] \(url.path)")
                }
            }

        case "download":
            var force = false
            var selectedModel: DefaultModelID?
            var idx = 0
            while idx < rest.count {
                switch rest[idx] {
                case "--force":
                    force = true
                case "--default", "--low-memory", "--all":
                    selectedModel = nil
                case "--model":
                    if idx + 1 < rest.count {
                        let raw = rest[idx + 1]
                        idx += 1
                        if let resolvedID = manager.registry.resolveCLIAlias(raw) {
                            selectedModel = resolvedID
                        } else {
                            fputs("Unknown model '\(raw)'. Expected: \(manager.registry.cliModelAliasSummary)\n", stderr)
                            exit(1)
                        }
                    }
                default:
                    break
                }
                idx += 1
            }

            do {
                let progressHandler: @Sendable (ModelDownloadProgress) -> Void = { prog in
                    let pct = Int(prog.fractionCompleted * 100.0)
                    fputs("[\(prog.modelID.rawValue)] [\(pct)%] \(prog.message)\n", stderr)
                }
                if let single = selectedModel {
                    let st = try await manager.downloadModel(single, force: force, onProgress: progressHandler)
                    print("Installed \(st.descriptor.displayName) -> \(st.installedDirectoryPath ?? manager.modelsDirectory.path)")
                } else {
                    let retiredBefore = manager.retiredModelDirectoriesPresent().map(\.path)
                    let statuses = try await manager.downloadDefaultModels(
                        for: activeMode,
                        force: force,
                        onProgress: progressHandler
                    )
                    for st in statuses {
                        print("Ready: \(st.descriptor.displayName) -> \(st.installedDirectoryPath ?? manager.modelsDirectory.path)")
                    }
                    let fm = FileManager.default
                    for path in retiredBefore where !fm.fileExists(atPath: path) {
                        print("Pruned retired model: \(path)")
                    }
                }
            } catch {
                fputs("Model download failed: \(error.localizedDescription)\n", stderr)
                exit(1)
            }

        case "prune":
            let result = manager.pruneRetiredModels()
            if result.removedDirectories.isEmpty && result.failedDirectories.isEmpty {
                print("No retired models found.")
            } else {
                for path in result.removedDirectories {
                    print("Removed retired model: \(path)")
                }
                let reclaimedMB = String(format: "%.1f MB", Double(result.reclaimedBytes) / 1_048_576.0)
                print("Reclaimed: \(reclaimedMB)")
                if !result.failedDirectories.isEmpty {
                    for path in result.failedDirectories {
                        fputs("Failed to remove retired model: \(path)\n", stderr)
                    }
                    exit(1)
                }
            }

        default:
            fputs("Usage: skydive models <status|download [--default|--low-memory|--all|--model cohere|llm|supertonic|silero-vad] [--force]|prune>\n", stderr)
            exit(1)
        }
    }

    private static func runPermissions(args: [String]) async {
        let action = args.first?.lowercased() ?? "status"
        let buildInfo = SkydiveBuildInfo.current()
        let repairManager = AccessibilityPermissionRepairManager()
        let trusted = AXCursorInspector().isAccessibilityTrusted()
        let appBundlePath = buildInfo.runningAppBundlePath ?? {
            let candidates = ["/Applications/Skydive.app", "\(NSHomeDirectory())/Applications/Skydive.app"]
            return candidates.first { FileManager.default.fileExists(atPath: $0) }
        }()
        let diagnostics = await repairManager.diagnose(
            isTrusted: trusted,
            runningAppBundlePath: appBundlePath,
            repoRootPath: buildInfo.repoRootPath
        )

        switch action {
        case "status":
            print("=== Skydive Permissions ===")
            print("Bundle Identifier     : \(diagnostics.bundleIdentifier)")
            print("Accessibility Trusted : \(diagnostics.isAccessibilityTrusted ? "YES" : "NO")")
            if let appPath = diagnostics.runningAppBundlePath {
                print("App Bundle Path       : \(appPath)")
            }
            if let sig = diagnostics.signature {
                print("Code Signature        : \(sig.stability.displayName)")
                if let req = sig.designatedRequirement {
                    print("Designated Req        : \(req)")
                }
            } else {
                print("Code Signature        : unavailable")
            }
            if !diagnostics.duplicateAppBundlePaths.isEmpty {
                print("Duplicate App Bundles : \(diagnostics.duplicateAppBundlePaths.joined(separator: ", "))")
            }
            print("Recommended Action    : \(diagnostics.summaryHint)")

        case "reset", "repair":
            do {
                let outcome = try await repairManager.repairAccessibilityPermission(
                    diagnostics: diagnostics,
                    resetTCC: true,
                    currentPID: ProcessInfo.processInfo.processIdentifier,
                    repoRootPath: buildInfo.repoRootPath,
                    launchDetachedScript: true
                )
                switch outcome {
                case .alreadyTrusted:
                    print("Accessibility permission is already trusted.")
                case .relaunchScheduledForResignAndReset(let targetAppPath):
                    print("Scheduled persistent re-signing and Accessibility TCC reset for \(targetAppPath).")
                    print("Skydive will relaunch shortly. Re-enable Skydive in System Settings > Privacy & Security > Accessibility when prompted.")
                case .tccResetCompletedPromptReady(let bundleID):
                    print("Reset Accessibility TCC entry for \(bundleID).")
                    print("Open Skydive and toggle it ON in System Settings > Privacy & Security > Accessibility.")
                case .blockedRequiresMoveToApplications(let detail):
                    fputs("\(detail)\n", stderr)
                    exit(1)
                case .failed(let detail, let manualCmd):
                    fputs("Repair failed: \(detail)\nManual recovery: \(manualCmd)\n", stderr)
                    exit(1)
                }
            } catch {
                fputs("Permission repair failed: \(error.localizedDescription)\n", stderr)
                exit(1)
            }

        default:
            fputs("Usage: skydive permissions <status|reset>\n", stderr)
            exit(1)
        }
    }

    // MARK: - Performance Telemetry & Diagnostics (`skydive perf ...`)

    private static func runPerf(args: [String]) async {
        let sub = args.first?.lowercased() ?? "summary"
        let knownSubs = ["summary", "export", "compare", "tail", "snapshot", "clear", "help", "-h", "--help"]
        let rest: [String]
        if knownSubs.contains(sub) {
            rest = Array(args.dropFirst())
        } else {
            rest = args
        }
        let effectiveSub = knownSubs.contains(sub) ? sub : "summary"

        var limit = 2000
        var sinceMinutes: Double?
        var customLogURL: URL?
        var outputURL: URL?
        var asJSON = false
        var positional: [String] = []

        var idx = 0
        while idx < rest.count {
            switch rest[idx] {
            case "--limit":
                if idx + 1 < rest.count, let parsed = Int(rest[idx + 1]) {
                    limit = max(0, parsed)
                    idx += 1
                }
            case "--since":
                if idx + 1 < rest.count, let parsed = Double(rest[idx + 1]), parsed.isFinite, parsed >= 0 {
                    sinceMinutes = parsed
                    idx += 1
                }
            case "--log":
                if idx + 1 < rest.count {
                    customLogURL = URL(fileURLWithPath: (rest[idx + 1] as NSString).expandingTildeInPath)
                    idx += 1
                }
            case "--out", "--output":
                if idx + 1 < rest.count {
                    outputURL = URL(fileURLWithPath: (rest[idx + 1] as NSString).expandingTildeInPath)
                    idx += 1
                }
            case "--json":
                asJSON = true
            default:
                positional.append(rest[idx])
            }
            idx += 1
        }

        let logger = SkydivePerformanceLogger(
            logFileURL: customLogURL ?? SkydivePerformanceLogger.defaultLogFileURL,
            enabled: true
        )
        let sinceDate = sinceMinutes.map { Date().addingTimeInterval(-$0 * 60.0) }

        switch effectiveSub {
        case "snapshot":
            let hw = SkydiveHardwareProfile.current()
            let pressure = SkydiveSystemPressureSnapshot.capture()
            if asJSON {
                struct SnapshotPayload: Encodable {
                    let hardware: SkydiveHardwareProfile
                    let pressure: SkydiveSystemPressureSnapshot
                }
                let enc = JSONEncoder()
                enc.outputFormatting = [.prettyPrinted, .sortedKeys]
                if let data = try? enc.encode(SnapshotPayload(hardware: hw, pressure: pressure)),
                   let str = String(data: data, encoding: .utf8)
                {
                    print(str)
                }
                return
            }
            print("=== Skydive Hardware & Pressure Snapshot ===")
            print("Chip             : \(hw.chipName) (\(hw.modelIdentifier))")
            print(String(format: "Memory           : %.1f GB unified", hw.physicalMemoryGB))
            print("CPU              : \(hw.logicalCPUCount) logical (\(hw.performanceCoreCount)P + \(hw.efficiencyCoreCount)E)")
            if let gpu = hw.gpuName {
                let coreStr = hw.gpuCoreCount.map { " (\($0) cores)" } ?? ""
                let ws = hw.gpuRecommendedMaxWorkingSetMB.map { " (max working set: \($0) MB)" } ?? ""
                print("GPU              : \(gpu)\(coreStr)\(ws)")
            } else if let cores = hw.gpuCoreCount {
                print("GPU Cores        : \(cores)")
            }
            let roof = hw.rooflineSpecs
            if roof.theoreticalMemoryBandwidthGBs > 0 {
                print(String(format: "Memory BW Ceiling: %.0f GB/s (%@)", roof.theoreticalMemoryBandwidthGBs, roof.specConfidence))
                print(String(format: "ANE Ceiling      : %.1f TOPS", roof.theoreticalANETops))
            }
            print("macOS            : \(hw.osVersion)")
            print("Skydive          : \(hw.appVersion)")
            print("Thermal State    : \(pressure.thermalState)")
            print("Low Power Mode   : \(pressure.lowPowerMode ? "YES" : "NO")")
            print("Memory Pressure  : \(pressure.memoryPressureLevel)")
            print(String(format: "Footprint (CLI)  : %.1f MB", pressure.appFootprintMB))
            print(String(format: "Compressed RAM   : %.1f MB", pressure.compressedMemoryMB))
            print(String(format: "Swap Used        : %.1f MB", pressure.swapUsedMB))
            print(String(format: "Available RAM    : %.1f MB", pressure.availableMemoryMB))
            print("Perf Log File    : \(logger.currentLogFileURL.path)")

        case "summary":
            let events = logger.readEvents(limit: limit, since: sinceDate)
            let report = SkydivePerformanceAnalyzer.analyze(events: events)
            if asJSON {
                let enc = JSONEncoder()
                enc.dateEncodingStrategy = .iso8601
                enc.outputFormatting = [.prettyPrinted, .sortedKeys]
                if let data = try? enc.encode(report), let str = String(data: data, encoding: .utf8) {
                    print(str)
                }
                return
            }
            print(SkydivePerformanceAnalyzer.renderMarkdownReport(for: report))

        case "export":
            do {
                if asJSON {
                    let url = try SkydivePerformanceAnalyzer.exportJSONReport(
                        from: logger,
                        to: outputURL,
                        limit: limit,
                        since: sinceDate
                    )
                    print("Exported privacy-safe JSON performance report: \(url.path)")
                } else {
                    let url = try SkydivePerformanceAnalyzer.exportMarkdownReport(
                        from: logger,
                        to: outputURL,
                        limit: limit,
                        since: sinceDate
                    )
                    let sidecar = url.deletingPathExtension().appendingPathExtension("json")
                    if sidecar != url {
                        _ = try? SkydivePerformanceAnalyzer.exportJSONReport(
                            from: logger,
                            to: sidecar,
                            limit: limit,
                            since: sinceDate
                        )
                    }
                    print("Exported privacy-safe performance report: \(url.path)")
                }
            } catch {
                fputs("Failed to export performance report: \(error.localizedDescription)\n", stderr)
                exit(1)
            }

        case "compare":
            guard positional.count >= 2 else {
                fputs("Usage: skydive perf compare <baseline.json|perf.jsonl> <target.json|perf.jsonl> [--json]\n", stderr)
                exit(1)
            }
            let baseURL = URL(fileURLWithPath: (positional[0] as NSString).expandingTildeInPath)
            let targetURL = URL(fileURLWithPath: (positional[1] as NSString).expandingTildeInPath)
            do {
                let baseReport = try SkydivePerformanceAnalyzer.loadReport(from: baseURL)
                let targetReport = try SkydivePerformanceAnalyzer.loadReport(from: targetURL)
                let comparison = SkydiveMetricsMiner.compare(baseline: baseReport, target: targetReport)
                if asJSON {
                    let enc = JSONEncoder()
                    enc.outputFormatting = [.prettyPrinted, .sortedKeys]
                    let data = try enc.encode(comparison)
                    print(String(decoding: data, as: UTF8.self))
                } else {
                    print(SkydiveMetricsMiner.renderComparisonMarkdown(comparison))
                }
            } catch {
                fputs("Failed to compare performance reports: \(error.localizedDescription)\n", stderr)
                exit(1)
            }

        case "tail":
            let tailLimit = args.contains("--limit") ? limit : 20
            let events = logger.readEvents(limit: tailLimit, since: sinceDate)
            let enc = JSONEncoder()
            enc.dateEncodingStrategy = .iso8601
            enc.outputFormatting = [.sortedKeys]
            for ev in events {
                if let data = try? enc.encode(ev), let line = String(data: data, encoding: .utf8) {
                    print(line)
                }
            }

        case "clear":
            logger.clearLogs()
            print("Cleared performance logs at \(logger.currentLogFileURL.path)")

        default:
            print("""
            USAGE:
              skydive perf [summary] [--since <min>] [--limit <N>] [--log <path>] [--json]
              skydive perf export [--json] [--out <path>] [--since <min>] [--limit <N>] [--log <path>]
              skydive perf compare <baseline.json|perf.jsonl> <target.json|perf.jsonl> [--json]
              skydive perf tail [--limit <N>] [--since <min>] [--log <path>]
              skydive perf snapshot [--json]
              skydive perf clear [--log <path>]
            """)
        }
    }

    private static func runEvalCohere(args: [String]) async {
        let env = ProcessInfo.processInfo.environment
        var wavOverride: String?
        var convertSrc: String?
        var convertDst: String?
        var idx = 0
        while idx < args.count {
            if args[idx] == "--wav", idx + 1 < args.count {
                wavOverride = args[idx + 1]
                idx += 1
            } else if args[idx] == "--convert-safetensors", idx + 2 < args.count {
                convertSrc = args[idx + 1]
                convertDst = args[idx + 2]
                idx += 2
            }
            idx += 1
        }
        if let src = convertSrc, let dst = convertDst {
            let srcURL = URL(fileURLWithPath: src)
            let dstURL = URL(fileURLWithPath: dst, isDirectory: true)
            let t0 = CFAbsoluteTimeGetCurrent()
            do {
                try Cohere2NanoSafetensorsToCoreMLV2Converter.convert(
                    safetensorsURL: srcURL,
                    outputDirectory: dstURL,
                    layout: .cohere2Nano
                ) { frac, msg in
                    fputs(String(format: "[%3d%%] %@\n", Int(frac * 100.0), msg), stderr)
                }
                let srcDir = srcURL.deletingLastPathComponent()
                let fm = FileManager.default
                for name in ["tokenizer.json", "config.json", "generation_config.json", "preprocessor_config.json"] {
                    let s = srcDir.appendingPathComponent(name).resolvingSymlinksInPath()
                    let d = dstURL.appendingPathComponent(name)
                    if fm.fileExists(atPath: s.path) {
                        try? fm.removeItem(at: d)
                        try? fm.copyItem(at: s, to: d)
                    }
                }
                print(String(format: "Converted Cohere 2 Nano Pure-ANE bundle in %.1fs -> %@", CFAbsoluteTimeGetCurrent() - t0, dstURL.path))
            } catch {
                fputs("Conversion failed: \(error.localizedDescription)\n", stderr)
                exit(1)
            }
            return
        }
        guard let cfg = Cohere2NanoANEConfiguration.fromEnvironment(env) else {
            fputs("Cohere 2 Nano CoreML ANE bundle not found. Run `skydive models download --model cohere` or set SKYDIVE_COHERE_ANE_DIR.\n", stderr)
            exit(1)
        }
        let engine: Cohere2NanoANEEngine
        do {
            engine = try Cohere2NanoANEEngine(configuration: cfg)
        } catch {
            fputs("Failed to load Cohere 2 Nano engine: \(error.localizedDescription)\n", stderr)
            exit(1)
        }

        if let wavPath = wavOverride {
            let url = URL(fileURLWithPath: wavPath)
            guard let data = try? Data(contentsOf: url),
                  let samples = CohereMelSpectrogramExtractor.decodePCM16WAVToMono16k(data)
            else {
                fputs("Failed to read 16 kHz PCM16 WAV at \(wavPath)\n", stderr)
                exit(1)
            }
            do {
                let res = try engine.transcribe(samples: samples, contextGraph: nil, applyOfflineVADGate: true, beamSizeOverride: 4)
                print(String(format: "WAV: %@ (%.2fs) | enc=%.1fms pre=%.1fms dec=%.1fms total=%.1fms | sup=%@ | \"%@\"",
                             url.lastPathComponent, res.audioDurationSeconds, res.encoderMs, res.prefillMs, res.decodeMs, res.totalMs,
                             res.suppressedAsSilence ? "YES" : "NO", res.text))
            } catch {
                fputs("Eval failed: \(error.localizedDescription)\n", stderr)
                exit(1)
            }
            return
        }

        // Load canonical 20-clip manifest (today6 + curated8 + leak6) from Benchmarks/transcription_eval.jsonl
        let benchmarksDir = FlaggedLogPromoter.defaultBenchmarksDirectory(environment: env, fallbackRoot: URL(fileURLWithPath: FileManager.default.currentDirectoryPath))
        let evalJSONL = benchmarksDir.appendingPathComponent("transcription_eval.jsonl")
        let evalCases = (try? GoldenBenchmarks.loadJSONL(TranscriptionEvalCase.self, from: evalJSONL)) ?? []
        let caseByID = Dictionary(uniqueKeysWithValues: evalCases.map { ($0.id, $0) })
        let advText = "Skydive ASR evaluation using Whisper, Parakeet, Canary, Antigravity, Google Colab, and Claude Code. In socratic-DAG, V1 and V4 communicate via the bank node using sum aggregation; on fix 1 and fix 2 we compare sLSE."
        let advTerms = ["Parakeet", "Canary", "Skydive", "Antigravity", "Google Colab", "Claude Code", "sum aggregation", "V1", "V4", "fix 1", "sLSE"]
        let specs: [(id: String, cohort: String, title: String, rawCtx: String, expOverride: String?)] = [
            ("flagged-20261228T112809Z-db5bf7", "today6", "socratic-DAG - nn-instruction-scheduler",
             "In socratic-DAG, the bank node tracks the current live register count by applying sum aggregation over unscheduled readers without normalization afterwards.",
             "It can do so with a sum aggregation without any normalization afterwards to get the current live register count."),
            ("flagged-20261228T102959Z-63a377", "today6", "socratic-DAG - nn-instruction-scheduler",
             "Virtual register nodes V1 and V4 are not directly connected; they communicate through the shared bank node in the socratic-DAG graph.",
             "V1 node to the bank node to V4, they can communicate."),
            ("flagged-20261228T091636Z-035478", "today6", "Socratic Tutor Skill Git ...",
             "Socratic Tutor summary:\n1. Store progress JSON inside the Git repository.\n2. Track spaced review intervals.\n3. Run diagnostic placement on first launch.\nLet me know if you want more detail on any item.",
             "Please go into more detail on 3. I don't really understand what you're telling me."),
            ("flagged-20261228T110331Z-fddf88", "today6", "socratic-DAG - nn-instruction-scheduler",
             "Assumption 2 claims the model learns instruction latencies even when we mask out the latency region during supervised pretraining.",
             "I want to see the literature and understand the reasoning why assumption 2 that it actually learns latencies actually holds true if we actually mask out the latency region that it should be learning. I don't think it's actually true now."),
            ("flagged-20261228T094503Z-8e4598", "today6", "Problem Definition and Gr...",
             "On fix 2 we switch to sLSE (signed LogSumExp), which operates on the sum-log-scale to keep gradients numerically stable.",
             "I don't know what the sum-log-scale means, like"),
            ("flagged-20261228T094234Z-3a967e", "today6", "Problem Definition and Gr...",
             "Question 1 asks whether adding more attention heads solves the routing bottleneck in Problem Definition, versus changing the objective on fix 2.",
             "So the solution to 1 is to have more heads, right? It's not actually to do"),
            ("flagged-20261222T091544Z-78a98a", "curated8", "Antigravity CLI · distillation",
             "Reviewing the distillation updating process script for the current running thread in Antigravity CLI.", nil),
            ("flagged-20261222T091630Z-87d0f7", "curated8", "Antigravity CLI · Google Colab Syncing Issues",
             "Antigravity CLI · Google Colab Syncing Issues — Colab T4 worker currently training and syncing logs via macq.", nil),
            ("flagged-20261223T170830Z-f89c63", "curated8", "mac-work-scheduler",
             "macq cloud status: Google Colab pool cap=2, 1 active instance running while second worker waits to boot.", nil),
            ("flagged-20261222T235029Z-2f9ef8", "curated8", "nn-instruction-scheduler",
             "Roofline analysis checking FLOP/byte slope to see whether our model reaches the hardware ridge.", nil),
            ("flagged-20261223T010418Z-bc7afd", "curated8", "nn-instruction-scheduler",
             "Comparing recurrent RDG bank-state update and Top-16 afterstate reranker against the clean Transformer baseline.", nil),
            ("flagged-20261223T164357Z-b7a25a", "curated8", "mac-work-scheduler",
             "When a job finishes on a lower tier worker, macq checks if a higher tier GPU instance is available and closes the lower tier instance.", nil),
            ("flagged-20261223T184240Z-7bbad0", "curated8", "skydive",
             "Debugging live streaming dictation pipeline in Skydive with Whisper CoreML on Apple Neural Engine.", nil),
            ("flagged-20261222T103626Z-db7517", "curated8", "Google Colab Syncing Issues",
             "Ready to apply the patch and restart the Google Colab worker for Antigravity.", "Do it."),
            ("flagged-20261224T103710Z-9085f2", "leak6", "Idle", advText, ""),
            ("flagged-20261224T104409Z-2a54b5", "leak6", "skydive", advText, ""),
            ("flagged-20261224T105200Z-a2cb5c", "leak6", "mac-work-scheduler", advText, ""),
            ("flagged-20261224T110031Z-494330", "leak6", "mac-work-scheduler", advText, ""),
            ("flagged-20261228T095427Z-39b07a", "leak6", "Problem Definition", advText, ""),
            ("flagged-20261228T093403Z-8a1c2d", "leak6", "Socratic Tutor", advText, ""),
        ]

        func normWords(_ s: String) -> [String] {
            let numMap: [String: String] = [
                "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
            ]
            return TranscriptConsensusAnalyzer.normalizeForComparison(s, mode: .normalizedWords)
                .split(separator: " ").map { w in numMap[String(w)] ?? String(w) }
        }
        func editDist(_ a: [String], _ b: [String]) -> Int {
            let n = a.count, m = b.count
            if n == 0 { return m }
            if m == 0 { return n }
            var dp = Array(0...m)
            for i in 1...n {
                var prev = dp[0]
                dp[0] = i
                for j in 1...m {
                    let temp = dp[j]
                    dp[j] = (a[i - 1] == b[j - 1]) ? prev : (1 + min(prev, dp[j], dp[j - 1]))
                    prev = temp
                }
            }
            return dp[m]
        }

        // Warmup 1 clip
        if let first = specs.first,
           let slug = first.id.hasPrefix("flagged-") ? String(first.id.dropFirst(8)) : nil,
           let data = try? Data(contentsOf: benchmarksDir.appendingPathComponent("samples/flagged/\(slug)/utterance.wav")),
           let samples = CohereMelSpectrogramExtractor.decodePCM16WAVToMono16k(data)
        {
            _ = try? engine.transcribe(samples: samples, contextGraph: nil, applyOfflineVADGate: false, beamSizeOverride: 1)
        }

        var totErr = 0, totRef = 0, t6Err = 0, t6Ref = 0, c8Err = 0, c8Ref = 0
        var silFails = 0, leaks = 0
        var encTimes: [Double] = [], fullTimes: [Double] = [], preTimes: [Double] = []

        for spec in specs {
            let slug = spec.id.hasPrefix("flagged-") ? String(spec.id.dropFirst(8)) : spec.id
            let wavURL = benchmarksDir.appendingPathComponent("samples/flagged/\(slug)/utterance.wav")
            guard let data = try? Data(contentsOf: wavURL),
                  let samples = CohereMelSpectrogramExtractor.decodePCM16WAVToMono16k(data)
            else {
                fputs("WARN: missing WAV \(wavURL.path)\n", stderr)
                continue
            }
            let phrases = ContextPhraseExtractor.extract(
                fromContextText: spec.rawCtx,
                title: spec.title,
                encode: { engine.tokenizer.encode($0) },
                vocabSize: engine.tokenizer.vocabSize
            )
            let graph = AhoCorasickContextGraph.fromPhrases(
                phrases,
                encode: { engine.tokenizer.encode($0) },
                score: cfg.contextBiasScore
            )
            let res: CohereANETranscriptionResult
            do {
                res = try engine.transcribe(samples: samples, contextGraph: graph, applyOfflineVADGate: true)
            } catch {
                fputs("ERR \(spec.id): \(error.localizedDescription)\n", stderr)
                continue
            }

            if spec.cohort == "leak6" {
                let cleaned = res.text.trimmingCharacters(in: .whitespacesAndNewlines)
                if !cleaned.isEmpty { silFails += 1 }
                let low = cleaned.lowercased()
                for t in advTerms where low.contains(t.lowercased()) { leaks += 1; break }
                print(String(format: "[%@] %-6@ | vad_p=%.2f | sup=%@ | \"%@\"", spec.cohort, slug.suffix(6) as NSString, res.maxVADProbability, res.suppressedAsSilence ? "YES" : "NO", cleaned))
            } else {
                let ref = spec.expOverride ?? (caseByID[spec.id]?.expectedTranscript ?? "")
                let rw = normWords(ref)
                let hw = normWords(res.text)
                let ed = editDist(rw, hw)
                totErr += ed; totRef += rw.count
                if spec.cohort == "today6" { t6Err += ed; t6Ref += rw.count }
                else { c8Err += ed; c8Ref += rw.count }
                encTimes.append(res.encoderMs)
                preTimes.append(res.prefillMs)
                fullTimes.append(res.totalMs)
                print(String(format: "[%@] %-6@ | ed=%2d/%2d | enc=%4.1fms pre=%3.1fms tot=%5.1fms | \"%@\"", spec.cohort, slug.suffix(6) as NSString, ed, rw.count, res.encoderMs, res.prefillMs, res.totalMs, res.text))
            }
        }

        func median(_ vals: [Double]) -> Double {
            guard !vals.isEmpty else { return 0 }
            let s = vals.sorted()
            return s[s.count / 2]
        }
        let rssMB = Double(SkydiveProcessMemoryMonitor.currentProcessPhysicalFootprintBytes()) / (1024.0 * 1024.0)
        var ru = rusage()
        getrusage(RUSAGE_SELF, &ru)
        let peakRSSMB = Double(ru.ru_maxrss) / (1024.0 * 1024.0)
        print(String(format: "\n=== Cohere 2 Nano Pure-ANE + AC Ctx (B=4) + VAD ==="))
        print(String(format: "WER14      : %.2f%% (%d/%d) | today6=%.2f%% | cur8=%.2f%%",
                             totRef > 0 ? 100.0 * Double(totErr) / Double(totRef) : 0, totErr, totRef,
                             t6Ref > 0 ? 100.0 * Double(t6Err) / Double(t6Ref) : 0,
                             c8Ref > 0 ? 100.0 * Double(c8Err) / Double(c8Ref) : 0))
        print(String(format: "Silence    : %d/6 | Leaks: %d", silFails, leaks))
        print(String(format: "Latency p50: enc=%.1fms | pre=%.1fms | full=%.1fms", median(encTimes), median(preTimes), median(fullTimes)))
        print(String(format: "Footprint  : phys=%.1f MB | peakRSS=%.1f MB", rssMB, peakRSSMB))
    }

    // MARK: - Dual-Path Layer 2 AEC3 Benchmark (Full vs Linear-Only vs Dual-Path VAD Gate)

    private struct EvalIsolationClip: Codable, Sendable {
        let id: String
        let dataset: String
        let cohort: String
        let micWav: String
        let refWav: String?
        let cleanSpeechWav: String?
        let expectedTranscript: String?
        let isSpeechExpected: Bool
        let contextualTerms: [String]?
    }

    private struct EvalIsolationClipArmResult: Codable, Sendable {
        let id: String
        let dataset: String
        let cohort: String
        let arm: String
        let isSpeechExpected: Bool
        let durationSeconds: Double
        let isolationMs: Double
        let rtfx: Double
        let transcript: String
        let suppressedAsSilence: Bool
        let expectedTranscript: String?
        let wer: Double?
        let edits: Int?
        let refWords: Int?
        let hallucinatedWords: Int?
        let vadSpeechRatio: Double
        let erleDB: Double?
        let siSDRDB: Double?
    }

    private struct EvalIsolationCohortArmSummary: Codable, Sendable {
        let dataset: String
        let cohort: String
        let arm: String
        let clipCount: Int
        let isSpeechExpected: Bool
        let corpusWER: Double?
        let meanWER: Double?
        let totalEdits: Int
        let totalRefWords: Int
        let hallucinationClipRate: Double?
        let avgHallucinatedWords: Double?
        let meanVADSpeechRatio: Double
        let meanERLEDB: Double?
        let meanSISDRDB: Double?
        let avgIsolationMs: Double
        let meanRTFx: Double
    }

    private struct EvalIsolationReport: Codable, Sendable {
        let generatedAt: String
        let manifestPath: String
        let aec3BinaryPath: String
        let sttEngine: String
        let vadEngine: String
        let clipCount: Int
        let arms: [String]
        let summary: [EvalIsolationCohortArmSummary]
        let results: [EvalIsolationClipArmResult]
    }

    private struct SonoraDualResult {
        let fullSamples: [Float]
        let linearSamples: [Float]
        let elapsedMs: Double
        let erleDB: Double
        let delayMs: Int
    }

    private static func runSonoraDualLinear(
        binaryPath: String,
        micWavPath: String,
        refWavPath: String?,
        tempDir: URL
    ) -> SonoraDualResult? {
        let id = UUID().uuidString
        let fullURL = tempDir.appendingPathComponent("aec3-full-\(id).wav")
        let linearURL = tempDir.appendingPathComponent("aec3-lin-\(id).wav")
        defer {
            try? FileManager.default.removeItem(at: fullURL)
            try? FileManager.default.removeItem(at: linearURL)
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: binaryPath)
        var arguments = ["--mic", micWavPath, "--out", fullURL.path, "--dual-linear", linearURL.path]
        if let refWavPath, !refWavPath.isEmpty, FileManager.default.fileExists(atPath: refWavPath) {
            arguments += ["--ref", refWavPath]
        }
        proc.arguments = arguments
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        do {
            try proc.run()
        } catch {
            fputs("Failed to launch sonora-aec3-cli: \(error.localizedDescription)\n", stderr)
            return nil
        }
        let stdoutData = outPipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        guard proc.terminationStatus == 0,
              let fullData = try? Data(contentsOf: fullURL),
              let fullSamples = CohereMelSpectrogramExtractor.decodePCM16WAVToMono16k(fullData),
              let linearData = try? Data(contentsOf: linearURL),
              let linearSamples = CohereMelSpectrogramExtractor.decodePCM16WAVToMono16k(linearData)
        else {
            let errText = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
            fputs("sonora-aec3-cli (--dual-linear) failed (\(proc.terminationStatus)): \(errText)\n", stderr)
            return nil
        }

        var elapsedMs = 0.0
        var erleDB = 0.0
        var delayMs = 0
        if let obj = try? JSONSerialization.jsonObject(with: stdoutData) as? [String: Any] {
            elapsedMs = (obj["elapsedMs"] as? Double) ?? 0.0
            erleDB = (obj["erleDB"] as? Double) ?? 0.0
            delayMs = (obj["delayMs"] as? Int) ?? 0
        }
        return SonoraDualResult(
            fullSamples: fullSamples,
            linearSamples: linearSamples,
            elapsedMs: elapsedMs,
            erleDB: erleDB,
            delayMs: delayMs
        )
    }

    private static func runEvalIsolation(args: [String]) async {
        var manifestPath: String?
        var aec3BinPath = "experiments/sonora-aec3-cli/target/release/sonora-aec3-cli"
        var outPath = "Benchmarks/results/dual_path_layer2_eval.json"

        var i = 0
        while i < args.count {
            switch args[i] {
            case "--manifest":
                if i + 1 < args.count { manifestPath = args[i + 1]; i += 1 }
            case "--aec3-bin":
                if i + 1 < args.count { aec3BinPath = args[i + 1]; i += 1 }
            case "--out":
                if i + 1 < args.count { outPath = args[i + 1]; i += 1 }
            default:
                break
            }
            i += 1
        }

        guard let manifestPath else {
            fputs("Usage: skydive eval-isolation --manifest <manifest.json> [--aec3-bin <path>] [--out <out.json>]\n", stderr)
            exit(1)
        }
        let manifestURL = URL(fileURLWithPath: manifestPath)
        guard let manifestData = try? Data(contentsOf: manifestURL),
              let clips = try? JSONDecoder().decode([EvalIsolationClip].self, from: manifestData)
        else {
            fputs("Failed to decode manifest JSON at \(manifestPath)\n", stderr)
            exit(1)
        }

        let env = ProcessInfo.processInfo.environment
        guard let cfg = Cohere2NanoANEConfiguration.fromEnvironment(env) else {
            fputs("Cohere 2 Nano CoreML ANE bundle not found.\n", stderr)
            exit(1)
        }
        let engine: Cohere2NanoANEEngine
        do {
            engine = try Cohere2NanoANEEngine(configuration: cfg)
        } catch {
            fputs("Failed to load Cohere 2 Nano engine: \(error.localizedDescription)\n", stderr)
            exit(1)
        }

        guard let sileroVAD = SileroCoreMLSpeechScorer.loadDefault(environment: env) else {
            fputs("Silero VAD CoreML model required for dual-path eval.\n", stderr)
            exit(1)
        }
        let hasAEC3 = FileManager.default.isExecutableFile(atPath: aec3BinPath)
        guard hasAEC3 else {
            fputs("Error: sonora-aec3-cli not found or not executable at \(aec3BinPath)\n", stderr)
            exit(1)
        }

        let armNames = [
            "baseline",
            "layer2_full",
            "layer2_linear",
            "dual_vad_raw",
            "dual_vad_linear",
            "dual_adaptive",
        ]

        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-eval-iso-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        var allResults: [EvalIsolationClipArmResult] = []
        let totalClips = clips.count

        for (clipIdx, clip) in clips.enumerated() {
            autoreleasepool {
                fputs("[macq:progress] \(clipIdx + 1)/\(totalClips) msg=\(clip.cohort)/\(clip.id)\n", stderr)
                fflush(stderr)

                guard let micData = try? Data(contentsOf: URL(fileURLWithPath: clip.micWav)),
                      let micSamples = CohereMelSpectrogramExtractor.decodePCM16WAVToMono16k(micData),
                      !micSamples.isEmpty
                else {
                    fputs("Skipping unreadable mic WAV: \(clip.micWav)\n", stderr)
                    return
                }

                let durationSeconds = Double(micSamples.count) / 16_000.0
                var cleanSamples: [Float]?
                if let cleanPath = clip.cleanSpeechWav,
                   let cleanData = try? Data(contentsOf: URL(fileURLWithPath: cleanPath))
                {
                    cleanSamples = CohereMelSpectrogramExtractor.decodePCM16WAVToMono16k(cleanData)
                }

                // Resolve reference transcript: explicit expectedTranscript, or pseudo-GT from cleanSpeechWav
                var expectedText = clip.expectedTranscript?.trimmingCharacters(in: .whitespacesAndNewlines)
                if (expectedText == nil || expectedText?.isEmpty == true),
                   clip.isSpeechExpected,
                   let clean = cleanSamples, !clean.isEmpty
                {
                    if let refRes = try? engine.transcribe(
                        samples: clean,
                        contextGraph: nil,
                        applyOfflineVADGate: false,
                        beamSizeOverride: 4
                    ) {
                        let t = refRes.text.trimmingCharacters(in: .whitespacesAndNewlines)
                        if !t.isEmpty { expectedText = t }
                    }
                }

                guard let dual = runSonoraDualLinear(
                    binaryPath: aec3BinPath,
                    micWavPath: clip.micWav,
                    refWavPath: clip.refWav,
                    tempDir: tempDir
                ) else {
                    return
                }

                let hasRef = (clip.refWav?.isEmpty == false) && FileManager.default.fileExists(atPath: clip.refWav ?? "")
                let isBluetoothSimulated = (clip.cohort == "d3_bt_speaker_jitter")
                let bypassAECForAdaptive = (!hasRef || isBluetoothSimulated)

                // Compute dual-path VAD gates once per clip
                let gateRaw = DualPathVADGate.apply(
                    vadSignal16k: dual.fullSamples,
                    sttSignal16k: micSamples,
                    scorer: sileroVAD
                )
                let gateLinear = DualPathVADGate.apply(
                    vadSignal16k: dual.fullSamples,
                    sttSignal16k: dual.linearSamples,
                    scorer: sileroVAD
                )

                // Compute empirical ERLE of linear output to decide adaptive routing (locked vs fallback)
                let linearERLE = MusicIsolationMetrics.erleDB(input: micSamples, output: dual.linearSamples) ?? 0.0
                let useLinearInAdaptive = (dual.erleDB >= 3.0 || linearERLE >= 3.0)

                for arm in armNames {
                    let processed: [Float]
                    let isoMs: Double
                    let vadRatio: Double
                    let skipSTT: Bool

                    switch arm {
                    case "baseline":
                        processed = micSamples
                        isoMs = 0.0
                        vadRatio = MusicIsolationMetrics.vadSpeechFrameRatio(samples16k: processed, scorer: sileroVAD)
                        skipSTT = false
                    case "layer2_full":
                        processed = dual.fullSamples
                        isoMs = dual.elapsedMs
                        vadRatio = MusicIsolationMetrics.vadSpeechFrameRatio(samples16k: processed, scorer: sileroVAD)
                        skipSTT = false
                    case "layer2_linear":
                        processed = dual.linearSamples
                        isoMs = dual.elapsedMs
                        vadRatio = MusicIsolationMetrics.vadSpeechFrameRatio(samples16k: processed, scorer: sileroVAD)
                        skipSTT = false
                    case "dual_vad_raw":
                        processed = gateRaw.hasSustainedSpeech ? gateRaw.maskedSamples : [Float](repeating: 0.0, count: micSamples.count)
                        isoMs = dual.elapsedMs
                        vadRatio = gateRaw.speechFrameRatio
                        skipSTT = !gateRaw.hasSustainedSpeech
                    case "dual_vad_linear":
                        processed = gateLinear.hasSustainedSpeech ? gateLinear.maskedSamples : [Float](repeating: 0.0, count: micSamples.count)
                        isoMs = dual.elapsedMs
                        vadRatio = gateLinear.speechFrameRatio
                        skipSTT = !gateLinear.hasSustainedSpeech
                    case "dual_adaptive":
                        if bypassAECForAdaptive {
                            processed = micSamples
                            isoMs = 0.0
                            vadRatio = MusicIsolationMetrics.vadSpeechFrameRatio(samples16k: processed, scorer: sileroVAD)
                            skipSTT = false
                        } else if useLinearInAdaptive {
                            processed = gateLinear.hasSustainedSpeech ? gateLinear.maskedSamples : [Float](repeating: 0.0, count: micSamples.count)
                            isoMs = dual.elapsedMs
                            vadRatio = gateLinear.speechFrameRatio
                            skipSTT = !gateLinear.hasSustainedSpeech
                        } else {
                            processed = gateRaw.hasSustainedSpeech ? gateRaw.maskedSamples : [Float](repeating: 0.0, count: micSamples.count)
                            isoMs = dual.elapsedMs
                            vadRatio = gateRaw.speechFrameRatio
                            skipSTT = !gateRaw.hasSustainedSpeech
                        }
                    default:
                        continue
                    }

                    let predText: String
                    let suppressed: Bool
                    if skipSTT {
                        predText = ""
                        suppressed = true
                    } else {
                        let sttRes = try? engine.transcribe(
                            samples: processed,
                            contextGraph: nil,
                            applyOfflineVADGate: true,
                            beamSizeOverride: 4
                        )
                        predText = (sttRes?.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                        suppressed = sttRes?.suppressedAsSilence ?? true
                    }

                    let erle = MusicIsolationMetrics.erleDB(input: micSamples, output: processed)
                    let sisdr: Double? = cleanSamples.flatMap { MusicIsolationMetrics.lagAlignedSISDRDB(reference: $0, estimate: processed) }

                    var werVal: Double?
                    var editsVal: Int?
                    var refWordsVal: Int?
                    var hallucWords: Int?

                    if clip.isSpeechExpected {
                        if let exp = expectedText, !exp.isEmpty {
                            let w = MusicIsolationMetrics.wordErrorRate(reference: exp, hypothesis: predText)
                            werVal = w.wer
                            editsVal = w.edits
                            refWordsVal = w.refWords
                        }
                    } else {
                        hallucWords = MusicIsolationMetrics.normalizeWords(predText).count
                    }

                    let rtfx = isoMs > 0.01 ? (durationSeconds / (isoMs / 1000.0)) : 0.0
                    allResults.append(
                        EvalIsolationClipArmResult(
                            id: clip.id,
                            dataset: clip.dataset,
                            cohort: clip.cohort,
                            arm: arm,
                            isSpeechExpected: clip.isSpeechExpected,
                            durationSeconds: durationSeconds,
                            isolationMs: isoMs,
                            rtfx: rtfx,
                            transcript: predText,
                            suppressedAsSilence: suppressed,
                            expectedTranscript: expectedText,
                            wer: werVal,
                            edits: editsVal,
                            refWords: refWordsVal,
                            hallucinatedWords: hallucWords,
                            vadSpeechRatio: vadRatio,
                            erleDB: erle,
                            siSDRDB: sisdr
                        )
                    )
                }
            }
        }

        // Aggregate per (dataset, cohort, arm)
        var cohortOrder: [(String, String)] = []
        var seenCohorts = Set<String>()
        for clip in clips {
            let key = "\(clip.dataset)|\(clip.cohort)"
            if seenCohorts.insert(key).inserted {
                cohortOrder.append((clip.dataset, clip.cohort))
            }
        }

        var summaries: [EvalIsolationCohortArmSummary] = []
        for (dataset, cohort) in cohortOrder {
            for arm in armNames {
                let rows = allResults.filter { $0.dataset == dataset && $0.cohort == cohort && $0.arm == arm }
                guard !rows.isEmpty else { continue }
                let isSpeech = rows[0].isSpeechExpected
                let werRows = rows.compactMap { r -> (Double, Int, Int)? in
                    guard let w = r.wer, let e = r.edits, let rw = r.refWords else { return nil }
                    return (w, e, rw)
                }
                let totEdits = werRows.reduce(0) { $0 + $1.1 }
                let totRef = werRows.reduce(0) { $0 + $1.2 }
                let corpusWER: Double? = totRef > 0 ? Double(totEdits) / Double(totRef) : nil
                let meanWER: Double? = werRows.isEmpty ? nil : werRows.reduce(0.0) { $0 + $1.0 } / Double(werRows.count)

                let hallucRows = rows.compactMap(\.hallucinatedWords)
                let hallucRate: Double? = hallucRows.isEmpty ? nil : Double(hallucRows.filter { $0 > 0 }.count) / Double(hallucRows.count)
                let avgHalluc: Double? = hallucRows.isEmpty ? nil : Double(hallucRows.reduce(0, +)) / Double(hallucRows.count)

                let meanVAD = rows.reduce(0.0) { $0 + $1.vadSpeechRatio } / Double(rows.count)
                let erleVals = rows.compactMap(\.erleDB)
                let meanERLE: Double? = erleVals.isEmpty ? nil : erleVals.reduce(0.0, +) / Double(erleVals.count)
                let sisdrVals = rows.compactMap(\.siSDRDB)
                let meanSISDR: Double? = sisdrVals.isEmpty ? nil : sisdrVals.reduce(0.0, +) / Double(sisdrVals.count)
                let avgIsoMs = rows.reduce(0.0) { $0 + $1.isolationMs } / Double(rows.count)
                let rtfxVals = rows.filter { $0.rtfx > 0 }.map(\.rtfx)
                let meanRTFx = rtfxVals.isEmpty ? 0.0 : rtfxVals.reduce(0.0, +) / Double(rtfxVals.count)

                summaries.append(
                    EvalIsolationCohortArmSummary(
                        dataset: dataset,
                        cohort: cohort,
                        arm: arm,
                        clipCount: rows.count,
                        isSpeechExpected: isSpeech,
                        corpusWER: corpusWER,
                        meanWER: meanWER,
                        totalEdits: totEdits,
                        totalRefWords: totRef,
                        hallucinationClipRate: hallucRate,
                        avgHallucinatedWords: avgHalluc,
                        meanVADSpeechRatio: meanVAD,
                        meanERLEDB: meanERLE,
                        meanSISDRDB: meanSISDR,
                        avgIsolationMs: avgIsoMs,
                        meanRTFx: meanRTFx
                    )
                )
            }
        }

        let report = EvalIsolationReport(
            generatedAt: ISO8601DateFormatter().string(from: Date()),
            manifestPath: manifestPath,
            aec3BinaryPath: aec3BinPath,
            sttEngine: cfg.modelDirectory,
            vadEngine: sileroVAD.name,
            clipCount: clips.count,
            arms: armNames,
            summary: summaries,
            results: allResults
        )

        let outURL = URL(fileURLWithPath: outPath)
        try? FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let jsonData = try? enc.encode(report) {
            try? jsonData.write(to: outURL)
        }

        print("\n| Cohort | Arm | n | WER% | Halluc% (w) | VAD% | ERLE dB | SI-SDR dB | Iso ms | RTFx |")
        print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for s in summaries {
            let werStr = s.corpusWER.map { String(format: "%.1f", $0 * 100.0) } ?? "—"
            let halStr: String
            if let hr = s.hallucinationClipRate, let hw = s.avgHallucinatedWords {
                halStr = String(format: "%.0f%% (%.1f)", hr * 100.0, hw)
            } else {
                halStr = "—"
            }
            let erleStr = s.meanERLEDB.map { String(format: "%+.1f", $0) } ?? "—"
            let sisdrStr = s.meanSISDRDB.map { String(format: "%+.1f", $0) } ?? "—"
            let rtfxStr = s.meanRTFx > 0 ? String(format: "%.0fx", s.meanRTFx) : "—"
            print(String(
                format: "| %@ | %@ | %d | %@ | %@ | %.1f | %@ | %@ | %.1f | %@ |",
                s.cohort, s.arm, s.clipCount, werStr, halStr, s.meanVADSpeechRatio * 100.0, erleStr, sisdrStr, s.avgIsolationMs, rtfxStr
            ))
        }
        print("\nWrote full results to \(outURL.path)")
    }

    private static func printUsage() {
        print("""
        Skydive CLI — Small-Footprint Local Stochastic Desktop, Cursor Dictation & Antigravity Agent

        USAGE:
          skydive <subcommand> [options]

        SUBCOMMANDS:
          status                              Probe memory mode/profile, local LLMs, ANE STT, Accessibility & logs
          permissions <status|reset>          Inspect code signature & reset stale Accessibility TCC entry
          repair-permissions                  Alias for `skydive permissions reset`
          memory <status|low|full|verify>     Inspect/toggle 4 GB Low-Memory Mode or measure live peak footprint
          low-memory <status|on|off|verify>   Alias for `skydive memory`
          windows                             List open Terminal/IDE windows & active cursor target
          sessions                            List Antigravity conversations (ConversationService + local brain)
          clean "<raw speech>"                Remove fillers & refine speech for clarity/coherency
          route [--mode guided|live] "<text>" Dry-run stochastic intent router & safety guardrails
          read [--selection|--terminal|--session <id>] [--verbatim] [--print-only]
                                              Synthesize and speak (or print) a natural briefing
          focus <windowID> [tabIndex]         Raise & select a Terminal/IDE window
          dictate [--submit] "<raw speech>"   Refine speech and inject at the active macOS cursor
          transcribe <wav> [--context "..."]  Transcribe a WAV file via the active local ANE STT engine (Cohere 2 Nano / Whisper / Qwen3-ASR)
          curate <list|preprocess|approve|approve-preliminary|delete>
                                              Pre-process flagged clips with active + runner-up local ASR models, classify consensus, edit & delete
          eval [--suite all|speech|control|use-cases] [--benchmarks-dir Benchmarks] [--json]
                                              Benchmark local LLMs on Speech Cleanup, Control Routing & Use Cases
          eval-cohere [--wav <path>]          Evaluate Cohere 2 Nano Pure-ANE + AC Ctx (B=4) + VAD on flagged clips or a WAV
          eval-isolation --manifest <json> [--aec3-bin <path>] [--out <json>]
                                              Benchmark Dual-Path Layer 2 (WebRTC AEC3 full vs linear vs VAD-gated)
          export-finetune [--modality all|vision|voice|speech|transcription|llm_control] [--output-dir ./finetune-data]
                                              Export compact 5-modality fine-tuning datasets & MLX LoRA recipes
          logs <list|show|flag|analyze|promote>
                                              Inspect flight-recorder logs, flag bugs & promote to Benchmarks/fine-tuning
          perf <summary|export|compare|tail|snapshot|clear>
                                              Mine bandwidth/roofline telemetry, export reports & compare machines
          harness <contracts|replay|verify>   Export versioned prompt contracts, replay recorded traces offline & enforce CI gates
          gui <inspect [--ocr]|click <id>>    Inspect 3-tier macOS GUI elements (AX Tree -> ANE Vision OCR -> SoM VLM) & actuate
          version                             Print version, git commit, bundle path, and models directory
          update [--check] [--channel releases|head|nightly] [--force]
                                              Check or install latest Skydive version over public HTTPS (no auth/git required)
          models <status|download>            Inspect or download default models (Cohere 2 Nano Pure-ANE, Qwen3-1.7B-4bit, Supertonic 3 TTS ANE, Silero VAD; `--low-memory` skips LLM when unused)

        ENV:
          SKYDIVE_LOW_MEMORY=1                Enable ≤ 4 GB Low-Memory Mode (Cohere 2 Nano Pure-ANE + Silero VAD + shared Q4 LLM w/ idle unload)
        """)
    }
}
