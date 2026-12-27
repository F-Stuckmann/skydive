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
        case "export-finetune":
            runExportFineTune(args: rest)
        case "logs":
            await runLogs(args: rest)
        case "harness":
            await runHarness(args: rest)
        case "gui":
            await runGUI(args: rest)
        case "transcribe":
            await runTranscribe(args: rest)
        case "curate":
            await runCurate(args: rest)
        case "help", "-h", "--help":
            printUsage()
        default:
            fputs("Unknown subcommand: \(subcommand)\n\n", stderr)
            printUsage()
            exit(1)
        }
    }

    private static func runStatus() async {
        let compositeLLM = CompositeStochasticBackend.makeDefaultMacOSStack()
        let llmStatuses = await compositeLLM.probeAllBackends()
        let sttStatus = SpeechInputBackendFactory.checkDefaultStatus()
        let cursorInspector = AXCursorInspector()
        let agConfig = AntigravityConfiguration.fromEnvironment()
        let memProfile = MemoryFootprintProfile.fromEnvironment()
        let totalEstMB = SmallFootprintModelCatalog.totalEstimatedMemoryMB(for: memProfile)
        let logDir = InteractionFlightRecorder.defaultRootDirectory()

        print("=== Skydive Local Status ===")
        print("Memory Profile        : \(memProfile.rawValue) (est. ~\(totalEstMB) MB combined across all 5 modalities)")
        print("Flight Recorder Logs  : \(logDir.path)")
        print("Accessibility Trusted : \(cursorInspector.isAccessibilityTrusted() ? "YES" : "NO (grant in System Settings > Privacy > Accessibility)")")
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
            let speaker = await MainActor.run { AVSpeechOutputBackend() }
            await speaker.speak(output.spokenText)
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
            case "--json":
                outputJSON = true
            default:
                break
            }
            idx += 1
        }

        let backend = CompositeStochasticBackend.makeDefaultMacOSStack()
        let speechCases: [SpeechRefinementEvalCase]
        let controlCases: [ControlDecisionEvalCase]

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
            let eval = SpeechRefinementEvaluator(backend: backend)
            speechReport = await eval.evaluate(cases: speechCases)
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

        if outputJSON {
            struct CombinedEvalOutput: Encodable {
                let speech: SpeechRefinementEvalReport?
                let control: ControlDecisionEvalReport?
                let useCases: [UseCaseScenarioResult]
            }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            if let data = try? encoder.encode(CombinedEvalOutput(speech: speechReport, control: controlReport, useCases: useCaseResults)),
               let json = String(data: data, encoding: .utf8)
            {
                print(json)
            }
            return
        }

        print("=== Skydive NN & Use-Case Evaluation ===")
        if let sr = speechReport {
            print(String(format: "\n[Speech Refinement] %d/%d passed (%.1f%%)", sr.passedCases, sr.totalCases, sr.overallPassRate * 100))
            print(String(format: "  Token F1: %.1f%% | Meaningful Acc: %.1f%% | Filler-Free: %.1f%%", sr.averageTokenF1 * 100, sr.meaningfulnessAccuracy * 100, sr.fillerFreeRate * 100))
            print(String(format: "  ID Preservation: %.1f%% | Non-Chatbot Fidelity: %.1f%% | Self-Correction: %.1f%%", sr.identifierPreservationRate * 100, sr.nonChatbotFidelityRate * 100, sr.selfCorrectionRate * 100))
            print(String(format: "  Latency: p50=%.1fms | p95=%.1fms", sr.p50LatencyMs, sr.p95LatencyMs))
            for fail in sr.failures.prefix(5) {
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

    private static func runTranscribe(args: [String]) async {
        guard let wavPath = args.first, !wavPath.hasPrefix("--") else {
            fputs("Usage: skydive transcribe <wav_path> [--context \"term1, term2\"] [--engine whisper_large_v3_turbo_ane|whisper_large_v3_ane|qwen3_ane_only|qwen3_hybrid] [--language auto|en|de]\n", stderr)
            exit(1)
        }
        var contextTerms: [String] = []
        var engineOverride: String?
        var languageOverride: String?
        var idx = 1
        while idx < args.count {
            if args[idx] == "--context", idx + 1 < args.count {
                contextTerms.append(contentsOf: args[idx + 1].split(separator: ",").map { String($0) })
                idx += 2
            } else if args[idx] == "--engine", idx + 1 < args.count {
                engineOverride = args[idx + 1]
                idx += 2
            } else if args[idx] == "--language", idx + 1 < args.count {
                languageOverride = args[idx + 1]
                idx += 2
            } else {
                idx += 1
            }
        }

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
                let result = try await backend.transcribe(wavData: data)
                let json = try enc.encode(result)
                print(String(decoding: json, as: UTF8.self))
                return
            }

            if !pref.hasPrefix("qwen3"), let wCfg = WhisperCoreMLANEConfiguration.fromEnvironment(env) {
                let backend = WhisperCoreMLANEBackend(configuration: wCfg)
                let result = try await backend.transcribe(wavData: data)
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

    private static func printUsage() {
        print("""
        Skydive CLI — Small-Footprint Local Stochastic Desktop, Cursor Dictation & Antigravity Agent

        USAGE:
          skydive <subcommand> [options]

        SUBCOMMANDS:
          status                              Probe memory profile, local LLMs, ANE STT, Accessibility & logs
          windows                             List open Terminal/IDE windows & active cursor target
          sessions                            List Antigravity conversations (ConversationService + local brain)
          clean "<raw speech>"                Remove fillers & refine speech for clarity/coherency
          route [--mode guided|live] "<text>" Dry-run stochastic intent router & safety guardrails
          read [--selection|--terminal|--session <id>] [--verbatim] [--print-only]
                                              Synthesize and speak (or print) a natural briefing
          focus <windowID> [tabIndex]         Raise & select a Terminal/IDE window
          dictate [--submit] "<raw speech>"   Refine speech and inject at the active macOS cursor
          transcribe <wav> [--context "..."]  Transcribe a WAV file via the active local ANE STT engine (Whisper / Qwen3-ASR)
          curate <list|preprocess|approve|approve-preliminary|delete>
                                              Pre-process flagged clips with active + runner-up local ASR models, classify consensus, edit & delete
          eval [--suite all|speech|control|use-cases] [--benchmarks-dir Benchmarks] [--json]
                                              Benchmark local LLMs on Speech Cleanup, Control Routing & Use Cases
          export-finetune [--modality all|vision|voice|speech|transcription|llm_control] [--output-dir ./finetune-data]
                                              Export compact 5-modality fine-tuning datasets & MLX LoRA recipes
          logs <list|show|flag|analyze|promote>
                                              Inspect flight-recorder logs, flag bugs & promote to Benchmarks/fine-tuning
          harness <contracts|replay|verify>   Export versioned prompt contracts, replay recorded traces offline & enforce CI gates
          gui <inspect [--ocr]|click <id>>    Inspect 3-tier macOS GUI elements (AX Tree -> ANE Vision OCR -> SoM VLM) & actuate
        """)
    }
}
