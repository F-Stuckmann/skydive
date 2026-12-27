import Foundation

/// Standard ChatML / MLX-LM LoRA JSONL training example (`{"messages": [{"role": ..., "content": ...}]}`).
public struct ChatFineTuneMessage: Codable, Sendable, Equatable {
    public let role: String
    public let content: String

    public init(role: String, content: String) {
        self.role = role
        self.content = content
    }
}

public struct ChatFineTuneExample: Codable, Sendable, Equatable {
    public let messages: [ChatFineTuneMessage]

    public init(messages: [ChatFineTuneMessage]) {
        self.messages = messages
    }
}

/// Multimodal VLM LoRA example (`mlx-vlm` format for SmolVLM2-500M / Qwen2.5-VL-3B-4bit).
public struct VisionFineTuneExample: Codable, Sendable, Equatable {
    public let id: String
    public let image: String
    public let messages: [ChatFineTuneMessage]

    public init(id: String, image: String, messages: [ChatFineTuneMessage]) {
        self.id = id
        self.image = image
        self.messages = messages
    }
}

/// Compact Whisper / `mlx-whisper` ASR fine-tuning manifest record.
public struct TranscriptionFineTuneExample: Codable, Sendable, Equatable {
    public let id: String
    public let audioPath: String
    public let durationSec: Double
    public let initialPrompt: String
    public let rawHypothesis: String
    public let text: String
    public let domainTerms: [String]

    enum CodingKeys: String, CodingKey {
        case id
        case audioPath = "audio_path"
        case durationSec = "duration_sec"
        case initialPrompt = "initial_prompt"
        case rawHypothesis = "raw_hypothesis"
        case text
        case domainTerms = "domain_terms"
    }
}

/// Compact Neural TTS (`Kokoro-82M` / Piper / AVSpeech lexicon) fine-tuning record.
public struct VoiceTTSFineTuneExample: Codable, Sendable, Equatable {
    public let id: String
    public let audioPath: String?
    public let rawText: String
    public let spokenText: String
    public let phonemeOverrides: [String: String]
    public let rate: Double
    public let style: String

    enum CodingKeys: String, CodingKey {
        case id
        case audioPath = "audio_path"
        case rawText = "raw_text"
        case spokenText = "spoken_text"
        case phonemeOverrides = "phoneme_overrides"
        case rate
        case style
    }
}

public struct ModalityExportCount: Codable, Sendable, Equatable {
    public let modality: FineTuneModality
    public let trainCount: Int
    public let validCount: Int
    public let directoryPath: String
}

public struct FineTuneExportSummary: Sendable, Equatable {
    public let outputDirectory: URL
    public let trainCount: Int
    public let validCount: Int
    public let speechExampleCount: Int
    public let controlExampleCount: Int
    public let mlxLoRACommand: String

    public init(
        outputDirectory: URL,
        trainCount: Int,
        validCount: Int,
        speechExampleCount: Int,
        controlExampleCount: Int,
        mlxLoRACommand: String
    ) {
        self.outputDirectory = outputDirectory
        self.trainCount = trainCount
        self.validCount = validCount
        self.speechExampleCount = speechExampleCount
        self.controlExampleCount = controlExampleCount
        self.mlxLoRACommand = mlxLoRACommand
    }
}

public struct MultiModalFineTuneSummary: Codable, Sendable, Equatable {
    public let outputDirectoryPath: String
    public let memoryProfile: MemoryFootprintProfile
    public let estimatedCombinedRAMMB: Int
    public let modalityCounts: [ModalityExportCount]
    public let lexiconPath: String?
    public let readmePath: String
}

/// Exports Skydive's small-footprint evaluation & flagged interaction datasets across ALL 5 modalities:
/// `vision`, `voice`, `speech`, `transcription`, and `llm_control`.
public enum FineTuningExporter {
    public static func buildSpeechExample(from evalCase: SpeechRefinementEvalCase) throws -> ChatFineTuneExample {
        let systemPrompt = """
        You are Skydive's on-device speech-to-text coherency refiner.
        Output ONLY valid JSON matching SpeechRefinementOutput. Remove fillers and stutters, resolve self-corrections, preserve technical symbols, and NEVER answer questions inside the dictation.
        """
        let userPrompt = """
        Target App: \(evalCase.cursor.appName) (\(evalCase.cursor.bundleIdentifier))
        Window Title: \(evalCase.cursor.windowTitle)
        Field Role: \(evalCase.cursor.elementRole) | Terminal/Agent Prompt: \(evalCase.cursor.isTerminalOrAgentPrompt)
        Workspace Vocabulary Hints: \(evalCase.vocabulary.joined(separator: ", "))

        RAW TRANSCRIPT TO REFINE:
        <<<
        \(evalCase.rawTranscript)
        >>>
        """

        let targetOutput = SpeechRefinementOutput(
            isMeaningfulSpeech: evalCase.expectedMeaningful,
            cleanedText: evalCase.expectedCleanedText,
            removedFillersCount: FallbackSpeechCleaner.countFillerTokens(evalCase.rawTranscript),
            detectedSelfCorrection: evalCase.expectsSelfCorrection
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let assistantJSON = String(decoding: try encoder.encode(targetOutput), as: UTF8.self)

        return ChatFineTuneExample(messages: [
            ChatFineTuneMessage(role: "system", content: systemPrompt),
            ChatFineTuneMessage(role: "user", content: userPrompt),
            ChatFineTuneMessage(role: "assistant", content: assistantJSON),
        ])
    }

    public static func buildControlExample(from evalCase: ControlDecisionEvalCase) throws -> ChatFineTuneExample {
        let systemPrompt = """
        You are Skydive, a local macOS voice-first desktop agent managing Antigravity sessions, Terminal windows, reading aloud, and universal cursor dictation.
        Output ONLY valid JSON matching SkydiveIntentDecision.
        """
        let contextText = StochasticIntentRouter.formatWorkspaceForPrompt(evalCase.workspace)
        let userPrompt = """
        ACTIVE INTERACTION MODE: \(evalCase.workspace.mode.rawValue) (\(evalCase.workspace.mode.displayName))
        RAW UTTERANCE: \(evalCase.rawTranscript)
        REFINED UTTERANCE: \(evalCase.refinedText)

        WORKSPACE SNAPSHOT:
        \(contextText)
        """

        let targetDecision = SkydiveIntentDecision(
            action: evalCase.expectedAction,
            dictationText: evalCase.expectedAction == .dictate ? evalCase.refinedText : nil,
            requestSubmit: evalCase.expectedAction == .submitInput || (evalCase.expectedEffectiveSubmit && evalCase.workspace.mode == .guidedHotkey),
            targetWindowID: evalCase.expectedWindowID,
            targetTabIndex: evalCase.expectedTabIndex,
            targetConversationID: evalCase.expectedConversationID,
            sessionOperation: evalCase.expectedSessionOp,
            sessionParameter: evalCase.expectedSessionOp == .create ? evalCase.refinedText : nil,
            readingSource: evalCase.expectedReadingSource,
            readingStyle: evalCase.expectedAction == .readOutLoud ? .conciseSummary : nil,
            targetMode: evalCase.expectedTargetMode,
            overlayMessage: "Executed \(evalCase.expectedAction.rawValue)",
            reasoningSummary: "Matched \(evalCase.category) benchmark case \(evalCase.id)."
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let assistantJSON = String(decoding: try encoder.encode(targetDecision), as: UTF8.self)

        return ChatFineTuneExample(messages: [
            ChatFineTuneMessage(role: "system", content: systemPrompt),
            ChatFineTuneMessage(role: "user", content: userPrompt),
            ChatFineTuneMessage(role: "assistant", content: assistantJSON),
        ])
    }

    public static func buildVisionExample(from evalCase: VisionGroundingEvalCase) throws -> VisionFineTuneExample {
        let systemPrompt = """
        You are Skydive's compact visual grounding model (960x600 macOS window frames).
        Output ONLY valid JSON matching VisionGroundingOutput describing the focused app, whether an agent/dialog is waiting on the user, key visible text, and any visible error.
        """
        let userPrompt = """
        WORKSPACE SUMMARY: \(evalCase.workspaceSummary)
        QUESTION: \(evalCase.userQuestion)
        """
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let assistantJSON = String(decoding: try encoder.encode(evalCase.expectedOutput), as: UTF8.self)

        return VisionFineTuneExample(
            id: evalCase.id,
            image: evalCase.imageRelativePath,
            messages: [
                ChatFineTuneMessage(role: "system", content: systemPrompt),
                ChatFineTuneMessage(role: "user", content: userPrompt),
                ChatFineTuneMessage(role: "assistant", content: assistantJSON),
            ]
        )
    }

    public static func buildTranscriptionExample(from evalCase: TranscriptionEvalCase) -> TranscriptionFineTuneExample {
        TranscriptionFineTuneExample(
            id: evalCase.id,
            audioPath: evalCase.audioRelativePath,
            durationSec: evalCase.durationSeconds,
            initialPrompt: TechnicalVocabularyPromptBuilder.buildInitialPrompt(contextualStrings: evalCase.contextualVocabulary),
            rawHypothesis: evalCase.rawHypothesis,
            text: evalCase.expectedTranscript,
            domainTerms: evalCase.contextualVocabulary
        )
    }

    public static func buildVoiceExample(from evalCase: VoiceTTSEvalCase) -> VoiceTTSFineTuneExample {
        VoiceTTSFineTuneExample(
            id: evalCase.id,
            audioPath: evalCase.audioRelativePath,
            rawText: evalCase.rawTechnicalText,
            spokenText: evalCase.expectedSpokenPhoneticText,
            phonemeOverrides: evalCase.phonemeOverrides,
            rate: evalCase.speakingRate,
            style: evalCase.prosodyStyle
        )
    }

    /// Backwards-compatible merged Speech + LLM Control MLX-LM LoRA export (`train.jsonl` + `valid.jsonl`).
    public static func exportDataset(
        speechCases: [SpeechRefinementEvalCase],
        controlCases: [ControlDecisionEvalCase],
        outputDirectory: URL,
        validationRatio: Double = 0.2,
        baseModel: String = "mlx-community/Qwen3-1.7B-4bit"
    ) throws -> FineTuneExportSummary {
        let speechExamples = try speechCases.map(buildSpeechExample)
        let controlExamples = try controlCases.map(buildControlExample)

        let (speechTrain, speechVal) = splitDeterministic(speechExamples, validationRatio: validationRatio)
        let (controlTrain, controlVal) = splitDeterministic(controlExamples, validationRatio: validationRatio)

        let allTrain = speechTrain + controlTrain
        let allValid = speechVal + controlVal

        try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)
        try GoldenBenchmarks.writeJSONL(allTrain, to: outputDirectory.appendingPathComponent("train.jsonl"))
        try GoldenBenchmarks.writeJSONL(allValid, to: outputDirectory.appendingPathComponent("valid.jsonl"))

        let adapterOut = outputDirectory.appendingPathComponent("adapters").path
        let loraCmd = """
        mlx_lm.lora \\
          --model \(baseModel) \\
          --train \\
          --data \(outputDirectory.path) \\
          --adapter-path \(adapterOut) \\
          --iters 300 \\
          --batch-size 4 \\
          --learning-rate 1e-4
        """

        let readme = buildCompactReadme(
            outputDirectory: outputDirectory,
            memoryProfile: .compact,
            counts: [
                ModalityExportCount(modality: .speech, trainCount: speechTrain.count, validCount: speechVal.count, directoryPath: outputDirectory.path),
                ModalityExportCount(modality: .llmControl, trainCount: controlTrain.count, validCount: controlVal.count, directoryPath: outputDirectory.path),
            ],
            baseLLMModel: baseModel
        )
        try readme.write(to: outputDirectory.appendingPathComponent("README_FINETUNE.md"), atomically: true, encoding: .utf8)

        return FineTuneExportSummary(
            outputDirectory: outputDirectory,
            trainCount: allTrain.count,
            validCount: allValid.count,
            speechExampleCount: speechExamples.count,
            controlExampleCount: controlExamples.count,
            mlxLoRACommand: loraCmd
        )
    }

    /// Exports small-footprint fine-tuning datasets across ALL 5 modalities (`vision`, `voice`,
    /// `speech`, `transcription`, `llm_control`) into per-modality subdirectories + `voice_lexicon.json`.
    public static func exportAllModalities(
        outputDirectory: URL,
        validationRatio: Double = 0.2,
        modalities: [FineTuneModality] = FineTuneModality.allCases,
        memoryProfile: MemoryFootprintProfile = .compact,
        speechCases: [SpeechRefinementEvalCase] = GoldenBenchmarks.defaultSpeechRefinementSuite(),
        controlCases: [ControlDecisionEvalCase] = GoldenBenchmarks.defaultControlDecisionSuite(),
        visionCases: [VisionGroundingEvalCase] = GoldenBenchmarks.defaultVisionGroundingSuite(),
        transcriptionCases: [TranscriptionEvalCase] = GoldenBenchmarks.defaultTranscriptionSuite(),
        voiceCases: [VoiceTTSEvalCase] = GoldenBenchmarks.defaultVoiceTTSSuite()
    ) throws -> MultiModalFineTuneSummary {
        try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)

        var counts: [ModalityExportCount] = []
        var lexiconPath: String?

        for modality in modalities {
            let modDir = outputDirectory.appendingPathComponent(modality.rawValue)
            try FileManager.default.createDirectory(at: modDir, withIntermediateDirectories: true)

            switch modality {
            case .speech:
                let examples = try speechCases.map(buildSpeechExample)
                let (train, valid) = splitDeterministic(examples, validationRatio: validationRatio)
                try GoldenBenchmarks.writeJSONL(train, to: modDir.appendingPathComponent("train.jsonl"))
                try GoldenBenchmarks.writeJSONL(valid, to: modDir.appendingPathComponent("valid.jsonl"))
                counts.append(ModalityExportCount(modality: .speech, trainCount: train.count, validCount: valid.count, directoryPath: modDir.path))

            case .llmControl:
                let examples = try controlCases.map(buildControlExample)
                let (train, valid) = splitDeterministic(examples, validationRatio: validationRatio)
                try GoldenBenchmarks.writeJSONL(train, to: modDir.appendingPathComponent("train.jsonl"))
                try GoldenBenchmarks.writeJSONL(valid, to: modDir.appendingPathComponent("valid.jsonl"))
                counts.append(ModalityExportCount(modality: .llmControl, trainCount: train.count, validCount: valid.count, directoryPath: modDir.path))

            case .vision:
                let examples = try visionCases.map(buildVisionExample)
                let (train, valid) = splitDeterministic(examples, validationRatio: validationRatio)
                try GoldenBenchmarks.writeJSONL(train, to: modDir.appendingPathComponent("train.jsonl"))
                try GoldenBenchmarks.writeJSONL(valid, to: modDir.appendingPathComponent("valid.jsonl"))
                counts.append(ModalityExportCount(modality: .vision, trainCount: train.count, validCount: valid.count, directoryPath: modDir.path))

            case .transcription:
                let curatedCases = transcriptionCases.filter { item in
                    let hasText = !item.expectedTranscript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    guard hasText else { return false }
                    return !item.isFlaggedCase || item.effectiveCurationStatus.isFineTuneEligible
                }
                let examples = curatedCases.map(buildTranscriptionExample)
                let (train, valid) = splitDeterministic(examples, validationRatio: validationRatio)
                try GoldenBenchmarks.writeJSONL(train, to: modDir.appendingPathComponent("train.jsonl"))
                try GoldenBenchmarks.writeJSONL(valid, to: modDir.appendingPathComponent("valid.jsonl"))
                counts.append(ModalityExportCount(modality: .transcription, trainCount: train.count, validCount: valid.count, directoryPath: modDir.path))

            case .voice:
                let examples = voiceCases.map(buildVoiceExample)
                let (train, valid) = splitDeterministic(examples, validationRatio: validationRatio)
                try GoldenBenchmarks.writeJSONL(train, to: modDir.appendingPathComponent("train.jsonl"))
                try GoldenBenchmarks.writeJSONL(valid, to: modDir.appendingPathComponent("valid.jsonl"))

                // Merge all developer phoneme overrides into a standalone lexicon usable immediately by TTS!
                var mergedLexicon: [String: String] = [:]
                for c in voiceCases {
                    for (k, v) in c.phonemeOverrides {
                        mergedLexicon[k] = v
                    }
                }
                let lexiconURL = modDir.appendingPathComponent("voice_lexicon.json")
                let enc = JSONEncoder()
                enc.outputFormatting = [.prettyPrinted, .sortedKeys]
                try enc.encode(mergedLexicon).write(to: lexiconURL)
                lexiconPath = lexiconURL.path
                counts.append(ModalityExportCount(modality: .voice, trainCount: train.count, validCount: valid.count, directoryPath: modDir.path))
            }
        }

        let readmeURL = outputDirectory.appendingPathComponent("README_FINETUNE.md")
        let readme = buildCompactReadme(
            outputDirectory: outputDirectory,
            memoryProfile: memoryProfile,
            counts: counts,
            baseLLMModel: memoryProfile == .compact ? "mlx-community/Qwen3-1.7B-4bit" : "mlx-community/Qwen3-4B-Instruct-2507-4bit"
        )
        try readme.write(to: readmeURL, atomically: true, encoding: .utf8)

        return MultiModalFineTuneSummary(
            outputDirectoryPath: outputDirectory.path,
            memoryProfile: memoryProfile,
            estimatedCombinedRAMMB: SmallFootprintModelCatalog.totalEstimatedMemoryMB(for: memoryProfile),
            modalityCounts: counts,
            lexiconPath: lexiconPath,
            readmePath: readmeURL.path
        )
    }

    private static func splitDeterministic<T>(_ items: [T], validationRatio: Double) -> (train: [T], valid: [T]) {
        guard items.count > 1 else { return (items, []) }
        let clampedRatio = min(max(validationRatio, 0.05), 0.5)
        let stride = max(2, Int((1.0 / clampedRatio).rounded()))
        var train: [T] = []
        var valid: [T] = []
        for (idx, item) in items.enumerated() {
            if idx % stride == 0 {
                valid.append(item)
            } else {
                train.append(item)
            }
        }
        if valid.isEmpty, let last = train.popLast() {
            valid.append(last)
        }
        return (train, valid)
    }

    private static func buildCompactReadme(
        outputDirectory: URL,
        memoryProfile: MemoryFootprintProfile,
        counts: [ModalityExportCount],
        baseLLMModel: String
    ) -> String {
        let recs = SmallFootprintModelCatalog.recommendations(for: memoryProfile)
        let budgetRows = recs.map { rec in
            "| `\(rec.modality.rawValue)` | `\(rec.recommendedModelID)` | ~\(rec.estimatedMemoryMB) MB | \(rec.residencyPolicy) |"
        }.joined(separator: "\n")

        let countRows = counts.map { c in
            "- **\(c.modality.displayName)**: \(c.trainCount) train / \(c.validCount) valid (`\(c.directoryPath)`)"
        }.joined(separator: "\n")

        return """
        # Skydive Small-Footprint Multi-Modal Fine-Tuning Bundle (`\(memoryProfile.rawValue)`)

        Combined estimated resident memory across all 5 modalities: **~\(SmallFootprintModelCatalog.totalEstimatedMemoryMB(for: memoryProfile)) MB** (designed to share your Mac peacefully with Xcode, Antigravity, Codex, Claude Code, and Docker).

        ## Compact Model Budget

        | Modality | Recommended Small Model | Est. RAM | Residency Policy |
        | --- | --- | --- | --- |
        \(budgetRows)

        ## Exported Splits

        \(countRows)

        ## Fine-Tuning Recipes (Apple Silicon MLX)

        ### 1. LLM Control & Speech Cleanup (Shared 1.7B 4-bit Backbone + LoRA Adapters)
        ```bash
        mlx_lm.lora --model \(baseLLMModel) --train --data \(outputDirectory.appendingPathComponent("llm_control").path) --adapter-path \(outputDirectory.appendingPathComponent("adapters/llm_control").path) --iters 300 --batch-size 4 --learning-rate 1e-4
        mlx_lm.lora --model \(baseLLMModel) --train --data \(outputDirectory.appendingPathComponent("speech").path) --adapter-path \(outputDirectory.appendingPathComponent("adapters/speech").path) --iters 300 --batch-size 4 --learning-rate 1e-4
        ```

        ### 2. Vision (Compact 500M VLM over 960x600 Window Captures)
        ```bash
        python3 -m mlx_vlm.lora --model mlx-community/SmolVLM2-500M-Video-Instruct-mlx --dataset \(outputDirectory.appendingPathComponent("vision").path) --output-path \(outputDirectory.appendingPathComponent("adapters/vision").path)
        ```

        ### 3. Transcription (Compact Whisper ASR LoRA / Custom Prompt Tuning)
        Use `\(outputDirectory.appendingPathComponent("transcription/train.jsonl").path)` (`audio_path`, `initial_prompt`, `text`) with `mlx-whisper` / HuggingFace Whisper LoRA (`whisper-large-v3-turbo-q4` or `whisper-small`).

        ### 4. Voice (Compact TTS Pronunciation & Prosody)
        Use `\(outputDirectory.appendingPathComponent("voice/voice_lexicon.json").path)` directly for zero-RAM pronunciation overrides and `\(outputDirectory.appendingPathComponent("voice/train.jsonl").path)` for `Kokoro-82M` / Piper prosody tuning.
        """
    }
}
