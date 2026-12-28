import Foundation
import FoundationModels

/// Unified JSON Schema descriptor shared across both Apple FoundationModels (`DynamicGenerationSchema`)
/// and OpenAI/LM Studio/MLX `response_format: json_schema` endpoints without requiring macro plugins.
public indirect enum JSONSchemaDescriptor: Sendable, Equatable {
    public struct PropertySpec: Sendable, Equatable {
        public let name: String
        public let description: String
        public let schema: JSONSchemaDescriptor
        public let isOptional: Bool

        public init(
            name: String,
            description: String,
            schema: JSONSchemaDescriptor,
            isOptional: Bool = false
        ) {
            self.name = name
            self.description = description
            self.schema = schema
            self.isOptional = isOptional
        }
    }

    case object(name: String, description: String, properties: [PropertySpec])
    case string(description: String? = nil)
    case enumStrings(name: String, description: String, values: [String])
    case boolean(description: String? = nil)
    case integer(description: String? = nil)
    case number(description: String? = nil)
    case array(item: JSONSchemaDescriptor, description: String? = nil)

    /// Converts this descriptor into a standard JSON Schema dictionary for OpenAI/LM Studio/MLX APIs.
    public func toJSONObject() -> [String: Any] {
        switch self {
        case .object(_, let description, let properties):
            var propsDict: [String: Any] = [:]
            var required: [String] = []
            for prop in properties {
                var propObj = prop.schema.toJSONObject()
                if propObj["description"] == nil && !prop.description.isEmpty {
                    propObj["description"] = prop.description
                }
                if prop.isOptional {
                    if let baseType = propObj["type"] as? String {
                        propObj["type"] = [baseType, "null"]
                    }
                } else {
                    required.append(prop.name)
                }
                propsDict[prop.name] = propObj
            }
            var obj: [String: Any] = [
                "type": "object",
                "properties": propsDict,
                "additionalProperties": false,
            ]
            if !description.isEmpty {
                obj["description"] = description
            }
            if !required.isEmpty {
                obj["required"] = required
            }
            return obj

        case .string(let description):
            var obj: [String: Any] = ["type": "string"]
            if let description, !description.isEmpty { obj["description"] = description }
            return obj

        case .enumStrings(_, let description, let values):
            var obj: [String: Any] = [
                "type": "string",
                "enum": values,
            ]
            if !description.isEmpty { obj["description"] = description }
            return obj

        case .boolean(let description):
            var obj: [String: Any] = ["type": "boolean"]
            if let description, !description.isEmpty { obj["description"] = description }
            return obj

        case .integer(let description):
            var obj: [String: Any] = ["type": "integer"]
            if let description, !description.isEmpty { obj["description"] = description }
            return obj

        case .number(let description):
            var obj: [String: Any] = ["type": "number"]
            if let description, !description.isEmpty { obj["description"] = description }
            return obj

        case .array(let item, let description):
            var obj: [String: Any] = [
                "type": "array",
                "items": item.toJSONObject(),
            ]
            if let description, !description.isEmpty { obj["description"] = description }
            return obj
        }
    }

    /// Converts this descriptor into Apple's native `FoundationModels.GenerationSchema` via `DynamicGenerationSchema`.
    public func toFoundationModelsSchema() throws -> GenerationSchema {
        let root = buildDynamicSchema()
        return try GenerationSchema(root: root, dependencies: [])
    }

    private func buildDynamicSchema() -> DynamicGenerationSchema {
        switch self {
        case .object(let name, let description, let properties):
            let fmProperties = properties.map { prop in
                DynamicGenerationSchema.Property(
                    name: prop.name,
                    description: prop.description,
                    schema: prop.schema.buildDynamicSchema(),
                    isOptional: prop.isOptional
                )
            }
            return DynamicGenerationSchema(
                name: name,
                description: description,
                properties: fmProperties
            )

        case .string:
            return DynamicGenerationSchema(type: String.self)

        case .enumStrings(let name, let description, let values):
            return DynamicGenerationSchema(name: name, description: description, anyOf: values)

        case .boolean:
            return DynamicGenerationSchema(type: Bool.self)

        case .integer:
            return DynamicGenerationSchema(type: Int.self)

        case .number:
            return DynamicGenerationSchema(type: Double.self)

        case .array(let item, _):
            return DynamicGenerationSchema(arrayOf: item.buildDynamicSchema())
        }
    }
}

/// Canonical protocol for every structured stochastic output across Skydive.
public protocol StructuredGenerable: Codable, Sendable {
    static var schemaName: String { get }
    static var schemaDescriptor: JSONSchemaDescriptor { get }
}

// MARK: - 1. Speech Refinement Schema (Filler Removal & Clarity)

public struct SpeechRefinementOutput: StructuredGenerable, Equatable {
    public var isMeaningfulSpeech: Bool
    public var cleanedText: String
    public var removedFillersCount: Int
    public var detectedSelfCorrection: Bool

    public init(
        isMeaningfulSpeech: Bool,
        cleanedText: String,
        removedFillersCount: Int = 0,
        detectedSelfCorrection: Bool = false
    ) {
        self.isMeaningfulSpeech = isMeaningfulSpeech
        self.cleanedText = cleanedText
        self.removedFillersCount = removedFillersCount
        self.detectedSelfCorrection = detectedSelfCorrection
    }

    public static let schemaName = "SpeechRefinementOutput"

    public static let schemaDescriptor: JSONSchemaDescriptor = .object(
        name: "SpeechRefinementOutput",
        description: "Faithfully cleaned dictation text with fillers and stutters removed.",
        properties: [
            .init(
                name: "isMeaningfulSpeech",
                description: "False if the utterance is empty, ambient noise, or purely filler words with no real content.",
                schema: .boolean()
            ),
            .init(
                name: "cleanedText",
                description: "Coherent, clear, properly punctuated text preserving the speaker's intent. Empty string if isMeaningfulSpeech is false.",
                schema: .string()
            ),
            .init(
                name: "removedFillersCount",
                description: "Approximate number of filler words or stuttered fragments removed.",
                schema: .integer()
            ),
            .init(
                name: "detectedSelfCorrection",
                description: "True if the speaker corrected themselves mid-utterance and only the final intended phrasing was kept.",
                schema: .boolean()
            ),
        ]
    )
}

// MARK: - 2. Multimodal Intent Routing Schema

public enum IntentActionKind: String, Codable, Sendable, CaseIterable {
    case dictate
    case submitInput = "submit_input"
    case navigateTerminal = "navigate_terminal"
    case interactGUI = "interact_gui"
    case readOutLoud = "read_out_loud"
    case manageSession = "manage_session"
    case switchMode = "switch_mode"
    case noOp = "no_op"
}

public enum SessionOperationKind: String, Codable, Sendable, CaseIterable {
    case openInTerminal = "open_in_terminal"
    case create
    case pin
    case unpin
    case star
    case archive
    case rename
}

public enum ReadingSourceKind: String, Codable, Sendable, CaseIterable {
    case selectedText = "selected_text"
    case activeTerminal = "active_terminal"
    case matchedSession = "matched_session"
    case allSessionsOverview = "all_sessions_overview"
}

public enum ReadingStyleKind: String, Codable, Sendable, CaseIterable {
    case conciseSummary = "concise_summary"
    case verbatimExcerpt = "verbatim_excerpt"
}

public struct SkydiveIntentDecision: StructuredGenerable, Equatable {
    public var action: IntentActionKind
    public var dictationText: String?
    public var requestSubmit: Bool
    public var targetWindowID: Int?
    public var targetTabIndex: Int?
    public var targetConversationID: String?
    public var sessionOperation: SessionOperationKind?
    public var sessionParameter: String?
    public var readingSource: ReadingSourceKind?
    public var readingStyle: ReadingStyleKind?
    public var targetMode: InteractionMode?
    public var targetGUIElementID: String?
    public var guiOperation: GUIActionOperation?
    public var overlayMessage: String
    public var reasoningSummary: String

    public init(
        action: IntentActionKind,
        dictationText: String? = nil,
        requestSubmit: Bool = false,
        targetWindowID: Int? = nil,
        targetTabIndex: Int? = nil,
        targetConversationID: String? = nil,
        sessionOperation: SessionOperationKind? = nil,
        sessionParameter: String? = nil,
        readingSource: ReadingSourceKind? = nil,
        readingStyle: ReadingStyleKind? = nil,
        targetMode: InteractionMode? = nil,
        targetGUIElementID: String? = nil,
        guiOperation: GUIActionOperation? = nil,
        overlayMessage: String = "",
        reasoningSummary: String = ""
    ) {
        self.action = action
        self.dictationText = dictationText
        self.requestSubmit = requestSubmit
        self.targetWindowID = targetWindowID
        self.targetTabIndex = targetTabIndex
        self.targetConversationID = targetConversationID
        self.sessionOperation = sessionOperation
        self.sessionParameter = sessionParameter
        self.readingSource = readingSource
        self.readingStyle = readingStyle
        self.targetMode = targetMode
        self.targetGUIElementID = targetGUIElementID
        self.guiOperation = guiOperation
        self.overlayMessage = overlayMessage
        self.reasoningSummary = reasoningSummary
    }

    public static let schemaName = "SkydiveIntentDecision"

    public static let schemaDescriptor: JSONSchemaDescriptor = .object(
        name: "SkydiveIntentDecision",
        description: "Structured desktop, dictation, navigation, reading, or Antigravity session action decision.",
        properties: [
            .init(
                name: "action",
                description: "Primary action to execute.",
                schema: .enumStrings(
                    name: "IntentActionKind",
                    description: "Kind of action.",
                    values: IntentActionKind.allCases.map(\.rawValue)
                )
            ),
            .init(
                name: "dictationText",
                description: "Polished text to type at the current cursor when action is dictate.",
                schema: .string(),
                isOptional: true
            ),
            .init(
                name: "requestSubmit",
                description: "True if the user explicitly asked to send/submit/press Enter/run, or if liveHandsFree auto-submit applies.",
                schema: .boolean()
            ),
            .init(
                name: "targetWindowID",
                description: "Matched Terminal/app windowID to focus when navigating.",
                schema: .integer(),
                isOptional: true
            ),
            .init(
                name: "targetTabIndex",
                description: "1-based tab index within targetWindowID if applicable.",
                schema: .integer(),
                isOptional: true
            ),
            .init(
                name: "targetConversationID",
                description: "Matched Antigravity conversation ID for reading or session management.",
                schema: .string(),
                isOptional: true
            ),
            .init(
                name: "sessionOperation",
                description: "Antigravity session operation when action is manage_session.",
                schema: .enumStrings(
                    name: "SessionOperationKind",
                    description: "Session mutation or launch action.",
                    values: SessionOperationKind.allCases.map(\.rawValue)
                ),
                isOptional: true
            ),
            .init(
                name: "sessionParameter",
                description: "Title, prompt, or rename value for manage_session.",
                schema: .string(),
                isOptional: true
            ),
            .init(
                name: "readingSource",
                description: "Source content to read aloud when action is read_out_loud.",
                schema: .enumStrings(
                    name: "ReadingSourceKind",
                    description: "Which source to read aloud.",
                    values: ReadingSourceKind.allCases.map(\.rawValue)
                ),
                isOptional: true
            ),
            .init(
                name: "readingStyle",
                description: "Whether to give a concise spoken briefing or read a verbatim excerpt.",
                schema: .enumStrings(
                    name: "ReadingStyleKind",
                    description: "Spoken reading style.",
                    values: ReadingStyleKind.allCases.map(\.rawValue)
                ),
                isOptional: true
            ),
            .init(
                name: "targetMode",
                description: "Target interaction mode when action is switch_mode.",
                schema: .enumStrings(
                    name: "InteractionMode",
                    description: "Skydive interaction mode.",
                    values: InteractionMode.allCases.map(\.rawValue)
                ),
                isOptional: true
            ),
            .init(
                name: "targetGUIElementID",
                description: "Matched GUI element ID (e.g., ax-3 or ocr-1) from WorkspaceSnapshot.guiElements when action is interact_gui.",
                schema: .string(),
                isOptional: true
            ),
            .init(
                name: "guiOperation",
                description: "GUI operation to perform on targetGUIElementID when action is interact_gui.",
                schema: .enumStrings(
                    name: "GUIActionOperation",
                    description: "GUI interaction operation.",
                    values: GUIActionOperation.allCases.map(\.rawValue)
                ),
                isOptional: true
            ),
            .init(
                name: "overlayMessage",
                description: "Short user-visible HUD confirmation badge (max 10 words).",
                schema: .string()
            ),
            .init(
                name: "reasoningSummary",
                description: "One-sentence explanation of how this decision was chosen.",
                schema: .string()
            ),
        ]
    )
}

// MARK: - 3. Stochastic Content Reading Schema

public struct ReadingSynthesisOutput: StructuredGenerable, Equatable {
    public var spokenText: String
    public var headline: String
    public var hasUrgentQuestionOrError: Bool

    public init(
        spokenText: String,
        headline: String,
        hasUrgentQuestionOrError: Bool = false
    ) {
        self.spokenText = spokenText
        self.headline = headline
        self.hasUrgentQuestionOrError = hasUrgentQuestionOrError
    }

    public static let schemaName = "ReadingSynthesisOutput"

    public static let schemaDescriptor: JSONSchemaDescriptor = .object(
        name: "ReadingSynthesisOutput",
        description: "Natural ear-friendly spoken summary or verbatim excerpt for TTS playback.",
        properties: [
            .init(
                name: "spokenText",
                description: "Clean, conversational text ready to be spoken aloud without raw markdown symbols or ANSI codes.",
                schema: .string()
            ),
            .init(
                name: "headline",
                description: "Short HUD headline summarizing what is being read.",
                schema: .string()
            ),
            .init(
                name: "hasUrgentQuestionOrError",
                description: "True if the source contains a blocking question, prompt waiting for approval, or error.",
                schema: .boolean()
            ),
        ]
    )
}

// MARK: - 4. Compact VLM Vision Grounding Schema

public struct VisionGroundingOutput: StructuredGenerable, Equatable {
    public var focusedAppSummary: String
    public var detectedWaitingPromptOrQuestion: Bool
    public var suggestedTargetText: String
    public var visibleErrorSummary: String?

    public init(
        focusedAppSummary: String,
        detectedWaitingPromptOrQuestion: Bool = false,
        suggestedTargetText: String = "",
        visibleErrorSummary: String? = nil
    ) {
        self.focusedAppSummary = focusedAppSummary
        self.detectedWaitingPromptOrQuestion = detectedWaitingPromptOrQuestion
        self.suggestedTargetText = suggestedTargetText
        self.visibleErrorSummary = visibleErrorSummary
    }

    public static let schemaName = "VisionGroundingOutput"

    public static let schemaDescriptor: JSONSchemaDescriptor = .object(
        name: "VisionGroundingOutput",
        description: "Structured visual grounding extracted by a compact VLM from a macOS window screenshot.",
        properties: [
            .init(
                name: "focusedAppSummary",
                description: "Short description of what application, pane, or terminal state is visible.",
                schema: .string()
            ),
            .init(
                name: "detectedWaitingPromptOrQuestion",
                description: "True if an agent, dialog, or terminal prompt is visibly waiting for user input or approval.",
                schema: .boolean()
            ),
            .init(
                name: "suggestedTargetText",
                description: "Key visible text, dialog question, or active cursor label extracted from the screenshot.",
                schema: .string()
            ),
            .init(
                name: "visibleErrorSummary",
                description: "Short summary of any visible compiler/test/runtime error, or null if none.",
                schema: .string(),
                isOptional: true
            ),
        ]
    )
}

// MARK: - 5. Tier-3 Set-of-Marks VLM GUI Grounding Schema

public struct GUIVisionGroundingOutput: StructuredGenerable, Equatable {
    public var selectedMarkID: String?
    public var confidence: Double
    public var reasoning: String

    public init(
        selectedMarkID: String? = nil,
        confidence: Double = 0.0,
        reasoning: String = ""
    ) {
        self.selectedMarkID = selectedMarkID
        self.confidence = confidence
        self.reasoning = reasoning
    }

    public static let schemaName = "GUIVisionGroundingOutput"

    public static let schemaDescriptor: JSONSchemaDescriptor = .object(
        name: "GUIVisionGroundingOutput",
        description: "Selects the discrete Set-of-Marks tag ID (e.g. '1', '2') on an annotated macOS window screenshot.",
        properties: [
            .init(
                name: "selectedMarkID",
                description: "Numeric tag ID drawn on the target UI element, or null if no element matches.",
                schema: .string(),
                isOptional: true
            ),
            .init(
                name: "confidence",
                description: "Confidence in [0.0, 1.0].",
                schema: .number()
            ),
            .init(
                name: "reasoning",
                description: "One-sentence explanation of why that Set-of-Marks tag matches the user request.",
                schema: .string()
            ),
        ]
    )
}

// MARK: - 6. LLM-Generated Window Context Summary Schema (for ASR & Cleanup Context)

public struct WindowContextSummaryOutput: StructuredGenerable, Equatable {
    public var asrInitialContext: String
    public var keyTerms: [String]
    public var topicSummary: String

    public init(
        asrInitialContext: String = "",
        keyTerms: [String] = [],
        topicSummary: String = ""
    ) {
        self.asrInitialContext = asrInitialContext
        self.keyTerms = keyTerms
        self.topicSummary = topicSummary
    }

    public static let empty = WindowContextSummaryOutput()

    public static let schemaName = "WindowContextSummaryOutput"

    public static let schemaDescriptor: JSONSchemaDescriptor = .object(
        name: "WindowContextSummaryOutput",
        description: "Concise natural-prose summary of the active window and exact technical terms to prime speech recognition.",
        properties: [
            .init(
                name: "asrInitialContext",
                description: "1-2 concise natural-prose sentences (20-45 words, <=60 tokens) in the register/topic of the active window that naturally embed exact active technical terms, symbols, and identifiers. No markdown or meta-commentary.",
                schema: .string()
            ),
            .init(
                name: "keyTerms",
                description: "Up to 16 exact-cased domain terms, acronyms, symbols, or identifiers visible in the window.",
                schema: .array(item: .string())
            ),
            .init(
                name: "topicSummary",
                description: "Short 1-line summary of the active task or conversation.",
                schema: .string()
            ),
        ]
    )
}
