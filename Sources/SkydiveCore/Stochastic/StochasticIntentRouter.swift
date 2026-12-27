import Foundation

/// Routed decision combined with the deterministic safety verdict.
public struct RoutedSkydiveAction: Codable, Sendable, Equatable {
    public let decision: SkydiveIntentDecision
    public let safety: CommandSafetyVerdict
    public let usedOfflineFallback: Bool

    public init(
        decision: SkydiveIntentDecision,
        safety: CommandSafetyVerdict,
        usedOfflineFallback: Bool = false
    ) {
        self.decision = decision
        self.safety = safety
        self.usedOfflineFallback = usedOfflineFallback
    }
}

/// Deterministic post-decision guardrail enforcing Mode 1 vs Mode 2 submission semantics
/// and blocking accidental auto-execution of destructive shell commands.
public enum CommandSafetyPolicy {
    private static let destructivePatterns: [String] = [
        #"(?i)\brm\s+-[a-z]*r[a-z]*f\b"#,
        #"(?i)\brm\s+-[a-z]*f[a-z]*r\b"#,
        #"(?i)\brm\s+-rf\b"#,
        #"(?i)(^|\s|;|&&|\|\|)sudo\s+"#,
        #"(?i)\bmkfs(\.[a-z0-9]+)?\b"#,
        #"(?i)\bdd\s+if="#,
        #"(?i)\bgit\s+push\b[^\n]*(--force|-f\b)"#,
        #"(?i)\bgit\s+reset\s+--hard\b"#,
        #"(?i)>\s*/dev/(disk|rdisk|sda|nvme)"#,
        #"(?i)\bshutdown\b|\breboot\b|\bkillall\b"#,
    ]

    public static func containsDestructiveShellPattern(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        for pattern in destructivePatterns {
            if let regex = try? NSRegularExpression(pattern: pattern) {
                let range = NSRange(trimmed.startIndex..., in: trimmed)
                if regex.firstMatch(in: trimmed, range: range) != nil {
                    return true
                }
            }
        }
        return false
    }

    public static func enforce(
        decision: SkydiveIntentDecision,
        mode: InteractionMode,
        cursor: CursorContext
    ) -> CommandSafetyVerdict {
        switch decision.action {
        case .submitInput:
            // Explicit user command to press Enter / send staged text.
            return CommandSafetyVerdict(effectiveSubmit: true)

        case .dictate:
            let text = decision.dictationText ?? ""
            let wantsSubmit: Bool
            switch mode {
            case .guidedHotkey:
                // Mode 1 stages text by default; submits only when explicitly requested.
                wantsSubmit = decision.requestSubmit
            case .liveHandsFree:
                // Mode 2 auto-submits in terminal / Antigravity / agent prompt contexts,
                // and stages cleanly in general prose editors unless explicitly asked to submit.
                wantsSubmit = cursor.isTerminalOrAgentPrompt || decision.requestSubmit
            }

            if wantsSubmit && cursor.isTerminalOrAgentPrompt && containsDestructiveShellPattern(text) {
                return CommandSafetyVerdict(
                    effectiveSubmit: false,
                    blockedDestructiveCommand: true,
                    warningMessage: "Staged without pressing Enter: detected potentially destructive shell command."
                )
            }

            return CommandSafetyVerdict(effectiveSubmit: wantsSubmit)

        case .navigateTerminal, .interactGUI, .readOutLoud, .manageSession, .switchMode, .noOp:
            return CommandSafetyVerdict(effectiveSubmit: false)
        }
    }
}

/// Stochastic multimodal intent router that turns natural speech + live WorkspaceSnapshot
/// (active cursor, Terminal windows/tabs, Antigravity sessions, optional window screenshot)
/// into a strictly typed `SkydiveIntentDecision` via `SkydiveExecutionHarness`.
public struct StochasticIntentRouter: Sendable {
    private let harness: SkydiveExecutionHarness

    public init(
        backend: any StochasticModelBackend,
        contracts: any PromptContractProviding = CanonicalPromptContractRegistry.shared,
        validator: any SemanticValidating = DeterministicSemanticValidator(),
        budget: HarnessExecutionBudget = .default
    ) {
        self.harness = SkydiveExecutionHarness(
            backend: backend,
            contracts: contracts,
            validator: validator,
            budget: budget
        )
    }

    public func route(
        rawTranscript: String,
        refinedSpeech: RefinedSpeechResult,
        workspace: WorkspaceSnapshot,
        screenAttachment: ImageAttachmentPayload? = nil
    ) async -> RoutedSkydiveAction {
        await harness.routeIntent(
            rawTranscript: rawTranscript,
            refinedSpeech: refinedSpeech,
            workspace: workspace,
            screenAttachment: screenAttachment
        ).routed
    }

    public func routeWithSpan(
        rawTranscript: String,
        refinedSpeech: RefinedSpeechResult,
        workspace: WorkspaceSnapshot,
        screenAttachment: ImageAttachmentPayload? = nil
    ) async -> (routed: RoutedSkydiveAction, span: HarnessStepSpan) {
        await harness.routeIntent(
            rawTranscript: rawTranscript,
            refinedSpeech: refinedSpeech,
            workspace: workspace,
            screenAttachment: screenAttachment
        )
    }

    public static func formatWorkspaceForPrompt(_ workspace: WorkspaceSnapshot) -> String {
        CanonicalPromptContractRegistry.shared.formatWorkspaceSnapshot(workspace)
    }

    static func offlineFallbackDecision(
        refinedText: String,
        workspace: WorkspaceSnapshot
    ) -> SkydiveIntentDecision {
        let lower = refinedText.lowercased().trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespacesAndNewlines))
        if lower == "send it" || lower == "press enter" || lower == "submit" || lower == "run it" {
            return SkydiveIntentDecision(
                action: .submitInput,
                requestSubmit: true,
                overlayMessage: "Submit input (offline fallback)",
                reasoningSummary: "Offline fallback detected explicit submit command."
            )
        }
        if lower.contains("hands-free mode") || lower.contains("hands free mode") || lower.contains("live mode") {
            return SkydiveIntentDecision(
                action: .switchMode,
                targetMode: .liveHandsFree,
                overlayMessage: "Switch to Live · Hands-Free",
                reasoningSummary: "Offline fallback detected mode switch to liveHandsFree."
            )
        }
        if lower.contains("hotkey mode") || lower.contains("guided mode") {
            return SkydiveIntentDecision(
                action: .switchMode,
                targetMode: .guidedHotkey,
                overlayMessage: "Switch to Guided · Hotkey",
                reasoningSummary: "Offline fallback detected mode switch to guidedHotkey."
            )
        }
        return SkydiveIntentDecision(
            action: .dictate,
            dictationText: refinedText,
            requestSubmit: false,
            overlayMessage: "Dictated at cursor (offline fallback)",
            reasoningSummary: "No local LLM reachable; safely dictated refined text at active cursor."
        )
    }
}
