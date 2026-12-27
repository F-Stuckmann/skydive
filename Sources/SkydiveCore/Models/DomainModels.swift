import Foundation

/// The two switchable Skydive voice & dictation interaction modes.
public enum InteractionMode: String, Codable, Sendable, CaseIterable, Equatable {
    /// Mode 1: Global hotkey toggle; stages polished dictation at the cursor without pressing Return
    /// unless the user explicitly asks to submit/send/run.
    case guidedHotkey = "guided_hotkey"

    /// Mode 2: Continuous hands-free listening with VAD barge-in; auto-submits prompts in
    /// terminal/agent inputs (subject to CommandSafetyPolicy).
    case liveHandsFree = "live_hands_free"

    public var displayName: String {
        switch self {
        case .guidedHotkey:
            return "Guided · Hotkey"
        case .liveHandsFree:
            return "Live · Hands-Free"
        }
    }

    public var shortDescription: String {
        switch self {
        case .guidedHotkey:
            return "Hotkey toggle · Stages text at cursor · Submit on command"
        case .liveHandsFree:
            return "Continuous VAD + barge-in · Auto-submit terminal prompts"
        }
    }

    public var toggled: InteractionMode {
        self == .guidedHotkey ? .liveHandsFree : .guidedHotkey
    }
}

/// Controls whether transcribed speech is always inserted directly at the active cursor
/// or routed through the full desktop/terminal/session agent intent router.
public enum DictationDeliveryMode: String, Codable, Sendable, CaseIterable, Equatable {
    /// Universal cursor dictation: cleans up speech and inserts directly wherever the cursor is
    /// across any macOS application, without triggering agent/terminal navigation commands.
    case directCursorDictation = "direct_cursor_dictation"

    /// Full agent mode: routes utterances between cursor dictation, terminal navigation,
    /// GUI interaction, Antigravity session control, and spoken briefings.
    case agentAndDictation = "agent_and_dictation"

    public var displayName: String {
        switch self {
        case .directCursorDictation:
            return "Direct Dictation (Cursor)"
        case .agentAndDictation:
            return "Agent + Dictation"
        }
    }
}

/// Platform-neutral sendable rectangle for screen/window/element coordinates.
public struct CodableRect: Codable, Sendable, Equatable, Hashable {
    public var x: Double
    public var y: Double
    public var width: Double
    public var height: Double

    public init(x: Double, y: Double, width: Double, height: Double) {
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    }

    public var isEmpty: Bool {
        width <= 0 || height <= 0
    }

    public var centerX: Double { x + width * 0.5 }
    public var centerY: Double { y + height * 0.5 }

    public func contains(x px: Double, y py: Double) -> Bool {
        guard !isEmpty else { return false }
        return px >= x && px <= (x + width) && py >= y && py <= (y + height)
    }

    public func intersectionOverUnion(with other: CodableRect) -> Double {
        guard !isEmpty && !other.isEmpty else { return 0.0 }
        let ix1 = max(x, other.x)
        let iy1 = max(y, other.y)
        let ix2 = min(x + width, other.x + other.width)
        let iy2 = min(y + height, other.y + other.height)
        let iw = max(0.0, ix2 - ix1)
        let ih = max(0.0, iy2 - iy1)
        let inter = iw * ih
        if inter <= 0 { return 0.0 }
        let union = (width * height) + (other.width * other.height) - inter
        return union > 0 ? (inter / union) : 0.0
    }
}

/// Which perception tier produced a `GUIElementSnapshot` in Skydive's 3-Tier macOS GUI pipeline.
public enum GUIGroundingSource: String, Codable, Sendable, CaseIterable, Equatable {
    /// Tier 1: Native macOS Accessibility semantic tree (`AXUIElement`, <2 ms, 0 MB model RAM).
    case accessibilityTree = "ax_tree"
    /// Tier 2: Hardware-accelerated macOS `Vision.framework` OCR (`VNRecognizeTextRequest` on ANE, ~10-18 ms, 0 MB VLM RAM).
    case visionFrameworkOCR = "vision_ocr"
    /// Tier 3: Lazy compact VLM grounding over Set-of-Marks (`[1], [2], ...`) annotated window frame.
    case vlmSetOfMarks = "vlm_som"
}

/// Supported deterministic GUI actuation operations.
public enum GUIActionOperation: String, Codable, Sendable, CaseIterable, Equatable {
    case click
    case doubleClick = "double_click"
    case rightClick = "right_click"
    case focus
    case setValue = "set_value"
    case scrollDown = "scroll_down"
    case scrollUp = "scroll_up"
}

/// Unified text-addressable representation of an on-screen macOS GUI control from Tier 1 (AX),
/// Tier 2 (Vision OCR), or Tier 3 (VLM Set-of-Marks).
public struct GUIElementSnapshot: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var role: String
    public var label: String
    public var valuePreview: String
    public var bounds: CodableRect
    public var isEnabled: Bool
    public var isFocused: Bool
    public var supportedActions: [String]
    public var source: GUIGroundingSource
    public var confidence: Double

    public init(
        id: String,
        role: String,
        label: String,
        valuePreview: String = "",
        bounds: CodableRect,
        isEnabled: Bool = true,
        isFocused: Bool = false,
        supportedActions: [String] = [],
        source: GUIGroundingSource = .accessibilityTree,
        confidence: Double = 1.0
    ) {
        self.id = id
        self.role = role
        self.label = label
        self.valuePreview = valuePreview
        self.bounds = bounds
        self.isEnabled = isEnabled
        self.isFocused = isFocused
        self.supportedActions = supportedActions
        self.source = source
        self.confidence = confidence
    }
}

/// Canonical identity of whichever macOS application/window/tab currently holds user focus.
/// Normalizes transient CLI spinner glyphs out of `windowTitle` and optionally includes `windowBounds`
/// Canonical target identity used to detect genuine focus switches (app, window, tab, or bounds)
/// across macOS without losing dictation on in-place title updates (Terminal subprocess transitions,
/// CLI spinners, OSC title updates, unread counters, or window resizes).
public struct FocusTargetIdentity: Codable, Sendable, Equatable, Hashable {
    public var bundleIdentifier: String
    public var appName: String
    public var windowTitle: String
    public var isTerminalOrAgentPrompt: Bool
    public var windowBounds: CodableRect?
    /// Immutable macOS CoreGraphics window number (`CGWindowID`) when available from `AXCursorInspector`.
    public var windowID: Int?
    /// 1-based active tab index within the focused window when observable via `AXTabGroup`
    /// (or `1` for native single-tab Terminal.app windows).
    public var selectedTabIndex: Int?
    /// Total tab count within the focused window when observable (detects Cmd+T new tab / tab close).
    public var tabCount: Int?

    public init(
        bundleIdentifier: String = "",
        appName: String = "Unknown",
        windowTitle: String = "",
        isTerminalOrAgentPrompt: Bool = false,
        windowBounds: CodableRect? = nil,
        windowID: Int? = nil,
        selectedTabIndex: Int? = nil,
        tabCount: Int? = nil
    ) {
        self.bundleIdentifier = bundleIdentifier
        self.appName = appName
        self.windowTitle = Self.normalizeWindowTitle(windowTitle, isTerminal: isTerminalOrAgentPrompt)
        self.isTerminalOrAgentPrompt = isTerminalOrAgentPrompt
        self.windowBounds = windowBounds.flatMap { $0.isEmpty ? nil : $0 }
        self.windowID = windowID
        self.selectedTabIndex = selectedTabIndex
        self.tabCount = tabCount
    }

    private enum CanonicalComparisonKey: Hashable {
        /// Strongest OS-native identity: exact app + CoreGraphics window + tab slot.
        /// Immune to in-place subprocess chains, OSC title mutations, spinners, unread counts, and window moves/resizes.
        case osWindowAndTab(bundleID: String, windowID: Int, selectedTabIndex: Int, tabCount: Int)
        /// OS window identity when tab bar structure is not exposed (e.g. Electron / VS Code / Ghostty).
        /// Immune to window moves/resizes and volatile title suffixes while still detecting editor/tab title switches.
        case osWindowAndTitle(bundleID: String, windowID: Int, normalizedTitle: String)
        /// Legacy/mock fallback when no `CGWindowID` is available.
        case titleAndBounds(bundleID: String, normalizedTitle: String, isTerminal: Bool, windowBounds: CodableRect?)
    }

    private var canonicalKey: CanonicalComparisonKey {
        if let windowID, let selectedTabIndex, let tabCount {
            return .osWindowAndTab(
                bundleID: bundleIdentifier,
                windowID: windowID,
                selectedTabIndex: selectedTabIndex,
                tabCount: tabCount
            )
        }
        if let windowID {
            return .osWindowAndTitle(
                bundleID: bundleIdentifier,
                windowID: windowID,
                normalizedTitle: windowTitle
            )
        }
        return .titleAndBounds(
            bundleID: bundleIdentifier,
            normalizedTitle: windowTitle,
            isTerminal: isTerminalOrAgentPrompt,
            windowBounds: windowBounds
        )
    }

    public static func == (lhs: FocusTargetIdentity, rhs: FocusTargetIdentity) -> Bool {
        lhs.canonicalKey == rhs.canonicalKey
    }

    public func hash(into hasher: inout Hasher) {
        hasher.combine(canonicalKey)
    }

    /// Strips braille/star CLI spinner glyphs (`U+2800..U+28FF`, `✵`, `✳`, `✶`..`✽`, `✦`, `✧`, `◐`..`◒`),
    /// transient editor/status glyphs (`●`, `•`, `○`, `◉`, `⏳`, `✓`, `✔`, `✗`, `⚡`), leading unread
    /// badge prefixes (`(3) `, `[2] `), trailing terminal grid dimensions (`— 114×38`), and volatile
    /// macOS Terminal active-process/subprocess chains (`▸ Python`, `▸ ssh`, `▸ osascript`, and trailing
    /// active-process segments in 3+-part terminal titles) so background CLI tool runs never trigger
    /// false focus switches that drop active dictation.
    public static func normalizeWindowTitle(_ raw: String, isTerminal: Bool = false) -> String {
        guard !raw.isEmpty else { return "" }
        let transientGlyphs: Set<UInt32> = [
            0x25CF, // ● BLACK CIRCLE (VS Code / macOS unsaved-dot indicator)
            0x2022, // • BULLET
            0x25CB, // ○ WHITE CIRCLE
            0x25C9, // ◉ FISHEYE
            0x25CE, // ◎ BULLSEYE
            0x25D0, // ◐ CIRCLE WITH LEFT HALF BLACK
            0x25D1, // ◑ CIRCLE WITH RIGHT HALF BLACK
            0x25D2, // ◒ CIRCLE WITH LOWER HALF BLACK
            0x25D3, // ◓ CIRCLE WITH UPPER HALF BLACK
            0x23F3, // ⏳ HOURGLASS NOT DONE
            0x231B, // ⌛ HOURGLASS DONE
            0x2713, // ✓ CHECK MARK
            0x2714, // ✔ HEAVY CHECK MARK
            0x2717, // ✗ BALLOT X
            0x2718, // ✘ HEAVY BALLOT X
            0x26A1, // ⚡ HIGH VOLTAGE
            0x1F504, // 🔄 ANTICLOCKWISE ARROWS
            // Dingbat / star CLI spinners used by Antigravity CLI, Claude Code, Codex, etc.
            0x2722, // ✢
            0x2723, // ✣
            0x2724, // ✤
            0x2725, // ✥
            0x2726, // ✦
            0x2727, // ✧
            0x2733, // ✳
            0x2734, // ✴
            0x2735, // ✵
            0x2736, // ✶
            0x2737, // ✷
            0x2738, // ✸
            0x2739, // ✹
            0x273A, // ✺
            0x273B, // ✻
            0x273D, // ✽
        ]
        let scalars = raw.unicodeScalars.filter { scalar in
            !(scalar.value >= 0x2800 && scalar.value <= 0x28FF)
                && !transientGlyphs.contains(scalar.value)
        }
        var stripped = String(String.UnicodeScalarView(scalars))

        // Strip leading unread/notification count badges like "(3) Slack" or "[12] Inbox"
        // only when meaningful title text follows.
        let withoutUnreadBadge = stripped.replacingOccurrences(
            of: #"^\s*[\(\[]\s*\d+\+?\s*[\)\]]\s+(?=\S)"#,
            with: "",
            options: .regularExpression
        )
        if !withoutUnreadBadge.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            stripped = withoutUnreadBadge
        }

        // Strip trailing macOS Terminal geometry suffixes like " — 120×40" or " - 92x55".
        let hadTerminalGeometry = stripped.range(
            of: #"\s*[—–-]\s*\d+\s*[×x]\s*\d+\s*$"#,
            options: .regularExpression
        ) != nil
        stripped = stripped.replacingOccurrences(
            of: #"\s*[—–-]\s*\d+\s*[×x]\s*\d+\s*$"#,
            with: "",
            options: .regularExpression
        )

        // Strip volatile macOS Terminal subprocess chains in the final title segment
        // (e.g. "— agy ▸ Python", "— agy ▸ ssh", "— codex resume ... ▸ codex").
        let hadSubprocessChain = stripped.range(
            of: #"\s*[▸▹▶]\s*[^—–]+$"#,
            options: .regularExpression
        ) != nil
        if hadSubprocessChain {
            stripped = stripped.replacingOccurrences(
                of: #"\s*[▸▹▶]\s*[^—–]+$"#,
                with: "",
                options: .regularExpression
            )
        }

        // For multi-segment macOS Terminal titles ("<dir> — <session/custom title> — <active process>"),
        // strip the trailing volatile active-process segment whenever 3+ em-dash segments exist
        // (e.g. "demo-job-queue — Antigravity CLI · Fix crashing worker — agy" ->
        //        "demo-job-queue — Antigravity CLI · Fix crashing worker").
        if isTerminal || hadTerminalGeometry || hadSubprocessChain {
            let parts = stripped
                .components(separatedBy: " — ")
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
            if parts.count >= 3 {
                stripped = parts.dropLast().joined(separator: " — ")
            }
        }

        return stripped
            .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public var isKnown: Bool {
        windowID != nil
            || !bundleIdentifier.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            || !windowTitle.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    public var sessionKey: String {
        switch canonicalKey {
        case .osWindowAndTab(let bundleID, let wid, let tabIdx, let count):
            return "\(bundleID)|win:\(wid)|tab:\(tabIdx)/\(count)"
        case .osWindowAndTitle(let bundleID, let wid, let title):
            return "\(bundleID)|win:\(wid)|\(title)"
        case .titleAndBounds(let bundleID, let title, _, let bounds):
            if let b = bounds {
                return "\(bundleID)|\(title)|\(Int(b.x.rounded())),\(Int(b.y.rounded())),\(Int(b.width.rounded()))x\(Int(b.height.rounded()))"
            }
            return "\(bundleID)|\(title)"
        }
    }

    public var displayLabel: String {
        let trimmedApp = appName.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedTitle = windowTitle.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedApp.isEmpty && trimmedApp != "Unknown" && !trimmedTitle.isEmpty {
            return "\(trimmedApp) · \(trimmedTitle)"
        }
        if !trimmedTitle.isEmpty { return trimmedTitle }
        if !trimmedApp.isEmpty { return trimmedApp }
        return "Unknown"
    }
}

/// Structural UI category inferred from Accessibility role, title, and surrounding context so
/// downstream LLM cleanup adapts formatting style without coupling to text delivery (`Cmd+V`).
public enum CursorInterfaceKind: String, Codable, Sendable, Equatable {
    case shellTerminal = "shell_terminal"
    case codeEditor = "code_editor"
    case chatComposer = "chat_composer"
    case proseDocument = "prose_document"
    case searchOrAddressBar = "search_or_address_bar"
    case generic = "generic"
}

/// Snapshot of the currently focused macOS application and text cursor element anywhere on the OS.
public struct CursorContext: Codable, Sendable, Equatable {
    public var appName: String
    public var bundleIdentifier: String
    public var windowTitle: String
    public var elementRole: String
    public var elementSubrole: String
    public var placeholder: String
    public var selectedText: String
    public var precedingText: String
    public var surroundingText: String
    public var interfaceKind: CursorInterfaceKind
    public var isEditable: Bool
    public var isTerminalOrAgentPrompt: Bool
    public var elementBounds: CodableRect?
    public var windowBounds: CodableRect?
    public var windowID: Int?
    public var selectedTabIndex: Int?
    public var tabCount: Int?

    public init(
        appName: String = "Unknown",
        bundleIdentifier: String = "",
        windowTitle: String = "",
        elementRole: String = "",
        elementSubrole: String = "",
        placeholder: String = "",
        selectedText: String = "",
        precedingText: String = "",
        isEditable: Bool = false,
        isTerminalOrAgentPrompt: Bool = false,
        elementBounds: CodableRect? = nil,
        windowBounds: CodableRect? = nil,
        windowID: Int? = nil,
        selectedTabIndex: Int? = nil,
        tabCount: Int? = nil,
        surroundingText: String = "",
        interfaceKind: CursorInterfaceKind? = nil
    ) {
        self.appName = appName
        self.bundleIdentifier = bundleIdentifier
        self.windowTitle = windowTitle
        self.elementRole = elementRole
        self.elementSubrole = elementSubrole
        self.placeholder = placeholder
        self.selectedText = selectedText
        self.precedingText = precedingText
        self.surroundingText = surroundingText
        self.isEditable = isEditable
        self.isTerminalOrAgentPrompt = isTerminalOrAgentPrompt
        self.elementBounds = elementBounds
        self.windowBounds = windowBounds
        self.windowID = windowID
        self.selectedTabIndex = selectedTabIndex
        self.tabCount = tabCount
        self.interfaceKind = interfaceKind ?? Self.inferInterfaceKind(
            bundleIdentifier: bundleIdentifier,
            windowTitle: windowTitle,
            elementRole: elementRole,
            elementSubrole: elementSubrole,
            placeholder: placeholder,
            hasSurroundingContext: !surroundingText.isEmpty
        )
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let appName = try c.decodeIfPresent(String.self, forKey: .appName) ?? "Unknown"
        let bundleIdentifier = try c.decodeIfPresent(String.self, forKey: .bundleIdentifier) ?? ""
        let windowTitle = try c.decodeIfPresent(String.self, forKey: .windowTitle) ?? ""
        let elementRole = try c.decodeIfPresent(String.self, forKey: .elementRole) ?? ""
        let elementSubrole = try c.decodeIfPresent(String.self, forKey: .elementSubrole) ?? ""
        let placeholder = try c.decodeIfPresent(String.self, forKey: .placeholder) ?? ""
        let selectedText = try c.decodeIfPresent(String.self, forKey: .selectedText) ?? ""
        let precedingText = try c.decodeIfPresent(String.self, forKey: .precedingText) ?? ""
        let surroundingText = try c.decodeIfPresent(String.self, forKey: .surroundingText) ?? ""
        let isEditable = try c.decodeIfPresent(Bool.self, forKey: .isEditable) ?? false
        let isTerminalOrAgentPrompt = try c.decodeIfPresent(Bool.self, forKey: .isTerminalOrAgentPrompt) ?? false
        let elementBounds = try c.decodeIfPresent(CodableRect.self, forKey: .elementBounds)
        let windowBounds = try c.decodeIfPresent(CodableRect.self, forKey: .windowBounds)
        let windowID = try c.decodeIfPresent(Int.self, forKey: .windowID)
        let selectedTabIndex = try c.decodeIfPresent(Int.self, forKey: .selectedTabIndex)
        let tabCount = try c.decodeIfPresent(Int.self, forKey: .tabCount)
        let decodedKind = try c.decodeIfPresent(CursorInterfaceKind.self, forKey: .interfaceKind)

        self.init(
            appName: appName,
            bundleIdentifier: bundleIdentifier,
            windowTitle: windowTitle,
            elementRole: elementRole,
            elementSubrole: elementSubrole,
            placeholder: placeholder,
            selectedText: selectedText,
            precedingText: precedingText,
            isEditable: isEditable,
            isTerminalOrAgentPrompt: isTerminalOrAgentPrompt,
            elementBounds: elementBounds,
            windowBounds: windowBounds,
            windowID: windowID,
            selectedTabIndex: selectedTabIndex,
            tabCount: tabCount,
            surroundingText: surroundingText,
            interfaceKind: decodedKind
        )
    }

    public var focusIdentity: FocusTargetIdentity {
        FocusTargetIdentity(
            bundleIdentifier: bundleIdentifier,
            appName: appName,
            windowTitle: windowTitle,
            isTerminalOrAgentPrompt: isTerminalOrAgentPrompt,
            windowBounds: windowBounds,
            windowID: windowID,
            selectedTabIndex: selectedTabIndex,
            tabCount: tabCount
        )
    }

    public static let terminalBundleIDs: Set<String> = [
        "com.apple.Terminal",
        "com.googlecode.iterm2",
        "com.mitchellh.ghostty",
        "com.github.wez.wezterm",
        "net.kovidgoyal.kitty",
        "dev.warp.Warp-Stable",
        "org.alacritty",
    ]

    public static func inferIsTerminalOrAgentPrompt(
        bundleIdentifier: String,
        windowTitle: String,
        elementRole: String,
        placeholder: String
    ) -> Bool {
        if terminalBundleIDs.contains(bundleIdentifier) {
            return true
        }
        let lowerTitle = windowTitle.lowercased()
        let lowerPlaceholder = placeholder.lowercased()
        let lowerRole = elementRole.lowercased()
        if lowerTitle.contains("antigravity") || lowerTitle.contains("agy") {
            return true
        }
        if lowerPlaceholder.contains("ask anything")
            || lowerPlaceholder.contains("message")
            || lowerPlaceholder.contains("prompt")
            || lowerPlaceholder.contains("command")
        {
            return true
        }
        if (bundleIdentifier == "com.microsoft.VSCode" || bundleIdentifier == "com.todesktop.230313mzl4w4u92")
            && (lowerRole.contains("terminal") || lowerTitle.contains("terminal"))
        {
            return true
        }
        return false
    }

    private static let chatComposerBundleIDs: Set<String> = [
        "com.google.antigravity",
        "com.tinyspeck.slackmacgap",
        "net.whatsapp.WhatsApp",
        "ru.keepcoder.Telegram",
        "com.hnc.Discord",
        "com.openai.chat",
        "com.anthropic.claudefordesktop",
    ]

    private static let codeEditorBundleIDs: Set<String> = [
        "com.apple.dt.Xcode",
        "com.microsoft.VSCode",
        "com.todesktop.230313mzl4w4u92",
    ]

    private static let codeFileExtensions: [String] = [
        ".swift", ".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go",
        ".c", ".cc", ".cpp", ".h", ".hpp", ".m", ".mm", ".java",
        ".kt", ".json", ".yaml", ".yml", ".toml", ".sh", ".sql", ".md",
    ]

    public static func inferInterfaceKind(
        bundleIdentifier: String,
        windowTitle: String,
        elementRole: String,
        elementSubrole: String = "",
        placeholder: String = "",
        hasSurroundingContext: Bool = false
    ) -> CursorInterfaceKind {
        let lowerTitle = windowTitle.lowercased()
        let lowerRole = elementRole.lowercased()
        let lowerSubrole = elementSubrole.lowercased()
        let lowerPlaceholder = placeholder.lowercased()

        if terminalBundleIDs.contains(bundleIdentifier)
            || lowerRole.contains("terminal")
            || ((bundleIdentifier == "com.microsoft.VSCode" || bundleIdentifier == "com.todesktop.230313mzl4w4u92")
                && lowerTitle.contains("terminal"))
        {
            return .shellTerminal
        }

        if elementRole == "AXSearchField"
            || elementRole == "AXComboBox"
            || elementSubrole == "AXSearchField"
            || lowerSubrole.contains("search")
            || lowerPlaceholder.contains("search")
            || lowerPlaceholder.contains("address")
            || lowerPlaceholder.contains("url")
            || lowerPlaceholder.contains("filter")
        {
            return .searchOrAddressBar
        }

        if codeEditorBundleIDs.contains(bundleIdentifier)
            || bundleIdentifier.hasPrefix("com.jetbrains.")
            || codeFileExtensions.contains(where: { lowerTitle.contains($0) })
        {
            return .codeEditor
        }

        if chatComposerBundleIDs.contains(bundleIdentifier)
            || lowerPlaceholder.contains("ask anything")
            || lowerPlaceholder.contains("message")
            || lowerPlaceholder.contains("prompt")
            || lowerPlaceholder.contains("reply")
            || lowerPlaceholder.contains("chat")
            || lowerPlaceholder.contains("comment")
            || (hasSurroundingContext && elementRole == "AXTextArea")
        {
            return .chatComposer
        }

        if elementRole == "AXTextArea" || elementRole == "AXWebArea" || elementRole == "AXTextField" {
            return .proseDocument
        }

        return .generic
    }
}

/// Snapshot of a single macOS Terminal window/tab (or generic terminal/IDE window).
public struct TerminalTabSnapshot: Codable, Sendable, Equatable, Identifiable {
    public var id: String { "\(appBundleID):\(windowID):\(tabIndex)" }

    public var windowID: Int
    public var tabIndex: Int
    public var windowTitle: String
    public var customTitle: String
    public var tty: String
    public var processes: [String]
    public var isBusy: Bool
    public var isSelected: Bool
    public var isFrontmost: Bool
    public var visibleContents: String
    public var bounds: CodableRect?
    public var appBundleID: String
    public var appName: String

    public init(
        windowID: Int,
        tabIndex: Int,
        windowTitle: String,
        customTitle: String = "",
        tty: String = "",
        processes: [String] = [],
        isBusy: Bool = false,
        isSelected: Bool = true,
        isFrontmost: Bool = false,
        visibleContents: String = "",
        bounds: CodableRect? = nil,
        appBundleID: String = "com.apple.Terminal",
        appName: String = "Terminal"
    ) {
        self.windowID = windowID
        self.tabIndex = tabIndex
        self.windowTitle = windowTitle
        self.customTitle = customTitle
        self.tty = tty
        self.processes = processes
        self.isBusy = isBusy
        self.isSelected = isSelected
        self.isFrontmost = isFrontmost
        self.visibleContents = visibleContents
        self.bounds = bounds
        self.appBundleID = appBundleID
        self.appName = appName
    }

    public var displayTitle: String {
        if !customTitle.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return customTitle
        }
        if !windowTitle.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return windowTitle
        }
        return "\(appName) #\(windowID) Tab \(tabIndex)"
    }
}

/// Compact summary of a single turn extracted from an Antigravity `transcript.jsonl`.
public struct TranscriptTurnSummary: Codable, Sendable, Equatable {
    public var role: String
    public var text: String
    public var timestamp: String?

    public init(role: String, text: String, timestamp: String? = nil) {
        self.role = role
        self.text = text
        self.timestamp = timestamp
    }
}

/// Snapshot of a local Antigravity conversation from ConversationService + local transcript tail.
public struct AntigravitySessionSnapshot: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var title: String
    public var summary: String
    public var runState: String
    public var updateTime: String?
    public var projectId: String?
    public var pinned: Bool
    public var starred: Bool
    public var archived: Bool
    public var tags: [String]
    public var recentMessages: [TranscriptTurnSummary]

    public init(
        id: String,
        title: String,
        summary: String = "",
        runState: String = "RUN_STATE_IDLE",
        updateTime: String? = nil,
        projectId: String? = nil,
        pinned: Bool = false,
        starred: Bool = false,
        archived: Bool = false,
        tags: [String] = [],
        recentMessages: [TranscriptTurnSummary] = []
    ) {
        self.id = id
        self.title = title
        self.summary = summary
        self.runState = runState
        self.updateTime = updateTime
        self.projectId = projectId
        self.pinned = pinned
        self.starred = starred
        self.archived = archived
        self.tags = tags
        self.recentMessages = recentMessages
    }

    public var displayName: String {
        let trimmedTitle = title.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedTitle.isEmpty { return trimmedTitle }
        let trimmedSummary = summary.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedSummary.isEmpty { return trimmedSummary }
        return String(id.prefix(8))
    }

    public var isRunning: Bool {
        runState.uppercased().contains("RUNNING")
    }
}

/// Unified point-in-time desktop + cursor + terminal + Antigravity session + GUI snapshot fed to stochastic policies.
public struct WorkspaceSnapshot: Codable, Sendable, Equatable {
    public var timestamp: Date
    public var mode: InteractionMode
    public var cursor: CursorContext
    public var terminalTabs: [TerminalTabSnapshot]
    public var antigravitySessions: [AntigravitySessionSnapshot]
    public var guiElements: [GUIElementSnapshot]
    public var guiGroundingTier: GUIGroundingSource

    public init(
        timestamp: Date = Date(),
        mode: InteractionMode = .guidedHotkey,
        cursor: CursorContext = CursorContext(),
        terminalTabs: [TerminalTabSnapshot] = [],
        antigravitySessions: [AntigravitySessionSnapshot] = [],
        guiElements: [GUIElementSnapshot] = [],
        guiGroundingTier: GUIGroundingSource = .accessibilityTree
    ) {
        self.timestamp = timestamp
        self.mode = mode
        self.cursor = cursor
        self.terminalTabs = terminalTabs
        self.antigravitySessions = antigravitySessions
        self.guiElements = guiElements
        self.guiGroundingTier = guiGroundingTier
    }

    private enum CodingKeys: String, CodingKey {
        case timestamp, mode, cursor, terminalTabs, antigravitySessions, guiElements, guiGroundingTier
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.timestamp = try c.decodeIfPresent(Date.self, forKey: .timestamp) ?? Date()
        self.mode = try c.decodeIfPresent(InteractionMode.self, forKey: .mode) ?? .guidedHotkey
        self.cursor = try c.decodeIfPresent(CursorContext.self, forKey: .cursor) ?? CursorContext()
        self.terminalTabs = try c.decodeIfPresent([TerminalTabSnapshot].self, forKey: .terminalTabs) ?? []
        self.antigravitySessions = try c.decodeIfPresent([AntigravitySessionSnapshot].self, forKey: .antigravitySessions) ?? []
        self.guiElements = try c.decodeIfPresent([GUIElementSnapshot].self, forKey: .guiElements) ?? []
        self.guiGroundingTier = try c.decodeIfPresent(GUIGroundingSource.self, forKey: .guiGroundingTier) ?? .accessibilityTree
    }

    /// Resolves the `TerminalTabSnapshot` corresponding to the currently focused cursor,
    /// returning `nil` when user focus is outside any known terminal/IDE window (e.g., Safari or Notes).
    public var focusedTerminalTab: TerminalTabSnapshot? {
        guard !terminalTabs.isEmpty else { return nil }
        let cursorBundle = cursor.bundleIdentifier.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let cursorApp = cursor.appName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let cursorTitle = cursor.windowTitle.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

        guard !cursorBundle.isEmpty || !cursorTitle.isEmpty else {
            return nil
        }

        let matchingAppTabs: [TerminalTabSnapshot]
        if !cursorBundle.isEmpty {
            matchingAppTabs = terminalTabs.filter {
                $0.appBundleID.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == cursorBundle
            }
            // User focus is in an app that has no terminal tabs (e.g. Safari, Slack, Mail).
            guard !matchingAppTabs.isEmpty else { return nil }
        } else if !cursorApp.isEmpty && cursorApp != "unknown" {
            let byAppName = terminalTabs.filter {
                $0.appName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == cursorApp
            }
            matchingAppTabs = byAppName.isEmpty ? terminalTabs : byAppName
        } else {
            matchingAppTabs = terminalTabs
        }

        let normalizedCursorTitle = FocusTargetIdentity.normalizeWindowTitle(
            cursor.windowTitle,
            isTerminal: cursor.isTerminalOrAgentPrompt
        ).lowercased()

        func windowMatchRank(_ tab: TerminalTabSnapshot) -> Int {
            guard let targetWindowID = cursor.windowID else { return 0 }
            guard tab.windowID == targetWindowID else { return 0 }
            if let targetTabIndex = cursor.selectedTabIndex, tab.tabIndex == targetTabIndex {
                return 3
            }
            return tab.isSelected ? 2 : 1
        }

        func titleMatchRank(_ tab: TerminalTabSnapshot) -> Int {
            guard !cursorTitle.isEmpty else { return 0 }
            let winTitle = tab.windowTitle.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            let normWinTitle = FocusTargetIdentity.normalizeWindowTitle(
                tab.windowTitle,
                isTerminal: true
            ).lowercased()
            let customTitle = tab.customTitle.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if (!winTitle.isEmpty && winTitle == cursorTitle)
                || (!customTitle.isEmpty && customTitle == cursorTitle)
                || (!normWinTitle.isEmpty && !normalizedCursorTitle.isEmpty && normWinTitle == normalizedCursorTitle)
            {
                return 3
            }
            if (!customTitle.isEmpty && (cursorTitle.contains(customTitle) || customTitle.contains(cursorTitle)))
                || (!winTitle.isEmpty && (cursorTitle.contains(winTitle) || winTitle.contains(cursorTitle)))
                || (!normWinTitle.isEmpty && !normalizedCursorTitle.isEmpty
                    && (normalizedCursorTitle.contains(normWinTitle) || normWinTitle.contains(normalizedCursorTitle)))
            {
                return 2
            }
            return 0
        }

        let ranked = matchingAppTabs.sorted { lhs, rhs in
            let lWin = windowMatchRank(lhs)
            let rWin = windowMatchRank(rhs)
            if lWin != rWin { return lWin > rWin }
            let lTitle = titleMatchRank(lhs)
            let rTitle = titleMatchRank(rhs)
            if lTitle != rTitle { return lTitle > rTitle }
            let lFocus = (lhs.isFrontmost ? 2 : 0) + (lhs.isSelected ? 1 : 0)
            let rFocus = (rhs.isFrontmost ? 2 : 0) + (rhs.isSelected ? 1 : 0)
            if lFocus != rFocus { return lFocus > rFocus }
            return lhs.tabIndex < rhs.tabIndex
        }

        if let best = ranked.first {
            // If bundle was empty, require an actual title match so non-terminal windows don't accidentally match.
            if cursorBundle.isEmpty && titleMatchRank(best) == 0 && !cursor.isTerminalOrAgentPrompt {
                return nil
            }
            return best
        }
        return nil
    }

    /// Resolves the active terminal tab for terminal-scoped actions (e.g., reading the active terminal):
    /// prefers `focusedTerminalTab`, then frontmost+selected, then frontmost, then selected, then first.
    public var activeTerminalTab: TerminalTabSnapshot? {
        focusedTerminalTab
            ?? terminalTabs.first(where: { $0.isFrontmost && $0.isSelected })
            ?? terminalTabs.first(where: \.isFrontmost)
            ?? terminalTabs.first(where: \.isSelected)
            ?? terminalTabs.first
    }

    /// Matches the `AntigravitySessionSnapshot` most relevant to the currently focused cursor/terminal,
    /// enabling automatic per-terminal session context switching without polluting across unrelated threads.
    public var matchedActiveSession: AntigravitySessionSnapshot? {
        guard !antigravitySessions.isEmpty else { return nil }

        var haystackParts: [String] = []
        if !cursor.windowTitle.isEmpty { haystackParts.append(cursor.windowTitle) }
        if !cursor.precedingText.isEmpty { haystackParts.append(String(cursor.precedingText.suffix(240))) }
        if let tab = focusedTerminalTab {
            if !tab.customTitle.isEmpty { haystackParts.append(tab.customTitle) }
            if !tab.windowTitle.isEmpty { haystackParts.append(tab.windowTitle) }
            if !tab.visibleContents.isEmpty {
                haystackParts.append(String(ANSITextSanitizer.stripANSIAndControlSequences(tab.visibleContents).suffix(400)))
            }
        }
        let haystack = haystackParts.joined(separator: " ").lowercased()
        guard !haystack.isEmpty else { return nil }

        let genericTokens: Set<String> = [
            "terminal", "antigravity", "session", "default", "window", "local", "build", "script",
            "issue", "issues", "feature", "update", "updates", "testing", "review", "running", "bash", "zsh",
        ]
        func significantTokens(_ text: String) -> Set<String> {
            let parts = text
                .lowercased()
                .components(separatedBy: CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyz0123456789-_").inverted)
                .filter { $0.count >= 4 && !genericTokens.contains($0) }
            return Set(parts)
        }
        let haystackTokens = significantTokens(haystack)

        var bestSession: AntigravitySessionSnapshot?
        var bestScore = 0

        for session in antigravitySessions {
            var score = 0
            let shortID = String(session.id.prefix(8)).lowercased()
            if shortID.count >= 6 && haystack.contains(shortID) {
                score += 100
            }
            let display = session.displayName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if display.count >= 4 && haystack.contains(display) {
                score += 40
            }
            if let projectId = session.projectId?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
               projectId.count >= 3,
               haystack.contains(projectId)
            {
                score += 25
            }
            let sessionTokens = significantTokens(
                ([session.displayName, session.projectId ?? ""] + session.tags).joined(separator: " ")
            )
            let overlap = haystackTokens.intersection(sessionTokens)
            for tok in overlap {
                // Hyphenated/underscored project identifiers (e.g. "model-distill", "demo-job-queue") carry high signal.
                score += (tok.contains("-") || tok.contains("_")) ? 12 : 6
            }
            if score > bestScore {
                bestScore = score
                bestSession = session
            }
        }

        // Require at least a strong single identifier/phrase match (score >= 12) or 2 shared domain tokens.
        return bestScore >= 12 ? bestSession : nil
    }

    /// Collects clean, high-signal workspace vocabulary terms to prime speech recognition & stochastic refinement.
    /// Delegates to canonical `ContextualVocabularyBuilder` so every STT backend, refiner, and promoter
    /// receives deduplicated, telemetry-filtered domain terms.
    public var contextualVocabulary: [String] {
        ContextualVocabularyBuilder.extract(from: self)
    }
}

/// Canonical workspace vocabulary extractor for contextual ASR biasing (`Qwen3-ASR`, `SpeechAnalyzer`)
/// and stochastic speech refinement. Filters out noisy system telemetry (CPU/GPU/RAM percentages,
/// shell process noise, stop words) while prioritizing focused window titles, repo paths,
/// active terminal tabs, Antigravity session names, and optional user glossary terms (`~/.skydive/vocabulary.txt`).
public enum ContextualVocabularyBuilder {
    public static let defaultSeedTerms: [String] = ["Antigravity", "Skydive", "agy", "macq"]

    private static let telemetryNoiseSubstrings: [String] = [
        "%", "gib", "mib", "0.0 w", "0.1w", "hover for", "swap ", "ssd free",
        "unified ram", "current jobs", "running ·", "queued", "gpu 0/", "gpu 1/",
        "ane / aie", "cpu (", "gpu (metal)", "free", "technical context:",
        "technical macos developer dictation",
    ]

    private static let stopWords: Set<String> = [
        "and", "the", "for", "from", "with", "without", "that", "this", "into", "your",
        "are", "was", "were", "have", "has", "had", "not", "but", "can", "will", "all",
        "one", "two", "new", "use", "using", "via", "per", "out", "off", "non", "pre",
        "issue", "issues", "feature", "features", "setup", "option", "options", "status",
        "bar", "menu", "mode", "running", "current", "verify", "remove", "alerts", "alert",
        "jobs", "job", "free", "refresh", "unknown", "login", "zsh", "-zsh", "bash", "ssh",
        "sudo", "code", "window", "tab", "tabs", "button", "click", "press", "text", "view",
        "viewer", "symbol", "functionality", "practices", "best", "replacement", "automatic",
        "automated", "custom", "remote", "local", "client", "integration", "regression",
        "performance", "training", "supervised", "importance", "sync", "syncing", "uninstalling",
        "removing", "resubmit", "machine", "assignment", "cancellation", "right-click", "right",
        "idle", "long", "hotkey", "dictation", "flagging", "transcription", "collaborative",
        "converter", "cloud", "hardware", "scheduler", "node", "skill", "cli", "app", "mac",
        "macos", "repos", "users", "home", "desktop", "documents",
    ]

    /// Loads optional user-curated vocabulary terms (one per line, `#` comments allowed) from `~/.skydive/vocabulary.txt`.
    public static func loadUserGlossary(
        fileURL: URL = CustomVocabularyStore.defaultFileURL
    ) -> [String] {
        CustomVocabularyStore(fileURL: fileURL).loadTerms()
    }

    public static func isTelemetryNoise(_ text: String) -> Bool {
        let lower = text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !lower.isEmpty else { return true }
        for marker in telemetryNoiseSubstrings where lower.contains(marker) {
            return true
        }
        // Reject strings dominated by digits/punctuation (e.g. "92×55", "18% (12s 14%)", "0/1")
        let letters = lower.unicodeScalars.filter { CharacterSet.letters.contains($0) }.count
        return letters < 2
    }

    /// Extracts clean atomic domain terms + preserved multi-word proper-noun phrases from arbitrary raw strings.
    public static func extractFromRawStrings(
        _ rawStrings: [String],
        seedTerms: [String] = defaultSeedTerms,
        maxTerms: Int = 48
    ) -> [String] {
        let limit = max(1, maxTerms)
        var ordered: [String] = []
        var seen = Set<String>()

        func addTerm(_ candidate: String) {
            guard ordered.count < limit else { return }
            let trimmed = candidate.trimmingCharacters(in: CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: ".,;:!?()[]{}\"'`<>·—–|/\\")))
            guard trimmed.count >= 2, trimmed.count <= 48 else { return }
            let lower = trimmed.lowercased()
            guard !stopWords.contains(lower) else { return }
            guard !isTelemetryNoise(trimmed) else { return }
            if seen.insert(lower).inserted {
                ordered.append(trimmed)
            }
        }

        for seed in seedTerms {
            addTerm(seed)
        }

        let tokenRegex = try? NSRegularExpression(pattern: "[A-Za-z][A-Za-z0-9_.\\-]{1,47}")
        for raw in rawStrings {
            guard ordered.count < limit else { break }
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, !isTelemetryNoise(trimmed) else { continue }

            // Preserve high-signal compound proper-noun phrases like "Google Colab" or "Command Code"
            let lowerRaw = trimmed.lowercased()
            if lowerRaw.contains("google colab") {
                addTerm("Google Colab")
                addTerm("Colab")
            }
            if lowerRaw.contains("distill") {
                addTerm("distillation")
            }

            // If the raw string itself is a single clean identifier/flag (no spaces), add directly
            if !trimmed.contains(" ") && !trimmed.contains("/") && !trimmed.contains(":") {
                addTerm(trimmed)
            }

            // Tokenize into domain words, identifiers, and repo/path segments
            guard let regex = tokenRegex else { continue }
            let ns = trimmed as NSString
            let matches = regex.matches(in: trimmed, range: NSRange(location: 0, length: ns.length))
            for m in matches {
                guard ordered.count < limit else { break }
                let tok = ns.substring(with: m.range)
                // Skip single-dash flags or pure numeric-heavy garbage
                if tok.hasPrefix("-") && !tok.hasPrefix("--") { continue }
                addTerm(tok)
                // Also extract meaningful sub-parts of hyphenated/underscored identifiers (e.g. "model-distill" -> "distill")
                if tok.contains("-") || tok.contains("_") {
                    for part in tok.split(whereSeparator: { $0 == "-" || $0 == "_" }) where part.count >= 4 {
                        addTerm(String(part))
                    }
                }
            }
        }

        return ordered
    }

    /// Canonical extractor over a full `WorkspaceSnapshot`, tightly scoped to the user's currently focused
    /// cursor, active terminal tab, and matched Antigravity session so switching terminals automatically
    /// switches ASR contextual vocabulary without bleeding stale background terminal terms.
    public static func extract(
        from workspace: WorkspaceSnapshot,
        userGlossary: [String] = [],
        includeBackgroundTerminals: Bool = false,
        maxTerms: Int = 160
    ) -> [String] {
        let limit = max(1, maxTerms)

        // 1. User glossary has highest priority and is preserved verbatim (including multi-word phrases and acronyms),
        //    while reserving headroom when `limit >= 4` so a large personal glossary never crowds out live
        //    focused-window / active-terminal terms on context switches.
        var orderedGlossary: [String] = []
        var glossarySeen = Set<String>()
        for entry in userGlossary {
            guard orderedGlossary.count < limit else { break }
            guard let cleaned = CustomVocabularyStore.normalizeTerm(entry), !cleaned.hasPrefix("#") else { continue }
            if glossarySeen.insert(cleaned.lowercased()).inserted {
                orderedGlossary.append(cleaned)
            }
        }

        var prioritizedRaw: [String] = []

        // 2. Active cursor context (focused window title, selected text, recent text before cursor, app name)
        if !workspace.cursor.windowTitle.isEmpty {
            prioritizedRaw.append(workspace.cursor.windowTitle)
        }
        if !workspace.cursor.selectedText.isEmpty {
            prioritizedRaw.append(String(workspace.cursor.selectedText.prefix(200)))
        }
        if !workspace.cursor.precedingText.isEmpty {
            prioritizedRaw.append(String(workspace.cursor.precedingText.suffix(200)))
        }
        if !workspace.cursor.surroundingText.isEmpty {
            prioritizedRaw.append(String(workspace.cursor.surroundingText.suffix(400)))
        }
        if !workspace.cursor.appName.isEmpty && workspace.cursor.appName != "Unknown" {
            prioritizedRaw.append(workspace.cursor.appName)
        }

        // 3. Focused terminal tab & matched Antigravity session (automatic context-switch target)
        let focusedTab = workspace.focusedTerminalTab
        let matchedSession = workspace.matchedActiveSession

        if let tab = focusedTab {
            if !tab.displayTitle.isEmpty {
                prioritizedRaw.append(tab.displayTitle)
            }
            if !tab.windowTitle.isEmpty && tab.windowTitle != tab.displayTitle {
                prioritizedRaw.append(tab.windowTitle)
            }
            if let session = matchedSession {
                if !session.displayName.isEmpty {
                    prioritizedRaw.append(session.displayName)
                }
                prioritizedRaw.append(contentsOf: session.tags)
            }
            // Pull clean, recent domain identifiers from the focused terminal's visible buffer tail
            if !tab.visibleContents.isEmpty {
                let cleanedTail = String(
                    ANSITextSanitizer.stripANSIAndControlSequences(tab.visibleContents).suffix(400)
                )
                if !cleanedTail.isEmpty {
                    prioritizedRaw.append(cleanedTail)
                }
            }
        } else {
            if let session = matchedSession {
                if !session.displayName.isEmpty {
                    prioritizedRaw.append(session.displayName)
                }
                prioritizedRaw.append(contentsOf: session.tags)
            }
        }

        // 4. High-signal GUI elements from the active window ONLY (strictly filtered against telemetry)
        let guiLimit = focusedTab != nil ? 4 : 8
        for elem in workspace.guiElements.prefix(guiLimit) {
            if !elem.label.isEmpty && !isTelemetryNoise(elem.label) {
                prioritizedRaw.append(elem.label)
            }
        }

        // 5. Background terminal tabs & recent sessions ONLY when explicitly requested (e.g. Agent+Dictation
        // voice navigation across terminals) or when cursor has zero identifying context at all.
        let cursorHasSignal = !workspace.cursor.windowTitle.isEmpty
            || !workspace.cursor.selectedText.isEmpty
            || !workspace.cursor.precedingText.isEmpty
            || !workspace.cursor.bundleIdentifier.isEmpty
        if includeBackgroundTerminals || !cursorHasSignal {
            let sortedTabs = workspace.terminalTabs.sorted { lhs, rhs in
                let lRank = (lhs.isFrontmost ? 2 : 0) + (lhs.isSelected ? 1 : 0)
                let rRank = (rhs.isFrontmost ? 2 : 0) + (rhs.isSelected ? 1 : 0)
                return lRank > rRank
            }
            for tab in sortedTabs where tab.id != focusedTab?.id {
                if !tab.displayTitle.isEmpty {
                    prioritizedRaw.append(tab.displayTitle)
                }
            }
            for session in workspace.antigravitySessions.prefix(4) where session.id != matchedSession?.id {
                if !session.displayName.isEmpty {
                    prioritizedRaw.append(session.displayName)
                }
                prioritizedRaw.append(contentsOf: session.tags)
            }
        }

        let dynamicExtracted = extractFromRawStrings(
            prioritizedRaw,
            seedTerms: [],
            maxTerms: limit
        )
        let dynamicReserve = (limit >= 4 && !dynamicExtracted.isEmpty)
            ? min(dynamicExtracted.count, max(1, limit / 3))
            : 0
        let primaryGlossaryCap = max(0, limit - dynamicReserve)

        var merged: [String] = []
        merged.reserveCapacity(limit)
        var seen = Set<String>()

        // 1. Primary user glossary terms (verbatim, highest priority)
        for term in orderedGlossary.prefix(primaryGlossaryCap) {
            if seen.insert(term.lowercased()).inserted {
                merged.append(term)
            }
        }
        // 2. Guaranteed dynamic focused-window / active-terminal terms
        for term in dynamicExtracted {
            guard merged.count < limit else { break }
            if seen.insert(term.lowercased()).inserted {
                merged.append(term)
            }
        }
        // 3. Any remaining user glossary overflow or default seed terms
        for term in orderedGlossary.dropFirst(primaryGlossaryCap) {
            guard merged.count < limit else { break }
            if seen.insert(term.lowercased()).inserted {
                merged.append(term)
            }
        }
        for seed in defaultSeedTerms {
            guard merged.count < limit else { break }
            if seen.insert(seed.lowercased()).inserted {
                merged.append(seed)
            }
        }
        return merged
    }

    /// Builds a rich, natural-prose window context scoped strictly to the currently focused macOS
    /// window, cursor selection/preceding text, focused terminal buffer tail, and matched active
    /// Antigravity session — plus key domain terms not already visible in the tail.
    /// Used exclusively by the downstream LLM Refiner & Intent Router (never fed into STT prompts).
    public static func buildFocusedWindowContextPrompt(
        from workspace: WorkspaceSnapshot,
        userGlossary: [String] = [],
        maxWords: Int = 72,
        maxCharacters: Int = 450
    ) -> String {
        let wordBudget = max(16, maxWords)
        let charBudget = max(120, maxCharacters)

        func cleanProse(_ raw: String) -> String {
            var s = ANSITextSanitizer.stripANSIAndControlSequences(raw)
            // Strip repetitive box-drawing / TUI divider lines (───, ═══, │, ┌┐└┘, etc.) without touching words/symbols
            s = s.replacingOccurrences(
                of: "[\\u{2500}-\\u{257F}\\u{2580}-\\u{259F}]+",
                with: " ",
                options: .regularExpression
            )
            // Collapse whitespace/newlines into clean single spaces
            s = s.replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return s
        }

        // 1. Collect natural prose from the currently focused window (most recent text closest to cursor)
        var proseSegments: [String] = []

        if let tab = workspace.focusedTerminalTab, !tab.visibleContents.isEmpty {
            let cleanedTab = cleanProse(tab.visibleContents)
            if !cleanedTab.isEmpty {
                proseSegments.append(cleanedTab)
            }
        }

        let cleanedPreceding = cleanProse(workspace.cursor.precedingText)
        if !cleanedPreceding.isEmpty {
            // Avoid duplicating identical tail when Terminal AXValue and AppleScript visibleContents overlap
            let alreadyCovered = proseSegments.last.map { existing in
                let probe = String(cleanedPreceding.suffix(min(60, cleanedPreceding.count)))
                return !probe.isEmpty && existing.contains(probe)
            } ?? false
            if !alreadyCovered {
                proseSegments.append(cleanedPreceding)
            }
        }

        let cleanedSelected = cleanProse(workspace.cursor.selectedText)
        if !cleanedSelected.isEmpty {
            proseSegments.append(cleanedSelected)
        }

        let cleanedSurrounding = cleanProse(workspace.cursor.surroundingText)
        if !cleanedSurrounding.isEmpty {
            let alreadyCovered = proseSegments.contains { existing in
                let probe = String(cleanedSurrounding.suffix(min(60, cleanedSurrounding.count)))
                return !probe.isEmpty && existing.contains(probe)
            }
            if !alreadyCovered {
                proseSegments.append(cleanedSurrounding)
            }
        }

        // If focused terminal/window prose is short, enrich with recent turns from the matched Antigravity session
        let currentWordCount = proseSegments.joined(separator: " ").split(separator: " ").count
        if currentWordCount < 60, let session = workspace.matchedActiveSession {
            let recentTurns = session.recentMessages.suffix(2)
                .map { cleanProse($0.text) }
                .filter { !$0.isEmpty }
            if !recentTurns.isEmpty {
                proseSegments.insert(contentsOf: recentTurns, at: 0)
            }
        }

        let combinedProse = proseSegments.joined(separator: " ")
        let allProseWords = combinedProse.split(whereSeparator: \.isWhitespace)

        // Reserve room for window title + compact key terms not already in the prose tail
        var headerParts: [String] = []
        let title = cleanProse(workspace.focusedTerminalTab?.displayTitle ?? workspace.cursor.windowTitle)
        if !title.isEmpty {
            headerParts.append(title)
        }

        let extractedTerms = extract(
            from: workspace,
            userGlossary: userGlossary,
            includeBackgroundTerminals: false,
            maxTerms: 16
        )

        // Keep the trailing ~maxWords of focused window prose (closest to what the user is looking at right now)
        let proseWordLimit = max(20, wordBudget - 24)
        let tailWords = allProseWords.count > proseWordLimit
            ? Array(allProseWords.suffix(proseWordLimit))
            : Array(allProseWords)
        let tailProse = tailWords.joined(separator: " ")

        // Append only high-signal terms that do not already appear in the prose tail
        let lowerTail = tailProse.lowercased()
        let missingKeyTerms = extractedTerms.filter { term in
            let lower = term.lowercased()
            return !lowerTail.contains(lower)
        }.prefix(12)

        var sections: [String] = []
        if !headerParts.isEmpty {
            sections.append(headerParts.joined(separator: " — "))
        }
        if !missingKeyTerms.isEmpty {
            sections.append(missingKeyTerms.joined(separator: ", "))
        }
        if !tailProse.isEmpty {
            sections.append(tailProse)
        }

        let assembled = sections.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !assembled.isEmpty else {
            return String(extractedTerms.joined(separator: ", ").prefix(charBudget))
        }

        if assembled.count <= charBudget {
            return assembled
        }
        // Keep the most recent trailing characters (nearest the user's cursor) if over char budget
        let suffixSlice = assembled.suffix(charBudget)
        if let firstSpace = suffixSlice.firstIndex(of: " ") {
            return String(suffixSlice[suffixSlice.index(after: firstSpace)...])
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return String(suffixSlice).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// Deterministic safety verdict produced by CommandSafetyPolicy after stochastic routing.
public struct CommandSafetyVerdict: Codable, Sendable, Equatable {
    public var effectiveSubmit: Bool
    public var blockedDestructiveCommand: Bool
    public var warningMessage: String?

    public init(
        effectiveSubmit: Bool,
        blockedDestructiveCommand: Bool = false,
        warningMessage: String? = nil
    ) {
        self.effectiveSubmit = effectiveSubmit
        self.blockedDestructiveCommand = blockedDestructiveCommand
        self.warningMessage = warningMessage
    }
}
