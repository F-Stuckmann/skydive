import Foundation

/// Platform-independent hotkey modifier flags matching macOS `CGEventFlags` / Karabiner HID flags.
public struct HotkeyModifiers: OptionSet, Codable, Sendable, Equatable, Hashable {
    public let rawValue: UInt32

    public init(rawValue: UInt32) {
        self.rawValue = rawValue
    }

    public static let fn      = HotkeyModifiers(rawValue: 1 << 0)
    public static let command = HotkeyModifiers(rawValue: 1 << 1)
    public static let option  = HotkeyModifiers(rawValue: 1 << 2)
    public static let control = HotkeyModifiers(rawValue: 1 << 3)
    public static let shift   = HotkeyModifiers(rawValue: 1 << 4)
}

/// Logical key event direction processed by `GlobalHotkeyEventMatcher`.
public enum HotkeyKeyEventKind: Sendable, Equatable {
    case keyDown
    case keyUp
}

/// Physical side of a dual-sided modifier key (such as Left vs Right Option/Alt),
/// derived from macOS device-dependent `CGEventFlags` (`NX_DEVICELALTKEYMASK` / `NX_DEVICERALTKEYMASK`).
public enum HotkeyModifierSide: String, Codable, Sendable, Equatable, Hashable {
    case left
    case right
    case both
}

/// USB/Bluetooth/Built-in HID keyboard identity (`vendorID`, `productID`, `isBuiltIn`) used to scope
/// device-specific hotkeys without affecting Apple keyboards or other connected keyboards.
public struct KeyboardDeviceIdentifier: Codable, Sendable, Equatable, Hashable {
    public let vendorID: Int
    public let productID: Int
    public let isBuiltIn: Bool

    public init(vendorID: Int, productID: Int, isBuiltIn: Bool = false) {
        self.vendorID = vendorID
        self.productID = productID
        self.isBuiltIn = isBuiltIn
    }

    private enum CodingKeys: String, CodingKey {
        case vendorID
        case productID
        case isBuiltIn
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.vendorID = try container.decode(Int.self, forKey: .vendorID)
        self.productID = try container.decode(Int.self, forKey: .productID)
        self.isBuiltIn = try container.decodeIfPresent(Bool.self, forKey: .isBuiltIn) ?? false
    }

    /// Stable canonical key for persistence and UI identity.
    public var storageKey: String {
        if isBuiltIn {
            return "built_in"
        }
        return "usb:\(vendorID):\(productID)"
    }

    public static func == (lhs: KeyboardDeviceIdentifier, rhs: KeyboardDeviceIdentifier) -> Bool {
        if lhs.isBuiltIn || rhs.isBuiltIn {
            return lhs.isBuiltIn == rhs.isBuiltIn
        }
        return lhs.vendorID == rhs.vendorID && lhs.productID == rhs.productID
    }

    public func hash(into hasher: inout Hasher) {
        if isBuiltIn {
            hasher.combine(true)
        } else {
            hasher.combine(false)
            hasher.combine(vendorID)
            hasher.combine(productID)
        }
    }

    /// Razer Ornata Chroma USB keyboard (`0x1532:0x021E`), whose physical `Fn` key is firmware-only
    /// in normal mode and does not emit standard HID modifier events to macOS.
    public static let razerOrnataChroma = KeyboardDeviceIdentifier(vendorID: 5426, productID: 542, isBuiltIn: false)

    /// Apple Internal Keyboard / Trackpad (reports `isBuiltIn = true` on Apple Silicon SPI/FIFO,
    /// or `0x05AC:0x024F` on USB).
    public static let appleInternalKeyboard = KeyboardDeviceIdentifier(vendorID: 1452, productID: 591, isBuiltIn: true)

    /// Apple Magic Keyboard (`0x004C:0x029F`).
    public static let appleMagicKeyboard = KeyboardDeviceIdentifier(vendorID: 76, productID: 671, isBuiltIn: false)
}

/// Snapshot of a physically attached keyboard discovered via macOS `IOHIDManager`.
public struct AttachedKeyboardInfo: Codable, Sendable, Equatable, Hashable, Identifiable {
    public let device: KeyboardDeviceIdentifier
    public let productName: String
    public let transport: String

    public var id: String { device.storageKey }
    public var isBuiltIn: Bool { device.isBuiltIn }

    public init(
        device: KeyboardDeviceIdentifier,
        productName: String,
        transport: String = "USB"
    ) {
        self.device = device
        self.productName = productName
        self.transport = transport
    }
}

/// Result produced when the user presses a key combination while recording a new shortcut.
public struct RecordedHotkeyCapture: Sendable, Equatable {
    public let chord: HotkeyChord
    public let optionSide: HotkeyModifierSide?
    /// Non-nil when `IOHIDManager` directly identified the physical keyboard that emitted the press.
    /// Nil when a virtual keyboard driver (such as Karabiner-Elements) masked the physical source.
    public let detectedDevice: KeyboardDeviceIdentifier?
    public let detectedDeviceName: String?

    public init(
        chord: HotkeyChord,
        optionSide: HotkeyModifierSide?,
        detectedDevice: KeyboardDeviceIdentifier?,
        detectedDeviceName: String?
    ) {
        self.chord = chord
        self.optionSide = optionSide
        self.detectedDevice = detectedDevice
        self.detectedDeviceName = detectedDeviceName
    }
}

/// Validates and formats macOS virtual key codes (`kVK_*`) for display and Karabiner synchronization.
public enum HotkeyKeyCodeCatalog {
    /// macOS virtual key code for Escape (`kVK_Escape == 53`).
    public static let escapeKeyCode: UInt16 = 53

    /// Function keys (`F1`–`F20`) that are valid standalone hotkeys without requiring a modifier.
    public static let standaloneFunctionKeyCodes: Set<UInt16> = [
        122, 120, 99, 118, 96, 97, 98, 100, 101, 109, 103, 111, // F1..F12
        105, 107, 113, 106, 64, 79, 80, 90,                     // F13..F20
    ]

    /// Keys on which macOS automatically sets `CGEventFlags.maskSecondaryFn` even when the user
    /// did not press the physical Fn/Globe key (`F1`–`F20`, arrows, Home/End, Page Up/Down, Forward Delete).
    public static let implicitSecondaryFnKeyCodes: Set<UInt16> = standaloneFunctionKeyCodes.union([
        115, 116, 117, 119, 121, 123, 124, 125, 126,
    ])

    /// Strips the synthetic `.fn` flag macOS attaches to function and navigation keys while
    /// preserving `.fn` on ordinary keys (such as `Fn + Space` or `Fn + R`).
    public static func normalizedModifiers(for keyCode: UInt16, rawModifiers: HotkeyModifiers) -> HotkeyModifiers {
        implicitSecondaryFnKeyCodes.contains(keyCode) ? rawModifiers.subtracting(.fn) : rawModifiers
    }

    /// Modifier-only virtual key codes that cannot be used as the trigger key of a chord.
    public static let modifierOnlyKeyCodes: Set<UInt16> = [
        54, 55, // Right/Left Command
        56, 60, // Left/Right Shift
        57,     // Caps Lock
        58, 61, // Left/Right Option
        59, 62, // Left/Right Control
        63,     // Fn / Globe
    ]

    /// Returns whether `(keyCode, modifiers)` is a safe, valid global dictation hotkey
    /// (prevents accidentally binding bare typing keys like plain `Space` or `A`).
    public static func isValidHotkey(keyCode: UInt16, modifiers: HotkeyModifiers) -> Bool {
        guard keyCode != escapeKeyCode, !modifierOnlyKeyCodes.contains(keyCode) else {
            return false
        }
        if !modifiers.isEmpty {
            return true
        }
        return standaloneFunctionKeyCodes.contains(keyCode)
    }

    /// Human-readable key label (e.g. `"Space"`, `"F5"`, `"D"`, `"Return"`).
    public static func keyDisplayName(for keyCode: UInt16) -> String {
        switch keyCode {
        case 49: return "Space"
        case 36: return "Return"
        case 48: return "Tab"
        case 51: return "Delete"
        case 117: return "Forward Delete"
        case 53: return "Escape"
        case 123: return "Left"
        case 124: return "Right"
        case 125: return "Down"
        case 126: return "Up"
        case 115: return "Home"
        case 119: return "End"
        case 116: return "Page Up"
        case 121: return "Page Down"
        case 122: return "F1"
        case 120: return "F2"
        case 99: return "F3"
        case 118: return "F4"
        case 96: return "F5"
        case 97: return "F6"
        case 98: return "F7"
        case 100: return "F8"
        case 101: return "F9"
        case 109: return "F10"
        case 103: return "F11"
        case 111: return "F12"
        case 105: return "F13"
        case 107: return "F14"
        case 113: return "F15"
        case 106: return "F16"
        case 64: return "F17"
        case 79: return "F18"
        case 80: return "F19"
        case 90: return "F20"
        case 0: return "A"
        case 1: return "S"
        case 2: return "D"
        case 3: return "F"
        case 4: return "H"
        case 5: return "G"
        case 6: return "Z"
        case 7: return "X"
        case 8: return "C"
        case 9: return "V"
        case 11: return "B"
        case 12: return "Q"
        case 13: return "W"
        case 14: return "E"
        case 15: return "R"
        case 16: return "Y"
        case 17: return "T"
        case 18: return "1"
        case 19: return "2"
        case 20: return "3"
        case 21: return "4"
        case 22: return "6"
        case 23: return "5"
        case 24: return "="
        case 25: return "9"
        case 26: return "7"
        case 27: return "-"
        case 28: return "8"
        case 29: return "0"
        case 30: return "]"
        case 31: return "O"
        case 32: return "U"
        case 33: return "["
        case 34: return "I"
        case 35: return "P"
        case 37: return "L"
        case 38: return "J"
        case 39: return "'"
        case 40: return "K"
        case 41: return ";"
        case 42: return "\\"
        case 43: return ","
        case 44: return "/"
        case 45: return "N"
        case 46: return "M"
        case 47: return "."
        case 50: return "`"
        default: return "Key(\(keyCode))"
        }
    }

    /// Formats a full human-readable shortcut label (e.g. `"Fn + Space"`, `"Left Option + Space"`, `"⌃ + ⌥ + D"`).
    public static func formatChord(
        keyCode: UInt16,
        modifiers: HotkeyModifiers,
        optionSide: HotkeyModifierSide? = nil
    ) -> String {
        var parts: [String] = []
        if modifiers.contains(.fn) { parts.append("Fn") }
        if modifiers.contains(.control) { parts.append("Ctrl") }
        if modifiers.contains(.option) {
            switch optionSide {
            case .left: parts.append("Left Option")
            case .right: parts.append("Right Option")
            case .both, .none: parts.append("Option")
            }
        }
        if modifiers.contains(.shift) { parts.append("Shift") }
        if modifiers.contains(.command) { parts.append("Cmd") }
        parts.append(keyDisplayName(for: keyCode))
        return parts.joined(separator: " + ")
    }

    /// Maps a macOS virtual key code (`kVK_*`) to Karabiner-Elements' JSON `key_code` identifier.
    public static func karabinerKeyCode(for keyCode: UInt16) -> String? {
        switch keyCode {
        case 49: return "spacebar"
        case 36: return "return_or_enter"
        case 48: return "tab"
        case 51: return "delete_or_backspace"
        case 117: return "delete_forward"
        case 123: return "left_arrow"
        case 124: return "right_arrow"
        case 125: return "down_arrow"
        case 126: return "up_arrow"
        case 115: return "home"
        case 119: return "end"
        case 116: return "page_up"
        case 121: return "page_down"
        case 122: return "f1"
        case 120: return "f2"
        case 99: return "f3"
        case 118: return "f4"
        case 96: return "f5"
        case 97: return "f6"
        case 98: return "f7"
        case 100: return "f8"
        case 101: return "f9"
        case 109: return "f10"
        case 103: return "f11"
        case 111: return "f12"
        case 105: return "f13"
        case 107: return "f14"
        case 113: return "f15"
        case 106: return "f16"
        case 64: return "f17"
        case 79: return "f18"
        case 80: return "f19"
        case 90: return "f20"
        case 0: return "a"
        case 1: return "s"
        case 2: return "d"
        case 3: return "f"
        case 4: return "h"
        case 5: return "g"
        case 6: return "z"
        case 7: return "x"
        case 8: return "c"
        case 9: return "v"
        case 11: return "b"
        case 12: return "q"
        case 13: return "w"
        case 14: return "e"
        case 15: return "r"
        case 16: return "y"
        case 17: return "t"
        case 18: return "1"
        case 19: return "2"
        case 20: return "3"
        case 21: return "4"
        case 22: return "6"
        case 23: return "5"
        case 24: return "equal_sign"
        case 25: return "9"
        case 26: return "7"
        case 27: return "hyphen"
        case 28: return "8"
        case 29: return "0"
        case 30: return "close_bracket"
        case 31: return "o"
        case 32: return "u"
        case 33: return "open_bracket"
        case 34: return "i"
        case 35: return "p"
        case 37: return "l"
        case 38: return "j"
        case 39: return "quote"
        case 40: return "k"
        case 41: return "semicolon"
        case 42: return "backslash"
        case 43: return "comma"
        case 44: return "slash"
        case 45: return "n"
        case 46: return "m"
        case 47: return "period"
        case 50: return "grave_accent_and_tilde"
        default: return nil
        }
    }

    /// Maps `HotkeyModifiers` to Carbon `RegisterEventHotKey` modifier bitmasks.
    /// Returns `nil` when `.fn` is set because Carbon cannot register `Fn`-modified global hotkeys.
    public static func carbonModifiers(for modifiers: HotkeyModifiers) -> UInt32? {
        if modifiers.contains(.fn) { return nil }
        var mask: UInt32 = 0
        if modifiers.contains(.command) { mask |= 256 }  // cmdKey
        if modifiers.contains(.shift)   { mask |= 512 }  // shiftKey
        if modifiers.contains(.option)  { mask |= 2048 } // optionKey
        if modifiers.contains(.control) { mask |= 4096 } // controlKey
        return mask
    }
}

/// System-wide hotkey actions supported by Skydive.
public enum SkydiveHotkeyTrigger: UInt32, Codable, Sendable, Equatable, Hashable {
    /// Primary toggle (default `Fn + Space` on Apple keyboards, `Left Option + Space` on Razer Ornata Chroma):
    /// Start dictation on first press, stop & insert on second press.
    case primaryVoiceToggle = 1
    /// Secondary shortcut (default `Option + Shift + Space`): Switch between Mode 1 (Guided Hotkey) and Mode 2 (Live Hands-Free).
    case toggleInteractionMode = 2
    /// Secondary shortcut (default `Option + Shift + F`): Flag the last interaction for agent review & fine-tuning.
    case flagLastInteraction = 3
    /// Contextual Escape abort (bare `Escape` only while Skydive is actively listening, processing,
    /// inserting at cursor, or awaiting destructive confirmation): drops all buffered voice and aborts
    /// any in-flight transcription/refinement/insertion while keeping the microphone active.
    case abortCurrentInsertion = 4
    /// Reader mode toggle (default `Option + Shift + R`): Capture currently selected text in any macOS app
    /// via Apple-native Accessibility (with non-destructive clipboard fallback) and read it aloud on ANE,
    /// or stop speaking immediately when pressed while reading.
    case readSelectedText = 5

    /// All actions that can be interactively re-bound by pressing their desired key chord in-app.
    public static let configurableActions: [SkydiveHotkeyTrigger] = [
        .primaryVoiceToggle,
        .readSelectedText,
        .toggleInteractionMode,
        .flagLastInteraction,
    ]

    public var displayName: String {
        switch self {
        case .primaryVoiceToggle: return "Dictation Toggle"
        case .readSelectedText: return "Read Selected Text"
        case .toggleInteractionMode: return "Switch Mode"
        case .flagLastInteraction: return "Flag Last Interaction"
        case .abortCurrentInsertion: return "Abort Active Operation"
        }
    }

    public var subtitle: String {
        switch self {
        case .primaryVoiceToggle: return "Start/stop voice dictation at cursor"
        case .readSelectedText: return "Toggle auto-read mode for highlighted text"
        case .toggleInteractionMode: return "Toggle Guided Hotkey vs Live Hands-Free"
        case .flagLastInteraction: return "Flag last interaction for review & training"
        case .abortCurrentInsertion: return "Contextual bare Escape while active"
        }
    }

    public var symbolName: String {
        switch self {
        case .primaryVoiceToggle: return "mic.fill"
        case .readSelectedText: return "speaker.wave.2.fill"
        case .toggleInteractionMode: return "arrow.triangle.2.circlepath"
        case .flagLastInteraction: return "flag.fill"
        case .abortCurrentInsertion: return "xmark.circle"
        }
    }

    public var defaultChord: HotkeyChord {
        switch self {
        case .primaryVoiceToggle: return .fnSpace
        case .readSelectedText: return .optionShiftR
        case .toggleInteractionMode: return .optionShiftSpace
        case .flagLastInteraction: return .optionShiftF
        case .abortCurrentInsertion:
            return HotkeyChord(keyCode: HotkeyKeyCodeCatalog.escapeKeyCode, modifiers: [], displayName: "Escape")
        }
    }
}

/// Declarative binding between a physical key chord and a `SkydiveHotkeyTrigger`.
public struct HotkeyChord: Codable, Sendable, Equatable, Hashable {
    /// macOS virtual key code (`kVK_Space == 49`, HID usage page 0x07 usage 0x2C).
    public static let spacebarKeyCode: UInt16 = 49
    /// macOS virtual key code (`kVK_ANSI_F == 3`).
    public static let keyFCode: UInt16 = 3
    /// macOS virtual key code (`kVK_ANSI_R == 15`).
    public static let keyRCode: UInt16 = 15

    /// Default user dictation chord: `Fn (Globe) + Space`.
    /// Matches Apple Vendor Top Case `keyboard_fn` (usagePage 0x00ff, usage 0x0003) + `spacebar` (0x0007, 0x002c).
    public static let fnSpace = HotkeyChord(
        keyCode: spacebarKeyCode,
        modifiers: [.fn],
        displayName: "Fn + Space"
    )

    /// Keyboard-specific dictation chord for keyboards without an OS-visible `Fn` key (e.g. Razer Ornata Chroma):
    /// `Left Option (Alt) + Space`.
    public static let leftOptionSpace = HotkeyChord(
        keyCode: spacebarKeyCode,
        modifiers: [.option],
        displayName: "Left Option + Space"
    )

    /// Default reader-mode chord for speaking highlighted text aloud: `Option + Shift + R`.
    public static let optionShiftR = HotkeyChord(
        keyCode: keyRCode,
        modifiers: [.option, .shift],
        displayName: "Option + Shift + R"
    )

    /// Default mode-switch chord: `Option + Shift + Space`.
    public static let optionShiftSpace = HotkeyChord(
        keyCode: spacebarKeyCode,
        modifiers: [.option, .shift],
        displayName: "Option + Shift + Space"
    )

    /// Default flag-last-interaction chord: `Option + Shift + F`.
    public static let optionShiftF = HotkeyChord(
        keyCode: keyFCode,
        modifiers: [.option, .shift],
        displayName: "Option + Shift + F"
    )

    public let keyCode: UInt16
    public let modifiers: HotkeyModifiers
    public let displayName: String

    public init(keyCode: UInt16, modifiers: HotkeyModifiers, displayName: String) {
        self.keyCode = keyCode
        self.modifiers = modifiers
        self.displayName = displayName
    }
}

/// Result produced by `GlobalHotkeyEventMatcher` for each intercepted keyboard event.
public struct HotkeyMatchOutcome: Sendable, Equatable {
    /// When true, the macOS `CGEventTap` must swallow the event (return `nil`) so the focused app
    /// does not receive a stray spacebar or trigger a conflicting shortcut.
    public let shouldConsumeEvent: Bool
    /// Non-nil only on the initial non-autorepeat `keyDown` matching a registered chord.
    public let triggeredAction: SkydiveHotkeyTrigger?

    public init(shouldConsumeEvent: Bool, triggeredAction: SkydiveHotkeyTrigger?) {
        self.shouldConsumeEvent = shouldConsumeEvent
        self.triggeredAction = triggeredAction
    }

    public static let passThrough = HotkeyMatchOutcome(shouldConsumeEvent: false, triggeredAction: nil)
}

/// Pure, deterministic keyboard event matcher for `CGEventTap`-driven global hotkeys (such as `Fn + Space`,
/// and device-scoped bindings like `Left Option + Space` on the Razer Ornata Chroma).
/// Handles exact modifier matching, optional physical modifier side and source-keyboard filtering,
/// key auto-repeat suppression, and orphaned `keyUp` consumption when modifiers are released before the key.
public struct GlobalHotkeyEventMatcher: Sendable {
    public struct Binding: Sendable, Equatable {
        public let chord: HotkeyChord
        public let action: SkydiveHotkeyTrigger
        /// When non-nil, this binding only activates if the event originated from the specified physical keyboard.
        /// Events with unknown (`nil`) or different source devices will never match a device-scoped binding.
        public let requiredDevice: KeyboardDeviceIdentifier?
        /// When non-empty, this binding will NOT activate for events known to originate from any of these
        /// physical keyboards (used so a per-keyboard override cleanly supersedes the global default).
        public let excludedDevices: Set<KeyboardDeviceIdentifier>
        /// When non-nil, requires the specific physical side of the Option/Alt modifier (e.g. `.left` only).
        public let requiredOptionSide: HotkeyModifierSide?

        public init(
            chord: HotkeyChord,
            action: SkydiveHotkeyTrigger,
            requiredDevice: KeyboardDeviceIdentifier? = nil,
            excludedDevices: Set<KeyboardDeviceIdentifier> = [],
            requiredOptionSide: HotkeyModifierSide? = nil
        ) {
            self.chord = chord
            self.action = action
            self.requiredDevice = requiredDevice
            self.excludedDevices = excludedDevices
            self.requiredOptionSide = requiredOptionSide
        }

        public func matches(
            keyCode: UInt16,
            modifiers: HotkeyModifiers,
            sourceDevice: KeyboardDeviceIdentifier?,
            optionSide: HotkeyModifierSide?
        ) -> Bool {
            let normalizedBindingModifiers = HotkeyKeyCodeCatalog.normalizedModifiers(
                for: chord.keyCode,
                rawModifiers: chord.modifiers
            )
            let normalizedEventModifiers = HotkeyKeyCodeCatalog.normalizedModifiers(
                for: keyCode,
                rawModifiers: modifiers
            )
            guard chord.keyCode == keyCode, normalizedBindingModifiers == normalizedEventModifiers else {
                return false
            }
            if let requiredDevice, sourceDevice != requiredDevice {
                return false
            }
            if !excludedDevices.isEmpty, let sourceDevice, excludedDevices.contains(sourceDevice) {
                return false
            }
            if let requiredOptionSide, optionSide != requiredOptionSide {
                return false
            }
            return true
        }
    }

    /// Default global bindings:
    /// - `Fn + Space` on any keyboard (native on Apple keyboards, and emitted by Karabiner for Razer Ornata Chroma)
    /// - `Left Option + Space` strictly scoped to physical Razer Ornata Chroma (`5426:542`) for native operation
    ///   even when Karabiner-Elements is not running.
    public static let defaultBindings: [Binding] = [
        Binding(chord: .fnSpace, action: .primaryVoiceToggle),
        Binding(
            chord: .leftOptionSpace,
            action: .primaryVoiceToggle,
            requiredDevice: .razerOrnataChroma,
            requiredOptionSide: .left
        ),
    ]

    public let bindings: [Binding]
    private var suppressedKeyCodes: Set<UInt16> = []

    public init(bindings: [Binding] = GlobalHotkeyEventMatcher.defaultBindings) {
        self.bindings = bindings
    }

    /// Processes a single keyboard event and returns whether to swallow it and/or fire a Skydive action.
    /// When `isAbortContextActive` is `true`, bare `Escape` (no modifiers, on any keyboard) is consumed
    /// and triggers `.abortCurrentInsertion`; when `false`, `Escape` always passes through untouched.
    public mutating func handleKeyEvent(
        keyCode: UInt16,
        kind: HotkeyKeyEventKind,
        modifiers: HotkeyModifiers,
        isAutorepeat: Bool = false,
        sourceDevice: KeyboardDeviceIdentifier? = nil,
        optionSide: HotkeyModifierSide? = nil,
        isAbortContextActive: Bool = false
    ) -> HotkeyMatchOutcome {
        switch kind {
        case .keyDown:
            // If we already swallowed this key's initial down event, swallow any OS key auto-repeats
            // without firing a duplicate start/stop toggle or abort trigger.
            if isAutorepeat && suppressedKeyCodes.contains(keyCode) {
                return HotkeyMatchOutcome(shouldConsumeEvent: true, triggeredAction: nil)
            }

            if isAbortContextActive
                && keyCode == HotkeyKeyCodeCatalog.escapeKeyCode
                && modifiers.isEmpty
            {
                suppressedKeyCodes.insert(keyCode)
                if isAutorepeat {
                    return HotkeyMatchOutcome(shouldConsumeEvent: true, triggeredAction: nil)
                }
                return HotkeyMatchOutcome(shouldConsumeEvent: true, triggeredAction: .abortCurrentInsertion)
            }

            if let match = bindings.first(where: {
                $0.matches(
                    keyCode: keyCode,
                    modifiers: modifiers,
                    sourceDevice: sourceDevice,
                    optionSide: optionSide
                )
            }) {
                if isAutorepeat {
                    suppressedKeyCodes.insert(keyCode)
                    return HotkeyMatchOutcome(shouldConsumeEvent: true, triggeredAction: nil)
                }
                suppressedKeyCodes.insert(keyCode)
                return HotkeyMatchOutcome(shouldConsumeEvent: true, triggeredAction: match.action)
            }

            return .passThrough

        case .keyUp:
            // Consume the matching keyUp even if the user released the modifier before releasing the key
            // or the abort context flipped to idle before keyUp, so the active app never sees an orphaned keyUp.
            if suppressedKeyCodes.remove(keyCode) != nil {
                return HotkeyMatchOutcome(shouldConsumeEvent: true, triggeredAction: nil)
            }
            return .passThrough
        }
    }

    /// Clears suppressed-key state (e.g., when macOS re-enables a timed-out `CGEventTap`).
    public mutating func reset() {
        suppressedKeyCodes.removeAll(keepingCapacity: false)
    }
}

/// Tracks the most recently active physical HID keyboard within a tight staleness window so `CGEventTap`
/// can attribute key events to a specific `(vendorID, productID)` without falsely matching stale devices
/// or Karabiner's virtual HID keyboard.
public struct RecentKeyboardDeviceTracker: Sendable {
    private let maxAgeSeconds: TimeInterval
    private var lastDevice: KeyboardDeviceIdentifier?
    private var lastTimestamp: TimeInterval?

    public init(maxAgeSeconds: TimeInterval = 0.25) {
        self.maxAgeSeconds = maxAgeSeconds
    }

    public mutating func recordKeyActivity(
        device: KeyboardDeviceIdentifier,
        at timestamp: TimeInterval,
        isVirtualKeyboard: Bool = false
    ) {
        if isVirtualKeyboard {
            // Virtual HID keyboards (e.g. Karabiner DriverKit VirtualHIDKeyboard) multiplex multiple
            // physical keyboards and must never be attributed to a single physical device-scoped rule.
            lastDevice = nil
            lastTimestamp = nil
            return
        }
        lastDevice = device
        lastTimestamp = timestamp
    }

    public func currentDevice(at timestamp: TimeInterval) -> KeyboardDeviceIdentifier? {
        guard let device = lastDevice, let lastTimestamp else {
            return nil
        }
        let age = timestamp - lastTimestamp
        guard age >= 0, age <= maxAgeSeconds else {
            return nil
        }
        return device
    }

    public mutating func reset() {
        lastDevice = nil
        lastTimestamp = nil
    }
}

/// Thread-safe wrapper around `RecentKeyboardDeviceTracker` allowing the background HID keyboard
/// observer queue to record device activity while `CGEventTap` reads it lock-fast on the main RunLoop.
public final class LockedRecentKeyboardDeviceTracker: @unchecked Sendable {
    private let lock = NSLock()
    private var tracker: RecentKeyboardDeviceTracker

    public init(maxAgeSeconds: TimeInterval = 0.25) {
        self.tracker = RecentKeyboardDeviceTracker(maxAgeSeconds: maxAgeSeconds)
    }

    public func recordKeyActivity(
        device: KeyboardDeviceIdentifier,
        at timestamp: TimeInterval,
        isVirtualKeyboard: Bool = false
    ) {
        lock.lock()
        tracker.recordKeyActivity(device: device, at: timestamp, isVirtualKeyboard: isVirtualKeyboard)
        lock.unlock()
    }

    public func currentDevice(at timestamp: TimeInterval) -> KeyboardDeviceIdentifier? {
        lock.lock()
        let device = tracker.currentDevice(at: timestamp)
        lock.unlock()
        return device
    }

    public func reset() {
        lock.lock()
        tracker.reset()
        lock.unlock()
    }
}

/// Lifecycle states for the asynchronous background `IOHIDManager` keyboard observer.
public enum HIDKeyboardObserverState: Sendable, Equatable {
    case idle
    case starting(generation: UInt64)
    case active(generation: UInt64)
    case failedBackoff(attempts: Int, nextRetryAt: TimeInterval)
}

/// Action returned by `HIDKeyboardObserverLifecycle.evaluatePoll(isInputMonitoringGranted:now:)`.
public enum HIDKeyboardObserverPollAction: Sendable, Equatable {
    case none
    case start(generation: UInt64)
    case teardown
}

/// Guards `IOHIDManager` startup/retry behavior against unbounded polling loops and overlapping starts.
public struct HIDKeyboardObserverLifecycle: Sendable, Equatable {
    public static let defaultBackoffScheduleSeconds: [TimeInterval] = [5, 15, 45, 120, 300]
    public static let defaultMaxAttempts: Int = 5

    public let backoffScheduleSeconds: [TimeInterval]
    public let maxAttempts: Int
    public private(set) var state: HIDKeyboardObserverState = .idle
    private var nextGeneration: UInt64 = 1
    private var consecutiveFailures: Int = 0

    public init(
        backoffScheduleSeconds: [TimeInterval] = HIDKeyboardObserverLifecycle.defaultBackoffScheduleSeconds,
        maxAttempts: Int = HIDKeyboardObserverLifecycle.defaultMaxAttempts
    ) {
        self.backoffScheduleSeconds = backoffScheduleSeconds
        self.maxAttempts = max(0, maxAttempts)
    }

    public mutating func evaluatePoll(
        isInputMonitoringGranted: Bool,
        now: TimeInterval
    ) -> HIDKeyboardObserverPollAction {
        let safeNow = now.isFinite ? now : 0

        guard isInputMonitoringGranted else {
            consecutiveFailures = 0
            switch state {
            case .starting, .active:
                state = .idle
                return .teardown
            case .failedBackoff, .idle:
                state = .idle
                return .none
            }
        }

        switch state {
        case .starting, .active:
            return .none
        case .idle:
            let generation = allocateGeneration()
            state = .starting(generation: generation)
            return .start(generation: generation)
        case .failedBackoff(let attempts, let nextRetryAt):
            if maxAttempts > 0 && attempts >= maxAttempts {
                return .none
            }
            if safeNow < nextRetryAt {
                return .none
            }
            let generation = allocateGeneration()
            state = .starting(generation: generation)
            return .start(generation: generation)
        }
    }

    @discardableResult
    public mutating func recordStartSucceeded(generation: UInt64) -> Bool {
        guard state == .starting(generation: generation) else {
            return false
        }
        consecutiveFailures = 0
        state = .active(generation: generation)
        return true
    }

    @discardableResult
    public mutating func recordStartFailed(generation: UInt64, now: TimeInterval) -> Bool {
        guard state == .starting(generation: generation) else {
            return false
        }
        let safeNow = now.isFinite ? now : 0
        consecutiveFailures += 1
        let delay = backoffDelay(forAttempt: consecutiveFailures)
        state = .failedBackoff(attempts: consecutiveFailures, nextRetryAt: safeNow + delay)
        return true
    }

    public mutating func markStopped() {
        consecutiveFailures = 0
        state = .idle
    }

    public mutating func resetBackoff() {
        if case .failedBackoff = state {
            consecutiveFailures = 0
            state = .idle
        }
    }

    private mutating func allocateGeneration() -> UInt64 {
        let generation = nextGeneration
        nextGeneration &+= 1
        if nextGeneration == 0 {
            nextGeneration = 1
        }
        return generation
    }

    private func backoffDelay(forAttempt attempt: Int) -> TimeInterval {
        guard !backoffScheduleSeconds.isEmpty else {
            return 5.0
        }
        let index = min(max(0, attempt - 1), backoffScheduleSeconds.count - 1)
        let candidate = backoffScheduleSeconds[index]
        guard candidate.isFinite, candidate >= 0 else {
            return 5.0
        }
        return candidate
    }
}
