import Foundation

/// Persisted per-keyboard primary dictation hotkey override.
public struct KeyboardHotkeyOverride: Codable, Sendable, Equatable, Identifiable {
    public let device: KeyboardDeviceIdentifier
    public var deviceName: String
    public var chord: HotkeyChord
    public var requiredOptionSide: HotkeyModifierSide?
    public var updatedAt: Date

    public var id: String { device.storageKey }

    public init(
        device: KeyboardDeviceIdentifier,
        deviceName: String,
        chord: HotkeyChord,
        requiredOptionSide: HotkeyModifierSide? = nil,
        updatedAt: Date = Date()
    ) {
        self.device = device
        self.deviceName = deviceName
        self.chord = chord
        self.requiredOptionSide = requiredOptionSide
        self.updatedAt = Date(timeIntervalSince1970: floor(updatedAt.timeIntervalSince1970))
    }

    public var displayShortcut: String {
        HotkeyKeyCodeCatalog.formatChord(
            keyCode: chord.keyCode,
            modifiers: chord.modifiers,
            optionSide: requiredOptionSide
        )
    }
}

/// Complete user-editable hotkey configuration persisted in `~/.skydive/hotkey_config.json`.
public struct SkydiveHotkeyConfiguration: Codable, Sendable, Equatable {
    public var defaultPrimaryChord: HotkeyChord
    public var defaultOptionSide: HotkeyModifierSide?
    public var keyboardOverrides: [KeyboardHotkeyOverride]
    public var enablePerKeyboardOverrides: Bool
    public var syncWithKarabiner: Bool
    public var readSelectedTextChord: HotkeyChord
    public var readSelectedTextOptionSide: HotkeyModifierSide?
    public var toggleInteractionModeChord: HotkeyChord
    public var toggleInteractionModeOptionSide: HotkeyModifierSide?
    public var flagLastInteractionChord: HotkeyChord
    public var flagLastInteractionOptionSide: HotkeyModifierSide?

    public init(
        defaultPrimaryChord: HotkeyChord = .fnSpace,
        defaultOptionSide: HotkeyModifierSide? = nil,
        keyboardOverrides: [KeyboardHotkeyOverride] = Self.defaultKeyboardOverrides,
        enablePerKeyboardOverrides: Bool = true,
        syncWithKarabiner: Bool = true,
        readSelectedTextChord: HotkeyChord = .optionShiftR,
        readSelectedTextOptionSide: HotkeyModifierSide? = nil,
        toggleInteractionModeChord: HotkeyChord = .optionShiftSpace,
        toggleInteractionModeOptionSide: HotkeyModifierSide? = nil,
        flagLastInteractionChord: HotkeyChord = .optionShiftF,
        flagLastInteractionOptionSide: HotkeyModifierSide? = nil
    ) {
        self.defaultPrimaryChord = defaultPrimaryChord
        self.defaultOptionSide = defaultOptionSide
        self.keyboardOverrides = keyboardOverrides
        self.enablePerKeyboardOverrides = enablePerKeyboardOverrides
        self.syncWithKarabiner = syncWithKarabiner
        self.readSelectedTextChord = readSelectedTextChord
        self.readSelectedTextOptionSide = readSelectedTextOptionSide
        self.toggleInteractionModeChord = toggleInteractionModeChord
        self.toggleInteractionModeOptionSide = toggleInteractionModeOptionSide
        self.flagLastInteractionChord = flagLastInteractionChord
        self.flagLastInteractionOptionSide = flagLastInteractionOptionSide
    }

    private enum CodingKeys: String, CodingKey {
        case defaultPrimaryChord
        case defaultOptionSide
        case keyboardOverrides
        case enablePerKeyboardOverrides
        case syncWithKarabiner
        case readSelectedTextChord
        case readSelectedTextOptionSide
        case toggleInteractionModeChord
        case toggleInteractionModeOptionSide
        case flagLastInteractionChord
        case flagLastInteractionOptionSide
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.defaultPrimaryChord = try c.decodeIfPresent(HotkeyChord.self, forKey: .defaultPrimaryChord) ?? .fnSpace
        self.defaultOptionSide = try c.decodeIfPresent(HotkeyModifierSide.self, forKey: .defaultOptionSide)
        self.keyboardOverrides = try c.decodeIfPresent([KeyboardHotkeyOverride].self, forKey: .keyboardOverrides) ?? Self.defaultKeyboardOverrides
        self.enablePerKeyboardOverrides = try c.decodeIfPresent(Bool.self, forKey: .enablePerKeyboardOverrides) ?? true
        self.syncWithKarabiner = try c.decodeIfPresent(Bool.self, forKey: .syncWithKarabiner) ?? true
        self.readSelectedTextChord = try c.decodeIfPresent(HotkeyChord.self, forKey: .readSelectedTextChord) ?? .optionShiftR
        self.readSelectedTextOptionSide = try c.decodeIfPresent(HotkeyModifierSide.self, forKey: .readSelectedTextOptionSide)
        self.toggleInteractionModeChord = try c.decodeIfPresent(HotkeyChord.self, forKey: .toggleInteractionModeChord) ?? .optionShiftSpace
        self.toggleInteractionModeOptionSide = try c.decodeIfPresent(HotkeyModifierSide.self, forKey: .toggleInteractionModeOptionSide)
        self.flagLastInteractionChord = try c.decodeIfPresent(HotkeyChord.self, forKey: .flagLastInteractionChord) ?? .optionShiftF
        self.flagLastInteractionOptionSide = try c.decodeIfPresent(HotkeyModifierSide.self, forKey: .flagLastInteractionOptionSide)
    }

    public static let defaultKeyboardOverrides: [KeyboardHotkeyOverride] = [
        KeyboardHotkeyOverride(
            device: .razerOrnataChroma,
            deviceName: "Razer Ornata Chroma",
            chord: .leftOptionSpace,
            requiredOptionSide: .left
        ),
    ]

    public static let `default` = SkydiveHotkeyConfiguration()

    /// Normalizes `optionSide` so multi-modifier chords (e.g. `Option + Shift + R`) match both Left and Right Option.
    public static func normalizedOptionSide(
        for modifiers: HotkeyModifiers,
        rawSide: HotkeyModifierSide?
    ) -> HotkeyModifierSide? {
        modifiers == [.option] ? rawSide : nil
    }

    /// Returns the currently configured chord for `action`.
    public func chord(for action: SkydiveHotkeyTrigger) -> HotkeyChord {
        switch action {
        case .primaryVoiceToggle: return defaultPrimaryChord
        case .readSelectedText: return readSelectedTextChord
        case .toggleInteractionMode: return toggleInteractionModeChord
        case .flagLastInteraction: return flagLastInteractionChord
        case .abortCurrentInsertion: return action.defaultChord
        }
    }

    /// Returns the required Option key side for `action` (non-nil only for single-modifier Option chords).
    public func optionSide(for action: SkydiveHotkeyTrigger) -> HotkeyModifierSide? {
        switch action {
        case .primaryVoiceToggle: return defaultOptionSide
        case .readSelectedText: return readSelectedTextOptionSide
        case .toggleInteractionMode: return toggleInteractionModeOptionSide
        case .flagLastInteraction: return flagLastInteractionOptionSide
        case .abortCurrentInsertion: return nil
        }
    }

    /// Human-readable label for `action`.
    public func displayShortcut(for action: SkydiveHotkeyTrigger) -> String {
        let c = chord(for: action)
        return HotkeyKeyCodeCatalog.formatChord(
            keyCode: c.keyCode,
            modifiers: c.modifiers,
            optionSide: optionSide(for: action)
        )
    }

    /// True if `action` has been changed from its built-in default chord.
    public func isCustomized(action: SkydiveHotkeyTrigger) -> Bool {
        let current = chord(for: action)
        let def = action.defaultChord
        return current.keyCode != def.keyCode
            || current.modifiers != def.modifiers
            || optionSide(for: action) != nil
    }

    /// Detects whether `(chord, optionSide)` collides with another configurable action.
    public func conflictingAction(
        for chord: HotkeyChord,
        optionSide: HotkeyModifierSide?,
        excluding action: SkydiveHotkeyTrigger
    ) -> SkydiveHotkeyTrigger? {
        let normalizedModifiers = HotkeyKeyCodeCatalog.normalizedModifiers(
            for: chord.keyCode,
            rawModifiers: chord.modifiers
        )
        let normalizedSide = Self.normalizedOptionSide(for: normalizedModifiers, rawSide: optionSide)
        for other in SkydiveHotkeyTrigger.configurableActions where other != action {
            let otherChord = self.chord(for: other)
            let otherModifiers = HotkeyKeyCodeCatalog.normalizedModifiers(
                for: otherChord.keyCode,
                rawModifiers: otherChord.modifiers
            )
            guard otherChord.keyCode == chord.keyCode,
                  otherModifiers == normalizedModifiers
            else { continue }
            let otherSide = Self.normalizedOptionSide(for: otherModifiers, rawSide: self.optionSide(for: other))
            if otherSide == nil || normalizedSide == nil || otherSide == normalizedSide {
                return other
            }
        }
        return nil
    }

    /// Updates the global chord for any configurable action.
    public mutating func setChord(
        _ chord: HotkeyChord,
        optionSide: HotkeyModifierSide? = nil,
        for action: SkydiveHotkeyTrigger
    ) {
        let normalizedModifiers = HotkeyKeyCodeCatalog.normalizedModifiers(
            for: chord.keyCode,
            rawModifiers: chord.modifiers
        )
        let normalizedSide = Self.normalizedOptionSide(for: normalizedModifiers, rawSide: optionSide)
        let normalizedChord = HotkeyChord(
            keyCode: chord.keyCode,
            modifiers: normalizedModifiers,
            displayName: HotkeyKeyCodeCatalog.formatChord(
                keyCode: chord.keyCode,
                modifiers: normalizedModifiers,
                optionSide: normalizedSide
            )
        )
        switch action {
        case .primaryVoiceToggle:
            defaultPrimaryChord = normalizedChord
            defaultOptionSide = normalizedSide
        case .readSelectedText:
            readSelectedTextChord = normalizedChord
            readSelectedTextOptionSide = normalizedSide
        case .toggleInteractionMode:
            toggleInteractionModeChord = normalizedChord
            toggleInteractionModeOptionSide = normalizedSide
        case .flagLastInteraction:
            flagLastInteractionChord = normalizedChord
            flagLastInteractionOptionSide = normalizedSide
        case .abortCurrentInsertion:
            break
        }
    }

    /// Reverts a single configurable action back to its built-in default chord.
    public mutating func resetChord(for action: SkydiveHotkeyTrigger) {
        setChord(action.defaultChord, optionSide: nil, for: action)
    }

    /// Looks up the active override for a specific keyboard (if enabled and configured).
    public func override(for device: KeyboardDeviceIdentifier) -> KeyboardHotkeyOverride? {
        guard enablePerKeyboardOverrides else { return nil }
        return keyboardOverrides.first(where: { $0.device == device })
    }

    /// Overwrites (or inserts) the hotkey override for a specific attached keyboard.
    public mutating func setOverride(
        for device: KeyboardDeviceIdentifier,
        deviceName: String,
        chord: HotkeyChord,
        optionSide: HotkeyModifierSide? = nil,
        at timestamp: Date = Date()
    ) {
        let normalizedModifiers = HotkeyKeyCodeCatalog.normalizedModifiers(
            for: chord.keyCode,
            rawModifiers: chord.modifiers
        )
        let normalizedChord = HotkeyChord(
            keyCode: chord.keyCode,
            modifiers: normalizedModifiers,
            displayName: HotkeyKeyCodeCatalog.formatChord(
                keyCode: chord.keyCode,
                modifiers: normalizedModifiers,
                optionSide: optionSide
            )
        )
        let entry = KeyboardHotkeyOverride(
            device: device,
            deviceName: deviceName,
            chord: normalizedChord,
            requiredOptionSide: normalizedModifiers.contains(.option) ? optionSide : nil,
            updatedAt: timestamp
        )
        if let idx = keyboardOverrides.firstIndex(where: { $0.device == device }) {
            keyboardOverrides[idx] = entry
        } else {
            keyboardOverrides.append(entry)
        }
    }

    /// Removes the custom override for a specific keyboard, reverting it to `defaultPrimaryChord`.
    public mutating func removeOverride(for device: KeyboardDeviceIdentifier) {
        keyboardOverrides.removeAll { $0.device == device }
    }

    /// Builds the ordered list of `GlobalHotkeyEventMatcher.Binding` entries for `CGEventTap`.
    /// Device-scoped primary overrides are checked first; keyboards with an explicit override are excluded
    /// from the global primary fallback when their physical `sourceDevice` is directly observed.
    /// Global secondary action bindings (`readSelectedText`, `toggleInteractionMode`, `flagLastInteraction`)
    /// are appended afterwards so every action is handled through one canonical matcher.
    public func buildBindings() -> [GlobalHotkeyEventMatcher.Binding] {
        var result: [GlobalHotkeyEventMatcher.Binding] = []
        var overriddenDevices: Set<KeyboardDeviceIdentifier> = []

        if enablePerKeyboardOverrides {
            for override in keyboardOverrides {
                overriddenDevices.insert(override.device)
                result.append(
                    GlobalHotkeyEventMatcher.Binding(
                        chord: override.chord,
                        action: .primaryVoiceToggle,
                        requiredDevice: override.device,
                        requiredOptionSide: override.requiredOptionSide
                    )
                )
            }
        }

        // Global primary fallback (handles Apple keyboards with default Fn+Space, and Karabiner-translated
        // events whose sourceDevice is nil because Karabiner funnels through its virtual keyboard).
        result.append(
            GlobalHotkeyEventMatcher.Binding(
                chord: defaultPrimaryChord,
                action: .primaryVoiceToggle,
                requiredDevice: nil,
                excludedDevices: overriddenDevices,
                requiredOptionSide: defaultOptionSide
            )
        )

        // Configurable global action bindings (reader mode, mode toggle, flag last interaction).
        for action in [
            SkydiveHotkeyTrigger.readSelectedText,
            SkydiveHotkeyTrigger.toggleInteractionMode,
            SkydiveHotkeyTrigger.flagLastInteraction,
        ] {
            result.append(
                GlobalHotkeyEventMatcher.Binding(
                    chord: chord(for: action),
                    action: action,
                    requiredDevice: nil,
                    requiredOptionSide: optionSide(for: action)
                )
            )
        }

        return result
    }

    /// Compact summary label for menus/tooltips reflecting default and attached keyboard overrides.
    public func summaryLabel(attachedKeyboards: [AttachedKeyboardInfo]) -> String {
        let defaultLabel = HotkeyKeyCodeCatalog.formatChord(
            keyCode: defaultPrimaryChord.keyCode,
            modifiers: defaultPrimaryChord.modifiers,
            optionSide: defaultOptionSide
        )
        guard enablePerKeyboardOverrides else {
            return defaultLabel
        }
        var labels: [String] = [defaultLabel]
        for kb in attachedKeyboards {
            if let ov = override(for: kb.device) {
                let text = ov.displayShortcut
                if !labels.contains(text) {
                    labels.append(text)
                }
            }
        }
        return labels.joined(separator: " / ")
    }
}

/// Atomic JSON persistence for `SkydiveHotkeyConfiguration` (`~/.skydive/hotkey_config.json`).
public struct HotkeyConfigurationStore: Sendable {
    public let fileURL: URL

    public init(fileURL: URL? = nil) {
        self.fileURL = fileURL ?? Self.defaultFileURL()
    }

    public static func defaultFileURL() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".skydive", isDirectory: true)
            .appendingPathComponent("hotkey_config.json", isDirectory: false)
    }

    public func load() -> SkydiveHotkeyConfiguration {
        guard FileManager.default.fileExists(atPath: fileURL.path),
              let data = try? Data(contentsOf: fileURL)
        else {
            return .default
        }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        guard let decoded = try? decoder.decode(SkydiveHotkeyConfiguration.self, from: data) else {
            return .default
        }
        return decoded
    }

    @discardableResult
    public func save(_ config: SkydiveHotkeyConfiguration) -> Bool {
        let dir = fileURL.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            encoder.dateEncodingStrategy = .iso8601
            let data = try encoder.encode(config)
            try data.write(to: fileURL, options: [.atomic])
            return true
        } catch {
            return false
        }
    }
}

/// Synchronizes Skydive's per-keyboard hotkey overrides into Karabiner-Elements' `karabiner.json`
/// so physical keyboards seized by Karabiner still enforce strict per-device shortcuts.
///
/// Only touches rules whose `description` starts with `"[Skydive] "` (plus migrates the legacy
/// Razer Ornata Chroma rule if present), leaving all user rules and device profiles intact.
public enum KarabinerHotkeySync {
    public static let managedRulePrefix = "[Skydive] "
    private static let legacyRazerRuleDescription =
        "Razer Ornata Chroma: Left Option+Space -> Fn+Space (Skydive dictation toggle)"

    public static var defaultConfigURL: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".config/karabiner/karabiner.json", isDirectory: false)
    }

    public static func isKarabinerConfigPresent(at url: URL = defaultConfigURL) -> Bool {
        FileManager.default.fileExists(atPath: url.path)
    }

    public enum SyncResult: Sendable, Equatable {
        case synced(ruleCount: Int)
        case skippedConfigNotFound
        case failed(String)
    }

    /// Rewrites only Skydive-managed `complex_modifications.rules` in `karabiner.json`.
    @discardableResult
    public static func sync(
        configuration: SkydiveHotkeyConfiguration,
        karabinerConfigURL: URL = defaultConfigURL
    ) -> SyncResult {
        guard FileManager.default.fileExists(atPath: karabinerConfigURL.path) else {
            return .skippedConfigNotFound
        }

        do {
            let raw = try Data(contentsOf: karabinerConfigURL)
            guard var root = try JSONSerialization.jsonObject(with: raw) as? [String: Any],
                  var profiles = root["profiles"] as? [[String: Any]],
                  !profiles.isEmpty
            else {
                return .failed("Invalid karabiner.json structure")
            }

            let selectedIndex = profiles.firstIndex(where: { ($0["selected"] as? Bool) == true }) ?? 0
            var profile = profiles[selectedIndex]
            var complexMods = (profile["complex_modifications"] as? [String: Any]) ?? [:]
            let existingRules = (complexMods["rules"] as? [[String: Any]]) ?? []

            // Keep all non-Skydive user rules untouched; replace only managed/legacy Skydive rules.
            var updatedRules = existingRules.filter { rule in
                guard let desc = rule["description"] as? String else { return true }
                if desc.hasPrefix(managedRulePrefix) { return false }
                if desc == legacyRazerRuleDescription { return false }
                return true
            }

            var addedCount = 0
            if configuration.enablePerKeyboardOverrides && configuration.syncWithKarabiner {
                let targetTo = karabinerToEvent(
                    chord: configuration.defaultPrimaryChord,
                    optionSide: configuration.defaultOptionSide
                )
                if let targetTo {
                    for override in configuration.keyboardOverrides {
                        // Skip no-op override that already matches the default primary chord.
                        if override.chord.keyCode == configuration.defaultPrimaryChord.keyCode
                            && override.chord.modifiers == configuration.defaultPrimaryChord.modifiers
                            && override.requiredOptionSide == configuration.defaultOptionSide
                        {
                            continue
                        }
                        if let rule = buildKarabinerRule(for: override, targetTo: targetTo) {
                            updatedRules.append(rule)
                            addedCount += 1
                        }
                    }
                }
            }

            complexMods["rules"] = updatedRules
            profile["complex_modifications"] = complexMods
            profiles[selectedIndex] = profile
            root["profiles"] = profiles

            let out = try JSONSerialization.data(
                withJSONObject: root,
                options: [.prettyPrinted, .sortedKeys]
            )
            try out.write(to: karabinerConfigURL, options: [.atomic])
            return .synced(ruleCount: addedCount)
        } catch {
            return .failed(error.localizedDescription)
        }
    }

    private static func karabinerToEvent(
        chord: HotkeyChord,
        optionSide: HotkeyModifierSide?
    ) -> [String: Any]? {
        guard let keyCodeName = HotkeyKeyCodeCatalog.karabinerKeyCode(for: chord.keyCode) else {
            return nil
        }
        let mods = karabinerModifiers(chord.modifiers, optionSide: optionSide)
        var event: [String: Any] = ["key_code": keyCodeName]
        if !mods.isEmpty {
            event["modifiers"] = mods
        }
        return event
    }

    private static func buildKarabinerRule(
        for override: KeyboardHotkeyOverride,
        targetTo: [String: Any]
    ) -> [String: Any]? {
        guard let fromKey = HotkeyKeyCodeCatalog.karabinerKeyCode(for: override.chord.keyCode) else {
            return nil
        }
        let deviceIdentifier: [String: Any]
        if override.device.isBuiltIn {
            deviceIdentifier = ["is_built_in_keyboard": true]
        } else {
            deviceIdentifier = [
                "vendor_id": override.device.vendorID,
                "product_id": override.device.productID,
            ]
        }

        var fromObj: [String: Any] = ["key_code": fromKey]
        let mandatoryMods = karabinerModifiers(override.chord.modifiers, optionSide: override.requiredOptionSide)
        if !mandatoryMods.isEmpty {
            fromObj["modifiers"] = ["mandatory": mandatoryMods]
        }

        let manipulator: [String: Any] = [
            "type": "basic",
            "conditions": [
                [
                    "type": "device_if",
                    "identifiers": [deviceIdentifier],
                ],
            ],
            "from": fromObj,
            "to": [targetTo],
        ]

        return [
            "description": "\(managedRulePrefix)\(override.deviceName): \(override.displayShortcut) -> Dictation",
            "manipulators": [manipulator],
        ]
    }

    private static func karabinerModifiers(
        _ modifiers: HotkeyModifiers,
        optionSide: HotkeyModifierSide?
    ) -> [String] {
        var result: [String] = []
        if modifiers.contains(.fn) { result.append("fn") }
        if modifiers.contains(.control) { result.append("control") }
        if modifiers.contains(.option) {
            switch optionSide {
            case .left: result.append("left_option")
            case .right: result.append("right_option")
            case .both, .none: result.append("option")
            }
        }
        if modifiers.contains(.shift) { result.append("shift") }
        if modifiers.contains(.command) { result.append("command") }
        return result
    }
}
