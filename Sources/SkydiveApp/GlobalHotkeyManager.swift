import AppKit
import ApplicationServices
import Carbon.HIToolbox
import Foundation
import IOKit.hid
import IOKit.hidsystem
import SkydiveCore

/// Backwards-compatible alias for `SkydiveHotkeyTrigger`.
public typealias SkydiveHotkeyAction = SkydiveHotkeyTrigger

/// Events emitted while `GlobalHotkeyManager` is in live shortcut-recording mode.
public enum HotkeyRecordingEvent: Sendable, Equatable {
    case captured(RecordedHotkeyCapture)
    case rejectedInvalidKey(String)
    case cancelled
}

/// Registers system-wide macOS global hotkeys without requiring focus on Skydive:
/// - Primary dictation toggle:
///   - Default (`Fn + Space` on Apple keyboards) + user-configurable per-keyboard overrides
///     (e.g. `Left Option + Space` on Razer Ornata Chroma `5426:542`).
///   - Supports live click-to-record shortcut capture with automatic physical keyboard detection via `IOHIDManager`.
/// - Secondary shortcuts (`⌥⇧Space`, `⌥⇧F`): registered via Carbon `RegisterEventHotKey`.
@MainActor
public final class GlobalHotkeyManager {
    private static let signature: OSType = 0x534B5944 // 'SKYD'
    private static let leftAltDeviceFlagMask: UInt64 = 0x00000020  // NX_DEVICELALTKEYMASK
    private static let rightAltDeviceFlagMask: UInt64 = 0x00000040 // NX_DEVICERALTKEYMASK

    public private(set) var isFnSpaceTapActive: Bool = false
    public private(set) var isRecordingShortcut: Bool = false
    public private(set) var attachedKeyboards: [AttachedKeyboardInfo] = []
    public var onTapStatusChange: (@MainActor (Bool) -> Void)?
    public var onAttachedKeyboardsChange: (@MainActor ([AttachedKeyboardInfo]) -> Void)?
    /// Synchronous predicate queried by the `CGEventTap` callback on the main RunLoop to decide
    /// whether bare `Escape` should be consumed to abort active voice/insertion or passed through
    /// untouched to the focused application.
    public var shouldInterceptEscapeAbort: (@MainActor () -> Bool)?

    private var eventHandlerRef: EventHandlerRef?
    private var hotKeyRefs: [EventHotKeyRef] = []
    private var callback: (@MainActor (SkydiveHotkeyTrigger) -> Void)?
    private var recordingCallback: (@MainActor (HotkeyRecordingEvent) -> Void)?
    private var suppressedRecordingKeyCodes: Set<UInt16> = []

    private var eventTap: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private let hidQueue = DispatchQueue(label: "com.skydive.hid-keyboard-observer", qos: .userInteractive)
    private var hidObserverLifecycle = HIDKeyboardObserverLifecycle()
    private var hidSession: HIDKeyboardObserverSession?
    private let recentKeyboardTracker = LockedRecentKeyboardDeviceTracker(maxAgeSeconds: 0.25)
    private var activeConfiguration: SkydiveHotkeyConfiguration = .default
    private var matcher = GlobalHotkeyEventMatcher(bindings: SkydiveHotkeyConfiguration.default.buildBindings())
    private var retryTimer: Timer?
    private let isInputMonitoringGranted: () -> Bool

    public init(
        isInputMonitoringGranted: @escaping () -> Bool = {
            IOHIDCheckAccess(kIOHIDRequestTypeListenEvent) == kIOHIDAccessTypeGranted
        }
    ) {
        self.isInputMonitoringGranted = isInputMonitoringGranted
    }

    public func registerDefaults(
        configuration: SkydiveHotkeyConfiguration = .default,
        onTrigger: @escaping @MainActor (SkydiveHotkeyTrigger) -> Void
    ) {
        unregisterAll()
        self.callback = onTrigger
        self.activeConfiguration = configuration
        self.matcher = GlobalHotkeyEventMatcher(bindings: configuration.buildBindings())

        installCarbonEventHandler()
        ensureHIDKeyboardObserverInstalledIfPermitted()
        refreshAttachedKeyboards()
        _ = installFnSpaceEventTap()
        syncCarbonFallbackHotkeys()

        // If Accessibility permission is not yet granted at launch, automatically retry arming
        // the CGEventTap every 2 seconds until permission is granted.
        if !isFnSpaceTapActive {
            startRetryTimer()
        }
    }

    /// Hot-reloads the active hotkey bindings from `SkydiveHotkeyConfiguration` without restarting the tap.
    public func applyConfiguration(_ configuration: SkydiveHotkeyConfiguration) {
        activeConfiguration = configuration
        matcher = GlobalHotkeyEventMatcher(bindings: configuration.buildBindings())
        syncCarbonFallbackHotkeys()
    }

    /// Enters live shortcut-recording mode: the next valid keypress is captured (with physical keyboard
    /// auto-detection when not masked by a virtual HID driver) and swallowed without triggering any action.
    public func beginRecording(onEvent: @escaping @MainActor (HotkeyRecordingEvent) -> Void) {
        cancelRecording(notify: false)
        refreshAttachedKeyboards()
        suppressedRecordingKeyCodes.removeAll()
        recentKeyboardTracker.reset()
        recordingCallback = onEvent
        isRecordingShortcut = true
        syncCarbonFallbackHotkeys()
    }

    /// Exits live shortcut-recording mode without modifying bindings.
    public func cancelRecording(notify: Bool = true) {
        let cb = recordingCallback
        recordingCallback = nil
        isRecordingShortcut = false
        syncCarbonFallbackHotkeys()
        if notify {
            cb?(.cancelled)
        }
    }

    /// Asynchronously re-scans physically attached HID keyboards (excluding Karabiner / iCUE virtual
    /// keyboards) without blocking the main thread. Returns the most recently discovered list immediately.
    @discardableResult
    public func refreshAttachedKeyboards() -> [AttachedKeyboardInfo] {
        if let session = hidSession {
            session.requestKeyboardSnapshot()
            return attachedKeyboards
        }
        hidQueue.async { [weak self] in
            let discovered = Self.enumeratePhysicalKeyboardsFromIORegistry()
            Task { @MainActor [weak self] in
                self?.updateAttachedKeyboards(discovered)
            }
        }
        return attachedKeyboards
    }

    /// Attempts to install (or re-verify) the `Fn + Space` `CGEventTap`.
    @discardableResult
    public func ensureEventTapInstalled() -> Bool {
        ensureHIDKeyboardObserverInstalledIfPermitted()
        if let tap = eventTap {
            if !CGEvent.tapIsEnabled(tap: tap) {
                CGEvent.tapEnable(tap: tap, enable: true)
            }
            let enabled = CGEvent.tapIsEnabled(tap: tap)
            updateTapActive(enabled)
            if enabled {
                stopRetryTimer()
                return true
            }
            teardownEventTap()
        }
        let installed = installFnSpaceEventTap()
        if installed {
            stopRetryTimer()
        }
        return installed
    }

    public func unregisterAll() {
        cancelRecording(notify: false)
        stopRetryTimer()
        teardownEventTap()
        teardownHIDKeyboardObserver()

        for ref in hotKeyRefs {
            UnregisterEventHotKey(ref)
        }
        hotKeyRefs.removeAll()
        if let handler = eventHandlerRef {
            RemoveEventHandler(handler)
            eventHandlerRef = nil
        }
    }

    /// Arms or tears down the asynchronous background `IOHIDManager` keyboard observer according to
    /// the pre-probed Input Monitoring status and bounded retry backoff. Never blocks the main thread.
    public func syncHIDKeyboardObserver(
        isInputMonitoringGranted granted: Bool,
        now: TimeInterval = ProcessInfo.processInfo.systemUptime
    ) {
        switch hidObserverLifecycle.evaluatePoll(isInputMonitoringGranted: granted, now: now) {
        case .none:
            return
        case .teardown:
            teardownHIDKeyboardObserver()
        case .start(let generation):
            if let existing = hidSession {
                existing.stop()
                hidSession = nil
            }
            let session = HIDKeyboardObserverSession(
                queue: hidQueue,
                tracker: recentKeyboardTracker,
                onKeyboardsChanged: { [weak self] keyboards in
                    Task { @MainActor [weak self] in
                        self?.updateAttachedKeyboards(keyboards)
                    }
                }
            )
            hidSession = session
            session.start { [weak self] succeeded in
                Task { @MainActor [weak self] in
                    guard let self else {
                        if succeeded {
                            session.stop()
                        }
                        return
                    }
                    if succeeded {
                        let accepted = self.hidObserverLifecycle.recordStartSucceeded(generation: generation)
                        if !accepted || self.hidSession !== session {
                            session.stop()
                        }
                    } else {
                        let recorded = self.hidObserverLifecycle.recordStartFailed(
                            generation: generation,
                            now: ProcessInfo.processInfo.systemUptime
                        )
                        if recorded && self.hidSession === session {
                            self.hidSession = nil
                        }
                        session.stop()
                    }
                }
            }
        }
    }

    /// Arms the non-seized `IOHIDManager` keyboard observer ONLY if Input Monitoring is already granted,
    /// avoiding any surprise macOS Input Monitoring dialog during launch or background polling.
    public func ensureHIDKeyboardObserverInstalledIfPermitted() {
        syncHIDKeyboardObserver(isInputMonitoringGranted: isInputMonitoringGranted())
    }

    /// Clears a `.failedBackoff` state so the next poll can retry once (e.g., after system wake).
    public func resetHIDObserverBackoff() {
        hidObserverLifecycle.resetBackoff()
    }

    // MARK: - Non-Seized Background IOHID Keyboard Source Observer & IORegistry Enumeration

    private func updateAttachedKeyboards(_ discovered: [AttachedKeyboardInfo]) {
        if attachedKeyboards != discovered {
            attachedKeyboards = discovered
            onAttachedKeyboardsChange?(discovered)
        }
    }

    private func teardownHIDKeyboardObserver() {
        hidObserverLifecycle.markStopped()
        if let session = hidSession {
            session.stop()
            hidSession = nil
        }
        recentKeyboardTracker.reset()
    }

    nonisolated fileprivate static func isVirtualKeyboardProduct(_ productName: String) -> Bool {
        productName.localizedCaseInsensitiveContains("Karabiner")
            || productName.localizedCaseInsensitiveContains("VirtualHID")
    }

    nonisolated fileprivate static func buildKeyboardInfo(
        productName: String,
        isBuiltIn: Bool,
        transport: String,
        rawVID: Int?,
        rawPID: Int?
    ) -> (info: AttachedKeyboardInfo, isVirtual: Bool)? {
        let trimmedProduct = productName.trimmingCharacters(in: .whitespacesAndNewlines)
        let isVirtual = isVirtualKeyboardProduct(trimmedProduct)

        let identifier: KeyboardDeviceIdentifier
        let resolvedName: String
        if isBuiltIn {
            identifier = KeyboardDeviceIdentifier(
                vendorID: rawVID ?? KeyboardDeviceIdentifier.appleInternalKeyboard.vendorID,
                productID: rawPID ?? KeyboardDeviceIdentifier.appleInternalKeyboard.productID,
                isBuiltIn: true
            )
            resolvedName = trimmedProduct.isEmpty ? "Apple Internal Keyboard" : trimmedProduct
        } else {
            guard let vid = rawVID, let pid = rawPID, vid > 0, pid > 0 else {
                return nil
            }
            identifier = KeyboardDeviceIdentifier(vendorID: vid, productID: pid, isBuiltIn: false)
            resolvedName = trimmedProduct.isEmpty ? "USB Keyboard (\(vid):\(pid))" : trimmedProduct
        }

        return (
            AttachedKeyboardInfo(device: identifier, productName: resolvedName, transport: transport),
            isVirtual
        )
    }

    nonisolated fileprivate static func extractKeyboardInfo(from device: IOHIDDevice) -> (info: AttachedKeyboardInfo, isVirtual: Bool)? {
        let productName = (IOHIDDeviceGetProperty(device, kIOHIDProductKey as CFString) as? String) ?? ""
        let isBuiltIn = (IOHIDDeviceGetProperty(device, kIOHIDBuiltInKey as CFString) as? NSNumber)?.boolValue ?? false
        let transport = (IOHIDDeviceGetProperty(device, kIOHIDTransportKey as CFString) as? String)
            ?? (isBuiltIn ? "Built-in" : "USB")
        let rawVID = (IOHIDDeviceGetProperty(device, kIOHIDVendorIDKey as CFString) as? NSNumber)?.intValue
        let rawPID = (IOHIDDeviceGetProperty(device, kIOHIDProductIDKey as CFString) as? NSNumber)?.intValue
        return buildKeyboardInfo(
            productName: productName,
            isBuiltIn: isBuiltIn,
            transport: transport,
            rawVID: rawVID,
            rawPID: rawPID
        )
    }

    nonisolated fileprivate static func sortedUniqueKeyboards(from infos: [AttachedKeyboardInfo]) -> [AttachedKeyboardInfo] {
        var byKey: [String: AttachedKeyboardInfo] = [:]
        for info in infos {
            byKey[info.id] = info
        }
        return byKey.values.sorted { lhs, rhs in
            if lhs.isBuiltIn != rhs.isBuiltIn {
                return !lhs.isBuiltIn // show attached external keyboards first
            }
            return lhs.productName.localizedCaseInsensitiveCompare(rhs.productName) == .orderedAscending
        }
    }

    /// Non-opening, TCC-free IORegistry keyboard enumeration fallback safe to invoke without Input Monitoring.
    nonisolated private static func enumeratePhysicalKeyboardsFromIORegistry() -> [AttachedKeyboardInfo] {
        guard let matching = IOServiceMatching("IOHIDDevice") else {
            return []
        }
        var iterator: io_iterator_t = 0
        guard IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iterator) == KERN_SUCCESS else {
            return []
        }
        defer { IOObjectRelease(iterator) }

        var collected: [AttachedKeyboardInfo] = []
        while case let service = IOIteratorNext(iterator), service != 0 {
            defer { IOObjectRelease(service) }
            guard serviceConformsToKeyboard(service) else {
                continue
            }
            let productName = registryStringProperty(service, key: kIOHIDProductKey) ?? ""
            let isBuiltIn = registryIntProperty(service, key: kIOHIDBuiltInKey).map { $0 != 0 } ?? false
            let transport = registryStringProperty(service, key: kIOHIDTransportKey)
                ?? (isBuiltIn ? "Built-in" : "USB")
            let rawVID = registryIntProperty(service, key: kIOHIDVendorIDKey)
            let rawPID = registryIntProperty(service, key: kIOHIDProductIDKey)
            if let extracted = buildKeyboardInfo(
                productName: productName,
                isBuiltIn: isBuiltIn,
                transport: transport,
                rawVID: rawVID,
                rawPID: rawPID
            ), !extracted.isVirtual {
                collected.append(extracted.info)
            }
        }
        return sortedUniqueKeyboards(from: collected)
    }

    nonisolated private static func serviceConformsToKeyboard(_ service: io_registry_entry_t) -> Bool {
        let primaryPage = registryIntProperty(service, key: kIOHIDPrimaryUsagePageKey)
        let primaryUsage = registryIntProperty(service, key: kIOHIDPrimaryUsageKey)
        if primaryPage == kHIDPage_GenericDesktop && primaryUsage == kHIDUsage_GD_Keyboard {
            return true
        }
        if let cfPairs = IORegistryEntryCreateCFProperty(
            service,
            kIOHIDDeviceUsagePairsKey as CFString,
            kCFAllocatorDefault,
            0
        )?.takeRetainedValue() as? [[String: Any]] {
            for pair in cfPairs {
                let page = (pair[kIOHIDDeviceUsagePageKey] as? NSNumber)?.intValue
                let usage = (pair[kIOHIDDeviceUsageKey] as? NSNumber)?.intValue
                if page == kHIDPage_GenericDesktop && usage == kHIDUsage_GD_Keyboard {
                    return true
                }
            }
        }
        return false
    }

    nonisolated private static func registryStringProperty(_ service: io_registry_entry_t, key: String) -> String? {
        IORegistryEntryCreateCFProperty(service, key as CFString, kCFAllocatorDefault, 0)?
            .takeRetainedValue() as? String
    }

    nonisolated private static func registryIntProperty(_ service: io_registry_entry_t, key: String) -> Int? {
        (IORegistryEntryCreateCFProperty(service, key as CFString, kCFAllocatorDefault, 0)?
            .takeRetainedValue() as? NSNumber)?.intValue
    }

    // MARK: - Fn + Space & Device-Scoped CGEventTap

    @discardableResult
    private func installFnSpaceEventTap() -> Bool {
        teardownEventTap()

        let mask = (CGEventMask(1) << CGEventType.keyDown.rawValue)
            | (CGEventMask(1) << CGEventType.keyUp.rawValue)

        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        guard let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .defaultTap,
            eventsOfInterest: mask,
            callback: { _, type, event, userData -> Unmanaged<CGEvent>? in
                guard let userData else {
                    return Unmanaged.passUnretained(event)
                }
                let manager = Unmanaged<GlobalHotkeyManager>.fromOpaque(userData).takeUnretainedValue()
                return manager.handleCGEvent(type: type, event: event)
            },
            userInfo: selfPtr
        ) else {
            updateTapActive(false)
            return false
        }

        let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)

        self.eventTap = tap
        self.runLoopSource = source
        self.matcher.reset()
        updateTapActive(true)
        return true
    }

    private func teardownEventTap() {
        if let source = runLoopSource {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), source, .commonModes)
            runLoopSource = nil
        }
        if let tap = eventTap {
            CGEvent.tapEnable(tap: tap, enable: false)
            CFMachPortInvalidate(tap)
            eventTap = nil
        }
        matcher.reset()
        suppressedRecordingKeyCodes.removeAll()
        updateTapActive(false)
    }

    private func handleCGEvent(type: CGEventType, event: CGEvent) -> Unmanaged<CGEvent>? {
        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            matcher.reset()
            recentKeyboardTracker.reset()
            suppressedRecordingKeyCodes.removeAll()
            if let tap = eventTap {
                CGEvent.tapEnable(tap: tap, enable: true)
            }
            return Unmanaged.passUnretained(event)
        }

        let kind: HotkeyKeyEventKind
        switch type {
        case .keyDown:
            kind = .keyDown
        case .keyUp:
            kind = .keyUp
        default:
            return Unmanaged.passUnretained(event)
        }

        let keyCode = UInt16(event.getIntegerValueField(.keyboardEventKeycode))
        let isAutorepeat = event.getIntegerValueField(.keyboardEventAutorepeat) != 0
        let modifiers = Self.convertModifiers(event.flags, keyCode: keyCode)
        let optionSide = Self.extractOptionSide(event.flags)
        let sourceDevice = recentKeyboardTracker.currentDevice(at: ProcessInfo.processInfo.systemUptime)

        // Swallow orphaned keyUp from a just-recorded shortcut so it never leaks to the frontmost app.
        if kind == .keyUp && suppressedRecordingKeyCodes.remove(keyCode) != nil {
            return nil
        }

        if let recordHandler = recordingCallback {
            return handleRecordingEvent(
                keyCode: keyCode,
                kind: kind,
                modifiers: modifiers,
                isAutorepeat: isAutorepeat,
                sourceDevice: sourceDevice,
                optionSide: optionSide,
                handler: recordHandler
            )
        }

        let isAbortActive = shouldInterceptEscapeAbort?() ?? false
        let outcome = matcher.handleKeyEvent(
            keyCode: keyCode,
            kind: kind,
            modifiers: modifiers,
            isAutorepeat: isAutorepeat,
            sourceDevice: sourceDevice,
            optionSide: optionSide,
            isAbortContextActive: isAbortActive
        )

        if let action = outcome.triggeredAction {
            // Event tap source is attached to CFRunLoopGetMain(), so invoking dispatch directly avoids
            // an extra MainActor Task hop before microphone capture starts (callback itself is non-blocking).
            self.dispatch(action)
        }

        if outcome.shouldConsumeEvent {
            return nil
        }
        return Unmanaged.passUnretained(event)
    }

    private func handleRecordingEvent(
        keyCode: UInt16,
        kind: HotkeyKeyEventKind,
        modifiers: HotkeyModifiers,
        isAutorepeat: Bool,
        sourceDevice: KeyboardDeviceIdentifier?,
        optionSide: HotkeyModifierSide?,
        handler: @escaping @MainActor (HotkeyRecordingEvent) -> Void
    ) -> Unmanaged<CGEvent>? {
        guard kind == .keyDown else {
            return nil
        }
        if isAutorepeat || HotkeyKeyCodeCatalog.modifierOnlyKeyCodes.contains(keyCode) {
            return nil
        }

        suppressedRecordingKeyCodes.insert(keyCode)

        if keyCode == HotkeyKeyCodeCatalog.escapeKeyCode && modifiers.isEmpty {
            recordingCallback = nil
            isRecordingShortcut = false
            syncCarbonFallbackHotkeys()
            handler(.cancelled)
            return nil
        }

        guard HotkeyKeyCodeCatalog.isValidHotkey(keyCode: keyCode, modifiers: modifiers) else {
            handler(.rejectedInvalidKey("Use a modifier (Fn, Option, Ctrl, Cmd) + key, or a function key (F1–F20)."))
            return nil
        }

        let chord = HotkeyChord(
            keyCode: keyCode,
            modifiers: modifiers,
            displayName: HotkeyKeyCodeCatalog.formatChord(
                keyCode: keyCode,
                modifiers: modifiers,
                optionSide: optionSide
            )
        )
        let deviceName = sourceDevice.flatMap { dev in
            attachedKeyboards.first(where: { $0.device == dev })?.productName
        }

        recordingCallback = nil
        isRecordingShortcut = false
        syncCarbonFallbackHotkeys()
        handler(
            .captured(
                RecordedHotkeyCapture(
                    chord: chord,
                    optionSide: modifiers.contains(.option) ? optionSide : nil,
                    detectedDevice: sourceDevice,
                    detectedDeviceName: deviceName
                )
            )
        )
        return nil
    }

    private static func convertModifiers(_ flags: CGEventFlags, keyCode: UInt16) -> HotkeyModifiers {
        var result: HotkeyModifiers = []
        if flags.contains(.maskSecondaryFn) { result.insert(.fn) }
        if flags.contains(.maskCommand) { result.insert(.command) }
        if flags.contains(.maskAlternate) { result.insert(.option) }
        if flags.contains(.maskControl) { result.insert(.control) }
        if flags.contains(.maskShift) { result.insert(.shift) }
        return HotkeyKeyCodeCatalog.normalizedModifiers(for: keyCode, rawModifiers: result)
    }

    private static func extractOptionSide(_ flags: CGEventFlags) -> HotkeyModifierSide? {
        guard flags.contains(.maskAlternate) else { return nil }
        let raw = flags.rawValue
        let hasLeft = (raw & leftAltDeviceFlagMask) != 0
        let hasRight = (raw & rightAltDeviceFlagMask) != 0
        switch (hasLeft, hasRight) {
        case (true, false): return .left
        case (false, true): return .right
        case (true, true): return .both
        case (false, false): return nil
        }
    }

    private func startRetryTimer() {
        stopRetryTimer()
        retryTimer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                if AXIsProcessTrusted() {
                    _ = self.ensureEventTapInstalled()
                }
            }
        }
    }

    private func stopRetryTimer() {
        retryTimer?.invalidate()
        retryTimer = nil
    }

    private func updateTapActive(_ active: Bool) {
        if isFnSpaceTapActive != active {
            isFnSpaceTapActive = active
            syncCarbonFallbackHotkeys()
            onTapStatusChange?(active)
        }
    }

    // MARK: - Dynamic Carbon Fallback Hotkeys (active only when CGEventTap is unavailable)

    private func installCarbonEventHandler() {
        var eventType = EventTypeSpec(
            eventClass: OSType(kEventClassKeyboard),
            eventKind: UInt32(kEventHotKeyPressed)
        )

        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        InstallEventHandler(
            GetApplicationEventTarget(),
            { _, eventRef, userData -> OSStatus in
                guard let userData, let eventRef else { return OSStatus(eventNotHandledErr) }
                var hotKeyID = EventHotKeyID()
                let status = GetEventParameter(
                    eventRef,
                    EventParamName(kEventParamDirectObject),
                    EventParamType(typeEventHotKeyID),
                    nil,
                    MemoryLayout<EventHotKeyID>.size,
                    nil,
                    &hotKeyID
                )
                guard status == noErr, let action = SkydiveHotkeyTrigger(rawValue: hotKeyID.id) else {
                    return OSStatus(eventNotHandledErr)
                }
                let manager = Unmanaged<GlobalHotkeyManager>.fromOpaque(userData).takeUnretainedValue()
                Task { @MainActor in
                    manager.dispatch(action)
                }
                return noErr
            },
            1,
            &eventType,
            selfPtr,
            &eventHandlerRef
        )
    }

    private func syncCarbonFallbackHotkeys() {
        for ref in hotKeyRefs {
            UnregisterEventHotKey(ref)
        }
        hotKeyRefs.removeAll()

        // When CGEventTap is active or we are actively recording a new shortcut,
        // keep Carbon unregistered so there are zero duplicate or leaked triggers.
        guard !isFnSpaceTapActive, !isRecordingShortcut, eventHandlerRef != nil else {
            return
        }

        for action in SkydiveHotkeyTrigger.configurableActions {
            let chord = activeConfiguration.chord(for: action)
            guard let carbonMods = HotkeyKeyCodeCatalog.carbonModifiers(for: chord.modifiers) else {
                continue
            }
            registerCarbonHotKey(
                id: action.rawValue,
                keyCode: UInt32(chord.keyCode),
                modifiers: carbonMods
            )
        }
    }

    private func registerCarbonHotKey(id: UInt32, keyCode: UInt32, modifiers: UInt32) {
        let hotKeyID = EventHotKeyID(signature: Self.signature, id: id)
        var ref: EventHotKeyRef?
        let status = RegisterEventHotKey(keyCode, modifiers, hotKeyID, GetApplicationEventTarget(), 0, &ref)
        if status == noErr, let ref {
            hotKeyRefs.append(ref)
        }
    }

    private func dispatch(_ action: SkydiveHotkeyTrigger) {
        callback?(action)
    }
}

/// Serialized background `IOHIDManager` session running strictly on `queue`.
/// Uses `kIOHIDManagerOptionIndependentDevices` so opening the manager never blocks on or fails
/// because of a single seized USB keyboard (e.g., Karabiner-Elements), and opens each non-virtual
/// physical keyboard individually with proper `Activate` / `Cancel` / `Close` cleanup.
private final class HIDKeyboardObserverSession: @unchecked Sendable {
    private let queue: DispatchQueue
    private let tracker: LockedRecentKeyboardDeviceTracker
    private let onKeyboardsChanged: @Sendable ([AttachedKeyboardInfo]) -> Void

    // Mutated strictly on `queue`.
    private var manager: IOHIDManager?
    private var managerActivated: Bool = false
    private var isStopped: Bool = false
    private var matchedDevices: [UInt: IOHIDDevice] = [:]
    private var openedDevices: [UInt: IOHIDDevice] = [:]
    private var loggedOpenFailureKeys: Set<String> = []

    init(
        queue: DispatchQueue,
        tracker: LockedRecentKeyboardDeviceTracker,
        onKeyboardsChanged: @escaping @Sendable ([AttachedKeyboardInfo]) -> Void
    ) {
        self.queue = queue
        self.tracker = tracker
        self.onKeyboardsChanged = onKeyboardsChanged
    }

    func start(completion: @escaping @Sendable (Bool) -> Void) {
        queue.async { [self] in
            guard !isStopped else {
                completion(false)
                return
            }

            let mgr = IOHIDManagerCreate(
                kCFAllocatorDefault,
                IOOptionBits(IOHIDManagerOptions.independentDevices.rawValue)
            )
            let match: [String: Any] = [
                kIOHIDDeviceUsagePageKey as String: kHIDPage_GenericDesktop,
                kIOHIDDeviceUsageKey as String: kHIDUsage_GD_Keyboard,
            ]
            IOHIDManagerSetDeviceMatching(mgr, match as CFDictionary)

            // Context pointer stays valid until the manager cancel handler executes on `queue`,
            // which holds a strong reference to `self` and `mgr`.
            let selfPtr = Unmanaged.passUnretained(self).toOpaque()
            IOHIDManagerRegisterDeviceMatchingCallback(
                mgr,
                { context, _, _, device in
                    guard let context else { return }
                    let session = Unmanaged<HIDKeyboardObserverSession>.fromOpaque(context).takeUnretainedValue()
                    session.handleDeviceMatched(device)
                },
                selfPtr
            )
            IOHIDManagerRegisterDeviceRemovalCallback(
                mgr,
                { context, _, _, device in
                    guard let context else { return }
                    let session = Unmanaged<HIDKeyboardObserverSession>.fromOpaque(context).takeUnretainedValue()
                    session.handleDeviceRemoved(device)
                },
                selfPtr
            )

            IOHIDManagerSetDispatchQueue(mgr, queue)
            let boxedManager = Unmanaged.passRetained(mgr)
            let managerPtr = UInt(bitPattern: boxedManager.toOpaque())
            IOHIDManagerSetCancelHandler(mgr) {
                // Keep `self` alive until cancellation finishes delivering all callbacks.
                _ = self
                guard let raw = UnsafeMutableRawPointer(bitPattern: managerPtr) else { return }
                let unmanagedMgr = Unmanaged<IOHIDManager>.fromOpaque(raw)
                let activeMgr = unmanagedMgr.takeRetainedValue()
                IOHIDManagerClose(activeMgr, IOOptionBits(kIOHIDOptionsTypeNone))
            }

            let status = IOHIDManagerOpen(mgr, IOOptionBits(kIOHIDOptionsTypeNone))
            guard status == kIOReturnSuccess else {
                SkydiveRuntimeLogger.shared.warn(
                    "hotkeys",
                    "IOHIDManagerOpen failed status=\(status); falling back to IORegistry enumeration with backoff"
                )
                // Per IOHIDManager.h contract: an inactive manager with a dispatch queue set must
                // be activated and cancelled so its cancel handler closes and releases cleanly.
                IOHIDManagerActivate(mgr)
                IOHIDManagerCancel(mgr)
                completion(false)
                return
            }

            self.manager = mgr
            self.managerActivated = true
            IOHIDManagerActivate(mgr)
            completion(true)
        }
    }

    func stop() {
        queue.async { [self] in
            guard !isStopped else { return }
            isStopped = true

            let toCancel = Array(openedDevices.values)
            openedDevices.removeAll()
            matchedDevices.removeAll()
            loggedOpenFailureKeys.removeAll()
            for device in toCancel {
                IOHIDDeviceCancel(device)
            }

            if let mgr = manager {
                manager = nil
                if managerActivated {
                    managerActivated = false
                    IOHIDManagerCancel(mgr)
                }
            }
        }
    }

    func requestKeyboardSnapshot() {
        queue.async { [self] in
            guard !isStopped else { return }
            publishKeyboardsSnapshot()
        }
    }

    private func handleDeviceMatched(_ device: IOHIDDevice) {
        guard !isStopped else { return }
        let ptrKey = UInt(bitPattern: Unmanaged.passUnretained(device).toOpaque())
        matchedDevices[ptrKey] = device
        publishKeyboardsSnapshot()

        guard let extracted = GlobalHotkeyManager.extractKeyboardInfo(from: device),
              !extracted.isVirtual
        else {
            return
        }
        guard openedDevices[ptrKey] == nil else {
            return
        }

        let openStatus = IOHIDDeviceOpen(device, IOOptionBits(kIOHIDOptionsTypeNone))
        guard openStatus == kIOReturnSuccess else {
            if loggedOpenFailureKeys.insert(extracted.info.id).inserted {
                SkydiveRuntimeLogger.shared.warn(
                    "hotkeys",
                    "IOHIDDeviceOpen skipped for \"\(extracted.info.productName)\" (\(extracted.info.id)) status=\(openStatus)"
                )
            }
            return
        }

        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        IOHIDDeviceRegisterInputValueCallback(
            device,
            { context, _, _, value in
                guard let context else { return }
                let session = Unmanaged<HIDKeyboardObserverSession>.fromOpaque(context).takeUnretainedValue()
                session.handleInputValue(value)
            },
            selfPtr
        )
        IOHIDDeviceSetDispatchQueue(device, queue)

        let boxedDevice = Unmanaged.passRetained(device)
        let devicePtr = UInt(bitPattern: boxedDevice.toOpaque())
        IOHIDDeviceSetCancelHandler(device) {
            // Keep `self` alive until cancellation finishes delivering all input callbacks.
            _ = self
            guard let raw = UnsafeMutableRawPointer(bitPattern: devicePtr) else { return }
            let unmanagedDev = Unmanaged<IOHIDDevice>.fromOpaque(raw)
            let activeDev = unmanagedDev.takeRetainedValue()
            IOHIDDeviceClose(activeDev, IOOptionBits(kIOHIDOptionsTypeNone))
        }

        openedDevices[ptrKey] = device
        IOHIDDeviceActivate(device)
    }

    private func handleDeviceRemoved(_ device: IOHIDDevice) {
        let ptrKey = UInt(bitPattern: Unmanaged.passUnretained(device).toOpaque())
        matchedDevices.removeValue(forKey: ptrKey)
        if let opened = openedDevices.removeValue(forKey: ptrKey) {
            IOHIDDeviceCancel(opened)
        }
        guard !isStopped else { return }
        publishKeyboardsSnapshot()
    }

    private func handleInputValue(_ value: IOHIDValue) {
        guard !isStopped else { return }
        let element = IOHIDValueGetElement(value)
        let usagePage = IOHIDElementGetUsagePage(element)
        let usage = IOHIDElementGetUsage(element)
        // Observe standard keyboard/keypad usages (0x04..0xE7) on press so we know which physical
        // keyboard generated the current chord without interfering with any key delivery.
        guard usagePage == UInt32(kHIDPage_KeyboardOrKeypad),
              usage >= 0x04, usage <= 0xE7,
              IOHIDValueGetIntegerValue(value) != 0
        else {
            return
        }

        let device = IOHIDElementGetDevice(element)
        guard let extracted = GlobalHotkeyManager.extractKeyboardInfo(from: device) else {
            return
        }

        tracker.recordKeyActivity(
            device: extracted.info.device,
            at: ProcessInfo.processInfo.systemUptime,
            isVirtualKeyboard: extracted.isVirtual
        )
    }

    private func publishKeyboardsSnapshot() {
        var collected: [AttachedKeyboardInfo] = []
        for device in matchedDevices.values {
            if let extracted = GlobalHotkeyManager.extractKeyboardInfo(from: device),
               !extracted.isVirtual
            {
                collected.append(extracted.info)
            }
        }
        onKeyboardsChanged(GlobalHotkeyManager.sortedUniqueKeyboards(from: collected))
    }
}
