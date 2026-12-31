import XCTest
@testable import SkydiveCore

final class MenuBarAndSettingsLayoutTests: XCTestCase {
    // MARK: - Settings Tabs

    func testSettingsTabsHaveUniqueIDsAndNonEmptyMetadata() {
        let tabs = SkydiveSettingsTab.allCases
        XCTAssertEqual(tabs.count, 5)
        XCTAssertEqual(Set(tabs.map(\.id)).count, tabs.count)
        for tab in tabs {
            XCTAssertFalse(tab.title.isEmpty, "title must not be empty for \(tab)")
            XCTAssertFalse(tab.shortTitle.isEmpty, "shortTitle must not be empty for \(tab)")
            XCTAssertFalse(tab.symbolName.isEmpty, "symbolName must not be empty for \(tab)")
        }
    }

    // MARK: - Popover Sizing Policy

    func testMaxScrollBodyHeightHandlesInvalidTinyZoomedAndLargeScreens() {
        let defaultCap = MenuBarPopoverSizingPolicy.maxPopoverHeightCap
            - MenuBarPopoverSizingPolicy.pinnedChromeReserveHeight

        // Nil, zero, negative, NaN, and infinity fall back to the desktop cap.
        for invalid: Double? in [nil, 0, -100, .nan, .infinity, -.infinity] {
            XCTAssertEqual(
                MenuBarPopoverSizingPolicy.maxScrollBodyHeight(screenVisibleHeight: invalid),
                defaultCap,
                "Expected defaultCap for screenVisibleHeight=\(String(describing: invalid))"
            )
        }

        // Tiny screens clamp safely without negative/NaN height.
        let tiny = MenuBarPopoverSizingPolicy.maxScrollBodyHeight(screenVisibleHeight: 200)
        XCTAssertGreaterThanOrEqual(tiny, 76)
        XCTAssertTrue(tiny.isFinite)

        // Realistic zoomed & laptop screens fit within screen height minus margin.
        let realisticHeights: [Double] = [320, 500, 600, 640, 800, 900]
        var previous = 0.0
        for height in realisticHeights {
            let maxBody = MenuBarPopoverSizingPolicy.maxScrollBodyHeight(screenVisibleHeight: height)
            XCTAssertGreaterThanOrEqual(maxBody, previous, "maxScrollBodyHeight must be monotonic")
            XCTAssertLessThanOrEqual(
                maxBody + MenuBarPopoverSizingPolicy.pinnedChromeReserveHeight,
                height - MenuBarPopoverSizingPolicy.screenVerticalMargin,
                "Popover must fit within visible height \(height) minus margin"
            )
            previous = maxBody
        }

        // Large external monitors stay capped at maxPopoverHeightCap.
        XCTAssertEqual(MenuBarPopoverSizingPolicy.maxScrollBodyHeight(screenVisibleHeight: 1440), defaultCap)
        XCTAssertEqual(MenuBarPopoverSizingPolicy.maxScrollBodyHeight(screenVisibleHeight: 2160), defaultCap)
    }

    func testResolveScrollContainerHeightHugsShortContentAndCapsOverflow() {
        let screenHeight: Double = 600
        let maxBody = MenuBarPopoverSizingPolicy.maxScrollBodyHeight(screenVisibleHeight: screenHeight)

        // Unmeasured / invalid content uses fallback capped at maxBody.
        let expectedFallback = min(MenuBarPopoverSizingPolicy.defaultScrollBodyFallbackHeight, maxBody)
        for unmeasured: Double in [0, -25, .nan, .infinity] {
            XCTAssertEqual(
                MenuBarPopoverSizingPolicy.resolveScrollContainerHeight(
                    measuredContentHeight: unmeasured,
                    screenVisibleHeight: screenHeight
                ),
                expectedFallback
            )
        }

        // Short content hugs tightly.
        XCTAssertEqual(
            MenuBarPopoverSizingPolicy.resolveScrollContainerHeight(
                measuredContentHeight: 185,
                screenVisibleHeight: screenHeight
            ),
            185
        )

        // Exact cap boundary.
        XCTAssertEqual(
            MenuBarPopoverSizingPolicy.resolveScrollContainerHeight(
                measuredContentHeight: maxBody,
                screenVisibleHeight: screenHeight
            ),
            maxBody
        )

        // Overflowing content caps cleanly so ScrollView scrolls internally.
        XCTAssertEqual(
            MenuBarPopoverSizingPolicy.resolveScrollContainerHeight(
                measuredContentHeight: 1200,
                screenVisibleHeight: screenHeight
            ),
            maxBody
        )

        // Very short screen caps even the fallback.
        let tinyMax = MenuBarPopoverSizingPolicy.maxScrollBodyHeight(screenVisibleHeight: 260)
        XCTAssertEqual(
            MenuBarPopoverSizingPolicy.resolveScrollContainerHeight(
                measuredContentHeight: 0,
                screenVisibleHeight: 260
            ),
            min(MenuBarPopoverSizingPolicy.defaultScrollBodyFallbackHeight, tinyMax)
        )
    }

    func testSettingsWindowDimensionsClampToScreenBoundsAndHandleInvalidInputs() {
        // Invalid / nil screens use ideal defaults.
        let defaults = MenuBarPopoverSizingPolicy.settingsWindowDimensions(
            screenVisibleWidth: nil,
            screenVisibleHeight: nil
        )
        XCTAssertEqual(defaults.width, MenuBarPopoverSizingPolicy.idealSettingsWidth)
        XCTAssertEqual(defaults.height, MenuBarPopoverSizingPolicy.idealSettingsHeight)
        XCTAssertEqual(defaults.minWidth, MenuBarPopoverSizingPolicy.idealSettingsMinWidth)
        XCTAssertEqual(defaults.minHeight, MenuBarPopoverSizingPolicy.idealSettingsMinHeight)

        let invalid = MenuBarPopoverSizingPolicy.settingsWindowDimensions(
            screenVisibleWidth: .nan,
            screenVisibleHeight: -400
        )
        XCTAssertEqual(invalid, defaults)

        // Small / zoomed screens clamp cleanly inside margins with min <= size.
        let small = MenuBarPopoverSizingPolicy.settingsWindowDimensions(
            screenVisibleWidth: 640,
            screenVisibleHeight: 480
        )
        XCTAssertLessThanOrEqual(small.width, 640 - MenuBarPopoverSizingPolicy.settingsHorizontalMargin)
        XCTAssertLessThanOrEqual(small.height, 480 - MenuBarPopoverSizingPolicy.settingsVerticalMargin)
        XCTAssertLessThanOrEqual(small.minWidth, small.width)
        XCTAssertLessThanOrEqual(small.minHeight, small.height)

        let medium = MenuBarPopoverSizingPolicy.settingsWindowDimensions(
            screenVisibleWidth: 800,
            screenVisibleHeight: 600
        )
        XCTAssertEqual(medium.width, MenuBarPopoverSizingPolicy.idealSettingsWidth)
        XCTAssertEqual(medium.height, 540)
        XCTAssertLessThanOrEqual(medium.minHeight, medium.height)

        // Extreme tiny display respects minimum readable floor.
        let extreme = MenuBarPopoverSizingPolicy.settingsWindowDimensions(
            screenVisibleWidth: 280,
            screenVisibleHeight: 220
        )
        XCTAssertEqual(extreme.width, 360)
        XCTAssertEqual(extreme.height, 300)
        XCTAssertLessThanOrEqual(extreme.minWidth, extreme.width)
        XCTAssertLessThanOrEqual(extreme.minHeight, extreme.height)
    }

    func testResolvedSettingsContentSizeRestoresCollapsedWindowAndClampsOverflow() {
        let desktopDims = MenuBarPopoverSizingPolicy.settingsWindowDimensions(
            screenVisibleWidth: 1440,
            screenVisibleHeight: 900
        )

        // Collapsed, tiny, negative, and NaN content sizes must always restore to ideal default size.
        let collapsedInputs: [(Double, Double)] = [
            (0, 0),
            (120, 40),
            (-50, -20),
            (.nan, .infinity),
            (desktopDims.minWidth - 1, desktopDims.minHeight - 1),
        ]
        for (w, h) in collapsedInputs {
            let resolved = MenuBarPopoverSizingPolicy.resolvedSettingsContentSize(
                currentWidth: w,
                currentHeight: h,
                screenVisibleWidth: 1440,
                screenVisibleHeight: 900
            )
            XCTAssertEqual(
                resolved,
                SettingsWindowSize(width: desktopDims.width, height: desktopDims.height),
                "Expected collapsed size (\(w), \(h)) to restore to default (\(desktopDims.width), \(desktopDims.height))"
            )
        }

        // Valid user-resized window within screen bounds is preserved unchanged.
        let preserved = MenuBarPopoverSizingPolicy.resolvedSettingsContentSize(
            currentWidth: 680,
            currentHeight: 520,
            screenVisibleWidth: 1440,
            screenVisibleHeight: 900
        )
        XCTAssertEqual(preserved, SettingsWindowSize(width: 680, height: 520))

        // Partially collapsed (only height collapsed) restores just the collapsed dimension.
        let partialCollapse = MenuBarPopoverSizingPolicy.resolvedSettingsContentSize(
            currentWidth: 800,
            currentHeight: 80,
            screenVisibleWidth: 1440,
            screenVisibleHeight: 900
        )
        XCTAssertEqual(partialCollapse, SettingsWindowSize(width: 800, height: desktopDims.height))

        // Oversized window on zoomed 800x600 display clamps cleanly inside screen margins.
        let clampedZoomed = MenuBarPopoverSizingPolicy.resolvedSettingsContentSize(
            currentWidth: 1200,
            currentHeight: 900,
            screenVisibleWidth: 800,
            screenVisibleHeight: 600
        )
        XCTAssertEqual(clampedZoomed, SettingsWindowSize(width: 760, height: 540))

        // Extreme tiny display clamps safely without NaN or min > size.
        let tinyDims = MenuBarPopoverSizingPolicy.settingsWindowDimensions(
            screenVisibleWidth: 300,
            screenVisibleHeight: 240
        )
        let clampedTiny = MenuBarPopoverSizingPolicy.resolvedSettingsContentSize(
            currentWidth: 0,
            currentHeight: 900,
            screenVisibleWidth: 300,
            screenVisibleHeight: 240
        )
        XCTAssertTrue(clampedTiny.width.isFinite)
        XCTAssertTrue(clampedTiny.height.isFinite)
        XCTAssertEqual(clampedTiny.width, tinyDims.width)
        XCTAssertEqual(clampedTiny.height, tinyDims.height)
        XCTAssertLessThanOrEqual(tinyDims.minWidth, clampedTiny.width)
        XCTAssertLessThanOrEqual(tinyDims.minHeight, clampedTiny.height)
    }

    // MARK: - Attention Banner Resolver

    func testAttentionResolverHealthyStateReturnsNilBanner() {
        let healthy = MenuBarAttentionState()
        XCTAssertNil(MenuBarAttentionResolver.resolve(healthy))
        XCTAssertEqual(MenuBarAttentionResolver.indicatorSeverity(for: healthy), .none)
        XCTAssertEqual(MenuBarAttentionResolver.defaultTab(for: healthy), .dictation)
    }

    func testAttentionResolverRespectsStrictPriorityAndTabRouting() {
        // Every alert active simultaneously -> all missing permissions win together in priority order.
        let missingSnapshot = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(
                accessibilityTrusted: false,
                microphoneStatus: .notDetermined,
                inputMonitoringStatus: .denied,
                systemAudioRecordedState: .notRequested,
                screenRecordingGranted: false,
                terminalAutomationStatus: .denied,
                speechRecognitionStatus: .denied
            ),
            policy: SkydivePermissionPolicyContext(
                hotkeyTapActive: false,
                perKeyboardOverridesEnabled: true,
                musicEchoCancellationEnabled: true,
                captureSystemAudioForFlagging: true,
                appleSpeechFallbackActive: false,
                isTerminalRunning: true,
                dismissedOptionalPermissions: [.terminalAutomation]
            )
        )
        var state = MenuBarAttentionState(
            permissionSnapshot: missingSnapshot,
            isCheckingOrUpdating: true,
            updateMessage: "Downloading v1.0…",
            updateFraction: 1.8,
            isDownloadingModels: true,
            modelDownloadMessage: "Downloading VAD…",
            modelDownloadFraction: -0.2,
            missingDefaultModelCount: 2,
            hasAvailableUpdate: true,
            availableUpdateLabel: "v1.0"
        )
        XCTAssertEqual(
            MenuBarAttentionResolver.resolve(state),
            .permissionsMissing(missingSnapshot.missingForMenuBar)
        )
        XCTAssertEqual(
            missingSnapshot.missingForMenuBar.map(\.kind),
            [.accessibility, .microphone, .inputMonitoring, .systemAudioRecording, .screenRecording]
        )
        XCTAssertEqual(MenuBarAttentionResolver.indicatorSeverity(for: state), .warning)
        XCTAssertEqual(MenuBarAttentionResolver.defaultTab(for: state), .diagnostics)

        // Hotkey tap inactive alone also triggers permissions warning.
        state.permissionSnapshot = SkydivePermissionSnapshot.resolve(
            signals: MacOSRawPermissionSignals(accessibilityTrusted: true),
            policy: SkydivePermissionPolicyContext(hotkeyTapActive: false)
        )
        if case .permissionsMissing(let entries) = MenuBarAttentionResolver.resolve(state) {
            XCTAssertEqual(entries.map(\.kind), [.accessibility])
            XCTAssertEqual(entries.first?.status, .denied)
        } else {
            XCTFail("Expected permissionsMissing banner when hotkey tap is inactive")
        }

        // Once all surfaced permissions are granted -> update in progress wins next, clamping fraction > 1 to 1.
        state.permissionSnapshot = .allGranted
        XCTAssertEqual(
            MenuBarAttentionResolver.resolve(state),
            .updateInProgress(message: "Downloading v1.0…", fraction: 1.0)
        )
        XCTAssertEqual(MenuBarAttentionResolver.indicatorSeverity(for: state), .info)
        XCTAssertEqual(MenuBarAttentionResolver.defaultTab(for: state), .modelsAndUpdates)

        // Model download in progress wins next, clamping negative fraction to 0.
        state.isCheckingOrUpdating = false
        XCTAssertEqual(
            MenuBarAttentionResolver.resolve(state),
            .modelDownloadInProgress(message: "Downloading VAD…", fraction: 0.0)
        )
        XCTAssertEqual(MenuBarAttentionResolver.indicatorSeverity(for: state), .info)
        XCTAssertEqual(MenuBarAttentionResolver.defaultTab(for: state), .modelsAndUpdates)

        // Missing default models wins next.
        state.isDownloadingModels = false
        XCTAssertEqual(MenuBarAttentionResolver.resolve(state), .missingDefaultModels(count: 2))
        XCTAssertEqual(MenuBarAttentionResolver.indicatorSeverity(for: state), .warning)
        XCTAssertEqual(MenuBarAttentionResolver.defaultTab(for: state), .modelsAndUpdates)

        // Negative/zero missing count is ignored; update available wins last.
        state.missingDefaultModelCount = -1
        XCTAssertEqual(MenuBarAttentionResolver.resolve(state), .updateAvailable(label: "v1.0"))
        XCTAssertEqual(MenuBarAttentionResolver.indicatorSeverity(for: state), .info)
        XCTAssertEqual(MenuBarAttentionResolver.defaultTab(for: state), .modelsAndUpdates)

        // Empty labels and NaN fractions produce clean fallbacks.
        let emptyFallback = MenuBarAttentionState(
            isCheckingOrUpdating: true,
            updateMessage: "   ",
            updateFraction: .nan
        )
        XCTAssertEqual(
            MenuBarAttentionResolver.resolve(emptyFallback),
            .updateInProgress(message: "Updating Skydive…", fraction: 0)
        )

        let emptyModelFallback = MenuBarAttentionState(
            isDownloadingModels: true,
            modelDownloadMessage: "",
            modelDownloadFraction: .infinity
        )
        XCTAssertEqual(
            MenuBarAttentionResolver.resolve(emptyModelFallback),
            .modelDownloadInProgress(message: "Downloading models…", fraction: 0)
        )

        let emptyUpdateLabel = MenuBarAttentionState(
            hasAvailableUpdate: true,
            availableUpdateLabel: "  \n "
        )
        XCTAssertEqual(
            MenuBarAttentionResolver.resolve(emptyUpdateLabel),
            .updateAvailable(label: "Update available")
        )
    }

    // MARK: - Retention Countdown Formatter

    func testRetentionCountdownFormatterEdgeCases() {
        XCTAssertEqual(RetentionCountdownFormatter.format(remainingSeconds: -5), "Expiring…")
        XCTAssertEqual(RetentionCountdownFormatter.format(remainingSeconds: 0), "Expiring…")
        XCTAssertEqual(RetentionCountdownFormatter.format(remainingSeconds: 1), "Auto-deletes in 1s")
        XCTAssertEqual(RetentionCountdownFormatter.format(remainingSeconds: 59), "Auto-deletes in 59s")
        XCTAssertEqual(RetentionCountdownFormatter.format(remainingSeconds: 60), "Auto-deletes in 1m 00s")
        XCTAssertEqual(RetentionCountdownFormatter.format(remainingSeconds: 61), "Auto-deletes in 1m 01s")
        XCTAssertEqual(RetentionCountdownFormatter.format(remainingSeconds: 125), "Auto-deletes in 2m 05s")
    }
}
