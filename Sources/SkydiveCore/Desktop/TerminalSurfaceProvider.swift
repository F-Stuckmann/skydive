import AppKit
import ApplicationServices
import Foundation

/// Canonical abstraction for enumerating, focusing, and launching commands in macOS Terminal and IDE windows.
public protocol TerminalSurfaceProvider: Sendable {
    func listTerminalTabs() async -> [TerminalTabSnapshot]
    func focusWindow(windowID: Int, tabIndex: Int?, appBundleID: String?) async -> CodableRect?
    func openCommandInNewTerminalTab(command: String) async throws
}

public enum TerminalSurfaceError: Error, Sendable, LocalizedError {
    case permissionRequired
    case scriptExecutionFailed(String)

    public var errorDescription: String? {
        switch self {
        case .permissionRequired:
            return "Terminal Automation permission is required (grant it in the Skydive menu bar or System Settings > Privacy & Security > Automation)."
        case .scriptExecutionFailed(let message):
            return "Terminal automation failed: \(message)"
        }
    }
}

/// Live macOS bridge using `Terminal.app` AppleScript (`Terminal.sdef`) for rich per-tab state
/// (`id`, `bounds`, `tty`, `processes`, `busy`, `custom title`, `contents`) plus `CGWindowList` / `AXUIElement`
/// for third-party terminal/IDE windows (`Cursor`, `VS Code`, `iTerm2`, `Ghostty`, `WezTerm`, `Warp`).
public struct MacOSTerminalSurfaceProvider: TerminalSurfaceProvider, Sendable {
    private static let thirdPartyTerminalAppNames: Set<String> = [
        "iTerm2", "Ghostty", "WezTerm", "kitty", "Warp", "Alacritty", "Cursor", "Code", "Visual Studio Code",
    ]

    private let hasTerminalAutomationPermission: @Sendable () -> Bool

    public init(
        hasTerminalAutomationPermission: @escaping @Sendable () -> Bool = {
            MacOSTerminalAutomationPermission.isGrantedWithoutPrompt()
        }
    ) {
        self.hasTerminalAutomationPermission = hasTerminalAutomationPermission
    }

    public func listTerminalTabs() async -> [TerminalTabSnapshot] {
        var tabs = await fetchAppleTerminalTabs()
        let extraWindows = await fetchThirdPartyTerminalWindows()
        // If a third-party terminal/IDE window (e.g. Ghostty, iTerm2, Cursor) is currently the frontmost app,
        // demote Apple Terminal's internal `frontmost` flag so only the genuinely active terminal is marked frontmost.
        if extraWindows.contains(where: \.isFrontmost) {
            for idx in tabs.indices {
                tabs[idx].isFrontmost = false
            }
        }
        let existingIDs = Set(tabs.map(\.windowID))
        for win in extraWindows where !existingIDs.contains(win.windowID) {
            tabs.append(win)
        }
        return tabs
    }

    public func focusWindow(windowID: Int, tabIndex: Int?, appBundleID: String?) async -> CodableRect? {
        if appBundleID == nil || appBundleID == "com.apple.Terminal" {
            if let rect = await focusAppleTerminalWindow(windowID: windowID, tabIndex: tabIndex) {
                return rect
            }
        }
        return await focusGenericWindow(windowID: windowID)
    }

    public func openCommandInNewTerminalTab(command: String) async throws {
        guard hasTerminalAutomationPermission() else {
            throw TerminalSurfaceError.permissionRequired
        }
        let escaped = Self.escapeForAppleScriptString(command)
        let script = """
        tell application "Terminal"
            activate
            if (count of windows) > 0 then
                do script in new tab "\(escaped)" next to front window
            else
                do script "\(escaped)"
            end if
        end tell
        """
        let result = try await runOSAScript(script)
        _ = result
    }

    // MARK: - Terminal.app AppleScript Snapshot Parser

    private func fetchAppleTerminalTabs() async -> [TerminalTabSnapshot] {
        guard hasTerminalAutomationPermission() else { return [] }
        let script = """
        if application "Terminal" is not running then
            return ""
        end if
        set fieldSep to character id 31
        set recSep to character id 30
        set outText to ""
        tell application "Terminal"
            repeat with w in windows
                try
                    set wId to id of w
                    set wName to name of w
                    set wFront to frontmost of w
                    set b to bounds of w
                    set bStr to ((item 1 of b) as text) & "," & ((item 2 of b) as text) & "," & ((item 3 of b) as text) & "," & ((item 4 of b) as text)
                    set tabCount to count of tabs of w
                    repeat with ti from 1 to tabCount
                        set t to tab ti of w
                        set tCustom to ""
                        try
                            set tCustom to custom title of t
                        end try
                        set tTTY to ""
                        try
                            set tTTY to tty of t
                        end try
                        set tBusy to false
                        try
                            set tBusy to busy of t
                        end try
                        set tSel to false
                        try
                            set tSel to selected of t
                        end try
                        set tProcs to ""
                        try
                            set AppleScript's text item delimiters to ","
                            set tProcs to (processes of t) as text
                            set AppleScript's text item delimiters to ""
                        end try
                        set tContents to ""
                        try
                            set rawC to contents of t
                            if (length of rawC) > 1600 then
                                set tContents to text -1600 thru -1 of rawC
                            else
                                set tContents to rawC
                            end if
                        end try
                        set rec to (wId as text) & fieldSep & (ti as text) & fieldSep & wName & fieldSep & tCustom & fieldSep & tTTY & fieldSep & tProcs & fieldSep & (tBusy as text) & fieldSep & (tSel as text) & fieldSep & (wFront as text) & fieldSep & bStr & fieldSep & tContents
                        set outText to outText & rec & recSep
                    end repeat
                end try
            end repeat
        end tell
        return outText
        """

        guard let raw = try? await runOSAScript(script), !raw.isEmpty else {
            return []
        }
        return Self.parseAppleTerminalSnapshot(raw)
    }

    public static func parseAppleTerminalSnapshot(_ raw: String) -> [TerminalTabSnapshot] {
        let recSep = Character(UnicodeScalar(30))
        let fieldSep = Character(UnicodeScalar(31))

        var tabs: [TerminalTabSnapshot] = []
        for record in raw.split(separator: recSep, omittingEmptySubsequences: true) {
            let fields = record.split(separator: fieldSep, omittingEmptySubsequences: false).map(String.init)
            guard fields.count >= 11, let windowID = Int(fields[0]), let tabIndex = Int(fields[1]) else {
                continue
            }
            let processes = fields[5]
                .split(separator: ",")
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
            let boundsParts = fields[9].split(separator: ",").compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
            let rect: CodableRect?
            if boundsParts.count == 4 {
                // Terminal.app bounds are {left, top, right, bottom}
                let x = boundsParts[0]
                let y = boundsParts[1]
                let width = max(0, boundsParts[2] - boundsParts[0])
                let height = max(0, boundsParts[3] - boundsParts[1])
                rect = CodableRect(x: x, y: y, width: width, height: height)
            } else {
                rect = nil
            }

            tabs.append(
                TerminalTabSnapshot(
                    windowID: windowID,
                    tabIndex: tabIndex,
                    windowTitle: fields[2],
                    customTitle: fields[3],
                    tty: fields[4],
                    processes: processes,
                    isBusy: fields[6].lowercased() == "true",
                    isSelected: fields[7].lowercased() == "true",
                    isFrontmost: fields[8].lowercased() == "true",
                    visibleContents: fields[10],
                    bounds: rect,
                    appBundleID: "com.apple.Terminal",
                    appName: "Terminal"
                )
            )
        }
        return tabs
    }

    private func focusAppleTerminalWindow(windowID: Int, tabIndex: Int?) async -> CodableRect? {
        guard hasTerminalAutomationPermission() else { return nil }
        let tabClause: String
        if let tabIndex, tabIndex > 0 {
            tabClause = """
            if (count of tabs of targetWin) >= \(tabIndex) then
                set selected of tab \(tabIndex) of targetWin to true
            end if
            """
        } else {
            tabClause = ""
        }

        let script = """
        tell application "Terminal"
            activate
            set targetWin to first window whose id is \(windowID)
            \(tabClause)
            set frontmost of targetWin to true
            set b to bounds of targetWin
            return ((item 1 of b) as text) & "," & ((item 2 of b) as text) & "," & ((item 3 of b) as text) & "," & ((item 4 of b) as text)
        end tell
        """
        guard let output = try? await runOSAScript(script) else { return nil }
        let nums = output
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .split(separator: ",")
            .compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
        guard nums.count == 4 else { return nil }
        return CodableRect(x: nums[0], y: nums[1], width: max(0, nums[2] - nums[0]), height: max(0, nums[3] - nums[1]))
    }

    // MARK: - Generic macOS Window Discovery & Raising

    private func fetchThirdPartyTerminalWindows() async -> [TerminalTabSnapshot] {
        await MainActor.run {
            guard let infoList = CGWindowListCopyWindowInfo(
                [.optionOnScreenOnly, .excludeDesktopElements],
                kCGNullWindowID
            ) as? [[String: Any]] else {
                return []
            }

            let runningApps = NSWorkspace.shared.runningApplications
            let frontmostPID = NSWorkspace.shared.frontmostApplication?.processIdentifier
            var markedFrontmostWindow = false
            var results: [TerminalTabSnapshot] = []
            for info in infoList {
                guard let ownerName = info[kCGWindowOwnerName as String] as? String,
                      Self.thirdPartyTerminalAppNames.contains(ownerName),
                      let windowID = info[kCGWindowNumber as String] as? Int,
                      let layer = info[kCGWindowLayer as String] as? Int, layer == 0
                else {
                    continue
                }
                let title = (info[kCGWindowName as String] as? String) ?? ownerName
                let pid = info[kCGWindowOwnerPID as String] as? pid_t
                let bundleID = runningApps.first(where: { $0.processIdentifier == pid })?.bundleIdentifier ?? ownerName

                // CGWindowListCopyWindowInfo returns windows in front-to-back z-order,
                // so the first on-screen layer-0 window of the frontmost app is the active frontmost window.
                let isFrontWindow: Bool
                if !markedFrontmostWindow, let pid, let frontmostPID, pid == frontmostPID {
                    isFrontWindow = true
                    markedFrontmostWindow = true
                } else {
                    isFrontWindow = false
                }

                var rect: CodableRect?
                if let boundsDict = info[kCGWindowBounds as String] as? [String: Any],
                   let cgRect = CGRect(dictionaryRepresentation: boundsDict as CFDictionary)
                {
                    rect = CodableRect(x: cgRect.origin.x, y: cgRect.origin.y, width: cgRect.width, height: cgRect.height)
                }

                results.append(
                    TerminalTabSnapshot(
                        windowID: windowID,
                        tabIndex: 1,
                        windowTitle: title,
                        isSelected: true,
                        isFrontmost: isFrontWindow,
                        bounds: rect,
                        appBundleID: bundleID,
                        appName: ownerName
                    )
                )
            }
            return results
        }
    }

    private func focusGenericWindow(windowID: Int) async -> CodableRect? {
        await MainActor.run {
            guard let infoList = CGWindowListCopyWindowInfo(
                [.optionOnScreenOnly, .excludeDesktopElements],
                kCGNullWindowID
            ) as? [[String: Any]],
                let targetInfo = infoList.first(where: { ($0[kCGWindowNumber as String] as? Int) == windowID }),
                let pid = targetInfo[kCGWindowOwnerPID as String] as? pid_t
            else {
                return nil
            }

            if let app = NSRunningApplication(processIdentifier: pid) {
                app.activate(options: [.activateAllWindows])
            }

            if AXIsProcessTrusted() {
                let appElement = AXUIElementCreateApplication(pid)
                var windowsRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(appElement, kAXWindowsAttribute as CFString, &windowsRef) == .success,
                   let windows = windowsRef as? [AXUIElement]
                {
                    let targetTitle = targetInfo[kCGWindowName as String] as? String
                    for axWin in windows {
                        var titleRef: CFTypeRef?
                        let axTitle = (AXUIElementCopyAttributeValue(axWin, kAXTitleAttribute as CFString, &titleRef) == .success)
                            ? (titleRef as? String) : nil
                        if targetTitle == nil || axTitle == targetTitle {
                            AXUIElementPerformAction(axWin, kAXRaiseAction as CFString)
                            AXUIElementSetAttributeValue(axWin, kAXMainAttribute as CFString, kCFBooleanTrue)
                            break
                        }
                    }
                }
            }

            if let boundsDict = targetInfo[kCGWindowBounds as String] as? [String: Any],
               let cgRect = CGRect(dictionaryRepresentation: boundsDict as CFDictionary)
            {
                return CodableRect(x: cgRect.origin.x, y: cgRect.origin.y, width: cgRect.width, height: cgRect.height)
            }
            return nil
        }
    }

    private func runOSAScript(_ source: String) async throws -> String {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                let process = Process()
                process.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
                process.arguments = ["-e", source]

                let stdout = Pipe()
                let stderr = Pipe()
                process.standardOutput = stdout
                process.standardError = stderr

                do {
                    try process.run()
                    process.waitUntilExit()
                    let outData = stdout.fileHandleForReading.readDataToEndOfFile()
                    let errData = stderr.fileHandleForReading.readDataToEndOfFile()
                    if process.terminationStatus == 0 {
                        let out = String(data: outData, encoding: .utf8) ?? ""
                        continuation.resume(returning: out)
                    } else {
                        let err = String(data: errData, encoding: .utf8) ?? "osascript exit \(process.terminationStatus)"
                        continuation.resume(throwing: TerminalSurfaceError.scriptExecutionFailed(err.trimmingCharacters(in: .whitespacesAndNewlines)))
                    }
                } catch {
                    continuation.resume(throwing: TerminalSurfaceError.scriptExecutionFailed(error.localizedDescription))
                }
            }
        }
    }

    public static func escapeForAppleScriptString(_ input: String) -> String {
        input
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
            .replacingOccurrences(of: "\n", with: " ")
            .replacingOccurrences(of: "\r", with: " ")
    }
}
