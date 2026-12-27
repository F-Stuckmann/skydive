import Foundation

/// Severity levels for persistent Skydive runtime diagnostics.
public enum SkydiveLogLevel: String, Sendable, Equatable {
    case debug = "DEBUG"
    case info = "INFO"
    case warn = "WARN"
    case error = "ERROR"
}

/// Lightweight, thread-safe, rotating single-line runtime logger persisted to `~/.skydive/logs/runtime.log`
/// (and optionally mirrored to `stderr` so `launchd-stderr.log` captures live events too).
///
/// Unlike `InteractionFlightRecorder`'s ephemeral audio artifacts (which auto-purge after 2 minutes),
/// `SkydiveRuntimeLogger` keeps a compact, size-bounded text trail of dictation lifecycle, STT telemetry,
/// suppression reasons, LLM refinement, focus transitions, and errors.
public final class SkydiveRuntimeLogger: @unchecked Sendable {
    public static let shared = SkydiveRuntimeLogger()

    public static let defaultMaxFileBytes: Int = 5 * 1024 * 1024 // 5 MiB (<= 10 MiB with .1 backup)
    public static let defaultMaxMessageLength: Int = 600

    private let lock = NSLock()
    private var logFileURL: URL
    private var backupFileURL: URL
    private var maxFileBytes: Int
    private var mirrorToStderr: Bool
    private var isEnabled: Bool
    private let isoFormatter: ISO8601DateFormatter

    public static var defaultLogFileURL: URL {
        if let override = ProcessInfo.processInfo.environment["SKYDIVE_RUNTIME_LOG_PATH"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !override.isEmpty
        {
            return URL(fileURLWithPath: (override as NSString).expandingTildeInPath)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".skydive/logs/runtime.log")
    }

    public static var isRunningUnderXCTest: Bool {
        ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] != nil
            || NSClassFromString("XCTestCase") != nil
    }

    public init(
        logFileURL: URL = SkydiveRuntimeLogger.defaultLogFileURL,
        maxFileBytes: Int = SkydiveRuntimeLogger.defaultMaxFileBytes,
        mirrorToStderr: Bool = false,
        enabled: Bool? = nil
    ) {
        self.logFileURL = logFileURL
        self.backupFileURL = URL(fileURLWithPath: logFileURL.path + ".1")
        self.maxFileBytes = max(1024, maxFileBytes)
        self.mirrorToStderr = mirrorToStderr
        self.isEnabled = enabled ?? !Self.isRunningUnderXCTest

        let fmt = ISO8601DateFormatter()
        fmt.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        self.isoFormatter = fmt
    }

    /// Reconfigures logging destination / stderr mirroring (called on `SkydiveApp` startup).
    public func configure(
        logFileURL: URL? = nil,
        maxFileBytes: Int? = nil,
        mirrorToStderr: Bool? = nil,
        enabled: Bool? = nil
    ) {
        lock.lock()
        defer { lock.unlock() }
        if let url = logFileURL {
            self.logFileURL = url
            self.backupFileURL = URL(fileURLWithPath: url.path + ".1")
        }
        if let maxBytes = maxFileBytes {
            self.maxFileBytes = max(1024, maxBytes)
        }
        if let mirror = mirrorToStderr {
            self.mirrorToStderr = mirror
        }
        if let en = enabled {
            self.isEnabled = en
        }
    }

    public var currentLogFileURL: URL {
        lock.lock()
        defer { lock.unlock() }
        return logFileURL
    }

    public func debug(_ component: String, _ message: String) {
        log(level: .debug, component: component, message)
    }

    public func info(_ component: String, _ message: String) {
        log(level: .info, component: component, message)
    }

    public func warn(_ component: String, _ message: String) {
        log(level: .warn, component: component, message)
    }

    public func error(_ component: String, _ message: String) {
        log(level: .error, component: component, message)
    }

    public func log(
        level: SkydiveLogLevel = .info,
        component: String,
        _ message: String,
        timestamp: Date = Date()
    ) {
        lock.lock()
        defer { lock.unlock() }
        guard isEnabled else { return }

        let sanitizedComponent = Self.sanitizeSingleLine(component, maxLength: 48)
        let sanitizedMessage = Self.sanitizeSingleLine(message, maxLength: Self.defaultMaxMessageLength)
        let effectiveComponent = sanitizedComponent.isEmpty ? "skydive" : sanitizedComponent
        let ts = isoFormatter.string(from: timestamp)
        let line = "\(ts) [\(level.rawValue)] [\(effectiveComponent)] \(sanitizedMessage)\n"

        if mirrorToStderr {
            fputs(line, stderr)
            fflush(stderr)
        }

        appendLineLocked(line)
    }

    /// Reads the trailing `limit` lines from the active runtime log file (for diagnostics and tests).
    public func recentLines(limit: Int = 100) -> [String] {
        guard limit > 0 else { return [] }
        lock.lock()
        let url = logFileURL
        lock.unlock()

        guard let content = try? String(contentsOf: url, encoding: .utf8), !content.isEmpty else {
            return []
        }
        let lines = content.split(separator: "\n", omittingEmptySubsequences: true).map(String.init)
        if lines.count <= limit {
            return lines
        }
        return Array(lines.suffix(limit))
    }

    /// Formats arbitrary text safely into a compact, single-line log snippet.
    public static func sanitizeSingleLine(_ text: String, maxLength: Int = defaultMaxMessageLength) -> String {
        guard !text.isEmpty, maxLength > 0 else { return "" }
        var scalars: [UnicodeScalar] = []
        scalars.reserveCapacity(min(text.unicodeScalars.count, maxLength + 4))
        var prevWasSpace = false

        for scalar in text.unicodeScalars {
            let val = scalar.value
            if scalar == "\n" || scalar == "\r" || scalar == "\t" || scalar == " " {
                if !prevWasSpace && !scalars.isEmpty {
                    scalars.append(" ")
                    prevWasSpace = true
                }
            } else if val < 0x20 || val == 0x7F {
                continue
            } else {
                scalars.append(scalar)
                prevWasSpace = false
            }
            if scalars.count > maxLength {
                break
            }
        }

        while scalars.last == " " {
            scalars.removeLast()
        }

        if scalars.count > maxLength {
            let prefixCount = max(0, maxLength - 3)
            let truncated = String(String.UnicodeScalarView(scalars.prefix(prefixCount)))
            return truncated + "..."
        }
        return String(String.UnicodeScalarView(scalars))
    }

    private func appendLineLocked(_ line: String) {
        let fm = FileManager.default
        let dir = logFileURL.deletingLastPathComponent()
        if !fm.fileExists(atPath: dir.path) {
            try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }

        let payload = Data(line.utf8)

        // Rotate to `.1` if appending would exceed maxFileBytes.
        if let attrs = try? fm.attributesOfItem(atPath: logFileURL.path),
           let existingSize = attrs[.size] as? NSNumber,
           existingSize.intValue + payload.count > maxFileBytes
        {
            if fm.fileExists(atPath: backupFileURL.path) {
                try? fm.removeItem(at: backupFileURL)
            }
            try? fm.moveItem(at: logFileURL, to: backupFileURL)
        }

        if !fm.fileExists(atPath: logFileURL.path) {
            fm.createFile(atPath: logFileURL.path, contents: payload)
            return
        }

        if let handle = try? FileHandle(forWritingTo: logFileURL) {
            defer { try? handle.close() }
            do {
                try handle.seekToEnd()
                try handle.write(contentsOf: payload)
            } catch {
                // Best-effort diagnostics must never crash dictation.
            }
        }
    }
}
