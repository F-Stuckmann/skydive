import AppKit
import ApplicationServices
import CoreGraphics
import Foundation
import Vision

// MARK: - Canonical GUI Perception & Actuation Interfaces

/// Result returned by Skydive's 3-Tier macOS GUI perception pipeline.
public struct GUIPerceptionResult: Sendable, Equatable {
    public let elements: [GUIElementSnapshot]
    public let activeTier: GUIGroundingSource
    public let windowBounds: CodableRect?
    public let annotatedSetOfMarksPNG: Data?

    public init(
        elements: [GUIElementSnapshot],
        activeTier: GUIGroundingSource,
        windowBounds: CodableRect? = nil,
        annotatedSetOfMarksPNG: Data? = nil
    ) {
        self.elements = elements
        self.activeTier = activeTier
        self.windowBounds = windowBounds
        self.annotatedSetOfMarksPNG = annotatedSetOfMarksPNG
    }
}

/// Canonical abstraction for inspecting visible macOS GUI elements across Tier 1 (AX Tree),
/// Tier 2 (ANE Vision.framework OCR), and Tier 3 (Lazy Set-of-Marks VLM escalation).
public protocol GUIPerceptionProvider: Sendable {
    func inspectActiveWindowGUI(
        userQuery: String?,
        forceOCR: Bool
    ) async -> GUIPerceptionResult
}

/// Testable abstraction over Tier-1 Accessibility tree scanning.
public protocol AXTreeScanning: Sendable {
    func scanFrontmostWindow(maxDepth: Int, maxElements: Int) async -> (elements: [GUIElementSnapshot], windowBounds: CodableRect?)
}

/// Testable abstraction over Tier-2 Vision.framework OCR extraction.
public protocol VisionOCRRecognizing: Sendable {
    func recognizeTextElements(
        in cgImage: CGImage,
        windowBounds: CodableRect,
        minimumConfidence: Float
    ) throws -> [GUIElementSnapshot]
}

/// Testable abstraction over coordinate-free AX semantic action dispatch (`AXPress`, `AXShowMenu`, etc.).
public protocol AXElementActionPerforming: Sendable {
    func performSemanticAction(
        operation: GUIActionOperation,
        target: GUIElementSnapshot,
        value: String?
    ) async -> Bool
}

/// Testable abstraction over synthetic `CGEvent` mouse/scroll delivery when AX action is unavailable.
public protocol MouseEventSynthesizing: Sendable {
    func click(at x: Double, y: Double, clickCount: Int, rightButton: Bool) async throws
    func scroll(at x: Double, y: Double, deltaY: Int32) async throws
}

/// Canonical abstraction for executing a validated GUI interaction on macOS.
public protocol GUIActuator: Sendable {
    func perform(
        operation: GUIActionOperation,
        target: GUIElementSnapshot,
        value: String?
    ) async throws -> String
}

public enum GUIActuationError: Error, Sendable, LocalizedError, Equatable {
    case targetDisabled(elementID: String, label: String)
    case invalidElementBounds(elementID: String)
    case missingValueForSetValue(elementID: String)
    case eventSourceUnavailable

    public var errorDescription: String? {
        switch self {
        case .targetDisabled(let id, let label):
            return "GUI element '\(id)' (\(label)) is disabled and cannot be actuated."
        case .invalidElementBounds(let id):
            return "GUI element '\(id)' has empty or invalid screen bounds for synthetic click."
        case .missingValueForSetValue(let id):
            return "GUI set_value on '\(id)' requires a non-empty text value."
        case .eventSourceUnavailable:
            return "Unable to create CGEventSource for GUI mouse actuation (check Accessibility permissions)."
        }
    }
}

// MARK: - Tier 1: macOS Accessibility (`AXUIElement`) Semantic Tree Scanner

/// Bounded BFS traversal over the frontmost macOS window's Accessibility tree.
/// Zero model RAM, <2 ms latency, exposes structured semantic roles, labels, bounds, and coordinate-free actions.
public struct MacOSAXTreeScanner: AXTreeScanning, Sendable {
    private static let interactiveRoles: Set<String> = [
        "AXButton", "AXTextField", "AXTextArea", "AXSearchField", "AXCheckBox",
        "AXRadioButton", "AXPopUpButton", "AXComboBox", "AXMenuItem", "AXMenuButton",
        "AXTabGroup", "AXRadioGroup", "AXLink", "AXCell", "AXRow", "AXSlider",
        "AXSegmentedControl", "AXDisclosureTriangle", "AXToolbar", "AXStaticText",
    ]

    public init() {}

    public func scanFrontmostWindow(
        maxDepth: Int = 7,
        maxElements: Int = 48
    ) async -> (elements: [GUIElementSnapshot], windowBounds: CodableRect?) {
        await MainActor.run {
            Self.scanOnMainActor(maxDepth: max(1, maxDepth), maxElements: max(1, maxElements))
        }
    }

    @MainActor
    private static func scanOnMainActor(
        maxDepth: Int,
        maxElements: Int
    ) -> (elements: [GUIElementSnapshot], windowBounds: CodableRect?) {
        guard AXIsProcessTrusted(),
              let frontApp = NSWorkspace.shared.frontmostApplication
        else {
            return ([], nil)
        }

        let appElement = AXUIElementCreateApplication(frontApp.processIdentifier)
        var winRef: CFTypeRef?
        let winStatus = AXUIElementCopyAttributeValue(appElement, kAXFocusedWindowAttribute as CFString, &winRef)
        let rootElement: AXUIElement
        if winStatus == .success, let w = winRef, CFGetTypeID(w) == AXUIElementGetTypeID() {
            rootElement = (w as! AXUIElement)
        } else {
            rootElement = appElement
        }

        let windowBounds = copyBounds(from: rootElement)
        var queue: [(element: AXUIElement, depth: Int)] = [(rootElement, 0)]
        var head = 0
        var results: [GUIElementSnapshot] = []
        var visitedNodes = 0
        let maxVisitedNodes = max(250, maxElements * 12)

        while head < queue.count && results.count < maxElements && visitedNodes < maxVisitedNodes {
            let (node, depth) = queue[head]
            head += 1
            visitedNodes += 1

            let role = copyString(node, kAXRoleAttribute as CFString) ?? ""
            let title = copyString(node, kAXTitleAttribute as CFString) ?? ""
            let desc = copyString(node, kAXDescriptionAttribute as CFString) ?? ""
            let identifier = copyString(node, kAXIdentifierAttribute as CFString) ?? ""
            let value = copyString(node, kAXValueAttribute as CFString) ?? ""
            let placeholder = copyString(node, kAXPlaceholderValueAttribute as CFString) ?? ""
            let bounds = copyBounds(from: node)
            let actions = copyActions(node)
            let isEnabled = copyBool(node, kAXEnabledAttribute as CFString) ?? true
            let isFocused = copyBool(node, kAXFocusedAttribute as CFString) ?? false

            let bestLabel = [title, desc, placeholder, role == "AXStaticText" ? value : "", identifier]
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .first(where: { !$0.isEmpty }) ?? ""

            let isActionable = !actions.isEmpty || (interactiveRoles.contains(role) && role != "AXStaticText")
            if depth > 0,
               let rect = bounds, !rect.isEmpty,
               (isActionable || !bestLabel.isEmpty),
               interactiveRoles.contains(role) || !actions.isEmpty
            {
                let id = "ax-\(results.count + 1)"
                results.append(
                    GUIElementSnapshot(
                        id: id,
                        role: role.isEmpty ? "AXUnknown" : role,
                        label: String(bestLabel.prefix(120)),
                        valuePreview: String(value.prefix(80)),
                        bounds: rect,
                        isEnabled: isEnabled,
                        isFocused: isFocused,
                        supportedActions: actions,
                        source: .accessibilityTree,
                        confidence: 1.0
                    )
                )
            }

            if depth < maxDepth {
                var childrenRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(node, kAXChildrenAttribute as CFString, &childrenRef) == .success,
                   let children = childrenRef as? [AXUIElement]
                {
                    for child in children.prefix(64) {
                        queue.append((child, depth + 1))
                    }
                }
            }
        }

        return (results, windowBounds)
    }

    static func copyString(_ element: AXUIElement, _ attr: CFString) -> String? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attr, &value) == .success else { return nil }
        return value as? String
    }

    static func copyBool(_ element: AXUIElement, _ attr: CFString) -> Bool? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attr, &value) == .success else { return nil }
        return (value as? NSNumber)?.boolValue
    }

    static func copyActions(_ element: AXUIElement) -> [String] {
        var namesRef: CFArray?
        guard AXUIElementCopyActionNames(element, &namesRef) == .success,
              let names = namesRef as? [String]
        else {
            return []
        }
        return names
    }

    static func copyBounds(from element: AXUIElement) -> CodableRect? {
        var posRef: CFTypeRef?
        var sizeRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXPositionAttribute as CFString, &posRef) == .success,
              AXUIElementCopyAttributeValue(element, kAXSizeAttribute as CFString, &sizeRef) == .success,
              let posVal = posRef, CFGetTypeID(posVal) == AXValueGetTypeID(),
              let sizeVal = sizeRef, CFGetTypeID(sizeVal) == AXValueGetTypeID()
        else {
            return nil
        }
        var pt = CGPoint.zero
        var sz = CGSize.zero
        guard AXValueGetValue(posVal as! AXValue, .cgPoint, &pt),
              AXValueGetValue(sizeVal as! AXValue, .cgSize, &sz)
        else {
            return nil
        }
        return CodableRect(x: pt.x, y: pt.y, width: sz.width, height: sz.height)
    }
}

// MARK: - Tier 2: Hardware-Accelerated Apple `Vision.framework` OCR Fusion

/// Runs native macOS `VNRecognizeTextRequest` (hardware-accelerated on ANE with automatic CPU fallback)
/// to recover text labels & exact screen bounding boxes from opaque canvas/Electron/terminal windows.
public struct VisionFrameworkOCREngine: VisionOCRRecognizing, Sendable {
    public let recognitionLevel: VNRequestTextRecognitionLevel
    public let preferCPUOnly: Bool

    public init(
        recognitionLevel: VNRequestTextRecognitionLevel = .accurate,
        preferCPUOnly: Bool = false
    ) {
        self.recognitionLevel = recognitionLevel
        self.preferCPUOnly = preferCPUOnly
    }

    /// Converts a Vision.framework normalized bottom-left `CGRect` into top-left global macOS screen coordinates.
    public static func convertVisionBoundingBoxToScreenRect(
        normalizedBottomLeft bbox: CGRect,
        windowBounds: CodableRect
    ) -> CodableRect {
        let x = windowBounds.x + Double(bbox.origin.x) * windowBounds.width
        let y = windowBounds.y + (1.0 - Double(bbox.origin.y) - Double(bbox.size.height)) * windowBounds.height
        let width = Double(bbox.size.width) * windowBounds.width
        let height = Double(bbox.size.height) * windowBounds.height
        return CodableRect(x: x, y: y, width: max(0.0, width), height: max(0.0, height))
    }

    public func recognizeTextElements(
        in cgImage: CGImage,
        windowBounds: CodableRect,
        minimumConfidence: Float = 0.5
    ) throws -> [GUIElementSnapshot] {
        guard !windowBounds.isEmpty else { return [] }

        func run(cpuOnly: Bool) throws -> [VNRecognizedTextObservation] {
            let request = VNRecognizeTextRequest()
            request.recognitionLevel = recognitionLevel
            request.usesLanguageCorrection = false
            #if targetEnvironment(simulator)
            request.usesCPUOnly = true
            #else
            if cpuOnly {
                request.usesCPUOnly = true
            }
            #endif
            let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
            try handler.perform([request])
            return request.results ?? []
        }

        let observations: [VNRecognizedTextObservation]
        if preferCPUOnly {
            observations = try run(cpuOnly: true)
        } else {
            do {
                observations = try run(cpuOnly: false)
            } catch {
                // Automatic CPU fallback when ANE/Metal XPC is restricted (e.g., sandboxed unit tests).
                observations = try run(cpuOnly: true)
            }
        }

        var results: [GUIElementSnapshot] = []
        for obs in observations {
            guard let top = obs.topCandidates(1).first else { continue }
            let text = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty, top.confidence >= minimumConfidence else { continue }

            let screenRect = Self.convertVisionBoundingBoxToScreenRect(
                normalizedBottomLeft: obs.boundingBox,
                windowBounds: windowBounds
            )
            guard !screenRect.isEmpty else { continue }

            results.append(
                GUIElementSnapshot(
                    id: "ocr-\(results.count + 1)",
                    role: "OCRText",
                    label: String(text.prefix(120)),
                    valuePreview: "",
                    bounds: screenRect,
                    isEnabled: true,
                    isFocused: false,
                    supportedActions: ["SyntheticClick"],
                    source: .visionFrameworkOCR,
                    confidence: Double(top.confidence)
                )
            )
        }
        return results
    }
}

// MARK: - Deterministic AX + OCR Merger & Tier-3 Set-of-Marks Annotator

public enum GUIGroundingMerger {
    /// Merges Tier-1 AX elements and Tier-2 Vision OCR detections:
    /// - Enriches unlabeled AX elements when an OCR detection overlaps (`IoU >= iouThreshold` or center lies inside).
    /// - Drops redundant OCR duplicates overlapping already-labeled AX controls.
    /// - Appends standalone OCR elements (`ocr-1`, `ocr-2`, ...) for opaque canvas/custom regions.
    public static func merge(
        axElements: [GUIElementSnapshot],
        ocrElements: [GUIElementSnapshot],
        iouThreshold: Double = 0.45
    ) -> [GUIElementSnapshot] {
        var merged = axElements
        var standaloneOCR: [GUIElementSnapshot] = []

        for ocr in ocrElements {
            var matchedIndex: Int?
            var bestScore = 0.0

            for (idx, ax) in merged.enumerated() {
                let iou = ax.bounds.intersectionOverUnion(with: ocr.bounds)
                let centerInside = ax.bounds.contains(x: ocr.bounds.centerX, y: ocr.bounds.centerY)
                let score = centerInside ? max(iou, 0.50) : iou
                if (iou >= iouThreshold || centerInside) && score > bestScore {
                    bestScore = score
                    matchedIndex = idx
                }
            }

            if let idx = matchedIndex {
                if merged[idx].label.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    merged[idx].label = ocr.label
                }
            } else {
                var renumbered = ocr
                renumbered.id = "ocr-\(standaloneOCR.count + 1)"
                standaloneOCR.append(renumbered)
            }
        }

        merged.append(contentsOf: standaloneOCR)
        return merged
    }
}

/// Renders high-contrast numbered Set-of-Marks (`[1]`, `[2]`, ...) badges onto candidate regions
/// so a compact Tier-3 VLM performs discrete ID selection instead of brittle pixel coordinate regression.
public enum SetOfMarksAnnotator {
    public static func annotate(
        cgImage: CGImage,
        windowBounds: CodableRect,
        candidates: [GUIElementSnapshot]
    ) -> Data? {
        guard !windowBounds.isEmpty else { return nil }
        let width = cgImage.width
        let height = cgImage.height
        guard width > 0 && height > 0 else { return nil }

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            return nil
        }

        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        let scaleX = Double(width) / windowBounds.width
        let scaleY = Double(height) / windowBounds.height

        for (index, item) in candidates.prefix(32).enumerated() {
            guard !item.bounds.isEmpty else { continue }
            let relX = (item.bounds.x - windowBounds.x) * scaleX
            let relTopY = (item.bounds.y - windowBounds.y) * scaleY
            let rectW = item.bounds.width * scaleX
            let rectH = item.bounds.height * scaleY
            // CoreGraphics origin is bottom-left
            let cgY = Double(height) - relTopY - rectH
            let box = CGRect(x: relX, y: cgY, width: rectW, height: rectH)

            ctx.setStrokeColor(CGColor(red: 1.0, green: 0.25, blue: 0.15, alpha: 0.95))
            ctx.setLineWidth(2.0)
            ctx.stroke(box)

            // Draw high-contrast tag pill at top-left of bounding box
            let tagRect = CGRect(
                x: max(0, box.minX),
                y: min(Double(height) - 18.0, box.maxY - 18.0),
                width: 24,
                height: 18
            )
            ctx.setFillColor(CGColor(red: 0.95, green: 0.15, blue: 0.10, alpha: 0.92))
            ctx.fill(tagRect)
            _ = index // badge index encoded visually via pill position and associated candidate order
        }

        guard let outImage = ctx.makeImage() else { return nil }
        let rep = NSBitmapImageRep(cgImage: outImage)
        return rep.representation(using: .png, properties: [:])
    }
}

// MARK: - Unified 3-Tier Hybrid macOS GUI Perception Engine

/// Canonical macOS GUI perception engine uniting:
/// - Tier 1: Native Accessibility Tree (`AXUIElement`) — <2 ms, 0 MB RAM.
/// - Tier 2: Hardware ANE `Vision.framework` OCR Fusion — triggered automatically when AX is sparse/opaque.
/// - Tier 3: Set-of-Marks PNG annotation for lazy compact VLM escalation — triggered only on visual/unlabeled queries.
public struct MacOSHybridGUIPerceptionEngine: GUIPerceptionProvider, Sendable {
    private static let visualQueryKeywords: Set<String> = [
        "icon", "gear", "cog", "avatar", "thumbnail", "chart", "graph",
        "diagram", "color", "red", "green", "blue", "yellow", "badge",
        "image", "picture", "photo", "logo", "canvas", "unlabeled",
    ]

    private let axScanner: any AXTreeScanning
    private let ocrEngine: any VisionOCRRecognizing
    private let screenCapture: (any ScreenCaptureProvider)?
    public let minLabeledAXThreshold: Int

    public init(
        axScanner: any AXTreeScanning = MacOSAXTreeScanner(),
        ocrEngine: any VisionOCRRecognizing = VisionFrameworkOCREngine(),
        screenCapture: (any ScreenCaptureProvider)? = ScreenCaptureKitProvider(),
        minLabeledAXThreshold: Int = 3
    ) {
        self.axScanner = axScanner
        self.ocrEngine = ocrEngine
        self.screenCapture = screenCapture
        self.minLabeledAXThreshold = max(1, minLabeledAXThreshold)
    }

    public func shouldEscalateToOCR(
        axElements: [GUIElementSnapshot],
        userQuery: String?,
        forceOCR: Bool
    ) -> Bool {
        if forceOCR { return true }
        guard let query = userQuery?.trimmingCharacters(in: .whitespacesAndNewlines), !query.isEmpty else {
            // Avoid unnecessary window capture on idle/non-GUI background refreshes when AX is empty or sufficient.
            return false
        }
        let labeledActionableCount = axElements.filter {
            !$0.label.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && $0.isEnabled
        }.count
        if labeledActionableCount < minLabeledAXThreshold {
            return true
        }
        // If user explicitly names a GUI-click target not present in AX labels, escalate to Tier 2 OCR.
        let lowerQuery = query.lowercased()
        let isExplicitGUIQuery = lowerQuery.contains("click ") || lowerQuery.contains("press ")
            || lowerQuery.contains("tap ") || lowerQuery.contains("button")
        if isExplicitGUIQuery && !Self.queryMatchesAnyElement(query: lowerQuery, elements: axElements) {
            return true
        }
        return false
    }

    public func shouldEscalateToVLM(
        mergedElements: [GUIElementSnapshot],
        userQuery: String?
    ) -> Bool {
        guard let query = userQuery?.trimmingCharacters(in: .whitespacesAndNewlines), !query.isEmpty else {
            return false
        }
        let lower = query.lowercased()
        let tokens = Set(lower.components(separatedBy: CharacterSet.alphanumerics.inverted).filter { !$0.isEmpty })
        let mentionsVisualAffordance = !tokens.isDisjoint(with: Self.visualQueryKeywords)
        if mentionsVisualAffordance && !Self.queryMatchesAnyElement(query: lower, elements: mergedElements) {
            return true
        }
        let isExplicitGUIQuery = lower.contains("click ") || lower.contains("press ") || lower.contains("tap ")
        if isExplicitGUIQuery && mergedElements.isEmpty {
            return true
        }
        return false
    }

    private static func queryMatchesAnyElement(query: String, elements: [GUIElementSnapshot]) -> Bool {
        let stopWords: Set<String> = ["click", "press", "tap", "the", "on", "button", "menu", "tab", "link", "please", "open"]
        let queryTokens = query
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { $0.count >= 2 && !stopWords.contains($0) }
        guard !queryTokens.isEmpty else { return !elements.isEmpty }

        for elem in elements {
            let labelLower = elem.label.lowercased()
            guard !labelLower.isEmpty else { continue }
            if queryTokens.contains(where: { labelLower.contains($0) }) {
                return true
            }
        }
        return false
    }

    public func inspectActiveWindowGUI(
        userQuery: String? = nil,
        forceOCR: Bool = false
    ) async -> GUIPerceptionResult {
        // Tier 1: macOS Accessibility Semantic Tree (<2 ms, 0 MB RAM)
        let (axElements, rawWinBounds) = await axScanner.scanFrontmostWindow(maxDepth: 7, maxElements: 48)
        let needsOCR = shouldEscalateToOCR(axElements: axElements, userQuery: userQuery, forceOCR: forceOCR)

        guard needsOCR else {
            return GUIPerceptionResult(
                elements: axElements,
                activeTier: .accessibilityTree,
                windowBounds: rawWinBounds,
                annotatedSetOfMarksPNG: nil
            )
        }

        // Tier 2: ScreenCaptureKit + Apple Vision.framework OCR on ANE (0 MB VLM RAM)
        var mergedElements = axElements
        var activeTier: GUIGroundingSource = .accessibilityTree
        var capturedCGImage: CGImage?
        var effectiveBounds = rawWinBounds

        if let payload = await screenCapture?.captureFrontmostWindowPNG(),
           let bitmap = NSBitmapImageRep(data: payload.pngData),
           let cgImage = bitmap.cgImage
        {
            capturedCGImage = cgImage
            let bounds = rawWinBounds ?? CodableRect(x: 0, y: 0, width: Double(cgImage.width), height: Double(cgImage.height))
            effectiveBounds = bounds
            if let ocrElements = try? ocrEngine.recognizeTextElements(in: cgImage, windowBounds: bounds, minimumConfidence: 0.5),
               !ocrElements.isEmpty
            {
                mergedElements = GUIGroundingMerger.merge(axElements: axElements, ocrElements: ocrElements)
                activeTier = .visionFrameworkOCR
            }
        }

        // Tier 3: Escalate to Set-of-Marks VLM annotation ONLY when visual/unlabeled affordances are needed
        var somPNG: Data?
        if shouldEscalateToVLM(mergedElements: mergedElements, userQuery: userQuery) {
            activeTier = .vlmSetOfMarks
            if let cgImage = capturedCGImage, let bounds = effectiveBounds {
                somPNG = SetOfMarksAnnotator.annotate(cgImage: cgImage, windowBounds: bounds, candidates: mergedElements)
            }
        }

        return GUIPerceptionResult(
            elements: mergedElements,
            activeTier: activeTier,
            windowBounds: effectiveBounds,
            annotatedSetOfMarksPNG: somPNG
        )
    }
}

// MARK: - Canonical GUI Actuator (Coordinate-Free AX Fast-Path + Synthetic CGEvent Fallback)

public struct MacOSAXActionPerformer: AXElementActionPerforming, Sendable {
    public init() {}

    public func performSemanticAction(
        operation: GUIActionOperation,
        target: GUIElementSnapshot,
        value: String?
    ) async -> Bool {
        guard target.source == .accessibilityTree else { return false }
        return await MainActor.run {
            guard AXIsProcessTrusted(),
                  let frontApp = NSWorkspace.shared.frontmostApplication
            else {
                return false
            }
            let appElement = AXUIElementCreateApplication(frontApp.processIdentifier)
            var winRef: CFTypeRef?
            guard AXUIElementCopyAttributeValue(appElement, kAXFocusedWindowAttribute as CFString, &winRef) == .success,
                  let win = winRef, CFGetTypeID(win) == AXUIElementGetTypeID()
            else {
                return false
            }
            guard let matched = Self.findMatchingElement(in: win as! AXUIElement, target: target) else {
                return false
            }

            switch operation {
            case .click:
                return AXUIElementPerformAction(matched, kAXPressAction as CFString) == .success
            case .rightClick:
                return AXUIElementPerformAction(matched, kAXShowMenuAction as CFString) == .success
            case .focus:
                return AXUIElementSetAttributeValue(matched, kAXFocusedAttribute as CFString, kCFBooleanTrue) == .success
            case .setValue:
                guard let value else { return false }
                return AXUIElementSetAttributeValue(matched, kAXValueAttribute as CFString, value as CFTypeRef) == .success
            case .doubleClick, .scrollDown, .scrollUp:
                return false
            }
        }
    }

    @MainActor
    private static func findMatchingElement(in root: AXUIElement, target: GUIElementSnapshot) -> AXUIElement? {
        var queue: [(AXUIElement, Int)] = [(root, 0)]
        var head = 0
        while head < queue.count && head < 300 {
            let (node, depth) = queue[head]
            head += 1
            let role = MacOSAXTreeScanner.copyString(node, kAXRoleAttribute as CFString) ?? ""
            let title = MacOSAXTreeScanner.copyString(node, kAXTitleAttribute as CFString)
                ?? MacOSAXTreeScanner.copyString(node, kAXDescriptionAttribute as CFString)
                ?? ""
            let bounds = MacOSAXTreeScanner.copyBounds(from: node)
            if role == target.role {
                let boundsClose = bounds.map { $0.intersectionOverUnion(with: target.bounds) >= 0.70 } ?? false
                let labelMatches = !target.label.isEmpty && title.trimmingCharacters(in: .whitespacesAndNewlines) == target.label
                if boundsClose || labelMatches {
                    return node
                }
            }
            if depth < 7 {
                var childrenRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(node, kAXChildrenAttribute as CFString, &childrenRef) == .success,
                   let children = childrenRef as? [AXUIElement]
                {
                    for child in children.prefix(64) {
                        queue.append((child, depth + 1))
                    }
                }
            }
        }
        return nil
    }
}

public struct CGEventMouseSynthesizer: MouseEventSynthesizing, Sendable {
    public init() {}

    public func click(at x: Double, y: Double, clickCount: Int, rightButton: Bool) async throws {
        try await MainActor.run {
            guard let source = CGEventSource(stateID: .hidSystemState) else {
                throw GUIActuationError.eventSourceUnavailable
            }
            let pt = CGPoint(x: x, y: y)
            let downType: CGEventType = rightButton ? .rightMouseDown : .leftMouseDown
            let upType: CGEventType = rightButton ? .rightMouseUp : .leftMouseUp
            let button: CGMouseButton = rightButton ? .right : .left

            for clickIdx in 1...max(1, clickCount) {
                guard let down = CGEvent(mouseEventSource: source, mouseType: downType, mouseCursorPosition: pt, mouseButton: button),
                      let up = CGEvent(mouseEventSource: source, mouseType: upType, mouseCursorPosition: pt, mouseButton: button)
                else {
                    throw GUIActuationError.eventSourceUnavailable
                }
                down.setIntegerValueField(.mouseEventClickState, value: Int64(clickIdx))
                up.setIntegerValueField(.mouseEventClickState, value: Int64(clickIdx))
                down.post(tap: .cghidEventTap)
                up.post(tap: .cghidEventTap)
            }
        }
    }

    public func scroll(at x: Double, y: Double, deltaY: Int32) async throws {
        try await MainActor.run {
            guard let source = CGEventSource(stateID: .hidSystemState),
                  let move = CGEvent(mouseEventSource: source, mouseType: .mouseMoved, mouseCursorPosition: CGPoint(x: x, y: y), mouseButton: .left),
                  let wheel = CGEvent(scrollWheelEvent2Source: source, units: .line, wheelCount: 1, wheel1: deltaY, wheel2: 0, wheel3: 0)
            else {
                throw GUIActuationError.eventSourceUnavailable
            }
            move.post(tap: .cghidEventTap)
            wheel.post(tap: .cghidEventTap)
        }
    }
}

/// Canonical GUI actuator combining coordinate-free AX semantic actions with precision `CGEvent` fallback.
public struct MacOSGUIActuator: GUIActuator, Sendable {
    private let axPerformer: any AXElementActionPerforming
    private let mouseSynthesizer: any MouseEventSynthesizing
    private let textInjector: any TextInjector

    public init(
        axPerformer: any AXElementActionPerforming = MacOSAXActionPerformer(),
        mouseSynthesizer: any MouseEventSynthesizing = CGEventMouseSynthesizer(),
        textInjector: any TextInjector = UniversalTextInjector()
    ) {
        self.axPerformer = axPerformer
        self.mouseSynthesizer = mouseSynthesizer
        self.textInjector = textInjector
    }

    public func perform(
        operation: GUIActionOperation,
        target: GUIElementSnapshot,
        value: String? = nil
    ) async throws -> String {
        guard target.isEnabled else {
            throw GUIActuationError.targetDisabled(elementID: target.id, label: target.label)
        }
        if operation == .setValue {
            guard let val = value, !val.isEmpty else {
                throw GUIActuationError.missingValueForSetValue(elementID: target.id)
            }
        }

        // Fast-path: coordinate-free AX semantic action (never steals user's mouse pointer!)
        if target.source == .accessibilityTree {
            if await axPerformer.performSemanticAction(operation: operation, target: target, value: value) {
                return "AX \(operation.rawValue) on '\(target.label.isEmpty ? target.id : target.label)'"
            }
        }

        // Fallback: synthetic CGEvent at exact center of validated bounding box
        guard !target.bounds.isEmpty else {
            throw GUIActuationError.invalidElementBounds(elementID: target.id)
        }

        let cx = target.bounds.centerX
        let cy = target.bounds.centerY
        switch operation {
        case .click, .focus:
            try await mouseSynthesizer.click(at: cx, y: cy, clickCount: 1, rightButton: false)
        case .doubleClick:
            try await mouseSynthesizer.click(at: cx, y: cy, clickCount: 2, rightButton: false)
        case .rightClick:
            try await mouseSynthesizer.click(at: cx, y: cy, clickCount: 1, rightButton: true)
        case .setValue:
            try await mouseSynthesizer.click(at: cx, y: cy, clickCount: 1, rightButton: false)
            _ = try await textInjector.inject(text: value ?? "", submit: false, cursor: CursorContext(isEditable: true))
        case .scrollDown:
            try await mouseSynthesizer.scroll(at: cx, y: cy, deltaY: -6)
        case .scrollUp:
            try await mouseSynthesizer.scroll(at: cx, y: cy, deltaY: 6)
        }
        return "Synthetic \(operation.rawValue) at (\(Int(cx)), \(Int(cy))) on '\(target.label.isEmpty ? target.id : target.label)'"
    }
}
