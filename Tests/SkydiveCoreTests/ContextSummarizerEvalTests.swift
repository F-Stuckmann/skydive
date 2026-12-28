import Foundation
import XCTest
@testable import SkydiveCore

final class ContextSummarizerEvalTests: XCTestCase {
    func testHasMetaCommentaryEdgeCases() {
        XCTAssertFalse(ContextSummarizerEvalMetrics.hasMetaCommentary(""))
        XCTAssertFalse(ContextSummarizerEvalMetrics.hasMetaCommentary("   \n  "))
        XCTAssertFalse(ContextSummarizerEvalMetrics.hasMetaCommentary(
            "In socratic-DAG, virtual register nodes V1 and V4 communicate through the bank node using sum aggregation."
        ))
        XCTAssertFalse(ContextSummarizerEvalMetrics.hasMetaCommentary(
            "FlashAttention-3 overlaps GEMM and softmax on Hopper H100 using FP8 E4M3 quantization."
        ))

        for phrase in ContextSummarizerEvalMetrics.metaCommentaryPatterns {
            XCTAssertTrue(
                ContextSummarizerEvalMetrics.hasMetaCommentary("Prefix \(phrase.uppercased()) debugging Metal."),
                "Expected meta commentary detector to flag '\(phrase)'"
            )
        }
    }

    func testDomainTermRecallAndNoiseLeakEdgeCases() {
        let emptySummary = WindowContextSummaryOutput.empty
        let emptyRecall = ContextSummarizerEvalMetrics.domainTermRecall(summary: emptySummary, targetTerms: [])
        XCTAssertEqual(emptyRecall.total, 0)
        XCTAssertEqual(emptyRecall.rate, 1.0, accuracy: 1e-9)

        let zeroHitRecall = ContextSummarizerEvalMetrics.domainTermRecall(summary: emptySummary, targetTerms: ["V1", "RoPE"])
        XCTAssertEqual(zeroHitRecall.matched, 0)
        XCTAssertEqual(zeroHitRecall.total, 2)
        XCTAssertEqual(zeroHitRecall.rate, 0.0, accuracy: 1e-9)

        let emptyNoise = ContextSummarizerEvalMetrics.noiseLeakCount(summary: emptySummary, forbiddenTerms: [])
        XCTAssertEqual(emptyNoise.total, 0)
        XCTAssertEqual(emptyNoise.rate, 0.0, accuracy: 1e-9)

        let summary = WindowContextSummaryOutput(
            asrInitialContext: "Tuning encodePrefillTokenBNStep with RoPE and Q4_G64 at 14:22:09.",
            keyTerms: ["KV_HEADS", "Unified RAM", "V10"],
            topicSummary: "Metal kernel"
        )
        // Terms split across prose and keyTerms both count; whole-word boundary prevents V1 matching V10.
        let rec = ContextSummarizerEvalMetrics.domainTermRecall(
            summary: summary,
            targetTerms: ["encodePrefillTokenBNStep", "RoPE", "Q4_G64", "KV_HEADS", "V1"]
        )
        XCTAssertEqual(rec.matched, 4)
        XCTAssertEqual(rec.total, 5)
        XCTAssertEqual(rec.rate, 0.8, accuracy: 1e-9)

        let noise = ContextSummarizerEvalMetrics.noiseLeakCount(
            summary: summary,
            forbiddenTerms: ["Unified RAM", "14:22:09", "Debug Console", "   "]
        )
        XCTAssertEqual(noise.total, 3)
        XCTAssertEqual(noise.leaked, ["Unified RAM", "14:22:09"])
        XCTAssertEqual(noise.rate, 2.0 / 3.0, accuracy: 1e-6)
    }

    func testClipWindowTextEdgeCases() {
        XCTAssertEqual(ContextSummarizerEvalMetrics.clipWindowText("", maxChars: 900), "")
        XCTAssertEqual(ContextSummarizerEvalMetrics.clipWindowText("hello world", maxChars: 0), "")
        XCTAssertEqual(ContextSummarizerEvalMetrics.clipWindowText("hello world", maxChars: -10), "")
        XCTAssertEqual(ContextSummarizerEvalMetrics.clipWindowText("  short text  ", maxChars: 100), "short text")

        let longText = String(repeating: "a", count: 500) + "CURSOR_TAIL"
        let clipped = ContextSummarizerEvalMetrics.clipWindowText(longText, maxChars: 20)
        XCTAssertEqual(clipped.count, 20)
        XCTAssertTrue(clipped.hasSuffix("CURSOR_TAIL"), "Clipping must preserve cursor-nearest trailing characters")
    }

    func testPromptVariantContractAdapterPreservesCanonicalRegistryAndCustomBudget() {
        let baseInstructions = CanonicalPromptContractRegistry.shared.windowContextSummaryContract.systemInstructions
        let variant = ContextSummarizerPromptVariant(
            id: "test_custom",
            label: "Test Custom",
            systemInstructions: "Custom priming instructions."
        )
        let provider = variant.makeContractProvider(maxRawChars: 6_800)

        XCTAssertEqual(provider.windowContextSummaryContract.systemInstructions, "Custom priming instructions.")
        XCTAssertEqual(provider.windowContextSummaryContract.id, "window_context_summary_test_custom")
        XCTAssertEqual(CanonicalPromptContractRegistry.shared.windowContextSummaryContract.systemInstructions, baseInstructions)

        let raw = String(repeating: "X", count: 5_000) + "END_MARKER"
        let formatted = provider.formatWindowContextSummaryUserPrompt(
            appName: "Xcode",
            windowTitle: "kernel.mm",
            rawWindowText: raw,
            userGlossary: ["RoPE"]
        )
        XCTAssertTrue(formatted.contains(String(repeating: "X", count: 4_000)), "Adapter must NOT clamp to 2,400 chars")
        XCTAssertTrue(formatted.contains("END_MARKER"))
        XCTAssertTrue(formatted.contains("RoPE"))
    }

    func testPromptLibraryAndMultiAppAndScalingDatasetIntegrity() {
        let prompts = ContextSummarizerPromptLibrary.variants
        XCTAssertEqual(prompts.count, 5)
        XCTAssertEqual(Set(prompts.map(\.id)).count, 5, "Prompt IDs must be unique")
        for p in prompts {
            XCTAssertFalse(p.systemInstructions.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            XCTAssertTrue(p.systemInstructions.contains("asrInitialContext"))
            XCTAssertTrue(p.systemInstructions.contains("keyTerms"))
        }

        let multiApp = ContextSummarizerEvalDatasets.multiAppCases
        XCTAssertEqual(multiApp.count, 10)
        XCTAssertEqual(Set(multiApp.map(\.id)).count, 10)
        for item in multiApp {
            XCTAssertFalse(item.rawWindowText.isEmpty)
            for term in item.targetDomainTerms {
                XCTAssertTrue(
                    item.rawWindowText.localizedCaseInsensitiveContains(term),
                    "[\(item.id)] target domain term '\(term)' missing from rawWindowText"
                )
            }
            for noise in item.forbiddenNoiseTerms {
                XCTAssertTrue(
                    item.rawWindowText.localizedCaseInsensitiveContains(noise),
                    "[\(item.id)] forbidden noise term '\(noise)' missing from rawWindowText"
                )
            }
        }

        let scaling = ContextSummarizerEvalDatasets.contextSizeScalingCases
        XCTAssertEqual(scaling.count, 5)
        XCTAssertEqual(Set(scaling.map(\.id)).count, 5)
        for item in scaling {
            XCTAssertGreaterThan(
                item.fullRawWindowText.count,
                8_000,
                "[\(item.id)] scaling case must exceed 8,000 chars (got \(item.fullRawWindowText.count))"
            )
            let tail900 = ContextSummarizerEvalMetrics.clipWindowText(item.fullRawWindowText, maxChars: 900)
            let tail4000 = ContextSummarizerEvalMetrics.clipWindowText(item.fullRawWindowText, maxChars: 4_000)

            for t in item.tailZoneTerms {
                XCTAssertTrue(tail900.contains(t), "[\(item.id)] tail term '\(t)' must appear in suffix(900)")
            }
            for t in item.middleZoneTerms {
                XCTAssertFalse(tail900.contains(t), "[\(item.id)] middle term '\(t)' must NOT appear in suffix(900)")
                XCTAssertTrue(tail4000.contains(t), "[\(item.id)] middle term '\(t)' must appear in suffix(4000)")
            }
            for t in item.earlyZoneTerms {
                XCTAssertFalse(tail4000.contains(t), "[\(item.id)] early term '\(t)' must NOT appear in suffix(4000)")
                XCTAssertTrue(item.fullRawWindowText.contains(t), "[\(item.id)] early term '\(t)' must appear in fullRawWindowText")
            }
        }
    }
}
