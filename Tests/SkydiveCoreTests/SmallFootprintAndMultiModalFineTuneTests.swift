import Foundation
import XCTest
@testable import SkydiveCore

final class SmallFootprintAndMultiModalFineTuneTests: XCTestCase {
    func testCompactProfilePrefersSmallQuantizedModelsOverHeavy32BOr70BModels() {
        let candidates = [
            "nomic-embed-text:latest",
            "Qwen3-VL-32B-Instruct",
            "llama3.3:70b",
            "qwen3:8b",
            "mlx-community/Qwen3-1.7B-4bit",
        ]

        // Compact profile (default on shared Macs) MUST pick the ~1 GB 1.7B 4-bit model, NOT the 32B/70B/8B models!
        let compactChoice = OpenAICompatibleLocalBackend.selectBestModel(from: candidates, memoryProfile: .compact)
        XCTAssertEqual(compactChoice, "mlx-community/Qwen3-1.7B-4bit")

        // When only 8B and 70B exist, compact profile gracefully falls back to 8B over 70B
        let fallbackChoice = OpenAICompatibleLocalBackend.selectBestModel(
            from: ["llama3.3:70b", "qwen3:8b"],
            memoryProfile: .compact
        )
        XCTAssertEqual(fallbackChoice, "qwen3:8b")

        // Empty or embedding-only lists return nil
        XCTAssertNil(OpenAICompatibleLocalBackend.selectBestModel(from: [], memoryProfile: .compact))
        XCTAssertNil(OpenAICompatibleLocalBackend.selectBestModel(from: ["bge-large", "nomic-embed-text"], memoryProfile: .compact))
    }

    func testSmallFootprintCatalogCoversAllFiveModalitiesWithinTightMemoryBudget() {
        let recs = SmallFootprintModelCatalog.recommendations(for: .compact)
        let coveredModalities = Set(recs.map(\.modality))
        XCTAssertEqual(coveredModalities, Set(FineTuneModality.allCases))

        let totalMB = SmallFootprintModelCatalog.totalEstimatedMemoryMB(for: .compact)
        XCTAssertLessThan(totalMB, 3000, "Compact profile across all 5 modalities must stay under 3 GB RAM")
    }

    func testExportAllFiveModalitiesProducesValidTrainValidSplitsAndLexicon() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skydive-5mod-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let summary = try FineTuningExporter.exportAllModalities(
            outputDirectory: tmpDir,
            validationRatio: 0.2,
            modalities: FineTuneModality.allCases,
            memoryProfile: .compact
        )

        XCTAssertEqual(summary.modalityCounts.count, 5)
        XCTAssertNotNil(summary.lexiconPath)
        XCTAssertTrue(FileManager.default.fileExists(atPath: summary.readmePath))

        for modCount in summary.modalityCounts {
            XCTAssertGreaterThan(modCount.trainCount, 0, "\(modCount.modality.rawValue) must have train examples")
            XCTAssertGreaterThan(modCount.validCount, 0, "\(modCount.modality.rawValue) must have valid examples")

            let trainURL = URL(fileURLWithPath: modCount.directoryPath).appendingPathComponent("train.jsonl")
            let validURL = URL(fileURLWithPath: modCount.directoryPath).appendingPathComponent("valid.jsonl")
            XCTAssertTrue(FileManager.default.fileExists(atPath: trainURL.path))
            XCTAssertTrue(FileManager.default.fileExists(atPath: validURL.path))

            // Verify every single modality's exported JSONL decodes losslessly back into its typed schema!
            switch modCount.modality {
            case .speech:
                let items = try GoldenBenchmarks.loadJSONL(ChatFineTuneExample.self, from: trainURL)
                for ex in items {
                    XCTAssertNoThrow(try JSONPayloadExtractor.decode(SpeechRefinementOutput.self, from: ex.messages[2].content))
                }
            case .llmControl:
                let items = try GoldenBenchmarks.loadJSONL(ChatFineTuneExample.self, from: trainURL)
                for ex in items {
                    XCTAssertNoThrow(try JSONPayloadExtractor.decode(SkydiveIntentDecision.self, from: ex.messages[2].content))
                }
            case .vision:
                let items = try GoldenBenchmarks.loadJSONL(VisionFineTuneExample.self, from: trainURL)
                for ex in items {
                    XCTAssertFalse(ex.image.isEmpty)
                    XCTAssertNoThrow(try JSONPayloadExtractor.decode(VisionGroundingOutput.self, from: ex.messages[2].content))
                }
            case .transcription:
                let items = try GoldenBenchmarks.loadJSONL(TranscriptionFineTuneExample.self, from: trainURL)
                for ex in items {
                    XCTAssertFalse(ex.text.isEmpty)
                    XCTAssertFalse(ex.initialPrompt.isEmpty)
                }
            case .voice:
                let items = try GoldenBenchmarks.loadJSONL(VoiceTTSFineTuneExample.self, from: trainURL)
                for ex in items {
                    XCTAssertFalse(ex.spokenText.isEmpty)
                }
            }
        }

        // Verify VisionGroundingOutput also compiles cleanly to Apple FoundationModels DynamicGenerationSchema
        XCTAssertNoThrow(try VisionGroundingOutput.schemaDescriptor.toFoundationModelsSchema())
    }
}
