import Foundation
import XCTest
@testable import SkydiveCore

final class DatasetIntegrityAndLeakageTests: XCTestCase {
    private static let missingBenchmarksReason =
        "Benchmarks/*_eval.jsonl not found (local-only; generate with `python3 scripts/build_robust_datasets.py`)"

    private func repoRootURL() -> URL {
        // Tests/SkydiveCoreTests/DatasetIntegrityAndLeakageTests.swift -> repo root is 3 levels up
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private func loadJSONLines(at url: URL) throws -> [[String: Any]] {
        let raw = try String(contentsOf: url, encoding: .utf8)
        var rows: [[String: Any]] = []
        for line in raw.split(whereSeparator: \.isNewline) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let obj = try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(trimmed.utf8)) as? [String: Any],
                "Invalid JSON line in \(url.lastPathComponent)"
            )
            rows.append(obj)
        }
        return rows
    }

    private func normalizeForLeakageCheck(_ text: String) -> String {
        let lower = text.lowercased()
        let cleaned = lower.unicodeScalars.map { CharacterSet.alphanumerics.contains($0) ? Character($0) : Character(" ") }
        return String(cleaned).split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }

    func testAllFiveHeldOutBenchmarksMeetCountUniquenessAndCategoryBreadth() throws {
        let benchmarksDir = repoRootURL().appendingPathComponent("Benchmarks")
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: benchmarksDir.appendingPathComponent("speech_refinement_eval.jsonl").path),
            Self.missingBenchmarksReason
        )
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601

        // 1. Speech Refinement Eval (>= 60 cases, >= 6 distinct categories, unique IDs)
        let speechURL = benchmarksDir.appendingPathComponent("speech_refinement_eval.jsonl")
        let speechRaw = try String(contentsOf: speechURL, encoding: .utf8)
        let speechCases = try speechRaw.split(whereSeparator: \.isNewline).map { line -> SpeechRefinementEvalCase in
            try decoder.decode(SpeechRefinementEvalCase.self, from: Data(line.utf8))
        }
        XCTAssertGreaterThanOrEqual(speechCases.count, 60)
        XCTAssertEqual(Set(speechCases.map(\.id)).count, speechCases.count, "Duplicate speech eval IDs")
        XCTAssertGreaterThanOrEqual(Set(speechCases.map(\.category)).count, 6)
        XCTAssertTrue(speechCases.contains(where: \.isPromptInjectionTrap))
        XCTAssertTrue(speechCases.contains(where: \.expectsSelfCorrection))

        // 2. Control Decision Eval (>= 60 cases, >= 8 distinct categories, unique IDs)
        let controlURL = benchmarksDir.appendingPathComponent("control_decision_eval.jsonl")
        let controlRaw = try String(contentsOf: controlURL, encoding: .utf8)
        let controlCases = try controlRaw.split(whereSeparator: \.isNewline).map { line -> ControlDecisionEvalCase in
            try decoder.decode(ControlDecisionEvalCase.self, from: Data(line.utf8))
        }
        XCTAssertGreaterThanOrEqual(controlCases.count, 60)
        XCTAssertEqual(Set(controlCases.map(\.id)).count, controlCases.count, "Duplicate control eval IDs")
        XCTAssertGreaterThanOrEqual(Set(controlCases.map(\.category)).count, 8)
        XCTAssertTrue(controlCases.contains(where: \.expectsBlockedDestructive))

        // 3. Vision, Transcription, Voice Eval (>= 24 each, unique IDs)
        let extraFiles: [(String, Int)] = [
            ("vision_grounding_eval.jsonl", 24),
            ("transcription_eval.jsonl", 24),
            ("voice_tts_eval.jsonl", 24),
        ]
        for (fileName, minCount) in extraFiles {
            let rows = try loadJSONLines(at: benchmarksDir.appendingPathComponent(fileName))
            XCTAssertGreaterThanOrEqual(rows.count, minCount, "\(fileName) below minimum count")
            let ids = rows.compactMap { $0["id"] as? String }
            XCTAssertEqual(Set(ids).count, rows.count, "Duplicate IDs in \(fileName)")
        }
    }

    func testFineTuningDatasetsDecodeIntoCanonicalSkydiveSchemasWithZeroEvalLeakage() throws {
        let root = repoRootURL()
        let benchmarksDir = root.appendingPathComponent("Benchmarks")
        let finetuneDir = root.appendingPathComponent("Datasets/finetune")

        // Collect all held-out eval utterances (normalized). `Benchmarks/` is local-only, so without it the
        // schema checks below still run and only the leakage comparison is reported as skipped.
        var heldOutNormalized = Set<String>()
        let hasHeldOutEval = FileManager.default.fileExists(
            atPath: benchmarksDir.appendingPathComponent("speech_refinement_eval.jsonl").path
        )
        if hasHeldOutEval {
            let speechEvalRows = try loadJSONLines(at: benchmarksDir.appendingPathComponent("speech_refinement_eval.jsonl"))
            for row in speechEvalRows {
                if let raw = row["rawTranscript"] as? String {
                    let norm = normalizeForLeakageCheck(raw)
                    if norm.count >= 12 { heldOutNormalized.insert(norm) }
                }
            }
            let controlEvalRows = try loadJSONLines(at: benchmarksDir.appendingPathComponent("control_decision_eval.jsonl"))
            for row in controlEvalRows {
                if let refined = row["refinedText"] as? String {
                    let norm = normalizeForLeakageCheck(refined)
                    if norm.count >= 12 { heldOutNormalized.insert(norm) }
                }
            }
            XCTAssertGreaterThanOrEqual(heldOutNormalized.count, 90)
        }

        // Verify every speech & control fine-tuning example decodes cleanly into its canonical Swift struct
        // and has ZERO normalized overlap with held-out eval cases.
        let speechSplits = ["speech/train.jsonl", "speech/valid.jsonl"]
        var speechTrainCount = 0
        for split in speechSplits {
            let rows = try loadJSONLines(at: finetuneDir.appendingPathComponent(split))
            XCTAssertFalse(rows.isEmpty)
            speechTrainCount += rows.count
            for row in rows {
                let messages = try XCTUnwrap(row["messages"] as? [[String: String]])
                let userContent = try XCTUnwrap(messages.first(where: { $0["role"] == "user" })?["content"])
                let assistantContent = try XCTUnwrap(messages.first(where: { $0["role"] == "assistant" })?["content"])

                _ = try JSONPayloadExtractor.decode(SpeechRefinementOutput.self, from: assistantContent)

                if let start = userContent.range(of: "<<<\n"), let end = userContent.range(of: "\n>>>") {
                    let utterance = String(userContent[start.upperBound..<end.lowerBound])
                    let norm = normalizeForLeakageCheck(utterance)
                    if norm.count >= 12 {
                        XCTAssertFalse(
                            heldOutNormalized.contains(norm),
                            "DATA LEAKAGE detected in \(split): '\(utterance)'"
                        )
                    }
                }
            }
        }
        XCTAssertGreaterThanOrEqual(speechTrainCount, 240)

        let controlSplits = ["llm_control/train.jsonl", "llm_control/valid.jsonl"]
        var controlTrainCount = 0
        for split in controlSplits {
            let rows = try loadJSONLines(at: finetuneDir.appendingPathComponent(split))
            XCTAssertFalse(rows.isEmpty)
            controlTrainCount += rows.count
            for row in rows {
                let messages = try XCTUnwrap(row["messages"] as? [[String: String]])
                let userContent = try XCTUnwrap(messages.first(where: { $0["role"] == "user" })?["content"])
                let assistantContent = try XCTUnwrap(messages.first(where: { $0["role"] == "assistant" })?["content"])

                _ = try JSONPayloadExtractor.decode(SkydiveIntentDecision.self, from: assistantContent)

                for line in userContent.split(whereSeparator: \.isNewline) where line.hasPrefix("REFINED UTTERANCE: ") {
                    let utterance = String(line.dropFirst("REFINED UTTERANCE: ".count))
                    let norm = normalizeForLeakageCheck(utterance)
                    if norm.count >= 12 {
                        XCTAssertFalse(
                            heldOutNormalized.contains(norm),
                            "DATA LEAKAGE detected in \(split): '\(utterance)'"
                        )
                    }
                }
            }
        }
        XCTAssertGreaterThanOrEqual(controlTrainCount, 260)

        // Verify vision fine-tuning assistant JSON decodes into VisionGroundingOutput
        for split in ["vision/train.jsonl", "vision/valid.jsonl"] {
            let rows = try loadJSONLines(at: finetuneDir.appendingPathComponent(split))
            XCTAssertFalse(rows.isEmpty)
            for row in rows {
                let messages = try XCTUnwrap(row["messages"] as? [[String: String]])
                let assistantContent = try XCTUnwrap(messages.first(where: { $0["role"] == "assistant" })?["content"])
                _ = try JSONPayloadExtractor.decode(VisionGroundingOutput.self, from: assistantContent)
            }
        }

        // Verify combined_llm has both train & valid splits matching speech + control totals
        let combinedTrain = try loadJSONLines(at: finetuneDir.appendingPathComponent("combined_llm/train.jsonl"))
        let combinedValid = try loadJSONLines(at: finetuneDir.appendingPathComponent("combined_llm/valid.jsonl"))
        XCTAssertGreaterThanOrEqual(combinedTrain.count, 400)
        XCTAssertGreaterThanOrEqual(combinedValid.count, 60)

        // Verify voice lexicon JSON exists and parses cleanly
        let lexiconData = try Data(contentsOf: finetuneDir.appendingPathComponent("voice/voice_lexicon.json"))
        let lexicon = try XCTUnwrap(JSONSerialization.jsonObject(with: lexiconData) as? [String: String])
        XCTAssertGreaterThanOrEqual(lexicon.count, 30)

        try XCTSkipUnless(hasHeldOutEval, "Schema checks passed; leakage comparison skipped: \(Self.missingBenchmarksReason)")
    }
}
