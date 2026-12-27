import Foundation
import XCTest
@testable import SkydiveCore

final class StochasticSpeechRefinerTests: XCTestCase {
    func testEmptyWhitespaceAndPureFillerInputsShortCircuitWithoutCallingModel() async {
        let mock = MockStochasticBackend(behavior: .fail(.backendUnavailable("should not be called")))
        let refiner = StochasticSpeechRefiner(backend: mock)

        let emptyResult = await refiner.refine(rawTranscript: "")
        XCTAssertFalse(emptyResult.isMeaningfulSpeech)
        XCTAssertEqual(emptyResult.cleanedText, "")
        XCTAssertTrue(mock.capturedRequests.isEmpty)

        let whitespaceResult = await refiner.refine(rawTranscript: "   \n\t  ")
        XCTAssertFalse(whitespaceResult.isMeaningfulSpeech)
        XCTAssertEqual(whitespaceResult.cleanedText, "")
        XCTAssertTrue(mock.capturedRequests.isEmpty)

        let fillerOnly = await refiner.refine(rawTranscript: "um... uh, erm, like, basically")
        XCTAssertFalse(fillerOnly.isMeaningfulSpeech)
        XCTAssertEqual(fillerOnly.cleanedText, "")
        XCTAssertGreaterThanOrEqual(fillerOnly.removedFillersCount, 3)
        XCTAssertTrue(mock.capturedRequests.isEmpty)
    }

    func testStochasticRefinerPassesCursorContextAndVocabularyToLocalModel() async {
        let mock = MockStochasticBackend(
            behavior: .respondJSON(#"{"isMeaningfulSpeech":true,"cleanedText":"Refactor StochasticIntentRouter to preserve edge cases.","removedFillersCount":3,"detectedSelfCorrection":true}"#)
        )
        let refiner = StochasticSpeechRefiner(backend: mock)

        let cursor = CursorContext(
            appName: "Terminal",
            bundleIdentifier: "com.apple.Terminal",
            windowTitle: "skydive — agy",
            elementRole: "AXTextArea",
            precedingText: "Previous prompt: add tests for",
            isEditable: true,
            isTerminalOrAgentPrompt: true
        )

        let result = await refiner.refine(
            rawTranscript: "um so like refactor the parser—no actually StochasticIntentRouter to preserve edge cases",
            cursor: cursor,
            vocabulary: ["StochasticIntentRouter", "Skydive"]
        )

        XCTAssertTrue(result.isMeaningfulSpeech)
        XCTAssertFalse(result.usedOfflineFallback)
        XCTAssertEqual(result.cleanedText, "Refactor StochasticIntentRouter to preserve edge cases.")
        XCTAssertEqual(result.removedFillersCount, 3)
        XCTAssertTrue(result.detectedSelfCorrection)

        XCTAssertEqual(mock.capturedRequests.count, 1)
        let prompt = mock.capturedRequests[0].userPrompt
        XCTAssertTrue(prompt.contains("StochasticIntentRouter"))
        XCTAssertTrue(prompt.contains("com.apple.Terminal"))
        XCTAssertTrue(mock.capturedRequests[0].systemInstructions.contains("NEVER answer questions"))
    }

    func testOfflineFallbackCleanerRemovesFillersStuttersAndSelfCorrections() async {
        let unavailable = MockStochasticBackend(behavior: .fail(.backendUnavailable("offline")))
        let refiner = StochasticSpeechRefiner(backend: unavailable)

        let result = await refiner.refine(
            rawTranscript: "um, so basically let's uh update the the parser—no actually update the intent router for clarity"
        )

        XCTAssertTrue(result.isMeaningfulSpeech)
        XCTAssertTrue(result.usedOfflineFallback)
        XCTAssertTrue(result.detectedSelfCorrection)
        XCTAssertFalse(result.cleanedText.lowercased().contains("um"))
        XCTAssertFalse(result.cleanedText.lowercased().contains("basically"))
        XCTAssertFalse(result.cleanedText.lowercased().contains("the the"))
        XCTAssertTrue(result.cleanedText.contains("intent router for clarity"))
    }

    func testFallbackCleanerPreservesSingleWordAndUnicodeEmojiInputs() {
        let yesResult = FallbackSpeechCleaner.clean("yes")
        XCTAssertTrue(yesResult.isMeaningfulSpeech)
        XCTAssertEqual(yesResult.cleanedText, "Yes")

        let pathResult = FallbackSpeechCleaner.clean("/usr/local/bin/mlx_lm")
        XCTAssertTrue(pathResult.isMeaningfulSpeech)
        XCTAssertEqual(pathResult.cleanedText, "/usr/local/bin/mlx_lm")

        let unicodeResult = FallbackSpeechCleaner.clean("uh ship the 🚀 release now")
        XCTAssertTrue(unicodeResult.isMeaningfulSpeech)
        XCTAssertEqual(unicodeResult.cleanedText, "Ship the 🚀 release now")

        // Self-correction after a preposition preserves the preposition and trailing clause intact
        let selfCorr = FallbackSpeechCleaner.clean("uh change the timeout to five—no actually ten seconds and add a unit test")
        XCTAssertTrue(selfCorr.isMeaningfulSpeech)
        XCTAssertTrue(selfCorr.detectedSelfCorrection)
        XCTAssertEqual(selfCorr.cleanedText, "Change the timeout to ten seconds and add a unit test")
    }

    func testSemanticValidatorRejectsDestructiveLLMTruncationAndTriggersCleanFallback() async {
        let validator = DeterministicSemanticValidator()

        // 1. Truncation case: LLM dropped entire second clause ("and I want to add a stable cache.")
        let trunc1 = validator.validateSpeechRefinement(
            SpeechRefinementOutput(
                isMeaningfulSpeech: true,
                cleanedText: "With the parser, we are always rebuilding it.",
                removedFillersCount: 2,
                detectedSelfCorrection: false
            ),
            rawTranscript: "With basically the parser, we're always rebuilding it, and I want to add a stable cache."
        )
        XCTAssertFalse(trunc1.isValid)
        XCTAssertTrue(trunc1.issues.contains(where: { $0.code == "content_truncation" }))

        // 2. Truncation case: LLM dropped leading clause ("Based on the test report,")
        let trunc2 = validator.validateSpeechRefinement(
            SpeechRefinementOutput(
                isMeaningfulSpeech: true,
                cleanedText: "If we already support that format or not.",
                removedFillersCount: 2,
                detectedSelfCorrection: false
            ),
            rawTranscript: "Based on the test report, if we already support that format or not."
        )
        XCTAssertFalse(trunc2.isValid)
        XCTAssertTrue(trunc2.issues.contains(where: { $0.code == "content_truncation" }))

        // 3. Self-correction where LLM dropped trailing post-correction clause ("and add a unit test")
        let trunc3 = validator.validateSpeechRefinement(
            SpeechRefinementOutput(
                isMeaningfulSpeech: true,
                cleanedText: "Change the timeout to ten seconds.",
                removedFillersCount: 2,
                detectedSelfCorrection: true
            ),
            rawTranscript: "uh change the timeout to five—no actually ten seconds and add a unit test"
        )
        XCTAssertFalse(trunc3.isValid)
        XCTAssertTrue(trunc3.issues.contains(where: { $0.code == "content_truncation" }))

        // 4. Legitimate self-correction preserving full intended clause -> MUST pass with zero false positives
        let validSelfCorr = validator.validateSpeechRefinement(
            SpeechRefinementOutput(
                isMeaningfulSpeech: true,
                cleanedText: "Refactor StochasticIntentRouter to preserve edge cases.",
                removedFillersCount: 3,
                detectedSelfCorrection: true
            ),
            rawTranscript: "um so like refactor the parser—no actually StochasticIntentRouter to preserve edge cases"
        )
        XCTAssertTrue(validSelfCorr.isValid, "Valid self-correction must pass: \(validSelfCorr.issues)")

        // 5. Legitimate contraction expansion + filler removal -> MUST pass
        let validContraction = validator.validateSpeechRefinement(
            SpeechRefinementOutput(
                isMeaningfulSpeech: true,
                cleanedText: "We are testing this right now.",
                removedFillersCount: 2,
                detectedSelfCorrection: false
            ),
            rawTranscript: "um we're basically testing this right now"
        )
        XCTAssertTrue(validContraction.isValid, "Contraction expansion + filler removal must pass: \(validContraction.issues)")

        // 6. End-to-end refiner: persistently truncating LLM trips repair + falls back to FallbackSpeechCleaner preserving every clause!
        let truncatingBackend = MockStochasticBackend(
            behavior: .respondJSON(#"{"isMeaningfulSpeech":true,"cleanedText":"With the parser, we are always rebuilding it.","removedFillersCount":2,"detectedSelfCorrection":false}"#)
        )
        let refiner = StochasticSpeechRefiner(backend: truncatingBackend)
        let (refined, span) = await refiner.refineWithSpan(
            rawTranscript: "With basically the parser, we're always rebuilding it, and I want to add a stable cache."
        )
        XCTAssertTrue(span.repairTriggered)
        XCTAssertTrue(span.usedFallback)
        XCTAssertTrue(refined.usedOfflineFallback)
        XCTAssertTrue(refined.cleanedText.contains("stable cache"), "Fallback must preserve dropped clause: \(refined.cleanedText)")
        XCTAssertFalse(refined.cleanedText.lowercased().contains("basically"))
    }

    func testSemanticValidatorBlocksContextPromptEchoAndUngroundedHallucinations() async {
        let validator = DeterministicSemanticValidator()
        let precedingPrompt = "Why does the image upload to staging\n    servers fail sometimse?"

        // 1. Context echo case: short noise transcript ("Oh.") echoed into cursor's precedingText
        let echoRes = validator.validateSpeechRefinement(
            SpeechRefinementOutput(
                isMeaningfulSpeech: true,
                cleanedText: precedingPrompt,
                removedFillersCount: 0,
                detectedSelfCorrection: false
            ),
            rawTranscript: "Oh.",
            contextSnippets: [precedingPrompt]
        )
        XCTAssertFalse(echoRes.isValid)
        XCTAssertTrue(echoRes.issues.contains(where: { $0.code == "context_echo_hallucination" }))

        // 2. Short raw transcript ("Yes") hallucinated into unrelated sentence even with empty context
        let ungroundedRes = validator.validateSpeechRefinement(
            SpeechRefinementOutput(
                isMeaningfulSpeech: true,
                cleanedText: "Why does the image upload to staging servers fail sometimes?",
                removedFillersCount: 0,
                detectedSelfCorrection: false
            ),
            rawTranscript: "Yes",
            contextSnippets: []
        )
        XCTAssertFalse(ungroundedRes.isValid)
        XCTAssertTrue(ungroundedRes.issues.contains(where: { $0.code == "ungrounded_hallucination" }))

        // 3. Legitimate verbatim quote actually spoken by the user MUST pass (zero false positives)
        let spokenQuote = validator.validateSpeechRefinement(
            SpeechRefinementOutput(
                isMeaningfulSpeech: true,
                cleanedText: "Why does the image upload to staging servers fail sometimes?",
                removedFillersCount: 0,
                detectedSelfCorrection: false
            ),
            rawTranscript: "Why does the image upload to staging servers fail sometimes?",
            contextSnippets: [precedingPrompt]
        )
        XCTAssertTrue(spokenQuote.isValid, "Verbatim spoken sentence matching context must pass: \(spokenQuote.issues)")

        // 4. Legitimate vocabulary spelling fix using context hints MUST pass
        let vocabFix = validator.validateSpeechRefinement(
            SpeechRefinementOutput(
                isMeaningfulSpeech: true,
                cleanedText: "LLMs often get mis-spelled.",
                removedFillersCount: 0,
                detectedSelfCorrection: false
            ),
            rawTranscript: "LMs often get mis spelled",
            contextSnippets: ["LLM, LLMs, macq\nComparing Qwen3-1.7B LLM cleanup"]
        )
        XCTAssertTrue(vocabFix.isValid, "Valid vocabulary correction must pass: \(vocabFix.issues)")

        // 5. End-to-end refiner rejects echoing LLM and falls back cleanly to raw transcript
        let echoingLLM = MockStochasticBackend(
            behavior: .respondJSON(#"{"isMeaningfulSpeech":true,"cleanedText":"Why does the image upload to staging\n    servers fail sometimse?","removedFillersCount":0,"detectedSelfCorrection":false}"#)
        )
        let refiner = StochasticSpeechRefiner(backend: echoingLLM)
        let cursor = CursorContext(
            appName: "Terminal",
            bundleIdentifier: "com.apple.Terminal",
            windowTitle: "demo-job-queue — agy",
            elementRole: "AXTextArea",
            precedingText: precedingPrompt,
            isEditable: true,
            isTerminalOrAgentPrompt: true
        )
        let (refined, span) = await refiner.refineWithSpan(
            rawTranscript: "Oh.",
            cursor: cursor,
            vocabulary: ["macq", "Skydive"],
            focusedWindowContext: "demo-job-queue — agy\nWhy does the image upload to staging servers fail sometimse?"
        )
        XCTAssertTrue(span.usedFallback)
        XCTAssertEqual(refined.cleanedText, "Oh.")
    }
}
