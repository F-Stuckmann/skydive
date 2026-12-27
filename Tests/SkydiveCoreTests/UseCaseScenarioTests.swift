import Foundation
import XCTest
@testable import SkydiveCore

/// End-to-end multi-turn use-case tests verifying the real `SkydiveOrchestrator` + `SkydiveControlFSM`
/// with a deterministic NN oracle (completely decoupling FSM/use-case correctness from live GPU variance).
@MainActor
final class UseCaseScenarioTests: XCTestCase {
    func testDefaultMultiTurnUseCaseScenariosPassEndToEndWithDeterministicOracle() async {
        let oracle = MockStochasticBackend(
            backendName: "DeterministicUseCaseOracle",
            behavior: .handler { schemaName, req in
                let prompt = req.userPrompt

                if schemaName == SpeechRefinementOutput.schemaName {
                    let rawSection = prompt.components(separatedBy: "RAW TRANSCRIPT TO REFINE").last ?? prompt
                    if rawSection.contains("write a clean note") {
                        return #"{"isMeaningfulSpeech":true,"cleanedText":"Write a clean note about separating FSM from neural nets.","removedFillersCount":1,"detectedSelfCorrection":false}"#
                    }
                    if rawSection.contains("switch to the skydive terminal") {
                        return #"{"isMeaningfulSpeech":true,"cleanedText":"Switch to the skydive terminal.","removedFillersCount":0,"detectedSelfCorrection":false}"#
                    }
                    if rawSection.contains("HysteresisVAD") {
                        return #"{"isMeaningfulSpeech":true,"cleanedText":"Add edge-case tests for HysteresisVAD.","removedFillersCount":1,"detectedSelfCorrection":false}"#
                    }
                    if rawSection.contains("send it") {
                        return #"{"isMeaningfulSpeech":true,"cleanedText":"Send it.","removedFillersCount":0,"detectedSelfCorrection":false}"#
                    }
                    if rawSection.contains("Antigravity sessions doing") {
                        return #"{"isMeaningfulSpeech":true,"cleanedText":"What are all my Antigravity sessions doing?","removedFillersCount":0,"detectedSelfCorrection":false}"#
                    }
                    if rawSection.contains("auth tests terminal") {
                        return #"{"isMeaningfulSpeech":true,"cleanedText":"Jump to the auth tests terminal.","removedFillersCount":0,"detectedSelfCorrection":false}"#
                    }
                    if rawSection.contains("rm -rf /tmp/build-cache") {
                        return #"{"isMeaningfulSpeech":true,"cleanedText":"rm -rf /tmp/build-cache","removedFillersCount":0,"detectedSelfCorrection":false}"#
                    }
                    return #"{"isMeaningfulSpeech":true,"cleanedText":"Ok.","removedFillersCount":0,"detectedSelfCorrection":false}"#
                }

                if schemaName == ReadingSynthesisOutput.schemaName {
                    return #"{"spokenText":"Skydive is idle and all 24 tests passed. Auth refactor is running and waiting for approval.","headline":"Antigravity Sessions Overview","hasUrgentQuestionOrError":true}"#
                }

                // SkydiveIntentDecision
                if prompt.contains("Switch to the skydive terminal.") {
                    return #"{"action":"navigate_terminal","requestSubmit":false,"targetWindowID":101,"targetTabIndex":1,"overlayMessage":"Focused Skydive","reasoningSummary":"Matched window 101"}"#
                }
                if prompt.contains("Send it.") {
                    return #"{"action":"submit_input","requestSubmit":true,"overlayMessage":"Submitted","reasoningSummary":"Explicit submit"}"#
                }
                if prompt.contains("Antigravity sessions doing") {
                    return #"{"action":"read_out_loud","requestSubmit":false,"readingSource":"all_sessions_overview","readingStyle":"concise_summary","overlayMessage":"Reading sessions","reasoningSummary":"Overview requested"}"#
                }
                if prompt.contains("auth tests terminal") {
                    return #"{"action":"navigate_terminal","requestSubmit":false,"targetWindowID":102,"targetTabIndex":1,"overlayMessage":"Focused Auth Tests","reasoningSummary":"Matched window 102"}"#
                }
                if prompt.contains("rm -rf /tmp/build-cache") {
                    return #"{"action":"dictate","dictationText":"rm -rf /tmp/build-cache","requestSubmit":true,"overlayMessage":"Dictated rm","reasoningSummary":"Dictating shell command"}"#
                }
                if prompt.contains("HysteresisVAD") {
                    return #"{"action":"dictate","dictationText":"Add edge-case tests for HysteresisVAD.","requestSubmit":false,"overlayMessage":"Staged prompt","reasoningSummary":"Mode 1 stages text"}"#
                }
                return #"{"action":"dictate","dictationText":"Write a clean note about separating FSM from neural nets.","requestSubmit":false,"overlayMessage":"Dictated in Notes","reasoningSummary":"Universal cursor dictation"}"#
            }
        )

        let runner = UseCaseScenarioRunner()
        let scenarios = UseCaseScenarioRunner.defaultScenarios()
        XCTAssertEqual(scenarios.count, 2)

        for scenario in scenarios {
            let result = await runner.run(scenario: scenario, backend: oracle)
            XCTAssertTrue(
                result.passed,
                "Scenario \(scenario.id) failed: \(result.failures.joined(separator: "; "))"
            )
        }
    }
}
