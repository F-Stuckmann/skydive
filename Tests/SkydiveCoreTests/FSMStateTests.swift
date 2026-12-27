import Foundation
import XCTest
@testable import SkydiveCore

/// Pure deterministic Finite State Machine tests — ZERO Neural Networks, ZERO async I/O.
final class FSMStateTests: XCTestCase {
    func testMode1GuidedHotkeyLifecycleAndToggleBackToIdle() {
        let initial = SkydiveFSMContext(mode: .guidedHotkey, phase: .idle, micActive: false)

        // 1. Hotkey starts mic & enters listening
        let (s1, e1) = SkydiveControlFSM.reduce(state: initial, event: .primaryHotkeyPressed)
        XCTAssertTrue(s1.micActive)
        XCTAssertEqual(s1.phase, .listening(partialTranscript: ""))
        XCTAssertEqual(e1, [.startMicrophone])

        // 2. Partial transcript updates phase payload
        let (s2, e2) = SkydiveControlFSM.reduce(state: s1, event: .partialTranscript("refactor router"))
        XCTAssertEqual(s2.phase, .listening(partialTranscript: "refactor router"))
        XCTAssertTrue(e2.isEmpty)

        // 3. Hotkey again stops mic and returns to idle
        let (s3, e3) = SkydiveControlFSM.reduce(state: s2, event: .primaryHotkeyPressed)
        XCTAssertFalse(s3.micActive)
        XCTAssertEqual(s3.phase, .idle)
        XCTAssertEqual(e3, [.stopMicrophone])
    }

    func testModeSwitchBetweenGuidedAndLiveStartsAndStopsContinuousMic() {
        let initial = SkydiveFSMContext(mode: .guidedHotkey, phase: .idle, micActive: false)

        // Idempotent switch to same mode emits zero effects
        let (same, sameEffects) = SkydiveControlFSM.reduce(state: initial, event: .setMode(.guidedHotkey))
        XCTAssertEqual(same, initial)
        XCTAssertTrue(sameEffects.isEmpty)

        // Switch to Mode 2 (Live Hands-Free) automatically turns on continuous mic
        let (live, liveEffects) = SkydiveControlFSM.reduce(state: initial, event: .setMode(.liveHandsFree))
        XCTAssertEqual(live.mode, .liveHandsFree)
        XCTAssertTrue(live.micActive)
        XCTAssertEqual(live.phase, .listening(partialTranscript: ""))
        XCTAssertEqual(liveEffects, [.startMicrophone])

        // Toggle back to Mode 1 stops continuous mic
        let (guided, guidedEffects) = SkydiveControlFSM.reduce(state: live, event: .toggleMode)
        XCTAssertEqual(guided.mode, .guidedHotkey)
        XCTAssertFalse(guided.micActive)
        XCTAssertEqual(guided.phase, .idle)
        XCTAssertEqual(guidedEffects, [.stopMicrophone])
    }

    func testVADBargeInAndHotkeyInterruptDuringSpeakingPhase() {
        // Mode 2 active mic while speaking -> VAD speech onset immediately cuts off TTS and resumes listening
        let speakingLive = SkydiveFSMContext(
            mode: .liveHandsFree,
            phase: .speaking(headline: "All Sessions Overview"),
            micActive: true
        )
        let (afterVAD, vadEffects) = SkydiveControlFSM.reduce(state: speakingLive, event: .vadSpeechDetected(true))
        XCTAssertEqual(vadEffects, [.stopSpeakingImmediately])
        XCTAssertEqual(afterVAD.phase, .listening(partialTranscript: ""))
        XCTAssertTrue(afterVAD.micActive)

        // VAD false during speaking is a no-op
        let (stillSpeaking, noEffects) = SkydiveControlFSM.reduce(state: speakingLive, event: .vadSpeechDetected(false))
        XCTAssertEqual(stillSpeaking, speakingLive)
        XCTAssertTrue(noEffects.isEmpty)

        // Mode 1 idle mic while speaking -> Hotkey stops TTS AND starts listening
        let speakingGuided = SkydiveFSMContext(
            mode: .guidedHotkey,
            phase: .speaking(headline: "Selected Text"),
            micActive: false
        )
        let (afterKey, keyEffects) = SkydiveControlFSM.reduce(state: speakingGuided, event: .primaryHotkeyPressed)
        XCTAssertEqual(keyEffects, [.stopSpeakingImmediately, .startMicrophone])
        XCTAssertTrue(afterKey.micActive)
        XCTAssertEqual(afterKey.phase, .listening(partialTranscript: ""))
    }

    func testDestructiveCommandConfirmationGateConfirmCancelAndSpokenOverride() {
        let listening = SkydiveFSMContext(mode: .liveHandsFree, phase: .listening(partialTranscript: ""), micActive: true)

        // Final transcript -> inferring
        let (inferring, infEffects) = SkydiveControlFSM.reduce(state: listening, event: .finalTranscript("rm -rf /tmp/x"))
        XCTAssertEqual(inferring.phase, .inferring(rawTranscript: "rm -rf /tmp/x"))
        XCTAssertEqual(infEffects, [.runNNPipeline(rawTranscript: "rm -rf /tmp/x")])

        // NN returns dictate decision blocked by safety policy -> executingActuator
        let decision = SkydiveIntentDecision(action: .dictate, dictationText: "rm -rf /tmp/x", requestSubmit: true)
        let routed = RoutedSkydiveAction(
            decision: decision,
            safety: CommandSafetyVerdict(effectiveSubmit: false, blockedDestructiveCommand: true, warningMessage: "Blocked")
        )
        let refined = RefinedSpeechResult(rawText: "rm -rf /tmp/x", cleanedText: "rm -rf /tmp/x", isMeaningfulSpeech: true)
        let (executing, execEffects) = SkydiveControlFSM.reduce(
            state: inferring,
            event: .nnInferenceSucceeded(refined: refined, routed: routed)
        )
        XCTAssertEqual(executing.phase, .executingActuator(action: .dictate))
        XCTAssertEqual(execEffects, [.executeActuator(routed: routed)])

        // Actuator stages command and enters awaitingDestructiveConfirmation
        let (awaiting, _) = SkydiveControlFSM.reduce(
            state: executing,
            event: .actuatorSucceeded(startedSpeakingHeadline: nil, blockedDestructiveCommand: "rm -rf /tmp/x")
        )
        XCTAssertEqual(awaiting.phase, .awaitingDestructiveConfirmation(stagedCommand: "rm -rf /tmp/x"))

        // Branch A: Spoken "confirm" submits Return and returns to listening
        let (confirmed, confirmEffects) = SkydiveControlFSM.reduce(state: awaiting, event: .finalTranscript("confirm"))
        XCTAssertEqual(confirmEffects, [.submitConfirmedDestructiveCommand])
        XCTAssertEqual(confirmed.phase, .listening(partialTranscript: ""))

        // Branch B: Spoken "cancel" clears gate without submitting
        let (cancelled, cancelEffects) = SkydiveControlFSM.reduce(state: awaiting, event: .finalTranscript("cancel"))
        XCTAssertTrue(cancelEffects.isEmpty)
        XCTAssertEqual(cancelled.phase, .listening(partialTranscript: ""))

        // Branch C: Programmatic confirm when NOT awaiting confirmation is strictly a no-op
        let (notAwaiting, ignoredEffects) = SkydiveControlFSM.reduce(state: listening, event: .confirmStagedDestructiveCommand)
        XCTAssertEqual(notAwaiting, listening)
        XCTAssertTrue(ignoredEffects.isEmpty)
    }

    func testNoOpEmptyTranscriptAndErrorRecoveryTransitions() {
        let live = SkydiveFSMContext(mode: .liveHandsFree, phase: .listening(partialTranscript: "um"), micActive: true)

        // Empty/whitespace final transcript never triggers NN pipeline
        let (afterEmpty, emptyEffects) = SkydiveControlFSM.reduce(state: live, event: .finalTranscript("   \n "))
        XCTAssertTrue(emptyEffects.isEmpty)
        XCTAssertEqual(afterEmpty.phase, .listening(partialTranscript: ""))

        // No-op NN decision returns cleanly to resting phase without actuator effect
        let inferring = SkydiveFSMContext(mode: .guidedHotkey, phase: .inferring(rawTranscript: "um"), micActive: false)
        let noOpRouted = RoutedSkydiveAction(
            decision: SkydiveIntentDecision(action: .noOp),
            safety: CommandSafetyVerdict(effectiveSubmit: false)
        )
        let (afterNoOp, noOpEffects) = SkydiveControlFSM.reduce(
            state: inferring,
            event: .nnInferenceSucceeded(
                refined: RefinedSpeechResult(rawText: "um", cleanedText: "", isMeaningfulSpeech: false),
                routed: noOpRouted
            )
        )
        XCTAssertTrue(noOpEffects.isEmpty)
        XCTAssertEqual(afterNoOp.phase, .idle)

        // Mic failure resets micActive=false and records lastError
        let (failedMic, _) = SkydiveControlFSM.reduce(state: live, event: .micStartFailed("permission denied"))
        XCTAssertFalse(failedMic.micActive)
        XCTAssertEqual(failedMic.phase, .idle)
        XCTAssertEqual(failedMic.lastError, "permission denied")
    }

    func testEscapeAbortKeepsMicActiveDropsPartialCancelsProcessingAndIsNoOpWhenIdle() {
        // 1. Idle (mic off) -> NOT abortable, strict no-op
        let idle = SkydiveFSMContext(mode: .guidedHotkey, phase: .idle, micActive: false)
        XCTAssertFalse(idle.hasAbortableVoiceOrInsertion)
        let (afterIdle, idleEffects) = SkydiveControlFSM.reduce(state: idle, event: .abortCurrentInsertion)
        XCTAssertEqual(afterIdle, idle)
        XCTAssertTrue(idleEffects.isEmpty)

        // 2. Speaking without active mic -> NOT abortable, strict no-op
        let speakingIdle = SkydiveFSMContext(mode: .guidedHotkey, phase: .speaking(headline: "Summary"), micActive: false)
        XCTAssertFalse(speakingIdle.hasAbortableVoiceOrInsertion)
        let (afterSpeakIdle, speakIdleEffects) = SkydiveControlFSM.reduce(state: speakingIdle, event: .abortCurrentInsertion)
        XCTAssertEqual(afterSpeakIdle, speakingIdle)
        XCTAssertTrue(speakIdleEffects.isEmpty)

        // 3. Listening with partial transcript & prior error -> keeps mic active, clears partial & error
        let listening = SkydiveFSMContext(
            mode: .guidedHotkey,
            phase: .listening(partialTranscript: "half spoken sentence"),
            micActive: true,
            lastError: "transient warning"
        )
        XCTAssertTrue(listening.hasAbortableVoiceOrInsertion)
        let (afterListening, listeningEffects) = SkydiveControlFSM.reduce(state: listening, event: .abortCurrentInsertion)
        XCTAssertTrue(afterListening.micActive, "Escape abort must keep microphone active")
        XCTAssertEqual(afterListening.phase, .listening(partialTranscript: ""))
        XCTAssertNil(afterListening.lastError)
        XCTAssertEqual(listeningEffects, [.discardBufferedVoiceAndAbortInsertion])

        // 4. Inferring while mic active -> returns to clean listening while keeping mic active
        let inferringLive = SkydiveFSMContext(mode: .guidedHotkey, phase: .inferring(rawTranscript: "oops"), micActive: true)
        XCTAssertTrue(inferringLive.hasAbortableVoiceOrInsertion)
        let (afterInfLive, infLiveEffects) = SkydiveControlFSM.reduce(state: inferringLive, event: .abortCurrentInsertion)
        XCTAssertTrue(afterInfLive.micActive)
        XCTAssertEqual(afterInfLive.phase, .listening(partialTranscript: ""))
        XCTAssertEqual(infLiveEffects, [.discardBufferedVoiceAndAbortInsertion])

        // 5. Inferring / executingActuator after mic already stopped (manual toggle finalize) -> returns to idle
        let inferringStopped = SkydiveFSMContext(mode: .guidedHotkey, phase: .inferring(rawTranscript: "abort"), micActive: false)
        XCTAssertTrue(inferringStopped.hasAbortableVoiceOrInsertion)
        let (afterInfStopped, infStoppedEffects) = SkydiveControlFSM.reduce(state: inferringStopped, event: .abortCurrentInsertion)
        XCTAssertFalse(afterInfStopped.micActive)
        XCTAssertEqual(afterInfStopped.phase, .idle)
        XCTAssertEqual(infStoppedEffects, [.discardBufferedVoiceAndAbortInsertion])

        let executing = SkydiveFSMContext(mode: .guidedHotkey, phase: .executingActuator(action: .dictate), micActive: true)
        XCTAssertTrue(executing.hasAbortableVoiceOrInsertion)
        let (afterExec, execEffects) = SkydiveControlFSM.reduce(state: executing, event: .abortCurrentInsertion)
        XCTAssertTrue(afterExec.micActive)
        XCTAssertEqual(afterExec.phase, .listening(partialTranscript: ""))
        XCTAssertEqual(execEffects, [.discardBufferedVoiceAndAbortInsertion])

        // 6. Awaiting destructive confirmation -> cancels staged command without submitting
        let awaiting = SkydiveFSMContext(
            mode: .guidedHotkey,
            phase: .awaitingDestructiveConfirmation(stagedCommand: "rm -rf /tmp/x"),
            micActive: false
        )
        XCTAssertTrue(awaiting.hasAbortableVoiceOrInsertion)
        let (afterAwaiting, awaitingEffects) = SkydiveControlFSM.reduce(state: awaiting, event: .abortCurrentInsertion)
        XCTAssertFalse(afterAwaiting.micActive)
        XCTAssertEqual(afterAwaiting.phase, .idle)
        XCTAssertEqual(awaitingEffects, [.discardBufferedVoiceAndAbortInsertion])

        // 7. Mode 2 live hands-free speaking with mic active -> preserves mic & speaking phase while discarding voice
        let speakingLive = SkydiveFSMContext(mode: .liveHandsFree, phase: .speaking(headline: "Overview"), micActive: true)
        XCTAssertTrue(speakingLive.hasAbortableVoiceOrInsertion)
        let (afterSpeakLive, speakLiveEffects) = SkydiveControlFSM.reduce(state: speakingLive, event: .abortCurrentInsertion)
        XCTAssertTrue(afterSpeakLive.micActive)
        XCTAssertEqual(afterSpeakLive.phase, .speaking(headline: "Overview"))
        XCTAssertEqual(speakLiveEffects, [.discardBufferedVoiceAndAbortInsertion])
    }
}
