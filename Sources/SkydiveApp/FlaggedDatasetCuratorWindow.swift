import AppKit
import AVFoundation
import Combine
import SkydiveCore
import SwiftUI

// MARK: - Audio Playback Controller

/// Main-actor `AVAudioPlayer` controller for listening to flagged utterance WAVs inside the curation window.
@MainActor
public final class FlaggedAudioPlayer: NSObject, ObservableObject, AVAudioPlayerDelegate {
    @Published public private(set) var isPlaying: Bool = false
    @Published public private(set) var currentTime: Double = 0
    @Published public private(set) var duration: Double = 0
    @Published public private(set) var loadedURL: URL?
    @Published public private(set) var errorMessage: String?
    @Published public var playbackRate: Float = 1.0 {
        didSet {
            player?.rate = playbackRate
        }
    }

    private var player: AVAudioPlayer?
    private var progressTimer: Timer?

    public func load(url: URL?) {
        stop()
        errorMessage = nil
        loadedURL = url
        duration = 0
        currentTime = 0

        guard let url else {
            player = nil
            return
        }
        guard FileManager.default.fileExists(atPath: url.path) else {
            player = nil
            errorMessage = "Audio file not found on disk."
            return
        }
        do {
            let newPlayer = try AVAudioPlayer(contentsOf: url)
            newPlayer.delegate = self
            newPlayer.enableRate = true
            newPlayer.rate = playbackRate
            newPlayer.prepareToPlay()
            self.player = newPlayer
            self.duration = newPlayer.duration
            self.currentTime = 0
        } catch {
            self.player = nil
            self.errorMessage = "Could not load audio: \(error.localizedDescription)"
        }
    }

    public func togglePlayPause() {
        if isPlaying {
            pause()
        } else {
            play()
        }
    }

    public func play() {
        guard let player else { return }
        if player.currentTime >= max(0, player.duration - 0.05) {
            player.currentTime = 0
            currentTime = 0
        }
        player.enableRate = true
        player.rate = playbackRate
        if player.play() {
            isPlaying = true
            startTimer()
        }
    }

    public func pause() {
        player?.pause()
        isPlaying = false
        stopTimer()
    }

    public func restart() {
        guard let player else { return }
        player.currentTime = 0
        currentTime = 0
        play()
    }

    public func seek(to seconds: Double) {
        guard let player else { return }
        let clamped = min(max(0, seconds), player.duration)
        player.currentTime = clamped
        currentTime = clamped
    }

    public func stop() {
        player?.stop()
        player?.currentTime = 0
        isPlaying = false
        currentTime = 0
        stopTimer()
    }

    private func startTimer() {
        stopTimer()
        progressTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 30.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, let player = self.player else { return }
                self.currentTime = player.currentTime
                if !player.isPlaying {
                    self.isPlaying = false
                    self.stopTimer()
                }
            }
        }
    }

    private func stopTimer() {
        progressTimer?.invalidate()
        progressTimer = nil
    }

    nonisolated public func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        Task { @MainActor [weak self] in
            guard let self else { return }
            self.isPlaying = false
            self.currentTime = self.duration
            self.stopTimer()
        }
    }
}

// MARK: - Curation Filter & ViewModel

public enum FlaggedCurationFilter: String, CaseIterable, Identifiable {
    case all
    case needsManualReview
    case preliminaryApproved
    case pendingPreprocess
    case approved

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .all: return "All"
        case .needsManualReview: return "Needs Review"
        case .preliminaryApproved: return "Prelim. Approved"
        case .pendingPreprocess: return "Pending"
        case .approved: return "Approved"
        }
    }
}

@MainActor
public final class FlaggedDatasetCuratorViewModel: ObservableObject {
    @Published public private(set) var flaggedCases: [TranscriptionEvalCase] = []
    @Published public var selectedCaseID: String?
    @Published public var activeFilter: FlaggedCurationFilter = .all
    @Published public var searchText: String = ""
    @Published public var draftExpectedTranscript: String = ""
    @Published public var draftUserNote: String = ""
    @Published public var draftSelectedCandidateModelID: String?
    @Published public var selectedAudioTrack: FlaggedDatasetCurator.FlaggedAudioTrack = .isolated
    @Published public private(set) var isPreprocessing: Bool = false
    @Published public private(set) var preprocessProgress: CurationPreprocessProgress?
    @Published public var statusMessage: String?
    @Published public var errorMessage: String?
    @Published public private(set) var lastExportedDirectoryURL: URL?
    @Published public private(set) var customVocabularyTerms: [String] = []
    @Published public var customVocabularyDraft: String = ""

    public let audioPlayer = FlaggedAudioPlayer()
    public let orchestrator: SkydiveOrchestrator

    public var curator: FlaggedDatasetCurator { orchestrator.datasetCurator }
    public var activeEnsembleModels: [String] { curator.availableModelNames }

    public init(orchestrator: SkydiveOrchestrator) {
        self.orchestrator = orchestrator
        self.customVocabularyTerms = orchestrator.state.customVocabularyTerms
    }

    public var suggestedVocabularyTerms: [String] {
        guard let item = selectedCase else { return [] }
        return CustomVocabularyStore.suggestNewTerms(
            fromHypothesis: item.rawHypothesis,
            corrected: draftExpectedTranscript,
            existingTerms: customVocabularyTerms
        )
    }

    public func reloadCustomVocabulary() async {
        customVocabularyTerms = await orchestrator.reloadCustomVocabulary()
    }

    public func addCustomVocabularyTerms(from rawInput: String) async {
        let trimmed = rawInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        errorMessage = nil
        do {
            let added = try await orchestrator.addCustomVocabularyTerms(from: trimmed)
            customVocabularyTerms = orchestrator.state.customVocabularyTerms
            if added.isEmpty {
                statusMessage = "Term already in custom vocabulary."
            } else {
                statusMessage = "Added to Custom Vocabulary: \(added.joined(separator: ", "))"
            }
        } catch {
            errorMessage = "Could not save custom vocabulary: \(error.localizedDescription)"
        }
    }

    public var summary: FlaggedDatasetSummary {
        FlaggedDatasetSummary.from(cases: flaggedCases)
    }

    public var filteredCases: [TranscriptionEvalCase] {
        let query = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return flaggedCases.filter { item in
            let matchesFilter: Bool
            switch activeFilter {
            case .all: matchesFilter = true
            case .needsManualReview: matchesFilter = item.effectiveCurationStatus == .needsManualReview
            case .preliminaryApproved: matchesFilter = item.effectiveCurationStatus == .preliminaryApproved
            case .pendingPreprocess: matchesFilter = item.effectiveCurationStatus == .pendingPreprocess
            case .approved: matchesFilter = item.effectiveCurationStatus == .approved
            }
            guard matchesFilter else { return false }
            guard !query.isEmpty else { return true }
            if item.id.lowercased().contains(query) { return true }
            if item.rawHypothesis.lowercased().contains(query) { return true }
            if item.expectedTranscript.lowercased().contains(query) { return true }
            if let note = item.userNote, note.lowercased().contains(query) { return true }
            if let cands = item.modelCandidates, cands.contains(where: { $0.transcript.lowercased().contains(query) }) {
                return true
            }
            return false
        }
    }

    public var selectedCase: TranscriptionEvalCase? {
        guard let selectedCaseID else { return nil }
        return flaggedCases.first(where: { $0.id == selectedCaseID })
    }

    public var selectedAudioURL: URL? {
        guard let selectedCase else { return nil }
        return curator.resolveAudioURL(for: selectedCase, track: selectedAudioTrack)
            ?? curator.resolveAudioURL(for: selectedCase, track: .isolated)
    }

    public var availableAudioTracksForSelectedCase: [FlaggedDatasetCurator.FlaggedAudioTrack] {
        guard let selectedCase else { return [] }
        return curator.availableAudioTracks(for: selectedCase)
    }

    public func selectAudioTrack(_ track: FlaggedDatasetCurator.FlaggedAudioTrack) {
        selectedAudioTrack = track
        guard let item = selectedCase else {
            audioPlayer.load(url: nil)
            return
        }
        audioPlayer.load(url: curator.resolveAudioURL(for: item, track: track))
    }

    public var selectedConsensus: TranscriptConsensusResult? {
        guard let candidates = selectedCase?.modelCandidates, !candidates.isEmpty else { return nil }
        return TranscriptConsensusAnalyzer.evaluate(candidates: candidates)
    }

    public var hasUnsavedEdits: Bool {
        guard let item = selectedCase else { return false }
        let draftTrimmed = draftExpectedTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
        let savedTrimmed = item.expectedTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
        let draftNoteTrimmed = draftUserNote.trimmingCharacters(in: .whitespacesAndNewlines)
        let savedNoteTrimmed = (item.userNote ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        return draftTrimmed != savedTrimmed || draftNoteTrimmed != savedNoteTrimmed
    }

    public func reload(preservingSelection: Bool = true) async {
        errorMessage = nil
        do {
            let loaded = try await curator.loadFlaggedCases()
            flaggedCases = loaded
            customVocabularyTerms = await orchestrator.reloadCustomVocabulary()
            _ = await orchestrator.refreshFlaggedDatasetSummary()

            if preservingSelection,
               let currentID = selectedCaseID,
               let matching = loaded.first(where: { $0.id == currentID })
            {
                syncDraft(from: matching, reloadAudio: audioPlayer.loadedURL != curator.resolveAudioURL(for: matching))
            } else if let firstVisible = filteredCases.first ?? loaded.first {
                selectCase(firstVisible.id)
            } else {
                selectedCaseID = nil
                draftExpectedTranscript = ""
                draftUserNote = ""
                draftSelectedCandidateModelID = nil
                audioPlayer.load(url: nil)
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func selectCase(_ id: String?) {
        selectedCaseID = id
        guard let id, let item = flaggedCases.first(where: { $0.id == id }) else {
            draftExpectedTranscript = ""
            draftUserNote = ""
            draftSelectedCandidateModelID = nil
            audioPlayer.load(url: nil)
            return
        }
        syncDraft(from: item, reloadAudio: true)
    }

    private func syncDraft(from item: TranscriptionEvalCase, reloadAudio: Bool) {
        draftExpectedTranscript = item.expectedTranscript
        draftUserNote = item.userNote ?? ""
        draftSelectedCandidateModelID = item.selectedCandidateModelID
        if reloadAudio {
            if curator.resolveAudioURL(for: item, track: selectedAudioTrack) == nil {
                selectedAudioTrack = .isolated
            }
            audioPlayer.load(url: curator.resolveAudioURL(for: item, track: selectedAudioTrack))
        }
    }

    public func pickCandidate(_ candidate: ModelTranscriptCandidate) {
        let trimmed = candidate.transcript.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        draftExpectedTranscript = trimmed
        draftSelectedCandidateModelID = candidate.modelID
        statusMessage = "Selected \(candidate.modelDisplayName) transcript — edit if needed and click Save & Approve."
    }

    public func pickOriginalHypothesis() {
        guard let item = selectedCase else { return }
        draftExpectedTranscript = item.rawHypothesis.trimmingCharacters(in: .whitespacesAndNewlines)
        draftSelectedCandidateModelID = "original-stt"
        statusMessage = "Loaded original STT hypothesis into editor."
    }

    public func preprocessSelectedCase() async {
        guard let id = selectedCaseID, !isPreprocessing else { return }
        isPreprocessing = true
        errorMessage = nil
        statusMessage = nil
        preprocessProgress = CurationPreprocessProgress(
            completedSteps: 0,
            totalSteps: max(1, activeEnsembleModels.count),
            activeModelName: activeEnsembleModels.first ?? "Models",
            message: "Starting \(activeEnsembleModels.count)-model pre-processing..."
        )
        defer {
            isPreprocessing = false
            preprocessProgress = nil
        }

        do {
            let updated = try await curator.preprocessCase(id: id) { [weak self] progress in
                Task { @MainActor [weak self] in
                    self?.preprocessProgress = progress
                }
            }
            await reload(preservingSelection: true)
            let consensus = updated.modelCandidates.map { TranscriptConsensusAnalyzer.evaluate(candidates: $0) }
            statusMessage = consensus?.summary ?? "Pre-processing complete."
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func preprocessPendingCases(includeNeedsReview: Bool = false) async {
        guard !isPreprocessing else { return }
        isPreprocessing = true
        errorMessage = nil
        statusMessage = nil
        preprocessProgress = CurationPreprocessProgress(
            completedSteps: 0,
            totalSteps: max(1, activeEnsembleModels.count),
            activeModelName: activeEnsembleModels.first ?? "Models",
            message: "Starting batch pre-processing..."
        )
        defer {
            isPreprocessing = false
            preprocessProgress = nil
        }

        do {
            let updated = try await curator.preprocessPendingCases(includeNeedsReview: includeNeedsReview) { [weak self] progress in
                Task { @MainActor [weak self] in
                    self?.preprocessProgress = progress
                }
            }
            await reload(preservingSelection: true)
            if updated.isEmpty {
                statusMessage = "No pending flagged items left to pre-process."
            } else {
                let prelimCount = updated.filter { $0.effectiveCurationStatus == .preliminaryApproved }.count
                let reviewCount = updated.filter { $0.effectiveCurationStatus == .needsManualReview }.count
                statusMessage = "Pre-processed \(updated.count) item\(updated.count == 1 ? "" : "s"): \(prelimCount) preliminary approved (100% aligned), \(reviewCount) need manual review."
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func saveAndApprove(advanceToNext: Bool = false) async {
        await saveCurrentCase(withStatus: .approved, advanceToNext: advanceToNext)
    }

    public func saveCurrentCase(
        withStatus status: TranscriptCurationStatus,
        advanceToNext: Bool = false
    ) async {
        guard let id = selectedCaseID else { return }
        errorMessage = nil
        let previousVisibleIDs = filteredCases.map(\.id)
        let previousIndex = previousVisibleIDs.firstIndex(of: id)

        do {
            _ = try await curator.saveCuratedCase(
                id: id,
                expectedTranscript: draftExpectedTranscript,
                status: status,
                selectedCandidateModelID: draftSelectedCandidateModelID,
                userNote: draftUserNote
            )
            statusMessage = status == .approved
                ? "Saved & approved ground truth."
                : "Updated status to \(status.displayName)."
            await reload(preservingSelection: !advanceToNext)
            _ = await orchestrator.refreshRecentTranscriptions()

            if advanceToNext {
                let nextVisible = filteredCases
                if let idx = previousIndex, idx < nextVisible.count {
                    selectCase(nextVisible[idx].id)
                } else if let first = nextVisible.first {
                    selectCase(first.id)
                }
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func approveAllPreliminary() async {
        errorMessage = nil
        do {
            let count = try await curator.approveAllPreliminaryCases()
            await reload(preservingSelection: true)
            statusMessage = count > 0
                ? "Approved \(count) preliminary-approved item\(count == 1 ? "" : "s")."
                : "No preliminary-approved items to promote."
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func deleteCase(id: String) async {
        errorMessage = nil
        let visibleBefore = filteredCases.map(\.id)
        let removedIdx = visibleBefore.firstIndex(of: id)
        if selectedCaseID == id {
            audioPlayer.stop()
        }
        do {
            let deleted = try await curator.deleteCase(
                id: id,
                removePinnedAudio: true,
                removeFlightRecorderBundle: true
            )
            guard deleted else { return }
            statusMessage = "Deleted flagged item \(id)."
            await reload(preservingSelection: false)
            _ = await orchestrator.refreshRecentTranscriptions()

            let visibleAfter = filteredCases
            if let removedIdx, !visibleAfter.isEmpty {
                let nextIdx = min(removedIdx, visibleAfter.count - 1)
                selectCase(visibleAfter[nextIdx].id)
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func exportCuratedDataset() async {
        errorMessage = nil
        let exportDir = curator.benchmarksDirectory
            .deletingLastPathComponent()
            .appendingPathComponent("Datasets/finetune/curated_transcription")
        do {
            let summary = try await curator.exportCuratedFineTuningDataset(
                outputDirectory: exportDir,
                includePreliminaryApproved: true,
                includeGoldenCases: true
            )
            lastExportedDirectoryURL = exportDir
            let counts = summary.modalityCounts.first
            let total = (counts?.trainCount ?? 0) + (counts?.validCount ?? 0)
            statusMessage = "Exported \(total) curated ASR examples (\(counts?.trainCount ?? 0) train / \(counts?.validCount ?? 0) valid) to \(exportDir.lastPathComponent)."
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}

// MARK: - Proper Native Resizable macOS Window Controller

@MainActor
public final class FlaggedDatasetCuratorWindowController: NSWindowController, NSWindowDelegate {
    public let viewModel: FlaggedDatasetCuratorViewModel
    private let onCloseCallback: (() -> Void)?

    public init(orchestrator: SkydiveOrchestrator, onClose: (() -> Void)? = nil) {
        let vm = FlaggedDatasetCuratorViewModel(orchestrator: orchestrator)
        self.viewModel = vm
        self.onCloseCallback = onClose

        let rootView = FlaggedDatasetCuratorView(viewModel: vm)
        let hostingController = NSHostingController(rootView: rootView)
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1080, height: 720),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "Skydive — Flagged Dataset Curation & Fine-Tuning"
        window.contentViewController = hostingController
        window.minSize = NSSize(width: 860, height: 560)
        window.isReleasedWhenClosed = false
        window.toolbarStyle = .unified
        window.center()

        super.init(window: window)
        window.delegate = self
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    public func show(selectingInteractionID interactionID: String? = nil) {
        NSApp.setActivationPolicy(.regular)
        showWindow(nil)
        window?.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)

        Task { @MainActor [weak self] in
            guard let self else { return }
            await self.viewModel.reload(preservingSelection: interactionID == nil)
            if let interactionID {
                let targetCaseID = interactionID.hasPrefix("flagged-") ? interactionID : "flagged-\(interactionID)"
                if self.viewModel.flaggedCases.contains(where: { $0.id == targetCaseID }) {
                    self.viewModel.activeFilter = .all
                    self.viewModel.selectCase(targetCaseID)
                }
            }
        }
    }

    public func windowWillClose(_ notification: Notification) {
        viewModel.audioPlayer.stop()
        restoreAccessoryPolicyIfNoStandardWindowsVisible(excluding: window)
        onCloseCallback?()
    }
}

// MARK: - SwiftUI Curation Window View

public struct FlaggedDatasetCuratorView: View {
    @ObservedObject var viewModel: FlaggedDatasetCuratorViewModel
    @ObservedObject var audioPlayer: FlaggedAudioPlayer
    @State private var showVocabularyDrawer: Bool = false

    public init(viewModel: FlaggedDatasetCuratorViewModel) {
        self.viewModel = viewModel
        self.audioPlayer = viewModel.audioPlayer
    }

    public var body: some View {
        VStack(spacing: 0) {
            topActionBar
            Divider()
            if viewModel.isPreprocessing, let progress = viewModel.preprocessProgress {
                preprocessProgressBar(progress)
                Divider()
            }
            if let err = viewModel.errorMessage {
                feedbackBanner(text: err, isError: true)
                Divider()
            } else if let msg = viewModel.statusMessage {
                feedbackBanner(text: msg, isError: false)
                Divider()
            }

            HSplitView {
                sidebarList
                    .frame(minWidth: 280, idealWidth: 330, maxWidth: 420)
                detailWorkspace
                    .frame(minWidth: 520, maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .frame(minWidth: 860, minHeight: 560)
        .onAppear {
            Task { await viewModel.reload(preservingSelection: true) }
        }
    }

    // MARK: - Top Bar

    private var topActionBar: some View {
        VStack(spacing: 8) {
            HStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Flagged Dataset Curator")
                        .font(.system(size: 16, weight: .bold))
                    Text("Ensemble models: \(viewModel.activeEnsembleModels.joined(separator: " · "))")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }

                Spacer()

                Button {
                    Task { await viewModel.preprocessPendingCases(includeNeedsReview: false) }
                } label: {
                    Label(
                        viewModel.summary.pendingPreprocessCount > 0
                            ? "Pre-process Pending (\(viewModel.summary.pendingPreprocessCount))"
                            : "Pre-process Pending",
                        systemImage: "sparkles"
                    )
                }
                .buttonStyle(.borderedProminent)
                .disabled(viewModel.isPreprocessing || viewModel.summary.pendingPreprocessCount == 0)
                .help("Run the \(viewModel.activeEnsembleModels.count) local ASR model\(viewModel.activeEnsembleModels.count == 1 ? "" : "s") (current + runner-up) on all pending flagged clips; 100% agreement -> Preliminary Approved")

                if viewModel.summary.preliminaryApprovedCount > 0 {
                    Button {
                        Task { await viewModel.approveAllPreliminary() }
                    } label: {
                        Label("Approve Preliminary (\(viewModel.summary.preliminaryApprovedCount))", systemImage: "checkmark.seal.fill")
                    }
                    .buttonStyle(.bordered)
                    .tint(.green)
                    .disabled(viewModel.isPreprocessing)
                }

                Button {
                    Task { await viewModel.exportCuratedDataset() }
                } label: {
                    Label("Export Fine-Tune", systemImage: "square.and.arrow.up")
                }
                .buttonStyle(.bordered)
                .disabled(viewModel.isPreprocessing)
                .help("Export approved & preliminary-approved cases to MLX ASR fine-tuning JSONL")

                if let exportedURL = viewModel.lastExportedDirectoryURL {
                    Button {
                        NSWorkspace.shared.activateFileViewerSelecting([exportedURL])
                    } label: {
                        Image(systemName: "folder")
                    }
                    .buttonStyle(.bordered)
                    .help("Reveal exported fine-tuning folder in Finder")
                }

                Button {
                    Task { await viewModel.reload(preservingSelection: true) }
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.bordered)
                .disabled(viewModel.isPreprocessing)
                .help("Reload flagged dataset from disk")
            }

            HStack(spacing: 8) {
                ForEach(FlaggedCurationFilter.allCases) { filter in
                    filterPill(filter)
                }
                Spacer()
                HStack(spacing: 6) {
                    Image(systemName: "magnifyingglass")
                        .foregroundStyle(.secondary)
                        .font(.system(size: 11))
                    TextField("Filter transcripts, notes, IDs...", text: $viewModel.searchText)
                        .textFieldStyle(.plain)
                        .font(.system(size: 12))
                    if !viewModel.searchText.isEmpty {
                        Button {
                            viewModel.searchText = ""
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .frame(width: 220)
                .background(Color.primary.opacity(0.06), in: RoundedRectangle(cornerRadius: 6))
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private func filterPill(_ filter: FlaggedCurationFilter) -> some View {
        let count = countForFilter(filter)
        let isSelected = viewModel.activeFilter == filter
        return Button {
            viewModel.activeFilter = filter
        } label: {
            HStack(spacing: 5) {
                Text(filter.title)
                    .font(.system(size: 11, weight: isSelected ? .semibold : .medium))
                Text("\(count)")
                    .font(.system(size: 10, weight: .bold, design: .rounded))
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(
                        isSelected ? Color.white.opacity(0.24) : Color.primary.opacity(0.09),
                        in: Capsule()
                    )
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 4)
            .background(
                isSelected ? filterTint(filter) : Color.primary.opacity(0.05),
                in: Capsule()
            )
            .foregroundStyle(isSelected ? Color.white : Color.primary)
        }
        .buttonStyle(.plain)
    }

    private func countForFilter(_ filter: FlaggedCurationFilter) -> Int {
        switch filter {
        case .all: return viewModel.summary.totalFlagged
        case .needsManualReview: return viewModel.summary.needsManualReviewCount
        case .preliminaryApproved: return viewModel.summary.preliminaryApprovedCount
        case .pendingPreprocess: return viewModel.summary.pendingPreprocessCount
        case .approved: return viewModel.summary.approvedCount
        }
    }

    private func filterTint(_ filter: FlaggedCurationFilter) -> Color {
        switch filter {
        case .all: return .accentColor
        case .needsManualReview: return .orange
        case .preliminaryApproved: return .mint
        case .pendingPreprocess: return .gray
        case .approved: return .green
        }
    }

    private func preprocessProgressBar(_ progress: CurationPreprocessProgress) -> some View {
        HStack(spacing: 10) {
            ProgressView(value: progress.fractionCompleted)
                .progressViewStyle(.linear)
                .frame(width: 180)
            Text(progress.message)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.secondary)
            Spacer()
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 6)
        .background(Color.accentColor.opacity(0.08))
    }

    private func feedbackBanner(text: String, isError: Bool) -> some View {
        HStack(spacing: 8) {
            Image(systemName: isError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                .foregroundStyle(isError ? Color.red : Color.green)
                .font(.system(size: 12))
            Text(text)
                .font(.system(size: 11, weight: .medium))
                .lineLimit(2)
            Spacer()
            Button {
                if isError { viewModel.errorMessage = nil } else { viewModel.statusMessage = nil }
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 6)
        .background((isError ? Color.red : Color.green).opacity(0.10))
    }

    // MARK: - Left Master Sidebar

    private var sidebarList: some View {
        Group {
            if viewModel.filteredCases.isEmpty {
                VStack(spacing: 8) {
                    Image(systemName: "tray")
                        .font(.system(size: 28))
                        .foregroundStyle(.tertiary)
                    Text(viewModel.flaggedCases.isEmpty ? "No flagged items yet" : "No items match this filter")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(.secondary)
                    Text("Flag any bad transcription from the Menu Bar or with ⌥⇧F to curate it here.")
                        .font(.system(size: 11))
                        .foregroundStyle(.tertiary)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 20)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                List(viewModel.filteredCases, selection: Binding(
                    get: { viewModel.selectedCaseID },
                    set: { viewModel.selectCase($0) }
                )) { item in
                    sidebarRow(item)
                        .tag(item.id)
                }
                .listStyle(.inset)
            }
        }
    }

    private func sidebarRow(_ item: TranscriptionEvalCase) -> some View {
        let status = item.effectiveCurationStatus
        return VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                statusBadge(status)
                if let ratio = item.consensusAlignmentRatio, let cands = item.modelCandidates, !cands.isEmpty {
                    let pct = Int((ratio * 100.0).rounded())
                    Text("\(pct)% align")
                        .font(.system(size: 9, weight: .semibold, design: .monospaced))
                        .foregroundStyle(pct == 100 ? .green : .orange)
                }
                Spacer()
                if item.durationSeconds > 0 {
                    Text(String(format: "%.1fs", item.durationSeconds))
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.tertiary)
                }
                Button {
                    Task { await viewModel.deleteCase(id: item.id) }
                } label: {
                    Image(systemName: "trash")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.borderless)
                .help("Delete this flagged item from dataset")
            }

            let primaryText = item.expectedTranscript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? item.rawHypothesis
                : item.expectedTranscript
            Text(primaryText.isEmpty ? "(empty transcript)" : primaryText)
                .font(.system(size: 12, weight: .medium))
                .lineLimit(2)

            if !item.expectedTranscript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
               item.expectedTranscript.trimmingCharacters(in: .whitespacesAndNewlines) != item.rawHypothesis.trimmingCharacters(in: .whitespacesAndNewlines)
            {
                Text("Heard: \(item.rawHypothesis)")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            HStack(spacing: 6) {
                if let app = item.cursorApp, !app.isEmpty {
                    Text(app)
                        .font(.system(size: 9, weight: .medium))
                        .foregroundStyle(.tertiary)
                }
                if let flaggedAt = item.flaggedAt {
                    Text(flaggedAt.formatted(date: .abbreviated, time: .shortened))
                        .font(.system(size: 9))
                        .foregroundStyle(.tertiary)
                }
            }
        }
        .padding(.vertical, 4)
    }

    // MARK: - Right Detail Workspace

    private var detailWorkspace: some View {
        Group {
            if let item = viewModel.selectedCase {
                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        detailHeader(item)
                        audioPlayerCard(item)
                        originalTranscriptCard(item)
                        ensembleCandidatesCard(item)
                        groundTruthEditorCard(item)
                        customVocabularyQuickAddCard(item)
                        if !item.contextualVocabulary.isEmpty {
                            vocabularySection(item)
                        }
                    }
                    .padding(18)
                }
            } else {
                VStack(spacing: 10) {
                    Image(systemName: "waveform.and.magnifyingglass")
                        .font(.system(size: 36))
                        .foregroundStyle(.tertiary)
                    Text("Select a flagged transcription to review")
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(.secondary)
                    Text("Listen to the recorded clip, compare the top \(viewModel.activeEnsembleModels.count) local ASR model\(viewModel.activeEnsembleModels.count == 1 ? "" : "s") (current + runner-up), edit the ground truth, or delete unwanted entries.")
                        .font(.system(size: 12))
                        .foregroundStyle(.tertiary)
                        .multilineTextAlignment(.center)
                        .frame(maxWidth: 420)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
    }

    private func detailHeader(_ item: TranscriptionEvalCase) -> some View {
        HStack(alignment: .top, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    Text(item.id)
                        .font(.system(size: 13, weight: .bold, design: .monospaced))
                    statusBadge(item.effectiveCurationStatus)
                }
                HStack(spacing: 10) {
                    if let backend = item.sttBackend, !backend.isEmpty {
                        Label(backend, systemImage: "cpu")
                            .font(.system(size: 11))
                            .foregroundStyle(.secondary)
                    }
                    if let app = item.cursorApp, !app.isEmpty {
                        Label(app, systemImage: "macwindow")
                            .font(.system(size: 11))
                            .foregroundStyle(.secondary)
                    }
                    if let flaggedAt = item.flaggedAt {
                        Label(flaggedAt.formatted(date: .abbreviated, time: .shortened), systemImage: "clock")
                            .font(.system(size: 11))
                            .foregroundStyle(.secondary)
                    }
                }
            }

            Spacer()

            Button {
                Task { await viewModel.preprocessSelectedCase() }
            } label: {
                Label(
                    (item.modelCandidates?.isEmpty == false)
                        ? "Re-run Models"
                        : "Run \(viewModel.activeEnsembleModels.count) Model\(viewModel.activeEnsembleModels.count == 1 ? "" : "s")",
                    systemImage: "sparkles"
                )
            }
            .buttonStyle(.bordered)
            .disabled(viewModel.isPreprocessing)

            Button(role: .destructive) {
                Task { await viewModel.deleteCase(id: item.id) }
            } label: {
                Label("Delete Item", systemImage: "trash")
            }
            .buttonStyle(.bordered)
            .tint(.red)
            .disabled(viewModel.isPreprocessing)
        }
    }

    private func audioPlayerCard(_ item: TranscriptionEvalCase) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Label("Recorded Audio", systemImage: "waveform")
                    .font(.system(size: 12, weight: .semibold))
                let tracks = viewModel.availableAudioTracksForSelectedCase
                if tracks.count > 1 {
                    Picker(
                        "Track",
                        selection: Binding(
                            get: { viewModel.selectedAudioTrack },
                            set: { viewModel.selectAudioTrack($0) }
                        )
                    ) {
                        ForEach(tracks) { track in
                            Text(track.displayName).tag(track)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .controlSize(.small)
                    .frame(maxWidth: 270)
                }
                Spacer()
                if let url = viewModel.selectedAudioURL {
                    Text(url.lastPathComponent)
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.tertiary)
                }
            }

            if item.audioIsolationMode != nil || item.outputDeviceTransport != nil || item.systemOutputPeakDBFS != nil {
                HStack(spacing: 10) {
                    if let mode = item.audioIsolationMode {
                        Text("Isolation: \(mode)")
                    }
                    if let transport = item.outputDeviceTransport {
                        Text("Output: \(transport)")
                    }
                    if let peak = item.systemOutputPeakDBFS {
                        Text(String(format: "Speaker Peak: %.1f dBFS", peak))
                    }
                    if let offset = item.systemOutputAlignmentOffsetMs {
                        Text(String(format: "Align: %+.1f ms", offset))
                    }
                }
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            }

            if let err = audioPlayer.errorMessage {
                Text(err)
                    .font(.system(size: 11))
                    .foregroundStyle(.red)
            } else if viewModel.selectedAudioURL == nil {
                Text("No recorded WAV file found for this flagged case (\(item.audioRelativePath)).")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            } else {
                HStack(spacing: 12) {
                    Button {
                        audioPlayer.togglePlayPause()
                    } label: {
                        Image(systemName: audioPlayer.isPlaying ? "pause.circle.fill" : "play.circle.fill")
                            .font(.system(size: 28))
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(Color.accentColor)
                    .help(audioPlayer.isPlaying ? "Pause audio" : "Listen to flagged audio clip")

                    Button {
                        audioPlayer.restart()
                    } label: {
                        Image(systemName: "backward.end.fill")
                            .font(.system(size: 13))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .help("Replay from beginning")

                    Slider(
                        value: Binding(
                            get: { audioPlayer.currentTime },
                            set: { audioPlayer.seek(to: $0) }
                        ),
                        in: 0...max(0.05, audioPlayer.duration)
                    )

                    Text("\(formatTime(audioPlayer.currentTime)) / \(formatTime(audioPlayer.duration))")
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .frame(width: 96, alignment: .trailing)

                    Picker("Speed", selection: $audioPlayer.playbackRate) {
                        Text("0.75×").tag(Float(0.75))
                        Text("1.0×").tag(Float(1.0))
                        Text("1.25×").tag(Float(1.25))
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .frame(width: 132)
                }
            }
        }
        .padding(12)
        .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 10))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(Color.primary.opacity(0.09), lineWidth: 1)
        )
    }

    private func originalTranscriptCard(_ item: TranscriptionEvalCase) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Label("Original Flagged Transcript", systemImage: "flag.fill")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(.orange)
                Spacer()
                Button("Use Original") {
                    viewModel.pickOriginalHypothesis()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(item.rawHypothesis.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            Text(item.rawHypothesis.isEmpty ? "(empty)" : item.rawHypothesis)
                .font(.system(size: 13))
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(12)
        .background(Color.orange.opacity(0.06), in: RoundedRectangle(cornerRadius: 10))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(Color.orange.opacity(0.22), lineWidth: 1)
        )
    }

    private func ensembleCandidatesCard(_ item: TranscriptionEvalCase) -> some View {
        let candidates = item.modelCandidates ?? []
        let consensus = viewModel.selectedConsensus

        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("Multi-Model Ensemble Pre-Processing", systemImage: "cpu.fill")
                    .font(.system(size: 12, weight: .semibold))
                Spacer()
                if let consensus {
                    HStack(spacing: 5) {
                        Image(systemName: consensus.isUnanimous ? "checkmark.seal.fill" : "exclamationmark.triangle.fill")
                            .font(.system(size: 11))
                        Text(consensus.summary)
                            .font(.system(size: 11, weight: .semibold))
                    }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(
                        (consensus.isUnanimous ? Color.green : Color.orange).opacity(0.14),
                        in: Capsule()
                    )
                    .foregroundStyle(consensus.isUnanimous ? Color.green : Color.orange)
                }
            }

            if candidates.isEmpty {
                HStack(spacing: 12) {
                    Text("Not pre-processed yet. Run \(viewModel.activeEnsembleModels.joined(separator: ", ")) to compare transcripts and auto-approve 100% matches.")
                        .font(.system(size: 12))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button {
                        Task { await viewModel.preprocessSelectedCase() }
                    } label: {
                        Label("Run Ensemble Now", systemImage: "sparkles")
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(viewModel.isPreprocessing)
                }
                .padding(10)
                .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 8))
            } else {
                VStack(spacing: 8) {
                    ForEach(candidates) { cand in
                        candidateRow(cand, consensus: consensus)
                    }
                }
            }
        }
        .padding(12)
        .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 10))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(Color.primary.opacity(0.09), lineWidth: 1)
        )
    }

    private func candidateRow(
        _ cand: ModelTranscriptCandidate,
        consensus: TranscriptConsensusResult?
    ) -> some View {
        let isPicked = viewModel.draftSelectedCandidateModelID == cand.modelID
            || (!cand.transcript.isEmpty
                && cand.transcript.trimmingCharacters(in: .whitespacesAndNewlines)
                    == viewModel.draftExpectedTranscript.trimmingCharacters(in: .whitespacesAndNewlines))

        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text(cand.modelDisplayName)
                    .font(.system(size: 12, weight: .semibold))
                if cand.latencyMs > 0 {
                    Text(String(format: "%.0f ms", cand.latencyMs))
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.tertiary)
                }
                if consensus?.isUnanimous == true && cand.isSuccess {
                    Text("100% Aligned")
                        .font(.system(size: 9, weight: .bold))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.green.opacity(0.16), in: Capsule())
                        .foregroundStyle(.green)
                }
                Spacer()
                if cand.isSuccess {
                    Button {
                        viewModel.pickCandidate(cand)
                    } label: {
                        Label(
                            isPicked ? "Selected" : "Use Transcript",
                            systemImage: isPicked ? "checkmark.circle.fill" : "arrow.down.doc"
                        )
                    }
                    .buttonStyle(.bordered)
                    .tint(isPicked ? .accentColor : nil)
                    .controlSize(.small)
                }
            }

            if let err = cand.errorMessage, !err.isEmpty {
                Text("Error: \(err)")
                    .font(.system(size: 11))
                    .foregroundStyle(.red)
            } else {
                Text(cand.transcript)
                    .font(.system(size: 13))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(10)
        .background(
            isPicked ? Color.accentColor.opacity(0.09) : Color(nsColor: .textBackgroundColor).opacity(0.75),
            in: RoundedRectangle(cornerRadius: 8)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(isPicked ? Color.accentColor.opacity(0.55) : Color.primary.opacity(0.08), lineWidth: isPicked ? 1.5 : 1)
        )
    }

    private func groundTruthEditorCard(_ item: TranscriptionEvalCase) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("Curated Ground-Truth Transcript (Editable)", systemImage: "pencil.line")
                    .font(.system(size: 12, weight: .semibold))
                Spacer()
                if viewModel.hasUnsavedEdits {
                    Text("Unsaved changes")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(.orange)
                }
            }

            TextEditor(text: $viewModel.draftExpectedTranscript)
                .font(.system(size: 14))
                .frame(minHeight: 82, maxHeight: 140)
                .padding(6)
                .background(Color(nsColor: .textBackgroundColor), in: RoundedRectangle(cornerRadius: 8))
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(Color.primary.opacity(0.18), lineWidth: 1)
                )

            HStack(spacing: 8) {
                Text("Note:")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.secondary)
                TextField("Optional classification / domain note...", text: $viewModel.draftUserNote)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 12))
            }

            HStack(spacing: 10) {
                Button {
                    Task { await viewModel.saveAndApprove(advanceToNext: false) }
                } label: {
                    Label("Save & Approve", systemImage: "checkmark.circle.fill")
                }
                .buttonStyle(.borderedProminent)
                .tint(.green)
                .keyboardShortcut(.return, modifiers: .command)
                .disabled(viewModel.draftExpectedTranscript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                Button {
                    Task { await viewModel.saveAndApprove(advanceToNext: true) }
                } label: {
                    Label("Approve & Next", systemImage: "arrow.right.circle.fill")
                }
                .buttonStyle(.bordered)
                .disabled(viewModel.draftExpectedTranscript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                Button {
                    Task { await viewModel.saveCurrentCase(withStatus: .needsManualReview) }
                } label: {
                    Label("Mark Needs Review", systemImage: "exclamationmark.circle")
                }
                .buttonStyle(.bordered)
                .tint(.orange)

                Spacer()

                Button(role: .destructive) {
                    Task { await viewModel.deleteCase(id: item.id) }
                } label: {
                    Label("Delete", systemImage: "trash")
                }
                .buttonStyle(.bordered)
                .tint(.red)
            }
        }
        .padding(12)
        .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 10))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(Color.primary.opacity(0.09), lineWidth: 1)
        )
    }

    private func customVocabularyQuickAddCard(_ item: TranscriptionEvalCase) -> some View {
        let suggestions = viewModel.suggestedVocabularyTerms
        return VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Label("Custom Vocabulary (~/.skydive/vocabulary.txt)", systemImage: "text.book.closed")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                Text("\(viewModel.customVocabularyTerms.count) saved")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.tertiary)
            }

            if !suggestions.isEmpty {
                VStack(alignment: .leading, spacing: 5) {
                    Text("Suggested from your correction:")
                        .font(.system(size: 10, weight: .medium))
                        .foregroundStyle(.secondary)
                    VocabularyChipFlowLayout(spacing: 6) {
                        ForEach(suggestions, id: \.self) { term in
                            Button {
                                Task { await viewModel.addCustomVocabularyTerms(from: term) }
                            } label: {
                                HStack(spacing: 4) {
                                    Image(systemName: "plus.circle.fill")
                                        .font(.system(size: 10))
                                    Text(term)
                                        .font(.system(size: 11, weight: .medium))
                                }
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(Color.accentColor.opacity(0.14), in: Capsule())
                                .foregroundStyle(Color.accentColor)
                            }
                            .buttonStyle(.plain)
                            .help("Add \"\(term)\" to ~/.skydive/vocabulary.txt for ASR biasing & LLM Cleanup")
                        }
                    }
                }
            }

            HStack(spacing: 8) {
                TextField("Add custom term(s), e.g. LLM, LLMs, macq", text: $viewModel.customVocabularyDraft)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 12))
                    .onSubmit {
                        let draft = viewModel.customVocabularyDraft
                        viewModel.customVocabularyDraft = ""
                        Task { await viewModel.addCustomVocabularyTerms(from: draft) }
                    }
                Button {
                    let draft = viewModel.customVocabularyDraft
                    viewModel.customVocabularyDraft = ""
                    Task { await viewModel.addCustomVocabularyTerms(from: draft) }
                } label: {
                    Label("Add to Vocab", systemImage: "plus")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(viewModel.customVocabularyDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(10)
        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 8))
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(Color.primary.opacity(0.08), lineWidth: 1)
        )
    }

    private func vocabularySection(_ item: TranscriptionEvalCase) -> some View {
        DisclosureGroup(isExpanded: $showVocabularyDrawer) {
            Text(item.contextualVocabulary.joined(separator: " · "))
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(.secondary)
                .textSelection(.enabled)
                .padding(.top, 4)
        } label: {
            Text("Captured Contextual Vocabulary (\(item.contextualVocabulary.count) terms)")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(.secondary)
        }
        .padding(10)
        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 8))
    }

    // MARK: - Helpers

    private func statusBadge(_ status: TranscriptCurationStatus) -> some View {
        let color: Color
        let icon: String
        switch status {
        case .pendingPreprocess:
            color = .gray
            icon = "clock"
        case .preliminaryApproved:
            color = .mint
            icon = "checkmark.seal"
        case .needsManualReview:
            color = .orange
            icon = "exclamationmark.triangle.fill"
        case .approved:
            color = .green
            icon = "checkmark.circle.fill"
        }
        return HStack(spacing: 3) {
            Image(systemName: icon)
                .font(.system(size: 9, weight: .semibold))
            Text(status.displayName)
                .font(.system(size: 10, weight: .semibold))
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 2)
        .background(color.opacity(0.15), in: Capsule())
        .foregroundStyle(color)
    }

    private func formatTime(_ seconds: Double) -> String {
        guard seconds.isFinite && seconds >= 0 else { return "0:00.0" }
        let mins = Int(seconds) / 60
        let rem = seconds - Double(mins * 60)
        return String(format: "%d:%04.1f", mins, rem)
    }
}
