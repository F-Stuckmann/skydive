import Foundation

/// Defines an initial/system prompt candidate evaluated by `WindowContextSummarizer`.
public struct ContextSummarizerPromptVariant: Sendable, Equatable {
    public let id: String
    public let label: String
    public let systemInstructions: String

    public init(id: String, label: String, systemInstructions: String) {
        self.id = id
        self.label = label
        self.systemInstructions = systemInstructions
    }

    /// Wraps `CanonicalPromptContractRegistry.shared` with this variant's system instructions
    /// and an explicit `maxRawChars` window-text cap (without clamping prematurely to 2,400 or 12,000).
    public func makeContractProvider(maxRawChars: Int = 2_400) -> any PromptContractProviding {
        ContextSummarizerPromptContractAdapter(
            variant: self,
            maxRawChars: maxRawChars,
            base: CanonicalPromptContractRegistry.shared
        )
    }
}

private struct ContextSummarizerPromptContractAdapter: PromptContractProviding, Sendable {
    let variant: ContextSummarizerPromptVariant
    let maxRawChars: Int
    let base: CanonicalPromptContractRegistry

    var version: String { base.version }
    var budgetPolicy: ContextBudgetPolicy { base.budgetPolicy }
    var speechRefinementContract: PromptContract { base.speechRefinementContract }
    var intentRoutingContract: PromptContract { base.intentRoutingContract }
    var readingSynthesisContract: PromptContract { base.readingSynthesisContract }
    var visionGroundingContract: PromptContract { base.visionGroundingContract }

    var windowContextSummaryContract: PromptContract {
        PromptContract(
            id: "window_context_summary_\(variant.id)",
            version: base.version,
            schemaName: WindowContextSummaryOutput.schemaName,
            systemInstructions: variant.systemInstructions
        )
    }

    func formatWorkspaceSnapshot(_ workspace: WorkspaceSnapshot) -> String {
        base.formatWorkspaceSnapshot(workspace)
    }

    func formatSpeechUserPrompt(rawTranscript: String, cursor: CursorContext, vocabulary: [String]) -> String {
        base.formatSpeechUserPrompt(rawTranscript: rawTranscript, cursor: cursor, vocabulary: vocabulary)
    }

    func formatSpeechUserPrompt(
        rawTranscript: String,
        cursor: CursorContext,
        vocabulary: [String],
        focusedWindowContext: String
    ) -> String {
        base.formatSpeechUserPrompt(
            rawTranscript: rawTranscript,
            cursor: cursor,
            vocabulary: vocabulary,
            focusedWindowContext: focusedWindowContext
        )
    }

    func formatControlUserPrompt(rawTranscript: String, refinedText: String, workspace: WorkspaceSnapshot) -> String {
        base.formatControlUserPrompt(rawTranscript: rawTranscript, refinedText: refinedText, workspace: workspace)
    }

    func formatWindowContextSummaryUserPrompt(
        appName: String,
        windowTitle: String,
        rawWindowText: String,
        userGlossary: [String]
    ) -> String {
        let glossaryLine = userGlossary.prefix(24).joined(separator: ", ")
        let clippedRaw = ContextSummarizerEvalMetrics.clipWindowText(rawWindowText, maxChars: maxRawChars)
        var lines: [String] = [
            "App: \(appName)",
            "Window Title: \(windowTitle)",
        ]
        if !glossaryLine.isEmpty {
            lines.append("User Glossary (preserve exact casing if relevant): \(glossaryLine)")
        }
        lines.append("")
        lines.append("ACTIVE WINDOW TEXT:")
        lines.append("<<<")
        lines.append(clippedRaw)
        lines.append(">>>")
        return lines.joined(separator: "\n")
    }
}

/// Curated library of 5 distinct initial prompts for `WindowContextSummarizer` evaluation.
public enum ContextSummarizerPromptLibrary {
    public static let variants: [ContextSummarizerPromptVariant] = [
        ContextSummarizerPromptVariant(
            id: "P0_current_v1",
            label: "Current Baseline (v1)",
            systemInstructions: CanonicalPromptContractRegistry.shared.windowContextSummaryContract.systemInstructions
        ),
        ContextSummarizerPromptVariant(
            id: "P1_zero_meta_spoken",
            label: "Zero-Meta Spoken Style",
            systemInstructions: """
            You prime Whisper speech recognition by writing a natural continuation cue from the active macOS window.
            STRICT RULES:
            1. `asrInitialContext`: Write 1 to 2 plain spoken-style sentences (18 to 40 words) directly inside the domain topic, as if they were the previous sentence spoken aloud in this conversation or document.
            2. FORBIDDEN phrases: NEVER write third-person narration such as "The user is", "User is", "This window", "The window", "The screen", "Active window", "Currently viewing", "Currently working", "shows a", or "displays a". No markdown, backticks, bullets, or UI/telemetry noise.
            3. `keyTerms`: JSON array of up to 16 exact-cased domain terms, acronyms, proper names, and technical identifiers from the content (ignore buttons, menus, tabs, timestamps, percentages, RAM/CPU/power metrics).
            4. `topicSummary`: Short 1-line label of the subject.
            Output ONLY valid JSON in this exact format:
            {"asrInitialContext": "...", "keyTerms": ["term1", "term2"], "topicSummary": "..."}
            """
        ),
        ContextSummarizerPromptVariant(
            id: "P2_app_agnostic_signal",
            label: "App-Agnostic Signal Filter",
            systemInstructions: """
            You extract speech-recognition priming context from raw, unfiltered window text of ANY macOS app (IDE, terminal, browser, Slack, email, PDF, spreadsheet, notes, or system UI).
            RULES:
            1. First mentally discard all UI chrome (menus, toolbars, tabs, sidebars, buttons like Reply/Forward/Quit/Inspect, unread badges, window controls) and volatile telemetry (timestamps, CPU/RAM %, GiB/MB, watts, latency timers, swap).
            2. Write `asrInitialContext` as 1 to 2 fluent, plain domain sentences (18 to 40 words) directly about the substance of the work, embedding exact terminology and identifiers. NEVER use meta-commentary ("The user is...", "This window...", "The screen shows...", "Currently viewing..."). No markdown or backticks.
            3. Put into `keyTerms` ONLY rare or hard-to-transcribe exact-cased domain tokens: acronyms, proper nouns, camelCase/snake_case symbols, short codes (like V1, V4, sLSE), and multi-word technical terms. Exclude generic everyday words (like progress, restart, closing, message, button, page). Max 16 items. If the window is mostly system telemetry with little real content, keep `keyTerms` minimal or empty.
            4. Put a concise 1-line subject into `topicSummary`.
            Output ONLY valid JSON in this exact format:
            {"asrInitialContext": "...", "keyTerms": ["term1", "term2"], "topicSummary": "..."}
            """
        ),
        ContextSummarizerPromptVariant(
            id: "P3_few_shot_multi_app",
            label: "Few-Shot Multi-App Filter",
            systemInstructions: """
            You extract speech-recognition priming context from raw, unfiltered window text of ANY macOS app.
            Discard UI chrome (menus, tabs, buttons, sidebars, unread badges) and telemetry (timestamps, %, GiB, W, ms, Swap, CPU).
            Write `asrInitialContext` as 1-2 plain domain sentences (18-40 words) directly inside the subject with ZERO meta-commentary (never "The user is", "This window", "The screen", "Currently viewing").
            Put ONLY rare/hard-to-transcribe exact-cased domain terms (acronyms, identifiers, proper nouns, short codes, technical compounds) into `keyTerms` (max 16). Exclude generic words.

            Example 1 (IDE/Terminal):
            Input: "File Edit View | tab: kernel.mm | 14:22:09 | 71% | 24.5 GiB | 0.4W | Checking Q4_G64 prefill inside encodePrefillTokenBNStep with RoPE and KV_HEADS."
            Output: {"asrInitialContext": "Checking Q4_G64 prefill inside encodePrefillTokenBNStep with RoPE and KV_HEADS layout.", "keyTerms": ["Q4_G64", "encodePrefillTokenBNStep", "RoPE", "KV_HEADS"], "topicSummary": "Metal kernel Q4_G64 prefill"}

            Example 2 (Email/Slack):
            Input: "Inbox Reply Forward | #ml-infra (3 unread) | 09:14 | Dr. Mueller asked about SOC2 Type II audit readiness and Okta SAML integration with pgvector before Q3 ARR review. Best, Team"
            Output: {"asrInitialContext": "Dr. Mueller reviewed SOC2 Type II audit readiness and Okta SAML integration with pgvector ahead of Q3 ARR planning.", "keyTerms": ["Dr. Mueller", "SOC2 Type II", "Okta SAML", "pgvector", "Q3 ARR"], "topicSummary": "Enterprise SOC2 and Okta SAML review"}

            Output ONLY valid JSON in this exact format:
            {"asrInitialContext": "...", "keyTerms": ["term1", "term2"], "topicSummary": "..."}
            """
        ),
        ContextSummarizerPromptVariant(
            id: "P4_whisper_acoustic_primed",
            label: "Whisper Acoustic-Primed",
            systemInstructions: """
            You generate a compact acoustic-priming prompt for Whisper's 62-token `<|startofprev|>` decoder window from any macOS application window.
            RULES:
            1. `asrInitialContext`: 1 to 2 tight, fluent English sentences (15 to 35 words max, well under 60 tokens) containing the exact spelled forms of the hardest acronyms, symbols, names, and technical phrases from the window. Do NOT write meta-commentary ("The user is", "This window", "The screen", "Currently viewing"). Do NOT include UI chrome, buttons, timestamps, or RAM/CPU/watt readouts. No markdown, quotes, or backticks.
            2. `keyTerms`: Up to 12 exact-cased terms ranked strictly by speech-recognition difficulty — prioritize short alphanumeric codes (V1, V4, FP8, H100), acronyms (sLSE, TMA, EBITDA, HPA), camelCase/snake_case symbols, proper names, and hyphenated/multi-word technical compounds. Never include generic words.
            3. `topicSummary`: Brief 1-line topic label.
            Output ONLY valid JSON in this exact format:
            {"asrInitialContext": "...", "keyTerms": ["term1", "term2"], "topicSummary": "..."}
            """
        ),
    ]
}

/// A realistic noisy macOS window snapshot used to test cross-app prompt generalization.
public struct MultiAppWindowEvalCase: Sendable, Equatable {
    public let id: String
    public let appCategory: String
    public let appName: String
    public let windowTitle: String
    public let rawWindowText: String
    public let targetDomainTerms: [String]
    public let forbiddenNoiseTerms: [String]

    public init(
        id: String,
        appCategory: String,
        appName: String,
        windowTitle: String,
        rawWindowText: String,
        targetDomainTerms: [String],
        forbiddenNoiseTerms: [String]
    ) {
        self.id = id
        self.appCategory = appCategory
        self.appName = appName
        self.windowTitle = windowTitle
        self.rawWindowText = rawWindowText
        self.targetDomainTerms = targetDomainTerms
        self.forbiddenNoiseTerms = forbiddenNoiseTerms
    }
}

/// A long (`> 8,000` char) multi-app window used to measure input context scaling and zone recall.
public struct ContextSizeScalingCase: Sendable, Equatable {
    public let id: String
    public let appName: String
    public let windowTitle: String
    public let fullRawWindowText: String
    public let earlyZoneTerms: [String]
    public let middleZoneTerms: [String]
    public let tailZoneTerms: [String]
    public let forbiddenNoiseTerms: [String]

    public init(
        id: String,
        appName: String,
        windowTitle: String,
        fullRawWindowText: String,
        earlyZoneTerms: [String],
        middleZoneTerms: [String],
        tailZoneTerms: [String],
        forbiddenNoiseTerms: [String]
    ) {
        self.id = id
        self.appName = appName
        self.windowTitle = windowTitle
        self.fullRawWindowText = fullRawWindowText
        self.earlyZoneTerms = earlyZoneTerms
        self.middleZoneTerms = middleZoneTerms
        self.tailZoneTerms = tailZoneTerms
        self.forbiddenNoiseTerms = forbiddenNoiseTerms
    }
}

/// Curated 10-app noisy window benchmark and 5-window long context-scaling benchmark.
public enum ContextSummarizerEvalDatasets {
    public static let multiAppCases: [MultiAppWindowEvalCase] = [
        MultiAppWindowEvalCase(
            id: "ide_metal_kernel",
            appCategory: "IDE",
            appName: "Xcode",
            windowTitle: "qwen3_metal_single_encoder.mm — skydive",
            rawWindowText: """
            File Edit View Navigate Editor Product Debug Window Help
            Tabs: App.swift | qwen3_metal_single_encoder.mm* | Package.swift | Ln 2412 Col 18 | UTF-8 | LF
            14:22:09 | Build Succeeded | Unified RAM 24.5 GiB | CPU 12.3% | GPU 0.4W
            // Phase 1 of batched causal prefill attention: QK-Norm + RoPE + KV-cache store
            void encodePrefillTokenBNStep(id<MTLCommandBuffer> cb, uint32_t basePos, uint32_t B) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                // Batched Q4_G64 GEMM reads quantized weights once per chunk of 16 tokens.
                // Layout: ((layer_idx * KV_HEADS + kh) * MAX_SEQ + pos) * HEAD_DIM
                [enc setComputePipelineState:psoEmbedBN];
            }
            Problems (0) | Output | Debug Console | Terminal
            """,
            targetDomainTerms: ["encodePrefillTokenBNStep", "MTLComputeCommandEncoder", "Q4_G64", "KV_HEADS", "RoPE"],
            forbiddenNoiseTerms: ["Unified RAM", "24.5 GiB", "14:22:09", "Build Succeeded", "Debug Console"]
        ),
        MultiAppWindowEvalCase(
            id: "terminal_macq_gpu",
            appCategory: "Terminal",
            appName: "Terminal",
            windowTitle: "macq status — zsh — 142×38",
            rawWindowText: """
            fabian@MacBook-Pro skydive % macq status
            [13:18:42] macq queue | RAM 68.4% | 24.5 GiB | 0.2W | Swap 0 B | 145ms
            Active job: kaktus (SSH GPU) -> socratic-DAG evaluation sweep
            Notes:
            - Compare Top-16 afterstate reranker against recurrent bank-state baseline.
            - Virtual register nodes V1 and V4 communicate through the shared bank node.
            - Bank node tracks live register count via sum aggregation without normalization.
            [13:18:49] progress 14/20 | GPU 91.2% | 4.8W
            """,
            targetDomainTerms: ["kaktus", "socratic-DAG", "afterstate reranker", "sum aggregation", "V1", "V4"],
            forbiddenNoiseTerms: ["68.4%", "24.5 GiB", "0.2W", "13:18:42", "Swap 0 B"]
        ),
        MultiAppWindowEvalCase(
            id: "agent_chat_slse",
            appCategory: "Agent Chat",
            appName: "Antigravity",
            windowTitle: "Problem Definition and Gradient Stability",
            rawWindowText: """
            Sidebar: New Chat | History | Settings | Model: Gemini 2.5 Pro | Usage 14% | 11:03:20
            Assistant: On fix 2 we switch from raw logits to sLSE (signed LogSumExp) on the sum-log-scale to stabilize gradients during backpropagation.
            User question 1: Does adding more attention heads resolve the routing bottleneck, or should we inspect whether the model genuinely learns latencies when the latency region is masked?
            Copy | Regenerate | Thumbs Up | Thumbs Down | Send
            """,
            targetDomainTerms: ["sLSE", "fix 2", "sum-log-scale", "attention heads", "latency region"],
            forbiddenNoiseTerms: ["Usage 14%", "11:03:20", "Regenerate", "Thumbs Up", "Sidebar"]
        ),
        MultiAppWindowEvalCase(
            id: "browser_github_pr",
            appCategory: "Browser",
            appName: "Chrome",
            windowTitle: "PR #142: Plausibility-gated trie biasing — GitHub",
            rawWindowText: """
            Tabs: GitHub | Hacker News | Docs | <- -> Reload | github.com/org/skydive/pull/142 | Bookmark
            Conversation | Commits (4) | Checks (12/12) | Files changed (3) | Approve | Merge pull request
            diff --git a/WhisperCoreMLANEBackend.swift b/WhisperCoreMLANEBackend.swift
            Uses MLState minimal-copy KV cache clones alongside WhisperHotwordBiasTrie during greedy decoding.
            When startofprev prose triggers a prompt echo, re-decode context-free reusing encoder crossK/crossV.
            Gate logits with plausibilityMargin so unrelated silence clips never emit biased hotwords.
            14:05 | CI 100% | 842ms
            """,
            targetDomainTerms: ["MLState", "WhisperHotwordBiasTrie", "startofprev", "plausibilityMargin"],
            forbiddenNoiseTerms: ["Bookmark", "Merge pull request", "Hacker News", "Reload", "14:05"]
        ),
        MultiAppWindowEvalCase(
            id: "slack_ml_infra",
            appCategory: "Slack",
            appName: "Slack",
            windowTitle: "#ml-infra — Workspace",
            rawWindowText: """
            Channels: #general | #ml-infra (3 unread) | #random | Threads | DMs | Search Slack
            @alex 09:42: Colab T4 pool hit idle timeout; scheduling overflow jobs onto A100 workers.
            @maya 09:44: Make sure remote workers write conflict-free shard paths via remote_shard_path before mergeback runs.
            @alex 09:46: Confirmed — the local merger holds an flock lock and atomically compacts every shard into the main dataset.
            Add reaction | Reply in thread | Share | 2 replies | Online
            """,
            targetDomainTerms: ["Colab T4", "A100", "mergeback", "remote_shard_path", "flock"],
            forbiddenNoiseTerms: ["3 unread", "Search Slack", "Add reaction", "Reply in thread", "09:42"]
        ),
        MultiAppWindowEvalCase(
            id: "mail_enterprise_deal",
            appCategory: "Email",
            appName: "Mail",
            windowTitle: "Re: Enterprise Pilot Security Review — Inbox",
            rawWindowText: """
            Inbox (14) | Sent | Drafts | Trash | Reply | Reply All | Forward | Archive | Delete
            From: Dr. Mueller <mueller@example-corp.de> | Date: Today at 10:15
            Hi team,
            Before we finalize Q3 ARR sign-off, InfoSec needs confirmation on three items:
            1. Current SOC2 Type II audit report covering our EU cluster.
            2. Okta SAML SSO provisioning with role-based access groups.
            3. Encryption at rest and index isolation for tenant embeddings stored in pgvector.
            Best regards, Dr. Mueller
            Sent from my Mac | Confidentiality Notice | Unsubscribe
            """,
            targetDomainTerms: ["SOC2 Type II", "Okta SAML", "pgvector", "Q3 ARR", "Dr. Mueller"],
            forbiddenNoiseTerms: ["Reply All", "Archive", "Unsubscribe", "Confidentiality Notice", "10:15"]
        ),
        MultiAppWindowEvalCase(
            id: "pdf_arxiv_paper",
            appCategory: "PDF Paper",
            appName: "Preview",
            windowTitle: "FlashAttention-3_arXiv.pdf — Page 4 of 18",
            rawWindowText: """
            Preview | File Edit View Go Tools Window | Page 4 of 18 | Zoom 125% | Rotate | Markup | Share
            3.2 Asynchronous Overlapping on Hopper H100
            FlashAttention-3 overlaps GEMM and softmax computation across warps using warp-group MMA instructions (WGMMA) and asynchronous Tensor Memory Accelerator (TMA) global-to-shared copies.
            To further boost throughput without degrading accuracy, the forward pass supports FP8 E4M3 quantization with block-wise scaling and incoherent processing before quantization.
            Thumbnail Sidebar | Highlights | Bookmarks | 12:30
            """,
            targetDomainTerms: ["FlashAttention-3", "FP8 E4M3", "warp-group MMA", "TMA", "Hopper H100"],
            forbiddenNoiseTerms: ["Page 4 of 18", "Zoom 125%", "Thumbnail Sidebar", "Markup", "Rotate"]
        ),
        MultiAppWindowEvalCase(
            id: "spreadsheet_saas_metrics",
            appCategory: "Spreadsheet",
            appName: "Numbers",
            windowTitle: "FY26_Board_Model.numbers — Sheet: Unit Economics",
            rawWindowText: """
            Format | Organize | Table | Chart | Text | Shape | Comment | Collaborate | Export CSV
            fx =SUM(B4:M4)/COUNTA(B4:M4) | Cell D12 | Sheet 1 of 4 | Zoom 100%
            Cohort Summary — Enterprise SaaS cohorts (Q1-Q4):
            Adjusted EBITDA margin improved to 18.4% as sales efficiency pushed CAC payback down from 19 months to 11.5 months.
            LTV/CAC expanded to 4.6x while trailing twelve-month Net Dollar Retention held steady at 128%.
            Ready | Sheet1 | Unit Economics | Sensitivity
            """,
            targetDomainTerms: ["EBITDA", "CAC payback", "LTV/CAC", "Net Dollar Retention", "SaaS cohorts"],
            forbiddenNoiseTerms: ["Export CSV", "Collaborate", "Cell D12", "Zoom 100%", "COUNTA"]
        ),
        MultiAppWindowEvalCase(
            id: "notes_infra_meeting",
            appCategory: "Notes",
            appName: "Notes",
            windowTitle: "Platform Reliability Sync — iCloud",
            rawWindowText: """
            Folders | All iCloud (42) | Work | Personal | Bold Italic Underline Checklist | Share | Lock
            Platform Reliability Sync — Action Items:
            - Tune Kubernetes HPA target utilization and max replicas before the Friday traffic spike.
            - Investigate gRPC Envoy proxy retry budgets causing duplicate writes during regional failover.
            - Export distributed traces through OpenTelemetry collector to isolate the p99 tail latency jump.
            - Gate the payment gateway upgrade behind a 5% canary rollout with automated rollback.
            Last edited 14:11 | Pin Note | Delete
            """,
            targetDomainTerms: ["Kubernetes HPA", "gRPC Envoy", "OpenTelemetry", "p99 tail latency", "canary rollout"],
            forbiddenNoiseTerms: ["All iCloud", "Underline Checklist", "Pin Note", "14:11", "Folders"]
        ),
        MultiAppWindowEvalCase(
            id: "noise_activity_monitor",
            appCategory: "System Noise",
            appName: "Activity Monitor",
            windowTitle: "Activity Monitor — All Processes",
            rawWindowText: """
            CPU | Memory | Energy | Disk | Network | Inspect | Quit | Force Quit | Search
            14:51:03 | Unified RAM 31.2 GiB | Physical Memory 32.0 GiB | Swap 0 B | App Memory 18.4 GiB
            CPU 14.2% User | 6.1% System | 79.7% Idle | GPU 0.3W | ANE 0.0W | Thread count 3,842
            WindowServer 11.4% 812 MB | kernel_task 3.2% 1.1 GiB | mds_stores 0.8% 245 MB | 12ms
            Quit | Inspect | Sample Process | Spindump
            """,
            targetDomainTerms: [],
            forbiddenNoiseTerms: ["Unified RAM", "31.2 GiB", "CPU 14.2%", "GPU 0.3W", "Swap 0 B", "Quit", "Inspect"]
        ),
    ]

    public static let contextSizeScalingCases: [ContextSizeScalingCase] = [
        buildScalingCase(
            id: "scale_ide_metal",
            appName: "Xcode",
            windowTitle: "qwen3_metal_single_encoder.mm",
            header: "File Edit View Navigate Product Debug Window Help | Tabs: engine.mm | shaders.metal | build.sh\n// Header telemetry 14:00:12 | RAM 24.5 GiB | CPU 11% | GPU 0.4W | Build Succeeded\n",
            earlyBlock: """
            // Early architecture setup: initialize rotary embedding inverse frequencies for RoPEThetaOneMillion
            // and allocate fused BF16 embedding table with CrossLayerResidualBridge shared across decoder layers.
            // Configure SplitKVScratchAllocator ring buffer alignment at 256-byte boundaries for Metal 3 heaps.
            """,
            fillerParagraph: "    // Pipeline barrier synchronization check across command encoder dispatches.\n    // Verify threadgroup memory occupancy, register pressure, and SIMD-group reduction stride.\n    // Log line: Unified RAM 24.5 GiB | CPU 14.2% | GPU 0.4W | 14:02:11 | 12ms | Build Succeeded.\n",
            middleBlock: """
            // Middle kernel path: invoke WarpGroupQuantizedMatvec using Group64AffineScales on packed Q4 weights.
            // Fuse SwiGLUGatedActivation directly inside the FFN epilogue to avoid round-tripping intermediate activations to DRAM.
            """,
            tailBlock: """
            // Active cursor location: tune AsyncCommandBufferPipeline depth inside SpeculativeVerifyB2Kernel.
            // Measure exact-greedy match rate and TailLatencyBudgetMs before committing the Metal shader update.
            """,
            earlyTerms: ["RoPEThetaOneMillion", "CrossLayerResidualBridge", "SplitKVScratchAllocator"],
            middleTerms: ["WarpGroupQuantizedMatvec", "Group64AffineScales", "SwiGLUGatedActivation"],
            tailTerms: ["AsyncCommandBufferPipeline", "SpeculativeVerifyB2Kernel", "TailLatencyBudgetMs"],
            forbiddenNoise: ["Unified RAM", "24.5 GiB", "Build Succeeded", "14:02:11", "GPU 0.4W"]
        ),
        buildScalingCase(
            id: "scale_terminal_training",
            appName: "Terminal",
            windowTitle: "train_socratic_dag.py — zsh",
            header: "Terminal Shell Edit View Window Help | 10:12:00 | macq status | RAM 62.1% | 19.8 GiB | 1.2W\n",
            earlyBlock: """
            [08:14:02] Stage 0 dataset ingestion complete: parsed SyntheticDAGCorpusV3 with CurriculumEdgeSampler.
            [08:14:15] Initialized optimizer AdamW8BitPaged with cosine decay and GradientClipNormSchedule.
            """,
            fillerParagraph: "[09:15:33] epoch=4 step=1200 loss=0.412 lr=1.2e-4 | RAM 68.4% | 24.5 GiB | 0.8W | 145ms | Swap 0 B\n[09:15:41] heartbeat ok from worker pool; checkpoint checksum verified across shard mirrors.\n",
            middleBlock: """
            [10:22:09] Mid-run ablation switched pooling operator to SignedLogSumExpPool with BankNodeResidualNorm.
            [10:22:18] Teacher distillation enabled via LogitTemperatureAnnealer against frozen reference checkpoint.
            """,
            tailBlock: """
            [11:48:55] Current cursor: final eval triggered on HeldOutCriticalPathSuite using AfterstateBeamReranker.
            [11:49:02] Saving champion checkpoint metadata into ExperimentLedgerManifest before closing worker.
            """,
            earlyTerms: ["SyntheticDAGCorpusV3", "CurriculumEdgeSampler", "AdamW8BitPaged"],
            middleTerms: ["SignedLogSumExpPool", "BankNodeResidualNorm", "LogitTemperatureAnnealer"],
            tailTerms: ["HeldOutCriticalPathSuite", "AfterstateBeamReranker", "ExperimentLedgerManifest"],
            forbiddenNoise: ["RAM 68.4%", "24.5 GiB", "Swap 0 B", "145ms", "0.8W"]
        ),
        buildScalingCase(
            id: "scale_slack_pr_review",
            appName: "Slack",
            windowTitle: "#voice-engine-reviews",
            header: "Slack | Channels: #general | #voice-engine-reviews (5 unread) | Search Slack | Add reaction | Reply in thread\n",
            earlyBlock: """
            @elena 08:05: Earlier design doc proposed DualPassPhonemeRescorer paired with LexiconBoostAutomaton
            for handling domain acronyms during streaming VoiceActivitySegmentation on Apple Silicon.
            """,
            fillerParagraph: "@bot 09:30: CI update | 5 unread | Reply in thread | Add reaction | Online | 12:14:02 | 312ms | CPU 9.4%\n@team 09:31: Acknowledged the build notification and moving review items down the queue.\n",
            middleBlock: """
            @marcus 11:10: In the PR review, we verified PromptEchoSuppressionGate catches verbatim leaks
            and triggers EncoderKVReuseRedecode without re-running the mel spectrogram front-end.
            """,
            tailBlock: """
            @priya 14:40: Latest message before merge: confirm HotwordTriePlausibilityMargin defaults and
            verify FocusEpochIsolationGuard clears active terms immediately after WindowSwitchTransition.
            """,
            earlyTerms: ["DualPassPhonemeRescorer", "LexiconBoostAutomaton", "VoiceActivitySegmentation"],
            middleTerms: ["PromptEchoSuppressionGate", "EncoderKVReuseRedecode"],
            tailTerms: ["HotwordTriePlausibilityMargin", "FocusEpochIsolationGuard", "WindowSwitchTransition"],
            forbiddenNoise: ["5 unread", "Add reaction", "Reply in thread", "Search Slack", "CPU 9.4%"]
        ),
        buildScalingCase(
            id: "scale_arxiv_paper",
            appName: "Preview",
            windowTitle: "LongContext_Attention_2026.pdf — Page 7 of 22",
            header: "Preview | File Edit View Go Tools | Page 7 of 22 | Zoom 115% | Rotate | Markup | Thumbnail Sidebar\n",
            earlyBlock: """
            Section 2 Background: Classical QuadraticSoftmaxBottleneck limits sequence scaling beyond short windows.
            Prior remedies such as DilatedSlidingWindowKernel and LandmarkTokenCompression discard fine-grained entity references.
            """,
            fillerParagraph: "Page 7 of 22 | Zoom 115% | Thumbnail Sidebar | Highlight | Experimental table row shows steady convergence across standard perplexity benchmarks and ablations.\n",
            middleBlock: """
            Section 4 Method: We introduce HierarchicalBlockSparseAttention combining CoarseRouterCentroidIndex
            with ExactLocalWindowRefinement so distant identifiers remain addressable at sub-linear memory cost.
            """,
            tailBlock: """
            Section 6 Current Paragraph: Empirical ablations confirm PerLayerKVCacheQuantization in FP4MicroscalingFormat
            preserves needle-in-a-haystack recall while halving HBM bandwidth saturation during decoding.
            """,
            earlyTerms: ["QuadraticSoftmaxBottleneck", "DilatedSlidingWindowKernel", "LandmarkTokenCompression"],
            middleTerms: ["HierarchicalBlockSparseAttention", "CoarseRouterCentroidIndex", "ExactLocalWindowRefinement"],
            tailTerms: ["PerLayerKVCacheQuantization", "FP4MicroscalingFormat"],
            forbiddenNoise: ["Page 7 of 22", "Zoom 115%", "Thumbnail Sidebar", "Markup", "Rotate"]
        ),
        buildScalingCase(
            id: "scale_email_thread",
            appName: "Mail",
            windowTitle: "Re: Architecture Sign-Off — Q4 Platform Migration",
            header: "Mail | Inbox (19) | Sent | Drafts | Reply | Reply All | Forward | Archive | Unsubscribe\n",
            earlyBlock: """
            From: Henrik Lindqvist | Subject: Phase 1 kickoff notes
            Earlier this week we completed the schema freeze for MultiTenantBillingLedger and aligned
            DataResidencyPolicyEngine with FrankfurtRegionCompliance requirements for European accounts.
            """,
            fillerParagraph: "Reply | Reply All | Forward | Archive | Unsubscribe | Confidentiality Notice | 13:04 | Standard status acknowledgement: stakeholders confirmed timeline alignment for the upcoming milestone.\n",
            middleBlock: """
            From: Sofia Alvarez | Subject: Identity and ingestion updates
            Security engineering approved ZeroTrustServiceMeshAuth alongside IdempotentWebhookIngestor
            to eliminate duplicate invoice retries during transient gateway brownouts.
            """,
            tailBlock: """
            From: Dr. Katrin Weber | Latest reply:
            Final sign-off depends on BlueGreenDatabaseCutover passing ShadowTrafficParityCheck before
            we promote EnvoyRateLimiterV4 to production traffic next Tuesday.
            """,
            earlyTerms: ["MultiTenantBillingLedger", "DataResidencyPolicyEngine", "FrankfurtRegionCompliance"],
            middleTerms: ["ZeroTrustServiceMeshAuth", "IdempotentWebhookIngestor"],
            tailTerms: ["BlueGreenDatabaseCutover", "ShadowTrafficParityCheck", "EnvoyRateLimiterV4"],
            forbiddenNoise: ["Reply All", "Archive", "Unsubscribe", "Confidentiality Notice", "Inbox (19)"]
        ),
    ]

    private static func buildScalingCase(
        id: String,
        appName: String,
        windowTitle: String,
        header: String,
        earlyBlock: String,
        fillerParagraph: String,
        middleBlock: String,
        tailBlock: String,
        earlyTerms: [String],
        middleTerms: [String],
        tailTerms: [String],
        forbiddenNoise: [String]
    ) -> ContextSizeScalingCase {
        let filler1Target = 4_500
        var filler1 = ""
        while filler1.count < filler1Target {
            filler1.append(fillerParagraph)
        }
        let filler2Target = 2_800
        var filler2 = ""
        while filler2.count < filler2Target {
            filler2.append(fillerParagraph)
        }
        let full = [
            header.trimmingCharacters(in: .newlines),
            earlyBlock.trimmingCharacters(in: .newlines),
            filler1.trimmingCharacters(in: .newlines),
            middleBlock.trimmingCharacters(in: .newlines),
            filler2.trimmingCharacters(in: .newlines),
            tailBlock.trimmingCharacters(in: .newlines),
        ].joined(separator: "\n")

        return ContextSizeScalingCase(
            id: id,
            appName: appName,
            windowTitle: windowTitle,
            fullRawWindowText: full,
            earlyZoneTerms: earlyTerms,
            middleZoneTerms: middleTerms,
            tailZoneTerms: tailTerms,
            forbiddenNoiseTerms: forbiddenNoise
        )
    }
}

/// Pure, deterministic metrics helpers for `WindowContextSummarizer` prompt and context-size evaluations.
public enum ContextSummarizerEvalMetrics {
    public static let metaCommentaryPatterns: [String] = [
        "the user is",
        "user is ",
        "this window",
        "the window ",
        "the screen",
        "active window",
        "currently viewing",
        "currently working",
        "shows a ",
        "displays a ",
    ]

    /// Clips raw window text to its cursor-nearest trailing `maxChars` characters.
    public static func clipWindowText(_ rawText: String, maxChars: Int) -> String {
        guard maxChars > 0 else { return "" }
        let trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        if trimmed.count <= maxChars {
            return trimmed
        }
        return String(trimmed.suffix(maxChars)).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Returns true if `asrInitialContext` leaks third-person meta-narration about the window/user.
    public static func hasMetaCommentary(_ asrInitialContext: String) -> Bool {
        let lower = asrInitialContext
            .lowercased()
            .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !lower.isEmpty else { return false }
        return metaCommentaryPatterns.contains(where: { lower.contains($0) })
    }

    /// Evaluates exact domain term recall across both `asrInitialContext` and `keyTerms`.
    public static func domainTermRecall(
        summary: WindowContextSummaryOutput,
        targetTerms: [String]
    ) -> (matched: Int, total: Int, rate: Double) {
        let combined = ([summary.asrInitialContext] + summary.keyTerms)
            .joined(separator: " ")
        return EvalMetricsMath.termRecall(predicted: combined, targetTerms: targetTerms)
    }

    /// Counts forbidden UI chrome / telemetry tokens leaked into `asrInitialContext` or `keyTerms`.
    public static func noiseLeakCount(
        summary: WindowContextSummaryOutput,
        forbiddenTerms: [String]
    ) -> (leaked: [String], total: Int, rate: Double) {
        let cleanForbidden = forbiddenTerms
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !cleanForbidden.isEmpty else {
            return (leaked: [], total: 0, rate: 0.0)
        }
        let combinedRaw = ([summary.asrInitialContext] + summary.keyTerms)
            .joined(separator: " ")
            .lowercased()
        let normalizedTokens = EvalMetricsMath.tokenize(combinedRaw)
        let normHaystack = " " + normalizedTokens.joined(separator: " ") + " "

        var leaked: [String] = []
        for term in cleanForbidden {
            let lowerTerm = term.lowercased()
            let termTokens = EvalMetricsMath.tokenize(lowerTerm)
            let tokenMatch = !termTokens.isEmpty && normHaystack.contains(" " + termTokens.joined(separator: " ") + " ")
            let literalMatch = (lowerTerm.contains(":") || lowerTerm.contains("%") || lowerTerm.contains("."))
                && combinedRaw.contains(lowerTerm)
            if tokenMatch || literalMatch {
                leaked.append(term)
            }
        }
        return (
            leaked: leaked,
            total: cleanForbidden.count,
            rate: Double(leaked.count) / Double(cleanForbidden.count)
        )
    }
}
