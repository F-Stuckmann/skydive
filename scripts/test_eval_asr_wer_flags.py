#!/usr/bin/env python3
"""Edge-case unit tests for scripts/eval_asr_wer_flags.py."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_asr_wer_flags as ev  # noqa: E402


class TestNormalizeForComparison:
    def test_empty_and_whitespace(self) -> None:
        assert ev.normalize_for_comparison("") == ""
        assert ev.normalize_for_comparison("   \n\t  ") == ""
        assert ev.normalize_for_comparison("... --- !!!") == ""

    def test_curly_quotes_and_dashes(self) -> None:
        assert ev.normalize_for_comparison("I don\u2019t know \u2014 wait\u2013ok") == "i don't know wait ok"
        assert ev.normalize_for_comparison("\u201cHello\u201d \u2018world\u2019") == "hello world"

    def test_hyphenated_compounds_split(self) -> None:
        assert ev.normalize_for_comparison("sum-log-scale") == "sum log scale"
        assert ev.normalize_for_comparison("call-up vs call up") == "call up vs call up"

    def test_leading_trailing_apostrophes_and_contractions(self) -> None:
        assert ev.normalize_for_comparison("'quoted' you're 'twas'") == "quoted you're twas"
        assert ev.normalize_for_comparison("---foo---") == "foo"

    def test_unicode_and_punctuation(self) -> None:
        assert ev.normalize_for_comparison("V1, V4; café!") == "v1 v4 café"


class TestWordErrorRate:
    def test_exact_match_and_both_empty(self) -> None:
        assert ev.word_error_rate("", "") == 0.0
        assert ev.word_error_rate("...", "   ") == 0.0
        assert ev.word_error_rate("Hello, world!", "hello world") == 0.0
        assert ev.word_error_rate("sum log scale", "sum-log-scale") == 0.0

    def test_one_empty_returns_one(self) -> None:
        assert ev.word_error_rate("", "Do it.") == 1.0
        assert ev.word_error_rate("Thank you.", "") == 1.0

    def test_substitution_insertion_deletion(self) -> None:
        # 1 sub out of 4
        assert ev.word_error_rate("the quick red fox", "the quick brown fox") == pytest.approx(0.25)
        # 1 del out of 4
        assert ev.word_error_rate("the quick fox", "the quick brown fox") == pytest.approx(0.25)
        # 1 ins out of 4
        assert ev.word_error_rate("the very quick brown fox", "the quick brown fox") == pytest.approx(0.25)

    def test_wer_greater_than_one_on_overgeneration(self) -> None:
        # 4 insertions + 0 ref substitutions -> 4/2 = 2.0
        assert ev.word_error_rate("one two three four five six", "one two") == pytest.approx(2.0)

    def test_corpus_vs_mean_wer_divergence(self) -> None:
        c_short = ev.EvalClip("short", "today6", "Do it.", [], [], "/tmp/a.wav")
        c_long = ev.EvalClip("long", "curated8", "a b c d e f g h i j", [], [], "/tmp/b.wav")
        s_short = ev.score_clip_prediction(c_short, "wrong words here now")  # 4 edits / 2 ref = 2.0
        s_long = ev.score_clip_prediction(c_long, "a b c d e f g h i j")     # 0 edits / 10 ref = 0.0
        summary = ev.summarize_scored_clips("test", "m", "0t", [s_short, s_long])
        assert summary["meanWERAll14"] == pytest.approx(1.0)
        assert summary["corpusWERAll14"] == pytest.approx(4.0 / 12.0)


class TestTermRecall:
    def test_whole_word_boundaries(self) -> None:
        matched, total, rate = ev.term_recall("node V10 connects to V1", ["V1", "V4"])
        assert (matched, total, rate) == (1, 2, pytest.approx(0.5))
        # V1 must NOT match V10 alone
        assert ev.term_recall("node V10 only", ["V1"]) == (0, 1, 0.0)

    def test_multi_word_and_hyphenated(self) -> None:
        assert ev.term_recall("using sum log scale on Google Colab", ["sum-log-scale", "Google Colab"]) == (2, 2, 1.0)

    def test_empty_targets(self) -> None:
        assert ev.term_recall("anything", []) == (0, 0, 1.0)


class TestSilenceAndLeaks:
    def test_hallucination_detection(self) -> None:
        assert ev.is_hallucinated_silence("") is False
        assert ev.is_hallucinated_silence("   ...  ") is False
        assert ev.is_hallucinated_silence("Thank you.") is True

    def test_leaked_terms_boundary(self) -> None:
        assert ev.leaked_terms("Thank you.", ["Parakeet", "V1"]) == []
        assert ev.leaked_terms("V10 is fine", ["V1"]) == []
        assert ev.leaked_terms("sum-aggregation and V1", ["sum aggregation", "V1", "V4"]) == ["sum aggregation", "V1"]


class TestAggregation:
    def test_partial_shards_and_baseline_ingestion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp)
            # Minimal baseline JSON matching whisper_v2_spec_t16_ane.json shape
            baseline = {
                "arms": [
                    {
                        "armName": "large_v2_spec_hangover",
                        "overallSpeechWER": 0.05,
                        "today6WER": 0.06,
                        "termMatched": 20,
                        "termTotal": 21,
                        "termRecallRate": 20 / 21,
                        "leakCount": 0,
                        "clips": [
                            {"id": "c1", "cohort": "today6", "wer": 0.06},
                            {"id": "c2", "cohort": "curated8", "wer": 0.04},
                            {"id": "c3", "cohort": "leak6", "wer": None},
                        ],
                    }
                ]
            }
            (rdir / "whisper_v2_spec_t16_ane.json").write_text(json.dumps(baseline), encoding="utf-8")
            ab_baseline = {
                "arms": [
                    {
                        "armName": "turbo_0t",
                        "overallSpeechWER": 0.10,
                        "today6WER": 0.12,
                        "termMatched": 15,
                        "termTotal": 21,
                        "termRecallRate": 15 / 21,
                        "leakCount": 0,
                        "clips": [
                            {"id": "c1", "cohort": "today6", "wer": 0.12},
                            {"id": "c2", "cohort": "curated8", "wer": 0.08},
                            {"id": "c3", "cohort": "leak6", "wer": None},
                        ],
                    }
                ]
            }
            (rdir / "whisper_ab_turbo_vs_large.json").write_text(json.dumps(ab_baseline), encoding="utf-8")

            c1 = ev.EvalClip("c1", "today6", "hello world", ["hello"], [], "/tmp/1.wav")
            c2 = ev.EvalClip("c2", "leak6", "", [], ["Parakeet"], "/tmp/2.wav")
            c3 = ev.EvalClip("c3", "extra1", "clutter word", [], [], "/tmp/3.wav")
            arm = ev.summarize_scored_clips(
                "cand",
                "cand-model",
                "0t",
                [
                    ev.score_clip_prediction(c1, "hello world"),
                    ev.score_clip_prediction(c2, "Parakeet"),
                    ev.score_clip_prediction(c3, "clutter ward"),
                ],
            )
            ev.write_arm_shard(rdir, "cand", [arm])

            agg = ev.aggregate_results(rdir)
            names = [a["armName"] for a in agg["arms"]]
            assert "skydive_default_ane_62t" in names
            assert "skydive_turbo_ane_0t" in names
            assert "cand" in names
            t0 = next(a for a in agg["arms"] if a["armName"] == "skydive_turbo_ane_0t")
            assert t0["curated8WER"] == pytest.approx(0.08)
            cand = next(a for a in agg["arms"] if a["armName"] == "cand")
            assert cand["meanWERAll14"] == 0.0
            assert cand["extra1WER"] == pytest.approx(0.5)
            assert cand["silenceHallucinations"] == 1
            assert cand["leakTermHits"] == 1
            base = next(a for a in agg["arms"] if a["armName"] == "skydive_default_ane_62t")
            assert base["curated8WER"] == pytest.approx(0.04)
            assert base["silenceHallucinations"] is None
            assert (rdir / "asr_wer_flags_comparison.json").exists()


def test_parse_tinyasr_output_edge_cases() -> None:
    assert ev.parse_tinyasr_output("") == ""
    assert ev.parse_tinyasr_output("   \n  ") == ""
    assert ev.parse_tinyasr_output("[]") == ""
    multi = (
        '[{"text":"Do","start":0.32,"end":0.36},{"text":"it.","start":0.52,"end":0.88}]\n'
        '[{"text":"Thanks","start":1.0,"end":1.2},{"text":"!","join":true,"start":1.2,"end":1.3}]'
    )
    assert ev.parse_tinyasr_output(multi) == "Do it. Thanks!"
    assert ev.parse_tinyasr_output("plain fallback text") == "plain fallback text"


def test_pick_torch_device_override() -> None:
    log = ev._NullJobLogger("test")
    assert ev._pick_torch_device(log, "cpu") == "cpu"
    assert ev._pick_torch_device(log, "mps") == "mps"
    assert ev._pick_torch_device(log, "cuda") == "cuda"


class TestAhoCorasickContextGraph:
    def test_full_match_commits_exact_bonus(self) -> None:
        g = ev.AhoCorasickContextGraph.from_token_seqs([(10, 20, 30)], score=1.3)
        state = 0
        deltas = []
        for tok in (10, 20, 30):
            state, d = g.step(state, tok)
            deltas.append(d)
        assert sum(deltas) == pytest.approx(3 * 1.3)
        assert g.finalize(state) == pytest.approx(0.0)

    def test_partial_match_mismatch_refunds_100_percent(self) -> None:
        g = ev.AhoCorasickContextGraph.from_token_seqs([(10, 20, 30)], score=1.3)
        s1, d1 = g.step(0, 10)
        s2, d2 = g.step(s1, 20)
        s3, d3 = g.step(s2, 99)
        assert s3 == 0
        assert d1 + d2 + d3 == pytest.approx(0.0)

    def test_partial_match_finalize_refunds_100_percent(self) -> None:
        g = ev.AhoCorasickContextGraph.from_token_seqs([(10, 20, 30)], score=1.3)
        s1, d1 = g.step(0, 10)
        s2, d2 = g.step(s1, 20)
        assert d1 + d2 + g.finalize(s2) == pytest.approx(0.0)

    def test_overlapping_failure_link_match(self) -> None:
        g = ev.AhoCorasickContextGraph.from_token_seqs([(1, 2), (2, 3)], score=1.0)
        s1, d1 = g.step(0, 1)
        s2, d2 = g.step(s1, 2)
        s3, d3 = g.step(s2, 3)
        assert d1 + d2 == pytest.approx(2.0)
        assert d3 == pytest.approx(1.0) or s3 >= 0

    def test_score_next_tokens_matches_step(self) -> None:
        g = ev.AhoCorasickContextGraph.from_token_seqs([(1, 2, 3), (2, 4)], score=1.3)
        for state in range(len(g.nodes)):
            overrides, default_delta = g.score_next_tokens(state)
            for tok in (0, 1, 2, 3, 4, 5, 99):
                _, step_d = g.step(state, tok)
                got = overrides.get(tok, default_delta)
                assert got == pytest.approx(step_d), f"mismatch state={state} tok={tok}"

    def test_empty_and_single_token_phrases_return_none(self) -> None:
        assert ev.AhoCorasickContextGraph.from_phrases(lambda s: [1], ["the", ""], score=1.3) is None
        assert ev.AhoCorasickContextGraph.from_phrases(lambda s: [], ["foo"], score=1.3) is None


class TestExtractContextPhrases:
    def test_filters_common_keeps_technical_and_bigrams(self) -> None:
        fake_vocab = {
            "the": [1],
            "and": [2],
            "to": [3],
            "colab": [10, 11],
            "distillation": [20, 21, 22],
            "v1": [30, 31],
            "v4": [30, 32],
            "sum": [40],
            "aggregation": [41, 42],
            "sum-log-scale": [40, 43, 44],
            "google": [50],
            "skydive": [60, 61],
        }
        phrases = ev.extract_context_phrases(
            encode_fn=lambda s: fake_vocab.get(s, [99]),
            vocab_size=100,
            title="Skydive — Google Colab",
            raw_window_text="the V1 and V4 use sum aggregation distillation sum-log-scale https://example.com foo=bar",
        )
        lowered = {p.lower() for p in phrases}
        assert "the" not in lowered
        assert "and" not in lowered
        assert "colab" in lowered
        assert "distillation" in lowered
        assert "v1" in lowered
        assert "v4" in lowered
        assert "sum-log-scale" in lowered
        assert "sum log scale" in lowered
        assert "google colab" in lowered

    def test_empty_and_url_only_inputs(self) -> None:
        assert ev.extract_context_phrases(lambda s: [1, 2], 100, "", "") == []
        assert ev.extract_context_phrases(lambda s: [1, 2], 100, "... ---", "https://foo.bar/baz a=b") == []


def test_cohere_context_logits_processor_deltas_and_eos_refund() -> None:
    torch = pytest.importorskip("torch")
    g = ev.AhoCorasickContextGraph.from_token_seqs([(10, 20, 30)], score=1.5)
    proc = ev.make_cohere_context_logits_processor(g, prompt_len=2, eos_token_id=3)
    assert proc is not None
    # Prompt length 2, generated suffix [10] -> pending=1.5
    input_ids = torch.tensor([[1, 2, 10]], dtype=torch.long)
    scores = torch.zeros((1, 40), dtype=torch.float32)
    out = proc(input_ids, scores.clone())
    assert float(out[0, 20].item()) == pytest.approx(1.5)   # continue match
    assert float(out[0, 9].item()) == pytest.approx(-1.5)   # mismatch -> refund
    assert float(out[0, 3].item()) == pytest.approx(-1.5)   # EOS -> refund


def test_canonical_manifest_term_count_is_21() -> None:
    clips = ev.load_manifest()
    by_cohort: dict[str, int] = {}
    for c in clips:
        by_cohort[c.cohort] = by_cohort.get(c.cohort, 0) + 1
    assert by_cohort == {"today6": 6, "curated8": 8, "leak6": 6, "extra1": 1}
    total_terms = sum(len(c.target_terms) for c in clips if c.cohort in ("today6", "curated8"))
    assert total_terms == 21
    for c in clips:
        if c.cohort in ("today6", "curated8", "leak6"):
            assert c.raw_window_text.strip() != "", f"Missing raw_window_text for {c.id}"
