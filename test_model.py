import unittest

import numpy as np

from model import (
    PAD,
    Paragraph,
    Transcript,
    Word,
    envelope,
    refine_word_times,
    paragraphs_from_words,
    kept_text,
    render_kept,
    words_from_whisper_json,
)


def tok(text, s, e):
    return {"text": text, "offsets": {"from": s, "to": e}}


class ParseTests(unittest.TestCase):
    def test_subword_tokens_merge_and_specials_drop(self):
        j = {"transcription": [{"text": " Hello, world", "tokens": [
            tok("[_BEG_]", 0, 0),
            tok(" Hel", 0, 300),
            tok("lo", 300, 500),
            tok(",", 500, 520),
            tok(" world", 600, 900),
            tok("[_TT_100]", 900, 900),
        ]}]}
        ws = words_from_whisper_json(j)
        self.assertEqual([w.text for w in ws], ["Hello,", "world"])
        self.assertAlmostEqual(ws[0].start, 0.0)
        self.assertAlmostEqual(ws[0].end, 0.52)
        self.assertAlmostEqual(ws[1].start, 0.6)

    def test_segments_become_paragraph_breaks(self):
        j = {"transcription": [
            {"tokens": [tok(" One", 0, 100)]},
            {"tokens": [tok(" Two", 100, 200)]},
        ]}
        ws = words_from_whisper_json(j)
        self.assertEqual([w.seg for w in ws], [0, 1])

    def test_fallback_without_tokens_spreads_time(self):
        j = {"transcription": [{"text": " a b", "offsets": {"from": 0, "to": 1000}}]}
        ws = words_from_whisper_json(j)
        self.assertEqual([w.text for w in ws], ["a", "b"])
        self.assertAlmostEqual(ws[1].start, 0.5)
        self.assertAlmostEqual(ws[1].end, 1.0)

    def test_paragraphs_follow_whisper_segments(self):
        ws = [Word("a", 0.0, 0.2, 0), Word("b", 0.25, 0.4, 0), Word("c", 1.2, 1.4, 0), Word("d", 1.45, 1.5, 1)]
        self.assertEqual(paragraphs_from_words(ws), [Paragraph(0, 2), Paragraph(3, 3)])

    def test_long_segment_splits_at_longest_silence(self):
        # one segment, 60 words of 4 chars each -> ~300 chars, with a big silence after word 29
        ws = []
        for i in range(60):
            s = i * 0.3 + (2.0 if i >= 30 else 0.0)
            ws.append(Word("abcd", s, s + 0.25, 0))
        paras = paragraphs_from_words(ws)
        self.assertEqual(len(paras), 2)
        self.assertEqual(paras[0].last, 29)
        self.assertEqual(paras[1].first, 30)


class TranscriptTests(unittest.TestCase):
    def setUp(self):
        self.words = [
            Word("one", 1.0, 1.5),
            Word("two", 1.6, 2.0),
            Word("three", 2.0, 2.5),
            Word("four", 2.6, 3.0),
        ]

    def test_toggle_then_restore(self):
        t = Transcript(self.words)
        self.assertEqual(t.toggle({1}), {1})
        self.assertEqual(t.deleted, {1})
        self.assertEqual(t.toggle({1}), {1})  # all already deleted -> restore
        self.assertEqual(t.deleted, set())

    def test_undo_redo(self):
        t = Transcript(self.words)
        t.toggle({0})
        t.toggle({2})
        self.assertTrue(t.undo())
        self.assertEqual(t.deleted, {0})
        self.assertTrue(t.redo())
        self.assertEqual(t.deleted, {0, 2})
        t.toggle({3})
        self.assertFalse(t.can_redo)  # a new edit clears redo

    def test_drag_edge_moves_span_and_undoes(self):
        t = Transcript(self.words)
        t.toggle({1})
        self.assertIn(("L", 1), dict(t.handles()))
        t.set_edge(("L", 1), 1.2, duration=4.0)  # pull the left border earlier
        self.assertAlmostEqual(t.removed_spans()[0][0], 1.2)
        self.assertTrue(t.undo())
        self.assertAlmostEqual(t.removed_spans()[0][0], 1.57, places=2)

    def test_edge_clamped_and_cannot_cross_other_edge(self):
        t = Transcript(self.words)
        t.toggle({1})
        t.set_edge(("L", 1), 5.0, duration=4.0)  # dragged past the right edge
        a, b = t.removed_spans()[0]
        self.assertLess(a, b)
        t.set_edge(("R", 1), -3.0, duration=4.0)
        a, b = t.removed_spans()[0]
        self.assertGreaterEqual(b - a, 0.0)

    def test_edge_override_dropped_when_run_changes(self):
        t = Transcript(self.words)
        t.toggle({1})
        t.set_edge(("L", 1), 1.2, duration=4.0)
        t.toggle({0})  # run now starts at word 0
        self.assertNotIn(("L", 1), t.edges)

    def test_edges_persist(self):
        t = Transcript(self.words)
        t.toggle({1})
        t.set_edge(("R", 1), 2.2, duration=4.0)
        t2 = Transcript.from_dict(t.to_dict())
        self.assertAlmostEqual(t2.removed_spans()[0][1], 2.2)

    def test_removed_spans_pad_into_gaps_but_not_past_half(self):
        t = Transcript(self.words)
        t.toggle({0})
        a, b = t.removed_spans()[0]
        self.assertAlmostEqual(a, 1.0 - min(PAD, 0.5))  # gap before "one" is 1.0 s
        self.assertAlmostEqual(b, 1.5 + min(PAD, 0.05))  # gap after is 0.1 s, so half is 0.05

    def test_adjacent_deletions_merge(self):
        t = Transcript(self.words)
        t.toggle({0, 1})
        self.assertEqual(len(t.removed_spans()), 1)

    def test_kept_spans_are_complement(self):
        t = Transcript(self.words)
        t.toggle({1})
        spans = t.kept_spans(4.0)
        self.assertEqual(len(spans), 2)
        self.assertAlmostEqual(spans[0][0], 0.0)
        self.assertLess(spans[0][1], 1.6)
        self.assertAlmostEqual(spans[1][0], 2.0)  # "three" starts exactly where "two" ends
        self.assertAlmostEqual(spans[1][1], 4.0)

    def test_skip_target(self):
        t = Transcript(self.words)
        t.toggle({1})
        self.assertIsNone(t.skip_target(1.2))  # word "one" is kept
        spans = t.removed_spans()
        self.assertAlmostEqual(t.skip_target(1.7), spans[0][1])
        self.assertIsNone(t.skip_target(2.5))  # "three" is kept

    def test_lookups(self):
        t = Transcript(self.words)
        self.assertEqual(t.word_at(2.2), 2)   # "three" spans 2.0-2.5
        self.assertEqual(t.word_at(0.0), 0)
        self.assertEqual(t.word_covering(1.2), 0)
        self.assertEqual(t.word_covering(1.8), 1)
        self.assertEqual(t.word_covering(0.2), -1)
        self.assertEqual(t.words_in_range(1.55, 2.2), {1, 2})
        self.assertEqual(t.words_in_range(3.2, 4.0), set())

    def test_persistence_roundtrip(self):
        t = Transcript(self.words)
        t.toggle({0, 3})
        t2 = Transcript.from_dict(t.to_dict())
        self.assertEqual(t2.deleted, {0, 3})
        self.assertEqual([w.text for w in t2.words], ["one", "two", "three", "four"])


class RefineTests(unittest.TestCase):
    def test_boundaries_snap_to_speech_edges(self):
        sr = 16000
        x = np.zeros(4 * sr, dtype=np.float32)
        rng = np.random.default_rng(0)
        bursts = [(1.0, 1.5), (2.0, 2.4)]          # true speech
        for a, b in bursts:
            i0, i1 = int(a * sr), int(b * sr)
            x[i0:i1] = 0.3 * rng.standard_normal(i1 - i0)
        x += 0.0005 * rng.standard_normal(len(x)).astype(np.float32)   # quiet room tone
        # whisper timings off by +80 ms and -60 ms
        words = [Word("one", 1.08, 1.56, 0), Word("two", 1.94, 2.46, 0)]
        out = refine_word_times(words, x, sr)
        self.assertAlmostEqual(out[0].start, 1.0, delta=0.02)
        self.assertAlmostEqual(out[0].end, 1.5, delta=0.02)
        self.assertAlmostEqual(out[1].start, 2.0, delta=0.02)
        self.assertAlmostEqual(out[1].end, 2.4, delta=0.02)

    def test_no_contrast_keeps_original(self):
        x = np.full(16000, 0.1, dtype=np.float32)
        words = [Word("a", 0.2, 0.4, 0)]
        self.assertEqual(refine_word_times(words, x, 16000), words)

    def test_skip_tolerance_at_cut_end(self):
        t = Transcript([Word("a", 0.0, 1.0), Word("b", 1.0, 2.0), Word("c", 2.0, 3.0)])
        t.toggle({1})
        end = t.removed_spans()[0][1]
        self.assertIsNone(t.skip_target(end - 0.005))  # already at the edge, don't seek again
        self.assertIsNotNone(t.skip_target(end - 0.05))


class RenderTests(unittest.TestCase):
    def test_render_kept_length_matches_spans(self):
        sr = 1000
        samples = np.ones(3 * sr, dtype=np.float32)
        spans = [(0.0, 1.0), (2.0, 3.0)]
        out = render_kept(samples, sr, spans)
        self.assertEqual(len(out), 2000)

    def test_render_kept_empty(self):
        out = render_kept(np.ones(100, dtype=np.float32), 100, [])
        self.assertEqual(out.size, 0)

    def test_kept_text_skips_deleted_and_empty_paragraphs(self):
        words = [Word("a", 0, 1), Word("b", 1, 2), Word("c", 2, 3)]
        paras = [Paragraph(0, 1), Paragraph(2, 2)]
        self.assertEqual(kept_text(words, paras, {1, 2}), "a\n")
        self.assertEqual(kept_text(words, paras, {2}), "a b\n")

    def test_envelope_min_max(self):
        sr = 100
        x = np.linspace(-1, 1, 1000, dtype=np.float32)
        t, mn, mx = envelope(x, sr, n_points=10)
        self.assertEqual(len(t), len(mn))
        self.assertLessEqual(mn.min(), -0.99)
        self.assertGreaterEqual(mx.max(), 0.99)


if __name__ == "__main__":
    unittest.main()
