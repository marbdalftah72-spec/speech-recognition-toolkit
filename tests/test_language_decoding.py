import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speech_toolkit.lm import NGramLM
from speech_toolkit.lexicon import Lexicon, grapheme_to_phoneme
from speech_toolkit.decoder import ctc_collapse, greedy_decode, beam_search_decode, make_frame_probs, confidence_from_probs
from speech_toolkit.dtw import dtw_distance, normalised_dtw, TemplateMatcher
from speech_toolkit.transcript import (normalize_text, restore_punctuation, distribute_timestamps,
    to_srt, to_vtt, parse_srt, speaking_rate_wpm, words_to_numbers)

class TestLM(unittest.TestCase):
    def setUp(self):
        self.lm = NGramLM(order=2).train(["hello world", "hello speech world", "speech recognition works"])
    def test_prob_sums_sane(self):
        self.assertGreater(self.lm.prob("world", ["hello"]), self.lm.prob("works", ["hello"]))
    def test_score_better_sentence_higher(self):
        self.assertGreater(self.lm.score_sentence("hello world"), self.lm.score_sentence("world hello hello"))
    def test_perplexity_finite(self):
        p = self.lm.perplexity(["hello world"]); self.assertGreater(p, 1.0); self.assertLess(p, 1000)
    def test_predict_next(self):
        top = self.lm.predict_next(["hello"], top_n=2)
        self.assertEqual(len(top), 2); self.assertIn(top[0][0], ("world", "speech"))
    def test_generate(self):
        self.assertIsInstance(self.lm.generate(seed=1), str)
    def test_serialisation_roundtrip(self):
        lm2 = NGramLM.from_dict(self.lm.to_dict())
        self.assertAlmostEqual(lm2.score_sentence("hello world"), self.lm.score_sentence("hello world"), places=6)
    def test_trigram(self):
        lm = NGramLM(order=3).train(["a b c", "a b d"])
        self.assertGreater(lm.prob("c", ["a", "b"]), 0)

class TestLexicon(unittest.TestCase):
    def test_builtin_lookup(self):
        self.assertEqual(Lexicon().lookup("hello"), ["HH", "AH", "L", "OW"])
    def test_g2p_fallback(self):
        phones = grapheme_to_phoneme("zebra"); self.assertTrue(phones); self.assertEqual(phones[0], "Z")
    def test_add_and_contains(self):
        lex = Lexicon(); lex.add("custom", ["K", "AH", "S", "T", "AH", "M"])
        self.assertTrue(lex.contains("custom"))
    def test_add_invalid_phoneme(self):
        with self.assertRaises(ValueError): Lexicon().add("x", ["ZZZ"])
    def test_pronounce_sentence(self):
        result = Lexicon().pronounce_sentence("hello world")
        self.assertEqual(set(result), {"hello", "world"})

class TestDecoder(unittest.TestCase):
    def test_ctc_collapse(self):
        self.assertEqual(ctc_collapse(list("hh-el-l-o")), list("hello"))
    def test_ctc_blank_separates_repeat(self):
        self.assertEqual(ctc_collapse(["l", "-", "l"]), ["l", "l"])
    def test_greedy(self):
        tokens, _ = greedy_decode(make_frame_probs(list("cat")))
        self.assertEqual(tokens, list("cat"))
    def test_beam(self):
        tokens, score = beam_search_decode(make_frame_probs(list("hello")), beam_width=5)
        self.assertEqual("".join(tokens), "hello"); self.assertLess(score, 0)
    def test_confidence(self):
        self.assertGreater(confidence_from_probs(make_frame_probs(list("hi"))), 0.8)

class TestDTW(unittest.TestCase):
    def test_identical_zero(self):
        dist, path = dtw_distance([[1.0], [2.0]], [[1.0], [2.0]])
        self.assertEqual(dist, 0.0); self.assertTrue(path)
    def test_different_larger(self):
        near = normalised_dtw([[0.0], [1.0]], [[0.1], [1.1]])
        far = normalised_dtw([[0.0], [1.0]], [[9.0], [9.0]])
        self.assertLess(near, far)
    def test_template_matcher(self):
        m = TemplateMatcher()
        m.add_template("yes", [[0.0], [1.0], [0.0]]); m.add_template("no", [[5.0], [5.0]])
        label, _ = m.predict([[0.1], [0.9], [0.1]])
        self.assertEqual(label, "yes")
    def test_template_threshold(self):
        m = TemplateMatcher(); m.add_template("yes", [[0.0]])
        label, _ = m.predict([[100.0]], threshold=1.0)
        self.assertIsNone(label)

class TestTranscript(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_text("Hello, TWENTY one cats!"), "hello 21 cats")
    def test_contractions(self):
        self.assertIn("do not", normalize_text("Don't stop"))
    def test_number_words(self):
        self.assertEqual(words_to_numbers("forty two"), "42")
    def test_restore_punctuation(self):
        self.assertEqual(restore_punctuation("hello world"), "Hello world.")
    def test_timestamps_cover_duration(self):
        timed = distribute_timestamps("hello world again", 3.0)
        self.assertAlmostEqual(timed[-1].end_s, 3.0, places=6)
    def test_srt_and_parse(self):
        timed = distribute_timestamps("hello world this is a test", 4.0)
        srt = to_srt(timed); self.assertIn("-->", srt)
        parsed = parse_srt(srt); self.assertTrue(parsed); self.assertIn("hello", parsed[0]["text"])
    def test_vtt_header(self):
        self.assertTrue(to_vtt(distribute_timestamps("hi there", 1.0)).startswith("WEBVTT"))
    def test_speaking_rate(self):
        self.assertAlmostEqual(speaking_rate_wpm("one two three four", 60.0), 4.0)

if __name__ == "__main__":
    unittest.main()
