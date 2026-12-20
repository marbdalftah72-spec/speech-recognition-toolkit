import os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speech_toolkit.evaluation import (word_error_rate, character_error_rate, corpus_wer,
    levenshtein, format_alignment, confusion_counts, accuracy)
from speech_toolkit.dataset import (Utterance, write_manifest, read_manifest, validate_dataset,
    split_dataset, dataset_statistics, filter_dataset, manifest_to_string, parse_manifest_string)
from speech_toolkit.augmentation import (apply_gain, add_white_noise, speed_perturb, time_shift,
    spec_augment, mix_buffers, augment_pipeline)
from speech_toolkit.audio import synthesize_tone, AudioBuffer
from speech_toolkit.diarization import kmeans, cosine_similarity, diarize, speaker_turns, diarization_error_rate
from speech_toolkit.audio import synthesize_speech_like, concatenate

class TestEvaluation(unittest.TestCase):
    def test_perfect_wer_zero(self):
        self.assertEqual(word_error_rate("hello world", "hello world").rate, 0.0)
    def test_insertion(self):
        r = word_error_rate("the cat sat", "the cat sat down")
        self.assertEqual(r.insertions, 1); self.assertAlmostEqual(r.rate, 1/3)
    def test_substitution_and_deletion(self):
        self.assertEqual(word_error_rate("the cat", "the dog").substitutions, 1)
        self.assertEqual(word_error_rate("the big cat", "the cat").deletions, 1)
    def test_cer(self):
        r = character_error_rate("hello", "hallo"); self.assertEqual(r.errors, 1)
    def test_corpus_wer_micro_average(self):
        r = corpus_wer([("hello world", "hello world"), ("the cat", "the dog")])
        self.assertEqual(r.reference_length, 4); self.assertAlmostEqual(r.rate, 0.25)
    def test_levenshtein(self):
        dist, ops = levenshtein(list("kitten"), list("sitting")); self.assertEqual(dist, 3)
    def test_alignment_format(self):
        self.assertIn("S cat -> dog", format_alignment("the cat", "the dog"))
    def test_confusions_and_accuracy(self):
        self.assertEqual(confusion_counts([("the cat", "the dog")]), {("cat", "dog"): 1})
        self.assertEqual(accuracy("a b", "a b"), 1.0)
    def test_empty_hypothesis(self):
        self.assertEqual(word_error_rate("hello world", "").rate, 1.0)

class TestDataset(unittest.TestCase):
    def setUp(self):
        self.utts = [Utterance(f"u{i}", f"a{i}.wav", "hello world speech", 1.5, f"spk{i%2}")
                     for i in range(20)]
    def test_manifest_roundtrip_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "data.jsonl")
            write_manifest(path, self.utts)
            self.assertEqual(len(read_manifest(path)), 20)
    def test_manifest_string_roundtrip(self):
        self.assertEqual(len(parse_manifest_string(manifest_to_string(self.utts))), 20)
    def test_validation_clean_and_dirty(self):
        self.assertEqual(validate_dataset(self.utts), [])
        bad = [Utterance("", "", "", -1), Utterance("", "x.wav", "hi", 1)]
        self.assertTrue(validate_dataset(bad))
    def test_split_sizes(self):
        splits = split_dataset(self.utts, train=0.8, dev=0.1, seed=1)
        self.assertEqual((len(splits["train"]), len(splits["dev"]), len(splits["test"])), (16, 2, 2))
    def test_split_deterministic(self):
        a = split_dataset(self.utts, seed=7)["train"][0].id
        b = split_dataset(self.utts, seed=7)["train"][0].id
        self.assertEqual(a, b)
    def test_statistics(self):
        stats = dataset_statistics(self.utts)
        self.assertEqual(stats["count"], 20); self.assertEqual(stats["speakers"], 2)
        self.assertEqual(stats["vocab_size"], 3)
    def test_filter(self):
        self.assertEqual(len(filter_dataset(self.utts, min_duration=2.0)), 0)
        self.assertEqual(len(filter_dataset(self.utts, language="en")), 20)

class TestAugmentation(unittest.TestCase):
    def setUp(self): self.buf = synthesize_tone(220, 0.5)
    def test_gain(self):
        self.assertGreater(apply_gain(self.buf, 6).peak(), self.buf.peak())
    def test_noise_changes_signal(self):
        noisy = add_white_noise(self.buf, snr_db=10, seed=3)
        self.assertNotEqual(noisy.samples[:10], self.buf.samples[:10])
    def test_speed_perturb_duration(self):
        self.assertLess(speed_perturb(self.buf, 2.0).duration_s, self.buf.duration_s)
        self.assertGreater(speed_perturb(self.buf, 0.5).duration_s, self.buf.duration_s)
    def test_time_shift_keeps_length(self):
        self.assertEqual(len(time_shift(self.buf, 50).samples), len(self.buf.samples))
    def test_spec_augment_masks(self):
        matrix = [[1.0]*8 for _ in range(10)]
        out = spec_augment(matrix, seed=1)
        self.assertTrue(any(v == 0.0 for row in out for v in row))
        self.assertTrue(all(v == 1.0 for row in matrix for v in row))  # original untouched
    def test_mix_and_pipeline(self):
        mixed = mix_buffers(self.buf, synthesize_tone(440, 0.5))
        self.assertEqual(mixed.sample_rate, 16000)
        self.assertGreater(augment_pipeline(self.buf, seed=2).duration_s, 0)

class TestDiarization(unittest.TestCase):
    def test_cosine(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 1]), 0.0)
    def test_kmeans_separates(self):
        vectors = [[0.0, 0.0], [0.1, 0.0], [9.0, 9.0], [9.1, 9.0]]
        labels, _ = kmeans(vectors, 2, seed=0)
        self.assertEqual(labels[0], labels[1]); self.assertNotEqual(labels[0], labels[2])
    def test_diarize_runs(self):
        buf = concatenate([synthesize_tone(150, 1.0), synthesize_tone(400, 1.0)])
        result = diarize(buf, num_speakers=2)
        self.assertTrue(result); self.assertIn("speaker", result[0])
        self.assertTrue(speaker_turns(result))
    def test_der_identical_zero(self):
        ref = [{"start_s": 0.0, "end_s": 2.0, "speaker": "SPEAKER_00"}]
        self.assertEqual(diarization_error_rate(ref, ref), 0.0)

if __name__ == "__main__":
    unittest.main()
