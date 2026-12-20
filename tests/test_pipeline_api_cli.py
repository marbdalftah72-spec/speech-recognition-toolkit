import io, json, os, sys, tempfile, unittest
from contextlib import redirect_stdout
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speech_toolkit import SpeechToolkitAPI, PipelineConfig
from speech_toolkit.audio import synthesize_speech_like, synthesize_tone, write_wav
from speech_toolkit.config import PipelineConfig as PC
from speech_toolkit.persistence import JsonStore, TranscriptRepository
from speech_toolkit.pipeline import SpeechPipeline
from speech_toolkit.reporting import evaluation_report, report_to_markdown, report_to_html, report_to_json
from speech_toolkit.validation import validate_audio, validate_transcript, validate_probability_distribution, validate_feature_matrix
from speech_toolkit.audio import AudioBuffer
from speech_toolkit.cli import main as cli_main

class TestConfigValidation(unittest.TestCase):
    def test_config_roundtrip(self):
        cfg = PC.from_json(PC().to_json())
        self.assertEqual(cfg.sample_rate, 16000); self.assertEqual(cfg.validate(), [])
    def test_config_invalid(self):
        cfg = PC(); cfg.decoder.beam_width = 0
        self.assertTrue(cfg.validate())
    def test_validate_audio(self):
        self.assertTrue(validate_audio(synthesize_tone(220, 0.2))["valid"])
        self.assertFalse(validate_audio(AudioBuffer([], 16000))["valid"])
    def test_validate_transcript(self):
        self.assertFalse(validate_transcript("")["valid"])
        self.assertTrue(validate_transcript("hello world")["valid"])
    def test_validate_distribution(self):
        self.assertTrue(validate_probability_distribution({"a": 0.5, "b": 0.5})["valid"])
        self.assertFalse(validate_probability_distribution({"a": 0.5})["valid"])
    def test_validate_features(self):
        self.assertTrue(validate_feature_matrix([[1, 2], [3, 4]], 2)["valid"])
        self.assertFalse(validate_feature_matrix([[1], [2, 3]])["valid"])

class TestPersistenceReporting(unittest.TestCase):
    def test_json_store(self):
        with tempfile.TemporaryDirectory() as d:
            store = JsonStore(os.path.join(d, "store.json"))
            store.put("k", {"v": 1}); self.assertEqual(store.get("k"), {"v": 1})
            self.assertTrue(store.delete("k")); self.assertNotIn("k", store)
    def test_repository(self):
        repo = TranscriptRepository()
        rid = repo.add("hello world", confidence=0.9)
        repo.add("another phrase", confidence=0.7)
        self.assertEqual(repo.count(), 2)
        self.assertEqual(repo.get(rid)["text"], "hello world")
        self.assertEqual(len(repo.search("hello")), 1)
        self.assertAlmostEqual(repo.average_confidence(), 0.8)
        self.assertTrue(repo.delete(rid)); self.assertEqual(repo.count(), 1)
    def test_reporting_formats(self):
        report = evaluation_report([("hello world", "hello word"), ("the cat", "the cat")])
        self.assertEqual(report["utterances"], 2)
        self.assertIn("WER", report_to_markdown(report))
        self.assertIn("<table", report_to_html(report))
        self.assertEqual(json.loads(report_to_json(report))["utterances"], 2)

class TestPipelineApi(unittest.TestCase):
    def setUp(self): self.api = SpeechToolkitAPI()
    def test_health(self):
        self.assertEqual(self.api.health()["status"], "ok")
    def test_analyze_bytes(self):
        result = self.api.analyze_wav_bytes(self.api.synthesize_speech_like(0.5))
        self.assertAlmostEqual(result["duration_s"], 0.5, places=2)
        self.assertGreater(result["num_feature_frames"], 10)
    def test_pipeline_run_with_transcript(self):
        result = SpeechPipeline().run(synthesize_speech_like(1.0), transcript_hint="hello world")
        self.assertIn("srt", result["transcript"])
        self.assertIn("analysis", result)
    def test_api_text_tools(self):
        self.assertEqual(self.api.normalize_text("TWENTY one"), "21")
        self.assertEqual(self.api.word_error_rate("a b", "a b")["rate"], 0.0)
        self.assertIn("hello", self.api.pronounce("hello"))
    def test_api_decode_demo(self):
        result = self.api.demo_decode("cat")
        self.assertEqual("".join(result["beam_tokens"]), "cat")
    def test_api_lm_and_subtitles(self):
        self.api.train_lm(["hello world", "hello speech"])
        self.assertTrue(self.api.predict_next("hello"))
        self.assertIn("WEBVTT", self.api.subtitles("hello world", 2.0)["vtt"])
    def test_api_persistence(self):
        rid = self.api.save_transcript("stored phrase")
        self.assertEqual(self.api.search_transcripts("stored")[0]["id"], rid)

class TestCLI(unittest.TestCase):
    def run_cli(self, argv):
        out = io.StringIO()
        with redirect_stdout(out):
            code = cli_main(argv)
        return code, out.getvalue()
    def test_cli_wer(self):
        code, out = self.run_cli(["wer", "--ref", "the cat", "--hyp", "the dog"])
        self.assertEqual(code, 0); self.assertIn("substitutions", out)
    def test_cli_normalize_decode_lexicon(self):
        self.assertIn("21", self.run_cli(["normalize", "TWENTY one"])[1])
        self.assertIn("hello", self.run_cli(["decode", "--tokens", "h h - e l - l - o"])[1])
        self.assertIn("HH", self.run_cli(["lexicon", "hello"])[1])
    def test_cli_synth_analyze_vad(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "demo.wav")
            self.run_cli(["synth", "--out", path, "--seconds", "0.5"])
            self.assertTrue(os.path.exists(path))
            code, out = self.run_cli(["analyze", path])
            self.assertEqual(code, 0); self.assertIn("duration_s", out)
            self.assertIn("start_s", self.run_cli(["vad", path])[1])
    def test_cli_health_demo_srt(self):
        self.assertIn('"ok"', self.run_cli(["health"])[1])
        self.assertIn("-->", self.run_cli(["srt", "--text", "hello world"])[1])

if __name__ == "__main__":
    unittest.main()
