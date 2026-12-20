"""Runnable end-to-end demo: python3 examples/demo.py"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speech_toolkit import SpeechToolkitAPI

def main():
    api = SpeechToolkitAPI()
    print("health:", api.health())
    wav = api.synthesize_speech_like(seconds=1.0)
    analysis = api.analyze_wav_bytes(wav)
    print("duration_s:", analysis["duration_s"], "frames:", analysis["num_feature_frames"])
    print("vad_segments:", analysis["vad_segments"])
    print("wer:", api.word_error_rate("the cat sat on the mat", "the cat sat on a mat"))
    print("normalize:", api.normalize_text("Hello, TWENTY one cats! Don't stop."))
    print("pronounce:", api.pronounce("hello speech"))
    print("decode:", api.demo_decode("hello"))
    api.train_lm(["hello world", "hello speech world", "speech recognition works"])
    print("lm predict:", api.predict_next("hello", top_n=3))
    print("subtitles:\n" + api.subtitles("hello world this is a test", 4.0)["srt"])
    rid = api.save_transcript("hello world", confidence=0.92)
    print("saved transcript:", rid, api.search_transcripts("hello")[0]["text"])
    print(api.evaluate_corpus_markdown([("hello world", "hello world"),
                                        ("the cat sat", "the cat sat down")]))

if __name__ == "__main__":
    main()
