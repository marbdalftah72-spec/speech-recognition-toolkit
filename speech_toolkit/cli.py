"""Command-line interface: python3 -m speech_toolkit.cli <command> ..."""
from __future__ import annotations
import argparse, json, sys
from .api import SpeechToolkitAPI
from .audio import read_wav, synthesize_tone, synthesize_speech_like, write_wav
from .dataset import Utterance, dataset_statistics, parse_manifest_string, validate_dataset
from .evaluation import format_alignment
from .transcript import normalize_text

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="speech-toolkit", description="Speech Recognition Toolkit (stdlib only)")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("synth", help="synthesize a demo WAV")
    s.add_argument("--out", required=True); s.add_argument("--freq", type=float, default=220.0)
    s.add_argument("--seconds", type=float, default=1.0); s.add_argument("--speech-like", action="store_true")

    for name in ("analyze", "vad", "diarize"):
        s = sub.add_parser(name); s.add_argument("path")
        if name == "diarize": s.add_argument("--speakers", type=int, default=2)
    s = sub.add_parser("features"); s.add_argument("path"); s.add_argument("--limit", type=int, default=3)

    s = sub.add_parser("wer"); s.add_argument("--ref", required=True); s.add_argument("--hyp", required=True)
    s = sub.add_parser("normalize"); s.add_argument("text")
    s = sub.add_parser("lexicon"); s.add_argument("words", nargs="+")
    s = sub.add_parser("decode"); s.add_argument("--tokens", required=True, help='e.g. "h h - e l - l - o"')
    s = sub.add_parser("srt"); s.add_argument("--text", required=True); s.add_argument("--seconds", type=float, default=4.0)
    s = sub.add_parser("lm"); s.add_argument("--train", required=True, help="semicolon-separated sentences")
    s.add_argument("--score", default="")
    s = sub.add_parser("manifest-stats"); s.add_argument("path")
    sub.add_parser("health")
    sub.add_parser("demo")
    return p

def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    api = SpeechToolkitAPI()
    if args.command == "synth":
        buf = synthesize_speech_like(args.seconds) if args.speech_like else synthesize_tone(args.freq, args.seconds)
        write_wav(args.out, buf); print(f"wrote {args.out} ({buf.duration_s:.2f}s, {buf.sample_rate} Hz)")
    elif args.command == "analyze":
        print(json.dumps(api.analyze_file(args.path), indent=2))
    elif args.command == "vad":
        with open(args.path, "rb") as f: print(json.dumps(api.vad_segments(f.read()), indent=2))
    elif args.command == "diarize":
        with open(args.path, "rb") as f: print(json.dumps(api.diarize(f.read(), args.speakers), indent=2))
    elif args.command == "features":
        with open(args.path, "rb") as f: rows = api.features(f.read(), limit=args.limit)
        for row in rows:
            print(row["index"], f"t={row['time_s']:.3f}", "mfcc=" + ",".join(f"{v:.2f}" for v in row["mfcc"][:5]))
    elif args.command == "wer":
        print(json.dumps(api.word_error_rate(args.ref, args.hyp), indent=2))
        print(format_alignment(args.ref, args.hyp))
    elif args.command == "normalize":
        print(normalize_text(args.text))
    elif args.command == "lexicon":
        for word in args.words: print(word, " ".join(api.lexicon.lookup(word)))
    elif args.command == "decode":
        print("".join(api.decode_tokens(args.tokens.split())))
    elif args.command == "srt":
        print(api.subtitles(args.text, args.seconds)["srt"])
    elif args.command == "lm":
        sentences = [s.strip() for s in args.train.split(";") if s.strip()]
        print(api.train_lm(sentences))
        if args.score: print("score", api.lm_score(args.score), "perplexity", api.lm_perplexity(sentences))
    elif args.command == "manifest-stats":
        with open(args.path, encoding="utf-8") as f: utterances = parse_manifest_string(f.read())
        print(json.dumps({"statistics": dataset_statistics(utterances),
                          "errors": validate_dataset(utterances)}, indent=2))
    elif args.command == "health":
        print(json.dumps(api.health(), indent=2))
    elif args.command == "demo":
        wav = api.synthesize_speech_like(1.0)
        print(json.dumps(api.analyze_wav_bytes(wav), indent=2))
        print("WER demo:", api.word_error_rate("hello world", "hello word"))
        print("decode demo:", api.demo_decode("hello"))
    return 0

if __name__ == "__main__":
    sys.exit(main())
