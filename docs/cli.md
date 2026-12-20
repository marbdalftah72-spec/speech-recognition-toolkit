# CLI reference

`python3 -m speech_toolkit.cli <command> [options]` (or `python3 -m speech_toolkit …`)

| Command | Example |
|---|---|
| `synth` | `synth --out demo.wav --freq 220 --seconds 1.0 [--speech-like]` |
| `analyze` | `analyze demo.wav` → JSON analysis |
| `vad` | `vad demo.wav` → JSON speech segments |
| `diarize` | `diarize demo.wav --speakers 2` |
| `features` | `features demo.wav --limit 3` |
| `wer` | `wer --ref "the cat sat" --hyp "the cat sat down"` |
| `normalize` | `normalize "Hello, TWENTY one cats!"` |
| `lexicon` | `lexicon hello world speech` |
| `decode` | `decode --tokens "h h - e l - l - o"` → `hello` |
| `srt` | `srt --text "hello world" --seconds 4` |
| `lm` | `lm --train "hello world; hello speech" --score "hello world"` |
| `manifest-stats` | `manifest-stats data.jsonl` |
| `health` | `health` |
| `demo` | `demo` — end-to-end smoke run |
