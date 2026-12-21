# Speech Recognition Toolkit

A runnable, **Python standard-library-only** toolkit for building,
evaluating, and experimenting with speech-recognition pipelines — without
any third-party dependency, model download, or network access.

It is an educational / research-prototyping platform, not a pretrained
acoustic model. The subsystems are deterministic and testable:
WAV I/O, framing, FFT/mel/MFCC-style features, voice-activity detection,
endpointing, spectral-gating denoising, n-gram language modelling, a
phoneme lexicon, CTC-style collapse + beam-search decoding, DTW template
matching, speaker diarization by clustering, transcript formatting
(SRT/VTT), WER/CER evaluation with alignments, dataset manifests,
augmentation, persistence (JSON + SQLite), validation, and reporting.

## Quick start

```bash
cd project14-speech-recognition-toolkit
python3 -m unittest discover -s tests -v
python3 -m speech_toolkit.cli --help
python3 examples/demo.py
```

## CLI examples

```bash
# Synthesize a demo WAV, then analyse it
python3 -m speech_toolkit.cli synth --out /tmp/demo.wav --freq 220 --seconds 1.0
python3 -m speech_toolkit.cli analyze /tmp/demo.wav
python3 -m speech_toolkit.cli features /tmp/demo.wav --limit 3
python3 -m speech_toolkit.cli vad /tmp/demo.wav

# Text-side tools
python3 -m speech_toolkit.cli wer --ref "the cat sat" --hyp "the cat sat down"
python3 -m speech_toolkit.cli normalize "Hello, TWENTY one cats!"
python3 -m speech_toolkit.cli lexicon hello world speech
python3 -m speech_toolkit.cli decode --tokens "h h - e l - l - o"
python3 -m speech_toolkit.cli srt --text "hello world. this is a test."
```

## API example

```python
from speech_toolkit import SpeechToolkitAPI

api = SpeechToolkitAPI()
wav = api.synthesize_tone(freq=330, seconds=0.5)
report = api.analyze_wav_bytes(wav)
print(report["duration_s"], report["vad_segments"])
print(api.word_error_rate("hello world", "hello word"))
print(api.normalize_text("TWENTY one, please!"))
```

## Layout

```
speech_toolkit/
  audio.py         WAV read/write, framing, resampling, synthesis
  features.py      DFT, mel filterbank, MFCC-style features, ZCR, energy
  preprocess.py    DC removal, pre-emphasis, spectral gating, AGC
  vad.py           energy VAD, hangover smoothing, endpointing
  lm.py            n-gram language model with add-k smoothing, perplexity
  lexicon.py       grapheme->phoneme rules, pronunciation dictionary
  decoder.py       CTC collapse, greedy + beam-search decoding
  dtw.py           dynamic time warping template matching
  diarization.py   speaker embeddings + k-means diarization
  transcript.py    normalization, casing/punctuation, SRT/VTT export
  evaluation.py    Levenshtein alignment, WER/CER, corpus metrics
  dataset.py       JSONL manifests, validation, splits, statistics
  augmentation.py  gain/noise/speed/shift/spec-mask augmentation
  persistence.py   JSON store + SQLite transcript repository
  validation.py    config / audio / manifest validation helpers
  config.py        typed pipeline configuration (dataclasses)
  reporting.py     Markdown / JSON / HTML experiment reports
  pipeline.py      end-to-end pipeline orchestration
  api.py           high-level API-like facade
  cli.py           argparse command-line interface
docs/              architecture, API, CLI, evaluation, dataset guides
tests/             50+ unittest tests
examples/demo.py   runnable end-to-end demo
```

## Design principles

- **Stdlib only** — `wave`, `struct`, `math`, `json`, `sqlite3`, `argparse`, …
- **Deterministic** — seeded randomness everywhere it is used.
- **Composable** — each subsystem is usable alone or via `pipeline`/`api`.
- **Honest scope** — feature extraction, decoding search, and evaluation
  are real algorithms; there is no pretrained neural acoustic model.

## License

MIT — see [LICENSE](LICENSE).


---

## 🖼️ Project Snapshot

![Speech Recognition Toolkit cover](https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=160&section=header&text=Speech%20Recognition%20Toolkit&fontSize=38&fontColor=ffffff&animation=fadeIn)

![Speech Recognition Toolkit repository card](https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=speech-recognition-toolkit&theme=tokyonight&hide_border=true)

[🌐 Portfolio](https://marbdalftah72-spec.github.io/portfolio/) · [💼 LinkedIn](https://www.linkedin.com/in/ammar-abdelfttah-4279b0325/) · [🐙 GitHub Profile](https://github.com/marbdalftah72-spec)
