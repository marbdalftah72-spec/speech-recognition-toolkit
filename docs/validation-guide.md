# Validation Guide

This guide complements the README and existing documentation for **Speech Recognition Toolkit** (MFCC features, voice activity detection, decoding, evaluation and speaker diarization). It records checks that keep changes safe and test scenarios worth adding next.

## Validation checklist

- Use synthetic tones in tests instead of recorded voices.
- Test silence, very short clips and leading/trailing silence for VAD boundaries.
- Assert MFCC shape for known sample rate/frame/hop; hand-check WER/CER including empty reference/hypothesis.

## Suggested test additions

- Check a pure sine tone produces stable finite MFCCs.
- Add diarization tests with two synthetic alternating speakers.

## Running the existing tests

From the repository root, run the project's documented test command. For `unittest`-style suites:

```bash
python -m unittest discover -s tests -v
```

If `pytest` is available, `python -m pytest -q` runs the same suite. A change is ready when the full suite passes and new behaviour ships with a test that fails without the change.

## Contribution notes

- Keep examples synthetic and self-contained; do not commit real personal data, credentials or private documents.
- Prefer small, focused commits stating the behaviour changed.
- Update README/API documentation in the same change whenever public behaviour changes.
