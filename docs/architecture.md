# Architecture

## Pipeline stages

1. **Audio** (`audio.py`) — WAV decode (8/16/32-bit, multi-channel downmix),
   framing, linear resampling, peak normalisation, tone/speech-like synthesis.
2. **Preprocess** (`preprocess.py`) — DC removal, pre-emphasis, AGC,
   spectral gating, silence trimming, SNR estimation.
3. **Features** (`features.py`) — Hamming window → FFT power spectrum →
   mel filterbank (26 filters) → log energies → DCT (MFCC-style, 13 coeffs),
   plus log-energy, zero-crossing rate, spectral centroid, deltas, CMVN.
4. **VAD / endpointing** (`vad.py`) — per-frame energy in dB relative to the
   loudest frame + ZCR gate, hangover smoothing, gap merging → segments.
5. **Decoding** (`decoder.py`, `lm.py`, `lexicon.py`) — CTC collapse,
   greedy decoding, prefix beam search with optional n-gram LM rescoring;
   grapheme-to-phoneme lexicon for pronunciation modelling.
6. **Template matching** (`dtw.py`) — DTW with optional Sakoe-Chiba band,
   nearest-template keyword spotting.
7. **Diarization** (`diarization.py`) — VAD windows → mean-MFCC embeddings →
   k-means → merged speaker turns; grid-based DER approximation.
8. **Transcript** (`transcript.py`) — normalisation (case, punctuation,
   contractions, number words), heuristic punctuation/casing restoration,
   word timing distribution, SRT/VTT export and SRT parsing.
9. **Evaluation** (`evaluation.py`, `reporting.py`) — Levenshtein alignment,
   WER/CER with S/D/I breakdown, corpus (micro-averaged) metrics, confusion
   counts, Markdown/JSON/HTML reports.
10. **Data** (`dataset.py`, `augmentation.py`) — JSONL manifests, validation,
    seeded splits, statistics; gain/noise/speed/shift/crop/SpecAugment.
11. **Persistence** (`persistence.py`) — atomic JSON store; SQLite transcript
    repository with search.
12. **Orchestration** (`config.py`, `validation.py`, `pipeline.py`, `api.py`,
    `cli.py`) — typed config, input validation, end-to-end pipeline, a
    high-level API facade, and an argparse CLI.

## Honest scope

Feature extraction, search, alignment and evaluation are real algorithms.
There is no pretrained neural acoustic model and no network access; the
decoder consumes token distributions supplied by the caller (or synthesised
for demos), which is exactly the interface a real acoustic model plugs into.

## Determinism

All randomness (augmentation, LM generation, k-means init, dataset splits)
takes an explicit seed.
