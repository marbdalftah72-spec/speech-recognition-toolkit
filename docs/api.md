# API reference

`from speech_toolkit import SpeechToolkitAPI` — one facade object.

| Method | Returns |
|---|---|
| `synthesize_tone(freq, seconds)` | WAV `bytes` |
| `synthesize_speech_like(seconds)` | WAV `bytes` |
| `analyze_wav_bytes(data)` / `analyze_file(path)` | analysis `dict` (duration, VAD, features summary, validation) |
| `vad_segments(data)` | list of `{start_s, end_s, duration_s, label}` |
| `features(data, limit=None)` | per-frame `{mfcc, log_energy, zcr, centroid_hz, time_s}` |
| `diarize(data, num_speakers=2)` | `{segments, speaker_seconds}` |
| `normalize_text(text)` | normalised text (numbers as digits) |
| `format_text(text)` | capitalised, punctuated text |
| `pronounce(text)` | `{word: [phonemes]}` |
| `train_lm(sentences)` / `lm_score(s)` / `lm_perplexity(list)` / `predict_next(ctx)` | LM operations |
| `decode_tokens(tokens)` | CTC-collapsed token list |
| `decode_frame_probs(frame_probs, beam_width=5)` | beam + greedy results |
| `demo_decode(text)` | decode synthesised distributions for `text` |
| `word_error_rate(ref, hyp)` / `character_error_rate(ref, hyp)` | `{rate, substitutions, deletions, insertions, ...}` |
| `evaluate_corpus(pairs)` / `evaluate_corpus_markdown(pairs)` | report dict / Markdown |
| `subtitles(text, duration_s)` | `{srt, vtt}` |
| `save_transcript(text, **kw)` / `search_transcripts(query)` | SQLite persistence |
| `health()` | `{status, lexicon_size, lm_vocab, stored_transcripts}` |

Lower-level modules (`audio`, `features`, `vad`, `decoder`, `dtw`, …) are
importable directly; see `docs/architecture.md`.
