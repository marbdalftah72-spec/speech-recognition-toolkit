# Dataset guide

## Manifest format (JSONL, one utterance per line)

```json
{"id": "utt-001", "audio_path": "audio/utt-001.wav", "transcript": "hello world", "duration_s": 1.2, "speaker": "spk1", "language": "en"}
```

## Operations

```python
from speech_toolkit.dataset import (Utterance, write_manifest, read_manifest,
    validate_dataset, split_dataset, dataset_statistics, filter_dataset)

utts = [Utterance("u1", "a.wav", "hello world", 1.0, "spk1")]
write_manifest("data.jsonl", utts)
print(validate_dataset(utts))          # [] when clean
print(dataset_statistics(utts))        # counts, durations, vocab, WPS
splits = split_dataset(utts * 10, train=0.8, dev=0.1, seed=42)
```

## Augmentation

`augmentation` provides gain (dB), white noise at a target SNR, speed
perturbation, time shift, random crop, mixing, and SpecAugment-style
time/frequency masking on feature matrices. All stochastic ops take a seed.
`augment_pipeline(buf, seed)` composes gain + noise + speed.
