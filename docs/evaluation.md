# Evaluation guide

## WER / CER

Word error rate = (substitutions + deletions + insertions) / reference words,
computed from a Levenshtein alignment (`evaluation.levenshtein`). CER is the
same over characters (spaces removed). Corpus WER is micro-averaged: errors
and reference lengths are summed across utterances before dividing, so long
utterances weigh more — the standard convention.

```python
from speech_toolkit.evaluation import word_error_rate, corpus_wer, format_alignment
print(word_error_rate("the cat sat", "the cat sat down").to_dict())
print(format_alignment("the cat sat", "a cat sat"))
print(corpus_wer([("hello world", "hello world"), ("the cat", "the dog")]).rate)
```

## Reports

`reporting.evaluation_report(pairs)` returns a dict; render it with
`report_to_markdown`, `report_to_json`, or `report_to_html`.

## Diarization error

`diarization.diarization_error_rate(ref, hyp)` approximates DER on a 0.1 s
grid, trying label permutations (≤ 3 speakers) and taking the best mapping.

## Language-model perplexity

`NGramLM.perplexity(sentences)` — lower is better; compare only models with
the same vocabulary handling and tokenisation.
