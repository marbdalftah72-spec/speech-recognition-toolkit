"""Experiment / evaluation reporting in Markdown, JSON and HTML."""
from __future__ import annotations
import html, json
from .evaluation import corpus_wer, character_error_rate

def evaluation_report(pairs, title: str = "Evaluation Report") -> dict:
    wer = corpus_wer(pairs)
    cer_errors = cer_len = 0
    for ref, hyp in pairs:
        c = character_error_rate(ref, hyp)
        cer_errors += c.errors; cer_len += c.reference_length
    per_item = []
    from .evaluation import word_error_rate
    for ref, hyp in pairs:
        r = word_error_rate(ref, hyp)
        per_item.append({"reference": ref, "hypothesis": hyp, "wer": round(r.rate, 4),
                         "errors": r.errors})
    return {"title": title, "utterances": len(pairs), "wer": wer.to_dict(),
            "cer_rate": round(cer_errors / cer_len, 6) if cer_len else 0.0,
            "per_utterance": per_item}

def report_to_markdown(report: dict) -> str:
    wer = report["wer"]
    lines = [f"# {report['title']}", "",
             f"- Utterances: {report['utterances']}",
             f"- WER: {wer['rate']:.2%} (S={wer['substitutions']} D={wer['deletions']} I={wer['insertions']} / N={wer['reference_length']})",
             f"- CER: {report['cer_rate']:.2%}", "",
             "| Reference | Hypothesis | WER |", "|---|---|---|"]
    for item in report["per_utterance"]:
        lines.append(f"| {item['reference']} | {item['hypothesis']} | {item['wer']:.2%} |")
    return "\n".join(lines) + "\n"

def report_to_json(report: dict) -> str:
    return json.dumps(report, indent=2)

def report_to_html(report: dict) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(i['reference'])}</td><td>{html.escape(i['hypothesis'])}</td>"
        f"<td>{i['wer']:.2%}</td></tr>" for i in report["per_utterance"])
    return (f"<!DOCTYPE html>\n<html><head><meta charset='utf-8'>"
            f"<title>{html.escape(report['title'])}</title></head><body>"
            f"<h1>{html.escape(report['title'])}</h1>"
            f"<p>Utterances: {report['utterances']} &middot; WER: {report['wer']['rate']:.2%} "
            f"&middot; CER: {report['cer_rate']:.2%}</p>"
            f"<table border='1'><tr><th>Reference</th><th>Hypothesis</th><th>WER</th></tr>{rows}</table>"
            f"</body></html>\n")

def analysis_report(analysis: dict, title: str = "Audio Analysis") -> str:
    lines = [f"# {title}", ""]
    for key, value in analysis.items():
        lines.append(f"- **{key}**: {value}")
    return "\n".join(lines) + "\n"
