import re

from src.summarizer import summarize_baseline, summarize


def test_baseline_summary_shrinks_text():
    text = (
        "Machine learning enables computers to learn from data. "
        "It provides systems the ability to automatically learn and improve from experience. "
        "Applications include image recognition, natural language processing, and recommendation systems."
    )
    summary = summarize_baseline(text, ratio=0.5)
    assert summary
    # summary must be shorter than original
    assert len(summary) < len(text)


def test_summarize_falls_back_to_baseline_on_missing_ml():
    # call summarize with ml but without forcing imports. In CI or local without transformers,
    # this should not raise and should return something (baseline fallback behaviour)
    text = "A short paragraph about testing summarization. It should produce a shorter result."
    out = summarize(text, ratio=0.3, method='ml')
    assert out
    # must contain at least one word from original (very loose)
    words = re.findall(r"[A-Za-z0-9']+", text.lower())
    common = set(re.findall(r"[A-Za-z0-9']+", out.lower())) & set(words)
    assert common
