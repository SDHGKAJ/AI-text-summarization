"""Simple text summarizer module.

Provides two modes:
- baseline: extractive summarization using sentence scoring (no external deps)
- ml: uses Hugging Face transformers pipeline('summarization') if installed; otherwise falls back to baseline

API:
    summarize(text: str, ratio: float = 0.2, method: str = 'ml', model_name: str | None = None) -> str

The baseline summarizer is used in tests to avoid heavy downloads.
"""
from __future__ import annotations

import heapq
import math
import re
from typing import List

STOPWORDS = {
    # small stopword set to keep baseline small and dependency-free
    'a', 'an', 'the', 'and', 'or', 'but', 'if', 'while', 'is', 'are', 'was', 'were', 'be',
    'to', 'of', 'in', 'that', 'it', 'for', 'on', 'with', 'as', 'by', 'at', 'from', 'this',
}


def _split_sentences(text: str) -> List[str]:
    # naive sentence splitter: split on punctuation followed by whitespace
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


def _score_sentences(sentences: List[str]) -> List[float]:
    # very small frequency-based scoring
    word_freq = {}
    word_re = re.compile(r"[A-Za-z0-9']+")
    for s in sentences:
        for w in word_re.findall(s.lower()):
            if w in STOPWORDS:
                continue
            word_freq[w] = word_freq.get(w, 0) + 1

    if not word_freq:
        return [0.0] * len(sentences)

    # normalize
    max_freq = max(word_freq.values())
    for w in list(word_freq.keys()):
        word_freq[w] = word_freq[w] / max_freq

    scores = []
    for s in sentences:
        score = 0.0
        for w in word_re.findall(s.lower()):
            score += word_freq.get(w, 0.0)
        scores.append(score)
    return scores


def summarize_baseline(text: str, ratio: float = 0.2) -> str:
    """Return an extractive summary selecting the top sentences by frequency score.

    - text: input text
    - ratio: fraction of sentences to keep (0 < ratio <= 1). If ratio <= 0 or text empty, returns empty string.
    """
    if not text or not text.strip():
        return ""

    sentences = _split_sentences(text)
    if not sentences:
        return ""

    if ratio >= 1.0:
        return " ".join(sentences)

    # determine number of sentences to keep
    k = max(1, int(math.ceil(len(sentences) * float(ratio))))

    scores = _score_sentences(sentences)
    # pick indices of top-k sentences
    top_k = heapq.nlargest(k, range(len(sentences)), key=lambda i: scores[i])
    top_k_set = set(top_k)

    # preserve original order
    selected = [s for idx, s in enumerate(sentences) if idx in top_k_set]
    return ' '.join(selected)


def summarize(text: str, ratio: float = 0.2, method: str = 'ml', model_name: str | None = None) -> str:
    """Summarize text.

    - method: 'ml' to use transformers if available, otherwise 'baseline'.
    - model_name: optional model id to pass to transformers pipeline.
    """
    if method == 'baseline':
        return summarize_baseline(text, ratio=ratio)

    # attempt ML summarization via transformers
    try:
        from transformers import pipeline

        kwargs = {}
        if model_name:
            kwargs['model'] = model_name

        summarizer = pipeline('summarization', **kwargs)
        # transformers summarizers typically expect max_length/min_length instead of ratio.
        # We'll compute a heuristic:
        max_len = max(30, int(len(text.split()) * max(0.1, float(ratio))))
        result = summarizer(text, max_length=max_len, min_length=15, do_sample=False)
        summary = result[0]['summary_text'] if isinstance(result, list) and result else str(result)
        return summary.strip()
    except Exception:
        # fallback to baseline for any errors (missing package, download, device problems)
        return summarize_baseline(text, ratio=ratio)


if __name__ == '__main__':
    # tiny demo
    sample = (
        "Natural language processing (NLP) is a subfield of linguistics, computer science, and artificial intelligence "
        "concerned with the interactions between computers and human language, in particular how to program computers to "
        "process and analyze large amounts of natural language data."
    )
    print('Baseline summary:')
    print(summarize_baseline(sample, ratio=0.5))
