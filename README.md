# text-sum — Simple text summarizer

This project provides a small text summarizer with two modes:

- baseline: a tiny extractive summarizer implemented in pure Python (no external deps). Good for quick runs and testing.
- ml: an optional abstractive summarizer that uses Hugging Face Transformers (install transformers and a model to use).

Getting started (PowerShell on Windows):

```powershell
# create and activate venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# install test dependency only (optional):
pip install -r requirements.txt

# run demo with baseline summarizer
python scripts\run_demo.py --method baseline --ratio 0.2 --file sample.txt
```

To use ML mode:

```powershell
# install transformers and (optionally) a backend like torch
pip install transformers
# then run with --method ml (model defaults to transformers default for summarization)
python scripts\run_demo.py --method ml --file sample.txt
```

Files added:

- `src/summarizer.py` — core summarization functions
- `scripts/run_demo.py` — small CLI to run summarization
- `tests/test_summarizer.py` — pytest tests for baseline
- `requirements.txt` — test deps

Notes:

- The baseline summarizer is deterministic, fast and dependency-free. It works offline.
- The ML summarizer will attempt to import transformers and will fall back to baseline if not available.
