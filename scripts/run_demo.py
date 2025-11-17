"""Simple CLI to run summarization on a file or stdin."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# add parent directory to path so we can import src
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.summarizer import summarize


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog='run_demo')
    p.add_argument('--file', '-f', type=str, help='Path to text file. If omitted, reads stdin.')
    p.add_argument('--method', choices=['ml', 'baseline'], default='baseline', help='Summarization method')
    p.add_argument('--ratio', type=float, default=0.2, help='Fraction of sentences to keep (baseline) or size heuristic (ml)')
    p.add_argument('--model', type=str, default=None, help='Optional model name for ML summarizer')
    args = p.parse_args(argv)

    if args.file:
        pth = Path(args.file)
        if not pth.exists():
            print(f'Error: file not found: {args.file}', file=sys.stderr)
            return 2
        text = pth.read_text(encoding='utf-8')
    else:
        text = sys.stdin.read()

    summary = summarize(text, ratio=args.ratio, method=args.method, model_name=args.model)
    print(summary)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
