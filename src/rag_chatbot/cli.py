"""Command-line interface: ask a question, or run the evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .answerer import answer_question
from .chunker import load_corpus
from .eval import load_eval_items, run_eval
from .retriever import Retriever

DEFAULT_DOCS = Path(__file__).resolve().parent.parent.parent / "docs"
DEFAULT_EVAL = Path(__file__).resolve().parent.parent.parent / "data" / "eval_qa.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-chatbot",
        description="Extractive TF-IDF Q&A over the thesis corpus (no LLM, no API key).",
    )
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS, help="docs directory")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="answer one question by quoting passages")
    ask.add_argument("question", help="question to answer")
    ask.add_argument("--top", type=int, default=3, help="passages to quote (default 3)")

    ev = sub.add_parser("eval", help="run the hand-written Q&A evaluation")
    ev.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL, help="eval_qa.json path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        retriever = Retriever(load_corpus(args.docs))
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.command == "ask":
        print(answer_question(retriever, args.question, top=args.top).format())
        return 0

    if args.command == "eval":
        try:
            items = load_eval_items(args.eval_file)
        except (FileNotFoundError, ValueError, KeyError) as exc:
            print(f"error: cannot load eval file: {exc}", file=sys.stderr)
            return 2
        print(run_eval(retriever, items).format())
        return 0

    return 2  # pragma: no cover - argparse enforces a subcommand


if __name__ == "__main__":
    raise SystemExit(main())
