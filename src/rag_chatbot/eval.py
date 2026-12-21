"""Evaluate retrieval on hand-written question/answer pairs.

A question passes when the top-ranked passage is from the expected
source file and contains every expected keyword. This is a small,
honest check on a small corpus — not a benchmark.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .retriever import Retriever


@dataclass(frozen=True)
class EvalItem:
    question: str
    expected_source: str
    expected_keywords: list[str]


@dataclass(frozen=True)
class EvalResult:
    total: int
    passed: int
    failures: list[str]

    @property
    def accuracy(self) -> float:
        return self.passed / self.total if self.total else 0.0

    def format(self) -> str:
        lines = [
            "Evaluation",
            f"Questions: {self.total}",
            f"Correct (top passage): {self.passed}",
            f"Accuracy: {self.accuracy:.1%}",
        ]
        for failure in self.failures:
            lines.append(f"  FAIL: {failure}")
        return "\n".join(lines)


def load_eval_items(path: str | Path) -> list[EvalItem]:
    """Load ``data/eval_qa.json`` (question, expected_source, keywords)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        EvalItem(
            question=item["question"],
            expected_source=item["expected_source"],
            expected_keywords=list(item["expected_keywords"]),
        )
        for item in raw
    ]


def run_eval(retriever: Retriever, items: list[EvalItem]) -> EvalResult:
    """Score each item: top passage must match source and keywords."""
    failures: list[str] = []
    passed = 0
    for item in items:
        results = retriever.search(item.question, top=1)
        if not results:
            failures.append(f"{item.question!r}: no passage retrieved")
            continue
        passage, _score = results[0]
        missing = [kw for kw in item.expected_keywords if kw.lower() not in passage.text.lower()]
        if passage.source != item.expected_source:
            failures.append(
                f"{item.question!r}: top passage from {passage.source}, "
                f"expected {item.expected_source}"
            )
        elif missing:
            failures.append(f"{item.question!r}: top passage missing {missing}")
        else:
            passed += 1
    return EvalResult(total=len(items), passed=passed, failures=failures)
