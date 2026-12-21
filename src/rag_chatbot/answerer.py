"""Extractive answering: quote the best passages, cite the source.

The answerer never writes new sentences. It returns the retrieved
passages verbatim, with source file and section, and a confidence score
taken from the top cosine similarity.
"""

from __future__ import annotations

from dataclasses import dataclass

from .chunker import Passage
from .retriever import Retriever


@dataclass(frozen=True)
class Answer:
    """An extractive answer: quoted passages plus their sources."""

    question: str
    passages: list[Passage]
    scores: list[float]

    @property
    def confidence(self) -> float:
        """Cosine similarity of the top passage, 0.0 when nothing matches."""
        return self.scores[0] if self.scores else 0.0

    @property
    def found(self) -> bool:
        return bool(self.passages)

    def format(self) -> str:
        """Render the answer as plain text with citations."""
        if not self.found:
            return (
                f"Question: {self.question}\n\n"
                "No passage in the corpus matches this question."
            )
        lines = [f"Question: {self.question}", "", f"Confidence: {self.confidence:.2f}", ""]
        for passage, score in zip(self.passages, self.scores):
            lines.append(f"[{passage.source} | {passage.section}] (score {score:.2f})")
            lines.append(passage.text)
            lines.append("")
        return "\n".join(lines).rstrip()


def answer_question(retriever: Retriever, question: str, top: int = 3) -> Answer:
    """Retrieve the top passages for *question* and wrap them as an answer."""
    results = retriever.search(question, top=top)
    return Answer(
        question=question,
        passages=[p for p, _ in results],
        scores=[s for _, s in results],
    )
