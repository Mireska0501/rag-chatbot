"""Split Markdown documents into headed passages.

Each passage is one section (a ``#``/``##`` heading plus the paragraphs
under it). A passage keeps its source file and section title so answers
can cite where they came from.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_HEADING_RE = re.compile(r"^#{1,3}\s+(.*)$")


@dataclass(frozen=True)
class Passage:
    """One retrievable unit of text."""

    text: str
    source: str
    section: str

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.text


def chunk_markdown(text: str, source: str) -> list[Passage]:
    """Split one Markdown document into headed passages."""
    passages: list[Passage] = []
    section = ""
    body: list[str] = []

    def flush() -> None:
        if body and section:
            passages.append(
                Passage(text="\n".join(body).strip(), source=source, section=section)
            )

    for line in text.splitlines():
        match = _HEADING_RE.match(line.strip())
        if match:
            flush()
            section = match.group(1).strip()
            body = []
        elif line.strip():
            body.append(line.strip())
    flush()
    return passages


def load_corpus(docs_dir: str | Path) -> list[Passage]:
    """Load every ``*.md`` file under *docs_dir* as passages."""
    docs_dir = Path(docs_dir)
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"docs directory not found: {docs_dir}")
    passages: list[Passage] = []
    for path in sorted(docs_dir.glob("*.md")):
        passages.extend(chunk_markdown(path.read_text(encoding="utf-8"), source=path.name))
    if not passages:
        raise ValueError(f"no passages found in {docs_dir}")
    return passages
