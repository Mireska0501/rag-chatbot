"""Tests for the extractive TF-IDF chatbot. No network, no API key."""

from pathlib import Path

import pytest

from rag_chatbot.answerer import answer_question
from rag_chatbot.chunker import Passage, chunk_markdown, load_corpus
from rag_chatbot.eval import load_eval_items, run_eval
from rag_chatbot.retriever import Retriever, tokenize
from rag_chatbot.cli import main

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
EVAL = ROOT / "data" / "eval_qa.json"


@pytest.fixture(scope="module")
def retriever() -> Retriever:
    return Retriever(load_corpus(DOCS))


# --- tokenize / chunking ---

def test_tokenize_lowercases_and_drops_stopwords():
    tokens = tokenize("The Diagnostic Precision was 92.7 percent")
    assert "diagnostic" in tokens
    assert "precision" in tokens
    assert "the" not in tokens
    assert tokens == [t.lower() for t in tokens]


def test_chunk_markdown_splits_on_headings():
    passages = chunk_markdown("# Title\n\nFirst para.\n\n## Section A\n\nSecond para.\n", "x.md")
    assert [p.section for p in passages] == ["Title", "Section A"]
    assert passages[0].text == "First para."
    assert passages[1].text == "Second para."
    assert all(p.source == "x.md" for p in passages)


def test_chunk_markdown_ignores_empty_sections():
    assert chunk_markdown("# Only a heading\n", "x.md") == []


def test_load_corpus_loads_all_four_docs():
    passages = load_corpus(DOCS)
    sources = {p.source for p in passages}
    assert sources == {"thesis-overview.md", "paper.md", "misconceptions.md", "architecture.md"}
    assert len(passages) >= 15


def test_load_corpus_missing_dir_raises():
    with pytest.raises(FileNotFoundError):
        load_corpus(ROOT / "no-such-dir")


# --- retriever ---

def test_retriever_ranks_exact_term_match_first():
    passages = [
        Passage(text="cats sleep all day", source="a.md", section="Cats"),
        Passage(text="dogs bark at night", source="b.md", section="Dogs"),
    ]
    top = Retriever(passages).search("dogs bark", top=1)
    assert top[0][0].source == "b.md"
    assert 0 < top[0][1] <= 1.0


def test_retriever_empty_query_returns_nothing(retriever):
    assert retriever.search("the and of", top=3) == []


def test_retriever_top_limit_respected(retriever):
    assert len(retriever.search("system", top=2)) == 2


def test_retriever_requires_passages():
    with pytest.raises(ValueError):
        Retriever([])


@pytest.mark.parametrize(
    "question,expected_source,expected_text",
    [
        ("What was the diagnostic precision?", "paper.md", "92.7"),
        ("Who is the thesis advisor?", "thesis-overview.md", "Natasha Dejdumrong"),
        ("What does GCF missed mean?", "misconceptions.md", "greatest common factor"),
        ("What frontend does the tutoring system use?", "architecture.md", "KaTeX"),
        ("What database does the system use?", "architecture.md", "PostgreSQL"),
        ("What is a sign error in factorization?", "misconceptions.md", "wrong sign"),
    ],
)
def test_retriever_answers_known_questions(retriever, question, expected_source, expected_text):
    results = retriever.search(question, top=1)
    assert results, f"no passage for {question!r}"
    passage, score = results[0]
    assert passage.source == expected_source
    assert expected_text.lower() in passage.text.lower()
    assert score > 0


# --- answerer ---

def test_answer_includes_source_and_confidence(retriever):
    answer = answer_question(retriever, "What was the diagnostic precision?")
    assert answer.found
    assert 0 < answer.confidence <= 1.0
    text = answer.format()
    assert "paper.md" in text
    assert "92.7" in text
    assert "Confidence:" in text


def test_answer_no_match_reports_it(retriever):
    answer = answer_question(retriever, "zebra quantum pineapple")
    assert not answer.found
    assert answer.confidence == 0.0
    assert "No passage" in answer.format()


# --- eval ---

def test_eval_file_loads_ten_items():
    assert len(load_eval_items(EVAL)) == 10


def test_eval_scores_all_items(retriever):
    result = run_eval(retriever, load_eval_items(EVAL))
    assert result.total == 10
    assert result.passed == 10, f"failures: {result.failures}"
    assert result.accuracy == 1.0


# --- CLI ---

def test_cli_ask_end_to_end(capsys):
    assert main(["ask", "What was the diagnostic precision?"]) == 0
    out = capsys.readouterr().out
    assert "92.7" in out
    assert "paper.md" in out


def test_cli_eval_end_to_end(capsys):
    assert main(["eval"]) == 0
    out = capsys.readouterr().out
    assert "Accuracy: 100.0%" in out


def test_cli_missing_docs_dir_returns_error(capsys):
    assert main(["--docs", str(ROOT / "nope"), "ask", "hello"]) == 2
    assert "error" in capsys.readouterr().err
