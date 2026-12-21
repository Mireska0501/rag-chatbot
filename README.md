# RAG Chatbot

Extractive question answering over a small corpus about an adaptive tutoring system for polynomial factorization — the KMUTT M.Eng. thesis and IV 2026 paper by Ye Khaung and Natasha Dejdumrong.

## Read this first — what this is NOT

- **This is not a generative LLM.** There is no language model here, no API key, and no network call. Answers are passages quoted verbatim from the corpus, with their source file and section.
- **This is not a trained embedding model.** Retrieval is TF-IDF (term frequency × inverse document frequency) with cosine similarity, implemented from scratch in the Python standard library.
- **It does not write answers.** If the corpus does not contain the answer, it says so instead of inventing one.

## What it does

- **Chunk** the Markdown documents in `docs/` into headed passages.
- **Retrieve** the most similar passages for a question using TF-IDF.
- **Quote** the top passages verbatim, with source and a confidence score (the top cosine similarity).
- **Evaluate** retrieval on 10 hand-written question/answer pairs in `data/eval_qa.json`.

## Corpus

`docs/` contains four short documents written from the thesis and paper:

| File | Contents |
| --- | --- |
| `thesis-overview.md` | Thesis title, degree, advisor Assoc. Prof. Dr. Natasha Dejdumrong, study (N=20, Nov 2025–May 2026), stack |
| `paper.md` | IV 2026 paper, pp. 249–254, DOI 10.23919/IVCPS00113.2026.00051, pilot results |
| `misconceptions.md` | Five misconception types: sign error, wrong factor pair, GCF missed, difference of squares misapplied, incomplete factorization |
| `architecture.md` | React/Tailwind/KaTeX frontend, FastAPI backend, SymPy engine, PostgreSQL + JSON misconception library |

## Install

Requires Python 3.10+. No runtime dependencies.

```
git clone https://github.com/Mireska0501/rag-chatbot.git
cd rag-chatbot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # pytest, for tests only
```

## Usage

```
PYTHONPATH=src python -m rag_chatbot ask "What was the diagnostic precision?"
PYTHONPATH=src python -m rag_chatbot ask "What does GCF missed mean?" --top 1
PYTHONPATH=src python -m rag_chatbot eval
```

Real output:

```
$ PYTHONPATH=src python -m rag_chatbot ask "What was the diagnostic precision?"

Question: What was the diagnostic precision?

Confidence: 0.55

[paper.md | Diagnostic precision] (score 0.55)
The diagnostic precision of 92.7 percent means that when the system named a
misconception, that diagnosis was correct in 92.7 percent of cases in the pilot.

[paper.md | Results] (score 0.14)
The experimental group had a learning gain of 28.5 percent, compared with 9.0
percent for the control group.
Attempts per problem fell from 3.8 to 1.9, a reduction of 50 percent. Completion
time fell by 24.8 percent.
The diagnostic precision was 92.7 percent.
Students rated the system 81.5 out of 100 on the System Usability Scale (SUS).
The effect size was Cohen's d = 1.84, a large effect.
```

## Evaluation

```
$ PYTHONPATH=src python -m rag_chatbot eval

Evaluation
Questions: 10
Correct (top passage): 10
Accuracy: 100.0%
```

A question passes when the top-ranked passage is from the expected source file and contains every expected keyword. This is a small, honest check on a 10-question set over a 4-document corpus — it means "retrieval works on these questions", not "this answers anything".

## How retrieval works

1. **Tokenize** — lowercase word tokens, a small stopword list removed.
2. **TF-IDF** — term frequency in the passage × inverse document frequency across passages (smoothed: `log((N+1)/(df+1)) + 1`).
3. **Cosine similarity** — the query vector against each passage vector; the highest scores win.

## Tests

```
PYTHONPATH=src python -m pytest -q
# 22 passed
```

The suite covers chunking, tokenization, TF-IDF ranking on crafted documents, the correct passage for 6 known questions, answer format and confidence, the evaluation (10/10), and the CLI end to end. No test touches the network.

## Project layout

```
docs/                  thesis-overview.md, paper.md, misconceptions.md, architecture.md
data/eval_qa.json      10 hand-written Q&A pairs (question, expected source, keywords)
src/rag_chatbot/
  chunker.py           Markdown -> headed passages (with source + section)
  retriever.py         TF-IDF + cosine similarity (stdlib only)
  answerer.py          extractive answers: quoted passages + confidence
  eval.py              evaluation on eval_qa.json
  cli.py               ask / eval subcommands
tests/
  test_rag_chatbot.py  22 tests
```

## Limitations

- **Small corpus** — 4 documents, about 20 passages. It can only answer what is written there.
- **Keyword-based** — TF-IDF matches words, not meaning. A paraphrased question with none of the corpus words scores nothing.
- **Extractive only** — it quotes; it cannot combine passages into a new sentence or reason across them.
- **No live model** — nothing here is a substitute for a real RAG system with embeddings and a generator; this is the retrieval half, built by hand to show how it works.

## License

MIT — see `LICENSE`.
