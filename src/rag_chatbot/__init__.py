"""Extractive TF-IDF question answering over a small document corpus.

This package retrieves passages verbatim. It does not generate text,
does not call any language model, and needs no API key or network.
"""

from .chunker import Passage, load_corpus
from .retriever import Retriever
from .answerer import Answer, answer_question

__all__ = ["Passage", "load_corpus", "Retriever", "Answer", "answer_question"]
__version__ = "0.1.0"
