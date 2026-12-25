"""Part C.1: Knowledge-base loader and TF-IDF retriever for kb_articles.csv & kb_questions.csv."""
from __future__ import annotations

import csv
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class KBChunk:
    doc_id: str
    chunk_id: str
    title: str
    text: str
    tokens: tuple[str, ...]


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def load_kb_articles(data_dir: str = "data") -> list[KBChunk]:
    articles_path = Path(data_dir) / "kb_articles.csv"
    if not articles_path.exists():
        return []

    chunks: list[KBChunk] = []
    with articles_path.open(encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            article_id = str(row.get("article_id") or f"K{idx+1:02d}").strip()
            title = str(row.get("title") or article_id).strip()
            text = str(row.get("text") or "").strip()
            body = f"{title}. {text}".strip()
            toks = tuple(_tokenize(body))
            if toks:
                chunks.append(
                    KBChunk(
                        doc_id=articles_path.name,
                        chunk_id=article_id,
                        title=title,
                        text=text,
                        tokens=toks,
                    )
                )
    return chunks


def load_kb_questions(data_dir: str = "data") -> list[dict[str, str]]:
    questions_path = Path(data_dir) / "kb_questions.csv"
    if not questions_path.exists():
        return []

    rows: list[dict[str, str]] = []
    with questions_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "question_id": str(row.get("question_id") or "").strip(),
                    "question": str(row.get("question") or "").strip(),
                    "gold_article_id": str(row.get("gold_article_id") or "").strip(),
                }
            )
    return rows


class KnowledgeBaseRetriever:
    """Lightweight TF-IDF retriever over kb_articles.csv."""

    def __init__(self, chunks: Iterable[KBChunk]) -> None:
        self.chunks: list[KBChunk] = list(chunks)
        n_docs = max(1, len(self.chunks))
        df: Counter[str] = Counter()
        for ch in self.chunks:
            for tok in set(ch.tokens):
                df[tok] += 1

        self.idf: dict[str, float] = {
            tok: math.log((1.0 + n_docs) / (1.0 + count)) + 1.0
            for tok, count in df.items()
        }
        self._doc_weights: list[dict[str, float]] = []
        self._doc_norms: list[float] = []

        for ch in self.chunks:
            tf = Counter(ch.tokens)
            weights = {tok: (cnt / max(1, len(ch.tokens))) * self.idf[tok] for tok, cnt in tf.items()}
            norm = math.sqrt(sum(v * v for v in weights.values())) or 1.0
            self._doc_weights.append(weights)
            self._doc_norms.append(norm)

    @classmethod
    def from_data_dir(cls, data_dir: str = "data") -> "KnowledgeBaseRetriever":
        return cls(load_kb_articles(data_dir))

    def retrieve(self, query: str, top_k: int = 2) -> list[dict[str, Any]]:
        if not self.chunks or top_k <= 0:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        q_tf = Counter(q_tokens)
        q_weights = {tok: (cnt / len(q_tokens)) * self.idf.get(tok, 1.0) for tok, cnt in q_tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_weights.values())) or 1.0

        scored: list[tuple[float, KBChunk]] = []
        for ch, d_weights, d_norm in zip(self.chunks, self._doc_weights, self._doc_norms):
            dot = sum(w * d_weights.get(tok, 0.0) for tok, w in q_weights.items())
            score = dot / (q_norm * d_norm)
            if score > 0.0:
                scored.append((score, ch))

        scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        return [
            {
                "article_id": ch.chunk_id,
                "doc_id": ch.doc_id,
                "title": ch.title,
                "score": round(float(score), 4),
                "text": ch.text,
            }
            for score, ch in scored[:top_k]
        ]
