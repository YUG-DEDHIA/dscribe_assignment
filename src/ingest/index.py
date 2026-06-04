"""DocumentIndex: in-memory store the agent's tools read from.

Holds the OCRed and classified pages and exposes simple search/read operations.
We use plain keyword matching here (fast, deterministic, easy to trace). For a
real system you'd swap in BM25 or embeddings — the tool surface stays the same.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .classifier import ClassifiedPage


@dataclass
class PageHit:
    page_number: int
    doc_type: str
    snippet: str
    score: float


class DocumentIndex:
    def __init__(self, pages: list[ClassifiedPage]):
        self.pages = pages
        self._by_page = {p.page_number: p for p in pages}

    @property
    def page_count(self) -> int:
        return len(self.pages)

    def doc_types_summary(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for p in self.pages:
            out.setdefault(p.doc_type, []).append(p.page_number)
        return out

    # ---- read --------------------------------------------------------------

    def read_page(self, page: int) -> Optional[ClassifiedPage]:
        return self._by_page.get(page)

    def read_pages_of_type(self, doc_type: str, limit: int = 20) -> list[ClassifiedPage]:
        return [p for p in self.pages if p.doc_type == doc_type][:limit]

    # ---- search ------------------------------------------------------------

    def search(self, query: str, top_k: int = 8, doc_type: Optional[str] = None) -> list[PageHit]:
        terms = [t.lower() for t in re.findall(r"[a-zA-Z0-9/.+%-]{2,}", query) if t.lower() not in _STOP]
        if not terms:
            return []
        hits: list[PageHit] = []
        for p in self.pages:
            if doc_type and p.doc_type != doc_type:
                continue
            tlc = p.text.lower()
            score = 0.0
            for term in terms:
                # count occurrences, weight long terms higher
                c = tlc.count(term)
                if c:
                    score += c * (1 + 0.1 * len(term))
            if score > 0:
                hits.append(PageHit(
                    page_number=p.page_number,
                    doc_type=p.doc_type,
                    snippet=_snippet(p.text, terms),
                    score=score,
                ))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]


_STOP = {"the", "and", "for", "with", "from", "about", "this", "that", "what",
         "when", "where", "which", "patient", "of", "in", "on", "to", "a", "an",
         "is", "are", "was", "were", "be", "by", "or"}


def _snippet(text: str, terms: list[str], window: int = 120) -> str:
    tlc = text.lower()
    idx = -1
    for t in terms:
        i = tlc.find(t)
        if i >= 0 and (idx < 0 or i < idx):
            idx = i
    if idx < 0:
        return text[:240]
    start = max(0, idx - window // 2)
    end = min(len(text), idx + window // 2)
    s = text[start:end].replace("\n", " ")
    if start > 0:
        s = "…" + s
    if end < len(text):
        s = s + "…"
    return s
