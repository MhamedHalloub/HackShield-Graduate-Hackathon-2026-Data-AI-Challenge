"""Contract reasoner support: section-aware clause index with lexical retrieval.

Clauses are split on their headings (``## Clause C-xx - Title``), so a
citation always maps to one complete clause. Retrieval is BM25 over clause
text with a light query expansion (FR/EN synonyms). Exclusion wording
("excluded", "does not") is detected per clause so that negation is explicit
instead of being lost in an embedding.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import vocab

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "data" / "synthetic-dataset" / "contracts" / "auto-policy-synthetic.md"

EXPANSION = {
    "collision": ["collision", "impact", "choc"], "mechanical": ["mechanical", "failure", "engine", "panne"],
    "missing": ["missing", "evidence", "requirement"], "fraud": ["fraud", "contradictions", "review"],
    "deductible": ["deductible", "franchise", "subtracted"],
}
STOP = set("the a an of is are be by when and or to in it its this that with not does""".split())


@dataclass(frozen=True)
class Clause:
    clause_id: str
    title: str
    text: str
    exclusion: bool

    @property
    def tokens(self) -> list[str]:
        return _tok(f"{self.title} {self.text}")


def _tok(s: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9_]+", vocab.fold(s)) if t not in STOP]


class ClauseIndex:
    def __init__(self, clauses: list[Clause], source: str):
        self.clauses = {c.clause_id: c for c in clauses}
        self.source = source
        self._docs = [c.tokens for c in clauses]
        self._ids = [c.clause_id for c in clauses]
        self._df = Counter(t for d in self._docs for t in set(d))
        self._avg = sum(map(len, self._docs)) / max(1, len(self._docs))

    @classmethod
    def from_markdown(cls, path: Path = DEFAULT_CONTRACT) -> "ClauseIndex":
        text = Path(path).read_text(encoding="utf-8")
        parts = re.split(r"^##\s+Clause\s+", text, flags=re.MULTILINE)[1:]
        clauses = []
        for part in parts:
            head, _, body = part.partition("\n")
            m = re.match(r"(C-\d+)\s*[-:]\s*(.*)", head.strip())
            if not m:
                continue
            body = body.strip()
            excl = bool(re.search(r"\bexclu(ded|s|sion)?\b|\bnot covered\b|\bnon couvert", vocab.fold(body)))
            clauses.append(Clause(m.group(1), m.group(2).strip(), body, excl))
        return cls(clauses, source=str(Path(path).name))

    def __contains__(self, clause_id: str) -> bool:
        return clause_id in self.clauses

    def get(self, clause_id: str) -> Clause | None:
        return self.clauses.get(clause_id)

    def search(self, query: str, k: int = 3, k1: float = 1.5, b: float = 0.75) -> list[tuple[str, float]]:
        q = _tok(query)
        for key, words in EXPANSION.items():
            if key in q:
                q += words
        n = len(self._docs)
        scores = []
        for cid, doc in zip(self._ids, self._docs):
            tf = Counter(doc)
            s = 0.0
            for t in set(q):
                if t not in tf:
                    continue
                idf = math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(doc) / self._avg))
            scores.append((cid, round(s, 3)))
        return sorted(scores, key=lambda x: -x[1])[:k]

    def retrieve_for(self, topic: str, expected: str) -> dict:
        """Retrieve clauses for a topic and record whether the clause the rule
        engine wants to cite is actually retrieved (citation validation level 3)."""
        hits = self.search(topic)
        return {"query": topic, "hits": hits, "expected": expected,
                "retrieved": expected in [h[0] for h in hits]}
