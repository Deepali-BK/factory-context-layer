"""Hybrid retrieval over SOPs, specs and past failure tickets.

Pipeline:
    query
      -> permission filter (user roles vs each chunk's ACL), applied BEFORE ranking
      -> BM25 (sparse)  : exact tokens like ERR-4417, FAN-L2291, 0.6 Nm
      -> dense (Qdrant) : meaning, e.g. "fans spinning slow" ~ "low tachometer"
      -> reciprocal rank fusion (k=60)
      -> cross-encoder rerank of the fused shortlist
      -> diversity cap: at most 2 hits per document / per error code's tickets
      -> top-k hits, each carrying doc_id + section for citations

`mode` lets the eval script compare stages: "bm25", "dense", "hybrid",
"hybrid_rerank".

Models (override with env vars):
    EMBED_MODEL  = sentence-transformers bi-encoder (default BAAI/bge-small-en-v1.5)
    RERANK_MODEL = cross-encoder (default BAAI/bge-reranker-base). Set to "none" to skip.
Qdrant runs embedded on disk under data/index/qdrant (no server).
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from context_layer import INDEX_DIR

logger = logging.getLogger(__name__)

COLLECTION = "factory_docs"
RRF_K = 60
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-base"
# CPU on purpose: the corpus is tiny, results are reproducible, and recent torch
# Metal (MPS) kernels fail on older macOS versions.
DEVICE = os.getenv("TORCH_DEVICE", "cpu")

# Keep IDs like ERR-4417 / FAN-L2291 / SOP-TH-014 as one token, and also
# index their parts so "4417" alone still matches.
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in _TOKEN_RE.findall(text.lower()):
        tokens.append(tok)
        if "-" in tok:
            tokens.extend(p for p in tok.split("-") if p)
    return tokens


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    doc_type: str  # sop | spec | ticket | contract
    acl: list[str]
    text: str

    def citation(self) -> str:
        return f"{self.doc_id} / {self.section}"

    def group(self) -> str:
        """Near-duplicate group: one document, or all tickets for one error code
        (past tickets for the same error mostly repeat the same fix)."""
        return f"ticket:{self.section}" if self.doc_type == "ticket" else self.doc_id


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict = field(default_factory=dict)  # stage -> rank, for explaining results

    def to_dict(self) -> dict:
        return {
            "citation": self.chunk.citation(),
            "doc_id": self.chunk.doc_id,
            "section": self.chunk.section,
            "doc_type": self.chunk.doc_type,
            "score": round(float(self.score), 4),
            "ranks": self.ranks,
            "text": self.chunk.text,
        }


# --------------------------------------------------------------------------
# Embedding and reranking models
# --------------------------------------------------------------------------


class Embedder:
    """sentence-transformers bi-encoder. The model name is saved with the index
    so queries are always embedded with the same model as the documents."""

    backend = "st"

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or os.getenv("EMBED_MODEL", DEFAULT_EMBED_MODEL)
        self.model = SentenceTransformer(self.model_name, device=DEVICE)

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float32)

    def save(self, path: Path) -> None:
        meta = {"backend": self.backend, "model": self.model_name}
        (path / "embedder.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, path: Path) -> "Embedder":
        meta = json.loads((path / "embedder.json").read_text())
        return cls(meta["model"])


def load_reranker():
    name = os.getenv("RERANK_MODEL", DEFAULT_RERANK_MODEL)
    if name.lower() == "none":
        return None
    try:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(name, device=DEVICE)
    except Exception as e:  # model download blocked, etc.
        logger.warning("Reranker unavailable (%s); hybrid_rerank falls back to hybrid", e)
        return None


# --------------------------------------------------------------------------
# Vector store
# --------------------------------------------------------------------------


def qdrant_client(index_dir: Path = INDEX_DIR):
    """Embedded Qdrant, persisted on disk. Only one process can open it at a time."""
    from qdrant_client import QdrantClient

    return QdrantClient(path=str(Path(index_dir) / "qdrant"))


# --------------------------------------------------------------------------
# Retriever
# --------------------------------------------------------------------------


class HybridRetriever:
    def __init__(self, index_dir: Path = INDEX_DIR, rerank: bool = True):
        self.index_dir = Path(index_dir)
        with open(self.index_dir / "chunks.jsonl") as f:
            self.chunks = [Chunk(**json.loads(line)) for line in f]
        self.by_id = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        self.bm25 = BM25Okapi([tokenize(self._index_text(c)) for c in self.chunks])
        self.embedder = Embedder.load(self.index_dir)
        self.qdrant = qdrant_client(self.index_dir)
        self.reranker = load_reranker() if rerank else None

    @staticmethod
    def _index_text(c: Chunk) -> str:
        return f"{c.title}\n{c.section}\n{c.text}"

    def _allowed(self, roles: set[str]) -> np.ndarray:
        return np.array([bool(roles & set(c.acl)) for c in self.chunks])

    # -- individual stages ------------------------------------------------

    def bm25_search(self, query: str, roles: set[str], n: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        scores = np.where(self._allowed(roles), scores, -np.inf)
        order = np.argsort(-scores)
        return [int(i) for i in order[:n] if np.isfinite(scores[i]) and scores[i] > 0]

    def dense_search(self, query: str, roles: set[str], n: int) -> list[int]:
        from qdrant_client import models

        qvec = self.embedder.encode([query])[0].tolist()
        res = self.qdrant.query_points(
            collection_name=COLLECTION,
            query=qvec,
            limit=n,
            # ACL as a pre-filter inside the vector search, not a post-filter.
            query_filter=models.Filter(
                must=[models.FieldCondition(key="acl", match=models.MatchAny(any=sorted(roles)))]
            ),
            with_payload=["chunk_id"],
        )
        return [self.by_id[p.payload["chunk_id"]] for p in res.points]

    @staticmethod
    def rrf(rankings: dict[str, list[int]], k: int = RRF_K) -> list[tuple[int, float, dict]]:
        """Reciprocal rank fusion: score = sum over lists of 1 / (k + rank)."""
        scores: dict[int, float] = {}
        ranks: dict[int, dict] = {}
        for stage, ids in rankings.items():
            for rank, idx in enumerate(ids, start=1):
                scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
                ranks.setdefault(idx, {})[stage] = rank
        fused = sorted(scores.items(), key=lambda x: -x[1])
        return [(idx, s, ranks[idx]) for idx, s in fused]

    @staticmethod
    def diversify(hits: list[Hit], k: int, max_per_group: int) -> list[Hit]:
        """Walk hits in rank order, keeping at most max_per_group per group."""
        seen: dict[str, int] = {}
        out = []
        for h in hits:
            g = h.chunk.group()
            if seen.get(g, 0) < max_per_group:
                seen[g] = seen.get(g, 0) + 1
                out.append(h)
            if len(out) == k:
                break
        return out

    # -- public API -------------------------------------------------------

    def search(
        self,
        query: str,
        roles: list[str] | set[str],
        k: int = 5,
        mode: str = "hybrid_rerank",
        candidates: int = 30,
        max_per_group: int = 2,
    ) -> list[Hit]:
        roles = {r.strip().lower() for r in roles}
        if mode == "bm25":
            ids = self.bm25_search(query, roles, candidates)
            hits = [Hit(self.chunks[i], 1.0 / (RRF_K + r), {"bm25": r}) for r, i in enumerate(ids, 1)]
            return self.diversify(hits, k, max_per_group)
        if mode == "dense":
            ids = self.dense_search(query, roles, candidates)
            hits = [Hit(self.chunks[i], 1.0 / (RRF_K + r), {"dense": r}) for r, i in enumerate(ids, 1)]
            return self.diversify(hits, k, max_per_group)

        fused = self.rrf(
            {
                "bm25": self.bm25_search(query, roles, candidates),
                "dense": self.dense_search(query, roles, candidates),
            }
        )
        hits = [Hit(self.chunks[i], s, r) for i, s, r in fused[:candidates]]

        if mode == "hybrid_rerank" and self.reranker is not None and hits:
            pairs = [(query, self._index_text(h.chunk)) for h in hits]
            ce = self.reranker.predict(pairs)
            for h, s in zip(hits, ce):
                h.score = float(s)
            hits.sort(key=lambda h: -h.score)
            for r, h in enumerate(hits, 1):
                h.ranks["rerank"] = r
        return self.diversify(hits, k, max_per_group)
