"""Chunk the factory corpus, embed it, and load it into Qdrant + a BM25 corpus file.

Sources:
  data/docs/*.md        SOPs, specs, contracts (front matter gives doc_id, acl, ...)
  data/tickets.jsonl    CLOSED failure tickets become searchable history.
                        Open tickets are excluded: they have no root cause yet,
                        and the demo query is one of them.

Chunking: one chunk per "## " section, prefixed with the document title so
every chunk stands alone. Section headings become the citation anchor.

Usage:
    uv run python -m context_layer.ingest    # embedded Qdrant under data/index/qdrant
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from context_layer import DATA_DIR, INDEX_DIR
from context_layer.retrieval import COLLECTION, Chunk, Embedder, load_reranker, qdrant_client


def parse_front_matter(text: str) -> tuple[dict, str]:
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
    if not m:
        return {}, text
    meta = dict(line.split(": ", 1) for line in m.group(1).splitlines() if ": " in line)
    return meta, m.group(2)


def chunk_doc(path: Path) -> list[Chunk]:
    meta, body = parse_front_matter(path.read_text())
    acl = [a.strip() for a in meta.get("acl", "engineering").split(",")]
    chunks = []
    for i, sec in enumerate(re.split(r"\n(?=## )", body)):
        lines = sec.strip().splitlines()
        if not lines or lines[0].startswith("# "):  # skip the H1 title block
            continue
        heading = lines[0].lstrip("# ").strip()
        text = "\n".join(lines[1:]).strip()
        chunks.append(
            Chunk(
                chunk_id=f"{meta['doc_id']}#{i}",
                doc_id=meta["doc_id"],
                title=meta["title"],
                section=heading,
                doc_type=meta.get("doc_type", "sop"),
                acl=acl,
                text=f"{meta['title']}. {heading}. {text}",
            )
        )
    return chunks


def chunk_tickets(path: Path) -> list[Chunk]:
    chunks = []
    for line in path.read_text().splitlines():
        t = json.loads(line)
        if t["status"] != "closed":
            continue
        text = (
            f"Ticket {t['ticket_id']} on rack {t['rack_id']}, {t['error_code']} at station {t['station']}. "
            f"Symptom: {t['symptom']}. Root cause: {t['root_cause']}. Fix: {t['fix']}. "
            f"Procedure: {t['linked_sop']}."
        )
        chunks.append(
            Chunk(
                chunk_id=t["ticket_id"],
                doc_id=t["ticket_id"],
                title=f"Failure ticket {t['ticket_id']}",
                section=t["error_code"],
                doc_type="ticket",
                acl=["engineering", "quality"],
                text=text,
            )
        )
    return chunks


def main() -> None:
    from qdrant_client import models

    chunks = [c for p in sorted((DATA_DIR / "docs").glob("*.md")) for c in chunk_doc(p)]
    chunks += chunk_tickets(DATA_DIR / "tickets.jsonl")

    if INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)
    INDEX_DIR.mkdir(parents=True)

    with open(INDEX_DIR / "chunks.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps(c.__dict__) + "\n")

    texts = [f"{c.title}\n{c.section}\n{c.text}" for c in chunks]
    embedder = Embedder()
    vecs = embedder.encode(texts)
    embedder.save(INDEX_DIR)

    client = qdrant_client(INDEX_DIR)
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=vecs.shape[1], distance=models.Distance.COSINE),
    )
    client.upsert(
        COLLECTION,
        points=[
            models.PointStruct(
                id=i,
                vector=v.tolist(),
                payload={"chunk_id": c.chunk_id, "doc_id": c.doc_id, "doc_type": c.doc_type, "acl": c.acl},
            )
            for i, (c, v) in enumerate(zip(chunks, vecs))
        ],
    )
    client.close()
    n_docs = len({c.doc_id for c in chunks if c.doc_type != "ticket"})
    n_tix = sum(c.doc_type == "ticket" for c in chunks)
    print(f"indexed {len(chunks)} chunks ({n_docs} docs, {n_tix} tickets), "
          f"embedder={embedder.backend} ({embedder.model_name}), dim={vecs.shape[1]}, dir={INDEX_DIR}")
    # Load the reranker once here so the model is downloaded at build time,
    # not on the first query.
    reranker = load_reranker()
    print(f"reranker={reranker.model.name_or_path if reranker else 'none'} loaded={reranker is not None}")


if __name__ == "__main__":
    main()
