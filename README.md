# factory-context-layer

An enterprise **context layer** for a server-manufacturing quality use case: hybrid RAG over SOPs, specs and
past failure tickets, combined with structured lookups over factory test logs, and exposed to AI agents
through MCP.

> **All data in this repository is synthetic.** Racks, part lots, suppliers, test runs, tickets and documents
> are generated from a fixed seed by `context_layer/data_gen.py`. No real company, product or customer data is used.

## The problem

A rack fails burn-in with `ERR-4417`. To decide what to do, an engineer (or an agent) needs three kinds of context
at once:

- **Structured facts**: which part lots are in this rack, and how racks built with those lots have done.
- **Procedures**: the current SOP for this error code, plus the relevant spec limits.
- **History**: how similar failures were fixed before.

They also need to see only what their role is allowed to see. A supplier contract should never reach an
engineering agent.

The synthetic dataset supports exactly this story. Fan lot `FAN-L2291` has a planted bearing defect: 13 racks
failed with `ERR-4417`, all of them built with that lot, and 14 of the 16 racks that used it failed.

## What works today

| Component | File | What it does |
|---|---|---|
| Data generator | `context_layer/data_gen.py` | Seeded synthetic racks, lots, test runs, tickets and 8 documents (SOPs, a spec, a restricted supplier contract) |
| Structured store | `context_layer/store.py` | Read-only SQLite queries: rack history, failures by error code with lot clustering, lot trace. IDs are validated and SQL is parameterized |
| Ingestion | `context_layer/ingest.py` | Splits each document into one chunk per section; closed tickets become searchable history; embeds the chunks and loads them into embedded Qdrant |
| Retrieval | `context_layer/retrieval.py` | ACL pre-filter, then BM25 + dense search, RRF fusion (k=60), cross-encoder rerank, and a cap on near-duplicates |

### Retrieval pipeline

```mermaid
flowchart LR
    Q[Query + caller roles] --> ACL[ACL pre-filter]
    ACL --> BM25[BM25<br/>exact IDs: ERR-4417, FAN-L2291]
    ACL --> DENSE[Dense: bge-small-en-v1.5<br/>meaning: 'fans spinning slow']
    BM25 --> RRF[Reciprocal rank fusion k=60]
    DENSE --> RRF
    RRF --> RR[Cross-encoder rerank<br/>bge-reranker-base]
    RR --> DIV[Diversity cap<br/>max 2 per doc / error code]
    DIV --> OUT[Top-k hits with citations]
```

Design choices:

- **Hybrid search.** BM25 catches exact identifiers that embeddings blur. Dense search catches paraphrases that
  share no keywords with the documents.
- **ACL as a pre-filter.** Permissions are applied *before* ranking, both in BM25 and inside the Qdrant query,
  so restricted text never enters the candidate set.
- **Diversity cap.** A dozen past tickets for the same error code repeat the same fix. Without a cap they crowd
  the SOP out of the top results.
- **Local and reproducible.** No Docker. Qdrant runs embedded on disk, and the models run on CPU.

## Quick start

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is installed by uv if needed.

```bash
uv sync
uv run python -m context_layer.data_gen   # writes data/test_logs.db, data/tickets.jsonl, data/docs/
uv run python -m context_layer.ingest     # builds data/index/ (downloads the models on first run)
uv run pytest -v
```

Try the structured store:

```bash
uv run python -c "from context_layer import store; r = store.trace_lot('FAN-L2291'); print(r['racks_failed'], 'of', r['racks_built'], 'racks failed')"
```

The `data/` folder is generated and not committed. The tests build it automatically if it is missing.

## Tests

`tests/test_phase1_port.py` checks the demo story end to end:

- `find_failures("ERR-4417")` returns 13 failures, all of them sharing lot `FAN-L2291`.
- `trace_lot("FAN-L2291")` shows 14 of 16 racks failed.
- "Rack failed burn-in with ERR-4417" returns `SOP-TH-014` in the top 3.
- The `engineering` role never receives the `SQA-KESTREL` supplier contract in any retrieval mode.
- Malformed IDs, including an SQL injection attempt, are rejected.

## Roadmap

- [x] **Phase 1**: port the data generator, store and hybrid retriever; tests
- [ ] **Phase 2**: provenance and freshness (document versions, owners, effective dates; superseded docs excluded; citations like `SOP-TH-014 v2 §5`)
- [ ] **Phase 3**: `get_context()` builds one token-budgeted context pack from extracted entities, structured facts and documents, and logs every request for audit
- [ ] **Phase 4**: an MCP server (FastMCP, stdio) where roles come from the server's environment, never from the LLM
- [ ] **Phase 5**: evals (recall@5, MRR, nDCG@5 per retrieval mode, plus ACL-leak and freshness checks)
- [ ] **Phase 6**: an LLM demo with cited answers, and production notes

## Project layout

```
context_layer/   the library (data generation, store, ingestion, retrieval)
tests/           pytest suite
data/            generated at runtime, git-ignored
```
