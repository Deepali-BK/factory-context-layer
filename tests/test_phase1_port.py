"""Phase 1: the ported store and retriever reproduce the demo story."""

import pytest

from context_layer import store

DEMO_QUERY = "Rack failed burn-in with ERR-4417"


def test_find_failures_err4417_all_share_fan_lot():
    res = store.find_failures("ERR-4417")
    assert res["failure_count"] == 13
    failed_racks = {f["rack_id"] for f in res["failures"]}
    top_lot = res["lots_in_failed_racks"][0]
    assert top_lot["lot_id"] == "FAN-L2291"
    assert top_lot["failed_racks"] == len(failed_racks) == 13  # every failed rack has it


def test_trace_lot_fan_l2291():
    res = store.trace_lot("FAN-L2291")
    assert res["found"]
    assert (res["racks_failed"], res["racks_built"]) == (14, 16)


def test_store_rejects_malformed_ids():
    with pytest.raises(ValueError):
        store.trace_lot("FAN-L2291'; DROP TABLE lots;--")
    with pytest.raises(ValueError):
        store.find_failures("4417")


def test_embedder_is_sentence_transformers(retriever):
    assert retriever.embedder.backend == "st"
    assert retriever.embedder.model_name == "BAAI/bge-small-en-v1.5"
    assert retriever.reranker is not None  # bge-reranker-base loaded


def test_retrieval_puts_sop_th_014_in_top3(retriever):
    hits = retriever.search(DEMO_QUERY, roles=["quality"], k=3)
    assert "SOP-TH-014" in [h.chunk.doc_id for h in hits]


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid", "hybrid_rerank"])
def test_engineering_never_sees_supplier_contract(retriever, mode):
    # Queries that would pull the Kestrel contract if the ACL were ignored.
    for q in ["Kestrel Thermal supplier quality agreement chargebacks",
              "lot quarantine notice response time", DEMO_QUERY]:
        hits = retriever.search(q, roles=["engineering"], k=100, mode=mode,
                                   candidates=100, max_per_group=100)
        assert all(h.chunk.doc_id != "SQA-KESTREL" for h in hits)


def test_procurement_can_see_supplier_contract(retriever):
    # Sanity check that the ACL test above is not passing vacuously.
    hits = retriever.search("Kestrel chargebacks", roles=["procurement"], k=3)
    assert hits and hits[0].chunk.doc_id == "SQA-KESTREL"
