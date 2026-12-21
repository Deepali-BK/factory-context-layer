"""Shared fixtures. Builds the synthetic data + index on first run if missing."""

import subprocess
import sys

import pytest

from context_layer import DB_PATH, INDEX_DIR


def _ensure_built() -> None:
    if not DB_PATH.exists():
        subprocess.run([sys.executable, "-m", "context_layer.data_gen"], check=True)
    if not (INDEX_DIR / "chunks.jsonl").exists():
        subprocess.run([sys.executable, "-m", "context_layer.ingest"], check=True)


@pytest.fixture(scope="session")
def retriever():
    # One instance for the whole session: embedded Qdrant allows only one
    # open client per folder, and loading the models takes a few seconds.
    _ensure_built()
    from context_layer.retrieval import HybridRetriever

    r = HybridRetriever()
    yield r
    r.qdrant.close()


@pytest.fixture(scope="session", autouse=True)
def built_data():
    _ensure_built()
