"""Factory context layer: RAG + structured lookups for a server-manufacturing
quality use case, exposed to agents over MCP. All data is SYNTHETIC."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", DATA_DIR / "index"))
DB_PATH = Path(os.getenv("TEST_LOG_DB", DATA_DIR / "test_logs.db"))
