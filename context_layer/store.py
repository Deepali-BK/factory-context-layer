"""Read-only queries over the factory test-log database.

Kept separate from the MCP server so the logic can be unit-tested on its
own. Every function returns plain dicts that are safe to serialize back to
an agent.

The connection is opened read-only (SQLite URI mode=ro): the agent can
look things up but can never change a test record.
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing

from context_layer import DB_PATH

# Input validation: IDs follow fixed formats, so anything else is rejected
# before it reaches SQL. Queries are parameterized as well.
_RACK_RE = re.compile(r"^R-\d{3}$")
_LOT_RE = re.compile(r"^[A-Z]{3}-L\d{4}$")
_ERR_RE = re.compile(r"^ERR-\d{4}$")


def _check(value: str, pattern: re.Pattern, name: str) -> str:
    value = value.strip().upper()
    if not pattern.match(value):
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


def _connect(db_path: str | None = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def get_rack_history(rack_id: str, db_path: str | None = None) -> dict:
    """Build record, installed part lots, and every test run for one rack."""
    rack_id = _check(rack_id, _RACK_RE, "rack_id")
    with closing(_connect(db_path)) as con:
        rack = con.execute("SELECT * FROM racks WHERE rack_id = ?", (rack_id,)).fetchone()
        if rack is None:
            return {"rack_id": rack_id, "found": False}
        parts = con.execute(
            """SELECT rp.part_type, rp.lot_id, s.name AS supplier
               FROM rack_parts rp JOIN lots l ON l.lot_id = rp.lot_id
               JOIN suppliers s ON s.supplier_id = l.supplier_id
               WHERE rp.rack_id = ? ORDER BY rp.part_type""",
            (rack_id,),
        ).fetchall()
        runs = con.execute(
            "SELECT * FROM test_runs WHERE rack_id = ? ORDER BY started_at", (rack_id,)
        ).fetchall()
    return {
        "rack_id": rack_id,
        "found": True,
        "build": dict(rack),
        "parts": [dict(p) for p in parts],
        "test_runs": [dict(r) for r in runs],
    }


def find_failures(error_code: str, days: int = 30, db_path: str | None = None) -> dict:
    """All failed runs with this error code, plus a count per installed lot.

    The per-lot counts are what make lot clustering visible: if one lot
    shows up in most failures, that is the lead to follow (SOP-TH-014 step 4).
    """
    error_code = _check(error_code, _ERR_RE, "error_code")
    days = max(1, min(int(days), 365))
    with closing(_connect(db_path)) as con:
        latest = con.execute("SELECT MAX(started_at) FROM test_runs").fetchone()[0]
        runs = con.execute(
            """SELECT run_id, rack_id, station, test, started_at, max_cpu_temp_c,
                      fan_rpm_min, rail_12v_min, ecc_count
               FROM test_runs
               WHERE error_code = ? AND started_at >= datetime(?, ?)
               ORDER BY started_at""",
            (error_code, latest, f"-{days} days"),
        ).fetchall()
        lot_counts = con.execute(
            """SELECT rp.lot_id, rp.part_type, COUNT(DISTINCT t.rack_id) AS failed_racks
               FROM test_runs t JOIN rack_parts rp ON rp.rack_id = t.rack_id
               WHERE t.error_code = ? AND t.started_at >= datetime(?, ?)
               GROUP BY rp.lot_id, rp.part_type
               ORDER BY failed_racks DESC""",
            (error_code, latest, f"-{days} days"),
        ).fetchall()
    return {
        "error_code": error_code,
        "window_days": days,
        "failure_count": len(runs),
        "failures": [dict(r) for r in runs],
        "lots_in_failed_racks": [dict(l) for l in lot_counts],
    }


def trace_lot(lot_id: str, db_path: str | None = None) -> dict:
    """Every rack that used a lot, with its pass/fail status and failure codes."""
    lot_id = _check(lot_id, _LOT_RE, "lot_id")
    with closing(_connect(db_path)) as con:
        lot = con.execute(
            """SELECT l.*, s.name AS supplier FROM lots l
               JOIN suppliers s ON s.supplier_id = l.supplier_id WHERE l.lot_id = ?""",
            (lot_id,),
        ).fetchone()
        if lot is None:
            return {"lot_id": lot_id, "found": False}
        racks = con.execute(
            """SELECT r.rack_id, r.status, r.line, r.build_date,
                      GROUP_CONCAT(DISTINCT t.error_code) AS error_codes
               FROM rack_parts rp JOIN racks r ON r.rack_id = rp.rack_id
               LEFT JOIN test_runs t ON t.rack_id = r.rack_id AND t.result = 'fail'
               WHERE rp.lot_id = ? GROUP BY r.rack_id ORDER BY r.rack_id""",
            (lot_id,),
        ).fetchall()
    racks = [dict(r) for r in racks]
    failed = [r for r in racks if r["status"] == "failed"]
    return {
        "lot_id": lot_id,
        "found": True,
        "lot": dict(lot),
        "racks_built": len(racks),
        "racks_failed": len(failed),
        "failure_rate": round(len(failed) / len(racks), 3) if racks else 0.0,
        "racks": racks,
    }
