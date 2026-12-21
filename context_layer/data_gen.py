"""Generate the synthetic factory dataset used by the quality diagnostic demo.

Everything here is SYNTHETIC and labeled as such. It models a server
rack integration line: suppliers ship part lots, lots are installed into
racks, racks run through test stations (burn-in, thermal, memory, PSU,
network, firmware), and failures get triaged into tickets.

A few root causes are planted on purpose so the demo has a real story:
  * Fan lot FAN-L2291 (Kestrel Thermal) has weak bearings -> ERR-4417
    thermal throttling during burn-in.
  * DIMM lot MEM-L0716 has a marginal batch -> ERR-2203 ECC errors.
  * PSU lot PSU-L1180 droops under load -> ERR-3109.
Rack R-014 failed burn-in with ERR-4417 and has an open ticket: it is
the demo query.

Usage:
    uv run python -m context_layer.data_gen          # writes to ./data
Writes:
    data/test_logs.db      SQLite: suppliers, lots, racks, rack_parts, test_runs
    data/tickets.jsonl     past failure tickets
    data/docs/*.md         SOPs, test specs, a supplier agreement (restricted)
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from context_layer import DATA_DIR

SEED = 7
START = datetime(2026, 9, 1, 6, 0)

SUPPLIERS = [
    ("SUP-KT", "Kestrel Thermal", "fan"),
    ("SUP-NF", "Northfield Cooling", "fan"),
    ("SUP-AM", "Arcadia Memory", "dimm"),
    ("SUP-VM", "Vantage Memory", "dimm"),
    ("SUP-HP", "Helix Power", "psu"),
    ("SUP-OP", "Orion Power", "psu"),
    ("SUP-LN", "Lumen Networks", "nic"),
    ("SUP-CS", "Cobalt Silicon", "cpu"),
]

# lot_id, part_type, supplier_id, defect (None = healthy)
LOTS = [
    ("FAN-L2291", "fan", "SUP-KT", "bearing"),
    ("FAN-L2304", "fan", "SUP-KT", None),
    ("FAN-L1877", "fan", "SUP-NF", None),
    ("MEM-L0716", "dimm", "SUP-AM", "ecc"),
    ("MEM-L0731", "dimm", "SUP-AM", None),
    ("MEM-L0502", "dimm", "SUP-VM", None),
    ("PSU-L1180", "psu", "SUP-HP", "droop"),
    ("PSU-L1192", "psu", "SUP-HP", None),
    ("PSU-L0943", "psu", "SUP-OP", None),
    ("NIC-L3310", "nic", "SUP-LN", None),
    ("NIC-L3325", "nic", "SUP-LN", None),
    ("CPU-L5501", "cpu", "SUP-CS", None),
    ("CPU-L5517", "cpu", "SUP-CS", None),
]

ERRORS = {
    "ERR-4417": ("thermal", "CPU thermal throttling during burn-in"),
    "ERR-2203": ("memory", "Correctable ECC error rate above threshold"),
    "ERR-3109": ("psu", "12V rail droop under full load"),
    "ERR-5521": ("network", "NIC link flap during traffic test"),
    "ERR-6012": ("firmware", "BMC firmware version mismatch vs baseline"),
}

STATIONS = ["BI-01", "BI-02", "TH-01", "MEM-01", "PSU-01", "NET-01", "FW-01"]
TESTS = [  # test name, station prefix, error it can raise
    ("burn_in", "BI", "ERR-4417"),
    ("thermal_soak", "TH", "ERR-4417"),
    ("memory_stress", "MEM", "ERR-2203"),
    ("psu_load", "PSU", "ERR-3109"),
    ("network_traffic", "NET", "ERR-5521"),
    ("firmware_audit", "FW", "ERR-6012"),
]

N_RACKS = 60
DEMO_RACK = "R-014"


def pick_lot(rng: random.Random, part: str, bias_defective: float = 0.0) -> str:
    lots = [l for l in LOTS if l[1] == part]
    bad = [l for l in lots if l[3]]
    if bad and rng.random() < bias_defective:
        return bad[0][0]
    return rng.choice([l for l in lots if not l[3]])[0]


def build_db(path: Path, rng: random.Random) -> list[dict]:
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    cur = con.cursor()
    cur.executescript(
        """
        CREATE TABLE suppliers (supplier_id TEXT PRIMARY KEY, name TEXT, part_type TEXT);
        CREATE TABLE lots (lot_id TEXT PRIMARY KEY, part_type TEXT, supplier_id TEXT,
                           received_date TEXT, qty INTEGER);
        CREATE TABLE racks (rack_id TEXT PRIMARY KEY, build_date TEXT, line TEXT,
                            customer_sku TEXT, status TEXT);
        CREATE TABLE rack_parts (rack_id TEXT, lot_id TEXT, part_type TEXT, slot TEXT);
        CREATE TABLE test_runs (run_id TEXT PRIMARY KEY, rack_id TEXT, station TEXT,
                                test TEXT, started_at TEXT, duration_min INTEGER,
                                result TEXT, error_code TEXT, max_cpu_temp_c REAL,
                                fan_rpm_min INTEGER, rail_12v_min REAL, ecc_count INTEGER);
        """
    )
    cur.executemany("INSERT INTO suppliers VALUES (?,?,?)", SUPPLIERS)
    for i, (lot_id, part, sup, _) in enumerate(LOTS):
        cur.execute(
            "INSERT INTO lots VALUES (?,?,?,?,?)",
            (lot_id, part, sup, (START - timedelta(days=20 - i)).date().isoformat(), rng.choice([200, 400, 800])),
        )

    failures: list[dict] = []
    run_n = 0
    for r in range(1, N_RACKS + 1):
        rack_id = f"R-{r:03d}"
        build = START + timedelta(hours=8 * r)
        line = rng.choice(["L1", "L2", "L3"])
        sku = rng.choice(["ZX8-GPU", "ZX8-GPU", "ZC2-CPU"])
        # Make the planted defects show up often enough to be findable.
        parts = {
            "fan": pick_lot(rng, "fan", 0.9 if rack_id == DEMO_RACK else 0.15),
            "dimm": pick_lot(rng, "dimm", 0.12),
            "psu": pick_lot(rng, "psu", 0.1),
            "nic": pick_lot(rng, "nic"),
            "cpu": pick_lot(rng, "cpu"),
        }
        if rack_id == DEMO_RACK:
            parts["fan"] = "FAN-L2291"
        for part, lot in parts.items():
            cur.execute("INSERT INTO rack_parts VALUES (?,?,?,?)", (rack_id, lot, part, f"{part}-0"))

        status = "passed"
        t = build
        for test, prefix, err in TESTS:
            run_n += 1
            station = rng.choice([s for s in STATIONS if s.startswith(prefix)])
            temp = round(rng.uniform(68, 82), 1)
            rpm = rng.randint(9800, 12500)
            rail = round(rng.uniform(11.85, 12.1), 2)
            ecc = rng.randint(0, 4)
            fail = False
            if err == "ERR-4417" and parts["fan"] == "FAN-L2291":
                rpm = rng.randint(5200, 7400)
                temp = round(rng.uniform(96, 103), 1)
                fail = rng.random() < (1.0 if rack_id == DEMO_RACK else 0.7)
            elif err == "ERR-2203" and parts["dimm"] == "MEM-L0716":
                ecc = rng.randint(140, 600)
                fail = rng.random() < 0.6
            elif err == "ERR-3109" and parts["psu"] == "PSU-L1180":
                rail = round(rng.uniform(11.2, 11.5), 2)
                fail = rng.random() < 0.65
            elif err in ("ERR-5521", "ERR-6012"):
                fail = rng.random() < 0.04  # rare, no single bad lot
            result = "fail" if fail else "pass"
            if fail:
                status = "failed"
            run_id = f"TR-{run_n:05d}"
            cur.execute(
                "INSERT INTO test_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, rack_id, station, test, t.isoformat(timespec="minutes"),
                 rng.randint(30, 240), result, err if fail else None, temp, rpm, rail, ecc),
            )
            if fail:
                failures.append({"rack_id": rack_id, "run_id": run_id, "error_code": err,
                                 "station": station, "test": test, "at": t, "parts": parts})
                break  # a failed rack stops the line for triage
            t += timedelta(hours=2)
        cur.execute("INSERT INTO racks VALUES (?,?,?,?,?)",
                    (rack_id, build.date().isoformat(), line, sku, status))
    con.commit()
    con.close()
    return failures


ROOT_CAUSES = {
    "ERR-4417": [
        ("Fan module bearing wear in lot {fan}; fan could not reach commanded RPM",
         "Replaced fan modules with a different lot and re-ran burn-in per SOP-TH-014 step 5", "SOP-TH-014"),
    ],
    "ERR-2203": [
        ("Marginal DIMMs from lot {dimm}; ECC errors clustered on one channel",
         "Swapped DIMMs on the failing channel and re-ran memory stress per SOP-MEM-007", "SOP-MEM-007"),
    ],
    "ERR-3109": [
        ("PSU from lot {psu} drooped below 11.6V under full GPU load",
         "Replaced PSU, re-ran load test per SOP-PSU-003 section 4", "SOP-PSU-003"),
    ],
    "ERR-5521": [
        ("Optic not fully seated in NIC port 2", "Reseated optic, cleaned connector, re-ran traffic test per SOP-NET-010", "SOP-NET-010"),
    ],
    "ERR-6012": [
        ("BMC flashed with previous firmware baseline", "Reflashed BMC to current baseline per SOP-FW-002", "SOP-FW-002"),
    ],
}

SYMPTOMS = {
    "ERR-4417": ["CPU temp hit {t}C at minute 40 of burn-in, fans stuck around {rpm} RPM",
                 "Throttling flagged by BMC, fan tach low, inlet temp normal"],
    "ERR-2203": ["Correctable ECC count climbed past threshold during memory stress",
                 "ECC errors on channel B, uncorrectable count zero"],
    "ERR-3109": ["12V rail dipped during GPU full-load step", "PSU alarm at 100% load, rail recovered at idle"],
    "ERR-5521": ["Link went down 3 times during traffic test", "Port 2 flapping, CRC errors"],
    "ERR-6012": ["BMC version did not match build baseline", "Firmware audit failed on BMC"],
}


def build_tickets(path: Path, failures: list[dict], rng: random.Random) -> None:
    with path.open("w") as f:
        for i, fail in enumerate(failures, start=1):
            err = fail["error_code"]
            open_demo = fail["rack_id"] == DEMO_RACK
            cause, fix, sop = rng.choice(ROOT_CAUSES[err])
            sym = rng.choice(SYMPTOMS[err]).format(t=rng.randint(96, 103), rpm=rng.randint(5200, 7400))
            ticket = {
                "ticket_id": f"QT-{1000 + i}",
                "rack_id": fail["rack_id"],
                "run_id": fail["run_id"],
                "error_code": err,
                "station": fail["station"],
                "opened_at": fail["at"].isoformat(timespec="minutes"),
                "symptom": sym,
                "status": "open" if open_demo else "closed",
                "root_cause": None if open_demo else cause.format(**fail["parts"]),
                "fix": None if open_demo else fix,
                "linked_sop": None if open_demo else sop,
                "synthetic": True,
            }
            f.write(json.dumps(ticket) + "\n")


DOCS = {
    "SOP-BI-001.md": ("SOP-BI-001", "Burn-in test procedure", "sop", "engineering,quality", """
## 1. Purpose
Burn-in stresses a fully integrated rack for 4 hours at full CPU and GPU load to catch early-life failures before shipment.

## 2. Pass criteria
- CPU package temperature stays below 95C for the whole run.
- No BMC throttling events.
- All fans report at least 9,000 RPM at 100% duty cycle.
- No correctable ECC bursts above 100 per hour.

## 3. On failure
Stop the run, capture the BMC event log and the station log, and open a quality ticket with the error code. Thermal failures (ERR-4417) go to SOP-TH-014. Memory failures (ERR-2203) go to SOP-MEM-007. Power failures (ERR-3109) go to SOP-PSU-003.
"""),
    "SOP-TH-014.md": ("SOP-TH-014", "Thermal failure triage (ERR-4417)", "sop", "engineering,quality", """
## 1. Scope
Use this procedure when burn-in or thermal soak fails with ERR-4417 (CPU thermal throttling).

## 2. Check inlet conditions
Confirm station inlet air is between 18C and 27C. If inlet is out of range, the failure is environmental: fix the station, then re-test. Do not replace parts.

## 3. Check fan tachometer readings
Pull minimum fan RPM from the test run. If any fan is below 8,000 RPM at 100% duty cycle, suspect the fan module. Record the fan lot ID from the rack build record.

## 4. Check for lot clustering
Query other racks built with the same fan lot. If two or more racks with that lot failed ERR-4417 in the last 30 days, quarantine the lot and notify supplier quality. This needs quality engineer approval.

## 5. Corrective action
Replace fan modules with modules from a different lot. Inspect heatsink mounting torque (0.6 Nm per screw) and thermal interface material coverage. Re-run burn-in from the start. A rack passes only after a full clean burn-in.

## 6. Escalation
If temperatures stay above 95C with healthy fans and correct torque, escalate to thermal design engineering with the station log attached.
"""),
    "SOP-MEM-007.md": ("SOP-MEM-007", "Memory ECC triage (ERR-2203)", "sop", "engineering,quality", """
## 1. Scope
Use for ERR-2203: correctable ECC error rate above threshold during memory stress.

## 2. Localize
Read the per-channel ECC counts from the BMC log. Errors clustered on one channel point to a DIMM. Errors spread across all channels point to the CPU memory controller or BIOS settings.

## 3. Check the DIMM lot
Record the DIMM lot ID. If other racks with the same lot show ERR-2203, flag the lot to supplier quality.

## 4. Corrective action
Swap the DIMMs on the failing channel, keep the removed DIMMs tagged for failure analysis, and re-run memory stress for the full duration.
"""),
    "SOP-PSU-003.md": ("SOP-PSU-003", "PSU validation and droop triage (ERR-3109)", "sop", "engineering,quality", """
## 1. Scope
Use for ERR-3109: 12V rail droop under full load.

## 2. Limits
The 12V rail must stay at or above 11.6V at 100% load. Droop below 11.6V is a failure even if the rack recovers at idle.

## 3. Isolate
Move the suspect PSU to a known-good rack. If the droop follows the PSU, the PSU is at fault. If it stays with the rack, inspect the power distribution board and cabling.

## 4. Corrective action
Replace the PSU with one from a different lot and repeat the full load step. Record the PSU lot ID in the ticket.
"""),
    "SOP-NET-010.md": ("SOP-NET-010", "Network link triage (ERR-5521)", "sop", "engineering,quality", """
## 1. Scope
Use for ERR-5521: NIC link flap during traffic test.

## 2. Steps
Reseat the optic or cable, clean connectors with the approved cleaning tool, and check CRC counters. Re-run the traffic test. If the flap persists, swap the optic, then the NIC.
"""),
    "SOP-FW-002.md": ("SOP-FW-002", "Firmware baseline audit (ERR-6012)", "sop", "engineering,quality", """
## 1. Scope
Use for ERR-6012: BMC or BIOS firmware does not match the build baseline.

## 2. Steps
Look up the current baseline for the customer SKU. Reflash only from the signed image repository. Never flash from a local copy. Re-run the firmware audit.
"""),
    "SPEC-ZX8-THERMAL.md": ("SPEC-ZX8-THERMAL", "ZX8 GPU server thermal specification", "spec", "engineering", """
## 1. Operating limits
Maximum CPU package temperature: 95C. Maximum GPU temperature: 88C. Supported inlet range: 18C to 27C.

## 2. Fan requirements
Six hot-swap fan modules. Each must deliver at least 9,000 RPM at 100% duty cycle. A single fan below 8,000 RPM causes throttling under full load.

## 3. Heatsink
Mounting torque 0.6 Nm per screw in a cross pattern. Thermal interface material must cover at least 90% of the lid.
"""),
    "SQA-KESTREL.md": ("SQA-KESTREL", "Supplier quality agreement: Kestrel Thermal", "contract", "procurement", """
## 1. Defect handling
Kestrel Thermal must respond to a lot quarantine notice within 48 hours and ship replacement modules within 5 business days.

## 2. Chargebacks
Confirmed lot defects are charged back at unit cost plus rework labor.
"""),
}


def build_docs(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, (doc_id, title, doc_type, acl, body) in DOCS.items():
        header = (
            f"---\ndoc_id: {doc_id}\ntitle: {title}\ndoc_type: {doc_type}\n"
            f"acl: {acl}\nsynthetic: true\n---\n\n# {title}\n"
        )
        (out / name).write_text(header + body.lstrip("\n"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA_DIR))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    failures = build_db(out / "test_logs.db", rng)
    build_tickets(out / "tickets.jsonl", failures, rng)
    build_docs(out / "docs")
    by_code: dict[str, int] = {}
    for f in failures:
        by_code[f["error_code"]] = by_code.get(f["error_code"], 0) + 1
    print(f"racks={N_RACKS} failures={len(failures)} by_code={by_code}")
    print(f"wrote {out}/test_logs.db, {out}/tickets.jsonl, {len(DOCS)} docs")


if __name__ == "__main__":
    main()
