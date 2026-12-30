"""SQLite persistent intervention memory for PulseGrid AI preventive interventions."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import os

DB_NAME = "interventions.db"
# PULSEGRID_DB lets experiments/tests use an isolated database file.
DB_PATH = Path(os.environ.get("PULSEGRID_DB", str(Path(__file__).parent / DB_NAME)))


def get_connection() -> sqlite3.Connection:
    """Create a SQLite database connection with row factory for dictionary-style mapping."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialize interventions.db with table intervention_memory and seed mock data if empty."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS intervention_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain TEXT DEFAULT 'energy_grid',
                anomaly_type TEXT,
                action_taken TEXT,
                outcome_score REAL,
                timestamp DATETIME
            );
            """
        )

        # Migration safety: ensure 'domain' column exists on pre-existing tables
        cursor.execute("PRAGMA table_info(intervention_memory);")
        columns = [row["name"] for row in cursor.fetchall()]
        if "domain" not in columns:
            cursor.execute("ALTER TABLE intervention_memory ADD COLUMN domain TEXT DEFAULT 'energy_grid';")
            cursor.execute("UPDATE intervention_memory SET domain = 'energy_grid' WHERE domain IS NULL;")
            conn.commit()

        # Mock data seeding logic if database table is empty
        cursor.execute("SELECT COUNT(*) AS count FROM intervention_memory;")
        row = cursor.fetchone()
        if row and row["count"] == 0:
            seed_data = [
                (
                    "energy_grid",
                    "voltage_sag",
                    "Switch Capacitor Bank 4 at Substation-7 for +25 MVAR reactive compensation",
                    0.94,
                    "2026-03-12 14:22:10",
                ),
                (
                    "energy_grid",
                    "voltage_sag",
                    "Automatic Tap Changer adjustment (LTC +2 steps) on Transformer 3",
                    0.88,
                    "2026-04-05 09:14:02",
                ),
                (
                    "energy_grid",
                    "voltage_sag",
                    "Dispatch D-STATCOM reactive boost of 15 MVAR on Feeder 12",
                    0.91,
                    "2026-04-20 18:30:15",
                ),
                (
                    "energy_grid",
                    "thermal_overload",
                    "Distributed BESS discharge (15MW / 30MWh) across Feeder 104",
                    0.92,
                    "2026-05-18 17:45:33",
                ),
                (
                    "energy_grid",
                    "thermal_overload",
                    "Automated Dynamic Line Rating (DLR) reroute to Sub-Loop B",
                    0.85,
                    "2026-06-22 11:30:19",
                ),
                (
                    "energy_grid",
                    "frequency_decay",
                    "Fast Frequency Response (FFR) governor boost + 8MW demand response call",
                    0.96,
                    "2026-08-09 20:05:44",
                ),
                (
                    "energy_grid",
                    "frequency_decay",
                    "Synchronous condenser inertia ramp-up at North Substation",
                    0.89,
                    "2026-08-25 16:12:08",
                ),
                (
                    "energy_grid",
                    "transformer_overheat",
                    "Force-activate auxiliary fan cooling bank and shed 5MW non-critical industrial load",
                    0.82,
                    "2026-09-02 13:40:22",
                ),
                (
                    "energy_grid",
                    "reactive_power_deficit",
                    "Energize Substation-12 shunt capacitor bank to raise bus power factor to 0.96",
                    0.95,
                    "2026-09-10 11:15:00",
                ),
                (
                    "datacenter",
                    "gpu_thermal_overload",
                    "Throttle non-critical batch jobs on Rack-12 and ramp CRAC cooling to 100% until GPU temp < 80°C",
                    0.93,
                    "2026-07-02 03:14:21",
                ),
                (
                    "datacenter",
                    "cpu_thermal_overload",
                    "Migrate active workloads off Node-7 to standby capacity and trigger fan-curve override",
                    0.90,
                    "2026-07-18 14:02:55",
                ),
                (
                    "datacenter",
                    "memory_saturation",
                    "Restart leaking service pods on Node-3 with memory limits enforced via cgroup",
                    0.87,
                    "2026-08-01 09:40:12",
                ),
                (
                    "datacenter",
                    "io_latency_spike",
                    "Rebalance I/O-heavy jobs to secondary storage tier and throttle batch write queue",
                    0.84,
                    "2026-08-14 22:10:03",
                ),
                (
                    "datacenter",
                    "power_overdraw",
                    "Shed non-critical rack circuit load and reroute to adjacent PDU with spare capacity",
                    0.91,
                    "2026-09-05 16:55:40",
                ),
                (
                    "water_env",
                    "flood_risk",
                    "Open Chobar spillway gates to Stage 2 and issue upstream advisory to downstream wards",
                    0.92,
                    "2026-07-09 05:20:17",
                ),
                (
                    "water_env",
                    "spillway_overflow",
                    "Activate auxiliary spillway channel and begin controlled reservoir drawdown",
                    0.89,
                    "2026-07-22 11:08:44",
                ),
                (
                    "water_env",
                    "water_contamination",
                    "Halt intake pumping at affected station and switch to backup reservoir source",
                    0.86,
                    "2026-08-11 07:33:29",
                ),
                (
                    "water_env",
                    "rainfall_saturation",
                    "Pre-emptively lower reservoir level by 0.5m and place downstream gauges on high-frequency polling",
                    0.88,
                    "2026-08-28 19:45:02",
                ),
                # --- seismic_gas domain ---
                (
                    "seismic_gas",
                    "seismic_shaking",
                    "Close main gas isolation valve on all dispenser lines and isolate dispenser-area power, then notify site operator and await structural clearance",
                    0.90,
                    "2026-09-15 08:12:00",
                ),
                (
                    "seismic_gas",
                    "seismic_shaking",
                    "Activate seismic automatic shut-off valve and switch site to emergency battery lighting until ground motion subsides",
                    0.90,
                    "2026-10-01 11:34:22",
                ),
                (
                    "seismic_gas",
                    "gas_leak",
                    "Close main gas isolation valve and purge dispenser lines with nitrogen; evacuate 50-metre perimeter and call gas authority",
                    0.90,
                    "2026-09-20 14:05:10",
                ),
                (
                    "seismic_gas",
                    "gas_leak",
                    "Shut off gas supply at the street regulator, ventilate the enclosed area, and lock out all ignition sources",
                    0.90,
                    "2026-10-08 09:50:45",
                ),
                (
                    "seismic_gas",
                    "pressure_loss",
                    "Isolate the low-pressure section by closing the upstream ball valve and dispatch a technician to inspect for joint or pipe failure",
                    0.90,
                    "2026-09-28 16:22:33",
                ),
                (
                    "seismic_gas",
                    "pressure_loss",
                    "Activate standby pressure-regulating valve on the bypass leg to maintain minimum service pressure while the fault is located",
                    0.90,
                    "2026-10-12 07:40:18",
                ),
                # --- dam_flood domain ---
                (
                    "dam_flood",
                    "reservoir_high",
                    "Increase spillway gate opening in steps of 0.5 m every 15 min while monitoring downstream level and issuing public advisory",
                    0.90,
                    "2026-09-18 05:30:00",
                ),
                (
                    "dam_flood",
                    "reservoir_high",
                    "Open crest gates to Stage 2 to accelerate controlled drawdown and notify downstream emergency services",
                    0.90,
                    "2026-10-03 03:15:40",
                ),
                (
                    "dam_flood",
                    "inflow_surge",
                    "Increase all radial gate openings by 20 % to pass the inflow surge and prevent overtopping while keeping downstream level below warning",
                    0.90,
                    "2026-09-22 18:44:00",
                ),
                (
                    "dam_flood",
                    "inflow_surge",
                    "Activate auxiliary spillway channel and begin coordinated discharge scheduling with downstream flood-control authority",
                    0.90,
                    "2026-10-10 22:08:55",
                ),
                (
                    "dam_flood",
                    "downstream_flood_risk",
                    "Reduce gate discharge rate by 30 % and issue immediate evacuation advisory for downstream flood-plain communities",
                    0.90,
                    "2026-09-25 09:55:12",
                ),
                (
                    "dam_flood",
                    "downstream_flood_risk",
                    "Close the auxiliary outlet valve and open secondary retention pond inlet to divert excess downstream flow",
                    0.90,
                    "2026-10-15 13:27:30",
                ),
            ]
            cursor.executemany(
                """
                INSERT INTO intervention_memory (domain, anomaly_type, action_taken, outcome_score, timestamp)
                VALUES (?, ?, ?, ?, ?);
                """,
                seed_data,
            )
        conn.commit()


def save_intervention(
    anomaly_type: str,
    action_taken: str,
    outcome_score: float,
    domain: str = "energy_grid",
) -> int:
    """Insert a new intervention record into intervention_memory.

    If PULSEGRID_MEMORY_MODE=seed_only is set, newly approved/executed plans
    are NOT saved to memory, preventing memory drift across runs.
    """
    if os.environ.get("PULSEGRID_MEMORY_MODE") == "seed_only":
        return 0

    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute(
            """
            INSERT INTO intervention_memory (domain, anomaly_type, action_taken, outcome_score, timestamp)
            VALUES (?, ?, ?, ?, ?);
            """,
            (domain, anomaly_type, action_taken, float(outcome_score), current_time),
        )
        conn.commit()
        return cursor.lastrowid or 0


def get_past_interventions(
    anomaly_type: str,
    limit: int = 3,
    domain: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Fetch previous interventions with outcome_score >= 0.7 for contextual memory retrieval."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        if domain:
            cursor.execute(
                """
                SELECT id, domain, anomaly_type, action_taken, outcome_score, timestamp
                FROM intervention_memory
                WHERE anomaly_type = ? AND domain = ? AND outcome_score >= 0.7
                ORDER BY outcome_score DESC, timestamp DESC
                LIMIT ?;
                """,
                (anomaly_type, domain, limit),
            )
            rows = cursor.fetchall()
            if not rows:
                cursor.execute(
                    """
                    SELECT id, domain, anomaly_type, action_taken, outcome_score, timestamp
                    FROM intervention_memory
                    WHERE domain = ? AND outcome_score >= 0.7
                    ORDER BY outcome_score DESC, timestamp DESC
                    LIMIT ?;
                    """,
                    (domain, limit),
                )
                rows = cursor.fetchall()
        else:
            cursor.execute(
                """
                SELECT id, domain, anomaly_type, action_taken, outcome_score, timestamp
                FROM intervention_memory
                WHERE anomaly_type = ? AND outcome_score >= 0.7
                ORDER BY outcome_score DESC, timestamp DESC
                LIMIT ?;
                """,
                (anomaly_type, limit),
            )
            rows = cursor.fetchall()

        # Fallback if no exact anomaly_type match is found.
        # Stay within the same domain so a new domain never receives
        # grid/datacenter/water precedents (audit item a fix).
        if not rows and domain:
            cursor.execute(
                """
                SELECT id, domain, anomaly_type, action_taken, outcome_score, timestamp
                FROM intervention_memory
                WHERE domain = ? AND outcome_score >= 0.7
                ORDER BY outcome_score DESC, timestamp DESC
                LIMIT ?;
                """,
                (domain, limit),
            )
            rows = cursor.fetchall()

        return [dict(row) for row in rows]


if __name__ == "__main__":
    init_db()
    print("interventions.db initialized successfully.")
    sample = get_past_interventions("voltage_sag", limit=3)
    print(f"Retrieved {len(sample)} past interventions for 'voltage_sag' (outcome >= 0.7):")
    for item in sample:
        print(f"  - [{item['outcome_score']:.2f}] {item['action_taken']} ({item['timestamp']})")
