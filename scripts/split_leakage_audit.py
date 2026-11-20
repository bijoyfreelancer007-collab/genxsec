import csv
import hashlib
import json
import math
import os
import sqlite3
import struct
import tempfile
import time

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

BASE = Path("/home/bijoy/datasets/CIC-IDS-2017/MachineLearningCSV")
OUT = Path("/home/bijoy/research/genxsec/reports")

GROUPS = {
    "train": [
        "Monday-WorkingHours.pcap_ISCX.csv",
        "Tuesday-workingHours.pcap_ISCX.csv",
    ],
    "validation": [
        "Wednesday-workingHours.pcap_ISCX.csv",
    ],
    "test": [
        "Thursday-WorkingHours-Afternoon-Infiltration.pcap_ISCX.csv",
        "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        "Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    ],
}

OUT.mkdir(parents=True, exist_ok=True)

for names in GROUPS.values():
    for name in names:
        if not (BASE / name).is_file():
            raise SystemExit(f"MISSING SOURCE FILE: {name}")

def feature_fingerprint(values):
    """Canonical numeric fingerprint; excludes the class label."""
    h = hashlib.blake2b(digest_size=20)

    for raw in values:
        raw = raw.strip()

        try:
            value = float(raw)

            if math.isnan(value):
                payload = b"NAN"
            elif math.isinf(value):
                payload = b"+INF" if value > 0 else b"-INF"
            else:
                if value == 0:
                    value = 0.0
                payload = b"F" + struct.pack(">d", value)

        except ValueError:
            payload = b"S" + raw.encode("utf-8")

        h.update(struct.pack(">I", len(payload)))
        h.update(payload)

    return h.digest()


fd, db_name = tempfile.mkstemp(
    prefix="cicids_leakage_", suffix=".sqlite3", dir=str(OUT)
)
os.close(fd)
db_path = Path(db_name)

con = sqlite3.connect(db_path)
con.execute("PRAGMA journal_mode=OFF")
con.execute("PRAGMA synchronous=OFF")
con.execute("PRAGMA temp_store=FILE")
con.execute("PRAGMA cache_size=-65536")

con.execute("""
CREATE TABLE fingerprints (
    partition TEXT NOT NULL,
    digest BLOB NOT NULL,
    label TEXT NOT NULL,
    occurrences INTEGER NOT NULL,
    PRIMARY KEY (partition, digest, label)
) WITHOUT ROWID
""")

started = time.time()
global_headers = None
file_results = []
partition_counts = {g: Counter() for g in GROUPS}
partition_rows = Counter()
partition_bad_rows = Counter()
partition_column_mismatches = Counter()
partition_nonnumeric = Counter()

try:
    for group, filenames in GROUPS.items():
        for filename in filenames:
            path = BASE / filename
            print(f"\nSCANNING {group.upper()}: {filename}", flush=True)

            rows = 0
            malformed = 0
            column_mismatch = 0
            nonnumeric = 0
            batch = []

            with path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f)
                header = [x.strip() for x in next(reader)]

                if global_headers is None:
                    global_headers = header
                elif header != global_headers:
                    raise RuntimeError(f"SCHEMA MISMATCH: {filename}")

                label_idx = header.index("Label")

                duplicate_positions = [
                    i for i, col in enumerate(header)
                    if col == "Fwd Header Length"
                ]

                if len(duplicate_positions) != 2:
                    raise RuntimeError(
                        f"Unexpected duplicate column structure: {filename}"
                    )

                feature_indices = [
                    i for i in range(len(header))
                    if i != label_idx
                    and i != duplicate_positions[1]
                ]

                for row in reader:
                    if not row:
                        continue

                    if len(row) != len(header):
                        malformed += 1
                        continue

                    rows += 1
                    label = row[label_idx].strip()

                    if (
                        row[duplicate_positions[0]].strip()
                        != row[duplicate_positions[1]].strip()
                    ):
                        column_mismatch += 1

                    features = [row[i] for i in feature_indices]

                    for value in features:
                        try:
                            float(value.strip())
                        except ValueError:
                            nonnumeric += 1

                    digest = feature_fingerprint(features)

                    batch.append((group, digest, label, 1))
                    partition_counts[group][label] += 1

                    if len(batch) >= 5000:
                        con.executemany("""
                            INSERT INTO fingerprints
                            (partition, digest, label, occurrences)
                            VALUES (?, ?, ?, ?)
                            ON CONFLICT(partition, digest, label)
                            DO UPDATE SET
                                occurrences =
                                occurrences + excluded.occurrences
                        """, batch)
                        batch.clear()

                    if rows % 100000 == 0:
                        print(
                            f"  {filename}: {rows:,} rows scanned",
                            flush=True
                        )

            if batch:
                con.executemany("""
                    INSERT INTO fingerprints
                    (partition, digest, label, occurrences)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(partition, digest, label)
                    DO UPDATE SET
                        occurrences =
                        occurrences + excluded.occurrences
                """, batch)

            con.commit()

            partition_rows[group] += rows
            partition_bad_rows[group] += malformed
            partition_column_mismatches[group] += column_mismatch
            partition_nonnumeric[group] += nonnumeric

            file_results.append({
                "file": filename,
                "partition": group,
                "rows": rows,
                "malformed_rows": malformed,
                "duplicate_feature_column_mismatches": column_mismatch,
                "nonnumeric_feature_values": nonnumeric,
                "labels": dict(partition_counts[group])
            })

            print(
                f"FINISHED: {filename} | rows={rows:,} "
                f"| malformed={malformed}",
                flush=True
            )

    partition_summary = {}

    for group in GROUPS:
        unique = con.execute("""
            SELECT COUNT(DISTINCT digest)
            FROM fingerprints WHERE partition=?
        """, (group,)).fetchone()[0]

        duplicate_rows = partition_rows[group] - unique

        conflicting = con.execute("""
            SELECT COUNT(*) FROM (
                SELECT digest
                FROM fingerprints
                WHERE partition=?
                GROUP BY digest
                HAVING COUNT(DISTINCT label) > 1
            )
        """, (group,)).fetchone()[0]

        partition_summary[group] = {
            "records": partition_rows[group],
            "unique_feature_fingerprints": unique,
            "repeated_feature_rows": duplicate_rows,
            "feature_fingerprints_with_conflicting_labels": conflicting,
            "malformed_rows": partition_bad_rows[group],
            "duplicate_column_mismatches": partition_column_mismatches[group],
            "nonnumeric_feature_values": partition_nonnumeric[group],
            "labels": dict(partition_counts[group])
        }

    comparisons = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]

    cross_results = {}

    for earlier, later in comparisons:
        shared = con.execute("""
            SELECT COUNT(*) FROM (
                SELECT DISTINCT a.digest
                FROM fingerprints a
                JOIN fingerprints b ON a.digest=b.digest
                WHERE a.partition=? AND b.partition=?
            )
        """, (earlier, later)).fetchone()[0]

        matched_later_rows = con.execute("""
            SELECT COALESCE(SUM(b.occurrences), 0)
            FROM (
                SELECT DISTINCT digest
                FROM fingerprints WHERE partition=?
            ) a
            JOIN fingerprints b ON a.digest=b.digest
            WHERE b.partition=?
        """, (earlier, later)).fetchone()[0]

        conflicts = con.execute("""
            SELECT COUNT(DISTINCT a.digest)
            FROM fingerprints a
            JOIN fingerprints b ON a.digest=b.digest
            WHERE a.partition=?
              AND b.partition=?
              AND a.label != b.label
        """, (earlier, later)).fetchone()[0]

        cross_results[f"{earlier}_to_{later}"] = {
            "shared_unique_feature_fingerprints": shared,
            "matched_records_in_later_partition": matched_later_rows,
            "shared_fingerprints_with_label_conflict": conflicts
        }

    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "BLAKE2b-160 of canonicalized 77 feature values",
        "label_excluded_from_fingerprint": True,
        "numeric_values_canonicalized": True,
        "source_files": file_results,
        "partitions": partition_summary,
        "cross_partition_comparisons": cross_results,
        "schema_columns": len(global_headers),
        "feature_count": len(global_headers) - 2,
        "original_dataset_modified": False,
        "duration_seconds": round(time.time() - started, 2),
        "limitations": [
            "Exact feature duplicates only; near-duplicates are not measured.",
            "Fingerprint overlap does not establish causal or temporal leakage.",
            "Capture day and attack family are confounded in this dataset.",
            "This audit does not itself finalize the experimental protocol."
        ]
    }

    report_path = OUT / "split_leakage_audit.json"
    report_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n========== SPLIT LEAKAGE RESULTS ==========")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("\nREPORT:", report_path)
    print("AUDIT COMPLETE", flush=True)

finally:
    con.close()
    try:
        db_path.unlink()
    except OSError:
        print("Temporary SQLite database retained:", db_path)
