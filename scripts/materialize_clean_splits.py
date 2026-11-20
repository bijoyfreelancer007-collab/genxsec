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

import pyarrow as pa
import pyarrow.parquet as pq

BASE = Path("/home/bijoy/datasets/CIC-IDS-2017/MachineLearningCSV")
ROOT = Path.home() / "research/genxsec"
OUT = ROOT / "data" / "clean_cross_day"
REPORTS = ROOT / "reports"
OUT.mkdir(parents=True, exist_ok=True)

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

PREVIOUS = {
    "train": [],
    "validation": ["train"],
    "test": ["train", "validation"],
}

LABEL_MAP = {
    "Web Attack \ufffd Brute Force": "Web Attack Brute Force",
    "Web Attack \ufffd XSS": "Web Attack XSS",
    "Web Attack \ufffd Sql Injection": "Web Attack Sql Injection",
}

def fingerprint(values):
    h = hashlib.blake2b(digest_size=20)
    for raw in values:
        raw = raw.strip()
        try:
            v = float(raw)
            if math.isnan(v):
                payload = b"NAN"
            elif math.isinf(v):
                payload = b"+INF" if v > 0 else b"-INF"
            else:
                payload = b"F" + struct.pack(">d", 0.0 if v == 0 else v)
        except ValueError:
            payload = b"S" + raw.encode("utf-8")
        h.update(struct.pack(">I", len(payload)))
        h.update(payload)
    return h.digest()

def flush(writer, buffer, schema):
    if buffer:
        writer.write_table(
            pa.Table.from_pylist(buffer, schema=schema)
        )
        buffer.clear()

for names in GROUPS.values():
    for name in names:
        if not (BASE / name).is_file():
            raise SystemExit(f"Missing source: {name}")

detail_path = REPORTS / "split_leakage_detail.json"
if not detail_path.is_file():
    raise SystemExit("Leakage detail report missing. Stop.")

reference = json.loads(detail_path.read_text(encoding="utf-8"))
expected_clean = reference["overlap_clean_partition_counts"]

fd, dbname = tempfile.mkstemp(
    prefix="split_materialize_", suffix=".sqlite3",
    dir=str(REPORTS)
)
os.close(fd)

db = sqlite3.connect(dbname)
db.execute("PRAGMA journal_mode=OFF")
db.execute("PRAGMA synchronous=OFF")
db.execute("PRAGMA temp_store=FILE")
db.execute("PRAGMA cache_size=-65536")

db.execute("""
CREATE TABLE records(
    partition TEXT NOT NULL,
    digest BLOB NOT NULL,
    label TEXT NOT NULL,
    occurrences INTEGER NOT NULL,
    PRIMARY KEY(partition,digest,label)
) WITHOUT ROWID
""")

db.execute("CREATE INDEX idx_digest ON records(digest,partition)")

started = time.time()
header_reference = None
summary = {}

try:
    # PASS 1: Create fingerprint index.
    print("========== PASS 1: FINGERPRINT INDEX ==========", flush=True)

    for group, filenames in GROUPS.items():
        for filename in filenames:
            print(f"Indexing {group}: {filename}", flush=True)
            batch = []
            rows = 0

            with (BASE / filename).open(
                "r", encoding="utf-8-sig", newline=""
            ) as f:
                reader = csv.reader(f)
                header = [x.strip() for x in next(reader)]

                if header_reference is None:
                    header_reference = header
                elif header != header_reference:
                    raise RuntimeError(f"Schema mismatch: {filename}")

                label_idx = header.index("Label")
                duplicates = [
                    i for i, x in enumerate(header)
                    if x == "Fwd Header Length"
                ]

                if len(duplicates) != 2:
                    raise RuntimeError("Unexpected duplicate feature columns")

                feature_indices = [
                    i for i in range(len(header))
                    if i != label_idx and i != duplicates[1]
                ]

                feature_names = [header[i] for i in feature_indices]

                if len(set(feature_names)) != len(feature_names):
                    raise RuntimeError("Feature names are not unique")

                for row in reader:
                    if not row:
                        continue
                    if len(row) != len(header):
                        raise RuntimeError(
                            f"Malformed CSV row in {filename}"
                        )

                    digest = fingerprint(
                        [row[i] for i in feature_indices]
                    )
                    label = row[label_idx].strip()
                    batch.append((group, digest, label, 1))
                    rows += 1

                    if len(batch) >= 5000:
                        db.executemany("""
                        INSERT INTO records
                        VALUES(?,?,?,?)
                        ON CONFLICT(partition,digest,label)
                        DO UPDATE SET
                          occurrences=occurrences+excluded.occurrences
                        """, batch)
                        batch.clear()

                    if rows % 200000 == 0:
                        print(f"  {rows:,} rows indexed", flush=True)

            if batch:
                db.executemany("""
                INSERT INTO records
                VALUES(?,?,?,?)
                ON CONFLICT(partition,digest,label)
                DO UPDATE SET
                  occurrences=occurrences+excluded.occurrences
                """, batch)

            db.commit()
            print(f"Indexed rows: {rows:,}", flush=True)

    if len(feature_names) != 77:
        raise RuntimeError(
            f"Expected 77 features, got {len(feature_names)}"
        )

    schema = pa.schema(
        [pa.field(name, pa.float64()) for name in feature_names] + [
            pa.field("label_raw", pa.string()),
            pa.field("label", pa.string()),
            pa.field("binary_label", pa.int8()),
            pa.field("source_file", pa.string()),
            pa.field("source_row", pa.int64()),
            pa.field("fingerprint", pa.binary(20)),
        ]
    )

    # PASS 2: Export disjoint, label-consistent partitions.
    print("\n========== PASS 2: PARQUET EXPORT ==========", flush=True)

    for group, filenames in GROUPS.items():
        print(f"\nPREPARING {group.upper()}", flush=True)
        prior = PREVIOUS[group]

        conditions = [
            "(SELECT COUNT(DISTINCT x.label) FROM records x "
            "WHERE x.partition=b.partition AND x.digest=b.digest)=1"
        ]
        params = [group]

        for previous in prior:
            conditions.append(
                "NOT EXISTS (SELECT 1 FROM records p "
                "WHERE p.partition=? AND p.digest=b.digest)"
            )
            params.append(previous)

        query = (
            "SELECT b.digest FROM records b "
            "WHERE b.partition=? AND "
            + " AND ".join(conditions)
        )

        allowed = {
            row[0] for row in db.execute(query, params)
        }

        if not allowed:
            raise RuntimeError(f"No allowed fingerprints in {group}")

        row_path = OUT / f"{group}_rows.parquet"
        unique_path = OUT / f"{group}_unique.parquet"

        row_tmp = row_path.with_suffix(".tmp.parquet")
        unique_tmp = unique_path.with_suffix(".tmp.parquet")

        row_writer = pq.ParquetWriter(
            row_tmp, schema, compression="zstd", compression_level=3
        )
        unique_writer = pq.ParquetWriter(
            unique_tmp, schema, compression="zstd", compression_level=3
        )

        row_buffer = []
        unique_buffer = []
        seen = set()
        labels = Counter()
        nonfinite = Counter()
        row_count = 0
        unique_count = 0

        try:
            for filename in filenames:
                print(f"Exporting {filename}", flush=True)

                with (BASE / filename).open(
                    "r", encoding="utf-8-sig", newline=""
                ) as f:
                    reader = csv.reader(f)
                    header = [x.strip() for x in next(reader)]
                    label_idx = header.index("Label")
                    duplicates = [
                        i for i, x in enumerate(header)
                        if x == "Fwd Header Length"
                    ]
                    feature_indices = [
                        i for i in range(len(header))
                        if i != label_idx and i != duplicates[1]
                    ]

                    for source_row, row in enumerate(reader, start=1):
                        if not row:
                            continue
                        if len(row) != len(header):
                            raise RuntimeError(
                                f"Malformed row during export: {filename}"
                            )

                        raw_values = [row[i] for i in feature_indices]
                        digest = fingerprint(raw_values)

                        if digest not in allowed:
                            continue

                        raw_label = row[label_idx].strip()
                        record = {}

                        for name, raw in zip(feature_names, raw_values):
                            value = float(raw.strip())
                            if not math.isfinite(value):
                                nonfinite[name] += 1
                                value = None
                            record[name] = value

                        record.update({
                            "label_raw": raw_label,
                            "label": LABEL_MAP.get(raw_label, raw_label),
                            "binary_label": 0 if raw_label == "BENIGN" else 1,
                            "source_file": filename,
                            "source_row": source_row,
                            "fingerprint": digest,
                        })

                        row_buffer.append(record)
                        row_count += 1
                        labels[raw_label] += 1

                        if digest not in seen:
                            seen.add(digest)
                            unique_buffer.append(record)
                            unique_count += 1

                        if len(row_buffer) >= 10000:
                            flush(row_writer, row_buffer, schema)

                        if len(unique_buffer) >= 10000:
                            flush(unique_writer, unique_buffer, schema)

                print(
                    f"  Exported rows so far: {row_count:,}",
                    flush=True
                )

            flush(row_writer, row_buffer, schema)
            flush(unique_writer, unique_buffer, schema)

        finally:
            row_writer.close()
            unique_writer.close()

        expected = None
        if group == "train":
            expected = 975827
        else:
            expected = expected_clean[group]["multiclass_clean_total"]

        if row_count != expected:
            raise RuntimeError(
                f"{group}: expected {expected}, exported {row_count}"
            )

        os.replace(row_tmp, row_path)
        os.replace(unique_tmp, unique_path)

        summary[group] = {
            "row_weighted_records": row_count,
            "unique_fingerprint_records": unique_count,
            "labels": dict(labels),
            "nonfinite_values_written_as_null": dict(nonfinite),
            "row_parquet": str(row_path),
            "unique_parquet": str(unique_path),
        }

        print(
            f"COMPLETE {group}: rows={row_count:,} "
            f"unique={unique_count:,}",
            flush=True
        )

        del allowed
        del seen

    result = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_unchanged": True,
        "fingerprint_overlap_removed_from_validation_and_test": True,
        "conflicting_fingerprints_excluded": True,
        "nonfinite_features": "Converted to null; imputation not yet fitted",
        "label_raw_preserved": True,
        "canonical_label_mapping": LABEL_MAP,
        "feature_count": len(feature_names),
        "partitions": summary,
        "duration_seconds": round(time.time()-started, 2),
        "next_step": "Fit imputation on training data only; then baseline model"
    }

    report = REPORTS / "clean_partition_manifest.json"
    report.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n========== MATERIALIZATION SUMMARY ==========")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("\nMANIFEST:", report)
    print("MATERIALIZATION COMPLETE", flush=True)

finally:
    db.close()
    try:
        Path(dbname).unlink()
    except OSError:
        print("Temporary SQLite database retained:", dbname)
