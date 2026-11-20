import csv, hashlib, json, math, os, sqlite3, struct, tempfile, time
from pathlib import Path
from collections import Counter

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

PREVIOUS = {
    "train": [],
    "validation": ["train"],
    "test": ["train", "validation"],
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

OUT.mkdir(parents=True, exist_ok=True)

fd, dbname = tempfile.mkstemp(
    prefix="cicids_detail_", suffix=".sqlite3", dir=str(OUT)
)
os.close(fd)
db = sqlite3.connect(dbname)
db.execute("PRAGMA journal_mode=OFF")
db.execute("PRAGMA synchronous=OFF")
db.execute("PRAGMA temp_store=FILE")
db.execute("PRAGMA cache_size=-65536")

db.execute("""
CREATE TABLE records(
    partition TEXT,
    digest BLOB,
    label TEXT,
    binary_label TEXT,
    occurrences INTEGER,
    PRIMARY KEY(partition,digest,label)
) WITHOUT ROWID
""")
db.execute("CREATE INDEX idx_digest ON records(digest,partition)")

started = time.time()
partition_rows = Counter()
partition_labels = {g: Counter() for g in GROUPS}
file_results = []
headers = None

try:
    for group, filenames in GROUPS.items():
        for filename in filenames:
            path = BASE / filename
            local_labels = Counter()
            rows = 0
            batch = []

            print(f"\nSCANNING {group}: {filename}", flush=True)

            with path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f)
                header = [x.strip() for x in next(reader)]

                if headers is None:
                    headers = header
                elif headers != header:
                    raise RuntimeError(f"Schema mismatch: {filename}")

                label_idx = header.index("Label")
                duplicates = [
                    i for i, x in enumerate(header)
                    if x == "Fwd Header Length"
                ]

                if len(duplicates) != 2:
                    raise RuntimeError("Unexpected duplicate feature schema")

                features = [
                    i for i in range(len(header))
                    if i != label_idx and i != duplicates[1]
                ]

                for row in reader:
                    if not row or len(row) != len(header):
                        continue

                    label = row[label_idx].strip()
                    binary = "BENIGN" if label == "BENIGN" else "ATTACK"
                    digest = fingerprint([row[i] for i in features])

                    batch.append((group, digest, label, binary, 1))
                    rows += 1
                    local_labels[label] += 1
                    partition_labels[group][label] += 1

                    if len(batch) >= 5000:
                        db.executemany("""
                        INSERT INTO records VALUES(?,?,?,?,?)
                        ON CONFLICT(partition,digest,label)
                        DO UPDATE SET
                        occurrences=occurrences+excluded.occurrences
                        """, batch)
                        batch.clear()

                    if rows % 200000 == 0:
                        print(f"  Rows: {rows:,}", flush=True)

            if batch:
                db.executemany("""
                INSERT INTO records VALUES(?,?,?,?,?)
                ON CONFLICT(partition,digest,label)
                DO UPDATE SET
                occurrences=occurrences+excluded.occurrences
                """, batch)

            db.commit()
            partition_rows[group] += rows
            file_results.append({
                "file": filename,
                "partition": group,
                "rows": rows,
                "labels": dict(local_labels)
            })
            print(f"FINISHED: {rows:,} rows", flush=True)

    partition_detail = {}

    for group in GROUPS:
        stats = {}

        stats["unique_fingerprints"] = db.execute(
            "SELECT COUNT(DISTINCT digest) FROM records WHERE partition=?",
            (group,)
        ).fetchone()[0]

        stats["multiclass_conflicting_fingerprints"] = db.execute("""
        SELECT COUNT(*) FROM (
          SELECT digest FROM records
          WHERE partition=? GROUP BY digest
          HAVING COUNT(DISTINCT label)>1
        )
        """, (group,)).fetchone()[0]

        stats["binary_conflicting_fingerprints"] = db.execute("""
        SELECT COUNT(*) FROM (
          SELECT digest FROM records
          WHERE partition=? GROUP BY digest
          HAVING COUNT(DISTINCT binary_label)>1
        )
        """, (group,)).fetchone()[0]

        stats["multiclass_conflict_pairs"] = [
            {
                "label_a": a,
                "label_b": b,
                "fingerprints": n
            }
            for a, b, n in db.execute("""
            SELECT a.label,b.label,COUNT(DISTINCT a.digest) AS fingerprints
            FROM records a JOIN records b
              ON a.partition=b.partition AND a.digest=b.digest
            WHERE a.partition=? AND a.label<b.label
            GROUP BY a.label,b.label
            ORDER BY fingerprints DESC
            """, (group,))
        ]

        stats["records"] = partition_rows[group]
        stats["labels"] = dict(partition_labels[group])
        partition_detail[group] = stats

    clean_results = {}

    for group in ("validation", "test"):
        prior = PREVIOUS[group]

        exclusion = " AND ".join(
            "NOT EXISTS (SELECT 1 FROM records p "
            "WHERE p.partition=? AND p.digest=b.digest)"
            for _ in prior
        )

        parameters = [group] + prior

        overlap_rows = db.execute(
            f"""
            SELECT COALESCE(SUM(b.occurrences),0)
            FROM records b
            WHERE b.partition=? AND ({exclusion})
            """ if not prior else f"""
            SELECT COALESCE(SUM(b.occurrences),0)
            FROM records b
            WHERE b.partition=? AND NOT ({exclusion})
            """,
            parameters
        ).fetchone()[0]

        clean_binary = db.execute(f"""
        SELECT b.label,SUM(b.occurrences)
        FROM records b
        WHERE b.partition=?
          AND {exclusion}
          AND (
            SELECT COUNT(DISTINCT x.binary_label)
            FROM records x
            WHERE x.partition=b.partition AND x.digest=b.digest
          )=1
        GROUP BY b.label
        """, parameters).fetchall()

        clean_multiclass = db.execute(f"""
        SELECT b.label,SUM(b.occurrences)
        FROM records b
        WHERE b.partition=?
          AND {exclusion}
          AND (
            SELECT COUNT(DISTINCT x.label)
            FROM records x
            WHERE x.partition=b.partition AND x.digest=b.digest
          )=1
        GROUP BY b.label
        """, parameters).fetchall()

        clean_results[group] = {
            "original_records": partition_rows[group],
            "overlap_records_removed": overlap_rows,
            "binary_clean_records_by_label": dict(clean_binary),
            "multiclass_clean_records_by_label": dict(clean_multiclass),
            "binary_clean_total": sum(n for _, n in clean_binary),
            "multiclass_clean_total": sum(n for _, n in clean_multiclass)
        }

    cross_pairs = {}

    for earlier, later in [
        ("train","validation"),
        ("train","test"),
        ("validation","test")
    ]:
        pairs = db.execute("""
        SELECT a.label,b.label,
               a.binary_label,b.binary_label,
               COUNT(DISTINCT a.digest)
        FROM records a JOIN records b ON a.digest=b.digest
        WHERE a.partition=? AND b.partition=?
          AND a.label<>b.label
        GROUP BY a.label,b.label,a.binary_label,b.binary_label
        ORDER BY COUNT(DISTINCT a.digest) DESC
        """, (earlier,later)).fetchall()

        cross_pairs[f"{earlier}_to_{later}"] = [
            {
                "earlier_label": a,
                "later_label": b,
                "earlier_binary": ba,
                "later_binary": bb,
                "unique_conflicting_fingerprints": n
            }
            for a,b,ba,bb,n in pairs
        ]

    result = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fingerprint": "BLAKE2b-160 over canonical numeric 77-feature values",
        "partitions": partition_detail,
        "overlap_clean_partition_counts": clean_results,
        "cross_partition_label_conflict_pairs": cross_pairs,
        "files": file_results,
        "source_files_modified": False,
        "duration_seconds": round(time.time()-started,2),
        "interpretation_note": (
            "Binary-clean excludes fingerprints with BENIGN/ATTACK disagreement. "
            "Multiclass-clean excludes fingerprints with any class disagreement. "
            "Rows overlapping earlier partitions are excluded from validation/test."
        )
    }

    target = OUT / "split_leakage_detail.json"
    target.write_text(
        json.dumps(result,indent=2,ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n========== CLEAN SPLIT COUNTS ==========")
    print(json.dumps(clean_results,indent=2,ensure_ascii=False))
    print("\n========== LABEL CONFLICT PAIRS ==========")
    print(json.dumps(cross_pairs,indent=2,ensure_ascii=False))
    print("\nREPORT:",target)
    print("AUDIT COMPLETE",flush=True)

finally:
    db.close()
    try:
        Path(dbname).unlink()
    except OSError:
        print("Temporary database retained:",dbname)
