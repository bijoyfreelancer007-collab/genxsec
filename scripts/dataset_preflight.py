import csv, glob, json, math, os, sys, time
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

base = Path("/home/bijoy/datasets/CIC-IDS-2017/MachineLearningCSV")
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

files = sorted(glob.glob(str(base / "*.csv")))
if not files:
    raise SystemExit("BLOCKED: CIC-IDS-2017 CSV directory not found")

started = time.time()
global_labels = Counter()
global_stats = {}
file_results = []
reference_header = None
schema_mismatch = []

for path in files:
    name = os.path.basename(path)
    labels = Counter()
    malformed = 0
    rows_count = 0
    duplicate_equal = 0
    duplicate_different = 0
    blank_labels = 0
    local_stats = {}

    print(f"\nSTART FILE: {name}", flush=True)

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = [x.strip() for x in next(reader)]

        if reference_header is None:
            reference_header = header
        elif header != reference_header:
            schema_mismatch.append(name)

        label_idx = header.index("Label")
        dup_indices = [
            i for i, col in enumerate(header)
            if col == "Fwd Header Length"
        ]
        duplicate_idx = dup_indices[1] if len(dup_indices) == 2 else None

        feature_indices = [
            i for i in range(len(header))
            if i != label_idx and i != duplicate_idx
        ]

        for idx in feature_indices:
            key = f"{header[idx]} [column {idx}]"
            local_stats[key] = {
                "finite": 0, "blank": 0, "nonnumeric": 0,
                "nan": 0, "positive_infinity": 0,
                "negative_infinity": 0,
                "minimum": None, "maximum": None
            }

        for row in reader:
            if not row:
                continue

            if len(row) != len(header):
                malformed += 1
                continue

            rows_count += 1
            label = row[label_idx].strip()
            labels[label] += 1
            global_labels[label] += 1

            if not label:
                blank_labels += 1

            if duplicate_idx is not None:
                if row[dup_indices[0]].strip() == row[duplicate_idx].strip():
                    duplicate_equal += 1
                else:
                    duplicate_different += 1

            for idx in feature_indices:
                key = f"{header[idx]} [column {idx}]"
                value = row[idx].strip()
                stat = local_stats[key]

                if not value:
                    stat["blank"] += 1
                    continue

                try:
                    number = float(value)
                except ValueError:
                    stat["nonnumeric"] += 1
                    continue

                if math.isnan(number):
                    stat["nan"] += 1
                elif math.isinf(number):
                    if number > 0:
                        stat["positive_infinity"] += 1
                    else:
                        stat["negative_infinity"] += 1
                else:
                    stat["finite"] += 1
                    stat["minimum"] = (
                        number if stat["minimum"] is None
                        else min(stat["minimum"], number)
                    )
                    stat["maximum"] = (
                        number if stat["maximum"] is None
                        else max(stat["maximum"], number)
                    )

    for key, stat in local_stats.items():
        if key not in global_stats:
            global_stats[key] = {
                "finite": 0, "blank": 0, "nonnumeric": 0,
                "nan": 0, "positive_infinity": 0,
                "negative_infinity": 0,
                "minimum": None, "maximum": None
            }

        target = global_stats[key]

        for field in (
            "finite", "blank", "nonnumeric", "nan",
            "positive_infinity", "negative_infinity"
        ):
            target[field] += stat[field]

        if stat["minimum"] is not None:
            target["minimum"] = (
                stat["minimum"] if target["minimum"] is None
                else min(target["minimum"], stat["minimum"])
            )
            target["maximum"] = (
                stat["maximum"] if target["maximum"] is None
                else max(target["maximum"], stat["maximum"])
            )

    file_results.append({
        "file": name,
        "rows": rows_count,
        "malformed_rows": malformed,
        "blank_labels": blank_labels,
        "duplicate_fwd_header_equal": duplicate_equal,
        "duplicate_fwd_header_different": duplicate_different,
        "labels": dict(labels)
    })

    print(
        f"FINISHED: {name} | rows={rows_count} "
        f"| labels={len(labels)} | malformed={malformed}",
        flush=True
    )

total = sum(item["rows"] for item in file_results)

manifest = {
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "source_directory": str(base),
    "total_rows": total,
    "source_files": file_results,
    "combined_labels": dict(global_labels),
    "header_columns": len(reference_header or []),
    "feature_count_after_duplicate_removal": len(global_stats),
    "schema_mismatch_files": schema_mismatch,
    "feature_statistics": global_stats,
    "source_files_unchanged": True,
    "audit_duration_seconds": round(time.time() - started, 2),
    "research_note": "Data quality audit only; no training or test results."
}

json_path = out / "cicids_dataset_manifest.json"
json_path.write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

report = [
    "# CIC-IDS-2017 Dataset Preflight",
    "",
    f"Total records: {total:,}",
    f"CSV files: {len(files)}",
    f"Header columns: {len(reference_header or [])}",
    f"Features after duplicate removal: {len(global_stats)}",
    f"Schema mismatches: {schema_mismatch}",
    "",
    "## Combined labels",
]
for label, count in global_labels.most_common():
    report.append(f"- {label!r}: {count:,}")

report += ["", "## Feature anomalies"]
for key, stat in global_stats.items():
    anomalies = sum(stat[x] for x in (
        "blank", "nonnumeric", "nan",
        "positive_infinity", "negative_infinity"
    ))
    if anomalies:
        report.append(f"- {key}: {json.dumps(stat)}")

report += [
    "",
    "Original source CSV files were not modified.",
    "This report is a data-quality audit, not a model result."
]

(out / "cicids_dataset_preflight.md").write_text(
    "\n".join(report), encoding="utf-8"
)

print("\nTOTAL RECORDS:", total)
print("FEATURES:", len(global_stats))
print("MANIFEST:", json_path)
print("AUDIT COMPLETE", flush=True)
