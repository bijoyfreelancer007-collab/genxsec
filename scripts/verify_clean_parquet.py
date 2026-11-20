import json
from pathlib import Path
from collections import Counter

import pyarrow.parquet as pq

ROOT = Path.home() / "research/genxsec"
DATA = ROOT / "data/clean_cross_day"
MANIFEST = ROOT / "reports/clean_partition_manifest.json"

manifest = json.loads(MANIFEST.read_text())

expected = {
    "train": (975827, 924774),
    "validation": (670727, 602449),
    "test": (1101293, 993833),
}

metadata_columns = {
    "label_raw", "label", "binary_label",
    "source_file", "source_row", "fingerprint"
}

for group, (expected_rows, expected_unique) in expected.items():
    print(f"\n========== {group.upper()} ==========")

    counts = {}

    for kind, expected_count in [
        ("rows", expected_rows),
        ("unique", expected_unique)
    ]:
        path = DATA / f"{group}_{kind}.parquet"

        if not path.is_file():
            raise RuntimeError(f"Missing file: {path}")

        pf = pq.ParquetFile(path)
        actual = pf.metadata.num_rows
        schema = pf.schema_arrow
        names = schema.names

        features = [n for n in names if n not in metadata_columns]

        assert actual == expected_count, (
            f"{path.name}: {actual} != {expected_count}"
        )
        assert len(features) == 77, (
            f"{path.name}: expected 77 features, got {len(features)}"
        )
        assert len(names) == len(set(names)), "Duplicate schema names"

        label_counts = Counter()
        bad_binary = 0
        null_bytes = 0
        null_packets = 0
        rows_scanned = 0

        selected = [
            "label_raw", "label", "binary_label",
            "Flow Bytes/s", "Flow Packets/s"
        ]

        for batch in pf.iter_batches(
            batch_size=100000,
            columns=selected
        ):
            raw = batch.column(batch.schema.get_field_index("label_raw")).to_pylist()
            canonical = batch.column(batch.schema.get_field_index("label")).to_pylist()
            binary = batch.column(batch.schema.get_field_index("binary_label")).to_pylist()

            byte_values = batch.column(
                batch.schema.get_field_index("Flow Bytes/s")
            )
            packet_values = batch.column(
                batch.schema.get_field_index("Flow Packets/s")
            )

            for r, c, b in zip(raw, canonical, binary):
                label_counts[r] += 1
                expected_binary = 0 if r == "BENIGN" else 1

                if b != expected_binary:
                    bad_binary += 1

                if not isinstance(c, str) or not c:
                    raise RuntimeError("Missing canonical label")

            null_bytes += byte_values.null_count
            null_packets += packet_values.null_count
            rows_scanned += batch.num_rows

        assert rows_scanned == actual
        assert bad_binary == 0

        if kind == "rows":
            expected_labels = manifest["partitions"][group]["labels"]
            assert dict(label_counts) == expected_labels, (
                f"Label count mismatch for {group}"
            )

        counts[kind] = actual

        print("FILE:", path.name)
        print("RECORDS:", actual)
        print("FEATURES:", len(features))
        print("FILE SIZE MB:", round(path.stat().st_size / 1e6, 2))
        print("NULL Flow Bytes/s:", null_bytes)
        print("NULL Flow Packets/s:", null_packets)
        print("BINARY LABEL ERRORS:", bad_binary)

        if kind == "rows":
            print("RAW LABEL COUNTS:", dict(label_counts))

    assert counts["rows"] == expected_rows
    assert counts["unique"] == expected_unique

print("\nALL SIX PARQUET FILES VERIFIED.")
print("No model training performed.")
