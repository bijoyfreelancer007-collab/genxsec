import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb

ROOT = Path(sys.argv[1])
RUN = Path(sys.argv[2])

BASE = (
    RUN / "baseline_vs_no_port_validation"
    / "targeted_composite_shap_v2"
    / "full_population_shap_census_v1"
)
SOURCE = ROOT / "data/clean_cross_day/validation_unique.parquet"
PREDICTIONS = RUN / "validation_unique_best_iteration.parquet"
MODEL = RUN / "no_port_unique.json"
OUT = BASE / "feature_value_analysis_v1"

THRESHOLD = 0.00028314735391177237
EXPECTED_ROWS = 602449
EXPECTED_GROUP_PAIRS = 8

def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def describe(x):
    x = np.asarray(x, dtype=np.float64)
    finite = np.isfinite(x)
    v = x[finite]
    if len(v) == 0:
        return {
            "finite_n": 0, "missing_or_nonfinite_n": len(x),
            "mean": None, "std": None, "p05": None,
            "q25": None, "median": None, "q75": None,
            "p95": None, "iqr": None, "zero_fraction": None,
        }

    q = np.quantile(v, [0.05, 0.25, 0.50, 0.75, 0.95])
    return {
        "finite_n": int(len(v)),
        "missing_or_nonfinite_n": int(len(x) - len(v)),
        "mean": float(np.mean(v)),
        "std": float(np.std(v, ddof=0)),
        "p05": float(q[0]),
        "q25": float(q[1]),
        "median": float(q[2]),
        "q75": float(q[3]),
        "p95": float(q[4]),
        "iqr": float(q[3] - q[1]),
        "zero_fraction": float(np.mean(v == 0)),
    }

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite: {OUT}")

for path in [SOURCE, PREDICTIONS, MODEL]:
    if not path.is_file():
        raise FileNotFoundError(path)

booster = xgb.Booster()
booster.load_model(str(MODEL))
features = booster.feature_names

if len(features) != 76 or "Destination Port" in features:
    raise RuntimeError("Unexpected No-Port model feature schema")

required = list(dict.fromkeys(features + [
    "label", "binary_label",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Flow Bytes/s", "Flow Packets/s",
    "Fwd Packet Length Max", "Bwd Packet Length Max",
    "Destination Port", "ACK Flag Count",
    "SYN Flag Count", "FIN Flag Count",
    "RST Flag Count", "PSH Flag Count",
]))

print("========== LOAD SOURCE AND PREDICTIONS ==========")
df = pq.read_table(SOURCE, columns=required).to_pandas()
pred = pq.read_table(
    PREDICTIONS, columns=["binary_label", "attack_score"]
).to_pandas()

if len(df) != EXPECTED_ROWS or len(pred) != EXPECTED_ROWS:
    raise RuntimeError("Unexpected source or prediction row count")

if not np.array_equal(
    df["binary_label"].to_numpy(dtype=np.int8),
    pred["binary_label"].to_numpy(dtype=np.int8)
):
    raise RuntimeError("Source/prediction binary-label mismatch")

labels = df["label"].astype(str).to_numpy()
binary = df["binary_label"].to_numpy(dtype=np.int8)
scores = pred["attack_score"].to_numpy(dtype=np.float64)

outcomes = np.where(
    binary == 1,
    np.where(scores >= THRESHOLD, "TP", "FN"),
    np.where(scores >= THRESHOLD, "FP", "TN"),
)

zero_bytes = (
    df["Total Length of Fwd Packets"].eq(0)
    & df["Total Length of Bwd Packets"].eq(0)
)
forward_only = (
    df["Total Fwd Packets"].gt(0)
    & df["Total Backward Packets"].eq(0)
)
packet_without_bytes = (
    zero_bytes & forward_only
    & df["Flow Bytes/s"].eq(0)
    & df["Flow Packets/s"].gt(0)
)
zero_max = (
    df["Fwd Packet Length Max"].eq(0)
    & df["Bwd Packet Length Max"].eq(0)
)
ack_only = (
    df["ACK Flag Count"].eq(1)
    & df["SYN Flag Count"].eq(0)
    & df["FIN Flag Count"].eq(0)
    & df["RST Flag Count"].eq(0)
    & df["PSH Flag Count"].eq(0)
)
composite = (
    packet_without_bytes & zero_max
    & df["Destination Port"].eq(80)
    & ack_only
).to_numpy(dtype=bool)

if int(composite.sum()) != 11321:
    raise RuntimeError("Composite population count mismatch")

patterns = np.where(composite, "COMPOSITE", "NON_COMPOSITE")
keys = sorted(set(zip(labels, outcomes, patterns)))
masks = {
    key: (
        (labels == key[0])
        & (outcomes == key[1])
        & (patterns == key[2])
    )
    for key in keys
}
pairs = sorted(set((k[0], k[1]) for k in keys
                   if (k[0], k[1], "COMPOSITE") in masks
                   and (k[0], k[1], "NON_COMPOSITE") in masks))

if len(pairs) != EXPECTED_GROUP_PAIRS:
    raise RuntimeError(f"Expected 8 comparable pairs, found {len(pairs)}")

print("Rows:", len(df))
print("Features:", len(features))
print("Composite rows:", int(composite.sum()))
print("Comparable pairs:", len(pairs))

records = []
for label, outcome in pairs:
    cm = masks[(label, outcome, "COMPOSITE")]
    nm = masks[(label, outcome, "NON_COMPOSITE")]

    for feature in features:
        values = pd.to_numeric(
            df[feature], errors="coerce"
        ).to_numpy(dtype=np.float64, na_value=np.nan)

        cs = describe(values[cm])
        ns = describe(values[nm])

        def delta(field):
            a, b = cs[field], ns[field]
            return None if a is None or b is None else a - b

        records.append({
            "label": label,
            "outcome": outcome,
            "feature": feature,
            "composite_n": int(cm.sum()),
            "non_composite_n": int(nm.sum()),
            **{f"composite_{k}": v for k, v in cs.items()},
            **{f"non_composite_{k}": v for k, v in ns.items()},
            "delta_mean": delta("mean"),
            "delta_median": delta("median"),
            "delta_iqr": delta("iqr"),
            "delta_p05": delta("p05"),
            "delta_p95": delta("p95"),
            "delta_zero_fraction": delta("zero_fraction"),
        })

result = pd.DataFrame(records)

if len(result) != EXPECTED_GROUP_PAIRS * len(features):
    raise RuntimeError("Unexpected feature-value result count")

OUT.mkdir(parents=True, exist_ok=False)
csv_path = OUT / "composite_feature_value_distribution_deltas.csv"
result.to_csv(csv_path, index=False)

report = {
    "experiment": "full_population_feature_value_analysis_v1",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "source": str(SOURCE),
    "source_sha256": sha256_file(SOURCE),
    "prediction_sha256": sha256_file(PREDICTIONS),
    "model_sha256": sha256_file(MODEL),
    "threshold": THRESHOLD,
    "population_rows": len(df),
    "features": len(features),
    "composite_rows": int(composite.sum()),
    "non_composite_rows": int((~composite).sum()),
    "comparable_label_outcome_pairs": len(pairs),
    "feature_value_contrasts": len(result),
    "statistics": [
        "finite count", "missing/non-finite count", "mean", "population std",
        "P05", "Q25", "median", "Q75", "P95", "IQR", "zero fraction"
    ],
    "delta_definition": "composite minus non-composite",
    "inference": "descriptive full-population validation census; no tests",
    "test_partition_accessed": False,
    "model_retrained": False,
    "output_sha256": sha256_file(csv_path),
}
(OUT / "analysis_report.json").write_text(
    json.dumps(report, indent=2) + "\n"
)

print("\n========== OUTPUT ==========")
print("Feature-value contrasts:", len(result))
print("CSV:", csv_path)
print("Test partition accessed: NO")
print("Model retrained: NO")
print("FEATURE-VALUE ANALYSIS V1: PASS")
