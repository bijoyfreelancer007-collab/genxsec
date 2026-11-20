import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(sys.argv[1])
RUN = Path(sys.argv[2])

BASE = (
    RUN / "baseline_vs_no_port_validation"
    / "targeted_composite_shap_v2"
    / "full_population_shap_census_v1"
)
INPUT = BASE / "full_population_shap.parquet"
OUT = BASE / "analysis_v1"

EXPECTED_ROWS = 602449
EXPECTED_FEATURES = 76
EXPECTED_COMPOSITE = 11321
EXPECTED_NON_COMPOSITE = 591128

QUANTILES = [0.05, 0.25, 0.50, 0.75, 0.95]
ABS_QUANTILES = [0.50, 0.90, 0.95, 0.99]


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def describe_shap(x):
    x = np.asarray(x, dtype=np.float64)
    ax = np.abs(x)

    q = np.quantile(x, QUANTILES, method="linear")
    aq = np.quantile(ax, ABS_QUANTILES, method="linear")

    return {
        "mean_signed_shap": float(np.mean(x)),
        "mean_absolute_shap": float(np.mean(ax)),
        "population_std_signed_shap": float(np.std(x, ddof=0)),
        "q05_signed_shap": float(q[0]),
        "q25_signed_shap": float(q[1]),
        "median_signed_shap": float(q[2]),
        "q75_signed_shap": float(q[3]),
        "q95_signed_shap": float(q[4]),
        "median_absolute_shap": float(aq[0]),
        "p90_absolute_shap": float(aq[1]),
        "p95_absolute_shap": float(aq[2]),
        "p99_absolute_shap": float(aq[3]),
        "positive_fraction": float(np.mean(x > 0)),
        "negative_fraction": float(np.mean(x < 0)),
        "zero_fraction": float(np.mean(x == 0)),
    }


if not INPUT.is_file():
    raise FileNotFoundError(INPUT)

if OUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite existing analysis directory: {OUT}"
    )

print("========== FULL-POPULATION SHAP ANALYSIS V1 ==========")
print("Input:", INPUT)
print("Output:", OUT)

pf = pq.ParquetFile(INPUT)
schema_names = pf.schema.names
feature_columns = [
    name for name in schema_names if name.startswith("SHAP::")
]

if pf.metadata.num_rows != EXPECTED_ROWS:
    raise RuntimeError(
        f"Unexpected input row count: {pf.metadata.num_rows}"
    )
if len(feature_columns) != EXPECTED_FEATURES:
    raise RuntimeError(
        f"Expected {EXPECTED_FEATURES} SHAP columns, "
        f"found {len(feature_columns)}"
    )

required = [
    "row_index", "label", "outcome", "composite",
    "raw_margin", "predicted_probability",
    *feature_columns,
]
if not set(required).issubset(schema_names):
    raise RuntimeError("Required columns missing from SHAP parquet")

print("\nLoading validation SHAP census...")
table = pq.read_table(INPUT, columns=required)
df = table.to_pandas()
del table

if len(df) != EXPECTED_ROWS:
    raise RuntimeError("Loaded row count mismatch")

row_index = df["row_index"].to_numpy(dtype=np.int64)
if not np.array_equal(row_index, np.arange(EXPECTED_ROWS)):
    raise RuntimeError("row_index is not exactly sequential")

if not df[feature_columns].notna().all().all():
    raise RuntimeError("NaN found in SHAP matrix")

X_check = df[feature_columns].to_numpy(dtype=np.float32, copy=False)
if not np.isfinite(X_check).all():
    raise RuntimeError("Non-finite SHAP contribution found")
del X_check

labels = df["label"].astype(str).to_numpy()
outcomes = df["outcome"].astype(str).to_numpy()
composite = df["composite"].to_numpy(dtype=bool)
pattern = np.where(composite, "COMPOSITE", "NON_COMPOSITE")

composite_n = int(composite.sum())
non_composite_n = int((~composite).sum())

if composite_n != EXPECTED_COMPOSITE:
    raise RuntimeError(f"Unexpected composite count: {composite_n}")
if non_composite_n != EXPECTED_NON_COMPOSITE:
    raise RuntimeError(
        f"Unexpected non-composite count: {non_composite_n}"
    )

keys = sorted(set(zip(labels, outcomes, pattern)))
masks = {
    key: (
        (labels == key[0])
        & (outcomes == key[1])
        & (pattern == key[2])
    )
    for key in keys
}

if len(keys) != 19:
    raise RuntimeError(f"Expected 19 groups, found {len(keys)}")

print("Rows:", len(df))
print("Features:", len(feature_columns))
print("Groups:", len(keys))
print("Composite:", composite_n)
print("Non-composite:", non_composite_n)

# Exact descriptive statistics over every stored validation contribution.
group_records = []
overall_records = []

for feature in feature_columns:
    values = df[feature].to_numpy(dtype=np.float64)

    overall = describe_shap(values)
    overall_records.append({
        "feature": feature.removeprefix("SHAP::"),
        "population_n": len(values),
        **overall,
    })

    for key in keys:
        mask = masks[key]
        x = values[mask]

        group_records.append({
            "label": key[0],
            "outcome": key[1],
            "pattern": key[2],
            "population_n": int(mask.sum()),
            "feature": feature.removeprefix("SHAP::"),
            **describe_shap(x),
        })

group_stats = pd.DataFrame(group_records)
overall_stats = pd.DataFrame(overall_records)

# Descriptive composite-minus-non-composite contrasts.
contrast_records = []
pair_keys = sorted(set((k[0], k[1]) for k in keys))

for label, outcome in pair_keys:
    comp_key = (label, outcome, "COMPOSITE")
    noncomp_key = (label, outcome, "NON_COMPOSITE")

    if comp_key not in masks or noncomp_key not in masks:
        continue

    comp_mask = masks[comp_key]
    noncomp_mask = masks[noncomp_key]

    for feature in feature_columns:
        values = df[feature].to_numpy(dtype=np.float64)
        comp_values = values[comp_mask]
        noncomp_values = values[noncomp_mask]

        comp_stats = describe_shap(comp_values)
        noncomp_stats = describe_shap(noncomp_values)

        contrast_records.append({
            "label": label,
            "outcome": outcome,
            "composite_n": int(comp_mask.sum()),
            "non_composite_n": int(noncomp_mask.sum()),
            "feature": feature.removeprefix("SHAP::"),
            "delta_mean_absolute_shap": (
                comp_stats["mean_absolute_shap"]
                - noncomp_stats["mean_absolute_shap"]
            ),
            "delta_mean_signed_shap": (
                comp_stats["mean_signed_shap"]
                - noncomp_stats["mean_signed_shap"]
            ),
            "delta_median_absolute_shap": (
                comp_stats["median_absolute_shap"]
                - noncomp_stats["median_absolute_shap"]
            ),
            "delta_median_signed_shap": (
                comp_stats["median_signed_shap"]
                - noncomp_stats["median_signed_shap"]
            ),
            "delta_p95_absolute_shap": (
                comp_stats["p95_absolute_shap"]
                - noncomp_stats["p95_absolute_shap"]
            ),
        })

contrasts = pd.DataFrame(contrast_records)

# Score and raw-margin distribution by full-population group.
score_records = []
for key in keys:
    mask = masks[key]
    score = df.loc[mask, "predicted_probability"].to_numpy(
        dtype=np.float64
    )
    margin = df.loc[mask, "raw_margin"].to_numpy(dtype=np.float64)

    score_records.append({
        "label": key[0],
        "outcome": key[1],
        "pattern": key[2],
        "population_n": int(mask.sum()),
        "mean_probability": float(np.mean(score)),
        "median_probability": float(np.quantile(score, 0.50)),
        "p90_probability": float(np.quantile(score, 0.90)),
        "p99_probability": float(np.quantile(score, 0.99)),
        "mean_raw_margin": float(np.mean(margin)),
        "median_raw_margin": float(np.median(margin)),
    })

score_stats = pd.DataFrame(score_records)

# Top 10 features within each complete population group.
top_records = []
for key in keys:
    part = group_stats[
        (group_stats["label"] == key[0])
        & (group_stats["outcome"] == key[1])
        & (group_stats["pattern"] == key[2])
    ].sort_values(
        "mean_absolute_shap", ascending=False, kind="mergesort"
    ).head(10)

    for rank, (_, row) in enumerate(part.iterrows(), start=1):
        top_records.append({
            "label": key[0],
            "outcome": key[1],
            "pattern": key[2],
            "rank": rank,
            "feature": row["feature"],
            "population_n": int(row["population_n"]),
            "mean_absolute_shap": float(row["mean_absolute_shap"]),
            "mean_signed_shap": float(row["mean_signed_shap"]),
            "median_absolute_shap": float(row["median_absolute_shap"]),
        })

top10 = pd.DataFrame(top_records)

# Population-weighted overall mean absolute contribution ranking.
overall_stats = overall_stats.sort_values(
    "mean_absolute_shap", ascending=False, kind="mergesort"
).reset_index(drop=True)
overall_stats.insert(
    0, "rank", np.arange(1, len(overall_stats) + 1)
)

OUT.mkdir(parents=True, exist_ok=False)

outputs = {
    "feature_group_population_stats.csv": group_stats,
    "composite_noncomposite_population_deltas.csv": contrasts,
    "group_score_distribution.csv": score_stats,
    "top10_features_per_group.csv": top10,
    "overall_population_feature_ranking.csv": overall_stats,
}

for filename, frame in outputs.items():
    frame.to_csv(OUT / filename, index=False)

report = {
    "experiment": "full_population_shap_census_analysis_v1",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "input": str(INPUT),
    "input_sha256": sha256_file(INPUT),
    "validation_population_rows": len(df),
    "shap_features": len(feature_columns),
    "group_count": len(keys),
    "composite_rows": composite_n,
    "non_composite_rows": non_composite_n,
    "group_feature_statistics": len(group_stats),
    "composite_noncomposite_contrasts": len(contrasts),
    "score_distribution_groups": len(score_stats),
    "top10_records": len(top10),
    "quantile_method": "NumPy linear interpolation over all group values",
    "standard_deviation": "population standard deviation (ddof=0)",
    "contrast_definition": "composite minus non-composite, within label/outcome",
    "inference": (
        "Descriptive full-population census of validation_unique only; "
        "no sampling confidence intervals or significance tests"
    ),
    "limitations": [
        "The census covers validation_unique, not the independent test partition.",
        "TP/FN/FP/TN groups are conditional on the validation-selected threshold.",
        "SHAP values explain this fitted model, not causal feature effects.",
        "Composite status is a descriptive subgroup definition and includes "
        "Destination Port, which is excluded from the No-Port model.",
        "The findings do not remove model-training, dataset, threshold-selection, "
        "or external-generalization uncertainty."
    ],
    "test_partition_accessed": False,
    "model_retrained": False,
    "files": {
        filename: {
            "rows": len(frame),
            "sha256": sha256_file(OUT / filename),
        }
        for filename, frame in outputs.items()
    },
}
(OUT / "analysis_report.json").write_text(
    json.dumps(report, indent=2) + "\n"
)

print("\n========== ANALYSIS OUTPUTS ==========")
for filename, frame in outputs.items():
    print(f"{filename}: {len(frame)} rows")

print("\nContrast pairs:", len(pair_keys))
print("Comparable composite/non-composite pairs:", len(contrasts) // 76)
print("Test partition accessed: NO")
print("Model retrained: NO")
print("Output:", OUT)
print("FULL-POPULATION DESCRIPTIVE ANALYSIS: PASS")
