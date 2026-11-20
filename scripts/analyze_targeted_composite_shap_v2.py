import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.home() / "research/genxsec"
RUN = Path((ROOT / "latest_no_port_ablation_run").read_text().strip())
V2 = RUN / "baseline_vs_no_port_validation/targeted_composite_shap_v2"

MANIFEST_PATH = V2 / "manifest.parquet"
SHAP_PATH = V2 / "shap_values.parquet"
META_PATH = V2 / "sampling_metadata.json"

OUTPUT_DIR = V2 / "analysis_v2"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    for path in (MANIFEST_PATH, SHAP_PATH, META_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {OUTPUT_DIR}"
        )

    print("========== LOAD V2 INPUTS ==========")
    manifest = pd.read_parquet(MANIFEST_PATH)
    shap = pd.read_parquet(SHAP_PATH)
    metadata = json.loads(META_PATH.read_text())

    if len(manifest) != 1054 or len(shap) != 1054:
        raise RuntimeError("Unexpected V2 row count")

    if manifest["row_index"].duplicated().any():
        raise RuntimeError("Duplicate row_index in manifest")

    if shap["row_index"].duplicated().any():
        raise RuntimeError("Duplicate row_index in SHAP output")

    if not np.array_equal(
        manifest["row_index"].to_numpy(),
        shap["row_index"].to_numpy(),
    ):
        raise RuntimeError("Manifest/SHAP row-index alignment failed")

    for col in ("label", "outcome", "composite"):
        if not np.array_equal(
            manifest[col].to_numpy(),
            shap[col].to_numpy(),
        ):
            raise RuntimeError(f"Manifest/SHAP {col} mismatch")

    for col in ("population_n", "stratum_sample_n", "sampling_seed"):
        if not np.array_equal(
            manifest[col].to_numpy(),
            shap[col].to_numpy(),
        ):
            raise RuntimeError(f"Manifest/SHAP {col} mismatch")

    feature_cols = [c for c in shap.columns if c.startswith("SHAP::")]

    if len(feature_cols) != 76:
        raise RuntimeError(f"Expected 76 SHAP columns, found {len(feature_cols)}")

    shap_matrix = shap[feature_cols].to_numpy(dtype=np.float64)

    if not np.isfinite(shap_matrix).all():
        raise RuntimeError("Non-finite SHAP values found")

    for col in (
        "base_value",
        "raw_margin",
        "predicted_probability",
        "additive_residual",
        "probability_alignment_error",
    ):
        values = shap[col].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise RuntimeError(f"Non-finite values in {col}")

    data = manifest[
        [
            "row_index",
            "label",
            "outcome",
            "composite",
            "pattern",
            "population_n",
            "stratum_sample_n",
            "sampling_seed",
        ]
    ].merge(
        shap[["row_index"] + feature_cols],
        on="row_index",
        how="inner",
        validate="one_to_one",
        sort=False,
    )

    data = data.sort_values("row_index").reset_index(drop=True)

    if len(data) != 1054:
        raise RuntimeError("Unexpected merged analysis row count")

    print("Manifest/SHAP alignment: PASS")
    print("Rows:", len(data))
    print("SHAP features:", len(feature_cols))
    print("Strata:", data.groupby(
        ["label", "outcome", "pattern"], sort=True
    ).ngroups)

    print("\n========== GROUP-LEVEL SHAP SUMMARIES ==========")
    group_records = []

    group_keys = ["label", "outcome", "pattern", "composite"]

    for key, group in data.groupby(group_keys, sort=True):
        label, outcome, pattern, composite = key
        values = group[feature_cols].to_numpy(dtype=np.float64)

        for j, col in enumerate(feature_cols):
            feature = col.removeprefix("SHAP::")
            signed = values[:, j]
            absolute = np.abs(signed)

            group_records.append({
                "label": label,
                "outcome": outcome,
                "pattern": pattern,
                "composite": bool(composite),
                "sample_n": int(len(group)),
                "population_n": int(group["population_n"].iloc[0]),
                "feature": feature,
                "mean_abs_shap": float(np.mean(absolute)),
                "mean_signed_shap": float(np.mean(signed)),
                "median_abs_shap": float(np.median(absolute)),
                "std_abs_shap": float(np.std(absolute, ddof=1))
                    if len(absolute) > 1 else 0.0,
            })

    group_summary = pd.DataFrame(group_records)

    print("Group-feature records:", len(group_summary))
    print("Expected records:", data.groupby(group_keys).ngroups * 76)

    print("\n========== WITHIN-OUTCOME COMPOSITE CONTRASTS ==========")
    comparison_records = []
    comparison_overview = []

    for (label, outcome), group in data.groupby(
        ["label", "outcome"], sort=True
    ):
        comp = group[group["composite"]]
        noncomp = group[~group["composite"]]

        if comp.empty or noncomp.empty:
            continue

        comp_values = comp[feature_cols].to_numpy(dtype=np.float64)
        noncomp_values = noncomp[feature_cols].to_numpy(dtype=np.float64)

        comparison_overview.append({
            "label": label,
            "outcome": outcome,
            "composite_sample_n": int(len(comp)),
            "non_composite_sample_n": int(len(noncomp)),
            "composite_population_n": int(comp["population_n"].iloc[0]),
            "non_composite_population_n": int(noncomp["population_n"].iloc[0]),
            "comparison_status": (
                "SMALL_COMPOSITE_SAMPLE"
                if len(comp) < 30 else "DESCRIPTIVE_COMPARISON"
            ),
        })

        for j, col in enumerate(feature_cols):
            feature = col.removeprefix("SHAP::")
            ca = np.abs(comp_values[:, j])
            na = np.abs(noncomp_values[:, j])
            cs = comp_values[:, j]
            ns = noncomp_values[:, j]

            comparison_records.append({
                "label": label,
                "outcome": outcome,
                "composite_sample_n": int(len(comp)),
                "non_composite_sample_n": int(len(noncomp)),
                "feature": feature,
                "composite_mean_abs_shap": float(np.mean(ca)),
                "non_composite_mean_abs_shap": float(np.mean(na)),
                "delta_mean_abs_shap": float(np.mean(ca) - np.mean(na)),
                "composite_mean_signed_shap": float(np.mean(cs)),
                "non_composite_mean_signed_shap": float(np.mean(ns)),
                "delta_mean_signed_shap": float(np.mean(cs) - np.mean(ns)),
            })

    comparisons = pd.DataFrame(comparison_records)
    comparison_overview = pd.DataFrame(comparison_overview)

    print("Comparable label/outcome groups:", len(comparison_overview))
    print("Feature contrast records:", len(comparisons))

    if len(comparison_overview) != 8:
        raise RuntimeError(
            f"Expected 8 composite/non-composite comparisons, "
            f"found {len(comparison_overview)}"
        )

    if len(comparisons) != 8 * 76:
        raise RuntimeError("Unexpected number of feature contrast records")

    print("\n========== TOP 10 FEATURES PER STRATUM ==========")
    top_group = (
        group_summary
        .sort_values(
            ["label", "outcome", "pattern", "mean_abs_shap"],
            ascending=[True, True, True, False],
            kind="mergesort",
        )
        .groupby(["label", "outcome", "pattern"], sort=True)
        .head(10)
        .reset_index(drop=True)
    )

    print("Top-feature records:", len(top_group))

    print("\n========== TOP 10 MAGNITUDE SHIFTS PER COMPARISON ==========")
    comparisons["abs_delta_mean_abs_shap"] = (
        comparisons["delta_mean_abs_shap"].abs()
    )

    top_deltas = (
        comparisons
        .sort_values(
            ["label", "outcome", "abs_delta_mean_abs_shap"],
            ascending=[True, True, False],
            kind="mergesort",
        )
        .groupby(["label", "outcome"], sort=True)
        .head(10)
        .reset_index(drop=True)
    )

    print("Top-delta records:", len(top_deltas))

    OUTPUT_DIR.mkdir(parents=False, exist_ok=False)

    group_path = OUTPUT_DIR / "group_feature_summary.csv"
    comparison_path = OUTPUT_DIR / "composite_vs_noncomposite_feature_deltas.csv"
    overview_path = OUTPUT_DIR / "comparison_overview.csv"
    top_group_path = OUTPUT_DIR / "top10_features_per_stratum.csv"
    top_delta_path = OUTPUT_DIR / "top10_composite_magnitude_shifts.csv"
    report_path = OUTPUT_DIR / "analysis_report.json"

    group_summary.to_csv(group_path, index=False)
    comparisons.to_csv(comparison_path, index=False)
    comparison_overview.to_csv(overview_path, index=False)
    top_group.to_csv(top_group_path, index=False)
    top_deltas.to_csv(top_delta_path, index=False)

    report = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Descriptive SHAP comparison between composite and "
            "non-composite samples within the same label and outcome"
        ),
        "source_partition": "validation_unique",
        "sample_rows": int(len(data)),
        "strata": int(data.groupby(group_keys).ngroups),
        "feature_count": int(len(feature_cols)),
        "comparison_groups": int(len(comparison_overview)),
        "feature_contrast_rows": int(len(comparisons)),
        "root_seed": metadata.get("root_seed"),
        "threshold": metadata.get("threshold"),
        "threshold_note": metadata.get("threshold_note"),
        "model_retrained": False,
        "test_partition_accessed": False,
        "shap_interpretation": (
            "SHAP contributions are in raw-margin/log-odds space. "
            "Mean absolute SHAP describes attribution magnitude; "
            "mean signed SHAP describes average direction."
        ),
        "comparison_method": (
            "For each label/outcome pair containing both patterns, "
            "compute separate sample means and composite-minus-"
            "non-composite differences for each feature."
        ),
        "limitations": [
            "The sample is outcome- and composite-stratified, not population-representative.",
            "Comparisons are descriptive and conditioned on the model outcome (TP, FN, FP, TN).",
            "Composite TP samples for Slowhttptest and slowloris contain only 11 and 8 rows.",
            "No composite sample exists in some label/outcome cells; those cells are not compared.",
            "No p-values, confidence claims, or causal claims are produced.",
            "SHAP attribution differences do not establish causal feature effects.",
            "Destination Port is used to define the composite subgroup but is excluded from the No-Port model.",
            "All analyses use validation data; no independent test evaluation is performed.",
        ],
        "input_sha256": {
            str(MANIFEST_PATH): sha256_file(MANIFEST_PATH),
            str(SHAP_PATH): sha256_file(SHAP_PATH),
            str(META_PATH): sha256_file(META_PATH),
        },
        "outputs": {
            "group_feature_summary": str(group_path),
            "composite_vs_noncomposite_feature_deltas": str(comparison_path),
            "comparison_overview": str(overview_path),
            "top10_features_per_stratum": str(top_group_path),
            "top10_composite_magnitude_shifts": str(top_delta_path),
        },
    }

    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )

    print("\n========== COMPARISON OVERVIEW ==========")
    print(comparison_overview.to_string(index=False))

    print("\n========== TOP COMPOSITE MAGNITUDE SHIFTS ==========")
    for (label, outcome), subset in top_deltas.groupby(
        ["label", "outcome"], sort=True
    ):
        print(f"\n{label} | {outcome}")
        print(
            subset[
                [
                    "feature",
                    "composite_sample_n",
                    "non_composite_sample_n",
                    "delta_mean_abs_shap",
                    "delta_mean_signed_shap",
                ]
            ].head(10).to_string(index=False)
        )

    print("\n========== OUTPUTS ==========")
    for path in (
        group_path,
        comparison_path,
        overview_path,
        top_group_path,
        top_delta_path,
        report_path,
    ):
        print(path.name, "|", path.stat().st_size, "bytes")

    print("\nV2 DESCRIPTIVE SHAP ANALYSIS: PASS")
    print("Test partition accessed: False")
    print("Existing V1/V2 source artifacts overwritten: False")


if __name__ == "__main__":
    main()
