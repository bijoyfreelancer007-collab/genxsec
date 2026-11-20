import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd


ROOT = Path.home() / "research/genxsec"
RUN = Path((ROOT / "latest_no_port_ablation_run").read_text().strip())
V2 = RUN / "baseline_vs_no_port_validation/targeted_composite_shap_v2"
ANALYSIS = V2 / "analysis_v2"

MANIFEST_PATH = V2 / "manifest.parquet"
SHAP_PATH = V2 / "shap_values.parquet"
OUTPUT_DIR = ANALYSIS / "finite_population_uncertainty_v1"

FAMILY_ALPHA = 0.05
EXPECTED_GROUPS = 8
EXPECTED_FEATURES = 76


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def finite_population_difference(x, y, population_x, population_y):
    """
    Difference in means: x minus y.
    Variance uses SRS-without-replacement finite-population correction:
        (1 - n/N) * s^2/n
    Confidence intervals use a normal approximation.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    nx, ny = len(x), len(y)
    Nx, Ny = int(population_x), int(population_y)

    if nx < 2 or ny < 2:
        raise ValueError("At least two observations required per sample")
    if Nx < nx or Ny < ny:
        raise ValueError("Sample count exceeds population count")

    mean_x = float(x.mean())
    mean_y = float(y.mean())
    delta = mean_x - mean_y

    var_x = (1.0 - nx / Nx) * float(x.var(ddof=1)) / nx
    var_y = (1.0 - ny / Ny) * float(y.var(ddof=1)) / ny

    se = float(np.sqrt(max(0.0, var_x + var_y)))

    return {
        "mean_composite": mean_x,
        "mean_non_composite": mean_y,
        "delta": delta,
        "se_composite_mean": float(np.sqrt(max(0.0, var_x))),
        "se_non_composite_mean": float(np.sqrt(max(0.0, var_y))),
        "se_difference": se,
        "composite_sampling_fraction": nx / Nx,
        "non_composite_sampling_fraction": ny / Ny,
        "composite_fpc": float(np.sqrt(max(0.0, 1.0 - nx / Nx))),
        "non_composite_fpc": float(np.sqrt(max(0.0, 1.0 - ny / Ny))),
    }


def main():
    if not ANALYSIS.is_dir():
        raise FileNotFoundError(ANALYSIS)
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {OUTPUT_DIR}"
        )

    for path in (MANIFEST_PATH, SHAP_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    print("========== LOAD AND VALIDATE V2 INPUTS ==========")
    manifest = pd.read_parquet(MANIFEST_PATH)
    shap = pd.read_parquet(SHAP_PATH)

    if len(manifest) != 1054 or len(shap) != 1054:
        raise RuntimeError("Unexpected V2 row count")

    if not np.array_equal(
        manifest["row_index"].to_numpy(),
        shap["row_index"].to_numpy(),
    ):
        raise RuntimeError("Manifest/SHAP row alignment failure")

    features = [c for c in shap.columns if c.startswith("SHAP::")]
    if len(features) != EXPECTED_FEATURES:
        raise RuntimeError(f"Expected {EXPECTED_FEATURES} features")

    data = manifest[
        ["row_index", "label", "outcome", "composite", "population_n"]
    ].merge(
        shap[["row_index"] + features],
        on="row_index",
        how="inner",
        validate="one_to_one",
        sort=False,
    ).sort_values("row_index").reset_index(drop=True)

    values = data[features].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise RuntimeError("Non-finite SHAP values")

    print("Rows:", len(data))
    print("Features:", len(features))

    print("\n========== BUILD FINITE-POPULATION CONTRASTS ==========")
    records = []
    comparison_groups = 0

    for (label, outcome), group in data.groupby(
        ["label", "outcome"], sort=True
    ):
        comp = group[group["composite"]]
        noncomp = group[~group["composite"]]

        if comp.empty or noncomp.empty:
            continue

        comparison_groups += 1

        Nx_values = comp["population_n"].unique()
        Ny_values = noncomp["population_n"].unique()

        if len(Nx_values) != 1 or len(Ny_values) != 1:
            raise RuntimeError("Inconsistent population_n within stratum")

        Nx = int(Nx_values[0])
        Ny = int(Ny_values[0])

        if Nx < len(comp) or Ny < len(noncomp):
            raise RuntimeError("Invalid sample/population sizes")

        comp_matrix = comp[features].to_numpy(dtype=np.float64)
        noncomp_matrix = noncomp[features].to_numpy(dtype=np.float64)

        for j, col in enumerate(features):
            feature = col.removeprefix("SHAP::")

            abs_result = finite_population_difference(
                np.abs(comp_matrix[:, j]),
                np.abs(noncomp_matrix[:, j]),
                Nx,
                Ny,
            )

            signed_result = finite_population_difference(
                comp_matrix[:, j],
                noncomp_matrix[:, j],
                Nx,
                Ny,
            )

            records.append({
                "label": label,
                "outcome": outcome,
                "feature": feature,
                "composite_sample_n": len(comp),
                "non_composite_sample_n": len(noncomp),
                "composite_population_n": Nx,
                "non_composite_population_n": Ny,

                "delta_mean_abs_shap": abs_result["delta"],
                "se_delta_mean_abs_shap": abs_result["se_difference"],
                "pointwise95_abs_low": (
                    abs_result["delta"]
                    - NormalDist().inv_cdf(0.975)
                    * abs_result["se_difference"]
                ),
                "pointwise95_abs_high": (
                    abs_result["delta"]
                    + NormalDist().inv_cdf(0.975)
                    * abs_result["se_difference"]
                ),
                "composite_mean_abs_shap": abs_result["mean_composite"],
                "non_composite_mean_abs_shap": abs_result["mean_non_composite"],

                "delta_mean_signed_shap": signed_result["delta"],
                "se_delta_mean_signed_shap": signed_result["se_difference"],
                "pointwise95_signed_low": (
                    signed_result["delta"]
                    - NormalDist().inv_cdf(0.975)
                    * signed_result["se_difference"]
                ),
                "pointwise95_signed_high": (
                    signed_result["delta"]
                    + NormalDist().inv_cdf(0.975)
                    * signed_result["se_difference"]
                ),
                "composite_mean_signed_shap": signed_result["mean_composite"],
                "non_composite_mean_signed_shap": signed_result["mean_non_composite"],

                "composite_sampling_fraction": (
                    abs_result["composite_sampling_fraction"]
                ),
                "non_composite_sampling_fraction": (
                    abs_result["non_composite_sampling_fraction"]
                ),
                "composite_fpc": abs_result["composite_fpc"],
                "non_composite_fpc": abs_result["non_composite_fpc"],
            })

    if comparison_groups != EXPECTED_GROUPS:
        raise RuntimeError(
            f"Expected {EXPECTED_GROUPS} comparison groups, "
            f"found {comparison_groups}"
        )

    result = pd.DataFrame(records)

    expected_rows = EXPECTED_GROUPS * EXPECTED_FEATURES
    if len(result) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} feature contrasts, found {len(result)}"
        )

    print("Comparison groups:", comparison_groups)
    print("Feature contrasts:", len(result))
    print("Mean metrics per contrast: absolute SHAP and signed SHAP")

    print("\n========== MULTIPLE-COMPARISON INTERVALS ==========")
    interval_count = len(result) * 2
    bonferroni_critical = NormalDist().inv_cdf(
        1.0 - FAMILY_ALPHA / (2.0 * interval_count)
    )

    result["bonferroni95_abs_low"] = (
        result["delta_mean_abs_shap"]
        - bonferroni_critical * result["se_delta_mean_abs_shap"]
    )
    result["bonferroni95_abs_high"] = (
        result["delta_mean_abs_shap"]
        + bonferroni_critical * result["se_delta_mean_abs_shap"]
    )
    result["bonferroni95_signed_low"] = (
        result["delta_mean_signed_shap"]
        - bonferroni_critical * result["se_delta_mean_signed_shap"]
    )
    result["bonferroni95_signed_high"] = (
        result["delta_mean_signed_shap"]
        + bonferroni_critical * result["se_delta_mean_signed_shap"]
    )

    result["pointwise_abs_interval_excludes_zero"] = (
        (result["pointwise95_abs_low"] > 0)
        | (result["pointwise95_abs_high"] < 0)
    )
    result["bonferroni_abs_interval_excludes_zero"] = (
        (result["bonferroni95_abs_low"] > 0)
        | (result["bonferroni95_abs_high"] < 0)
    )
    result["pointwise_signed_interval_excludes_zero"] = (
        (result["pointwise95_signed_low"] > 0)
        | (result["pointwise95_signed_high"] < 0)
    )
    result["bonferroni_signed_interval_excludes_zero"] = (
        (result["bonferroni95_signed_low"] > 0)
        | (result["bonferroni95_signed_high"] < 0)
    )

    print("Intervals:", interval_count)
    print("Bonferroni normal critical value:", bonferroni_critical)
    print(
        "Pointwise abs intervals excluding zero:",
        int(result["pointwise_abs_interval_excludes_zero"].sum()),
        "/", len(result),
    )
    print(
        "Bonferroni abs intervals excluding zero:",
        int(result["bonferroni_abs_interval_excludes_zero"].sum()),
        "/", len(result),
    )
    print(
        "Pointwise signed intervals excluding zero:",
        int(result["pointwise_signed_interval_excludes_zero"].sum()),
        "/", len(result),
    )
    print(
        "Bonferroni signed intervals excluding zero:",
        int(result["bonferroni_signed_interval_excludes_zero"].sum()),
        "/", len(result),
    )

    print("\n========== SAMPLE FRACTION / CENSUS CHECK ==========")
    overview = (
        result[
            [
                "label", "outcome",
                "composite_sample_n", "non_composite_sample_n",
                "composite_population_n", "non_composite_population_n",
                "composite_sampling_fraction", "non_composite_sampling_fraction",
                "composite_fpc", "non_composite_fpc",
            ]
        ]
        .drop_duplicates()
        .sort_values(["label", "outcome"])
        .reset_index(drop=True)
    )

    print(overview.to_string(index=False))

    OUTPUT_DIR.mkdir(parents=False, exist_ok=False)
    result_path = OUTPUT_DIR / "finite_population_shap_intervals.csv"
    overview_path = OUTPUT_DIR / "sampling_fraction_overview.csv"
    report_path = OUTPUT_DIR / "uncertainty_report.json"

    result.to_csv(result_path, index=False)
    overview.to_csv(overview_path, index=False)

    report = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": (
            "Finite-population variance for independent simple random "
            "samples without replacement within each label/outcome/pattern "
            "stratum; variance of each mean is (1 - n/N) * s^2/n."
        ),
        "interval_method": (
            "Normal-approximation intervals using finite-population "
            "standard errors. Pointwise 95% intervals and Bonferroni "
            "family-wise 95% intervals are both reported."
        ),
        "source_partition": "validation_unique",
        "comparison_groups": comparison_groups,
        "features_per_group": len(features),
        "feature_contrasts": len(result),
        "intervals_across_both_metrics": interval_count,
        "family_alpha": FAMILY_ALPHA,
        "bonferroni_critical_value": bonferroni_critical,
        "test_partition_accessed": False,
        "model_retrained": False,
        "limitations": [
            "Intervals quantify row-sampling uncertainty within the fixed validation population only.",
            "They do not quantify model-training, threshold-selection, SHAP-estimator, or dataset-construction uncertainty.",
            "Normal approximation may be imperfect for skewed SHAP distributions.",
            "The comparisons are conditional on the validation-selected TP/FN/FP/TN outcome groups.",
            "Bonferroni intervals are conservative and are not causal evidence.",
            "No independent test evaluation is performed.",
        ],
        "input_sha256": {
            str(MANIFEST_PATH): sha256_file(MANIFEST_PATH),
            str(SHAP_PATH): sha256_file(SHAP_PATH),
        },
        "outputs": {
            "intervals": str(result_path),
            "sampling_overview": str(overview_path),
        },
    }

    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )

    print("\n========== OUTPUTS ==========")
    for path in (result_path, overview_path, report_path):
        print(path.name, "|", path.stat().st_size, "bytes")

    print("\nFINITE-POPULATION SHAP UNCERTAINTY ANALYSIS: PASS")
    print("Test partition accessed: False")


if __name__ == "__main__":
    main()
