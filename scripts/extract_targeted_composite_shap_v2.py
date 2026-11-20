import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shap
import xgboost as xgb
from scipy.special import expit


ROOT = Path.home() / "research/genxsec"
RUN = Path((ROOT / "latest_no_port_ablation_run").read_text().strip())
AUDIT = RUN / "baseline_vs_no_port_validation"
V2 = AUDIT / "targeted_composite_shap_v2"

SOURCE_PATH = ROOT / "data/clean_cross_day/validation_unique.parquet"
PRED_PATH = RUN / "validation_unique_best_iteration.parquet"
MODEL_PATH = RUN / "no_port_unique.json"
MANIFEST_PATH = V2 / "manifest.parquet"
SAMPLING_METADATA_PATH = V2 / "sampling_metadata.json"

OUTPUT_PATH = V2 / "shap_values.parquet"
REPORT_PATH = V2 / "shap_extraction_report.json"

BEST_ROUNDS = 251
TOTAL_ROUNDS = 300

COMPOSITE_COLUMNS = [
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Fwd Packet Length Max",
    "Bwd Packet Length Max",
    "Destination Port",
    "ACK Flag Count",
    "SYN Flag Count",
    "FIN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    print("========== TARGETED COMPOSITE SHAP V2 EXTRACTION ==========")
    print("Run:", RUN)
    print("Output directory:", V2)

    required = [
        SOURCE_PATH, PRED_PATH, MODEL_PATH,
        MANIFEST_PATH, SAMPLING_METADATA_PATH,
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    for path in [OUTPUT_PATH, REPORT_PATH,
                 OUTPUT_PATH.with_suffix(".tmp.parquet"),
                 REPORT_PATH.with_suffix(".tmp.json")]:
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing output: {path}"
            )

    sampling_meta = json.loads(SAMPLING_METADATA_PATH.read_text())
    threshold = float(sampling_meta["threshold"])

    print("\n========== LOAD AND VERIFY V2 MANIFEST ==========")
    manifest = pd.read_parquet(MANIFEST_PATH)

    required_manifest_columns = [
        "row_index", "label", "outcome", "composite",
        "population_n", "stratum_sample_n", "sampling_seed",
        "root_seed", "rng_algorithm", "pattern",
    ]
    missing = set(required_manifest_columns) - set(manifest.columns)
    if missing:
        raise RuntimeError(f"Manifest columns missing: {sorted(missing)}")

    if len(manifest) != 1054:
        raise RuntimeError(f"Unexpected manifest row count: {len(manifest)}")

    indices = manifest["row_index"].to_numpy(dtype=np.int64)

    if manifest["row_index"].duplicated().any():
        raise RuntimeError("Duplicate manifest row indices")

    if (indices < 0).any() or (indices >= 602449).any():
        raise RuntimeError("Manifest row index outside validation partition")

    if not np.all(np.diff(indices) > 0):
        raise RuntimeError("Manifest row indices are not strictly sorted")

    expected_pattern = np.where(
        manifest["composite"].to_numpy(dtype=bool),
        "COMPOSITE", "NON_COMPOSITE"
    )
    if not np.array_equal(
        manifest["pattern"].astype(str).to_numpy(), expected_pattern
    ):
        raise RuntimeError("Manifest pattern/composite mismatch")

    grouped = manifest.groupby(
        ["label", "outcome", "composite"], sort=True
    )
    if len(grouped) != 19:
        raise RuntimeError(f"Expected 19 strata; found {len(grouped)}")

    for key, group in grouped:
        if group["stratum_sample_n"].nunique() != 1:
            raise RuntimeError(f"Inconsistent sample_n in stratum {key}")
        if len(group) != int(group["stratum_sample_n"].iloc[0]):
            raise RuntimeError(f"Sample count mismatch in stratum {key}")
        if group["sampling_seed"].nunique() != 1:
            raise RuntimeError(f"Inconsistent seed in stratum {key}")

    print("Manifest rows:", len(manifest))
    print("Unique row indices:", manifest["row_index"].nunique())
    print("Strata:", len(grouped))
    print("Threshold:", repr(threshold))

    print("\n========== LOAD VALIDATION SOURCE AND PREDICTIONS ==========")
    booster = xgb.Booster()
    booster.load_model(str(MODEL_PATH))

    features = booster.feature_names
    if features is None or len(features) != 76:
        raise RuntimeError("Saved model does not have 76 named features")
    if "Destination Port" in features:
        raise RuntimeError("Destination Port unexpectedly in model")
    if booster.num_boosted_rounds() != TOTAL_ROUNDS:
        raise RuntimeError("Saved booster is not the expected 300-round model")

    source_columns = list(dict.fromkeys(
        features + ["label", "binary_label"] + COMPOSITE_COLUMNS
    ))
    source_table = pq.read_table(SOURCE_PATH, columns=source_columns)

    if source_table.num_rows != 602449:
        raise RuntimeError("Unexpected validation source row count")

    pred_table = pq.read_table(
        PRED_PATH, columns=["binary_label", "attack_score"]
    )
    if pred_table.num_rows != 602449:
        raise RuntimeError("Unexpected validation prediction row count")

    selected_source = source_table.take(pa.array(indices, type=pa.int64()))
    selected_pred = pred_table.take(pa.array(indices, type=pa.int64()))

    sample = selected_source.to_pandas()
    pred_sample = selected_pred.to_pandas()

    labels = sample["label"].astype(str).to_numpy()
    binary = sample["binary_label"].to_numpy(dtype=np.int8)
    pred_binary = pred_sample["binary_label"].to_numpy(dtype=np.int8)
    scores = pred_sample["attack_score"].to_numpy(dtype=np.float64)

    if not np.array_equal(binary, pred_binary):
        raise RuntimeError("Selected sample prediction label mismatch")
    if not np.array_equal(
        (labels != "BENIGN").astype(np.int8), binary
    ):
        raise RuntimeError("Multiclass/binary label mismatch")

    predicted_attack = scores >= threshold
    outcomes = np.where(
        (binary == 1) & predicted_attack, "TP",
        np.where(
            (binary == 1) & ~predicted_attack, "FN",
            np.where(
                (binary == 0) & predicted_attack, "FP", "TN"
            ),
        ),
    )

    zero_bytes = (
        sample["Total Length of Fwd Packets"].eq(0)
        & sample["Total Length of Bwd Packets"].eq(0)
    )
    forward_only = (
        sample["Total Fwd Packets"].gt(0)
        & sample["Total Backward Packets"].eq(0)
    )
    packet_without_bytes = (
        zero_bytes
        & forward_only
        & sample["Flow Bytes/s"].eq(0)
        & sample["Flow Packets/s"].gt(0)
    )
    zero_max = (
        sample["Fwd Packet Length Max"].eq(0)
        & sample["Bwd Packet Length Max"].eq(0)
    )
    ack_only = (
        sample["ACK Flag Count"].eq(1)
        & sample["SYN Flag Count"].eq(0)
        & sample["FIN Flag Count"].eq(0)
        & sample["RST Flag Count"].eq(0)
        & sample["PSH Flag Count"].eq(0)
    )
    composite = (
        packet_without_bytes
        & zero_max
        & sample["Destination Port"].eq(80)
        & ack_only
    ).to_numpy(dtype=bool)

    checks = {
        "label": np.array_equal(
            labels, manifest["label"].astype(str).to_numpy()
        ),
        "outcome": np.array_equal(
            outcomes, manifest["outcome"].astype(str).to_numpy()
        ),
        "composite": np.array_equal(
            composite, manifest["composite"].to_numpy(dtype=bool)
        ),
    }
    print("Selected row label check:", "PASS" if checks["label"] else "FAIL")
    print("Selected row outcome check:", "PASS" if checks["outcome"] else "FAIL")
    print("Composite definition check:",
          "PASS" if checks["composite"] else "FAIL")

    if not all(checks.values()):
        raise RuntimeError("V2 manifest row integrity check failed")

    X = sample[features].to_numpy(dtype=np.float32, copy=True)
    if np.isinf(X).any():
        raise RuntimeError("Infinite model feature values found")

    nan_feature_values = int(np.isnan(X).sum())
    print("Feature matrix:", X.shape)
    print("NaN feature values:", nan_feature_values)
    print("Infinite feature values: 0")

    print("\n========== SLICE SAVED MODEL TO 251 ROUNDS ==========")
    model = booster[:BEST_ROUNDS]

    if model.num_boosted_rounds() != BEST_ROUNDS:
        raise RuntimeError("Best-iteration model slice failed")
    if model.feature_names != features:
        raise RuntimeError("Feature order changed during model slicing")

    dmatrix = xgb.DMatrix(X, feature_names=features)
    raw_margin = model.predict(dmatrix, output_margin=True).astype(
        np.float64, copy=False
    )
    predicted_probability = model.predict(dmatrix).astype(
        np.float64, copy=False
    )

    print("Model rounds used:", model.num_boosted_rounds())
    print("Feature count:", len(features))
    print("Destination Port excluded: PASS")

    print("\n========== TREE SHAP EXTRACTION ==========")
    explainer = shap.TreeExplainer(
        model,
        feature_perturbation="tree_path_dependent",
        model_output="raw",
    )
    explanation = explainer(X)

    shap_values = np.asarray(explanation.values, dtype=np.float64)
    base_values = np.asarray(explanation.base_values, dtype=np.float64)

    if shap_values.shape != (len(manifest), len(features)):
        raise RuntimeError(
            f"Unexpected SHAP shape: {shap_values.shape}"
        )

    if base_values.ndim == 0:
        base_values = np.full(len(manifest), float(base_values))
    else:
        base_values = base_values.reshape(-1)

    if len(base_values) != len(manifest):
        raise RuntimeError("Unexpected SHAP base value dimensions")

    if not np.isfinite(shap_values).all():
        raise RuntimeError("Non-finite SHAP values found")
    if not np.isfinite(base_values).all():
        raise RuntimeError("Non-finite SHAP base values found")

    reconstructed_margin = base_values + shap_values.sum(axis=1)
    residual = raw_margin - reconstructed_margin
    probability_error = expit(raw_margin) - predicted_probability

    max_residual = float(np.max(np.abs(residual)))
    mean_residual = float(np.mean(np.abs(residual)))
    max_probability_error = float(np.max(np.abs(probability_error)))

    print("SHAP matrix:", shap_values.shape)
    print("Expected value:", float(np.mean(base_values)))
    print("Maximum absolute additivity residual:", max_residual)
    print("Mean absolute additivity residual:", mean_residual)
    print("Maximum probability alignment error:", max_probability_error)

    if max_residual > 1e-4:
        raise RuntimeError("SHAP additivity residual exceeds 1e-4")
    if max_probability_error > 1e-6:
        raise RuntimeError("Probability alignment error exceeds 1e-6")

    print("\n========== BUILD V2 SHAP OUTPUT ==========")
    # Keep the original targeted SHAP artifact's 88-column layout.
    result = manifest[
        [
            "row_index", "label", "outcome", "composite",
            "population_n", "stratum_sample_n", "sampling_seed",
        ]
    ].copy()

    result["base_value"] = base_values
    result["raw_margin"] = raw_margin.astype(np.float32)
    result["predicted_probability"] = predicted_probability.astype(np.float32)
    result["additive_residual"] = residual.astype(np.float32)
    result["probability_alignment_error"] = probability_error.astype(np.float32)

    for j, feature in enumerate(features):
        result[f"SHAP::{feature}"] = shap_values[:, j].astype(np.float32)

    expected_columns = 12 + len(features)
    if result.shape != (1054, expected_columns):
        raise RuntimeError(f"Unexpected output shape: {result.shape}")

    if len([c for c in result.columns if c.startswith("SHAP::")]) != 76:
        raise RuntimeError("Unexpected number of SHAP feature columns")

    tmp_output = OUTPUT_PATH.with_suffix(".tmp.parquet")
    tmp_report = REPORT_PATH.with_suffix(".tmp.json")

    result.to_parquet(tmp_output, index=False, compression="zstd")

    # Read-back integrity checks before publishing final artifact.
    saved = pd.read_parquet(tmp_output)
    if saved.shape != result.shape:
        raise RuntimeError("SHAP output read-back shape mismatch")
    if not np.array_equal(
        saved["row_index"].to_numpy(dtype=np.int64), indices
    ):
        raise RuntimeError("SHAP output row-index mismatch")

    shap_columns = [c for c in saved.columns if c.startswith("SHAP::")]
    saved_shap = saved[shap_columns].to_numpy(dtype=np.float32)
    if not np.isfinite(saved_shap).all():
        raise RuntimeError("Saved SHAP values contain non-finite values")

    report = {
        "experiment": "targeted_composite_pattern_shap_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "validation_rows": 602449,
        "sample_rows": len(manifest),
        "strata": len(grouped),
        "sampling_root_seed": int(sampling_meta["root_seed"]),
        "model": "no_port_unique",
        "model_total_rounds": booster.num_boosted_rounds(),
        "model_rounds_used": model.num_boosted_rounds(),
        "feature_count": len(features),
        "destination_port_in_model": False,
        "shap_version": shap.__version__,
        "xgboost_version": xgb.__version__,
        "explainer": "TreeExplainer",
        "feature_perturbation": "tree_path_dependent",
        "model_output": "raw",
        "expected_value_mean": float(np.mean(base_values)),
        "max_abs_additivity_residual": max_residual,
        "mean_abs_additivity_residual": mean_residual,
        "max_abs_probability_alignment_error": max_probability_error,
        "all_shap_values_finite": True,
        "source_prediction_alignment": True,
        "manifest_label_outcome_composite_checks": checks,
        "output_rows": saved.shape[0],
        "output_columns": saved.shape[1],
        "test_partition_accessed": False,
        "model_retrained": False,
        "model_sha256": sha256_file(MODEL_PATH),
        "source_sha256": sha256_file(SOURCE_PATH),
        "prediction_sha256": sha256_file(PRED_PATH),
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "sampling_metadata_sha256": sha256_file(SAMPLING_METADATA_PATH),
        "output": str(OUTPUT_PATH),
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
    }

    with open(tmp_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    os.replace(tmp_output, OUTPUT_PATH)
    os.replace(tmp_report, REPORT_PATH)

    print("Output:", OUTPUT_PATH)
    print("Report:", REPORT_PATH)
    print("Output schema:", saved.shape)
    print("Read-back verification: PASS")
    print("TEST PARTITION ACCESSED: NO")
    print("MODEL RETRAINED: NO")
    print("OLD SHAP ARTIFACTS OVERWRITTEN: NO")


if __name__ == "__main__":
    main()
