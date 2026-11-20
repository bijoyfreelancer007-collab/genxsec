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
import xgboost as xgb


ROOT = Path.home() / "research/genxsec"
RUN = Path((ROOT / "latest_no_port_ablation_run").read_text().strip())
AUDIT = RUN / "baseline_vs_no_port_validation"
V2 = AUDIT / "targeted_composite_shap_v2"
OUT = V2 / "full_population_shap_census_v1"

SOURCE = ROOT / "data/clean_cross_day/validation_unique.parquet"
PREDICTIONS = RUN / "validation_unique_best_iteration.parquet"
MODEL_PATH = RUN / "no_port_unique.json"
SAMPLING_META = V2 / "sampling_metadata.json"

OUTPUT = OUT / "full_population_shap.parquet"
REPORT = OUT / "extraction_report.json"
TMP_OUTPUT = OUT / "full_population_shap.tmp.parquet"
TMP_REPORT = OUT / "extraction_report.tmp.json"

TOTAL_ROWS = 602449
TOTAL_ROUNDS = 300
BEST_ROUNDS = 251
BATCH_SIZE = 5000
MAX_ADDITIVITY_ERROR = 1e-4
MAX_PROBABILITY_ERROR = 1e-6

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
    print("========== FULL-POPULATION SHAP CENSUS V1 ==========")
    print("Run:", RUN)
    print("Output:", OUT)
    print("Batch size:", BATCH_SIZE)

    for path in [SOURCE, PREDICTIONS, MODEL_PATH, SAMPLING_META]:
        if not path.is_file():
            raise FileNotFoundError(path)

    if OUT.exists():
        raise FileExistsError(
            f"Refusing to reuse existing output directory: {OUT}"
        )

    OUT.mkdir(parents=True)

    sampling = json.loads(SAMPLING_META.read_text())
    threshold = float(sampling["threshold"])

    print("\n========== LOAD MODEL ==========")
    booster = xgb.Booster()
    booster.load_model(str(MODEL_PATH))

    if booster.num_boosted_rounds() != TOTAL_ROUNDS:
        raise RuntimeError("Unexpected saved model round count")

    features = booster.feature_names
    if features is None or len(features) != 76:
        raise RuntimeError("Expected 76 named model features")
    if "Destination Port" in features:
        raise RuntimeError("Destination Port must be excluded")

    model = booster[:BEST_ROUNDS]
    if model.num_boosted_rounds() != BEST_ROUNDS:
        raise RuntimeError("Best-iteration model slicing failed")

    print("Total model rounds:", booster.num_boosted_rounds())
    print("Rounds used:", model.num_boosted_rounds())
    print("Features:", len(features))
    print("Destination Port excluded: PASS")

    print("\n========== LOAD PREDICTION REFERENCE ==========")
    pred_table = pq.read_table(
        PREDICTIONS,
        columns=["binary_label", "attack_score"]
    )

    if pred_table.num_rows != TOTAL_ROWS:
        raise RuntimeError("Unexpected prediction row count")

    pred_binary = pred_table["binary_label"].to_numpy().astype(np.int8)
    pred_scores = pred_table["attack_score"].to_numpy().astype(np.float64)

    if not np.isfinite(pred_scores).all():
        raise RuntimeError("Non-finite saved prediction scores")

    source_columns = list(dict.fromkeys(
        features + ["label", "binary_label"] + COMPOSITE_COLUMNS
    ))

    source_pf = pq.ParquetFile(SOURCE)
    if source_pf.metadata.num_rows != TOTAL_ROWS:
        raise RuntimeError("Unexpected source row count")

    print("Source rows:", source_pf.metadata.num_rows)
    print("Source row groups:", source_pf.metadata.num_row_groups)
    print("Prediction rows:", len(pred_scores))
    print("Threshold:", repr(threshold))

    print("\n========== STREAM SHAP CONTRIBUTIONS ==========")

    writer = None
    offset = 0
    batch_count = 0
    max_additivity = 0.0
    sum_abs_additivity = 0.0
    max_probability_error = 0.0
    max_prediction_reference_error = 0.0
    total_shap_values = 0
    finite_shap_values = True
    group_counts = {}

    try:
        for batch in source_pf.iter_batches(
            batch_size=BATCH_SIZE,
            columns=source_columns,
        ):
            frame = batch.to_pandas()
            n = len(frame)
            start, end = offset, offset + n

            if end > TOTAL_ROWS:
                raise RuntimeError("Source yielded too many rows")

            labels = frame["label"].astype(str).to_numpy()
            binary = frame["binary_label"].to_numpy(dtype=np.int8)

            if not np.array_equal(binary, pred_binary[start:end]):
                raise RuntimeError(
                    f"Binary-label alignment failure in rows {start}:{end}"
                )

            if not np.array_equal(
                (labels != "BENIGN").astype(np.int8), binary
            ):
                raise RuntimeError(
                    f"Multiclass/binary label mismatch in rows {start}:{end}"
                )

            scores_ref = pred_scores[start:end]
            predicted_attack = scores_ref >= threshold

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
                frame["Total Length of Fwd Packets"].eq(0)
                & frame["Total Length of Bwd Packets"].eq(0)
            )
            forward_only = (
                frame["Total Fwd Packets"].gt(0)
                & frame["Total Backward Packets"].eq(0)
            )
            packet_without_bytes = (
                zero_bytes
                & forward_only
                & frame["Flow Bytes/s"].eq(0)
                & frame["Flow Packets/s"].gt(0)
            )
            zero_max = (
                frame["Fwd Packet Length Max"].eq(0)
                & frame["Bwd Packet Length Max"].eq(0)
            )
            ack_only = (
                frame["ACK Flag Count"].eq(1)
                & frame["SYN Flag Count"].eq(0)
                & frame["FIN Flag Count"].eq(0)
                & frame["RST Flag Count"].eq(0)
                & frame["PSH Flag Count"].eq(0)
            )
            composite = (
                packet_without_bytes
                & zero_max
                & frame["Destination Port"].eq(80)
                & ack_only
            ).to_numpy(dtype=bool)

            X = frame[features].to_numpy(
                dtype=np.float32, copy=True
            )

            if np.isinf(X).any():
                raise RuntimeError(
                    f"Infinite feature value in rows {start}:{end}"
                )

            dmatrix = xgb.DMatrix(X, feature_names=features)

            contributions = model.predict(
                dmatrix, pred_contribs=True
            )
            margin = model.predict(
                dmatrix, output_margin=True
            ).astype(np.float64)
            probability = model.predict(
                dmatrix
            ).astype(np.float64)

            if contributions.shape != (n, 77):
                raise RuntimeError(
                    f"Unexpected contribution shape: {contributions.shape}"
                )

            shap_values = contributions[:, :-1].astype(
                np.float64, copy=False
            )
            base_values = contributions[:, -1].astype(
                np.float64, copy=False
            )

            if not np.isfinite(contributions).all():
                finite_shap_values = False
                raise RuntimeError(
                    f"Non-finite SHAP contribution in rows {start}:{end}"
                )

            residual = margin - contributions.sum(axis=1)
            additivity_error = np.abs(residual)
            probability_error = np.abs(
                1.0 / (1.0 + np.exp(-np.clip(margin, -700, 700)))
                - probability
            )
            reference_error = np.abs(probability - scores_ref)

            batch_max_additivity = float(additivity_error.max())
            batch_max_probability = float(probability_error.max())
            batch_max_reference = float(reference_error.max())

            max_additivity = max(
                max_additivity, batch_max_additivity
            )
            sum_abs_additivity += float(additivity_error.sum())
            max_probability_error = max(
                max_probability_error, batch_max_probability
            )
            max_prediction_reference_error = max(
                max_prediction_reference_error, batch_max_reference
            )

            if batch_max_additivity > MAX_ADDITIVITY_ERROR:
                raise RuntimeError(
                    f"Additivity error too high in rows {start}:{end}"
                )

            if batch_max_probability > MAX_PROBABILITY_ERROR:
                raise RuntimeError(
                    f"Probability alignment failure in rows {start}:{end}"
                )

            if batch_max_reference > MAX_PROBABILITY_ERROR:
                raise RuntimeError(
                    f"Saved prediction mismatch in rows {start}:{end}"
                )

            result = pd.DataFrame({
                "row_index": np.arange(start, end, dtype=np.int64),
                "label": labels,
                "outcome": outcomes,
                "composite": composite,
                "base_value": base_values,
                "raw_margin": margin.astype(np.float32),
                "predicted_probability": probability.astype(np.float32),
                "additive_residual": residual.astype(np.float32),
            })

            for j, feature in enumerate(features):
                result[f"SHAP::{feature}"] = shap_values[
                    :, j
                ].astype(np.float32)

            table = pa.Table.from_pandas(
                result, preserve_index=False
            )

            if writer is None:
                writer = pq.ParquetWriter(
                    TMP_OUTPUT,
                    table.schema,
                    compression="zstd",
                )

            writer.write_table(table)

            for label, outcome, pattern in zip(
                labels, outcomes,
                np.where(composite, "COMPOSITE", "NON_COMPOSITE")
            ):
                key = (label, outcome, pattern)
                group_counts[key] = group_counts.get(key, 0) + 1

            offset = end
            batch_count += 1
            total_shap_values += shap_values.size

            if batch_count == 1 or batch_count % 10 == 0 or offset == TOTAL_ROWS:
                print(
                    f"Batch {batch_count}: rows {start}:{end}; "
                    f"processed={offset}/{TOTAL_ROWS}; "
                    f"max_additivity={max_additivity:.3e}; "
                    f"max_prediction_error={max_prediction_reference_error:.3e}",
                    flush=True,
                )

        if writer is None:
            raise RuntimeError("No source batches were processed")

        writer.close()
        writer = None

    except Exception:
        if writer is not None:
            writer.close()
        raise

    if offset != TOTAL_ROWS:
        raise RuntimeError(
            f"Processed {offset} rows, expected {TOTAL_ROWS}"
        )

    print("\n========== VERIFY WRITTEN PARQUET ==========")
    output_pf = pq.ParquetFile(TMP_OUTPUT)

    if output_pf.metadata.num_rows != TOTAL_ROWS:
        raise RuntimeError("Output row count mismatch")

    if output_pf.metadata.num_row_groups != batch_count:
        raise RuntimeError("Output row-group count mismatch")

    output_columns = output_pf.schema.names
    if len(output_columns) != 84:
        raise RuntimeError(
            f"Unexpected output column count: {len(output_columns)}"
        )

    if output_columns[0] != "row_index":
        raise RuntimeError("Unexpected output schema")

    report = {
        "experiment": "full_population_shap_census_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "validation_rows": TOTAL_ROWS,
        "processed_rows": offset,
        "batch_size": BATCH_SIZE,
        "batch_count": batch_count,
        "model": "no_port_unique",
        "model_total_rounds": TOTAL_ROUNDS,
        "model_rounds_used": BEST_ROUNDS,
        "feature_count": len(features),
        "destination_port_in_model": False,
        "threshold": threshold,
        "method": "XGBoost native pred_contribs",
        "contribution_columns": 76,
        "max_abs_additivity_residual": max_additivity,
        "mean_abs_additivity_residual": (
            sum_abs_additivity / TOTAL_ROWS
        ),
        "max_abs_probability_alignment_error": max_probability_error,
        "max_abs_saved_prediction_error": max_prediction_reference_error,
        "all_contributions_finite": finite_shap_values,
        "group_population_counts": [
            {
                "label": k[0],
                "outcome": k[1],
                "pattern": k[2],
                "population_n": v,
            }
            for k, v in sorted(group_counts.items())
        ],
        "source_sha256": sha256_file(SOURCE),
        "prediction_sha256": sha256_file(PREDICTIONS),
        "model_sha256": sha256_file(MODEL_PATH),
        "output_rows": output_pf.metadata.num_rows,
        "output_row_groups": output_pf.metadata.num_row_groups,
        "output_columns": len(output_columns),
        "test_partition_accessed": False,
        "model_retrained": False,
        "output": str(OUTPUT),
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
    }

    TMP_REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )

    os.replace(TMP_OUTPUT, OUTPUT)
    os.replace(TMP_REPORT, REPORT)

    print("Output:", OUTPUT)
    print("Report:", REPORT)
    print("Rows:", offset)
    print("Batches:", batch_count)
    print("Maximum additivity residual:", max_additivity)
    print("Maximum prediction alignment error:",
          max_prediction_reference_error)
    print("TEST PARTITION ACCESSED: NO")
    print("MODEL RETRAINED: NO")


if __name__ == "__main__":
    main()
