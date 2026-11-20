import os
import sys
import json
import gc
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import psutil
import xgboost as xgb

from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path.home() / "research/genxsec"
DATA = ROOT / "data/clean_cross_day"

if len(sys.argv) != 2:
    raise RuntimeError(
        "Usage: python xgb_no_destination_port_ablation.py <output_run_directory>"
    )

OUT = Path(sys.argv[1]).expanduser().resolve()
RUNS = (ROOT / "runs").resolve()

if not OUT.is_relative_to(RUNS):
    raise RuntimeError("Output directory must be inside research/genxsec/runs")

if OUT.exists() and any(OUT.iterdir()):
    raise RuntimeError(f"Output directory is not empty: {OUT}")

OUT.mkdir(parents=True, exist_ok=True)

THREADS = 3
ROUNDS = 300
SEED = 2026
EXCLUDED_FEATURE = "Destination Port"
TARGETS = [0.001, 0.01, 0.05]

os.environ["OMP_NUM_THREADS"] = str(THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(THREADS)

META = {
    "label_raw", "label", "binary_label",
    "source_file", "source_row", "fingerprint"
}


def available_ram_gib():
    return psutil.virtual_memory().available / 1024**3


def require_ram():
    available = available_ram_gib()
    print(f"Available RAM: {available:.2f} GiB", flush=True)

    if available < 2.0:
        raise RuntimeError(
            "Less than 2 GiB available RAM; stopping safely"
        )


def load_parquet(path, expected_source_features, model_features):
    print(f"Loading: {path.name}", flush=True)

    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names

    source_features = [
        name for name in names if name not in META
    ]

    if source_features != expected_source_features:
        raise RuntimeError(
            f"Original source feature schema/order mismatch in {path.name}"
        )

    expected_model_features = [
        name for name in expected_source_features
        if name != EXCLUDED_FEATURE
    ]

    if model_features != expected_model_features:
        raise RuntimeError(
            f"Model feature selection/order mismatch in {path.name}"
        )

    if len(source_features) != 77:
        raise RuntimeError(
            f"Expected 77 source features, found {len(source_features)}"
        )

    if len(model_features) != 76:
        raise RuntimeError(
            f"Expected 76 model features, found {len(model_features)}"
        )

    table = pq.read_table(
        path,
        columns=model_features + ["binary_label"]
    )

    X = table.select(model_features).to_pandas().to_numpy(
        dtype=np.float32,
        copy=True
    )

    y = table.column("binary_label").to_numpy(
        zero_copy_only=False
    ).astype(np.int32, copy=False)

    del table
    gc.collect()

    if X.shape[1] != 76:
        raise RuntimeError(
            f"Expected 76 model columns, found {X.shape[1]}"
        )

    if np.isinf(X).any():
        raise RuntimeError(
            f"Unexpected infinity in {path.name}"
        )

    if set(np.unique(y)) != {0, 1}:
        raise RuntimeError(
            f"Expected both BENIGN and ATTACK labels in {path.name}"
        )

    return X, y


def confusion(y, scores, threshold):
    pred = scores >= threshold

    tp = int(np.sum((y == 1) & pred))
    fp = int(np.sum((y == 0) & pred))
    tn = int(np.sum((y == 0) & ~pred))
    fn = int(np.sum((y == 1) & ~pred))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    return {
        "threshold": float(threshold),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "FPR": fp / (fp + tn) if fp + tn else 0.0,
        "FNR": fn / (fn + tp) if fn + tp else 0.0,
        "F1": (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
    }


def threshold_for_fpr(y, scores, target):
    benign = np.sort(scores[y == 0])

    if len(benign) == 0:
        raise RuntimeError("No benign validation samples")

    allowed = int(np.floor(target * len(benign)))
    index = max(0, len(benign) - allowed - 1)

    threshold = float(np.nextafter(benign[index], np.inf))

    return threshold, allowed


def evaluate_scores(y, scores):
    result = {
        "ROC_AUC": float(roc_auc_score(y, scores)),
        "average_precision": float(
            average_precision_score(y, scores)
        ),
        "threshold_0.5": confusion(y, scores, 0.5),
        "FPR_targets": {}
    }

    for target in TARGETS:
        threshold, allowed = threshold_for_fpr(
            y, scores, target
        )

        entry = confusion(y, scores, threshold)
        entry["target_FPR"] = target
        entry["allowed_FP"] = allowed

        result["FPR_targets"][str(target)] = entry

    return result


def main():
    started = time.time()
    require_ram()

    val_path = DATA / "validation_unique.parquet"
    val_schema = pq.ParquetFile(val_path).schema_arrow.names

    full_features = [
        name for name in val_schema if name not in META
    ]

    if len(full_features) != 77:
        raise RuntimeError(
            f"Expected 77 original features, got {len(full_features)}"
        )

    if EXCLUDED_FEATURE not in full_features:
        raise RuntimeError(
            f"Excluded feature not found: {EXCLUDED_FEATURE}"
        )

    features = [
        name for name in full_features
        if name != EXCLUDED_FEATURE
    ]

    if len(features) != 76:
        raise RuntimeError(
            f"Expected 76 features after ablation, got {len(features)}"
        )

    print("========== NO-DESTINATION-PORT ABLATION ==========")
    print("Started UTC:", datetime.now(timezone.utc).isoformat())
    print("XGBoost:", xgb.__version__)
    print("Output:", OUT)
    print("Original features:", len(full_features))
    print("Excluded:", EXCLUDED_FEATURE)
    print("Model features:", len(features))
    print("Rounds:", ROUNDS)
    print("Seed:", SEED)
    print("Threads:", THREADS)
    print("Validation file:", val_path)
    print("Test data will not be opened.", flush=True)

    require_ram()

    Xval, yval = load_parquet(val_path, full_features, features)

    if len(yval) != 602449:
        raise RuntimeError(
            f"Unexpected validation row count: {len(yval)}"
        )

    validation_summary = {
        "records": int(len(yval)),
        "benign": int(np.sum(yval == 0)),
        "attack": int(np.sum(yval == 1))
    }

    dval = xgb.DMatrix(
        Xval,
        label=yval,
        feature_names=features,
        missing=np.nan,
        nthread=THREADS
    )

    del Xval
    gc.collect()

    results = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "CIC-IDS-2017 controlled Destination Port feature ablation",
        "excluded_feature": EXCLUDED_FEATURE,
        "original_feature_count": len(full_features),
        "model_feature_count": len(features),
        "model_features": features,
        "validation": validation_summary,
        "test_used": False,
        "test_evaluation_performed": False,
        "model_config": {
            "objective": "binary:logistic",
            "eval_metric": ["aucpr", "logloss"],
            "tree_method": "hist",
            "device": "cpu",
            "max_depth": 7,
            "eta": 0.08,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5,
            "lambda": 5.0,
            "alpha": 0.0,
            "max_bin": 256,
            "num_boost_round": ROUNDS,
            "threads": THREADS,
            "seed": SEED
        },
        "models": {}
    }

    for strategy in ("rows", "unique"):
        require_ram()

        print(
            f"\n========== TRAIN NO-PORT {strategy.upper()} ==========",
            flush=True
        )

        train_path = DATA / f"train_{strategy}.parquet"
        Xtrain, ytrain = load_parquet(train_path, full_features, features)

        positives = int(np.sum(ytrain == 1))
        negatives = int(np.sum(ytrain == 0))

        scale_pos_weight = negatives / positives

        print("Training rows:", len(ytrain))
        print("Benign:", negatives)
        print("Attack:", positives)
        print("scale_pos_weight:", scale_pos_weight)

        dtrain = xgb.DMatrix(
            Xtrain,
            label=ytrain,
            feature_names=features,
            missing=np.nan,
            nthread=THREADS
        )

        del Xtrain, ytrain
        gc.collect()

        params = {
            "objective": "binary:logistic",
            "eval_metric": ["aucpr", "logloss"],
            "tree_method": "hist",
            "device": "cpu",
            "max_depth": 7,
            "eta": 0.08,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5,
            "lambda": 5.0,
            "alpha": 0.0,
            "max_bin": 256,
            "scale_pos_weight": scale_pos_weight,
            "seed": SEED,
            "nthread": THREADS,
            "verbosity": 1
        }

        history = {}

        booster = xgb.train(
            params=params,
            dtrain=dtrain,
            num_boost_round=ROUNDS,
            evals=[(dval, "validation")],
            evals_result=history,
            verbose_eval=25
        )

        auc_history = np.asarray(
            history["validation"]["aucpr"],
            dtype=float
        )

        loss_history = np.asarray(
            history["validation"]["logloss"],
            dtype=float
        )

        if booster.num_boosted_rounds() != ROUNDS:
            raise RuntimeError("Unexpected boosting round count")

        if len(auc_history) != ROUNDS or len(loss_history) != ROUNDS:
            raise RuntimeError("Evaluation history length mismatch")

        best_idx = int(np.nanargmax(auc_history))
        best_rounds = best_idx + 1

        model_path = OUT / f"no_port_{strategy}.json"
        booster.save_model(str(model_path))

        print(
            f"Best validation AUC-PR: {auc_history[best_idx]:.8f} "
            f"at round {best_rounds}",
            flush=True
        )

        model_result = {
            "training_rows": int(dtrain.num_row()),
            "positive_training_weight": float(scale_pos_weight),
            "best_iteration_zero_based": best_idx,
            "best_iteration_rounds": best_rounds,
            "best_validation_aucpr": float(auc_history[best_idx]),
            "best_iteration_logloss": float(loss_history[best_idx]),
            "final_300_rounds_aucpr": float(auc_history[-1]),
            "final_300_rounds_logloss": float(loss_history[-1]),
            "total_rounds": booster.num_boosted_rounds(),
            "model_path": str(model_path),
            "evaluation_history": history
        }

        for mode, end_round in [
            ("best_iteration", best_rounds),
            ("final_300_rounds", ROUNDS)
        ]:
            scores = booster.predict(
                dval,
                iteration_range=(0, end_round)
            )

            mode_result = {
                "rounds_used": end_round,
                **evaluate_scores(yval, scores)
            }

            model_result[mode] = mode_result

            if mode == "best_iteration":
                pred_path = OUT / (
                    f"validation_{strategy}_best_iteration.parquet"
                )

                pq.write_table(
                    pa.table({
                        "binary_label": pa.array(
                            yval, type=pa.int8()
                        ),
                        "attack_score": pa.array(
                            scores, type=pa.float32()
                        )
                    }),
                    pred_path,
                    compression="zstd"
                )

                model_result["best_iteration_predictions"] = str(
                    pred_path
                )

            print(
                f"\n{strategy.upper()} {mode.upper()} RESULT:",
                json.dumps(mode_result, indent=2),
                flush=True
            )

            del scores
            gc.collect()

        results["models"][strategy] = model_result

        del booster, dtrain
        gc.collect()

    results["duration_seconds"] = round(time.time() - started, 2)
    results["status"] = "TRAINING_AND_VALIDATION_COMPLETED"
    results["test_evaluation_performed"] = False

    report_path = OUT / "no_port_validation_results.json"
    report_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    print("\n========== ABLATION TRAINING COMPLETE ==========")
    print("REPORT:", report_path)
    print("TEST DATA WAS NOT OPENED.")
    print("DURATION:", results["duration_seconds"], flush=True)


if __name__ == "__main__":
    main()
