import os, sys, json, gc, time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import psutil
import xgboost as xgb

ROOT = Path.home() / "research/genxsec"
DATA = ROOT / "data/clean_cross_day"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

THREADS = 3
ROUNDS = 300
TARGET_FPR = 0.01
SEED = 2026

os.environ["OMP_NUM_THREADS"] = str(THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(THREADS)

META = {
    "label_raw", "label", "binary_label",
    "source_file", "source_row", "fingerprint"
}

def load_parquet(path, expected_features=None):
    print(f"Loading: {path.name}", flush=True)

    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    features = [n for n in names if n not in META]

    if len(features) != 77:
        raise RuntimeError(f"Expected 77 features, found {len(features)}")

    if expected_features is not None and features != expected_features:
        raise RuntimeError("Feature order mismatch")

    table = pq.read_table(path, columns=features + ["binary_label"])

    X = table.select(features).to_pandas().to_numpy(
        dtype=np.float32, copy=True
    )

    y = table.column("binary_label").to_numpy(
        zero_copy_only=False
    ).astype(np.int32, copy=False)

    del table

    if not np.isfinite(X[~np.isnan(X)]).all():
        raise RuntimeError("Unexpected infinity or invalid feature value")

    if set(np.unique(y)) != {0, 1}:
        raise RuntimeError("Expected both BENIGN and ATTACK labels")

    return X, y, features

def metrics(y, scores, threshold):
    pred = (scores >= threshold).astype(np.int8)

    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fn = int(np.sum((y == 1) & (pred == 0)))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    fnr = fn / (fn + tp) if fn + tp else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "threshold": float(threshold),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "precision": precision,
        "recall": recall,
        "FPR": fpr,
        "FNR": fnr,
        "F1": f1,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
    }

def choose_threshold_for_fpr(y, scores, target):
    benign = np.sort(scores[y == 0])

    if len(benign) == 0:
        raise RuntimeError("No benign validation samples")

    allowed_fp = int(np.floor(target * len(benign)))
    index = len(benign) - allowed_fp - 1
    boundary = benign[index]

    # Strictly above boundary ensures no more than allowed_fp,
    # including when several samples have identical scores.
    threshold = float(np.nextafter(boundary, np.inf))

    return threshold, allowed_fp

def main():
    start = time.time()

    if psutil.virtual_memory().available < 2 * 1024**3:
        raise RuntimeError("Less than 2 GiB available RAM; stopping safely")

    print("START:", datetime.now(timezone.utc).isoformat(), flush=True)
    print("XGBoost:", xgb.__version__)
    print("Threads:", THREADS)
    print("Boosting rounds:", ROUNDS)
    print("Target validation FPR:", TARGET_FPR)

    val_path = DATA / "validation_unique.parquet"
    Xval, yval, features = load_parquet(val_path)

    dval = xgb.DMatrix(
        Xval, label=yval, feature_names=features,
        missing=np.nan, nthread=THREADS
    )

    del Xval
    gc.collect()

    validation_labels = {
        "records": len(yval),
        "benign": int(np.sum(yval == 0)),
        "attack": int(np.sum(yval == 1))
    }

    results = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "CIC-IDS-2017 held-out-day binary XGBoost baseline",
        "test_used": False,
        "validation": validation_labels,
        "target_validation_FPR": TARGET_FPR,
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
            "max_bin": 256,
            "num_boost_round": ROUNDS,
            "threads": THREADS,
            "seed": SEED
        },
        "models": {}
    }

    for strategy in ("rows", "unique"):
        if psutil.virtual_memory().available < 2 * 1024**3:
            raise RuntimeError(
                "RAM safety guard triggered before next model"
            )

        name = f"baseline_{strategy}"
        print(f"\n========== TRAIN {name.upper()} ==========", flush=True)

        train_path = DATA / f"train_{strategy}.parquet"
        Xtrain, ytrain, train_features = load_parquet(
            train_path, features
        )

        positives = int(np.sum(ytrain == 1))
        negatives = int(np.sum(ytrain == 0))
        scale_pos_weight = negatives / positives

        print("Training rows:", len(ytrain))
        print("Benign:", negatives)
        print("Attack:", positives)
        print("scale_pos_weight:", scale_pos_weight)
        print(
            "Available RAM GiB:",
            round(psutil.virtual_memory().available / 1024**3, 2),
            flush=True
        )

        dtrain = xgb.DMatrix(
            Xtrain, label=ytrain, feature_names=features,
            missing=np.nan, nthread=THREADS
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

        evals_result = {}

        booster = xgb.train(
            params=params,
            dtrain=dtrain,
            num_boost_round=ROUNDS,
            evals=[(dval, "validation")],
            evals_result=evals_result,
            verbose_eval=25
        )

        model_path = OUT / f"{name}.json"
        booster.save_model(str(model_path))

        scores = booster.predict(dval)

        threshold, allowed_fp = choose_threshold_for_fpr(
            yval, scores, TARGET_FPR
        )

        result = {
            "training_rows": dtrain.num_row(),
            "positive_training_weight": scale_pos_weight,
            "validation_default_threshold": metrics(yval, scores, 0.5),
            "validation_target_FPR_threshold": metrics(
                yval, scores, threshold
            ),
            "threshold_target": TARGET_FPR,
            "validation_allowed_false_positives": allowed_fp,
            "validation_actual_false_positives":
                metrics(yval, scores, threshold)["FP"],
            "model_path": str(model_path),
            "evaluation_history": evals_result,
            "training_finished_utc":
                datetime.now(timezone.utc).isoformat()
        }

        try:
            from sklearn.metrics import roc_auc_score, average_precision_score
            result["validation_ROC_AUC"] = float(
                roc_auc_score(yval, scores)
            )
            result["validation_average_precision"] = float(
                average_precision_score(yval, scores)
            )
        except Exception as e:
            result["auc_error"] = str(e)

        pred_path = OUT / f"{name}_validation_predictions.parquet"

        pq.write_table(
            pa.table({
                "binary_label": pa.array(yval, type=pa.int8()),
                "attack_score": pa.array(scores, type=pa.float32())
            }),
            pred_path,
            compression="zstd"
        )

        results["models"][strategy] = result

        print("\nVALIDATION RESULT:", name)
        print(json.dumps(result, indent=2), flush=True)

        del booster, dtrain, scores
        gc.collect()

    results["duration_seconds"] = round(time.time() - start, 2)
    results["test_evaluation_performed"] = False
    results["status"] = "TRAINING_AND_VALIDATION_COMPLETED"

    report = OUT / "baseline_validation_results.json"
    report.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    print("\n========== BASELINE TRAINING COMPLETE ==========")
    print("REPORT:", report)
    print("TEST DATA WAS NOT OPENED.")
    print("DURATION:", results["duration_seconds"], flush=True)

if __name__ == "__main__":
    main()
