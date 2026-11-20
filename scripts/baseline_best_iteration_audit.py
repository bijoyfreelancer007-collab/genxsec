import json, gc, time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path.home() / "research/genxsec"
RUN = Path((ROOT / "latest_baseline_run").read_text().strip())
DATA = ROOT / "data/clean_cross_day"
REPORT = RUN / "posthoc_best_iteration_audit"
REPORT.mkdir(parents=True, exist_ok=True)

THREADS = 3
TARGETS = [0.001, 0.01, 0.05]
META = {
    "label_raw", "label", "binary_label",
    "source_file", "source_row", "fingerprint"
}

print("========== VALIDATION-ONLY POST-HOC AUDIT ==========")
print("RUN:", RUN)

source_report = json.loads(
    (RUN / "baseline_validation_results.json").read_text()
)

val_path = DATA / "validation_unique.parquet"
pf = pq.ParquetFile(val_path)

features = [
    name for name in pf.schema_arrow.names
    if name not in META
]

if len(features) != 77:
    raise RuntimeError(f"Expected 77 features, got {len(features)}")

table = pq.read_table(
    val_path, columns=features + ["binary_label"]
)

X = table.select(features).to_pandas().to_numpy(
    dtype=np.float32, copy=True
)

y = table.column("binary_label").to_numpy(
    zero_copy_only=False
).astype(np.int8, copy=False)

del table
gc.collect()

if len(y) != 602449:
    raise RuntimeError(f"Unexpected validation rows: {len(y)}")

if not np.isfinite(X[~np.isnan(X)]).all():
    raise RuntimeError("Infinite feature detected")

dval = xgb.DMatrix(
    X, label=y, feature_names=features,
    missing=np.nan, nthread=THREADS
)
del X
gc.collect()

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
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "precision": precision,
        "recall": recall,
        "FPR": fp / (fp + tn),
        "FNR": fn / (fn + tp),
        "F1": (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
    }

def threshold_for_fpr(y, scores, target):
    benign = np.sort(scores[y == 0])
    allowed = int(np.floor(target * len(benign)))
    index = max(0, len(benign) - allowed - 1)
    threshold = np.nextafter(benign[index], np.inf)
    return float(threshold), allowed

results = {
    "validation_records": int(len(y)),
    "validation_positive_records": int(np.sum(y == 1)),
    "validation_benign_records": int(np.sum(y == 0)),
    "validation_attack_prevalence": float(np.mean(y)),
    "test_opened": False,
    "models": {}
}

for strategy in ("rows", "unique"):
    print(f"\n========== {strategy.upper()} MODEL ==========")

    model_path = RUN / f"baseline_{strategy}.json"
    booster = xgb.Booster()
    booster.load_model(str(model_path))

    if booster.feature_names != features:
        raise RuntimeError(
            f"Feature ordering mismatch for {strategy} model"
        )

    history = source_report["models"][strategy]["evaluation_history"]
    auc_history = np.asarray(
        history["validation"]["aucpr"], dtype=float
    )
    loss_history = np.asarray(
        history["validation"]["logloss"], dtype=float
    )

    best_idx = int(np.nanargmax(auc_history))
    final_idx = len(auc_history) - 1
    total_rounds = booster.num_boosted_rounds()

    if total_rounds != len(auc_history):
        raise RuntimeError(
            f"Tree count/history mismatch: {total_rounds}/{len(auc_history)}"
        )

    print("Saved rounds:", total_rounds)
    print("Best AUC-PR iteration:", best_idx)
    print("Best XGBoost AUC-PR:", float(auc_history[best_idx]))
    print("Best iteration logloss:", float(loss_history[best_idx]))
    print("Final iteration AUC-PR:", float(auc_history[-1]))
    print("Final iteration logloss:", float(loss_history[-1]))

    model_result = {
        "best_iteration_zero_based": best_idx,
        "best_iteration_rounds": best_idx + 1,
        "best_xgboost_aucpr": float(auc_history[best_idx]),
        "best_iteration_logloss": float(loss_history[best_idx]),
        "last_iteration_aucpr": float(auc_history[-1]),
        "last_iteration_logloss": float(loss_history[-1]),
        "total_rounds": total_rounds,
        "operating_points": {}
    }

    for mode, end_round in [
        ("best_iteration", best_idx + 1),
        ("final_300_rounds", total_rounds)
    ]:
        scores = booster.predict(
            dval,
            iteration_range=(0, end_round)
        )

        mode_result = {
            "rounds_used": end_round,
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
            mode_result["FPR_targets"][str(target)] = entry

        model_result[mode] = mode_result

        if mode == "best_iteration":
            pred_path = REPORT / (
                f"validation_{strategy}_best_iteration.parquet"
            )
            pq.write_table(
                pa.table({
                    "binary_label": pa.array(y, type=pa.int8()),
                    "attack_score": pa.array(scores, type=pa.float32())
                }),
                pred_path,
                compression="zstd"
            )
            model_result["best_iteration_predictions"] = str(pred_path)

        print(json.dumps(mode_result, indent=2), flush=True)

        del scores
        gc.collect()

    results["models"][strategy] = model_result
    del booster
    gc.collect()

target = REPORT / "best_iteration_audit.json"
target.write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

print("\n========== POST-HOC AUDIT COMPLETE ==========")
print("REPORT:", target)
print("VALIDATION ONLY; TEST DATA NOT OPENED.")
