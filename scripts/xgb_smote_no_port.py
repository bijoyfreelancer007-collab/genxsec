# scripts/xgb_smote_cross_day.py  (v2 — numeric-only features)
"""Experiment 1: SMOTE augmentation cross-day baseline."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix

ROOT = Path.home() / "research/genxsec"
DATA = ROOT / "data/clean_cross_day"
RUN = ROOT / "runs" / f"exp1b_smote_no_port_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
RUN.mkdir(parents=True, exist_ok=False)
TARGET_FPR = 0.05

DROP_ALWAYS = {
    "binary_label", "label", "label_raw",
    "source_file", "source_row", "fingerprint",
    "BinaryLabel", "Label", "Label_raw",
    "Destination Port",
}


def load_split(name):
    df = pd.read_parquet(DATA / f"{name}_unique.parquet")
    bin_col = "binary_label" if "binary_label" in df.columns else None
    multi_col = "label" if "label" in df.columns else ("label_raw" if "label_raw" in df.columns else None)
    if bin_col is None and multi_col is None:
        raise SystemExit(f"FATAL: no label column in {name}")
    y = (df[bin_col].astype(int).to_numpy() if bin_col
         else (df[multi_col].astype(str).str.upper() != "BENIGN").astype(int).to_numpy())
    feat_cols = [
        c for c in df.columns
        if c not in DROP_ALWAYS
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    X = df[feat_cols].astype(np.float64).copy()
    nonfinite_report = {}
    for c in feat_cols:
        col = X[c].to_numpy(dtype=np.float64, copy=True)
        bad = ~np.isfinite(col)
        if bad.any():
            nonfinite_report[c] = int(bad.sum())
            col[bad] = np.nan
            X[c] = col
    return X, y, feat_cols, nonfinite_report


def fit_xgb(X, y, seed=2026, params="default"):
    if params == "tuned":
        clf = xgb.XGBClassifier(
            n_estimators=300, max_depth=7, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.8,
            min_child_weight=5, reg_lambda=5.0,
            eval_metric="aucpr", tree_method="hist",
            random_state=seed, n_jobs=8,
        )
    else:
        clf = xgb.XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="aucpr", tree_method="hist",
            random_state=seed, n_jobs=8,
        )
    clf.fit(X, y)
    return clf


def evaluate(clf, X, y, tag):
    p = clf.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, p)
    ap = average_precision_score(y, p)
    neg_scores = np.sort(p[y == 0])
    idx = int(len(neg_scores) * (1 - TARGET_FPR))
    tau = float(neg_scores[min(idx, len(neg_scores) - 1)])
    yhat = (p >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    out = {
        "tag": tag, "threshold_at_5pct_fpr": tau,
        "roc_auc": float(auc), "average_precision": float(ap),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "precision": float(tp / max(tp + fp, 1)),
        "recall": float(tp / max(tp + fn, 1)),
        "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


def main():
    print(f"RUN: {RUN}", flush=True)
    print("loading splits...", flush=True)
    Xtr, ytr, cols, nf_tr = load_split("train")
    Xva, yva, _, nf_va = load_split("validation")
    print(f"train rows={len(Xtr)} pos={int(ytr.sum())} feats={len(cols)}", flush=True)
    print(f"val   rows={len(Xva)} pos={int(yva.sum())}", flush=True)
    print(f"nonfinite in train: {nf_tr}", flush=True)
    print(f"nonfinite in val:   {nf_va}", flush=True)
    Xtr_raw = Xtr.astype(np.float32)
    Xva_raw = Xva.astype(np.float32)
    med = Xtr.median()
    Xtr_i = Xtr.fillna(med).astype(np.float32)
    Xva_i = Xva.fillna(med).astype(np.float32)
    results = {}
    print("=== BASELINE_IMPUTED (no augmentation) ===", flush=True)
    clf0_i = fit_xgb(Xtr_i, ytr)
    results["baseline_imputed"] = evaluate(clf0_i, Xva_i, yva, "baseline_imputed")
    print("=== BASELINE_NAN_NATIVE (no augmentation) ===", flush=True)
    clf0_n = fit_xgb(Xtr_raw, ytr)
    results["baseline_nan_native"] = evaluate(clf0_n, Xva_raw, yva, "baseline_nan_native")
    print("=== BASELINE_NAN_NATIVE_TUNED ===", flush=True)
    clf0_n_t = fit_xgb(Xtr_raw, ytr, params="tuned")
    results["baseline_nan_native_tuned"] = evaluate(clf0_n_t, Xva_raw, yva, "baseline_nan_native_tuned")
    print("=== SMOTE (attacks to 20% of training) ===", flush=True)
    pos = int(ytr.sum()); neg = len(ytr) - pos
    desired_pos = neg // 5
    print(f"SMOTE: current pos={pos} desired_pos={desired_pos}", flush=True)
    if desired_pos > pos:
        sm = SMOTE(random_state=2026, sampling_strategy={1: desired_pos}, k_neighbors=5)
        Xres, yres = sm.fit_resample(Xtr_i, ytr)
        print(f"after SMOTE: rows={len(Xres)} pos={int(yres.sum())}", flush=True)
        clf1 = fit_xgb(Xres, yres)
        results["smote_20pct"] = evaluate(clf1, Xva_i, yva, "smote_20pct")
        print("=== SMOTE_TUNED ===", flush=True)
        clf1_t = fit_xgb(Xres, yres, params="tuned")
        results["smote_20pct_tuned"] = evaluate(clf1_t, Xva_i, yva, "smote_20pct_tuned")
    else:
        print("SKIP SMOTE: train already has enough positives", flush=True)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "train_rows": int(len(Xtr)), "val_rows": int(len(Xva)),
        "train_pos": int(ytr.sum()), "val_pos": int(yva.sum()),
        "target_fpr": TARGET_FPR, "feature_count": len(cols),
        "feature_names": cols,
        "nonfinite_train": nf_tr, "nonfinite_val": nf_va,
        "results": results,
        "note": "Experiment 1b: exp1 v2 without Destination Port (76 features). Test partition NOT opened.",
    }
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDONE. {RUN/'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
