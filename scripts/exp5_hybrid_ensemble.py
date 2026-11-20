"""exp5 — Hybrid ensemble: AE + XGB complementarity analysis.

Loads frozen exp4 test scores (s_ae, s_xgb). Applies OR/AND fusion
with VAL-DERIVED thresholds. NO test threshold tuning. NO retraining.
Test numbers were frozen in exp4; this script does not recompute predictions.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, average_precision_score, confusion_matrix,
)

ROOT = Path.home() / "research/genxsec"
EXP4 = sorted((ROOT / "runs").glob("exp4_test_*"))[-1]
RUN = ROOT / "runs" / f"exp5_hybrid_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
RUN.mkdir(parents=True, exist_ok=False)


def log(m): print(m, flush=True)


def metrics(y, pred, tag):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"tag": tag,
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "precision": float(tp / max(tp + fp, 1)),
            "recall": float(tp / max(tp + fn, 1)),
            "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
            "fpr": float(fp / max(fp + tn, 1))}


def family_breakdown(y, pred, lab, name):
    rows = []
    for fam in sorted(set(lab)):
        mask = lab == fam
        n = int(mask.sum())
        if n == 0:
            continue
        pos = int(y[mask].sum())
        neg = n - pos
        tp = int((pred[mask] & (y[mask] == 1)).sum())
        fp = int((pred[mask] & (y[mask] == 0)).sum())
        fn = int(((pred[mask] == 0) & (y[mask] == 1)).sum())
        rows.append({"model": name, "family": str(fam), "n": n,
                     "attack": pos, "benign": neg,
                     "tp": tp, "fp": fp, "fn": fn,
                     "recall": float(tp / max(pos, 1)) if pos > 0 else None,
                     "fpr": float(fp / max(neg, 1)) if neg > 0 else None})
    return rows


def main():
    log(f"EXP4: {EXP4.name}")
    log(f"RUN:  {RUN.name}")

    df = pd.read_parquet(EXP4 / "test_scores.parquet")
    log(f"\nloaded test scores: {df.shape}")
    log(f"columns: {list(df.columns)}")

    s = json.load(open(EXP4 / "summary.json"))
    tau_ae = float(s["ae_threshold_from_val"])
    tau_xgb = float(s["xgb_threshold_from_val"])
    log(f"tau_ae  (val 5% FPR) = {tau_ae:.6g}")
    log(f"tau_xgb (val 5% FPR) = {tau_xgb:.6g}")

    y = df["binary_label"].to_numpy()
    family = df["family"].to_numpy()
    s_ae = df["s_ae"].to_numpy()
    s_xgb = df["s_xgb"].to_numpy()

    pred_ae = (s_ae >= tau_ae).astype(int)
    pred_xgb = (s_xgb >= tau_xgb).astype(int)
    pred_or = ((s_ae >= tau_ae) | (s_xgb >= tau_xgb)).astype(int)
    pred_and = ((s_ae >= tau_ae) & (s_xgb >= tau_xgb)).astype(int)

    log("\n=== OVERALL METRICS (frozen test, val thresholds) ===")
    all_metrics = {}
    for name, pred in [("ae_alone", pred_ae), ("xgb_alone", pred_xgb),
                       ("or_ensemble", pred_or), ("and_ensemble", pred_and)]:
        m = metrics(y, pred, name)
        all_metrics[name] = m
        log(f"  {name:15s}  F1={m['f1']:.4f}  P={m['precision']:.4f}  "
            f"R={m['recall']:.4f}  FPR={m['fpr']:.4f}  "
            f"TP={m['tp']}  FP={m['fp']}")

    log("\n=== FAMILY BREAKDOWN ===")
    fam_ae = family_breakdown(y, pred_ae, family, "ae_alone")
    fam_xgb = family_breakdown(y, pred_xgb, family, "xgb_alone")
    fam_or = family_breakdown(y, pred_or, family, "or_ensemble")
    fam_and = family_breakdown(y, pred_and, family, "and_ensemble")
    fam_df = pd.DataFrame(fam_ae + fam_xgb + fam_or + fam_and)
    fam_df.to_csv(RUN / "family_breakdown.csv", index=False)

    log("\n=== RECALL PER FAMILY ===")
    pivot = fam_df.pivot(index="family", columns="model", values="recall").round(4)
    log(pivot.to_string())

    log("\n=== THRESHOLD-FREE (AUC on test) ===")
    for name, sc in [("ae_alone", s_ae), ("xgb_alone", s_xgb)]:
        log(f"  {name:15s}  AUC={roc_auc_score(y, sc):.4f}  "
            f"AP={average_precision_score(y, sc):.4f}")
    or_score = np.maximum(s_ae, s_xgb)
    log(f"  {'max_uncal':15s}  AUC={roc_auc_score(y, or_score):.4f}  "
        f"AP={average_precision_score(y, or_score):.4f}")

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "exp4_run": EXP4.name,
        "tau_ae": tau_ae, "tau_xgb": tau_xgb,
        "overall": all_metrics,
        "family_breakdown": fam_df.to_dict(orient="records"),
        "note": "exp5 hybrid. Test scores from exp4; no retraining; no test tuning.",
    }
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"\nDONE: {RUN/'summary.json'}")


if __name__ == "__main__":
    main()
