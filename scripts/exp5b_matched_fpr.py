"""exp5b — FPR-matched ensemble comparison on test (secondary metric).
At test 5% FPR: compare AE alone, OR, AND ensembles.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path.home() / "research/genxsec"
EXP4 = sorted((ROOT / "runs").glob("exp4_test_*"))[-1]
RUN = ROOT / "runs" / f"exp5b_matched_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
RUN.mkdir(parents=True, exist_ok=False)

def log(m): print(m, flush=True)

def metrics(y, pred, tag):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return {"tag": tag, "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "precision": float(tp/max(tp+fp,1)), "recall": float(tp/max(tp+fn,1)),
            "f1": float(2*tp/max(2*tp+fp+fn,1)), "fpr": float(fp/max(fp+tn,1))}

def tau_at_fpr(scores, y, fpr):
    neg = np.sort(scores[y==0])
    return float(neg[min(int(len(neg)*(1-fpr)), len(neg)-1)])

def main():
    log(f"EXP4: {EXP4.name}")
    df = pd.read_parquet(EXP4 / "test_scores.parquet")
    y = df["binary_label"].to_numpy()
    fam = df["family"].to_numpy()
    s_ae = df["s_ae"].to_numpy()
    s_xgb = df["s_xgb"].to_numpy()
    s = json.load(open(EXP4 / "summary.json"))
    tau_ae = float(s["ae_threshold_from_val"])
    tau_xgb = float(s["xgb_threshold_from_val"])

    z_ae = s_ae / tau_ae
    z_xgb = s_xgb / tau_xgb
    z_max = np.maximum(z_ae, z_xgb)
    z_min = np.minimum(z_ae, z_xgb)

    log("\n=== MATCHED 5% TEST FPR ===")
    results = {}
    candidates = [("ae_alone", s_ae), ("xgb_alone", s_xgb),
                  ("or_ensemble", z_max), ("and_ensemble", z_min)]
    for name, score in candidates:
        tau = tau_at_fpr(score, y, 0.05)
        pred = (score >= tau).astype(int)
        m = metrics(y, pred, name)
        m["tau_test_5pct"] = tau
        results[name] = m
        log(f"  {name:15s}  F1={m['f1']:.4f}  P={m['precision']:.4f}  "
            f"R={m['recall']:.4f}  FPR={m['fpr']:.4f}  TP={m['tp']}  FP={m['fp']}")

    log("\n=== FAMILY RECALL @ 5% TEST FPR ===")
    KEY = {"ae":"ae_alone", "xgb":"xgb_alone", "or":"or_ensemble", "and":"and_ensemble"}
    rows = []
    for fam_name in sorted(set(fam)):
        if fam_name == "BENIGN": continue
        mask = fam == fam_name
        for alias, key in KEY.items():
            tau = results[key]["tau_test_5pct"]
            score = {"ae": s_ae, "xgb": s_xgb, "or": z_max, "and": z_min}[alias]
            pred = (score[mask] >= tau).astype(int)
            y_f = y[mask]
            rec = float((pred & (y_f==1)).sum() / max(y_f.sum(),1))
            rows.append({"family": str(fam_name), "model": alias, "recall": rec})
    fam_df = pd.DataFrame(rows).pivot(index="family", columns="model", values="recall")
    log(fam_df.round(4).to_string())
    fam_df.to_csv(RUN / "family_recall_matched_fpr.csv")

    summary = {"created_utc": datetime.now(timezone.utc).isoformat(),
               "exp4_run": EXP4.name, "matched_fpr": 0.05,
               "results": results,
               "note": "exp5b FPR-matched (test 5% FPR — SECONDARY metric, NOT headline)."}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"\nDONE: {RUN/'summary.json'}")

if __name__ == "__main__":
    main()
