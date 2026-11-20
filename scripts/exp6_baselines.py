"""exp6 — Baseline comparison: Isolation Forest + OCSVM vs AE.

Both baselines trained on BENIGN-only from train (same as exp2a).
Same preprocessing pipeline as AE for fair comparison.
Threshold: 5% FPR on validation BENIGN.
Test evaluated post-hoc (test was opened in exp4; AE/XGB numbers frozen).

Runtime: ~8-12 min.
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, confusion_matrix,
)

ROOT = Path.home() / "research/genxsec"
DATA = ROOT / "data/clean_cross_day"
AE_RUN = sorted((ROOT / "runs").glob("exp2_ae_benign_*"))[-1]
RUN = ROOT / "runs" / f"exp6_baselines_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
RUN.mkdir(parents=True, exist_ok=False)

META = {"label_raw","label","binary_label","source_file","source_row","fingerprint"}
SEED = 2026
np.random.seed(SEED)
TARGET_FPR = 0.05


def log(m): print(m, flush=True)


def load_split(name):
    path = DATA / f"{name}_unique.parquet"
    pf = pq.ParquetFile(path)
    feats = [n for n in pf.schema_arrow.names if n not in META]
    t = pq.read_table(path, columns=feats + ["binary_label", "label"])
    X = t.select(feats).to_pandas().to_numpy(dtype=np.float32, copy=True)
    y = t.column("binary_label").to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    lab = t.column("label").to_pandas().to_numpy()
    return X, y, lab, feats


def signed_log1p(X): return np.sign(X) * np.log1p(np.abs(X))


def metrics(y, s, tau, tag):
    pred = (s >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"tag": tag, "threshold": float(tau),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "precision": float(tp/max(tp+fp, 1)),
            "recall": float(tp/max(tp+fn, 1)),
            "f1": float(2*tp/max(2*tp+fp+fn, 1)),
            "fpr": float(fp/max(fp+tn, 1))}


def tau_at_fpr(benign_scores, fpr):
    s = np.sort(benign_scores)
    return float(s[min(int(len(s)*(1-fpr)), len(s)-1)])


def family_breakdown(y, s, lab, tau, model_name):
    rows = []
    for fam in sorted(set(lab)):
        mask = lab == fam
        n = int(mask.sum())
        if n == 0: continue
        pos = int(y[mask].sum()); neg = n - pos
        pred = (s[mask] >= tau).astype(int)
        tp = int((pred & (y[mask]==1)).sum())
        fp = int((pred & (y[mask]==0)).sum())
        fn = int(((pred==0) & (y[mask]==1)).sum())
        rows.append({"model": model_name, "family": str(fam), "n": n,
                     "attack": pos, "benign": neg, "tp": tp, "fp": fp, "fn": fn,
                     "recall": float(tp/max(pos, 1)) if pos > 0 else None,
                     "fpr": float(fp/max(neg, 1)) if neg > 0 else None})
    return rows


def main():
    t0 = time.time()
    log(f"AE_RUN: {AE_RUN.name}")
    log(f"RUN:    {RUN.name}")

    # --- preprocess params from AE (for fair comparison) ---
    ae_sum = json.load(open(AE_RUN / "summary.json"))
    smean = np.array(ae_sum["scaler_mean"])
    sscale = np.array(ae_sum["scaler_scale"])
    med_ae = np.array(ae_sum["impute_median"])
    log(f"loaded AE preprocess params: {len(smean)} features")

    log("\n=== LOAD ===")
    Xtr, ytr, _, cols = load_split("train")
    Xva, yva, lab_va, _ = load_split("validation")
    Xte, yte, lab_te, _ = load_split("test")
    log(f"train {Xtr.shape}, val {Xva.shape}, test {Xte.shape}")

    log("\n=== PREPROCESS (same as AE) ===")
    def prep(X):
        Xc = X.copy()
        bad = ~np.isfinite(Xc)
        for j in range(Xc.shape[1]):
            cb = bad[:, j]
            if cb.any():
                Xc[cb, j] = med_ae[j]
        Xp = signed_log1p(Xc)
        Xs = np.clip((Xp - smean) / sscale, -10, 10).astype(np.float32)
        return np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)

    Xtr_p = prep(Xtr); Xva_p = prep(Xva); Xte_p = prep(Xte)
    log(f"preprocess done, finite: tr={np.isfinite(Xtr_p).all()}")

    Xben = Xtr_p[ytr == 0]
    log(f"BENIGN for training: {len(Xben)}")

    results = {}

    # ========== Isolation Forest ==========
    log("\n=== IsolationForest (n=200, all BENIGN train) ===")
    t1 = time.time()
    iforest = IsolationForest(
        n_estimators=200, contamination="auto", max_samples="auto",
        random_state=SEED, n_jobs=8, verbose=0,
    )
    iforest.fit(Xben)
    log(f"  fit done in {time.time()-t1:.1f}s")

    # anomaly score = -decision_function (higher = more anomalous)
    s_if_va = -iforest.decision_function(Xva_p)
    s_if_te = -iforest.decision_function(Xte_p)

    tau_if_va = tau_at_fpr(s_if_va[yva == 0], TARGET_FPR)
    log(f"  val benign 5% FPR tau = {tau_if_va:.6g}")
    log(f"  val AUC = {roc_auc_score(yva, s_if_va):.4f}")
    log(f"  test AUC = {roc_auc_score(yte, s_if_te):.4f}")
    results["iforest"] = {
        "val": metrics(yva, s_if_va, tau_if_va, "val"),
        "test": metrics(yte, s_if_te, tau_if_va, "test"),
        "val_auc": float(roc_auc_score(yva, s_if_va)),
        "val_ap": float(average_precision_score(yva, s_if_va)),
        "test_auc": float(roc_auc_score(yte, s_if_te)),
        "test_ap": float(average_precision_score(yte, s_if_te)),
    }
    log(f"  val F1@5%FPR = {results['iforest']['val']['f1']:.4f}")
    log(f"  test F1@val-tau = {results['iforest']['test']['f1']:.4f}")

    # ========== One-Class SVM ==========
    log("\n=== OneClassSVM (RBF, nu=0.05, subsample 15K) ===")
    rng = np.random.RandomState(SEED)
    n_svm = min(15000, len(Xben))
    sub_idx = rng.choice(len(Xben), n_svm, replace=False)
    Xben_sub = Xben[sub_idx]
    log(f"  training on {len(Xben_sub)} subsample")
    t1 = time.time()
    ocs = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")
    ocs.fit(Xben_sub)
    log(f"  fit done in {time.time()-t1:.1f}s")

    s_oc_va = -ocs.decision_function(Xva_p)
    s_oc_te = -ocs.decision_function(Xte_p)

    tau_oc_va = tau_at_fpr(s_oc_va[yva == 0], TARGET_FPR)
    log(f"  val benign 5% FPR tau = {tau_oc_va:.6g}")
    log(f"  val AUC = {roc_auc_score(yva, s_oc_va):.4f}")
    log(f"  test AUC = {roc_auc_score(yte, s_oc_te):.4f}")
    results["ocsvm"] = {
        "val": metrics(yva, s_oc_va, tau_oc_va, "val"),
        "test": metrics(yte, s_oc_te, tau_oc_va, "test"),
        "val_auc": float(roc_auc_score(yva, s_oc_va)),
        "val_ap": float(average_precision_score(yva, s_oc_va)),
        "test_auc": float(roc_auc_score(yte, s_oc_te)),
        "test_ap": float(average_precision_score(yte, s_oc_te)),
        "train_size": int(n_svm),
    }
    log(f"  val F1@5%FPR = {results['ocsvm']['val']['f1']:.4f}")
    log(f"  test F1@val-tau = {results['ocsvm']['test']['f1']:.4f}")

    # ========== Family breakdown on test ==========
    log("\n=== FAMILY BREAKDOWN (test) ===")
    fam_if = family_breakdown(yte, s_if_te, lab_te, tau_if_va, "iforest")
    fam_oc = family_breakdown(yte, s_oc_te, lab_te, tau_oc_va, "ocsvm")
    fam_df = pd.DataFrame(fam_if + fam_oc)
    log(fam_df.to_string(index=False))
    fam_df.to_csv(RUN / "family_breakdown.csv", index=False)

    # ========== Save scores ==========
    pd.DataFrame({
        "binary_label": yte, "family": lab_te,
        "s_iforest": s_if_te, "s_ocsvm": s_oc_te,
    }).to_parquet(RUN / "test_scores.parquet", index=False)

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "ae_run": AE_RUN.name,
        "test_rows": int(len(yte)), "test_attack": int(yte.sum()),
        "target_fpr": TARGET_FPR,
        "results": results,
        "duration_seconds": time.time() - t0,
        "note": "exp6: post-hoc baseline comparison. Test opened in exp4; AE/XGB numbers frozen. Thresholds from validation only.",
    }
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"\nDONE: {RUN/'summary.json'}")
    log(f"Total: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
