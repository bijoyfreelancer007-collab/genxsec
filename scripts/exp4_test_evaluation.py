"""exp4 — Final test partition evaluation (one-shot, HONEST).

- Test partition (993,833 rows) has NEVER been opened.
- Retrains XGBoost(SMOTE) and loads exp2a AE.
- Predicts on test ONCE.
- Thresholds from VALIDATION only (no test-set threshold tuning for headline).
- Family breakdown is POST-HOC diagnostic (not for threshold selection).
- After this run, test numbers are COMMITTED as-is.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, confusion_matrix,
)

ROOT = Path.home() / "research/genxsec"
DATA = ROOT / "data/clean_cross_day"
AE_RUN = sorted((ROOT / "runs").glob("exp2_ae_benign_*"))[-1]
XGB_VAL = sorted((ROOT / "runs").glob("exp1_smote_cross_day_*"))[-1]
RUN = ROOT / "runs" / f"exp4_test_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
RUN.mkdir(parents=True, exist_ok=False)

META = {"label_raw","label","binary_label","source_file","source_row","fingerprint"}
SEED = 2026
torch.set_num_threads(8)
np.random.seed(SEED); torch.manual_seed(SEED)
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


class AE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, 32), nn.LeakyReLU(0.2),
            nn.Linear(32, 16), nn.LeakyReLU(0.2))
        self.decoder = nn.Sequential(
            nn.Linear(16, 32), nn.LeakyReLU(0.2),
            nn.Linear(32, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, d))
    def forward(self, x): return self.decoder(self.encoder(x))


def metrics(y, s, tau, tag):
    pred = (s >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"tag": tag, "threshold": float(tau),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "precision": float(tp / max(tp + fp, 1)),
            "recall": float(tp / max(tp + fn, 1)),
            "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
            "fpr": float(fp / max(fp + tn, 1))}


def tau_from_fpr(benign_scores, fpr):
    s = np.sort(benign_scores)
    return float(s[min(int(len(s) * (1 - fpr)), len(s) - 1)])


def family_breakdown(y, s, lab, tau, name):
    rows = []
    for fam in sorted(set(lab)):
        mask = lab == fam
        n = int(mask.sum())
        if n == 0: continue
        pos = int(y[mask].sum())
        neg = n - pos
        pred = (s[mask] >= tau).astype(int)
        tp = int((pred & (y[mask] == 1)).sum())
        fp = int((pred & (y[mask] == 0)).sum())
        fn = int(((pred == 0) & (y[mask] == 1)).sum())
        rows.append({"model": name, "family": str(fam), "n_total": n,
                     "n_attack": pos, "n_benign": neg,
                     "tp": tp, "fp": fp, "fn": fn,
                     "recall": float(tp / max(pos, 1)) if pos > 0 else None,
                     "fpr": float(fp / max(neg, 1)) if neg > 0 else None,
                     "mean_score_attack": float(s[mask & (y == 1)].mean()) if pos > 0 else None,
                     "mean_score_benign": float(s[mask & (y == 0)].mean()) if neg > 0 else None})
    return rows


def main():
    log(f"AE_RUN:  {AE_RUN.name}")
    log(f"XGB_VAL: {XGB_VAL.name}")
    log(f"RUN:     {RUN.name}")

    log("\n=== LOAD ARTIFACTS ===")
    ae_sum = json.load(open(AE_RUN / "summary.json"))
    xg_sum = json.load(open(XGB_VAL / "summary.json"))

    ae_thresh_val = float(ae_sum["results"]["threshold_from_val_5pct"]["threshold"])
    xg_thresh_val = float(xg_sum["results"]["smote_20pct"]["threshold_at_5pct_fpr"])
    log(f"AE val-5pctFPR threshold:  {ae_thresh_val:.6g}")
    log(f"XGB val-5pctFPR threshold: {xg_thresh_val:.6g}")

    smean = np.array(ae_sum["scaler_mean"]); sscale = np.array(ae_sum["scaler_scale"])
    med_ae = np.array(ae_sum["impute_median"])

    log("\n=== LOAD DATA ===")
    Xtr, ytr, _, cols = load_split("train")
    Xva, yva, _, _   = load_split("validation")
    Xte, yte, lab_te, _ = load_split("test")
    log(f"train {Xtr.shape}  val {Xva.shape}  test {Xte.shape}")
    log(f"test labels read but NOT yet inspected (will look AFTER predictions)")

    log("\n=== AE: load model + predict test ===")
    Xte_c = Xte.copy()
    bad = ~np.isfinite(Xte_c)
    for j in range(Xte_c.shape[1]):
        cb = bad[:, j]
        if cb.any(): Xte_c[cb, j] = med_ae[j]
    Xte_p = signed_log1p(Xte_c)
    Xte_ae = np.clip((Xte_p - smean) / sscale, -10, 10).astype(np.float32)
    Xte_ae = np.nan_to_num(Xte_ae, nan=0.0, posinf=0.0, neginf=0.0)

    ae = AE(len(cols))
    ae.load_state_dict(torch.load(AE_RUN / "autoencoder.pt", map_location="cpu", weights_only=True))
    ae.eval()
    with torch.no_grad():
        Xt = torch.from_numpy(Xte_ae)
        scores = []
        for i in range(0, len(Xt), 8192):
            xb = Xt[i:i+8192]
            scores.append(((ae(xb) - xb) ** 2).mean(dim=1).cpu().numpy())
    s_ae_te = np.concatenate(scores)
    log(f"AE test scores: min={s_ae_te.min():.4g}  max={s_ae_te.max():.4g}  mean={s_ae_te.mean():.4g}")

    log("\n=== XGBoost(SMOTE): retrain + predict test ===")
    Xtr_df = pd.DataFrame(Xtr, columns=cols)
    med = Xtr_df.median()
    Xtr_i = Xtr_df.fillna(med).astype(np.float32).to_numpy()
    Xte_xg = pd.DataFrame(Xte, columns=cols).fillna(med).astype(np.float32).to_numpy()
    pos = int(ytr.sum()); neg = len(ytr) - pos
    desired = neg // 5
    log(f"SMOTE: pos={pos} -> desired={desired}")
    sm = SMOTE(random_state=SEED, sampling_strategy={1: desired}, k_neighbors=5)
    Xres, yres = sm.fit_resample(Xtr_i, ytr)
    log(f"after SMOTE: rows={len(Xres)} pos={int(yres.sum())}")
    clf = xgb.XGBClassifier(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, eval_metric="aucpr",
        tree_method="hist", random_state=SEED, n_jobs=8)
    clf.fit(Xres, yres)
    s_xg_te = clf.predict_proba(Xte_xg)[:, 1]
    log(f"XGB test scores: min={s_xg_te.min():.4g}  max={s_xg_te.max():.4g}  mean={s_xg_te.mean():.4g}")

    log("\n=== PREDICTIONS MADE. Now reveal test distribution. ===")
    log(f"test rows: {len(yte)}  attack={int(yte.sum())}  benign={int((yte==0).sum())}")
    log(f"families in test: {sorted(set(lab_te))}")

    log("\n=== OVERALL METRICS ===")
    def overall(s, tau, tag):
        return {
            "tag": tag,
            "roc_auc": float(roc_auc_score(yte, s)),
            "average_precision": float(average_precision_score(yte, s)),
            "at_val_threshold": metrics(yte, s, tau, "val_threshold"),
            "at_test_5pct_fpr": metrics(yte, s,
                tau_from_fpr(s[yte == 0], TARGET_FPR), "test_5pct_fpr"),
        }

    results = {
        "ae":  overall(s_ae_te, ae_thresh_val, "ae"),
        "xgb": overall(s_xg_te, xg_thresh_val, "xgb"),
    }
    for m in ("ae", "xgb"):
        r = results[m]
        log(f"\n[{m.upper()}] AUC={r['roc_auc']:.4f}  AP={r['average_precision']:.4f}")
        log(f"  @val_threshold:   F1={r['at_val_threshold']['f1']:.4f}  "
            f"P={r['at_val_threshold']['precision']:.4f}  R={r['at_val_threshold']['recall']:.4f}  "
            f"FPR={r['at_val_threshold']['fpr']:.4f}")
        log(f"  @test_5pct_fpr:   F1={r['at_test_5pct_fpr']['f1']:.4f}  "
            f"P={r['at_test_5pct_fpr']['precision']:.4f}  R={r['at_test_5pct_fpr']['recall']:.4f}  "
            f"FPR={r['at_test_5pct_fpr']['fpr']:.4f}")

    log("\n=== FAMILY BREAKDOWN (post-hoc diagnostic) ===")
    fam_ae = family_breakdown(yte, s_ae_te, lab_te, ae_thresh_val, "ae")
    fam_xg = family_breakdown(yte, s_xg_te, lab_te, xg_thresh_val, "xgb")
    fam_df = pd.DataFrame(fam_ae + fam_xg)
    log(fam_df.to_string(index=False))
    fam_df.to_csv(RUN / "family_breakdown.csv", index=False)

    pd.DataFrame({"binary_label": yte, "family": lab_te,
                  "s_ae": s_ae_te, "s_xgb": s_xg_te}).to_parquet(
        RUN / "test_scores.parquet", index=False)

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "test_rows": int(len(yte)), "test_attack": int(yte.sum()),
        "ae_run": AE_RUN.name, "xgb_val_run": XGB_VAL.name,
        "ae_threshold_from_val": ae_thresh_val,
        "xgb_threshold_from_val": xg_thresh_val,
        "results": results,
        "note": "Test partition opened once. Numbers frozen. Do not re-run for tuning.",
    }
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"\nDONE: {RUN/'summary.json'}")


if __name__ == "__main__":
    main()
