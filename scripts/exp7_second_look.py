"""exp7 — DECLARED SECOND TEST LOOK (post-hoc).
Chosen after exp1b/exp2c (validation only), i.e. after the test partition was opened in exp4.
Models: XGBoost config C without Destination Port (NaN-native, regularised); AE without Destination Port.
Thresholds: 5% FPR on validation benign. Validation results must reproduce exp1b/exp2c before test is loaded."""
import json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

ROOT = Path.home() / "research/genxsec"; DATA = ROOT / "data/clean_cross_day"
RUN = ROOT / "runs" / f"exp7_second_look_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
RUN.mkdir(parents=True, exist_ok=False)
META = {"label_raw","label","binary_label","source_file","source_row","fingerprint"}
PORT = "Destination Port"; FPR = 0.05; SEED = 2026
EXPECT = {"xgb_C_val_auc": 0.8383, "ae_V5_val_auc": 0.9788}  # exp1b, exp2c
torch.set_num_threads(8); np.random.seed(SEED); torch.manual_seed(SEED)
def log(m): print(m, flush=True)

def load(name):
    path = DATA / f"{name}_unique.parquet"
    feats = [n for n in pq.ParquetFile(path).schema_arrow.names if n not in META]
    t = pq.read_table(path, columns=feats + ["binary_label", "label"])
    X = t.select(feats).to_pandas().to_numpy(dtype=np.float32, copy=True)
    y = t.column("binary_label").to_numpy(zero_copy_only=False).astype(np.int32)
    fam = t.column("label").to_pandas().to_numpy()
    return X, y, fam, feats

def nanify(X):
    Xn = X.copy(); Xn[~np.isfinite(Xn)] = np.nan; return Xn

def signed_log1p(X): return np.sign(X) * np.log1p(np.abs(X))

class AE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d,64), nn.LeakyReLU(0.2), nn.Linear(64,32), nn.LeakyReLU(0.2),
                                 nn.Linear(32,16), nn.LeakyReLU(0.2))
        self.dec = nn.Sequential(nn.Linear(16,32), nn.LeakyReLU(0.2), nn.Linear(32,64), nn.LeakyReLU(0.2),
                                 nn.Linear(64,d))
    def forward(self, x): return self.dec(self.enc(x))

def train_ae(Xtr, ytr, cols, drop):
    keep = [i for i, c in enumerate(cols) if c not in set(drop)]
    Xben = Xtr[:, keep][ytr == 0]
    rng = np.random.RandomState(SEED); idx = rng.permutation(len(Xben)); nfit = int(0.9 * len(Xben))
    Xfit = Xben[idx[:nfit]]; Xes = Xben[idx[nfit:]]
    med = np.nanmedian(Xfit, axis=0); med = np.where(np.isfinite(med), med, 0.0)
    def prep(X):
        Xc = X.copy(); bad = ~np.isfinite(Xc)
        for j in range(Xc.shape[1]):
            cb = bad[:, j]
            if cb.any(): Xc[cb, j] = med[j]
        return signed_log1p(Xc)
    sc = StandardScaler()
    Xfit_s = np.clip(sc.fit_transform(prep(Xfit)), -10, 10).astype(np.float32)
    Xes_s = np.clip(sc.transform(prep(Xes)), -10, 10).astype(np.float32)
    model = AE(Xfit_s.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5); loss_fn = nn.MSELoss()
    fit_dl = DataLoader(TensorDataset(torch.from_numpy(Xfit_s)), batch_size=1024, shuffle=True, drop_last=True)
    es_dl = DataLoader(TensorDataset(torch.from_numpy(Xes_s)), batch_size=4096)
    best = float("inf"); best_state = None; bad = 0
    for ep in range(1, 41):
        model.train()
        for (x,) in fit_dl:
            opt.zero_grad(); loss = loss_fn(model(x), x); loss.backward(); opt.step()
        model.eval(); tot = 0; n = 0
        with torch.no_grad():
            for (x,) in es_dl: tot += loss_fn(model(x), x).item() * len(x); n += len(x)
        es = tot / n
        if es < best - 1e-6:
            best = es; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}; bad = 0
        else:
            bad += 1
            if bad >= 8: break
    model.load_state_dict(best_state); model.eval()
    def score(X):
        Xs = np.clip(sc.transform(prep(X[:, keep])), -10, 10).astype(np.float32)
        Xt = torch.from_numpy(Xs); out = []
        with torch.no_grad():
            for i in range(0, len(Xt), 8192):
                xb = Xt[i:i+8192]; out.append(((model(xb) - xb) ** 2).mean(dim=1).cpu().numpy())
        return np.concatenate(out)
    return score, len(keep)

def tau_at(sb):
    s = np.sort(sb); return float(s[min(int(len(s) * (1 - FPR)), len(s) - 1)])

def metrics(y, s, t):
    p = (s >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"threshold": t, "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "precision": float(tp / max(tp + fp, 1)), "recall": float(tp / max(tp + fn, 1)),
            "f1": float(2 * tp / max(2 * tp + fp + fn, 1)), "fpr": float(fp / max(fp + tn, 1))}

def family(y, s, fam, t):
    return {str(f): {"n": int((fam == f).sum()), "recall": float((s[fam == f] >= t).mean())}
            for f in sorted(set(fam)) if f != "BENIGN"}

def main():
    log(f"RUN: {RUN}")
    Xtr, ytr, _, cols = load("train"); Xva, yva, _, _ = load("validation")
    log(f"train {Xtr.shape} val {Xva.shape}")
    out = {"created_utc": datetime.now(timezone.utc).isoformat(), "dropped": [PORT], "expect": EXPECT,
           "note": "DECLARED SECOND TEST LOOK, post-hoc: models chosen after exp1b/exp2c, after test was opened in exp4."}
    # AE: V0 then V5, same order as exp2c so the RNG state matches
    s0, _ = train_ae(Xtr, ytr, cols, [])
    out["ae_V0_val_auc_not_tested"] = float(roc_auc_score(yva, s0(Xva))); log(f"AE V0 val AUC {out['ae_V0_val_auc_not_tested']:.4f}")
    ae, d_ae = train_ae(Xtr, ytr, cols, [PORT])
    sva_ae = ae(Xva); tau_ae = tau_at(sva_ae[yva == 0])
    # XGB C without port
    kx = [i for i, c in enumerate(cols) if c != PORT]
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=7, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
                            min_child_weight=5, reg_lambda=5.0, eval_metric="aucpr", tree_method="hist",
                            random_state=SEED, n_jobs=8)
    clf.fit(nanify(Xtr[:, kx]), ytr)
    sva_x = clf.predict_proba(nanify(Xva[:, kx]))[:, 1]; tau_x = tau_at(sva_x[yva == 0])
    out["validation"] = {
        "ae_noport": {"features": d_ae, "roc_auc": float(roc_auc_score(yva, sva_ae)),
                      "ap": float(average_precision_score(yva, sva_ae)), **metrics(yva, sva_ae, tau_ae)},
        "xgb_C_noport": {"features": len(kx), "roc_auc": float(roc_auc_score(yva, sva_x)),
                         "ap": float(average_precision_score(yva, sva_x)), **metrics(yva, sva_x, tau_x)}}
    a_ae = out["validation"]["ae_noport"]["roc_auc"]; a_x = out["validation"]["xgb_C_noport"]["roc_auc"]
    log(f"VAL  AE-noport AUC {a_ae:.4f} (expect {EXPECT['ae_V5_val_auc']})  XGB-C-noport AUC {a_x:.4f} (expect {EXPECT['xgb_C_val_auc']})")
    if abs(a_ae - EXPECT["ae_V5_val_auc"]) > 5e-4 or abs(a_x - EXPECT["xgb_C_val_auc"]) > 5e-4:
        out["status"] = "REPRO_FAILED_TEST_NOT_OPENED"
        (RUN / "summary.json").write_text(json.dumps(out, indent=2)); log("REPRO FAILED — test not opened."); sys.exit(1)
    log("reproduction OK — loading test (second look)")
    Xte, yte, fte, _ = load("test")
    ste_ae = ae(Xte); ste_x = clf.predict_proba(nanify(Xte[:, kx]))[:, 1]
    res = {}
    for name, s, tv in [("ae_noport", ste_ae, tau_ae), ("xgb_C_noport", ste_x, tau_x)]:
        tt = tau_at(s[yte == 0])
        res[name] = {"roc_auc": float(roc_auc_score(yte, s)), "ap": float(average_precision_score(yte, s)),
                     "at_val_threshold": metrics(yte, s, tv), "at_test_5pct_fpr_retrospective": metrics(yte, s, tt),
                     "family_at_val_threshold": family(yte, s, fte, tv),
                     "family_at_test_5pct_fpr": family(yte, s, fte, tt)}
        r = res[name]; log(f"TEST {name}: AUC {r['roc_auc']:.4f}  F1@val-thr {r['at_val_threshold']['f1']:.4f} "
                           f"(FPR {r['at_val_threshold']['fpr']:.4f})  F1@test5% {r['at_test_5pct_fpr_retrospective']['f1']:.4f}")
    out["test"] = res; out["status"] = "COMPLETED"
    pd.DataFrame({"binary_label": yte, "family": fte, "s_ae_noport": ste_ae, "s_xgb_C_noport": ste_x}).to_parquet(RUN / "test_scores.parquet", index=False)
    (RUN / "summary.json").write_text(json.dumps(out, indent=2)); log(f"DONE: {RUN/'summary.json'}")

if __name__ == "__main__":
    main()
