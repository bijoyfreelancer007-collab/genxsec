"""exp2b — AE ablation: does FIN Flag Count dominance explain the AUC?

Variants (each retrains AE from scratch):
  V0: full 77 features           (baseline, expect 0.978)
  V1: drop FIN Flag Count        (drop 1)
  V2: drop all TCP flag cols     (FIN/SYN/RST/PSH/ACK/URG/CWE/ECE: drop 8)
  V3: drop top-5 separation      (drop FIN, Active Std, Down/Up, Bwd IAT Min, Idle Std)
"""
import json, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

ROOT = Path.home() / "research/genxsec"
DATA = ROOT / "data/clean_cross_day"
RUN = ROOT / "runs" / f"exp2b_ae_ablation_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
RUN.mkdir(parents=True, exist_ok=False)

META = {"label_raw","label","binary_label","source_file","source_row","fingerprint"}
TARGET_FPR = 0.05
SEED = 2026
torch.set_num_threads(8); np.random.seed(SEED); torch.manual_seed(SEED)


def load_split(name):
    path = DATA / f"{name}_unique.parquet"
    pf = pq.ParquetFile(path)
    feats = [n for n in pf.schema_arrow.names if n not in META]
    t = pq.read_table(path, columns=feats + ["binary_label"])
    X = t.select(feats).to_pandas().to_numpy(dtype=np.float32, copy=True)
    y = t.column("binary_label").to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    return X, y, feats


def signed_log1p(X): return np.sign(X) * np.log1p(np.abs(X))


class AE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d,64), nn.LeakyReLU(0.2),
                                 nn.Linear(64,32), nn.LeakyReLU(0.2),
                                 nn.Linear(32,16), nn.LeakyReLU(0.2))
        self.dec = nn.Sequential(nn.Linear(16,32), nn.LeakyReLU(0.2),
                                 nn.Linear(32,64), nn.LeakyReLU(0.2),
                                 nn.Linear(64,d))
    def forward(self, x): return self.dec(self.enc(x))


TCP_FLAGS = ["FIN Flag Count","SYN Flag Count","RST Flag Count","PSH Flag Count",
             "ACK Flag Count","URG Flag Count","CWE Flag Count","ECE Flag Count"]
TOP5 = ["FIN Flag Count","Active Std","Down/Up Ratio","Bwd IAT Min","Idle Std"]

VARIANTS = {
    "V0_full": [],
    "V1_drop_FIN": ["FIN Flag Count"],
    "V2_drop_all_tcp_flags": TCP_FLAGS,
    "V3_drop_top5": TOP5,
}


def train_and_eval(Xtr, ytr, Xva, yva, cols, drop, tag):
    keep = [i for i, c in enumerate(cols) if c not in set(drop)]
    Xtr_k = Xtr[:, keep]; Xva_k = Xva[:, keep]

    bmask = (ytr == 0)
    Xben = Xtr_k[bmask]
    rng = np.random.RandomState(SEED)
    idx = rng.permutation(len(Xben))
    nfit = int(0.9*len(Xben))
    Xfit = Xben[idx[:nfit]]; Xes = Xben[idx[nfit:]]

    med = np.nanmedian(Xfit, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)

    def prep(X):
        Xc = X.copy(); bad = ~np.isfinite(Xc)
        for j in range(Xc.shape[1]):
            cb = bad[:, j]
            if cb.any(): Xc[cb, j] = med[j]
        return signed_log1p(Xc)

    sc = StandardScaler()
    Xfit_s = np.clip(sc.fit_transform(prep(Xfit)), -10, 10).astype(np.float32)
    Xes_s  = np.clip(sc.transform(prep(Xes)),       -10, 10).astype(np.float32)
    Xva_s  = np.clip(sc.transform(prep(Xva_k)),     -10, 10).astype(np.float32)

    d = Xfit_s.shape[1]
    model = AE(d)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    fit_dl = DataLoader(TensorDataset(torch.from_numpy(Xfit_s)), batch_size=1024,
                        shuffle=True, drop_last=True)
    es_dl  = DataLoader(TensorDataset(torch.from_numpy(Xes_s)),  batch_size=4096)

    best = float("inf"); best_state = None; bad = 0
    for ep in range(1, 41):
        model.train()
        for (x,) in fit_dl:
            opt.zero_grad(); loss = loss_fn(model(x), x); loss.backward(); opt.step()
        model.eval(); tot = 0; n = 0
        with torch.no_grad():
            for (x,) in es_dl:
                tot += loss_fn(model(x), x).item() * len(x); n += len(x)
        es = tot / n
        if es < best - 1e-6:
            best = es; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}; bad = 0
        else:
            bad += 1
            if bad >= 8: break
    model.load_state_dict(best_state); model.eval()

    def score(X):
        Xt = torch.from_numpy(X); out = []
        with torch.no_grad():
            for i in range(0, len(Xt), 8192):
                xb = Xt[i:i+8192]
                out.append(((model(xb)-xb)**2).mean(dim=1).cpu().numpy())
        return np.concatenate(out)

    s = score(Xva_s)
    neg = np.sort(s[yva==0]); tau = float(neg[int(len(neg)*(1-TARGET_FPR))])
    pred = (s >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(yva, pred, labels=[0,1]).ravel()
    res = {"tag": tag, "n_features": d,
           "roc_auc": float(roc_auc_score(yva, s)),
           "average_precision": float(average_precision_score(yva, s)),
           "f1_at_5pct_fpr": float(2*tp/max(2*tp+fp+fn,1)),
           "recall": float(tp/max(tp+fn,1)),
           "precision": float(tp/max(tp+fp,1))}
    print(f"{tag:25s} feat={d:2d}  AUC={res['roc_auc']:.4f}  F1={res['f1_at_5pct_fpr']:.4f}", flush=True)
    return res


def main():
    print(f"RUN: {RUN}\n=== LOAD ===", flush=True)
    Xtr, ytr, cols = load_split("train")
    Xva, yva, _ = load_split("validation")
    print(f"train {Xtr.shape}, val {Xva.shape}", flush=True)

    results = {}
    print(f"\n=== ABLATIONS (each retrains from scratch) ===", flush=True)
    for tag, drop in VARIANTS.items():
        results[tag] = train_and_eval(Xtr, ytr, Xva, yva, cols, drop, tag)

    summary = {"created_utc": datetime.now(timezone.utc).isoformat(),
               "variants": {k: v for k, v in VARIANTS.items()},
               "results": results}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDONE: {RUN/'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
