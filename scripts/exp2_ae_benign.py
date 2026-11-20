"""exp2a — BENIGN-only autoencoder for zero-shot cross-family DoS detection.

Trains only on BENIGN flows from the train partition. Validation contains
BENIGN + unseen DoS family. Anomaly score = per-sample MSE of the AE
reconstruction. Threshold selected two ways:
  (1) 5% FPR on validation BENIGN   (matches exp1 methodology)
  (2) 5% FPR on held-out BENIGN from training (fully honest, no val labels)
Both are reported. Test partition is NOT opened.
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

ROOT = Path.home() / "research/genxsec"
DATA = ROOT / "data/clean_cross_day"
RUN = ROOT / "runs" / f"exp2_ae_benign_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
RUN.mkdir(parents=True, exist_ok=False)

META = {"label_raw", "label", "binary_label", "source_file", "source_row", "fingerprint"}
TARGET_FPR = 0.05
SEED = 2026
torch.set_num_threads(8)
np.random.seed(SEED)
torch.manual_seed(SEED)


def log(m): print(m, flush=True)


def load_split(name):
    path = DATA / f"{name}_unique.parquet"
    pf = pq.ParquetFile(path)
    feats = [n for n in pf.schema_arrow.names if n not in META]
    t = pq.read_table(path, columns=feats + ["binary_label"])
    X = t.select(feats).to_pandas().to_numpy(dtype=np.float32, copy=True)
    y = t.column("binary_label").to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    del t
    return X, y, feats


def signed_log1p(X):
    return np.sign(X) * np.log1p(np.abs(X))


class AE(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d_in, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, 32), nn.LeakyReLU(0.2),
            nn.Linear(32, 16), nn.LeakyReLU(0.2),
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32), nn.LeakyReLU(0.2),
            nn.Linear(32, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, d_in),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def main():
    t0 = time.time()
    log(f"RUN: {RUN}")

    log("\n=== LOAD ===")
    Xtr, ytr, cols = load_split("train")
    Xva, yva, _ = load_split("validation")
    log(f"train {Xtr.shape}, val {Xva.shape}")
    log(f"train benign={int((ytr==0).sum())}, attack={int((ytr==1).sum())}")
    log(f"val   benign={int((yva==0).sum())}, attack={int((yva==1).sum())}")

    benign_mask = (ytr == 0)
    Xben = Xtr[benign_mask].copy()
    del Xtr, ytr

    # 90/10 benign-only split for early stopping
    rng = np.random.RandomState(SEED)
    idx = rng.permutation(len(Xben))
    n_fit = int(0.9 * len(Xben))
    Xfit = Xben[idx[:n_fit]].copy()
    Xes = Xben[idx[n_fit:]].copy()
    del Xben
    log(f"fit={len(Xfit)}, early-stop={len(Xes)}")

    log("\n=== PREPROCESS ===")
    med = np.nanmedian(Xfit, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)

    def prep(X):
        Xc = X.copy()
        bad = ~np.isfinite(Xc)
        if bad.any():
            for j in range(Xc.shape[1]):
                cb = bad[:, j]
                if cb.any():
                    Xc[cb, j] = med[j]
        return signed_log1p(Xc)

    Xfit_p = prep(Xfit); del Xfit
    Xes_p = prep(Xes); del Xes
    Xva_p = prep(Xva); del Xva

    scaler = StandardScaler()
    Xfit_s = np.clip(scaler.fit_transform(Xfit_p), -10, 10).astype(np.float32)
    Xes_s = np.clip(scaler.transform(Xes_p), -10, 10).astype(np.float32)
    Xva_s = np.clip(scaler.transform(Xva_p), -10, 10).astype(np.float32)
    del Xfit_p, Xes_p, Xva_p

    Xfit_s = np.nan_to_num(Xfit_s, nan=0.0, posinf=0.0, neginf=0.0)
    Xes_s = np.nan_to_num(Xes_s, nan=0.0, posinf=0.0, neginf=0.0)
    Xva_s = np.nan_to_num(Xva_s, nan=0.0, posinf=0.0, neginf=0.0)
    log(f"post-scale finite: fit={np.isfinite(Xfit_s).all()}, es={np.isfinite(Xes_s).all()}, va={np.isfinite(Xva_s).all()}")

    d_in = Xfit_s.shape[1]
    model = AE(d_in)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
    loss_fn = nn.MSELoss()

    from torch.utils.data import TensorDataset, DataLoader
    BATCH = 1024
    fit_dl = DataLoader(TensorDataset(torch.from_numpy(Xfit_s)),
                        batch_size=BATCH, shuffle=True, num_workers=0, drop_last=True)
    es_dl = DataLoader(TensorDataset(torch.from_numpy(Xes_s)),
                       batch_size=4096, shuffle=False, num_workers=0)

    log(f"\n=== TRAIN (fit={len(Xfit_s)}, es={len(Xes_s)}) ===")
    EPOCHS = 40
    best_es = float("inf")
    best_state = None
    patience = 8
    bad_epochs = 0
    hist = []

    for ep in range(1, EPOCHS + 1):
        model.train()
        ep_loss = 0.0; nb = 0
        for (x,) in fit_dl:
            opt.zero_grad()
            recon = model(x)
            loss = loss_fn(recon, x)
            loss.backward()
            opt.step()
            ep_loss += loss.item(); nb += 1
        sched.step()
        train_loss = ep_loss / max(nb, 1)

        model.eval()
        es_loss = 0.0; nes = 0
        with torch.no_grad():
            for (x,) in es_dl:
                es_loss += loss_fn(model(x), x).item() * len(x)
                nes += len(x)
        es_loss /= nes

        hist.append({"epoch": ep, "train_loss": train_loss, "es_loss": es_loss})
        marker = ""
        if es_loss < best_es - 1e-6:
            best_es = es_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0; marker = " *best"
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log(f"  early stop at ep {ep} (patience {patience})")
                break
        log(f"ep {ep:02d}  train={train_loss:.5f}  es={es_loss:.5f}{marker}")

    model.load_state_dict(best_state)
    torch.save(best_state, RUN / "autoencoder.pt")
    log(f"best es_loss={best_es:.6f}")

    log("\n=== EVAL ===")
    model.eval()

    def recon_scores(X):
        Xt = torch.from_numpy(X)
        outs = []
        with torch.no_grad():
            for i in range(0, len(Xt), 8192):
                xb = Xt[i:i+8192]
                outs.append(((model(xb) - xb) ** 2).mean(dim=1).cpu().numpy())
        return np.concatenate(outs)

    def recon_per_feature(X):
        Xt = torch.from_numpy(X)
        parts = []
        with torch.no_grad():
            for i in range(0, len(Xt), 8192):
                xb = Xt[i:i+8192]
                parts.append(((model(xb) - xb) ** 2).cpu().numpy())
        return np.concatenate(parts)

    va_score = recon_scores(Xva_s)
    es_score = recon_scores(Xes_s)

    neg = np.sort(va_score[yva == 0])
    idx = int(len(neg) * (1 - TARGET_FPR))
    tau_val = float(neg[min(idx, len(neg) - 1)])

    es_neg = np.sort(es_score)
    idx2 = int(len(es_neg) * (1 - TARGET_FPR))
    tau_es = float(es_neg[min(idx2, len(es_neg) - 1)])

    def metrics(score, y, tau, tag):
        pred = (score >= tau).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        return {"tag": tag, "threshold": float(tau),
                "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
                "precision": float(tp / max(tp + fp, 1)),
                "recall": float(tp / max(tp + fn, 1)),
                "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
                "fpr": float(fp / max(fp + tn, 1))}

    auc = roc_auc_score(yva, va_score)
    ap = average_precision_score(yva, va_score)
    results = {
        "roc_auc": float(auc), "average_precision": float(ap),
        "threshold_from_val_5pct": metrics(va_score, yva, tau_val, "ae_val_threshold"),
        "threshold_from_es_5pct":  metrics(va_score, yva, tau_es,  "ae_es_threshold"),
    }
    log(f"ROC-AUC={auc:.4f}  AP={ap:.4f}")
    log("threshold_from_val_5pct:"); log(json.dumps(results["threshold_from_val_5pct"], indent=2))
    log("threshold_from_es_5pct:");  log(json.dumps(results["threshold_from_es_5pct"],  indent=2))

    log("\n=== FEATURE DECOMPOSITION ===")
    va_pf = recon_per_feature(Xva_s)
    attack_mask = (yva == 1)
    benign_mask = (yva == 0)
    attack_mean = va_pf[attack_mask].mean(axis=0)
    benign_mean = va_pf[benign_mask].mean(axis=0)
    sep = attack_mean - benign_mean
    order = np.argsort(sep)[::-1]
    top_sep = [{"feature": cols[i],
                "attack_mean_sq_err": float(attack_mean[i]),
                "benign_mean_sq_err": float(benign_mean[i]),
                "separation": float(sep[i])} for i in order[:20]]
    for row in top_sep[:10]:
        log(f"  {row['feature']:35s} atk={row['attack_mean_sq_err']:.4f} ben={row['benign_mean_sq_err']:.4f} Δ={row['separation']:+.4f}")

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "train_rows": int(len(Xfit_s) + len(Xes_s)),
        "val_rows": int(len(Xva_s)),
        "n_benign_fit": int(len(Xfit_s)), "n_benign_es": int(len(Xes_s)),
        "n_val_benign": int(benign_mask.sum()), "n_val_attack": int(attack_mask.sum()),
        "feature_count": int(d_in), "target_fpr": TARGET_FPR,
        "duration_seconds": time.time() - t0,
        "model_arch": "77->64->32->16->32->64->77 LeakyReLU(0.2)",
        "preprocess": "median-impute + signed_log1p + StandardScaler + clip[-10,10]",
        "best_es_loss": best_es,
        "training_history": hist,
        "results": results,
        "top_features_by_separation": top_sep,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "impute_median": med.tolist(),
        "note": "exp2a AE trained on BENIGN-only. Test partition NOT opened.",
    }
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2))
    (RUN / "training_log.json").write_text(json.dumps(hist, indent=2))
    pd.DataFrame({
        "row_idx": np.arange(len(yva)),
        "binary_label": yva,
        "anomaly_score": va_score,
        "flagged_at_val_tau": (va_score >= tau_val).astype(int),
    }).to_parquet(RUN / "validation_scores.parquet", index=False)
    pd.DataFrame(va_pf, columns=cols).to_parquet(
        RUN / "validation_per_feature_sqerr.parquet", index=False)

    log(f"\nDONE: {RUN}")
    log(f"SUMMARY: {RUN/'summary.json'}")


if __name__ == "__main__":
    main()
