"""exp3a — SHAP attribution for the BENIGN-only autoencoder (exp2a).

Outputs:
  - population_attribution.csv  : mean |SHAP| per feature, attack vs benign
  - per_sample_explanations.json: top-10 features for 10 most-anomalous attack + 10 FP candidates
  - shap_values.parquet         : full SHAP matrix (400 samples x 77 features)
  - scores.parquet              : raw MSE per sample
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap
import torch
import torch.nn as nn

ROOT = Path.home() / "research/genxsec"
DATA = ROOT / "data/clean_cross_day"
AE_RUN = sorted((ROOT / "runs").glob("exp2_ae_benign_*"))[-1]
RUN = ROOT / "runs" / f"exp3a_shap_ae_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
RUN.mkdir(parents=True, exist_ok=False)

META = {"label_raw", "label", "binary_label", "source_file", "source_row", "fingerprint"}
SEED = 2026
torch.set_num_threads(8); np.random.seed(SEED); torch.manual_seed(SEED)


def log(m): print(m, flush=True)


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
        self.encoder = nn.Sequential(
            nn.Linear(d, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, 32), nn.LeakyReLU(0.2),
            nn.Linear(32, 16), nn.LeakyReLU(0.2))
        self.decoder = nn.Sequential(
            nn.Linear(16, 32), nn.LeakyReLU(0.2),
            nn.Linear(32, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, d))
    def forward(self, x): return self.decoder(self.encoder(x))


class AEWrapper(nn.Module):
    def __init__(self, ae):
        super().__init__(); self.ae = ae
    def forward(self, x):
        r = self.ae(x)
        mse = ((r - x) ** 2).mean(dim=1, keepdim=True)
        return torch.log(mse + 1e-9)


def main():
    log(f"AE_RUN: {AE_RUN.name}")
    log(f"RUN:    {RUN.name}")

    log("\n=== LOAD ===")
    Xva, yva, cols = load_split("validation")
    log(f"val {Xva.shape}")

    s = json.load(open(AE_RUN / "summary.json"))
    smean = np.array(s["scaler_mean"]); sscale = np.array(s["scaler_scale"]); med = np.array(s["impute_median"])
    d_in = len(cols)

    log("\n=== PREPROCESS ===")
    Xc = Xva.copy()
    bad = ~np.isfinite(Xc)
    for j in range(Xc.shape[1]):
        cb = bad[:, j]
        if cb.any(): Xc[cb, j] = med[j]
    Xp = signed_log1p(Xc)
    Xs = np.clip((Xp - smean) / sscale, -10, 10).astype(np.float32)
    Xs = np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)

    log("\n=== LOAD AE ===")
    ae = AE(d_in)
    ae.load_state_dict(torch.load(AE_RUN / "autoencoder.pt", map_location="cpu", weights_only=True))
    ae.eval()
    wrapped = AEWrapper(ae).eval()

    log("\n=== SAMPLE (200 atk + 200 ben) ===")
    rng = np.random.RandomState(SEED)
    a_idx = np.flatnonzero(yva == 1); b_idx = np.flatnonzero(yva == 0)
    sa = rng.choice(a_idx, 200, replace=False)
    sb = rng.choice(b_idx, 200, replace=False)
    sidx = np.concatenate([sa, sb])
    Xsub = Xs[sidx]; ysub = yva[sidx]
    bg_idx = rng.choice(b_idx, 100, replace=False)
    Xbg = torch.from_numpy(Xs[bg_idx])

    log("\n=== SHAP DeepExplainer (may take 3-5 min) ===")
    explainer = shap.DeepExplainer(wrapped, Xbg)
    Xt = torch.from_numpy(Xsub)
    sv = explainer.shap_values(Xt, check_additivity=False)
    if isinstance(sv, list): sv = sv[0]
    sv = np.asarray(sv).reshape(len(Xsub), d_in)
    log(f"shap shape {sv.shape}")

    log("\n=== POPULATION ATTRIBUTION ===")
    a_shap = np.abs(sv[ysub == 1]).mean(axis=0)
    b_shap = np.abs(sv[ysub == 0]).mean(axis=0)
    sep = a_shap - b_shap
    order = np.argsort(sep)[::-1]
    pop = [{"feature": cols[i], "mean_abs_shap_attack": float(a_shap[i]),
            "mean_abs_shap_benign": float(b_shap[i]), "separation": float(sep[i])}
           for i in order]
    for r in pop[:15]:
        log(f"  {r['feature']:35s} atk={r['mean_abs_shap_attack']:.4f} ben={r['mean_abs_shap_benign']:.4f} Δ={r['separation']:+.4f}")

    log("\n=== PER-SAMPLE ===")
    with torch.no_grad():
        mse = ((ae(Xt) - Xt) ** 2).mean(dim=1).numpy()
    a_scores = mse[ysub == 1]; b_scores = mse[ysub == 0]
    ta = np.argsort(a_scores)[::-1][:10]; tb = np.argsort(b_scores)[::-1][:10]

    def explain(sel, mask):
        out = []
        for k in sel:
            gi = np.flatnonzero(mask)[k]
            vec = sv[gi]
            top = np.argsort(np.abs(vec))[::-1][:10]
            out.append({"mse": float(mse[gi]),
                        "sample_global_idx": int(sidx[gi]),
                        "top_features": [{"feature": cols[j], "shap": float(vec[j]),
                                          "value_std": float(Xsub[gi, j])} for j in top]})
        return out

    per = {"attack_top10": explain(ta, ysub == 1),
           "benign_top10": explain(tb, ysub == 0)}

    pd.DataFrame(sv, columns=cols).to_parquet(RUN / "shap_values.parquet", index=False)
    pd.DataFrame({"binary_label": ysub, "mse": mse, "sample_global_idx": sidx}).to_parquet(
        RUN / "scores.parquet", index=False)
    pd.DataFrame(pop).to_csv(RUN / "population_attribution.csv", index=False)
    with open(RUN / "per_sample_explanations.json", "w") as f:
        json.dump(per, f, indent=2)

    summary = {"created_utc": datetime.now(timezone.utc).isoformat(),
               "ae_run": AE_RUN.name, "n_samples": int(len(Xsub)),
               "n_attack": 200, "n_benign": 200, "n_features": int(d_in),
               "population_top15": pop[:15], "per_sample": per}
    with open(RUN / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log(f"\nDONE: {RUN}")


if __name__ == "__main__":
    main()
