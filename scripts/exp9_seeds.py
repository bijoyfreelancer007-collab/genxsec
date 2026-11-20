"""exp9 — seed variance on VALIDATION only (test not loaded). Seeds 2026-2030.
AE (77 features, exp2b protocol); XGB D (median + SMOTE 1:5, default, with port); XGB C (native NaN, regularised, no port)."""
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, torch, torch.nn as nn, xgboost as xgb
from torch.utils.data import TensorDataset, DataLoader
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
ROOT = Path.home() / "research/genxsec"; DATA = ROOT / "data/clean_cross_day"
META = {"label_raw","label","binary_label","source_file","source_row","fingerprint"}; PORT = "Destination Port"
SEEDS = [2026, 2027, 2028, 2029, 2030]; torch.set_num_threads(8)
def load(name):
    path = DATA / f"{name}_unique.parquet"
    feats = [n for n in pq.ParquetFile(path).schema_arrow.names if n not in META]
    t = pq.read_table(path, columns=feats + ["binary_label"])
    return t.select(feats).to_pandas().to_numpy(dtype=np.float32, copy=True), t.column("binary_label").to_numpy(zero_copy_only=False).astype(np.int32), feats
def nanify(X): Xn = X.copy(); Xn[~np.isfinite(Xn)] = np.nan; return Xn
def f1_5(y, s):
    b = np.sort(s[y == 0]); t = b[min(int(len(b) * 0.95), len(b) - 1)]; p = s >= t
    tp = (p & (y == 1)).sum(); fp = (p & (y == 0)).sum(); fn = (~p & (y == 1)).sum()
    return float(2 * tp / (2 * tp + fp + fn)), float(tp / (tp + fn))
class AE(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.enc = nn.Sequential(nn.Linear(d,64), nn.LeakyReLU(0.2), nn.Linear(64,32), nn.LeakyReLU(0.2), nn.Linear(32,16), nn.LeakyReLU(0.2))
        s.dec = nn.Sequential(nn.Linear(16,32), nn.LeakyReLU(0.2), nn.Linear(32,64), nn.LeakyReLU(0.2), nn.Linear(64,d))
    def forward(s, x): return s.dec(s.enc(x))
def ae_val(Xtr, ytr, Xva, seed):
    np.random.seed(seed); torch.manual_seed(seed)
    Xben = Xtr[ytr == 0]; idx = np.random.RandomState(seed).permutation(len(Xben)); nf = int(0.9 * len(Xben))
    Xfit, Xes = Xben[idx[:nf]], Xben[idx[nf:]]
    med = np.nanmedian(Xfit, axis=0); med = np.where(np.isfinite(med), med, 0.0)
    def prep(X):
        Xc = X.copy(); bad = ~np.isfinite(Xc)
        for j in range(Xc.shape[1]):
            if bad[:, j].any(): Xc[bad[:, j], j] = med[j]
        return np.sign(Xc) * np.log1p(np.abs(Xc))
    sc = StandardScaler(); P = lambda X, fit=False: np.clip(sc.fit_transform(prep(X)) if fit else sc.transform(prep(X)), -10, 10).astype(np.float32)
    Xf, Xe, Xv = P(Xfit, True), P(Xes), P(Xva)
    m = AE(Xf.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5); L = nn.MSELoss()
    dl = DataLoader(TensorDataset(torch.from_numpy(Xf)), batch_size=1024, shuffle=True, drop_last=True)
    edl = DataLoader(TensorDataset(torch.from_numpy(Xe)), batch_size=4096)
    best, st, bad = float("inf"), None, 0
    for ep in range(40):
        m.train()
        for (x,) in dl: opt.zero_grad(); l = L(m(x), x); l.backward(); opt.step()
        m.eval()
        with torch.no_grad(): es = sum(L(m(x), x).item() * len(x) for (x,) in edl) / len(Xe)
        if es < best - 1e-6: best, st, bad = es, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 8: break
    m.load_state_dict(st); m.eval(); Xt = torch.from_numpy(Xv)
    with torch.no_grad(): return np.concatenate([((m(Xt[i:i+8192]) - Xt[i:i+8192]) ** 2).mean(1).numpy() for i in range(0, len(Xt), 8192)])
def xgb_model(params, seed):
    base = dict(subsample=0.8, colsample_bytree=0.8, eval_metric="aucpr", tree_method="hist", random_state=seed, n_jobs=8)
    if params == "default": return xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, **base)
    return xgb.XGBClassifier(n_estimators=300, max_depth=7, learning_rate=0.08, min_child_weight=5, reg_lambda=5.0, **base)
Xtr, ytr, cols = load("train"); Xva, yva, _ = load("validation"); print("loaded", Xtr.shape, Xva.shape, flush=True)
kp = [i for i, c in enumerate(cols) if c != PORT]
med = np.nanmedian(nanify(Xtr), axis=0)
Xtr_i = np.where(np.isnan(nanify(Xtr)), med, nanify(Xtr)).astype(np.float32); Xva_i = np.where(np.isnan(nanify(Xva)), med, nanify(Xva)).astype(np.float32)
res = {"ae_full": [], "xgb_D_port": [], "xgb_C_noport": []}
for sd in SEEDS:
    s = ae_val(Xtr, ytr, Xva, sd); f, r = f1_5(yva, s); res["ae_full"].append({"seed": sd, "auc": float(roc_auc_score(yva, s)), "f1": f, "recall": r})
    pos = int(ytr.sum()); neg = len(ytr) - pos
    Xr, yr = SMOTE(random_state=sd, sampling_strategy={1: neg // 5}, k_neighbors=5).fit_resample(Xtr_i, ytr)
    p = xgb_model("default", sd).fit(Xr, yr).predict_proba(Xva_i)[:, 1]; f, r = f1_5(yva, p)
    res["xgb_D_port"].append({"seed": sd, "auc": float(roc_auc_score(yva, p)), "f1": f, "recall": r})
    p = xgb_model("tuned", sd).fit(nanify(Xtr[:, kp]), ytr).predict_proba(nanify(Xva[:, kp]))[:, 1]; f, r = f1_5(yva, p)
    res["xgb_C_noport"].append({"seed": sd, "auc": float(roc_auc_score(yva, p)), "f1": f, "recall": r})
    print(sd, {k: round(v[-1]["auc"], 4) for k, v in res.items()}, flush=True)
summ = {k: {m: {"mean": float(np.mean([x[m] for x in v])), "sd": float(np.std([x[m] for x in v], ddof=1)),
                "min": float(min(x[m] for x in v)), "max": float(max(x[m] for x in v))} for m in ("auc", "f1", "recall")} for k, v in res.items()}
RUN = ROOT / "runs" / f"exp9_seeds_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"; RUN.mkdir(parents=True, exist_ok=False)
(RUN / "summary.json").write_text(json.dumps({"created_utc": datetime.now(timezone.utc).isoformat(), "seeds": SEEDS, "runs": res, "summary": summ,
    "note": "Validation only; test partition NOT loaded."}, indent=2))
for k, v in summ.items(): print(k, *[f"{m}={v[m]['mean']:.4f}±{v[m]['sd']:.4f} [{v[m]['min']:.4f},{v[m]['max']:.4f}]" for m in v])
print("DONE", RUN)
