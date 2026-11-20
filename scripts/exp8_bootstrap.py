"""exp8 — bootstrap CIs from ARCHIVED test scores (exp4, exp6, exp7). No model is trained or re-scored."""
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R = Path.home() / "research/genxsec/runs"
def last(p): return sorted(R.glob(p))[-1]
e4, e6, e7 = last("exp4_test_*"), last("exp6_baselines_*"), last("exp7_second_look_*")
d4, d6, d7 = (pd.read_parquet(e / "test_scores.parquet") for e in (e4, e6, e7))
s4, s6, s7 = (json.load(open(e / "summary.json")) for e in (e4, e6, e7))
y = d4.binary_label.to_numpy().astype(int); fam = d4.family.astype(str).to_numpy()
for d in (d6, d7):
    assert (d.binary_label.to_numpy().astype(int) == y).all() and (d.family.astype(str).to_numpy() == fam).all()
S = {"ae": (d4.s_ae.to_numpy(), s4["ae_threshold_from_val"]),
     "xgb_smote": (d4.s_xgb.to_numpy(), s4["xgb_threshold_from_val"]),
     "iforest": (d6.s_iforest.to_numpy(), s6["results"]["iforest"]["val"]["threshold"]),
     "ocsvm": (d6.s_ocsvm.to_numpy(), s6["results"]["ocsvm"]["val"]["threshold"]),
     "ae_noport": (d7.s_ae_noport.to_numpy(), s7["validation"]["ae_noport"]["threshold"]),
     "xgb_C_noport": (d7.s_xgb_C_noport.to_numpy(), s7["validation"]["xgb_C_noport"]["threshold"])}
def f1_at(y, s, t):
    p = s >= t; tp = (p & (y == 1)).sum(); fp = (p & (y == 0)).sum(); fn = (~p & (y == 1)).sum()
    return float(2 * tp / max(2 * tp + fp + fn, 1))
def tau5(y, s):
    b = np.sort(s[y == 0]); return b[min(int(len(b) * 0.95), len(b) - 1)]
def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den; return [float(c - h), float(c + h)]
PAIRS = [("ae", "ocsvm"), ("ae", "xgb_smote"), ("ae_noport", "xgb_C_noport"), ("ae", "ae_noport")]
point = {k: {"auc": float(roc_auc_score(y, s)), "f1_val": f1_at(y, s, t), "f1_test5": f1_at(y, s, tau5(y, s))}
         for k, (s, t) in S.items()}
B = 200; rng = np.random.default_rng(2026); n = len(y)
boot = {k: {m: [] for m in ("auc", "f1_val", "f1_test5")} for k in S}
dif = {f"{a}-{b}": {"auc": [], "f1_test5": []} for a, b in PAIRS}
for b in range(B):
    i = rng.integers(0, n, n); yb = y[i]; cur = {}
    for k, (s, t) in S.items():
        sb = s[i]; cur[k] = {"auc": roc_auc_score(yb, sb), "f1_val": f1_at(yb, sb, t), "f1_test5": f1_at(yb, sb, tau5(yb, sb))}
        for m in cur[k]: boot[k][m].append(cur[k][m])
    for a, c in PAIRS:
        for m in ("auc", "f1_test5"): dif[f"{a}-{c}"][m].append(cur[a][m] - cur[c][m])
    if b % 20 == 0: print(f"bootstrap {b}/{B}", flush=True)
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
out = {"created_utc": datetime.now(timezone.utc).isoformat(), "B": B, "seed": 2026,
       "sources": [e4.name, e6.name, e7.name],
       "note": "Percentile bootstrap over test flows from archived scores; f1_val uses each model's validation threshold; f1_test5 re-sets the threshold at 5% FPR within each resample (retrospective).",
       "metrics": {k: {m: {"point": point[k][m], "ci95": ci(boot[k][m])} for m in point[k]} for k in S},
       "paired_differences": {p: {m: {"point": point[p.split('-')[0]][m] - point[p.split('-')[1]][m], "ci95": ci(v)}
                                  for m, v in d.items()} for p, d in dif.items()},
       "family_recall_val_threshold_wilson": {}}
for k, (s, t) in S.items():
    out["family_recall_val_threshold_wilson"][k] = {}
    for f in sorted(set(fam)):
        if f == "BENIGN": continue
        m = fam == f; kk = int((s[m] >= t).sum()); nn_ = int(m.sum())
        out["family_recall_val_threshold_wilson"][k][f] = {"k": kk, "n": nn_, "recall": kk / nn_, "ci95": wilson(kk, nn_)}
RUN = R / f"exp8_bootstrap_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"; RUN.mkdir(parents=True, exist_ok=False)
(RUN / "summary.json").write_text(json.dumps(out, indent=2))
for k, v in out["metrics"].items():
    print(k, *[f"{m}={v[m]['point']:.4f}[{v[m]['ci95'][0]:.4f},{v[m]['ci95'][1]:.4f}]" for m in v])
for p, v in out["paired_differences"].items():
    print("DIFF", p, *[f"{m}={v[m]['point']:+.4f}[{v[m]['ci95'][0]:+.4f},{v[m]['ci95'][1]:+.4f}]" for m in v])
print("DONE", RUN / "summary.json")
