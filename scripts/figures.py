"""Generate Figures 1-4 from exp3a, exp2a, exp5b artifacts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.home() / "research/genxsec"
FIG = ROOT / "papers" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
})

EXP3A = sorted((ROOT / "runs").glob("exp3a_shap_ae_*"))[-1]
EXP2A = sorted((ROOT / "runs").glob("exp2_ae_benign_*"))[-1]
EXP5B = sorted((ROOT / "runs").glob("exp5b_matched_*"))[-1]


# ============ Figure 1: SHAP top-15 ============
print("Fig 1: SHAP top-15")
df = pd.read_csv(EXP3A / "population_attribution.csv").head(15)
df = df.iloc[::-1]
fig, ax = plt.subplots(figsize=(7, 5))
y = np.arange(len(df))
ax.barh(y - 0.2, df["mean_abs_shap_attack"], height=0.4, label="Attack", color="#c0392b")
ax.barh(y + 0.2, df["mean_abs_shap_benign"], height=0.4, label="Benign", color="#2980b9")
ax.set_yticks(y)
ax.set_yticklabels(df["feature"], fontsize=8)
ax.set_xlabel("mean |SHAP|")
ax.set_title("Fig 1: SHAP attribution (top-15) — attack vs benign")
ax.legend(loc="lower right")
ax.grid(True, axis="x", alpha=0.3)
plt.savefig(FIG / "fig1_shap_top15.png")
plt.close()


# ============ Figure 2: AE training curves ============
print("Fig 2: AE training curves")
s = json.load(open(EXP2A / "summary.json"))
hist = s["training_history"]
ep = [h["epoch"] for h in hist]
fit = [h["train_loss"] for h in hist]
es = [h["es_loss"] for h in hist]

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(ep, fit, label="train (fit)", color="#2980b9", lw=2)
ax.plot(ep, es, label="early-stop (holdout)", color="#c0392b", lw=2, ls="--")
best_ep = min(hist, key=lambda h: h["es_loss"])["epoch"]
best_loss = min(h["es_loss"] for h in hist)
ax.scatter([best_ep], [best_loss], color="black", zorder=5, s=60, marker="*")
ax.annotate(f"best ep={best_ep}\nloss={best_loss:.5f}",
            xy=(best_ep, best_loss), xytext=(best_ep+3, best_loss*1.3),
            arrowprops=dict(arrowstyle="->", color="black"))
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE loss")
ax.set_title("Fig 2: BENIGN-only AE training")
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_yscale("log")
plt.savefig(FIG / "fig2_ae_training_curves.png")
plt.close()


# ============ Figure 3: Family recall heatmap (Table 7) ============
print("Fig 3: Family recall heatmap")
fam = pd.read_csv(EXP5B / "family_recall_matched_fpr.csv", index_col=0)
# reorder columns
col_order = ["ae", "and", "or", "xgb"]
fam = fam[[c for c in col_order if c in fam.columns]]

fig, ax = plt.subplots(figsize=(7, 4))
im = ax.imshow(fam.values, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
ax.set_xticks(range(len(fam.columns)))
ax.set_xticklabels(["AE", "AND", "OR", "XGB"], fontsize=10)
ax.set_yticks(range(len(fam.index)))
ax.set_yticklabels(fam.index, fontsize=9)
for i in range(len(fam.index)):
    for j in range(len(fam.columns)):
        val = fam.values[i, j]
        color = "white" if val > 0.5 else "black"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                color=color, fontsize=9, fontweight="bold")
ax.set_title("Fig 3: Family recall @ matched 5% test FPR")
plt.colorbar(im, ax=ax, label="recall")
plt.savefig(FIG / "fig3_family_recall_heatmap.png")
plt.close()


# ============ Figure 4: Overall F1 comparison bar ============
print("Fig 4: Overall F1 comparison")
exp4 = json.load(open(sorted((ROOT / "runs").glob("exp4_test_*"))[-1] / "summary.json"))
r = exp4["results"]

models = ["AE\n(ours)", "XGB\n+SMOTE"]
val_f1 = [r["ae"]["at_val_threshold"]["f1"], r["xgb"]["at_val_threshold"]["f1"]]
test_f1 = [r["ae"]["at_test_5pct_fpr"]["f1"], r["xgb"]["at_test_5pct_fpr"]["f1"]]

fig, ax = plt.subplots(figsize=(6, 4))
x = np.arange(len(models))
w = 0.35
b1 = ax.bar(x - w/2, val_f1, w, label="val (Wed)", color="#2980b9")
b2 = ax.bar(x + w/2, test_f1, w, label="test 5%FPR (Thu/Fri)", color="#c0392b")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, h+0.01, f"{h:.3f}",
                ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylabel("F1 score")
ax.set_title("Fig 4: Overall F1 — honest cross-family evaluation")
ax.legend()
ax.grid(True, axis="y", alpha=0.3)
ax.set_ylim(0, 1.0)
plt.savefig(FIG / "fig4_overall_f1.png")
plt.close()

print(f"\nAll figures saved to: {FIG}")
print(f"Files: {sorted(p.name for p in FIG.glob('*.png'))}")
