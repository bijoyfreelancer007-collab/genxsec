"""Figures 1-4 of the revised manuscript, drawn from the verified numbers in runs/ (exp1, exp1b, exp4, exp6, exp9, exp3a)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GRAY = "#2F5597", "#C55A11", "#7F7F7F"
cfg = ["A\nmedian\ndefault", "B\nnative\ndefault", "C\nnative\nregularised", "D\nmedian+SMOTE\ndefault", "E\nmedian+SMOTE\nregularised"]
withp = [0.567, 0.607, 0.516, 0.660, 0.503]; nop = [0.734, 0.713, 0.838, 0.822, 0.775]; x = np.arange(5); w = 0.36
fig, ax = plt.subplots(figsize=(6.3, 3.0))
ax.bar(x - w/2, withp, w, color=GRAY, label="With Destination Port (77 features)"); ax.bar(x + w/2, nop, w, color=BLUE, label="Without Destination Port (76 features)")
ax.errorbar([3 - w/2], [0.620], yerr=[[0.085], [0.040]], fmt="o", color="black", ms=3, capsize=3)
ax.errorbar([2 + w/2], [0.815], yerr=[[0.090], [0.038]], fmt="o", color="black", ms=3, capsize=3, label="Five-seed mean and range")
ax.axhline(0.5, color="black", lw=0.6, ls=":"); ax.set_xticks(x); ax.set_xticklabels(cfg, fontsize=7.5); ax.set_ylim(0.45, 0.9)
ax.set_ylabel("Validation ROC-AUC (Wednesday)"); ax.legend(fontsize=7, frameon=False, loc="upper left"); fig.tight_layout(); fig.savefig("papers/figures/fig1.png", dpi=300); plt.close(fig)
det = ["Autoencoder", "One-Class SVM", "Isolation Forest", "XGBoost+SMOTE"]; f1v = [0.774, 0.481, 0.304, 0.070]; fpr = [12.3, 7.2, 7.5, 4.1]
f15 = [0.451, 0.445, 0.103, 0.091]; auc = [0.923, 0.761, 0.840, 0.699]; x = np.arange(4); w = 0.26
fig, ax = plt.subplots(figsize=(6.3, 3.0)); b1 = ax.bar(x - w, f1v, w, color=BLUE, label="F1 at validation threshold (frozen)")
ax.bar(x, f15, w, color=ORANGE, label="F1 at 5% test FPR (retrospective)"); ax.bar(x + w, auc, w, color=GRAY, label="Test ROC-AUC")
for i, r in enumerate(b1): ax.text(r.get_x() + r.get_width()/2, r.get_height() + 0.015, f"FPR\n{fpr[i]}%", ha="center", fontsize=6.5)
ax.set_xticks(x); ax.set_xticklabels(det); ax.set_ylim(0, 1.05); ax.set_ylabel("Score on test (Thu-Fri)"); ax.legend(fontsize=7, frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig("papers/figures/fig2.png", dpi=300); plt.close(fig)
fams = ["PortScan (90,255)", "DDoS (128,013)", "Bot (1,953)", "Web Brute Force (1,470)", "Web XSS (652)", "Infiltration (36)", "Web SQL Injection (21)"]
cols = ["Autoencoder", "XGBoost\n+SMOTE", "Isolation\nForest", "One-Class\nSVM"]
M = np.array([[0.999, 0.032, 0.005, 0.027], [0.857, 0.033, 0.384, 0.667], [0.283, 0.001, 0.273, 0.023], [0.049, 0.956, 0.049, 0.049],
              [0.029, 0.975, 0.025, 0.026], [0.917, 0.028, 0.861, 0.833], [0.286, 0.333, 0.0, 0.0]])
fig, ax = plt.subplots(figsize=(6.0, 3.4)); im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(7):
    for j in range(4): ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=7.5, color="white" if M[i, j] > 0.6 else "black")
ax.set_xticks(range(4)); ax.set_xticklabels(cols, fontsize=8); ax.set_yticks(range(7)); ax.set_yticklabels(fams, fontsize=8); ax.xaxis.tick_top(); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("Recall", fontsize=8); fig.tight_layout(); fig.savefig("papers/figures/fig3.png", dpi=300); plt.close(fig)
feat = ["Max Packet Length", "Min Packet Length", "Bwd Packet Length Std", "Fwd IAT Std", "Packet Length Mean", "Packet Length Std",
        "Fwd Packet Length Min", "Flow Duration", "Fwd Packet Length Std", "Bwd IAT Total", "FIN Flag Count (rank 14)"]
att = [0.826, 0.812, 0.498, 0.374, 0.491, 0.310, 0.418, 0.283, 0.216, 0.233, 0.088]; ben = [0.332, 0.396, 0.109, 0.112, 0.235, 0.141, 0.266, 0.134, 0.083, 0.104, 0.006]
y = np.arange(len(feat))[::-1]; h = 0.38; fig, ax = plt.subplots(figsize=(6.3, 3.5))
ax.barh(y + h/2, att, h, color=ORANGE, label="Attack flows"); ax.barh(y - h/2, ben, h, color=BLUE, label="Benign flows")
ax.set_yticks(y); ax.set_yticklabels(feat, fontsize=8); ax.set_xlabel("Mean |SHAP| of reconstruction-error score (validation, n = 400)")
ax.legend(fontsize=7.5, frameon=False, loc="lower right"); fig.tight_layout(); fig.savefig("papers/figures/fig4.png", dpi=300); plt.close(fig)
print("figures written to papers/figures/")
