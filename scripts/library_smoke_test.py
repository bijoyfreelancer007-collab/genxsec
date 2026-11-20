import json, importlib.metadata as md
from pathlib import Path
import numpy as np

out = Path("/home/bijoy/research/genxsec/reports")
result = {"test_type": "environment_smoke_test_only"}

for package in [
    "numpy", "pandas", "scipy", "scikit-learn", "torch",
    "xgboost", "shap", "imbalanced-learn", "matplotlib",
    "scapy", "dpkt", "pyarrow"
]:
    try:
        result[package] = md.version(package)
    except Exception as e:
        result[package] = f"UNAVAILABLE: {e}"

# PyTorch CPU autograd + tiny VAE smoke test
try:
    import torch
    from torch import nn
    import torch.nn.functional as F

    torch.set_num_threads(3)
    torch.manual_seed(2026)

    class TinyVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Linear(16, 32)
            self.mu = nn.Linear(32, 4)
            self.lv = nn.Linear(32, 4)
            self.dec = nn.Sequential(
                nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 16)
            )

        def forward(self, x):
            h = torch.relu(self.enc(x))
            mu, lv = self.mu(h), self.lv(h)
            z = mu + torch.randn_like(lv) * torch.exp(0.5 * lv)
            return self.dec(z), mu, lv

    x = torch.randn(256, 16)
    model = TinyVAE()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    losses = []

    for _ in range(5):
        optimizer.zero_grad()
        reconstruction, mu, lv = model(x)
        loss = F.mse_loss(reconstruction, x) - 0.5 * torch.mean(
            1 + lv - mu.pow(2) - lv.exp()
        )
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    assert all(np.isfinite(losses))
    result["pytorch_cpu_vae_smoke"] = "PASS"
    result["pytorch_device"] = "cpu"
    result["tiny_vae_loss"] = losses

except Exception as e:
    result["pytorch_cpu_vae_smoke"] = f"FAILED: {e}"

# XGBoost + SHAP smoke test
try:
    from xgboost import XGBClassifier
    import shap

    rng = np.random.default_rng(2026)
    X = rng.normal(size=(256, 8)).astype("float32")
    y = ((X[:, 0] + 0.5*X[:, 1]) > 0).astype("int32")

    model = XGBClassifier(
        n_estimators=12,
        max_depth=3,
        learning_rate=0.15,
        n_jobs=2,
        tree_method="hist",
        eval_metric="logloss",
        verbosity=0
    )
    model.fit(X, y)

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X[:8])

    result["xgboost_smoke"] = "PASS"
    result["shap_smoke"] = "PASS"
    result["shap_output_shape"] = list(np.asarray(values).shape)

except Exception as e:
    result["xgboost_shap_smoke"] = f"FAILED: {e}"

(out / "library_smoke_test.json").write_text(
    json.dumps(result, indent=2), encoding="utf-8"
)
print(json.dumps(result, indent=2), flush=True)
