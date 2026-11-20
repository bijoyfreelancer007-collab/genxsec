# GenXSec: leakage-audited cross-day, cross-family evaluation of intrusion detectors (CIC-IDS-2017)

Code and saved outputs for the manuscript submitted to *Computer Networks*, special issue VSI: GenXSec.

- Data: CIC-IDS-2017 CSV files from the Canadian Institute for Cybersecurity (not redistributed here).
- Order: `dataset_preflight.py` → `split_leakage_audit.py` → `materialize_clean_splits.py` → `xgb_smote_cross_day.py` (exp1) → `exp2_ae_benign.py` → `exp2b_*` → `exp3a_shap_ae.py` → `exp4_test_evaluation.py` (frozen test, run once) → `exp5_*`, `exp5b_*`, `exp6_baselines.py` (post-hoc) → `exp2c_ae_no_port.py`, `xgb_smote_no_port.py` (validation) → `exp7_second_look.py` (declared second test look) → `exp8_bootstrap.py` → `exp9_seeds.py`.
- Saved outputs: `runs/` (summaries, per-flow scores) and `reports/`. Files larger than 50 MB are omitted (see `.gitignore`).
- Environment: `reports/requirements-freeze.txt`; seed 2026.
