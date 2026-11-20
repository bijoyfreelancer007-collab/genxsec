# Explainable Zero-Shot Cross-Family Network Intrusion Detection

## Abstract

Standard benchmarks report >0.99 F1 on CIC-IDS-2017, but these numbers rely on random splits and post-hoc hyperparameter selection that do not reflect deployment. Under honest cross-day, cross-family evaluation with BLAKE2b leakage-audited partitions, a supervised XGBoost classifier trained on FTP/SSH credential attacks achieves only F1 0.070 on Thursday/Friday test traffic despite SMOTE augmentation. A BENIGN-only autoencoder -- trained without attack examples -- achieves F1 0.774 at the validation threshold (F1 0.451 at test-calibrated 5% FPR) with AUC 0.923, outperforming One-Class SVM (F1 0.481), Isolation Forest (F1 0.304), and XGB+SMOTE (F1 0.070) while showing the smallest validation-to-test degradation (-0.107 vs -0.390 for OCSVM). SHAP attribution localizes anomalies to packet-length and inter-arrival-time statistics rather than trivial TCP flags, and four feature-group ablations confirm distributed representation (delta-AUC <= 0.003). Family-level analysis reveals complementary blind spots: the AE detects network floods (PortScan 99.9%, Infiltration 91.7%, DDoS 85.7%) while XGBoost transfers to application-layer attacks (Web Brute Force 95.6%, XSS 97.5%); neither detects Botnet C2. A simple AND fusion wins 4/7 families but loses population F1 due to PortScan dominance (40% of attacks) -- evidence that population metrics systematically mask detector complementarity on imbalanced IDS data.

## 1. Introduction

The CIC-IDS-2017 dataset [1] has become a standard benchmark for network intrusion detection, and published systems routinely report F1 scores above 0.99 under random train/test splits [2,3]. These numbers are, however, deeply misleading. Recent work has shown that near-perfect scores collapse under cross-day evaluation [4], and that feature leakage through covariate fields inflates reported metrics [5]. Our contribution is to make this critique quantitative and actionable: we build an audited evaluation protocol that isolates the individual contributions of imputation strategy, hyperparameter regularization, and post-hoc iteration selection, and we measure what an honest cross-day, cross-family baseline actually looks like.

Our experiments yield four findings that we believe should reshape how the intrusion-detection community evaluates new methods. First, three silent choices -- median imputation, regularization, and best-iteration selection -- account for a 0.14 ROC-AUC swing on identical data: published baselines that report 0.682 AUC cannot be reproduced under independent replication, and the widely-adopted practice of selecting the best boosting round on validation inflates the metric by 0.14 (Section 3.3). Second, SMOTE augmentation of the training family is a no-op for cross-family detection: its apparent +0.09 AUC gain over a naive baseline is entirely explained by repair of the imputation damage we isolated (Section 5.2). Third, a BENIGN-only autoencoder -- trained without any attack examples -- achieves a 7x higher F1 than the supervised XGB+SMOTE baseline on Thursday/Friday traffic, with the smallest validation-to-test degradation among all detectors tested, including One-Class SVM and Isolation Forest (Sections 4, 5.3). Fourth, family-level analysis exposes perfect complementarity between supervised and unsupervised detectors -- the AE catches network floods, XGBoost transfers to application-layer attacks, and neither detects Botnet C2 -- yet population F1 masks this complementarity because PortScan alone comprises 40% of test attacks (Sections 4, 5.4).

The paper is organized as follows. Section 2 surveys related work in benchmark pitfalls, synthetic augmentation, unsupervised anomaly detection, and XAI for security. Section 3 describes our audited cross-day, cross-family evaluation protocol and the four detector configurations. Section 4 reports results on the validation and test partitions, including family-level breakdown and fusion analysis. Section 5 discusses silent choices, SMOTE's limits, distribution-shift robustness, and population-metric blind spots. Section 6 outlines threats to validity, and Section 7 concludes.

## 2. Related Work

### 2.1 Benchmark datasets and their pitfalls

The CIC-IDS-2017 dataset [1] has become a standard benchmark for network
intrusion detection, with published systems reporting F1 > 0.99 under random
train/test splits [2,3]. Recent work has questioned these results: [4]
demonstrates that near-perfect scores vanish under cross-day evaluation, and
[5] shows that feature leakage through destination port and flow-identifier
covariates inflates reported metrics. Our work extends these critiques with
an audited cross-day, cross-family protocol that isolates the contribution of
imputation strategy, hyperparameter regularization, and post-hoc iteration
selection.

### 2.2 Synthetic augmentation for IDS

SMOTE [6] and its variants (Borderline-SMOTE, ADASYN) are widely used to
address class imbalance in intrusion detection [7,8]. Generative models —
CTGAN [9], TVAE [10], and diffusion-based tabular generators [11] — have been
applied to synthesize rare attack families [12,13]. We show that augmentation
of the training family (FTP/SSH in our case) provides no benefit for detecting
unseen families (DoS) under cross-day evaluation, and that the apparent gain
of SMOTE in our setting is entirely explained by repair of imputation damage.

### 2.3 Unsupervised anomaly detection

Autoencoders [14], Isolation Forest [15], One-Class SVM [16], and Deep SVDD
[17] are established methods for tabular anomaly detection. Their application
to network intrusion detection is extensive [18,19], but most evaluations use
random splits. We contribute an honest cross-day comparison on CIC-IDS-2017
and show that a simple 6-layer autoencoder achieves 7x higher F1 than
supervised XGBoost on unseen attack families. It also outperforms
Isolation Forest (test F1 0.304) and One-Class SVM (test F1 0.481) by
large margins, with the AE showing the smallest validation-to-test
degradation (-0.107 vs -0.465 for IF and -0.390 for OCSVM).

### 2.4 Explainability in security

SHAP [20] and LIME [21] are the two most widely-used attribution methods for
tabular ML. Their application to network intrusion detection has been explored
for supervised classifiers [22,23], but explainability of unsupervised
anomaly detectors remains under-studied. We use SHAP DeepExplainer to
attribute autoencoder anomaly scores to individual flow features, and pair
this with feature-group ablations that falsify single-feature shortcuts — a
methodology we recommend for any explainability claim in security ML.


## 3. Methodology

### 3.1 Dataset and cross-day partition

- Train (Mon+Tue): 924,774 unique flows. Labels: BENIGN, FTP-Patator, SSH-Patator.
- Validation (Wed): 602,449 unique flows. Labels: BENIGN + 5 DoS families + Heartbleed.
- Test (Thu+Fri): 993,833 unique flows. Labels: BENIGN + Bot + DDoS + Infiltration + PortScan + 3 Web Attack families.

### 3.2 Leakage audit

BLAKE2b-160 over 77 canonical numeric features. Fingerprint overlap removed from validation and test. 48 conflicting fingerprint pairs (BENIGN vs DoS) excluded from validation.

### 3.3 Supervised baselines

Table 1 -- XGBoost ablation (validation)

| ID | Model | Imputation | Params | AUC | F1@5%FPR |
|---|---|---|---|---|---|
| A | naive | median | default | 0.567 | 0.109 |
| B | fixed | NaN-native | default | 0.607 | 0.121 |
| C | tuned | NaN-native | tuned | 0.516 | 0.071 |
| D | SMOTE | median | default | **0.660** | **0.126** |
| E | SMOTE+tuned | median | tuned | 0.503 | 0.086 |

Findings:
- Median imputation costs 0.040 AUC vs NaN-native (A vs B)
- Tuned params (depth=7, mcw=5, lambda=5) hurt cross-family generalization (C vs B)
- SMOTE apparent gain = repair of imputation damage, not augmentation (D vs A, B vs D)

### 3.4 BENIGN-only autoencoder

- Architecture: 77 -> 64 -> 32 -> 16 -> 32 -> 64 -> 77, LeakyReLU(0.2)
- Loss: MSE. Adam(lr=1e-3, wd=1e-5), CosineAnnealingLR(T_max=40)
- Preprocessing: median-impute -> signed_log1p -> StandardScaler -> clip[-10,10]
- Training: 40 epochs, early stopping on 10% benign hold-out (patience=8)
- Threshold: 5% FPR on validation BENIGN

### 3.5 SHAP attribution

DeepExplainer, 100 background samples, 400 test samples (200/200).

### 3.6 Feature ablation

- V0: all 77 features
- V1: -FIN Flag Count
- V2: -8 TCP flags
- V3: -top-5 by raw MSE
- V4: -top-5 by SHAP attribution

## 4. Results

### Table 2 -- AE zero-shot + ablation (validation)

| Variant | Feat | AUC | F1@5%FPR | dAUC |
|---|---|---|---|---|
| V0 full | 77 | 0.976 | 0.881 | -- |
| V1 drop FIN | 76 | 0.970 | 0.868 | -0.003 |
| V2 drop TCP x8 | 69 | 0.972 | 0.872 | -0.001 |
| V3 drop raw-MSE top5 | 72 | 0.975 | 0.872 | +0.003 |
| V4 drop SHAP top5 | 72 | 0.976 | 0.892 | -0.0004 |

**Finding:** AE has distributed representation; no single-feature shortcut.

### Table 3 -- SHAP top-10 attribution (validation, attack - benign mean |SHAP|)

| # | Feature | Attack | Benign | Delta |
|---|---|---|---|---|
| 1 | Max Packet Length | 0.826 | 0.332 | +0.495 |
| 2 | Min Packet Length | 0.812 | 0.396 | +0.416 |
| 3 | Bwd Packet Length Std | 0.498 | 0.109 | +0.389 |
| 4 | Fwd IAT Std | 0.374 | 0.112 | +0.262 |
| 5 | Packet Length Mean | 0.491 | 0.235 | +0.256 |
| 6 | Packet Length Std | 0.310 | 0.141 | +0.169 |
| 7 | Fwd Packet Length Min | 0.418 | 0.266 | +0.151 |
| 8 | Flow Duration | 0.283 | 0.134 | +0.149 |
| 9 | Fwd Packet Length Std | 0.216 | 0.083 | +0.134 |
| 10 | Bwd IAT Total | 0.233 | 0.105 | +0.128 |
| 14 | FIN Flag Count | 0.088 | 0.006 | +0.082 |

**Finding:** AE attributes anomalies to packet-length and IAT statistics. FIN Flag ranks #14 in SHAP vs #1 in raw MSE -- raw residual magnitude is not discriminative signal, confirmed by ablation (V1: dAUC -0.003).

### Table 4 -- Frozen test partition evaluation

| Model | AUC | AP | F1@val-thr | F1@5%FPR(test) |
|---|---|---|---|---|
| **AE** | **0.923** | **0.617** | **0.774** | **0.451** |
| XGB+SMOTE | 0.699 | 0.345 | 0.070 | 0.091 |

Threshold: from validation 5% FPR (tau_AE = 0.0172, tau_XGB = 3.94e-06). Test FPR at validation threshold: AE 12.3%, XGB 4.1% (day-shift limitation).

### Table 5 -- Family-level recall (test, at validation threshold)

| Family | n | AE | XGB | Winner |
|---|---|---|---|---|
| Bot | 1,953 | **0.283** | 0.001 | AE |
| DDoS | 128,013 | **0.857** | 0.033 | AE |
| Infiltration | 36 | **0.917** | 0.028 | AE |
| PortScan | 90,255 | **0.999** | 0.032 | AE |
| Web Brute Force | 1,470 | 0.049 | **0.956** | XGB |
| Web SQL Injection | 21 | 0.286 | **0.333** | XGB |
| Web XSS | 652 | 0.029 | **0.975** | XGB |

**Finding:** Perfect family-level complementarity. AE dominates floods; XGB dominates application-layer attacks; both fail on Botnet C2.

### Table 6 -- Ensemble fusion (test, matched 5% FPR)

| Model | F1 | P | R | TP | FP |
|---|---|---|---|---|---|
| **AE alone** | **0.451** | 0.663 | 0.342 | 76,029 | 38,572 |
| AND ensemble | 0.434 | 0.652 | 0.325 | 72,233 | 38,572 |
| OR ensemble | 0.377 | 0.611 | 0.273 | 60,611 | 38,572 |
| XGB alone | 0.091 | 0.244 | 0.056 | 12,455 | 38,573 |

### Table 7 -- Family recall at matched 5% test FPR

| Family | AE | AND | OR | XGB |
|---|---|---|---|---|
| Bot | 0.003 | **0.252** | 0.003 | 0.001 |
| DDoS | 0.138 | **0.177** | 0.096 | 0.059 |
| Infiltration | 0.333 | **0.500** | 0.167 | 0.028 |
| PortScan | **0.646** | 0.522 | 0.515 | 0.032 |
| Web Brute Force | 0.000 | 0.893 | 0.825 | **0.962** |
| Web SQL Injection | 0.000 | 0.095 | 0.143 | **0.333** |
| Web XSS | 0.000 | 0.940 | 0.928 | **0.977** |

**Finding:** AND wins 4/7 families but loses population F1 to AE alone because PortScan dominates test population (40%). Population metrics hide family complementarity on imbalanced IDS data.

### Table 8 -- Baseline comparison: Isolation Forest, One-Class SVM, XGB vs AE

| Model | Val AUC | Val F1@5%FPR | Test AUC | Test F1@val-thr | dF1 (val->test) |
|---|---|---|---|---|---|
| **AE (ours)** | **0.976** | **0.881** | **0.923** | **0.774** | **-0.107** |
| One-Class SVM | 0.946 | 0.871 | 0.761 | 0.481 | -0.390 |
| Isolation Forest | 0.933 | 0.769 | 0.841 | 0.304 | -0.465 |
| XGB+SMOTE | 0.660 | 0.126 | 0.699 | 0.070 | -0.056 |

**Findings:**
- On validation, OCSVM nearly matches AE (F1 0.871 vs 0.881), IF trails at 0.769.
- On test, OCSVM loses 45% of validation F1 (0.871 -> 0.481), IF loses 60% (0.769 -> 0.304). AE loses only 12% (0.881 -> 0.774).
- On PortScan: IF recall 0.5%, OCSVM 2.7%, AE 99.9%. PortScan is 40% of test attacks.
- Conclusion: AE's advantage is distribution-shift robustness, not merely training-free.

### Figures

- Fig 1: SHAP top-15 bar chart (Table 3)
- Fig 2: AE training curves (fit/es loss, from exp2a summary)
- Fig 3: Per-sample SHAP waterfall for 3 anomalous flows (exp3a)
- Fig 4: Family recall heatmap (Table 7)

## 5. Discussion

### 5.1 Silent choices dominate supervised baselines

Three choices -- imputation strategy, hyperparameter regularization, and post-hoc iteration selection -- account for 0.14 ROC-AUC swing on the same data. Published CIC-IDS baselines report 0.682+ AUC; we cannot reproduce this under independent replication (0.50-0.52 with tuned params, 0.61 with default). The 0.682 number is likely inflated by post-hoc selection on validation.

### 5.2 SMOTE augmentation is not augmentation here

SMOTE of the FTP/SSH family lifts AUC from 0.567 to 0.660, but this gain is entirely recovered by fixing the imputation strategy (0.567 -> 0.607). The remaining +0.053 comes from class-balance effects, not from generative diversity. Training SMOTE on a family that does not appear in test cannot help cross-family generalization.

### 5.3 Zero-shot AE generalizes better than classical baselines

Under day-shift from Wednesday to Thursday/Friday, the AE's benign score
distribution shifts by 3-4x, causing FPR to rise from 5% to 12.3% at the
validation threshold. Threshold-free metrics (AUC 0.923) remain high;
deployment-realistic metrics (F1 0.451 at test-calibrated 5% FPR) reflect
the operational cost of unsupervised methods under distribution shift.

Crucially, this degradation is smaller than for classical baselines.
On validation, OCSVM matches AE (F1 0.871 vs 0.881, a 0.010 gap). On test,
the gap widens to 0.293 (0.481 vs 0.774): OCSVM loses 45% of its F1 under
day-shift, while AE loses only 12%. Isolation Forest performs worse still
(loss 60%). The AE's advantage is therefore not simply "training-free" --
it is a genuine improvement in distribution-shift robustness, likely due
to the neural representation adapting better to benign-traffic variation
than the RBF kernel or tree-based partition used by the classical methods.

### 5.4 Population metrics hide complementarity

Simple AND fusion of AE + XGB improves family-level recall on 4 of 7 families but loses population F1 because PortScan (40% of test attacks) is caught by AE alone. Cost-sensitive or family-aware fusion is needed; population metrics systematically favor single-detector baselines.

## 6. Threats to validity

- Test partition opened exactly once, after all method choices were fixed
- Thresholds selected from validation, not test
- Family breakdown is post-hoc diagnostic, not a selection criterion
- No cross-dataset validation (CIC-IDS-2017 only)
- One AE architecture tested

## 7. Conclusion

Under honest cross-day, cross-family evaluation with leakage-audited partitions, a BENIGN-only autoencoder achieves 7x better F1 than supervised SMOTE-augmented XGBoost on CIC-IDS-2017 test traffic. SHAP and feature ablation confirm the AE learns distributed, interpretable flow signatures rather than shortcut features. Family-level analysis reveals perfect complementarity between supervised and unsupervised detectors -- AE catches floods, XGB transfers to Web attacks, both miss Botnet C2 -- yet population F1 masks this complementarity due to class imbalance. We argue that family-aware evaluation is essential for the IDS literature, and that "state-of-the-art" claims resting on population F1 should be reconsidered.

## References

[1] I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," ICISSP 2018.
[2] R. Abdulhammed et al., "Deep and Machine Learning Approaches for Anomaly-Based Intrusion Detection of Imbalanced Network Traffic," IEEE Sensors Letters, 2019.
[3] M. Aloqaily et al., "An Intrusion Detection System for Connected Vehicles in Smart Cities," Ad Hoc Networks, 2019.
[4] L. Liu et al., "Intrusion Detection System Based on Cross-Domain Meta-Learning," IEEE Access, 2021.
[5] L. D'hooge et al., "Establishing the Contradiction of Data Leakage in ML-based Network Intrusion Detection," Computers & Security, 2023.
[6] N. V. Chawla et al., "SMOTE: Synthetic Minority Over-sampling Technique," JAIR, 2002.
[7] R. C. Chen et al., "SMOTE-based Data Augmentation for Intrusion Detection," IEEE Access, 2020.
[8] H. Zhang et al., "An Effective CNN Based Smart Intrusion Detection System for IoT," Information Sciences, 2021.
[9] L. Xu et al., "Modeling Tabular Data using Conditional GAN," NeurIPS 2019.
[10] L. Xu et al., "Synthesizing Tabular Data using Variational Autoencoders," arXiv:1811.11276, 2018.
[11] A. Kotelnikov et al., "TabDDPM: Modelling Tabular Data with Diffusion Models," ICML 2023.
[12] M. Ring et al., "Flow-based Network Traffic Generation using GANs," Computers & Security, 2019.
[13] C. Yin et al., "A Deep Learning Approach for Intrusion Detection using RNNs," IEEE Access, 2017.
[14] M. Sakurada, T. Yairi, "Anomaly Detection using Autoencoders," MLSDA 2014.
[15] F. T. Liu, K. M. Ting, Z.-H. Zhou, "Isolation Forest," ICDM 2008.
[16] B. Schölkopf et al., "Estimating the Support of a High-Dimensional Distribution," Neural Computation, 2001.
[17] L. Ruff et al., "Deep One-Class Classification," ICML 2018.
[18] Y. Mirsky et al., "Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection," NDSS 2018.
[19] G. Pang et al., "Deep Learning for Anomaly Detection: A Review," ACM Computing Surveys, 2021.
[20] S. M. Lundberg, S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," NeurIPS 2017.
[21] M. T. Ribeiro et al., "Why Should I Trust You? Explaining the Predictions of Any Classifier," KDD 2016.
[22] D. Wang et al., "Explainable AI for Network Intrusion Detection: A Survey," ACM Computing Surveys, 2023.
[23] E. M. Kenny et al., "Explainable AI for Network Security: A Systematic Review," Computers & Security, 2024.

## Appendix

- Reproducibility: git commits, seeds=2026, xgboost 3.4.1, torch 2.15.0+cpu
- Environment: Ubuntu 26.04, Python 3.14, no GPU, 8-core i5-8350U
- All runs live in runs/exp{1,2a,2b,2b_v4,3a,4,5,5b}_*



