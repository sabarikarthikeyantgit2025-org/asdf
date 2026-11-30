# NeuroShield Final Project Status

## Project

**NeuroShield: Adaptive Deep Learning Framework for Zero-Day Network Intrusion Detection**

---

## Overall Status

**PROJECT BASELINE COMPLETE**

The complete baseline pipeline has been implemented, executed, independently evaluated, and documented across four network intrusion datasets.

---

## 1. Dataset Preparation

| Dataset | Records | Processed Files | Status |
|---|---:|---:|---|
| CICIDS2017 | 2,830,743 | 8 | PASS |
| CICIDS2018 | 16,232,943 | 10 | PASS |
| CICIoT2023 | 46,686,579 | 169 | PASS |
| UNSW-NB15 | 257,673 | 2 | PASS |
| **Total** | **66,007,938** | **189** | **PASS** |

All four datasets were cleaned and validated before training.

**Validation failures: 0**

---

## 2. Preprocessing

Stage-5 preprocessing completed successfully.

- Preprocessed Parquet files: 564
- Total records: 66,007,938
- Validation failures: 0
- Streaming-compatible format: PASS
- Dataset-specific feature schemas: PASS

---

## 3. Dataset Splits

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| CICIDS2017 | 1,982,499 | 424,893 | 423,351 |
| CICIDS2018 | 11,364,030 | 2,435,148 | 2,433,765 |
| CICIoT2023 | 32,678,711 | 7,004,987 | 7,002,881 |
| UNSW-NB15 | 148,816 | 26,525 | 82,332 |

---

## 4. Architecture

### Active architecture

**CNN + Autoencoder**

### CNN

- Conv1D: 1 -> 32
- Conv1D: 32 -> 64
- BatchNorm
- ReLU
- Adaptive average pooling
- 64-dimensional latent representation

### Autoencoder

- Input -> 128
- Bottleneck representation
- 64-dimensional latent representation
- Decoder reconstruction

### Fusion classifier

CNN and Autoencoder representations are fused for supervised classification.

### LSTM

**OFF**

The temporal audit did not establish reliable sequence grouping across all datasets. Synthetic sequences were not used.

---

## 5. Training

Training authorization:

**ENABLED**

Training completed:

**YES**

Epochs executed:

**1 epoch per dataset**

Device:

**CPU**

LSTM:

**OFF**

All four datasets produced valid checkpoints.

---

## 6. Standard Test Results

| Dataset | Test Rows | Accuracy | Weighted Precision | Weighted F1 |
|---|---:|---:|---:|---:|
| CICIDS2017 | 423,351 | 45.28% | 75.03% | 56.20% |
| CICIDS2018 | 2,433,765 | 83.78% | 71.09% | 76.76% |
| CICIoT2023 | 7,002,881 | 70.52% | 72.97% | 67.77% |
| UNSW-NB15 | 82,332 | 47.20% | 36.99% | 39.00% |

These results were independently reproduced using the corrected standard evaluator.

A single overall accuracy across the four datasets is not reported because their label spaces and distributions differ.

---

## 7. Checkpoint Verification

| Dataset | Epoch | Validation F1 | Checkpoint |
|---|---:|---:|---|
| CICIDS2017 | 1 | 0.562554 | VERIFIED |
| CICIDS2018 | 1 | 0.767491 | VERIFIED |
| CICIoT2023 | 1 | 0.678363 | VERIFIED |
| UNSW-NB15 | 1 | 0.299501 | VERIFIED |

Checkpoint loading passed successfully on CPU.

---

## 8. Reconstruction Analysis

Per-class Autoencoder reconstruction analysis was completed for all four test datasets.

Important observation:

**Reconstruction error is not universally higher for attacks than benign traffic.**

Some attack classes produced substantially higher reconstruction error, while other attacks produced lower reconstruction error than benign traffic.

Therefore, reconstruction error is treated as an additional anomaly signal rather than a universal standalone intrusion detector.

---

## 9. Benign-Based Thresholding

Thresholds were derived exclusively from benign validation traffic.

Evaluated percentiles:

- P95
- P99
- P99.5
- P99.9

The thresholds were then fixed and evaluated on untouched test traffic.

This prevents the test attack labels from influencing threshold selection.

---

## 10. Fixed-Threshold Anomaly Results

Best-performing tested threshold by F1:

| Dataset | Threshold | Attack Detection Rate | FPR | F1 |
|---|---|---:|---:|---:|
| CICIDS2017 | P95 | 27.84% | 5.00% | 37.57% |
| CICIDS2018 | P95 | 3.15% | 4.98% | 4.94% |
| CICIoT2023 | P95 | 0.31% | 5.04% | 0.62% |
| UNSW-NB15 | P95 | 0.75% | 4.94% | 1.43% |

Higher thresholds generally reduced false positives but also reduced attack detection.

---

## 11. True Zero-Day Status

### Current status

**TRUE ZERO-DAY EXPERIMENT: COMPLETE**

A controlled leave-one-attack-class-out experiment was completed on
CICIDS2017 with **DoS Hulk withheld from training**.

### Experiment

| Item | Result |
|---|---|
| Dataset | CICIDS2017 |
| Held-out attack | DoS Hulk |
| Protocol | Leave-one-attack-class-out |
| Architecture | CNN + Autoencoder |
| LSTM | Disabled |
| Zero-day training rows | 1,820,645 |
| Held-out DoS Hulk training rows | 161,854 |
| BENIGN validation rows | 341,404 |
| Threshold | BENIGN-only P99 |
| Fixed threshold | 8.393747329711914 |
| Zero-day evaluation rows | 374,554 |
| BENIGN test rows | 339,965 |
| DoS Hulk test rows | 34,589 |
| TP | 245 |
| FP | 3,468 |
| TN | 336,497 |
| FN | 34,344 |
| Detection rate / Recall | **0.7083%** |
| False-positive rate | **1.0201%** |
| Precision | **6.5984%** |
| F1 | **1.2793%** |
| Accuracy | **89.9048%** |

### Interpretation

The experiment satisfies the true zero-day protocol because DoS Hulk was
not available during zero-day training and the threshold was calculated
only from BENIGN validation traffic.

The result is nevertheless weak: only **245 of 34,589 unseen DoS Hulk
flows** were detected.

Therefore, NeuroShield should **not** currently claim strong zero-day
detection capability from this experiment.

The high overall accuracy is not the primary zero-day success measure
because BENIGN traffic dominates the evaluation set. Attack detection
rate/recall and F1 provide a more meaningful assessment.

The experiment demonstrates that the current reconstruction-based
anomaly mechanism requires improvement for reliable unseen-attack
detection.

### Baseline preservation

The original baseline checkpoint remains isolated and unchanged:

`model\saved_models\cicids2017\best_model.pt`

The true zero-day checkpoint is isolated at:

`model\zero_day\cicids2017_dos_hulk\checkpoints\best_model.pt`

Final integrity verification passed all critical checks.

---

## 12. Zero-Day Experiment Artifacts

The completed experiment contains:

1. Zero-day experiment configuration
2. Exact feature schema
3. Zero-day training normalization statistics
4. Zero-day training loader
5. Zero-day trainer
6. Isolated zero-day checkpoint
7. BENIGN-only threshold calculation
8. Fixed P99 threshold report
9. Final zero-day evaluation report
10. Final integrity verification

All artifacts are stored under:

`model\zero_day\cicids2017_dos_hulk\`

The original baseline data and checkpoint were preserved.

---
## 13. Important Limitations

1. Only one epoch was trained for each dataset.
2. Training was performed on CPU.
3. LSTM was not activated.
4. Reconstruction-only anomaly detection performed poorly on several datasets.
5. The current anomaly experiment is not a true unseen-attack experiment.
6. Dataset label spaces differ.
7. Some classes have very small sample counts.
8. Further training and hyperparameter optimization could improve the baseline.

---

## 14. Verified Artifacts

### Standard evaluation

- `model/evaluation/cicids2017_standard_evaluation.json`
- `model/evaluation/cicids2018_standard_evaluation.json`
- `model/evaluation/ciciot2023_standard_evaluation.json`
- `model/evaluation/unsw_nb15_standard_evaluation.json`

### Reconstruction analysis

- `model/evaluation/cicids2017_reconstruction_by_class.json`
- `model/evaluation/cicids2018_reconstruction_by_class.json`
- `model/evaluation/ciciot2023_reconstruction_by_class.json`
- `model/evaluation/unsw_nb15_reconstruction_by_class.json`

### Threshold reports

- `model/evaluation/cicids2017_benign_thresholds.json`
- `model/evaluation/cicids2018_benign_thresholds.json`
- `model/evaluation/ciciot2023_benign_thresholds.json`
- `model/evaluation/unsw_nb15_benign_thresholds.json`

### Anomaly evaluation

- `model/evaluation/cicids2017_anomaly_evaluation.json`
- `model/evaluation/cicids2018_anomaly_evaluation.json`
- `model/evaluation/ciciot2023_anomaly_evaluation.json`
- `model/evaluation/unsw_nb15_anomaly_evaluation.json`

### Final report

- `model/reports/FINAL_EVALUATION_REPORT.md`

---

## 15. Final Status

| Component | Status |
|---|---|
| Dataset acquisition | COMPLETE |
| Dataset cleaning | COMPLETE |
| Dataset validation | COMPLETE |
| Label analysis | COMPLETE |
| Feature compatibility | COMPLETE |
| Temporal audit | COMPLETE |
| Architecture design | COMPLETE |
| Dataset splitting | COMPLETE |
| Preprocessing | COMPLETE |
| Training authorization | COMPLETE |
| Model training | COMPLETE |
| Checkpoint verification | COMPLETE |
| Standard evaluation | COMPLETE |
| Reconstruction analysis | COMPLETE |
| Threshold generation | COMPLETE |
| Anomaly evaluation | COMPLETE |
| Final evaluation report | COMPLETE |
| True zero-day experiment | COMPLETE — CICIDS2017 DoS Hulk |

---

## 16. Final Conclusion

NeuroShield has successfully completed its reproducible baseline pipeline across four network intrusion datasets.

The current results establish a verified CNN + Autoencoder intrusion-detection baseline with independent classification and reconstruction-based anomaly evaluation.

The results also demonstrate that reconstruction error alone is not a universal zero-day detector.

The controlled unseen-attack evaluation has now been completed. Further work should focus on improving the zero-day detection mechanism rather than simply training the existing configuration for more epochs.

**Baseline project status: COMPLETE**

**True zero-day experiment status: COMPLETE — performance requires improvement**

**True zero-day validation: COMPLETE — CICIDS2017 DoS Hulk**

