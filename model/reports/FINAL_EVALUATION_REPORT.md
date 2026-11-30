# NeuroShield Final Evaluation Report

## 1. Project Overview

**Project:** NeuroShield  
**Framework:** Adaptive Deep Learning Framework for Zero-Day Network Intrusion Detection  
**Architecture:** Hybrid CNN + Autoencoder  
**Conditional LSTM:** Disabled because reliable temporal sequence grouping was not established across all datasets  
**Training status:** Completed  
**Evaluation status:** Completed  
**Device:** CPU  
**PyTorch:** 2.15.0+cpu  

The NeuroShield system was evaluated on four network intrusion datasets:

- CICIDS2017
- CICIDS2018
- CICIoT2023
- UNSW-NB15

All datasets were cleaned, validated, split, preprocessed, trained, and independently evaluated.

---

## 2. Dataset Validation

All four datasets passed the preprocessing and validation pipeline.

| Dataset | Original Records | Processed Files | Validation |
|---|---:|---:|---|
| CICIDS2017 | 2,830,743 | 8 | PASS |
| CICIDS2018 | 16,232,943 | 10 | PASS |
| CICIoT2023 | 46,686,579 | 169 | PASS |
| UNSW-NB15 | 257,673 | 2 | PASS |
| **Total** | **66,007,938** | **189 processed source files** | **PASS** |

The final Stage-5 preprocessing pipeline produced 564 partitioned Parquet files and preserved all 66,007,938 records.

Stage-5 validation result:

**Failures: 0**

---

## 3. Dataset Splits

| Dataset | Training | Validation | Test |
|---|---:|---:|---:|
| CICIDS2017 | 1,982,499 | 424,893 | 423,351 |
| CICIDS2018 | 11,364,030 | 2,435,148 | 2,433,765 |
| CICIoT2023 | 32,678,711 | 7,004,987 | 7,002,881 |
| UNSW-NB15 | 148,816 | 26,525 | 82,332 |

The test partitions were kept separate from model training.

---

## 4. Model Architecture

NeuroShield uses a hybrid architecture consisting of:

### CNN branch

- Conv1D layer: 1 -> 32
- Conv1D layer: 32 -> 64
- Batch normalization
- ReLU activation
- Adaptive average pooling
- 64-dimensional CNN latent representation

### Autoencoder branch

- Input -> 128
- 128 -> bottleneck
- Bottleneck -> 64-dimensional latent representation
- Decoder reconstructs the original feature vector

### Fusion classifier

The CNN and Autoencoder representations are combined and passed through the classification head.

The classifier produces the dataset-specific attack-class prediction.

### LSTM branch

The conditional LSTM component was implemented but disabled.

The temporal audit did not establish sufficiently reliable sequence grouping across all datasets. Therefore, synthetic temporal sequences were not used and the final experiments did not claim sequence-based temporal learning.

---

## 5. Training Configuration

Training was authorized and enabled.

Important configuration:

- Batch size: 2048
- Optimizer: AdamW
- Learning rate: 0.001
- Weight decay: 0.0001
- Gradient clipping: 5.0
- Reconstruction loss weight: 0.05
- Classification loss: weighted Cross Entropy
- Epochs executed: 1 per dataset
- LSTM: OFF
- Device: CPU

All four datasets completed real training successfully.

---

## 6. Standard Classification Evaluation

The final test evaluation was independently reproduced using the corrected evaluator.

### CICIDS2017

- Test rows: 423,351
- Accuracy: 45.28%
- Weighted precision: 75.03%
- Weighted recall: 45.28%
- Weighted F1: 56.20%

### CICIDS2018

- Test rows: 2,433,765
- Accuracy: 83.78%
- Weighted precision: 71.09%
- Weighted recall: 83.78%
- Weighted F1: 76.76%

### CICIoT2023

- Test rows: 7,002,881
- Accuracy: 70.52%
- Weighted precision: 72.97%
- Weighted recall: 70.52%
- Weighted F1: 67.77%

### UNSW-NB15

- Test rows: 82,332
- Accuracy: 47.20%
- Weighted precision: 36.99%
- Weighted recall: 47.20%
- Weighted F1: 39.00%

### Summary

| Dataset | Test Rows | Accuracy | Weighted Precision | Weighted F1 |
|---|---:|---:|---:|---:|
| CICIDS2017 | 423,351 | 45.28% | 75.03% | 56.20% |
| CICIDS2018 | 2,433,765 | 83.78% | 71.09% | 76.76% |
| CICIoT2023 | 7,002,881 | 70.52% | 72.97% | 67.77% |
| UNSW-NB15 | 82,332 | 47.20% | 36.99% | 39.00% |

These datasets should not be combined into one overall accuracy because their feature spaces, class definitions, and class distributions differ.

---

## 7. Checkpoint Verification

All four trained checkpoints were independently loaded successfully.

| Dataset | Epoch | Validation F1 | Checkpoint |
|---|---:|---:|---|
| CICIDS2017 | 1 | 0.562554 | Verified |
| CICIDS2018 | 1 | 0.767491 | Verified |
| CICIoT2023 | 1 | 0.678363 | Verified |
| UNSW-NB15 | 1 | 0.299501 | Verified |

Each checkpoint contains:

- model state
- optimizer state
- class list
- feature names
- normalization statistics
- architecture metadata

Checkpoint loading passed successfully on CPU.

---

## 8. Reconstruction Analysis

The Autoencoder reconstruction error was evaluated separately for each attack class.

The analysis showed that reconstruction behavior varies substantially between datasets and attack families.

Examples of relatively high reconstruction error compared with benign traffic included:

- CICIDS2017: DoS Slowhttptest and DoS slowloris
- CICIDS2018: DoS Slowloris
- CICIoT2023: Recon-PortScan and DictionaryBruteForce
- UNSW-NB15: DoS

However, several attack classes produced reconstruction errors lower than benign traffic.

Therefore:

**Reconstruction error alone is not a universal attack detector.**

Raw reconstruction error values must also not be directly compared between datasets because the feature distributions and normalization characteristics differ.

---

## 9. Benign-Based Anomaly Thresholds

Thresholds were derived exclusively from benign validation traffic.

The tested percentile thresholds were:

- 95th percentile
- 99th percentile
- 99.5th percentile
- 99.9th percentile

The thresholds were then fixed and applied to the untouched test partitions.

### Thresholds

| Dataset | P95 | P99 | P99.5 | P99.9 |
|---|---:|---:|---:|---:|
| CICIDS2017 | 1.232652 | 8.488578 | 9.817129 | 21.407862 |
| CICIDS2018 | 0.784160 | 2.817749 | 6.314950 | 14.777574 |
| CICIoT2023 | 1.138828 | 3.261791 | 4.891565 | 15.630174 |
| UNSW-NB15 | 4.508245 | 7.521922 | 11.081167 | 44.159275 |

Percentile thresholds were preferred over mean-plus-standard-deviation rules because reconstruction-error distributions were strongly heavy-tailed in several datasets.

---

## 10. Fixed-Threshold Anomaly Evaluation

### CICIDS2017

At the P95 threshold:

- Attack detection rate: 27.84%
- False positive rate: 5.00%
- Precision: 57.75%
- F1: 37.57%
- Specificity: 95.00%

### CICIDS2018

At the P95 threshold:

- Attack detection rate: 3.15%
- False positive rate: 4.98%
- Precision: 11.42%
- F1: 4.94%
- Specificity: 95.02%

### CICIoT2023

At the P95 threshold:

- Attack detection rate: 0.31%
- False positive rate: 5.04%
- Precision: 72.07%
- F1: 0.62%
- Specificity: 94.96%

### UNSW-NB15

At the P95 threshold:

- Attack detection rate: 0.75%
- False positive rate: 4.94%
- Precision: 15.64%
- F1: 1.43%
- Specificity: 95.06%

### Summary

| Dataset | Threshold | Attack Detection Rate | FPR | F1 |
|---|---|---:|---:|---:|
| CICIDS2017 | P95 | 27.84% | 5.00% | 37.57% |
| CICIDS2018 | P95 | 3.15% | 4.98% | 4.94% |
| CICIoT2023 | P95 | 0.31% | 5.04% | 0.62% |
| UNSW-NB15 | P95 | 0.75% | 4.94% | 1.43% |

Higher thresholds reduced false positives but generally reduced attack detection even further.

---

## 11. True Zero-Day Detection Experiment

The project now includes a controlled true zero-day experiment using a
**leave-one-attack-class-out** protocol on CICIDS2017.

### Experiment definition

**Dataset:** CICIDS2017  
**Held-out attack:** DoS Hulk  
**Protocol:** Leave-one-attack-class-out  
**Architecture:** CNN + Autoencoder  
**Conditional LSTM:** Disabled  
**Training data:** All eligible CICIDS2017 training traffic except DoS Hulk  
**Threshold source:** BENIGN validation traffic only  
**Threshold:** P99 reconstruction error  
**Zero-day test traffic:** BENIGN + unseen DoS Hulk only

DoS Hulk was excluded from the zero-day training data. The zero-day
training set contained **1,820,645 eligible rows**, while **161,854
DoS Hulk rows** were excluded from training.

The BENIGN-only validation set contained **341,404 rows** and was used
to determine the fixed anomaly threshold.

### Zero-Day Threshold

The fixed threshold was calculated without accessing the DoS Hulk test
data.

| Percentile | Reconstruction Threshold |
|---|---:|
| P90 | 0.686972 |
| P95 | 1.646088 |
| **P99** | **8.393747** |
| P99.5 | 10.470143 |
| P99.9 | 19.769892 |

The primary threshold was fixed at:

**P99 = 8.393747329711914**

### Final True Zero-Day Evaluation

The original CICIDS2017 test partition contains **423,351 rows**.
For the controlled zero-day metric, only BENIGN and DoS Hulk rows were
included. Other known attack classes were excluded from this binary
unseen-attack evaluation.

| Metric | Result |
|---|---:|
| Full test partition | 423,351 |
| Evaluation rows | 374,554 |
| BENIGN rows | 339,965 |
| Unseen DoS Hulk rows | 34,589 |
| True Positives | 245 |
| False Positives | 3,468 |
| True Negatives | 336,497 |
| False Negatives | 34,344 |
| Attack detection rate | **0.7083%** |
| Recall | **0.7083%** |
| False-positive rate | **1.0201%** |
| Precision | **6.5984%** |
| F1 | **1.2793%** |
| Accuracy | **89.9048%** |

### Interpretation

The experiment is a **methodologically valid true zero-day evaluation**
because DoS Hulk was completely withheld from training and the anomaly
threshold was derived exclusively from BENIGN validation traffic.

However, the measured zero-day detection performance is weak.

Only **245 of 34,589 unseen DoS Hulk flows** were detected at the fixed
BENIGN-derived P99 threshold, giving an attack detection rate of only
**0.7083%**.

Therefore, the experiment does **not** support a claim that the current
one-epoch CNN + Autoencoder configuration provides strong zero-day
detection capability.

The **89.9048% accuracy must not be interpreted as strong zero-day
performance**, because the evaluation set is dominated by BENIGN traffic.
For the zero-day objective, attack detection rate/recall, false-positive
rate, precision, and F1 are more informative.

The result demonstrates an important limitation of reconstruction-only
zero-day detection in the current configuration: reconstruction error
does not sufficiently separate unseen DoS Hulk traffic from BENIGN traffic.

### Reproducibility and Isolation

The true zero-day experiment uses a dedicated isolated checkpoint:

`model\zero_day\cicids2017_dos_hulk\checkpoints\best_model.pt`

The original baseline checkpoint remains preserved at:

`model\saved_models\cicids2017\best_model.pt`

Final integrity verification confirmed:

- Baseline checkpoint: **779,391 bytes**
- Zero-day checkpoint: **778,111 bytes**
- Baseline checkpoint unchanged
- Zero-day checkpoint verified
- DoS Hulk excluded from zero-day training
- BENIGN-only threshold selection
- Fixed P99 threshold unchanged
- Final zero-day evaluation report present
- All critical integrity checks passed

The existing reconstruction-based anomaly evaluations for the four
datasets remain baseline anomaly experiments and must not be confused
with this controlled unseen-attack experiment.

---
## 12. Important Findings

### Finding 1 — Classification works differently across datasets

CICIDS2018 achieved the strongest standard classification performance among the four datasets with a weighted F1 of 76.76%.

CICIoT2023 achieved 67.77%.

CICIDS2017 achieved 56.20%.

UNSW-NB15 achieved 39.00%.

The differences indicate substantial dataset-specific difficulty and distribution differences.

### Finding 2 — Reconstruction is not universally discriminative

Some attack families have significantly higher reconstruction error than benign traffic, but many attacks have equal or lower reconstruction error.

Therefore, reconstruction should be treated as an additional anomaly signal rather than a standalone universal intrusion detector.

### Finding 3 — Threshold selection matters

Increasing the threshold reduces the false positive rate but also decreases anomaly detection.

This creates the expected sensitivity-versus-specificity trade-off.

### Finding 4 — Dataset-specific calibration is necessary

The reconstruction-error distributions are substantially different across datasets.

A single universal reconstruction threshold would therefore be inappropriate.

### Finding 5 — True zero-day evaluation completed

The project now includes a controlled leave-one-attack-class-out true zero-day evaluation. The experiment is methodologically valid, but the measured DoS Hulk detection rate is only 0.7083%, so the current configuration does not demonstrate strong zero-day detection performance.

---

## 13. Current Limitations

1. Only one training epoch was executed for each dataset.
2. Training was performed on CPU.
3. The LSTM branch was not activated because reliable temporal sequences were not established.
4. Reconstruction-based anomaly detection showed weak performance on several datasets.
5. The current anomaly experiment does not represent a true unseen-attack experiment.
6. Dataset-specific label spaces prevent a simple global accuracy measure.
7. Some attack classes contain very few samples, making their reconstruction statistics unstable.
8. Further hyperparameter tuning and multi-epoch training could improve classification performance, but such training should be treated as a separate controlled experiment.

---

## 14. Reproducibility Status

The following components have been verified:

- Dataset acquisition
- Dataset cleaning
- Dataset validation
- Attack-label analysis
- Feature compatibility analysis
- Temporal metadata audit
- Architecture implementation
- Dataset splitting
- Streaming preprocessing
- Training authorization
- Real model training
- Checkpoint creation
- Checkpoint loading
- Standard classification evaluation
- Reconstruction analysis
- Benign validation threshold generation
- Fixed-threshold anomaly evaluation

The standard evaluator was independently corrected to use the same preprocessing and loading logic as the trainer.

The final standard evaluation results reproduce the training test metrics.

---

## 15. Final Project Status

**Dataset preparation:** COMPLETE  
**Dataset validation:** COMPLETE  
**Architecture design:** COMPLETE  
**Preprocessing:** COMPLETE  
**Training:** COMPLETE — 1 epoch per dataset  
**Checkpoint verification:** COMPLETE  
**Standard evaluation:** COMPLETE  
**Reconstruction analysis:** COMPLETE  
**Anomaly threshold analysis:** COMPLETE  
**Fixed-threshold anomaly evaluation:** COMPLETE  
**True zero-day experiment:** COMPLETE — CICIDS2017 DoS Hulk  

---

## 16. Final Conclusion

NeuroShield successfully completed the complete data preparation, hybrid model implementation, training, checkpoint verification, standard classification evaluation, reconstruction analysis, and anomaly-threshold evaluation pipeline across four network intrusion datasets.

The results demonstrate that the hybrid CNN + Autoencoder architecture can learn useful dataset-specific intrusion classification representations. However, reconstruction error alone does not provide consistent anomaly detection across all datasets, and the controlled DoS Hulk zero-day experiment produced only 0.7083% attack detection at the fixed P99 threshold.

The current results should therefore be presented as a validated baseline rather than as proof of universal zero-day detection.

Further work should improve the zero-day detection mechanism rather than simply treating the current reconstruction threshold as a strong zero-day detector.

**Current conclusion:**

> NeuroShield provides a reproducible hybrid intrusion-detection baseline with verified multi-dataset classification and reconstruction-based anomaly evaluation. The project also contains a controlled CICIDS2017 DoS Hulk true zero-day experiment. The experiment is methodologically valid but currently demonstrates weak unseen-attack detection performance, with a 0.7083% detection rate at the fixed BENIGN-derived P99 threshold.

---

## 17. Evaluation Artifacts

Standard evaluation reports:

- `model/evaluation/cicids2017_standard_evaluation.json`
- `model/evaluation/cicids2018_standard_evaluation.json`
- `model/evaluation/ciciot2023_standard_evaluation.json`
- `model/evaluation/unsw_nb15_standard_evaluation.json`

Reconstruction reports:

- `model/evaluation/cicids2017_reconstruction_by_class.json`
- `model/evaluation/cicids2018_reconstruction_by_class.json`
- `model/evaluation/ciciot2023_reconstruction_by_class.json`
- `model/evaluation/unsw_nb15_reconstruction_by_class.json`

Threshold reports:

- `model/evaluation/cicids2017_benign_thresholds.json`
- `model/evaluation/cicids2018_benign_thresholds.json`
- `model/evaluation/ciciot2023_benign_thresholds.json`
- `model/evaluation/unsw_nb15_benign_thresholds.json`

Anomaly evaluation reports:

- `model/evaluation/cicids2017_anomaly_evaluation.json`
- `model/evaluation/cicids2018_anomaly_evaluation.json`
- `model/evaluation/ciciot2023_anomaly_evaluation.json`
- `model/evaluation/unsw_nb15_anomaly_evaluation.json`

