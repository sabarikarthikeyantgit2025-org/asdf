# NEUROSHIELD HYBRID DEEP LEARNING ARCHITECTURE

Version: 1.0
Status: DESIGN ONLY - NOT TRAINED

## 1. Architecture

NeuroShield uses a hybrid architecture consisting of:

1. CNN feature-learning branch
2. LSTM temporal-learning branch
3. Autoencoder anomaly-learning branch
4. Hybrid feature-fusion layer
5. Known-attack classification head
6. Anomaly scoring component

## 2. Data flow

Cleaned Dataset
    |
Dataset-specific preprocessing
    |
Feature representation
    |
    +---- CNN branch
    |
    +---- LSTM branch (only with reliable sequences)
    |
    +---- Autoencoder branch
    |
Latent feature fusion
    |
Classification head + anomaly score
    |
Detection result

## 3. CNN branch

Purpose:
Learn local patterns in the network feature representation.

Input:
Validated, consistently ordered numerical feature vectors.

Design:
1D convolution layers followed by activation, pooling and
a dense representation layer.

Feature ordering must be fixed and documented.

## 4. LSTM branch

Purpose:
Learn temporal relationships between network traffic observations.

Requirement:
Reliable timestamps and a defensible sequence grouping key.

Sequence construction must be investigated separately for each
dataset before this branch is enabled.

If reliable sequence information is unavailable, the LSTM branch
must not receive artificially constructed sequences.

## 5. Autoencoder branch

Purpose:
Learn a compact representation of normal network traffic.

Design:
Encoder -> Latent representation -> Decoder

Reconstruction error will be considered as an anomaly signal.

The normal-only training strategy and anomaly threshold must be
designed and validated before training.

## 6. Feature fusion

The representations from enabled branches will be combined
using a documented fusion layer.

The fusion design must support different feature dimensions
across dataset-specific pipelines.

## 7. Output

Known attack classification:
Predict among the approved attack categories.

Anomaly detection:
Calculate an anomaly score and compare it with a threshold
established using validation data.

Potential unknown attack:
Flag suspicious observations that do not fit learned normal
patterns or known attack classes.

An anomaly flag is not proof of a zero-day attack.

## 8. Dataset strategy

CICIDS2017:
Independent feature pipeline.

CICIDS2018:
Independent feature pipeline.

CICIoT2023:
Independent feature pipeline.

UNSW-NB15:
Independent feature pipeline. Preserve binary label and
multiclass attack_cat as distinct targets.

All original labels must be retained.

## 9. Evaluation strategy

Planned metrics:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- False positive rate
- ROC-AUC where appropriate
- Unknown-attack detection performance

Evaluation must include an unseen-attack test protocol.

## 10. Constraints

- Do not modify cleaned source datasets.
- Do not assume identically named features are semantically equal.
- Do not combine incompatible feature schemas without validation.
- Avoid data leakage between training and testing.
- Fit preprocessing transformations on training data only.
- Do not use test data to select anomaly thresholds.
- Do not begin training until preprocessing and label mapping
  are reviewed and approved.

## 11. Current status

Architecture selected: CNN + LSTM + Autoencoder.
Architecture implementation: Not started.
Dataset preprocessing for training: Not started.
Model training: Disabled.
