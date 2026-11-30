NEUROSHIELD V4 — BALANCED ZERO-DAY TRAINING DESIGN
===================================================

STATUS:
DESIGN ONLY — NOT TRAINED

OBJECTIVE:
Improve zero-day precision/recall by changing the training
sampling strategy while preserving the proven CNN + Autoencoder
architecture.

ZERO-DAY RULE:
DoS Hulk remains completely excluded from training.

V4 CHANGE:
Class-balanced streaming sampling across the eligible known
CICIDS2017 attack/benign classes.

UNCHANGED:
- CNN + Autoencoder architecture
- LSTM disabled
- Attention disabled
- Latent dimension = 64
- Reconstruction weight = 0.05
- AdamW
- Learning rate = 0.001
- Weight decay = 0.0001
- Gradient clipping = 5
- Random seed = 42
- 2 epochs initially

EVALUATION:
Validation data is used only for threshold selection.
The test set remains completely untouched until final evaluation.

SUCCESS CRITERIA:
Precision >= 80%
Recall >= 80%
F1 >= 80%
Balanced Accuracy >= 80%

IMPORTANT:
All four metrics must independently satisfy the target on
untouched test data before V4 is considered successful.

PRESERVATION:
V1 preserved.
V2 preserved.
Original datasets preserved.
No CIC-ToN-IoT training.
No test-data training.
No threshold selection using test labels.
