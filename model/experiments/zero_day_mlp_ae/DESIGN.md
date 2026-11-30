NEUROSHIELD — MLP + AUTOENCODER ZERO-DAY EXPERIMENT
===================================================

STATUS:
DESIGN ONLY — NOT TRAINED

PURPOSE:
Evaluate a different deep-learning architecture against the
existing CNN + Autoencoder V2 model.

ARCHITECTURE:
MLP classifier + Dense Autoencoder

CLASSIFIER:
78 → 256 → 128 → 64 → known attack classes

AUTOENCODER:
78 → 128 → 64 → 32 latent → 64 → 128 → 78

ZERO-DAY:
DoS Hulk is completely excluded from training.

FAIR COMPARISON:
- Same CICIDS2017 dataset
- Same physical train/validation/test split
- Same normalization domain
- Same random seed
- Same initial 2-epoch budget
- Same zero-day evaluation protocol
- Same threshold-selection rule

UNCHANGED:
V1
V2
V4 balanced design
Original datasets

NOT USED:
- CIC-ToN-IoT for training
- Test data for training
- Test labels for threshold selection
- LSTM
- Attention

PRIMARY COMPARISON:
MLP + Autoencoder vs CNN + Autoencoder V2

METRICS:
Precision
Recall
F1
Balanced Accuracy
FPR
Specificity
Accuracy

SUCCESS TARGET:
All four primary target metrics must independently reach
80% or higher on untouched test data.

IMPORTANT:
This file is a DESIGN ONLY.
No training should be started from this file.
