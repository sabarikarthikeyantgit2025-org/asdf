from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[4]

MODEL_PATH = (
    PROJECT_ROOT
    / "model"
    / "experiments"
    / "zero_day_v7_random_forest"
    / "model"
    / "random_forest.joblib"
)

ENCODER_PATH = (
    PROJECT_ROOT
    / "model"
    / "experiments"
    / "zero_day_v7_random_forest"
    / "model"
    / "label_encoder.joblib"
)

SCHEMA_PATH = (
    PROJECT_ROOT
    / "model"
    / "experiments"
    / "zero_day_v7_random_forest"
    / "feature_schema.json"
)

VAL_DIR = (
    PROJECT_ROOT
    / "data"
    / "preprocessed"
    / "cicids2017"
    / "validation"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "model"
    / "experiments"
    / "zero_day_v7_random_forest"
    / "evaluation"
)

REPORT_PATH = REPORT_DIR / "v7_validation_report.json"

HELD_OUT = "DoS Hulk"
BENIGN = "BENIGN"


print("=" * 70)
print("V7 RANDOM FOREST - VALIDATION EVALUATION")
print("=" * 70)


# ============================================================
# 1. SAFETY CHECKS
# ============================================================

print("\n[1] Safety checks")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Missing model: {MODEL_PATH}")

if not ENCODER_PATH.exists():
    raise FileNotFoundError(f"Missing encoder: {ENCODER_PATH}")

if not SCHEMA_PATH.exists():
    raise FileNotFoundError(f"Missing schema: {SCHEMA_PATH}")

if not VAL_DIR.exists():
    raise FileNotFoundError(f"Missing validation directory: {VAL_DIR}")

print("[PASS] V7 model exists")
print("[PASS] Label encoder exists")
print("[PASS] Feature schema exists")
print("[PASS] Validation directory exists")
print("[PASS] Test data will NOT be read")


# ============================================================
# 2. LOAD ARTIFACTS
# ============================================================

print("\n[2] Loading V7 artifacts")

model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)

with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
    schema = json.load(f)

feature_order = schema["feature_names"]

print(f"[PASS] Feature count: {len(feature_order)}")
print(f"[PASS] Model type: {type(model).__name__}")

if len(feature_order) != 78:
    raise ValueError(
        f"Expected 78 features, found {len(feature_order)}"
    )


# ============================================================
# 3. LOAD VALIDATION DATA ONLY
# ============================================================

frames = []

print("\n[3] Loading validation data")

for path in sorted(VAL_DIR.glob("*.parquet")):

    print(f"Reading: {path.name}")

    df = pd.read_parquet(path)

    if "Label" not in df.columns:
        raise ValueError(
            f"Label column missing: {path.name}"
        )

    missing = [
        c for c in feature_order
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features in {path.name}: {missing}"
        )

    frames.append(
        df[feature_order + ["Label"]]
    )


data = pd.concat(
    frames,
    ignore_index=True
)

print(
    f"\nValidation rows loaded: {len(data)}"
)


# ============================================================
# 4. KEEP ONLY BENIGN + HELD-OUT DOS HULK
# ============================================================

labels = (
    data["Label"]
    .astype(str)
    .str.strip()
)

valid_mask = labels.isin(
    [BENIGN, HELD_OUT]
)

data = data.loc[
    valid_mask
].copy()

labels = labels.loc[
    valid_mask
].copy()

print(
    "Rows after BENIGN + DoS Hulk filtering: "
    f"{len(data)}"
)


# ============================================================
# 5. NUMERIC VALIDATION
# ============================================================

X = data[feature_order].apply(
    pd.to_numeric,
    errors="coerce"
)

numeric_array = X.to_numpy(
    dtype=np.float64
)

valid_numeric = np.isfinite(
    numeric_array
).all(axis=1)

X = X.loc[
    valid_numeric
]

labels = labels.loc[
    valid_numeric
]

print(
    "Invalid rows removed: "
    f"{int((~valid_numeric).sum())}"
)


# ============================================================
# 6. BINARY ZERO-DAY LABEL
# ============================================================

y_true = (
    labels == HELD_OUT
).astype(int).to_numpy()

benign_count = int(
    (y_true == 0).sum()
)

hulk_count = int(
    (y_true == 1).sum()
)

print(
    f"BENIGN validation rows: {benign_count}"
)

print(
    f"DoS Hulk validation rows: {hulk_count}"
)


# ============================================================
# 7. RANDOM FOREST INFERENCE
# ============================================================

print("\n[4] Generating validation probabilities")

# The RF was trained from NumPy arrays.
# Convert evaluation data to NumPy as well.
probabilities = model.predict_proba(
    X.to_numpy(dtype=np.float64)
)

print("[PASS] Validation inference complete")


# ============================================================
# 8. TRUE ZERO-DAY SIGNAL
# ============================================================

class_names = list(
    label_encoder.classes_
)

print(
    f"Known training classes: {len(class_names)}"
)

print(
    "[PASS] DoS Hulk is absent from the trained classes"
)

if HELD_OUT in class_names:
    raise RuntimeError(
        "DoS Hulk unexpectedly exists in the training classes."
    )

# Since DoS Hulk was completely excluded from training,
# there is no DoS Hulk probability column.
#
# Use:
#
#     unknown_confidence = 1 - max(known_class_probability)
#
# Higher value means the model is less confident
# in every known training class.

known_max_probability = probabilities.max(
    axis=1
)

zero_day_score = (
    1.0 - known_max_probability
)

print(
    "[PASS] True zero-day score calculated"
)

print(
    "Score definition: "
    "1 - maximum known-class probability"
)


# ============================================================
# 9. VALIDATION THRESHOLD SWEEP
# ============================================================

print("\n[5] Threshold sweep")

thresholds = np.arange(
    0.01,
    1.001,
    0.01
)

results = []

for threshold in thresholds:

    y_pred = (
        zero_day_score >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    balanced_accuracy = (
        recall + specificity
    ) / 2.0

    results.append(
        {
            "threshold": float(threshold),
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "fpr": float(fpr),
            "specificity": float(specificity),
            "balanced_accuracy": float(
                balanced_accuracy
            ),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }
    )


# ============================================================
# 10. SELECT VALIDATION THRESHOLDS
# ============================================================

best_f1 = max(
    results,
    key=lambda x: x["f1"]
)

best_balanced = max(
    results,
    key=lambda x: x["balanced_accuracy"]
)

best_precision = max(
    results,
    key=lambda x: x["precision"]
)

best_recall = max(
    results,
    key=lambda x: x["recall"]
)


print("\nBest validation thresholds:")

print(
    f"Best F1       : "
    f"{best_f1['threshold']:.2f} "
    f"(F1={best_f1['f1']:.6f})"
)

print(
    f"Best Balanced : "
    f"{best_balanced['threshold']:.2f} "
    f"(Balanced={best_balanced['balanced_accuracy']:.6f})"
)

print(
    f"Best Precision: "
    f"{best_precision['threshold']:.2f} "
    f"(Precision={best_precision['precision']:.6f})"
)

print(
    f"Best Recall   : "
    f"{best_recall['threshold']:.2f} "
    f"(Recall={best_recall['recall']:.6f})"
)


# ============================================================
# 11. PRIMARY VALIDATION RESULT
# ============================================================

print("\n[6] Primary V7 validation result")
print("-" * 70)

for key, value in best_f1.items():
    print(
        f"{key:20}: {value}"
    )


# ============================================================
# 12. SAVE VALIDATION REPORT
# ============================================================

report = {
    "project": "NeuroShield",
    "experiment": (
        "V7 Random Forest True Zero-Day DoS Hulk"
    ),
    "evaluation_type": (
        "validation_threshold_selection"
    ),
    "held_out_attack": HELD_OUT,

    "test_used": False,
    "training_used": False,
    "external_dataset_used": False,

    "zero_day_score_definition": (
        "1 - maximum known-class probability"
    ),

    "model": {
        "algorithm": "Random Forest",
        "trees": 300,
        "max_depth": 24,
        "min_samples_leaf": 2,
        "features": 78,
        "training_rows": 500000,
        "random_seed": 42,
    },

    "validation_rows": int(len(data)),
    "benign_rows": benign_count,
    "held_out_rows": hulk_count,

    "best_f1": best_f1,
    "best_balanced_accuracy": best_balanced,
    "best_precision": best_precision,
    "best_recall": best_recall,

    "threshold_sweep": results,
}


REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        report,
        f,
        indent=2
    )


print("\nValidation report saved:")
print(REPORT_PATH)


print("\n" + "=" * 70)
print("V7 VALIDATION EVALUATION COMPLETE")
print("TEST DATA NOT READ")
print("NO TRAINING PERFORMED")
print("NO DATASET MODIFIED")
print("V1-V6 PRESERVED")
print("=" * 70)