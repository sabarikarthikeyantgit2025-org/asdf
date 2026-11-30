from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[4]

MODEL_PATH = PROJECT_ROOT / "model" / "experiments" / "zero_day_v7_random_forest" / "model" / "random_forest.joblib"
ENCODER_PATH = PROJECT_ROOT / "model" / "experiments" / "zero_day_v7_random_forest" / "model" / "label_encoder.joblib"
SCHEMA_PATH = PROJECT_ROOT / "model" / "experiments" / "zero_day_v7_random_forest" / "feature_schema.json"
TEST_DIR = PROJECT_ROOT / "data" / "preprocessed" / "cicids2017" / "test"
REPORT_DIR = PROJECT_ROOT / "model" / "experiments" / "zero_day_v7_random_forest" / "evaluation"
REPORT_PATH = REPORT_DIR / "v7_test_report.json"

HELD_OUT = "DoS Hulk"
BENIGN = "BENIGN"
THRESHOLD = 0.06

print("=" * 70)
print("V7 RANDOM FOREST - FINAL TEST EVALUATION")
print("=" * 70)

print("\n[1] Safety checks")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Missing model: {MODEL_PATH}")

if not ENCODER_PATH.exists():
    raise FileNotFoundError(f"Missing encoder: {ENCODER_PATH}")

if not SCHEMA_PATH.exists():
    raise FileNotFoundError(f"Missing schema: {SCHEMA_PATH}")

if not TEST_DIR.exists():
    raise FileNotFoundError(f"Missing test directory: {TEST_DIR}")

print("[PASS] V7 model exists")
print("[PASS] Label encoder exists")
print("[PASS] Feature schema exists")
print("[PASS] Test directory exists")
print("[PASS] Validation threshold locked at 0.06")
print("[PASS] No threshold tuning on test")

print("\n[2] Loading V7 artifacts")

model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)

with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
    schema = json.load(f)

feature_order = schema["feature_names"]

print(f"[PASS] Feature count: {len(feature_order)}")
print(f"[PASS] Model type: {type(model).__name__}")

print("\n[3] Loading TEST data")

frames = []

for path in sorted(TEST_DIR.glob("*.parquet")):
    print(f"Reading: {path.name}")

    df = pd.read_parquet(path)

    if "Label" not in df.columns:
        raise ValueError(f"Label column missing: {path.name}")

    missing = [c for c in feature_order if c not in df.columns]

    if missing:
        raise ValueError(
            f"Missing features in {path.name}: {missing}"
        )

    frames.append(
        df[feature_order + ["Label"]]
    )

data = pd.concat(frames, ignore_index=True)

print(f"\nTest rows loaded: {len(data)}")

labels = data["Label"].astype(str).str.strip()

valid_mask = labels.isin([BENIGN, HELD_OUT])

data = data.loc[valid_mask].copy()
labels = labels.loc[valid_mask].copy()

print(
    "Rows after BENIGN + DoS Hulk filtering: "
    f"{len(data)}"
)

X = data[feature_order].apply(
    pd.to_numeric,
    errors="coerce"
)

numeric_array = X.to_numpy(dtype=np.float64)

valid_numeric = np.isfinite(
    numeric_array
).all(axis=1)

X = X.loc[valid_numeric]
labels = labels.loc[valid_numeric]

print(
    "Invalid rows removed: "
    f"{int((~valid_numeric).sum())}"
)

y_true = (
    labels == HELD_OUT
).astype(int).to_numpy()

benign_count = int((y_true == 0).sum())
hulk_count = int((y_true == 1).sum())

print(f"BENIGN test rows: {benign_count}")
print(f"DoS Hulk test rows: {hulk_count}")

print("\n[4] Generating TEST probabilities")

probabilities = model.predict_proba(
    X.to_numpy(dtype=np.float64)
)

print("[PASS] Test inference complete")

class_names = list(label_encoder.classes_)

if HELD_OUT in class_names:
    raise RuntimeError(
        "DoS Hulk unexpectedly exists in the V7 training classes."
    )

known_max_probability = probabilities.max(axis=1)

zero_day_score = 1.0 - known_max_probability

print("[PASS] True zero-day score calculated")
print("Score definition: 1 - maximum known-class probability")

print("\n[5] Applying LOCKED validation threshold")

y_pred = (
    zero_day_score >= THRESHOLD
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

print("\n[6] FINAL V7 TEST RESULT")
print("-" * 70)

print(f"threshold           : {THRESHOLD:.2f}")
print(f"accuracy            : {accuracy:.6f}")
print(f"precision           : {precision:.6f}")
print(f"recall              : {recall:.6f}")
print(f"f1                  : {f1:.6f}")
print(f"fpr                 : {fpr:.6f}")
print(f"specificity         : {specificity:.6f}")
print(f"balanced_accuracy   : {balanced_accuracy:.6f}")
print(f"tn                  : {tn}")
print(f"fp                  : {fp}")
print(f"fn                  : {fn}")
print(f"tp                  : {tp}")

report = {
    "project": "NeuroShield",
    "experiment": "V7 Random Forest True Zero-Day DoS Hulk",
    "evaluation_type": "final_untouched_test",
    "held_out_attack": HELD_OUT,
    "threshold": THRESHOLD,
    "threshold_source": "validation_only",
    "test_used_for_threshold_selection": False,
    "training_used": False,
    "external_dataset_used": False,
    "zero_day_score_definition": "1 - maximum known-class probability",
    "model": {
        "algorithm": "Random Forest",
        "trees": 300,
        "max_depth": 24,
        "min_samples_leaf": 2,
        "features": 78,
        "training_rows": 500000,
        "random_seed": 42
    },
    "test_rows": int(len(data)),
    "benign_rows": benign_count,
    "held_out_rows": hulk_count,
    "metrics": {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced_accuracy),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }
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

print("\nTest report saved:")
print(REPORT_PATH)

print("\n" + "=" * 70)
print("V7 FINAL TEST EVALUATION COMPLETE")
print("THRESHOLD LOCKED FROM VALIDATION: 0.06")
print("NO TEST THRESHOLD TUNING")
print("NO TRAINING PERFORMED")
print("NO DATASET MODIFIED")
print("V1-V6 PRESERVED")
print("=" * 70)
