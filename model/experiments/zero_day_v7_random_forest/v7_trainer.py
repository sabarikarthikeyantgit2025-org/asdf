import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRAIN_DIR = PROJECT_ROOT / "data" / "preprocessed" / "cicids2017" / "train"
SCHEMA_PATH = PROJECT_ROOT / "model" / "experiments" / "zero_day_v7_random_forest" / "feature_schema.json"

OUTPUT_DIR = PROJECT_ROOT / "model" / "experiments" / "zero_day_v7_random_forest"
MODEL_DIR = OUTPUT_DIR / "model"
REPORT_DIR = OUTPUT_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

HELD_OUT = "DoS Hulk"
SEED = 42

# Controlled training size for laptop RAM safety.
# This is a training cap, NOT test data.
MAX_ROWS = 500_000

# Random Forest settings.
N_ESTIMATORS = 300
MAX_DEPTH = 24
MIN_SAMPLES_LEAF = 2
N_JOBS = -1

CLASS_NAMES = [
    "BENIGN",
    "Bot",
    "DDoS",
    "DoS GoldenEye",
    "DoS Hulk",
    "DoS Slowhttptest",
    "DoS slowloris",
    "FTP-Patator",
    "Heartbleed",
    "Infiltration",
    "PortScan",
    "SSH-Patator",
    "Web Attack – Brute Force",
    "Web Attack – Sql Injection",
    "Web Attack – XSS",
]

TRAINING_CLASS_NAMES = [
    x for x in CLASS_NAMES
    if x != HELD_OUT
]

def normalize_label(x):
    if pd.isna(x):
        return None

    s = str(x).strip()

    replacements = {
        "Web Attack - Brute Force": "Web Attack – Brute Force",
        "Web Attack - Sql Injection": "Web Attack – Sql Injection",
        "Web Attack - XSS": "Web Attack – XSS",
    }

    return replacements.get(s, s)

def find_label_column(df):
    for c in ["Label", "label", "attack_cat", "Attack", "attack"]:
        if c in df.columns:
            return c
    raise RuntimeError("Label column not found")

print("=" * 70)
print("V7 RANDOM FOREST TRAINER")
print("=" * 70)

print("")
print("[1] Safety checks")

if not TRAIN_DIR.exists():
    raise RuntimeError(f"Training directory missing: {TRAIN_DIR}")

if not SCHEMA_PATH.exists():
    raise RuntimeError(f"Feature schema missing: {SCHEMA_PATH}")

print("[PASS] Training directory exists")
print("[PASS] Feature schema exists")

print("")
print("[2] Loading feature schema")

schema = json.loads(
    SCHEMA_PATH.read_text(encoding="utf-8-sig")
)

feature_order = (
    schema.get("feature_names")
    or schema.get("features")
    or schema.get("feature_order")
)

if feature_order is None:
    raise RuntimeError("Feature order not found in schema")

if len(feature_order) != 78:
    raise RuntimeError(
        f"Expected 78 CICIDS2017 features, found {len(feature_order)}"
    )

print("[PASS] Feature count:", len(feature_order))

print("")
print("[3] Loading training data")
print("DoS Hulk will be excluded.")
print("Test data will NOT be read.")
print("Validation data will NOT be read.")

files = sorted(TRAIN_DIR.glob("*.parquet"))

if not files:
    raise RuntimeError("No training parquet files found")

rng = np.random.default_rng(SEED)

sample_frames = []
total_eligible = 0

for file in files:

    print("Reading:", file.name)

    df = pd.read_parquet(file)

    label_col = find_label_column(df)

    df["_ns_label"] = df[label_col].map(normalize_label)

    # Keep only known training classes.
    df = df[df["_ns_label"].isin(TRAINING_CLASS_NAMES)]

    total_eligible += len(df)

    if len(df) == 0:
        continue

    # Per-file proportional cap.
    remaining = MAX_ROWS - sum(len(x) for x in sample_frames)

    if remaining <= 0:
        break

    take = min(len(df), remaining)

    if len(df) > take:
        indices = rng.choice(
            len(df),
            size=take,
            replace=False
        )
        df = df.iloc[indices]

    sample_frames.append(
        df[feature_order + ["_ns_label"]]
    )

    if sum(len(x) for x in sample_frames) >= MAX_ROWS:
        break

if not sample_frames:
    raise RuntimeError("No eligible training rows found")

train_df = pd.concat(
    sample_frames,
    ignore_index=True
)

print("")
print("Eligible training rows available:", total_eligible)
print("Rows selected for Random Forest  :", len(train_df))

if len(train_df) < 100_000:
    raise RuntimeError(
        "Too few training rows selected for safe V7 training"
    )

print("")
print("[4] Preparing features")

X = train_df[feature_order].apply(
    pd.to_numeric,
    errors="coerce"
)

valid = np.isfinite(X.to_numpy()).all(axis=1)

X = X.loc[valid]
labels = train_df.loc[valid, "_ns_label"]

print("Invalid rows removed:", int((~valid).sum()))

if len(X) == 0:
    raise RuntimeError("No valid rows remaining")

X = X.to_numpy(dtype=np.float32)

label_encoder = LabelEncoder()

label_encoder.fit(TRAINING_CLASS_NAMES)

y = label_encoder.transform(labels)

print("")
print("Classes used for training:", len(label_encoder.classes_))

for i, name in enumerate(label_encoder.classes_):
    print(f"  {i}: {name}")

if len(label_encoder.classes_) != 14:
    raise RuntimeError(
        f"Expected 14 training classes, found {len(label_encoder.classes_)}"
    )

print("")
print("[PASS] DoS Hulk is excluded")
print("[PASS] 14 training classes verified")
print("[PASS] Validation untouched")
print("[PASS] Test untouched")

print("")
print("[5] Training Random Forest")
print("")
print("Trees            :", N_ESTIMATORS)
print("Maximum depth    :", MAX_DEPTH)
print("Minimum leaf     :", MIN_SAMPLES_LEAF)
print("Training rows    :", len(X))
print("Features         :", X.shape[1])
print("Random seed      :", SEED)
print("CPU workers      :", N_JOBS)
print("")

model = RandomForestClassifier(
    n_estimators=N_ESTIMATORS,
    max_depth=MAX_DEPTH,
    min_samples_leaf=MIN_SAMPLES_LEAF,
    class_weight="balanced_subsample",
    random_state=SEED,
    n_jobs=N_JOBS,
    bootstrap=True,
)

model.fit(X, y)

print("")
print("[PASS] Random Forest training completed")

model_path = MODEL_DIR / "random_forest.joblib"
encoder_path = MODEL_DIR / "label_encoder.joblib"

joblib.dump(model, model_path, compress=3)
joblib.dump(label_encoder, encoder_path)

report = {
    "version": "V7",
    "architecture": "Random Forest",
    "dataset": "CICIDS2017",
    "held_out_attack": HELD_OUT,
    "training_rows_available": int(total_eligible),
    "training_rows_selected": int(len(X)),
    "features": int(X.shape[1]),
    "classes": int(len(label_encoder.classes_)),
    "class_names": label_encoder.classes_.tolist(),
    "n_estimators": N_ESTIMATORS,
    "max_depth": MAX_DEPTH,
    "min_samples_leaf": MIN_SAMPLES_LEAF,
    "class_weight": "balanced_subsample",
    "random_seed": SEED,
    "validation_used_for_training": False,
    "test_used_for_training": False,
    "external_dataset_used": False,
    "safety": {
        "training_performed": True,
        "previous_versions_modified": False,
        "dataset_modified": False,
        "version_deleted": False
    }
}

report_path = REPORT_DIR / "training_report.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("")
print("Model saved:")
print(model_path)

print("")
print("Training report saved:")
print(report_path)

print("")
print("=" * 70)
print("V7 TRAINING COMPLETE")
print("V1-V6 PRESERVED")
print("VALIDATION NOT USED")
print("TEST NOT USED")
print("NO DATASET MODIFICATION")
print("NO VERSION DELETION")
print("=" * 70)
