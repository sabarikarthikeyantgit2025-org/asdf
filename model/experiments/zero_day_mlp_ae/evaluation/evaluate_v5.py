from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
EXP = ROOT / "model" / "experiments" / "zero_day_mlp_ae"

DATA_ROOT = ROOT / "data" / "preprocessed" / "cicids2017"
VAL_ROOT = DATA_ROOT / "validation"
TEST_ROOT = DATA_ROOT / "test"

CHECKPOINT = EXP / "checkpoints" / "best_model.pt"
MEAN_PATH = EXP / "feature_mean.npy"
STD_PATH = EXP / "feature_std.npy"
SCHEMA_PATH = EXP / "feature_schema.json"

EVAL_DIR = EXP / "evaluation"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

ATTACK_NAME = "DoS Hulk"
BENIGN_NAME = "BENIGN"
INPUT_DIM = 78
NUM_CLASSES = 14
BATCH_SIZE = 2048
DEVICE = torch.device("cpu")


# ============================================================
# EXACT V5 MODEL — COPIED FROM TRAINER ARCHITECTURE
# ============================================================

class MLPEncoder(nn.Module):
    def __init__(self, input_dim=78):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
        )

    def forward(self, x):
        return self.network(x)


class Autoencoder(nn.Module):
    def __init__(self, input_dim=78):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
        )

        self.decoder = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return latent, reconstruction


class V5Model(nn.Module):
    def __init__(self, input_dim=78, num_classes=14):
        super().__init__()

        self.classifier = MLPEncoder(input_dim)
        self.classifier_head = nn.Linear(64, num_classes)
        self.autoencoder = Autoencoder(input_dim)

    def forward(self, x):
        classification_latent = self.classifier(x)
        logits = self.classifier_head(classification_latent)

        ae_latent, reconstruction = self.autoencoder(x)

        return logits, reconstruction


# ============================================================
# SAFETY CHECKS
# ============================================================

print("=" * 70)
print("NEUROSHIELD V5")
print("MLP + AUTOENCODER TRUE ZERO-DAY EVALUATION")
print("=" * 70)

print("\n[1] Safety checks")

required = [
    ("V5 checkpoint", CHECKPOINT),
    ("V5 mean", MEAN_PATH),
    ("V5 std", STD_PATH),
    ("V5 schema", SCHEMA_PATH),
]

for name, path in required:
    if not path.exists():
        raise FileNotFoundError(f"{name} missing: {path}")
    print(f"[PASS] {name}")

print("[PASS] Test data will not be used for threshold selection")
print("[PASS] V2 checkpoint will not be modified")


# ============================================================
# LOAD ARTIFACTS
# ============================================================

print("\n[2] Loading artifacts")

mean = np.load(MEAN_PATH).astype(np.float32)
std = np.load(STD_PATH).astype(np.float32)

with open(SCHEMA_PATH, "r", encoding="utf-8-sig") as f:
    schema = json.load(f)

feature_order = schema.get("feature_names") or schema.get("features") or schema.get("feature_order")

if feature_order is None:
    raise RuntimeError("Could not find feature_order/features in V5 schema")

if len(feature_order) != INPUT_DIM:
    raise RuntimeError(
        f"Expected {INPUT_DIM} features, found {len(feature_order)}"
    )

if mean.shape != (INPUT_DIM,):
    raise RuntimeError(f"Invalid mean shape: {mean.shape}")

if std.shape != (INPUT_DIM,):
    raise RuntimeError(f"Invalid std shape: {std.shape}")

if not np.all(np.isfinite(mean)):
    raise RuntimeError("Mean contains non-finite values")

if not np.all(np.isfinite(std)):
    raise RuntimeError("Std contains non-finite values")

if np.any(std == 0):
    raise RuntimeError("Std contains zero values")

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False,
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    state_dict = checkpoint["state_dict"]
else:
    state_dict = checkpoint

model = V5Model(
    input_dim=INPUT_DIM,
    num_classes=NUM_CLASSES,
).to(DEVICE)

model.load_state_dict(state_dict, strict=True)
model.eval()

print("[PASS] Exact V5 architecture loaded")
print("[PASS] V5 checkpoint weights loaded")
print(f"[INFO] Checkpoint: {CHECKPOINT}")
print(f"[INFO] Size: {CHECKPOINT.stat().st_size:,} bytes")


# ============================================================
# DATA HELPERS
# ============================================================

def get_label_column(columns):
    candidates = ["Label", "label"]

    for candidate in candidates:
        if candidate in columns:
            return candidate

    raise RuntimeError(
        f"Label column not found. Columns include: {list(columns)}"
    )


def load_selected_rows(root):
    scores = []
    labels = []

    files = sorted(root.glob("*.parquet"))

    if not files:
        raise RuntimeError(f"No parquet files found: {root}")

    print(f"[INFO] Scanning {len(files)} parquet files: {root}")

    for file_path in files:
        table = pq.read_table(file_path)
        df = table.to_pandas()

        label_col = get_label_column(df.columns)

        mask = (
            (df[label_col] == BENIGN_NAME)
            | (df[label_col] == ATTACK_NAME)
        )

        selected = df.loc[mask]

        if selected.empty:
            continue

        missing = [c for c in feature_order if c not in selected.columns]

        if missing:
            raise RuntimeError(
                f"Missing features in {file_path.name}: {missing}"
            )

        x = selected[feature_order].apply(
            pd.to_numeric,
            errors="coerce",
        ).to_numpy(dtype=np.float32)

        y = (
            selected[label_col].astype(str).to_numpy()
            == ATTACK_NAME
        ).astype(np.int64)

        finite_mask = np.isfinite(x).all(axis=1)

        x = x[finite_mask]
        y = y[finite_mask]

        if len(x) == 0:
            continue

        x = (x - mean) / std

        for start in range(0, len(x), BATCH_SIZE):
            batch = torch.from_numpy(
                x[start:start + BATCH_SIZE]
            ).to(DEVICE)

            with torch.no_grad():
                _, reconstruction = model(batch)

            mse = torch.mean(
                (reconstruction - batch) ** 2,
                dim=1,
            )

            scores.extend(
                mse.cpu().numpy().astype(np.float64)
            )

        labels.extend(y.tolist())

    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)

    return scores, labels


# ============================================================
# METRICS
# ============================================================

def binary_metrics(scores, labels, threshold):
    pred = (scores >= threshold).astype(np.int64)

    tp = int(((pred == 1) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())

    total = len(labels)

    accuracy = (tp + tn) / total if total else 0.0

    precision = (
        tp / (tp + fp)
        if (tp + fp)
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn)
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    fpr = (
        fp / (fp + tn)
        if (fp + tn)
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp)
        else 0.0
    )

    balanced_accuracy = (
        (recall + specificity) / 2
    )

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced_accuracy),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


# ============================================================
# VALIDATION
# ============================================================

print("\n[3] Validation evaluation")
print("Only BENIGN + DoS Hulk")
print("DoS Hulk was excluded from training")

val_scores, val_labels = load_selected_rows(VAL_ROOT)

print(f"[INFO] Validation rows: {len(val_labels):,}")
print(
    f"[INFO] BENIGN: {(val_labels == 0).sum():,}"
)
print(
    f"[INFO] DoS Hulk: {(val_labels == 1).sum():,}"
)

if len(val_labels) != 376034:
    print(
        f"[WARNING] Expected 376,034 rows, "
        f"found {len(val_labels):,}"
    )

# Threshold sweep matching V2 methodology.
thresholds = np.arange(
    0.25,
    10.0001,
    0.25,
)

rows = []

for threshold in thresholds:
    rows.append(
        binary_metrics(
            val_scores,
            val_labels,
            threshold,
        )
    )

sweep = pd.DataFrame(rows)

best_idx = sweep["f1"].idxmax()
best = sweep.loc[best_idx].to_dict()

fpr_limit = 0.05
eligible = sweep[sweep["fpr"] <= fpr_limit]

if len(eligible):
    best_fpr5 = eligible.loc[
        eligible["f1"].idxmax()
    ].to_dict()
else:
    best_fpr5 = None

print("\n[4] Best validation result")

for key in [
    "threshold",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "fpr",
    "specificity",
    "balanced_accuracy",
    "tp",
    "tn",
    "fp",
    "fn",
]:
    print(f"{key:20s}: {best[key]}")

if best_fpr5 is not None:
    print("\n[5] Best validation F1 with FPR <= 5%")
    for key in [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "fpr",
        "specificity",
        "balanced_accuracy",
        "tp",
        "tn",
        "fp",
        "fn",
    ]:
        print(f"{key:20s}: {best_fpr5[key]}")


# ============================================================
# SAVE VALIDATION ARTIFACTS
# ============================================================

np.save(
    EVAL_DIR / "validation_reconstruction_scores.npy",
    val_scores,
)

np.save(
    EVAL_DIR / "validation_binary_labels.npy",
    val_labels,
)

sweep.to_csv(
    EVAL_DIR / "validation_threshold_sweep.csv",
    index=False,
)


# ============================================================
# UNTOUCHED TEST
# ============================================================

selected_threshold = float(best["threshold"])

print("\n[6] Untouched test evaluation")
print(f"[INFO] Selected threshold: {selected_threshold}")
print("[PASS] Threshold selected from validation only")

test_scores, test_labels = load_selected_rows(TEST_ROOT)

print(f"[INFO] Test rows: {len(test_labels):,}")
print(
    f"[INFO] BENIGN: {(test_labels == 0).sum():,}"
)
print(
    f"[INFO] DoS Hulk: {(test_labels == 1).sum():,}"
)

test_metrics = binary_metrics(
    test_scores,
    test_labels,
    selected_threshold,
)

print("\n[7] FINAL V5 TRUE ZERO-DAY TEST")

for key in [
    "threshold",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "fpr",
    "specificity",
    "balanced_accuracy",
    "tp",
    "tn",
    "fp",
    "fn",
]:
    print(f"{key:20s}: {test_metrics[key]}")


# ============================================================
# SAVE TEST ARTIFACTS + METADATA
# ============================================================

np.save(
    EVAL_DIR / "test_reconstruction_scores.npy",
    test_scores,
)

np.save(
    EVAL_DIR / "test_binary_labels.npy",
    test_labels,
)

metadata = {
    "model_version": "V5",
    "model_name": "MLP + Autoencoder",
    "architecture": {
        "classifier": "MLP 78-256-128-64",
        "classifier_head": "64-14",
        "autoencoder": "78-128-64-32-64-128-78",
        "dropout": 0.20,
        "latent_dimension": 32,
        "cnn": False,
        "lstm": False,
        "attention": False,
    },
    "dataset": "CICIDS2017",
    "experiment": "TRUE_ZERO_DAY_DOS_HULK",
    "held_out_attack": ATTACK_NAME,
    "training_attack_excluded": True,
    "validation_threshold_selection": True,
    "test_used_for_threshold_selection": False,
    "external_dataset_used_for_training": False,
    "threshold_selection": best,
    "best_validation_fpr_le_5": best_fpr5,
    "test_metrics": test_metrics,
    "validation_rows": int(len(val_labels)),
    "test_rows": int(len(test_labels)),
    "validation_benign": int((val_labels == 0).sum()),
    "validation_dos_hulk": int((val_labels == 1).sum()),
    "test_benign": int((test_labels == 0).sum()),
    "test_dos_hulk": int((test_labels == 1).sum()),
    "checkpoint": str(CHECKPOINT),
    "checkpoint_size_bytes": int(CHECKPOINT.stat().st_size),
    "feature_count": INPUT_DIM,
    "device": str(DEVICE),
    "test_status": "UNTOUCHED_TEST",
    "training_performed": False,
}

with open(
    EVAL_DIR / "evaluation_metadata.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        metadata,
        f,
        indent=2,
    )

comparison = {
    "model_version": "V5",
    "attack": ATTACK_NAME,
    "validation": best,
    "test": test_metrics,
}

with open(
    EVAL_DIR / "evaluation_comparison.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        comparison,
        f,
        indent=2,
    )


# ============================================================
# FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("V5 TRUE ZERO-DAY EVALUATION COMPLETE")
print("=" * 70)

print(f"Validation threshold : {selected_threshold}")
print(f"Test accuracy        : {test_metrics['accuracy']:.6f}")
print(f"Test precision       : {test_metrics['precision']:.6f}")
print(f"Test recall          : {test_metrics['recall']:.6f}")
print(f"Test F1              : {test_metrics['f1']:.6f}")
print(f"Test FPR             : {test_metrics['fpr']:.6f}")
print(
    f"Test balanced acc.   : "
    f"{test_metrics['balanced_accuracy']:.6f}"
)

print("")
print("[PASS] Validation used for threshold selection")
print("[PASS] Test remained untouched during threshold selection")
print("[PASS] V5 checkpoint preserved")
print("[PASS] V2 checkpoint preserved")
print("[PASS] Source datasets preserved")
print("[PASS] No training performed")
print("=" * 70)



