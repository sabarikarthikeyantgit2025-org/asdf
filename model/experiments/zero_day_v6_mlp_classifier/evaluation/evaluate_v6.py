import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[4]

CHECKPOINT = PROJECT_ROOT / "model" / "experiments" / "zero_day_v6_mlp_classifier" / "checkpoints" / "best_model.pt"
PREPROCESSED = PROJECT_ROOT / "data" / "preprocessed" / "cicids2017"
SCHEMA_PATH = PROJECT_ROOT / "model" / "experiments" / "zero_day_v6_mlp_classifier" / "feature_schema.json"

OUTPUT_DIR = PROJECT_ROOT / "model" / "experiments" / "zero_day_v6_mlp_classifier" / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HELD_OUT = "DoS Hulk"

class_names_original = [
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

training_class_names = [x for x in class_names_original if x != HELD_OUT]
class_to_index = {name: i for i, name in enumerate(training_class_names)}

device = torch.device("cpu")

print("=" * 70)
print("V6 MLP CLASSIFIER ZERO-DAY EVALUATION")
print("=" * 70)

print("[1] Loading checkpoint...")
checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)

print("Architecture :", checkpoint.get("architecture"))
print("Input dim    :", checkpoint.get("input_dim"))
print("Num classes  :", checkpoint.get("num_classes"))
print("Held-out     :", checkpoint.get("held_out_attack"))
print("Class count  :", len(checkpoint.get("class_names", [])))

class MLPEncoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20)
        )

    def forward(self, x):
        return self.network(x)

class V6Model(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.classifier = MLPEncoder(input_dim)
        self.classifier_head = nn.Linear(64, num_classes)

    def forward(self, x):
        features = self.classifier(x)
        return self.classifier_head(features)

model = V6Model(
    checkpoint["input_dim"],
    checkpoint["num_classes"]
)

state_dict = checkpoint["model_state_dict"]

# V6 trainer stores the classifier MLP directly as network.*
# Map those keys into the evaluator's classifier.network.* structure.
if any(k.startswith("network.") for k in state_dict.keys()):
    state_dict = {
        (
            "classifier." + k
            if k.startswith("network.")
            else k
        ): v
        for k, v in state_dict.items()
    }

model.load_state_dict(state_dict)
model.eval()
model.to(device)

print("[PASS] Checkpoint loaded")
print("")

print("[2] Loading normalization...")
mean = np.load(
    PROJECT_ROOT / "model" / "experiments" / "zero_day_mlp_ae" / "feature_mean.npy"
)
std = np.load(
    PROJECT_ROOT / "model" / "experiments" / "zero_day_mlp_ae" / "feature_std.npy"
)

print("Mean shape:", mean.shape)
print("Std shape :", std.shape)
print("[PASS] V5/V6 validated normalization loaded")
print("")

schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8-sig"))
feature_order = (
    schema.get("feature_names")
    or schema.get("features")
    or schema.get("feature_order")
)

if feature_order is None:
    raise RuntimeError("Could not determine feature order from feature_schema.json")

print("Feature count:", len(feature_order))
print("[PASS] Feature schema loaded")
print("")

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
    candidates = ["Label", "label", "attack_cat", "Attack", "attack"]

    for c in candidates:
        if c in df.columns:
            return c

    raise RuntimeError("No label column found")

def evaluate_partition(partition):

    partition_path = PREPROCESSED / partition

    print("=" * 70)
    print(f"EVALUATING {partition.upper()}")
    print("=" * 70)

    files = sorted(partition_path.glob("*.parquet"))

    if not files:
        raise RuntimeError(f"No parquet files found in {partition_path}")

    all_scores = []
    all_labels = []

    total_rows = 0
    skipped_rows = 0

    for file in files:

        df = pd.read_parquet(file)

        label_col = find_label_column(df)

        labels = df[label_col].map(normalize_label)

        mask = labels.isin(["BENIGN", HELD_OUT])

        df = df.loc[mask]
        labels = labels.loc[mask]

        if len(df) == 0:
            continue

        missing = [f for f in feature_order if f not in df.columns]

        if missing:
            raise RuntimeError(
                f"Missing features in {file.name}: {missing[:10]}"
            )

        X = df[feature_order].apply(pd.to_numeric, errors="coerce")

        valid = np.isfinite(X.to_numpy()).all(axis=1)

        skipped_rows += int((~valid).sum())

        X = X.loc[valid]
        labels = labels.loc[valid]

        if len(X) == 0:
            continue

        X = X.to_numpy(dtype=np.float32)

        X = (X - mean.astype(np.float32)) / np.where(
            std.astype(np.float32) == 0,
            1.0,
            std.astype(np.float32)
        )

        with torch.no_grad():
            logits = model(
                torch.from_numpy(X).to(device)
            )

            probs = torch.softmax(logits, dim=1)

            # Zero-day score:
            # probability assigned to any known training attack class.
            #
            # BENIGN is class 0.
            # A high non-BENIGN probability indicates malicious behavior.
            malicious_probability = 1.0 - probs[:, 0]

        all_scores.append(
            malicious_probability.cpu().numpy()
        )

        all_labels.extend(
            [1 if x == HELD_OUT else 0 for x in labels]
        )

        total_rows += len(X)

    scores = np.concatenate(all_scores)
    labels = np.asarray(all_labels, dtype=np.int64)

    print("Rows evaluated :", len(labels))
    print("BENIGN rows    :", int((labels == 0).sum()))
    print("DoS Hulk rows  :", int((labels == 1).sum()))
    print("Skipped rows   :", skipped_rows)
    print("")

    return scores, labels

val_scores, val_labels = evaluate_partition("validation")

print("=" * 70)
print("VALIDATION THRESHOLD SEARCH")
print("=" * 70)

best = None

thresholds = np.linspace(0.01, 0.99, 99)

for threshold in thresholds:

    pred = (val_scores >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        val_labels,
        pred,
        labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(val_labels, pred)

    precision = precision_score(
        val_labels,
        pred,
        zero_division=0
    )

    recall = recall_score(
        val_labels,
        pred,
        zero_division=0
    )

    f1 = f1_score(
        val_labels,
        pred,
        zero_division=0
    )

    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    balanced = (recall + specificity) / 2.0

    # Primary selection: best F1.
    # Tie-break: lower FPR.
    candidate = {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    if (
        best is None
        or candidate["f1"] > best["f1"]
        or (
            candidate["f1"] == best["f1"]
            and candidate["fpr"] < best["fpr"]
        )
    ):
        best = candidate

print("Selected validation threshold:", best["threshold"])
print("")
print("Validation metrics:")
for key, value in best.items():
    print(f"{key:20s}: {value}")

threshold = best["threshold"]

print("")
print("=" * 70)
print("UNTOUCHED TEST EVALUATION")
print("=" * 70)

test_scores, test_labels = evaluate_partition("test")

test_pred = (test_scores >= threshold).astype(np.int64)

tn, fp, fn, tp = confusion_matrix(
    test_labels,
    test_pred,
    labels=[0, 1]
).ravel()

test_accuracy = accuracy_score(test_labels, test_pred)

test_precision = precision_score(
    test_labels,
    test_pred,
    zero_division=0
)

test_recall = recall_score(
    test_labels,
    test_pred,
    zero_division=0
)

test_f1 = f1_score(
    test_labels,
    test_pred,
    zero_division=0
)

test_fpr = fp / (fp + tn) if (fp + tn) else 0.0
test_specificity = tn / (tn + fp) if (tn + fp) else 0.0
test_balanced = (test_recall + test_specificity) / 2.0

results = {
    "version": "V6",
    "architecture": "MLP Classifier without Autoencoder",
    "dataset": "CICIDS2017",
    "evaluation_type": "TRUE_ZERO_DAY",
    "held_out_attack": HELD_OUT,
    "threshold_source": "validation_only",
    "threshold": float(threshold),

    "validation": best,

    "test": {
        "total": int(len(test_labels)),
        "benign": int((test_labels == 0).sum()),
        "dos_hulk": int((test_labels == 1).sum()),
        "accuracy": float(test_accuracy),
        "precision": float(test_precision),
        "recall": float(test_recall),
        "f1": float(test_f1),
        "fpr": float(test_fpr),
        "specificity": float(test_specificity),
        "balanced_accuracy": float(test_balanced),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    },

    "safety": {
        "training_performed": False,
        "test_used_for_threshold_selection": False,
        "dataset_modified": False,
        "checkpoint_modified": False,
        "previous_versions_modified": False,
        "version_deleted": False,
    }
}

report_path = OUTPUT_DIR / "v6_evaluation_report.json"

report_path.write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

print("")
print("=" * 70)
print("V6 FINAL TEST RESULTS")
print("=" * 70)

print(f"Threshold          : {threshold:.6f}")
print(f"Accuracy           : {test_accuracy * 100:.4f}%")
print(f"Precision          : {test_precision * 100:.4f}%")
print(f"Recall             : {test_recall * 100:.4f}%")
print(f"F1                 : {test_f1 * 100:.4f}%")
print(f"FPR                : {test_fpr * 100:.4f}%")
print(f"Specificity        : {test_specificity * 100:.4f}%")
print(f"Balanced Accuracy  : {test_balanced * 100:.4f}%")
print("")
print(f"TN                 : {tn}")
print(f"FP                 : {fp}")
print(f"FN                 : {fn}")
print(f"TP                 : {tp}")

print("")
print("Report saved:")
print(report_path)

print("")
print("=" * 70)
print("V6 EVALUATION COMPLETE")
print("READ ONLY EVALUATION")
print("NO TRAINING PERFORMED")
print("NO TEST-BASED THRESHOLD TUNING")
print("NO CHECKPOINT MODIFIED")
print("NO DATASET MODIFIED")
print("NO VERSION DELETED")
print("=" * 70)


