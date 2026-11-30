import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(r"C:\Users\ADMIN\Downloads\NeuroShield_Dataset_Collector\NeuroShield_Dataset_Collector")

EXP = ROOT / "model" / "experiments" / "zero_day_2epoch"
EVAL = EXP / "evaluation"

DATA_ROOT = ROOT / "data" / "preprocessed" / "cicids2017"

VAL_ROOT = DATA_ROOT / "validation"
TEST_ROOT = DATA_ROOT / "test"

CHECKPOINT = EXP / "checkpoints" / "best_model.pt"
MEAN_PATH = EXP / "feature_mean.npy"
STD_PATH = EXP / "feature_std.npy"
SCHEMA_PATH = EXP / "feature_schema.json"

sys.path.insert(0, str(ROOT))

from model.models.hybrid_neuroshield import build_model


HELD_OUT_ATTACK = "DoS Hulk"
BENIGN = "BENIGN"
BATCH_SIZE = 2048


def load_schema():
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)

    if isinstance(schema, dict):
        for key in ["feature_names", "features", "columns"]:
            if key in schema:
                return schema[key]

    if isinstance(schema, list):
        return schema

    raise RuntimeError("Unable to determine feature names from feature_schema.json")


def find_parquets(root):
    files = sorted(root.rglob("*.parquet"))
    if not files:
        raise RuntimeError(f"No parquet files found: {root}")
    return files


def load_model():
    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False
    )

    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model_state_dict")
        if state_dict is None:
            state_dict = checkpoint.get("state_dict")
    else:
        state_dict = checkpoint

    if state_dict is None:
        raise RuntimeError("Could not find model state_dict in checkpoint.")

    # The zero-day experiment has 14 known training classes.
    model = build_model(
        dataset_name="cicids2017",
        num_classes=14,
        use_lstm=False
    )

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    return model


def reconstruction_scores(model, root, feature_names, mean, std, label_filter):
    files = find_parquets(root)

    scores = []
    labels = []

    total_rows = 0
    selected_rows = 0

    print(f"Scanning: {root}")
    print(f"Parquet files: {len(files)}")

    with torch.no_grad():
        for idx, path in enumerate(files, 1):

            df = pd.read_parquet(path)

            if "Label" not in df.columns:
                raise RuntimeError(f"Label column missing: {path}")

            available = [c for c in feature_names if c in df.columns]

            missing = [c for c in feature_names if c not in df.columns]

            if missing:
                raise RuntimeError(
                    f"Missing {len(missing)} features in {path.name}: {missing[:10]}"
                )

            # Keep exact checkpoint feature order.
            x = df[feature_names].apply(
                pd.to_numeric,
                errors="coerce"
            )

            x = x.replace([np.inf, -np.inf], np.nan)

            # The preprocessed CICIDS2017 representation should be finite.
            if x.isna().any().any():
                raise RuntimeError(
                    f"NaN/inf detected after feature conversion in {path}"
                )

            y = df["Label"].astype(str)

            total_rows += len(df)

            mask = np.ones(len(df), dtype=bool)

            if label_filter is not None:
                mask &= y.isin(label_filter).to_numpy()

            if not mask.any():
                continue

            x = x.loc[mask]
            y = y.loc[mask]

            arr = x.to_numpy(dtype=np.float32)

            # Exact checkpoint normalization.
            arr = (arr - mean) / std

            for start in range(0, len(arr), BATCH_SIZE):
                batch = torch.from_numpy(
                    arr[start:start + BATCH_SIZE]
                )

                output = model(batch)

                reconstruction = output["reconstruction"]

                mse = torch.mean(
                    (reconstruction - batch) ** 2,
                    dim=1
                ).cpu().numpy()

                scores.append(mse)

            labels.extend(y.tolist())
            selected_rows += len(y)

            print(
                f"  [{idx}/{len(files)}] {path.name} "
                f"selected={selected_rows}"
            )

    if not scores:
        raise RuntimeError("No rows selected.")

    scores = np.concatenate(scores).astype(np.float32)
    labels = np.asarray(labels, dtype=object)

    if len(scores) != len(labels):
        raise RuntimeError(
            f"Score/label mismatch: {len(scores)} vs {len(labels)}"
        )

    return scores, labels, total_rows


def binary_labels(labels):
    # 0 = BENIGN
    # 1 = held-out DoS Hulk
    out = np.full(len(labels), -1, dtype=np.int8)

    out[labels == BENIGN] = 0
    out[labels == HELD_OUT_ATTACK] = 1

    return out


def calculate_metrics(scores, labels, threshold):
    pred = (scores >= threshold).astype(np.int8)

    tn = int(np.sum((labels == 0) & (pred == 0)))
    fp = int(np.sum((labels == 0) & (pred == 1)))
    fn = int(np.sum((labels == 1) & (pred == 0)))
    tp = int(np.sum((labels == 1) & (pred == 1)))

    total = tn + fp + fn + tp

    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    tpr = recall

    balanced = (tpr + specificity) / 2.0

    return {
        "threshold": float(threshold),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "specificity": specificity,
        "balanced_accuracy": balanced,
    }


def threshold_sweep(val_scores, val_labels):
    rows = []

    # Same style of threshold search used previously.
    thresholds = np.arange(
        0.25,
        10.0001,
        0.25,
        dtype=np.float64
    )

    for threshold in thresholds:
        metrics = calculate_metrics(
            val_scores,
            val_labels,
            threshold
        )
        rows.append(metrics)

    df = pd.DataFrame(rows)

    best_f1 = df.loc[df["f1"].idxmax()]

    fpr_limit = df[df["fpr"] <= 0.05]

    if len(fpr_limit):
        best_f1_fpr5 = fpr_limit.loc[
            fpr_limit["f1"].idxmax()
        ]
    else:
        best_f1_fpr5 = None

    return df, best_f1, best_f1_fpr5


print("=" * 70)
print("NEUROSHIELD STEP 13B")
print("2-EPOCH TRUE ZERO-DAY EVALUATION")
print("=" * 70)

print("\n[1] Safety checks")

if not CHECKPOINT.exists():
    raise RuntimeError(f"Checkpoint missing: {CHECKPOINT}")

if not MEAN_PATH.exists():
    raise RuntimeError(f"Mean missing: {MEAN_PATH}")

if not STD_PATH.exists():
    raise RuntimeError(f"Std missing: {STD_PATH}")

if not SCHEMA_PATH.exists():
    raise RuntimeError(f"Schema missing: {SCHEMA_PATH}")

print("[PASS] 2-epoch checkpoint found")
print("[PASS] Normalization artifacts found")
print("[PASS] Feature schema found")
print("[PASS] Original V1 checkpoint will not be modified")
print("[PASS] Test data will not be used for threshold selection")


print("\n[2] Loading artifacts")

feature_names = load_schema()

mean = np.load(MEAN_PATH).astype(np.float32)
std = np.load(STD_PATH).astype(np.float32)

if len(feature_names) != 78:
    raise RuntimeError(
        f"Expected 78 features, found {len(feature_names)}"
    )

if mean.shape != (78,):
    raise RuntimeError(f"Unexpected mean shape: {mean.shape}")

if std.shape != (78,):
    raise RuntimeError(f"Unexpected std shape: {std.shape}")

if not np.all(np.isfinite(mean)):
    raise RuntimeError("Mean contains non-finite values.")

if not np.all(np.isfinite(std)):
    raise RuntimeError("Std contains non-finite values.")

if np.any(std <= 0):
    raise RuntimeError("Std contains zero/negative values.")

model = load_model()

print("[PASS] Model loaded")
print("[PASS] Feature count:", len(feature_names))


print("\n[3] Generating VALIDATION scores")
print("Threshold selection uses BENIGN + DoS Hulk validation only.")
print("Test data is NOT used here.")

val_scores_all, val_labels_text, val_total = reconstruction_scores(
    model,
    VAL_ROOT,
    feature_names,
    mean,
    std,
    {BENIGN, HELD_OUT_ATTACK}
)

val_binary = binary_labels(val_labels_text)

valid_mask = val_binary >= 0

val_scores = val_scores_all[valid_mask]
val_labels = val_binary[valid_mask]

np.save(
    EVAL / "validation_reconstruction_scores.npy",
    val_scores
)

np.save(
    EVAL / "validation_binary_labels.npy",
    val_labels
)

print("\nValidation rows:")
print("  Total selected:", len(val_scores))
print("  BENIGN:", int(np.sum(val_labels == 0)))
print("  DoS Hulk:", int(np.sum(val_labels == 1)))

print("\nValidation score distribution:")
for p in [50, 90, 95, 99]:
    print(
        f"  P{p}: "
        f"{np.percentile(val_scores, p):.6f}"
    )

print(
    f"  Mean: {np.mean(val_scores):.6f}"
)
print(
    f"  Max:  {np.max(val_scores):.6f}"
)


print("\n[4] Validation threshold sweep")

sweep_df, best_f1, best_f1_fpr5 = threshold_sweep(
    val_scores,
    val_labels
)

sweep_df.to_csv(
    EVAL / "validation_threshold_sweep.csv",
    index=False
)

selected_threshold = float(best_f1["threshold"])

print("\nBEST VALIDATION F1")
print(
    f"Threshold : {best_f1['threshold']:.4f}"
)
print(
    f"Accuracy  : {best_f1['accuracy'] * 100:.4f}%"
)
print(
    f"Precision : {best_f1['precision'] * 100:.4f}%"
)
print(
    f"Recall    : {best_f1['recall'] * 100:.4f}%"
)
print(
    f"F1        : {best_f1['f1'] * 100:.4f}%"
)
print(
    f"FPR       : {best_f1['fpr'] * 100:.4f}%"
)
print(
    f"Balanced  : {best_f1['balanced_accuracy'] * 100:.4f}%"
)

if best_f1_fpr5 is not None:
    print("\nBEST VALIDATION F1 WITH FPR <= 5%")
    print(
        f"Threshold : {best_f1_fpr5['threshold']:.4f}"
    )
    print(
        f"Accuracy  : {best_f1_fpr5['accuracy'] * 100:.4f}%"
    )
    print(
        f"Precision : {best_f1_fpr5['precision'] * 100:.4f}%"
    )
    print(
        f"Recall    : {best_f1_fpr5['recall'] * 100:.4f}%"
    )
    print(
        f"F1        : {best_f1_fpr5['f1'] * 100:.4f}%"
    )
    print(
        f"FPR       : {best_f1_fpr5['fpr'] * 100:.4f}%"
    )


print("\n[5] Generating UNTOUCHED TEST scores")
print("No threshold selection is performed on test data.")

test_scores_all, test_labels_text, test_total = reconstruction_scores(
    model,
    TEST_ROOT,
    feature_names,
    mean,
    std,
    {BENIGN, HELD_OUT_ATTACK}
)

test_binary = binary_labels(test_labels_text)

valid_mask = test_binary >= 0

test_scores = test_scores_all[valid_mask]
test_labels = test_binary[valid_mask]

np.save(
    EVAL / "test_reconstruction_scores.npy",
    test_scores
)

np.save(
    EVAL / "test_binary_labels.npy",
    test_labels
)

print("\nTest rows:")
print("  Total selected:", len(test_scores))
print("  BENIGN:", int(np.sum(test_labels == 0)))
print("  DoS Hulk:", int(np.sum(test_labels == 1)))


print("\n[6] FINAL TEST EVALUATION")

final_metrics = calculate_metrics(
    test_scores,
    test_labels,
    selected_threshold
)

comparison = pd.DataFrame([
    {
        "model": "V1 - 1 Epoch / Threshold 2.25",
        "threshold": 2.25,
        "accuracy": 0.926208,
        "precision": 0.543887,
        "recall": 0.599960,
        "f1": 0.570549,
        "fpr": 0.044765,
        "specificity": 0.955235,
        "balanced_accuracy": 0.777597,
    },
    {
        "model": "V2 - 2 Epoch",
        **final_metrics,
    }
])

comparison.to_csv(
    EVAL / "v1_vs_v2_comparison.csv",
    index=False
)

metadata = {
    "experiment": "CICIDS2017 DoS Hulk True Zero-Day",
    "model": "CNN + Autoencoder",
    "epochs": 2,
    "held_out_attack": HELD_OUT_ATTACK,
    "feature_count": 78,
    "threshold_selection": "validation_only",
    "selected_threshold": selected_threshold,
    "validation_total_selected": int(len(val_scores)),
    "validation_benign": int(np.sum(val_labels == 0)),
    "validation_dos_hulk": int(np.sum(val_labels == 1)),
    "test_total_selected": int(len(test_scores)),
    "test_benign": int(np.sum(test_labels == 0)),
    "test_dos_hulk": int(np.sum(test_labels == 1)),
    "checkpoint": str(CHECKPOINT),
    "test_data_modified": False,
    "v1_checkpoint_modified": False,
}

with open(
    EVAL / "evaluation_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)


print("\n" + "=" * 70)
print("FINAL 2-EPOCH TEST RESULT")
print("=" * 70)

print(
    f"Threshold          : {final_metrics['threshold']:.4f}"
)
print(
    f"Accuracy           : {final_metrics['accuracy'] * 100:.4f}%"
)
print(
    f"Precision          : {final_metrics['precision'] * 100:.4f}%"
)
print(
    f"Recall             : {final_metrics['recall'] * 100:.4f}%"
)
print(
    f"F1 Score           : {final_metrics['f1'] * 100:.4f}%"
)
print(
    f"FPR                : {final_metrics['fpr'] * 100:.4f}%"
)
print(
    f"Specificity        : {final_metrics['specificity'] * 100:.4f}%"
)
print(
    f"Balanced Accuracy  : {final_metrics['balanced_accuracy'] * 100:.4f}%"
)

print("\nConfusion Matrix")
print(
    f"  TN: {final_metrics['TN']}"
)
print(
    f"  FP: {final_metrics['FP']}"
)
print(
    f"  FN: {final_metrics['FN']}"
)
print(
    f"  TP: {final_metrics['TP']}"
)

print("\nSaved:")
print(f"  {EVAL / 'validation_reconstruction_scores.npy'}")
print(f"  {EVAL / 'validation_threshold_sweep.csv'}")
print(f"  {EVAL / 'test_reconstruction_scores.npy'}")
print(f"  {EVAL / 'v1_vs_v2_comparison.csv'}")
print(f"  {EVAL / 'evaluation_metadata.json'}")

print("\nSTEP 13B COMPLETE")
print("NO TRAINING PERFORMED")
print("NO TEST THRESHOLD TUNING")
print("NO DATA MODIFIED")
print("V1 CHECKPOINT NOT MODIFIED")
print("=" * 70)
