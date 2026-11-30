from pathlib import Path
import numpy as np
import pandas as pd
import json

ROOT = Path.cwd()

SIGNAL_FILE = ROOT / "model" / "experiments" / "v4_fusion_analysis" / "validation_cnn_signals.npz"
OUT_DIR = ROOT / "model" / "experiments" / "v4_fusion_analysis"
OUT_CSV = OUT_DIR / "fusion_validation_results.csv"
OUT_JSON = OUT_DIR / "fusion_validation_summary.json"

print("=" * 60)
print("NEUROSHIELD V4 - STEP 3")
print("VALIDATION-ONLY CNN + ANOMALY FUSION SEARCH")
print("=" * 60)

if not SIGNAL_FILE.exists():
    raise FileNotFoundError(SIGNAL_FILE)

data = np.load(SIGNAL_FILE)

recon = data["reconstruction_error"]
max_prob = data["max_probability"]
benign_prob = data["benign_probability"]
predicted = data["predicted_class"]
labels = data["binary_label"]

# Exact evaluation population used by V2:
# BENIGN + DoS Hulk only.
mask = (labels == 0) | (labels == 1)

recon = recon[mask]
max_prob = max_prob[mask]
benign_prob = benign_prob[mask]
predicted = predicted[mask]
labels = labels[mask]

print(f"[INFO] Selected rows: {len(labels):,}")
print(f"[INFO] BENIGN: {(labels == 0).sum():,}")
print(f"[INFO] DoS Hulk: {(labels == 1).sum():,}")

def metrics(pred):
    pred = pred.astype(np.int8)

    tn = int(((labels == 0) & (pred == 0)).sum())
    fp = int(((labels == 0) & (pred == 1)).sum())
    fn = int(((labels == 1) & (pred == 0)).sum())
    tp = int(((labels == 1) & (pred == 1)).sum())

    accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)

    f1 = (
        2 * precision * recall / max(1e-12, precision + recall)
    )

    specificity = tn / max(1, tn + fp)
    fpr = fp / max(1, tn + fp)

    balanced = (recall + specificity) / 2

    return {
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

results = []

# ------------------------------------------------------------
# A. Reconstruction-only reference
# ------------------------------------------------------------

recon_thresholds = np.arange(
    0.25,
    10.01,
    0.25
)

for t in recon_thresholds:
    pred = recon >= t
    m = metrics(pred)

    results.append({
        "method": "reconstruction_only",
        "reconstruction_threshold": float(t),
        "cnn_nonbenign_threshold": np.nan,
        **m
    })

# ------------------------------------------------------------
# B. CNN non-BENIGN confidence only
# ------------------------------------------------------------

cnn_thresholds = np.arange(
    0.50,
    1.001,
    0.025
)

cnn_nonbenign = 1.0 - benign_prob

for t in cnn_thresholds:
    pred = cnn_nonbenign >= t
    m = metrics(pred)

    results.append({
        "method": "cnn_nonbenign_only",
        "reconstruction_threshold": np.nan,
        "cnn_nonbenign_threshold": float(t),
        **m
    })

# ------------------------------------------------------------
# C. OR fusion
# ------------------------------------------------------------

for rt in recon_thresholds:
    anomaly = recon >= rt

    for ct in cnn_thresholds:
        cnn_attack = cnn_nonbenign >= ct

        pred = anomaly | cnn_attack
        m = metrics(pred)

        results.append({
            "method": "OR_fusion",
            "reconstruction_threshold": float(rt),
            "cnn_nonbenign_threshold": float(ct),
            **m
        })

# ------------------------------------------------------------
# D. AND fusion
# ------------------------------------------------------------

for rt in recon_thresholds:
    anomaly = recon >= rt

    for ct in cnn_thresholds:
        cnn_attack = cnn_nonbenign >= ct

        pred = anomaly & cnn_attack
        m = metrics(pred)

        results.append({
            "method": "AND_fusion",
            "reconstruction_threshold": float(rt),
            "cnn_nonbenign_threshold": float(ct),
            **m
        })

df = pd.DataFrame(results)

df.to_csv(OUT_CSV, index=False)

# ------------------------------------------------------------
# Best results
# ------------------------------------------------------------

best_f1 = df.sort_values(
    "f1",
    ascending=False
).iloc[0]

best_balanced = df.sort_values(
    "balanced_accuracy",
    ascending=False
).iloc[0]

best_precision = df.sort_values(
    "precision",
    ascending=False
).iloc[0]

best_recall = df.sort_values(
    "recall",
    ascending=False
).iloc[0]

targets = df[
    (df["precision"] > 0.80) &
    (df["recall"] > 0.80) &
    (df["f1"] > 0.80) &
    (df["balanced_accuracy"] > 0.80)
]

targets_low_fpr = targets[
    targets["fpr"] <= 0.05
].sort_values(
    "f1",
    ascending=False
)

summary = {
    "experiment": "NeuroShield V4 validation fusion analysis",
    "source": "Frozen V2 checkpoint",
    "test_used": False,
    "training_performed": False,
    "rows": int(len(labels)),
    "benign": int((labels == 0).sum()),
    "dos_hulk": int((labels == 1).sum()),
    "best_f1": best_f1.to_dict(),
    "best_balanced_accuracy": best_balanced.to_dict(),
    "best_precision": best_precision.to_dict(),
    "best_recall": best_recall.to_dict(),
    "target_all_four_above_80_count": int(len(targets)),
    "target_all_four_above_80_fpr_le_5_count": int(len(targets_low_fpr)),
}

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, default=float)

print()
print("=" * 60)
print("BEST F1")
print("=" * 60)
print(best_f1.to_string())

print()
print("=" * 60)
print("BEST BALANCED ACCURACY")
print("=" * 60)
print(best_balanced.to_string())

print()
print("=" * 60)
print("BEST PRECISION")
print("=" * 60)
print(best_precision.to_string())

print()
print("=" * 60)
print("BEST RECALL")
print("=" * 60)
print(best_recall.to_string())

print()
print("=" * 60)
print("ALL FOUR TARGETS >80%")
print("=" * 60)

if len(targets) == 0:
    print("NONE FOUND")

    print()
    print("Best candidates with FPR <= 5%:")
    print(
        df[df["fpr"] <= 0.05]
        .sort_values("f1", ascending=False)
        .head(10)[[
            "method",
            "reconstruction_threshold",
            "cnn_nonbenign_threshold",
            "precision",
            "recall",
            "f1",
            "balanced_accuracy",
            "fpr"
        ]]
        .to_string(index=False)
    )
else:
    print(
        targets.sort_values(
            "f1",
            ascending=False
        ).head(20)[[
            "method",
            "reconstruction_threshold",
            "cnn_nonbenign_threshold",
            "precision",
            "recall",
            "f1",
            "balanced_accuracy",
            "fpr"
        ]].to_string(index=False)
    )

print()
print("=" * 60)
print("OUTPUT FILES")
print("=" * 60)
print(OUT_CSV)
print(OUT_JSON)

print()
print("NO TRAINING")
print("V2 CHECKPOINT NOT MODIFIED")
print("TEST DATA NOT USED")
print("DATASET NOT MODIFIED")
print("=" * 60)
