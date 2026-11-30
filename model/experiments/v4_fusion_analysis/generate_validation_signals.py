from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import sys

PROJECT_ROOT = Path.cwd()

V2_ROOT = PROJECT_ROOT / "model" / "experiments" / "zero_day_2epoch"
CHECKPOINT = V2_ROOT / "checkpoints" / "best_model.pt"
MEAN_PATH = V2_ROOT / "feature_mean.npy"
STD_PATH = V2_ROOT / "feature_std.npy"
SCHEMA_PATH = V2_ROOT / "feature_schema.json"

OUT_ROOT = PROJECT_ROOT / "model" / "experiments" / "v4_fusion_analysis"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

OUT_NPY = OUT_ROOT / "validation_cnn_signals.npz"
OUT_META = OUT_ROOT / "metadata.json"

DATA_ROOT = PROJECT_ROOT / "data" / "preprocessed" / "cicids2017"

print("=" * 60)
print("V4 STEP 2B - FROZEN V2 VALIDATION INFERENCE")
print("=" * 60)

for p in [CHECKPOINT, MEAN_PATH, STD_PATH, SCHEMA_PATH]:
    if not p.exists():
        raise FileNotFoundError(f"Missing required artifact: {p}")

print("[PASS] V2 checkpoint exists")
print("[PASS] V2 normalization exists")
print("[PASS] V2 schema exists")

sys.path.insert(0, str(PROJECT_ROOT))

from model.models.hybrid_neuroshield import build_model

with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
    schema = json.load(f)

features = schema["feature_names"]
feature_count = len(features)

mean = np.load(MEAN_PATH).astype(np.float32)
std = np.load(STD_PATH).astype(np.float32)
std = np.where(std == 0, 1.0, std)

print(f"[INFO] Feature count: {feature_count}")

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

num_classes = 14

model = build_model(
    dataset_name="cicids2017",
    num_classes=num_classes,
    use_lstm=False
)

state_dict = checkpoint.get("model_state_dict", checkpoint)
model.load_state_dict(state_dict)
model.eval()

print("[PASS] Frozen V2 checkpoint loaded")
print("[PASS] No training mode enabled")

# ------------------------------------------------------------------
# Find validation parquet files
# ------------------------------------------------------------------

validation_root = DATA_ROOT / "validation"

files = sorted(validation_root.rglob("*.parquet"))

if not files:
    raise RuntimeError(f"No validation parquet files found under {validation_root}")

print(f"[INFO] Validation parquet files: {len(files)}")

all_reconstruction = []
all_max_probability = []
all_benign_probability = []
all_predicted_class = []
all_binary_label = []

BENIGN_INDEX = 0
BATCH_SIZE = 2048

rows_processed = 0

for file_index, path in enumerate(files, start=1):

    df = pd.read_parquet(path)

    if "Label" not in df.columns:
        raise RuntimeError(f"Label column missing: {path}")

    missing = [f for f in features if f not in df.columns]
    if missing:
        raise RuntimeError(
            f"Missing V2 features in {path.name}: {missing}"
        )

    # Binary zero-day label:
    # 0 = BENIGN
    # 1 = DoS Hulk
    labels = (
        df["Label"]
        .astype(str)
        .str.strip()
        .eq("DoS Hulk")
        .astype(np.int8)
        .to_numpy()
    )

    X = df[features].apply(
        pd.to_numeric,
        errors="coerce"
    ).to_numpy(dtype=np.float32)

    if not np.isfinite(X).all():
        raise RuntimeError(
            f"Non-finite values detected in {path}"
        )

    X = (X - mean) / std

    for start in range(0, len(X), BATCH_SIZE):

        xb = torch.from_numpy(
            X[start:start + BATCH_SIZE]
        )

        with torch.no_grad():
            output = model(xb)

            logits = output["logits"]
            reconstruction = output["reconstruction"]

            probabilities = torch.softmax(logits, dim=1)

            max_probability, predicted_class = torch.max(
                probabilities,
                dim=1
            )

            benign_probability = probabilities[:, BENIGN_INDEX]

            reconstruction_error = torch.mean(
                (reconstruction - xb) ** 2,
                dim=1
            )

        all_reconstruction.append(
            reconstruction_error.cpu().numpy()
        )

        all_max_probability.append(
            max_probability.cpu().numpy()
        )

        all_benign_probability.append(
            benign_probability.cpu().numpy()
        )

        all_predicted_class.append(
            predicted_class.cpu().numpy()
        )

        all_binary_label.append(labels[start:start + BATCH_SIZE])

    rows_processed += len(df)

    if file_index % 10 == 0 or file_index == len(files):
        print(
            f"[INFO] Files {file_index}/{len(files)} | "
            f"Rows processed: {rows_processed:,}"
        )

reconstruction = np.concatenate(all_reconstruction)
max_probability = np.concatenate(all_max_probability)
benign_probability = np.concatenate(all_benign_probability)
predicted_class = np.concatenate(all_predicted_class)
binary_label = np.concatenate(all_binary_label)

np.savez_compressed(
    OUT_NPY,
    reconstruction_error=reconstruction.astype(np.float32),
    max_probability=max_probability.astype(np.float32),
    benign_probability=benign_probability.astype(np.float32),
    predicted_class=predicted_class.astype(np.int16),
    binary_label=binary_label.astype(np.int8),
)

metadata = {
    "experiment": "NeuroShield V4 Fusion Analysis",
    "source_model": "CICIDS2017 DoS Hulk True Zero-Day V2",
    "checkpoint": str(CHECKPOINT),
    "dataset": "CICIDS2017",
    "split": "validation_only",
    "feature_count": feature_count,
    "rows": int(len(reconstruction)),
    "training_performed": False,
    "checkpoint_modified": False,
    "test_data_used": False,
    "dataset_modified": False,
    "signals": [
        "reconstruction_error",
        "max_probability",
        "benign_probability",
        "predicted_class",
        "binary_label"
    ]
}

with open(OUT_META, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print()
print("=" * 60)
print("V4 STEP 2B COMPLETE")
print("=" * 60)
print(f"Rows: {len(reconstruction):,}")
print(f"BENIGN: {(binary_label == 0).sum():,}")
print(f"DoS Hulk: {(binary_label == 1).sum():,}")
print(f"Reconstruction mean: {reconstruction.mean():.6f}")
print(f"Max probability mean: {max_probability.mean():.6f}")
print(f"BENIGN probability mean: {benign_probability.mean():.6f}")
print(f"Output: {OUT_NPY}")
print(f"Metadata: {OUT_META}")
print()
print("NO TRAINING")
print("V2 CHECKPOINT NOT MODIFIED")
print("TEST DATA NOT USED")
print("DATASET NOT MODIFIED")
print("=" * 60)
