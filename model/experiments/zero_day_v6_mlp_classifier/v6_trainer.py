import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[3]
V6_ROOT = ROOT / "model" / "experiments" / "zero_day_v6_mlp_classifier"

DATA_ROOT = ROOT / "data" / "preprocessed" / "cicids2017"
SCHEMA_PATH = V6_ROOT / "feature_schema.json"
MEAN_PATH = V6_ROOT / "feature_mean.npy"
STD_PATH = V6_ROOT / "feature_std.npy"
CHECKPOINT_DIR = V6_ROOT / "checkpoints"
REPORT_DIR = V6_ROOT / "reports"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 2048
EPOCHS = 2
LR = 1e-3
WEIGHT_DECAY = 1e-4
HELD_OUT_ATTACK = "DoS Hulk"

torch.manual_seed(SEED)
np.random.seed(SEED)


class MLPClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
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

        self.classifier_head = nn.Linear(64, num_classes)

    def forward(self, x):
        features = self.network(x)
        return self.classifier_head(features)


def find_feature_column(columns):
    for name in ["Label", "label", "attack_cat"]:
        if name in columns:
            return name
    raise RuntimeError("Could not find target label column")


def load_schema():
    if not SCHEMA_PATH.exists():
        raise RuntimeError(f"Missing V6 feature schema: {SCHEMA_PATH}")

    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)

    feature_names = (
        schema.get("feature_names")
        or schema.get("features")
        or schema.get("feature_order")
    )

    if not feature_names or len(feature_names) != 78:
        raise RuntimeError("V6 requires exactly 78 CICIDS2017 features")

    return feature_names


def create_schema():
    source_schema = ROOT / "model" / "experiments" / "zero_day_mlp_ae" / "feature_schema.json"

    if not source_schema.exists():
        raise RuntimeError("V5 feature schema not found")

    with open(source_schema, "r", encoding="utf-8") as f:
        schema = json.load(f)

    feature_names = (
        schema.get("feature_names")
        or schema.get("features")
        or schema.get("feature_order")
    )

    if not feature_names or len(feature_names) != 78:
        raise RuntimeError("Source schema does not contain 78 features")

    output = {
        "project": "NeuroShield",
        "dataset": "cicids2017",
        "version": "V6",
        "architecture": "MLP Classifier",
        "autoencoder": False,
        "feature_names": feature_names,
        "held_out_attack": HELD_OUT_ATTACK,
        "random_seed": SEED,
    }

    with open(SCHEMA_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    return feature_names


def load_normalization(feature_names):
    source_mean = ROOT / "model" / "experiments" / "zero_day_mlp_ae" / "feature_mean.npy"
    source_std = ROOT / "model" / "experiments" / "zero_day_mlp_ae" / "feature_std.npy"

    if not source_mean.exists() or not source_std.exists():
        raise RuntimeError("Reference normalization artifacts not found")

    mean = np.load(source_mean)
    std = np.load(source_std)

    if mean.shape != (78,) or std.shape != (78,):
        raise RuntimeError("Normalization artifacts must contain 78 values")

    np.save(MEAN_PATH, mean)
    np.save(STD_PATH, std)

    return mean.astype(np.float32), std.astype(np.float32)


def collect_rows(split_dir, feature_names):
    files = sorted(split_dir.glob("*.parquet"))

    if not files:
        raise RuntimeError(f"No parquet files found: {split_dir}")

    xs = []
    ys = []

    class_names = [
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

    training_class_names = [name for name in class_names if name != HELD_OUT_ATTACK]
    class_to_index = {name: idx for idx, name in enumerate(training_class_names)}

    for file_path in files:
        table = pq.read_table(file_path)
        df = table.to_pandas()

        target = find_feature_column(df.columns)

        df = df[df[target].notna()].copy()

        # True zero-day rule:
        # DoS Hulk is completely excluded from training.
        df = df[df[target].astype(str).str.strip() != HELD_OUT_ATTACK]

        if df.empty:
            continue

        labels = df[target].astype(str).str.strip()

        mapped = []
        keep = []

        for i, label in enumerate(labels):
            if label in class_to_index:
                mapped.append(class_to_index[label])
                keep.append(i)

        if not keep:
            continue

        df = df.iloc[keep]

        x = df[feature_names].apply(pd.to_numeric, errors="coerce").to_numpy(
            dtype=np.float32
        )

        y = np.asarray(mapped, dtype=np.int64)

        finite = np.isfinite(x).all(axis=1)

        x = x[finite]
        y = y[finite]

        if len(x):
            xs.append(x)
            ys.append(y)

    if not xs:
        raise RuntimeError(f"No usable training rows found in {split_dir}")

    return np.concatenate(xs), np.concatenate(ys)


def main():
    print("=" * 70)
    print("NEUROSHIELD V6")
    print("MLP CLASSIFIER — NO AUTOENCODER")
    print("TRUE ZERO-DAY TRAINING")
    print("=" * 70)

    print("\n[1] Safety checks")

    if not (ROOT / "model" / "experiments" / "zero_day_2epoch" / "checkpoints" / "best_model.pt").exists():
        raise RuntimeError("V2 checkpoint missing")

    if not (ROOT / "model" / "experiments" / "zero_day_mlp_ae" / "checkpoints" / "best_model.pt").exists():
        raise RuntimeError("V5 checkpoint missing")

    print("[PASS] V2 checkpoint exists")
    print("[PASS] V5 checkpoint exists")
    print("[PASS] V6 uses separate checkpoint path")
    print("[PASS] DoS Hulk will be excluded from training")
    print("[PASS] Test split will not be used for training")
    print("[PASS] No existing checkpoint will be modified")

    print("\n[2] Preparing V6 schema and normalization")

    feature_names = create_schema()
    mean, std = load_normalization(feature_names)

    print(f"[PASS] Feature count: {len(feature_names)}")
    print("[PASS] Mean/std copied from validated CICIDS2017 normalization")
    print("[PASS] Autoencoder: DISABLED")

    train_dir = DATA_ROOT / "train"

    print("\n[3] Loading training data")
    print(f"[INFO] Source: {train_dir}")
    print(f"[INFO] Held-out attack: {HELD_OUT_ATTACK}")

    x, y = collect_rows(train_dir, feature_names)

    x = (x - mean) / std
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"[INFO] Training rows after DoS Hulk exclusion: {len(x):,}")
    print(f"[INFO] Features: {x.shape[1]}")
    print(f"[INFO] Classes: {len(np.unique(y))}")

    dataset = TensorDataset(
        torch.from_numpy(x),
        torch.from_numpy(y),
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    model = MLPClassifier(
        input_dim=78,
        num_classes=14,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    counts = np.bincount(y, minlength=14).astype(np.float64)
    weights = np.zeros(14, dtype=np.float32)

    present = counts > 0
    weights[present] = len(y) / (len(counts[present]) * counts[present])
    weights[~present] = 0.0

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32)
    )

    best_loss = float("inf")
    history = []

    print("\n[4] Training V6")
    print("[INFO] CPU training")
    print("[INFO] Epochs:", EPOCHS)
    print("[INFO] Batch size:", BATCH_SIZE)

    for epoch in range(1, EPOCHS + 1):
        start = time.time()

        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in loader:
            optimizer.zero_grad()

            logits = model(xb)
            loss = criterion(logits, yb)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

            total_loss += loss.item() * len(xb)

            pred = logits.argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += len(xb)

        epoch_loss = total_loss / total
        epoch_acc = correct / total
        elapsed = time.time() - start

        print(
            f"Epoch {epoch}: "
            f"Loss={epoch_loss:.6f} "
            f"Accuracy={epoch_acc:.6f} "
            f"Elapsed={elapsed:.2f}s"
        )

        history.append(
            {
                "epoch": epoch,
                "loss": epoch_loss,
                "accuracy": epoch_acc,
                "elapsed_seconds": elapsed,
            }
        )

        if epoch_loss < best_loss:
            best_loss = epoch_loss

            checkpoint = {
                "architecture": "MLP Classifier",
                "autoencoder": False,
                "cnn": False,
                "lstm": False,
                "attention": False,
                "dataset": "cicids2017",
                "input_dim": 78,
                "num_classes": 14,
                "class_names": [
                    name for name in [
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
                    ] if name != HELD_OUT_ATTACK
                ],
                "feature_names": feature_names,
                "feature_mean": mean,
                "feature_std": std,
                "held_out_attack": HELD_OUT_ATTACK,
                "seed": SEED,
                "epochs": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }

            torch.save(
                checkpoint,
                CHECKPOINT_DIR / "best_model.pt",
            )

            print("[INFO] Best V6 checkpoint saved")

    report = {
        "version": "V6",
        "architecture": "MLP Classifier",
        "autoencoder": False,
        "cnn": False,
        "lstm": False,
        "attention": False,
        "dataset": "cicids2017",
        "held_out_attack": HELD_OUT_ATTACK,
        "training_rows": int(len(x)),
        "feature_count": 78,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "history": history,
        "test_used_for_training": False,
        "dos_hulk_used_for_training": False,
    }

    with open(REPORT_DIR / "training_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 70)
    print("V6 TRAINING COMPLETE")
    print("=" * 70)
    print("[PASS] V6 checkpoint created")
    print("[PASS] DoS Hulk excluded from training")
    print("[PASS] Test split not used")
    print("[PASS] V2 checkpoint preserved")
    print("[PASS] V5 checkpoint preserved")
    print("[PASS] No existing version deleted")
    print("=" * 70)


if __name__ == "__main__":
    main()


