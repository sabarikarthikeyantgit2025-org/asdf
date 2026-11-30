import sys
import json
import math
import time
from pathlib import Path
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
ZERO_DAY_ROOT = PROJECT_ROOT / "model" / "zero_day" / "cicids2017_dos_hulk"
DATA_ROOT = PROJECT_ROOT / "data" / "preprocessed" / "cicids2017"

CONFIG_PATH = ZERO_DAY_ROOT / "config.json"
SCHEMA_PATH = ZERO_DAY_ROOT / "feature_schema.json"
MEAN_PATH = ZERO_DAY_ROOT / "feature_mean.npy"
STD_PATH = ZERO_DAY_ROOT / "feature_std.npy"

CHECKPOINT_DIR = ZERO_DAY_ROOT / "checkpoints"
REPORT_DIR = ZERO_DAY_ROOT / "reports"
LOG_DIR = ZERO_DAY_ROOT / "logs"

CHECKPOINT_PATH = CHECKPOINT_DIR / "best_model.pt"
TRAINING_REPORT_PATH = REPORT_DIR / "training_report.json"
TRAINING_LOG_PATH = LOG_DIR / "training.log"

HELD_OUT_ATTACK = "DoS Hulk"
BENIGN_LABEL = "BENIGN"

BATCH_SIZE = 2048
NUM_EPOCHS = 1
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
RECONSTRUCTION_WEIGHT = 0.05
GRADIENT_CLIP = 5.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(message):
    print(message, flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with TRAINING_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def load_feature_schema():
    schema = load_json(SCHEMA_PATH)

    if isinstance(schema, dict):
        if "feature_names" in schema:
            features = schema["feature_names"]
        elif "features" in schema:
            features = schema["features"]
        else:
            raise RuntimeError("feature_schema.json does not contain feature_names/features")
    elif isinstance(schema, list):
        features = schema
    else:
        raise RuntimeError("Unsupported feature_schema.json format")

    if not isinstance(features, list) or len(features) != 78:
        raise RuntimeError(
            f"Expected exactly 78 features, found {len(features) if isinstance(features, list) else 'invalid'}"
        )

    return features


def get_files(partition):
    directory = DATA_ROOT / partition

    if not directory.exists():
        raise RuntimeError(f"Missing partition directory: {directory}")

    files = sorted(directory.glob("*.parquet"))

    if not files:
        raise RuntimeError(f"No parquet files found in: {directory}")

    return files


def count_training_labels(label_column):
    counts = Counter()
    total_rows = 0
    held_out_rows = 0

    log("Scanning eligible zero-day training data...")
    log(f"Source: {DATA_ROOT / 'train'}")

    for file_path in get_files("train"):
        parquet = pq.ParquetFile(file_path)

        if label_column not in parquet.schema_arrow.names:
            raise RuntimeError(
                f"Missing label column '{label_column}' in {file_path.name}"
            )

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=[label_column],
            use_threads=False,
        ):
            labels = batch.column(label_column).to_pylist()

            for label in labels:
                total_rows += 1

                if label == HELD_OUT_ATTACK:
                    held_out_rows += 1
                    continue

                counts[str(label)] += 1

    return total_rows, held_out_rows, counts


def make_model(input_dim, num_classes):
    from model.models.hybrid_neuroshield import build_model

    model = build_model(
        dataset_name="cicids2017",
        num_classes=num_classes,
        use_lstm=False,
    )

    return model


def iter_normalized_batches(files, feature_names, label_column, label_encoder, mean, std):
    columns = feature_names + [label_column]

    for file_path in files:
        parquet = pq.ParquetFile(file_path)

        available = set(parquet.schema_arrow.names)

        missing = [c for c in columns if c not in available]

        if missing:
            raise RuntimeError(
                f"{file_path.name} missing required columns: {missing}"
            )

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=columns,
            use_threads=False,
        ):
            arrays = []

            for feature in feature_names:
                arr = batch.column(feature).to_numpy(zero_copy_only=False)
                arr = np.asarray(arr, dtype=np.float32)
                arr = np.nan_to_num(
                    arr,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                arrays.append(arr)

            x = np.column_stack(arrays).astype(np.float32, copy=False)

            x = (x - mean) / std
            x = np.nan_to_num(
                x,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).astype(np.float32, copy=False)

            labels_raw = batch.column(label_column).to_pylist()

            keep = np.array(
                [label != HELD_OUT_ATTACK for label in labels_raw],
                dtype=bool,
            )

            if not np.any(keep):
                continue

            x = x[keep]
            labels_raw = [
                label for label, flag in zip(labels_raw, keep)
                if flag
            ]

            y = label_encoder.transform(labels_raw).astype(np.int64)

            yield x, y


def evaluate_benign_reconstruction(
    model,
    files,
    feature_names,
    label_column,
    mean,
    std,
):
    model.eval()

    total_error = 0.0
    total_count = 0

    with torch.no_grad():
        for file_path in files:
            parquet = pq.ParquetFile(file_path)

            columns = feature_names + [label_column]

            for batch in parquet.iter_batches(
                batch_size=BATCH_SIZE,
                columns=columns,
                use_threads=False,
            ):
                arrays = []

                for feature in feature_names:
                    arr = batch.column(feature).to_numpy(zero_copy_only=False)
                    arr = np.asarray(arr, dtype=np.float32)
                    arr = np.nan_to_num(
                        arr,
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                    arrays.append(arr)

                x = np.column_stack(arrays).astype(np.float32, copy=False)
                x = (x - mean) / std
                x = np.nan_to_num(
                    x,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                ).astype(np.float32, copy=False)

                labels = batch.column(label_column).to_pylist()

                keep = np.array(
                    [label == BENIGN_LABEL for label in labels],
                    dtype=bool,
                )

                if not np.any(keep):
                    continue

                x = x[keep]

                tensor = torch.from_numpy(x).to(DEVICE)

                outputs = model(tensor)

                reconstruction = outputs["reconstruction"]

                errors = torch.mean(
                    (reconstruction - tensor) ** 2,
                    dim=1,
                )

                total_error += float(errors.sum().item())
                total_count += int(errors.numel())

    if total_count == 0:
        raise RuntimeError("No BENIGN validation rows were found.")

    return total_error / total_count


def save_checkpoint(
    model,
    optimizer,
    epoch,
    feature_names,
    label_encoder,
    mean,
    std,
    validation_reconstruction_mse,
):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "experiment": "CICIDS2017 DoS Hulk True Zero-Day",
        "dataset": "cicids2017",
        "held_out_attack": HELD_OUT_ATTACK,
        "protocol": "leave_one_attack_class_out",

        "epoch": epoch,

        "architecture": {
            "type": "CNN + Autoencoder",
            "use_lstm": False,
        },

        "input_dim": len(feature_names),
        "num_classes": len(label_encoder.classes_),

        "classes": label_encoder.classes_.tolist(),
        "feature_names": feature_names,

        "feature_mean": mean,
        "feature_std": std,

        "validation_benign_reconstruction_mse":
            validation_reconstruction_mse,

        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),

        "training_config": {
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "reconstruction_weight": RECONSTRUCTION_WEIGHT,
            "gradient_clip": GRADIENT_CLIP,
        },
    }

    torch.save(checkpoint, CHECKPOINT_PATH)


def main():
    log("=" * 70)
    log("NEUROSHIELD TRUE ZERO-DAY TRAINER")
    log("CICIDS2017 / DoS Hulk")
    log("=" * 70)

    if not CONFIG_PATH.exists():
        raise RuntimeError(f"Missing config: {CONFIG_PATH}")

    if not SCHEMA_PATH.exists():
        raise RuntimeError(f"Missing feature schema: {SCHEMA_PATH}")

    if not MEAN_PATH.exists():
        raise RuntimeError(f"Missing normalization mean: {MEAN_PATH}")

    if not STD_PATH.exists():
        raise RuntimeError(f"Missing normalization std: {STD_PATH}")

    config = load_json(CONFIG_PATH)

    if config.get("training_started") is not False:
        raise RuntimeError(
            "Safety stop: config training_started is not false."
        )

    if config.get("held_out_attack") != HELD_OUT_ATTACK:
        raise RuntimeError(
            "Safety stop: held-out attack does not match DoS Hulk."
        )

    if config.get("baseline_checkpoint_preserved") is not True:
        raise RuntimeError(
            "Safety stop: baseline_checkpoint_preserved is not true."
        )

    baseline_checkpoint = (
        PROJECT_ROOT / "model" / "saved_models" /
        "cicids2017" / "best_model.pt"
    )

    if not baseline_checkpoint.exists():
        raise RuntimeError(
            f"Baseline checkpoint missing: {baseline_checkpoint}"
        )

    if CHECKPOINT_PATH.resolve() == baseline_checkpoint.resolve():
        raise RuntimeError(
            "CRITICAL SAFETY STOP: zero-day checkpoint path equals baseline checkpoint."
        )

    feature_names = load_feature_schema()

    mean = np.load(MEAN_PATH)
    std = np.load(STD_PATH)

    if mean.shape != (78,):
        raise RuntimeError(f"Expected mean shape (78,), found {mean.shape}")

    if std.shape != (78,):
        raise RuntimeError(f"Expected std shape (78,), found {std.shape}")

    if not np.all(np.isfinite(mean)):
        raise RuntimeError("Normalization mean contains non-finite values.")

    if not np.all(np.isfinite(std)):
        raise RuntimeError("Normalization std contains non-finite values.")

    if np.any(std <= 0):
        raise RuntimeError("Normalization std contains non-positive values.")

    label_column = "Label"

    log(f"Device: {DEVICE}")
    log(f"Feature count: {len(feature_names)}")
    log(f"Batch size: {BATCH_SIZE}")
    log(f"Epochs: {NUM_EPOCHS}")
    log(f"Held-out attack: {HELD_OUT_ATTACK}")
    log(f"Baseline checkpoint: {baseline_checkpoint}")
    log(f"Zero-day checkpoint: {CHECKPOINT_PATH}")

    total_rows, held_out_rows, counts = count_training_labels(
        label_column
    )

    eligible_rows = total_rows - held_out_rows

    log("")
    log("TRAINING DATA SAFETY CHECK")
    log(f"Source training rows: {total_rows:,}")
    log(f"Held-out DoS Hulk rows: {held_out_rows:,}")
    log(f"Eligible training rows: {eligible_rows:,}")

    if held_out_rows != 161854:
        raise RuntimeError(
            f"Unexpected DoS Hulk count: {held_out_rows}. "
            "Expected 161,854."
        )

    if eligible_rows != 1820645:
        raise RuntimeError(
            f"Unexpected eligible row count: {eligible_rows}. "
            "Expected 1,820,645."
        )

    log("")
    log("Training class distribution:")
    for label, count in counts.most_common():
        log(f"  {label}: {count:,}")

    if HELD_OUT_ATTACK in counts:
        raise RuntimeError(
            "CRITICAL SAFETY STOP: DoS Hulk appears in eligible training labels."
        )

    classes = sorted(counts.keys())

    label_encoder = LabelEncoder()
    label_encoder.fit(classes)

    log("")
    log(f"Known training classes: {len(label_encoder.classes_)}")

    if HELD_OUT_ATTACK in label_encoder.classes_:
        raise RuntimeError(
            "CRITICAL SAFETY STOP: held-out class entered LabelEncoder."
        )

    model = make_model(
        input_dim=len(feature_names),
        num_classes=len(label_encoder.classes_),
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    class_counts = np.array(
        [counts[label] for label in label_encoder.classes_],
        dtype=np.float64,
    )

    weights = class_counts.sum() / (
        len(class_counts) * class_counts
    )

    weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE,
    )

    criterion = nn.CrossEntropyLoss(weight=weights)

    train_files = get_files("train")
    validation_files = get_files("validation")

    log("")
    log(f"Training files: {len(train_files)}")
    log(f"Validation files: {len(validation_files)}")
    log("")
    log("Starting TRUE ZERO-DAY training...")
    log("DoS Hulk will NEVER be used for training.")
    log("Validation threshold source will be BENIGN only.")

    best_validation_mse = math.inf
    epoch_results = []

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()

        epoch_start = time.time()

        running_loss = 0.0
        running_cls_loss = 0.0
        running_recon_loss = 0.0
        correct = 0
        seen = 0

        batch_number = 0

        for x_np, y_np in iter_normalized_batches(
            train_files,
            feature_names,
            label_column,
            label_encoder,
            mean,
            std,
        ):
            batch_number += 1

            x = torch.from_numpy(x_np).to(DEVICE)
            y = torch.from_numpy(y_np).to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            outputs = model(x)

            logits = outputs["logits"]
            reconstruction = outputs["reconstruction"]

            classification_loss = criterion(logits, y)

            reconstruction_loss = torch.mean(
                (reconstruction - x) ** 2
            )

            loss = (
                classification_loss +
                RECONSTRUCTION_WEIGHT * reconstruction_loss
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRADIENT_CLIP,
            )

            optimizer.step()

            batch_size = y.shape[0]

            running_loss += float(loss.item()) * batch_size
            running_cls_loss += (
                float(classification_loss.item()) * batch_size
            )
            running_recon_loss += (
                float(reconstruction_loss.item()) * batch_size
            )

            predictions = torch.argmax(logits, dim=1)

            correct += int(
                (predictions == y).sum().item()
            )

            seen += batch_size

            if batch_number % 100 == 0:
                log(
                    f"Epoch {epoch} | batch {batch_number:,} | "
                    f"rows {seen:,} / {eligible_rows:,}"
                )

        train_loss = running_loss / seen
        train_cls_loss = running_cls_loss / seen
        train_recon_loss = running_recon_loss / seen
        train_accuracy = correct / seen

        validation_mse = evaluate_benign_reconstruction(
            model,
            validation_files,
            feature_names,
            label_column,
            mean,
            std,
        )

        elapsed = time.time() - epoch_start

        result = {
            "epoch": epoch,
            "train_rows": seen,
            "train_loss": train_loss,
            "train_classification_loss": train_cls_loss,
            "train_reconstruction_loss": train_recon_loss,
            "train_accuracy": train_accuracy,
            "validation_benign_reconstruction_mse": validation_mse,
            "elapsed_seconds": elapsed,
        }

        epoch_results.append(result)

        log("")
        log(f"Epoch {epoch} complete")
        log(f"Train loss: {train_loss:.6f}")
        log(f"Train classification loss: {train_cls_loss:.6f}")
        log(f"Train reconstruction loss: {train_recon_loss:.6f}")
        log(f"Train accuracy: {train_accuracy:.6f}")
        log(
            "Validation BENIGN reconstruction MSE: "
            f"{validation_mse:.6f}"
        )
        log(f"Elapsed: {elapsed:.1f} seconds")

        if validation_mse < best_validation_mse:
            best_validation_mse = validation_mse

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                feature_names=feature_names,
                label_encoder=label_encoder,
                mean=mean,
                std=std,
                validation_reconstruction_mse=validation_mse,
            )

            log(f"BEST zero-day checkpoint saved: {CHECKPOINT_PATH}")

    report = {
        "experiment": "CICIDS2017 DoS Hulk True Zero-Day",
        "dataset": "cicids2017",
        "held_out_attack": HELD_OUT_ATTACK,
        "protocol": "leave_one_attack_class_out",

        "training_rows_source": total_rows,
        "held_out_attack_rows": held_out_rows,
        "eligible_training_rows": eligible_rows,

        "training_classes": label_encoder.classes_.tolist(),
        "held_out_attack_present_in_training": False,

        "architecture": {
            "type": "CNN + Autoencoder",
            "use_lstm": False,
        },

        "feature_count": len(feature_names),
        "feature_schema_path": str(SCHEMA_PATH),

        "normalization": {
            "source": "DoS-Hulk-excluded training data only",
            "mean_path": str(MEAN_PATH),
            "std_path": str(STD_PATH),
        },

        "training": {
            "batch_size": BATCH_SIZE,
            "epochs": NUM_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "reconstruction_weight": RECONSTRUCTION_WEIGHT,
            "gradient_clip": GRADIENT_CLIP,
            "device": str(DEVICE),
        },

        "best_validation_benign_reconstruction_mse":
            best_validation_mse,

        "checkpoint": str(CHECKPOINT_PATH),

        "epochs": epoch_results,

        "status": "TRAINED_ZERO_DAY_MODEL",
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with TRAINING_REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    log("")
    log("=" * 70)
    log("TRUE ZERO-DAY TRAINING COMPLETE")
    log("=" * 70)
    log(f"Checkpoint: {CHECKPOINT_PATH}")
    log(f"Report: {TRAINING_REPORT_PATH}")
    log("DoS Hulk was excluded from training.")
    log("")


if __name__ == "__main__":
    main()


