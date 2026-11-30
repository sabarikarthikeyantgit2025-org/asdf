from pathlib import Path
import json
import time
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder


# ============================================================
# NEUROSHIELD V5 — MLP + AUTOENCODER
# CORRECTED PREPROCESSED-DOMAIN TRAINER
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]
V5_ROOT = PROJECT_ROOT / "model" / "experiments" / "zero_day_mlp_ae"

DATA_ROOT = PROJECT_ROOT / "data" / "preprocessed" / "cicids2017"

SCHEMA_PATH = V5_ROOT / "feature_schema.json"
MEAN_PATH = V5_ROOT / "feature_mean.npy"
STD_PATH = V5_ROOT / "feature_std.npy"

CHECKPOINT_DIR = V5_ROOT / "checkpoints"
REPORT_DIR = V5_ROOT / "reports"
LOG_DIR = V5_ROOT / "logs"

CHECKPOINT_PATH = CHECKPOINT_DIR / "best_model.pt"
REPORT_PATH = REPORT_DIR / "training_report.json"
LOG_PATH = LOG_DIR / "training.log"

HELD_OUT_ATTACK = "DoS Hulk"
BENIGN_LABEL = "BENIGN"

BATCH_SIZE = 2048
EPOCHS = 2
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
RECONSTRUCTION_WEIGHT = 0.05
GRADIENT_CLIP = 5.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# SAFETY
# ============================================================

V2_CHECKPOINT = (
    PROJECT_ROOT
    / "model"
    / "experiments"
    / "zero_day_2epoch"
    / "checkpoints"
    / "best_model.pt"
)

BASELINE_CHECKPOINT = (
    PROJECT_ROOT
    / "model"
    / "saved_models"
    / "cicids2017"
    / "best_model.pt"
)

if CHECKPOINT_PATH.resolve() in {
    V2_CHECKPOINT.resolve(),
    BASELINE_CHECKPOINT.resolve(),
}:
    raise RuntimeError("SAFETY STOP: V5 checkpoint collides with protected checkpoint.")

if not V2_CHECKPOINT.exists():
    raise RuntimeError("SAFETY STOP: V2 checkpoint missing.")

if not BASELINE_CHECKPOINT.exists():
    raise RuntimeError("SAFETY STOP: baseline checkpoint missing.")


# ============================================================
# UTILITIES
# ============================================================

def log(message):
    print(message, flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def load_features():
    schema = load_json(SCHEMA_PATH)

    if "feature_names" in schema:
        features = schema["feature_names"]
    elif "features" in schema:
        features = schema["features"]
    else:
        raise RuntimeError("Feature schema missing feature_names/features.")

    if len(features) != 78:
        raise RuntimeError(
            f"Expected 78 features, found {len(features)}."
        )

    return features


def get_files(partition):
    directory = DATA_ROOT / partition

    if not directory.exists():
        raise RuntimeError(f"Missing partition: {directory}")

    files = sorted(directory.glob("*.parquet"))

    if not files:
        raise RuntimeError(f"No parquet files found: {directory}")

    return files


# ============================================================
# V5 MODEL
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
# STREAMING DATA
# ============================================================

def iter_batches(
    files,
    feature_names,
    label_column,
    label_encoder,
    mean,
    std,
):
    columns = feature_names + [label_column]

    for file_path in files:

        parquet = pq.ParquetFile(file_path)

        available = set(parquet.schema_arrow.names)

        missing = [
            c for c in columns
            if c not in available
        ]

        if missing:
            raise RuntimeError(
                f"{file_path.name} missing columns: {missing}"
            )

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=columns,
            use_threads=False,
        ):

            arrays = []

            for feature in feature_names:

                arr = batch.column(feature).to_numpy(
                    zero_copy_only=False
                )

                arr = np.asarray(
                    arr,
                    dtype=np.float32
                )

                arr = np.nan_to_num(
                    arr,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )

                arrays.append(arr)

            x = np.column_stack(arrays).astype(
                np.float32,
                copy=False,
            )

            # EXACT V2 NORMALIZATION DOMAIN
            x = (x - mean) / std

            x = np.nan_to_num(
                x,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).astype(
                np.float32,
                copy=False,
            )

            labels_raw = batch.column(
                label_column
            ).to_pylist()

            keep = np.array(
                [
                    label != HELD_OUT_ATTACK
                    for label in labels_raw
                ],
                dtype=bool,
            )

            if not np.any(keep):
                continue

            x = x[keep]

            y_raw = [
                labels_raw[i]
                for i in range(len(labels_raw))
                if keep[i]
            ]

            y = label_encoder.transform(
                y_raw
            ).astype(np.int64)

            yield x, y


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("NEUROSHIELD V5 — MLP + AUTOENCODER")
    print("=" * 70)

    print(f"Device: {DEVICE}")
    print("Input features: 78")
    print("Architecture: MLP [256,128,64] + AE [128,64,32]")
    print(f"Zero-day attack: {HELD_OUT_ATTACK}")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Data domain: {DATA_ROOT}")
    print()

    if not SCHEMA_PATH.exists():
        raise RuntimeError("V5 feature schema missing.")

    if not MEAN_PATH.exists():
        raise RuntimeError("V5 mean artifact missing.")

    if not STD_PATH.exists():
        raise RuntimeError("V5 std artifact missing.")

    feature_names = load_features()

    mean = np.load(MEAN_PATH).astype(np.float32)
    std = np.load(STD_PATH).astype(np.float32)

    if mean.shape != (78,) or std.shape != (78,):
        raise RuntimeError(
            f"Invalid normalization shapes: "
            f"mean={mean.shape}, std={std.shape}"
        )

    if not np.all(np.isfinite(mean)):
        raise RuntimeError("Nonfinite mean detected.")

    if not np.all(np.isfinite(std)):
        raise RuntimeError("Nonfinite std detected.")

    if np.any(std <= 0):
        raise RuntimeError("Non-positive std detected.")

    train_files = get_files("train")
    validation_files = get_files("validation")

    print(f"Train files: {len(train_files)}")
    print(f"Validation files: {len(validation_files)}")

    # --------------------------------------------------------
    # LABEL DISCOVERY
    # --------------------------------------------------------

    labels = set()

    for file_path in train_files:

        parquet = pq.ParquetFile(file_path)

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=["Label"],
            use_threads=False,
        ):

            for label in batch.column("Label").to_pylist():

                if label != HELD_OUT_ATTACK:
                    labels.add(str(label))

    classes = sorted(labels)

    if BENIGN_LABEL not in classes:
        raise RuntimeError("BENIGN class missing.")

    label_encoder = LabelEncoder()
    label_encoder.fit(classes)

    print(f"Known training classes: {len(classes)}")
    print(f"DoS Hulk excluded: {HELD_OUT_ATTACK not in classes}")

    if HELD_OUT_ATTACK in classes:
        raise RuntimeError(
            "SAFETY STOP: DoS Hulk entered training classes."
        )

    # --------------------------------------------------------
    # INPUT SAFETY CHECK
    # --------------------------------------------------------

    print()
    print("Running pre-training normalized-input safety check...")

    check_x, check_y = next(
        iter_batches(
            train_files[:1],
            feature_names,
            "Label",
            label_encoder,
            mean,
            std,
        )
    )

    check_abs = np.abs(check_x)

    print(f"Check batch shape: {check_x.shape}")
    print(f"Normalized min: {check_x.min():.6f}")
    print(f"Normalized max: {check_x.max():.6f}")
    print(f"Normalized mean: {check_x.mean():.6f}")
    print(f"Normalized std: {check_x.std():.6f}")
    print(f"Nonfinite: {np.sum(~np.isfinite(check_x))}")
    print(f"abs > 100: {np.sum(check_abs > 100)}")
    print(f"abs > 1000: {np.sum(check_abs > 1000)}")

    if not np.all(np.isfinite(check_x)):
        raise RuntimeError(
            "SAFETY STOP: normalized input contains nonfinite values."
        )

    if np.sum(check_abs > 1000) > 0:
        raise RuntimeError(
            "SAFETY STOP: normalized input exceeds |1000|."
        )

    print("[PASS] Input normalization safety check")

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = V5Model(
        input_dim=78,
        num_classes=len(classes),
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    class_weights = torch.ones(
        len(classes),
        dtype=torch.float32,
        device=DEVICE,
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    reconstruction_loss = nn.MSELoss()

    best_val_loss = float("inf")
    history = []

    start_time = time.time()

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_loss = 0.0
        total_cls = 0.0
        total_recon = 0.0
        correct = 0
        seen = 0
        batches = 0

        epoch_start = time.time()

        for x_np, y_np in iter_batches(
            train_files,
            feature_names,
            "Label",
            label_encoder,
            mean,
            std,
        ):

            x = torch.from_numpy(x_np).to(DEVICE)
            y = torch.from_numpy(y_np).to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits, reconstruction = model(x)

            cls_loss = criterion(logits, y)
            recon_loss = reconstruction_loss(
                reconstruction,
                x,
            )

            loss = (
                cls_loss
                + RECONSTRUCTION_WEIGHT * recon_loss
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "SAFETY STOP: nonfinite training loss."
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRADIENT_CLIP,
            )

            optimizer.step()

            batch_size = x.shape[0]

            total_loss += loss.item() * batch_size
            total_cls += cls_loss.item() * batch_size
            total_recon += recon_loss.item() * batch_size

            predictions = torch.argmax(
                logits,
                dim=1,
            )

            correct += (
                predictions == y
            ).sum().item()

            seen += batch_size
            batches += 1

            if batches % 100 == 0:

                log(
                    f"Epoch {epoch} | "
                    f"Batch {batches} | "
                    f"Loss {loss.item():.6f}"
                )

        train_loss = total_loss / seen
        train_cls = total_cls / seen
        train_recon = total_recon / seen
        train_accuracy = correct / seen

        # ----------------------------------------------------
        # VALIDATION — BENIGN RECONSTRUCTION
        # ----------------------------------------------------

        model.eval()

        benign_errors = []

        with torch.no_grad():

            for x_np, y_np in iter_batches(
                validation_files,
                feature_names,
                "Label",
                label_encoder,
                mean,
                std,
            ):

                x = torch.from_numpy(x_np).to(DEVICE)

                logits, reconstruction = model(x)

                errors = torch.mean(
                    (reconstruction - x) ** 2,
                    dim=1,
                ).cpu().numpy()

                labels_np = y_np

                benign_index = label_encoder.transform(
                    [BENIGN_LABEL]
                )[0]

                benign_mask = (
                    labels_np == benign_index
                )

                if np.any(benign_mask):
                    benign_errors.extend(
                        errors[benign_mask].tolist()
                    )

        if not benign_errors:
            raise RuntimeError(
                "No BENIGN validation reconstruction values found."
            )

        val_benign_mse = float(
            np.mean(benign_errors)
        )

        elapsed = time.time() - epoch_start

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "classification_loss": train_cls,
            "reconstruction_loss": train_recon,
            "train_accuracy": train_accuracy,
            "validation_benign_reconstruction_mse": val_benign_mse,
            "elapsed_seconds": elapsed,
        }

        history.append(record)

        log(
            f"Epoch {epoch} COMPLETE | "
            f"Loss={train_loss:.6f} | "
            f"Cls={train_cls:.6f} | "
            f"Recon={train_recon:.6f} | "
            f"Accuracy={train_accuracy:.6f} | "
            f"Val BENIGN Recon MSE={val_benign_mse:.6f}"
        )

        # ----------------------------------------------------
        # SAVE ONLY V5 CHECKPOINT
        # ----------------------------------------------------

        if val_benign_mse < best_val_loss:

            best_val_loss = val_benign_mse

            CHECKPOINT_DIR.mkdir(
                parents=True,
                exist_ok=True,
            )

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "feature_names": feature_names,
                    "feature_mean": mean,
                    "feature_std": std,
                    "classes": classes,
                    "held_out_attack": HELD_OUT_ATTACK,
                    "architecture": "MLP + Autoencoder",
                    "input_dim": 78,
                    "latent_dim": 32,
                    "epoch": epoch,
                    "validation_benign_reconstruction_mse":
                        val_benign_mse,
                },
                CHECKPOINT_PATH,
            )

            log(
                f"[CHECKPOINT SAVED] {CHECKPOINT_PATH}"
            )

    total_elapsed = time.time() - start_time

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "project": "NeuroShield",
        "experiment": "V5 MLP + Autoencoder Zero-Day",
        "status": "TRAINED_PENDING_EVALUATION",
        "dataset": "CICIDS2017",
        "zero_day_attack": HELD_OUT_ATTACK,
        "zero_day_attack_used_for_training": False,
        "architecture": {
            "name": "MLP + Autoencoder",
            "classifier_hidden_layers": [256, 128, 64],
            "autoencoder_layers": [128, 64, 32],
            "latent_dimension": 32,
            "cnn": False,
            "lstm": False,
            "attention": False,
        },
        "data_domain": str(DATA_ROOT),
        "feature_count": len(feature_names),
        "classes": classes,
        "normalization": {
            "source":
                "DoS-Hulk-excluded preprocessed training data",
            "mean_path": str(MEAN_PATH),
            "std_path": str(STD_PATH),
        },
        "training": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "reconstruction_weight":
                RECONSTRUCTION_WEIGHT,
            "gradient_clip": GRADIENT_CLIP,
            "device": str(DEVICE),
            "random_seed": 42,
        },
        "history": history,
        "best_validation_benign_reconstruction_mse":
            best_val_loss,
        "elapsed_seconds": total_elapsed,
        "checkpoint": str(CHECKPOINT_PATH),
        "v2_checkpoint_preserved": True,
        "baseline_checkpoint_preserved": True,
        "test_used_for_training": False,
        "test_threshold_tuning": False,
        "cic_ton_iot_training": False,
    }

    with REPORT_PATH.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            report,
            f,
            indent=2,
        )

    print()
    print("=" * 70)
    print("V5 TRAINING COMPLETE")
    print("=" * 70)
    print(f"Best validation BENIGN MSE: {best_val_loss:.6f}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Report: {REPORT_PATH}")
    print()
    print("V2 CHECKPOINT PRESERVED")
    print("BASELINE CHECKPOINT PRESERVED")
    print("ORIGINAL DATASETS NOT MODIFIED")
    print("DoS Hulk NOT USED FOR TRAINING")
    print("TEST DATA NOT USED FOR TRAINING")
    print("=" * 70)


if __name__ == "__main__":
    main()
