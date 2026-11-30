"""
NeuroShield Streaming Trainer
================================

CNN + Autoencoder classifier.

Design:
- Streaming Parquet reads.
- Never loads a complete dataset into RAM.
- Training statistics are calculated from training data only.
- Labels are counted in streaming passes.
- Validation is separate from training.
- Test data is never used during optimization.
- LSTM is OFF because genuine temporal sequences are not established.
- Smoke-test mode performs only a tiny number of batches.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import LabelEncoder

from model.models.hybrid_neuroshield import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = PROJECT_ROOT / "data" / "preprocessed"
OUTPUT_ROOT = PROJECT_ROOT / "model" / "saved_models"
REPORT_ROOT = PROJECT_ROOT / "model" / "reports"
CONFIG_PATH = PROJECT_ROOT / "model" / "config" / "dataset_config.json"

SEED = 42

BATCH_SIZE = 2048

DEFAULT_EPOCHS = 5

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MAX_GRAD_NORM = 5.0

DATASET_CONFIG = {
    "cicids2017": {
        "target": "Label",
        "expected_features": 78,
    },
    "cicids2018": {
        "target": "Label",
        "expected_features": 79,
    },
    "ciciot2023": {
        "target": "label",
        "expected_features": 46,
    },
    "unsw_nb15": {
        "target": "attack_cat",
        "expected_features": 34,
    },
}


def set_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def check_training_authorization() -> None:

    if not CONFIG_PATH.exists():
        raise RuntimeError(
            f"Missing configuration: {CONFIG_PATH}"
        )

    with CONFIG_PATH.open(
        "r",
        encoding="utf-8",
    ) as handle:
        config = json.load(handle)

    enabled = bool(
        config.get(
            "training_enabled",
            False,
        )
    )

    authorized = bool(
        config.get(
            "training_authorized",
            False,
        )
    )

    print(
        "Training enabled    :",
        enabled,
    )

    print(
        "Training authorized :",
        authorized,
    )

    if not enabled or not authorized:
        raise RuntimeError(
            "Training blocked. Both training_enabled and "
            "training_authorized must be True."
        )


def parquet_files(
    dataset: str,
    partition: str,
) -> List[Path]:

    root = (
        DATA_ROOT
        / dataset
        / partition
    )

    if not root.exists():
        raise FileNotFoundError(
            f"Missing partition: {root}"
        )

    files = sorted(
        root.glob("*.parquet")
    )

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found: {root}"
        )

    return files


def inspect_schema(
    dataset: str,
) -> Tuple[List[str], str]:

    config = DATASET_CONFIG[dataset]

    target = config["target"]

    files = parquet_files(
        dataset,
        "train",
    )

    parquet = pq.ParquetFile(
        files[0]
    )

    names = parquet.schema_arrow.names

    if target not in names:
        raise RuntimeError(
            f"{dataset}: target '{target}' "
            "was not found."
        )

    feature_names = [
        name
        for name in names
        if name not in {
            target,
            "__ns_row_id",
        }
    ]

    for name in feature_names:

        field = parquet.schema_arrow.field(
            name
        )

        if not (
            pa.types.is_integer(field.type)
            or pa.types.is_floating(field.type)
            or field.type.is_boolean
        ):
            raise RuntimeError(
                f"{dataset}: feature '{name}' "
                f"is not numeric: {field.type}"
            )

    expected = config["expected_features"]

    if len(feature_names) != expected:
        raise RuntimeError(
            f"{dataset}: expected {expected} "
            f"features but found "
            f"{len(feature_names)}"
        )

    return feature_names, target


def iter_batches(
    dataset: str,
    partition: str,
    feature_names: List[str],
    target: str,
    batch_size: int,
) -> Iterator[
    Tuple[np.ndarray, List[str]]
]:

    files = parquet_files(
        dataset,
        partition,
    )

    columns = feature_names + [
        target
    ]

    for file_path in files:

        parquet = pq.ParquetFile(
            file_path
        )

        for batch in parquet.iter_batches(
            batch_size=batch_size,
            columns=columns,
            use_threads=False,
        ):

            arrays = []

            for name in feature_names:

                values = batch.column(
                    name
                ).to_numpy(
                    zero_copy_only=False
                )

                arrays.append(
                    np.asarray(
                        values,
                        dtype=np.float32,
                    )
                )

            x = np.column_stack(
                arrays
            )

            x = np.nan_to_num(
                x,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            labels = (
                batch
                .column(target)
                .to_pylist()
            )

            labels = [
                "" if value is None
                else str(value)
                for value in labels
            ]

            yield x, labels


def collect_class_counts(
    dataset: str,
    feature_names: List[str],
    target: str,
) -> Dict[str, int]:

    counts: Dict[str, int] = {}

    rows = 0

    print(
        "\nStreaming training-label count..."
    )

    for _, labels in iter_batches(
        dataset,
        "train",
        feature_names,
        target,
        BATCH_SIZE,
    ):

        rows += len(labels)

        for label in labels:
            counts[label] = (
                counts.get(label, 0) + 1
            )

    print(
        "Training rows counted:",
        f"{rows:,}",
    )

    print(
        "Classes:",
        len(counts),
    )

    for label in sorted(counts):
        print(
            f"  {label}: {counts[label]:,}"
        )

    if not counts:
        raise RuntimeError(
            "No training labels were found."
        )

    return counts


def create_encoder(
    class_counts: Dict[str, int],
) -> LabelEncoder:

    encoder = LabelEncoder()

    encoder.fit(
        list(class_counts.keys())
    )

    return encoder


def create_class_weights(
    encoder: LabelEncoder,
    counts: Dict[str, int],
) -> torch.Tensor:

    values = []

    total = sum(
        counts.values()
    )

    number_of_classes = len(
        encoder.classes_
    )

    for class_name in encoder.classes_:

        class_count = counts[
            class_name
        ]

        weight = (
            total
            / (
                number_of_classes
                * class_count
            )
        )

        values.append(weight)

    return torch.tensor(
        values,
        dtype=torch.float32,
    )


def compute_feature_stats(
    dataset: str,
    feature_names: List[str],
    target: str,
) -> Tuple[
    np.ndarray,
    np.ndarray,
]:

    print(
        "\nComputing training-only "
        "normalization statistics..."
    )

    count = 0

    mean = np.zeros(
        len(feature_names),
        dtype=np.float64,
    )

    m2 = np.zeros(
        len(feature_names),
        dtype=np.float64,
    )

    for x, _ in iter_batches(
        dataset,
        "train",
        feature_names,
        target,
        BATCH_SIZE,
    ):

        values = x.astype(
            np.float64,
            copy=False,
        )

        batch_count = values.shape[0]

        if batch_count == 0:
            continue

        batch_mean = values.mean(
            axis=0
        )

        batch_m2 = (
            (values - batch_mean) ** 2
        ).sum(axis=0)

        if count == 0:

            mean = batch_mean
            m2 = batch_m2
            count = batch_count

            continue

        delta = (
            batch_mean - mean
        )

        total = (
            count + batch_count
        )

        mean = (
            mean
            + delta
            * batch_count
            / total
        )

        m2 = (
            m2
            + batch_m2
            + (
                delta ** 2
            )
            * count
            * batch_count
            / total
        )

        count = total

    if count == 0:
        raise RuntimeError(
            "No training rows available."
        )

    variance = (
        m2
        / max(
            count - 1,
            1,
        )
    )

    std = np.sqrt(
        np.maximum(
            variance,
            1e-12,
        )
    )

    std[
        ~np.isfinite(std)
    ] = 1.0

    std[
        std < 1e-6
    ] = 1.0

    return (
        mean.astype(np.float32),
        std.astype(np.float32),
    )


def encode_labels(
    labels: List[str],
    encoder: LabelEncoder,
) -> np.ndarray:

    return encoder.transform(
        labels
    ).astype(
        np.int64
    )


def model_forward(
    model: nn.Module,
    x: torch.Tensor,
) -> Dict[str, torch.Tensor]:

    output = model(x)

    if not isinstance(
        output,
        dict,
    ):
        raise RuntimeError(
            "HybridNeuroShieldModel must "
            "return a dictionary."
        )

    required = {
        "logits",
        "reconstruction",
    }

    missing = (
        required
        - set(output.keys())
    )

    if missing:
        raise RuntimeError(
            "Model output is missing: "
            + str(sorted(missing))
        )

    return output


def evaluate(
    model: nn.Module,
    dataset: str,
    partition: str,
    feature_names: List[str],
    target: str,
    encoder: LabelEncoder,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    max_batches: int | None = None,
) -> Dict:

    model.eval()

    num_classes = len(encoder.classes_)

    # RAM-safe evaluation:
    # Keep only a small confusion matrix instead of storing
    # every true label and prediction from the dataset.
    confusion = np.zeros(
        (num_classes, num_classes),
        dtype=np.int64,
    )

    total_loss = 0.0
    total_rows = 0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():

        for batch_number, (
            x,
            labels,
        ) in enumerate(
            iter_batches(
                dataset,
                partition,
                feature_names,
                target,
                BATCH_SIZE,
            ),
            start=1,
        ):

            y = encode_labels(
                labels,
                encoder,
            )

            x = (
                x - mean
            ) / std

            x_tensor = torch.from_numpy(
                x
            ).to(device)

            y_tensor = torch.from_numpy(
                y
            ).to(device)

            output = model_forward(
                model,
                x_tensor,
            )

            logits = output[
                "logits"
            ]

            loss = criterion(
                logits,
                y_tensor,
            )

            predicted = torch.argmax(
                logits,
                dim=1,
            )

            predicted_np = (
                predicted
                .cpu()
                .numpy()
                .astype(np.int64)
            )

            rows = len(y)

            total_loss += (
                float(loss.item())
                * rows
            )

            total_rows += rows

            # Update confusion matrix batch-by-batch.
            np.add.at(
                confusion,
                (y.astype(np.int64), predicted_np),
                1,
            )

            if (
                max_batches is not None
                and batch_number >= max_batches
            ):
                break

    if total_rows == 0:
        raise RuntimeError(
            f"No rows evaluated for "
            f"{dataset}/{partition}"
        )

    # Derive metrics directly from the streaming
    # confusion matrix.
    correct = int(
        np.trace(confusion)
    )

    accuracy = (
        correct / total_rows
    )

    true_support = confusion.sum(
        axis=1
    )

    predicted_support = confusion.sum(
        axis=0
    )

    tp = np.diag(confusion).astype(
        np.float64
    )

    precision_per_class = np.divide(
        tp,
        predicted_support,
        out=np.zeros(
            num_classes,
            dtype=np.float64,
        ),
        where=predicted_support != 0,
    )

    recall_per_class = np.divide(
        tp,
        true_support,
        out=np.zeros(
            num_classes,
            dtype=np.float64,
        ),
        where=true_support != 0,
    )

    f1_per_class = np.divide(
        2.0
        * precision_per_class
        * recall_per_class,
        precision_per_class
        + recall_per_class,
        out=np.zeros(
            num_classes,
            dtype=np.float64,
        ),
        where=(
            precision_per_class
            + recall_per_class
        ) != 0,
    )

    weighted_precision = float(
        np.sum(
            precision_per_class
            * true_support
        )
        / total_rows
    )

    weighted_recall = float(
        np.sum(
            recall_per_class
            * true_support
        )
        / total_rows
    )

    weighted_f1 = float(
        np.sum(
            f1_per_class
            * true_support
        )
        / total_rows
    )

    return {
        "rows": total_rows,
        "loss": (
            total_loss
            / total_rows
        ),
        "accuracy": float(
            accuracy
        ),
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
    }

def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    validation_f1: float,
    encoder: LabelEncoder,
    mean: np.ndarray,
    std: np.ndarray,
    feature_names: List[str],
    dataset: str,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "dataset": dataset,
            "epoch": epoch,
            "validation_f1": validation_f1,
            "model_state_dict":
                model.state_dict(),
            "optimizer_state_dict":
                optimizer.state_dict(),
            "classes":
                encoder.classes_.tolist(),
            "feature_names":
                feature_names,
            "feature_mean": mean,
            "feature_std": std,
            "architecture": {
                "type":
                    "CNN + Autoencoder",
                "use_lstm": False,
            },
        },
        path,
    )


def smoke_test_dataset(
    dataset: str,
    max_batches: int,
) -> None:

    print("\n")
    print("=" * 70)
    print(
        f"SMOKE TEST: {dataset}"
    )
    print("=" * 70)

    feature_names, target = (
        inspect_schema(dataset)
    )

    print(
        "Target        :",
        target,
    )

    print(
        "Feature count :",
        len(feature_names),
    )

    class_counts = (
        collect_class_counts(
            dataset,
            feature_names,
            target,
        )
    )

    encoder = create_encoder(
        class_counts
    )

    mean, std = (
        compute_feature_stats(
            dataset,
            feature_names,
            target,
        )
    )

    model = build_model(
        dataset_name=dataset,
        num_classes=len(
            encoder.classes_
        ),
        use_lstm=False,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    class_weights = (
        create_class_weights(
            encoder,
            class_counts,
        ).to(DEVICE)
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    model.train()

    batches_processed = 0
    rows_processed = 0

    for x, labels in iter_batches(
        dataset,
        "train",
        feature_names,
        target,
        BATCH_SIZE,
    ):

        y = encode_labels(
            labels,
            encoder,
        )

        x = (
            x - mean
        ) / std

        x_tensor = torch.from_numpy(
            x
        ).to(DEVICE)

        y_tensor = torch.from_numpy(
            y
        ).to(DEVICE)

        optimizer.zero_grad(
            set_to_none=True
        )

        output = model_forward(
            model,
            x_tensor,
        )

        logits = output[
            "logits"
        ]

        reconstruction = output[
            "reconstruction"
        ]

        classification_loss = (
            criterion(
                logits,
                y_tensor,
            )
        )

        reconstruction_loss = (
            torch.mean(
                (
                    reconstruction
                    - x_tensor
                ) ** 2
            )
        )

        loss = (
            classification_loss
            + 0.05
            * reconstruction_loss
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            MAX_GRAD_NORM,
        )

        optimizer.step()

        batches_processed += 1
        rows_processed += len(y)

        print(
            f"Batch {batches_processed}: "
            f"rows={rows_processed:,}, "
            f"classification_loss="
            f"{classification_loss.item():.6f}, "
            f"reconstruction_loss="
            f"{reconstruction_loss.item():.6f}"
        )

        if batches_processed >= max_batches:
            break

    validation = evaluate(
        model,
        dataset,
        "validation",
        feature_names,
        target,
        encoder,
        mean,
        std,
        DEVICE,
        max_batches=max_batches,
    )

    print("\nSmoke-test validation:")
    print(
        "Rows:",
        validation["rows"],
    )
    print(
        "Accuracy:",
        f"{validation['accuracy']:.6f}",
    )
    print(
        "Weighted F1:",
        f"{validation['weighted_f1']:.6f}",
    )

    print("\n" + "=" * 70)
    print(
        "SMOKE TEST PASSED:",
        dataset,
    )
    print(
        "No checkpoint was saved."
    )
    print(
        "No full training was performed."
    )
    print("=" * 70)


def train_dataset(
    dataset: str,
    epochs: int,
) -> None:

    print("\n")
    print("=" * 70)
    print(
        f"FULL TRAINING: {dataset}"
    )
    print("=" * 70)

    feature_names, target = (
        inspect_schema(dataset)
    )

    class_counts = (
        collect_class_counts(
            dataset,
            feature_names,
            target,
        )
    )

    encoder = create_encoder(
        class_counts
    )

    mean, std = (
        compute_feature_stats(
            dataset,
            feature_names,
            target,
        )
    )

    model = build_model(
        dataset_name=dataset,
        num_classes=len(
            encoder.classes_
        ),
        use_lstm=False,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    class_weights = (
        create_class_weights(
            encoder,
            class_counts,
        ).to(DEVICE)
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    output_dir = (
        OUTPUT_ROOT
        / dataset
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        REPORT_ROOT
        / f"training_{dataset}.json"
    )

    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_f1 = -1.0
    best_epoch = None
    history = []

    for epoch in range(
        1,
        epochs + 1,
    ):

        print("\n")
        print("-" * 70)
        print(
            f"{dataset} "
            f"Epoch {epoch}/{epochs}"
        )
        print("-" * 70)

        model.train()

        running_loss = 0.0
        running_rows = 0
        correct = 0

        for x, labels in iter_batches(
            dataset,
            "train",
            feature_names,
            target,
            BATCH_SIZE,
        ):

            y = encode_labels(
                labels,
                encoder,
            )

            x = (
                x - mean
            ) / std

            x_tensor = torch.from_numpy(
                x
            ).to(DEVICE)

            y_tensor = torch.from_numpy(
                y
            ).to(DEVICE)

            optimizer.zero_grad(
                set_to_none=True
            )

            output = model_forward(
                model,
                x_tensor,
            )

            logits = output[
                "logits"
            ]

            reconstruction = output[
                "reconstruction"
            ]

            classification_loss = (
                criterion(
                    logits,
                    y_tensor,
                )
            )

            reconstruction_loss = (
                torch.mean(
                    (
                        reconstruction
                        - x_tensor
                    ) ** 2
                )
            )

            loss = (
                classification_loss
                + 0.05
                * reconstruction_loss
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                MAX_GRAD_NORM,
            )

            optimizer.step()

            rows = len(y)

            running_loss += (
                float(loss.item())
                * rows
            )

            running_rows += rows

            correct += int(
                (
                    torch.argmax(
                        logits.detach(),
                        dim=1,
                    )
                    == y_tensor
                ).sum().item()
            )

        train_loss = (
            running_loss
            / running_rows
        )

        train_accuracy = (
            correct
            / running_rows
        )

        validation = evaluate(
            model,
            dataset,
            "validation",
            feature_names,
            target,
            encoder,
            mean,
            std,
            DEVICE,
        )

        print(
            "Training rows:",
            f"{running_rows:,}",
        )

        print(
            "Training loss:",
            f"{train_loss:.6f}",
        )

        print(
            "Training accuracy:",
            f"{train_accuracy:.6f}",
        )

        print(
            "Validation loss:",
            f"{validation['loss']:.6f}",
        )

        print(
            "Validation accuracy:",
            f"{validation['accuracy']:.6f}",
        )

        print(
            "Validation weighted F1:",
            f"{validation['weighted_f1']:.6f}",
        )

        history.append(
            {
                "epoch": epoch,
                "train_rows":
                    running_rows,
                "train_loss":
                    train_loss,
                "train_accuracy":
                    train_accuracy,
                "validation":
                    validation,
            }
        )

        save_checkpoint(
            output_dir
            / f"checkpoint_epoch_{epoch}.pt",
            model,
            optimizer,
            epoch,
            validation[
                "weighted_f1"
            ],
            encoder,
            mean,
            std,
            feature_names,
            dataset,
        )

        if (
            validation["weighted_f1"]
            > best_f1
        ):

            best_f1 = (
                validation[
                    "weighted_f1"
                ]
            )

            best_epoch = epoch

            save_checkpoint(
                output_dir
                / "best_model.pt",
                model,
                optimizer,
                epoch,
                best_f1,
                encoder,
                mean,
                std,
                feature_names,
                dataset,
            )

            print(
                "BEST MODEL UPDATED."
            )

        with report_path.open(
            "w",
            encoding="utf-8",
        ) as handle:

            json.dump(
                {
                    "dataset": dataset,
                    "status":
                        "training_in_progress",
                    "architecture":
                        "CNN + Autoencoder",
                    "lstm_enabled":
                        False,
                    "best_epoch":
                        best_epoch,
                    "best_validation_f1":
                        best_f1,
                    "history":
                        history,
                },
                handle,
                indent=2,
            )

    print("\n")
    print(
        "Evaluating test partition..."
    )

    test_metrics = evaluate(
        model,
        dataset,
        "test",
        feature_names,
        target,
        encoder,
        mean,
        std,
        DEVICE,
    )

    final_report = {
        "dataset": dataset,
        "status": "completed",
        "architecture":
            "CNN + Autoencoder",
        "lstm_enabled": False,
        "feature_count":
            len(feature_names),
        "target": target,
        "classes":
            encoder.classes_.tolist(),
        "best_epoch":
            best_epoch,
        "best_validation_f1":
            best_f1,
        "history":
            history,
        "test":
            test_metrics,
    }

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            final_report,
            handle,
            indent=2,
        )

    np.save(
        output_dir
        / "feature_mean.npy",
        mean,
    )

    np.save(
        output_dir
        / "feature_std.npy",
        std,
    )

    print("\n")
    print("=" * 70)
    print(
        f"TEST RESULTS: {dataset}"
    )
    print("=" * 70)

    print(
        "Test rows:",
        f"{test_metrics['rows']:,}",
    )

    print(
        "Accuracy:",
        f"{test_metrics['accuracy']:.6f}",
    )

    print(
        "Weighted precision:",
        f"{test_metrics['weighted_precision']:.6f}",
    )

    print(
        "Weighted recall:",
        f"{test_metrics['weighted_recall']:.6f}",
    )

    print(
        "Weighted F1:",
        f"{test_metrics['weighted_f1']:.6f}",
    )


def parse_args():

    parser = argparse.ArgumentParser(
        description=
        "NeuroShield streaming trainer"
    )

    parser.add_argument(
        "--dataset",
        choices=list(
            DATASET_CONFIG.keys()
        ) + ["all"],
        default="all",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )

    parser.add_argument(
        "--smoke-batches",
        type=int,
        default=3,
    )

    return parser.parse_args()


DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


def main():

    set_seed()

    args = parse_args()

    check_training_authorization()

    print("=" * 70)
    print("NEUROSHIELD STREAMING TRAINER")
    print("=" * 70)

    print(
        "PyTorch:",
        torch.__version__,
    )

    print(
        "Device:",
        DEVICE,
    )

    print(
        "Batch size:",
        BATCH_SIZE,
    )

    print(
        "LSTM:",
        "OFF",
    )

    if args.smoke_test:

        datasets = (
            list(DATASET_CONFIG.keys())
            if args.dataset == "all"
            else [args.dataset]
        )

        for dataset in datasets:

            smoke_test_dataset(
                dataset,
                args.smoke_batches,
            )

        return

    datasets = (
        list(DATASET_CONFIG.keys())
        if args.dataset == "all"
        else [args.dataset]
    )

    for dataset in datasets:

        train_dataset(
            dataset,
            args.epochs,
        )

    print("\n")
    print("=" * 70)
    print("TRAINING RUN COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()



