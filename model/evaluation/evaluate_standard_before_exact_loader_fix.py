"""
NeuroShield Streaming Standard Evaluator

Evaluates verified best checkpoints on the Stage-5 TEST partitions.

IMPORTANT:
- No training is performed.
- Evaluation is streaming and RAM-safe.
- LSTM remains OFF.
- Uses checkpoint-stored feature names, class names, mean and std.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

from model.models.hybrid_neuroshield import build_model


ROOT = Path(__file__).resolve().parents[2]
SPLITS_ROOT = ROOT / "data" / "splits"
MODELS_ROOT = ROOT / "model" / "saved_models"
REPORT_ROOT = ROOT / "model" / "evaluation"

BATCH_SIZE = 2048

DATASETS = {
    "cicids2017": {
        "target": "Label",
        "input_dim": 78,
    },
    "cicids2018": {
        "target": "Label",
        "input_dim": 79,
    },
    "ciciot2023": {
        "target": "label",
        "input_dim": 46,
    },
    "unsw_nb15": {
        "target": "attack_cat",
        "input_dim": 34,
    },
}


def load_checkpoint(dataset):
    checkpoint_path = MODELS_ROOT / dataset / "best_model.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    return checkpoint


def get_feature_columns(checkpoint, target):
    feature_names = checkpoint.get("feature_names")

    if not feature_names:
        raise ValueError(
            "Checkpoint does not contain feature_names."
        )

    return list(feature_names)


def create_model(dataset, checkpoint):
    classes = checkpoint["classes"]
    feature_names = checkpoint["feature_names"]

    model = build_model(
        dataset,
        num_classes=len(classes),
        use_lstm=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    expected_dim = len(feature_names)

    if model.input_dim != expected_dim:
        raise ValueError(
            f"Feature dimension mismatch for {dataset}: "
            f"model={model.input_dim}, checkpoint={expected_dim}"
        )

    return model


def iter_parquet_batches(path, feature_columns, target):
    parquet = pq.ParquetFile(path)

    available = set(parquet.schema_arrow.names)

    missing = [
        col for col in feature_columns
        if col not in available
    ]

    if target not in available:
        raise ValueError(
            f"Target '{target}' missing from {path}"
        )

    if missing:
        raise ValueError(
            f"Missing feature columns in {path}: {missing}"
        )

    columns = feature_columns + [target]

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=columns,
    ):
        df = batch.to_pandas()

        X = df[feature_columns].apply(
            pd.to_numeric,
            errors="coerce",
        )

        y = df[target]

        X = X.replace([np.inf, -np.inf], np.nan)

        X = X.fillna(0.0)

        X_np = X.to_numpy(dtype=np.float32)

        yield X_np, y


def encode_labels(labels, classes):
    mapping = {
        str(name): idx
        for idx, name in enumerate(classes)
    }

    encoded = []

    for value in labels:
        key = str(value)

        if key not in mapping:
            raise ValueError(
                f"Unknown label encountered: {value}"
            )

        encoded.append(mapping[key])

    return np.asarray(encoded, dtype=np.int64)


def evaluate_dataset(dataset):
    print("=" * 70)
    print(f"EVALUATING: {dataset}")
    print("=" * 70)

    config = DATASETS[dataset]

    checkpoint = load_checkpoint(dataset)

    classes = checkpoint["classes"]
    feature_columns = get_feature_columns(
        checkpoint,
        config["target"],
    )

    mean = np.asarray(
        checkpoint["feature_mean"],
        dtype=np.float32,
    )

    std = np.asarray(
        checkpoint["feature_std"],
        dtype=np.float32,
    )

    std = np.where(std == 0, 1.0, std)

    model = create_model(dataset, checkpoint)

    test_root = SPLITS_ROOT / dataset / "test"

    files = sorted(test_root.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No test Parquet files found: {test_root}"
        )

    confusion = np.zeros(
        (len(classes), len(classes)),
        dtype=np.int64,
    )

    total_rows = 0

    reconstruction_sum = 0.0
    reconstruction_sq_sum = 0.0
    reconstruction_count = 0

    with torch.no_grad():

        for file_index, parquet_path in enumerate(files, start=1):

            print(
                f"[{file_index}/{len(files)}] "
                f"{parquet_path.name}"
            )

            for X_np, y_raw in iter_parquet_batches(
                parquet_path,
                feature_columns,
                config["target"],
            ):

                y_np = encode_labels(
                    y_raw,
                    classes,
                )

                X_np = (
                    X_np - mean
                ) / std

                X = torch.from_numpy(
                    X_np.astype(np.float32)
                )

                output = model(X)

                logits = output["logits"]

                reconstruction = output["reconstruction"]

                predicted = (
                    torch.argmax(
                        logits,
                        dim=1,
                    )
                    .cpu()
                    .numpy()
                )

                np.add.at(
                    confusion,
                    (y_np, predicted),
                    1,
                )

                reconstruction_error = (
                    (reconstruction - X) ** 2
                ).mean(dim=1)

                errors = (
                    reconstruction_error
                    .cpu()
                    .numpy()
                )

                reconstruction_sum += float(
                    errors.sum()
                )

                reconstruction_sq_sum += float(
                    np.square(errors).sum()
                )

                reconstruction_count += len(errors)

                total_rows += len(y_np)

    correct = np.trace(confusion)

    accuracy = (
        correct / total_rows
        if total_rows
        else 0.0
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            np.repeat(
                np.arange(len(classes)),
                confusion.sum(axis=1),
            ),
            np.repeat(
                np.arange(len(classes)),
                confusion.sum(axis=0),
            ),
            labels=np.arange(len(classes)),
            zero_division=0,
        )
    )

    # Calculate weighted metrics directly from confusion matrix.
    true_support = confusion.sum(axis=1)

    predicted_support = confusion.sum(axis=0)

    tp = np.diag(confusion).astype(np.float64)

    fp = predicted_support.astype(np.float64) - tp

    fn = true_support.astype(np.float64) - tp

    class_precision = np.divide(
        tp,
        tp + fp,
        out=np.zeros_like(tp),
        where=(tp + fp) != 0,
    )

    class_recall = np.divide(
        tp,
        tp + fn,
        out=np.zeros_like(tp),
        where=(tp + fn) != 0,
    )

    class_f1 = np.divide(
        2 * class_precision * class_recall,
        class_precision + class_recall,
        out=np.zeros_like(tp),
        where=(class_precision + class_recall) != 0,
    )

    total_support = true_support.sum()

    weighted_precision = (
        np.sum(class_precision * true_support)
        / total_support
        if total_support
        else 0.0
    )

    weighted_recall = (
        np.sum(class_recall * true_support)
        / total_support
        if total_support
        else 0.0
    )

    weighted_f1 = (
        np.sum(class_f1 * true_support)
        / total_support
        if total_support
        else 0.0
    )

    reconstruction_mean = (
        reconstruction_sum / reconstruction_count
        if reconstruction_count
        else 0.0
    )

    reconstruction_variance = (
        reconstruction_sq_sum / reconstruction_count
        - reconstruction_mean ** 2
        if reconstruction_count
        else 0.0
    )

    reconstruction_variance = max(
        reconstruction_variance,
        0.0,
    )

    reconstruction_std = np.sqrt(
        reconstruction_variance
    )

    per_class = []

    for index, class_name in enumerate(classes):

        per_class.append(
            {
                "class": str(class_name),
                "support": int(true_support[index]),
                "precision": float(class_precision[index]),
                "recall": float(class_recall[index]),
                "f1": float(class_f1[index]),
                "true_positives": int(tp[index]),
                "false_positives": int(fp[index]),
                "false_negatives": int(fn[index]),
            }
        )

    result = {
        "dataset": dataset,
        "checkpoint_epoch": int(
            checkpoint.get("epoch", -1)
        ),
        "test_rows": int(total_rows),
        "class_count": len(classes),
        "accuracy": float(accuracy),
        "weighted_precision": float(
            weighted_precision
        ),
        "weighted_recall": float(
            weighted_recall
        ),
        "weighted_f1": float(weighted_f1),
        "reconstruction_error_mean": float(
            reconstruction_mean
        ),
        "reconstruction_error_std": float(
            reconstruction_std
        ),
        "reconstruction_error_count": int(
            reconstruction_count
        ),
        "classes": [
            str(x) for x in classes
        ],
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }

    output_path = (
        REPORT_ROOT /
        f"{dataset}_standard_evaluation.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
        )

    print("")
    print(f"Test rows              : {total_rows:,}")
    print(f"Accuracy               : {accuracy:.6f}")
    print(
        f"Weighted precision     : "
        f"{weighted_precision:.6f}"
    )
    print(
        f"Weighted recall        : "
        f"{weighted_recall:.6f}"
    )
    print(
        f"Weighted F1            : "
        f"{weighted_f1:.6f}"
    )
    print(
        f"Reconstruction mean    : "
        f"{reconstruction_mean:.8f}"
    )
    print(
        f"Reconstruction std     : "
        f"{reconstruction_std:.8f}"
    )
    print("")
    print(f"Report saved: {output_path}")

    return result


def main():
    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {}

    for dataset in DATASETS:
        results[dataset] = evaluate_dataset(
            dataset
        )

    summary_path = (
        REPORT_ROOT /
        "standard_evaluation_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            results,
            f,
            indent=2,
        )

    print("")
    print("=" * 70)
    print("STANDARD EVALUATION COMPLETE")
    print("=" * 70)
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
