from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch

from model.models.hybrid_neuroshield import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_ROOT = PROJECT_ROOT / "data" / "preprocessed"
MODEL_ROOT = PROJECT_ROOT / "model" / "saved_models"
REPORT_ROOT = PROJECT_ROOT / "model" / "evaluation"

BATCH_SIZE = 2048

DATASET_CONFIG = {
    "cicids2017": {
        "target": "Label",
    },
    "cicids2018": {
        "target": "Label",
    },
    "ciciot2023": {
        "target": "label",
    },
    "unsw_nb15": {
        "target": "attack_cat",
    },
}


def parquet_files(dataset: str) -> List[Path]:
    root = SPLIT_ROOT / dataset / "test"

    if not root.exists():
        raise FileNotFoundError(
            f"Missing test partition: {root}"
        )

    files = sorted(root.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found: {root}"
        )

    return files


def load_checkpoint(dataset: str) -> Dict:
    checkpoint_path = (
        MODEL_ROOT
        / dataset
        / "best_model.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {checkpoint_path}"
        )

    return torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )


def exact_iter_batches(
    dataset: str,
    feature_names: List[str],
    target: str,
):
    """
    Matches the trainer's iter_batches() preprocessing exactly.
    """

    columns = feature_names + [target]

    for file_path in parquet_files(dataset):

        parquet = pq.ParquetFile(file_path)

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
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

            x = np.column_stack(arrays)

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


def evaluate_dataset(dataset: str) -> Dict:

    if dataset not in DATASET_CONFIG:
        raise ValueError(
            f"Unknown dataset: {dataset}"
        )

    print("=" * 70)
    print(f"EXACT STANDARD EVALUATION: {dataset}")
    print("=" * 70)

    checkpoint = load_checkpoint(dataset)

    classes = list(
        checkpoint["classes"]
    )

    feature_names = list(
        checkpoint["feature_names"]
    )

    feature_mean = np.asarray(
        checkpoint["feature_mean"],
        dtype=np.float32,
    )

    feature_std = np.asarray(
        checkpoint["feature_std"],
        dtype=np.float32,
    )

    target = DATASET_CONFIG[dataset]["target"]

    if len(feature_names) != len(feature_mean):
        raise RuntimeError(
            "Feature count does not match feature_mean."
        )

    if len(feature_names) != len(feature_std):
        raise RuntimeError(
            "Feature count does not match feature_std."
        )

    feature_std = np.where(
        feature_std == 0.0,
        1.0,
        feature_std,
    ).astype(np.float32)

    model = build_model(
        dataset,
        num_classes=len(classes),
        use_lstm=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    num_classes = len(classes)

    confusion = np.zeros(
        (num_classes, num_classes),
        dtype=np.int64,
    )

    total_rows = 0

    reconstruction_sum = 0.0
    reconstruction_sq_sum = 0.0

    class_to_index = {
        str(label): index
        for index, label in enumerate(classes)
    }

    with torch.no_grad():

        for file_index, file_path in enumerate(
            parquet_files(dataset),
            start=1,
        ):

            file_rows = 0

            for x, labels in exact_iter_batches(
                dataset,
                feature_names,
                target,
            ):

                # EXACT trainer normalization
                x = (
                    x - feature_mean
                ) / feature_std

                x = np.nan_to_num(
                    x,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )

                x_tensor = torch.from_numpy(
                    x
                )

                output = model(
                    x_tensor
                )

                logits = output["logits"]

                reconstruction = (
                    output["reconstruction"]
                )

                predicted = torch.argmax(
                    logits,
                    dim=1,
                ).cpu().numpy()

                true_indices = np.asarray(
                    [
                        class_to_index.get(
                            label,
                            -1,
                        )
                        for label in labels
                    ],
                    dtype=np.int64,
                )

                valid = true_indices >= 0

                if not np.all(valid):
                    unknown = sorted(
                        set(
                            label
                            for label, ok in zip(
                                labels,
                                valid,
                            )
                            if not ok
                        )
                    )

                    raise RuntimeError(
                        f"Unknown test labels: {unknown}"
                    )

                np.add.at(
                    confusion,
                    (
                        true_indices,
                        predicted,
                    ),
                    1,
                )

                reconstruction_error = (
                    torch.mean(
                        (
                            reconstruction
                            - x_tensor
                        ) ** 2,
                        dim=1,
                    )
                    .cpu()
                    .numpy()
                )

                reconstruction_sum += float(
                    reconstruction_error.sum()
                )

                reconstruction_sq_sum += float(
                    np.square(
                        reconstruction_error
                    ).sum()
                )

                batch_rows = len(labels)

                total_rows += batch_rows
                file_rows += batch_rows

            print(
                f"[{file_index}/{len(parquet_files(dataset))}] "
                f"{file_path.name}: "
                f"{file_rows:,} rows"
            )

    if total_rows == 0:
        raise RuntimeError(
            "No test rows were evaluated."
        )

    true_total = confusion.sum()

    accuracy = (
        np.trace(confusion)
        / true_total
    )

    row_totals = confusion.sum(axis=1)
    column_totals = confusion.sum(axis=0)

    true_positive = np.diag(confusion)

    precision = np.divide(
        true_positive,
        column_totals,
        out=np.zeros(num_classes),
        where=column_totals != 0,
    )

    recall = np.divide(
        true_positive,
        row_totals,
        out=np.zeros(num_classes),
        where=row_totals != 0,
    )

    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros(num_classes),
        where=(precision + recall) != 0,
    )

    weights = (
        row_totals
        / true_total
    )

    weighted_precision = float(
        np.sum(
            precision * weights
        )
    )

    weighted_recall = float(
        np.sum(
            recall * weights
        )
    )

    weighted_f1 = float(
        np.sum(
            f1 * weights
        )
    )

    reconstruction_mean = (
        reconstruction_sum
        / total_rows
    )

    reconstruction_variance = max(
        0.0,
        (
            reconstruction_sq_sum
            / total_rows
        )
        - reconstruction_mean ** 2,
    )

    reconstruction_std = (
        reconstruction_variance ** 0.5
    )

    report = {
        "dataset": dataset,
        "evaluation_partition": "test",
        "rows": int(total_rows),
        "classes": classes,
        "feature_count": len(feature_names),
        "accuracy": float(accuracy),
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "reconstruction_error_mean": float(
            reconstruction_mean
        ),
        "reconstruction_error_std": float(
            reconstruction_std
        ),
        "confusion_matrix": confusion.tolist(),
        "preprocessing": {
            "loader": "exact_trainer_iter_batches",
            "dtype": "float32",
            "nan_to_num": {
                "nan": 0.0,
                "posinf": 0.0,
                "neginf": 0.0,
            },
            "normalization": "(x - training_mean) / training_std",
            "batch_size": BATCH_SIZE,
            "use_threads": False,
        },
        "checkpoint": str(
            MODEL_ROOT
            / dataset
            / "best_model.pt"
        ),
    }

    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        REPORT_ROOT
        / f"{dataset}_standard_evaluation.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            report,
            handle,
            indent=2,
        )

    print()
    print("=" * 70)
    print(f"TEST RESULTS: {dataset}")
    print("=" * 70)
    print(
        f"Test rows: {total_rows:,}"
    )
    print(
        f"Accuracy: {accuracy:.6f}"
    )
    print(
        f"Weighted precision: "
        f"{weighted_precision:.6f}"
    )
    print(
        f"Weighted recall: "
        f"{weighted_recall:.6f}"
    )
    print(
        f"Weighted F1: "
        f"{weighted_f1:.6f}"
    )
    print(
        f"Reconstruction mean: "
        f"{reconstruction_mean:.6f}"
    )
    print(
        f"Reconstruction std: "
        f"{reconstruction_std:.6f}"
    )
    print()
    print(
        f"Report saved: {output_path}"
    )

    return report


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(
            DATASET_CONFIG.keys()
        ),
    )

    args = parser.parse_args()

    evaluate_dataset(
        args.dataset
    )
