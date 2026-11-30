import sys
from pathlib import Path
import json

import numpy as np
import pyarrow.parquet as pq
import torch

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from model.models.hybrid_neuroshield import build_model


DATA_ROOT = PROJECT_ROOT / "data" / "preprocessed"
MODEL_ROOT = PROJECT_ROOT / "model" / "saved_models"
EVAL_ROOT = PROJECT_ROOT / "model" / "evaluation"


DATASETS = {
    "cicids2017": {
        "target": "Label",
        "benign": "BENIGN",
    },
    "cicids2018": {
        "target": "Label",
        "benign": "Benign",
    },
    "ciciot2023": {
        "target": "label",
        "benign": "BenignTraffic",
    },
    "unsw_nb15": {
        "target": "attack_cat",
        "benign": "Normal",
    },
}


PERCENTILES = {
    "p95": 95.0,
    "p99": 99.0,
    "p995": 99.5,
    "p999": 99.9,
}


def load_model(dataset):

    checkpoint_path = (
        MODEL_ROOT
        / dataset
        / "best_model.pt"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    feature_names = checkpoint["feature_names"]
    classes = checkpoint["classes"]

    model = build_model(
        dataset,
        len(classes),
        use_lstm=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    mean = np.asarray(
        checkpoint["feature_mean"],
        dtype=np.float32,
    )

    std = np.asarray(
        checkpoint["feature_std"],
        dtype=np.float32,
    )

    std = np.where(
        std < 1e-8,
        1.0,
        std,
    )

    return (
        model,
        feature_names,
        mean,
        std,
    )


def load_thresholds(dataset):

    path = (
        EVAL_ROOT
        / f"{dataset}_benign_thresholds.json"
    )

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as handle:

        report = json.load(handle)

    return report["thresholds"]


def evaluate_dataset(dataset):

    config = DATASETS[dataset]

    (
        model,
        feature_names,
        mean,
        std,
    ) = load_model(dataset)

    thresholds = load_thresholds(
        dataset
    )

    test_root = (
        DATA_ROOT
        / dataset
        / "test"
    )

    files = sorted(
        test_root.glob("*.parquet")
    )

    print()
    print("=" * 70)
    print(dataset)
    print("=" * 70)

    print(
        f"Test files       : {len(files)}"
    )

    print(
        f"Benign label     : {config['benign']}"
    )

    threshold_values = {
        key: float(value)
        for key, value in thresholds.items()
    }

    threshold_results = {}

    for key in threshold_values:

        threshold_results[key] = {
            "threshold": threshold_values[key],
            "total": 0,
            "benign": 0,
            "attack": 0,
            "benign_predicted_anomaly": 0,
            "benign_predicted_normal": 0,
            "attack_predicted_anomaly": 0,
            "attack_predicted_normal": 0,
        }

    class_stats = {}

    for key in threshold_values:

        class_stats[key] = {}

    total_rows = 0

    with torch.no_grad():

        for file_index, file_path in enumerate(
            files,
            1,
        ):

            print(
                f"Processing file "
                f"{file_index}/{len(files)}: "
                f"{file_path.name}"
            )

            parquet = pq.ParquetFile(
                file_path
            )

            columns = (
                feature_names
                + [config["target"]]
            )

            for batch in parquet.iter_batches(
                batch_size=2048,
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

                x = (
                    x - mean
                ) / std

                labels = batch.column(
                    config["target"]
                ).to_pylist()

                tensor = torch.from_numpy(
                    x.astype(np.float32)
                )

                output = model(
                    tensor
                )

                reconstruction = (
                    output["reconstruction"]
                )

                errors = torch.mean(
                    (
                        reconstruction
                        - tensor
                    ) ** 2,
                    dim=1,
                ).cpu().numpy()

                for label, error in zip(
                    labels,
                    errors,
                ):

                    label = (
                        ""
                        if label is None
                        else str(label)
                    )

                    is_benign = (
                        label
                        == config["benign"]
                    )

                    total_rows += 1

                    for key, threshold in threshold_values.items():

                        result = (
                            threshold_results[key]
                        )

                        result["total"] += 1

                        if is_benign:

                            result["benign"] += 1

                        else:

                            result["attack"] += 1

                        predicted_anomaly = (
                            float(error)
                            >= threshold
                        )

                        if is_benign:

                            if predicted_anomaly:

                                result[
                                    "benign_predicted_anomaly"
                                ] += 1

                            else:

                                result[
                                    "benign_predicted_normal"
                                ] += 1

                        else:

                            if predicted_anomaly:

                                result[
                                    "attack_predicted_anomaly"
                                ] += 1

                            else:

                                result[
                                    "attack_predicted_normal"
                                ] += 1

                        if label not in class_stats[key]:

                            class_stats[key][label] = {
                                "rows": 0,
                                "predicted_anomaly": 0,
                                "predicted_normal": 0,
                            }

                        class_stats[key][label][
                            "rows"
                        ] += 1

                        if predicted_anomaly:

                            class_stats[key][label][
                                "predicted_anomaly"
                            ] += 1

                        else:

                            class_stats[key][label][
                                "predicted_normal"
                            ] += 1

    final_results = {}

    for key, result in threshold_results.items():

        benign = result["benign"]
        attack = result["attack"]

        tp = result[
            "attack_predicted_anomaly"
        ]

        fn = result[
            "attack_predicted_normal"
        ]

        fp = result[
            "benign_predicted_anomaly"
        ]

        tn = result[
            "benign_predicted_normal"
        ]

        attack_detection_rate = (
            tp / attack
            if attack
            else 0.0
        )

        false_positive_rate = (
            fp / benign
            if benign
            else 0.0
        )

        precision = (
            tp / (tp + fp)
            if (tp + fp)
            else 0.0
        )

        f1 = (
            2.0
            * precision
            * attack_detection_rate
            / (
                precision
                + attack_detection_rate
            )
            if (
                precision
                + attack_detection_rate
            )
            else 0.0
        )

        specificity = (
            tn / (tn + fp)
            if (tn + fp)
            else 0.0
        )

        final_results[key] = {
            "threshold": result["threshold"],
            "total_rows": result["total"],
            "benign_rows": benign,
            "attack_rows": attack,
            "true_positive_attack": tp,
            "false_negative_attack": fn,
            "false_positive_benign": fp,
            "true_negative_benign": tn,
            "attack_detection_rate": attack_detection_rate,
            "false_positive_rate": false_positive_rate,
            "precision": precision,
            "f1": f1,
            "specificity": specificity,
        }

    class_results = {}

    for key, classes in class_stats.items():

        class_results[key] = {}

        for label, stats in classes.items():

            rows = stats["rows"]

            detection_rate = (
                stats["predicted_anomaly"]
                / rows
                if rows
                else 0.0
            )

            class_results[key][label] = {
                "rows": rows,
                "predicted_anomaly": (
                    stats["predicted_anomaly"]
                ),
                "predicted_normal": (
                    stats["predicted_normal"]
                ),
                "detection_rate": detection_rate,
            }

    report = {
        "dataset": dataset,
        "evaluation_partition": "test",
        "benign_label": config["benign"],
        "total_test_rows": total_rows,
        "threshold_source": (
            "benign_validation_percentiles"
        ),
        "thresholds": final_results,
        "per_class_results": class_results,
        "methodology": {
            "score": (
                "mean_squared_reconstruction_error"
            ),
            "decision_rule": (
                "anomaly if reconstruction_error "
                ">= threshold"
            ),
            "training_performed": False,
            "threshold_selected_from_test": False,
            "zero_day_claim": False,
            "interpretation": (
                "reconstruction-based "
                "anomaly-detection baseline"
            ),
        },
        "checkpoint": str(
            MODEL_ROOT
            / dataset
            / "best_model.pt"
        ),
    }

    output_path = (
        EVAL_ROOT
        / f"{dataset}_anomaly_evaluation.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            report,
            handle,
            indent=2,
        )

    print()
    print(
        f"Total test rows: {total_rows:,}"
    )

    print()
    print(
        "ANOMALY RESULTS"
    )

    print(
        "-" * 70
    )

    for key, result in final_results.items():

        print()
        print(
            f"{key.upper()} "
            f"(threshold={result['threshold']:.6f})"
        )

        print(
            f"  Attack detection rate : "
            f"{result['attack_detection_rate']:.6f}"
        )

        print(
            f"  False positive rate   : "
            f"{result['false_positive_rate']:.6f}"
        )

        print(
            f"  Precision             : "
            f"{result['precision']:.6f}"
        )

        print(
            f"  F1                    : "
            f"{result['f1']:.6f}"
        )

        print(
            f"  Specificity           : "
            f"{result['specificity']:.6f}"
        )

        print(
            f"  TP={result['true_positive_attack']:,} "
            f"FN={result['false_negative_attack']:,} "
            f"FP={result['false_positive_benign']:,} "
            f"TN={result['true_negative_benign']:,}"
        )

    print()
    print(
        f"Report saved: {output_path}"
    )


def main():

    for dataset in DATASETS:

        evaluate_dataset(dataset)

    print()
    print("=" * 70)
    print(
        "FIXED-THRESHOLD ANOMALY EVALUATION COMPLETE"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
