from pathlib import Path
import sys
import json
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.models.hybrid_neuroshield import build_model


EXPERIMENT_DIR = (
    PROJECT_ROOT
    / "model"
    / "zero_day"
    / "cicids2017_dos_hulk"
)

CHECKPOINT_PATH = (
    EXPERIMENT_DIR
    / "checkpoints"
    / "best_model.pt"
)

THRESHOLD_PATH = (
    EXPERIMENT_DIR
    / "reports"
    / "zero_day_threshold_report.json"
)

FEATURE_SCHEMA_PATH = (
    EXPERIMENT_DIR
    / "feature_schema.json"
)

MEAN_PATH = EXPERIMENT_DIR / "feature_mean.npy"
STD_PATH = EXPERIMENT_DIR / "feature_std.npy"

TEST_ROOT = (
    PROJECT_ROOT
    / "data"
    / "preprocessed"
    / "cicids2017"
    / "test"
)

REPORT_PATH = (
    EXPERIMENT_DIR
    / "reports"
    / "final_zero_day_evaluation.json"
)

LABEL_COLUMN = "Label"
BENIGN_LABEL = "BENIGN"
HELD_OUT_ATTACK = "DoS Hulk"

BATCH_SIZE = 2048
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fail(message):
    raise RuntimeError(message)


def load_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def validate_paths():
    required = [
        CHECKPOINT_PATH,
        THRESHOLD_PATH,
        FEATURE_SCHEMA_PATH,
        MEAN_PATH,
        STD_PATH,
    ]

    for path in required:
        if not path.exists():
            fail(f"Required file missing: {path}")

    if not TEST_ROOT.exists():
        fail(f"Test directory missing: {TEST_ROOT}")

    TEST_FILES = sorted(TEST_ROOT.glob("*.parquet"))

    if not TEST_FILES:
        fail(f"No test parquet files found: {TEST_ROOT}")

    return TEST_FILES


def load_checkpoint():
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    experiment = checkpoint.get("experiment", {})

    if isinstance(experiment, dict):
        held_out_attack = experiment.get("held_out_attack")
        dataset_name = experiment.get("dataset")
    else:
        held_out_attack = HELD_OUT_ATTACK
        dataset_name = "cicids2017"

    if held_out_attack != HELD_OUT_ATTACK:
        fail("Checkpoint held-out attack does not match DoS Hulk.")

    if dataset_name != "cicids2017":
        fail("Checkpoint dataset is not CICIDS2017.")

    architecture = checkpoint.get("architecture", {})

    if isinstance(architecture, dict):
        if architecture.get("use_lstm", False):
            fail("LSTM must remain disabled.")

        architecture_type = architecture.get("type")

        if architecture_type != "CNN + Autoencoder":
            fail("Unexpected zero-day architecture.")

    feature_names = checkpoint.get("feature_names")

    if not feature_names:
        fail("Checkpoint does not contain feature names.")

    if len(feature_names) != 78:
        fail(
            f"Expected 78 features, found {len(feature_names)}."
        )

    return checkpoint, feature_names


def validate_feature_schema(feature_names):
    schema = load_json(FEATURE_SCHEMA_PATH)

    schema_features = schema.get("feature_names")

    if schema_features != feature_names:
        fail("Feature order does not match saved zero-day schema.")

    if len(schema_features) != 78:
        fail("Saved zero-day feature schema is not 78-dimensional.")


def load_normalization():
    mean = np.load(MEAN_PATH)
    std = np.load(STD_PATH)

    if mean.shape != (78,):
        fail(f"Mean shape invalid: {mean.shape}")

    if std.shape != (78,):
        fail(f"Std shape invalid: {std.shape}")

    if not np.all(np.isfinite(mean)):
        fail("Normalization mean contains non-finite values.")

    if not np.all(np.isfinite(std)):
        fail("Normalization std contains non-finite values.")

    if np.any(std <= 0):
        fail("Normalization std contains non-positive values.")

    return mean.astype(np.float32), std.astype(np.float32)


def load_threshold():
    report = load_json(THRESHOLD_PATH)

    source = report.get("threshold_source")

    if source != "BENIGN validation rows only":
        fail(
            "Threshold source is not BENIGN validation rows only."
        )

    recommended = report.get(
        "recommended_primary_threshold",
        {}
    )

    if not isinstance(recommended, dict):
        fail("Recommended primary threshold section is invalid.")

    if recommended.get("name") != "P99":
        fail("Primary threshold is not P99.")

    threshold_value = recommended.get("value")

    if threshold_value is None:
        fail("Recommended P99 threshold value missing.")

    threshold = float(threshold_value)

    if not math.isfinite(threshold):
        fail("Threshold is not finite.")

    expected = 8.393747

    if not math.isclose(
        threshold,
        expected,
        rel_tol=0.0,
        abs_tol=0.000001,
    ):
        fail(
            f"Unexpected P99 threshold: {threshold}. "
            f"Expected approximately {expected}."
        )

    return threshold, report


def create_model(checkpoint, feature_count):
    model = build_model(
        "cicids2017",
        checkpoint["num_classes"],
        use_lstm=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model


def calculate_reconstruction_errors(
    model,
    feature_names,
    mean,
    std,
    test_files,
):
    errors = []
    labels = []

    total_rows = 0

    print()
    print("Evaluating final CICIDS2017 test partition...")
    print("Test data contains BENIGN + DoS Hulk.")
    print("DoS Hulk labels are used ONLY for final metrics.")
    print()

    for file_index, file_path in enumerate(test_files, start=1):

        parquet = pq.ParquetFile(file_path)

        columns = feature_names + [LABEL_COLUMN]

        file_rows = 0

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=columns,
            use_threads=False,
        ):

            frame = batch.to_pandas()

            y = frame[LABEL_COLUMN].astype(str).to_numpy()

            x = frame[feature_names].apply(
                pd.to_numeric,
                errors="coerce",
            )

            x = x.replace([np.inf, -np.inf], np.nan)
            x = x.fillna(0.0)

            x = x.to_numpy(dtype=np.float32)

            x = (x - mean) / std

            x = np.nan_to_num(
                x,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            tensor = torch.from_numpy(x).to(DEVICE)

            with torch.no_grad():
                output = model(tensor)

                reconstruction = output["reconstruction"]

                mse = torch.mean(
                    (reconstruction - tensor) ** 2,
                    dim=1,
                )

            batch_errors = (
                mse.detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )

            errors.extend(batch_errors.tolist())
            labels.extend(y.tolist())

            batch_rows = len(y)
            file_rows += batch_rows
            total_rows += batch_rows

        print(
            f"Processed test file "
            f"{file_index}/{len(test_files)}: "
            f"{file_path.name} "
            f"({file_rows:,} rows)"
        )

    return (
        np.asarray(errors, dtype=np.float64),
        np.asarray(labels, dtype=str),
        total_rows,
    )


def percentile_dict(values):
    return {
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "p995": float(np.percentile(values, 99.5)),
        "p999": float(np.percentile(values, 99.9)),
    }


def calculate_metrics(labels, errors, threshold):

    actual_attack = labels == HELD_OUT_ATTACK
    actual_benign = labels == BENIGN_LABEL

    if np.sum(actual_attack) == 0:
        fail("No DoS Hulk test rows found.")

    if np.sum(actual_benign) == 0:
        fail("No BENIGN test rows found.")

    predicted_attack = errors > threshold
    predicted_benign = ~predicted_attack

    y_true = actual_attack.astype(np.int8)
    y_pred = predicted_attack.astype(np.int8)

    tn = int(np.sum(actual_benign & predicted_benign))
    fp = int(np.sum(actual_benign & predicted_attack))
    fn = int(np.sum(actual_attack & predicted_benign))
    tp = int(np.sum(actual_attack & predicted_attack))

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )
    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )
    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    attack_detection_rate = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0.0
    )

    return {
        "threshold": float(threshold),
        "confusion_matrix": {
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp,
        },
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "attack_detection_rate": float(
            attack_detection_rate
        ),
        "false_positive_rate": float(
            false_positive_rate
        ),
    }


def class_statistics(labels, errors):

    result = {}

    for label in [BENIGN_LABEL, HELD_OUT_ATTACK]:

        mask = labels == label
        values = errors[mask]

        result[label] = {
            "rows": int(values.size),
            "mean_reconstruction_error": float(
                np.mean(values)
            ),
            "median_reconstruction_error": float(
                np.median(values)
            ),
            "percentiles": percentile_dict(values),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }

    return result


def main():

    print("=" * 70)
    print("NEUROSHIELD FINAL TRUE ZERO-DAY EVALUATION")
    print("CICIDS2017 / DoS Hulk")
    print("=" * 70)

    print(f"Device: {DEVICE}")

    test_files = validate_paths()

    checkpoint, feature_names = load_checkpoint()

    validate_feature_schema(feature_names)

    mean, std = load_normalization()

    threshold, threshold_report = load_threshold()

    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Test files: {len(test_files)}")
    print("Held-out attack: DoS Hulk")
    print("Threshold source: BENIGN validation only")
    print(f"Fixed P99 threshold: {threshold:.6f}")
    print()

    model = create_model(
        checkpoint,
        len(feature_names),
    )

    errors, labels, total_rows = (
        calculate_reconstruction_errors(
            model,
            feature_names,
            mean,
            std,
            test_files,
        )
    )

    full_test_rows = total_rows

    benign_mask = labels == BENIGN_LABEL
    attack_mask = labels == HELD_OUT_ATTACK
    evaluation_mask = benign_mask | attack_mask

    evaluation_labels = labels[evaluation_mask]
    evaluation_errors = errors[evaluation_mask]

    evaluation_rows = int(evaluation_labels.size)

    benign_count = int(
        np.sum(evaluation_labels == BENIGN_LABEL)
    )

    attack_count = int(
        np.sum(evaluation_labels == HELD_OUT_ATTACK)
    )

    if evaluation_rows != 374554:
        fail(
            f"Unexpected BENIGN + DoS Hulk evaluation rows: "
            f"{evaluation_rows}. Expected 374,554."
        )

    if benign_count != 339965:
        fail(
            f"Unexpected BENIGN count: {benign_count}. "
            f"Expected 339,965."
        )

    if attack_count != 34589:
        fail(
            f"Unexpected DoS Hulk count: {attack_count}. "
            f"Expected 34,589."
        )

    metrics = calculate_metrics(
        evaluation_labels,
        evaluation_errors,
        threshold,
    )

    statistics = class_statistics(
        evaluation_labels,
        evaluation_errors,
    )

    report = {
        "experiment": "CICIDS2017 DoS Hulk True Zero-Day",
        "dataset": "cicids2017",
        "protocol": "leave_one_attack_class_out",
        "held_out_attack": HELD_OUT_ATTACK,
        "architecture": "CNN + Autoencoder",
        "use_lstm": False,
        "checkpoint": str(CHECKPOINT_PATH),
        "threshold_report": str(THRESHOLD_PATH),
        "threshold_source": "BENIGN validation rows only",
        "threshold_percentile": "P99",
        "fixed_threshold": float(threshold),
        "test_partition": str(TEST_ROOT),
        "full_test_partition_rows": full_test_rows,
        "test_rows": evaluation_rows,
        "benign_test_rows": benign_count,
        "held_out_attack_test_rows": attack_count,
        "do_not_use_attack_for_threshold_selection": True,
        "metrics": metrics,
        "class_statistics": statistics,
        "test_reconstruction_percentiles": (
            percentile_dict(evaluation_errors)
        ),
        "test_mean_reconstruction_error": float(
            np.mean(evaluation_errors)
        ),
        "test_median_reconstruction_error": float(
            np.median(evaluation_errors)
        ),
        "baseline_checkpoint_preserved": True,
        "test_data_used_only_for_final_evaluation": True,
    }

    with open(
        REPORT_PATH,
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
    print("FINAL TRUE ZERO-DAY EVALUATION COMPLETE")
    print("=" * 70)

    print(f"Full test partition : {full_test_rows:,}")
    print(f"Evaluation rows     : {evaluation_rows:,}")
    print(f"BENIGN rows     : {benign_count:,}")
    print(f"DoS Hulk rows   : {attack_count:,}")
    print()
    print(
        f"Fixed P99 threshold: {threshold:.6f}"
    )
    print()
    print("Confusion matrix:")
    print(
        f"  TN: {metrics['confusion_matrix']['true_negative']:,}"
    )
    print(
        f"  FP: {metrics['confusion_matrix']['false_positive']:,}"
    )
    print(
        f"  FN: {metrics['confusion_matrix']['false_negative']:,}"
    )
    print(
        f"  TP: {metrics['confusion_matrix']['true_positive']:,}"
    )
    print()
    print(
        f"Attack detection rate: "
        f"{metrics['attack_detection_rate']:.6f}"
    )
    print(
        f"False positive rate:   "
        f"{metrics['false_positive_rate']:.6f}"
    )
    print(
        f"Precision:             "
        f"{metrics['precision']:.6f}"
    )
    print(
        f"Recall:                "
        f"{metrics['recall']:.6f}"
    )
    print(
        f"F1:                    "
        f"{metrics['f1']:.6f}"
    )
    print(
        f"Accuracy:              "
        f"{metrics['accuracy']:.6f}"
    )
    print()
    print(f"Report: {REPORT_PATH}")
    print()
    print("Baseline checkpoint was NOT modified.")
    print("Zero-day checkpoint was NOT modified.")
    print("Threshold was NOT changed.")
    print()
    print("STATUS: TRUE ZERO-DAY EVALUATION COMPLETE")


if __name__ == "__main__":
    main()




