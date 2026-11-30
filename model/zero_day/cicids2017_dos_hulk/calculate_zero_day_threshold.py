import sys
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ZERO_DAY_ROOT = (
    PROJECT_ROOT
    / "model"
    / "zero_day"
    / "cicids2017_dos_hulk"
)

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "preprocessed"
    / "cicids2017"
    / "validation"
)

CHECKPOINT_PATH = (
    ZERO_DAY_ROOT
    / "checkpoints"
    / "best_model.pt"
)

SCHEMA_PATH = (
    ZERO_DAY_ROOT
    / "feature_schema.json"
)

MEAN_PATH = (
    ZERO_DAY_ROOT
    / "feature_mean.npy"
)

STD_PATH = (
    ZERO_DAY_ROOT
    / "feature_std.npy"
)

REPORT_PATH = (
    ZERO_DAY_ROOT
    / "reports"
    / "zero_day_threshold_report.json"
)

BATCH_SIZE = 2048
BENIGN_LABEL = "BENIGN"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def load_features():
    schema = load_json(SCHEMA_PATH)

    if isinstance(schema, dict):
        if "feature_names" in schema:
            features = schema["feature_names"]
        elif "features" in schema:
            features = schema["features"]
        else:
            raise RuntimeError(
                "feature_schema.json has no feature_names/features field."
            )
    elif isinstance(schema, list):
        features = schema
    else:
        raise RuntimeError(
            "Unsupported feature_schema.json format."
        )

    if len(features) != 78:
        raise RuntimeError(
            f"Expected 78 features, found {len(features)}."
        )

    return features


def get_validation_files():
    files = sorted(DATA_ROOT.glob("*.parquet"))

    if not files:
        raise RuntimeError(
            f"No validation parquet files found: {DATA_ROOT}"
        )

    return files


def calculate_errors(model, feature_names, mean, std):
    errors = []

    files = get_validation_files()

    print(f"Validation files: {len(files)}")
    print("Using BENIGN rows only.")
    print("DoS Hulk validation rows will NOT be used.")

    label_column = "Label"

    total_rows = 0
    benign_rows = 0

    model.eval()

    with torch.no_grad():

        for file_index, file_path in enumerate(files, start=1):

            parquet = pq.ParquetFile(file_path)

            columns = feature_names + [label_column]

            for batch in parquet.iter_batches(
                batch_size=BATCH_SIZE,
                columns=columns,
                use_threads=False,
            ):

                labels = batch.column(
                    label_column
                ).to_pylist()

                total_rows += len(labels)

                keep = np.array(
                    [label == BENIGN_LABEL for label in labels],
                    dtype=bool,
                )

                if not np.any(keep):
                    continue

                benign_rows += int(np.sum(keep))

                arrays = []

                for feature in feature_names:

                    arr = batch.column(
                        feature
                    ).to_numpy(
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

                x = np.column_stack(
                    arrays
                ).astype(
                    np.float32,
                    copy=False
                )

                x = x[keep]

                x = (x - mean) / std

                x = np.nan_to_num(
                    x,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                ).astype(
                    np.float32,
                    copy=False
                )

                tensor = torch.from_numpy(
                    x
                ).to(DEVICE)

                outputs = model(tensor)

                reconstruction = outputs[
                    "reconstruction"
                ]

                batch_errors = torch.mean(
                    (
                        reconstruction
                        - tensor
                    ) ** 2,
                    dim=1,
                )

                errors.append(
                    batch_errors.cpu().numpy()
                )

            print(
                f"Processed validation file "
                f"{file_index}/{len(files)}: "
                f"{file_path.name}"
            )

    if not errors:
        raise RuntimeError(
            "No BENIGN validation reconstruction errors were produced."
        )

    errors = np.concatenate(errors)

    return (
        errors,
        total_rows,
        benign_rows,
    )


def main():

    print("=" * 70)
    print("NEUROSHIELD ZERO-DAY THRESHOLD CALCULATION")
    print("CICIDS2017 / DoS Hulk")
    print("=" * 70)

    if not CHECKPOINT_PATH.exists():
        raise RuntimeError(
            f"Missing checkpoint: {CHECKPOINT_PATH}"
        )

    feature_names = load_features()

    mean = np.load(MEAN_PATH)
    std = np.load(STD_PATH)

    if mean.shape != (78,):
        raise RuntimeError(
            f"Invalid mean shape: {mean.shape}"
        )

    if std.shape != (78,):
        raise RuntimeError(
            f"Invalid std shape: {std.shape}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint.get("held_out_attack") != "DoS Hulk":
        raise RuntimeError(
            "Checkpoint held-out attack is not DoS Hulk."
        )

    if checkpoint.get("architecture", {}).get(
        "use_lstm"
    ) is not False:
        raise RuntimeError(
            "Checkpoint unexpectedly has LSTM enabled."
        )

    from model.models.hybrid_neuroshield import build_model

    model = build_model(
        dataset_name="cicids2017",
        num_classes=int(
            checkpoint["num_classes"]
        ),
        use_lstm=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)

    print(f"Device: {DEVICE}")
    print(f"Feature count: {len(feature_names)}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print("Threshold source: BENIGN validation only")

    errors, total_rows, benign_rows = calculate_errors(
        model,
        feature_names,
        mean,
        std,
    )

    percentiles = {
        "p90": float(np.percentile(errors, 90)),
        "p95": float(np.percentile(errors, 95)),
        "p99": float(np.percentile(errors, 99)),
        "p995": float(np.percentile(errors, 99.5)),
        "p999": float(np.percentile(errors, 99.9)),
    }

    report = {
        "experiment": "CICIDS2017 DoS Hulk True Zero-Day",
        "dataset": "cicids2017",
        "held_out_attack": "DoS Hulk",

        "threshold_source": (
            "BENIGN validation rows only"
        ),

        "validation_total_rows_scanned": total_rows,
        "validation_benign_rows": benign_rows,

        "do_not_use_for_threshold": [
            "DoS Hulk validation",
            "DoS Hulk test",
            "BENIGN test",
        ],

        "reconstruction_error": {
            "count": int(errors.size),
            "mean": float(np.mean(errors)),
            "std": float(np.std(errors)),
            "min": float(np.min(errors)),
            "max": float(np.max(errors)),
        },

        "thresholds": percentiles,

        "recommended_primary_threshold": {
            "name": "P99",
            "value": percentiles["p99"],
            "interpretation": (
                "Flag reconstruction errors above this "
                "BENIGN-only validation percentile as anomalous."
            ),
        },

        "checkpoint": str(CHECKPOINT_PATH),

        "status": "THRESHOLD_CALCULATED_WITH_BENIGN_VALIDATION_ONLY",
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with REPORT_PATH.open(
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            report,
            f,
            indent=2
        )

    print("")
    print("=" * 70)
    print("ZERO-DAY THRESHOLD CALCULATION COMPLETE")
    print("=" * 70)
    print("")
    print(f"Validation rows scanned : {total_rows:,}")
    print(f"BENIGN validation rows  : {benign_rows:,}")
    print("")
    print("Reconstruction thresholds:")

    for name, value in percentiles.items():
        print(
            f"  {name.upper():5s}: {value:.6f}"
        )

    print("")
    print(
        f"Recommended P99 threshold: "
        f"{percentiles['p99']:.6f}"
    )

    print("")
    print(f"Report: {REPORT_PATH}")
    print("")
    print(
        "DoS Hulk test data was NOT accessed."
    )
    print(
        "Threshold calculation did NOT modify the checkpoint."
    )
    print("")
    print(
        "STATUS: THRESHOLD READY FOR FINAL ZERO-DAY EVALUATION"
    )


if __name__ == "__main__":
    main()
