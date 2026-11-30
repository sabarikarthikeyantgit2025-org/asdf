import sys
from pathlib import Path
import json

import numpy as np
import pyarrow.parquet as pq
import torch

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

    return model, feature_names, mean, std


def analyze_dataset(dataset):

    config = DATASETS[dataset]

    (
        model,
        feature_names,
        mean,
        std,
    ) = load_model(dataset)

    validation_root = (
        DATA_ROOT
        / dataset
        / "validation"
    )

    files = sorted(
        validation_root.glob("*.parquet")
    )

    benign_errors = []

    total_rows = 0
    benign_rows = 0

    print()
    print("=" * 70)
    print(dataset)
    print("=" * 70)

    print(
        f"Validation files : {len(files)}"
    )

    print(
        f"Benign label     : {config['benign']}"
    )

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

                    total_rows += 1

                    if label == config["benign"]:

                        benign_errors.append(
                            float(error)
                        )

                        benign_rows += 1

    errors = np.asarray(
        benign_errors,
        dtype=np.float64,
    )

    if len(errors) == 0:

        raise RuntimeError(
            f"No benign validation rows "
            f"found for {dataset}"
        )

    percentiles = {
        "p95": float(
            np.percentile(errors, 95)
        ),
        "p99": float(
            np.percentile(errors, 99)
        ),
        "p995": float(
            np.percentile(errors, 99.5)
        ),
        "p999": float(
            np.percentile(errors, 99.9)
        ),
    }

    report = {
        "dataset": dataset,
        "partition": "validation",
        "total_validation_rows": total_rows,
        "benign_label": config["benign"],
        "benign_validation_rows": benign_rows,
        "benign_mean": float(
            np.mean(errors)
        ),
        "benign_std": float(
            np.std(errors)
        ),
        "benign_min": float(
            np.min(errors)
        ),
        "benign_median": float(
            np.median(errors)
        ),
        "benign_max": float(
            np.max(errors)
        ),
        "thresholds": percentiles,
        "checkpoint": str(
            MODEL_ROOT
            / dataset
            / "best_model.pt"
        ),
    }

    output_path = (
        EVAL_ROOT
        / f"{dataset}_benign_thresholds.json"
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
        f"Total validation rows : "
        f"{total_rows:,}"
    )

    print(
        f"Benign validation rows: "
        f"{benign_rows:,}"
    )

    print()
    print(
        f"Benign mean            : "
        f"{report['benign_mean']:.6f}"
    )

    print(
        f"Benign std             : "
        f"{report['benign_std']:.6f}"
    )

    print(
        f"Benign median          : "
        f"{report['benign_median']:.6f}"
    )

    print()
    print(
        "ANOMALY THRESHOLDS"
    )

    print(
        f"95th percentile       : "
        f"{percentiles['p95']:.6f}"
    )

    print(
        f"99th percentile       : "
        f"{percentiles['p99']:.6f}"
    )

    print(
        f"99.5th percentile     : "
        f"{percentiles['p995']:.6f}"
    )

    print(
        f"99.9th percentile     : "
        f"{percentiles['p999']:.6f}"
    )

    print()
    print(
        f"Report saved: {output_path}"
    )


def main():

    for dataset in DATASETS:

        analyze_dataset(dataset)

    print()
    print("=" * 70)
    print(
        "BENIGN THRESHOLD ANALYSIS COMPLETE"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
