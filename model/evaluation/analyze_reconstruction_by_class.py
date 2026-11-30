import sys
from pathlib import Path
import json

import numpy as np
import pyarrow.parquet as pq
import torch


# ------------------------------------------------------------
# PROJECT PATH
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


from model.models.hybrid_neuroshield import build_model


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

DATA_ROOT = PROJECT_ROOT / "data" / "preprocessed"
MODEL_ROOT = PROJECT_ROOT / "model" / "saved_models"
EVAL_ROOT = PROJECT_ROOT / "model" / "evaluation"


# ------------------------------------------------------------
# DATASET CONFIGURATION
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# LOAD MODEL
# ------------------------------------------------------------

def load_checkpoint(dataset):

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
        classes,
        mean,
        std,
    )


# ------------------------------------------------------------
# ANALYZE ONE DATASET
# ------------------------------------------------------------

def analyze_dataset(dataset):

    config = DATASETS[dataset]

    (
        model,
        feature_names,
        classes,
        mean,
        std,
    ) = load_checkpoint(dataset)

    test_root = (
        DATA_ROOT
        / dataset
        / "test"
    )

    files = sorted(
        test_root.glob("*.parquet")
    )

    counts = {}
    sums = {}
    sums_sq = {}

    total_rows = 0

    print()
    print("=" * 70)
    print(dataset)
    print("=" * 70)

    print(
        f"Test files : {len(files)}"
    )

    print(
        f"Benign     : {config['benign']}"
    )

    with torch.no_grad():

        for file_index, file_path in enumerate(files, 1):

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

                labels = [
                    ""
                    if value is None
                    else str(value)
                    for value in labels
                ]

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

                    if label not in counts:

                        counts[label] = 0
                        sums[label] = 0.0
                        sums_sq[label] = 0.0

                    counts[label] += 1
                    sums[label] += float(
                        error
                    )
                    sums_sq[label] += (
                        float(error) ** 2
                    )

                total_rows += len(
                    labels
                )

    # --------------------------------------------------------
    # CALCULATE CLASS STATISTICS
    # --------------------------------------------------------

    results = []

    benign = config["benign"]

    for label in sorted(
        counts,
        key=lambda x: (
            -counts[x],
            x,
        ),
    ):

        n = counts[label]

        mean_error = (
            sums[label] / n
        )

        variance = (
            sums_sq[label] / n
            - mean_error ** 2
        )

        variance = max(
            variance,
            0.0,
        )

        std_error = (
            variance ** 0.5
        )

        results.append({
            "class": label,
            "rows": n,
            "percentage": (
                n / total_rows * 100.0
            ),
            "reconstruction_mean": (
                mean_error
            ),
            "reconstruction_std": (
                std_error
            ),
            "relative_to_benign": None,
        })

    benign_mean = None

    for row in results:

        if row["class"] == benign:

            benign_mean = (
                row["reconstruction_mean"]
            )

            break

    if (
        benign_mean is not None
        and benign_mean > 0
    ):

        for row in results:

            row[
                "relative_to_benign"
            ] = (
                row[
                    "reconstruction_mean"
                ]
                / benign_mean
            )

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    report = {
        "dataset": dataset,
        "partition": "test",
        "total_rows": total_rows,
        "benign_class": benign,
        "classes": results,
        "checkpoint": str(
            MODEL_ROOT
            / dataset
            / "best_model.pt"
        ),
    }

    output_path = (
        EVAL_ROOT
        / f"{dataset}_reconstruction_by_class.json"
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

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print()
    print(
        f"Total rows : {total_rows:,}"
    )

    print()

    print(
        f"{'CLASS':35} "
        f"{'ROWS':12} "
        f"{'MEAN ERROR':16} "
        f"{'STD':16} "
        f"{'X BENIGN':12}"
    )

    print("-" * 95)

    for row in results:

        relative = (
            row["relative_to_benign"]
        )

        if relative is None:
            relative_text = "N/A"
        else:
            relative_text = (
                f"{relative:.3f}"
            )

        print(
            f"{row['class'][:35]:35} "
            f"{row['rows']:12,} "
            f"{row['reconstruction_mean']:16.6f} "
            f"{row['reconstruction_std']:16.6f} "
            f"{relative_text:>12}"
        )

    print()

    print(
        f"Report saved: {output_path}"
    )


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():

    print("=" * 70)
    print(
        "NEUROSHIELD PER-CLASS "
        "RECONSTRUCTION ANALYSIS"
    )
    print("=" * 70)

    for dataset in DATASETS:

        analyze_dataset(
            dataset
        )

    print()
    print("=" * 70)
    print(
        "PER-CLASS RECONSTRUCTION "
        "ANALYSIS COMPLETE"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()

