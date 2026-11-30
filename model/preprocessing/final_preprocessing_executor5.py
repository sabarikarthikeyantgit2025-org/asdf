import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.preprocessing import RobustScaler


ROOT = Path(__file__).resolve().parents[2]

DESIGN_PATH = ROOT / "model/config/final_preprocessing_design.json"
SPLIT_ROOT = ROOT / "data/splits"
OUTPUT_ROOT = ROOT / "data/preprocessed"
ARTIFACT_ROOT = ROOT / "model/preprocessing/final_artifacts"

SEED = 42
BATCH_SIZE = 50_000
MAX_STAT_ROWS = 100_000

DATASETS = [
    "cicids2017",
    "cicids2018",
    "ciciot2023",
    "unsw_nb15",
]


def fail(message):
    raise RuntimeError(message)


def load_design():
    if not DESIGN_PATH.exists():
        fail(f"Missing preprocessing design: {DESIGN_PATH}")

    with DESIGN_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_safety(design):
    safety = design.get("safety", {})

    if design.get("training_enabled") is not False:
        fail("SAFETY FAILURE: training_enabled must remain false.")

    if design.get("training_authorized") is not False:
        fail("SAFETY FAILURE: training_authorized must remain false.")

    if safety.get("model_training_authorized") is not False:
        fail("SAFETY FAILURE: model training must remain unauthorized.")

    if safety.get("split_execution_authorized") is not False:
        fail("SAFETY FAILURE: split execution must remain unauthorized.")

    if safety.get("split_materialization_authorized") is True:
        fail(
            "SAFETY FAILURE: split materialization must not be authorized."
        )


def row_priority(row_id):
    return int.from_bytes(
        hashlib.sha256(
            f"{SEED}|{row_id}".encode("utf-8")
        ).digest(),
        byteorder="big",
        signed=False,
    )


def list_files(dataset, partition):
    root = SPLIT_ROOT / dataset / partition

    if not root.exists():
        fail(f"Missing partition directory: {root}")

    files = sorted(root.rglob("*.parquet"))

    if not files:
        fail(f"No parquet files found: {root}")

    return files


def dataset_spec(design, dataset):
    datasets = design.get("datasets", {})

    if dataset not in datasets:
        fail(f"Missing dataset specification: {dataset}")

    return datasets[dataset]


def feature_orders(spec):
    numeric = list(spec.get("numeric_feature_order", []))
    categorical = list(spec.get("categorical_feature_order", []))
    optional_numeric = list(spec.get("optional_numeric_features", []))

    # Optional numeric features are model features and therefore must
    # participate in training-only fitting when present.
    all_numeric = numeric + [
        c for c in optional_numeric if c not in numeric
    ]

    return all_numeric, categorical, optional_numeric


def target_column(spec):
    target = spec.get("target_column")

    if not target:
        fail("Dataset specification is missing target_column.")

    return target


def ensure_row_identity(dataset, row_id):
    if row_id is None:
        fail(f"{dataset}: missing __ns_row_id.")

    value = str(row_id)

    expected_prefix = f"{SEED}|{dataset}|"

    if not value.startswith(expected_prefix):
        fail(
            f"{dataset}: invalid __ns_row_id prefix: {value}"
        )

    return value


def collect_training_candidates(dataset, spec):
    numeric_features, categorical_features, _ = feature_orders(spec)
    target = target_column(spec)

    required_columns = list(
        dict.fromkeys(
            numeric_features
            + categorical_features
            + [target, "__ns_row_id"]
        )
    )

    candidates = []

    files = list_files(dataset, "train")

    for path in files:
        parquet = pq.ParquetFile(path)

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=None,
        ):
            df = batch.to_pandas()

            missing = [
                c for c in required_columns
                if c not in df.columns
            ]

            if missing:
                fail(
                    f"{dataset}: missing required columns in "
                    f"{path.name}: {missing}"
                )

            for _, row in df.iterrows():
                row_id = ensure_row_identity(
                    dataset,
                    row["__ns_row_id"],
                )

                candidates.append(
                    (
                        row_priority(row_id),
                        row_id,
                        row,
                    )
                )

                if len(candidates) > MAX_STAT_ROWS:
                    candidates.sort(
                        key=lambda item: item[0]
                    )
                    candidates = candidates[:MAX_STAT_ROWS]

    candidates.sort(key=lambda item: item[0])

    return candidates[:MAX_STAT_ROWS]


def fit_artifacts(dataset, spec):
    numeric_features, categorical_features, _ = feature_orders(spec)

    candidates = collect_training_candidates(
        dataset,
        spec,
    )

    if not candidates:
        fail(f"{dataset}: no training rows available.")

    numeric_values = {
        column: []
        for column in numeric_features
    }

    categorical_values = {
        column: set()
        for column in categorical_features
    }

    for _, _, row in candidates:
        for column in numeric_features:
            value = row.get(column)

            if pd.isna(value):
                continue

            try:
                numeric_values[column].append(
                    float(value)
                )
            except (TypeError, ValueError):
                continue

        for column in categorical_features:
            value = row.get(column)

            if pd.isna(value):
                continue

            categorical_values[column].add(
                str(value)
            )

    medians = {}

    for column, values in numeric_values.items():
        if not values:
            medians[column] = 0.0
        else:
            medians[column] = float(
                np.median(np.asarray(values, dtype=np.float64))
            )

    scaler_input = []

    for _, _, row in candidates:
        values = []

        for column in numeric_features:
            value = row.get(column)

            if pd.isna(value):
                value = medians[column]

            try:
                value = float(value)
            except (TypeError, ValueError):
                value = medians[column]

            if not np.isfinite(value):
                value = medians[column]

            values.append(value)

        scaler_input.append(values)

    scaler_matrix = np.asarray(
        scaler_input,
        dtype=np.float64,
    )

    scaler = RobustScaler()

    if scaler_matrix.shape[1] > 0:
        scaler.fit(scaler_matrix)

    vocabularies = {}

    for column in categorical_features:
        values = sorted(categorical_values[column])

        # 0 is reserved for unknown/missing.
        vocabularies[column] = {
            value: index
            for index, value in enumerate(values, start=1)
        }

    return {
        "medians": medians,
        "scaler": scaler,
        "vocabularies": vocabularies,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "sample_rows": len(candidates),
    }


def save_artifacts(dataset, fitted):
    dataset_root = ARTIFACT_ROOT / dataset

    if dataset_root.exists():
        fail(
            f"Refusing to overwrite existing artifacts: "
            f"{dataset_root}"
        )

    dataset_root.mkdir(
        parents=True,
        exist_ok=False,
    )

    with (
        dataset_root / "training_medians.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(
            fitted["medians"],
            f,
            indent=2,
            sort_keys=True,
        )

    with (
        dataset_root / "categorical_vocabularies.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(
            fitted["vocabularies"],
            f,
            indent=2,
            sort_keys=True,
        )

    scaler_data = {
        "center": fitted["scaler"].center_.tolist()
        if hasattr(fitted["scaler"], "center_")
        else [],
        "scale": fitted["scaler"].scale_.tolist()
        if hasattr(fitted["scaler"], "scale_")
        else [],
    }

    with (
        dataset_root / "robust_scaler.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(
            scaler_data,
            f,
            indent=2,
        )

    with (
        dataset_root / "feature_order_snapshot.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(
            {
                "numeric_features": fitted[
                    "numeric_features"
                ],
                "categorical_features": fitted[
                    "categorical_features"
                ],
            },
            f,
            indent=2,
        )


def load_output_writer(path, schema=None):
    if path.exists():
        path.unlink()

    return None


def transform_partition(
    dataset,
    partition,
    spec,
    fitted,
):
    numeric_features = fitted["numeric_features"]
    categorical_features = fitted["categorical_features"]

    target = target_column(spec)

    output_dir = OUTPUT_ROOT / dataset / partition
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    files = list_files(
        dataset,
        partition,
    )

    output_files = []

    for source_path in files:
        output_path = (
            output_dir
            / source_path.relative_to(
                SPLIT_ROOT / dataset / partition
            )
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if output_path.exists():
            fail(
                f"Refusing to overwrite existing output: "
                f"{output_path}"
            )

        writer = None
        output_files.append(output_path)

        parquet = pq.ParquetFile(source_path)

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=None,
        ):
            df = batch.to_pandas()

            missing = [
                c for c in (
                    numeric_features
                    + categorical_features
                    + [target, "__ns_row_id"]
                )
                if c not in df.columns
            ]

            if missing:
                fail(
                    f"{dataset}/{partition}: missing columns "
                    f"{missing} in {source_path.name}"
                )

            df["__ns_row_id"] = df[
                "__ns_row_id"
            ].map(
                lambda x: ensure_row_identity(
                    dataset,
                    x,
                )
            )

            numeric_matrix = np.zeros(
                (len(df), len(numeric_features)),
                dtype=np.float64,
            )

            for index, column in enumerate(
                numeric_features
            ):
                values = pd.to_numeric(
                    df[column],
                    errors="coerce",
                )

                values = values.replace(
                    [np.inf, -np.inf],
                    np.nan,
                )

                values = values.fillna(
                    fitted["medians"][column]
                )

                numeric_matrix[:, index] = (
                    values.to_numpy(
                        dtype=np.float64
                    )
                )

            if numeric_features:
                transformed_numeric = (
                    fitted["scaler"].transform(
                        numeric_matrix
                    )
                )
            else:
                transformed_numeric = numeric_matrix

            output = pd.DataFrame(
                transformed_numeric,
                columns=numeric_features,
            )

            for column in categorical_features:
                vocabulary = fitted[
                    "vocabularies"
                ][column]

                output[
                    column
                ] = df[column].map(
                    lambda value: vocabulary.get(
                        str(value),
                        0,
                    )
                    if not pd.isna(value)
                    else 0
                ).astype(np.int64)

            output[target] = df[
                target
            ].values

            output["__ns_row_id"] = df[
                "__ns_row_id"
            ].values

            output_columns = (
                numeric_features
                + categorical_features
                + [target, "__ns_row_id"]
            )

            output = output[
                output_columns
            ]

            table = pa.Table.from_pandas(
                output,
                preserve_index=False,
            )

            if writer is None:
                writer = pq.ParquetWriter(
                    output_path,
                    table.schema,
                    compression="snappy",
                )

            writer.write_table(table)

        if writer is not None:
            writer.close()

    return output_files


def write_manifest(
    dataset,
    fitted,
    output_files,
):
    dataset_root = ARTIFACT_ROOT / dataset

    manifest = {
        "dataset": dataset,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "max_stat_rows": MAX_STAT_ROWS,
        "training_rows_used_for_fit": fitted[
            "sample_rows"
        ],
        "source_root": str(
            SPLIT_ROOT / dataset
        ),
        "output_root": str(
            OUTPUT_ROOT / dataset
        ),
        "output_files": [
            str(path)
            for path in output_files
        ],
        "training_enabled": False,
        "training_authorized": False,
        "model_training_performed": False,
        "preprocessing_executed": True,
    }

    with (
        dataset_root / "fit_provenance_manifest.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(
            manifest,
            f,
            indent=2,
        )


def execute():
    design = load_design()

    validate_safety(design)

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    ARTIFACT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    for dataset in DATASETS:
        print(
            f"\n============================================================"
        )
        print(
            f"PREPROCESSING DATASET: {dataset}"
        )
        print(
            f"============================================================"
        )

        spec = dataset_spec(
            design,
            dataset,
        )

        fitted = fit_artifacts(
            dataset,
            spec,
        )

        save_artifacts(
            dataset,
            fitted,
        )

        all_outputs = []

        for partition in (
            "train",
            "validation",
            "test",
        ):
            print(
                f"Transforming {dataset}/{partition}..."
            )

            outputs = transform_partition(
                dataset,
                partition,
                spec,
                fitted,
            )

            all_outputs.extend(outputs)

        write_manifest(
            dataset,
            fitted,
            all_outputs,
        )

        print(
            f"PASS: {dataset} preprocessing complete."
        )

    print(
        "\n============================================================"
    )
    print(
        "FINAL PREPROCESSING COMPLETE"
    )
    print(
        "============================================================"
    )
    print(
        "Model training was NOT performed."
    )
    print(
        "Training remains disabled and unauthorized."
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "NeuroShield final preprocessing executor. "
            "Requires explicit --execute."
        )
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute preprocessing.",
    )

    args = parser.parse_args()

    if not args.execute:
        print(
            "DRY RUN ONLY."
        )
        print(
            "No Parquet rows were read."
        )
        print(
            "No preprocessing artifacts were created."
        )
        print(
            "No training was performed."
        )
        print(
            "Use --execute only when real preprocessing "
            "is explicitly authorized."
        )
        return

    execute()


if __name__ == "__main__":
    main()

