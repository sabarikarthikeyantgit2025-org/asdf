import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.preprocessing import RobustScaler


ROOT = Path(__file__).resolve().parents[2]
DESIGN_PATH = ROOT / "model" / "config" / "final_preprocessing_design.json"
SPLIT_ROOT = ROOT / "data" / "splits"
OUTPUT_ROOT = ROOT / "data" / "preprocessed"
ARTIFACT_ROOT = ROOT / "model" / "preprocessing" / "final_artifacts"

# These are conservative defaults. The design file is checked against them.
BATCH_SIZE = 50_000
MAX_STAT_ROWS = 100_000
SEED = 42
DATASETS = ("cicids2017", "cicids2018", "ciciot2023", "unsw_nb15")

# Staging paths are deliberately separate from the final destinations.
STAGE_OUTPUT_ROOT = ROOT / "data" / ".preprocessed_stage5"
STAGE_ARTIFACT_ROOT = ROOT / "model" / "preprocessing" / ".final_artifacts_stage5"
WORK_ROOT = ROOT / "model" / "preprocessing" / ".stage5_work"


def fail(message):
    raise RuntimeError(message)


def load_design():
    if not DESIGN_PATH.is_file():
        fail(f"Missing preprocessing design: {DESIGN_PATH}")
    with DESIGN_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_safety_and_design(design):
    if design.get("training_enabled") is not False:
        fail("SAFETY FAILURE: training_enabled must remain false.")
    if design.get("training_authorized") is not False:
        fail("SAFETY FAILURE: training_authorized must remain false.")

    safety = design.get("safety", {})
    if safety.get("split_execution_authorized") is not False:
        fail("SAFETY FAILURE: split execution must remain unauthorized.")
    if safety.get("model_training_authorized") is not False:
        fail("SAFETY FAILURE: model training must remain unauthorized.")

    if design.get("source_data_read_only") is not True:
        fail("DESIGN FAILURE: source_data_read_only must be true.")
    if design.get("full_dataset_loading") is not False:
        fail("DESIGN FAILURE: full_dataset_loading must be false.")

    streaming = design.get("streaming", {})
    if streaming.get("reader") != "PyArrow ParquetFile.iter_batches":
        fail("DESIGN FAILURE: unexpected streaming reader.")
    if streaming.get("full_parquet_to_pandas_conversion") is not False:
        fail("DESIGN FAILURE: full Parquet-to-Pandas conversion must be false.")

    numeric_policy = design.get("numeric_processing", {})
    sampling = numeric_policy.get("statistics_sampling", {})
    if sampling.get("algorithm") != "Two-pass deterministic SHA-256 priority sampling":
        fail("DESIGN FAILURE: expected two-pass SHA-256 priority sampling.")
    if sampling.get("storage") != "Disk-backed external sorting of compact priority records":
        fail("DESIGN FAILURE: expected disk-backed priority sorting.")
    if sampling.get("selection_scope") != "training_partition_only":
        fail("DESIGN FAILURE: statistics sampling must use training only.")
    if numeric_policy.get("scaler_fit_partition") != "training_only":
        fail("DESIGN FAILURE: scaler must be fitted on training only.")
    if numeric_policy.get("maximum_statistics_sample_rows") != MAX_STAT_ROWS:
        fail("DESIGN FAILURE: statistics sample limit differs from executor.")
    if design.get("maximum_batch_rows") != BATCH_SIZE:
        fail("DESIGN FAILURE: batch size differs from executor.")

    seed = design.get("random_seed")
    if seed != SEED:
        fail(f"DESIGN FAILURE: random_seed must remain {SEED} to match split row identities.")
    return seed


def row_priority(row_id):
    # The row identity already contains seed, dataset, path, and source ordinal.
    # Hash the exact UTF-8 identity once, as specified by the design.
    return hashlib.sha256(row_id.encode("utf-8")).digest()


def validate_row_identity(row_id, dataset):
    if not isinstance(row_id, str):
        row_id = str(row_id)
    prefix = f"{SEED}|{dataset}|"
    if not row_id.startswith(prefix):
        fail(f"Invalid __ns_row_id for {dataset}: {row_id!r}")

    parts = row_id.split("|", 3)
    if len(parts) != 4 or not parts[2]:
        fail(f"Malformed __ns_row_id for {dataset}: {row_id!r}")
    try:
        ordinal = int(parts[3])
    except ValueError:
        fail(f"Invalid row ordinal in __ns_row_id: {row_id!r}")
    if ordinal < 0:
        fail(f"Negative row ordinal in __ns_row_id: {row_id!r}")
    return row_id


def list_files(dataset, partition):
    root = SPLIT_ROOT / dataset / partition
    if not root.is_dir():
        fail(f"Missing partition directory: {root}")
    files = sorted(root.rglob("*.parquet"))
    if not files:
        fail(f"No Parquet files found in {root}")
    return files


def dataset_spec(design, dataset):
    spec = design.get("datasets", {}).get(dataset)
    if not isinstance(spec, dict):
        fail(f"Missing dataset specification: {dataset}")

    numeric = list(spec.get("numeric_feature_order", []))
    categorical = list(spec.get("categorical_feature_order", []))
    optional = list(spec.get("optional_feature_order", []))
    model_order = list(spec.get("model_feature_order", []))
    target = spec.get("target_column")

    if not target:
        fail(f"{dataset}: target_column is missing.")
    if len(set(numeric + categorical + optional)) != len(numeric + categorical + optional):
        fail(f"{dataset}: duplicate feature names across feature groups.")
    if set(model_order) != set(numeric + categorical + optional):
        fail(f"{dataset}: model_feature_order does not match feature groups.")
    if len(model_order) != spec.get("expected_feature_count"):
        fail(f"{dataset}: expected_feature_count mismatch.")
    return spec


def feature_groups(spec):
    numeric = list(spec["numeric_feature_order"])
    categorical = list(spec["categorical_feature_order"])
    optional = [
        col for col in spec.get("optional_feature_order", [])
        if col not in numeric
    ]
    fit_numeric = numeric + optional
    return numeric, categorical, optional, fit_numeric


def source_columns_for_sample(spec):
    numeric, categorical, optional, _ = feature_groups(spec)
    return ["__ns_row_id"] + numeric + optional + categorical


def create_priority_database(db_path):
    connection = sqlite3.connect(str(db_path))
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("PRAGMA cache_size=-32768")
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute(
        """
        CREATE TABLE priority_records (
            row_id BLOB PRIMARY KEY,
            priority BLOB NOT NULL
        )
        """
    )
    return connection


def build_priority_index(dataset, spec, seed, db_path):
    """Pass 1: stream training IDs and persist compact SHA-256 priorities."""
    connection = create_priority_database(db_path)
    inserted = 0
    try:
        for source_file in list_files(dataset, "train"):
            parquet = pq.ParquetFile(source_file)
            if "__ns_row_id" not in parquet.schema.names:
                fail(f"{dataset}: __ns_row_id missing from {source_file}")

            for batch in parquet.iter_batches(
                batch_size=BATCH_SIZE,
                columns=["__ns_row_id"],
            ):
                ids = batch.column(0).to_pylist()
                records = []
                for raw_id in ids:
                    row_id = validate_row_identity(raw_id, dataset)
                    identity_bytes = row_id.encode("utf-8")
                    priority = hashlib.sha256(identity_bytes).digest()
                    records.append((identity_bytes, priority))

                try:
                    connection.executemany(
                        "INSERT INTO priority_records(row_id, priority) VALUES (?, ?)",
                        records,
                    )
                except sqlite3.IntegrityError as exc:
                    fail(f"{dataset}: duplicate __ns_row_id found: {exc}")
                connection.commit()
                inserted += len(records)

        if inserted == 0:
            fail(f"{dataset}: no training rows found for statistics sampling.")

        # SQLite builds this B-tree on disk; BLOB priority ordering is unsigned
        # big-endian byte ordering, equivalent to the specified 256-bit integer.
        connection.execute(
            "CREATE INDEX priority_order ON priority_records(priority, row_id)"
        )
        connection.commit()
        return connection, inserted
    except Exception:
        connection.close()
        raise


def retrieve_selected_sample(dataset, spec, connection, sample_path):
    """Pass 2: stream training features and write only selected rows to disk."""
    selected = {
        bytes(row[0])
        for row in connection.execute(
            "SELECT row_id FROM priority_records "
            "ORDER BY priority ASC, row_id ASC LIMIT ?",
            (MAX_STAT_ROWS,),
        )
    }
    if not selected:
        fail(f"{dataset}: deterministic statistics sample is empty.")

    requested = source_columns_for_sample(spec)
    numeric, categorical, optional, _ = feature_groups(spec)
    required = set(numeric + categorical + ["__ns_row_id"])
    writer = None
    selected_count = 0

    try:
        for source_file in list_files(dataset, "train"):
            parquet = pq.ParquetFile(source_file)
            available = set(parquet.schema.names)
            missing_required = sorted(required - available)
            if missing_required:
                fail(
                    f"{dataset}: required training columns missing in "
                    f"{source_file.name}: {missing_required}"
                )
            read_columns = [col for col in requested if col in available]

            for batch in parquet.iter_batches(
                batch_size=BATCH_SIZE,
                columns=read_columns,
            ):
                frame = batch.to_pandas()
                for col in optional:
                    if col not in frame.columns:
                        frame[col] = np.nan

                ids = frame["__ns_row_id"].astype(str).tolist()
                mask = [
                    row_id.encode("utf-8") in selected
                    for row_id in ids
                ]
                if not any(mask):
                    continue

                picked = frame.loc[mask, requested]
                table = pa.Table.from_pandas(picked, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(
                        sample_path,
                        table.schema,
                        compression="snappy",
                    )
                writer.write_table(table)
                selected_count += len(picked)

        if writer is not None:
            writer.close()
            writer = None

        if selected_count != len(selected):
            fail(
                f"{dataset}: selected identity count mismatch; "
                f"expected {len(selected)}, recovered {selected_count}."
            )
    finally:
        if writer is not None:
            writer.close()

    return selected_count


def fit_artifacts(dataset, spec, sample_path, artifact_dataset_dir):
    numeric, categorical, optional, fit_numeric = feature_groups(spec)
    sample = pd.read_parquet(sample_path)

    medians = {}
    warnings = []
    numeric_frame = pd.DataFrame(index=sample.index)

    for column in fit_numeric:
        if column not in sample.columns:
            values = pd.Series(np.nan, index=sample.index, dtype=np.float64)
        else:
            values = pd.to_numeric(sample[column], errors="coerce")
            values = values.replace([np.inf, -np.inf], np.nan)

        median = values.median()
        if pd.isna(median):
            median = 0.0
            warnings.append(
                f"{column}: all training sample values missing; zero fallback used"
            )
        medians[column] = float(median)
        numeric_frame[column] = values.fillna(median).astype(np.float64)

    scaler = RobustScaler()
    scaler.fit(numeric_frame[fit_numeric].to_numpy(dtype=np.float64))

    vocabularies = {}
    for column in categorical:
        if column not in sample.columns:
            values = []
        else:
            values = (
                sample[column]
                .astype("string")
                .dropna()
                .astype(str)
                .tolist()
            )
        unique_values = sorted(
            set(values) - {"__NS_UNKNOWN__"},
            key=lambda value: value.encode("utf-8"),
        )
        vocabularies[column] = {
            "__NS_UNKNOWN__": 0,
            **{
                value: index + 1
                for index, value in enumerate(unique_values)
            },
        }

    artifact_dataset_dir.mkdir(parents=True, exist_ok=False)
    payloads = {
        "training_medians.json": {
            "dataset": dataset,
            "statistics_rows": len(sample),
            "medians": medians,
            "warnings": warnings,
        },
        "categorical_vocabularies.json": vocabularies,
        "robust_scaler.json": {
            "dataset": dataset,
            "feature_order": fit_numeric,
            "center": scaler.center_.tolist(),
            "scale": scaler.scale_.tolist(),
        },
        "feature_order_snapshot.json": {
            "numeric": numeric,
            "categorical": categorical,
            "optional": optional,
            "model_feature_order": spec["model_feature_order"],
            "target": spec["target_column"],
        },
    }

    for filename, payload in payloads.items():
        with (artifact_dataset_dir / filename).open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)

    del sample, numeric_frame
    return medians, vocabularies, scaler, warnings


def transform_partition(dataset, partition, spec, medians, vocabularies, scaler):
    numeric, categorical, optional, fit_numeric = feature_groups(spec)
    target = spec["target_column"]
    model_order = list(spec["model_feature_order"])
    output_dir = STAGE_OUTPUT_ROOT / dataset / partition
    output_dir.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    for source_file in list_files(dataset, partition):
        parquet = pq.ParquetFile(source_file)
        available = set(parquet.schema.names)
        relative = source_file.relative_to(SPLIT_ROOT / dataset / partition)

        # The supplied UNSW-NB15 test partition is intentionally preserved
        # byte-for-byte and therefore has no internal NeuroShield row ID.
        # Create IDs only in the transformed output, never in the source file.
        generate_test_ids = (
            dataset == "unsw_nb15"
            and partition == "test"
            and "__ns_row_id" not in available
        )
        if "__ns_row_id" not in available and not generate_test_ids:
            fail(
                f"{dataset}/{partition}: __ns_row_id is missing from "
                f"{source_file.name}; synthetic IDs are permitted only for "
                "the preserved UNSW-NB15 test partition."
            )

        required = set(numeric + categorical + [target])
        if not generate_test_ids:
            required.add("__ns_row_id")
        missing_required = sorted(required - available)
        if missing_required:
            fail(
                f"{dataset}/{partition}: required columns missing in "
                f"{source_file.name}: {missing_required}"
            )

        read_columns = [
            col for col in model_order + [target, "__ns_row_id"]
            if col in available
        ]
        output_file = output_dir / (str(relative) + ".preprocessed.parquet")
        output_file.parent.mkdir(parents=True, exist_ok=True)
        writer = None
        row_offset = 0
        relative_identity_path = relative.as_posix()

        try:
            for batch in parquet.iter_batches(
                batch_size=BATCH_SIZE,
                columns=read_columns,
            ):
                frame = batch.to_pandas()
                for col in optional:
                    if col not in frame.columns:
                        frame[col] = np.nan

                if generate_test_ids:
                    frame["__ns_row_id"] = [
                        f"{SEED}|{dataset}|{relative_identity_path}|{row_offset + i}"
                        for i in range(len(frame))
                    ]
                    row_offset += len(frame)
                else:
                    frame["__ns_row_id"] = frame["__ns_row_id"].map(
                        lambda value: validate_row_identity(value, dataset)
                    )

                numeric_frame = pd.DataFrame(index=frame.index)
                for col in fit_numeric:
                    values = pd.to_numeric(frame[col], errors="coerce")
                    values = values.replace([np.inf, -np.inf], np.nan)
                    numeric_frame[col] = values.fillna(medians[col]).astype(np.float64)

                transformed = scaler.transform(
                    numeric_frame[fit_numeric].to_numpy(dtype=np.float64)
                )
                output = pd.DataFrame(index=frame.index)
                for index, col in enumerate(fit_numeric):
                    output[col] = transformed[:, index].astype(np.float32)

                for col in categorical:
                    values = frame[col].astype("string").fillna("__NS_UNKNOWN__").astype(str)
                    vocab = vocabularies[col]
                    output[col] = values.map(lambda value: vocab.get(value, 0)).astype(np.int32)

                output[target] = frame[target].astype("string")
                output["__ns_row_id"] = frame["__ns_row_id"].astype("string")
                output = output[model_order + [target, "__ns_row_id"]]

                source_target_type = parquet.schema_arrow.field(target).type

                target_array = pa.array(
                    output[target].tolist(),
                    type=source_target_type
                )

                row_id_array = pa.array(
                    output["__ns_row_id"].tolist(),
                    type=pa.string()
                )

                arrays = []

                for column in model_order:
                    if column in categorical:
                        arrays.append(
                            pa.array(
                                output[column].tolist(),
                                type=pa.int32()
                            )
                        )
                    else:
                        arrays.append(
                            pa.array(
                                output[column].tolist(),
                                type=pa.float32()
                            )
                        )

                arrays.append(target_array)
                arrays.append(row_id_array)

                table = pa.Table.from_arrays(
                    arrays,
                    names=model_order + [target, "__ns_row_id"]
                )
                if writer is None:
                    writer = pq.ParquetWriter(
                        output_file,
                        table.schema,
                        compression="snappy",
                    )
                writer.write_table(table)
                total_rows += len(frame)
        finally:
            if writer is not None:
                writer.close()

    return total_rows


def write_manifest(seed, results):
    manifest = {
        "project": "NeuroShield",
        "stage": "5",
        "preprocessing": "final",
        "seed": seed,
        "batch_size": BATCH_SIZE,
        "statistics_sample_max_rows": MAX_STAT_ROWS,
        "statistics_sampling": {
            "algorithm": "two-pass SHA-256 priority sampling",
            "storage": "SQLite disk-backed B-tree external ordering of compact priority records",
            "priority": "SHA-256 of UTF-8 __ns_row_id; unsigned big-endian byte order",
            "tie_break": "ascending UTF-8 row identity bytes",
            "selection_scope": "training partition only",
        },
        "training_enabled": False,
        "training_authorized": False,
        "model_training_performed": False,
        "split_execution_authorized": False,
        "source_data_read_only": True,
        "row_id_strategy": (
            "Existing split row IDs are retained. The preserved UNSW-NB15 test "
            "partition receives deterministic output-only IDs from its relative "
            "filename and zero-based row ordinal; its source Parquet is unchanged."
        ),
        "datasets": results,
    }
    with (STAGE_ARTIFACT_ROOT / "fit_provenance_manifest.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(manifest, handle, indent=2)


def directory_has_files(path):
    return path.exists() and any(path.iterdir())


def prepare_staging():
    # Existing final directories are acceptable only when empty (as after
    # the interrupted attempt). Never overwrite non-empty destinations.
    if directory_has_files(OUTPUT_ROOT):
        fail(f"Refusing to overwrite non-empty output directory: {OUTPUT_ROOT}")
    if directory_has_files(ARTIFACT_ROOT):
        fail(f"Refusing to overwrite non-empty artifact directory: {ARTIFACT_ROOT}")

    for path in (STAGE_OUTPUT_ROOT, STAGE_ARTIFACT_ROOT, WORK_ROOT):
        if path.exists():
            fail(
                f"Staging path already exists; inspect it before retrying: {path}"
            )
        path.mkdir(parents=True, exist_ok=False)


def commit_staging():
    # Remove only verified-empty destination directories.
    for destination in (OUTPUT_ROOT, ARTIFACT_ROOT):
        if destination.exists():
            if any(destination.iterdir()):
                fail(f"Refusing to replace non-empty destination: {destination}")
            destination.rmdir()

    os.replace(STAGE_OUTPUT_ROOT, OUTPUT_ROOT)
    os.replace(STAGE_ARTIFACT_ROOT, ARTIFACT_ROOT)


def run_preprocessing(design, seed):
    prepare_staging()
    results = {}

    try:
        for dataset in DATASETS:
            print("\n" + "=" * 64)
            print(f"PREPROCESSING DATASET: {dataset}")
            print("=" * 64)

            spec = dataset_spec(design, dataset)
            db_path = WORK_ROOT / f"{dataset}_priorities.sqlite"
            sample_path = WORK_ROOT / f"{dataset}_statistics_sample.parquet"
            connection = None

            try:
                print("[PASS 1/2] Building disk-backed priority index...")
                connection, training_rows = build_priority_index(
                    dataset, spec, seed, db_path
                )
                print(f"Training rows scanned: {training_rows:,}")

                print("[PASS 2/2] Retrieving selected training rows...")
                sample_rows = retrieve_selected_sample(
                    dataset, spec, connection, sample_path
                )
                connection.close()
                connection = None

                print(f"Statistics sample rows: {sample_rows:,}")
                artifact_dir = STAGE_ARTIFACT_ROOT / dataset
                medians, vocabularies, scaler, warnings = fit_artifacts(
                    dataset, spec, sample_path, artifact_dir
                )

                results[dataset] = {
                    "training_rows_scanned_for_sampling": training_rows,
                    "statistics_sample_rows": sample_rows,
                    "warnings": warnings,
                    "partitions": {},
                }

                for partition in ("train", "validation", "test"):
                    print(f"[TRANSFORM] {dataset}/{partition}")
                    rows = transform_partition(
                        dataset,
                        partition,
                        spec,
                        medians,
                        vocabularies,
                        scaler,
                    )
                    results[dataset]["partitions"][partition] = rows
                    print(f"Rows transformed: {rows:,}")

                del medians, vocabularies, scaler
            finally:
                if connection is not None:
                    connection.close()
                if db_path.exists():
                    db_path.unlink()
                if sample_path.exists():
                    sample_path.unlink()

        write_manifest(seed, results)
        commit_staging()

        print("\n" + "=" * 64)
        print("FINAL PREPROCESSING COMPLETE")
        print("=" * 64)
        print("Training was NOT performed.")
        print("Training remains disabled and unauthorized.")
        print(f"Preprocessed data: {OUTPUT_ROOT}")
        print(f"Artifacts: {ARTIFACT_ROOT}")
    except Exception:
        # Remove only this executor's staging/work directories. The source
        # split datasets and any non-empty final destination are untouched.
        for path in (STAGE_OUTPUT_ROOT, STAGE_ARTIFACT_ROOT, WORK_ROOT):
            if path.exists():
                shutil.rmtree(path)
        raise
    finally:
        if WORK_ROOT.exists():
            shutil.rmtree(WORK_ROOT)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "NeuroShield Stage 5 final preprocessing. "
            "Training is always disabled."
        )
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute final preprocessing and materialize outputs.",
    )
    args = parser.parse_args()

    design = load_design()
    seed = validate_safety_and_design(design)

    if not SPLIT_ROOT.is_dir():
        fail(f"Split directory does not exist: {SPLIT_ROOT}")

    if not args.execute:
        print("DRY RUN ONLY.")
        print("No Parquet rows were read.")
        print("No preprocessing artifacts were created.")
        print("No training was performed.")
        print("Use --execute only when real preprocessing is explicitly authorized.")
        return

    print("Training: DISABLED")
    print("Training authorization: FALSE")
    print("Split execution authorization: FALSE")
    print("Preprocessing execution: EXPLICITLY REQUESTED")
    run_preprocessing(design, seed)


if __name__ == "__main__":
    main()


