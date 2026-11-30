import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
OUTPUT = ROOT / "data" / "splits"
CONFIG = ROOT / "model" / "config" / "streaming_split_design.json"

SEED = 42
BATCH_SIZE = 50000
LIMIT = 2**64

DATASETS = {
    "cicids2017": "Label",
    "cicids2018": "Label",
    "ciciot2023": "label",
    "unsw_nb15": "attack_cat",
}

def row_identity(dataset, relative_path, ordinal):
    normalized = relative_path.replace("\\", "/")
    return f"{SEED}|{dataset}|{normalized}|{ordinal}"

def partition_for(dataset, relative_path, ordinal):
    identity = row_identity(dataset, relative_path, ordinal)
    digest = hashlib.sha256(identity.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big")

    # Compare integer values against exact rational boundaries.
    # This avoids floating-point rounding.
    if dataset == "unsw_nb15":
        # Validation: [0.00, 0.15)
        # Training:   [0.15, 1.00)
        return "validation" if bucket * 20 < 3 * LIMIT else "train"

    # Other datasets: 70% train, 15% validation, 15% test.
    if bucket * 10 < 7 * LIMIT:
        return "train"
    if bucket * 20 < 17 * LIMIT:
        return "validation"
    return "test"

def parquet_files(folder):
    return sorted(
        folder.rglob("*.parquet"),
        key=lambda p: p.relative_to(folder).as_posix()
    )

def process_file(dataset, source_root, source_file, target):
    relative = source_file.relative_to(source_root).as_posix()
    ordinal = 0
    writers = {}

    try:
        parquet = pq.ParquetFile(source_file)

        for batch in parquet.iter_batches(batch_size=BATCH_SIZE):
            table = pa.Table.from_batches([batch])
            count = table.num_rows

            if target not in table.column_names:
                raise ValueError(
                    f"Missing target {target} in {source_file}"
                )

            assignments = [
                partition_for(dataset, relative, ordinal + i)
                for i in range(count)
            ]

            ids = [
                row_identity(dataset, relative, ordinal + i)
                for i in range(count)
            ]
            ordinal += count

            table = table.append_column(
                "__ns_row_id", pa.array(ids, type=pa.string())
            )

            for name in ("train", "validation", "test"):
                indices = [
                    i for i, value in enumerate(assignments)
                    if value == name
                ]
                if not indices:
                    continue

                part = table.take(pa.array(indices, type=pa.int64()))
                destination = (
                    OUTPUT / dataset / name /
                    (relative + ".split.parquet")
                )
                destination.parent.mkdir(parents=True, exist_ok=True)

                if name not in writers:
                    writers[name] = pq.ParquetWriter(
                        destination, part.schema, compression="snappy"
                    )

                writers[name].write_table(part)

    finally:
        for writer in writers.values():
            writer.close()

    return ordinal

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if not CONFIG.exists():
        raise SystemExit("Split design config is missing.")

    design = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    policy = design.get("execution_policy", {})

    print("NEUROSHIELD STREAMING SPLIT EXECUTOR")
    print("Batch limit:", BATCH_SIZE)

    if not args.execute:
        print("DRY RUN. No Parquet rows read.")
        return

    if design.get("split_execution_authorized") is not True:
        raise SystemExit("BLOCKED: explicit split authorization is false.")

    if policy.get("materialize_split_parquet") is not True:
        raise SystemExit("BLOCKED: materialize_split_parquet is false.")

    if design.get("training_enabled") is not False:
        raise SystemExit("BLOCKED: training must remain disabled.")

    if design.get("training_authorized") is not False:
        raise SystemExit("BLOCKED: training must remain unauthorized.")

    if OUTPUT.exists():
        raise SystemExit(
            f"Output already exists: {OUTPUT}. Refusing to overwrite."
        )

    for dataset, target in DATASETS.items():
        source = DATA / dataset
        if not source.exists():
            raise SystemExit(f"Missing dataset folder: {source}")

        paths = parquet_files(source)
        if not paths:
            raise SystemExit(f"No Parquet files found: {source}")

        print(f"\n{dataset}: {len(paths)} source files")

        if dataset == "unsw_nb15":
            TRAINING_FILE = "UNSW_NB15_training-set.parquet"
            TESTING_FILE = "UNSW_NB15_testing-set.parquet"

            train_files = [
                p for p in paths
                if p.name == TRAINING_FILE
            ]
            test_files = [
                p for p in paths
                if p.name == TESTING_FILE
            ]

            if len(train_files) != 1 or len(test_files) != 1:
                raise SystemExit(
                    "Expected exactly one UNSW training-set and "
                    "one testing-set Parquet file."
                )

            for path in train_files:
                process_file(dataset, source, path, target)

            test_dir = OUTPUT / dataset / "test"
            test_dir.mkdir(parents=True, exist_ok=True)

            for path in test_files:
                shutil.copy2(path, test_dir / path.name)

            print("Original UNSW test file copied byte-for-byte.")

        else:
            for path in paths:
                process_file(dataset, source, path, target)

    print("\nSPLIT CREATION FINISHED.")
    print("Training was not performed.")
    print("Run the partition audit before considering training.")

if __name__ == "__main__":
    main()

