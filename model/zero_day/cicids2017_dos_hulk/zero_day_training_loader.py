from pathlib import Path
from collections import Counter
import json
import pyarrow.parquet as pq


# ------------------------------------------------------------
# PROJECT PATH
# ------------------------------------------------------------

# File:
# model\zero_day\cicids2017_dos_hulk\zero_day_training_loader.py
#
# parents[0] = cicids2017_dos_hulk
# parents[1] = zero_day
# parents[2] = model
# parents[3] = project root

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "preprocessed"
    / "cicids2017"
)

ZERO_DAY_ROOT = (
    PROJECT_ROOT
    / "model"
    / "zero_day"
    / "cicids2017_dos_hulk"
)

CONFIG_PATH = ZERO_DAY_ROOT / "config.json"

HELD_OUT_ATTACK = "DoS Hulk"
TARGET = "Label"


def get_parquet_files(partition):
    return sorted(
        (DATA_ROOT / partition).glob("*.parquet")
    )


def validate_zero_day_loader():

    print("=" * 70)
    print("NEUROSHIELD ZERO-DAY TRAINING LOADER")
    print("=" * 70)

    print()
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Config path : {CONFIG_PATH}")
    print(f"Data root   : {DATA_ROOT}")

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Zero-day config not found:\n{CONFIG_PATH}"
        )

    if not DATA_ROOT.exists():
        raise FileNotFoundError(
            f"CICIDS2017 preprocessed data not found:\n{DATA_ROOT}"
        )

    print()
    print("Loading experiment configuration...")

    with open(
        CONFIG_PATH,
        "r",
        encoding="utf-8-sig",
    ) as f:
        config = json.load(f)

    print(f"Experiment      : {config['experiment']}")
    print(f"Held-out attack : {config['held_out_attack']}")
    print(f"Protocol        : {config['protocol']}")

    assert config["held_out_attack"] == HELD_OUT_ATTACK

    # --------------------------------------------------------
    # READ TRAINING DATA
    # --------------------------------------------------------

    files = get_parquet_files("train")

    if not files:
        raise RuntimeError(
            "No CICIDS2017 training Parquet files found."
        )

    print()
    print(f"Training files: {len(files)}")
    print()
    print("Scanning training data...")

    source_counts = Counter()
    filtered_counts = Counter()

    source_rows = 0
    filtered_rows = 0

    for file_path in files:

        parquet = pq.ParquetFile(file_path)

        for batch in parquet.iter_batches(
            batch_size=65536,
            columns=[TARGET],
            use_threads=False,
        ):

            labels = batch.column(TARGET).to_pylist()

            for value in labels:

                label = "" if value is None else str(value)

                source_counts[label] += 1
                source_rows += 1

                # ------------------------------------------------
                # ZERO-DAY RULE
                # ------------------------------------------------
                # DoS Hulk is NEVER allowed into training.
                # ------------------------------------------------

                if label == HELD_OUT_ATTACK:
                    continue

                filtered_counts[label] += 1
                filtered_rows += 1

    # --------------------------------------------------------
    # SOURCE DATA
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("SOURCE TRAINING DATA")
    print("=" * 70)

    print(f"Source rows: {source_rows:,}")
    print(
        f"Source DoS Hulk rows: "
        f"{source_counts.get(HELD_OUT_ATTACK, 0):,}"
    )

    # --------------------------------------------------------
    # FILTERED ZERO-DAY DATA
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("ZERO-DAY TRAINING DATA")
    print("=" * 70)

    print(f"Filtered rows: {filtered_rows:,}")
    print(
        f"DoS Hulk after filtering: "
        f"{filtered_counts.get(HELD_OUT_ATTACK, 0):,}"
    )

    print()
    print("Class counts after DoS Hulk exclusion:")

    for label, count in filtered_counts.most_common():
        print(f"{label}: {count:,}")

    # --------------------------------------------------------
    # EXACT EXPECTED COUNTS
    # --------------------------------------------------------

    expected_source = 1_982_499
    expected_hulk = 161_854
    expected_filtered = 1_820_645

    print()
    print("=" * 70)
    print("SAFETY CHECKS")
    print("=" * 70)

    checks = [
        (
            "Source training rows",
            source_rows,
            expected_source,
        ),
        (
            "Source DoS Hulk rows",
            source_counts.get(HELD_OUT_ATTACK, 0),
            expected_hulk,
        ),
        (
            "Filtered training rows",
            filtered_rows,
            expected_filtered,
        ),
        (
            "Filtered DoS Hulk rows",
            filtered_counts.get(HELD_OUT_ATTACK, 0),
            0,
        ),
    ]

    for name, actual, expected in checks:

        if actual != expected:
            raise RuntimeError(
                f"FAIL: {name}: "
                f"actual={actual:,}, "
                f"expected={expected:,}"
            )

        print(
            f"PASS: {name}: "
            f"{actual:,}"
        )

    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("ZERO-DAY LOADER SAFETY RESULT")
    print("=" * 70)

    print()
    print("PASS: DoS Hulk is completely excluded from training.")
    print("PASS: Expected training row count confirmed.")
    print("PASS: Original training data was read-only.")
    print("PASS: No checkpoint was created.")
    print("PASS: No model training was performed.")
    print()
    print("ZERO-DAY TRAINING LOADER: VALIDATED")
    print()


if __name__ == "__main__":
    validate_zero_day_loader()
