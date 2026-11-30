import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
import json

RAW = Path("data/raw/unsw_nb15")
OUT = Path("data/processed/unsw_nb15")

OUT.mkdir(parents=True, exist_ok=True)

files = [
    "UNSW_NB15_training-set.parquet",
    "UNSW_NB15_testing-set.parquet"
]

categorical_columns = [
    "proto", "service", "state", "attack_cat"
]

target_columns = ["label", "attack_cat"]

summary = {
    "dataset": "UNSW-NB15",
    "files_processed": 0,
    "total_rows": 0,
    "missing_values": 0,
    "infinite_values_replaced": 0,
    "invalid_labels": 0,
    "files": [],
    "label_distribution": {},
    "attack_distribution": {}
}

all_labels = Counter()
all_attacks = Counter()

print("=" * 65)
print("NEUROSHIELD UNSW-NB15 CLEANING")
print("=" * 65)

for index, filename in enumerate(files, 1):

    source = RAW / filename
    destination = OUT / filename

    print(f"\n[{index}/2] Processing: {filename}")

    df = pd.read_parquet(source)

    original_rows = len(df)

    # Normalize column names.
    df.columns = [str(c).strip() for c in df.columns]

    # Confirm required target columns exist.
    for col in target_columns:
        if col not in df.columns:
            raise ValueError(f"Missing required target column: {col}")

    # Preserve categorical columns as strings.
    for col in categorical_columns:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    # Validate binary target.
    df["label"] = pd.to_numeric(df["label"], errors="coerce")

    invalid_mask = ~df["label"].isin([0, 1])
    invalid_labels = int(invalid_mask.sum())

    df = df.loc[~invalid_mask].copy()

    df["label"] = df["label"].astype("int8")

    # Preserve attack category separately.
    df["attack_cat"] = df["attack_cat"].astype("string")

    # Convert remaining numeric features to float64.
    numeric_columns = [
        col for col in df.columns
        if col not in categorical_columns + ["label"]
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        ).astype("float64")

    # Replace infinite values.
    infinite_count = 0

    for col in numeric_columns:
        values = df[col].to_numpy()
        infinite_count += int(np.isinf(values).sum())

        df[col] = df[col].replace(
            [np.inf, -np.inf], np.nan
        )

    missing_count = int(df.isna().sum().sum())

    # Collect distributions.
    labels = df["label"].value_counts().to_dict()
    attacks = df["attack_cat"].value_counts().to_dict()

    all_labels.update(labels)
    all_attacks.update(attacks)

    # Save cleaned file.
    df.to_parquet(
        destination,
        index=False,
        compression="snappy"
    )

    cleaned_rows = len(df)

    summary["files_processed"] += 1
    summary["total_rows"] += cleaned_rows
    summary["missing_values"] += missing_count
    summary["infinite_values_replaced"] += infinite_count
    summary["invalid_labels"] += invalid_labels

    summary["files"].append({
        "file": filename,
        "original_rows": original_rows,
        "cleaned_rows": cleaned_rows,
        "invalid_labels": invalid_labels,
        "missing_values": missing_count,
        "infinite_values_replaced": infinite_count,
        "label_distribution": {
            str(k): int(v) for k, v in labels.items()
        },
        "attack_distribution": {
            str(k): int(v) for k, v in attacks.items()
        }
    })

    print("Original rows:", f"{original_rows:,}")
    print("Cleaned rows:", f"{cleaned_rows:,}")
    print("Missing values:", f"{missing_count:,}")
    print("Infinite values replaced:", infinite_count)
    print("Invalid labels:", invalid_labels)
    print("SUCCESS")

    del df

summary["label_distribution"] = {
    str(k): int(v) for k, v in all_labels.items()
}

summary["attack_distribution"] = {
    str(k): int(v) for k, v in all_attacks.items()
}

summary_path = OUT / "cleaning_summary.json"

summary_path.write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("UNSW-NB15 CLEANING SUMMARY")
print("=" * 65)
print(json.dumps(summary, indent=2))
print("\nCleaning completed successfully.")
