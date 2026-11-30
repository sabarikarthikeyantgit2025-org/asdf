import json
import gc
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

OUT = Path("data/processed/cicids2018")
SUMMARY_FILE = OUT / "cleaning_summary.json"
BATCH_SIZE = 10000

print("=" * 65)
print("NEUROSHIELD CICIDS2018 VALIDATION")
print("=" * 65)

if not SUMMARY_FILE.exists():
    raise FileNotFoundError("Cleaning summary not found.")

with open(SUMMARY_FILE, encoding="utf-8") as f:
    expected = json.load(f)

expected_files = {
    item["file"].replace(".csv", ".parquet"): item
    for item in expected["files"]
}

results = []
overall_labels = Counter()

total_rows = 0
total_missing = 0
total_infinite = 0
total_invalid = 0

for index, (filename, expected_file) in enumerate(
    sorted(expected_files.items()), 1
):
    path = OUT / filename

    print(f"\n[{index}/{len(expected_files)}] Validating: {filename}")

    checks = {
        "exists": path.exists(),
        "readable": False,
        "schema": False,
        "rows": False,
        "missing": False,
        "infinite": False,
        "labels": False,
        "distribution": False
    }

    if not path.exists():
        print("  ERROR: File not found.")
        results.append({"file": filename, **checks})
        continue

    rows = 0
    missing = 0
    infinite = 0
    invalid = 0
    labels = Counter()

    try:
        parquet = pq.ParquetFile(path)
        schema = parquet.schema_arrow

        column_count = len(schema.names)
        expected_columns = 84 if filename.startswith("02-20-") else 80

        label_field = schema.field("Label") if "Label" in schema.names else None

        schema_valid = (
            column_count == expected_columns
            and label_field is not None
            and (
                pa.types.is_string(label_field.type)
                or pa.types.is_large_string(label_field.type)
            )
        )

        checks["schema"] = schema_valid

        for batch in parquet.iter_batches(batch_size=BATCH_SIZE):
            df = batch.to_pandas()

            rows += len(df)
            missing += int(df.isna().sum().sum())

            if "Label" not in df.columns:
                raise ValueError("Label column missing")

            label_values = df["Label"].astype("string").str.strip()

            invalid_mask = (
                label_values.isna()
                | label_values.eq("")
                | label_values.str.lower().eq("label").fillna(False)
            )

            invalid += int(invalid_mask.sum())

            valid_labels = label_values.loc[~invalid_mask]
            labels.update(valid_labels.value_counts().to_dict())

            numeric_df = df.select_dtypes(include=[np.number])

            if not numeric_df.empty:
                infinite += int(
                    np.isinf(numeric_df.to_numpy()).sum()
                )

            del df, batch
            gc.collect()

        checks["readable"] = True
        checks["rows"] = rows == expected_file["cleaned_rows"]
        checks["missing"] = missing == expected_file["missing_values"]
        checks["infinite"] = (
            infinite == 0
            and infinite == expected_file["infinite_values_replaced"] * 0
        )
        checks["labels"] = invalid == 0
        checks["distribution"] = (
            labels == Counter(expected_file["classes"])
        )

        total_rows += rows
        total_missing += missing
        total_infinite += infinite
        total_invalid += invalid
        overall_labels.update(labels)

        print("  Rows:", f"{rows:,}")
        print("  Columns:", column_count)
        print("  Schema valid:", checks["schema"])
        print("  Missing values:", f"{missing:,}")
        print("  Infinite values:", f"{infinite:,}")
        print("  Invalid labels:", invalid)
        print("  Classes:", len(labels))

    except Exception as error:
        print("  ERROR:", error)
        checks["readable"] = False

    results.append({"file": filename, **checks})

    print("  Result:", "PASS" if all(checks.values()) else "FAIL")

all_files_found = len(results) == len(expected_files)
all_checks = all(
    all(value for key, value in item.items() if key != "file")
    for item in results
)

summary_checks = {
    "ten_files_found": all_files_found,
    "all_files_valid": all_checks,
    "total_rows_match": total_rows == expected["cleaned_rows"],
    "missing_values_match": total_missing == expected["missing_values"],
    "no_infinite_values": total_infinite == 0,
    "no_invalid_labels": total_invalid == 0,
    "class_distribution_matches": (
        overall_labels == Counter(expected["classes"])
    ),
    "fifteen_classes_found": len(overall_labels) == 15
}

print("\n" + "=" * 65)
print("CICIDS2018 VALIDATION RESULTS")
print("=" * 65)

for name, passed in summary_checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

print("\nTotal rows:", f"{total_rows:,}")
print("Total classes:", len(overall_labels))
print("Missing values:", f"{total_missing:,}")
print("Infinite values:", f"{total_infinite:,}")
print("Invalid labels:", total_invalid)

report = {
    "dataset": "CICIDS2018",
    "validation": "PASSED" if all(summary_checks.values()) else "FAILED",
    "checks": summary_checks,
    "total_rows": total_rows,
    "total_classes": len(overall_labels),
    "missing_values": total_missing,
    "infinite_values": total_infinite,
    "invalid_labels": total_invalid,
    "files": results,
    "label_distribution": dict(overall_labels)
}

(OUT / "validation_summary.json").write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

pd.DataFrame(results).to_csv(
    OUT / "validation_files.csv",
    index=False
)

pd.DataFrame(
    sorted(overall_labels.items()),
    columns=["Label", "Count"]
).to_csv(
    OUT / "validation_labels.csv",
    index=False
)

print("\nReports saved in:", OUT)

if all(summary_checks.values()):
    print("\nVALIDATION: PASSED")
else:
    print("\nVALIDATION: FAILED - Review the report.")

