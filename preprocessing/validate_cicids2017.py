import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pathlib import Path
from collections import Counter

DATA_DIR = Path("data/processed/cicids2017")
CHUNK_SIZE = 10000

def main():
    parquet_files = sorted(DATA_DIR.glob("*.parquet"))
    summary_path = DATA_DIR / "cleaning_summary.json"

    if len(parquet_files) != 8:
        raise RuntimeError(
            f"Expected 8 Parquet files, found {len(parquet_files)}"
        )

    if not summary_path.exists():
        raise FileNotFoundError("Cleaning summary not found")

    with open(summary_path, "r") as f:
        cleaning_summary = json.load(f)

    total_rows = 0
    total_missing = 0
    total_infinite = 0
    total_invalid_labels = 0
    all_labels = Counter()
    reports = []
    failures = []

    print("=" * 60)
    print("NEUROSHIELD CICIDS2017 VALIDATION")
    print("=" * 60)

    for number, file in enumerate(parquet_files, 1):
        print(f"\n[{number}/8] Validating: {file.name}")

        try:
            parquet_file = pq.ParquetFile(file)
            schema = parquet_file.schema_arrow

            columns = schema.names
            label_columns = [
                col for col in columns if col.lower() == "label"
            ]

            schema_valid = (
                len(columns) == 79
                and len(label_columns) == 1
            )

            label_col = label_columns[0] if label_columns else None
            feature_cols = [
                col for col in columns if col != label_col
            ]

            if label_col is not None:
                schema_valid = schema_valid and all(
                    pa.types.is_float64(schema.field(col).type)
                    for col in feature_cols
                )
                schema_valid = schema_valid and pa.types.is_string(
                    schema.field(label_col).type
                )

            file_rows = 0
            file_missing = 0
            file_infinite = 0
            file_invalid = 0
            file_labels = Counter()

            for batch in parquet_file.iter_batches(
                batch_size=CHUNK_SIZE
            ):
                df = batch.to_pandas()
                file_rows += len(df)

                if label_col is None:
                    continue

                file_missing += int(
                    df[feature_cols].isna().sum().sum()
                )

                numeric = df[feature_cols].to_numpy(
                    dtype=np.float64,
                    copy=False
                )

                file_infinite += int(np.isinf(numeric).sum())

                labels = df[label_col].astype("string").str.strip()

                invalid = (
                    labels.isna()
                    | labels.eq("")
                    | labels.str.lower().eq("label")
                )

                file_invalid += int(invalid.sum())

                valid_labels = labels[~invalid]
                file_labels.update(
                    valid_labels.value_counts().to_dict()
                )

            total_rows += file_rows
            total_missing += file_missing
            total_infinite += file_infinite
            total_invalid_labels += file_invalid
            all_labels.update(file_labels)

            report = {
                "file": file.name,
                "rows": file_rows,
                "columns": len(columns),
                "schema_valid": schema_valid,
                "missing_values": file_missing,
                "infinite_values": file_infinite,
                "invalid_labels": file_invalid,
                "classes": len(file_labels),
                "readable": True
            }

            reports.append(report)

            if not schema_valid:
                failures.append(f"{file.name}: Invalid schema")

            print(f"  Rows: {file_rows:,}")
            print(f"  Columns: {len(columns)}")
            print(f"  Schema valid: {schema_valid}")
            print(f"  Missing values: {file_missing:,}")
            print(f"  Infinite values: {file_infinite:,}")
            print(f"  Invalid labels: {file_invalid:,}")
            print(f"  Classes: {len(file_labels)}")

        except Exception as error:
            failures.append(f"{file.name}: {error}")
            reports.append({
                "file": file.name,
                "readable": False,
                "error": str(error)
            })
            print(f"  FAILED: {error}")

    expected_rows = cleaning_summary["cleaned_rows"]
    expected_missing = cleaning_summary["missing_feature_values"]
    expected_labels = Counter(
        cleaning_summary["label_distribution"]
    )

    checks = {
        "eight_files_found": len(parquet_files) == 8,
        "all_files_readable": len(reports) == 8 and all(
            r.get("readable", False) for r in reports
        ),
        "all_schemas_valid": len(reports) == 8 and all(
            r.get("schema_valid", False) for r in reports
        ),
        "row_count_matches": total_rows == expected_rows,
        "missing_count_matches": total_missing == expected_missing,
        "no_infinite_values": total_infinite == 0,
        "no_invalid_labels": total_invalid_labels == 0,
        "label_distribution_matches": all_labels == expected_labels
    }

    passed = all(checks.values())

    result = {
        "dataset": "CICIDS2017",
        "files_checked": len(parquet_files),
        "total_rows": total_rows,
        "total_missing_values": total_missing,
        "total_infinite_values": total_infinite,
        "total_invalid_labels": total_invalid_labels,
        "number_of_classes": len(all_labels),
        "checks": checks,
        "validation_passed": passed,
        "failures": failures,
        "file_reports": reports
    }

    with open(DATA_DIR / "validation_summary.json", "w") as f:
        json.dump(result, f, indent=4)

    pd.DataFrame(reports).to_csv(
        DATA_DIR / "validation_files.csv", index=False
    )

    pd.DataFrame([
        {"label": label, "count": count}
        for label, count in sorted(all_labels.items())
    ]).to_csv(
        DATA_DIR / "validation_labels.csv", index=False
    )

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)

    for name, status in checks.items():
        print(f"{name}: {'PASS' if status else 'FAIL'}")

    print(f"\nTotal rows: {total_rows:,}")
    print(f"Classes: {len(all_labels)}")
    print(f"Validation: {'PASSED' if passed else 'FAILED'}")
    print("Reports saved in:", DATA_DIR)

    if failures:
        print("\nFailures:")
        for failure in failures:
            print("-", failure)

if __name__ == "__main__":
    main()
