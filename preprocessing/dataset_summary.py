
import csv
import json
from pathlib import Path
from collections import Counter

import pandas as pd
import pyarrow.parquet as pq


# Project folders
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Small batches to reduce RAM usage
CHUNK_SIZE = 10_000

FILE_SUMMARY = OUTPUT_DIR / "dataset_file_summary.csv"
LABEL_SUMMARY = OUTPUT_DIR / "dataset_label_distribution.csv"
MISSING_SUMMARY = OUTPUT_DIR / "dataset_missing_values.csv"
REPORT_FILE = OUTPUT_DIR / "dataset_summary.txt"


def find_label_column(columns):
    """Find a likely target column, ignoring spaces and case."""
    normalized = {
        str(column).strip().lower(): column
        for column in columns
    }

    for candidate in ["label", "attack_cat"]:
        if candidate in normalized:
            return normalized[candidate]

    return None


def process_file(file_path, dataset_name):
    print(f"\nProcessing: {dataset_name} / {file_path.name}")

    row_count = 0
    column_names = []
    missing_counts = Counter()
    label_counts = Counter()
    label_column = None
    error_message = ""

    try:
        if file_path.suffix.lower() == ".csv":

            # Read one small chunk at a time
            chunks = pd.read_csv(
                file_path,
                chunksize=CHUNK_SIZE,
                low_memory=True,
                encoding="utf-8",
                encoding_errors="replace"
            )

            for chunk in chunks:
                chunk.columns = (
                    chunk.columns.astype(str).str.strip()
                )

                if not column_names:
                    column_names = list(chunk.columns)
                    label_column = find_label_column(column_names)

                row_count += len(chunk)

                for column, count in chunk.isna().sum().items():
                    missing_counts[column] += int(count)

                if label_column and label_column in chunk.columns:
                    values = (
                        chunk[label_column]
                        .fillna("MISSING")
                        .astype(str)
                        .str.strip()
                    )
                    label_counts.update(values.value_counts().to_dict())

        elif file_path.suffix.lower() in [".parquet", ".pq"]:

            parquet_file = pq.ParquetFile(file_path)
            column_names = list(parquet_file.schema_arrow.names)
            label_column = find_label_column(column_names)

            for batch in parquet_file.iter_batches(
                batch_size=CHUNK_SIZE
            ):
                chunk = batch.to_pandas()
                chunk.columns = (
                    chunk.columns.astype(str).str.strip()
                )

                row_count += len(chunk)

                for column, count in chunk.isna().sum().items():
                    missing_counts[column] += int(count)

                if label_column and label_column in chunk.columns:
                    values = (
                        chunk[label_column]
                        .fillna("MISSING")
                        .astype(str)
                        .str.strip()
                    )
                    label_counts.update(values.value_counts().to_dict())

        else:
            return None, [], [], "Unsupported file format"

    except Exception as error:
        error_message = str(error)
        print(f"ERROR: {error_message}")

    file_result = {
        "dataset": dataset_name,
        "file": file_path.name,
        "format": file_path.suffix.lower(),
        "rows": row_count,
        "columns": len(column_names),
        "label_column": label_column or "",
        "distinct_labels": len(label_counts),
        "status": "ERROR" if error_message else "SUCCESS",
        "error": error_message
    }

    label_results = [
        {
            "dataset": dataset_name,
            "file": file_path.name,
            "label_column": label_column,
            "label": label,
            "count": count
        }
        for label, count in label_counts.items()
    ]

    missing_results = [
        {
            "dataset": dataset_name,
            "file": file_path.name,
            "column": column,
            "missing_count": count
        }
        for column, count in missing_counts.items()
    ]

    print(f"Rows: {row_count:,}")
    print(f"Columns: {len(column_names)}")
    print(f"Label column: {label_column}")
    print(f"Different labels: {len(label_counts)}")

    return file_result, label_results, missing_results, error_message


def main():
    file_results = []
    label_results = []
    missing_results = []

    if not RAW_DIR.exists():
        print(f"Raw data folder not found: {RAW_DIR}")
        return

    dataset_folders = sorted(
        folder for folder in RAW_DIR.iterdir()
        if folder.is_dir()
    )

    if not dataset_folders:
        print("No dataset folders found.")
        return

    print("=" * 60)
    print("NEUROSHIELD DATASET SUMMARY")
    print("=" * 60)
    print(f"Input folder: {RAW_DIR}")
    print(f"Batch size: {CHUNK_SIZE:,}")

    for dataset_folder in dataset_folders:
        dataset_name = dataset_folder.name

        data_files = sorted(
            file for file in dataset_folder.rglob("*")
            if file.is_file()
            and file.suffix.lower() in [".csv", ".parquet", ".pq"]
        )

        print(f"\nDataset: {dataset_name}")
        print(f"Files found: {len(data_files)}")

        for file_path in data_files:
            result, labels, missing, error = process_file(
                file_path,
                dataset_name
            )

            if result:
                file_results.append(result)
                label_results.extend(labels)
                missing_results.extend(missing)

    # Save file-level summary
    pd.DataFrame(file_results).to_csv(
        FILE_SUMMARY, index=False
    )

    # Save label distribution
    pd.DataFrame(
        label_results,
        columns=[
            "dataset", "file", "label_column", "label", "count"
        ]
    ).to_csv(LABEL_SUMMARY, index=False)

    # Save missing-value summary
    pd.DataFrame(
        missing_results,
        columns=[
            "dataset", "file", "column", "missing_count"
        ]
    ).to_csv(MISSING_SUMMARY, index=False)

    total_files = len(file_results)
    successful = sum(
        item["status"] == "SUCCESS"
        for item in file_results
    )
    failed = total_files - successful
    total_rows = sum(item["rows"] for item in file_results)

    with open(REPORT_FILE, "w", encoding="utf-8") as report:
        report.write("NEUROSHIELD DATASET SUMMARY\n")
        report.write("=" * 50 + "\n")
        report.write(f"Total files: {total_files}\n")
        report.write(f"Successful files: {successful}\n")
        report.write(f"Failed files: {failed}\n")
        report.write(f"Total rows processed: {total_rows:,}\n\n")

        for item in file_results:
            report.write(
                f"{item['dataset']} | {item['file']} | "
                f"Rows: {item['rows']:,} | "
                f"Columns: {item['columns']} | "
                f"Labels: {item['distinct_labels']} | "
                f"Status: {item['status']}\n"
            )

            if item["error"]:
                report.write(f"Error: {item['error']}\n")

    print("\n" + "=" * 60)
    print("SUMMARY COMPLETED")
    print("=" * 60)
    print(f"Files processed: {total_files}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Total rows: {total_rows:,}")

    print("\nOutput files:")
    print(FILE_SUMMARY)
    print(LABEL_SUMMARY)
    print(MISSING_SUMMARY)
    print(REPORT_FILE)


if __name__ == "__main__":
    main()
