
import os
import re
import csv
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ==========================================
# NeuroShield - CICIoT2023 Cleaning
# Memory-efficient chunk processing
# ==========================================

INPUT_DIR = "data/raw/ciciot2023"
OUTPUT_DIR = "data/processed/ciciot2023"
REPORT_DIR = "data/processed"

CHUNK_SIZE = 10_000

def safe_filename(filename):
    name = os.path.splitext(filename)[0]
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)

def detect_column_types(sample, target_column):
    """
    Detect numeric and categorical columns using
    a sample of the first chunk.
    """
    column_types = {}

    for col in sample.columns:
        if col == target_column:
            column_types[col] = "string"
            continue

        converted = pd.to_numeric(sample[col], errors="coerce")
        non_empty = sample[col].notna().sum()

        if non_empty == 0:
            column_types[col] = "numeric"
        else:
            numeric_ratio = converted.notna().sum() / non_empty

            if numeric_ratio >= 0.95:
                column_types[col] = "numeric"
            else:
                column_types[col] = "string"

    return column_types

def standardize_chunk(chunk, column_types, target_column):
    """
    Apply consistent column types to every chunk.
    """
    chunk.columns = chunk.columns.astype(str).str.strip()

    for col, col_type in column_types.items():
        if col_type == "numeric":
            chunk[col] = pd.to_numeric(
                chunk[col], errors="coerce"
            ).astype("float64")
        else:
            chunk[col] = chunk[col].astype("string").str.strip()

    # Replace positive and negative infinity
    numeric_cols = [
        col for col, kind in column_types.items()
        if kind == "numeric"
    ]

    if numeric_cols:
        chunk[numeric_cols] = chunk[numeric_cols].replace(
            [np.inf, -np.inf], np.nan
        )

    # Remove rows with missing or empty target labels
    chunk[target_column] = chunk[target_column].astype("string").str.strip()

    valid_labels = (
        chunk[target_column].notna()
        & (chunk[target_column] != "")
    )

    removed = int((~valid_labels).sum())
    chunk = chunk.loc[valid_labels].copy()

    return chunk, removed

def main():
    os.makedirs(REPORT_DIR, exist_ok=True)

    if not os.path.isdir(INPUT_DIR):
        print("ERROR: Input folder not found:", INPUT_DIR)
        return

    # Prevent accidental overwriting of earlier results
    if os.path.exists(OUTPUT_DIR) and os.listdir(OUTPUT_DIR):
        print("ERROR: Output folder is not empty:")
        print(OUTPUT_DIR)
        print("Rename or clear this folder before running again.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    csv_files = sorted([
        f for f in os.listdir(INPUT_DIR)
        if f.lower().endswith(".csv")
    ])

    if not csv_files:
        print("No CSV files found.")
        return

    file_reports = []
    label_counts = {}

    total_rows_read = 0
    total_rows_saved = 0
    total_invalid_labels = 0
    failed_files = 0

    print("CICIoT2023 cleaning started")
    print("CSV files found:", len(csv_files))
    print("Chunk size:", CHUNK_SIZE)

    for file_number, filename in enumerate(csv_files, start=1):
        input_path = os.path.join(INPUT_DIR, filename)
        output_path = os.path.join(
            OUTPUT_DIR,
            safe_filename(filename) + ".parquet"
        )

        print(f"\n[{file_number}/{len(csv_files)}] Processing: {filename}")

        rows_read = 0
        rows_saved = 0
        invalid_labels = 0
        writer = None

        try:
            reader = pd.read_csv(
                input_path,
                chunksize=CHUNK_SIZE,
                low_memory=False
            )

            column_types = None
            target_column = None

            for chunk in reader:
                # Normalize headers
                chunk.columns = (
                    chunk.columns.astype(str).str.strip()
                )

                if target_column is None:
                    target_candidates = [
                        col for col in chunk.columns
                        if col.lower() == "label"
                    ]

                    if not target_candidates:
                        raise ValueError(
                            "No label column found."
                        )

                    target_column = target_candidates[0]

                    column_types = detect_column_types(
                        chunk,
                        target_column
                    )

                    print("Features detected:",
                          len(chunk.columns) - 1)

                rows_read += len(chunk)

                chunk, removed = standardize_chunk(
                    chunk,
                    column_types,
                    target_column
                )

                invalid_labels += removed

                if chunk.empty:
                    continue

                # Record label distribution
                counts = chunk[target_column].value_counts()

                for label, count in counts.items():
                    label = str(label)
                    label_counts[label] = (
                        label_counts.get(label, 0) + int(count)
                    )

                # Write chunks into one Parquet file per CSV
                table = pa.Table.from_pandas(
                    chunk,
                    preserve_index=False
                )

                if writer is None:
                    writer = pq.ParquetWriter(
                        output_path,
                        table.schema,
                        compression="snappy"
                    )
                else:
                    table = table.cast(
                        writer.schema,
                        safe=False
                    )

                writer.write_table(table)
                rows_saved += len(chunk)

                print(
                    f"\rRows read: {rows_read:,} | "
                    f"Rows saved: {rows_saved:,}",
                    end=""
                )

            if writer is not None:
                writer.close()
                writer = None
            elif os.path.exists(output_path):
                os.remove(output_path)

            total_rows_read += rows_read
            total_rows_saved += rows_saved
            total_invalid_labels += invalid_labels

            file_reports.append({
                "file": filename,
                "status": "SUCCESS",
                "rows_read": rows_read,
                "rows_saved": rows_saved,
                "invalid_labels_removed": invalid_labels
            })

            print("\nFile completed successfully.")

        except Exception as error:
            if writer is not None:
                writer.close()

            if os.path.exists(output_path):
                os.remove(output_path)

            failed_files += 1

            file_reports.append({
                "file": filename,
                "status": "FAILED",
                "rows_read": rows_read,
                "rows_saved": 0,
                "invalid_labels_removed": invalid_labels,
                "error": str(error)
            })

            print("\nERROR:", error)

    # Save cleaning reports
    report_path = os.path.join(
        REPORT_DIR, "ciciot2023_cleaning_report.csv"
    )

    pd.DataFrame(file_reports).to_csv(
        report_path, index=False
    )

    label_report_path = os.path.join(
        REPORT_DIR, "ciciot2023_cleaned_labels.csv"
    )

    pd.DataFrame(
        [
            {"label": label, "count": count}
            for label, count in sorted(label_counts.items())
        ]
    ).to_csv(label_report_path, index=False)

    summary_path = os.path.join(
        REPORT_DIR, "ciciot2023_cleaning_summary.txt"
    )

    with open(summary_path, "w", encoding="utf-8") as report:
        report.write("NEUROSHIELD - CICIoT2023 CLEANING SUMMARY\n")
        report.write("=" * 50 + "\n")
        report.write(f"Files found: {len(csv_files)}\n")
        report.write(f"Failed files: {failed_files}\n")
        report.write(f"Rows read: {total_rows_read:,}\n")
        report.write(f"Rows saved: {total_rows_saved:,}\n")
        report.write(
            f"Invalid-label rows removed: {total_invalid_labels:,}\n"
        )
        report.write(f"Classes found: {len(label_counts)}\n")

    print("\n" + "=" * 50)
    print("CICIoT2023 CLEANING FINISHED")
    print("=" * 50)
    print("Files found:", len(csv_files))
    print("Failed files:", failed_files)
    print("Rows read:", f"{total_rows_read:,}")
    print("Rows saved:", f"{total_rows_saved:,}")
    print("Invalid labels removed:", f"{total_invalid_labels:,}")
    print("Classes found:", len(label_counts))
    print("\nOutput folder:", OUTPUT_DIR)
    print("Cleaning report:", report_path)
    print("Label report:", label_report_path)
    print("Summary:", summary_path)

if __name__ == "__main__":
    main()

