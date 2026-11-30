
import os
import glob
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

INPUT_DIR = "data/processed/ciciot2023"
REPORT_DIR = "data/processed"
BATCH_SIZE = 10_000

def main():
    files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.parquet")))

    if not files:
        print("ERROR: No Parquet files found.")
        print("Run the cleaning script first.")
        return

    total_rows = 0
    total_missing = 0
    total_infinite = 0
    failed_files = 0
    label_counts = {}
    file_reports = []
    reference_columns = None

    print("CICIoT2023 validation started")
    print("Files found:", len(files))

    for number, path in enumerate(files, start=1):
        filename = os.path.basename(path)
        print(f"\n[{number}/{len(files)}] Checking {filename}")

        rows = 0
        missing = 0
        infinite = 0

        try:
            parquet_file = pq.ParquetFile(path)
            columns = parquet_file.schema.names

            if "label" not in [c.lower() for c in columns]:
                raise ValueError("Label column missing")

            label_column = next(
                c for c in columns if c.lower() == "label"
            )

            if reference_columns is None:
                reference_columns = columns
            elif columns != reference_columns:
                raise ValueError("Column structure differs from first file")

            for batch in parquet_file.iter_batches(
                batch_size=BATCH_SIZE
            ):
                df = batch.to_pandas()
                rows += len(df)

                missing += int(df.isna().sum().sum())

                numeric_columns = df.select_dtypes(
                    include=[np.number]
                ).columns

                if len(numeric_columns):
                    values = df[numeric_columns].to_numpy(
                        dtype=np.float64,
                        na_value=np.nan
                    )
                    infinite += int(np.isinf(values).sum())

                counts = df[label_column].value_counts(dropna=False)

                for label, count in counts.items():
                    label = str(label)
                    label_counts[label] = (
                        label_counts.get(label, 0) + int(count)
                    )

            total_rows += rows
            total_missing += missing
            total_infinite += infinite

            file_reports.append({
                "file": filename,
                "status": "SUCCESS",
                "rows": rows,
                "missing_values": missing,
                "infinite_values": infinite
            })

            print("Rows:", f"{rows:,}")
            print("Missing values:", f"{missing:,}")
            print("Infinite values:", f"{infinite:,}")

        except Exception as error:
            failed_files += 1

            file_reports.append({
                "file": filename,
                "status": "FAILED",
                "rows": rows,
                "error": str(error)
            })

            print("ERROR:", error)

    pd.DataFrame(file_reports).to_csv(
        os.path.join(REPORT_DIR, "ciciot2023_validation_files.csv"),
        index=False
    )

    pd.DataFrame([
        {"label": label, "count": count}
        for label, count in sorted(label_counts.items())
    ]).to_csv(
        os.path.join(REPORT_DIR, "ciciot2023_validation_labels.csv"),
        index=False
    )

    summary = [
        "NEUROSHIELD - CICIoT2023 VALIDATION",
        "=" * 45,
        f"Files checked: {len(files)}",
        f"Failed files: {failed_files}",
        f"Total rows: {total_rows:,}",
        f"Total classes: {len(label_counts)}",
        f"Missing values: {total_missing:,}",
        f"Infinite values: {total_infinite:,}",
        "",
        "LABEL DISTRIBUTION"
    ]

    for label, count in sorted(label_counts.items()):
        summary.append(f"{label}: {count:,}")

    summary_path = os.path.join(
        REPORT_DIR, "ciciot2023_validation_summary.txt"
    )

    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("\n".join(summary))

    print("\n" + "=" * 45)
    print("VALIDATION COMPLETED")
    print("=" * 45)
    print("Files checked:", len(files))
    print("Failed files:", failed_files)
    print("Total rows:", f"{total_rows:,}")
    print("Classes:", len(label_counts))
    print("Missing values:", f"{total_missing:,}")
    print("Infinite values:", f"{total_infinite:,}")
    print("Summary:", summary_path)

if __name__ == "__main__":
    main()

