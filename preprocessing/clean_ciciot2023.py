import os
import re
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

INPUT_DIR = "data/raw/ciciot2023"
OUTPUT_DIR = "data/processed/ciciot2023"
REPORT_DIR = "data/processed"
CHUNK_SIZE = 10000

def main():
    if not os.path.isdir(INPUT_DIR):
        print("Dataset folder not found:", INPUT_DIR)
        return

    os.makedirs(REPORT_DIR, exist_ok=True)

    if os.path.exists(OUTPUT_DIR) and os.listdir(OUTPUT_DIR):
        print("Output folder already contains files.")
        print("Please check:", OUTPUT_DIR)
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    files = sorted(
        f for f in os.listdir(INPUT_DIR)
        if f.lower().endswith(".csv")
    )

    if not files:
        print("No CSV files found.")
        return

    reports = []
    labels = {}
    total_read = 0
    total_saved = 0
    failed = 0

    print("NEUROSHIELD CICIoT2023 CLEANING")
    print("Files found:", len(files))

    for number, filename in enumerate(files, 1):
        source = os.path.join(INPUT_DIR, filename)
        safe_name = re.sub(
            r"[^A-Za-z0-9_-]", "_",
            os.path.splitext(filename)[0]
        )
        destination = os.path.join(
            OUTPUT_DIR, safe_name + ".parquet"
        )

        print(f"\n[{number}/{len(files)}] {filename}")

        writer = None
        rows_read = 0
        rows_saved = 0
        removed = 0

        try:
            reader = pd.read_csv(
                source,
                chunksize=CHUNK_SIZE,
                low_memory=False
            )

            target = None
            types = None

            for chunk in reader:
                chunk.columns = (
                    chunk.columns.astype(str).str.strip()
                )

                if target is None:
                    matches = [
                        c for c in chunk.columns
                        if c.lower() == "label"
                    ]

                    if not matches:
                        raise ValueError("Label column not found")

                    target = matches[0]
                    types = {}

                    for col in chunk.columns:
                        if col == target:
                            types[col] = "string"
                            continue

                        numeric = pd.to_numeric(
                            chunk[col], errors="coerce"
                        )
                        nonempty = chunk[col].notna().sum()

                        ratio = (
                            numeric.notna().sum() / nonempty
                            if nonempty else 1
                        )

                        types[col] = (
                            "numeric" if ratio >= 0.95
                            else "string"
                        )

                    print("Columns detected:", len(chunk.columns))

                rows_read += len(chunk)

                for col, kind in types.items():
                    if kind == "numeric":
                        chunk[col] = pd.to_numeric(
                            chunk[col], errors="coerce"
                        ).astype("float64")
                    else:
                        chunk[col] = (
                            chunk[col].astype("string").str.strip()
                        )

                numeric_cols = [
                    c for c, kind in types.items()
                    if kind == "numeric"
                ]

                if numeric_cols:
                    chunk[numeric_cols] = chunk[numeric_cols].replace(
                        [np.inf, -np.inf], np.nan
                    )

                valid = (
                    chunk[target].notna()
                    & (chunk[target] != "")
                )

                removed += int((~valid).sum())
                chunk = chunk.loc[valid].copy()

                if chunk.empty:
                    continue

                for label, count in chunk[target].value_counts().items():
                    key = str(label)
                    labels[key] = labels.get(key, 0) + int(count)

                table = pa.Table.from_pandas(
                    chunk, preserve_index=False
                )

                if writer is None:
                    writer = pq.ParquetWriter(
                        destination,
                        table.schema,
                        compression="snappy"
                    )
                else:
                    table = table.cast(writer.schema, safe=False)

                writer.write_table(table)
                rows_saved += len(chunk)

                print(
                    f"\rRead: {rows_read:,} | Saved: {rows_saved:,}",
                    end=""
                )

            if writer is not None:
                writer.close()
                writer = None

            total_read += rows_read
            total_saved += rows_saved

            reports.append({
                "file": filename,
                "status": "SUCCESS",
                "rows_read": rows_read,
                "rows_saved": rows_saved,
                "invalid_labels_removed": removed
            })

            print("\nSUCCESS")

        except Exception as error:
            if writer is not None:
                writer.close()

            if os.path.exists(destination):
                os.remove(destination)

            failed += 1

            reports.append({
                "file": filename,
                "status": "FAILED",
                "rows_read": rows_read,
                "rows_saved": 0,
                "error": str(error)
            })

            print("\nERROR:", error)

    pd.DataFrame(reports).to_csv(
        os.path.join(
            REPORT_DIR, "ciciot2023_cleaning_report.csv"
        ),
        index=False
    )

    pd.DataFrame([
        {"label": label, "count": count}
        for label, count in sorted(labels.items())
    ]).to_csv(
        os.path.join(
            REPORT_DIR, "ciciot2023_cleaned_labels.csv"
        ),
        index=False
    )

    summary = (
        "NEUROSHIELD CICIoT2023 CLEANING SUMMARY\n"
        "=======================================\n"
        f"Files: {len(files)}\n"
        f"Failed files: {failed}\n"
        f"Rows read: {total_read:,}\n"
        f"Rows saved: {total_saved:,}\n"
        f"Classes: {len(labels)}\n"
    )

    with open(
        os.path.join(
            REPORT_DIR, "ciciot2023_cleaning_summary.txt"
        ),
        "w",
        encoding="utf-8"
    ) as f:
        f.write(summary)

    print("\n" + summary)
    print("Cleaning completed.")

if __name__ == "__main__":
    main()
