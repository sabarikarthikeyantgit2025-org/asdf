import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from collections import Counter
import json

RAW_DIR = Path("data/raw/cicids2017")
OUT_DIR = Path("data/processed/cicids2017")
CHUNK_SIZE = 10000

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(RAW_DIR.glob("*.csv"))

    if len(files) != 8:
        raise RuntimeError(f"Expected 8 CSV files, found {len(files)}")

    if list(OUT_DIR.glob("*.parquet")):
        raise RuntimeError("Parquet files already exist. Check output folder.")

    total_rows = 0
    total_written = 0
    total_invalid = 0
    total_missing = 0
    total_infinite = 0
    total_duplicates = 0
    all_labels = Counter()
    reports = []

    print("NEUROSHIELD CICIDS2017 CLEANING")
    print("=" * 55)

    for number, file in enumerate(files, 1):
        print(f"\n[{number}/8] Processing: {file.name}")

        output_file = OUT_DIR / (file.stem + ".parquet")
        writer = None

        file_rows = 0
        file_written = 0
        file_invalid = 0
        file_missing = 0
        file_infinite = 0
        file_duplicates = 0
        file_labels = Counter()

        try:
            reader = pd.read_csv(
                file,
                chunksize=CHUNK_SIZE,
                low_memory=False
            )

            for chunk_number, chunk in enumerate(reader, 1):
                file_rows += len(chunk)

                chunk.columns = [str(c).strip() for c in chunk.columns]

                if len(set(chunk.columns)) != len(chunk.columns):
                    raise ValueError("Duplicate column names found")

                label_col = next(
                    (c for c in chunk.columns if c.lower() == "label"),
                    None
                )

                if label_col is None:
                    raise ValueError("Label column not found")

                chunk[label_col] = chunk[label_col].astype("string").str.strip()

                invalid = (
                    chunk[label_col].isna()
                    | chunk[label_col].eq("")
                    | chunk[label_col].str.lower().eq("label")
                )

                invalid_count = int(invalid.sum())
                file_invalid += invalid_count
                total_invalid += invalid_count

                chunk = chunk.loc[~invalid].copy()

                if chunk.empty:
                    continue

                chunk[label_col] = chunk[label_col].astype(str)

                feature_cols = [
                    c for c in chunk.columns if c != label_col
                ]

                for col in feature_cols:
                    chunk[col] = pd.to_numeric(
                        chunk[col], errors="coerce"
                    ).astype("float64")

                numeric = chunk[feature_cols].to_numpy(copy=False)
                infinite_count = int(np.isinf(numeric).sum())

                file_infinite += infinite_count
                total_infinite += infinite_count

                chunk[feature_cols] = chunk[feature_cols].replace(
                    [np.inf, -np.inf], np.nan
                )

                missing_count = int(
                    chunk[feature_cols].isna().sum().sum()
                )

                file_missing += missing_count
                total_missing += missing_count

                duplicate_count = int(chunk.duplicated().sum())
                file_duplicates += duplicate_count
                total_duplicates += duplicate_count

                counts = chunk[label_col].value_counts().to_dict()
                file_labels.update(counts)
                all_labels.update(counts)

                # Fixed schema: all features float64, label string.
                schema = pa.schema(
                    [
                        *[
                            pa.field(col, pa.float64())
                            for col in feature_cols
                        ],
                        pa.field(label_col, pa.string())
                    ]
                )

                table = pa.Table.from_pandas(
                    chunk,
                    schema=schema,
                    preserve_index=False,
                    safe=False
                )

                if writer is None:
                    writer = pq.ParquetWriter(
                        output_file,
                        schema,
                        compression="snappy"
                    )

                writer.write_table(table)

                file_written += len(chunk)
                total_written += len(chunk)

                print(
                    f"  Chunk {chunk_number}: "
                    f"{len(chunk):,} rows processed"
                )

        finally:
            if writer is not None:
                writer.close()

        total_rows += file_rows

        reports.append({
            "file": file.name,
            "original_rows": file_rows,
            "cleaned_rows": file_written,
            "invalid_label_rows": file_invalid,
            "missing_feature_values": file_missing,
            "infinite_values": file_infinite,
            "duplicate_rows_reported": file_duplicates,
            "classes": len(file_labels)
        })

        print(f"  Original rows: {file_rows:,}")
        print(f"  Cleaned rows: {file_written:,}")
        print(f"  Invalid labels: {file_invalid:,}")
        print(f"  Missing values: {file_missing:,}")
        print(f"  Infinite values: {file_infinite:,}")
        print(f"  Duplicates reported: {file_duplicates:,}")

    summary = {
        "dataset": "CICIDS2017",
        "files_processed": len(files),
        "original_rows": total_rows,
        "cleaned_rows": total_written,
        "invalid_label_rows": total_invalid,
        "missing_feature_values": total_missing,
        "infinite_values_replaced_with_missing": total_infinite,
        "duplicate_rows_reported_not_removed": total_duplicates,
        "number_of_classes": len(all_labels),
        "label_distribution": dict(sorted(all_labels.items())),
        "file_reports": reports
    }

    with open(OUT_DIR / "cleaning_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    pd.DataFrame([
        {"label": label, "count": count}
        for label, count in sorted(all_labels.items())
    ]).to_csv(OUT_DIR / "cleaning_labels.csv", index=False)

    print("\n" + "=" * 55)
    print("CICIDS2017 CLEANING SUMMARY")
    print("=" * 55)
    print(f"Files processed: {len(files)}")
    print(f"Original rows: {total_rows:,}")
    print(f"Cleaned rows: {total_written:,}")
    print(f"Invalid labels: {total_invalid:,}")
    print(f"Missing values: {total_missing:,}")
    print(f"Infinite values: {total_infinite:,}")
    print(f"Duplicate rows reported: {total_duplicates:,}")
    print(f"Classes found: {len(all_labels)}")
    print(f"Output folder: {OUT_DIR}")
    print("Cleaning completed successfully.")

if __name__ == "__main__":
    main()
