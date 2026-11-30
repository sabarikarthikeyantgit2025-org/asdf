import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from collections import Counter
import json
import gc

RAW = Path("data/raw/cicids2018")
OUT = Path("data/processed/cicids2018")
CHUNK_SIZE = 10000

OUT.mkdir(parents=True, exist_ok=True)

summary = {
    "dataset": "CICIDS2018",
    "files_processed": 0,
    "original_rows": 0,
    "cleaned_rows": 0,
    "repeated_headers_removed": 0,
    "invalid_labels": 0,
    "missing_values": 0,
    "infinite_values_replaced": 0,
    "classes": {},
    "files": []
}

overall_labels = Counter()

print("=" * 65)
print("NEUROSHIELD CICIDS2018 CLEANING - CORRECTED VERSION")
print("=" * 65)

files = sorted(RAW.glob("*.csv"))

for file_index, file in enumerate(files, 1):
    print(f"\n[{file_index}/{len(files)}] Processing: {file.name}")

    output_file = OUT / (file.stem + ".parquet")

    # Remove incomplete output from an earlier failed attempt.
    if output_file.exists():
        output_file.unlink()

    writer = None

    file_rows = 0
    file_cleaned = 0
    file_headers = 0
    file_invalid = 0
    file_missing = 0
    file_infinite = 0
    file_labels = Counter()

    try:
        # Inspect the first 10,000 rows to establish stable column types.
        sample = pd.read_csv(
            file,
            nrows=CHUNK_SIZE,
            low_memory=False,
            dtype="string"
        )

        sample.columns = [str(c).strip() for c in sample.columns]

        if "Label" not in sample.columns:
            raise ValueError("Label column missing")

        numeric_columns = []

        for col in sample.columns:
            if col == "Label":
                continue

            original = sample[col]
            converted = pd.to_numeric(original, errors="coerce")

            non_null = int(original.notna().sum())

            if non_null > 0:
                numeric_ratio = converted.notna().sum() / non_null

                if numeric_ratio >= 0.95:
                    numeric_columns.append(col)

        all_columns = list(sample.columns)

        print("Total columns:", len(all_columns))
        print("Numeric columns:", len(numeric_columns))
        print("Categorical columns:", len(all_columns) - len(numeric_columns) - 1)

        del sample
        gc.collect()

        reader = pd.read_csv(
            file,
            chunksize=CHUNK_SIZE,
            low_memory=False,
            dtype="string"
        )

        for chunk_number, chunk in enumerate(reader, 1):

            chunk.columns = [str(c).strip() for c in chunk.columns]

            original_count = len(chunk)
            file_rows += original_count

            labels = chunk["Label"].str.strip()

            # Remove repeated CSV header rows.
            header_mask = labels.str.lower().eq("label").fillna(False)
            file_headers += int(header_mask.sum())

            chunk = chunk.loc[~header_mask].copy()
            labels = labels.loc[~header_mask]

            # Remove rows without usable labels.
            valid_mask = labels.notna() & labels.ne("")
            file_invalid += int((~valid_mask).sum())

            chunk = chunk.loc[valid_mask].copy()
            labels = labels.loc[valid_mask]

            if chunk.empty:
                continue

            chunk["Label"] = labels.astype("string")

            # Apply identical data types in every chunk.
            for col in all_columns:
                if col == "Label":
                    continue

                if col in numeric_columns:
                    chunk[col] = pd.to_numeric(
                        chunk[col], errors="coerce"
                    ).astype("float64")
                else:
                    chunk[col] = chunk[col].astype("string")

            # Replace positive and negative infinity.
            numeric_values = chunk[numeric_columns]

            if len(numeric_columns):
                infinite_mask = np.isinf(numeric_values.to_numpy())
                file_infinite += int(infinite_mask.sum())

                chunk[numeric_columns] = numeric_values.replace(
                    [np.inf, -np.inf], np.nan
                )

            file_missing += int(chunk.isna().sum().sum())

            file_labels.update(
                chunk["Label"].value_counts().to_dict()
            )

            # All chunks now have a consistent schema.
            table = pa.Table.from_pandas(
                chunk,
                preserve_index=False
            )

            if writer is None:
                writer = pq.ParquetWriter(
                    output_file,
                    table.schema,
                    compression="snappy"
                )

            writer.write_table(table)

            file_cleaned += len(chunk)

            if chunk_number % 10 == 0:
                print(
                    f"  Chunk {chunk_number}: "
                    f"{file_cleaned:,} cleaned rows"
                )

            del chunk, table
            gc.collect()

        if writer is not None:
            writer.close()
            writer = None
        else:
            raise ValueError("No valid data rows found")

        summary["files_processed"] += 1
        summary["original_rows"] += file_rows
        summary["cleaned_rows"] += file_cleaned
        summary["repeated_headers_removed"] += file_headers
        summary["invalid_labels"] += file_invalid
        summary["missing_values"] += file_missing
        summary["infinite_values_replaced"] += file_infinite

        overall_labels.update(file_labels)

        summary["files"].append({
            "file": file.name,
            "rows": file_rows,
            "cleaned_rows": file_cleaned,
            "repeated_headers_removed": file_headers,
            "invalid_labels": file_invalid,
            "missing_values": file_missing,
            "infinite_values_replaced": file_infinite,
            "classes": dict(file_labels)
        })

        print("Original rows:", f"{file_rows:,}")
        print("Cleaned rows:", f"{file_cleaned:,}")
        print("Repeated headers removed:", file_headers)
        print("Missing values:", f"{file_missing:,}")
        print("Infinite values replaced:", f"{file_infinite:,}")
        print("Classes:", len(file_labels))
        print("SUCCESS")

    except Exception as error:
        if writer is not None:
            writer.close()

        print(f"\nERROR in {file.name}: {error}")
        raise

    finally:
        gc.collect()

summary["classes"] = dict(overall_labels)

summary_path = OUT / "cleaning_summary.json"
summary_path.write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("CICIDS2018 CLEANING SUMMARY")
print("=" * 65)
print(json.dumps(summary, indent=2))
print("\nCleaning completed successfully.")
