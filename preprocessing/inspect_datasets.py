
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

# Read only a small sample to protect 8 GB RAM.
CSV_SAMPLE_ROWS = 5
MAX_COLUMNS_DISPLAY = 100


def inspect_csv(file_path):
    print(f"\nFile: {file_path.name}")

    try:
        # Read only five rows, not the complete dataset.
        df = pd.read_csv(
            file_path,
            nrows=CSV_SAMPLE_ROWS,
            low_memory=True
        )

        print("Format: CSV")
        print("Columns:", len(df.columns))
        print("Column names:")

        for column in df.columns[:MAX_COLUMNS_DISPLAY]:
            print(f"  - {column}")

        if len(df.columns) > MAX_COLUMNS_DISPLAY:
            print("  ... additional columns omitted")

        print("\nData types:")
        print(df.dtypes.to_string())

        print("\nSample:")
        print(df.head(2).to_string(index=False))

    except Exception as error:
        print(f"Could not inspect CSV: {error}")


def inspect_parquet(file_path):
    print(f"\nFile: {file_path.name}")

    try:
        parquet_file = pq.ParquetFile(file_path)

        print("Format: Parquet")
        print("Rows:", parquet_file.metadata.num_rows)
        print("Columns:", parquet_file.metadata.num_columns)
        print("Schema:")

        for field in parquet_file.schema_arrow:
            print(f"  - {field.name}: {field.type}")

        # Read only a small batch.
        batch = next(
            parquet_file.iter_batches(batch_size=2),
            None
        )

        if batch is not None:
            print("\nSample:")
            print(batch.to_pandas().to_string(index=False))

    except Exception as error:
        print(f"Could not inspect Parquet: {error}")


def main():
    print("=" * 70)
    print("NEUROSHIELD DATASET INSPECTION")
    print("=" * 70)

    for dataset_dir in sorted(RAW_DIR.iterdir()):
        if not dataset_dir.is_dir():
            continue

        print(f"\n\n{'=' * 70}")
        print(f"DATASET: {dataset_dir.name}")
        print("=" * 70)

        files = [
            f for f in dataset_dir.rglob("*")
            if f.is_file()
            and f.suffix.lower() in {".csv", ".parquet"}
        ]

        print("Supported files found:", len(files))

        for file_path in sorted(files):
            if file_path.suffix.lower() == ".csv":
                inspect_csv(file_path)
            elif file_path.suffix.lower() == ".parquet":
                inspect_parquet(file_path)


if __name__ == "__main__":
    main()
