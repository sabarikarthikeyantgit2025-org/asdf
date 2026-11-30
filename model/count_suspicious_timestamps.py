from pathlib import Path
import pyarrow.parquet as pq
import pandas as pd

folder = Path("data/processed/cicids2018")

print("=" * 65)
print("CICIDS2018 SUSPICIOUS TIMESTAMP COUNTS")
print("=" * 65)

grand_total = 0

for filename in ["02-14-2018.parquet", "02-22-2018.parquet"]:
    pf = pq.ParquetFile(folder / filename)

    total = 0
    suspicious = 0
    invalid = 0

    for batch in pf.iter_batches(
        batch_size=100000,
        columns=["Timestamp"]
    ):
        values = batch.column(0).to_pylist()

        parsed = pd.to_datetime(
            pd.Series(values),
            format="%d/%m/%Y %H:%M:%S",
            errors="coerce"
        )

        total += len(parsed)
        invalid += int(parsed.isna().sum())
        suspicious += int((parsed.notna() & (parsed.dt.year < 2000)).sum())

    grand_total += suspicious

    print(f"\nFile: {filename}")
    print(f"Total rows: {total:,}")
    print(f"Invalid timestamps: {invalid:,}")
    print(f"Pre-2000 timestamps: {suspicious:,}")

print(f"\nTotal suspicious timestamps: {grand_total:,}")
print("\nRead-only investigation completed.")
