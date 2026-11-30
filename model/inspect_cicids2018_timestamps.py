from pathlib import Path
import pyarrow.parquet as pq

folder = Path("data/processed/cicids2018")

print("=" * 65)
print("CICIDS2018 TIMESTAMP INVESTIGATION")
print("=" * 65)

for file in sorted(folder.glob("*.parquet")):
    pf = pq.ParquetFile(file)
    columns = pf.schema.names

    print(f"\nFile: {file.name}")

    if "Timestamp" not in columns:
        print("Timestamp: NOT AVAILABLE")
        continue

    print("Timestamp: AVAILABLE")

    try:
        batch = next(
            pf.iter_batches(batch_size=10, columns=["Timestamp"])
        )
        values = batch.column(0).to_pylist()

        print("Sample values:")
        for value in values[:5]:
            print(" ", repr(value))

    except Exception as exc:
        print("Timestamp read error:", exc)

print("\nInvestigation completed. No datasets modified.")
