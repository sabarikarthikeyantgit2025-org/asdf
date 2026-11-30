from pathlib import Path
import pyarrow.parquet as pq
import pandas as pd

folder = Path("data/processed/cicids2018")
results = []

print("=" * 65)
print("NEUROSHIELD CICIDS2018 TIMESTAMP QUALITY AUDIT")
print("=" * 65)

for file in sorted(folder.glob("*.parquet")):
    pf = pq.ParquetFile(file)

    total = 0
    invalid = 0
    out_of_order = 0
    earliest = None
    latest = None
    previous = None

    print(f"\nScanning: {file.name}")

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

        valid = parsed.dropna()
        invalid += int(parsed.isna().sum())
        total += len(parsed)

        if len(valid):
            chunk_min = valid.min()
            chunk_max = valid.max()

            earliest = chunk_min if earliest is None else min(earliest, chunk_min)
            latest = chunk_max if latest is None else max(latest, chunk_max)

        if previous is not None and len(parsed) and pd.notna(parsed.iloc[0]):
            if parsed.iloc[0] < previous:
                out_of_order += 1

        valid_values = valid.tolist()

        if len(valid_values) > 1:
            out_of_order += sum(
                valid_values[i] < valid_values[i - 1]
                for i in range(1, len(valid_values))
            )

        if len(parsed) and pd.notna(parsed.iloc[-1]):
            previous = parsed.iloc[-1]

    result = {
        "file": file.name,
        "rows": total,
        "invalid_timestamps": invalid,
        "out_of_order_adjacent_pairs": out_of_order,
        "earliest": str(earliest),
        "latest": str(latest)
    }

    results.append(result)

    print("Rows:", f"{total:,}")
    print("Invalid timestamps:", f"{invalid:,}")
    print("Out-of-order adjacent pairs:", f"{out_of_order:,}")
    print("Earliest:", earliest)
    print("Latest:", latest)

output = Path("model/reports/cicids2018_timestamp_audit.txt")

with output.open("w", encoding="utf-8") as f:
    for result in results:
        for key, value in result.items():
            f.write(f"{key}: {value}\n")
        f.write("\n")

print("\nAudit report saved:", output)
print("Timestamp audit completed. No datasets modified.")
