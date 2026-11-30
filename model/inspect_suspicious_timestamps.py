from pathlib import Path
import pyarrow.parquet as pq
import pandas as pd

folder = Path("data/processed/cicids2018")

for filename in ["02-14-2018.parquet", "02-22-2018.parquet"]:
    file = folder / filename
    pf = pq.ParquetFile(file)

    print("\nFILE:", filename)
    found = 0

    for batch in pf.iter_batches(batch_size=100000, columns=["Timestamp"]):
        values = batch.column(0).to_pylist()

        parsed = pd.to_datetime(
            pd.Series(values),
            format="%d/%m/%Y %H:%M:%S",
            errors="coerce"
        )

        mask = parsed.dt.year < 2000

        for index in mask[mask].index:
            print("Original:", repr(values[index]), "| Parsed:", parsed[index])
            found += 1

            if found >= 10:
                break

        if found >= 10:
            break

    print("Suspicious examples:", found)

print("\nInvestigation completed. No datasets modified.")
