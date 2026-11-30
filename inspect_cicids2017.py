import pandas as pd
from pathlib import Path

folder = Path("data/raw/cicids2017")

for file in sorted(folder.glob("*.csv")):
    print("\n" + "=" * 70)
    print("FILE:", file.name)

    try:
        df = pd.read_csv(file, nrows=5, low_memory=False)

        print("Columns:", len(df.columns))
        print("Column names:", df.columns.tolist())

        label_col = next(
            (c for c in df.columns if c.strip().lower() == "label"),
            None
        )

        if label_col:
            print("Sample labels:")
            print(df[label_col].value_counts(dropna=False).to_string())
        else:
            print("WARNING: Label column not found")

    except Exception as e:
        print("ERROR:", e)
