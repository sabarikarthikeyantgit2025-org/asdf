import pandas as pd
from pathlib import Path

folder = Path("data/raw/unsw_nb15")

print("=" * 70)
print("NEUROSHIELD UNSW-NB15 DATASET INSPECTION")
print("=" * 70)

for file in sorted(folder.glob("*.parquet")):
    print("\nFile:", file.name)

    df = pd.read_parquet(file)

    print("Rows:", f"{len(df):,}")
    print("Columns:", len(df.columns))

    print("\nColumn names and data types:")
    for col, dtype in df.dtypes.items():
        print(f"  {col}: {dtype}")

    print("\nMissing values:", f"{df.isna().sum().sum():,}")

    for target in ["label", "attack_cat"]:
        if target in df.columns:
            print(f"\n{target} distribution:")
            print(df[target].value_counts(dropna=False).to_string())

    print("\nCategorical columns:")
    print(df.select_dtypes(include=["object", "category", "string"]).columns.tolist())

    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))

    del df

print("\nInspection completed.")
