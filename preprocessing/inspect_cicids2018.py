import pandas as pd
from pathlib import Path

folder = Path("data/raw/cicids2018")

print("=" * 70)
print("NEUROSHIELD CICIDS2018 DATASET INSPECTION")
print("=" * 70)

for file in sorted(folder.glob("*.csv")):
    print(f"\nFile: {file.name}")

    try:
        df = pd.read_csv(file, nrows=5, low_memory=False)
        columns = [str(c).strip() for c in df.columns]

        print("Columns:", len(columns))
        print("Label column:", [c for c in columns if c.lower() == "label"])

        print("First 10 columns:", columns[:10])
        print("Last 10 columns:", columns[-10:])

        if "Label" in df.columns:
            print("Sample labels:", df["Label"].astype(str).unique()[:10])
        elif "label" in df.columns:
            print("Sample labels:", df["label"].astype(str).unique()[:10])
        else:
            print("WARNING: Label column not found")

    except Exception as e:
        print("ERROR:", str(e))

print("\nInspection completed.")
