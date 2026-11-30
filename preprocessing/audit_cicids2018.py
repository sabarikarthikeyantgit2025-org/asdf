import pandas as pd
from pathlib import Path
from collections import Counter

folder = Path("data/raw/cicids2018")
chunk_size = 200000

print("=" * 70)
print("CICIDS2018 LABEL AUDIT")
print("=" * 70)

overall = Counter()
total_rows = 0
total_repeated_headers = 0
total_missing_labels = 0

for file in sorted(folder.glob("*.csv")):
    print(f"\nProcessing: {file.name}")

    labels = Counter()
    rows = 0
    repeated_headers = 0
    missing_labels = 0

    try:
        for chunk in pd.read_csv(
            file,
            usecols=["Label"],
            dtype="string",
            chunksize=chunk_size
        ):
            values = chunk["Label"].str.strip()

            rows += len(values)
            repeated_headers += int((values == "Label").sum())
            missing_labels += int(values.isna().sum())

            valid = values.dropna()
            valid = valid[valid != "Label"]
            labels.update(valid.value_counts().to_dict())

        print("Rows:", f"{rows:,}")
        print("Repeated header rows:", f"{repeated_headers:,}")
        print("Missing labels:", f"{missing_labels:,}")
        print("Classes:", len(labels))
        print("Label distribution:")

        for label, count in sorted(labels.items()):
            print(f"  {label}: {count:,}")

        overall.update(labels)
        total_rows += rows
        total_repeated_headers += repeated_headers
        total_missing_labels += missing_labels

    except Exception as e:
        print("ERROR:", str(e))

print("\n" + "=" * 70)
print("OVERALL AUDIT")
print("=" * 70)
print("Total rows:", f"{total_rows:,}")
print("Total repeated headers:", f"{total_repeated_headers:,}")
print("Total missing labels:", f"{total_missing_labels:,}")
print("Total classes:", len(overall))

for label, count in sorted(overall.items()):
    print(f"  {label}: {count:,}")

print("\nAudit completed.")
