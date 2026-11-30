import csv
from pathlib import Path
from collections import defaultdict

source = Path("data/processed/feature_compatibility_inventory.csv")
output = Path("data/processed/feature_names_by_dataset.txt")

groups = defaultdict(list)

with open(source, "r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        groups[row["dataset"]].append(row)

with open(output, "w", encoding="utf-8") as f:
    f.write("NEUROSHIELD - COMPLETE FEATURE NAME INVENTORY\n")
    f.write("=" * 65 + "\n")

    for dataset, rows in groups.items():
        f.write(f"\n\nDATASET: {dataset}\n")
        f.write("-" * 65 + "\n")

        for row in sorted(rows, key=lambda x: x["column"].lower()):
            marker = " [TARGET]" if row["is_target"] == "True" else ""
            f.write(
                f"{row['column']}{marker} | {row['column_type']}\n"
            )

        f.write(f"\nTotal columns: {len(rows)}\n")

print("Feature inventory created successfully.")
print(f"Output: {output}")
