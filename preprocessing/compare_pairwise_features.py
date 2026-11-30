import json
from pathlib import Path
from itertools import combinations

BASE = Path("data/processed")

DATASETS = {
    "CICIDS2017": "cicids2017",
    "CICIDS2018": "cicids2018",
    "CICIoT2023": "ciciot2023",
    "UNSW-NB15": "unsw_nb15"
}

inventory_path = BASE / "feature_compatibility_inventory.csv"

import csv
columns = {}

with open(inventory_path, "r", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    for row in reader:
        columns.setdefault(row["dataset"], set()).add(row["column"])

report = {}

print("=" * 65)
print("NEUROSHIELD PAIRWISE FEATURE COMPARISON")
print("=" * 65)

for first, second in combinations(DATASETS.keys(), 2):
    shared = sorted(columns[first] & columns[second])
    first_only = sorted(columns[first] - columns[second])
    second_only = sorted(columns[second] - columns[first])

    report[f"{first} vs {second}"] = {
        "shared_feature_count": len(shared),
        "shared_features": shared,
        "first_only_count": len(first_only),
        "second_only_count": len(second_only)
    }

    print(f"\n{first} vs {second}")
    print("-" * 55)
    print(f"Shared columns: {len(shared)}")

    for col in shared:
        print(f"  {col}")

    print(f"Only in {first}: {len(first_only)}")
    print(f"Only in {second}: {len(second_only)}")

output = BASE / "pairwise_feature_comparison.json"

with open(output, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("\nReport saved:", output)
print("\nComparison completed. No datasets modified.")
