import json
import csv
from pathlib import Path
from collections import defaultdict
import pyarrow.parquet as pq
import pyarrow.types as pat

BASE = Path("data/processed")

DATASETS = {
    "CICIDS2017": "cicids2017",
    "CICIDS2018": "cicids2018",
    "CICIoT2023": "ciciot2023",
    "UNSW-NB15": "unsw_nb15"
}

TARGETS = {"label", "attack_cat"}
TARGETS_CASE_INSENSITIVE = {x.lower() for x in TARGETS}

results = {}
dataset_columns = {}
inventory = []

print("=" * 65)
print("NEUROSHIELD FEATURE COMPATIBILITY ANALYSIS")
print("=" * 65)

for name, folder_name in DATASETS.items():
    folder = BASE / folder_name
    files = sorted(folder.glob("*.parquet"))

    print(f"\nAnalyzing {name}...")
    print(f"Files: {len(files)}")

    if not files:
        raise FileNotFoundError(f"No Parquet files found: {folder}")

    column_sets = []
    type_map = defaultdict(set)

    for file in files:
        parquet = pq.ParquetFile(file)
        schema = parquet.schema_arrow
        columns = set(schema.names)
        column_sets.append(columns)

        for field in schema:
            if pat.is_integer(field.type) or pat.is_floating(field.type):
                category = "numeric"
            elif pat.is_boolean(field.type):
                category = "boolean"
            elif pat.is_string(field.type) or pat.is_large_string(field.type):
                category = "categorical"
            else:
                category = "other"

            type_map[field.name].add(
                f"{category} ({field.type})"
            )

    union_columns = set.union(*column_sets)
    common_columns = set.intersection(*column_sets)

    dataset_columns[name] = common_columns

    targets = sorted(
        c for c in union_columns
        if c.lower() in TARGETS_CASE_INSENSITIVE
    )

    features = sorted(union_columns - set(targets))

    results[name] = {
        "files": len(files),
        "total_unique_columns": len(union_columns),
        "columns_present_in_every_file": len(common_columns),
        "dataset_specific_columns": sorted(
            union_columns - common_columns
        ),
        "target_columns": targets,
        "feature_count": len(features),
        "numeric_columns": sorted(
            c for c in union_columns
            if any(x.startswith("numeric") for x in type_map[c])
        ),
        "categorical_columns": sorted(
            c for c in union_columns
            if any(x.startswith("categorical") for x in type_map[c])
        ),
        "other_columns": sorted(
            c for c in union_columns
            if any(x.startswith("other") or x.startswith("boolean")
                   for x in type_map[c])
        )
    }

    for column in sorted(union_columns):
        inventory.append({
            "dataset": name,
            "column": column,
            "column_type": "; ".join(sorted(type_map[column])),
            "present_in_every_file": column in common_columns,
            "is_target": column in targets
        })

    print(f"Unique columns: {len(union_columns)}")
    print(f"Columns in every file: {len(common_columns)}")
    print(f"Feature columns: {len(features)}")
    print(f"Target columns: {targets}")

# Compare columns guaranteed to exist in every file of each dataset.
all_dataset_names = list(dataset_columns)
global_common = set.intersection(
    *(dataset_columns[name] for name in all_dataset_names)
)

all_columns = set.union(
    *(dataset_columns[name] for name in all_dataset_names)
)

global_common_features = sorted(
    c for c in global_common
    if c.lower() not in TARGETS_CASE_INSENSITIVE
)

dataset_specific = {
    name: sorted(dataset_columns[name] - global_common)
    for name in all_dataset_names
}

report = {
    "project": "NeuroShield",
    "analysis": "Feature and Label Compatibility",
    "datasets": results,
    "cross_dataset": {
        "common_columns_in_every_dataset": sorted(global_common),
        "common_feature_columns": global_common_features,
        "common_column_count": len(global_common),
        "common_feature_count": len(global_common_features),
        "dataset_specific_columns": dataset_specific
    }
}

json_path = BASE / "feature_compatibility_report.json"
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

csv_path = BASE / "feature_compatibility_inventory.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "dataset",
            "column",
            "column_type",
            "present_in_every_file",
            "is_target"
        ]
    )
    writer.writeheader()
    writer.writerows(inventory)

txt_path = BASE / "feature_compatibility_report.txt"
with open(txt_path, "w", encoding="utf-8") as f:
    f.write("NEUROSHIELD FEATURE COMPATIBILITY REPORT\n")
    f.write("=" * 55 + "\n\n")

    for name, info in results.items():
        f.write(f"DATASET: {name}\n")
        f.write(f"Files: {info['files']}\n")
        f.write(f"Unique columns: {info['total_unique_columns']}\n")
        f.write(
            f"Columns in every file: "
            f"{info['columns_present_in_every_file']}\n"
        )
        f.write(f"Feature count: {info['feature_count']}\n")
        f.write(f"Targets: {info['target_columns']}\n")
        f.write(f"Numeric columns: {len(info['numeric_columns'])}\n")
        f.write(
            f"Categorical columns: "
            f"{len(info['categorical_columns'])}\n\n"
        )

    f.write("CROSS-DATASET COMPATIBILITY\n")
    f.write("-" * 40 + "\n")
    f.write(
        f"Common columns: {len(global_common)}\n"
    )
    f.write(
        f"Common feature columns: {len(global_common_features)}\n\n"
    )

    f.write("COMMON FEATURES:\n")
    for column in global_common_features:
        f.write(f"  {column}\n")

    f.write("\nDATASET-SPECIFIC COLUMNS:\n")
    for name, columns in dataset_specific.items():
        f.write(f"\n{name}:\n")
        for column in columns:
            f.write(f"  {column}\n")

print("\n" + "=" * 65)
print("FEATURE COMPATIBILITY ANALYSIS COMPLETED")
print("=" * 65)
print(f"Common columns across all datasets: {len(global_common)}")
print(f"Common feature columns: {len(global_common_features)}")
print(f"\nJSON: {json_path}")
print(f"CSV:  {csv_path}")
print(f"TXT:  {txt_path}")
print("\nNo dataset files were modified.")
