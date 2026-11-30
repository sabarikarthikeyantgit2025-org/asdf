from pathlib import Path
import pyarrow.parquet as pq
import pyarrow as pa
import json

folders = {
    "CICIDS2017": Path("data/processed/cicids2017"),
    "CICIDS2018": Path("data/processed/cicids2018"),
    "CICIoT2023": Path("data/processed/ciciot2023"),
    "UNSW-NB15": Path("data/processed/unsw_nb15")
}

targets = {
    "CICIDS2017": ["Label"],
    "CICIDS2018": ["Label"],
    "CICIoT2023": ["label"],
    "UNSW-NB15": ["label", "attack_cat"]
}

identifier_keywords = [
    "flow id", "src ip", "dst ip", "srcip", "dstip",
    "mac", "address", "source id", "destination id"
]

timestamp_keywords = ["timestamp", "time"]

def classify_column(name, dtype, dataset):
    lower = name.lower()

    if name in targets[dataset]:
        return "TARGET"

    if any(k in lower for k in timestamp_keywords):
        return "TIMESTAMP"

    if any(k in lower for k in identifier_keywords):
        return "IDENTIFIER"

    if pa.types.is_floating(dtype) or pa.types.is_integer(dtype):
        return "NUMERIC"

    if (
        pa.types.is_string(dtype)
        or pa.types.is_large_string(dtype)
        or pa.types.is_dictionary(dtype)
        or pa.types.is_boolean(dtype)
    ):
        return "CATEGORICAL"

    return "OTHER"

print("=" * 70)
print("NEUROSHIELD CNN FEATURE REPRESENTATION AUDIT")
print("=" * 70)

report = {}

for dataset, folder in folders.items():
    files = sorted(folder.glob("*.parquet"))

    print(f"\n{'=' * 70}")
    print("DATASET:", dataset)
    print("Parquet files:", len(files))

    column_types = {}
    schema_variants = {}

    for file in files:
        schema = pq.read_schema(file)

        schema_key = tuple(
            (field.name, str(field.type))
            for field in schema
        )

        schema_variants[schema_key] = (
            schema_variants.get(schema_key, 0) + 1
        )

        for field in schema:
            column_types.setdefault(field.name, set()).add(str(field.type))

    categories = {
        "NUMERIC": [],
        "CATEGORICAL": [],
        "TARGET": [],
        "TIMESTAMP": [],
        "IDENTIFIER": [],
        "OTHER": []
    }

    for name in sorted(column_types):
        types = sorted(column_types[name])
        classifications = set()

        for dtype in types:
            classifications.add(
                classify_column(name, pa.type_for_alias(dtype), dataset)
            )

        category = (
            classifications.pop()
            if len(classifications) == 1
            else "TYPE_VARIANT"
        )

        if category == "TYPE_VARIANT":
            categories.setdefault("TYPE_VARIANT", []).append({
                "name": name,
                "types": types
            })
        else:
            categories[category].append({
                "name": name,
                "types": types
            })

    print("Unique columns:", len(column_types))
    print("Schema variants:", len(schema_variants))

    for category, columns in categories.items():
        print(f"\n{category}: {len(columns)}")

        for item in columns:
            if isinstance(item, dict):
                print("  ", item["name"], "|", ", ".join(item["types"]))

    report[dataset] = {
        "files": len(files),
        "unique_columns": len(column_types),
        "schema_variants": len(schema_variants),
        "categories": categories
    }

output = Path("model/reports/cnn_feature_representation_audit.json")
output.parent.mkdir(parents=True, exist_ok=True)

with output.open("w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 70)
print("AUDIT COMPLETED")
print("Report saved:", output)
print("No datasets modified.")
print("No model training performed.")
