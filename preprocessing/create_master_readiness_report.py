import json
import csv
from pathlib import Path
import pyarrow.parquet as pq

BASE = Path("data/processed")

DATASETS = {
    "CICIDS2017": "cicids2017",
    "CICIDS2018": "cicids2018",
    "CICIoT2023": "ciciot2023",
    "UNSW-NB15": "unsw_nb15"
}

VALIDATION_FILES = {
    "CICIDS2017": "cicids2017/validation_summary.json",
    "CICIDS2018": "cicids2018/validation_summary.json",
    "CICIoT2023": "ciciot2023_validation_summary.txt",
    "UNSW-NB15": "unsw_nb15/validation_summary.json"
}

TARGET_CANDIDATES = ["Label", "label", "attack_cat"]

report = {
    "project": "NeuroShield",
    "report": "Master Dataset Readiness Report",
    "datasets": {},
    "overall": {}
}

inventory = []

print("=" * 65)
print("NEUROSHIELD MASTER DATASET READINESS REPORT")
print("=" * 65)

for dataset, folder_name in DATASETS.items():
    folder = BASE / folder_name
    files = sorted(folder.glob("*.parquet"))

    print(f"\nInspecting {dataset}...")
    print(f"Parquet files found: {len(files)}")

    total_rows = 0
    schema_variants = {}
    all_columns = set()
    file_errors = []

    for file in files:
        try:
            parquet = pq.ParquetFile(file)
            metadata = parquet.metadata
            schema = parquet.schema_arrow

            rows = metadata.num_rows
            columns = schema.names
            total_rows += rows
            all_columns.update(columns)

            signature = tuple(
                (field.name, str(field.type))
                for field in schema
            )
            schema_variants[signature] = schema_variants.get(signature, 0) + 1

            for field in schema:
                inventory.append({
                    "dataset": dataset,
                    "file": file.name,
                    "rows": rows,
                    "column": field.name,
                    "data_type": str(field.type)
                })

        except Exception as e:
            file_errors.append({
                "file": file.name,
                "error": str(e)
            })

    validation_path = BASE / VALIDATION_FILES[dataset]
    validation_exists = validation_path.exists()

    targets = [
        col for col in TARGET_CANDIDATES
        if col in all_columns
    ]

    dataset_info = {
        "folder": str(folder),
        "parquet_files": len(files),
        "total_rows": total_rows,
        "unique_columns": len(all_columns),
        "schema_variants": len(schema_variants),
        "target_columns_found": targets,
        "validation_report_exists": validation_exists,
        "inspection_errors": file_errors
    }

    report["datasets"][dataset] = dataset_info

    print(f"Total rows: {total_rows:,}")
    print(f"Unique columns: {len(all_columns)}")
    print(f"Schema variants: {len(schema_variants)}")
    print(f"Target columns: {targets}")
    print(f"Inspection errors: {len(file_errors)}")

    if schema_variants:
        print("Schema column counts:")
        for signature, count in schema_variants.items():
            print(f"  {len(signature)} columns: {count} file(s)")

    print(
        "Validation report:",
        "FOUND" if validation_exists else "NOT FOUND"
    )

report["overall"] = {
    "datasets_inspected": len(DATASETS),
    "total_parquet_files": sum(
        x["parquet_files"] for x in report["datasets"].values()
    ),
    "total_rows": sum(
        x["total_rows"] for x in report["datasets"].values()
    ),
    "total_inspection_errors": sum(
        len(x["inspection_errors"])
        for x in report["datasets"].values()
    )
}

json_path = BASE / "master_readiness_report.json"
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

csv_path = BASE / "dataset_schema_inventory.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "dataset", "file", "rows", "column", "data_type"
        ]
    )
    writer.writeheader()
    writer.writerows(inventory)

txt_path = BASE / "master_readiness_report.txt"
with open(txt_path, "w", encoding="utf-8") as f:
    f.write("NEUROSHIELD MASTER DATASET READINESS REPORT\n")
    f.write("=" * 55 + "\n\n")

    for name, info in report["datasets"].items():
        f.write(f"DATASET: {name}\n")
        f.write(f"Files: {info['parquet_files']}\n")
        f.write(f"Rows: {info['total_rows']:,}\n")
        f.write(f"Unique columns: {info['unique_columns']}\n")
        f.write(f"Schema variants: {info['schema_variants']}\n")
        f.write(
            f"Target columns: {', '.join(info['target_columns_found'])}\n"
        )
        f.write(
            f"Validation report exists: "
            f"{info['validation_report_exists']}\n"
        )
        f.write(f"Inspection errors: {len(info['inspection_errors'])}\n\n")

    f.write("OVERALL\n")
    f.write(json.dumps(report["overall"], indent=4))

print("\n" + "=" * 65)
print("MASTER REPORT CREATED")
print("=" * 65)
print(f"JSON: {json_path}")
print(f"CSV:  {csv_path}")
print(f"TXT:  {txt_path}")
print("\nOverall:")
print(json.dumps(report["overall"], indent=4))
print("\nMetadata inspection completed.")
