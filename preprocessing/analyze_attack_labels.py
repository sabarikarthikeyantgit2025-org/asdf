from pathlib import Path
from collections import Counter
import json
import pyarrow.parquet as pq

ROOT = Path("data/processed")

DATASETS = {
    "CICIDS2017": {
        "folder": ROOT / "cicids2017",
        "targets": ["Label"]
    },
    "CICIDS2018": {
        "folder": ROOT / "cicids2018",
        "targets": ["Label"]
    },
    "CICIoT2023": {
        "folder": ROOT / "ciciot2023",
        "targets": ["label"]
    },
    "UNSW-NB15": {
        "folder": ROOT / "unsw_nb15",
        "targets": ["label", "attack_cat"]
    }
}

report = {}

print("=" * 70)
print("NEUROSHIELD ATTACK-LABEL COMPATIBILITY ANALYSIS")
print("=" * 70)

for dataset, config in DATASETS.items():
    print(f"\n{dataset}")
    print("-" * 70)

    files = sorted(config["folder"].glob("*.parquet"))

    if not files:
        print("ERROR: No Parquet files found.")
        continue

    counters = {target: Counter() for target in config["targets"]}
    total_rows = 0
    errors = []

    for file in files:
        try:
            parquet_file = pq.ParquetFile(file)
            available = parquet_file.schema.names

            selected = [
                target for target in config["targets"]
                if target in available
            ]

            if not selected:
                errors.append(f"{file.name}: target column not found")
                continue

            for batch in parquet_file.iter_batches(
                batch_size=100000,
                columns=selected
            ):
                table = batch.to_pydict()

                for target in selected:
                    values = table[target]
                    counters[target].update(
                        str(value) for value in values
                        if value is not None
                    )

                if selected:
                    total_rows += batch.num_rows

        except Exception as exc:
            errors.append(f"{file.name}: {exc}")

    dataset_result = {
        "files": len(files),
        "rows_scanned": total_rows,
        "targets": {},
        "errors": errors
    }

    for target, counts in counters.items():
        dataset_result["targets"][target] = dict(
            sorted(counts.items(), key=lambda item: item[0])
        )

        print(f"\nTarget column: {target}")
        print(f"Number of classes: {len(counts)}")

        for label, count in sorted(counts.items()):
            print(f"  {label}: {count:,}")

    print(f"\nRows scanned: {total_rows:,}")

    if errors:
        print("Errors:")
        for error in errors:
            print(" ", error)

    report[dataset] = dataset_result

output = ROOT / "attack_label_compatibility_report.json"
output.parent.mkdir(parents=True, exist_ok=True)

with output.open("w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 70)
print("ANALYSIS COMPLETED")
print("Report saved:", output)
print("No datasets modified.")
print("=" * 70)
