import json
from pathlib import Path
import pandas as pd

ROOT = Path("data/processed")
REPORT = Path("model/reports/categorical_cardinality_audit.json")

datasets = {
    "UNSW-NB15": {
        "path": ROOT / "unsw_nb15",
        "categorical": ["proto", "service", "state"],
        "targets": ["label", "attack_cat"],
    },
    "CICIDS2018": {
        "path": ROOT / "cicids2018",
        "categorical_candidates": ["Protocol", "Src Port", "Dst Port"],
        "targets": ["Label"],
    },
}

report = {}

for name, cfg in datasets.items():
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    result = {}

    files = sorted(cfg["path"].glob("*.parquet"))

    if name == "UNSW-NB15":
        columns = cfg["categorical"]

        for col in columns:
            values = set()

            for f in files:
                df = pd.read_parquet(f, columns=[col])
                values.update(
                    str(x).strip()
                    for x in df[col].dropna().unique()
                )

            vals = sorted(values)

            result[col] = {
                "unique_count": len(vals),
                "values": vals,
            }

            print(f"\n{col}")
            print(f"Unique values: {len(vals)}")
            print("Values:", vals)

    else:
        columns = cfg["categorical_candidates"]

        for col in columns:
            values = set()
            numeric_stats = []

            for f in files:
                try:
                    df = pd.read_parquet(f, columns=[col])

                    non_null = df[col].dropna()

                    values.update(
                        str(x).strip()
                        for x in non_null.unique()
                    )

                    numeric_stats.append({
                        "file": f.name,
                        "dtype": str(df[col].dtype),
                        "min": float(non_null.min()) if len(non_null) else None,
                        "max": float(non_null.max()) if len(non_null) else None,
                    })

                except Exception as e:
                    print(f"  Could not inspect {col} in {f.name}: {e}")

            vals = sorted(values)

            result[col] = {
                "unique_count": len(vals),
                "sample_values": vals[:100],
                "numeric_stats": numeric_stats,
            }

            print(f"\n{col}")
            print(f"Unique values: {len(vals)}")
            print("Sample values:", vals[:30])

    report[name] = result

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 70)
print("AUDIT COMPLETE")
print("=" * 70)
print(f"Report: {REPORT}")
print("No datasets were modified.")
print("No training was performed.")
