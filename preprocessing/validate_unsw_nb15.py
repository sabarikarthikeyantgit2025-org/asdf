import json
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("data/processed/unsw_nb15")
SUMMARY_FILE = BASE / "cleaning_summary.json"

FILES = [
    "UNSW_NB15_training-set.parquet",
    "UNSW_NB15_testing-set.parquet"
]

EXPECTED_ROWS = {
    "UNSW_NB15_training-set.parquet": 175341,
    "UNSW_NB15_testing-set.parquet": 82332
}

CATEGORICAL_COLUMNS = ["proto", "service", "state", "attack_cat"]

print("=" * 65)
print("NEUROSHIELD UNSW-NB15 VALIDATION")
print("=" * 65)

errors = []
total_rows = 0

if not SUMMARY_FILE.exists():
    raise FileNotFoundError(f"Missing summary: {SUMMARY_FILE}")

with open(SUMMARY_FILE, "r", encoding="utf-8") as f:
    summary = json.load(f)

for filename in FILES:
    print(f"\nChecking: {filename}")
    path = BASE / filename

    if not path.exists():
        errors.append(f"Missing file: {filename}")
        print("FAIL: File not found")
        continue

    try:
        df = pd.read_parquet(path)
        print(f"  Rows: {len(df):,}")
        print(f"  Columns: {len(df.columns)}")

        if len(df) != EXPECTED_ROWS[filename]:
            errors.append(f"{filename}: row count mismatch")
        else:
            print("  PASS: Row count")

        if len(df.columns) != 36:
            errors.append(f"{filename}: expected 36 columns")
        else:
            print("  PASS: Column count")

        if "label" not in df.columns or "attack_cat" not in df.columns:
            errors.append(f"{filename}: missing target columns")
        else:
            if not df["label"].isin([0, 1]).all():
                errors.append(f"{filename}: invalid binary labels")
            else:
                print("  PASS: Binary labels")

            actual_labels = {
                str(k): int(v)
                for k, v in df["label"].value_counts().items()
            }

            expected_labels = summary["files"][
                FILES.index(filename)
            ]["label_distribution"]

            if actual_labels != expected_labels:
                errors.append(f"{filename}: label distribution mismatch")
            else:
                print("  PASS: Label distribution")

            actual_attacks = {
                str(k): int(v)
                for k, v in df["attack_cat"].value_counts().items()
            }

            expected_attacks = summary["files"][
                FILES.index(filename)
            ]["attack_distribution"]

            if actual_attacks != expected_attacks:
                errors.append(f"{filename}: attack distribution mismatch")
            else:
                print("  PASS: Attack category distribution")

        missing = int(df.isna().sum().sum())
        if missing != 0:
            errors.append(f"{filename}: unexpected missing values ({missing})")
        else:
            print("  PASS: No missing values")

        numeric = df.select_dtypes(include=[np.number])
        infinite = int(np.isinf(numeric.to_numpy()).sum())

        if infinite != 0:
            errors.append(f"{filename}: infinite values found ({infinite})")
        else:
            print("  PASS: No infinite values")

        missing_categories = [
            col for col in CATEGORICAL_COLUMNS if col not in df.columns
        ]
        if missing_categories:
            errors.append(
                f"{filename}: missing categorical columns {missing_categories}"
            )
        else:
            print("  PASS: Categorical columns preserved")

        total_rows += len(df)

    except Exception as e:
        errors.append(f"{filename}: read/validation error: {e}")
        print(f"  FAIL: {e}")

print("\n" + "=" * 65)
print("UNSW-NB15 VALIDATION SUMMARY")
print("=" * 65)
print(f"Total rows checked: {total_rows:,}")
print(f"Expected total rows: 257,673")
print(f"Errors: {len(errors)}")

if total_rows != 257673:
    errors.append("Combined row count mismatch")

if errors:
    print("\nVALIDATION FAILED")
    for error in errors:
        print(" -", error)
    status = "FAILED"
else:
    print("\nALL CHECKS PASSED")
    print("UNSW-NB15 VALIDATION PASSED")
    status = "PASSED"

report = {
    "dataset": "UNSW-NB15",
    "validation_status": status,
    "total_rows_checked": total_rows,
    "errors": errors
}

report_path = BASE / "validation_summary.json"
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print(f"\nValidation report saved: {report_path}")
print("=" * 65)

if errors:
    raise SystemExit(1)
