import json
from pathlib import Path

ROOT = Path(".")
CONFIG = ROOT / "model/config/dataset_config.json"

with CONFIG.open("r", encoding="utf-8-sig") as f:
    config = json.load(f)

expected_files = {
    "CICIDS2017": 8,
    "CICIDS2018": 10,
    "CICIoT2023": 169,
    "UNSW_NB15": 2
}

print("=" * 65)
print("NEUROSHIELD MODEL SETUP VALIDATION")
print("=" * 65)

errors = []

for name, dataset in config["datasets"].items():
    folder = ROOT / dataset["path"]
    actual = len(list(folder.glob("*.parquet"))) if folder.exists() else 0
    expected = expected_files[name]

    passed = folder.exists() and actual == expected

    print(f"\n{name}")
    print("  Folder:", "FOUND" if folder.exists() else "MISSING")
    print(f"  Parquet files: {actual}/{expected}")
    print("  Status:", "PASS" if passed else "FAIL")

    if not passed:
        errors.append(name)

for key in ["attack_mapping", "feature_compatibility"]:
    path = ROOT / config[key]
    passed = path.is_file()
    print(f"\n{key}: {'FOUND' if passed else 'MISSING'}")
    if not passed:
        errors.append(key)

print("\nTraining enabled:", config["training_enabled"])

if config["training_enabled"]:
    errors.append("Training must remain disabled")

report = ROOT / "model/reports/model_setup_validation.txt"
report.parent.mkdir(parents=True, exist_ok=True)

summary = (
    "NEUROSHIELD MODEL SETUP VALIDATION\n"
    f"Datasets checked: {len(config['datasets'])}\n"
    f"Errors: {len(errors)}\n"
    f"Result: {'PASSED' if not errors else 'FAILED'}\n"
    "Training enabled: False\n"
)

report.write_text(summary, encoding="utf-8")

print("\n" + "=" * 65)
print(summary)
print("Report saved:", report)
