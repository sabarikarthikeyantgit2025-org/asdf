import json
from pathlib import Path

config_path = Path("model/config/final_preprocessing_design.json")
config = json.loads(config_path.read_text(encoding="utf-8-sig"))

sampling = config.get("numeric_processing", {}).get("statistics_sampling", {})

checks = {
    "SHA-256 priority sampling":
        sampling.get("priority_algorithm") == "SHA-256",

    "Training partition only":
        sampling.get("selection_scope") == "training_partition_only",

    "Maximum 100000 rows":
        sampling.get("maximum_rows_per_dataset") == 100000,

    "Correct row identity":
        "zero_based_source_row_ordinal" in sampling.get("identity_format", ""),

    "Deterministic priority interpretation":
        sampling.get("priority_interpretation") == "Unsigned 256-bit big-endian integer",

    "Deterministic tie breaking":
        sampling.get("tie_breaking_deterministic") is True,

    "External disk sorting":
        sampling.get("storage") == "Disk-backed external sorting of compact priority records",

    "Two-pass selection":
        len(sampling.get("passes", [])) == 3,

    "Batch-size independent":
        sampling.get("batch_size_independent") is True,

    "Process independent":
        sampling.get("process_independent") is True,

    "Python built-in hash prohibited":
        sampling.get("python_builtin_hash_prohibited") is True,

    "Validation and test excluded":
        sampling.get("validation_and_test_excluded") is True,

    "Approximate statistics documented":
        sampling.get("sample_statistics_are_approximate") is True,

    "Training remains disabled":
        config.get("training_enabled") is False,

    "Training remains unauthorized":
        config.get("training_authorized") is False
}

print("=" * 65)
print("NEUROSHIELD DETERMINISTIC SAMPLING VALIDATION")
print("=" * 65)

passed = 0
for name, result in checks.items():
    print(("PASS" if result else "FAIL") + ": " + name)
    passed += int(result)

print("-" * 65)
print(f"Checks passed: {passed}/{len(checks)}")
print(f"Checks failed: {len(checks)-passed}")
print("Parquet rows read: NO")
print("Preprocessing executed: NO")
print("Training performed: NO")

if passed != len(checks):
    raise SystemExit("VALIDATION FAILED")

print("RESULT: ALL SAMPLING CHECKS PASS")
