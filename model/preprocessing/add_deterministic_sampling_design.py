import json
from pathlib import Path

path = Path("model/config/final_preprocessing_design.json")

with path.open("r", encoding="utf-8-sig") as f:
    config = json.load(f)

numeric = config.setdefault("numeric_processing", {})

numeric["statistics_sampling"] = {
    "algorithm": "Two-pass deterministic SHA-256 priority sampling",
    "selection_scope": "training_partition_only",
    "maximum_rows_per_dataset": 100000,
    "identity_encoding": "UTF-8",
    "identity_format": "{seed}|{dataset_id}|{normalized_relative_source_file_path}|{zero_based_source_row_ordinal}",
    "priority_algorithm": "SHA-256",
    "priority_interpretation": "Unsigned 256-bit big-endian integer",
    "selection_order": "Ascending priority, then ascending UTF-8 row identity bytes",
    "selection_rule": "Select globally smallest priorities, up to 100000 rows per dataset",
    "storage": "Disk-backed external sorting of compact priority records",
    "passes": [
        "Stream training partition and write priority records",
        "External-sort priority records and retain selected row identities",
        "Stream training partition again and retrieve selected feature rows"
    ],
    "batch_size_independent": True,
    "process_independent": True,
    "tie_breaking_deterministic": True,
    "python_builtin_hash_prohibited": True,
    "sample_statistics_are_approximate": True,
    "validation_and_test_excluded": True
}

with path.open("w", encoding="utf-8") as f:
    json.dump(config, f, indent=4)
    f.write("\n")

print("DETERMINISTIC STATISTICS SAMPLING DESIGN UPDATED")
print("Maximum sample rows per dataset: 100000")
print("Selection: SHA-256 priority + external sorting")
print("Passes: 2")
print("Validation/test sampling: prohibited")
print("Training enabled:", config.get("training_enabled"))
print("Training authorized:", config.get("training_authorized"))
print("Parquet rows read: NO")
print("Preprocessing executed: NO")
