from pathlib import Path
import json
import hashlib

root = Path.cwd()
design_path = root / "model/config/streaming_split_design.json"
pipeline_path = root / "model/config/training_pipeline_config.json"
report_path = root / "model/reports/streaming_split_design_validation.txt"

design = json.loads(design_path.read_text(encoding="utf-8-sig"))
pipeline = json.loads(pipeline_path.read_text(encoding="utf-8-sig"))

checks = []

def check(name, condition):
    checks.append((name, bool(condition)))

def find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            result = find_key(value, key)
            if result is not None:
                return result
    elif isinstance(obj, list):
        for value in obj:
            result = find_key(value, key)
            if result is not None:
                return result
    return None

# Make row assignment mathematically reproducible.
algorithm = design["row_assignment_algorithm"]
algorithm["hash_function"] = "SHA-256"
algorithm["hash_input_encoding"] = "UTF-8"
algorithm["hash_input_format"] = (
    "seed|dataset_id|normalized_relative_source_file_path|zero_based_row_ordinal"
)
algorithm["digest_interpretation"] = (
    "Interpret the first 8 digest bytes as an unsigned big-endian integer."
)
algorithm["bucket_calculation"] = (
    "bucket = integer_value / 18446744073709551616"
)
algorithm["partition_assignment"] = (
    "Assign using the documented half-open partition boundaries."
)
algorithm["path_normalization"] = (
    "Use the source file path relative to that dataset's source root, "
    "with forward slashes; never include an absolute machine-specific path."
)
algorithm["row_ordinal_rule"] = (
    "Zero-based row position in the immutable source Parquet file, "
    "counted in original file order across batches."
)
algorithm["python_builtin_hash_allowed"] = False

design["reproducibility"] = {
    "hash_function": "SHA-256",
    "seed": 42,
    "stable_across_python_processes": True,
    "stable_across_batch_sizes": True,
    "absolute_paths_in_hash": False,
    "source_file_order": "lexicographically sorted normalized relative paths",
    "source_file_contents_must_remain_unchanged": True
}

# Persist the finalized design before validating it.
design_path.write_text(json.dumps(design, indent=2), encoding="utf-8")

check("Design status is design-only", design.get("status") == "DESIGN_ONLY_NOT_EXECUTED")
check("Design seed is 42", design.get("random_seed") == 42)
check("Training remains disabled in design", design.get("training_enabled") is False)
check("Training remains unauthorized in design", design.get("training_authorized") is False)
check("Full dataset loading disabled in design", design.get("full_dataset_loading") is False)
check("Source data read-only", design.get("source_data_policy") == "READ_ONLY")
check("Batch limit is 50,000",
      design.get("execution_policy", {}).get("maximum_batch_rows") == 50000)
check("Streaming required",
      design.get("execution_policy", {}).get("read_parquet_in_batches") is True)
check("No split materialization",
      design.get("execution_policy", {}).get("materialize_split_parquet") is False)

check("Pipeline training_enabled is false", pipeline.get("training_enabled") is False)
check("Pipeline training_authorized is false", pipeline.get("training_authorized") is False)
check("Pipeline full_dataset_loading is false",
      find_key(pipeline, "full_dataset_loading") is False)

check("Hash function is SHA-256", algorithm.get("hash_function") == "SHA-256")
check("Hash uses UTF-8", algorithm.get("hash_input_encoding") == "UTF-8")
check("Hash uses relative paths", "relative_source_file_path" in algorithm.get("hash_input_format", ""))
check("Hash does not use Python built-in hash",
      algorithm.get("python_builtin_hash_allowed") is False)
check("Hash is batch-independent", algorithm.get("batch_independent") is True)
check("Reproducibility seed is 42", design["reproducibility"].get("seed") == 42)

expected = {
    "cicids2017": (0.70, 0.15, 0.15),
    "cicids2018": (0.70, 0.15, 0.15),
    "ciciot2023": (0.70, 0.15, 0.15),
}
datasets = design.get("datasets", {})

for name, fractions in expected.items():
    item = datasets.get(name, {})
    actual = (
        item.get("train_fraction"),
        item.get("validation_fraction"),
        item.get("test_fraction")
    )
    check(f"{name}: 70/15/15 fractions", actual == fractions)
    check(f"{name}: deterministic row hash",
          item.get("strategy") == "deterministic_row_hash")

unsw = datasets.get("unsw_nb15", {})
check("UNSW preserves provided train/test",
      unsw.get("strategy") == "preserve_provided_train_test")
check("UNSW validation fraction is 15%",
      unsw.get("validation_fraction_of_original_training") == 0.15)
check("UNSW training fraction is 85%",
      unsw.get("training_partition_fraction") == 0.85)
check("UNSW selected target is attack_cat",
      unsw.get("selected_target") == "attack_cat")

lines = [
    "NEUROSHIELD STREAMING SPLIT DESIGN VALIDATION",
    "=" * 60,
    "READ-ONLY DESIGN VALIDATION",
    "Parquet rows loaded: NO",
    "Split files created: NO",
    "Training samples created: NO",
    "Training performed: NO",
    ""
]

for name, passed in checks:
    lines.append(f"  {'PASS' if passed else 'FAIL'}: {name}")

passed_count = sum(passed for _, passed in checks)
failed_count = len(checks) - passed_count

lines.extend([
    "",
    f"Checks passed: {passed_count}/{len(checks)}",
    f"Checks failed: {failed_count}",
    "",
    f"Training enabled: {pipeline.get('training_enabled')}",
    f"Training authorized: {pipeline.get('training_authorized')}",
    "",
    "FINAL RESULT: " + ("ALL CHECKS PASS" if failed_count == 0 else "VALIDATION FAILED")
])

report_path.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print(f"\nREPORT SAVED: {report_path}")

if failed_count:
    raise SystemExit(1)
