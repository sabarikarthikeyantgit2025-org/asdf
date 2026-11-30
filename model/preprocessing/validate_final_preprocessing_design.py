import json
from pathlib import Path

ROOT = Path(".")
checks = []

def check(name, condition):
    checks.append((name, bool(condition)))
    print(f"  {'PASS' if condition else 'FAIL'}: {name}")

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

print("=" * 68)
print("NEUROSHIELD FINAL PREPROCESSING DESIGN VALIDATION")
print("=" * 68)
print("READ-ONLY DESIGN VALIDATION")
print("Parquet rows loaded: NO")
print("Preprocessing executed: NO")
print("Training samples created: NO")
print("Training performed: NO\n")

try:
    cfg = load(ROOT / "model/config/final_preprocessing_design.json")
    split = load(ROOT / "model/config/streaming_split_design.json")
    audit = load(ROOT / "model/config/split_audit_design.json")
    pipeline = load(ROOT / "model/config/training_pipeline_config.json")

    check("Design status is design-only",
          cfg.get("status") == "DESIGN_ONLY_NOT_EXECUTED")
    check("Seed is 42", cfg.get("random_seed") == 42)
    check("Training disabled", cfg.get("training_enabled") is False)
    check("Training unauthorized", cfg.get("training_authorized") is False)
    check("No Parquet rows read", cfg.get("parquet_rows_read") is False)
    check("No preprocessing executed", cfg.get("preprocessing_executed") is False)
    check("No training samples created",
          cfg.get("training_samples_created") is False)
    check("Source data read-only", cfg.get("source_data_read_only") is True)
    check("Full dataset loading disabled",
          cfg.get("full_dataset_loading") is False)
    check("Maximum batch size is 50,000",
          cfg.get("maximum_batch_rows") == 50000)

    streaming = cfg.get("streaming", {})
    check("PyArrow batch streaming specified",
          streaming.get("reader") == "PyArrow ParquetFile.iter_batches")
    check("Streaming batch limit is 50,000",
          streaming.get("maximum_batch_rows") == 50000)
    check("Full Parquet pandas conversion prohibited",
          streaming.get("full_parquet_to_pandas_conversion") is False)
    check("Full dataset tensors prohibited",
          streaming.get("full_dataset_tensor") is False)
    check("Batch-size-independent processing required",
          streaming.get("deterministic_across_batch_sizes") is True)

    numeric = cfg.get("numeric_processing", {})
    check("Infinity handling defined",
          "infinity" in numeric.get("infinity_handling", "").lower())
    check("Median fit is training-only",
          numeric.get("missing_value_imputation") == "Training-partition median")
    check("Scaler is RobustScaler",
          numeric.get("scaler") == "RobustScaler")
    check("Scaler fit is training-only",
          numeric.get("scaler_fit_partition") == "training_only")
    check("Statistics sample is bounded",
          numeric.get("maximum_statistics_sample_rows") == 100000)
    check("Statistics sample is deterministic",
          "SHA-256" in numeric.get("sample_identity", ""))
    check("All-missing feature fallback is defined",
          bool(numeric.get("all_missing_training_feature")))

    categorical = cfg.get("categorical_processing", {})
    check("Categorical vocabulary fit is training-only",
          categorical.get("vocabulary_fit_partition") == "training_only")
    check("Unknown category policy defined",
          bool(categorical.get("unknown_category_policy")))
    check("Deterministic vocabulary ordering",
          "lexical" in categorical.get("vocabulary_order", "").lower())

    features = cfg.get("feature_contract", {})
    check("Fixed feature order required",
          features.get("fixed_feature_order_required") is True)
    check("Target separated before transformation",
          features.get("target_separated_before_transformation") is True)
    check("Target leakage prohibited",
          features.get("target_as_input_feature_prohibited") is True)
    check("Missing optional columns policy defined",
          bool(features.get("missing_optional_columns")))

    partitions = cfg.get("partition_transform_policy", {})
    check("Validation is transform-only",
          partitions.get("validation", "").startswith("Transform only"))
    check("Testing is transform-only",
          partitions.get("testing", "").startswith("Transform only"))
    check("Test excluded from model selection",
          partitions.get("test_data_model_selection_prohibited") is True)

    datasets = cfg.get("datasets", {})
    expected = {
        "cicids2017": ("Label", 78),
        "cicids2018": ("Label", 79),
        "ciciot2023": ("label", 46),
        "unsw_nb15": ("attack_cat", 34)
    }
    check("Exactly four dataset contracts exist",
          set(datasets) == set(expected))

    for name, (target, count) in expected.items():
        item = datasets.get(name, {})
        order = item.get("model_feature_order", [])
        check(f"{name}: target is correct",
              item.get("target_column") == target)
        check(f"{name}: feature count is {count}",
              item.get("model_feature_count") == count
              and len(order) == count)
        check(f"{name}: feature order has no duplicates",
              len(order) == len(set(order)))
        check(f"{name}: feature order file exists",
              (ROOT / item.get("feature_order_file", "missing")).exists())

    artifacts = cfg.get("artifact_policy", {})
    check("Final artifact directory specified",
          artifacts.get("directory") == "model/preprocessing/final_artifacts")
    check("Setup-stage scalers are not treated as final",
          artifacts.get("setup_stage_scalers_are_final") is False)
    check("Fit provenance manifest required",
          "fit_provenance_manifest" in artifacts.get("required_artifacts", []))

    safety = cfg.get("safety", {})
    check("Split execution unauthorized",
          safety.get("split_execution_authorized") is False)
    check("Model training unauthorized",
          safety.get("model_training_authorized") is False)

    check("Split design remains unexecuted",
          split.get("status") == "DESIGN_ONLY_NOT_EXECUTED")
    check("Split audit design remains unexecuted",
          audit.get("status") == "DESIGN_ONLY_NOT_EXECUTED")
    check("Pipeline training remains disabled",
          pipeline.get("training_enabled") is False)
    check("Pipeline training remains unauthorized",
          pipeline.get("training_authorized") is False)

except Exception as exc:
    checks.append(("Configuration validation completed", False))
    print(f"  FAIL: {exc}")

passed = sum(result for _, result in checks)
failed = len(checks) - passed

lines = [
    "NEUROSHIELD FINAL PREPROCESSING DESIGN VALIDATION",
    "=" * 60,
    "READ-ONLY DESIGN VALIDATION",
    "Parquet rows loaded: NO",
    "Preprocessing executed: NO",
    "Training samples created: NO",
    "Training performed: NO",
]
lines += [f"{'PASS' if ok else 'FAIL'}: {name}" for name, ok in checks]
lines += [
    "",
    f"Checks passed: {passed}/{len(checks)}",
    f"Checks failed: {failed}",
    "Training enabled: FALSE",
    "Training authorized: FALSE",
    "FINAL RESULT: " + ("ALL CHECKS PASS" if failed == 0 else "VALIDATION FAILED")
]

out = ROOT / "model/reports/final_preprocessing_design_validation.txt"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines) + "\n", encoding="utf-8")

print("\n" + "=" * 68)
print(f"Checks passed: {passed}/{len(checks)}")
print(f"Checks failed: {failed}")
print("FINAL RESULT: " + ("ALL CHECKS PASS" if failed == 0 else "VALIDATION FAILED"))
print(f"REPORT SAVED: {out.resolve()}")

if failed:
    raise SystemExit(1)
