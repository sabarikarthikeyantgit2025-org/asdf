import json
from pathlib import Path

ROOT = Path(".")
CONFIG = ROOT / "model/config/split_audit_design.json"
SPLIT_DESIGN = ROOT / "model/config/streaming_split_design.json"
PIPELINE = ROOT / "model/config/training_pipeline_config.json"
REPORT = ROOT / "model/reports/split_audit_design.md"
OUTPUT = ROOT / "model/reports/split_audit_design_validation.txt"

checks = []

def check(name, condition):
    checks.append((name, bool(condition)))
    print(f"  {'PASS' if condition else 'FAIL'}: {name}")

def load_json(path):
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)

print("=" * 68)
print("NEUROSHIELD SPLIT AUDIT DESIGN VALIDATOR")
print("=" * 68)
print("READ-ONLY CONFIGURATION VALIDATION")
print("Parquet rows loaded: NO")
print("Split files created: NO")
print("Training samples created: NO")
print("Training performed: NO\n")

try:
    cfg = load_json(CONFIG)
    split = load_json(SPLIT_DESIGN)
    pipeline = load_json(PIPELINE)

    check("Audit design status is design-only",
          cfg.get("status") == "DESIGN_ONLY_NOT_EXECUTED")
    check("Project is NeuroShield",
          cfg.get("project") == "NeuroShield")
    check("Design version is present",
          bool(cfg.get("design_version")))
    check("Random seed is 42",
          cfg.get("random_seed") == 42)
    check("Training remains disabled",
          cfg.get("training_enabled") is False)
    check("Training remains unauthorized",
          cfg.get("training_authorized") is False)
    check("Parquet rows have not been read",
          cfg.get("parquet_rows_read") is False)
    check("No split files have been created",
          cfg.get("split_files_created") is False)
    check("No training samples have been created",
          cfg.get("training_samples_created") is False)
    check("Source data is read-only",
          cfg.get("source_data_read_only") is True)
    check("Maximum batch size is 50,000",
          cfg.get("maximum_batch_rows") == 50000)

    required = cfg.get("required_audits", {})
    required_names = [
        "partition_row_counts",
        "partition_percentage_deviation",
        "class_counts_per_partition",
        "missing_classes_per_partition",
        "target_label_validity",
        "deterministic_repeatability",
        "row_identity_partition_overlap",
        "duplicate_feature_leakage_across_partitions",
        "source_file_integrity",
        "source_file_inventory_unchanged",
        "unsw_original_test_preserved",
        "unsw_train_validation_separation",
        "memory_bounded_streaming"
    ]
    check("All 13 required audit checks are enabled",
          all(required.get(k) is True for k in required_names))

    duplicate = cfg.get("duplicate_detection", {})
    check("Duplicate detection uses canonical fingerprints",
          "fingerprint" in duplicate.get("method", "").lower())
    check("Duplicate comparison covers all partitions",
          duplicate.get("compare_across_training_validation_testing") is True)
    check("Unbounded in-memory hash sets are avoided",
          duplicate.get("avoid_unbounded_in_memory_hash_sets") is True)
    check("Target excluded from feature fingerprint",
          duplicate.get("exclude_target_from_feature_fingerprint") is True)

    datasets = cfg.get("datasets", {})
    expected = {"cicids2017", "cicids2018", "ciciot2023", "unsw_nb15"}
    check("All four datasets are defined",
          set(datasets.keys()) == expected)

    for name in ["cicids2017", "cicids2018", "ciciot2023"]:
        item = datasets.get(name, {})
        fractions = item.get("expected_fractions", {})
        valid = (
            item.get("strategy") == "sha256_deterministic_row_hash"
            and abs(fractions.get("training", 0) - 0.70) < 1e-9
            and abs(fractions.get("validation", 0) - 0.15) < 1e-9
            and abs(fractions.get("testing", 0) - 0.15) < 1e-9
            and abs(sum(fractions.get(k, 0) for k in
                        ["training", "validation", "testing"]) - 1.0) < 1e-9
        )
        check(f"{name}: deterministic 70/15/15 split", valid)

    unsw = datasets.get("unsw_nb15", {})
    unsw_tv = unsw.get("training_validation", {})
    check("UNSW preserves original provided test set",
          unsw.get("testing") == "original_provided_test_set")
    check("UNSW target is attack_cat",
          unsw.get("selected_target") == "attack_cat")
    check("UNSW training/validation split is 85/15",
          abs(unsw_tv.get("training", 0) - 0.85) < 1e-9
          and abs(unsw_tv.get("validation", 0) - 0.15) < 1e-9)

    prep = cfg.get("preprocessing_rules", {})
    prep_keys = [
        "fit_categorical_vocabularies_on_training_only",
        "fit_medians_on_training_only",
        "fixed_feature_order",
        "fit_scalers_on_training_only",
        "test_partition_excluded_from_fitting"
    ]
    check("All training-only preprocessing safeguards enabled",
          all(prep.get(k) is True for k in prep_keys))

    check("Streaming split design seed matches",
          split.get("random_seed") == cfg.get("random_seed"))
    check("Streaming split design remains unexecuted",
          split.get("status") == "DESIGN_ONLY_NOT_EXECUTED")
    check("Streaming split design training remains disabled",
          split.get("training_enabled") is False)
    check("Streaming split design training remains unauthorized",
          split.get("training_authorized") is False)

    pipeline_training = pipeline.get("training_enabled")
    pipeline_authorized = pipeline.get("training_authorized")
    check("Pipeline training remains disabled",
          pipeline_training is False)
    check("Pipeline training remains unauthorized",
          pipeline_authorized is False)

    check("Audit design report exists", REPORT.exists())

except Exception as exc:
    checks.append(("Configuration loading and validation", False))
    print(f"  FAIL: Configuration loading and validation: {exc}")

passed = sum(result for _, result in checks)
failed = len(checks) - passed

lines = [
    "NEUROSHIELD SPLIT AUDIT DESIGN VALIDATION",
    "=" * 60,
    "READ-ONLY CONFIGURATION VALIDATION",
    "Parquet rows loaded: NO",
    "Split files created: NO",
    "Training samples created: NO",
    "Training performed: NO",
    ""
]
lines += [
    f"{'PASS' if result else 'FAIL'}: {name}"
    for name, result in checks
]
lines += [
    "",
    f"Checks passed: {passed}/{len(checks)}",
    f"Checks failed: {failed}",
    "Training enabled: False",
    "Training authorized: False",
    "",
    "FINAL RESULT: " + ("ALL CHECKS PASS" if failed == 0 else "VALIDATION FAILED")
]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

print("\n" + "=" * 68)
print(f"Checks passed: {passed}/{len(checks)}")
print(f"Checks failed: {failed}")
print("Training enabled: False")
print("Training authorized: False")
print("FINAL RESULT: " + ("ALL CHECKS PASS" if failed == 0 else "VALIDATION FAILED"))
print(f"\nREPORT SAVED: {OUTPUT.resolve()}")

if failed:
    raise SystemExit(1)
