import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

executor_path = ROOT / "model/training/streaming_split_executor.py"
audit_path = ROOT / "model/training/audit_partitions.py"
config_path = ROOT / "model/config/streaming_split_design.json"
pipeline_path = ROOT / "model/config/training_pipeline_config.json"

checks = []

def check(name, condition):
    checks.append((name, bool(condition)))

executor = executor_path.read_text(encoding="utf-8-sig")
audit = audit_path.read_text(encoding="utf-8-sig")

# Syntax validation only. No project data is loaded.
ast.parse(executor)
ast.parse(audit)

design = json.loads(config_path.read_text(encoding="utf-8-sig"))
pipeline = json.loads(pipeline_path.read_text(encoding="utf-8-sig"))

# Executor checks
check("Executor Python syntax valid", True)
check("Audit Python syntax valid", True)
check("Executor uses PyArrow batch streaming", "iter_batches" in executor)
check("Executor batch limit is 50000", "BATCH_SIZE = 50000" in executor)
check("Executor uses SHA-256 row assignment", "hashlib.sha256" in executor)
check("Correct UNSW validation boundary", "bucket * 20 < 3 * LIMIT" in executor)
check("UNSW training uses remaining buckets", 'else "train"' in executor)
check("Original UNSW test copied unchanged", "shutil.copy2" in executor)
check("UNSW source filenames explicitly checked",
      "UNSW_NB15_training-set" in executor and
      "UNSW_NB15_testing-set" in executor)
check("Explicit execute argument required",
      'parser.add_argument("--execute"' in executor)
check("Split authorization gate required",
      'design.get("split_execution_authorized") is not True' in executor)
check("Materialization authorization gate required",
      'policy.get("materialize_split_parquet") is not True' in executor)
check("Training must remain disabled in executor",
      'design.get("training_enabled") is not False' in executor)
check("Training must remain unauthorized in executor",
      'design.get("training_authorized") is not False' in executor)
check("Existing output overwrite prevented", "OUTPUT.exists()" in executor)
check("No model training call in executor", "model.fit(" not in executor)

# Current streaming auditor checks
check("Auditor uses PyArrow streaming batches", "iter_batches" in audit)
check("Auditor batch limit is 50000", "BATCH_SIZE = 50000" in audit)
check("Auditor does not use SQLite",
      "sqlite3.connect" not in audit and "executemany" not in audit)
check("Auditor recomputes expected partition",
      "def expected_partition(" in audit and
      "expected = expected_partition(" in audit)
check("Auditor reconstructs row identity prefix", "prefix = f" in audit and "relative" in audit)
check("Auditor checks ordinal range",
      "0 <= ordinal < source_rows" in audit)
check("Auditor tracks seen source ordinals",
      "seen = bytearray(source_rows)" in audit and
      "seen[ordinal] = 1" in audit)
check("Auditor detects duplicate ordinals",
      "if seen[ordinal]:" in audit and
      "duplicate_ordinals" in audit)
check("Auditor detects missing ordinals",
      "missing = seen.count(0)" in audit and
      "missing_ordinals" in audit)
check("Auditor detects wrong partition assignments",
      "expected != partition" in audit and
      "wrong_partition_assignments" in audit)
check("Auditor reconciles source and split row counts",
      "row_count_reconciled" in audit and
      "source_rows" in audit and
      "partition_total" in audit)
check("Auditor verifies UNSW copied test SHA-256",
      "original_hash == copied_hash" in audit)
check("Auditor verifies UNSW copied test row count",
      "copied_rows != source_rows" in audit)
check("Auditor has separate execution flag",
      'parser.add_argument("--execute"' in audit)
check("Auditor writes a JSON report",
      "json.dumps(report, indent=2)" in audit)

# Current safety configuration
check("Split execution authorization is FALSE",
      design.get("split_execution_authorized") is False)
check("Split materialization authorization is FALSE",
      design.get("execution_policy", {}).get(
          "materialize_split_parquet"
      ) is False)
check("Training pipeline is disabled",
      pipeline.get("training_enabled") is False)
check("Training pipeline is unauthorized",
      pipeline.get("training_authorized") is False)

print("=" * 70)
print("NEUROSHIELD STREAMING SPLIT IMPLEMENTATION VALIDATION")
print("=" * 70)

passed = 0
for name, result in checks:
    print(("PASS: " if result else "FAIL: ") + name)
    passed += int(result)

print("-" * 70)
print(f"Checks passed: {passed}/{len(checks)}")
print(f"Checks failed: {len(checks) - passed}")

print()
print("KNOWN AUDITOR LIMITATIONS:")
print("- Does not compare all source feature/target values with split values.")
print("- Does not check for unexpected extra split files.")
print("- Does not compare source hashes against a pre-split baseline.")

print()
print("SAFETY:")
print("Parquet rows read by this validator: NO")
print("Split files created: NO")
print("Preprocessing executed: NO")
print("Training performed: NO")

if passed != len(checks):
    raise SystemExit("VALIDATION FAILED")

print()
print("RESULT: ALL STATIC IMPLEMENTATION CHECKS PASSED")


