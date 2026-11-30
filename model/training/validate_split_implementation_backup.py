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

ast.parse(executor)
ast.parse(audit)

design = json.loads(config_path.read_text(encoding="utf-8-sig"))
pipeline = json.loads(pipeline_path.read_text(encoding="utf-8-sig"))

check("Executor Python syntax valid", True)
check("Audit Python syntax valid", True)
check("PyArrow batch streaming", "iter_batches" in executor)
check("Batch limit 50000", "BATCH_SIZE = 50000" in executor)
check("SHA-256 row assignment", "hashlib.sha256" in executor)
check("Correct UNSW validation boundary", "bucket * 20 < 3 * LIMIT" in executor)
check("UNSW training uses remaining buckets", 'else "train"' in executor)
check("Original UNSW test copied", "shutil.copy2" in executor)
check("UNSW file names explicitly checked",
      "UNSW_NB15_training-set" in executor and
      "UNSW_NB15_testing-set" in executor)
check("Explicit execute argument required",
      'parser.add_argument("--execute"' in executor)
check("Split authorization gate required",
      'design.get("split_execution_authorized") is not True' in executor)
check("Materialization gate required",
      'policy.get("materialize_split_parquet") is not True' in executor)
check("Training must remain disabled",
      'design.get("training_enabled") is not False' in executor)
check("Training must remain unauthorized",
      'design.get("training_authorized") is not False' in executor)
check("Existing output overwrite prevented",
      "OUTPUT.exists()" in executor)
check("No model training call", "model.fit(" not in executor)

check("Audit uses streaming batches", "iter_batches" in audit)
check("Audit uses SQLite", "sqlite3.connect" in audit)
check("Audit batches database writes", "executemany" in audit)
check("Feature fingerprint overlap audit", "fingerprints" in audit)
check("Row identity overlap audit", "row_ids" in audit)
check("Original UNSW test hash check", "file_sha256" in audit)
check("Audit has separate execution flag",
      'parser.add_argument("--execute"' in audit)

check("Split authorization currently false",
      design.get("split_execution_authorized") is False)
check("Materialization currently false",
      design.get("execution_policy", {}).get(
          "materialize_split_parquet"
      ) is False)
check("Training pipeline disabled",
      pipeline.get("training_enabled") is False)
check("Training pipeline unauthorized",
      pipeline.get("training_authorized") is False)

print("=" * 68)
print("NEUROSHIELD CORRECTED IMPLEMENTATION VALIDATION")
print("=" * 68)

passed = 0
for name, result in checks:
    print(("PASS: " if result else "FAIL: ") + name)
    passed += int(result)

print("-" * 68)
print(f"Checks passed: {passed}/{len(checks)}")
print(f"Checks failed: {len(checks)-passed}")
print("Parquet rows read: NO")
print("Split files created: NO")
print("Preprocessing executed: NO")
print("Training performed: NO")

if passed != len(checks):
    raise SystemExit("VALIDATION FAILED")

print("RESULT: ALL STATIC CHECKS PASS")

