from pathlib import Path
import json
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]

ZERO_DAY_ROOT = (
    PROJECT_ROOT
    / "model"
    / "zero_day"
    / "cicids2017_dos_hulk"
)

BASELINE_CHECKPOINT = (
    PROJECT_ROOT
    / "model"
    / "saved_models"
    / "cicids2017"
    / "best_model.pt"
)

CONFIG_PATH = ZERO_DAY_ROOT / "config.json"
SCHEMA_PATH = ZERO_DAY_ROOT / "feature_schema.json"
MEAN_PATH = ZERO_DAY_ROOT / "feature_mean.npy"
STD_PATH = ZERO_DAY_ROOT / "feature_std.npy"
STATS_PATH = ZERO_DAY_ROOT / "normalization_stats.json"

CHECKPOINT_DIR = ZERO_DAY_ROOT / "checkpoints"
REPORT_DIR = ZERO_DAY_ROOT / "reports"
LOG_DIR = ZERO_DAY_ROOT / "logs"


print("=" * 70)
print("NEUROSHIELD ZERO-DAY PRE-TRAINING SAFETY GATE")
print("=" * 70)

# ------------------------------------------------------------
# DIRECTORY PREPARATION
# ------------------------------------------------------------

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

LOG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

print()
print("Experiment directories:")
print(f"Checkpoints: {CHECKPOINT_DIR}")
print(f"Reports    : {REPORT_DIR}")
print(f"Logs       : {LOG_DIR}")

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------

print()
print("=" * 70)
print("CONFIGURATION CHECK")
print("=" * 70)

with open(
    CONFIG_PATH,
    "r",
    encoding="utf-8-sig",
) as f:
    config = json.load(f)

assert config["dataset"] == "cicids2017"
assert config["held_out_attack"] == "DoS Hulk"
assert config["protocol"] == "leave_one_attack_class_out"
assert config["training_benign"] is True
assert config["validation_for_threshold"] == "BENIGN only"
assert config["baseline_checkpoint_preserved"] is True
assert config["baseline_data_preserved"] is True
assert config["training_started"] is False

print("PASS: Dataset = CICIDS2017")
print("PASS: Held-out attack = DoS Hulk")
print("PASS: Leave-one-attack-class-out protocol")
print("PASS: BENIGN included in training")
print("PASS: BENIGN-only validation threshold")
print("PASS: Baseline checkpoint preservation")
print("PASS: Baseline data preservation")
print("PASS: Training not yet started")

# ------------------------------------------------------------
# FEATURE SCHEMA
# ------------------------------------------------------------

print()
print("=" * 70)
print("FEATURE SCHEMA CHECK")
print("=" * 70)

with open(
    SCHEMA_PATH,
    "r",
    encoding="utf-8-sig",
) as f:
    schema = json.load(f)

feature_names = schema["feature_names"]

assert schema["dataset"] == "cicids2017"
assert schema["held_out_attack"] == "DoS Hulk"
assert schema["feature_count"] == 78
assert len(feature_names) == 78
assert schema["lstm_enabled"] is False

print("PASS: CICIDS2017")
print("PASS: 78 features")
print("PASS: Feature ordering available")
print("PASS: LSTM disabled")

# ------------------------------------------------------------
# NORMALIZATION
# ------------------------------------------------------------

print()
print("=" * 70)
print("NORMALIZATION CHECK")
print("=" * 70)

mean = np.load(MEAN_PATH)
std = np.load(STD_PATH)

assert mean.shape == (78,)
assert std.shape == (78,)

assert np.all(np.isfinite(mean))
assert np.all(np.isfinite(std))
assert np.all(std > 0)

print(f"Mean shape: {mean.shape}")
print(f"Std shape : {std.shape}")
print("PASS: Correct normalization dimensions")
print("PASS: All normalization values finite")
print("PASS: No zero/negative saved standard deviations")

with open(
    STATS_PATH,
    "r",
    encoding="utf-8-sig",
) as f:
    stats = json.load(f)

assert stats["training_rows_used"] == 1_820_645
assert stats["held_out_class_excluded"] is True

print("PASS: Normalization calculated from 1,820,645 eligible rows")
print("PASS: Held-out class excluded from normalization")

# ------------------------------------------------------------
# BASELINE CHECKPOINT
# ------------------------------------------------------------

print()
print("=" * 70)
print("BASELINE CHECKPOINT PROTECTION")
print("=" * 70)

if not BASELINE_CHECKPOINT.exists():
    raise RuntimeError(
        "Baseline checkpoint is missing."
    )

baseline_size_before = BASELINE_CHECKPOINT.stat().st_size

baseline_checkpoint = torch.load(
    BASELINE_CHECKPOINT,
    map_location="cpu",
    weights_only=False,
)

assert baseline_checkpoint["dataset"] == "cicids2017"
assert len(baseline_checkpoint["feature_names"]) == 78

print(
    f"Baseline checkpoint size: "
    f"{baseline_size_before:,} bytes"
)

print("PASS: Baseline checkpoint exists")
print("PASS: Baseline checkpoint readable")
print("PASS: Baseline checkpoint is CICIDS2017")
print("PASS: Baseline checkpoint has 78 features")

# ------------------------------------------------------------
# CHECKPOINT ISOLATION
# ------------------------------------------------------------

print()
print("=" * 70)
print("CHECKPOINT ISOLATION")
print("=" * 70)

baseline_resolved = BASELINE_CHECKPOINT.resolve()
zero_day_resolved = (
    CHECKPOINT_DIR / "best_model.pt"
).resolve()

print(f"Baseline destination : {baseline_resolved}")
print(f"Zero-day destination : {zero_day_resolved}")

if baseline_resolved == zero_day_resolved:
    raise RuntimeError(
        "ZERO-DAY SAFETY FAILURE: "
        "zero-day checkpoint path equals baseline path."
    )

print("PASS: Zero-day checkpoint path is separate")

# ------------------------------------------------------------
# EXISTING ZERO-DAY CHECKPOINT CHECK
# ------------------------------------------------------------

existing_zero_day = list(
    CHECKPOINT_DIR.glob("*.pt")
)

print()
print(
    f"Existing zero-day checkpoints: "
    f"{len(existing_zero_day)}"
)

if existing_zero_day:
    print(
        "WARNING: Existing zero-day checkpoints detected."
    )

    for path in existing_zero_day:
        print(f"  {path.name}")
else:
    print("PASS: No previous zero-day checkpoint exists")

# ------------------------------------------------------------
# FINAL SAFETY RESULT
# ------------------------------------------------------------

print()
print("=" * 70)
print("FINAL PRE-TRAINING SAFETY RESULT")
print("=" * 70)

print()
print("PASS: Zero-day configuration validated")
print("PASS: DoS Hulk excluded from training")
print("PASS: Zero-day feature schema validated")
print("PASS: Zero-day normalization validated")
print("PASS: Baseline checkpoint protected")
print("PASS: Zero-day checkpoint destination isolated")
print()
print("TRAINING HAS NOT STARTED")
print()
print("READY FOR ZERO-DAY TRAINING")
print()
