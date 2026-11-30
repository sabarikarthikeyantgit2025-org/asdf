from pathlib import Path
import torch
import json


PROJECT_ROOT = Path(__file__).resolve().parents[3]

BASELINE_CHECKPOINT = (
    PROJECT_ROOT
    / "model"
    / "saved_models"
    / "cicids2017"
    / "best_model.pt"
)

ZERO_DAY_ROOT = (
    PROJECT_ROOT
    / "model"
    / "zero_day"
    / "cicids2017_dos_hulk"
)

CONFIG_PATH = ZERO_DAY_ROOT / "config.json"


print("=" * 70)
print("NEUROSHIELD ZERO-DAY FEATURE SCHEMA VALIDATION")
print("=" * 70)

print()
print("Loading baseline checkpoint...")

if not BASELINE_CHECKPOINT.exists():
    raise FileNotFoundError(
        f"Baseline checkpoint not found:\n{BASELINE_CHECKPOINT}"
    )

checkpoint = torch.load(
    BASELINE_CHECKPOINT,
    map_location="cpu",
    weights_only=False,
)

feature_names = checkpoint["feature_names"]
architecture = checkpoint["architecture"]

print(f"Baseline dataset : {checkpoint['dataset']}")
print(f"Baseline epoch   : {checkpoint['epoch']}")
print(f"Feature count    : {len(feature_names)}")

print()
print("Architecture:")
print(json.dumps(architecture, indent=2))

print()
print("=" * 70)
print("FEATURE ORDER")
print("=" * 70)

for index, name in enumerate(feature_names):
    print(f"{index:02d}: {name}")

# ------------------------------------------------------------
# SAFETY CHECKS
# ------------------------------------------------------------

print()
print("=" * 70)
print("SCHEMA SAFETY CHECKS")
print("=" * 70)

if checkpoint["dataset"] != "cicids2017":
    raise RuntimeError(
        "Wrong baseline checkpoint dataset."
    )

if len(feature_names) != 78:
    raise RuntimeError(
        f"Expected 78 features, found {len(feature_names)}."
    )

if architecture.get("use_lstm", False):
    raise RuntimeError(
        "Unexpected LSTM configuration in CICIDS2017 baseline."
    )

print("PASS: Correct CICIDS2017 checkpoint")
print("PASS: Exactly 78 baseline features")
print("PASS: Baseline LSTM configuration is OFF")

# ------------------------------------------------------------
# SAVE ZERO-DAY SCHEMA
# ------------------------------------------------------------

schema_path = ZERO_DAY_ROOT / "feature_schema.json"

schema = {
    "dataset": "cicids2017",
    "feature_count": len(feature_names),
    "feature_names": feature_names,
    "source": "baseline_checkpoint_feature_order",
    "held_out_attack": "DoS Hulk",
    "lstm_enabled": False
}

with open(
    schema_path,
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        schema,
        f,
        indent=2,
        ensure_ascii=False,
    )

print()
print(f"Saved zero-day schema:")
print(schema_path)

print()
print("=" * 70)
print("ZERO-DAY FEATURE SCHEMA: VALIDATED")
print("=" * 70)

print()
print("No training performed.")
print("Baseline checkpoint was read-only.")
print("Baseline data was not modified.")
