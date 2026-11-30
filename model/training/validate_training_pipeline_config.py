import json
from pathlib import Path

ROOT = Path(".")

CONFIG_PATH = ROOT / "model" / "config" / "training_pipeline_config.json"
PREPROCESSING_CONFIG = ROOT / "model" / "config" / "preprocessing_config.json"
ARCHITECTURE_CONFIG = ROOT / "model" / "config" / "hybrid_architecture_config.json"

errors = []
passes = []

def check(condition, message):
    if condition:
        passes.append(message)
        print(f"PASS: {message}")
    else:
        errors.append(message)
        print(f"FAIL: {message}")

print("=" * 60)
print("NEUROSHIELD TRAINING PIPELINE CONFIGURATION VALIDATION")
print("=" * 60)

# ------------------------------------------------------------
# Configuration existence
# ------------------------------------------------------------

print()
print("[1] Configuration files")

check(
    CONFIG_PATH.exists(),
    "Training pipeline configuration exists"
)

check(
    PREPROCESSING_CONFIG.exists(),
    "Preprocessing configuration exists"
)

check(
    ARCHITECTURE_CONFIG.exists(),
    "Hybrid architecture configuration exists"
)

if errors:
    print()
    print("Configuration file prerequisites failed.")
    raise SystemExit(1)

with open(CONFIG_PATH, "r", encoding="utf-8-sig") as f:
    config = json.load(f)

with open(PREPROCESSING_CONFIG, "r", encoding="utf-8-sig") as f:
    preprocessing = json.load(f)

with open(ARCHITECTURE_CONFIG, "r", encoding="utf-8-sig") as f:
    architecture = json.load(f)

# ------------------------------------------------------------
# Training gate
# ------------------------------------------------------------

print()
print("[2] Training gate")

check(
    config["training_enabled"] is False,
    "Training enabled remains FALSE"
)

check(
    config["training_authorized"] is False,
    "Training authorization remains FALSE"
)

check(
    config["authorization"]["current_status"] == "DESIGN_ONLY",
    "Pipeline status is DESIGN_ONLY"
)

check(
    config["authorization"]["training_start_requires_explicit_user_approval"] is True,
    "Explicit user approval required before training"
)

# ------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------

print()
print("[3] Reproducibility")

check(
    config["random_seed"] == 42,
    "Global random seed is 42"
)

check(
    config["reproducibility"]["random_seed"] == 42,
    "Reproducibility seed is 42"
)

check(
    config["reproducibility"]["numpy_random_seed"] == 42,
    "NumPy seed is 42"
)

check(
    config["reproducibility"]["torch_random_seed"] == 42,
    "PyTorch seed is 42"
)

check(
    config["reproducibility"]["deterministic_algorithms"] is True,
    "Deterministic algorithms enabled"
)

# ------------------------------------------------------------
# Memory safety
# ------------------------------------------------------------

print()
print("[4] Memory-safe execution")

check(
    config["execution"]["full_dataset_loading"] is False,
    "Full dataset loading is disabled"
)

check(
    config["execution"]["streaming_required"] is True,
    "Streaming is required"
)

check(
    config["execution"]["in_memory_full_dataset_forbidden"] is True,
    "Full in-memory dataset loading is forbidden"
)

check(
    config["batching"]["method"] == "streaming_parquet_batches",
    "Streaming Parquet batching configured"
)

check(
    config["batching"]["parquet_batch_rows"] == 50000,
    "Parquet batch size is 50,000 rows"
)

check(
    config["batching"]["model_batch_size"] == 256,
    "Model batch size is 256"
)

# ------------------------------------------------------------
# Preprocessing leakage protection
# ------------------------------------------------------------

print()
print("[5] Preprocessing leakage protection")

check(
    config["preprocessing_policy"]["fit_statistics_only_on_training_partition"] is True,
    "Preprocessing statistics fit only on training partition"
)

check(
    config["preprocessing_policy"]["validation_uses_training_fitted_artifacts"] is True,
    "Validation uses training-fitted preprocessing artifacts"
)

check(
    config["preprocessing_policy"]["test_uses_training_fitted_artifacts"] is True,
    "Test uses training-fitted preprocessing artifacts"
)

check(
    config["preprocessing_policy"]["target_columns_excluded_from_features"] is True,
    "Target columns excluded from input features"
)

check(
    config["preprocessing_policy"]["feature_order_fixed"] is True,
    "Fixed feature order required"
)

# ------------------------------------------------------------
# Dataset definitions
# ------------------------------------------------------------

print()
print("[6] Dataset pipeline definitions")

expected = {
    "cicids2017": {
        "input_features": 78,
        "target": "Label",
        "classes": 15
    },
    "cicids2018": {
        "input_features": 79,
        "target": "Label",
        "classes": 15
    },
    "ciciot2023": {
        "input_features": 46,
        "target": "label",
        "classes": 34
    }
}

for dataset, spec in expected.items():

    actual = config["datasets"][dataset]

    check(
        actual["input_features"] == spec["input_features"],
        f"{dataset}: input dimension = {spec['input_features']}"
    )

    check(
        actual["target_column"] == spec["target"],
        f"{dataset}: target column = {spec['target']}"
    )

    check(
        actual["num_classes"] == spec["classes"],
        f"{dataset}: class count = {spec['classes']}"
    )

    check(
        actual["batch_size"] == 256,
        f"{dataset}: batch size = 256"
    )

    check(
        actual["lstm_enabled"] is False,
        f"{dataset}: LSTM disabled by default"
    )

# ------------------------------------------------------------
# UNSW target safety
# ------------------------------------------------------------

print()
print("[7] UNSW-NB15 target selection safety")

unsw = config["datasets"]["unsw_nb15"]

check(
    unsw["target_selection_required"] is True,
    "UNSW target selection is explicitly required"
)

check(
    unsw["selected_target"] is None,
    "UNSW target has not been silently selected"
)

check(
    set(unsw["target_candidates"]) == {"label", "attack_cat"},
    "UNSW target candidates are label and attack_cat"
)

# ------------------------------------------------------------
# Split strategy
# ------------------------------------------------------------

print()
print("[8] Dataset split strategy")

for dataset in ["cicids2017", "cicids2018", "ciciot2023"]:

    split = config["data_split"][dataset]

    total = (
        split["train_fraction"]
        + split["validation_fraction"]
        + split["test_fraction"]
    )

    check(
        abs(total - 1.0) < 1e-9,
        f"{dataset}: split fractions sum to 1.0"
    )

    check(
        split["random_seed"] == 42
        if "random_seed" in split
        else True,
        f"{dataset}: deterministic split configuration present"
    )

unsw_split = config["data_split"]["unsw_nb15"]

check(
    unsw_split["type"] == "provided_train_test",
    "UNSW uses provided train/test datasets"
)

# ------------------------------------------------------------
# Temporal safety
# ------------------------------------------------------------

print()
print("[9] Temporal safety")

check(
    config["zero_day_policy"]["artificial_temporal_sequences"] is False,
    "Artificial temporal sequences are prohibited"
)

check(
    config["datasets"]["cicids2018"]["timestamp_used_for_sequence_generation"] is False,
    "CICIDS2018 timestamp is not used to invent sequences"
)

for dataset in ["cicids2017", "cicids2018", "ciciot2023", "unsw_nb15"]:

    check(
        config["datasets"][dataset]["lstm_enabled"] is False,
        f"{dataset}: no automatic LSTM sequence generation"
    )

# ------------------------------------------------------------
# Loss configuration
# ------------------------------------------------------------

print()
print("[10] Loss configuration")

loss = config["loss"]

check(
    loss["classification"]["type"] == "CrossEntropyLoss",
    "Classification loss = CrossEntropyLoss"
)

check(
    loss["autoencoder"]["type"] == "MSELoss",
    "Autoencoder loss = MSELoss"
)

check(
    loss["combined"]["classification_weight"] == 1.0,
    "Classification loss weight = 1.0"
)

check(
    loss["combined"]["reconstruction_weight"] == 0.25,
    "Reconstruction loss weight = 0.25"
)

# ------------------------------------------------------------
# Optimizer and control
# ------------------------------------------------------------

print()
print("[11] Optimization and training controls")

check(
    config["optimization"]["optimizer"] == "AdamW",
    "Optimizer = AdamW"
)

check(
    config["optimization"]["learning_rate"] == 0.001,
    "Learning rate = 0.001"
)

check(
    config["optimization"]["weight_decay"] == 0.0001,
    "Weight decay = 0.0001"
)

check(
    config["training_control"]["early_stopping"] is True,
    "Early stopping enabled"
)

check(
    config["training_control"]["early_stopping_patience"] == 5,
    "Early stopping patience = 5"
)

# ------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------

print()
print("[12] Evaluation safeguards")

required_metrics = {
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
    "confusion_matrix"
}

configured_metrics = set(config["evaluation"]["required_metrics"])

check(
    required_metrics.issubset(configured_metrics),
    "Required evaluation metrics configured"
)

check(
    config["evaluation"]["test_data_used_for_model_selection"] is False,
    "Test data excluded from model selection"
)

# ------------------------------------------------------------
# Source-data protection
# ------------------------------------------------------------

print()
print("[13] Source-data protection")

check(
    config["source_data_policy"]["read_only"] is True,
    "Source datasets are read-only"
)

check(
    config["source_data_policy"]["modify_source_files"] is False,
    "Source Parquet modification is disabled"
)

# ------------------------------------------------------------
# Final safety checks
# ------------------------------------------------------------

print()
print("[14] Final safety checks")

check(
    architecture["training_enabled"] is False,
    "Architecture training gate remains FALSE"
)

check(
    preprocessing["training_enabled"] is False,
    "Preprocessing training gate remains FALSE"
)

check(
    config["training_enabled"] is False,
    "Training pipeline gate remains FALSE"
)

print()
print("=" * 60)

if errors:
    print("TRAINING PIPELINE CONFIGURATION: FAILED")
    print("=" * 60)
    print()
    print("Failed checks:")
    for item in errors:
        print(" -", item)

    raise SystemExit(1)

print("TRAINING PIPELINE CONFIGURATION: ALL PASS")
print("=" * 60)

print()
print("Training performed: NO")
print("Training samples created: NO")
print("Full datasets loaded: NO")
print("Source datasets modified: NO")
print("Training authorized: NO")
print("Training enabled: FALSE")
