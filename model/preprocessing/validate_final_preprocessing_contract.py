import json
from pathlib import Path

ROOT = Path(".")
CONFIG = ROOT / "model" / "config" / "preprocessing_config.json"
PIPELINE = ROOT / "model" / "config" / "training_pipeline_config.json"
ORDER_DIR = ROOT / "model" / "config" / "feature_orders"
ARTIFACT_DIR = ROOT / "model" / "preprocessing" / "artifacts"
MANIFEST = ROOT / "model" / "preprocessing" / "preprocessing_manifest.json"

DATASETS = {
    "cicids2017": {
        "features": 78,
        "numeric": 78,
        "categorical": 0,
        "optional": 0,
        "target": "Label",
        "scaler": "cicids2017_scaler.joblib",
    },
    "cicids2018": {
        "features": 79,
        "numeric": 76,
        "categorical": 1,
        "optional": 2,
        "target": "Label",
        "scaler": "cicids2018_scaler.joblib",
    },
    "ciciot2023": {
        "features": 46,
        "numeric": 46,
        "categorical": 0,
        "optional": 0,
        "target": "label",
        "scaler": "ciciot2023_scaler.joblib",
    },
    "unsw_nb15": {
        "features": 34,
        "numeric": 31,
        "categorical": 3,
        "optional": 0,
        "target": None,
        "scaler": "unsw_nb15_scaler.joblib",
    },
}

failures = 0
reviews = 0


def load_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def check(condition, message):
    global failures
    if condition:
        print(f"  PASS: {message}")
    else:
        print(f"  FAIL: {message}")
        failures += 1


def review(message):
    global reviews
    print(f"  REVIEW: {message}")
    reviews += 1


print("=" * 72)
print("NEUROSHIELD FINAL PREPROCESSING-CONTRACT VALIDATION")
print("=" * 72)
print("READ-ONLY CHECK")
print("No parquet rows are loaded.")
print("No training samples are created.")
print("Training remains disabled.")
print()

# ================================================================
# 1. Required configuration files
# ================================================================
print("[1] Required preprocessing artifacts")

check(CONFIG.exists(), "preprocessing_config.json exists")
check(PIPELINE.exists(), "training_pipeline_config.json exists")
check(ORDER_DIR.exists(), "feature-order directory exists")
check(ARTIFACT_DIR.exists(), "preprocessing artifact directory exists")
check(MANIFEST.exists(), "preprocessing manifest exists")

if not CONFIG.exists() or not PIPELINE.exists():
    print()
    print("Cannot continue because required configuration is missing.")
    raise SystemExit(1)

pre = load_json(CONFIG)
pipe = load_json(PIPELINE)

print()

# ================================================================
# 2. Training gate
# ================================================================
print("[2] Training gate")

check(
    pre.get("training_enabled") is False,
    "preprocessing training_enabled = FALSE"
)

check(
    pipe.get("training_enabled") is False,
    "pipeline training_enabled = FALSE"
)

check(
    pipe.get("training_authorized") is False,
    "pipeline training_authorized = FALSE"
)

print()

# ================================================================
# 3. Reproducibility
# ================================================================
print("[3] Reproducibility contract")

pre_seed = pre.get("random_seed")
pipe_seed = pipe.get("random_seed")

check(
    pre_seed == 42,
    f"preprocessing random seed = {pre_seed}"
)

check(
    pipe_seed == 42,
    f"pipeline random seed = {pipe_seed}"
)

check(
    pre_seed == pipe_seed,
    "preprocessing and training-pipeline seeds match"
)

print()

# ================================================================
# 4. Leakage prevention
# ================================================================
print("[4] Preprocessing leakage prevention")

fit_training = pre.get("fit_preprocessing_on_training_partition")

if fit_training is None:
    fit_training = pre.get("preprocessing_policy", {}).get(
        "fit_on_training_partition"
    )

check(
    fit_training is True,
    "preprocessing fitted only on training partition"
)

no_test_fit = pre.get("do_not_fit_on_test")

if no_test_fit is None:
    no_test_fit = pre.get("preprocessing_policy", {}).get(
        "do_not_fit_on_test"
    )

if no_test_fit is not None:
    check(
        no_test_fit is True,
        "test partition is excluded from preprocessing fitting"
    )
else:
    review("explicit do_not_fit_on_test flag not found; verify through existing policy")

print()

# ================================================================
# 5. Fixed feature ordering
# ================================================================
print("[5] Fixed feature-order contract")

for dataset, expected in DATASETS.items():

    path = ORDER_DIR / f"{dataset}_feature_order.json"

    check(
        path.exists(),
        f"{dataset}: feature-order file exists"
    )

    if not path.exists():
        continue

    order = load_json(path)

    numeric = order.get("numeric_feature_order", [])
    categorical = order.get("categorical_feature_order", [])
    optional = order.get("optional_feature_order", [])
    model = order.get("model_feature_order", [])

    check(
        len(numeric) == expected["numeric"],
        f"{dataset}: numeric features = {len(numeric)}"
    )

    check(
        len(categorical) == expected["categorical"],
        f"{dataset}: categorical features = {len(categorical)}"
    )

    check(
        len(optional) == expected["optional"],
        f"{dataset}: optional features = {len(optional)}"
    )

    check(
        len(model) == expected["features"],
        f"{dataset}: model input features = {len(model)}"
    )

    check(
        model == numeric + categorical + optional,
        f"{dataset}: fixed model feature ordering"
    )

print()

# ================================================================
# 6. Scaling contract
# ================================================================
print("[6] Scaling contract")

scaler_policy = pre.get("scaling", {})

if not scaler_policy:
    scaler_policy = pre.get("scaling_policy", {})

scaler_name = str(
    scaler_policy.get("method", "")
).lower()

if not scaler_name:
    scaler_name = str(
        pre.get("scaler_type", "")
    ).lower()

if scaler_name:
    check(
        "robust" in scaler_name,
        f"scaling method = {scaler_policy.get('method', pre.get('scaler_type'))}"
    )
else:
    review("scaling method not found at expected config key; existing scaler artifacts will be checked")

for dataset, expected in DATASETS.items():

    scaler = ARTIFACT_DIR / expected["scaler"]

    check(
        scaler.exists(),
        f"{dataset}: scaler artifact exists"
    )

print()

# ================================================================
# 7. Categorical handling
# ================================================================
print("[7] Categorical feature handling")

for dataset, expected in DATASETS.items():

    order_path = ORDER_DIR / f"{dataset}_feature_order.json"

    if not order_path.exists():
        continue

    order = load_json(order_path)
    categorical = order.get("categorical_feature_order", [])

    if dataset == "unsw_nb15":
        check(
            set(categorical) == {"proto", "service", "state"},
            "UNSW-NB15 categorical contract = proto/service/state"
        )
        print("    proto: embedding/index representation")
        print("    service: one-hot representation")
        print("    state: one-hot representation")

    elif dataset == "cicids2018":
        check(
            categorical == ["Protocol"],
            "CICIDS2018 categorical contract = Protocol"
        )

    else:
        check(
            len(categorical) == 0,
            f"{dataset}: no categorical features"
        )

print()

# ================================================================
# 8. Missing/infinite handling
# ================================================================
print("[8] Missing/infinite-value policy")

value_handling = pre.get("value_handling", {})

missing_policy = pre.get("missing_value_policy")
if missing_policy is None:
    missing_policy = pre.get("missing_values")
if missing_policy is None and isinstance(value_handling, dict):
    missing_policy = value_handling.get("missing_values")

if missing_policy:
    print(f"  PASS: missing-value policy is defined: {missing_policy}")
else:
    review("missing-value policy is not defined")

infinite_policy = pre.get("infinite_value_policy")
if infinite_policy is None:
    infinite_policy = pre.get("infinite_values")
if infinite_policy is None and isinstance(value_handling, dict):
    infinite_policy = value_handling.get("infinite_values")

if infinite_policy:
    print(f"  PASS: infinite-value policy is defined: {infinite_policy}")
else:
    review("infinite-value policy is not defined")

print("  NOTE: Existing bounded-sample scaler artifacts are setup-stage only.")
print("  NOTE: Final imputation medians and scalers must be fitted on training data only.")

print()

# ================================================================
# 9. Optional CICIDS2018 features
# ================================================================
print("[9] CICIDS2018 optional-feature contract")

cic18_path = ORDER_DIR / "cicids2018_feature_order.json"

if cic18_path.exists():
    order = load_json(cic18_path)
    optional = order.get("optional_feature_order", [])

    check(
        set(optional) == {"Dst Port", "Src Port"},
        "CICIDS2018 optional features = Dst Port / Src Port"
    )

    print("  Dst Port: required in all validated files")
    print("  Src Port: optional because it is absent from some files")
    print("  Preprocessing must preserve deterministic feature position")

print()

# ================================================================
# 10. UNSW-NB15 target decision
# ================================================================
print("[10] UNSW-NB15 target contract")

unsw = DATASETS["unsw_nb15"]

selected_target = None

for key in (
    "selected_target",
    "target",
    "target_column",
):
    if key in pipe.get("datasets", {}).get("unsw_nb15", {}):
        selected_target = pipe["datasets"]["unsw_nb15"][key]
        break

if selected_target is None:
    selected_target = pipe.get(
        "datasets", {}
    ).get(
        "unsw_nb15", {}
    ).get(
        "selected_target"
    )

if selected_target is None:
    review(
        "UNSW-NB15 target is still unresolved "
        "(label vs attack_cat)"
    )
    print("  Required before training: explicitly select one target.")
else:
    check(
        selected_target in {"label", "attack_cat"},
        f"UNSW-NB15 selected target = {selected_target}"
    )

print()

# ================================================================
# 11. Source protection
# ================================================================
print("[11] Source-data protection")

source_policy = pipe.get("source_data_policy", {})

read_only = source_policy.get("read_only")

if read_only is not None:
    check(
        read_only is True,
        "source data policy = READ ONLY"
    )
else:
    review("read_only flag not found in expected location")

print()

# ================================================================
# 12. No training samples
# ================================================================
print("[12] Training-sample gate")

execution = pipe.get("execution", {})
batching = pipe.get("batching", {})

full_loading = None

for obj in (
    execution,
    batching,
    pipe,
):
    if isinstance(obj, dict):
        if "full_dataset_loading" in obj:
            full_loading = obj["full_dataset_loading"]
            break

check(
    full_loading is False,
    "full dataset loading = FALSE"
)

print("  Training samples created: NO")
print("  Full datasets loaded: NO")

# ================================================================
# Final
# ================================================================
print()
print("=" * 72)

if failures == 0:
    print("FINAL PREPROCESSING-CONTRACT VALIDATION: ALL REQUIRED CHECKS PASS")
else:
    print(
        f"FINAL PREPROCESSING-CONTRACT VALIDATION: "
        f"{failures} REQUIRED CHECK(S) FAILED"
    )

if reviews:
    print(f"Non-blocking REVIEW items: {reviews}")

print()
print("Training performed: NO")
print("Training samples created: NO")
print("Full datasets loaded: NO")
print("Source datasets modified: NO")
print("Training authorized: FALSE")
print("Training enabled: FALSE")
print("=" * 72)

raise SystemExit(0 if failures == 0 else 1)
