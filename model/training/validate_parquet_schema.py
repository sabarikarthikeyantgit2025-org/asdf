import json
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(".")
CONFIG = ROOT / "model" / "config" / "training_pipeline_config.json"
ORDER_DIR = ROOT / "model" / "config" / "feature_orders"

DATASETS = {
    "cicids2017": {
        "directory": ROOT / "data" / "processed" / "cicids2017",
        "expected_files": 8,
        "targets": ["Label"],
    },
    "cicids2018": {
        "directory": ROOT / "data" / "processed" / "cicids2018",
        "expected_files": 10,
        "targets": ["Label"],
    },
    "ciciot2023": {
        "directory": ROOT / "data" / "processed" / "ciciot2023",
        "expected_files": 169,
        "targets": ["label"],
    },
    "unsw_nb15": {
        "directory": ROOT / "data" / "processed" / "unsw_nb15",
        "expected_files": 2,
        "targets": ["label", "attack_cat"],
    },
}

failures = 0


def check(condition, message):
    global failures
    if condition:
        print(f"  PASS: {message}")
    else:
        print(f"  FAIL: {message}")
        failures += 1


def load_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def find_value(obj, key):
    """Recursively find a configuration key without assuming its nesting."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            result = find_value(value, key)
            if result is not None:
                return result
    elif isinstance(obj, list):
        for value in obj:
            result = find_value(value, key)
            if result is not None:
                return result
    return None


print("=" * 70)
print("NEUROSHIELD PARQUET SCHEMA CONTRACT VALIDATION")
print("=" * 70)
print("Metadata/schema inspection only.")
print("Rows are NOT loaded.")
print("Training is NOT performed.")
print()

# ------------------------------------------------------------
# 1. Training gate
# ------------------------------------------------------------
print("[1] Training gate")

cfg = load_json(CONFIG)

check(
    cfg.get("training_enabled") is False,
    "training_enabled = FALSE"
)

check(
    cfg.get("training_authorized") is False,
    "training_authorized = FALSE"
)

full_dataset_loading = find_value(cfg, "full_dataset_loading")

check(
    full_dataset_loading is False,
    "full dataset loading = FALSE"
)

print()

# ------------------------------------------------------------
# 2. Feature-order contracts
# ------------------------------------------------------------
print("[2] Feature-order contracts")

orders = {}

for dataset in DATASETS:
    path = ORDER_DIR / f"{dataset}_feature_order.json"

    check(
        path.exists(),
        f"{dataset}: feature-order file exists"
    )

    if not path.exists():
        continue

    order = load_json(path)
    orders[dataset] = order

    numeric = order.get("numeric_feature_order", [])
    categorical = order.get("categorical_feature_order", [])
    optional = order.get("optional_feature_order", [])
    model_features = order.get("model_feature_order", [])

    check(
        len(numeric) == order.get("numeric_feature_count"),
        f"{dataset}: numeric count = {len(numeric)}"
    )

    check(
        len(categorical) == order.get("categorical_feature_count"),
        f"{dataset}: categorical count = {len(categorical)}"
    )

    check(
        len(optional) == order.get("optional_feature_count"),
        f"{dataset}: optional count = {len(optional)}"
    )

    check(
        len(model_features) == order.get("model_input_feature_count"),
        f"{dataset}: model feature count = {len(model_features)}"
    )

    check(
        len(numeric) == len(set(numeric)),
        f"{dataset}: no duplicate numeric features"
    )

    check(
        len(categorical) == len(set(categorical)),
        f"{dataset}: no duplicate categorical features"
    )

    check(
        len(optional) == len(set(optional)),
        f"{dataset}: no duplicate optional features"
    )

    check(
        set(numeric).isdisjoint(categorical)
        and set(numeric).isdisjoint(optional)
        and set(categorical).isdisjoint(optional),
        f"{dataset}: feature groups do not overlap"
    )

    expected_model = numeric + categorical + optional

    check(
        model_features == expected_model,
        f"{dataset}: model_feature_order matches numeric + categorical + optional"
    )

    print()

# ------------------------------------------------------------
# 3. Parquet schema inspection
# ------------------------------------------------------------
print("[3] Parquet schema inspection")

for dataset, spec in DATASETS.items():

    print()
    print(f"  {dataset}")

    directory = spec["directory"]
    files = sorted(directory.glob("*.parquet"))

    check(
        len(files) == spec["expected_files"],
        f"{dataset}: parquet file count = {len(files)}/{spec['expected_files']}"
    )

    if not files:
        continue

    order = orders[dataset]

    numeric = order["numeric_feature_order"]
    categorical = order["categorical_feature_order"]
    optional = order["optional_feature_order"]
    model_features = order["model_feature_order"]
    targets = spec["targets"]

    required = numeric + categorical

    all_required_present = True
    target_leakage = False
    duplicate_schema_columns = False

    for parquet_file in files:

        try:
            schema = pq.read_schema(parquet_file)
            columns = list(schema.names)
            column_set = set(columns)

            missing = [
                feature
                for feature in required
                if feature not in column_set
            ]

            if missing:
                all_required_present = False
                print(
                    f"    FAIL: {parquet_file.name}: "
                    f"missing required features: {missing}"
                )

            for target in targets:
                if target not in column_set:
                    all_required_present = False
                    print(
                        f"    FAIL: {parquet_file.name}: "
                        f"missing target: {target}"
                    )

            if set(model_features).intersection(targets):
                target_leakage = True

            if len(columns) != len(set(columns)):
                duplicate_schema_columns = True
                print(
                    f"    FAIL: {parquet_file.name}: "
                    "duplicate physical schema columns"
                )

        except Exception as exc:
            all_required_present = False
            print(
                f"    FAIL: {parquet_file.name}: "
                f"schema read error: {exc}"
            )

    check(
        all_required_present,
        f"{dataset}: required features and targets present in all files"
    )

    check(
        not target_leakage,
        f"{dataset}: no target leakage in model feature contract"
    )

    check(
        not duplicate_schema_columns,
        f"{dataset}: no duplicate physical schema columns"
    )

    if dataset == "cicids2018":
        print("    CICIDS2018 optional features:")

        for feature in optional:
            present_count = sum(
                1
                for parquet_file in files
                if feature in pq.read_schema(parquet_file).names
            )

            print(
                f"      {feature}: present in "
                f"{present_count}/{len(files)} files"
            )

        print(
            "      PASS: optional features may be absent; "
            "preprocessing must handle them deterministically"
        )

# ------------------------------------------------------------
# Final
# ------------------------------------------------------------
print()
print("=" * 70)

if failures == 0:
    print("PARQUET SCHEMA CONTRACT VALIDATION: ALL PASS")
else:
    print(
        f"PARQUET SCHEMA CONTRACT VALIDATION: "
        f"{failures} REQUIRED CHECK(S) FAILED"
    )

print()
print("Training performed: NO")
print("Training samples created: NO")
print("Full datasets loaded: NO")
print("Source datasets modified: NO")
print("Training authorized: FALSE")
print("Training enabled: FALSE")
print("=" * 70)

raise SystemExit(0 if failures == 0 else 1)
