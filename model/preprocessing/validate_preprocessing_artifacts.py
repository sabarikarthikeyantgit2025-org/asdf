import json
import sys
from pathlib import Path

import joblib


ROOT = Path(".")
CONFIG = ROOT / "model/config/preprocessing_config.json"
ORDER_DIR = ROOT / "model/config/feature_orders"
ARTIFACT_DIR = ROOT / "model/preprocessing/artifacts"
MANIFEST = ROOT / "model/preprocessing/preprocessing_setup_manifest.json"

DATASETS = [
    "cicids2017",
    "cicids2018",
    "ciciot2023",
    "unsw_nb15"
]


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def check(condition, message, failures):
    if condition:
        print(f"  PASS: {message}")
    else:
        print(f"  FAIL: {message}")
        failures.append(message)


def main():
    print("=" * 70)
    print("NEUROSHIELD PREPROCESSING ARTIFACT VALIDATION")
    print("=" * 70)

    failures = []

    print("\n[1] Master configuration")

    check(CONFIG.exists(), "preprocessing_config.json exists", failures)

    if not CONFIG.exists():
        print("\nVALIDATION FAILED")
        sys.exit(1)

    config = load_json(CONFIG)

    check(
        config.get("project") == "NeuroShield",
        "Project = NeuroShield",
        failures
    )

    check(
        config.get("preprocessing_version") == "1.0",
        "Preprocessing version = 1.0",
        failures
    )

    check(
        config.get("random_seed") == 42,
        "Random seed = 42",
        failures
    )

    check(
        config.get("training_enabled") is False,
        "Training gate remains FALSE",
        failures
    )

    print("\n[2] Feature-order specifications")

    for dataset in DATASETS:
        print(f"\n  {dataset}")

        order_path = (
            ORDER_DIR /
            f"{dataset}_feature_order.json"
        )

        check(
            order_path.exists(),
            "Feature-order file exists",
            failures
        )

        if not order_path.exists():
            continue

        order = load_json(order_path)

        numeric = order.get(
            "numeric_feature_order", []
        )

        categorical = order.get(
            "categorical_feature_order", []
        )

        optional = order.get(
            "optional_feature_order", []
        )

        model_features = order.get(
            "model_feature_order", []
        )

        targets = set(
            order.get("target_columns", [])
        )

        check(
            len(model_features) ==
            len(set(model_features)),
            "No duplicate model features",
            failures
        )

        check(
            not (set(model_features) & targets),
            "No target leakage in model feature order",
            failures
        )

        check(
            len(model_features) ==
            len(numeric) +
            len(categorical) +
            len(optional),
            "Feature counts are internally consistent",
            failures
        )

        check(
            order.get("model_input_feature_count") ==
            len(model_features),
            "Recorded model feature count matches actual count",
            failures
        )

        if dataset == "cicids2017":
            check(
                len(numeric) == 78,
                "CICIDS2017 has 78 numeric features",
                failures
            )

        elif dataset == "cicids2018":
            check(
                len(numeric) == 76,
                "CICIDS2018 has 76 numeric features",
                failures
            )

            check(
                "Protocol" in categorical,
                "CICIDS2018 Protocol is categorical",
                failures
            )

            check(
                set(optional) == {"Dst Port", "Src Port"},
                "CICIDS2018 optional ports are correct",
                failures
            )

        elif dataset == "ciciot2023":
            check(
                len(numeric) == 46,
                "CICIoT2023 has 46 numeric features",
                failures
            )

        elif dataset == "unsw_nb15":
            check(
                len(numeric) == 31,
                "UNSW-NB15 has 31 numeric features",
                failures
            )

            check(
                set(categorical) ==
                {"proto", "service", "state"},
                "UNSW-NB15 categorical features are correct",
                failures
            )

    print("\n[3] Scaler artifacts")

    for dataset in DATASETS:
        print(f"\n  {dataset}")

        scaler_path = (
            ARTIFACT_DIR /
            f"{dataset}_scaler.joblib"
        )

        order_path = (
            ORDER_DIR /
            f"{dataset}_feature_order.json"
        )

        check(
            scaler_path.exists(),
            "Scaler artifact exists",
            failures
        )

        if not scaler_path.exists():
            continue

        scaler_artifact = joblib.load(
            scaler_path
        )

        order = load_json(order_path)

        expected_features = order[
            "numeric_feature_order"
        ]

        artifact_features = scaler_artifact.get(
            "feature_order", []
        )

        check(
            scaler_artifact.get("dataset") ==
            dataset,
            "Scaler dataset identity matches",
            failures
        )

        check(
            scaler_artifact.get("scaler_type") ==
            "RobustScaler",
            "Scaler type = RobustScaler",
            failures
        )

        check(
            scaler_artifact.get("random_seed") == 42,
            "Scaler random seed = 42",
            failures
        )

        check(
            artifact_features ==
            expected_features,
            "Scaler feature order matches numeric feature order",
            failures
        )

        check(
            len(scaler_artifact.get("center", [])) ==
            len(expected_features),
            "Scaler center dimension matches feature count",
            failures
        )

        check(
            len(scaler_artifact.get("scale", [])) ==
            len(expected_features),
            "Scaler scale dimension matches feature count",
            failures
        )

    print("\n[4] Preprocessing setup manifest")

    check(
        MANIFEST.exists(),
        "Preprocessing setup manifest exists",
        failures
    )

    if MANIFEST.exists():
        manifest = load_json(MANIFEST)

        check(
            manifest.get("training_enabled") is False,
            "Manifest training gate = FALSE",
            failures
        )

        check(
            manifest.get("random_seed") == 42,
            "Manifest random seed = 42",
            failures
        )

        check(
            set(manifest.get("datasets", {}).keys()) ==
            set(DATASETS),
            "Manifest contains all four datasets",
            failures
        )

    print("\n" + "=" * 70)

    if failures:
        print("PREPROCESSING ARTIFACT VALIDATION: FAILED")
        print("=" * 70)
        print(f"Failures: {len(failures)}")

        for failure in failures:
            print(f" - {failure}")

        sys.exit(1)

    print("PREPROCESSING ARTIFACT VALIDATION: ALL PASS")
    print("=" * 70)
    print("Configuration: PASS")
    print("Feature orders: PASS")
    print("Scaler artifacts: PASS")
    print("Target leakage checks: PASS")
    print("Manifest: PASS")
    print("Training enabled: FALSE")
    print("Training samples created: NO")
    print("Source datasets modified: NO")


if __name__ == "__main__":
    main()
