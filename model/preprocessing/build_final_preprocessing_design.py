import json
from pathlib import Path

root = Path(".")
orders_dir = root / "model/config/feature_orders"

datasets = {
    "cicids2017": ("Label", 78),
    "cicids2018": ("Label", 79),
    "ciciot2023": ("label", 46),
    "unsw_nb15": ("attack_cat", 34)
}

config = {
    "project": "NeuroShield",
    "design_version": "1.0",
    "status": "DESIGN_ONLY_NOT_EXECUTED",
    "random_seed": 42,
    "training_enabled": False,
    "training_authorized": False,
    "parquet_rows_read": False,
    "training_samples_created": False,
    "preprocessing_executed": False,
    "source_data_read_only": True,
    "maximum_batch_rows": 50000,
    "full_dataset_loading": False,
    "streaming": {
        "reader": "PyArrow ParquetFile.iter_batches",
        "maximum_batch_rows": 50000,
        "full_parquet_to_pandas_conversion": False,
        "full_dataset_tensor": False,
        "deterministic_across_batch_sizes": True
    },
    "numeric_processing": {
        "infinity_handling": "Replace positive and negative infinity with missing values",
        "missing_value_imputation": "Training-partition median",
        "all_missing_training_feature": "Use deterministic zero fallback and record warning",
        "scaler": "RobustScaler",
        "scaler_fit_partition": "training_only",
        "maximum_statistics_sample_rows": 100000,
        "sample_identity": "SHA-256 of seed, dataset ID, normalized relative source path, and zero-based source row ordinal"
    },
    "categorical_processing": {
        "vocabulary_fit_partition": "training_only",
        "unknown_category_policy": "Reserved unknown token",
        "unknown_category_index": 0,
        "vocabulary_order": "Deterministic lexical order after reserved token"
    },
    "feature_contract": {
        "fixed_feature_order_required": True,
        "target_separated_before_transformation": True,
        "target_as_input_feature_prohibited": True,
        "missing_optional_columns": "Insert missing values before training-only imputation"
    },
    "partition_transform_policy": {
        "training": "Transform using training-fitted artifacts",
        "validation": "Transform only; never fit",
        "testing": "Transform only; never fit",
        "test_data_model_selection_prohibited": True
    },
    "artifact_policy": {
        "directory": "model/preprocessing/final_artifacts",
        "required_artifacts": [
            "training_medians",
            "categorical_vocabularies",
            "robust_scalers",
            "feature_order_snapshot",
            "fit_provenance_manifest"
        ],
        "setup_stage_scalers_are_final": False
    },
    "safety": {
        "split_execution_authorized": False,
        "model_training_authorized": False
    },
    "datasets": {}
}

for name, (target, expected) in datasets.items():
    path = orders_dir / f"{name}_feature_order.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing feature-order file: {path}")

    order = json.loads(path.read_text(encoding="utf-8-sig"))
    numeric = order.get("numeric_feature_order", [])
    categorical = order.get("categorical_feature_order", [])
    optional = order.get("optional_feature_order", [])
    model = order.get("model_feature_order", [])

    if len(model) != expected:
        raise ValueError(f"{name}: expected {expected} features, found {len(model)}")

    config["datasets"][name] = {
        "target_column": target,
        "feature_order_file": str(path).replace("\\", "/"),
        "numeric_feature_count": len(numeric),
        "categorical_feature_count": len(categorical),
        "optional_feature_count": len(optional),
        "model_feature_count": len(model),
        "expected_feature_count": expected,
        "numeric_feature_order": numeric,
        "categorical_feature_order": categorical,
        "optional_feature_order": optional,
        "model_feature_order": model
    }

out = root / "model/config/final_preprocessing_design.json"
out.write_text(json.dumps(config, indent=4) + "\n", encoding="utf-8")

report = """# NeuroShield Final Preprocessing Implementation Design

Status: DESIGN ONLY — NOT EXECUTED

- Training disabled and unauthorized.
- No Parquet rows read.
- No preprocessing executed.
- Maximum batch size: 50,000.
- Reader: PyArrow ParquetFile.iter_batches.
- Numeric infinity values become missing.
- Imputation medians fitted on training partition only.
- RobustScaler fitted on training partition only.
- Statistics use a deterministic bounded sample, maximum 100,000 rows.
- Categorical vocabularies fitted on training partition only.
- Unknown categories use a reserved token.
- Fixed feature order and target separation are mandatory.
- Validation and testing are transform-only.
- Existing setup-stage scalers are not final training-fitted scalers.
- Original datasets remain read-only.

This is a design specification, not permission to execute preprocessing or training.
"""
(root / "model/reports/final_preprocessing_design.md").write_text(report, encoding="utf-8")

print("FINAL PREPROCESSING DESIGN CREATED")
print("Datasets:", len(config["datasets"]))
print("Training enabled:", config["training_enabled"])
print("Training authorized:", config["training_authorized"])
print("Parquet rows read: NO")
print("Preprocessing executed: NO")
print("Configuration:", out.resolve())
