from pathlib import Path
import json

ROOT = Path.cwd()
CONFIG = ROOT / "model/config/training_pipeline_config.json"
OUT_JSON = ROOT / "model/config/streaming_split_design.json"
OUT_MD = ROOT / "model/reports/streaming_split_design.md"

config = json.loads(CONFIG.read_text(encoding="utf-8-sig"))

def find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            result = find_key(value, key)
            if result is not None:
                return result
    elif isinstance(obj, list):
        for value in obj:
            result = find_key(value, key)
            if result is not None:
                return result
    return None

if config.get("training_enabled") is not False:
    raise SystemExit("STOP: training_enabled must remain false.")

if config.get("training_authorized") is not False:
    raise SystemExit("STOP: training_authorized must remain false.")

if find_key(config, "full_dataset_loading") is not False:
    raise SystemExit("STOP: full_dataset_loading must remain false.")

seed = config.get("random_seed", config.get("seed", 42))
if seed != 42:
    raise SystemExit(f"STOP: expected seed 42, found {seed!r}.")

design = {
    "project": "NeuroShield",
    "design_version": "1.0",
    "status": "DESIGN_ONLY_NOT_EXECUTED",
    "random_seed": 42,
    "training_enabled": False,
    "training_authorized": False,
    "full_dataset_loading": False,
    "source_data_policy": "READ_ONLY",
    "execution_policy": {
        "read_parquet_in_batches": True,
        "maximum_batch_rows": 50000,
        "materialize_split_parquet": False,
        "create_training_samples": False,
        "load_full_dataset_into_memory": False,
        "fit_preprocessing_on_training_partition_only": True,
        "test_partition_used_for_model_selection": False
    },
    "row_assignment_algorithm": {
        "name": "seeded_file_relative_row_hash",
        "version": 1,
        "identity": [
            "dataset_id",
            "normalized_relative_source_file_path",
            "zero_based_row_ordinal"
        ],
        "description": (
            "Use a deterministic seeded hash of each row identity to assign "
            "a partition. Assignment must be independent of batch boundaries "
            "and must remain stable across repeated runs."
        ),
        "batch_independent": True,
        "requires_row_index_persistence": False,
        "stratification": (
            "Not guaranteed by hash assignment. Audit per-class counts and "
            "class representation in every partition during a later "
            "streaming validation pass."
        )
    },
    "datasets": {
        "cicids2017": {
            "strategy": "deterministic_row_hash",
            "train_fraction": 0.70,
            "validation_fraction": 0.15,
            "test_fraction": 0.15,
            "partition_boundaries": {
                "train": "[0.00, 0.70)",
                "validation": "[0.70, 0.85)",
                "test": "[0.85, 1.00)"
            }
        },
        "cicids2018": {
            "strategy": "deterministic_row_hash",
            "train_fraction": 0.70,
            "validation_fraction": 0.15,
            "test_fraction": 0.15,
            "partition_boundaries": {
                "train": "[0.00, 0.70)",
                "validation": "[0.70, 0.85)",
                "test": "[0.85, 1.00)"
            }
        },
        "ciciot2023": {
            "strategy": "deterministic_row_hash",
            "train_fraction": 0.70,
            "validation_fraction": 0.15,
            "test_fraction": 0.15,
            "partition_boundaries": {
                "train": "[0.00, 0.70)",
                "validation": "[0.70, 0.85)",
                "test": "[0.85, 1.00)"
            },
            "balanced_sample_usage": "NOT_AUTHORIZED"
        },
        "unsw_nb15": {
            "strategy": "preserve_provided_train_test",
            "training_source": "provided training partition",
            "test_source": "provided testing partition",
            "training_partition_fraction": 0.85,
            "validation_fraction_of_original_training": 0.15,
            "test_fraction_of_original_training": 0.0,
            "test_policy": "Preserve provided test partition unchanged.",
            "training_subsplit": {
                "train": "hash bucket [0.15, 1.00)",
                "validation": "hash bucket [0.00, 0.15)"
            },
            "selected_target": "attack_cat"
        }
    },
    "required_streaming_audits": [
        "source file inventory and deterministic file ordering",
        "row counts per source file and per partition",
        "partition proportions and count reconciliation",
        "per-class counts per partition",
        "missing and absent classes per partition",
        "duplicate row-identity detection",
        "no overlap between partitions",
        "UNSW provided test partition remains untouched",
        "repeat-run assignment reproducibility",
        "source files remain unchanged"
    ],
    "preprocessing_rules": {
        "missing_value_medians": "Fit using training partition only.",
        "infinite_values": "Convert positive and negative infinity to missing before imputation.",
        "scaling": "Fit RobustScaler using training partition only.",
        "categorical_vocabularies": "Fit using training partition only; define unknown-category handling.",
        "feature_order": "Use existing fixed feature-order specifications.",
        "test_partition": "Never use for fitting or model selection."
    },
    "important_limitations": [
        "Hash partitioning is approximately proportional, not guaranteed to produce exact percentages.",
        "Hash partitioning is not inherently stratified.",
        "Class coverage and distribution must be checked before any training authorization.",
        "No reliable sequence grouping has been established; do not create artificial LSTM sequences."
    ]
}

OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
OUT_MD.parent.mkdir(parents=True, exist_ok=True)

OUT_JSON.write_text(json.dumps(design, indent=2), encoding="utf-8")

md = """# NeuroShield Deterministic Streaming Split Design

**Status:** DESIGN ONLY — NOT EXECUTED

## Dataset partition plan

| Dataset | Training | Validation | Test |
|---|---:|---:|---:|
| CICIDS2017 | 70% | 15% | 15% |
| CICIDS2018 | 70% | 15% | 15% |
| CICIoT2023 | 70% | 15% | 15% |
| UNSW-NB15 | 85% of provided training set | 15% of provided training set | Original provided test set |

## Assignment method

Use a deterministic hash based on dataset ID, normalized relative source-file path,
and zero-based row ordinal. Assignment must be independent of batch boundaries.
The three CIC datasets use buckets [0,.70), [.70,.85), and [.85,1.00).
UNSW-NB15 reserves [.00,.15) of its original training partition for validation
and uses [.15,1.00) for training. Its provided test partition remains untouched.

## Streaming constraints

- Maximum batch size: 50,000 rows.
- Never load a complete dataset into memory.
- Do not materialize split files at this design stage.
- Keep original Parquet files read-only.
- Audit class distribution and class coverage in each partition.
- Verify counts, disjointness, reproducibility, and source integrity.

## Preprocessing constraints

- Fit missing-value medians on the training partition only.
- Replace infinities with missing values before imputation.
- Fit RobustScaler on the training partition only.
- Fit categorical vocabularies on training data only.
- Preserve existing fixed feature ordering.
- Never use test data for fitting or model selection.

## Important limitations

Hash assignment is approximate rather than exact and is not inherently stratified.
Class distribution and rare-class coverage must pass a separate audit before training
can be considered. No artificial temporal sequences are permitted.

## Safety status

- Training enabled: FALSE
- Training authorized: FALSE
- Parquet rows read: NO
- Split files created: NO
- Training samples created: NO
- Source data modified: NO
"""
OUT_MD.write_text(md, encoding="utf-8")

print("STREAMING SPLIT DESIGN CREATED")
print("JSON:", OUT_JSON)
print("REPORT:", OUT_MD)
print("Seed:", seed)
print("Batch limit:", design["execution_policy"]["maximum_batch_rows"])
print("Training enabled:", design["training_enabled"])
print("Training authorized:", design["training_authorized"])
print("Parquet rows read: NO")
print("Split files created: NO")
print("Training samples created: NO")
