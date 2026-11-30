import json
import math
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "data" / "splits"
OUTPUT = ROOT / "data" / "preprocessed"
ARTIFACTS = ROOT / "model" / "preprocessing" / "final_artifacts"
DESIGN = ROOT / "model" / "config" / "final_preprocessing_design.json"
MANIFEST = ARTIFACTS / "fit_provenance_manifest.json"

DATASETS = ("cicids2017", "cicids2018", "ciciot2023", "unsw_nb15")
PARTITIONS = ("train", "validation", "test")

failures = []
checks = 0

def check(condition, message):
    global checks
    checks += 1
    if condition:
        print("PASS:", message)
    else:
        print("FAIL:", message)
        failures.append(message)

def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def finite_list(values):
    return all(
        isinstance(v, (int, float)) and math.isfinite(v)
        for v in values
    )

def main():
    print("=" * 72)
    print("NEUROSHIELD STAGE 5 READ-ONLY OUTPUT VALIDATION")
    print("=" * 72)

    check(DESIGN.is_file(), "Final preprocessing design exists")
    check(MANIFEST.is_file(), "Fit provenance manifest exists")

    if not DESIGN.is_file() or not MANIFEST.is_file():
        print("Cannot continue without design and manifest.")
        sys.exit(1)

    design = load_json(DESIGN)
    manifest = load_json(MANIFEST)

    check(design.get("training_enabled") is False,
          "Design training_enabled = FALSE")
    check(design.get("training_authorized") is False,
          "Design training_authorized = FALSE")
    check(design.get("source_data_read_only") is True,
          "Source data read-only policy = TRUE")

    safety = design.get("safety", {})
    check(safety.get("model_training_authorized") is False,
          "Model training authorization = FALSE")
    check(safety.get("split_execution_authorized") is False,
          "Split execution authorization = FALSE")

    check(manifest.get("training_enabled") is False,
          "Manifest training_enabled = FALSE")
    check(manifest.get("training_authorized") is False,
          "Manifest training_authorized = FALSE")
    check(manifest.get("model_training_performed") is False,
          "Manifest model_training_performed = FALSE")
    check(manifest.get("source_data_read_only") is True,
          "Manifest source_data_read_only = TRUE")
    check(manifest.get("seed") == 42, "Manifest seed = 42")
    check(manifest.get("stage") == "5", "Manifest stage = 5")

    print("\n[1] Dataset and partition validation")

    total_files = 0
    total_rows = 0

    for dataset in DATASETS:
        print(f"\n--- {dataset} ---")

        spec = design.get("datasets", {}).get(dataset)
        recorded = manifest.get("datasets", {}).get(dataset)

        check(isinstance(spec, dict), f"{dataset}: design specification exists")
        check(isinstance(recorded, dict), f"{dataset}: manifest entry exists")

        if not isinstance(spec, dict) or not isinstance(recorded, dict):
            continue

        numeric = list(spec.get("numeric_feature_order", []))
        categorical = list(spec.get("categorical_feature_order", []))
        optional = list(spec.get("optional_feature_order", []))
        model_order = list(spec.get("model_feature_order", []))
        target = spec.get("target_column")
        expected_features = spec.get("expected_feature_count")

        check(len(model_order) == expected_features,
              f"{dataset}: feature count matches design")
        check(len(model_order) == len(set(model_order)),
              f"{dataset}: no duplicate model features")
        check(set(model_order) == set(numeric + categorical + optional),
              f"{dataset}: feature groups match model order")
        check(target not in model_order,
              f"{dataset}: target excluded from model features")

        expected_columns = model_order + [target, "__ns_row_id"]

        dataset_files = 0
        dataset_rows = 0

        for partition in PARTITIONS:
            source_dir = SPLITS / dataset / partition
            output_dir = OUTPUT / dataset / partition

            source_files = sorted(source_dir.rglob("*.parquet")) if source_dir.is_dir() else []
            output_files = sorted(output_dir.rglob("*.parquet")) if output_dir.is_dir() else []

            check(bool(source_files),
                  f"{dataset}/{partition}: source Parquet files exist")
            check(len(source_files) == len(output_files),
                  f"{dataset}/{partition}: source/output file counts match")

            expected_partition_rows = recorded.get("partitions", {}).get(partition)
            source_partition_rows = 0
            output_partition_rows = 0

            expected_output_paths = set()

            for source_file in source_files:
                relative = source_file.relative_to(source_dir)
                output_file = output_dir / (str(relative) + ".preprocessed.parquet")
                expected_output_paths.add(output_file.resolve())

                try:
                    source_pf = pq.ParquetFile(source_file)
                    output_pf = pq.ParquetFile(output_file)

                    source_rows = source_pf.metadata.num_rows
                    output_rows = output_pf.metadata.num_rows

                    source_partition_rows += source_rows
                    output_partition_rows += output_rows
                    dataset_files += 1

                    check(source_rows == output_rows,
                          f"{dataset}/{partition}/{source_file.name}: row count preserved")

                    schema = output_pf.schema_arrow
                    names = schema.names

                    check(names == expected_columns,
                          f"{dataset}/{partition}/{source_file.name}: exact output column order")

                    if names == expected_columns:
                        for col in numeric + optional:
                            check(schema.field(col).type == pa.float32(),
                                  f"{dataset}/{partition}/{source_file.name}: {col} is float32")

                        for col in categorical:
                            check(schema.field(col).type == pa.int32(),
                                  f"{dataset}/{partition}/{source_file.name}: {col} is int32")

                        check(schema.field(target).type == source_pf.schema_arrow.field(target).type,
                              f"{dataset}/{partition}/{source_file.name}: target type preserved")

                        check(schema.field("__ns_row_id").type == pa.string(),
                              f"{dataset}/{partition}/{source_file.name}: row ID is string")

                    output_partition_rows += 0

                except Exception as exc:
                    check(False,
                          f"{dataset}/{partition}/{source_file.name}: readable matching output ({exc})")

            actual_output_paths = {p.resolve() for p in output_files}
            check(actual_output_paths == expected_output_paths,
                  f"{dataset}/{partition}: no missing or unexpected output files")

            check(source_partition_rows == expected_partition_rows,
                  f"{dataset}/{partition}: source rows match manifest")
            check(output_partition_rows == expected_partition_rows,
                  f"{dataset}/{partition}: output rows match manifest")

            print(
                f"  {partition}: files={len(source_files)}, "
                f"source_rows={source_partition_rows:,}, "
                f"output_rows={output_partition_rows:,}"
            )

            total_rows += output_partition_rows

        total_files += dataset_files

        check(
            recorded.get("training_rows_scanned_for_sampling")
            == recorded.get("partitions", {}).get("train"),
            f"{dataset}: statistics sampling scanned training partition only"
        )

        check(
            recorded.get("statistics_sample_rows", 0) <= 100000,
            f"{dataset}: statistics sample does not exceed 100,000 rows"
        )

        check(
            recorded.get("warnings") == [],
            f"{dataset}: manifest contains no preprocessing warnings"
        )

        print(f"  Dataset output files: {dataset_files}")
        print(f"  Dataset output rows: {sum(recorded['partitions'].values()):,}")

    print("\n[2] Dataset artifact validation")

    for dataset in DATASETS:
        print(f"\n--- {dataset} artifacts ---")

        spec = design["datasets"][dataset]
        directory = ARTIFACTS / dataset

        numeric = list(spec["numeric_feature_order"])
        categorical = list(spec["categorical_feature_order"])
        optional = list(spec.get("optional_feature_order", []))
        fit_numeric = numeric + [c for c in optional if c not in numeric]

        required = (
            "training_medians.json",
            "categorical_vocabularies.json",
            "robust_scaler.json",
            "feature_order_snapshot.json",
        )

        for filename in required:
            check((directory / filename).is_file(),
                  f"{dataset}: {filename} exists")

        if not all((directory / name).is_file() for name in required):
            continue

        medians = load_json(directory / "training_medians.json")
        vocab = load_json(directory / "categorical_vocabularies.json")
        scaler = load_json(directory / "robust_scaler.json")
        snapshot = load_json(directory / "feature_order_snapshot.json")

        check(medians.get("dataset") == dataset,
              f"{dataset}: median artifact identity")
        check(medians.get("statistics_rows", 0) <= 100000,
              f"{dataset}: median sample limit")
        check(set(medians.get("medians", {}).keys()) == set(fit_numeric),
              f"{dataset}: median feature keys match fitted numeric features")
        check(finite_list(list(medians.get("medians", {}).values())),
              f"{dataset}: medians are finite")

        check(set(vocab.keys()) == set(categorical),
              f"{dataset}: categorical vocabulary keys match design")

        vocab_valid = True
        for column, mapping in vocab.items():
            if not isinstance(mapping, dict) or mapping.get("__NS_UNKNOWN__") != 0:
                vocab_valid = False
                continue
            values = list(mapping.values())
            if not all(isinstance(v, int) for v in values):
                vocab_valid = False
            if len(values) != len(set(values)):
                vocab_valid = False

        check(vocab_valid, f"{dataset}: categorical vocabulary indices are valid")

        check(scaler.get("dataset") == dataset,
              f"{dataset}: scaler dataset identity")
        check(scaler.get("feature_order") == fit_numeric,
              f"{dataset}: scaler feature order")
        check(len(scaler.get("center", [])) == len(fit_numeric),
              f"{dataset}: scaler center dimensions")
        check(len(scaler.get("scale", [])) == len(fit_numeric),
              f"{dataset}: scaler scale dimensions")
        check(finite_list(scaler.get("center", [])),
              f"{dataset}: scaler centers are finite")
        check(finite_list(scaler.get("scale", [])),
              f"{dataset}: scaler scales are finite and numeric")

        check(
            all(v > 0 for v in scaler.get("scale", [])),
            f"{dataset}: scaler scales are positive"
        )

        check(snapshot.get("numeric") == numeric,
              f"{dataset}: snapshot numeric feature order")
        check(snapshot.get("categorical") == categorical,
              f"{dataset}: snapshot categorical feature order")
        check(snapshot.get("optional") == optional,
              f"{dataset}: snapshot optional feature order")
        check(snapshot.get("model_feature_order") == spec["model_feature_order"],
              f"{dataset}: snapshot model feature order")
        check(snapshot.get("target") == spec["target_column"],
              f"{dataset}: snapshot target column")

    print("\n[3] Final output totals")

    actual_files = sum(
        1 for dataset in DATASETS
        for partition in PARTITIONS
        for _ in (OUTPUT / dataset / partition).rglob("*.parquet")
    )

    check(actual_files == 564, "Exactly 564 preprocessed Parquet files exist")
    check(total_rows == 66007938, "Total preprocessed rows = 66,007,938")

    print(f"\nFiles checked: {total_files}")
    print(f"Output files found: {actual_files}")
    print(f"Output rows recorded: {total_rows:,}")
    print(f"Checks performed: {checks}")
    print(f"Failures: {len(failures)}")

    print("\n" + "=" * 72)
    if failures:
        print("STAGE 5 VALIDATION: FAILED")
        for failure in failures:
            print(" -", failure)
        sys.exit(1)

    print("STAGE 5 METADATA AND ARTIFACT VALIDATION: ALL PASS")
    print("Training remains disabled and unauthorized.")
    print("No model training was performed.")
    print("=" * 72)

if __name__ == "__main__":
    main()
