import json
from pathlib import Path
import pandas as pd

ROOT = Path("data/processed")
OUT = Path("model/config/feature_orders")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42

DATASETS = {
    "cicids2017": {
        "path": ROOT / "cicids2017",
        "targets": ["Label"],
        "excluded": [],
        "categorical": [],
        "optional": [],
    },
    "cicids2018": {
        "path": ROOT / "cicids2018",
        "targets": ["Label"],
        "excluded": ["Flow ID", "Src IP", "Dst IP", "Timestamp"],
        "categorical": ["Protocol"],
        "optional": ["Src Port", "Dst Port"],
    },
    "ciciot2023": {
        "path": ROOT / "ciciot2023",
        "targets": ["label"],
        "excluded": [],
        "categorical": [],
        "optional": [],
    },
    "unsw_nb15": {
        "path": ROOT / "unsw_nb15",
        "targets": ["label", "attack_cat"],
        "excluded": [],
        "categorical": ["proto", "service", "state"],
        "optional": [],
    },
}


def sorted_files(path):
    return sorted(path.glob("*.parquet"))


def inspect_columns(files):
    ordered_union = []
    seen = set()
    schemas = {}

    for file in files:
        df = pd.read_parquet(file, engine="pyarrow")
        cols = list(df.columns)
        schemas[file.name] = cols

        for col in cols:
            if col not in seen:
                seen.add(col)
                ordered_union.append(col)

    return ordered_union, schemas


def main():
    print("=" * 70)
    print("NEUROSHIELD FIXED FEATURE-ORDER GENERATION")
    print("=" * 70)

    all_reports = {}

    for name, cfg in DATASETS.items():
        print("\n" + "-" * 70)
        print(name.upper())
        print("-" * 70)

        files = sorted_files(cfg["path"])

        if not files:
            raise RuntimeError(f"No parquet files found: {cfg['path']}")

        union, schemas = inspect_columns(files)

        targets = set(cfg["targets"])
        excluded = set(cfg["excluded"])
        categorical = set(cfg["categorical"])
        optional = set(cfg["optional"])

        # Any target must never enter the model input.
        for target in targets:
            if target not in union:
                raise RuntimeError(
                    f"{name}: required target column missing: {target}"
                )

        # Determine available input columns.
        candidates = [
            c for c in union
            if c not in targets
            and c not in excluded
        ]

        numeric = []
        categorical_present = []

        # Inspect representative dtypes across files.
        dtype_map = {}

        for file in files:
            df = pd.read_parquet(file)
            for col in df.columns:
                dtype_map.setdefault(col, set()).add(str(df[col].dtype))

        for col in candidates:
            if col in categorical:
                categorical_present.append(col)
            else:
                # Numeric features are required for the numeric branch.
                dtypes = dtype_map.get(col, set())

                numeric_types = (
                    "int8", "int16", "int32", "int64",
                    "uint8", "uint16", "uint32", "uint64",
                    "float16", "float32", "float64"
                )

                if any(
                    any(t in dtype for t in numeric_types)
                    for dtype in dtypes
                ):
                    numeric.append(col)
                else:
                    raise RuntimeError(
                        f"{name}: non-numeric unexpected feature "
                        f"requires explicit handling: {col} -> {dtypes}"
                    )

        # Verify required categorical columns.
        missing_categorical = [
            c for c in categorical
            if c not in union
        ]

        if missing_categorical:
            raise RuntimeError(
                f"{name}: required categorical columns missing: "
                f"{missing_categorical}"
            )

        # Optional columns are included only if present.
        optional_present = [
            c for c in optional
            if c in union
            and c not in targets
            and c not in excluded
        ]

        # Fixed deterministic ordering.
        numeric = sorted(numeric)
        categorical_present = sorted(categorical_present)
        optional_present = sorted(optional_present)

        # Remove optional columns from numeric list so they can be
        # explicitly documented.
        numeric = [
            c for c in numeric
            if c not in optional_present
        ]

        model_feature_order = (
            numeric
            + categorical_present
            + optional_present
        )

        # Verify no duplicates.
        if len(model_feature_order) != len(set(model_feature_order)):
            raise RuntimeError(
                f"{name}: duplicate feature detected in final order"
            )

        # Verify target leakage.
        leakage = sorted(
            set(model_feature_order).intersection(targets)
        )

        if leakage:
            raise RuntimeError(
                f"{name}: TARGET LEAKAGE DETECTED: {leakage}"
            )

        # Verify every selected feature appears in every file,
        # except explicitly optional fields.
        required_features = set(numeric) | set(categorical_present)

        missing_by_file = {}

        for filename, cols in schemas.items():
            missing = sorted(required_features - set(cols))

            if missing:
                missing_by_file[filename] = missing

        if missing_by_file:
            raise RuntimeError(
                f"{name}: required features missing from files: "
                f"{missing_by_file}"
            )

        result = {
            "project": "NeuroShield",
            "version": "1.0",
            "dataset": name,
            "random_seed": SEED,
            "source_directory": str(cfg["path"]),
            "target_columns": cfg["targets"],
            "excluded_columns": cfg["excluded"],
            "numeric_feature_order": numeric,
            "categorical_feature_order": categorical_present,
            "optional_feature_order": optional_present,
            "model_feature_order": model_feature_order,
            "numeric_feature_count": len(numeric),
            "categorical_feature_count": len(categorical_present),
            "optional_feature_count": len(optional_present),
            "model_input_feature_count": len(model_feature_order),
            "file_count": len(files),
            "files": [f.name for f in files],
            "schema_validation": {
                "required_features_present_in_all_files": True,
                "target_leakage_detected": False,
                "duplicate_features_detected": False
            }
        }

        output = OUT / f"{name}_feature_order.json"

        output.write_text(
            json.dumps(result, indent=2),
            encoding="utf-8"
        )

        all_reports[name] = result

        print(f"Files inspected: {len(files)}")
        print(f"Numeric features: {len(numeric)}")
        print(f"Categorical features: {len(categorical_present)}")
        print(f"Optional features: {len(optional_present)}")
        print(f"Final model input features: {len(model_feature_order)}")
        print(f"Feature-order file: {output}")

    master = OUT / "feature_order_generation_report.json"
    master.write_text(
        json.dumps(all_reports, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("FEATURE-ORDER GENERATION COMPLETE")
    print("=" * 70)
    print(f"Master report: {master}")
    print("Source datasets modified: NO")
    print("Training samples created: NO")
    print("Training performed: NO")


if __name__ == "__main__":
    main()
