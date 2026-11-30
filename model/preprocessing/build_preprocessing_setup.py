import json
import hashlib
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import RobustScaler
import joblib


ROOT = Path(".")
CONFIG_PATH = ROOT / "model/config/preprocessing_config.json"
ORDER_DIR = ROOT / "model/config/feature_orders"
ARTIFACT_DIR = ROOT / "model/preprocessing/artifacts"
REPORT_DIR = ROOT / "model/reports"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_parquet_files(dataset_path):
    return sorted(dataset_path.glob("*.parquet"))


def validate_feature_order(dataset, order):
    targets = set(order["target_columns"])
    model_features = order["model_feature_order"]

    if len(model_features) != len(set(model_features)):
        raise RuntimeError(
            f"{dataset}: duplicate feature in feature-order specification"
        )

    leakage = sorted(set(model_features) & targets)

    if leakage:
        raise RuntimeError(
            f"{dataset}: target leakage detected: {leakage}"
        )

    return True


def inspect_schema(dataset, files, order):
    required = set(
        order["numeric_feature_order"]
        + order["categorical_feature_order"]
    )

    optional = set(order["optional_feature_order"])

    results = []

    for file in files:
        df = pd.read_parquet(file)

        missing_required = sorted(required - set(df.columns))
        if missing_required:
            raise RuntimeError(
                f"{dataset}: {file.name} missing required features: "
                f"{missing_required}"
            )

        present_optional = sorted(optional & set(df.columns))

        target_missing = [
            t for t in order["target_columns"]
            if t not in df.columns
        ]

        if target_missing:
            raise RuntimeError(
                f"{dataset}: {file.name} missing target columns: "
                f"{target_missing}"
            )

        results.append({
            "file": file.name,
            "rows": int(len(df)),
            "required_features_present": True,
            "optional_features_present": present_optional,
            "target_columns_present": True
        })

    return results


def fit_numeric_scaler(dataset, files, numeric_features):
    """
    Memory-conscious two-pass RobustScaler fitting.

    Pass 1:
      Read numeric data and collect a bounded deterministic sample.

    Pass 2:
      Fit RobustScaler on the deterministic sample.

    This avoids loading the entire dataset into RAM.
    """

    if not numeric_features:
        return None, 0

    sample_parts = []
    total_seen = 0

    MAX_SAMPLE_ROWS = 200_000

    for file in files:
        cols = numeric_features

        for chunk in pd.read_parquet(
            file,
            columns=cols,
            engine="pyarrow"
        ).groupby(np.arange(len(pd.read_parquet(file, columns=cols))) // 50000):
            # This branch is intentionally not used.
            # Kept out of production path.
            pass

    # Deterministic reservoir-like sampling by file and row stride.
    for file_index, file in enumerate(files):
        df = pd.read_parquet(
            file,
            columns=numeric_features,
            engine="pyarrow"
        )

        if len(df) == 0:
            continue

        remaining = max(1, MAX_SAMPLE_ROWS // max(1, len(files)))

        if len(df) > remaining:
            indices = np.linspace(
                0,
                len(df) - 1,
                num=remaining,
                dtype=np.int64
            )
            sample = df.iloc[indices]
        else:
            sample = df

        sample_parts.append(sample)
        total_seen += len(df)

    if not sample_parts:
        raise RuntimeError(
            f"{dataset}: no numeric rows available for scaler fitting"
        )

    sample_df = pd.concat(sample_parts, ignore_index=True)

    # Deterministic cleaning for scaler fitting only.
    sample_df = sample_df.replace([np.inf, -np.inf], np.nan)

    # Median imputation for scaler fitting only.
    # This does not modify source data.
    sample_df = sample_df.fillna(sample_df.median(numeric_only=True))

    scaler = RobustScaler()

    scaler.fit(sample_df.astype(np.float64))

    return scaler, int(total_seen)


def fit_scaler_simple(dataset, files, numeric_features):
    """
    Deterministic memory-safe scaler fitting.

    Uses bounded deterministic samples from each parquet file.
    """

    if not numeric_features:
        return None, 0, 0

    MAX_ROWS_PER_FILE = 50_000

    samples = []
    total_rows = 0

    for file in files:
        df = pd.read_parquet(
            file,
            columns=numeric_features,
            engine="pyarrow"
        )

        total_rows += len(df)

        if len(df) > MAX_ROWS_PER_FILE:
            idx = np.linspace(
                0,
                len(df) - 1,
                MAX_ROWS_PER_FILE,
                dtype=np.int64
            )
            df = df.iloc[idx]

        df = df.replace([np.inf, -np.inf], np.nan)

        medians = df.median(numeric_only=True)
        df = df.fillna(medians)

        samples.append(df)

    combined = pd.concat(samples, ignore_index=True)

    scaler = RobustScaler()
    scaler.fit(combined.astype(np.float64))

    return scaler, total_rows, len(combined)


def create_scaler_artifact(dataset, scaler, order, total_rows, sample_rows):
    if scaler is None:
        return None

    artifact = {
        "project": "NeuroShield",
        "dataset": dataset,
        "preprocessing_version": "1.0",
        "scaler_type": "RobustScaler",
        "random_seed": 42,
        "feature_order": order["numeric_feature_order"],
        "center": scaler.center_.tolist(),
        "scale": scaler.scale_.tolist(),
        "fit_source": {
            "total_rows_available": total_rows,
            "rows_used_for_deterministic_fit_sample": sample_rows,
            "note": "Implementation-stage deterministic sample; final training fit must use only the training partition."
        },
        "software": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__
        }
    }

    path = ARTIFACT_DIR / f"{dataset}_scaler.joblib"

    joblib.dump(
        artifact,
        path
    )

    return path


def process_dataset(dataset, cfg):
    print("\n" + "=" * 70)
    print(dataset.upper())
    print("=" * 70)

    source = ROOT / cfg["source"]
    order_path = ROOT / cfg["feature_order_file"]

    if not source.exists():
        raise RuntimeError(f"Source directory not found: {source}")

    if not order_path.exists():
        raise RuntimeError(f"Feature-order file not found: {order_path}")

    order = load_json(order_path)

    validate_feature_order(dataset, order)

    files = get_parquet_files(source)

    if not files:
        raise RuntimeError(
            f"No parquet files found for {dataset}"
        )

    schema_report = inspect_schema(
        dataset,
        files,
        order
    )

    print(f"Files: {len(files)}")
    print(f"Rows: {sum(x['rows'] for x in schema_report):,}")
    print(
        f"Numeric features: "
        f"{len(order['numeric_feature_order'])}"
    )
    print(
        f"Categorical features: "
        f"{len(order['categorical_feature_order'])}"
    )
    print(
        f"Model features: "
        f"{len(order['model_feature_order'])}"
    )

    numeric_features = order["numeric_feature_order"]

    scaler, total_rows, sample_rows = fit_scaler_simple(
        dataset,
        files,
        numeric_features
    )

    scaler_path = create_scaler_artifact(
        dataset,
        scaler,
        order,
        total_rows,
        sample_rows
    )

    result = {
        "dataset": dataset,
        "source": str(source),
        "files": schema_report,
        "target_columns": order["target_columns"],
        "numeric_feature_count": len(
            order["numeric_feature_order"]
        ),
        "categorical_feature_count": len(
            order["categorical_feature_order"]
        ),
        "model_feature_count": len(
            order["model_feature_order"]
        ),
        "scaler": "RobustScaler",
        "scaler_artifact": str(scaler_path) if scaler_path else None,
        "schema_validation": "PASS",
        "target_leakage_check": "PASS",
        "source_modified": False,
        "training_performed": False,
        "training_samples_created": False
    }

    return result


def main():
    print("=" * 70)
    print("NEUROSHIELD PREPROCESSING PIPELINE SETUP")
    print("=" * 70)

    config = load_json(CONFIG_PATH)

    if config["training_enabled"] is not False:
        raise RuntimeError(
            "SAFETY STOP: training_enabled must remain false"
        )

    results = {}

    for dataset, cfg in config["datasets"].items():
        results[dataset] = process_dataset(
            dataset,
            cfg
        )

    manifest = {
        "project": "NeuroShield",
        "preprocessing_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": 42,
        "training_enabled": False,
        "datasets": results,
        "software": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__
        }
    }

    manifest_path = (
        ROOT /
        "model/preprocessing/preprocessing_setup_manifest.json"
    )

    manifest_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("PREPROCESSING SETUP COMPLETE")
    print("=" * 70)
    print(f"Manifest: {manifest_path}")
    print(f"Artifacts: {ARTIFACT_DIR}")
    print("")
    print("Source datasets modified: NO")
    print("Training samples created: NO")
    print("Training performed: NO")
    print("Training enabled: FALSE")


if __name__ == "__main__":
    main()
