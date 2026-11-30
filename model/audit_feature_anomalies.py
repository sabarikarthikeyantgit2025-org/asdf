import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# ============================================================
# NeuroShield - Feature Anomaly / Duplicate Investigation
# READ-ONLY AUDIT
#
# This script:
#   - READS existing cleaned Parquet files
#   - DOES NOT modify any Parquet files
#   - DOES NOT create training samples
#   - DOES NOT train a model
#   - Writes only an audit JSON report
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "model" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_REPORT = REPORT_DIR / "feature_anomalies_audit.json"


CHUNK_SIZE = 50_000

# Maximum number of actual suspicious rows stored per feature.
MAX_ANOMALY_ROWS = 12

# Maximum number of rows stored for a duplicate-pair investigation.
MAX_PAIR_ROWS = 12

# Correlation/duplicate pairs selected for detailed inspection.
PAIR_LIMIT = 12


DATASETS = {
    "CICIDS2017": {
        "path": PROCESSED / "cicids2017",
        "target_columns": ["Label"],
        "suspicious_features": [
            "Bwd Header Length",
            "Flow Bytes/s",
            "Flow Duration",
            "Flow IAT Max",
            "Flow IAT Mean",
            "Flow IAT Min",
            "Flow Packets/s",
            "Fwd Header Length",
            "Fwd Header Length.1",
            "Fwd IAT Min",
            "Init_Win_bytes_backward",
            "Init_Win_bytes_forward",
            "min_seg_size_forward",
        ],
        "duplicate_pairs": [
            ("Fwd Header Length", "Fwd Header Length.1"),
            ("Avg Bwd Segment Size", "Bwd Packet Length Mean"),
            ("Avg Fwd Segment Size", "Fwd Packet Length Mean"),
            ("Subflow Bwd Bytes", "Total Length of Bwd Packets"),
            ("Subflow Bwd Packets", "Total Backward Packets"),
            ("Subflow Fwd Bytes", "Total Length of Fwd Packets"),
            ("Subflow Fwd Packets", "Total Fwd Packets"),
            ("Fwd PSH Flags", "SYN Flag Count"),
            ("Flow Duration", "Fwd IAT Total"),
            ("Flow IAT Max", "Fwd IAT Max"),
            ("Idle Max", "Idle Mean"),
            ("Average Packet Size", "Packet Length Mean"),
        ],
    },

    "CICIDS2018": {
        "path": PROCESSED / "cicids2018",
        "target_columns": ["Label"],
        "suspicious_features": [
            "Flow Duration",
            "Flow IAT Max",
            "Flow IAT Mean",
            "Flow IAT Min",
            "Flow Pkts/s",
            "Fwd IAT Max",
            "Fwd IAT Mean",
            "Fwd IAT Min",
            "Fwd IAT Tot",
            "Init Bwd Win Byts",
            "Init Fwd Win Byts",
        ],
        "duplicate_pairs": [
            ("Fwd Pkt Len Mean", "Fwd Seg Size Avg"),
            ("Bwd Pkt Len Mean", "Bwd Seg Size Avg"),
            ("Bwd Header Len", "Subflow Bwd Pkts"),
            ("Bwd Header Len", "Tot Bwd Pkts"),
            ("Fwd Header Len", "Subflow Fwd Pkts"),
            ("Fwd Header Len", "Tot Fwd Pkts"),
            ("Fwd Act Data Pkts", "Tot Fwd Pkts"),
            ("Fwd Act Data Pkts", "Subflow Fwd Pkts"),
            ("Fwd Act Data Pkts", "Fwd Header Len"),
            ("Fwd PSH Flags", "SYN Flag Cnt"),
            ("Idle Max", "Idle Mean"),
            ("Pkt Len Mean", "Pkt Size Avg"),
        ],
    },

    "CICIoT2023": {
        "path": PROCESSED / "ciciot2023",
        "target_columns": ["label"],
        "suspicious_features": [],
        "duplicate_pairs": [
            ("Rate", "Srate"),
            ("IPv", "LLC"),
            ("Number", "Weight"),
            ("Radius", "Std"),
            ("IAT", "Weight"),
            ("IAT", "Number"),
            ("ack_count", "fin_flag_number"),
            ("DHCP", "IRC"),
            ("DHCP", "SMTP"),
            ("IRC", "Telnet"),
            ("SMTP", "Telnet"),
            ("SMTP", "cwr_flag_number"),
        ],
    },

    "UNSW-NB15": {
        "path": PROCESSED / "unsw_nb15",
        "target_columns": ["label", "attack_cat"],
        "suspicious_features": [],
        "duplicate_pairs": [
            ("ct_ftp_cmd", "is_ftp_login"),
            ("dloss", "dpkts"),
        ],
    },
}


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def parquet_files(dataset_path):
    return sorted(dataset_path.glob("*.parquet"))


def safe_float(value):
    if value is None:
        return None

    try:
        value = float(value)

        if not np.isfinite(value):
            if np.isnan(value):
                return None
            if value > 0:
                return "inf"
            return "-inf"

        return value
    except Exception:
        return None


def serialize_value(value):
    if pd.isna(value):
        return None

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return safe_float(value)

    return str(value)


def row_to_dict(row):
    result = {}

    for column, value in row.items():
        result[str(column)] = serialize_value(value)

    return result


def get_numeric_columns(file_path):
    schema = pq.read_schema(file_path)

    numeric = []

    for field in schema:
        dtype = field.type

        if (
            str(dtype).startswith("int")
            or str(dtype).startswith("uint")
            or str(dtype).startswith("float")
            or str(dtype).startswith("double")
            or str(dtype).startswith("decimal")
        ):
            numeric.append(field.name)

    return numeric


def inspect_feature(file_path, feature, target_columns):
    """
    Read-only inspection of one feature.

    Suspicious values are defined conservatively:
      - negative values for features expected to be non-negative
      - extremely large absolute values
      - non-finite values

    We do NOT modify the values.
    """

    try:
        columns = pq.read_schema(file_path).names
    except Exception:
        return None

    if feature not in columns:
        return None

    required = [feature]

    for target in target_columns:
        if target in columns and target not in required:
            required.append(target)

    # Useful contextual columns if available.
    context_candidates = [
        "Timestamp",
        "Flow ID",
        "Src IP",
        "Dst IP",
        "Src Port",
        "Dst Port",
        "Protocol",
        "Protocol Type",
    ]

    for column in context_candidates:
        if column in columns and column not in required:
            required.append(column)

    rows_found = []
    total_negative = 0
    total_nonfinite = 0
    total_values = 0

    min_value = None
    max_value = None

    try:
        parquet = pq.ParquetFile(file_path)

        row_base = 0

        for batch in parquet.iter_batches(
            batch_size=CHUNK_SIZE,
            columns=required,
        ):
            df = batch.to_pandas()

            if feature not in df.columns:
                row_base += len(df)
                continue

            series = pd.to_numeric(df[feature], errors="coerce")

            finite = series[np.isfinite(series)]

            if len(finite):
                local_min = float(finite.min())
                local_max = float(finite.max())

                if min_value is None or local_min < min_value:
                    min_value = local_min

                if max_value is None or local_max > max_value:
                    max_value = local_max

            negative_mask = series < 0
            nonfinite_mask = ~np.isfinite(series)

            total_negative += int(negative_mask.sum())
            total_nonfinite += int(nonfinite_mask.sum())
            total_values += int(series.notna().sum())

            # For this audit we inspect negative and non-finite values.
            suspicious_mask = negative_mask | nonfinite_mask

            suspicious_positions = np.flatnonzero(
                suspicious_mask.to_numpy()
            )

            for position in suspicious_positions:
                if len(rows_found) >= MAX_ANOMALY_ROWS:
                    break

                row = df.iloc[position]

                record = {
                    "row_position_in_file": int(row_base + position),
                    "feature_value": serialize_value(row[feature]),
                    "context": row_to_dict(row),
                }

                rows_found.append(record)

            row_base += len(df)

            # Once enough examples are collected, continue scanning
            # because we still want complete counts/statistics.

    except Exception as exc:
        return {
            "file": str(file_path.relative_to(ROOT)),
            "feature": feature,
            "error": str(exc),
        }

    return {
        "file": str(file_path.relative_to(ROOT)),
        "feature": feature,
        "total_numeric_values": total_values,
        "negative_value_count": total_negative,
        "nonfinite_value_count": total_nonfinite,
        "minimum": min_value,
        "maximum": max_value,
        "sample_suspicious_rows": rows_found,
    }


def inspect_duplicate_pair(file_path, feature_a, feature_b):
    """
    Read-only inspection of a feature pair.

    Finds:
      - exact equality
      - absolute difference
      - maximum absolute difference
      - sample rows

    No values are modified.
    """

    try:
        columns = pq.read_schema(file_path).names
    except Exception:
        return None

    if feature_a not in columns or feature_b not in columns:
        return None

    required = [feature_a, feature_b]

    for target in ["Label", "label", "attack_cat"]:
        if target in columns and target not in required:
            required.append(target)

    context_candidates = [
        "Timestamp",
        "Flow ID",
        "Src IP",
        "Dst IP",
        "Src Port",
        "Dst Port",
        "Protocol",
        "Protocol Type",
    ]

    for column in context_candidates:
        if column in columns and column not in required:
            required.append(column)

    equal_count = 0
    comparable_count = 0
    max_abs_difference = 0.0

    sample_rows = []

    try:
        parquet = pq.ParquetFile(file_path)

        row_base = 0

        for batch in parquet.iter_batches(
            batch_size=CHUNK_SIZE,
            columns=required,
        ):
            df = batch.to_pandas()

            a = pd.to_numeric(df[feature_a], errors="coerce")
            b = pd.to_numeric(df[feature_b], errors="coerce")

            valid = a.notna() & b.notna()

            if valid.any():
                a_valid = a[valid]
                b_valid = b[valid]

                differences = (a_valid - b_valid).abs()

                comparable_count += int(len(differences))
                equal_count += int((differences == 0).sum())

                local_max = float(differences.max())

                if local_max > max_abs_difference:
                    max_abs_difference = local_max

                # Store examples where values are exactly equal.
                equal_positions = np.flatnonzero(
                    (valid & ((a - b).abs() == 0)).to_numpy()
                )

                for position in equal_positions:
                    if len(sample_rows) >= MAX_PAIR_ROWS:
                        break

                    row = df.iloc[position]

                    sample_rows.append({
                        "row_position_in_file": int(row_base + position),
                        "feature_a_value": serialize_value(row[feature_a]),
                        "feature_b_value": serialize_value(row[feature_b]),
                        "context": row_to_dict(row),
                    })

            row_base += len(df)

    except Exception as exc:
        return {
            "file": str(file_path.relative_to(ROOT)),
            "feature_a": feature_a,
            "feature_b": feature_b,
            "error": str(exc),
        }

    equality_ratio = (
        equal_count / comparable_count
        if comparable_count
        else None
    )

    return {
        "file": str(file_path.relative_to(ROOT)),
        "feature_a": feature_a,
        "feature_b": feature_b,
        "comparable_value_count": comparable_count,
        "exact_equal_count": equal_count,
        "exact_equality_ratio": equality_ratio,
        "maximum_absolute_difference": max_abs_difference,
        "sample_exact_equal_rows": sample_rows,
    }


def audit_dataset(dataset_name, config):
    path = config["path"]
    files = parquet_files(path)

    print("\n" + "=" * 70)
    print(f"DATASET: {dataset_name}")
    print("=" * 70)
    print(f"Files: {len(files)}")

    if not files:
        return {
            "dataset": dataset_name,
            "status": "NO_PARQUET_FILES_FOUND",
            "files": [],
        }

    result = {
        "dataset": dataset_name,
        "status": "AUDITED",
        "file_count": len(files),
        "anomaly_investigation": [],
        "duplicate_pair_investigation": [],
    }

    # --------------------------------------------------------
    # Suspicious feature investigation
    # --------------------------------------------------------

    suspicious_features = config["suspicious_features"]

    if suspicious_features:
        print("\n--- Suspicious / unusual-value investigation ---")

    for feature in suspicious_features:
        print(f"\nFeature: {feature}")

        found_feature = False

        for file_path in files:
            inspection = inspect_feature(
                file_path,
                feature,
                config["target_columns"],
            )

            if inspection is None:
                continue

            found_feature = True
            result["anomaly_investigation"].append(inspection)

            if "error" in inspection:
                print(f"  ERROR: {inspection['error']}")
                continue

            print(
                f"  {file_path.name}: "
                f"min={inspection['minimum']}, "
                f"max={inspection['maximum']}, "
                f"negative={inspection['negative_value_count']}, "
                f"nonfinite={inspection['nonfinite_value_count']}"
            )

            if inspection["sample_suspicious_rows"]:
                print(
                    f"    Sample suspicious rows: "
                    f"{len(inspection['sample_suspicious_rows'])}"
                )

        if not found_feature:
            print("  Feature not present in available files.")

    # --------------------------------------------------------
    # Duplicate pair investigation
    # --------------------------------------------------------

    print("\n--- Duplicate / strongest-pair investigation ---")

    pairs = config["duplicate_pairs"][:PAIR_LIMIT]

    for feature_a, feature_b in pairs:

        print(f"\nPair: {feature_a} <-> {feature_b}")

        pair_found = False

        for file_path in files:
            inspection = inspect_duplicate_pair(
                file_path,
                feature_a,
                feature_b,
            )

            if inspection is None:
                continue

            pair_found = True
            result["duplicate_pair_investigation"].append(inspection)

            if "error" in inspection:
                print(f"  ERROR: {inspection['error']}")
                continue

            print(
                f"  {file_path.name}: "
                f"equal={inspection['exact_equal_count']}/"
                f"{inspection['comparable_value_count']} "
                f"("
                f"{inspection['exact_equality_ratio']}"
                f"), "
                f"max_abs_difference="
                f"{inspection['maximum_absolute_difference']}"
            )

        if not pair_found:
            print("  Pair not present together in available files.")

    return result


def main():

    print("=" * 70)
    print("NEUROSHIELD FEATURE ANOMALY / DUPLICATE INVESTIGATION")
    print("=" * 70)
    print("READ-ONLY MODE")
    print("No Parquet files will be modified.")
    print("No training samples will be created.")
    print("No model training will be performed.")
    print("=" * 70)

    all_results = {
        "audit_name": "NeuroShield Feature Anomaly Investigation",
        "read_only": True,
        "parquet_modified": False,
        "training_samples_created": False,
        "model_training_performed": False,
        "configuration": {
            "chunk_size": CHUNK_SIZE,
            "max_anomaly_rows_per_feature": MAX_ANOMALY_ROWS,
            "max_pair_rows": MAX_PAIR_ROWS,
            "pair_limit_per_dataset": PAIR_LIMIT,
        },
        "datasets": {},
    }

    for dataset_name, config in DATASETS.items():
        result = audit_dataset(dataset_name, config)
        all_results["datasets"][dataset_name] = result

    # --------------------------------------------------------
    # Save ONLY the audit report.
    # --------------------------------------------------------

    with open(
        OUTPUT_REPORT,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            all_results,
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    print("\n" + "=" * 70)
    print("FEATURE ANOMALY INVESTIGATION COMPLETED")
    print("=" * 70)
    print(f"Report: {OUTPUT_REPORT.relative_to(ROOT)}")
    print("Cleaned Parquet datasets were NOT modified.")
    print("Training samples were NOT created.")
    print("Model training was NOT performed.")
    print("=" * 70)


if __name__ == "__main__":
    main()
