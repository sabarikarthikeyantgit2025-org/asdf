from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FOLDERS = {
    "CICIDS2017": Path("data/processed/cicids2017"),
    "CICIDS2018": Path("data/processed/cicids2018"),
    "CICIoT2023": Path("data/processed/ciciot2023"),
    "UNSW-NB15": Path("data/processed/unsw_nb15")
}

TARGETS = {
    "CICIDS2017": ["Label"],
    "CICIDS2018": ["Label"],
    "CICIoT2023": ["label"],
    "UNSW-NB15": ["label", "attack_cat"]
}

CHUNK_SIZE = 50000
SAMPLE_PER_BATCH = 100
CORRELATION_LIMIT = 0.98

def audit_dataset(name, folder):
    print("\n" + "=" * 70)
    print("DATASET:", name)
    print("=" * 70)

    files = sorted(folder.glob("*.parquet"))

    if not files:
        return {"error": "No Parquet files found"}

    feature_names = set()

    for file in files:
        schema = pq.read_schema(file)
        for field in schema:
            if field.name in TARGETS[name]:
                continue

            if (
                pd.api.types.is_numeric_dtype(
                    str(field.type)
                )
                and not str(field.type).startswith("bool")
            ):
                feature_names.add(field.name)

    feature_names = sorted(feature_names)

    stats = {
        col: {
            "count": 0,
            "missing": 0,
            "minimum": None,
            "maximum": None,
            "sum": 0.0,
            "sum_squares": 0.0,
            "unique_sample": set()
        }
        for col in feature_names
    }

    correlation_samples = {col: [] for col in feature_names}

    print("Files:", len(files))
    print("Numeric feature candidates:", len(feature_names))

    for file_index, file in enumerate(files, 1):
        print(f"\n[{file_index}/{len(files)}] Scanning {file.name}")

        parquet = pq.ParquetFile(file)
        available = [
            col for col in feature_names
            if col in parquet.schema_arrow.names
        ]

        for batch in parquet.iter_batches(
            batch_size=CHUNK_SIZE,
            columns=available
        ):
            data = batch.to_pydict()
            n_rows = batch.num_rows

            if n_rows == 0:
                continue

            sample_size = min(SAMPLE_PER_BATCH, n_rows)
            indices = np.linspace(
                0, n_rows - 1, sample_size, dtype=int
            )

            # Keep every feature's sample arrays aligned.
            for col in feature_names:
                if col in data:
                    values = np.asarray(
                        data[col], dtype=np.float64
                    )
                else:
                    values = np.full(n_rows, np.nan)

                values[~np.isfinite(values)] = np.nan

                correlation_samples[col].extend(
                    values[indices].tolist()
                )

                if col not in data:
                    continue

                item = stats[col]
                valid = values[np.isfinite(values)]

                item["missing"] += int(n_rows - len(valid))

                if len(valid) == 0:
                    continue

                item["count"] += len(valid)

                current_min = float(valid.min())
                current_max = float(valid.max())

                item["minimum"] = (
                    current_min if item["minimum"] is None
                    else min(item["minimum"], current_min)
                )

                item["maximum"] = (
                    current_max if item["maximum"] is None
                    else max(item["maximum"], current_max)
                )

                item["sum"] += float(valid.sum(dtype=np.float64))
                item["sum_squares"] += float(np.dot(valid, valid))

                if len(item["unique_sample"]) < 3:
                    item["unique_sample"].update(
                        np.unique(
                            valid[:min(len(valid), 1000)]
                        ).tolist()
                    )

    constant = []
    near_constant = []
    unusual = []
    feature_summary = {}

    for col, item in stats.items():
        count = item["count"]

        if count == 0:
            continue

        mean = item["sum"] / count
        variance = max(
            0.0,
            item["sum_squares"] / count - mean * mean
        )
        std = variance ** 0.5

        feature_summary[col] = {
            "valid_values": count,
            "missing_or_nonfinite": item["missing"],
            "minimum": item["minimum"],
            "maximum": item["maximum"],
            "mean": mean,
            "standard_deviation": std,
            "unique_values_in_sample": len(item["unique_sample"])
        }

        if std == 0:
            constant.append(col)
        elif len(item["unique_sample"]) <= 1:
            near_constant.append(col)

        if item["minimum"] < 0 or item["maximum"] > 1e12:
            unusual.append({
                "feature": col,
                "minimum": item["minimum"],
                "maximum": item["maximum"]
            })

    print("\nConstant features:", len(constant))
    for col in constant:
        print(" ", col)

    print("\nNear-constant candidates:", len(near_constant))
    for col in near_constant:
        print(" ", col)

    frame = pd.DataFrame(correlation_samples)

    correlation_pairs = []
    exact_duplicate_sample_pairs = []

    if len(frame.columns) >= 2:
        corr = frame.corr(min_periods=100)

        columns = list(frame.columns)

        for i, col_a in enumerate(columns):
            for col_b in columns[i + 1:]:
                value = corr.loc[col_a, col_b]

                if (
                    np.isfinite(value)
                    and abs(value) >= CORRELATION_LIMIT
                ):
                    correlation_pairs.append({
                        "feature_1": col_a,
                        "feature_2": col_b,
                        "correlation": float(value)
                    })

                a = frame[col_a].to_numpy()
                b = frame[col_b].to_numpy()

                valid = np.isfinite(a) & np.isfinite(b)

                if (
                    valid.sum() >= 100
                    and np.array_equal(a[valid], b[valid])
                ):
                    exact_duplicate_sample_pairs.append({
                        "feature_1": col_a,
                        "feature_2": col_b,
                        "matching_sample_values": int(valid.sum())
                    })

    print("\nHighly correlated sampled pairs:", len(correlation_pairs))

    for pair in correlation_pairs[:30]:
        print(
            " ", pair["feature_1"], "<->", pair["feature_2"],
            "|", round(pair["correlation"], 5)
        )

    print("\nExact duplicate sample candidates:",
          len(exact_duplicate_sample_pairs))

    for pair in exact_duplicate_sample_pairs[:30]:
        print(
            " ", pair["feature_1"], "<->", pair["feature_2"]
        )

    print("\nUnusual range candidates:", len(unusual))

    for item in unusual[:30]:
        print(
            " ", item["feature"],
            "| min:", item["minimum"],
            "| max:", item["maximum"]
        )

    return {
        "files_scanned": len(files),
        "numeric_feature_candidates": len(feature_names),
        "constant_features": constant,
        "near_constant_candidates": near_constant,
        "highly_correlated_sampled_pairs": correlation_pairs,
        "exact_duplicate_sample_candidates": exact_duplicate_sample_pairs,
        "unusual_range_candidates": unusual,
        "feature_summary": feature_summary,
        "correlation_method": "Aligned systematic sample across batches",
        "samples_per_batch": SAMPLE_PER_BATCH,
        "correlation_threshold": CORRELATION_LIMIT
    }

def main():
    report = {}

    for name, folder in FOLDERS.items():
        report[name] = audit_dataset(name, folder)

    output = Path("model/reports/feature_quality_audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 70)
    print("FEATURE QUALITY AUDIT COMPLETED")
    print("Report:", output)
    print("Cleaned datasets were not modified.")
    print("Model training was not performed.")

if __name__ == "__main__":
    main()
