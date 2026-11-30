from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "preprocessed"
    / "cicids2017"
)

ZERO_DAY_ROOT = (
    PROJECT_ROOT
    / "model"
    / "zero_day"
    / "cicids2017_dos_hulk"
)

SCHEMA_PATH = ZERO_DAY_ROOT / "feature_schema.json"

HELD_OUT_ATTACK = "DoS Hulk"
TARGET = "Label"
BATCH_SIZE = 8192


print("=" * 70)
print("NEUROSHIELD ZERO-DAY NORMALIZATION ANALYSIS")
print("=" * 70)

# ------------------------------------------------------------
# LOAD FEATURE SCHEMA
# ------------------------------------------------------------

with open(
    SCHEMA_PATH,
    "r",
    encoding="utf-8-sig",
) as f:
    schema = json.load(f)

feature_names = schema["feature_names"]

if len(feature_names) != 78:
    raise RuntimeError(
        f"Expected 78 features, found {len(feature_names)}."
    )

print()
print(f"Feature count: {len(feature_names)}")
print(f"Held-out attack: {HELD_OUT_ATTACK}")

# ------------------------------------------------------------
# STREAMING MEAN / VARIANCE
# ------------------------------------------------------------

print()
print("=" * 70)
print("SCANNING ZERO-DAY TRAINING DATA")
print("=" * 70)

count = 0
sum_x = np.zeros(len(feature_names), dtype=np.float64)
sum_x2 = np.zeros(len(feature_names), dtype=np.float64)

files = sorted(
    (DATA_ROOT / "train").glob("*.parquet")
)

print(f"Training files: {len(files)}")

for file_index, file_path in enumerate(files, start=1):

    print(
        f"[{file_index}/{len(files)}] "
        f"{file_path.name}"
    )

    parquet = pq.ParquetFile(file_path)

    columns = feature_names + [TARGET]

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=columns,
        use_threads=False,
    ):

        labels = batch.column(TARGET).to_pylist()

        keep_indices = [
            i
            for i, value in enumerate(labels)
            if ("" if value is None else str(value))
            != HELD_OUT_ATTACK
        ]

        if not keep_indices:
            continue

        arrays = []

        for feature in feature_names:

            values = batch.column(feature).to_numpy(
                zero_copy_only=False
            )

            values = np.asarray(
                values,
                dtype=np.float64,
            )

            values = np.nan_to_num(
                values,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            arrays.append(values[keep_indices])

        x = np.column_stack(arrays)

        count += x.shape[0]
        sum_x += np.sum(x, axis=0)
        sum_x2 += np.sum(
            x * x,
            axis=0,
        )

# ------------------------------------------------------------
# FINAL STATISTICS
# ------------------------------------------------------------

if count == 0:
    raise RuntimeError(
        "No zero-day training rows were found."
    )

mean = sum_x / count

variance = (
    sum_x2 / count
    - mean * mean
)

variance = np.maximum(
    variance,
    0.0,
)

std = np.sqrt(variance)

# Avoid zero-division during normalization.
std_safe = std.copy()
std_safe[std_safe == 0] = 1.0

# ------------------------------------------------------------
# SANITY CHECKS
# ------------------------------------------------------------

print()
print("=" * 70)
print("NORMALIZATION SANITY CHECKS")
print("=" * 70)

print(f"Eligible training rows: {count:,}")
print(f"Expected training rows : {1_820_645:,}")

if count != 1_820_645:
    raise RuntimeError(
        f"Unexpected row count: {count:,}"
    )

if not np.all(np.isfinite(mean)):
    raise RuntimeError(
        "Non-finite values detected in mean."
    )

if not np.all(np.isfinite(std)):
    raise RuntimeError(
        "Non-finite values detected in std."
    )

print("PASS: Correct zero-day training row count")
print("PASS: All means are finite")
print("PASS: All standard deviations are finite")

zero_std_count = int(
    np.sum(std == 0)
)

print(
    f"Zero-variance features: "
    f"{zero_std_count}"
)

# ------------------------------------------------------------
# SAVE STATS
# ------------------------------------------------------------

MEAN_PATH = ZERO_DAY_ROOT / "feature_mean.npy"
STD_PATH = ZERO_DAY_ROOT / "feature_std.npy"
STATS_JSON = ZERO_DAY_ROOT / "normalization_stats.json"

np.save(
    MEAN_PATH,
    mean.astype(np.float32),
)

np.save(
    STD_PATH,
    std_safe.astype(np.float32),
)

stats = {
    "dataset": "cicids2017",
    "experiment": "CICIDS2017 DoS Hulk True Zero-Day",
    "held_out_attack": HELD_OUT_ATTACK,
    "training_rows_used": int(count),
    "feature_count": len(feature_names),
    "source": "zero_day_training_data_only",
    "held_out_class_excluded": True,
    "zero_variance_features": zero_std_count,
    "mean_file": str(MEAN_PATH),
    "std_file": str(STD_PATH),
}

with open(
    STATS_JSON,
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        stats,
        f,
        indent=2,
    )

print()
print("=" * 70)
print("ZERO-DAY NORMALIZATION CREATED")
print("=" * 70)

print()
print(f"Mean: {MEAN_PATH}")
print(f"Std : {STD_PATH}")
print(f"Info: {STATS_JSON}")

print()
print("First 10 mean values:")

for name, value in zip(
    feature_names[:10],
    mean[:10],
):
    print(
        f"{name}: {value:.8f}"
    )

print()
print("First 10 std values:")

for name, value in zip(
    feature_names[:10],
    std_safe[:10],
):
    print(
        f"{name}: {value:.8f}"
    )

print()
print("=" * 70)
print("ZERO-DAY NORMALIZATION: VALIDATED")
print("=" * 70)

print()
print("No model training performed.")
print("DoS Hulk was excluded from normalization.")
print("Baseline normalization statistics were not reused.")
print("Baseline checkpoint was not modified.")
