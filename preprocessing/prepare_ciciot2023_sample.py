import os
import glob
import gc
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

INPUT_DIR = "data/processed/ciciot2023"
REPORT_DIR = "data/processed"
LABEL_REPORT = os.path.join(
    REPORT_DIR, "ciciot2023_validation_labels.csv"
)

OUTPUT_FILE = os.path.join(
    REPORT_DIR, "ciciot2023_balanced_sample.parquet"
)

MAX_PER_CLASS = 20000
BATCH_SIZE = 10000
SEED = 42

def main():
    if os.path.exists(OUTPUT_FILE):
        print("ERROR: Sample output already exists:")
        print(OUTPUT_FILE)
        print("Rename or remove it before running again.")
        return

    if not os.path.exists(LABEL_REPORT):
        print("ERROR: Validation label report not found.")
        return

    files = sorted(glob.glob(
        os.path.join(INPUT_DIR, "*.parquet")
    ))

    if not files:
        print("ERROR: No Parquet files found.")
        return

    label_data = pd.read_csv(LABEL_REPORT)
    total_counts = dict(zip(
        label_data["label"].astype(str),
        label_data["count"].astype(int)
    ))

    quotas = {
        label: min(count, MAX_PER_CLASS)
        for label, count in total_counts.items()
    }

    reservoirs = {}
    rng = np.random.default_rng(SEED)
    target = None

    print("NEUROSHIELD - STRATIFIED RANDOM SAMPLING")
    print("Files:", len(files))
    print("Classes:", len(quotas))
    print("Maximum records per class:", MAX_PER_CLASS)
    print("Maximum expected sample:", sum(quotas.values()))

    for file_number, path in enumerate(files, 1):
        print(
            f"\n[{file_number}/{len(files)}] "
            f"{os.path.basename(path)}"
        )

        parquet_file = pq.ParquetFile(path)

        if target is None:
            columns = parquet_file.schema.names
            matches = [
                c for c in columns if c.lower() == "label"
            ]

            if not matches:
                raise ValueError("Label column missing")

            target = matches[0]

        for batch in parquet_file.iter_batches(
            batch_size=BATCH_SIZE
        ):
            df = batch.to_pandas()

            df[target] = df[target].astype("string").str.strip()

            if df[target].isna().any():
                raise ValueError("Missing labels found")

            df["_sample_key"] = rng.random(len(df))

            for label, group in df.groupby(target, sort=False):
                label = str(label)

                if label not in quotas:
                    raise ValueError(
                        f"Unexpected label found: {label}"
                    )

                quota = quotas[label]

                if quota == 0:
                    continue

                if label in reservoirs:
                    candidates = pd.concat(
                        [reservoirs[label], group],
                        ignore_index=True
                    )
                else:
                    candidates = group.copy()

                reservoirs[label] = candidates.nsmallest(
                    quota, "_sample_key"
                ).reset_index(drop=True)

            del df
            gc.collect()

        print("Classes sampled:", len(reservoirs))

    missing_classes = set(quotas) - set(reservoirs)

    if missing_classes:
        raise ValueError(
            "Classes missing from sample: "
            + ", ".join(sorted(missing_classes))
        )

    print("\nCombining class samples...")

    sampled = pd.concat(
        list(reservoirs.values()),
        ignore_index=True
    )

    sampled = sampled.drop(columns=["_sample_key"])

    sampled = sampled.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    actual_counts = sampled[target].value_counts()

    for label, expected in quotas.items():
        actual = int(actual_counts.get(label, 0))

        if actual != expected:
            raise ValueError(
                f"Sample count mismatch for {label}: "
                f"expected {expected}, got {actual}"
            )

    table = pa.Table.from_pandas(
        sampled,
        preserve_index=False
    )

    pq.write_table(
        table,
        OUTPUT_FILE,
        compression="snappy"
    )

    sample_labels = os.path.join(
        REPORT_DIR, "ciciot2023_sample_labels.csv"
    )

    actual_counts.rename("count").rename_axis(
        "label"
    ).reset_index().to_csv(
        sample_labels,
        index=False
    )

    summary = (
        "NEUROSHIELD CICIoT2023 SAMPLE SUMMARY\n"
        "=====================================\n"
        f"Original records: {sum(total_counts.values()):,}\n"
        f"Sample records: {len(sampled):,}\n"
        f"Original classes: {len(total_counts)}\n"
        f"Sample classes: {len(actual_counts)}\n"
        f"Maximum records per class: {MAX_PER_CLASS:,}\n"
        f"Sampling seed: {SEED}\n"
        f"Output: {OUTPUT_FILE}\n"
    )

    with open(
        os.path.join(REPORT_DIR, "ciciot2023_sample_summary.txt"),
        "w",
        encoding="utf-8"
    ) as f:
        f.write(summary)

    print("\n" + summary)
    print("Sampling completed successfully.")

if __name__ == "__main__":
    main()
