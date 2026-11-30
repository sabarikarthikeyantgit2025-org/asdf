import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"
REPORT = ROOT / "model" / "reports" / "partition_audit.json"

BATCH_SIZE = 50000
SEED = 42
LIMIT = 2**64

TARGETS = {
    "cicids2017": "Label",
    "cicids2018": "Label",
    "ciciot2023": "label",
    "unsw_nb15": "attack_cat",
}

PARTITIONS = ("train", "validation", "test")


def source_files(folder):
    return sorted(
        folder.rglob("*.parquet"),
        key=lambda p: p.relative_to(folder).as_posix()
    )


def expected_partition(dataset, relative_path, ordinal):
    identity = (
        f"{SEED}|{dataset}|{relative_path}|{ordinal}"
    )
    digest = hashlib.sha256(
        identity.encode("utf-8")
    ).digest()
    bucket = int.from_bytes(digest[:8], "big")

    if dataset == "unsw_nb15":
        return (
            "validation"
            if bucket * 20 < 3 * LIMIT
            else "train"
        )

    if bucket * 10 < 7 * LIMIT:
        return "train"
    if bucket * 20 < 17 * LIMIT:
        return "validation"
    return "test"


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if not args.execute:
        print("AUDIT DRY RUN. No partition rows read.")
        return

    if not SPLITS.exists():
        raise SystemExit("Split directory not found.")

    report = {
        "status": "RUNNING",
        "method": "streaming_per_source_file_ordinal_audit",
        "batch_limit": BATCH_SIZE,
        "sqlite_used": False,
        "datasets": {},
        "errors": [],
        "error_count": 0,
        "source_file_sha256": {},
        "unsw_original_test_integrity": {}
    }

    def issue(message):
        report["error_count"] += 1
        if len(report["errors"]) < 100:
            report["errors"].append(message)

    for dataset, target in TARGETS.items():
        source_root = DATA / dataset

        if not source_root.exists():
            issue(f"{dataset}: source directory missing")
            continue

        paths = source_files(source_root)

        if not paths:
            issue(f"{dataset}: no source Parquet files")
            continue

        summary = {
            "source_files": len(paths),
            "source_rows": 0,
            "split_rows": 0,
            "partitions": {
                name: {
                    "rows": 0,
                    "files": 0,
                    "class_counts": {}
                }
                for name in PARTITIONS
            },
            "files_checked": 0,
            "missing_ordinals": 0,
            "duplicate_ordinals": 0,
            "wrong_partition_assignments": 0
        }

        for source_file in paths:
            relative = source_file.relative_to(
                source_root
            ).as_posix()

            parquet_source = pq.ParquetFile(source_file)
            source_rows = parquet_source.metadata.num_rows

            summary["source_rows"] += source_rows
            summary["files_checked"] += 1

            if target not in parquet_source.schema_arrow.names:
                issue(
                    f"{dataset}/{relative}: source target missing"
                )
                continue

            report["source_file_sha256"][
                f"{dataset}/{relative}"
            ] = file_sha256(source_file)

            # UNSW supplied test data is copied unchanged.
            if (
                dataset == "unsw_nb15"
                and source_file.name == "UNSW_NB15_testing-set.parquet"
            ):
                copied = (
                    SPLITS / dataset / "test" / source_file.name
                )

                if not copied.exists():
                    issue("UNSW original testing copy missing")
                    continue

                copied_rows = pq.ParquetFile(
                    copied
                ).metadata.num_rows

                original_hash = file_sha256(source_file)
                copied_hash = file_sha256(copied)

                identical = original_hash == copied_hash

                report["unsw_original_test_integrity"] = {
                    "original_sha256": original_hash,
                    "copied_sha256": copied_hash,
                    "original_rows": source_rows,
                    "copied_rows": copied_rows,
                    "identical": identical
                }

                if not identical or copied_rows != source_rows:
                    issue("UNSW supplied testing copy mismatch")

                summary["partitions"]["test"]["rows"] += copied_rows
                summary["partitions"]["test"]["files"] += 1
                summary["split_rows"] += copied_rows
                continue

            # One byte per source ordinal, for this file only.
            seen = bytearray(source_rows)

            active_partitions = (
                ("train", "validation")
                if dataset == "unsw_nb15"
                else PARTITIONS
            )

            prefix = f"{SEED}|{dataset}|{relative}|"

            for partition in active_partitions:
                split_file = (
                    SPLITS / dataset / partition /
                    (relative + ".split.parquet")
                )

                if not split_file.exists():
                    continue

                split_parquet = pq.ParquetFile(split_file)

                required = {"__ns_row_id", target}
                if not required.issubset(
                    split_parquet.schema_arrow.names
                ):
                    issue(
                        f"{dataset}/{relative}/{partition}: "
                        "required columns missing"
                    )
                    continue

                part_summary = summary["partitions"][partition]
                part_summary["files"] += 1

                for batch in split_parquet.iter_batches(
                    batch_size=BATCH_SIZE,
                    columns=["__ns_row_id", target]
                ):
                    identities = batch.column(
                        batch.schema.get_field_index("__ns_row_id")
                    ).to_pylist()

                    labels = batch.column(
                        batch.schema.get_field_index(target)
                    ).to_pylist()

                    for row_id, label in zip(
                        identities, labels
                    ):
                        part_summary["rows"] += 1
                        summary["split_rows"] += 1

                        key = str(label)
                        counts = part_summary["class_counts"]
                        counts[key] = counts.get(key, 0) + 1

                        if not isinstance(row_id, str):
                            issue(
                                f"{dataset}/{relative}: invalid row ID"
                            )
                            continue

                        if not row_id.startswith(prefix):
                            issue(
                                f"{dataset}/{relative}: wrong row identity"
                            )
                            continue

                        try:
                            ordinal = int(
                                row_id[len(prefix):]
                            )
                        except ValueError:
                            issue(
                                f"{dataset}/{relative}: invalid ordinal"
                            )
                            continue

                        if not 0 <= ordinal < source_rows:
                            issue(
                                f"{dataset}/{relative}: "
                                f"ordinal out of range: {ordinal}"
                            )
                            continue

                        if seen[ordinal]:
                            summary["duplicate_ordinals"] += 1
                            issue(
                                f"{dataset}/{relative}: "
                                f"duplicate ordinal {ordinal}"
                            )
                            continue

                        seen[ordinal] = 1

                        expected = expected_partition(
                            dataset, relative, ordinal
                        )

                        if expected != partition:
                            summary[
                                "wrong_partition_assignments"
                            ] += 1
                            issue(
                                f"{dataset}/{relative}: "
                                f"ordinal {ordinal} assigned to "
                                f"{partition}, expected {expected}"
                            )

            missing = seen.count(0)
            summary["missing_ordinals"] += missing

            if missing:
                issue(
                    f"{dataset}/{relative}: "
                    f"{missing} source ordinals missing"
                )

            if sum(
                summary["partitions"][p]["rows"]
                for p in PARTITIONS
            ) < 0:
                issue("Invalid partition row count")

        partition_total = sum(
            summary["partitions"][p]["rows"]
            for p in PARTITIONS
        )

        summary["partition_total"] = partition_total
        summary["row_count_reconciled"] = (
            summary["source_rows"] == partition_total
        )

        if not summary["row_count_reconciled"]:
            issue(
                f"{dataset}: source/split row count mismatch: "
                f"{summary['source_rows']} vs {partition_total}"
            )

        report["datasets"][dataset] = summary

    report["status"] = (
        "PASS" if report["error_count"] == 0 else "FAIL"
    )

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("=" * 65)
    print("NEUROSHIELD STREAMING PARTITION AUDIT")
    print("=" * 65)
    print("Status:", report["status"])
    print("Errors:", report["error_count"])

    for dataset, summary in report["datasets"].items():
        print(
            dataset,
            "| source:", summary["source_rows"],
            "| split:", summary["partition_total"],
            "| reconciled:", summary["row_count_reconciled"]
        )

    print("Report:", REPORT)

    if report["error_count"]:
        print("First audit errors:")
        for message in report["errors"]:
            print(" -", message)
        raise SystemExit("PARTITION AUDIT FAILED")

    print("RESULT: ALL PARTITION AUDITS PASSED")


if __name__ == "__main__":
    main()
