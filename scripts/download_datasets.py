#!/usr/bin/env python3
"""Download selected NeuroShield network intrusion datasets from Kaggle."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"

DATASETS = {
    "cicids2017": {
        "slug": "chethuhn/network-intrusion-dataset",
        "folder": "cicids2017",
        "description": "CICIDS2017 network intrusion dataset",
    },
    "unsw_nb15": {
        "slug": "dhoogla/unswnb15",
        "folder": "unsw_nb15",
        "description": "UNSW-NB15 network intrusion dataset",
    },
    "cicids2018": {
        "slug": "solarmainframe/ids-intrusion-csv",
        "folder": "cicids2018",
        "description": "CSE-CIC-IDS2018 CSV dataset",
    },
    "ciciot2023": {
        "slug": "akashdogra/cic-iot-2023",
        "folder": "ciciot2023",
        "description": "CICIoT2023 IoT intrusion dataset",
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", choices=sorted(DATASETS),
        default=list(DATASETS), help="Dataset keys to download (default: all)"
    )
    parser.add_argument("--list", action="store_true", help="List datasets and exit")
    args = parser.parse_args()

    if args.list:
        for key, item in DATASETS.items():
            print(f"{key:12} {item['slug']} — {item['description']}")
        return 0

    kaggle = shutil.which("kaggle")
    if not kaggle:
        print("ERROR: Kaggle CLI not found. Run: pip install -r requirements.txt", file=sys.stderr)
        return 2

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    failures = []

    for key in args.datasets:
        item = DATASETS[key]
        destination = DATA_DIR / item["folder"]
        destination.mkdir(parents=True, exist_ok=True)
        command = [
            kaggle, "datasets", "download",
            "-d", item["slug"],
            "-p", str(destination),
            "--unzip",
        ]
        print(f"\n=== Downloading {key}: {item['slug']} ===")
        print(f"Destination: {destination}")
        try:
            subprocess.run(command, check=True)
            print(f"Finished: {key}")
        except subprocess.CalledProcessError as exc:
            failures.append((key, exc.returncode))
            print(
                f"FAILED: {key}. Check Kaggle authentication, dataset access/slug, "
                "internet connection, and disk space.",
                file=sys.stderr,
            )

    print("\n=== Collection summary ===")
    for key in args.datasets:
        status = "FAILED" if any(k == key for k, _ in failures) else "download command completed"
        print(f"{key}: {status}")

    if failures:
        print("\nSome downloads failed. Fix the reported issue and rerun for those datasets.")
        return 1

    print("\nAll selected download commands completed. Verify extracted files and dataset licenses.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
