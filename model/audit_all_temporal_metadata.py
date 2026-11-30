from pathlib import Path
import pyarrow.parquet as pq

folders = {
    "CICIDS2017": Path("data/processed/cicids2017"),
    "CICIDS2018": Path("data/processed/cicids2018"),
    "CICIoT2023": Path("data/processed/ciciot2023"),
    "UNSW-NB15": Path("data/processed/unsw_nb15")
}

groups = {
    "Timestamp": ["timestamp", "flow start", "flow end"],
    "Flow identifiers": ["flow id", "src ip", "dst ip", "srcip", "dstip"],
    "Ports": ["src port", "dst port", "sport", "dport"],
    "Protocol": ["protocol", "proto"],
}

print("=" * 70)
print("NEUROSHIELD TEMPORAL METADATA CAPABILITY REPORT")
print("=" * 70)

report = []

for dataset, folder in folders.items():
    files = sorted(folder.glob("*.parquet"))
    schemas = [set(pq.read_schema(p).names) for p in files]

    common = set.intersection(*schemas) if schemas else set()

    lines = [
        f"\nDATASET: {dataset}",
        f"Parquet files: {len(files)}"
    ]

    for category, keywords in groups.items():
        matches = sorted(
            c for c in common
            if any(k in c.lower() for k in keywords)
        )
        lines.append(f"{category} common to every file: {matches}")

    text = "\n".join(lines)
    report.append(text)
    print(text)

output = Path("model/reports/temporal_metadata_capability.txt")
output.write_text("\n".join(report), encoding="utf-8")

print("\nReport saved:", output)
print("Read-only inspection completed.")
