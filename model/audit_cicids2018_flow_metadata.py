from pathlib import Path
import pyarrow.parquet as pq

folder = Path("data/processed/cicids2018")

keywords = [
    "flow id", "src ip", "dst ip",
    "src port", "dst port",
    "protocol", "timestamp"
]

print("=" * 70)
print("CICIDS2018 FLOW GROUPING METADATA AUDIT")
print("=" * 70)

for file in sorted(folder.glob("*.parquet")):
    columns = pq.read_schema(file).names

    print(f"\n{file.name}")
    for keyword in keywords:
        matches = [c for c in columns if keyword in c.lower()]
        print(f"{keyword:12}: {matches}")

print("\nRead-only audit completed.")
