from pathlib import Path
import json
import csv

ROOT = Path("data/processed")
INPUT = ROOT / "attack_label_compatibility_report.json"
OUTPUT = ROOT / "attack_label_mapping.csv"

# Dataset-specific mappings:
# (common category, confidence, review status, explanation)

M = {
    "CICIDS2017": {
        "BENIGN": ("Benign", "High", "Approved", ""),
        "Bot": ("Malware/Botnet", "High", "Approved", ""),
        "DDoS": ("DDoS", "High", "Approved", ""),
        "DoS GoldenEye": ("DoS", "High", "Approved", ""),
        "DoS Hulk": ("DoS", "High", "Approved", ""),
        "DoS Slowhttptest": ("DoS", "High", "Approved", ""),
        "DoS slowloris": ("DoS", "High", "Approved", ""),
        "FTP-Patator": ("Brute Force", "High", "Approved", ""),
        "Heartbleed": ("Exploitation", "High", "Approved", ""),
        "Infiltration": ("Infiltration", "High", "Approved", ""),
        "PortScan": ("Reconnaissance", "High", "Approved", ""),
        "SSH-Patator": ("Brute Force", "High", "Approved", ""),
        "Web Attack � Brute Force": ("Brute Force", "Medium", "Needs Review", "Confirm original encoding and attack definition."),
        "Web Attack � Sql Injection": ("Web/Application Attack", "High", "Approved", "SQL injection."),
        "Web Attack � XSS": ("Web/Application Attack", "High", "Approved", "Cross-site scripting.")
    },

    "CICIDS2018": {
        "Benign": ("Benign", "High", "Approved", ""),
        "Bot": ("Malware/Botnet", "High", "Approved", ""),
        "Brute Force -Web": ("Brute Force", "Medium", "Needs Review", "Verify source definition."),
        "Brute Force -XSS": ("Web/Application Attack", "Medium", "Needs Review", "Verify whether this label represents XSS."),
        "DDOS attack-HOIC": ("DDoS", "High", "Approved", ""),
        "DDOS attack-LOIC-UDP": ("DDoS", "High", "Approved", ""),
        "DDoS attacks-LOIC-HTTP": ("DDoS", "High", "Approved", ""),
        "DoS attacks-GoldenEye": ("DoS", "High", "Approved", ""),
        "DoS attacks-Hulk": ("DoS", "High", "Approved", ""),
        "DoS attacks-SlowHTTPTest": ("DoS", "High", "Approved", ""),
        "DoS attacks-Slowloris": ("DoS", "High", "Approved", ""),
        "FTP-BruteForce": ("Brute Force", "High", "Approved", ""),
        "Infilteration": ("Infiltration", "High", "Approved", "Original dataset spelling retained."),
        "SQL Injection": ("Web/Application Attack", "High", "Approved", ""),
        "SSH-Bruteforce": ("Brute Force", "High", "Approved", "")
    },

    "CICIoT2023": {
        "Backdoor_Malware": ("Malware/Botnet", "High", "Approved", ""),
        "BenignTraffic": ("Benign", "High", "Approved", ""),
        "BrowserHijacking": ("Malware/Botnet", "Medium", "Needs Review", "Confirm attack taxonomy."),
        "CommandInjection": ("Web/Application Attack", "High", "Approved", ""),
        "DDoS-ACK_Fragmentation": ("DDoS", "High", "Approved", ""),
        "DDoS-HTTP_Flood": ("DDoS", "High", "Approved", ""),
        "DDoS-ICMP_Flood": ("DDoS", "High", "Approved", ""),
        "DDoS-ICMP_Fragmentation": ("DDoS", "High", "Approved", ""),
        "DDoS-PSHACK_Flood": ("DDoS", "High", "Approved", ""),
        "DDoS-RSTFINFlood": ("DDoS", "High", "Approved", ""),
        "DDoS-SYN_Flood": ("DDoS", "High", "Approved", ""),
        "DDoS-SlowLoris": ("DDoS", "High", "Approved", ""),
        "DDoS-SynonymousIP_Flood": ("DDoS", "High", "Approved", ""),
        "DDoS-TCP_Flood": ("DDoS", "High", "Approved", ""),
        "DDoS-UDP_Flood": ("DDoS", "High", "Approved", ""),
        "DDoS-UDP_Fragmentation": ("DDoS", "High", "Approved", ""),
        "DNS_Spoofing": ("Spoofing/MITM", "High", "Approved", ""),
        "DictionaryBruteForce": ("Brute Force", "High", "Approved", ""),
        "DoS-HTTP_Flood": ("DoS", "High", "Approved", ""),
        "DoS-SYN_Flood": ("DoS", "High", "Approved", ""),
        "DoS-TCP_Flood": ("DoS", "High", "Approved", ""),
        "DoS-UDP_Flood": ("DoS", "High", "Approved", ""),
        "MITM-ArpSpoofing": ("Spoofing/MITM", "High", "Approved", ""),
        "Mirai-greeth_flood": ("Malware/Botnet", "Medium", "Needs Review", "Mirai botnet attack; may also represent DDoS behavior."),
        "Mirai-greip_flood": ("Malware/Botnet", "Medium", "Needs Review", "Mirai botnet attack; may also represent DDoS behavior."),
        "Mirai-udpplain": ("Malware/Botnet", "Medium", "Needs Review", "Mirai botnet attack; may also represent DDoS behavior."),
        "Recon-HostDiscovery": ("Reconnaissance", "High", "Approved", ""),
        "Recon-OSScan": ("Reconnaissance", "High", "Approved", ""),
        "Recon-PingSweep": ("Reconnaissance", "High", "Approved", ""),
        "Recon-PortScan": ("Reconnaissance", "High", "Approved", ""),
        "SqlInjection": ("Web/Application Attack", "High", "Approved", ""),
        "Uploading_Attack": ("Other / Needs Review", "Low", "Needs Review", "Attack subtype requires investigation."),
        "VulnerabilityScan": ("Reconnaissance", "High", "Approved", ""),
        "XSS": ("Web/Application Attack", "High", "Approved", "")
    },

    "UNSW-NB15": {
        "Analysis": ("Other / Needs Review", "Low", "Needs Review", "Broad category; inspect source taxonomy."),
        "Backdoor": ("Malware/Botnet", "Medium", "Needs Review", "Confirm whether to group with malware."),
        "DoS": ("DoS", "High", "Approved", ""),
        "Exploits": ("Exploitation", "High", "Approved", ""),
        "Fuzzers": ("Other / Needs Review", "Low", "Needs Review", "Fuzzing is a technique, not one specific attack family."),
        "Generic": ("Other / Needs Review", "Low", "Needs Review", "Broad source category; do not assume a specific family."),
        "Normal": ("Benign", "High", "Approved", ""),
        "Reconnaissance": ("Reconnaissance", "High", "Approved", ""),
        "Shellcode": ("Exploitation", "Medium", "Needs Review", "Could also be treated as malware; confirm taxonomy."),
        "Worms": ("Malware/Botnet", "High", "Approved", "")
    }
}

if not INPUT.exists():
    raise FileNotFoundError(f"Input report not found: {INPUT}")

with INPUT.open("r", encoding="utf-8") as f:
    report = json.load(f)

rows = []

for dataset, details in report.items():
    targets = details.get("targets", {})

    for target, labels in targets.items():
        for label, count in labels.items():

            # UNSW binary target: preserve separately from multiclass categories.
            if dataset == "UNSW-NB15" and target == "label":
                if label == "0":
                    category = "Benign"
                    confidence = "High"
                    status = "Approved"
                    notes = "Binary target: normal traffic."
                else:
                    category = "Attack (Binary)"
                    confidence = "High"
                    status = "Keep Separate"
                    notes = "Binary target only; attack subtype is not available here."

            else:
                mapping = M.get(dataset, {}).get(label)

                if mapping:
                    category, confidence, status, notes = mapping
                else:
                    category = "Other / Needs Review"
                    confidence = "Low"
                    status = "Needs Review"
                    notes = "No explicit mapping found."

            rows.append({
                "dataset": dataset,
                "target_column": target,
                "original_label": label,
                "record_count": count,
                "common_category": category,
                "confidence": confidence,
                "review_status": status,
                "notes": notes
            })

fields = [
    "dataset",
    "target_column",
    "original_label",
    "record_count",
    "common_category",
    "confidence",
    "review_status",
    "notes"
]

with OUTPUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("=" * 65)
print("NEUROSHIELD ATTACK-LABEL MAPPING")
print("=" * 65)
print("Mapping rows:", len(rows))
print("Approved:", sum(r["review_status"] == "Approved" for r in rows))
print("Needs Review:", sum(r["review_status"] == "Needs Review" for r in rows))
print("Keep Separate:", sum(r["review_status"] == "Keep Separate" for r in rows))
print("\nCategory distribution:")

from collections import Counter
counts = Counter(r["common_category"] for r in rows)

for category, count in sorted(counts.items()):
    print(f"  {category}: {count} label entries")

print("\nSaved:", OUTPUT)
print("Original labels and cleaned datasets were not modified.")
