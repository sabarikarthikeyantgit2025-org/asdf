from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
V4_ROOT = ROOT / "model" / "experiments" / "v4_fusion_analysis"

SIGNALS = V4_ROOT / "correct_validation_cnn_signals.npz"

OUT_CSV = V4_ROOT / "correct_fusion_validation_results.csv"
OUT_JSON = V4_ROOT / "correct_fusion_validation_summary.json"


def metrics(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=np.int8)
    y_pred = np.asarray(y_pred, dtype=np.int8)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    total = tp + tn + fp + fn

    accuracy = (tp + tn) / total if total else 0.0

    precision = tp / (tp + fp) if (tp + fp) else 0.0

    recall = tp / (tp + fn) if (tp + fn) else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    specificity = (
        tn / (tn + fp)
        if (tn + fp)
        else 0.0
    )

    balanced = (recall + specificity) / 2.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "specificity": specificity,
        "balanced_accuracy": balanced,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def main():

    print("=" * 70)
    print("CORRECTED V4 CNN + ANOMALY FUSION SEARCH")
    print("=" * 70)

    if not SIGNALS.exists():
        raise FileNotFoundError(
            f"Corrected signal file not found: {SIGNALS}"
        )

    data = np.load(SIGNALS)

    recon = data["reconstruction_error"].astype(np.float64)
    max_prob = data["max_probability"].astype(np.float64)
    benign_prob = data["benign_probability"].astype(np.float64)
    predicted_class = data["predicted_class"]
    labels = data["binary_label"].astype(np.int8)

    n = len(labels)

    print(f"Validation rows: {n:,}")

    if n != 376034:
        raise RuntimeError(
            f"Expected 376,034 rows, found {n}"
        )

    if int((labels == 0).sum()) != 341404:
        raise RuntimeError("BENIGN population mismatch")

    if int((labels == 1).sum()) != 34630:
        raise RuntimeError("DoS Hulk population mismatch")

    if not np.isfinite(recon).all():
        raise RuntimeError("Non-finite reconstruction scores")

    if not np.isfinite(max_prob).all():
        raise RuntimeError("Non-finite CNN probabilities")

    # ------------------------------------------------------------
    # Reconstruction thresholds
    # ------------------------------------------------------------

    recon_thresholds = [
        0.25,
        0.50,
        0.75,
        1.00,
        1.25,
        1.50,
        1.75,
        2.00,
        2.25,
        2.50,
        2.75,
        3.00,
        3.25,
        3.50,
        4.00,
        4.50,
        5.00,
        6.00,
        7.00,
        8.00,
        10.00,
    ]

    cnn_thresholds = [
        0.50,
        0.60,
        0.70,
        0.75,
        0.80,
        0.85,
        0.90,
        0.925,
        0.95,
        0.975,
        0.99,
    ]

    results = []

    # ------------------------------------------------------------
    # Fusion rules
    # ------------------------------------------------------------

    for rt in recon_thresholds:

        anomaly_flag = recon >= rt

        for ct in cnn_thresholds:

            cnn_attack_flag = max_prob < ct

            # AND:
            # Both anomaly and CNN must indicate concern.
            pred_and = (
                anomaly_flag & cnn_attack_flag
            ).astype(np.int8)

            m = metrics(labels, pred_and)

            results.append({
                "fusion": "AND",
                "reconstruction_threshold": rt,
                "cnn_threshold": ct,
                **m,
            })

            # OR:
            # Either branch indicates concern.
            pred_or = (
                anomaly_flag | cnn_attack_flag
            ).astype(np.int8)

            m = metrics(labels, pred_or)

            results.append({
                "fusion": "OR",
                "reconstruction_threshold": rt,
                "cnn_threshold": ct,
                **m,
            })

            # ----------------------------------------------------
            # CNN non-BENIGN probability rule
            # ----------------------------------------------------

            cnn_nonbenign = benign_prob < (1.0 - ct)

            pred_and_benign = (
                anomaly_flag & cnn_nonbenign
            ).astype(np.int8)

            m = metrics(labels, pred_and_benign)

            results.append({
                "fusion": "AND_BENIGN_PROB",
                "reconstruction_threshold": rt,
                "cnn_threshold": ct,
                **m,
            })

            pred_or_benign = (
                anomaly_flag | cnn_nonbenign
            ).astype(np.int8)

            m = metrics(labels, pred_or_benign)

            results.append({
                "fusion": "OR_BENIGN_PROB",
                "reconstruction_threshold": rt,
                "cnn_threshold": ct,
                **m,
            })

    df = pd.DataFrame(results)

    # ------------------------------------------------------------
    # Best candidates
    # ------------------------------------------------------------

    best_f1 = df.loc[
        df["f1"].idxmax()
    ]

    best_precision = df.loc[
        df["precision"].idxmax()
    ]

    best_recall = df.loc[
        df["recall"].idxmax()
    ]

    best_balanced = df.loc[
        df["balanced_accuracy"].idxmax()
    ]

    low_fpr = df[df["fpr"] <= 0.05].copy()

    if not low_fpr.empty:
        best_f1_low_fpr = low_fpr.loc[
            low_fpr["f1"].idxmax()
        ]
    else:
        best_f1_low_fpr = None

    # Candidates where all requested metrics exceed 80%.
    target = df[
        (df["precision"] > 0.80) &
        (df["recall"] > 0.80) &
        (df["f1"] > 0.80) &
        (df["balanced_accuracy"] > 0.80)
    ]

    # ------------------------------------------------------------
    # Save
    # ------------------------------------------------------------

    df.to_csv(
        OUT_CSV,
        index=False
    )

    def row_to_dict(row):
        if row is None:
            return None
        return {
            key: (
                float(value)
                if isinstance(value, (np.floating, float))
                else int(value)
                if isinstance(value, (np.integer, int))
                else value
            )
            for key, value in row.items()
        }

    summary = {
        "validation_rows": int(n),
        "benign_rows": int((labels == 0).sum()),
        "dos_hulk_rows": int((labels == 1).sum()),
        "best_f1": row_to_dict(best_f1),
        "best_precision": row_to_dict(best_precision),
        "best_recall": row_to_dict(best_recall),
        "best_balanced_accuracy": row_to_dict(best_balanced),
        "best_f1_fpr_le_5_percent": row_to_dict(best_f1_low_fpr),
        "target_all_four_above_80_percent": {
            "count": int(len(target)),
            "achieved": bool(len(target) > 0),
        },
        "test_data_used": False,
        "training_performed": False,
        "checkpoint_modified": False,
        "source_dataset_modified": False,
    }

    with open(
        OUT_JSON,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            summary,
            f,
            indent=2
        )

    # ------------------------------------------------------------
    # Display
    # ------------------------------------------------------------

    print()
    print("=" * 70)
    print("BEST F1")
    print("=" * 70)
    print(best_f1.to_string())

    print()
    print("=" * 70)
    print("BEST PRECISION")
    print("=" * 70)
    print(best_precision.to_string())

    print()
    print("=" * 70)
    print("BEST RECALL")
    print("=" * 70)
    print(best_recall.to_string())

    print()
    print("=" * 70)
    print("BEST BALANCED ACCURACY")
    print("=" * 70)
    print(best_balanced.to_string())

    print()
    print("=" * 70)
    print("BEST F1 WITH FPR <= 5%")
    print("=" * 70)

    if best_f1_low_fpr is not None:
        print(best_f1_low_fpr.to_string())
    else:
        print("No candidate has FPR <= 5%")

    print()
    print("=" * 70)
    print("TARGET CHECK")
    print("=" * 70)

    if len(target) > 0:
        print(
            f"[PASS] {len(target)} candidate(s) have "
            "Precision >80%, Recall >80%, F1 >80%, "
            "Balanced Accuracy >80%."
        )
    else:
        print(
            "[INFO] No fusion candidate achieved all four "
            "requested metrics above 80%."
        )

    print()
    print("=" * 70)
    print("SAFETY")
    print("=" * 70)
    print("[PASS] Correct BENIGN + DoS Hulk population used")
    print("[PASS] Validation data only")
    print("[PASS] Test data NOT USED")
    print("[PASS] Training NOT PERFORMED")
    print("[PASS] Checkpoint NOT MODIFIED")
    print("[PASS] Source datasets NOT MODIFIED")
    print()
    print(f"Results CSV: {OUT_CSV}")
    print(f"Summary JSON: {OUT_JSON}")
    print("=" * 70)


if __name__ == "__main__":
    main()
