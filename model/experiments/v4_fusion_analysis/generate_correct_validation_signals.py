from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import sys

ROOT = Path(__file__).resolve().parents[3]

ZERO_DAY_ROOT = ROOT / "model" / "experiments" / "zero_day_2epoch"
EVAL_ROOT = ZERO_DAY_ROOT / "evaluation"
V4_ROOT = ROOT / "model" / "experiments" / "v4_fusion_analysis"

DATA_ROOT = ROOT / "data" / "preprocessed" / "cicids2017" / "validation"
CHECKPOINT = ZERO_DAY_ROOT / "checkpoints" / "best_model.pt"
MEAN_PATH = ZERO_DAY_ROOT / "feature_mean.npy"
STD_PATH = ZERO_DAY_ROOT / "feature_std.npy"
SCHEMA_PATH = ZERO_DAY_ROOT / "feature_schema.json"

OUT_PATH = V4_ROOT / "correct_validation_cnn_signals.npz"
META_PATH = V4_ROOT / "correct_validation_cnn_signals_metadata.json"

EXPECTED_BENIGN = 341404
EXPECTED_HULK = 34630
EXPECTED_TOTAL = 376034

sys.path.insert(0, str(ROOT))

from model.models.hybrid_neuroshield import build_model


def main():

    print("=" * 70)
    print("CORRECTED V4 VALIDATION SIGNAL GENERATION")
    print("=" * 70)

    # ------------------------------------------------------------
    # Safety checks
    # ------------------------------------------------------------

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint missing: {CHECKPOINT}")

    if not MEAN_PATH.exists():
        raise FileNotFoundError(f"Mean file missing: {MEAN_PATH}")

    if not STD_PATH.exists():
        raise FileNotFoundError(f"Std file missing: {STD_PATH}")

    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Schema missing: {SCHEMA_PATH}")

    # ------------------------------------------------------------
    # Load exact frozen V2 feature schema
    # ------------------------------------------------------------

    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)

    feature_order = schema["feature_names"]

    if schema.get("feature_count") != 78:
        raise RuntimeError(
            f"Schema feature_count is not 78: {schema.get('feature_count')}"
        )

    if len(feature_order) != 78:
        raise RuntimeError(
            f"Feature schema contains {len(feature_order)} features, expected 78"
        )

    print(f"[PASS] Frozen V2 schema loaded: {len(feature_order)} features")

    # ------------------------------------------------------------
    # Load frozen normalization
    # ------------------------------------------------------------

    mean = np.load(MEAN_PATH).astype(np.float32)
    std = np.load(STD_PATH).astype(np.float32)

    if mean.shape != (78,):
        raise RuntimeError(f"Mean shape invalid: {mean.shape}")

    if std.shape != (78,):
        raise RuntimeError(f"Std shape invalid: {std.shape}")

    safe_std = np.where(std == 0, 1.0, std)

    print("[PASS] Frozen V2 normalization loaded")

    # ------------------------------------------------------------
    # Load frozen V2 model
    # ------------------------------------------------------------

    model = build_model(
        dataset_name="cicids2017",
        num_classes=14,
        use_lstm=False,
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    print("[PASS] Frozen V2 checkpoint loaded")

    # ------------------------------------------------------------
    # Process validation population
    # ------------------------------------------------------------

    parquet_files = sorted(DATA_ROOT.glob("*.parquet"))

    if not parquet_files:
        raise RuntimeError("No validation Parquet files found")

    all_recon = []
    all_max_prob = []
    all_benign_prob = []
    all_predicted = []
    all_binary = []

    total_rows = 0
    benign_rows = 0
    hulk_rows = 0

    print()
    print(f"Validation files: {len(parquet_files)}")
    print("Selecting ONLY BENIGN and DoS Hulk")
    print()

    with torch.no_grad():

        for parquet_path in parquet_files:

            df = pd.read_parquet(parquet_path)

            if "Label" not in df.columns:
                raise RuntimeError(
                    f"'Label' column missing in {parquet_path.name}"
                )

            labels = df["Label"].astype(str)

            mask = labels.isin(["BENIGN", "DoS Hulk"])

            selected = df.loc[mask].copy()

            if selected.empty:
                continue

            selected_labels = selected["Label"].astype(str)

            binary_labels = (
                selected_labels.eq("DoS Hulk")
                .astype(np.int8)
                .to_numpy()
            )

            missing = [
                feature
                for feature in feature_order
                if feature not in selected.columns
            ]

            if missing:
                raise RuntimeError(
                    f"{parquet_path.name} missing features: {missing}"
                )

            X = (
                selected[feature_order]
                .apply(pd.to_numeric, errors="coerce")
                .to_numpy(dtype=np.float32)
            )

            if not np.isfinite(X).all():
                raise RuntimeError(
                    f"Non-finite source feature values in {parquet_path.name}"
                )

            X = (X - mean) / safe_std

            if not np.isfinite(X).all():
                raise RuntimeError(
                    f"Non-finite normalized values in {parquet_path.name}"
                )

            tensor = torch.from_numpy(X)

            outputs = model(tensor)

            logits = outputs["logits"]
            reconstruction = outputs["reconstruction"]

            probabilities = torch.softmax(logits, dim=1)

            max_probability = (
                probabilities.max(dim=1)
                .values
                .cpu()
                .numpy()
            )

            benign_probability = (
                probabilities[:, 0]
                .cpu()
                .numpy()
            )

            predicted_class = (
                probabilities.argmax(dim=1)
                .cpu()
                .numpy()
            )

            reconstruction_error = (
                (reconstruction - tensor) ** 2
            ).mean(dim=1).cpu().numpy()

            all_recon.append(
                reconstruction_error.astype(np.float32)
            )

            all_max_prob.append(
                max_probability.astype(np.float32)
            )

            all_benign_prob.append(
                benign_probability.astype(np.float32)
            )

            all_predicted.append(
                predicted_class.astype(np.int16)
            )

            all_binary.append(
                binary_labels.astype(np.int8)
            )

            n_benign = int((binary_labels == 0).sum())
            n_hulk = int((binary_labels == 1).sum())

            total_rows += len(selected)
            benign_rows += n_benign
            hulk_rows += n_hulk

            print(
                f"[PASS] {parquet_path.name}: "
                f"{len(selected):,} selected | "
                f"BENIGN={n_benign:,} | "
                f"DoS Hulk={n_hulk:,}"
            )

    # ------------------------------------------------------------
    # Combine
    # ------------------------------------------------------------

    recon = np.concatenate(all_recon)
    max_prob = np.concatenate(all_max_prob)
    benign_prob = np.concatenate(all_benign_prob)
    predicted = np.concatenate(all_predicted)
    binary = np.concatenate(all_binary)

    print()
    print("=" * 70)
    print("POPULATION VERIFICATION")
    print("=" * 70)

    print(f"Total rows    : {total_rows:,}")
    print(f"BENIGN rows   : {benign_rows:,}")
    print(f"DoS Hulk rows : {hulk_rows:,}")

    if benign_rows != EXPECTED_BENIGN:
        raise RuntimeError(
            f"BENIGN mismatch: {benign_rows} != {EXPECTED_BENIGN}"
        )

    if hulk_rows != EXPECTED_HULK:
        raise RuntimeError(
            f"DoS Hulk mismatch: {hulk_rows} != {EXPECTED_HULK}"
        )

    if total_rows != EXPECTED_TOTAL:
        raise RuntimeError(
            f"TOTAL mismatch: {total_rows} != {EXPECTED_TOTAL}"
        )

    print("[PASS] Expected population counts exactly matched")

    # ------------------------------------------------------------
    # Exact alignment with existing V2 evaluation
    # ------------------------------------------------------------

    v2_labels = np.load(
        EVAL_ROOT / "validation_binary_labels.npy"
    )

    v2_recon = np.load(
        EVAL_ROOT / "validation_reconstruction_scores.npy"
    )

    if v2_labels.shape != binary.shape:
        raise RuntimeError(
            f"V2 label shape {v2_labels.shape} != {binary.shape}"
        )

    if v2_recon.shape != recon.shape:
        raise RuntimeError(
            f"V2 reconstruction shape {v2_recon.shape} != {recon.shape}"
        )

    if not np.array_equal(v2_labels, binary):
        raise RuntimeError(
            "Binary label sequence does not exactly match V2 evaluation."
        )

    print("[PASS] Exact V2 binary-label sequence matched")

    # ------------------------------------------------------------
    # Compare reconstruction scores with V2
    # ------------------------------------------------------------

    mean_abs_diff = float(
        np.mean(np.abs(recon - v2_recon))
    )

    max_abs_diff = float(
        np.max(np.abs(recon - v2_recon))
    )

    correlation = float(
        np.corrcoef(recon, v2_recon)[0, 1]
    )

    print()
    print("Reconstruction consistency with V2:")
    print(f"  Mean absolute difference: {mean_abs_diff:.10f}")
    print(f"  Max absolute difference : {max_abs_diff:.10f}")
    print(f"  Correlation             : {correlation:.10f}")

    if not np.isfinite(correlation):
        raise RuntimeError("Invalid reconstruction correlation")

    if correlation < 0.9999:
        raise RuntimeError(
            "Corrected reconstruction scores do not reproduce V2 scores."
        )

    print("[PASS] Reconstruction scores reproduce frozen V2 inference")

    # ------------------------------------------------------------
    # Save corrected signals
    # ------------------------------------------------------------

    np.savez_compressed(
        OUT_PATH,
        reconstruction_error=recon,
        max_probability=max_prob,
        benign_probability=benign_prob,
        predicted_class=predicted,
        binary_label=binary,
    )

    metadata = {
        "experiment": "V4 corrected validation fusion analysis",
        "dataset": "CICIDS2017",
        "held_out_attack": "DoS Hulk",
        "population": "BENIGN + DoS Hulk only",
        "total_rows": int(total_rows),
        "benign_rows": int(benign_rows),
        "dos_hulk_rows": int(hulk_rows),
        "feature_count": 78,
        "checkpoint": str(CHECKPOINT),
        "normalization": "frozen V2 mean/std",
        "training_performed": False,
        "test_data_used": False,
        "datasets_modified": False,
        "v2_checkpoint_modified": False,
        "exact_v2_label_alignment": True,
        "reconstruction_matches_v2": True,
        "output": str(OUT_PATH),
    }

    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print()
    print("=" * 70)
    print("CORRECTED SIGNAL GENERATION COMPLETE")
    print("=" * 70)

    print(f"Output: {OUT_PATH}")
    print()

    print("Reconstruction statistics:")
    print(f"  Mean: {recon.mean():.6f}")
    print(f"  P50 : {np.percentile(recon, 50):.6f}")
    print(f"  P90 : {np.percentile(recon, 90):.6f}")
    print(f"  P95 : {np.percentile(recon, 95):.6f}")
    print(f"  P99 : {np.percentile(recon, 99):.6f}")
    print(f"  Max : {recon.max():.6f}")

    print()
    print("CNN probability statistics:")
    print(f"  Max probability mean    : {max_prob.mean():.6f}")
    print(f"  BENIGN probability mean : {benign_prob.mean():.6f}")

    print()
    print("[PASS] Exact V2 validation population")
    print("[PASS] Exact V2 binary-label alignment")
    print("[PASS] Exact V2 reconstruction reproduction")
    print("[PASS] Frozen V2 checkpoint preserved")
    print("[PASS] Test data NOT USED")
    print("[PASS] Training NOT PERFORMED")
    print("[PASS] Source datasets NOT MODIFIED")
    print("=" * 70)


if __name__ == "__main__":
    main()
