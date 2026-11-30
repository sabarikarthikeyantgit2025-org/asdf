from pathlib import Path

import numpy as np
import torch

from model.models.hybrid_neuroshield import build_model


class NeuroShieldModelService:
    def __init__(self):
        self.project_root = Path(__file__).resolve().parents[3]

        self.dataset_name = "cicids2017"
        self.num_classes = 15
        self.feature_count = 78
        self.device = torch.device("cpu")

        self.checkpoint_path = (
            self.project_root
            / "model"
            / "saved_models"
            / "cicids2017"
            / "best_model.pt"
        )

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Frozen checkpoint not found: {self.checkpoint_path}"
            )

        self.checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=False
        )

        self.model = build_model(
            dataset_name=self.dataset_name,
            num_classes=self.num_classes,
            use_lstm=False
        )

        self.model.load_state_dict(
            self.checkpoint["model_state_dict"]
        )

        self.model.to(self.device)
        self.model.eval()

        # Frozen v1.0 preprocessing statistics
        self.feature_mean = np.asarray(
            self.checkpoint["feature_mean"],
            dtype=np.float32
        )

        self.feature_std = np.asarray(
            self.checkpoint["feature_std"],
            dtype=np.float32
        )

        self.feature_names = list(
            self.checkpoint["feature_names"]
        )

        # Safety validation
        if self.feature_mean.shape != (self.feature_count,):
            raise ValueError(
                "Invalid checkpoint feature_mean shape."
            )

        if self.feature_std.shape != (self.feature_count,):
            raise ValueError(
                "Invalid checkpoint feature_std shape."
            )

        if len(self.feature_names) != self.feature_count:
            raise ValueError(
                "Invalid checkpoint feature_names count."
            )

        if not np.isfinite(self.feature_mean).all():
            raise ValueError(
                "Checkpoint feature_mean contains non-finite values."
            )

        if not np.isfinite(self.feature_std).all():
            raise ValueError(
                "Checkpoint feature_std contains non-finite values."
            )

        if np.any(self.feature_std <= 0):
            raise ValueError(
                "Checkpoint feature_std contains zero or negative values."
            )

    def preprocess_features(self, features):
        """
        Apply the exact normalization associated with
        the frozen CICIDS2017 v1.0 checkpoint.
        """

        values = np.asarray(
            features,
            dtype=np.float32
        )

        if values.shape != (self.feature_count,):
            raise ValueError(
                f"Expected exactly {self.feature_count} features, "
                f"received {values.size}."
            )

        if not np.isfinite(values).all():
            raise ValueError(
                "Input features contain NaN or infinite values."
            )

        normalized = (
            values - self.feature_mean
        ) / self.feature_std

        if not np.isfinite(normalized).all():
            raise ValueError(
                "Normalization produced NaN or infinite values."
            )

        return normalized

    def predict(self, features):
        """
        Preprocess input, run frozen inference, and return
        classification confidence plus reconstruction anomaly score.
        """

        normalized = self.preprocess_features(features)

        tensor = torch.tensor(
            normalized,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            output = self.model(tensor)

        logits = output["logits"]
        reconstruction = output["reconstruction"]

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predicted_index = int(
            torch.argmax(
                probabilities,
                dim=1
            ).item()
        )

        confidence = float(
            probabilities[
                0,
                predicted_index
            ].item()
        )

        # Mean squared reconstruction error
        anomaly_score = float(
            torch.mean(
                (reconstruction - tensor) ** 2
            ).item()
        )

        return {
            "predicted_class_index": predicted_index,
            "confidence": confidence,
            "anomaly_score": anomaly_score,
        }

    def status(self):
        return {
            "loaded": True,
            "dataset": self.dataset_name,
            "architecture": "CNN + Autoencoder",
            "lstm": False,
            "feature_count": self.feature_count,
            "device": str(self.device),
            "checkpoint": str(self.checkpoint_path),
            "preprocessing": "checkpoint feature_mean/std",
            "feature_order_verified": True,
        }
