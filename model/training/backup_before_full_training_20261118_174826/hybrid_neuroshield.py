"""
NeuroShield Hybrid Architecture
CNN + Autoencoder + Conditional LSTM

IMPORTANT:
- Architecture definition only.
- No dataset loading.
- No training.
- No synthetic temporal sequences.
- Training gate remains disabled.
"""

import torch
import torch.nn as nn


DATASET_INPUTS = {
    "cicids2017": 78,
    "cicids2018": 79,
    "ciciot2023": 46,
    "unsw_nb15": 34,
}

COMMON_LATENT_DIM = 64


class CNNBranch(nn.Module):
    """1D CNN feature extractor over the fixed feature representation."""

    def __init__(self, input_dim: int, latent_dim: int = COMMON_LATENT_DIM):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.AdaptiveAvgPool1d(1),
        )

        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, latent_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        # x: [batch, features]
        x = x.unsqueeze(1)
        x = self.conv(x)
        return self.projection(x)


class AutoencoderBranch(nn.Module):
    """Feature reconstruction branch used for representation learning."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = COMMON_LATENT_DIM,
    ):
        super().__init__()

        bottleneck = max(16, latent_dim // 2)

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, bottleneck),
            nn.ReLU(),
            nn.Linear(bottleneck, latent_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, bottleneck),
            nn.ReLU(),
            nn.Linear(bottleneck, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return latent, reconstruction


class ConditionalLSTMBranch(nn.Module):
    """
    Optional temporal branch.

    This branch is only valid when an externally verified temporal grouping
    is available. It does NOT construct artificial sequences.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

    def forward(self, sequence):
        # sequence: [batch, sequence_length, features]
        output, (hidden, _) = self.lstm(sequence)
        return hidden[-1]


class HybridNeuroShieldModel(nn.Module):
    """
    Hybrid NeuroShield model.

    CNN + Autoencoder are the default branches.

    LSTM is optional and must only be enabled when valid temporal
    sequence metadata has been established.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        use_lstm: bool = False,
        latent_dim: int = COMMON_LATENT_DIM,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.use_lstm = use_lstm

        self.cnn = CNNBranch(
            input_dim=input_dim,
            latent_dim=latent_dim,
        )

        self.autoencoder = AutoencoderBranch(
            input_dim=input_dim,
            latent_dim=latent_dim,
        )

        fusion_dim = latent_dim * 2

        if use_lstm:
            self.lstm = ConditionalLSTMBranch(
                input_dim=input_dim,
                hidden_dim=latent_dim,
            )
            fusion_dim += latent_dim
        else:
            self.lstm = None

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, sequence=None):
        cnn_latent = self.cnn(x)

        ae_latent, reconstruction = self.autoencoder(x)

        representations = [
            cnn_latent,
            ae_latent,
        ]

        if self.use_lstm:
            if sequence is None:
                raise ValueError(
                    "LSTM is enabled but no verified temporal sequence "
                    "was supplied. Synthetic sequences are prohibited."
                )

            lstm_latent = self.lstm(sequence)
            representations.append(lstm_latent)

        fused = torch.cat(representations, dim=1)

        logits = self.classifier(fused)

        return {
            "logits": logits,
            "cnn_latent": cnn_latent,
            "autoencoder_latent": ae_latent,
            "reconstruction": reconstruction,
            "lstm_latent": (
                representations[-1]
                if self.use_lstm
                else None
            ),
        }


def build_model(dataset_name: str, num_classes: int, use_lstm: bool = False):
    """
    Construct a dataset-specific model.

    This function creates model weights only in memory.
    It does not train or save a trained model.
    """

    if dataset_name not in DATASET_INPUTS:
        raise ValueError(
            f"Unknown dataset: {dataset_name}"
        )

    input_dim = DATASET_INPUTS[dataset_name]

    return HybridNeuroShieldModel(
        input_dim=input_dim,
        num_classes=num_classes,
        use_lstm=use_lstm,
    )


def architecture_summary():
    return {
        "architecture": "Hybrid CNN + Autoencoder + Conditional LSTM",
        "default_lstm": False,
        "latent_dimension": COMMON_LATENT_DIM,
        "datasets": DATASET_INPUTS,
        "training_enabled": False,
        "synthetic_sequences": False,
    }
