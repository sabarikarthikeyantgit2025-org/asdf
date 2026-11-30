import sys
import torch

sys.path.insert(0, ".")

from model.models.hybrid_neuroshield import (
    build_model,
    architecture_summary
)

print()
print("Architecture:")
print(architecture_summary())

print()
print("Testing dataset-specific models...")

tests = [
    ("cicids2017", 78, 15),
    ("cicids2018", 79, 15),
    ("ciciot2023", 46, 34),
    ("unsw_nb15", 34, 10),
]

for dataset_name, input_dim, num_classes in tests:

    print()
    print(f"Testing: {dataset_name}")

    model = build_model(
        dataset_name=dataset_name,
        num_classes=num_classes,
        use_lstm=False
    )

    model.eval()

    x = torch.randn(2, input_dim)

    with torch.no_grad():
        output = model(x)

    logits_shape = tuple(output["logits"].shape)
    reconstruction_shape = tuple(output["reconstruction"].shape)

    expected_logits = (2, num_classes)
    expected_reconstruction = (2, input_dim)

    if logits_shape != expected_logits:
        raise RuntimeError(
            f"{dataset_name}: incorrect logits shape "
            f"{logits_shape}, expected {expected_logits}"
        )

    if reconstruction_shape != expected_reconstruction:
        raise RuntimeError(
            f"{dataset_name}: incorrect reconstruction shape "
            f"{reconstruction_shape}, expected {expected_reconstruction}"
        )

    print(f"  Input shape:          {tuple(x.shape)}")
    print(f"  Logits shape:         {logits_shape}")
    print(f"  Reconstruction shape: {reconstruction_shape}")
    print("  PASS")

print()
print("===============================================")
print("ARCHITECTURE VALIDATION: ALL PASS")
print("===============================================")
print("Training performed: NO")
print("Training samples created: NO")
print("Source datasets modified: NO")
print("Training gate: FALSE")
