"""Evaluate a trained ResNet18 checkpoint on validation images."""

import argparse
import json
from pathlib import Path

import torch

from edgebench.data.loaders import make_dataloader
from edgebench.data.torch_dataset import PetDataset
from edgebench.evaluation.metrics import classification_metrics
from edgebench.models.resnet import load_resnet18


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/checkpoints/resnet18_pet_best.pt")
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/oxford_pets"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/reports/resnet18_validation.json")
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Report already exists. Choose a new --output path.")

    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    metadata = checkpoint["metadata"]
    if metadata["model"] != "resnet18":
        raise ValueError("Checkpoint is not a ResNet18 checkpoint")
    model = load_resnet18(num_classes=metadata["num_classes"], pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dataset = PetDataset(args.data_dir, "validation")
    loader = make_dataloader(dataset, batch_size=8)
    actual: list[int] = []
    predicted: list[int] = []
    with torch.inference_mode():
        for images, labels in loader:
            actual.extend(labels.tolist())
            predicted.extend(model(images).argmax(dim=1).tolist())

    results = classification_metrics(actual, predicted, num_classes=metadata["num_classes"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Validation accuracy: {results['accuracy']:.2%}")
    print(f"Report saved to: {args.output}")


if __name__ == "__main__":
    main()
