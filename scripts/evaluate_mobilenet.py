"""Evaluate the saved MobileNet model on validation images."""

import json
from pathlib import Path

import torch
from torchvision.models import mobilenet_v3_small

from edgebench.data.loaders import make_dataloader
from edgebench.data.torch_dataset import PetDataset
from edgebench.evaluation.metrics import classification_metrics


def main() -> None:
    torch.set_num_threads(2)

    # Load the trained model
    checkpoint = torch.load(
        "artifacts/checkpoints/mobilenet_pet_best.pt",
        map_location="cpu",
        weights_only=True,
    )

    model = mobilenet_v3_small(weights=None)
    model.classifier[-1] = torch.nn.Linear(1024, 37)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Load validation images
    dataset = PetDataset(Path("data/oxford_pets"), "validation")
    loader = make_dataloader(dataset, batch_size=8)

    actual = []
    predicted = []

    # Make predictions without training
    with torch.inference_mode():
        for images, labels in loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            actual.extend(labels.tolist())
            predicted.extend(predictions.tolist())

    # Calculate and save results
    results = classification_metrics(actual, predicted)
    print(f"Validation accuracy: {results['accuracy']:.2%}")

    output = Path("artifacts/reports/mobilenet_validation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Report saved to: {output}")


if __name__ == "__main__":
    main()
