"""Save a repeatable training/validation split for Oxford-IIIT Pet."""

import json
from pathlib import Path

from edgebench.data.annotations import read_annotations
from edgebench.data.splits import split_dataset

dataset_dir = Path("data/oxford_pets")
output_path = dataset_dir / "split.json"
seed = 42

if output_path.exists():
    raise SystemExit(f"{output_path} already exists. Keep or rename it before running again.")

records = read_annotations(dataset_dir / "annotations" / "trainval.txt")
image_ids = [record.image_id for record in records]
train, validation = split_dataset(image_ids, validation_fraction=0.2, seed=seed)

output = {"seed": seed, "train": train, "validation": validation}
with output_path.open("x", encoding="utf-8") as file:
    json.dump(output, file, indent=2)

print(f"Split saved to {output_path}")
print(f"Training: {len(train)}")
print(f"Validation: {len(validation)}")
