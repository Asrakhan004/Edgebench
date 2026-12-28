import json
from collections import Counter
from pathlib import Path

from edgebench.data.annotations import read_annotations

data_dir = Path("data/oxford_pets")

records = read_annotations(data_dir / "annotations" / "trainval.txt")
labels = {record.image_id: record.class_id for record in records}
split = json.loads((data_dir / "split.json").read_text(encoding="utf-8"))

train_counts = Counter(labels[image_id] for image_id in split["train"])
val_counts = Counter(labels[image_id] for image_id in split["validation"])

for breed_id in sorted(train_counts.keys() | val_counts.keys()):
    print(f"Breed {breed_id}: Train={train_counts[breed_id]}, Val={val_counts[breed_id]}")
