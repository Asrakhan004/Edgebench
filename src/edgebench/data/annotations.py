"""Read Oxford-IIIT Pet annotation lists."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PetAnnotation:
    """One image and its official one-based annotation IDs."""

    image_id: str
    class_id: int
    species_id: int
    breed_id: int

    @property
    def class_index(self) -> int:
        """Return the zero-based index used by classification models."""
        return self.class_id - 1


def read_annotations(path: Path) -> list[PetAnnotation]:
    """Read a trainval.txt or test.txt list, checking each row."""
    records: list[PetAnnotation] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        try:
            if len(fields) != 4:
                raise ValueError("expected four fields")
            image_id = fields[0]
            if any(char in image_id for char in "/\\.") or image_id in seen:
                raise ValueError("invalid or duplicate image ID")
            class_id, species_id, breed_id = map(int, fields[1:])
            if not 1 <= class_id <= 37 or species_id not in (1, 2) or breed_id < 1:
                raise ValueError("annotation IDs are out of range")
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
        records.append(PetAnnotation(image_id, class_id, species_id, breed_id))
        seen.add(image_id)
    if not records:
        raise ValueError(f"{path}: no annotations found")
    return records
