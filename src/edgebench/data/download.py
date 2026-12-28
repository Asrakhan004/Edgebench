"""Download and extract the official Oxford-IIIT Pet archives."""

import hashlib
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

BASE_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data"
ARCHIVES = (
    ("images.tar.gz", "images", "5c4f3ee8e5d25df40f4fd59f6f01d64e"),
    ("annotations.tar.gz", "annotations", "95a8c909bbe2e81eed6a22bccdf3f68f"),
)


def fetch_archive(url: str, destination: Path, expected_md5: str) -> None:
    """Download an archive and check its published dataset checksum."""
    with urlopen(url, timeout=60) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output)
    with destination.open("rb") as file:
        actual_md5 = hashlib.file_digest(file, "md5").hexdigest()
    if actual_md5 != expected_md5:
        raise ValueError(f"Checksum mismatch for {destination.name}")


def download_dataset(dataset_dir: Path) -> None:
    """Install missing archive folders without replacing existing folders."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for archive_name, folder_name, checksum in ARCHIVES:
        target = dataset_dir / folder_name
        if target.is_dir():
            print(f"Skipping existing folder {target}")
            continue
        if target.exists():
            raise FileExistsError(f"Cannot create folder over {target}")
        with tempfile.TemporaryDirectory(dir=dataset_dir) as temp:
            staging = Path(temp)
            archive = staging / archive_name
            print(f"Downloading {archive_name}")
            fetch_archive(f"{BASE_URL}/{archive_name}", archive, checksum)
            with tarfile.open(archive, "r:gz") as tar:
                tar.extractall(staging, filter="data")
            extracted = staging / folder_name
            if not extracted.is_dir():
                raise ValueError(f"{archive_name} did not contain {folder_name}")
            shutil.move(str(extracted), str(target))
