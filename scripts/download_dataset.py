"""Download Oxford-IIIT Pet into the local data directory."""

import argparse
from pathlib import Path

from edgebench.data.download import download_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/oxford_pets"))
    args = parser.parse_args()
    download_dataset(args.data_dir)


if __name__ == "__main__":
    main()
