# EdgeBench

EdgeBench will train image classifiers, optimize them and measure the accuracy and speed trade-offs on real hardware.

**Current status:** Dataset preparation is complete. Training, inference and benchmarking are planned.

## Get started on Windows

Use Python 3.12 or 3.13 for the foundation. Python 3.12 is the planned ML environment until the full dependency set is tested.

In PowerShell, open this folder and run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

The first command creates an isolated Python environment. The second installs this project and its test tools into that environment. It requires internet access. The remaining commands check the code.

If Windows reports a filename-length error during installation, use a shorter temporary folder for that PowerShell session before retrying the install

```powershell
New-Item -ItemType Directory -Force work/tmp | Out-Null
$env:TEMP = (Resolve-Path work/tmp).Path
$env:TMP = $env:TEMP
```

## Try the configuration loader

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from edgebench.config import ExperimentConfig; print(ExperimentConfig.from_json(Path('configs/example.json')))"
```

`configs/example.json` contains a name, random seed and batch size. It does not start training.

## Install PyTorch on Windows

With the project virtual environment active, install the CPU build first.

```powershell
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,ml]"
```

The `ml` extra records the optional PyTorch dependency. The first command selects the CPU package source.

## Obtain Oxford-IIIT Pet

From the project folder with the virtual environment active, run

```powershell
python scripts/download_dataset.py
```

This downloads the [Oxford archives](https://www.robots.ox.ac.uk/~vgg/data/pets/), checks their published checksums and extracts them into `data/oxford_pets/`. Allow roughly 800 MB for downloads plus space for extracted files. The script skips existing `images/` and `annotations/` folders without verifying their contents. Use the image checker to validate existing images. To choose another location, pass `--data-dir <path>`.

Oxford provides the dataset under CC BY-SA 4.0. See the source page for attribution and image copyright details.

See [ARCHITECTURE.md](ARCHITECTURE.md), [SYSTEM_REQUIREMENTS.md](SYSTEM_REQUIREMENTS.md) and [PROJECT_ROADMAP.md](PROJECT_ROADMAP.md) for the design, machine assessment and progress.
