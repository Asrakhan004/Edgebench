# EdgeBench

EdgeBench will train image classifiers, optimize them and measure the accuracy and speed trade-offs on real hardware.

**Current status:** Dataset preparation and MobileNetV3-Small and ResNet18 training and validation are complete. Optimization and benchmarking are next.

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
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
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

## Train MobileNetV3-Small

With the environment active, the Oxford dataset prepared, and the ML dependencies installed, run from the project root.

~~~powershell
python scripts/train_mobilenet.py --epochs 10 --patience 3 --checkpoint artifacts/checkpoints/mobilenet_new.pt
~~~

This CPU run trains the new classification layer on the full training split and validates after every epoch. It saves the lowest-validation-loss checkpoint and a JSON history in artifacts/checkpoints/. Training can take a while on CPU.

Use --help to see options. To start another run, choose a new --checkpoint path. The script refuses to overwrite an existing checkpoint. The first run may download pretrained weights into artifacts/torch_cache/ if they are not already present.



## Train and evaluate ResNet18

With the ML environment active and the dataset prepared, choose a new checkpoint path for each training run.

~~~powershell
python scripts/train_resnet.py --epochs 10 --patience 3 --checkpoint artifacts/checkpoints/resnet18_new.pt
python scripts/evaluate_resnet.py --checkpoint artifacts/checkpoints/resnet18_new.pt --output artifacts/reports/resnet18_new_validation.json
~~~

Both training scripts support `--lr-scheduler plateau` as an optional learning-rate schedule. It halves the rate after two consecutive epochs without sufficient validation-loss improvement. The default is a fixed learning rate. Histories record the learning rate used each epoch.

Validation results guide model selection. Keep the official test split held out until final evaluation.
