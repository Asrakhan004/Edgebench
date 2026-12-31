# Project roadmap

## Progress

| Phase | Scope | Status |
|---|---|---|
| 0 | Environment assessment and design | Complete |
| 1 | Package, configuration, linting and tests | Complete |
| 2 | Oxford-IIIT Pet acquisition, splits and preprocessing | Complete |
| 3 | MobileNetV3-Small and ResNet18 training and validation | Complete |
| 4 | ONNX export, static INT8 calibration and validation | Pending |
| 5 | Repeated benchmarks and JSON/CSV reports | Pending |
| 6 | MLflow experiment tracking | Pending |
| 7 | FastAPI, worker, PostgreSQL and migrations | Pending |
| 8 | Streamlit and Plotly dashboard | Pending |
| 9 | Docker Compose and GitHub Actions | Pending |
| 10 | QAT, pruning, sensitivity and supported precision experiments | Pending |
| 11 | Portfolio documentation and measured results | Pending |

## Phase 1 verification

On Windows with Python 3.13.1, all 10 tests passed. Ruff lint and formatting checks passed. The example configuration loaded successfully.

## Phase 2 verification

- Oxford-IIIT Pet downloaded and extracted manually.
- All 7,349 annotated images decoded successfully in the local integrity check.
- Training and validation splits saved and breed counts checked.
- Image preprocessing, ImageNet normalization and training augmentation implemented.
- Saved split records and individual sample loading verified.
- NumPy-to-PyTorch conversion verified with the CPU build.
- The latest reported run passed 46 tests and Ruff checks.

The download script was tested with local fixtures. A live download through the Oxford server remains unverified. Preserve the official test set for final evaluation.

## Next milestone

Start ONNX export and static INT8 calibration. Reserve the official test set for final evaluation after model selection.

## Known limitations

- Optimization and benchmark results are not available yet.
- Python 3.13, CPU PyTorch 2.7.1 and Torchvision 0.22.1 were verified locally.
- No CUDA device or Docker command was detected during the initial assessment.


## Phase 3 progress

- MobileNetV3-Small feature extraction, training and validation loops are implemented.
- A small real-data smoke run was reported successfully.
- The full-split training script saves the best validation-loss checkpoint and epoch history.
- A five-epoch MobileNet run was reported complete, with 90.35% best validation accuracy.
- Detailed validation metrics and a saved report are available.
- Early stopping is implemented with validation-loss patience and best-checkpoint saving.
- The reported early-stopping MobileNet run stopped at epoch 7 and retained epoch 4 by validation loss.
- ResNet18 model, training and validation scripts and synthetic tests are implemented.
- Reported ResNet18 run completed 10 epochs; best validation loss 0.2703 at epoch 9.
- Reported validation accuracy and macro F1 were 91.58% and 91.31% for ResNet18, and 90.35% and 89.88% for MobileNetV3-Small.
- Optional validation-loss plateau scheduling is now implemented and tested. The reported runs used a fixed learning rate.
- Final official test evaluation remains deferred until model selection is complete.
