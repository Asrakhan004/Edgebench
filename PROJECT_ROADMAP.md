# Project roadmap

## Progress

| Phase | Scope | Status |
|---|---|---|
| 0 | Environment assessment and design | Complete |
| 1 | Package, configuration, linting and tests | Complete |
| 2 | Oxford-IIIT Pet acquisition, splits and preprocessing | In progress |
| 3 | MobileNetV3-Small and ResNet18 training and evaluation | Pending |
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

## Next milestone

The dataset was downloaded and extracted manually. All 7,349 images decoded successfully in the local integrity check. The training/validation split was saved and breed counts checked. Image preprocessing loads, crops and resizes images to RGB, scales pixels into float32 arrays in channel-height-width order, and provides ImageNet normalization. Saved split records and individual sample loading are implemented. A download script now checks archive checksums and extracts missing folders. The latest full test run passed 44 tests.

The download script was tested with local fixtures. A live download through the Oxford server remains unverified. PyTorch tensor conversion and final end-to-end split-to-sample verification remain pending. Preserve the official test set for final evaluation.

## Known limitations

- No model training, inference, optimization or benchmark results exist yet.
- Python 3.13 is used for the foundation on this machine. ML dependency compatibility still needs verification.
- No CUDA device or Docker command was detected during the initial assessment.
