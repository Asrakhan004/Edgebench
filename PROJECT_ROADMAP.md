# Project roadmap

## Progress

| Phase | Scope | Status |
|---|---|---|
| 0 | Environment assessment and design | Complete |
| 1 | Package, configuration, linting and tests | Complete |
| 2 | Oxford-IIIT Pet acquisition, splits and preprocessing | Pending |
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

Build the dataset module. Preserve the official test split, create a seeded validation split from training data, and test split reproducibility with small fixtures.

## Known limitations

- No model training, inference, optimization or benchmark results exist yet.
- Python 3.13 is used for the foundation on this machine. ML dependency compatibility still needs verification.
- No CUDA device or Docker command was detected during the initial assessment.
