# Architecture

## Current implementation

The `edgebench.config` module loads a small JSON configuration and validates its values. It uses only the Python standard library. Tests run without datasets or ML libraries.

## Planned system

```text
Streamlit dashboard -> FastAPI -> application services
                                  |       |       |
                               training export  benchmark
                                  |       |       |
                               PyTorch   ONNX   inference backend
                                  \       |       /
                                   artifact storage
                                           |
                             MLflow runs + PostgreSQL metadata
```

The dashboard reads results through the API. A background worker will handle long jobs. Large model files will live in artifact storage, with references in the database.

Training produces a checkpoint. Export produces an ONNX model. Quantization creates an INT8 candidate using training-only calibration data. Evaluation compares candidates on the same held-out test set.

The first inference backend will use ONNX Runtime on CPU. Future backends will share the same input/output contract when needed. Benchmarks will record hardware, runtime, thread count, warm-up and timing boundaries.

The diagram describes the target design. Services beyond configuration loading are pending.
