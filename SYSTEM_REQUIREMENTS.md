# EdgeBench system requirements

## Observed development environment

Inspection date 2026-12-26. Values describe the environment visible to the inspection process and can change.

| Component | Observation |
|---|---|
| OS | Windows 11 x64, build 26300 as reported by Python. Registry reports Professional, display version 26H2, and legacy product name Windows 10 Pro. |
| CPU | AMD Ryzen 5 5500U with Radeon Graphics. 12 logical processors visible. AMD specifies 6 cores and 12 threads. |
| RAM | 7.33 GiB total, approximately 0.60 GiB available during inspection. Available memory is variable. |
| Graphics | AMD Radeon(TM) Graphics reported by the Windows display registry. Dedicated VRAM could not be determined. |
| CUDA | NVIDIA driver library could not be loaded and nvidia-smi was not on PATH. No usable CUDA device was established. |
| Disk | C: 99.57 GiB total, 8.00 GiB free. D: 376.36 GiB total, 363.10 GiB free. Free space is a snapshot. |
| Python | Python 3.13.1, C:\Program Files\Python313\python.exe. The Python launcher listed only 3.13. |
| Git | 2.47.1.windows.2 available. Workspace was not a Git repository. |
| Docker | docker was not on PATH; Compose could not be checked. |
| Python packages | pip 26.0.1 and NumPy 2.2.2 found in the inspected interpreter. PyTorch, torchvision, ONNX, ONNX Runtime, FastAPI and pytest were not installed there. |

Windows CIM queries were denied in the inspection environment. CPU and display names were obtained from the registry, RAM and disk through Windows/Python APIs. GPU memory was not measured. Absence from PATH does not prove a tool is absent from the machine.

## Recommended configuration

Use Windows natively for Python development, tests, API work and CPU inference. Start with Python 3.12 in a project-local virtual environment for broad binary-wheel compatibility. Keep the existing Python installation. Confirm the exact PyTorch/torchvision pairing and ONNX Runtime wheels before pinning dependencies. Python 3.13 may also work with compatible releases, but is not the initial target.

Keep large datasets, checkpoints, virtual environments and container storage off C: where feasible. D: has substantially more space. Use ignored artifact directories and configure their paths explicitly. Close memory-heavy applications before benchmarking. Avoid running training, containers and the dashboard concurrently on this machine.

## Workload placement

| Workload | Location |
|---|---|
| Unit tests, API development, small smoke runs | Local CPU |
| ONNX export, static INT8 calibration, CPU benchmarking | Local, with small batches and bounded datasets |
| Full transfer learning and repeated training | Colab GPU if available, or slow local CPU runs |
| PostgreSQL, MLflow and Compose integration | Later, after Docker availability and resource settings are reviewed |
| Embedded evaluation | Future hardware only |

Colab runtimes and accelerators vary. Save configurations, checkpoints and environment metadata to durable storage and record the actual device. Measure local CPU and Colab GPU results separately.

## Setup policy

No packages were installed and no system settings were changed during inspection. Before installing anything, explain the commands, download/storage implications and scope. Create a local virtual environment only after approval. Docker Desktop and WSL2 are optional later choices and can require system changes.

## References

- AMD processor specifications: https://www.amd.com/en/newsroom/press-releases/2021-1-12-amd-announces-world-s-best-mobile-processors-in-c.html
- PyTorch installation selector: https://docs.pytorch.org/get-started/locally/
- Python virtual environments: https://docs.python.org/3.12/library/venv.html
- ONNX Runtime installation: https://onnxruntime.ai/docs/install/
- ONNX Runtime quantization: https://onnxruntime.ai/docs/performance/quantization
- ONNX Runtime float16 limitations: https://onnxruntime.ai/docs/performance/model-optimizations/float16.html
