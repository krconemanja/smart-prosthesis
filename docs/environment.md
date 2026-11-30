# Development Environment

Hardware and software used for development, training, and timing measurements. Last updated 2026-11-30.

## Host

| Item | Specification |
|---|---|
| OS | Ubuntu 26.04.1 LTS |
| Kernel | 7.0.0-44-generic |
| CPU | AMD Ryzen AI 7 350 w/ Radeon 860M (16 threads) |
| RAM | 30 GiB |
| GPU | None used; PyTorch CPU build |

All training and inference timings reported for this project are CPU-only on this machine.

## Toolchain

| Tool | Version |
|---|---|
| Python | 3.14.4 |
| g++ | 15.2.0 |
| CMake | 4.2.3 |
| ROS 2 | Lyrical Luth |

## Python dependencies

Exact versions are pinned in [`requirements.txt`](../requirements.txt). Setup steps are in the [README](../README.md#setup).

| Package | Purpose |
|---|---|
| torch | Model training |
| torchvision | Pretrained backbones, image transforms |
| onnx | Model export |
| onnxruntime | CPU inference and latency measurement |
| opencv-python | Camera capture, live demo |
| numpy | Array computation |
| scipy | Signal processing, statistical tests |
| scikit-learn | LDA classifier, evaluation metrics |
| pandas | Dataset manifest handling |
| matplotlib | Figures |
| PyYAML | Configuration and session metadata |
| pytest | Tests |
| ruff | Linting and formatting |
