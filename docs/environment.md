# Development Environment

Hardware and software used for development, training, and timing measurements. Last updated 25-12-2026.

## Host

| Item | Specification |
|---|---|
| OS | Ubuntu 26.04.1 LTS |
| Kernel | 7.0.0-48-generic |
| CPU | AMD Ryzen AI 7 350 w/ Radeon 860M (8 cores, 16 threads) |
| RAM | 30 GiB |
| GPU | None used; PyTorch CPU build |

Training runs CPU-only on this machine, and training timings are measured here. Inference latency that counts for the study will be measured on the Raspberry Pi on the arm (see [ADR-002](adr/002-reuse-old-electronics.md)); timings on this laptop are only for comparing backbones.

## Toolchain

| Tool | Version |
|---|---|
| Python | 3.14.4 |
| g++ | 15.2.0 |
| CMake | 4.2.3 |
| ROS 2 | Lyrical Luth |
| PlatformIO Core | 6.2.0 |
| clang-format | 21.1.8 |

## Python dependencies

Exact versions are pinned in [`requirements.txt`](../requirements.txt). Setup steps are in the [README](../README.md#setup).

| Package | Purpose |
|---|---|
| torch | Model training |
| torchvision | Pretrained backbones, image transforms |
| onnx | Model export |
| onnxruntime | CPU inference and latency measurement |
| onnxscript | Needed by `torch.onnx.export` to build the ONNX graph |
| opencv-python | Camera capture, live demo |
| pillow | Resizing and cropping camera frames without PyTorch (on the Pi) |
| numpy | Array computation |
| scipy | Signal processing, statistical tests |
| scikit-learn | LDA classifier, evaluation metrics |
| pandas | Dataset manifest handling |
| matplotlib | Figures |
| PyYAML | Configuration and session metadata |
| pytest | Tests |
| ruff | Linting and formatting |
| pyright | Type checking |
| pyserial | Reading the EMG stream from the Arduino over USB serial |
