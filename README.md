# smart-prosthesis

![Checks](https://github.com/krconemanja/smart-prosthesis/actions/workflows/checks.yaml/badge.svg)

I'm building a myoelectric prosthetic hand with a camera on the wrist. When I reach for an object, the camera guesses which grasp fits it, and EMG from my forearm decides when to close and how hard.

I want to compare two ways of controlling the hand, testing both on myself, using a bypass socket:

- **A. EMG only:** I pick the grasp myself with different muscle contractions, no camera.
- **B. Camera + EMG:** the camera suggests a grasp and I confirm it with EMG. If the guess is wrong, I switch to the camera's next best guess.

The camera part is just image classification into four grasps (palmar, lateral, tri-digit, bi-digit), no depth or pose estimation. Since in B I go down the camera's list of guesses, what matters is how often the right grasp is in the top 1, top 2 and so on, and how many switches I need on average. It runs on a Pi on the arm, so I'll also measure how fast it is there.

This is a student project, not a medical device. Don't use it on anyone.

## Status

Still early. The vision training code works and has tests: the model (`ml/model.py`), the dataset code (`ml/dataset.py`, which lists the photos, splits them by object into train/val/test and does augmentation), the training script (`ml/train.py`) and the evaluation script (`ml/evaluate.py`, which prints accuracy, a confusion matrix, top-k accuracy and the average number of switches). There's also a script that makes smaller copies of the photos so training loads faster (`ml/resize_images.py`). There's also an export script (`ml/export_onnx.py`) that turns a checkpoint into an ONNX file and a JSON metadata file (class order and preprocessing settings) for the Pi and checks that ONNX Runtime gives the same outputs as PyTorch, and a script that measures how long an exported model takes per image (`ml/benchmark_latency.py`). There's also `ml/preprocess.py`, which prepares a camera frame for the model with Pillow and numpy instead of torchvision, since the Pi won't have PyTorch. A test checks that it gives the same input as torchvision for all four backbones. For B there's the switch logic (`ml/grasp_selector.py`), which ranks the grasps from the model's output and steps to the next guess on each switch, tested so far with made-up inputs. I only have a small pilot set of photos so far (five objects, one class has none), so the results don't mean anything yet. On the EMG side, `firmware/src/main.cpp` runs on an Arduino Uno R3 and streams two SEN0240 channels at 500 Hz over USB serial (`ch0,ch1` at 115200 baud). On the host, `emg/serial_reader.py` parses and streams samples over `pyserial`, `emg/record.py` saves timed clips to CSV (measured at 499.4 Hz over 5 s and 10 s), and `emg/plot.py` plots both channels. Next I need to add EMG signal processing (filtering and envelope extraction) and take the full set of vision photos.

## Setup

Developed on Ubuntu 26.04 with Python 3.14; other Python versions are untested.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This installs the pinned dependencies and the project itself in editable mode (`-e .`), so `ml` and `emg` can be imported from anywhere (`from ml.model import build_model`) and changes to the code apply without reinstalling.

Run the linter, formatter check, type checker and tests from the repository root:

```bash
ruff check && ruff format --check && pyright && pytest -v
```

The first run downloads the pretrained ImageNet weights (~100 MB) to `~/.cache/torch`.

The photos go in `data/vision/<class>/<object>/`. They're full-size phone photos (4032×3024), and decoding them takes most of the training time, so first make smaller copies (short side 512 px) in `data/vision_small/`:

```bash
python -m ml.resize_images
```

The script deletes `data/vision_small/` and rebuilds it from `data/vision/` every time, so run it again after adding, removing or moving photos. The originals aren't touched.

To see what the training augmentation does to the photos, save 30 augmented training images to `/tmp/augmented_images_preview/`:

```bash
python -m ml.preview_augmentation
```

Train the classifier. It uses the small copies by default (`--data-root data/vision` trains on the originals):

```bash
python -m ml.train --epochs 20
```

The best checkpoint is saved to `ml/models/best_<model>.pt`. `python -m ml.train --help` lists the options.

Evaluate a saved checkpoint on the validation objects:

```bash
python -m ml.evaluate --model mobilenet_v3_small
```

This prints accuracy, a confusion matrix, per-class accuracy, top-k accuracy and the average number of switches. `python -m ml.evaluate --help` lists the options.

`--split test` scores the test objects instead. It should only be run once, on the final model, so the test number isn't something I tune against. On the pilot photos the test split is empty, so it stops with a message.

Export a checkpoint to ONNX, so it can run on the Pi with ONNX Runtime:

```bash
python -m ml.export_onnx --model mobilenet_v3_small
```

The files are saved to `ml/models/<model>.onnx` and `ml/models/<model>.json` (the class order and preprocessing settings, so the Pi doesn't need PyTorch to load them). The script then runs one photo through both PyTorch and ONNX Runtime and stops with an error if the outputs don't match.

Measure how long an exported model takes per image:

```bash
python -m ml.benchmark_latency --model mobilenet_v3_small
```

It does 10 untimed warm-up runs, then times 1000 runs on a random input and prints the minimum, median, 95th and 99th percentile and maximum. It uses 3 threads by default, which leaves one of the Pi's 4 cores free for the camera and EMG code. `python -m ml.benchmark_latency --help` lists the options. With `--output latency.csv` it also adds one row per run to a CSV file (date, machine, settings and the five times), so I can collect a whole sweep of runs in one file.

Build, format-check and flash the Arduino Uno EMG firmware (requires PlatformIO and `clang-format`):

```bash
clang-format --dry-run --Werror firmware/src/*.cpp && pio run -d firmware
pio run -d firmware -t upload && pio device monitor -d firmware
```

Record a timed EMG clip from the Arduino to a CSV file and plot both channels:

```bash
python -m emg.record --output /tmp/test_emg.csv --duration 10
python -m emg.plot /tmp/test_emg.csv
```

Pass `--save out.png` to `emg.plot` to save the figure instead of opening a window.

The development machine and toolchain are described in [docs/environment.md](docs/environment.md).

## Repository layout

```
docs/               environment, references, devlog, design decision records (adr/)
emg/                Python EMG acquisition: serial parser/reader, CSV recorder, two-channel plotter
firmware/           Arduino Uno EMG acquisition firmware (PlatformIO, C++)
ml/                 vision grasp classifier: model, dataset code, resize, augmentation preview, training, evaluation, ONNX export and latency scripts, preprocessing without torch, switch logic
ml/models/          saved checkpoints (not committed) and ONNX exports (only the final one gets committed)
tests/              pytest tests for ml/ and emg/
.clang-format       C++ formatting rules (Google style, 4-space indent, 88-char lines)
pyproject.toml      package definition, so ml/ and emg/ can be imported from anywhere
pytest.ini          pytest configuration
requirements.txt    pinned Python dependencies
```

Recorded data lives in `data/` and is not committed: the original photos in `data/vision/`, the resized copies in `data/vision_small/`. More directories (ROS 2 packages, hardware files) will be added as the project grows. Design decisions are recorded in [docs/adr/](docs/adr/).

## References

See [docs/references.md](docs/references.md).

## Licence

MIT. See [LICENSE](LICENSE).
