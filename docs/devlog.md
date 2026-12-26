# Devlog

Progress log for the smart prosthesis project, newest entry first. Weeks are counted from the start of development on 12 October 2026. Earlier work is grouped under Phase 0.

## Week 11 (21-12-2026 - 27-12-2026)

- Set up PlatformIO in `firmware/` for the Arduino Uno R3 and wrote `firmware/src/main.cpp`, which samples two SEN0240 EMG channels (`A0`, `A1`) at 500 Hz on a `micros()` schedule and prints `ch0,ch1` over serial at 115200 baud. Tested on both sensors: resting baseline sits around 304 (~1.5 V on the 5 V 10-bit ADC), and a floating channel cycles every 10 samples on 50 Hz mains hum, confirming the 500 Hz rate. (#29)
- Added `.clang-format` (Google style, 4-space indent, 88-char lines), `build_src_flags = -Wall -Wextra -Werror` in `firmware/platformio.ini` (so strict flags apply only to `firmware/src/` and not the Arduino core), and a `firmware` job in `.github/workflows/checks.yaml` that checks formatting and builds the firmware on every PR. (#29)
- Added the `emg/` Python package for reading, recording and plotting the Arduino EMG stream, and pinned `pyserial==3.5` in `requirements.txt`. `emg/serial_reader.py` parses `ch0,ch1` lines (with 16 unit tests in `tests/test_serial_reader.py`), waits 2 s for the Uno's reset on connect, and flushes stale bytes from the USB input buffer before streaming; without the wait and flush, stale buffered samples started the timer early and recordings lost ~1.54 s during reboot. `emg/record.py` saves timed clips to CSV (`timestamp_s,ch0,ch1`) and measured 499.4 Hz on both 5 s and 10 s recordings. `emg/plot.py` plots both channels in stacked subplots; on my forearm with good contact the resting baseline sits within about ±10 ADC counts of 304 and individual fist contractions and finger taps are clear, while loose or dry contact lets 50 Hz mains hum swamp the signal. (#30)
- Updated `ml/export_onnx.py` to write a sidecar `ml/models/<model>.json` next to each exported ONNX file with `model_name`, `classes` (from the checkpoint), `resize_size`, `crop_size` and `resample`, so the live demo and the Pi won't need PyTorch to know how to preprocess frames or map output indices. Added a unit test in `tests/test_export_onnx.py`. (#31)

## Week 10 (14-12-2026 - 20-12-2026)

- Turned on Ruff's import sorting rules, so CI checks the import order and not just my editor on save (#19).
- Moved the augmentation preview out of `ml/dataset.py` into its own script, `ml/preview_augmentation.py`. It saves 30 random augmented training images from `data/vision_small/`, and tells you to run the resize script first if that folder is missing (#20).
- Made `data/vision_small/` the default data folder for training and evaluation, since I always train on the small copies now. `list_images` now gives a clear error when the data folder is missing, with a hint to run the resize script when it's `data/vision_small/`, and has tests for it (#21).
- Added a `--split` option to `ml/evaluate.py`, so it can score the test objects as well as the validation ones. `train.py` still never looks at the test set. On the pilot photos the test split is empty, so the script now stops with a message instead of dividing by zero (#22).
- Wrote `ml/export_onnx.py`, which exports a checkpoint to ONNX as a single file and checks that ONNX Runtime gives the same outputs as PyTorch on one photo. All four backbones export and match; the files are 6.4 MB (mobilenet_v3_small) to 44.8 MB (resnet18). The PyTorch exporter needs `onnxscript`, so I added it to the requirements (#23).
- Wrote `ml/benchmark_latency.py`, which times an exported model with ONNX Runtime: 10 warm-up runs, then 1000 timed runs, printing the median and the 95th and 99th percentiles. On my laptop at 3 threads the medians are 0.48 ms for mobilenet_v3_small, 1.51 ms for mobilenet_v3_large, 3.10 ms for efficientnet_b0 and 8.33 ms for resnet18, within 2% over 5 runs each. I measured plugged in with nothing else running, because otherwise the same run varied by up to 30% between sessions. These numbers only rank the backbones; the ones that count will come from the Pi (#24).
- Found that ONNX Runtime's default thread count was the slowest setting on my laptop: mobilenet_v3_small took 1.07 ms with the default (8 threads) and 0.43 ms with 4. resnet18 stopped getting faster after 3 threads. So the script uses 3 by default, which leaves one of the Pi's 4 cores free (#24).
- Wrote `ml/grasp_selector.py`, the switch logic for B. `rank_grasps` sorts the grasp names by the model's logits, without softmax since it doesn't change the order. `GraspSelector` holds one ranking and moves to the next guess on every switch, back to the first after the last. I make a new selector for every grasp, so the ranking stays fixed while I switch even though the camera keeps running. It isn't connected to the camera or EMG yet, only tested with made-up inputs (#25).
- Added Pyright to CI, so the type hints actually get checked, not only by my editor. It found 2 errors in `ml/export_onnx.py`: ONNX Runtime's type hints say an output could also be a sparse tensor, a list or a dict, which `assert_allclose` can't take. The script now checks that the output is a numpy array before comparing (#26).
- Added an `--output` option to `ml/benchmark_latency.py` that appends one row per run to a CSV file, with the header only when the file is new. Each row has the date, the machine name, the settings and the five times, so I won't have to copy numbers from the terminal for the Pi sweep (4 models × 1-4 threads × a few repeats). The script stops before the benchmark if the output folder doesn't exist, and there's a test that the header is written only once (#27).
- Wrote `ml/preprocess.py`, which prepares a camera frame for the model without PyTorch, since the Pi won't have it: resize the short side, center crop, scale to 0-1 and normalize with the ImageNet mean and std. The settings differ between backbones (mobilenet_v3_large resizes to 232 instead of 256, efficientnet_b0 uses bicubic), so they're passed in from torchvision's preset instead of hardcoded. I resize with Pillow instead of OpenCV, because torchvision also used Pillow on the training photos, so the pixels come out the same. A test runs random frames of four sizes through both versions and checks that they match for all four backbones. I added Pillow to the requirements, since before it was only installed because torchvision needs it (#28).

## Week 9 (07-12-2026 - 13-12-2026)

- Narrowed the study: instead of three paradigms (conventional, semi-autonomous, fusion) tested with able-bodied participants, two paradigms compared on myself. Vision proposes a grasp class, and I confirm it over EMG or switch to the next most likely class when it is wrong; this is compared against pure EMG control. Updated the README.
- Because the switch follows the classifier's ranking, top-k accuracy and the mean number of switches are the vision metrics that matter. Dropped confidence calibration: temperature scaling does not change the ranking.
- Moved the validation/test fractions and split seed into shared constants in `ml/dataset.py`, so evaluation always scores the same validation objects the checkpoint was selected on (#15).
- Gave the evaluation script command-line options (backbone and data folder) and a `main` function (#15).
- Added top-k accuracy and the mean number of switches per grasp to the evaluation script (#15). On the pilot photos mobilenet_v3_small gets the right grasp first 56% of the time and within one switch 95% of the time, but with so few objects that doesn't mean much yet.
- Cut the hardware budget roughly in half. Instead of buying the full setup (nRF52840 Sense, snap cables, SEN0240 EMG boards, a vision AI board and a Pi camera), I'm going with two SEN0240 boards, an old ESP or Arduino and a Pi camera, using whatever I already have lying around. Exact parts still depend on what I find. The cost: only two EMG channels, the classifier runs on a Pi on the arm without an AI accelerator.
- Wrote `ml/resize_images.py`, which makes copies of the photos with the short side at 512 px in `data/vision_small/`, rotated the right way up first. It deletes and rebuilds the folder on every run, so no copies of deleted photos are left behind. The pilot set went from 802 MB to 22 MB, and a 5-epoch training run from 72 s to 6 s. I'll measure it properly once I have the full dataset (#18).
- Fixed the dataset preview, which crashed after the split check from #13, and brought the README and environment description up to date (#17).
- Switched all dates in the docs to DD-MM-YYYY.

## Week 8 (30-11-2026 - 06-12-2026)

- Wrote the training script `ml/train.py` (#9). It trains the new head, prints training loss and validation accuracy after each epoch, and saves the epoch with the best validation accuracy to `ml/models/best_<model>.pt`. Data folder, number of epochs and backbone are command-line options.
- Added tests for the training and evaluation functions.
- The script runs end to end on the pilot photos, but the results mean nothing yet: with five objects, the training set gets a single object (one class), and bi-digit has no photos.
- Updated the README, environment description and devlog (#10), and added a note that the project is a research prototype, not a medical device (#11).
- Added a GitHub Actions workflow that runs Ruff and pytest on every pull request and push to main (#12), with a status badge in the README.
- `split_by_object` now raises an error when a class would have no object left for training, or when the validation and test fractions add up to 1 or more (#13). Each class needs at least four objects before 15% validation and test splits get one object each; until then validation is 40% and test 0%. Retrained all four backbones on the new split.
- Added type hints to `ml/train.py` and its tests (#14).
- Started the evaluation script `ml/evaluate.py`: loads a checkpoint, predicts on the validation set, and prints accuracy, a confusion matrix and per-class accuracy.
- Measured where training time goes: about 97% is decoding the full-size 4032×3024 photos. Resized copies would load about 28× faster.

## Week 7 (23-11-2026 - 29-11-2026)

- Wrote the dataset code in `ml/dataset.py`: listing and labelling the photos (#4), splitting into training, validation and test sets by object, so no object appears in two sets (#5), a PyTorch Dataset (#6), and training augmentation: random crop, flip, brightness and contrast (#7).
- Made `ml/` an installable package, so imports work from any folder (#8).
- Started using Ruff for linting and formatting.

## Week 6 (16-11-2026 - 22-11-2026)

- No project work; university obligations.

## Week 5 (09-11-2026 - 15-11-2026)

- Took a pilot set of 200 phone photos of five objects: two palmar, one lateral, two tri-digit, none yet for bi-digit.

## Week 4 (02-11-2026 - 08-11-2026)

- Chose a fine-tuning approach for grasp classification: pretrained torchvision backbones (MobileNetV3-Small/Large, EfficientNet-B0, ResNet18) with a new 4-class head; MobileNetV3-Small as the starting point, the others for a later accuracy/latency comparison.
- Added `ml/model.py` with `build_model()`, which loads a backbone, freezes it, replaces the head and returns the matching preprocessing.
- Added pytest tests for all backbones (output shape, frozen backbone); disabled ROS 2's pytest plugins, which broke test collection when ROS is sourced.
- Recreated the virtual environment after renaming the project folder (venvs store absolute paths).
- Started using feature branches and pull requests; merged the first PR (#1).
- Switched the dataset plan from a laptop webcam to phone photos, and cited the source of the four grasp classes (Došen et al. 2010) in the code (#3).

## Weeks 2–3 (19-10-2026 - 01-11-2026)

- No project work; university obligations & ENSTA Bretagne robotics course

## Week 1 (12-10-2026 - 18-10-2026)

- Set up the development environment: Python virtual environment with PyTorch (CPU), ONNX Runtime, OpenCV and scikit-learn; versions pinned in `requirements.txt`.
- Created the repository and pushed it to GitHub: README, MIT licence, environment description, reference list with DOIs checked against the papers.
- Decided to mount the camera on the dorsal wrist instead of the palm (ADR-001).
- Revised the project plan; development weeks now counted from 12-10-2026.

## Phase 0: literature review and planning (03-08-2026 - 11-10-2026)

### Exam period (24-08-2026 - 11-10-2026)

- Limited work on the project due to exams.

### Literature review (03-08-2026 - 23-08-2026)

- Read:
  - Nobre Castro & Došen 2022, "Semi-autonomous Prosthesis Control Using Minimal Depth Information and Vibrotactile Feedback" (arXiv preprint)
  - Marković et al. 2015, "Sensor fusion and computer vision for context-aware control of a multi degree-of-freedom prosthesis"
  - Ghazaei et al. 2017, "Deep learning-based artificial vision for grasp classification in myoelectric hands"
  - Wang et al. 2022, "Integrating computer vision to prosthetic hand control with sEMG: Preliminary results in grasp classification"
  - Došen et al. 2010, "Cognitive vision system for control of dexterous prosthetic hands: Experimental evaluation"
- General project planning.
