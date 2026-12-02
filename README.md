# smart-prosthesis

![Checks](https://github.com/krconemanja/smart-prosthesis/actions/workflows/checks.yaml/badge.svg)

A self-built myoelectric prosthetic hand with a wrist-mounted camera. During a reach, vision will classify the grasp the object affords, while surface EMG (sEMG) supplies the user's intent and force. Three control paradigms will be implemented on the same hardware and compared in a within-subject study with able-bodied participants wearing the hand on a bypass socket:

- **A. Conventional myoelectric:** the user selects the grasp with distinct muscle contractions.
- **B. Semi-autonomous:** vision selects the grasp; EMG only signals "now" and "how hard".
- **C. Multimodal fusion:** the user selects, with vision fused in to improve accuracy. Several fusion rules will be compared offline on recorded trials.

Vision is planned as monocular grasp classification only (four classes: palmar, lateral, tri-digit, bi-digit), with no depth and no pose estimation. Classifier confidence will be calibrated before fusion, and inference cost on CPU will be reported.

This is a student research prototype, not a medical device. It is not intended for clinical use or for use by people with limb loss.

## Status

Early development. The vision training pipeline is in place and tested: the model setup (`ml/model.py`), the dataset code (`ml/dataset.py`: listing and labelling the phone photos, splitting by object into training, validation and test sets, and training augmentation) and the fine-tuning script (`ml/train.py`), which trains the classifier head, reports validation accuracy and saves the best checkpoint. The pilot photo set is still too small for meaningful results (five objects, not all classes covered). Next step: collecting the complete dataset.

## Setup

Developed on Ubuntu 26.04 with Python 3.14; other Python versions are untested.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This installs the pinned dependencies and the project itself in editable mode (`-e .`), so `ml` can be imported from anywhere (`from ml.model import build_model`) and changes to the code apply without reinstalling.

Run the linter, formatter check and tests from the repository root:

```bash
ruff check && ruff format --check && pytest -v
```

The first run downloads the pretrained ImageNet weights (~100 MB) to `~/.cache/torch`.

Train the classifier on the photos in `data/vision/<class>/<object>/`:

```bash
python -m ml.train --epochs 20
```

The best checkpoint is saved to `ml/models/best_<model>.pt`. `python -m ml.train --help` lists the options.

The development machine and toolchain are described in [docs/environment.md](docs/environment.md).

## Repository layout

```
docs/               environment, references, devlog, design decision records (adr/)
ml/                 vision grasp classifier: model, dataset code and training script
ml/models/          saved checkpoints (not committed)
tests/              pytest tests for ml/
pyproject.toml      package definition, so ml/ can be imported from anywhere
pytest.ini          pytest configuration
requirements.txt    pinned Python dependencies
```

Recorded data lives in `data/` and is not committed. More directories (ROS 2 packages, firmware, hardware files) will be added as the project grows. Design decisions are recorded in [docs/adr/](docs/adr/).

## References

See [docs/references.md](docs/references.md).

## Licence

MIT. See [LICENSE](LICENSE).
