# Devlog

Progress log for the smart prosthesis project, newest entry first. Weeks are counted from the start of development on 12 October 2026. Earlier work is grouped under Phase 0.

## Week 8 (30.11. - 6.12.2026)

- Wrote the training script `ml/train.py` (#9). It trains the new head, prints training loss and validation accuracy after each epoch, and saves the epoch with the best validation accuracy to `ml/models/best_<model>.pt`. Data folder, number of epochs and backbone are command-line options.
- Added tests for the training and evaluation functions.
- The script runs end to end on the pilot photos, but the results mean nothing yet: with five objects, the training set gets a single object (one class), and bi-digit has no photos.
- Each class needs at least four objects before 15% validation and test splits get one object each. Until then the splits are set to 40%.

## Week 7 (23. - 29.11.2026)

- Wrote the dataset code in `ml/dataset.py`: listing and labelling the photos (#4), splitting into training, validation and test sets by object, so no object appears in two sets (#5), a PyTorch Dataset (#6), and training augmentation: random crop, flip, brightness and contrast (#7).
- Made `ml/` an installable package, so imports work from any folder (#8).
- Started using Ruff for linting and formatting.

## Week 6 (16. - 22.11.2026)

- No project work; university obligations.

## Week 5 (9. - 15.11.2026)

- Took a pilot set of 200 phone photos of five objects: two palmar, one lateral, two tri-digit, none yet for bi-digit.

## Week 4 (2. - 8.11.2026)

- Chose a fine-tuning approach for grasp classification: pretrained torchvision backbones (MobileNetV3-Small/Large, EfficientNet-B0, ResNet18) with a new 4-class head; MobileNetV3-Small as the starting point, the others for a later accuracy/latency comparison.
- Added `ml/model.py` with `build_model()`, which loads a backbone, freezes it, replaces the head and returns the matching preprocessing.
- Added pytest tests for all backbones (output shape, frozen backbone); disabled ROS 2's pytest plugins, which broke test collection when ROS is sourced.
- Recreated the virtual environment after renaming the project folder (venvs store absolute paths).
- Started using feature branches and pull requests; merged the first PR (#1).
- Switched the dataset plan from a laptop webcam to phone photos, and cited the source of the four grasp classes (Došen et al. 2010) in the code (#3).

## Weeks 2–3 (19.10. - 1.11.2026)

- No project work; university obligations & ENSTA Bretagne robotics course

## Week 1 (12. - 18.10.2026)

- Set up the development environment: Python virtual environment with PyTorch (CPU), ONNX Runtime, OpenCV and scikit-learn; versions pinned in `requirements.txt`.
- Created the repository and pushed it to GitHub: README, MIT licence, environment description, reference list with DOIs checked against the papers.
- Decided to mount the camera on the dorsal wrist instead of the palm (ADR-001).
- Revised the project plan; development weeks now counted from 12.10.

## Phase 0: literature review and planning (3.8. - 11.10.2026)

### Exam period (24.8. - 11.10.2026)

- Limited work on the project due to exams.

### Literature review (3. - 23.8.2026)

- Read:
  - Nobre Castro & Došen 2022, "Semi-autonomous Prosthesis Control Using Minimal Depth Information and Vibrotactile Feedback" (arXiv preprint)
  - Marković et al. 2015, "Sensor fusion and computer vision for context-aware control of a multi degree-of-freedom prosthesis"
  - Ghazaei et al. 2017, "Deep learning-based artificial vision for grasp classification in myoelectric hands"
  - Wang et al. 2022, "Integrating computer vision to prosthetic hand control with sEMG: Preliminary results in grasp classification"
  - Došen et al. 2010, "Cognitive vision system for control of dexterous prosthetic hands: Experimental evaluation"
- General project planning.
