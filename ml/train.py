"""Fine-tune a grasp classifier on the phone dataset. Work in progress."""

from ml.model import GRASP_CLASSES, build_model

model, preprocess = build_model("mobilenet_v3_small")
