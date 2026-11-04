"""Fine-tune a grasp classifier on the webcam dataset. Work in progress."""

from model import build_model, GRASP_CLASSES

model, preprocess = build_model("mobilenet_v3_small")
