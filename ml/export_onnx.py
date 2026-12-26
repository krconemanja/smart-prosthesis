"""Export a model (a checkpoint) to ONNX.

Loads the checkpoint of the model passed as argument (defaults to mobilenet_v3_small).
Runs the model with dummy input of correct shape to record all operations, and exports to ONNX.
File is saved to ml/models/<model>.onnx and it prints the path.
Checks if the outputs of the ONNX and PyTorch model match.

Usage:
    python -m ml.export_onnx --model resnet18
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from ml.dataset import REPO_ROOT, SMALL_DATA_ROOT, GraspDataset, list_images
from ml.evaluate import load_checkpoint
from ml.model import BACKBONES, ImageClassification


def parse_args() -> argparse.Namespace:
    """Read the export settings from the command line."""

    parser = argparse.ArgumentParser(description="Export a checkpoint to ONNX.")

    parser.add_argument(
        "--model",
        type=str,
        default="mobilenet_v3_small",
        help="Which backbone to use. Default: %(default)s",
        choices=BACKBONES,
    )

    return parser.parse_args()


def check_onnx_matches_pytorch(
    model: nn.Module, preprocess: ImageClassification, onnx_path: Path
) -> None:
    """Checks if outputs of the ONNX and PyTorch model match."""

    samples = list_images(SMALL_DATA_ROOT)
    dataset = GraspDataset(samples=samples, transform=preprocess)
    img_tensor, _ = dataset[0]
    img_tensor = img_tensor.unsqueeze(0)

    session = ort.InferenceSession(onnx_path)
    input_name = session.get_inputs()[0].name
    outputs = session.run(
        output_names=None, input_feed={input_name: img_tensor.numpy()}
    )
    onnx_logits = outputs[0]

    if not isinstance(onnx_logits, np.ndarray):
        raise TypeError(
            f"ONNX model returned {type(onnx_logits).__name__}. It needs to return an np.ndarray."
        )

    with torch.no_grad():
        torch_logits = model(img_tensor).numpy()

    print(
        f"Biggest mismatch between PyTorch and ONNX: {np.abs(onnx_logits - torch_logits).max()}"
    )

    np.testing.assert_allclose(
        actual=onnx_logits, desired=torch_logits, rtol=1e-3, atol=1e-5
    )

    print("Outputs from PyTorch and ONNX Runtime match.")


def save_metadata(
    path: Path,
    model_name: str,
    classes: list[str],
    resize_size: int,
    crop_size: int,
    resample: str,
) -> None:
    """Write the model's classes and preprocessing settings to a JSON file."""

    metadata = {
        "model_name": model_name,
        "classes": classes,
        "resize_size": resize_size,
        "crop_size": crop_size,
        "resample": resample,
    }
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Load a checkpoint, export it to ONNX with a metadata JSON sidecar,
    and check that ONNX Runtime matches PyTorch.
    """

    args = parse_args()

    model, preprocess, checkpoint = load_checkpoint(
        path=REPO_ROOT / "ml" / "models" / f"best_{args.model}.pt", device="cpu"
    )

    model.eval()

    crop_size = preprocess.crop_size[0]
    dummy_input = torch.randn(1, 3, crop_size, crop_size)

    onnx_path = REPO_ROOT / "ml" / "models" / f"{args.model}.onnx"
    metadata_path = onnx_path.with_suffix(".json")

    torch.onnx.export(model, (dummy_input,), onnx_path, external_data=False)

    loaded_model = onnx.load(onnx_path)
    onnx.checker.check_model(loaded_model)

    save_metadata(
        path=metadata_path,
        model_name=checkpoint["model_name"],
        classes=checkpoint["classes"],
        resize_size=preprocess.resize_size[0],
        crop_size=crop_size,
        resample=preprocess.interpolation.value,
    )

    print(f"ONNX model saved to {onnx_path}")
    print(f"ONNX metadata saved to {metadata_path}")

    check_onnx_matches_pytorch(model=model, preprocess=preprocess, onnx_path=onnx_path)


if __name__ == "__main__":
    main()
