"""Export a model (a checkpoint) to ONNX.

Loads the checkpoint of the model passed as argument (defaults to mobilenet_v3_small).
Runs the model with dummy input of correct shape to record all operations, and exports to ONNX.
File is saved to ml/models/<model>.onnx and it prints the path.

Usage:
    python -m ml.export_onnx --model resnet18
"""

import argparse

import onnx
import torch

from ml.dataset import REPO_ROOT
from ml.evaluate import load_checkpoint
from ml.model import BACKBONES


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


def main() -> None:
    """Loads checkpoint, exports to onnx and checks if it was successful."""

    args = parse_args()

    model, preprocess, _ = load_checkpoint(
        path=REPO_ROOT / "ml" / "models" / f"best_{args.model}.pt", device="cpu"
    )

    model.eval()

    crop_size = preprocess.crop_size[0]
    dummy_input = torch.randn(1, 3, crop_size, crop_size)

    onnx_path = REPO_ROOT / "ml" / "models" / f"{args.model}.onnx"

    torch.onnx.export(model, (dummy_input,), onnx_path, external_data=False)

    loaded_model = onnx.load(onnx_path)
    onnx.checker.check_model(loaded_model)

    print(f"ONNX model saved to {onnx_path}")


if __name__ == "__main__":
    main()
