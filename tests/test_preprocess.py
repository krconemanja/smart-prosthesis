"""Tests for ml/preprocess.py"""

import numpy as np
import pytest
from PIL import Image
from torchvision.transforms import InterpolationMode

from ml.model import BACKBONES
from ml.preprocess import preprocess_frame

TO_PILLOW = {
    InterpolationMode.BILINEAR: Image.Resampling.BILINEAR,
    InterpolationMode.BICUBIC: Image.Resampling.BICUBIC,
}


@pytest.mark.parametrize(
    "rgb_size", [(480, 640, 3), (641, 481, 3), (200, 224, 3), (481, 481, 3)]
)
@pytest.mark.parametrize("model_name", list(BACKBONES))
def test_preprocess_frame_matches_torchvision(model_name, rgb_size):
    # Random input of correct shape
    rng = np.random.default_rng(0)
    rgb = rng.integers(low=0, high=256, size=rgb_size, dtype=np.uint8)

    # Get model's transform
    _, weights = BACKBONES[model_name]
    preprocess = weights.transforms()

    # torchvision reference
    reference = preprocess(Image.fromarray(rgb)).unsqueeze(0).numpy()

    # no-torch preprocess
    processed_image = preprocess_frame(
        rgb=rgb,
        resize_size=preprocess.resize_size[0],
        crop_size=preprocess.crop_size[0],
        resample=TO_PILLOW[preprocess.interpolation],
    )

    # Compare
    np.testing.assert_allclose(actual=processed_image, desired=reference, atol=1e-5)

    # Check the output is contiguous
    assert processed_image.flags["C_CONTIGUOUS"]
