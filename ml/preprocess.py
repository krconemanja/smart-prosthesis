"""Preprocess an image without torch (on the Pi)"""

import numpy as np
from PIL import Image

# ImageNet channel mean and std (RGB, 0-1 scale) the pretrained backbones expect.
# Same for all four models, seen in weights.transforms().
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resized_size(width: int, height: int, shorter: int) -> tuple[int, int]:
    """Return (width, height) so the shorter side equals shorter,
    keeping the aspect ratio (like torchvision's Resize with a single int)
    """

    if width <= height:
        return shorter, int(shorter * height / width)

    return int(shorter * width / height), shorter


def center_crop_box(width: int, height: int, crop: int) -> tuple[int, int, int, int]:
    """Return (left, top, right, bottom) of a centered square crop box of size crop"""

    left = round((width - crop) / 2)
    top = round((height - crop) / 2)
    right = left + crop
    bottom = top + crop

    return left, top, right, bottom


def preprocess_frame(
    rgb: np.ndarray, resize_size: int, crop_size: int, resample: Image.Resampling
) -> np.ndarray:
    """Turn an RGB camera frame into the model input without torch.

    Resize the shorter side to resize_size, center crop to crop_size,
    scale to 0-1, normalize with the ImageNet mean and std, and return
    a float32 array of shape (1, 3, crop_size, crop_size).

    Must match torchvision's weights.transforms() for the chosen model,
    so pass its resize size and interpolation in.
    """

    # Resize and crop
    image = Image.fromarray(rgb)
    image = image.resize(resized_size(image.width, image.height, resize_size), resample)
    image = image.crop(center_crop_box(image.width, image.height, crop_size))

    # Scale to 0-1
    image_np = np.asarray(image, dtype=np.float32)
    image_np = image_np / 255

    # Normalize
    image_np = (image_np - IMAGENET_MEAN) / IMAGENET_STD

    # HWC -> CHW
    image_np = image_np.transpose(2, 0, 1)

    # Add dimension for batch size
    image_np = np.expand_dims(image_np, 0)

    return np.ascontiguousarray(image_np)
