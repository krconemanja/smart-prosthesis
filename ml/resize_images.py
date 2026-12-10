import shutil

from PIL import Image, ImageOps

from ml.dataset import DATA_ROOT, REPO_ROOT, list_images

SMALL_DATA_ROOT = REPO_ROOT / "data" / "vision_small"
SHORT_SIDE = 512


def main() -> None:
    # Check that the deletion won't accidentally delete the original data.
    if SMALL_DATA_ROOT == DATA_ROOT:
        raise ValueError("resize_images tried to delete original dataset.")
    if SMALL_DATA_ROOT.exists():
        shutil.rmtree(SMALL_DATA_ROOT)
        print(f"Deleted all files in {SMALL_DATA_ROOT}.")

    samples = list_images(DATA_ROOT)

    for sample in samples:
        relative_path = sample.path.relative_to(DATA_ROOT)
        small_path = SMALL_DATA_ROOT / relative_path

        print(f"{sample.path} -> {small_path}")

        image = Image.open(sample.path)
        image = ImageOps.exif_transpose(image).convert("RGB")

        width = image.width
        height = image.height
        shorter_side = min(width, height)

        image = image.resize(
            size=(
                round(width * SHORT_SIDE / shorter_side),
                round(height * SHORT_SIDE / shorter_side),
            ),
            resample=Image.Resampling.LANCZOS,
        )

        small_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(small_path, quality=95)

    print(f"Total images: {len(samples)}")


if __name__ == "__main__":
    main()
