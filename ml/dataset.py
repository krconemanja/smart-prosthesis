"""Find the grasp dataset images on disk and label them by class folder."""

from dataclasses import dataclass
from pathlib import Path

from model import GRASP_CLASSES

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = REPO_ROOT / "data" / "vision"

GRASP_CLASS_TO_INDEX = {name: i for i, name in enumerate(GRASP_CLASSES)}


@dataclass(frozen=True)
class Sample:
    """A Sample is one labelled image of the dataset."""

    path: Path
    label: int
    object_name: str


def list_images(root: Path) -> list[Sample]:
    """Return a list of all samples, sorted by
    class folder, object folder and file name.

    Raises:
        ValueError: If class folder name unknown.
    """
    samples = []

    for class_folder in sorted(root.iterdir()):
        if not class_folder.is_dir():
            continue

        if class_folder.name not in GRASP_CLASS_TO_INDEX:
            raise ValueError(
                f"Unknown class folder {class_folder.name!r} in {root}. "
                f"Expected one of {GRASP_CLASSES}"
            )

        label = GRASP_CLASS_TO_INDEX[class_folder.name]

        for object_folder in sorted(class_folder.iterdir()):
            if not object_folder.is_dir():
                continue

            for file in sorted(object_folder.iterdir()):
                if file.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue

                samples.append(
                    Sample(path=file, label=label, object_name=object_folder.name)
                )

    return samples


if __name__ == "__main__":
    samples = list_images(DATA_ROOT)
    print(f"Number of images: {len(samples)}")
    for sample in samples[:3]:
        print(sample)
