import json

from ml.export_onnx import save_metadata


def test_save_metadata_writes_exact_keys_and_values(tmp_path):
    metadata_path = tmp_path / "test.json"
    model_name = "resnet18"
    classes = ["palmar", "lateral"]
    resize_size = 256
    crop_size = 224
    resample = "bilinear"
    metadata = {
        "model_name": model_name,
        "classes": classes,
        "resize_size": resize_size,
        "crop_size": crop_size,
        "resample": resample,
    }

    save_metadata(
        path=metadata_path,
        model_name=model_name,
        classes=classes,
        resize_size=resize_size,
        crop_size=crop_size,
        resample=resample,
    )
    loaded_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert loaded_metadata == metadata
