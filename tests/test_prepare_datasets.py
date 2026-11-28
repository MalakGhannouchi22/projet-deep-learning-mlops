import json

import numpy as np
from PIL import Image

from urban_skin.data.prepare_datasets import prepare
from urban_skin.data.universal_segmentation_dataset import UniversalSegmentationDataset


def test_floodnet_manifest_preserves_splits_and_class_ids(tmp_path) -> None:
    dataset_root = tmp_path / "FloodNet" / "FloodNet-Supervised_v1.0"
    for folder, filename, image_value, mask_value in (
        ("train", "train-a", 40, 5),
        ("val", "val-b", 80, 2),
        ("test", "test-c", 120, 9),
    ):
        split_root = dataset_root / folder
        image_dir = split_root / f"{folder}-org-img"
        mask_dir = split_root / f"{folder}-label-img"
        image_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)
        Image.new("RGB", (4, 4), (image_value,) * 3).save(image_dir / f"{filename}.jpg")
        Image.fromarray(np.full((4, 4), mask_value, dtype=np.uint8)).save(
            mask_dir / f"{filename}_lab.png"
        )

    result = prepare("floodnet", tmp_path, tmp_path / "processed")
    manifest_path = tmp_path / "processed" / "floodnet_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert result["records"] == 3
    assert {record["split"] for record in manifest["records"]} == {
        "train",
        "validation",
        "test",
    }
    assert manifest["label_to_id"]["water"] == 5
    train_dataset = UniversalSegmentationDataset(manifest_path, "train", image_size=4)
    _, mask = train_dataset[0]
    assert set(mask.unique().tolist()) == {5}
