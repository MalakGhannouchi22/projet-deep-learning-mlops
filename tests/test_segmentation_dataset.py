import json
from pathlib import Path

from PIL import Image

from urban_skin.data.segmentation_dataset import Dacl10kSegmentationDataset


def test_dacl10k_dataset_rasterizes_all_polygon_rings(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    image_root = data_root / "dacl10k"
    image_root.mkdir(parents=True)
    Image.new("RGB", (8, 8), (90, 100, 110)).save(image_root / "image.png")

    manifest_path = data_root / "processed" / "dacl10k_manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps(
            {
                "label_to_id": {"crack": 1},
                "records": [
                    {
                        "image": "image.png",
                        "split": "train",
                        "annotations": [
                            {
                                "label": "crack",
                                "points": [
                                    [[0.125, 0.125], [0.375, 0.125], [0.375, 0.375]],
                                    [[0.625, 0.625], [0.875, 0.625], [0.875, 0.875]],
                                ],
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    _, mask = Dacl10kSegmentationDataset(manifest_path, "train", image_size=8)[0]

    assert mask[2, 2].item() == 1
    assert mask[6, 6].item() == 1
