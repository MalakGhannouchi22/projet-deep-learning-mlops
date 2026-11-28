import json
from pathlib import Path

from urban_skin.data.prepare_yolo import prepare_wall_detection_split


def test_wall_detection_split_is_repeatable_and_keeps_each_class(tmp_path: Path) -> None:
    source = tmp_path / "source"
    image_dir = source / "train" / "images"
    label_dir = source / "train" / "labels"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    (source / "data.yaml").write_text(
        "names: ['crack', 'mold']\n",
        encoding="utf-8",
    )
    for index in range(10):
        image = image_dir / f"photo-{index}.jpg"
        image.write_bytes(b"image")
        class_id = index % 2
        (label_dir / f"photo-{index}.txt").write_text(
            f"{class_id} 0.5 0.5 0.25 0.25\n",
            encoding="utf-8",
        )

    output = tmp_path / "prepared"
    first = prepare_wall_detection_split(source, output, validation_fraction=0.2, seed=7)
    second = prepare_wall_detection_split(source, output, validation_fraction=0.2, seed=7)
    manifest = json.loads((output / "split_manifest.json").read_text(encoding="utf-8"))

    assert first == second
    assert manifest["train_images"] == 8
    assert manifest["validation_images"] == 2
    assert manifest["split_type"].startswith("local deterministic holdout")
    assert (output / "data.yaml").is_file()
    assert len(list((output / "val" / "images").glob("*.jpg"))) == 2
