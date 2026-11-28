"""Create a reproducible train/validation split for the wall YOLO annotations."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def _read_class_names(dataset_root: Path) -> list[str]:
    config_path = dataset_root / "data.yaml"
    for line in config_path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("names:"):
            names = ast.literal_eval(line.split(":", 1)[1].strip())
            if isinstance(names, list) and names:
                return [str(name) for name in names]
    raise ValueError(f"Could not read YOLO class names from {config_path}")


def _annotation_classes(label_path: Path, number_of_classes: int) -> set[int]:
    if not label_path.is_file():
        raise FileNotFoundError(f"YOLO annotation is missing: {label_path}")
    class_ids: set[int] = set()
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"Expected 5 YOLO values at {label_path}:{line_number}")
        class_id = int(float(values[0]))
        if not 0 <= class_id < number_of_classes:
            raise ValueError(f"Invalid class id {class_id} at {label_path}:{line_number}")
        class_ids.add(class_id)
    return class_ids


def _stable_key(path: Path, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{path.name}".encode("utf-8")).hexdigest()


def _link(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError as exc:
        raise OSError(
            f"Could not create disk-efficient hard link {destination} -> {source}. "
            "Keep the processed split on the same NTFS drive as the source dataset."
        ) from exc


def prepare_wall_detection_split(
    dataset_root: Path,
    output_root: Path,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    if not 0.05 <= validation_fraction <= 0.4:
        raise ValueError("validation_fraction must be between 0.05 and 0.4")
    manifest_path = output_root / "split_manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            existing.get("seed") != seed
            or existing.get("validation_fraction") != validation_fraction
            or existing.get("source_root") != str(dataset_root.resolve())
        ):
            raise ValueError(
                f"{output_root} already contains a different generated split; "
                "choose a new --output-root."
            )
    elif output_root.exists() and any(output_root.rglob("*")):
        raise ValueError(
            f"{output_root} is not empty and has no split manifest; "
            "choose a new --output-root to avoid mixing generated files."
        )
    names = _read_class_names(dataset_root)
    image_dir = dataset_root / "train" / "images"
    label_dir = dataset_root / "train" / "labels"
    images = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if len(images) < 2:
        raise ValueError(f"Expected at least two training images in {image_dir}")
    labels = {
        image: _annotation_classes(label_dir / f"{image.stem}.txt", len(names))
        for image in images
    }
    validation_target = max(1, round(len(images) * validation_fraction))
    validation: set[Path] = set()

    def safe_to_hold_out(image: Path) -> bool:
        for class_id in labels[image]:
            in_training = sum(
                class_id in labels[candidate]
                for candidate in images
                if candidate not in validation and candidate != image
            )
            if in_training == 0:
                return False
        return True

    for class_id in range(len(names)):
        candidates = sorted(
            (image for image in images if class_id in labels[image]),
            key=lambda image: _stable_key(image, seed),
        )
        if len(candidates) > 1 and len(validation) < validation_target:
            candidate = next((image for image in candidates if safe_to_hold_out(image)), None)
            if candidate is not None:
                validation.add(candidate)

    for image in sorted(images, key=lambda candidate: _stable_key(candidate, seed)):
        if len(validation) >= validation_target:
            break
        if image not in validation and safe_to_hold_out(image):
            validation.add(image)
    training = [image for image in images if image not in validation]
    if not training or not validation:
        raise ValueError("Could not produce non-empty train and validation splits")

    for split_name, split_images in (("train", training), ("val", sorted(validation))):
        for image in split_images:
            _link(image, output_root / split_name / "images" / image.name)
            label = label_dir / f"{image.stem}.txt"
            _link(label, output_root / split_name / "labels" / label.name)

    yaml_path = output_root / "data.yaml"
    yaml_path.write_text(
        "\n".join(
            (
                f"path: {json.dumps(output_root.resolve().as_posix())}",
                "train: train/images",
                "val: val/images",
                f"names: {json.dumps(names)}",
                "",
            )
        ),
        encoding="utf-8",
    )
    summary = {
        "dataset": "walls",
        "train_images": len(training),
        "validation_images": len(validation),
        "class_names": names,
        "seed": seed,
        "validation_fraction": validation_fraction,
        "source_root": str(dataset_root.resolve()),
        "data_yaml": str(yaml_path),
        "split_type": "local deterministic holdout from the source train folder",
    }
    manifest_path.write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/Building defect on walls.v4i.yolov8"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("data/processed/walls_yolo"))
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare_wall_detection_split(
                args.dataset_root,
                args.output_root,
                args.validation_fraction,
                args.seed,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
