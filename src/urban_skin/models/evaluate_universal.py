"""Evaluate a normalized segmentation checkpoint with IoU and Dice metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from urban_skin.data.universal_segmentation_dataset import UniversalSegmentationDataset
from urban_skin.models.segmentation import build_segmentation_model


def evaluate(args: argparse.Namespace) -> dict[str, object]:
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    dataset = UniversalSegmentationDataset(
        Path(args.manifest), "validation", checkpoint["image_size"], args.max_samples
    )
    if not dataset:
        raise ValueError("The manifest has no validation records to evaluate.")
    model = build_segmentation_model(
        checkpoint.get("architecture", "tiny_unet"), checkpoint["number_of_classes"]
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    intersections = torch.zeros(checkpoint["number_of_classes"], dtype=torch.float64)
    predicted_areas = torch.zeros_like(intersections)
    actual_areas = torch.zeros_like(intersections)
    unions = torch.zeros_like(intersections)
    class_names = checkpoint.get("classes", manifest["classes"])
    if len(class_names) != checkpoint["number_of_classes"] - 1:
        raise ValueError("Checkpoint classes do not match the manifest class list.")
    with torch.no_grad():
        for images, masks in DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
        ):
            predictions = model(images).argmax(dim=1)
            for class_id in range(1, checkpoint["number_of_classes"]):
                predicted = predictions == class_id
                actual = masks == class_id
                intersections[class_id] += (predicted & actual).sum()
                predicted_areas[class_id] += predicted.sum()
                actual_areas[class_id] += actual.sum()
                unions[class_id] += (predicted | actual).sum()
    valid = unions[1:] > 0
    iou = intersections[1:][valid] / unions[1:][valid]
    dice_denominator = predicted_areas[1:] + actual_areas[1:]
    dice_valid = dice_denominator > 0
    dice = (2 * intersections[1:][dice_valid]) / dice_denominator[dice_valid]
    per_class = {}
    for class_id, class_name in enumerate(class_names, start=1):
        if unions[class_id] > 0:
            class_iou = intersections[class_id] / unions[class_id]
            denominator = predicted_areas[class_id] + actual_areas[class_id]
            class_dice = 2 * intersections[class_id] / denominator if denominator else 0.0
            per_class[class_name] = {
                "iou": round(float(class_iou), 6),
                "dice": round(float(class_dice), 6),
            }
        else:
            per_class[class_name] = {"iou": None, "dice": None}
    result = {
        "validation_samples": len(dataset),
        "mean_iou": round(float(iou.mean()) if valid.any() else 0.0, 6),
        "mean_dice": round(float(dice.mean()) if dice_valid.any() else 0.0, 6),
        "per_class": per_class,
        "segmentation_quality_percent": round(
            float(iou.mean() * 100) if valid.any() else 0.0, 2
        ),
    }
    print(json.dumps(result, indent=2))
    if args.mlflow:
        import mlflow

        dataset_name = checkpoint.get("dataset", "dataset")
        architecture = checkpoint.get("architecture", "tiny_unet")
        experiment = args.experiment or f"urban-skin/{dataset_name}/{architecture}"
        mlflow.set_tracking_uri(args.tracking_uri)
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=f"evaluation-{len(dataset)}-validation"):
            mlflow.log_params(
                {
                    "dataset": dataset_name,
                    "architecture": architecture,
                    "validation_samples": len(dataset),
                    "image_size": checkpoint["image_size"],
                }
            )
            mlflow.log_metrics(
                {
                    "validation_mean_iou": result["mean_iou"],
                    "validation_mean_dice": result["mean_dice"],
                }
            )
            mlflow.log_metrics(
                {
                    f"iou_{name}": metrics["iou"]
                    for name, metrics in per_class.items()
                    if metrics["iou"] is not None
                }
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--mlflow", action="store_true")
    parser.add_argument("--tracking-uri", default="file:./mlruns")
    parser.add_argument("--experiment")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
